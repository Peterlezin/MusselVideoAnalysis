"""Статистика: уникальные события, причинно допустимые продолжения реакций."""
import argparse
from pathlib import Path
import pandas as pd

def run(folder):
    folder=Path(folder)
    m=pd.read_csv(folder/'meetings.csv').set_index('meeting_id',drop=False)
    c=pd.read_csv(folder/'collision_audit.csv'); c=c[c.duplicate_of.isna()].copy()
    r=pd.read_csv(folder/'reactions.csv'); l=pd.read_csv(folder/'continuations.csv')
    edges={}
    for z in l.itertuples():
        if pd.notna(z.child_meeting_id): edges.setdefault(int(z.parent_meeting_id),set()).add(int(z.child_meeting_id))
    roots=set(m.index)-{x for v in edges.values() for x in v}
    def reachable(root):
        seen=set(); todo=[root]
        while todo:
            x=todo.pop()
            if x not in seen: seen.add(x); todo.extend(edges.get(x,()))
        return seen
    paths={x:reachable(x) for x in roots}
    ancestors={x:{a for a,p in paths.items() if x in p} for x in m.index}
    def pair(z):
        return frozenset((int(z.id_a),int(z.id_b))) if pd.notna(z.id_b) else None
    # Реакция относится к конкретной паре. Переход к коллективному объекту
    # не доказывает контакт с исходным партнёром.
    reactions=[]
    for i,z in enumerate(r.itertuples(),1):
        p=pair(m.loc[z.meeting_id]); path=reachable(z.meeting_id)
        same={x for x in path if pair(m.loc[x])==p and p is not None}
        q=c[c.meeting_id.isin(same)&(c.start_frame>=z.frame)]
        if len(q): outcome='With collision'
        elif m.loc[z.meeting_id].status=='Completed': outcome='Without collision'
        else: outcome='Uncertain outcome'
        reactions.append(dict(reaction_id=i,meeting_id=z.meeting_id,frame=z.frame,individual=z.individual,pattern=z.pattern,outcome=outcome,root_ids=';'.join(map(str,sorted(ancestors[z.meeting_id])))))
    rr=pd.DataFrame(reactions,columns=['reaction_id','meeting_id','frame','individual','pattern','outcome','root_ids'])
    chains=[]; membership=[]; audit=[]; stats=[]
    # Общие эпизоды не приписываем произвольно одной из исходных встреч.
    for root,path in sorted(paths.items()):
        a=m.loc[root]; own={x for x in path if ancestors[x]=={root} and m.loc[x].kind==a.kind}; shared=path-own
        cs=c[c.meeting_id.isin(own)]; rs=rr[rr.meeting_id.isin(own)]
        outcomes=set(cs.outcome); patterns=set(rs.pattern)
        if len(cs): patterns.add('Collision')
        leaves={x for x in own if not edges.get(x)}
        resolved=not shared and all(m.loc[x].status=='Completed' or m.loc[x].outcome in {'Join','Aggregate formation'} for x in leaves) and not (outcomes & {'Uncertain outcome','Incomplete','Membership changed'} and not outcomes & {'Join','Aggregate formation'})
        # При подтверждённом исходе исходного эпизода переход не отменяет его.
        if a.outcome in {'Join','Aggregate formation'}: resolved=True
        # Встреча с коллективным объектом заканчивается при смене категории.
        # Учитываем только эксклюзивные эпизоды с тем же одиночным участником
        # и той же друзой; исходы попарных продолжений не переносим назад.
        if a.kind=='Aggregate meeting':
            own={x for x in own if m.loc[x].id_a==a.id_a and m.loc[x].aggregate_id==a.aggregate_id}
            shared=path-own
            cs=c[c.meeting_id.isin(own)]; outcomes=set(cs.outcome)
            leaves={x for x in own if not (edges.get(x,set()) & own)}
            resolved=bool(leaves) and all(m.loc[x].status in {'Completed','Membership changed'} for x in leaves) and not bool(outcomes & {'Uncertain outcome','Incomplete','Membership changed'})
            if 'Join' in outcomes: resolved=True
        status='Resolved' if resolved else ('Incomplete' if any(m.loc[x].status=='Incomplete' for x in leaves) and not any(m.loc[x].status=='Uncertain outcome' for x in leaves) and not outcomes & {'Uncertain outcome','Membership changed'} else 'Uncertain outcome')
        if a.kind=='Individual meeting':
            if not patterns and resolved: patterns.add('Passing')
            outcome=';'.join(sorted(patterns)) or status
        else:
            outcome='Join' if 'Join' in outcomes else 'Empty collision' if 'Empty collision' in outcomes and resolved else 'No collision' if not len(cs) and resolved else status
        chains.append(dict(root_id=root,kind=a.kind,episodes=';'.join(map(str,sorted(path))),start_frame=a.start_frame,end_frame=max(m.loc[x].end_frame for x in path),status=status,outcome=outcome))
        for x in sorted(path): membership.append(dict(root_id=root,meeting_id=x,attribution='Exclusive' if x in own else 'Shared or category changed'))
        for x in sorted(shared): audit.append(dict(root_id=root,meeting_id=x,reason='Shared ancestry' if len(ancestors[x])>1 else 'Category changed'))
    ch=pd.DataFrame(chains,columns=['root_id','kind','episodes','start_frame','end_frame','status','outcome'])
    for kind in ['Individual meeting','Aggregate meeting']:
        sub=ch[ch.kind==kind]; valid=sub[sub.status=='Resolved']; denom=len(valid)
        def add(label,ids,count):
            hits=len(set(ids)&set(valid.root_id)); stats.append(dict(kind=kind,pattern=label,count=count,resolved_meetings=hits,denominator=denom,percent=100*hits/denom if denom else None))
        if kind=='Individual meeting':
            for p in ['Passing','Avoidance','Directed movement','Collision']:
                # Пустая маска должна иметь логический тип, иначе pandas выбирает столбцы.
                mask=sub.outcome.str.split(';').apply(lambda x:p in x).astype(bool)
                ids=sub.loc[mask,'root_id']
                q=rr[rr.pattern==p]
                count=len(q) if p in ['Avoidance','Directed movement'] else len(ids) if p=='Passing' else int((c.kind=='Individual collision').sum())
                add(p,ids,count)
                if p in ['Avoidance','Directed movement']:
                    for o in ['With collision','Without collision','Uncertain outcome']:
                        z=q[q.outcome==o]; hits={a for x in z.meeting_id for a in ancestors[x] if ancestors[x]=={a} and m.loc[x].kind==m.loc[a].kind}; add(p+' / '+o,hits,len(z))
        else:
            for p in ['No collision','Empty collision','Join']:
                ids=sub[sub.outcome==p].root_id; add(p,ids,len(ids))
    ch.to_csv(folder/'meeting_chains.csv',index=False); pd.DataFrame(membership,columns=['root_id','meeting_id','attribution']).to_csv(folder/'chain_membership.csv',index=False); rr.to_csv(folder/'chain_reactions.csv',index=False); pd.DataFrame(stats,columns=['kind','pattern','count','resolved_meetings','denominator','percent']).to_csv(folder/'patterns_summary.csv',index=False); pd.DataFrame(audit,columns=['root_id','meeting_id','reason']).to_csv(folder/'attribution_audit.csv',index=False)
    assert len(rr)==len(r) and len(ch)==len(roots)
    print(folder.name,len(ch),len(rr),len(audit),ch.groupby(['kind','status']).size().to_dict(),rr.outcome.value_counts().to_dict())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');run(p.parse_args().folder)
