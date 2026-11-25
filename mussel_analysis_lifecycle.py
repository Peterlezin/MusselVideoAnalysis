import argparse,csv,json
from pathlib import Path
import numpy as np
from mussel_aggregate_inheritance import Aggregate,merge,split

def run(source,evidence,out,sx,sy,dt=5,L=22,detach_L=22):
    # Состояние скоплений сохраняется при пропусках наблюдения.
    import pandas as pd
    r=pd.read_csv(source); ids=sorted(r.track_id.unique()); ix={v:i for i,v in enumerate(ids)}
    n=int(r.frame.max())+1; xy=np.full((n,len(ids),2),np.nan)
    xy[r.frame.to_numpy(),r.track_id.map(ix).to_numpy()]=r[['center_x_px','center_y_px']].to_numpy()*[sx,sy]
    seeds={}
    for e in csv.DictReader(open(evidence,encoding='utf-8-sig')):
        if e['temporary_candidate_frame']: seeds.setdefault(int(e['temporary_candidate_frame']),[]).append(e)
    groups={}; pending={}; last_seen={}; observations={}; events=[]; timeline=[]; serial=0; hold=int(np.ceil(300/dt))
    def new():
        nonlocal serial
        serial+=1; return f'A{serial:04}'
    def emit(kind,f,onset,old,newids,notes=''):
        events.append(dict(event=kind,onset_frame=onset,confirmed_frame=f,parents=';'.join(old),children=';'.join(newids),notes=notes))
    for f in range(n):
        d=np.linalg.norm(xy[f,:,None,:]-xy[f,None,:,:],axis=-1); visible=np.isfinite(xy[f,:,0]); owner={i:g for g,(a,m) in groups.items() for i in m}
        proposals={}
        for g,(a,m) in groups.items():
            
            parts=[]; left={i for i in m if visible[ix[i]]}
            while left:
                part={left.pop()}; todo=list(part)
                while todo:
                    i=todo.pop(); near={j for j in left if d[ix[i],ix[j]]<=detach_L}; left-=near; part|=near; todo+=list(near)
                parts.append(tuple(sorted(part)))
            if len(parts)>1 and all(visible[ix[i]] for i in m): proposals[('partition',g,tuple(sorted(parts)))]=None
            elif len(parts)>1:
                # Уход видимой одиночной особи от наблюдаемого ядра.
                # Невидимые участники остаются в составе; координаты не выдумываем.
                cores=[x for x in parts if len(x)>=2]
                if len(cores)==1:
                    for x in parts:
                        if len(x)==1: proposals[('partial_detach',g,x[0])]=None
            for i in ids:
                if i not in owner and visible[ix[i]] and any(d[ix[i],ix[j]]<=L for j in m): proposals[('join',g,int(i))]=None
        gs=list(groups)
        for k,g in enumerate(gs):
            for h in gs[k+1:]:
                m=groups[g][1]; p=groups[h][1]
                if any(d[ix[i],ix[j]]<=L for i in m for j in p): proposals[('merge',g,h)]=None
        # Пропуск не подтверждает и не опровергает событие.
        for k in list(pending):
            kind,g,p=k
            if g not in groups or (kind=='merge' and p not in groups) or (kind=='join' and p in owner):
                pending.pop(k); continue
            m=groups[g][1]
            if k in proposals: continue
            if kind=='join':
                unknown=not visible[ix[p]] or not all(visible[ix[j]] for j in m)
            elif kind=='merge':
                unknown=not all(visible[ix[j]] for j in m|groups[p][1])
            elif kind=='partial_detach':
                unknown=not visible[ix[p]] or sum(visible[ix[j]] for j in m-{p})<2
            else: unknown=not all(visible[ix[j]] for j in m)
            if not unknown or f-last_seen[k]>hold: pending.pop(k)
        for k in proposals:
            if k not in pending: pending[k]=f; observations[k]=0
            last_seen[k]=f; observations[k]+=1
        used=set()
        # Конкурирующие изменения не подтверждаем произвольно.
        ready=[k for k,v in pending.items() if f-v>=hold and k in proposals and observations[k]>=7]; counts={}
        def resources(k): return {k[1],k[2]} if k[0]=='merge' else {k[1],('individual',k[2])} if k[0]=='join' else {k[1]}
        for k in ready:
            for z in resources(k): counts[z]=counts.get(z,0)+1
        for k in ready:
            if any(counts[z]>1 for z in resources(k)): continue
            kind,g,p=k; onset=pending[k]; a,m=groups[g]
            if kind=='join':
                groups[g]=(Aggregate(g,len(m)+1,a.origin_frame,a.permanent,a.parents),m|{p}); emit(kind,f,onset,[g],[g],str(p))
            elif kind=='merge':
                b,q=groups[p]; t=merge(a,b,new(),onset,f,dt); del groups[g],groups[p]; c=t.children[0]; groups[c.id]=(c,m|q); emit(kind,f,onset,[g,p],[c.id],';'.join(t.notes))
            elif kind=='partial_detach':
                x=m-{p}; groups[g]=(Aggregate(g,len(x),a.origin_frame,a.permanent,a.parents),x); emit('detach',f,onset,[g],[g],f'partial_visibility:{p}')
            elif len(p)==2 or sum(len(x)>=2 for x in p)<=1:
                big=[set(x) for x in p if len(x)>=2]
                if len(big)==2:
                    t=split(a,[len(x) for x in big],[new(),new()],onset,f,dt); del groups[g]
                    for c,x in zip(t.children,big): groups[c.id]=(c,x)
                    emit('split',f,onset,[g],[c.id for c in t.children],';'.join(t.notes))
                elif len(big)==1:
                    x=big[0]; groups[g]=(Aggregate(g,len(x),a.origin_frame,a.permanent,a.parents),x); emit('detach',f,onset,[g],[g],str(sorted(m-x)))
                else: del groups[g]; emit('dissolve',f,onset,[g],[])
            else: continue
            used|=resources(k)
        pending={k:v for k,v in pending.items() if not resources(k)&used}
        occupied=set().union(*(m for a,m in groups.values())) if groups else set()
        for e in seeds.get(f,[]):
            m={int(e['id_a']),int(e['id_b'])}
            if m&occupied: continue
            g=new(); onset=int(e['start_frame']); groups[g]=(Aggregate(g,2,onset),m); occupied|=m; emit('formation',f,onset,[],[g])
        for g,(a,m) in list(groups.items()):
            if not a.permanent and (f-a.origin_frame)*dt>=1800 and any(d[ix[i],ix[j]]<=detach_L for i in m for j in m if i!=j) and not any(k[1]==g and k[0]=='partition' for k in pending):
                a=Aggregate(g,a.size,a.origin_frame,True,a.parents); groups[g]=(a,m); emit('permanent',f,a.origin_frame,[g],[g])
            timeline.append(dict(frame=f,aggregate_id=g,size=len(m),members=';'.join(map(str,sorted(m))),visible=sum(bool(visible[ix[i]]) for i in m),permanent=a.permanent,origin_frame=a.origin_frame))
    out=Path(out); out.mkdir(exist_ok=False,parents=True)
    pd.DataFrame(events,columns=['event','onset_frame','confirmed_frame','parents','children','notes']).to_csv(out/'events.csv',index=False)
    pd.DataFrame(timeline,columns=['frame','aggregate_id','size','members','visible','permanent','origin_frame']).to_csv(out/'timeline.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('evidence'); p.add_argument('out'); p.add_argument('--sx',type=float,required=True); p.add_argument('--sy',type=float,required=True); a=p.parse_args(); run(a.source,a.evidence,a.out,a.sx,a.sy,detach_L=24)
