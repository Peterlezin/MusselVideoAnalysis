"""Первый автономный прототип анализа встреч и реакций."""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

def episodes(d, start, eligible, dt, limit, end_limit, hold, gap=300, resume=None):
    # Начало только после наблюдаемого выхода за порог.
    if not np.any(eligible): return
    armed=False; s=None; far=None; missing=None
    for f in range(int(np.argmax(eligible)), int(np.flatnonzero(eligible)[-1])+2 if eligible[-1]==False and np.any(eligible) else len(d)):
        x=d[f]
        if not eligible[f]:
            if s is not None: yield s,f,'Membership changed'
            s=far=missing=None; armed=False; continue
        if not np.isfinite(x):
            far=None
            if missing is None: missing=f
            if s is not None and (f-missing+1)*dt>gap:
                yield s,missing,'Uncertain outcome'; s=None; armed=False
            continue
        missing=None
        if s is None:
            if resume is not None and f in resume and x<=limit: s=f; armed=False
            elif x>limit: armed=True
            elif armed:
                if start[f]: s=f
                armed=False
        elif x>end_limit:
            if far is None: far=f
            if (f-far)*dt>=hold:
                yield s,far,'Completed'; s=far=None; armed=True
        else: far=None
    if s is not None: yield s,len(d)-1,'Incomplete'

def collisions(d, slow, s,e,dt,L, eligible):
    # Один пропущенный кадр допустим только между наблюдениями контакта.
    if not np.any(eligible): return
    a=None; confirmed=False; far=None; miss=None; holes=0
    for f in range(max(s,int(np.argmax(eligible))),min(e+1,int(np.flatnonzero(eligible)[-1])+2)):
        x=d[f]
        if not eligible[f]:
            if confirmed: yield a,f,'Membership changed'
            a=far=miss=None; confirmed=False; holes=0; continue
        if not np.isfinite(x):
            far=None
            if miss is None: miss=f
            if not confirmed:
                holes+=1
                if holes>1: a=None
            elif (f-miss+1)*dt>300:
                yield a,miss,'Uncertain outcome'; a=None; confirmed=False
            continue
        miss=None
        if a is None:
            if x<=L and slow[f]: a=f; holes=0
        elif not confirmed:
            if x>L: a=None
            elif (f-a)*dt>=20: confirmed=True
        elif x>L+2:
            if far is None: far=f
            if (f-far)*dt>=20:
                yield a,far,'Empty collision'; a=far=None; confirmed=False
        else: far=None
    if confirmed: yield a,e,'Incomplete'

MEETING_SPEED_MM_MIN = 1.0

def run(source,lifecycle,out,sx,sy,dt,L,count):
    r=pd.read_csv(source); n=int(r.frame.max())+1; xy=np.full((n,count,2),np.nan)
    xy[r.frame,r.track_id-1]=r[['center_x_px','center_y_px']].values*[sx,sy]
    t=pd.read_csv(Path(lifecycle)/'timeline.csv'); ev=pd.read_csv(Path(lifecycle)/'events.csv').fillna('')
    owner=np.zeros((n,count),int); groups={g:i+1 for i,g in enumerate(t.aggregate_id.unique())}; reverse={v:k for k,v in groups.items()}
    for z in t.itertuples(): owner[z.frame,[int(i)-1 for i in str(z.members).split(';')]]=groups[z.aggregate_id]
    w=max(1,round(60/dt)); v=np.full_like(xy,np.nan); v[w:]=xy[w:]-xy[:-w]; speed=np.linalg.norm(v,axis=2)*60/(w*dt)
    future=np.full_like(v,np.nan); future[:-w]=v[w:]; fs=np.linalg.norm(future,axis=2)*60/(w*dt)
    meetings=[]; contacts=[]; reactions=[]; links=[]; streams={}; continuations=[]
    for z in ev.itertuples():
        if z.event=='formation':
            q=t[(t.frame==z.confirmed_frame)&(t.aggregate_id==z.children)]
            if len(q): links.append((z.onset_frame,z.confirmed_frame,tuple(sorted(int(i)-1 for i in q.iloc[0].members.split(';'))),0,'Aggregate formation'))
        elif z.event=='join': links.append((z.onset_frame,z.confirmed_frame,(int(z.notes)-1,),groups.get(z.parents,-1),'Join'))
    def process(d,eligible,moving,slow,a,b,g,resume=None):
        key=(a,b,g)
        if not np.any(eligible & np.isfinite(d) & (d<=2*L)): return
        if resume is None: streams[key]=(d,eligible,moving,slow)
        local=[]
        # Коллизии ищем независимо от встреч.
        for c,h,o in ([] if resume is not None else collisions(d,slow,0,n-1,dt,L,eligible)):
            rec=dict(meeting_id='',id_a=a+1,id_b=b+1 if not g else '',aggregate_id=reverse.get(g,''),start_frame=c,end_frame=h,outcome=o,source='Trajectory')
            local.append(rec); contacts.append(rec)
        if resume is not None: local=[c for c in contacts if c["id_a"]==a+1 and (c["aggregate_id"]==reverse[g] if g else c["id_b"]==b+1)]
        for s,e,status in episodes(d,moving,eligible,dt,2*L,2*L,300,resume=resume):
            if resume is not None and s not in resume: continue
            mid=len(meetings)+1; cs=[]; rs=[]
            cs=[c for c in local if s<=c['start_frame']<=e]
            for c in cs: c['meeting_id']=mid
            if not g:
                for i,j in [(a,b),(b,a)]:
                    p=v[s:e+1,i]; q=future[s:e+1,i]; target=xy[s:e+1,j]-xy[s:e+1,i]
                    def angle(x,y):
                        with np.errstate(invalid='ignore',divide='ignore'):
                            return np.degrees(np.arccos(np.clip(np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)),-1,1)))
                    turn=angle(p,q); before=angle(p,target); after=angle(q,target)
                    valid=(speed[s:e+1,i]>=6)&(fs[s:e+1,i]>=6)&(d[s:e+1]<=2*L)&(np.arange(s,e+1)+w<=e)
                    for name,mask in [('Avoidance',(turn>=45)&(after>before)),('Directed movement',(turn>30)&(after<before)&(after<=45))]:
                        mask=mask&valid
                        for k in np.flatnonzero(mask&~np.r_[False,mask[:-1]]):
                            f=s+int(k); outcome='With collision' if any(c['start_frame']>=f for c in cs) else 'Without collision' if status=='Completed' else 'Uncertain outcome'
                            rs.append(dict(meeting_id=mid,frame=f,individual=i+1,pattern=name,outcome=outcome))
            outcome='Passing' if not g and not cs and not rs and status=='Completed' else 'No collision' if g and not cs and status=='Completed' else status
            if g and cs: outcome='Join' if any(c['outcome']=='Join' for c in cs) else 'Empty collision' if all(c['outcome']=='Empty collision' for c in cs) else status
            meetings.append(dict(meeting_id=mid,kind='Aggregate meeting' if g else 'Individual meeting',id_a=a+1,id_b=b+1 if not g else '',aggregate_id=reverse.get(g,''),start_frame=s,end_frame=e,duration_s=(e-s)*dt,min_distance_mm=float(np.nanmin(d[s:e+1])),status=status,outcome=outcome,origin="Continuation" if resume is not None else "Observed",parent_meeting_id=resume[s] if resume is not None else "")); reactions.extend(rs)
    for a in range(count):
        for b in range(a+1,count):
            d=np.linalg.norm(xy[:,a]-xy[:,b],axis=1); process(d,(owner[:,a]==0)&(owner[:,b]==0),(speed[:,a]>=MEETING_SPEED_MM_MIN)|(speed[:,b]>=MEETING_SPEED_MM_MIN),(speed[:,a]<6)&(speed[:,b]<6),a,b,0)
        distances=np.linalg.norm(xy-xy[:,a:a+1,:],axis=2); distances[:,a]=np.nan
        for g in reverse:
            ds=np.where(owner==g,distances,np.nan)
            d=np.min(np.where(np.isfinite(ds),ds,np.inf),axis=1); nearest=np.argmin(np.where(np.isfinite(ds),ds,np.inf),axis=1); d[~np.isfinite(d)]=np.nan
            # Не подтверждаем удаление, если часть друзы не видна.
            hidden=np.any((owner==g)&~np.isfinite(ds),axis=1); d[hidden&(d>2*L)]=np.nan
            process(d,(owner[:,a]==0)&np.any(owner==g,axis=1),speed[:,a]>=MEETING_SPEED_MM_MIN,(speed[:,a]<6)&(speed[np.arange(n),nearest]<6),a,0,g)
    # При смене членства продолжаем наблюдаемое взаимодействие, не создавая новую независимую встречу.
    # При неоднозначном переходе сохраняем технический статус и журнал кандидатов.
    queue=list(meetings); seen=set()
    for m in queue:
        if m['status']!='Membership changed': continue
        f=m['end_frame']; a=m['id_a']-1
        oldg=groups.get(m['aggregate_id'],0)
        oldb=[i for i in range(count) if owner[f-1,i]==oldg] if oldg else [m['id_b']-1]
        candidates=set()
        for b in oldb:
            ga,gb=owner[f,a],owner[f,b]
            if ga==gb and ga: continue
            if not ga and not gb: candidates.add((min(a,b),max(a,b),0))
            elif not ga: candidates.add((a,0,gb))
            elif not gb: candidates.add((b,0,ga))
        valid=[k for k in candidates if k in streams and streams[k][1][f] and np.isfinite(streams[k][0][f]) and streams[k][0][f]<=2*L]
        rec=dict(parent_meeting_id=m['meeting_id'],frame=f,candidates=len(valid),child_meeting_id='',status='No observed continuation')
        for k in sorted(valid):
            rec=dict(parent_meeting_id=m['meeting_id'],frame=f,candidates=len(valid),child_meeting_id='',status='No observed continuation')
            token=(k,f)
            existing=[z for z in meetings if (z['id_a']-1,(0 if z['aggregate_id'] else z['id_b']-1),groups.get(z['aggregate_id'],0))==k and z['start_frame']<=f<z['end_frame']]
            if existing: rec.update(child_meeting_id=existing[0]['meeting_id'],status='Existing meeting')
            elif token not in seen:
                seen.add(token); before=len(meetings); process(*streams[k],*k,resume={f:m['meeting_id']})
                if len(meetings)>before:
                    child=meetings[-1]; queue.append(child); rec.update(child_meeting_id=child['meeting_id'],status='Continued')
            continuations.append(rec)
        if not valid: continuations.append(rec)
    # Опорные события жизненного цикла: сопоставляем по участникам и времени.
    diagnostics=[]
    used=set()
    for onset,confirm,ids,g,outcome in links:
        candidates=[m for m in meetings if m['id_a']==ids[0]+1 and (m['aggregate_id']==reverse.get(g,'') if g else m['id_b']==ids[1]+1) and m['start_frame']<=onset<=m['end_frame']]
        m=max(candidates,key=lambda m:m['start_frame']) if candidates else None
        matches=[c for c in contacts if c['id_a']==ids[0]+1 and (c['aggregate_id']==reverse.get(g,'') if g else c['id_b']==ids[1]+1) and c['start_frame']<=onset<=c['end_frame'] and id(c) not in used]
        if matches:
            c=max(matches,key=lambda c:c['start_frame']); c['outcome']=outcome; c['end_frame']=max(c['end_frame'],confirm); used.add(id(c)); method='Matched'
        else:
            c=dict(meeting_id=m['meeting_id'] if m else '',id_a=ids[0]+1,id_b=ids[1]+1 if not g else '',aggregate_id=reverse.get(g,''),start_frame=onset,end_frame=confirm,outcome=outcome,source='Lifecycle only'); contacts.append(c); used.add(id(c)); method='Lifecycle only'
        if m:
            m['outcome']=outcome
            for r in reactions:
                if r['meeting_id']==m['meeting_id'] and r['frame']<=onset: r['outcome']='With collision'
        diagnostics.append(dict(onset_frame=onset,confirmed_frame=confirm,individuals=';'.join(str(i+1) for i in ids),aggregate_id=reverse.get(g,''),outcome=outcome,meeting_id=c['meeting_id'],method=method))
    # Сопоставление исходов реакций после привязки опорных событий.
    for m in meetings:
        cs=[c for c in contacts if c['meeting_id']==m['meeting_id']]
        rs=[r for r in reactions if r['meeting_id']==m['meeting_id']]
        for r in rs:
            r['outcome']='With collision' if any(c['start_frame']>=r['frame'] for c in cs) else 'Without collision' if m['status']=='Completed' else 'Uncertain outcome'
        if cs:
            outcomes={c['outcome'] for c in cs}
            m['outcome']=next((o for o in ['Join','Aggregate formation','Uncertain outcome','Membership changed','Incomplete','Empty collision'] if o in outcomes),m['status'])
        elif m['status']=='Completed': m['outcome']='No collision' if m['kind']=='Aggregate meeting' else 'Passing' if not rs else 'Completed'
    out=Path(out); out.mkdir(exist_ok=False,parents=True)
    m=pd.DataFrame(meetings,columns='meeting_id kind id_a id_b aggregate_id start_frame end_frame duration_s min_distance_mm status outcome origin parent_meeting_id'.split()); c=pd.DataFrame(contacts,columns='meeting_id id_a id_b aggregate_id start_frame end_frame outcome source'.split()); p=pd.DataFrame(reactions,columns='meeting_id frame individual pattern outcome'.split())
    for name,df in [('meetings',m),('collisions',c),('reactions',p)]: df.to_csv(out/f'{name}.csv',index=False)
    pd.DataFrame(continuations,columns=['parent_meeting_id','frame','candidates','child_meeting_id','status']).to_csv(out/'continuations.csv',index=False)
    pd.DataFrame(diagnostics,columns=['onset_frame','confirmed_frame','individuals','aggregate_id','outcome','meeting_id','method']).to_csv(out/'reconciliation.csv',index=False)
    print(m.groupby(['kind','outcome']).size()); print(c.outcome.value_counts()); print(p.pattern.value_counts())
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('lifecycle'); p.add_argument('out');
    for k in ['sx','sy','dt','L']: p.add_argument('--'+k,type=float,required=True)
    p.add_argument('--count',type=int,required=True); a=p.parse_args(); run(**vars(a))
