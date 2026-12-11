"""Запуск проверенного Analysis отдельно от интерфейса и трекера."""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from mussel_analysis_lifecycle import run as lifecycle

def run(folder, out, rw, rh, source=None, diagnostics=False):
    folder, out = Path(folder), Path(out)
    meta=json.loads((folder/f'{folder.name} metadata.json').read_text(encoding='utf-8-sig'))
    p=meta['profile']; L=float(p['mean_shell_length_mm']); count=int(meta['mussel_count'])
    source=Path(source) if source else folder/f'{folder.name}_edt.csv'
    r=pd.read_csv(source)
    if r.empty or r.duplicated(['frame','track_id']).any(): raise ValueError('Empty tracks or duplicate frame/ID')
    if r.frame.min()<0 or r.track_id.min()<1 or r.track_id.max()>count: raise ValueError('Invalid frame or track ID')
    dt=float(p['capture_interval_s']) if p['mode']=='Time-lapse' else float(r.groupby('frame').experimental_time_s.first().diff().dropna().median())
    sx=float(p['aquarium_width_mm'])/rw; sy=float(p['aquarium_height_mm'])/rh
    if not all(math.isfinite(x) and x>0 for x in [dt,L,sx,sy]): raise ValueError('Invalid calibration')
    n=int(r.frame.max())+1; xy=np.full((n,count,2),np.nan)
    xy[r.frame,r.track_id-1]=r[['center_x_px','center_y_px']].values*[sx,sy]
    w=max(1,round(60/dt)); hold=math.ceil(300/dt); speed=np.full((n,count),np.nan)
    if w<n: speed[w:]=np.linalg.norm(xy[w:]-xy[:-w],axis=2)*60/(w*dt)
    out.mkdir(parents=True,exist_ok=False)
    seeds=[]
    print('Finding pair candidates...',flush=True)
    for a in range(count):
        for b in range(a+1,count):
            d=np.linalg.norm(xy[:,a]-xy[:,b],axis=1); near=d<=L; missing=~np.isfinite(d); slow=(speed[:,a]<6)&(speed[:,b]<6)
            approach=np.isfinite(d)&(d<=2*L)&np.r_[False,np.diff(d)<0]; active=False; start=None; gap=0; far=0; confirmed=False
            for f in range(n):
                if approach[f]: active=True
                if d[f]>2*L: active=False
                if start is None:
                    if active and near[f] and slow[f]: start=f;gap=0;far=0;confirmed=False
                    continue
                if missing[f]: gap+=1
                else: gap=0
                if not confirmed:
                    if (not missing[f] and not near[f]) or gap>hold: start=None;continue
                    if f-start>=hold and near[f] and near[start:f+1].sum()>=7:
                        seeds.append(dict(id_a=a+1,id_b=b+1,start_frame=start,temporary_candidate_frame=f));confirmed=True
                else:
                    if near[f]:far=0
                    elif not missing[f]:far+=1
                    else:far=0
                    if far>=hold:start=None;active=False
        print(f'Pair search: {a+1}/{count}',flush=True)
    evidence=out/'pair_candidates.csv'; pd.DataFrame(seeds,columns=['id_a','id_b','start_frame','temporary_candidate_frame']).to_csv(evidence,index=False)
    print('Calculating aggregate lifecycle...',flush=True)
    lifecycle(source,evidence,out/'lifecycle',sx,sy,dt,L,L+2)
    e=pd.read_csv(out/'lifecycle/events.csv'); t=pd.read_csv(out/'lifecycle/timeline.csv'); last=t[t.frame==n-1]; c=e.event.value_counts()
    result=dict(version='7.1.1',meeting_speed_mm_min=1,source=str(source),frames=n,expected_population=count,roi_width_px=rw,roi_height_px=rh,mm_per_px_x=sx,mm_per_px_y=sy,seconds_per_frame=dt,collision_mm=L,detach_mm=L+2,meeting_mm=2*L,speed_mm_min=6,hold_s=300,permanent_s=1800,min_observations=7,**{k:int(c.get(k,0)) for k in ['formation','permanent','join','detach','dissolve','merge','split']},final=int(len(last)),aggregated=int(last['size'].sum()),members=last.members.tolist(),limitations=['EXTRA excluded','Complex multi-group splits not implemented','Final counts may include unobserved members'])
    last.to_csv(out/'final_aggregates.csv',index=False)
    from mussel_analysis_patterns_v9 import run as patterns
    from mussel_collision_statistics import run as collisions
    from mussel_patterns_statistics import run as statistics
    print('Calculating behavioral events...',flush=True)
    patterns(source,out/'lifecycle',out/'patterns',sx,sy,dt,L,count)
    collisions(out/'patterns')
    statistics(out/'patterns')
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    from mussel_export_v71 import export
    try:
        export(out,folder/'Results')
    except Exception:
        (out/'summary.json').unlink(missing_ok=True)
        raise
    if not diagnostics:
        for rel in ['pair_candidates.csv','final_aggregates.csv','patterns/reconciliation.csv','patterns/attribution_audit.csv','patterns/chain_membership.csv','patterns/collisions.csv','patterns/reactions.csv']:
            (out/rel).unlink(missing_ok=True)
    print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('out');p.add_argument('--rw',type=float,required=True);p.add_argument('--rh',type=float,required=True);p.add_argument('--source');p.add_argument('--diagnostics',action='store_true');a=p.parse_args();run(a.folder,a.out,a.rw,a.rh,a.source,a.diagnostics)
