"""Консервативная коррекция: только полностью наблюдаемые короткие пропуски."""
import argparse, csv, json, math, os, statistics
from collections import defaultdict
from pathlib import Path
from mussel_motion_qc_v1 import run as motion_qc


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def dist(a,b):
    return math.hypot(float(a['center_x_px'])-float(b['center_x_px']), float(a['center_y_px'])-float(b['center_y_px']))


def run(folder):
    folder=Path(folder); prefix=folder.name
    raw=folder/f'{prefix}_raw.csv'
    if not raw.exists(): raw=folder/f'{prefix} tracks.csv'
    extra=folder/f'{prefix} extra_detections.csv'
    if not extra.exists(): extra=folder/f'{prefix}_extra_detections.csv'
    rows=read(raw); extras=read(extra)
    if not rows: raise ValueError('Empty tracks')
    by_id=defaultdict(list); by_frame=defaultdict(list); ef=defaultdict(list)
    keys=set()
    for r in rows:
        f=int(r['frame']); tid=int(r['track_id'])
        if (f,tid) in keys: raise ValueError('Duplicate raw track ID in frame')
        keys.add((f,tid)); by_id[tid].append(r); by_frame[f].append(r)
        r['id_source']='original'; r['recovery_confidence']=''
    for i,r in enumerate(extras): ef[int(r['frame'])].append((i,r))
    # Порог консервативный, технический, не биологический критерий движения.
    proposals=[]
    for tid,seq in by_id.items():
        seq.sort(key=lambda r:int(r['frame']))
        for a,b in zip(seq,seq[1:]):
            f0,f1=int(a['frame']),int(b['frame']); gap=f1-f0-1
            if not 1<=gap<=12 or dist(a,b)>3*(gap+1): continue
            chain=[]; prev=a
            for f in range(f0+1,f1):
                opts=[(i,r) for i,r in ef[f] if dist(prev,r)<=3 and dist(r,b)<=3*(f1-f) and not any(dist(r,q)<5 for q in by_frame[f])]
                if len(opts)!=1: break
                i,r=opts[0]; chain.append((i,r)); prev=r
            if len(chain)==gap and dist(prev,b)<=3: proposals.append((tid,f0,f1,chain))
    usage=defaultdict(int)
    for _,_,_,chain in proposals:
        for i,_ in chain: usage[i]+=1
    recovered=[]; log=[]; used=set()
    for tid,f0,f1,chain in proposals:
        if any(usage[i]!=1 for i,_ in chain): continue
        for i,r in chain:
            new=dict(r,track_id=str(tid),assignment='recovered',gap_frames='0',id_source='recovered',recovery_confidence='conservative_short_gap')
            recovered.append(new); used.add(i)
        log.append(dict(track_id=tid,first_frame=f0+1,last_frame=f1-1,recovered_detections=len(chain)))
    edited=sorted(rows+recovered,key=lambda r:(int(r['frame']),int(r['track_id'])))
    write(folder/f'{prefix}_edt.csv',edited,list(rows[0]))
    write(folder/f'{prefix}_recovery_log.csv',log,['track_id','first_frame','last_frame','recovered_detections'])
    # Все неиспользованные EXTRA сохраняются для будущего анализа событий.
    write(folder/f'{prefix}_unassigned_extras.csv',[r for i,r in enumerate(extras) if i not in used],list(extras[0]) if extras else ['frame','experimental_time_s','center_x_px','center_y_px','confidence','area_px2'])
    qc=motion_qc(folder)
    result=dict(version=9,original_rows=len(rows),extra_rows=len(extras),recovered_rows=len(recovered),accepted_recoveries=len(log),unassigned_extras=len(extras)-len(used),motion_qc=qc)
    tmp=folder/f'{prefix}_postprocessing_summary.json.tmp'; tmp.write_text(json.dumps(result,indent=2),encoding='utf-8'); os.replace(tmp,folder/f'{prefix}_postprocessing_summary.json')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('folder'); print(json.dumps(run(p.parse_args().folder),indent=2))
