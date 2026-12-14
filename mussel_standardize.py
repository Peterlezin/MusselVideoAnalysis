# -*- coding: utf-8 -*-
"""Усечение сохранённых данных без повторного трекинга."""
import argparse, csv, json, math, re, shutil, tempfile, traceback
from datetime import datetime
from pathlib import Path
from mussel_analysis_run_v71 import run
from mussel_motion_qc_v1 import run as qc

LIMIT=43200
SERIES=(5,10,15,20,30,40,50)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')
def clip(src,dst,end,recovery=False):
    # Сохраняем исходные значения координат и идентификаторов.
    count=0
    with src.open(encoding='utf-8-sig',newline='') as f,dst.open('w',encoding='utf-8-sig',newline='') as g:
        r=csv.DictReader(f); w=csv.DictWriter(g,fieldnames=r.fieldnames); w.writeheader()
        for row in r:
            if recovery:
                a,b=int(row['first_frame']),int(row['last_frame'])
                if a>end: continue
                if b>end:
                    row['last_frame']=end; row['recovered_detections']=end-a+1
            elif int(row['frame'])>end: continue
            w.writerow(row); count+=1
    return count

def inspect(p):
    m=read(p/f'{p.name} metadata.json'); profile=m['profile']
    if profile['mode']!='Time-lapse' or float(profile['capture_interval_s'])!=5: raise ValueError('Expected 5 s time-lapse')
    if m['processing_status']!='done': raise ValueError('Processing not complete')
    with (p/f'{p.name} frame_summary.csv').open(encoding='utf-8-sig',newline='') as f:
        frames=[int(r['frame']) for r in csv.DictReader(f)]
    if not frames or frames!=list(range(len(frames))): raise ValueError('Invalid frame summary')
    return m,len(frames)

def process(p,m,n):
    end=LIMIT//5; name=p.name
    # Временная копия на том же диске; исходный каталог не меняется до проверки.
    work=Path(tempfile.mkdtemp(prefix='.standardize_',dir=p.parent)); stage=work/name; stage.mkdir(); old=work/'original'
    committed=False
    try:
        suffixes=[' tracks.csv',' frame_summary.csv',' extra_detections.csv','_raw.csv','_edt.csv','_unassigned_extras.csv','_recovery_log.csv']
        known={name+s for s in suffixes}|{name+s for s in [' metadata.json','_motion_anomalies.csv','_motion_summary.json','_postprocessing_summary.json']}|{'contours.jsonl','analysis_calibration.json','Analysis','Results'}
        unknown=[x.name for x in p.iterdir() if x.name not in known]
        if unknown: raise ValueError('Unrecognized files; no changes made: '+', '.join(unknown))
        counts={s:clip(p/(name+s),stage/(name+s),end,s=='_recovery_log.csv') for s in suffixes}
        if counts[' frame_summary.csv']!=end+1: raise ValueError('Frame count mismatch')
        with (p/'contours.jsonl').open(encoding='utf-8-sig') as f,(stage/'contours.jsonl').open('w',encoding='utf-8') as g:
            k=0
            for line in f:
                frame=int(json.loads(line)['frame'])
                if frame>end: break
                if frame!=k: raise ValueError('Contour frame sequence mismatch')
                g.write(line); k+=1
            if k!=end+1: raise ValueError('Incomplete contours')
        cal=read(p/'analysis_calibration.json'); shutil.copy2(p/'analysis_calibration.json',stage/'analysis_calibration.json')
        m=dict(m); m.update(import_entire_video=False,duration_s=LIMIT,standardization={'original_frames':n,'retained_frames':end+1,'last_time_s':LIMIT,'date':datetime.now().isoformat()})
        save(stage/f'{name} metadata.json',m)
        motion=qc(stage); post=read(p/f'{name}_postprocessing_summary.json')
        post.update(original_rows=counts['_raw.csv'],extra_rows=counts[' extra_detections.csv'],recovered_rows=counts['_edt.csv']-counts['_raw.csv'],accepted_recoveries=counts['_recovery_log.csv'],unassigned_extras=counts['_unassigned_extras.csv'],motion_qc=motion)
        if post['recovered_rows']<0 or post['recovered_rows']!=post['extra_rows']-post['unassigned_extras']: raise ValueError('Recovery counts inconsistent')
        save(stage/f'{name}_postprocessing_summary.json',post)
        out=stage/'Analysis'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        result=run(stage,out,float(cal['roi_width_px']),float(cal['roi_height_px']))
        if result['frames']!=end+1 or result['version']!='7.1.1': raise ValueError('Analysis frame count or version mismatch')
        for f in ['Summary','Events','Population','Aggregates','Patterns']:
            if not (stage/'Results'/f'{f}.csv').is_file(): raise ValueError('Missing export '+f)
        result['source']=str(p/f'{name}_edt.csv'); save(out/'summary.json',result)
        # Замена каталога с откатом при ошибке второго переименования.
        p.rename(old)
        try: stage.rename(p)
        except BaseException:
            old.rename(p); raise
        committed=True
    finally:
        if committed or not old.exists(): shutil.rmtree(work)
        else: print('RECOVERY REQUIRED: '+str(old),flush=True)

def main():
    a=argparse.ArgumentParser(); a.add_argument('root',nargs='?',default=r'D:\Movement Analysis'); a.add_argument('--yes',action='store_true'); args=a.parse_args(); root=Path(args.root)
    if not root.is_dir(): raise ValueError('Root not found')
    jobs=[]; records=[]
    for s in SERIES:
        base=root/str(s)
        if not base.is_dir(): continue
        if any(base.glob('.standardize_*')): raise ValueError('Unfinished temporary directory in '+str(base))
        for p in sorted(base.iterdir()):
            if not p.is_dir() or not re.fullmatch(rf'{s}_\d+',p.name): continue
            try:
                m,n=inspect(p); seconds=(n-1)*5; action='TRIM' if seconds>LIMIT else 'KEEP'; print(f'{p.name}: {seconds/3600:.3f} h -> {min(seconds,LIMIT)/3600:.3f} h {action}')
                records.append([p.name,seconds,min(seconds,LIMIT),action,''])
                if action=='TRIM': jobs.append((p,m,n,records[-1]))
            except Exception as e: records.append([p.name,'','','ERROR',str(e)]); print(f'{p.name}: ERROR {e}')
    print(f'{len(jobs)} points to trim. Close the main application before continuing.')
    if not args.yes and jobs and input('Type YES to overwrite results: ').strip()!='YES': return
    log=root/('Standardize_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.csv')
    def write_log():
        with log.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['Point','Original seconds','Target seconds','Status','Notes']); w.writerows(records)
    write_log()
    for p,m,n,r in jobs:
        try: process(p,m,n); r[3]='DONE'
        except Exception as e: r[3]='ERROR'; r[4]=str(e); traceback.print_exc()
        finally: write_log()
    print('Log: '+str(log)); print('Done. Run Inventory.bat again.')
    if any(r[3]=='ERROR' for r in records): raise SystemExit(1)
if __name__=='__main__': main()
