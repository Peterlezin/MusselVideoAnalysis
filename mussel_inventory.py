# -*- coding: utf-8 -*-
"""Инвентаризация сохранённых результатов. Исходные файлы не изменяются."""
import argparse, csv, json, math, re
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

SERIES = (5,10,15,20,30,40,50)
HEAD = ['Series','Point','Population','Frames','Duration (min)','Duration (h)','Total aggregates formed','Final aggregates','Aggregated individuals','Aggregated (%)','Raw matched (%)','Raw missing','Extra detections','Complete frames (%)','Accepted recoveries','Edited coverage (%)','Worst individual coverage (%)','Max missing run (frames)','Max missing run (min)','Mean raw confidence','Jumps','Possible swaps','Analysis run','Analysis version','Status','Notes']

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
def inventory(root):
    data=[]; errors=[]; counts=[]
    for s in SERIES:
        base=root/str(s); found=0; ok=0
        if not base.is_dir(): errors.append([s,'','Missing series directory',str(base)])
        for p in sorted((x for x in base.iterdir() if x.is_dir() and re.fullmatch(rf'{s}_\d+',x.name)),key=lambda x:int(x.name.split('_')[1])) if base.is_dir() else []:
            found+=1; r=dict(zip(HEAD,[s,p.name])); issues=[]
            def issue(msg):
                issues.append(str(msg)); errors.append([s,p.name,str(msg),str(p)])
            try:
                m=read_json(p/f'{p.name} metadata.json'); n=int(m['mussel_count']); r['Population']=n
                if n<=0: raise ValueError('Invalid population')
                if n!=s: issue('Population differs from series')
                if m.get('processing_status')!='done': issue('Processing status is not done')
                f=list(rows(p/f'{p.name} frame_summary.csv')); frames=[int(x['frame']) for x in f]; N=len(frames)
                if not N or frames!=list(range(N)): raise ValueError('Frame summary is empty or non-contiguous')
                dt=float(m['profile']['capture_interval_s']) if m['profile']['mode']=='Time-lapse' else None
                r['Frames']=N
                matched=sum(int(x['matched']) for x in f); missing=sum(int(x['missing']) for x in f)
                if matched+missing!=N*n: issue('Raw counts inconsistent')
                r.update({'Raw matched (%)':100*matched/(N*n),'Raw missing':missing,'Extra detections':sum(int(x['extras']) for x in f),'Complete frames (%)':100*sum(int(x['missing'])==0 for x in f)/N})
                runs=sorted((p/'Analysis').glob('*/summary.json'),reverse=True)
                if not runs: issue('No completed analysis summary')
                else:
                    a=read_json(runs[0]); r['Analysis run']=runs[0].parent.name; r['Analysis version']=a['version']
                    if dt is None: dt=float(a['seconds_per_frame'])
                    if int(a['frames'])!=N or int(a['expected_population'])!=n or not math.isclose(float(a['seconds_per_frame']),dt): issue('Analysis and tracking dimensions differ')
                    else:
                        r.update({'Total aggregates formed':a['formation'],'Final aggregates':a['final'],'Aggregated individuals':a['aggregated'],'Aggregated (%)':100*a['aggregated']/n})
                        if not 0<=a['aggregated']<=n: issue('Invalid aggregated population')
                        try:
                            exported={x['Metric']:x['Value'] for x in rows(p/'Results'/'Summary.csv')}
                            for k,v in [('Population size',n),('Total aggregates formed',a['formation']),('Final aggregates',a['final'])]:
                                if float(exported[k])!=v: issue('Export mismatch: '+k)
                        except Exception as e: issue('Export check: '+str(e))
                if dt is not None and dt>0:
                    r['Duration (min)']=(N-1)*dt/60; r['Duration (h)']=(N-1)*dt/3600
                # Считаем реальные пропуски по номерам кадров, включая конец записи.
                seen=[set() for _ in range(n)]; conf=0.; raw=0
                for x in rows(p/f'{p.name}_edt.csv'):
                    i=int(x['track_id'])-1; j=int(x['frame'])
                    if not 0<=i<n or not 0<=j<N or j in seen[i]: raise ValueError('Invalid or duplicate edited frame/ID')
                    if not all(math.isfinite(float(x[k])) for k in ('center_x_px','center_y_px')): continue
                    seen[i].add(j)
                for x in rows(p/f'{p.name}_raw.csv'):
                    conf+=float(x['confidence']); raw+=1
                if raw!=matched: issue('Raw row count differs from matched count')
                total=sum(map(len,seen)); gap=max(max((b-a-1 for a,b in zip(q,q[1:])),default=0) for q in ([-1]+sorted(t)+[N] for t in seen))
                r.update({'Edited coverage (%)':100*total/(N*n),'Worst individual coverage (%)':100*min(map(len,seen))/N,'Max missing run (frames)':gap,'Mean raw confidence':conf/raw if raw else None})
                if dt: r['Max missing run (min)']=gap*dt/60
                post=read_json(p/f'{p.name}_postprocessing_summary.json'); motion=read_json(p/f'{p.name}_motion_summary.json')
                r.update({'Accepted recoveries':post['accepted_recoveries'],'Jumps':motion['jump_count'],'Possible swaps':motion['possible_swaps']})
            except Exception as e: issue(str(e))
            r['Notes']='; '.join(issues); data.append([r.get(k) for k in HEAD]); ok+=not issues
            print(f'{p.name}: '+('CHECK' if issues else 'OK'),flush=True)
        counts.append([s,found,ok,found-ok])
    return data,errors,counts

def write(root,out):
    data,errors,counts=inventory(root); w=Workbook(); w.remove(w.active)
    def sheet(name,headers,records):
        sh=w.create_sheet(name); sh.append(headers)
        for row in records: sh.append(row)
        sh.freeze_panes='C2' if name=='All' or name.isdigit() else 'A2'; sh.auto_filter.ref=sh.dimensions
        for c in sh[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='24465B')
        for i,h in enumerate(headers,1):
            sh.column_dimensions[get_column_letter(i)].width=min(65,max(15,len(h)+3))
            if '(%)' in h or '(min)' in h or '(h)' in h or 'confidence' in h:
                for col in sh.iter_cols(min_col=i,max_col=i,min_row=2):
                    for c in col: c.number_format='0.0000' if 'confidence' in h else '0.00'
    sheet('All',HEAD,data)
    for s in SERIES: sheet(str(s),HEAD,[r for r in data if r[0]==s])
    sheet('Errors',['Series','Point','Issue','Path'],errors)
    sheet('Series counts',['Series','Found','Read without warnings','Check'],counts)
    out.parent.mkdir(parents=True,exist_ok=True); w.save(out); print(f'Saved: {out}')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',nargs='?',default=r'D:\Movement Analysis'); p.add_argument('--output'); a=p.parse_args(); root=Path(a.root)
    if not root.is_dir(): p.error('Root directory not found')
    write(root,Path(a.output) if a.output else root/'Inventory.xlsx')
