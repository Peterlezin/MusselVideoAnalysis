"""Автоматический экспорт научных таблиц без зависимости от Qt."""
from pathlib import Path
import pandas as pd
from mussel_results_data_v7 import load_results

def tables(folder):
    folder=Path(folder); s,t,e,p,summary=load_results(folder); path=folder/'patterns'
    extra=[]
    for name,typ in [('meetings','meeting'),('collision_audit','collision'),('chain_reactions','reaction')]:
        df=pd.read_csv(path/f'{name}.csv')
        if typ=='collision': df=df[df.duplicate_of.isna()]
        df=df.copy(); df['record_type']=typ
        df['event']=df['pattern'] if typ=='reaction' else df['kind']
        df['onset_frame']=df['frame'] if typ=='reaction' else df['start_frame']
        df['confirmed_frame']=df['frame'] if typ=='reaction' else df['end_frame']
        extra.append(df)
    e=e.assign(record_type='lifecycle'); e=pd.concat([e,*extra],ignore_index=True).sort_values('onset_frame')
    e['Onset (s)']=e.onset_frame*s['seconds_per_frame']; e['Confirmed / end (s)']=e.confirmed_frame*s['seconds_per_frame']
    parts=[]
    for name in ['patterns_summary','collision_summary','meeting_chains','chain_reactions']:
        d=pd.read_csv(path/f'{name}.csv'); d.insert(0,'record_type',name); parts.append(d)
    return {'Summary':summary,'Population':p.reset_index(),'Aggregates':t.assign(time_s=t.frame*s['seconds_per_frame']),'Events':e,'Patterns':pd.concat(parts,ignore_index=True)}

def export(folder,destination):
    destination=Path(destination); destination.mkdir(parents=True,exist_ok=True)
    data=tables(folder)
    for name,df in data.items(): df.to_csv(destination/f'{name}.csv.tmp',index=False,encoding='utf-8-sig')
    for name in data: (destination/f'{name}.csv.tmp').replace(destination/f'{name}.csv')
