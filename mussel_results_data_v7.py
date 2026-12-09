"""Расчёт сводок по сохранённой истории, без изменения треков."""
import json
from pathlib import Path
import pandas as pd

def load_results(folder):
    folder=Path(folder)
    s=json.loads((folder/'summary.json').read_text(encoding='utf-8-sig'))
    t=pd.read_csv(folder/'lifecycle/timeline.csv'); e=pd.read_csv(folder/'lifecycle/events.csv').fillna('')
    t['permanent']=t.permanent.astype(str).str.lower().eq('true')
    g=t.groupby('aggregate_id'); permanent=g.permanent.any(); sizes=g['size'].mean()
    dissolved=set(e.loc[e.event=='dissolve','parents'])
    rows=[('Population size',s['expected_population']),('Total aggregates formed',s['formation']),('Final aggregates',s['final']),('Temporary aggregates',s['formation']),('Dissolved temporary aggregates',sum(not permanent.get(x,False) for x in dissolved)),('Permanent aggregates',int(permanent.sum())),('Dissolved permanent aggregates',sum(bool(permanent.get(x,False)) for x in dissolved)),('Mean aggregate size',round(sizes.mean(),4) if len(sizes) else 'N/A')]
    # Не выдаём отсутствующие измерения за нулевые значения.
    for label in ['Total collisions','Aggregation-forming collisions','Non-aggregating collisions','Collisions with aggregates']: rows.append((label,'Not calculated'))
    rows.extend([('Aggregate merges',s.get('merge',0)),('Aggregate splits',s.get('split',0))])
    path=folder/'patterns/collision_summary.csv'
    if path.exists():
        cs=pd.read_csv(path).set_index(['kind','indicator'])['count']
        values=[cs.get(('All collisions','Total'),0),cs.get(('All collisions','Aggregate formation'),0)+cs.get(('All collisions','Join'),0),cs.get(('All collisions','Empty collision'),0),cs.get(('Aggregate collision','Total'),0)]
        rows=[(k,values[['Total collisions','Aggregation-forming collisions','Non-aggregating collisions','Collisions with aggregates'].index(k)] if k in ['Total collisions','Aggregation-forming collisions','Non-aggregating collisions','Collisions with aggregates'] else v) for k,v in rows]
    idx=pd.RangeIndex(s['frames'],name='frame'); p=pd.DataFrame(index=idx)
    p['Total aggregates']=g.size().sum()*0+t.groupby('frame').size().reindex(idx,fill_value=0)
    p['Permanent aggregates']=t[t.permanent].groupby('frame').size().reindex(idx,fill_value=0)
    p['Temporary aggregates']=p['Total aggregates']-p['Permanent aggregates']
    p['Aggregated (%)']=100*t.groupby('frame')['size'].sum().reindex(idx,fill_value=0)/s['expected_population']; p['Solitary (%)']=100-p['Aggregated (%)']
    for size in sorted(t['size'].unique()): p[f'N={size}']=t[t['size']==size].groupby('frame').size().reindex(idx,fill_value=0)
    p.insert(0,'Time (h)',idx*s['seconds_per_frame']/3600)
    return s,t,e,p,pd.DataFrame(rows,columns=['Metric','Value'])
