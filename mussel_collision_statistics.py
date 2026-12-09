"""Раздельный учёт коллизий и встреч; исходные журналы не изменяются."""
import argparse
from pathlib import Path
import pandas as pd

def run(folder):
    folder=Path(folder)
    c=pd.read_csv(folder/'collisions.csv')
    c.insert(0,'collision_id',range(1,len(c)+1))
    c['kind']=c.aggregate_id.notna().map({True:'Aggregate collision',False:'Individual collision'})
    c['duplicate_of']=pd.Series(pd.NA,index=c.index,dtype='Int64')
    # Только однозначные перекрывающиеся записи с одинаковыми участниками
    # и одинаковым кадром окончания. Не объединяем раздельные контакты.
    for i,z in c[c.outcome=='Membership changed'].iterrows():
        q=c[(c.outcome.isin(['Join','Aggregate formation']))&(c.source=='Lifecycle only')&(c.id_a==z.id_a)&((c.aggregate_id==z.aggregate_id)|(c.aggregate_id.isna() & pd.isna(z.aggregate_id) & (c.id_b==z.id_b)))&(c.end_frame==z.end_frame)&(c.start_frame<=z.end_frame)&(c.end_frame>=z.start_frame)]
        if len(q)==1: c.loc[i,'duplicate_of']=int(q.iloc[0].collision_id)
    valid=c[c.duplicate_of.isna()]
    rows=[]
    for kind in ['All collisions','Individual collision','Aggregate collision']:
        q=valid if kind=='All collisions' else valid[valid.kind==kind]
        resolved=q.outcome.isin(['Empty collision','Aggregate formation','Join'])
        for label,count in [('Total',len(q)),('Resolved',int(resolved.sum())),('Unresolved',int((~resolved).sum())),('Without meeting',int(q.meeting_id.isna().sum())),('Lifecycle only',int((q.source=='Lifecycle only').sum()))]+[(o,int((q.outcome==o).sum())) for o in ['Empty collision','Aggregate formation','Join','Membership changed','Uncertain outcome','Incomplete']]:
            rows.append(dict(kind=kind,indicator=label,count=count))
    c.to_csv(folder/'collision_audit.csv',index=False)
    pd.DataFrame(rows).to_csv(folder/'collision_summary.csv',index=False)
    assert len(valid)==len(c)-c.duplicate_of.notna().sum()
    print(folder.name,'raw',len(c),'duplicates',c.duplicate_of.notna().sum(),'unique',len(valid),'unlinked',valid.meeting_id.isna().sum(),valid.groupby(['kind','outcome']).size().to_dict())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');run(p.parse_args().folder)
