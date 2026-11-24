"""Группировка кандидатов EXTRA для проверки без изменения численности."""
import csv
import json
from pathlib import Path
from collections import defaultdict


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run(folder, min_frames=60, near_radius_px=65, max_gap_frames=80):
    folder = Path(folder)
    prefix = folder.name
    def path(s):
        return folder / (prefix + '_' + s)
    anchors = read(path('extra_id_candidates.csv'))
    links = read(path('extra_fragment_links.csv'))
    persistent = read(path('persistent_extras.csv'))
    info = {}
    by_extra = defaultdict(list)
    for r in anchors:
        e = r['extra']
        info[e] = (int(r['start_frame']), int(r['end_frame']), int(r['detections']))
        if float(r['distance_px']) <= near_radius_px:
            by_extra[e].append(r)
    for r in persistent:
        e = r['extra_track']
        info[e] = (int(r['first_frame']), int(r['last_frame']), int(r['detections']))
    # Связи группируют задачи проверки, а не устанавливают идентичность.
    graph = defaultdict(set)
    for r in links:
        a,b = r['from_extra'],r['to_extra']
        if a in info and b in info and int(r['gap_frames']) <= max_gap_frames and float(r['distance_px']) <= near_radius_px:
            graph[a].add(b); graph[b].add(a)
    seen = set(); groups = []; output = []
    for e in sorted(info, key=lambda x: (info[x][0], x)):
        if e in seen: continue
        stack=[e]; members=[]
        while stack:
            a=stack.pop()
            if a in seen: continue
            seen.add(a); members.append(a); stack.extend(sorted(graph[a]-seen))
        if not any(info[a][2]>=min_frames for a in members): continue
        members.sort(key=lambda x:(info[x][0],x))
        gid=f'P{len(groups)+1:03d}'
        groups.append(dict(review_group=gid, fragments=';'.join(members), start_frame=min(info[a][0] for a in members), end_frame=max(info[a][1] for a in members), fragment_count=len(members), status='review_required'))
        for a in members:
            f0,f1,n=info[a]
            choices=sorted(by_extra[a],key=lambda r:float(r['distance_px']))
            lost=[r for r in choices if int(r['last_id_frame'])<f0 and (not r['next_id_frame'] or int(r['next_id_frame'])>f0)]
            best=lost[0] if lost else None
            near=choices[0] if choices else None
            output.append(dict(candidate=a,start_frame=f0,end_frame=f1,detections=n,nearest_lost_id=best['candidate_id'] if best else '',distance_px=best['distance_px'] if best else '',possible_ids=len(lost),nearest_id=near['candidate_id'] if near else '',nearest_distance_px=near['distance_px'] if near else '',nearby_ids=';'.join(r['candidate_id'] for r in choices),review_group=gid,status='review_required',biological_count_change=0,note='Proximity and fragment links are not identity or confirmed departure'))
    fields=['candidate','start_frame','end_frame','detections','nearest_lost_id','distance_px','possible_ids','nearest_id','nearest_distance_px','nearby_ids','review_group','status','biological_count_change','note']
    write(path('population_review.csv'),output,fields)
    write(path('population_review_groups.csv'),groups,['review_group','fragments','start_frame','end_frame','fragment_count','status'])
    summary=dict(mode='grouped_conservative_review',candidate_fragments=len(output),review_groups=len(groups),confirmed_transfers=0,automatic_count_changes=0,warning='Review groups are not physical individuals. No automatic count changes.')
    summary['confirmed_transfers'] = apply_transfers(folder, info)
    path('population_review_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def apply_transfers(folder, info):
    """Подтверждённые пользователем события; без выдуманных координат и времени."""
    folder = Path(folder)
    prefix = folder.name
    source = folder / f'{prefix}_population_confirmations.json'
    data = json.loads(source.read_text(encoding='utf-8-sig')) if source.exists() else {}
    events = data.get('events', [])
    counts = {}; states = {}; used = set(); rows = []
    for e in events:
        eid = e['event_id']; obj = e['object_id']; agg = e['aggregation_id']
        if eid in used: raise ValueError('Duplicate event: '+eid)
        used.add(eid)
        kind = e['type']; before = int(e['count_before']); after = int(e['count_after'])
        delta = {'departure': -1, 'join': 1}[kind]
        if before < 2 or after < 2 or after-before != delta:
            raise ValueError('Invalid aggregate counts (pair dissolution needs separate handling): '+eid)
        fragments = e.get('fragments', [])
        if not fragments or any(x not in info for x in fragments): raise ValueError('Unknown or empty fragments: '+eid)
        if counts.get(agg, before) != before: raise ValueError('Inconsistent aggregate count: '+eid)
        expected = agg if delta == -1 else 'single'
        if states.get(obj, expected) != expected: raise ValueError('Inconsistent object state: '+eid)
        first = e.get('first_frame'); confirmed = e.get('confirmation_frame')
        if e.get('five_min_confirmed') is not True or not isinstance(first,int) or not isinstance(confirmed,int) or confirmed-first < 60:
            raise ValueError('Five minute event confirmation required: '+eid)
        if rows and first < rows[-1]['first_frame']: raise ValueError('Events must be chronological')
        counts[agg] = after; states[obj] = 'single' if delta == -1 else agg
        rows.append(dict(event_id=eid,object_id=obj,aggregation_id=agg,type=kind,count_before=before,count_after=after,aggregate_delta=delta,single_delta=-delta,first_frame=first,confirmation_frame=confirmed,fragments=';'.join(fragments),status='manual_confirmed'))
    write(folder/f'{prefix}_population_transfers.csv',rows,['event_id','object_id','aggregation_id','type','count_before','count_after','aggregate_delta','single_delta','first_frame','confirmation_frame','fragments','status'])
    return len(rows)
