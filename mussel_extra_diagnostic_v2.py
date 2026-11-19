"""Диагностика обнаружений EXTRA возле последнего положения потерянного ID.

Никакие исходные файлы не изменяются. Пространственная область фиксирована:
это НЕ доказательство идентичности одной особи на всём интервале.
"""
import argparse
import csv
import math
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median


def load(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description='Diagnose EXTRA detection flicker near a missing ID')
    p.add_argument('experiment_folder', type=Path)
    p.add_argument('--id', type=int, default=2)
    p.add_argument('--radius', type=float, default=100.)
    p.add_argument('--window', type=int, default=500)
    args = p.parse_args()
    folder = args.experiment_folder
    prefix = folder.name
    raw = folder / f'{prefix}_raw.csv'
    if not raw.exists():
        raw = folder / f'{prefix} tracks.csv'
    extras_path = folder / f'{prefix} extra_detections.csv'
    if not raw.exists() or not extras_path.exists():
        raise FileNotFoundError('Missing raw/tracks or extra_detections CSV')
    tracks = load(raw)
    extras = load(extras_path)
    target = [r for r in tracks if int(r['track_id']) == args.id]
    if not target:
        raise ValueError('ID not found')
    target.sort(key=lambda r: int(r['frame']))
    max_frame = max(int(r['frame']) for r in tracks)
    episodes = []
    for before, after in zip(target, target[1:]):
        a, b = int(before['frame'])+1, int(after['frame'])-1
        if b >= a:
            episodes.append((b-a+1, a, b, before))
    a = int(target[-1]['frame'])+1
    if a <= max_frame:
        episodes.append((max_frame-a+1, a, max_frame, target[-1]))
    if not episodes:
        raise ValueError('No missing episodes for ID')
    _, start, end, before = max(episodes)
    cx, cy = float(before['center_x_px']), float(before['center_y_px'])
    selected = []
    for r in extras:
        f = int(r['frame'])
        if not start <= f <= end:
            continue
        d = math.hypot(float(r['center_x_px'])-cx, float(r['center_y_px'])-cy)
        if d <= args.radius:
            selected.append((f, d, r))
    selected.sort(key=lambda x: (x[0], x[1]))
    by_frame = defaultdict(list)
    for f, d, r in selected:
        by_frame[f].append((d,r))
    seen = sorted(by_frame)
    holes = [b-a-1 for a,b in zip(seen,seen[1:]) if b>a+1]
    area_values = [float(r['area_px2']) for _,_,r in selected if r.get('area_px2') and float(r['area_px2'])>0]
    bins = []
    for left in range(start, end+1, args.window):
        right = min(end,left+args.window-1)
        fs = [f for f in seen if left<=f<=right]
        observations = [r for f,d,r in selected if left<=f<=right]
        bins.append((left,right,len(fs),len(observations),len(fs)/(right-left+1)))
    report = [
        f'Experiment: {prefix}', f'ID: {args.id}',
        f'Longest missing episode: {start}..{end} ({end-start+1} frames)',
        f'Last observed position: ({cx:.2f}, {cy:.2f})',
        f'Spatial search radius: {args.radius:g} px (fixed around last position)',
        f'EXTRA observations in radius: {len(selected)}',
        f'Frames with at least one EXTRA in radius: {len(seen)} of {end-start+1}',
        f'Gaps between occupied frames: {len(holes)}',
        f'Gap lengths (median/max): {median(holes) if holes else 0} / {max(holes) if holes else 0}',
        f'Area median (all nearby EXTRA): {median(area_values) if area_values else "NA"}',
        '', 'Window statistics: start,end,frames_with_extra,extra_detections,frame_coverage',
    ]
    report.extend(f'{a},{b},{n},{m},{coverage:.3f}' for a,b,n,m,coverage in bins)
    report += ['', 'NOTE: A fixed-radius count does not track an individual mussel.']
    out = folder / f'{prefix}_id{args.id}_extra_diagnostic.txt'
    out.write_text('\n'.join(report)+'\n',encoding='utf-8')
    csvout = folder / f'{prefix}_id{args.id}_nearby_extras.csv'
    with csvout.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','experimental_time_s','center_x_px','center_y_px','area_px2','confidence','distance_from_last_id_px'])
        for frame,d,r in selected:
            writer.writerow([frame,r.get('experimental_time_s',''),r['center_x_px'],r['center_y_px'],r.get('area_px2',''),r.get('confidence',''),round(d,3)])
    print('\n'.join(report[:11]))
    print(f'\nSaved: {out}\nSaved: {csvout}')


if __name__ == '__main__':
    main()
