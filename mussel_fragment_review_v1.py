"""Диагностика фрагментов EXTRA и повторного использования ID (без исправлений)."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from mussel_postprocessing_v5 import link_extras


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def dist(a, b):
    return math.hypot(float(a['center_x_px']) - float(b['center_x_px']),
                      float(a['center_y_px']) - float(b['center_y_px']))


def run(folder, max_gap=80, max_speed_px_frame=3.0, max_distance=65.0,
        min_length=15, anchor_radius=65.0, anchor_window=100):
    """Только предлагает связи; не меняет edt/raw и не назначает ID."""
    folder = Path(folder)
    name = folder.name
    extra_path = folder / f'{name} extra_detections.csv'
    edt_path = folder / f'{name}_edt.csv'
    if not extra_path.exists() or not edt_path.exists():
        raise FileNotFoundError('Edited tracks and extra detections are required')
    sequences = link_extras(read(extra_path))
    tracks = defaultdict(list)
    for row in read(edt_path):
        tracks[int(row['track_id'])].append(row)
    for seq in tracks.values():
        seq.sort(key=lambda r: int(r['frame']))
    info = {}
    for eid, seq in sequences.items():
        if len(seq) < min_length:
            continue
        info[eid] = (int(seq[0]['frame']), int(seq[-1]['frame']), seq[0], seq[-1], len(seq))
    # Связываем только неперекрывающиеся фрагменты; неоднозначность сохраняем.
    starts = sorted((v[0], eid) for eid, v in info.items())
    import bisect
    start_frames = [x[0] for x in starts]
    links = []
    for eid, (f0, f1, first, last, n) in info.items():
        lo = bisect.bisect_right(start_frames, f1)
        hi = bisect.bisect_right(start_frames, f1 + max_gap)
        candidates = []
        for _, other in starts[lo:hi]:
            g0, g1, first2, last2, m = info[other]
            dt = g0 - f1
            d = dist(last, first2)
            if d > max_distance or d / dt > max_speed_px_frame:
                continue
            # Проверяем экстраполяцию по нескольким последним кадрам (без жёсткого отсечения).
            candidates.append((d / dt, d, other, dt))
        candidates.sort()
        for rank, (speed, d, other, gap) in enumerate(candidates[:5], 1):
            links.append({'from_extra': f'E{eid}', 'to_extra': f'E{other}',
                          'from_end_frame': f1, 'to_start_frame': info[other][0],
                          'gap_frames': gap-1, 'distance_px': round(d, 2),
                          'mean_step_px': round(speed, 3), 'rank': rank,
                          'alternatives': len(candidates), 'action': 'review_only'})
    # Анализируем только начало EXTRA, ищем пропуски ID и возвращения в ту же область.
    anchors = []
    for eid, (f0, f1, first, last, n) in info.items():
        choices = []
        for tid, seq in tracks.items():
            frames = [int(r['frame']) for r in seq]
            idx = bisect.bisect_left(frames, f0)
            if idx == 0:
                continue
            before = seq[idx-1]
            gap = f0 - frames[idx-1]
            if not 0 <= gap <= anchor_window:
                continue
            d = dist(before, first)
            if d > anchor_radius:
                continue
            # Не предполагаем, что совпадение с ID доказывает биологическую идентичность.
            after_frame = frames[idx] if idx < len(frames) else None
            choices.append((d, tid, frames[idx-1], after_frame))
        choices.sort()
        for rank, (d, tid, before_frame, next_frame) in enumerate(choices[:5], 1):
            anchors.append({'extra': f'E{eid}', 'start_frame': f0, 'end_frame': f1,
                            'detections': n, 'candidate_id': tid,
                            'last_id_frame': before_frame,
                            'next_id_frame': next_frame if next_frame is not None else '',
                            'distance_px': round(d, 2), 'rank': rank,
                            'alternatives': len(choices), 'action': 'review_only'})
    write(folder / f'{name}_extra_fragment_links.csv', links,
          ['from_extra','to_extra','from_end_frame','to_start_frame','gap_frames',
           'distance_px','mean_step_px','rank','alternatives','action'])
    write(folder / f'{name}_extra_id_candidates.csv', anchors,
          ['extra','start_frame','end_frame','detections','candidate_id',
           'last_id_frame','next_id_frame','distance_px','rank','alternatives','action'])
    summary = {'experiment': name, 'mode': 'review_only',
               'extra_fragments': len(info), 'fragment_link_candidates': len(links),
               'id_anchor_candidates': len(anchors), 'automatic_changes': 0,
               'warning': 'Proximity is not identity. No tracking rows were modified.'}
    (folder / f'{name}_fragment_review_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    a = p.parse_args()
    print(json.dumps(run(a.folder), indent=2))
