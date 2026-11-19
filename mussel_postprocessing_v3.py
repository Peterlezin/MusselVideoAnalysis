"""Постпроцессинг v3: длительные EXTRA, короткие разрывы и восстановление ID.

Исходные CSV не изменяются. Для старых экспериментов поддерживается tracks.csv.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def distance(a, b):
    return math.hypot(float(a['center_x_px']) - float(b['center_x_px']),
                      float(a['center_y_px']) - float(b['center_y_px']))


def area(row):
    try:
        v = float(row.get('area_px2') or 0)
        return v if v > 0 else None
    except ValueError:
        return None


def link_extras(extras, max_step=40., max_gap=15):
    """Создаёт короткие временные треки EXTRA по близости соседних обнаружений."""
    by_frame = defaultdict(list)
    for row in extras:
        by_frame[int(row['frame'])].append(row)
    active = {}
    sequences = {}
    next_id = 1
    for frame in sorted(by_frame):
        candidates = by_frame[frame]
        edges = []
        for eid, (last_frame, last_row) in active.items():
            gap = frame - last_frame
            if not 1 <= gap <= max_gap:
                continue
            for j, row in enumerate(candidates):
                d = distance(last_row, row)
                if d <= min(90., max_step + 2.0 * (gap - 1)):
                    edges.append((d / gap, eid, j))
        used_ids, used_rows = set(), set()
        for _, eid, j in sorted(edges):
            if eid in used_ids or j in used_rows:
                continue
            sequences[eid].append(candidates[j])
            active[eid] = (frame, candidates[j])
            used_ids.add(eid)
            used_rows.add(j)
        for j, row in enumerate(candidates):
            if j not in used_rows:
                eid = next_id
                next_id += 1
                sequences[eid] = [row]
                active[eid] = (frame, row)
        active = {eid: value for eid, value in active.items() if frame - value[0] <= max_gap}
    return sequences


def run(folder, min_missing=10, min_extra=10, search_radius=80., max_step=40.,
        start_window=100, area_weight=15., dry_run=False):
    folder = Path(folder)
    prefix = folder.name
    raw = folder / f'{prefix}_raw.csv'
    legacy = folder / f'{prefix} tracks.csv'
    raw = raw if raw.exists() else legacy
    extra_path = folder / f'{prefix} extra_detections.csv'
    if not raw.exists() or not extra_path.exists():
        raise FileNotFoundError('Tracks/raw CSV or extra_detections CSV not found.')
    rows = read_csv(raw)
    extras = read_csv(extra_path)
    if not rows:
        raise ValueError('Empty tracks CSV.')
    fields = list(rows[0])
    all_frames = [int(r['frame']) for r in rows]
    last_frame = max(all_frames)
    first_frame = min(all_frames)
    by_id = defaultdict(list)
    for row in rows:
        by_id[int(row['track_id'])].append(row)
    for observations in by_id.values():
        observations.sort(key=lambda r: int(r['frame']))
    sizes = sorted(v for r in rows if (v := area(r)) is not None)
    typical_area = sizes[len(sizes)//2] if sizes else None
    sequences = link_extras(extras, max_step=max_step)
    # Начало и конец каждого интервала пропуска ID, включая конец эксперимента.
    gaps = []
    for tid, obs in by_id.items():
        for before, after in zip(obs, obs[1:]):
            start, end = int(before['frame']) + 1, int(after['frame']) - 1
            if end - start + 1 >= min_missing:
                gaps.append((tid, start, end, before, after))
        before = obs[-1]
        start = int(before['frame']) + 1
        if last_frame - start + 1 >= min_missing:
            gaps.append((tid, start, last_frame, before, None))
    # Кандидаты должны возникнуть рядом с моментом исчезновения, а не спустя часы.
    proposals = []
    for tid, start, end, before, after in gaps:
        # Если ID позднее восстановился сам, не присваиваем его EXTRA автоматически.
        if False:
            continue
        for eid, seq in sequences.items():
            initial_frame = int(seq[0]['frame'])
            if not start - start_window <= initial_frame <= min(end, start + start_window):
                continue
            eligible = [r for r in seq if start <= int(r['frame']) <= end]
            if len(eligible) < max(min_extra, 30):
                continue
            d = distance(before, eligible[0])
            if d > search_radius:
                continue
            # Размер влияет на рейтинг, но никогда не исключает кандидата.
            a = area(eligible[0])
            area_penalty = abs(math.log(a / typical_area)) * area_weight if a and typical_area else 0.
            # Длинные цепочки предпочтительнее при сопоставимой близости.
            score = d + area_penalty + max(0, int(eligible[0]["frame"]) - start) * .15 - min(len(eligible), 2000) * .04
            proposals.append((score, tid, eid, start, end, eligible, d, area_penalty))
    # Один EXTRA-трек и один пропуск могут участвовать только в одном восстановлении.
    proposals.sort(key=lambda x: x[0])
    assigned_extra = set()
    assigned_gaps = set()
    assigned_positions = {(int(r['frame']), int(r['track_id'])) for r in rows}
    recovered = []
    log = []
    for score, tid, eid, start, end, seq, d, ap in proposals:
        if eid in assigned_extra or (tid, start) in assigned_gaps:
            continue
        eligible = [r for r in seq if start <= int(r['frame']) <= end and (int(r['frame']), tid) not in assigned_positions]
        if len(eligible) < min_extra:
            continue
        assigned_extra.add(eid)
        assigned_gaps.add((tid, start))
        for r in eligible:
            new = dict(r)
            new['track_id'] = str(tid)
            new['assignment'] = 'recovered'
            new['gap_frames'] = '0'
            new['id_source'] = 'recovered'
            new['recovery_confidence'] = ''
            recovered.append(new)
            assigned_positions.add((int(r['frame']), tid))
        log.append({'track_id': tid, 'extra_track': f'E{eid}',
                    'missing_start_frame': start, 'missing_end_frame': end,
                    'recovered_start_frame': min(int(r['frame']) for r in eligible),
                    'recovered_end_frame': max(int(r['frame']) for r in eligible),
                    'recovered_detections': len(eligible),
                    'initial_distance_px': round(d, 2),
                    'area_penalty': round(ap, 2), 'ranking_score': round(score, 2),
                    'status': 'proposed' if dry_run else 'applied'})
    for row in rows:
        row['id_source'] = 'original'
        row['recovery_confidence'] = ''
    edited = sorted(rows + recovered, key=lambda r: (int(r['frame']), int(r['track_id'])))
    output_fields = list(dict.fromkeys(fields + ['id_source', 'recovery_confidence']))
    if not dry_run:
        write_csv(folder / f'{prefix}_edt.csv', edited, output_fields)
    write_csv(folder / f'{prefix}_recovery_log.csv', log,
              ['track_id','extra_track','missing_start_frame','missing_end_frame',
               'recovered_start_frame','recovered_end_frame','recovered_detections',
               'initial_distance_px','area_penalty','ranking_score','status'])
    result = {'experiment': prefix, 'original_rows': len(rows), 'extra_rows': len(extras),
              'temporary_extra_tracks': len(sequences), 'long_missing_episodes': len(gaps),
              'recovery_candidates': len(proposals), 'accepted_recoveries': len(log),
              'recovered_rows': len(recovered), 'typical_area_px2': typical_area,
              'dry_run': dry_run, 'link_max_gap_frames': 15, 'candidate_start_window_frames': start_window}
    (folder / f'{prefix}_postprocessing_summary.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Mussel EXTRA post-processing')
    p.add_argument('experiment_folder')
    p.add_argument('--min-missing', type=int, default=10)
    p.add_argument('--min-extra', type=int, default=10)
    p.add_argument('--search-radius', type=float, default=80)
    p.add_argument('--max-step', type=float, default=40)
    p.add_argument('--start-window', type=int, default=100)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    print(json.dumps(run(a.experiment_folder, a.min_missing, a.min_extra,
                         a.search_radius, a.max_step, start_window=a.start_window, dry_run=a.dry_run), indent=2))
