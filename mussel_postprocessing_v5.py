"""Постпроцессинг v5: длительные EXTRA, короткие разрывы и восстановление ID.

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
    id_frame_positions = {(int(r['track_id']), int(r['frame'])): r for r in rows}
    # Дополнительный этап: учёт устойчивых EXTRA рядом с уже сопровождаемыми ID.
    # Здесь важнее не индивидуальная идентичность, а отсутствие выдуманных объектов
    # и недопущение двух записей с одним ID в одном кадре.
    all_ids = sorted(by_id)
    existing_by_frame = defaultdict(set)
    for r in rows + recovered:
        existing_by_frame[int(r['frame'])].add(int(r['track_id']))
    # Индекс уже использованных обнаружений EXTRA, включая первый этап.
    used_extra_keys = {(int(r['frame']), r['center_x_px'], r['center_y_px']) for r in recovered}
    pair_diagnostics = []
    occupancy_recoveries = 0
    for eid, seq in sorted(sequences.items(), key=lambda kv: -len(kv[1])):
        available = [r for r in seq if (int(r['frame']), r['center_x_px'], r['center_y_px']) not in used_extra_keys]
        if len(available) < 30:
            continue
        # Выявляем ближайший сопровождаемый ID для диагностики устойчивой пары.
        near_counts = defaultdict(int)
        for r in available[::max(1, len(available)//120)]:
            f = int(r['frame'])
            for tid, obs in by_id.items():
                # Ближайшее наблюдение этого ID в данном кадре.
                # Словарь строится ниже один раз, чтобы не просматривать всю историю.
                q = id_frame_positions.get((tid, f))
                if q is not None and distance(r, q) <= 85:
                    near_counts[tid] += 1
        nearest_id = max(near_counts, key=near_counts.get) if near_counts else None
        # Назначаем только тот ID, который реально отсутствует на значительной
        # части цепочки. Простого соседства EXTRA с существующим ID недостаточно.
        candidates = []
        for tid in all_ids:
            free = [r for r in available if tid not in existing_by_frame[int(r['frame'])]]
            if len(free) < 30 or len(free) < 0.70 * len(available):
                continue
            # Привязка к известному положению ID перед пропуском или после него.
            anchor = None
            first_f = int(free[0]['frame'])
            last_f = int(free[-1]['frame'])
            for r in reversed(by_id[tid]):
                if int(r['frame']) < first_f:
                    anchor = r
                    break
            if anchor is None:
                for r in by_id[tid]:
                    if int(r['frame']) > last_f:
                        anchor = r
                        break
            if anchor is None:
                continue
            d = distance(anchor, free[0])
            # Дальние переносы без пространственной связи запрещаем.
            if d > search_radius:
                continue
            a = area(free[0])
            penalty = abs(math.log(a / typical_area)) * area_weight if a and typical_area else 0.
            candidates.append((d + penalty - min(len(free), 2000) * .01, tid, free, d))
        candidates.sort(key=lambda x: x[0])
        status = 'no_missing_slot_or_anchor'
        chosen = None
        if candidates:
            # Не разрешаем неоднозначное назначение при почти равных оценках.
            if len(candidates) == 1 or candidates[1][0] - candidates[0][0] >= 15:
                _, tid, free, d = candidates[0]
                chosen = tid
                for r in free:
                    f = int(r['frame'])
                    key = (f, r['center_x_px'], r['center_y_px'])
                    if tid in existing_by_frame[f] or key in used_extra_keys:
                        continue
                    new = dict(r)
                    new['track_id'] = str(tid)
                    new['assignment'] = 'recovered_occupancy'
                    new['gap_frames'] = '0'
                    new['id_source'] = 'recovered'
                    new['recovery_confidence'] = ''
                    recovered.append(new)
                    existing_by_frame[f].add(tid)
                    used_extra_keys.add(key)
                    occupancy_recoveries += 1
                status = 'assigned_to_missing_slot'
                log.append({'track_id': tid, 'extra_track': f'E{eid}',
                    'missing_start_frame': int(free[0]['frame']),
                    'missing_end_frame': int(free[-1]['frame']),
                    'recovered_start_frame': int(free[0]['frame']),
                    'recovered_end_frame': int(free[-1]['frame']),
                    'recovered_detections': len(free),
                    'initial_distance_px': round(d, 2),
                    'area_penalty': '', 'ranking_score': '',
                    'status': 'occupancy' if not dry_run else 'occupancy_proposed'})
            else:
                status = 'ambiguous_missing_ids'
        pair_diagnostics.append({'extra_track': f'E{eid}',
            'first_frame': int(seq[0]['frame']), 'last_frame': int(seq[-1]['frame']),
            'detections': len(seq), 'nearest_existing_id': nearest_id or '',
            'assigned_id': chosen or '', 'status': status})
    # Третий этап: терминально потерянные ID и длительные EXTRA.
    # Не пытаемся доказать индивидуальность; восстанавливаем учёт объектов.
    # Сопоставление допускает EXTRA, начавшуюся до окончательной потери ID.
    terminal_links = []
    terminal_candidates = []
    for tid, observations in by_id.items():
        last = observations[-1]
        lost_after = int(last['frame'])
        if last_frame - lost_after < 300:
            continue
        for eid, seq in sequences.items():
            if len(seq) < 100 or int(seq[-1]['frame']) < lost_after + 100:
                continue
            begin = int(seq[0]['frame'])
            if not lost_after - 150 <= begin <= lost_after + 150:
                continue
            # Сравниваем начало EXTRA с положением ID примерно в тот же момент.
            nearby = min(observations, key=lambda r: abs(int(r['frame']) - begin))
            if abs(int(nearby['frame']) - begin) > 150:
                continue
            d = distance(nearby, seq[0])
            if d > 100:
                continue
            # Продолжительность важнее незначительных колебаний площади.
            score = d + abs(begin - lost_after) * 0.15 - min(len(seq), 3000) * .04
            terminal_candidates.append((score, tid, eid, d, lost_after))
    terminal_candidates.sort()
    terminal_used_ids = set()
    terminal_used_sequences = set()
    terminal_recoveries = 0
    for score, tid, eid, d, lost_after in terminal_candidates:
        if tid in terminal_used_ids or eid in terminal_used_sequences:
            continue
        # Если несколько вариантов почти равноценны, не назначаем произвольно.
        rivals = [c for c in terminal_candidates if c[1] == tid and c[2] != eid and c[2] not in terminal_used_sequences]
        if rivals and min(c[0] for c in rivals) - score < 12:
            continue
        chain = [eid]
        last_seq = sequences[eid]
        # Продлеваем длинный трек через более продолжительные разрывы.
        while True:
            finish = int(last_seq[-1]['frame'])
            options = []
            for other, seq in sequences.items():
                if other in chain or other in terminal_used_sequences or len(seq) < 100:
                    continue
                delta = int(seq[0]['frame']) - finish
                if 1 <= delta <= 150:
                    dd = distance(last_seq[-1], seq[0])
                    if dd <= min(65, 20 + .5 * delta):
                        options.append((dd + delta * .05, other))
            if not options:
                break
            options.sort()
            if len(options) > 1 and options[1][0] - options[0][0] < 12:
                break
            next_eid = options[0][1]
            chain.append(next_eid)
            last_seq = sequences[next_eid]
        added = []
        for segment_id in chain:
            for r in sequences[segment_id]:
                f = int(r['frame'])
                key = (f, r['center_x_px'], r['center_y_px'])
                if f <= lost_after or f > last_frame or tid in existing_by_frame[f] or key in used_extra_keys:
                    continue
                # Запрещаем превышать экспериментальное число особей.
                if len(existing_by_frame[f]) >= len(all_ids):
                    continue
                new = dict(r)
                new.update(track_id=str(tid), assignment='recovered_terminal',
                           gap_frames='0', id_source='recovered', recovery_confidence='')
                recovered.append(new)
                existing_by_frame[f].add(tid)
                used_extra_keys.add(key)
                added.append(f)
        if len(added) < 100:
            continue
        terminal_used_ids.add(tid)
        terminal_used_sequences.update(chain)
        terminal_recoveries += len(added)
        terminal_links.append({'track_id':tid, 'extra_tracks':';'.join('E'+str(x) for x in chain),
                               'last_original_frame':lost_after, 'recovered_start_frame':min(added),
                               'recovered_end_frame':max(added), 'recovered_detections':len(added),
                               'initial_distance_px':round(d,2), 'status':'applied'})
        log.append({'track_id':tid,'extra_track':';'.join('E'+str(x) for x in chain),
                    'missing_start_frame':lost_after+1,'missing_end_frame':last_frame,
                    'recovered_start_frame':min(added),'recovered_end_frame':max(added),
                    'recovered_detections':len(added),'initial_distance_px':round(d,2),
                    'area_penalty':'','ranking_score':round(score,2),'status':'terminal_chain'})
    write_csv(folder / f'{prefix}_terminal_links.csv', terminal_links,
              ['track_id','extra_tracks','last_original_frame','recovered_start_frame',
               'recovered_end_frame','recovered_detections','initial_distance_px','status'])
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
    write_csv(folder / f'{prefix}_persistent_extras.csv', pair_diagnostics,
              ['extra_track','first_frame','last_frame','detections','nearest_existing_id','assigned_id','status'])
    result = {'terminal_recovered_rows': terminal_recoveries, 'terminal_links': len(terminal_links), 'persistent_extra_tracks': len(pair_diagnostics), 'occupancy_recovered_rows': occupancy_recoveries,
              'experiment': prefix, 'original_rows': len(rows), 'extra_rows': len(extras),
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
