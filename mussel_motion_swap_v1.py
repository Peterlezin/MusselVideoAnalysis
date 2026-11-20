"""Консервативное исправление парных скачков ID в готовых треках."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def distance(a, b):
    return math.hypot(float(a['center_x_px'])-float(b['center_x_px']),
                      float(a['center_y_px'])-float(b['center_y_px']))


def run(folder, jump_threshold=60.0, crossed_threshold=30.0,
        improvement_ratio=0.45, validation_frames=5):
    """Меняет ID на хвостах траекторий только при однозначном парном скачке.

    Обмен номерами на всех кадрах начиная с точки разрыва не создаёт новых
    наблюдений и не нарушает уникальность (frame, track_id).
    """
    folder = Path(folder)
    prefix = folder.name
    path = folder / f'{prefix}_edt.csv'
    rows = read(path)
    if not rows:
        raise ValueError('Edited CSV is empty')
    fields = list(rows[0])
    if 'id_source' not in fields:
        raise ValueError('Edited CSV must contain id_source')
    by_frame = defaultdict(dict)
    for r in rows:
        f, tid = int(r['frame']), int(r['track_id'])
        if tid in by_frame[f]:
            raise ValueError(f'Duplicate ID {tid} at frame {f}')
        by_frame[f][tid] = r
    events = []
    frames = sorted(by_frame)
    for frame in frames:
        prev = by_frame.get(frame-1)
        curr = by_frame[frame]
        if not prev:
            continue
        common = sorted(set(prev) & set(curr))
        jumps = [tid for tid in common if distance(prev[tid], curr[tid]) >= jump_threshold]
        candidates = []
        for i, a in enumerate(jumps):
            for b in jumps[i+1:]:
                direct_a = distance(prev[a], curr[a])
                direct_b = distance(prev[b], curr[b])
                cross_a = distance(prev[a], curr[b])
                cross_b = distance(prev[b], curr[a])
                direct = direct_a + direct_b
                crossed = cross_a + cross_b
                if max(cross_a, cross_b) > crossed_threshold or crossed >= direct * improvement_ratio:
                    continue
                # Требуем, чтобы после перестановки обе ветви оставались
                # непрерывными несколько кадров; отсутствие наблюдений не заполняем.
                valid = True
                for offset in range(1, validation_frames):
                    left = by_frame.get(frame+offset-1, {})
                    right = by_frame.get(frame+offset, {})
                    if a not in left or b not in left or a not in right or b not in right:
                        valid = False
                        break
                    if distance(left[a], right[a]) > crossed_threshold or distance(left[b], right[b]) > crossed_threshold:
                        valid = False
                        break
                if not valid:
                    continue
                # Не трогаем пары, в которых нет реконструированных наблюдений
                # непосредственно на границе: риск исправить реальное движение.
                sources = {prev[a].get('id_source'), prev[b].get('id_source'),
                           curr[a].get('id_source'), curr[b].get('id_source')}
                if 'recovered' not in sources:
                    continue
                candidates.append((crossed, a, b, direct, cross_a, cross_b))
        candidates.sort()
        used = set()
        for crossed, a, b, direct, cross_a, cross_b in candidates:
            if a in used or b in used:
                continue
            # Если есть почти равнозначная альтернатива, ничего не исправляем.
            rivals = [c for c in candidates if c[1] in (a,b) or c[2] in (a,b)]
            if len(rivals) > 1 and rivals[1][0] - crossed < 10:
                continue
            # Обмениваем ID во всех последующих строках, включая пропуски.
            for f in frames:
                if f < frame:
                    continue
                positions = by_frame[f]
                ra = positions.pop(a, None)
                rb = positions.pop(b, None)
                if ra is not None:
                    ra['track_id'] = str(b)
                    positions[b] = ra
                if rb is not None:
                    rb['track_id'] = str(a)
                    positions[a] = rb
            used.update((a,b))
            events.append({'frame':frame, 'id_a':a, 'id_b':b,
                           'direct_distance_px':round(direct,3),
                           'crossed_distance_px':round(crossed,3),
                           'cross_a_px':round(cross_a,3), 'cross_b_px':round(cross_b,3),
                           'action':'swapped_suffix'})
    rows.sort(key=lambda r:(int(r['frame']), int(r['track_id'])))
    keys = [(int(r['frame']),int(r['track_id'])) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError('Duplicate frame/ID after correction')
    write(path, rows, fields)
    write(folder / f'{prefix}_motion_corrections.csv', events,
          ['frame','id_a','id_b','direct_distance_px','crossed_distance_px',
           'cross_a_px','cross_b_px','action'])
    return {'corrected_swaps':len(events), 'events':events}

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('experiment_folder')
    args = p.parse_args()
    print(json.dumps(run(args.experiment_folder), indent=2))
