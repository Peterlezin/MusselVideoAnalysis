"""Проверка аномальных перемещений в отредактированных треках.

Не меняет координаты: подозрительные скачки и обмены ID отмечаются для проверки.
"""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def _read(path):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def _write(path, rows, columns):
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _dist(a, b):
    return math.hypot(float(a['center_x_px']) - float(b['center_x_px']),
                      float(a['center_y_px']) - float(b['center_y_px']))


def run(folder, threshold_px=None, min_threshold_px=20.0, mad_factor=12.0):
    """Проверяет скорость, локальные выбросы и вероятные обмены ID."""
    folder = Path(folder)
    prefix = folder.name
    path = folder / f'{prefix}_edt.csv'
    if not path.exists():
        raise FileNotFoundError(f'Edited tracks not found: {path}')
    rows = _read(path)
    if not rows:
        raise ValueError('Edited tracks CSV is empty')
    by_id = defaultdict(list)
    by_frame = defaultdict(dict)
    for row in rows:
        tid, frame = int(row['track_id']), int(row['frame'])
        by_id[tid].append(row)
        by_frame[frame][tid] = row
    for seq in by_id.values():
        seq.sort(key=lambda r: int(r['frame']))

    # Для оценки обычного смещения используем только соседние кадры из raw.
    # Реконструированные участки не должны сами повышать порог аномалии.
    base_steps = []
    for seq in by_id.values():
        for a, b in zip(seq, seq[1:]):
            if int(b['frame']) - int(a['frame']) == 1 and a.get('id_source') == 'original' and b.get('id_source') == 'original':
                base_steps.append(_dist(a, b))
    median = statistics.median(base_steps) if base_steps else 0.0
    mad = statistics.median(abs(v - median) for v in base_steps) if base_steps else 0.0
    # Порог относится к перемещению за один экспериментальный интервал.
    limit = float(threshold_px) if threshold_px is not None else max(float(min_threshold_px), median + mad_factor * 1.4826 * mad)
    anomalies = []
    jumps = []
    for tid, seq in by_id.items():
        for a, b in zip(seq, seq[1:]):
            f0, f1 = int(a['frame']), int(b['frame'])
            df = f1 - f0
            if df <= 0:
                continue
            dt = float(b.get('experimental_time_s') or 0) - float(a.get('experimental_time_s') or 0)
            if dt <= 0:
                dt = df * 5.0
            d = _dist(a, b)
            # Для больших пропусков нельзя делать вывод о мгновенном скачке.
            # Помечаем только явно неправдоподобное среднее перемещение.
            per_frame = d / df
            if per_frame <= limit:
                continue
            rec = {'frame': f1, 'previous_frame': f0, 'track_id': tid,
                   'distance_px': round(d, 3), 'elapsed_s': round(dt, 3),
                   'speed_px_s': round(d/dt, 5), 'distance_per_frame_px': round(per_frame, 3),
                   'anomaly_type': 'jump', 'other_id': '', 'action': 'flagged',
                   'source_before': a.get('id_source', ''), 'source_after': b.get('id_source', '')}
            anomalies.append(rec)
            jumps.append((rec, a, b))

    # Признак обмена: два ID на одном и том же переходе, перекрёстное
    # сопоставление заметно короче исходного. Это только диагностика.
    by_transition = defaultdict(list)
    for rec, a, b in jumps:
        by_transition[(int(a['frame']), int(b['frame']))].append((rec, a, b))
    possible_swaps = 0
    for (f0, f1), items in by_transition.items():
        for i, (rec, a, b) in enumerate(items):
            if rec['anomaly_type'] != 'jump':
                continue
            for other_tid, c in by_frame[f0].items():
                if other_tid == rec['track_id'] or other_tid not in by_frame[f1]:
                    continue
                e = by_frame[f1][other_tid]
                direct = _dist(a, b) + _dist(c, e)
                crossed = _dist(a, e) + _dist(c, b)
                if crossed < direct * 0.45 and max(_dist(a, e), _dist(c, b)) / max(1, f1-f0) < limit:
                    rec['anomaly_type'] = 'possible_swap'
                    rec['other_id'] = other_tid
                    possible_swaps += 1
                    break

    fields = ['frame','previous_frame','track_id','distance_px','elapsed_s',
              'speed_px_s','distance_per_frame_px','anomaly_type','other_id','action',
              'source_before','source_after']
    anomalies.sort(key=lambda r: (int(r['frame']), int(r['track_id'])))
    _write(folder / f'{prefix}_motion_anomalies.csv', anomalies, fields)
    report = {'experiment': prefix, 'anomaly_count': len(anomalies),
              'possible_swaps': possible_swaps, 'jump_count': len(anomalies)-possible_swaps,
              'threshold_px_per_frame': round(limit, 3),
              'reference_median_step_px': round(median, 3),
              'reference_mad_step_px': round(mad, 3),
              'reference_steps': len(base_steps), 'action': 'flag_only'}
    (folder / f'{prefix}_motion_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Motion QC for edited mussel tracks')
    p.add_argument('experiment_folder')
    p.add_argument('--threshold-px', type=float, default=None)
    a = p.parse_args()
    print(json.dumps(run(a.experiment_folder, threshold_px=a.threshold_px), indent=2))
