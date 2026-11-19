"""Диагностика потерь ID и лишних обнаружений в результатах трекинга."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from tkinter import Tk, filedialog, messagebox


def load_csv(folder, suffix, required=True):
    matches = sorted(folder.glob('*' + suffix))
    if not matches:
        if required:
            raise FileNotFoundError(f'Missing *{suffix} in {folder}')
        return []
    if len(matches) > 1:
        raise ValueError(f'Multiple *{suffix} files in {folder}; choose an experiment folder')
    with matches[0].open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, headers, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)


def sequences(frames):
    frames = sorted(set(frames))
    if not frames:
        return []
    result = []
    start = end = frames[0]
    for frame in frames[1:]:
        if frame == end + 1:
            end = frame
        else:
            result.append((start, end))
            start = end = frame
    result.append((start, end))
    return result


def diagnose(folder, min_gap=2, jump_px=100):
    tracks = load_csv(folder, 'tracks.csv')
    summary = load_csv(folder, 'frame_summary.csv')
    extras = load_csv(folder, 'extra_detections.csv', required=False)
    if not tracks or not summary:
        raise ValueError('Empty tracks or frame summary')
    by_id = defaultdict(list)
    for row in tracks:
        by_id[int(row['track_id'])].append(row)
    by_frame = {int(row['frame']): row for row in summary}
    frames = sorted(by_frame)
    if len(frames) != frames[-1] - frames[0] + 1:
        raise ValueError('frame_summary has missing frame rows')
    # Используем экспериментальное время из CSV, а не FPS исходного видео.
    times = {int(r['frame']): float(r['experimental_time_s']) for r in tracks}
    if len(times) > 1:
        known = sorted(times)
        steps = [(times[b] - times[a]) / (b - a) for a, b in zip(known, known[1:]) if b > a]
        interval = sorted(steps)[len(steps) // 2]
    else:
        interval = 5.0
    missing_episodes = []
    jumps = []
    id_stats = []
    for tid, rows in sorted(by_id.items()):
        rows.sort(key=lambda r: int(r['frame']))
        observed = {int(r['frame']) for r in rows}
        missing_frames = [f for f in frames if f not in observed]
        episodes = sequences(missing_frames)
        for start, end in episodes:
            # Эпизоды до первого и после последнего обнаружения также учитываем.
            before = next((r for r in reversed(rows) if int(r['frame']) < start), None)
            after = next((r for r in rows if int(r['frame']) > end), None)
            overlapping = sum(int(by_frame[f]['extras']) > 0 for f in range(start, end + 1))
            missing_episodes.append({
                'track_id': tid, 'start_frame': start, 'end_frame': end,
                'missing_frames': end - start + 1,
                'duration_s': round((end - start + 1) * interval, 3),
                'extra_present_frames': overlapping,
                'before_frame': int(before['frame']) if before else '',
                'after_frame': int(after['frame']) if after else '',
                'reappeared': bool(after),
            })
        for a, b in zip(rows, rows[1:]):
            fa, fb = int(a['frame']), int(b['frame'])
            dx = float(b['center_x_px']) - float(a['center_x_px'])
            dy = float(b['center_y_px']) - float(a['center_y_px'])
            distance = math.hypot(dx, dy)
            if distance >= jump_px:
                jumps.append({'track_id': tid, 'from_frame': fa, 'to_frame': fb,
                              'gap_frames': fb - fa - 1, 'distance_px': round(distance, 2),
                              'elapsed_s': round((fb - fa) * interval, 3),
                              'speed_px_per_experimental_s': round(distance / ((fb-fa)*interval), 3) if interval > 0 else ''})
        id_stats.append({'track_id': tid, 'observed_frames': len(observed),
                         'missing_frames': len(missing_frames),
                         'missing_percent': round(100 * len(missing_frames) / len(frames), 2),
                         'missing_episodes': len(episodes),
                         'longest_missing_frames': max((b-a+1 for a,b in episodes), default=0)})
    overlap_frames = [f for f in frames if int(by_frame[f]['missing']) > 0 and int(by_frame[f]['extras']) > 0]
    overlap_episodes = []
    for start, end in sequences(overlap_frames):
        overlap_episodes.append({'start_frame': start, 'end_frame': end,
                                 'frames': end - start + 1,
                                 'duration_s': round((end-start+1)*interval, 3),
                                 'max_missing': max(int(by_frame[f]['missing']) for f in range(start,end+1)),
                                 'max_extras': max(int(by_frame[f]['extras']) for f in range(start,end+1))})
    out = folder / 'tracking_diagnostics'
    out.mkdir(exist_ok=True)
    save_csv(out / 'missing_episodes.csv', ['track_id','start_frame','end_frame','missing_frames','duration_s','extra_present_frames','before_frame','after_frame','reappeared'], missing_episodes)
    save_csv(out / 'id_summary.csv', ['track_id','observed_frames','missing_frames','missing_percent','missing_episodes','longest_missing_frames'], id_stats)
    save_csv(out / 'missing_extra_overlap.csv', ['start_frame','end_frame','frames','duration_s','max_missing','max_extras'], overlap_episodes)
    save_csv(out / 'large_displacements.csv', ['track_id','from_frame','to_frame','gap_frames','distance_px','elapsed_s','speed_px_per_experimental_s'], jumps)
    result = {
        'experiment_folder': str(folder), 'frame_count': len(frames), 'first_frame': frames[0],
        'last_frame': frames[-1], 'experimental_interval_s': round(interval, 5),
        'ids_in_tracks': len(by_id), 'total_missing_id_frames': sum(int(r['missing']) for r in summary),
        'total_extra_detections': sum(int(r['extras']) for r in summary),
        'extra_csv_rows': len(extras), 'frames_with_missing': sum(int(r['missing']) > 0 for r in summary),
        'frames_with_extras': sum(int(r['extras']) > 0 for r in summary),
        'frames_with_both': len(overlap_frames),
        'missing_episodes': len(missing_episodes),
        'missing_episodes_at_least_min_gap': sum(r['missing_frames'] >= min_gap for r in missing_episodes),
        'longest_missing_frames': max((r['missing_frames'] for r in missing_episodes), default=0),
        'large_displacements': len(jumps), 'jump_threshold_px': jump_px,
        'notes': [
            'EXTRA detections are not individually tracked; contiguous EXTRA frames do not prove the same mussel.',
            'Missing ID + EXTRA in the same frame is a candidate for review, not a confirmed identity match.',
            'Large displacements are screening flags, not verified ID switches.',
            'Missing episodes at experiment boundaries may reflect partial observation.',
        ],
    }
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    report = ['MUSSEL TRACKING DIAGNOSTICS', '=' * 36]
    report.extend(f'{key}: {value}' for key, value in result.items() if key != 'notes')
    report += ['', 'IMPORTANT LIMITATIONS', *result['notes'], '', 'OUTPUT FILES',
               'id_summary.csv', 'missing_episodes.csv', 'missing_extra_overlap.csv',
               'large_displacements.csv', 'summary.json']
    (out / 'report.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
    return out, result


def main():
    parser = argparse.ArgumentParser(description='Analyze mussel tracking CSV files')
    parser.add_argument('folder', nargs='?', help='Experiment folder (otherwise select via dialog)')
    parser.add_argument('--jump-px', type=float, default=100, help='Flag displacements >= this distance')
    args = parser.parse_args()
    if args.folder:
        folder = Path(args.folder)
    else:
        root = Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        selected = filedialog.askdirectory(title='Select processed experiment folder')
        root.destroy()
        if not selected:
            return
        folder = Path(selected)
    try:
        out, stats = diagnose(folder, jump_px=args.jump_px)
        print(f'Report: {out / "report.txt"}')
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        if not args.folder:
            root = Tk(); root.withdraw()
            messagebox.showinfo('Tracking Diagnostics', f'Report saved to:\n{out}')
            root.destroy()
    except Exception as e:
        if args.folder:
            raise
        root = Tk(); root.withdraw()
        messagebox.showerror('Tracking Diagnostics', str(e))
        root.destroy()


if __name__ == '__main__':
    main()
