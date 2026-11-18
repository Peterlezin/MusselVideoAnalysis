"""Пробный трекинг мидий на последовательных кадрах нового видео.

Использует тайловое распознавание и удаление дублей из predict_mussels_tiled.py.
Не определяет агрегации и не рассчитывает их существование.
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


def load_detector_helpers(path):
    spec = importlib.util.spec_from_file_location('mussel_tiled_detector', str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detect(frame, model, helper, args):
    h, w = frame.shape[:2]
    xs = helper.positions(w, args.tile, args.overlap)
    ys = helper.positions(h, args.tile, args.overlap)
    detections = []
    for y in ys:
        for x in xs:
            crop = frame[y:min(y + args.tile, h), x:min(x + args.tile, w)]
            result = model.predict(crop, imgsz=args.tile, conf=args.conf,
                                   device=args.device, verbose=False)[0]
            if result.masks is None or result.boxes is None:
                continue
            for polygon, confidence in zip(result.masks.xy, result.boxes.conf.cpu().numpy()):
                if len(polygon) < 3:
                    continue
                points = polygon.astype(np.float32) + np.array([x, y], dtype=np.float32)
                points[:, 0] = np.clip(points[:, 0], 0, w - 1)
                points[:, 1] = np.clip(points[:, 1], 0, h - 1)
                xmin, ymin = points.min(axis=0)
                xmax, ymax = points.max(axis=0)
                if xmax - xmin < 2 or ymax - ymin < 2:
                    continue
                margin = 3
                edge = bool(np.any(polygon[:, 0] <= margin) or
                            np.any(polygon[:, 1] <= margin) or
                            np.any(polygon[:, 0] >= crop.shape[1] - 1 - margin) or
                            np.any(polygon[:, 1] >= crop.shape[0] - 1 - margin))
                detections.append(dict(polygon=points,
                                       box=(float(xmin), float(ymin), float(xmax), float(ymax)),
                                       confidence=float(confidence), edge=edge))
    detections.sort(key=lambda d: (not d['edge'], d['confidence']), reverse=True)
    kept = []
    for det in detections:
        if not any(helper.box_iou(det['box'], old['box']) >= args.iou or
                   helper.overlap_of_smaller(det['box'], old['box']) >= .75 for old in kept):
            moments = cv2.moments(det['polygon'])
            if moments['m00']:
                cx = moments['m10'] / moments['m00']
                cy = moments['m01'] / moments['m00']
            else:
                cx = (det['box'][0] + det['box'][2]) / 2
                cy = (det['box'][1] + det['box'][3]) / 2
            det['center'] = np.array([cx, cy], dtype=np.float64)
            kept.append(det)
    kept.sort(key=lambda d: (d['center'][1], d['center'][0]))
    return kept


def assign(tracks, detections, frame_index, args, next_id):
    # Связываем текущие наблюдения с ранее известными особями.
    # Это предварительный алгоритм; ID при перекрытиях требуют проверки.
    eligible = [t for t in tracks.values() if frame_index - t['last_frame'] <= args.max_gap + 1]
    matches = []
    used = set()
    if eligible and detections:
        cost = np.full((len(eligible), len(detections)), 1e8, dtype=float)
        for i, track in enumerate(eligible):
            gap = frame_index - track['last_frame']
            predicted = track['center'] + track['velocity'] * gap
            for j, det in enumerate(detections):
                distance = np.linalg.norm(predicted - det['center'])
                # Порог в пикселях — только технический параметр первичного сопоставления.
                if distance <= args.max_displacement * gap:
                    cost[i, j] = distance
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if cost[i, j] >= 1e8:
                continue
            track = eligible[i]
            gap = frame_index - track['last_frame']
            new_velocity = (detections[j]['center'] - track['center']) / gap
            track['velocity'] = .5 * track['velocity'] + .5 * new_velocity
            track['center'] = detections[j]['center'].copy()
            track['last_frame'] = frame_index
            matches.append((track['id'], detections[j], 'matched', gap))
            used.add(j)
    for j, det in enumerate(detections):
        if j in used:
            continue
        track_id = next_id
        next_id += 1
        tracks[track_id] = dict(id=track_id, center=det['center'].copy(),
                                velocity=np.zeros(2), last_frame=frame_index)
        matches.append((track_id, det, 'new', 0))
    return matches, next_id


def main():
    parser = argparse.ArgumentParser(description='Pilot mussel tracking (no aggregation rules)')
    parser.add_argument('--video', required=True, help='Input MP4 video')
    parser.add_argument('--model', default='runs/segment/runs/mussels/tiles_v2/weights/best.pt')
    parser.add_argument('--detector-script', default='predict_mussels_tiled.py')
    parser.add_argument('--output', default='results/tracking_pilot')
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--capture-interval', type=float, default=5.0)
    parser.add_argument('--max-displacement', type=float, default=80.0,
                        help='Maximum association distance in pixels per sampled frame; provisional')
    parser.add_argument('--max-gap', type=int, default=2,
                        help='Number of missed frames before a track cannot be matched')
    parser.add_argument('--tile', type=int, default=640)
    parser.add_argument('--overlap', type=int, default=128)
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--output-fps', type=float, default=5.0,
                        help='Playback FPS of annotated diagnostic video, not experiment FPS')
    args = parser.parse_args()
    if args.frames < 1 or args.start < 0 or args.capture_interval <= 0:
        parser.error('Invalid frames/start/capture-interval')
    if args.tile < 64 or not (0 <= args.overlap < args.tile):
        parser.error('Invalid tile/overlap')
    for path in [args.video, args.model, args.detector_script]:
        if not Path(path).is_file():
            parser.error(f'File not found: {path}')
    helper = load_detector_helpers(Path(args.detector_script))
    model = YOLO(args.model)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        parser.error('Cannot open video')
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    video_path = out / 'tracking_preview.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'),
                             args.output_fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError('Cannot create preview video')
    tracks = {}
    next_id = 1
    rows = []
    counts = []
    try:
        for local_index in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                print('End of video or read error')
                break
            frame_index = args.start + local_index
            detections = detect(frame, model, helper, args)
            matched, next_id = assign(tracks, detections, frame_index, args, next_id)
            preview = frame.copy()
            for track_id, det, status, gap in matched:
                polygon = np.rint(det['polygon']).astype(np.int32)
                cv2.polylines(preview, [polygon], True, (0, 255, 0), 2, cv2.LINE_AA)
                cx, cy = det['center']
                cv2.putText(preview, str(track_id), (int(cx), int(cy)),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(preview, str(track_id), (int(cx), int(cy)),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
                rows.append((frame_index, f'{frame_index * args.capture_interval:.2f}',
                             track_id, f'{cx:.2f}', f'{cy:.2f}',
                             f'{det["confidence"]:.4f}', status, gap))
            cv2.putText(preview, f'Frame {frame_index}  Experimental time {frame_index * args.capture_interval:.0f} s',
                        (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(preview, f'Frame {frame_index}  Experimental time {frame_index * args.capture_interval:.0f} s',
                        (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(preview)
            counts.append((frame_index, len(detections), len(tracks),
                           sum(status == 'new' for _, _, status, _ in matched)))
            print(f'Frame {frame_index}: detected={len(detections)}, new IDs={counts[-1][3]}, total IDs={next_id-1}', flush=True)
    finally:
        cap.release()
        writer.release()
    with (out / 'tracks.csv').open('w', newline='', encoding='utf-8-sig') as f:
        cw = csv.writer(f)
        cw.writerow(['frame', 'experimental_time_s', 'track_id', 'center_x_px', 'center_y_px',
                     'confidence', 'assignment', 'gap_frames'])
        cw.writerows(rows)
    with (out / 'frame_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        cw = csv.writer(f)
        cw.writerow(['frame', 'detected', 'cumulative_ids', 'new_ids'])
        cw.writerows(counts)
    print(f'DONE: {out.resolve()}')
    print(f'Unique IDs assigned: {next_id-1}; review video for switches and false IDs.')
    print('No aggregation criteria applied. Coordinates are pixels, not millimeters.')


if __name__ == '__main__':
    main()
