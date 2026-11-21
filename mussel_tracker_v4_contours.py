"""Пробный трекинг мидий на последовательных кадрах нового видео.

Использует тайловое распознавание и удаление дублей из predict_mussels_tiled.py.
Не определяет агрегации и не рассчитывает их существование.
"""
import argparse
import csv
import importlib.util
import json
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


def choose_roi(frame, settings_file):
    # Предлагаем последний ROI, но для каждого нового видео требуется подтверждение.
    h, w = frame.shape[:2]
    default = (0, 0, w, h)
    if settings_file.is_file():
        try:
            saved = json.loads(settings_file.read_text(encoding='utf-8'))
            x, y, rw, rh = (int(v) for v in saved['roi'])
            if rw > 0 and rh > 0 and 0 <= x < w and 0 <= y < h:
                default = (x, y, min(rw, w - x), min(rh, h - y))
        except (ValueError, KeyError, TypeError, OSError):
            pass
    # Один редактируемый диалог ROI по образцу редактора разметки.
    from roi_dialog_qt import choose_roi_qt
    selected = choose_roi_qt(frame, default)
    if selected is None:
        return None
    rx, ry, rw, rh = selected
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps({'roi': [rx, ry, rw, rh]}, indent=2), encoding='utf-8')
    print(f'ROI: x={rx}, y={ry}, width={rw}, height={rh}', flush=True)
    return (rx, ry, rw, rh)


def detect(frame, model, helper, args):
    # Распознаём исключительно внутри ROI; координаты возвращаем к полному кадру.
    rx, ry, rw, rh = args.roi
    frame = frame[ry:ry + rh, rx:rx + rw]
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
                points += np.array([rx, ry], dtype=np.float32)
                xmin, ymin = points.min(axis=0)
                xmax, ymax = points.max(axis=0)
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
            det['area_px2'] = float(abs(cv2.contourArea(det['polygon'])))
            kept.append(det)
    kept.sort(key=lambda d: (d['center'][1], d['center'][0]))
    return kept


def initialize_tracks(detections, count):
    # Начальная идентификация: только первый кадр. Порядок ID — сверху вниз.
    # Если YOLO нашла больше объектов, выбираем наиболее уверенные.
    if len(detections) < count:
        raise RuntimeError(
            f'Initial frame: detected {len(detections)}, expected {count}. '
            'Choose another --start frame with all mussels visible.')
    selected = sorted(detections, key=lambda d: d['confidence'], reverse=True)[:count]
    selected.sort(key=lambda d: (d['center'][1], d['center'][0]))
    tracks = {}
    for i, det in enumerate(selected, 1):
        tracks[i] = dict(id=i, center=det['center'].copy(),
                         velocity=np.zeros(2), last_frame=0,
                         last_confidence=det['confidence'])
    return tracks, {id(det) for det in selected}


def assign_fixed(tracks, detections, frame_index, args):
    # Все исходные траектории существуют до конца ролика.
    # Лишние обнаружения не получают новых постоянных ID.
    eligible = list(tracks.values())
    matches = []
    used = set()
    if eligible and detections:
        # Отдельный фиктивный столбец для каждого трека позволяет пропустить
        # сомнительное обнаружение, не присваивая его чужой мидии.
        n, m = len(eligible), len(detections)
        unmatched_cost = args.max_displacement * 1.1
        cost = np.full((n, m + n), 1e7, dtype=float)
        for i, track in enumerate(eligible):
            gap = max(1, frame_index - track['last_frame'])
            # Не позволяем скорости бесконтрольно нарастать при пропусках.
            predicted = track['center'] + track['velocity'] * min(gap, 3)
            for j, det in enumerate(detections):
                distance = float(np.linalg.norm(predicted - det['center']))
                # При пропусках расширяем окно поиска, но ограничиваем его.
                limit = args.max_displacement * min(1 + .35 * (gap - 1), 2.0)
                if distance <= limit:
                    # Предпочтение уверенным обнаружениям при близком положении.
                    cost[i, j] = distance + (1 - det['confidence']) * args.conf_penalty
            cost[i, m + i] = unmatched_cost
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if j >= m or cost[i, j] >= 1e7:
                continue
            track = eligible[i]
            det = detections[j]
            gap = max(1, frame_index - track['last_frame'])
            velocity = (det['center'] - track['center']) / gap
            track['velocity'] = .5 * track['velocity'] + .5 * velocity
            track['center'] = det['center'].copy()
            track['last_frame'] = frame_index
            track['last_confidence'] = det['confidence']
            matches.append((track['id'], det, 'matched', gap))
            used.add(j)
    extras = [det for j, det in enumerate(detections) if j not in used]
    missing = [t for t in eligible if t['last_frame'] != frame_index]
    return matches, extras, missing


def main():
    parser = argparse.ArgumentParser(description='Pilot mussel tracking (no aggregation rules)')
    parser.add_argument('--video', default=None, help='Input MP4 video (opens file dialog if omitted)')
    parser.add_argument('--model', default='runs/segment/runs/mussels/tiles_v2/weights/best.pt')
    parser.add_argument('--detector-script', default='predict_mussels_tiled.py')
    parser.add_argument('--output', default='results/tracking_pilot')
    parser.add_argument('--frames', type=int, default=600)
    parser.add_argument('--count', type=int, default=None, help='Known number of mussels (opens dialog if omitted)')
    parser.add_argument('--conf-penalty', type=float, default=12.0,
                        help='Confidence penalty in pixel-equivalent units')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--capture-interval', type=float, default=5.0)
    parser.add_argument('--max-displacement', type=float, default=40.0,
                        help='Maximum association distance in pixels per sampled frame; provisional')
    parser.add_argument('--max-gap', type=int, default=2,
                        help='Number of missed frames before a track cannot be matched')
    parser.add_argument('--tile', type=int, default=640)
    parser.add_argument('--overlap', type=int, default=128)
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--roi-settings', default='results/tracking_pilot/last_roi.json')
    parser.add_argument('--save-contours', action='store_true',
                        help='Save observed YOLO polygons to contours.jsonl for topology analysis')
    parser.add_argument('--create-preview', action='store_true')
    parser.add_argument('--output-fps', type=float, default=5.0,
                        help='Playback FPS of annotated diagnostic video, not experiment FPS')
    args = parser.parse_args()
    # Диалоги вызываются только при отсутствии соответствующих аргументов.
    if args.video is None or args.count is None:
        try:
            import tkinter as tk
            from tkinter import filedialog, simpledialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            try:
                if args.video is None:
                    args.video = filedialog.askopenfilename(
                        parent=root,
                        title='Open Video',
                        filetypes=[('Video files', '*.mp4 *.MP4 *.avi *.AVI *.mov *.MOV *.mkv *.MKV'),
                                   ('All files', '*.*')])
                    if not args.video:
                        print('Video selection cancelled.')
                        return
                if args.count is None:
                    args.count = simpledialog.askinteger(
                        'Mussel Count', 'Number of mussels:',
                        parent=root, minvalue=1, maxvalue=1000)
                    if args.count is None:
                        print('Mussel count entry cancelled.')
                        return
            finally:
                root.destroy()
        except ImportError as exc:
            parser.error(f'File dialog unavailable ({exc}). Specify --video and --count.')
    # Результаты каждого файла хранятся отдельно, чтобы не перезаписывать предыдущие.
    if args.output == 'results/tracking_pilot':
        args.output = str(Path('results/tracking_trails_600') / Path(args.video).stem)
    if args.frames < 1 or args.start < 0 or args.capture_interval <= 0 or args.count < 1:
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
    # ROI подтверждается для каждого видео до запуска тяжёлого распознавания.
    ok, first_frame = cap.read()
    if not ok:
        cap.release()
        parser.error('Cannot read first frame')
    settings_file = Path(args.roi_settings)
    args.roi = choose_roi(first_frame, settings_file)
    if args.roi is None:
        cap.release()
        print('ROI selection cancelled.')
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    writer = None
    if args.create_preview:
        video_path = out / 'tracking_preview.mp4'
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'),
                                 args.output_fps, (w, h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError('Cannot create preview video')
    tracks = {}
    rows = []
    counts = []
    extras_rows = []
    contour_file = None
    if args.save_contours:
        contour_file = (out / "contours.jsonl").open("w", encoding="utf-8")
    if writer is not None:
        trail_segments = {tid: [] for tid in range(1, args.count + 1)}
        last_observed = {}
        trail_colors = {}
        for tid in trail_segments:
            hue = (tid * 37) % 180
            hsv = np.uint8([[[hue, 220, 255]]])
            trail_colors[tid] = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    try:
        for local_index in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                print('End of video or read error')
                break
            frame_index = args.start + local_index
            detections = detect(frame, model, helper, args)
            if local_index == 0:
                tracks, selected = initialize_tracks(detections, args.count)
                for track in tracks.values():
                    track['last_frame'] = frame_index
                matched = []
                for tid, det in zip(tracks, sorted((d for d in detections if id(d) in selected),
                                                   key=lambda d: (d['center'][1], d['center'][0]))):
                    matched.append((tid, det, 'initial', 0))
                extras = [d for d in detections if id(d) not in selected]
                missing = []
                print(f'Initialized {args.count} fixed IDs. Verify first preview frame!', flush=True)
            else:
                matched, extras, missing = assign_fixed(tracks, detections, frame_index, args)
            # Сохраняем только реальные полигоны YOLO после удаления тайловых дублей.
            # Индекс контура относится к текущему кадру; постоянный ID отдельно.
            if contour_file is not None:
                match_by_object = {id(det): tid for tid, det, _, _ in matched}
                contour_records = []
                for det_index, det in enumerate(detections):
                    record = {
                        "points": [[round(float(x), 2), round(float(y), 2)]
                                   for x, y in det["polygon"]],
                        "label": (str(match_by_object[id(det)])
                                  if id(det) in match_by_object else "EXTRA"),
                        "detection_index": det_index,
                        "track_id": match_by_object.get(id(det)),
                        "confidence": round(float(det["confidence"]), 4),
                    }
                    contour_records.append(record)
                contour_file.write(json.dumps({"frame": frame_index,
                                               "contours": contour_records},
                                              ensure_ascii=False) + "\n")
            # Табличные результаты не зависят от записи диагностического видео.
            for track_id, det, status, gap in matched:
                cx, cy = det['center']
                rows.append((frame_index, f'{frame_index * args.capture_interval:.2f}',
                             track_id, f'{cx:.2f}', f'{cy:.2f}',
                             f'{det["confidence"]:.4f}', status, gap,
                             f'{det["area_px2"]:.2f}'))
            for det in extras:
                cx, cy = det['center']
                extras_rows.append((frame_index, f'{frame_index * args.capture_interval:.2f}',
                                    f'{cx:.2f}', f'{cy:.2f}', f'{det["confidence"]:.4f}',
                                    f'{det["area_px2"]:.2f}'))
            if writer is not None:
                # Дополняем треки только после сопоставления обнаружений с ID.
                # EXTRA не образуют траекторий.
                for track_id, det, status, gap in matched:
                    point = tuple(int(round(v)) for v in det['center'])
                    if track_id in last_observed:
                        prev_frame, prev_point = last_observed[track_id]
                        if frame_index == prev_frame + 1:
                            trail_segments[track_id].append((prev_point, point))
                    last_observed[track_id] = (frame_index, point)
                preview = frame.copy()
                # Рисуем всю накопленную историю, чтобы можно было увидеть
                # неожиданные скачки и пересечения траекторий.
                for tid, segments in trail_segments.items():
                    color = trail_colors[tid]
                    for a, b in segments:
                        cv2.line(preview, a, b, color, 2, cv2.LINE_AA)
                rx, ry, rw, rh = args.roi
                cv2.rectangle(preview, (rx, ry), (rx + rw - 1, ry + rh - 1),
                              (255, 255, 0), 2, cv2.LINE_AA)
                for track_id, det, status, gap in matched:
                    polygon = np.rint(det['polygon']).astype(np.int32)
                    cv2.polylines(preview, [polygon], True, (0, 255, 0), 2, cv2.LINE_AA)
                    cx, cy = det['center']
                    cv2.putText(preview, str(track_id), (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(preview, str(track_id), (int(cx), int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)

                # Оранжевый контур: лишнее обнаружение YOLO, без постоянного ID.
                for det in extras:
                    polygon = np.rint(det['polygon']).astype(np.int32)
                    cv2.polylines(preview, [polygon], True, (0, 165, 255), 2, cv2.LINE_AA)
                    cx, cy = det['center']
                    cv2.putText(preview, f'EXTRA {det["confidence"]:.2f}',
                                (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                                .55, (0, 165, 255), 2, cv2.LINE_AA)

                # При пропуске показываем последнее известное положение ID.
                for track in missing:
                    cx, cy = track['center']
                    cv2.putText(preview, f'ID {track["id"]} MISSING',
                                (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                                .65, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(preview, f'Frame {frame_index}  Experimental time {frame_index * args.capture_interval:.0f} s',
                            (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(preview, f'Frame {frame_index}  Experimental time {frame_index * args.capture_interval:.0f} s',
                            (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(preview)
            counts.append((frame_index, len(detections), len(matched), len(missing), len(extras)))
            print(f'Frame {frame_index}: detected={len(detections)}, matched={len(matched)}, missing={len(missing)}, extras={len(extras)}', flush=True)
    finally:
        cap.release()
        if contour_file is not None:
            contour_file.close()
        if writer is not None:
            writer.release()
    with (out / 'tracks.csv').open('w', newline='', encoding='utf-8-sig') as f:
        cw = csv.writer(f)
        cw.writerow(['frame', 'experimental_time_s', 'track_id', 'center_x_px', 'center_y_px',
                     'confidence', 'assignment', 'gap_frames', 'area_px2'])
        cw.writerows(rows)
    with (out / 'frame_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        cw = csv.writer(f)
        cw.writerow(['frame', 'detected', 'matched', 'missing', 'extras'])
        cw.writerows(counts)
    with (out / 'extra_detections.csv').open('w', newline='', encoding='utf-8-sig') as f:
        cw = csv.writer(f)
        cw.writerow(['frame', 'experimental_time_s', 'center_x_px', 'center_y_px', 'confidence', 'area_px2'])
        cw.writerows(extras_rows)
    print(f'DONE: {out.resolve()}', flush=True)
    print(f'Fixed IDs: {args.count}; frames: {args.start}..{args.start + len(counts) - 1}.')
    print('Review preview for ID switches and missing tracks.')
    print('No aggregation criteria applied. Coordinates are pixels, not millimeters.')


if __name__ == '__main__':
    main()
