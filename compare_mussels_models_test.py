"""Сравнение двух YOLO11-seg на одинаковых полных кадрах независимого TEST.

Использует те же тайлы и подавление дублей, что predict_mussels_tiled.py.
Не изменяет модели, датасеты и разметку.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from predict_mussels_tiled import positions, box_iou, overlap_of_smaller
from prepare_yolo_tiles import read_labels


def polygon_box(p):
    p = np.asarray(p, dtype=np.float32)
    return (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))


def infer(model, frame, tile, overlap, conf, device, nms_iou):
    h, w = frame.shape[:2]
    raw = []
    for y in positions(h, tile, overlap):
        for x in positions(w, tile, overlap):
            crop = frame[y:min(y + tile, h), x:min(x + tile, w)]
            result = model.predict(crop, imgsz=tile, conf=conf, device=device, verbose=False)[0]
            if result.masks is None or result.boxes is None:
                continue
            for poly, confidence in zip(result.masks.xy, result.boxes.conf.cpu().numpy()):
                if len(poly) < 3:
                    continue
                pts = poly.astype(np.float32) + np.array([x, y], dtype=np.float32)
                pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
                box = polygon_box(pts)
                if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                    continue
                margin = 3
                edge = bool(np.any(poly[:, 0] <= margin) or np.any(poly[:, 1] <= margin)
                            or np.any(poly[:, 0] >= crop.shape[1] - 1 - margin)
                            or np.any(poly[:, 1] >= crop.shape[0] - 1 - margin))
                raw.append(dict(poly=pts, box=box, confidence=float(confidence), edge=edge))
    raw.sort(key=lambda d: (not d['edge'], d['confidence']), reverse=True)
    kept = []
    for d in raw:
        if not any(box_iou(d['box'], q['box']) >= nms_iou or
                   overlap_of_smaller(d['box'], q['box']) >= 0.75 for q in kept):
            kept.append(d)
    return kept


def mask_iou(a, b):
    # Растеризация только в локальном прямоугольнике двух контуров.
    aa, bb = polygon_box(a), polygon_box(b)
    x1, y1 = max(aa[0], bb[0]), max(aa[1], bb[1])
    x2, y2 = min(aa[2], bb[2]), min(aa[3], bb[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    x0 = int(np.floor(min(aa[0], bb[0])))
    y0 = int(np.floor(min(aa[1], bb[1])))
    x3 = int(np.ceil(max(aa[2], bb[2]))) + 2
    y3 = int(np.ceil(max(aa[3], bb[3]))) + 2
    shape = (y3-y0, x3-x0)
    m1, m2 = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    p1 = np.rint(np.asarray(a) - (x0, y0)).astype(np.int32)
    p2 = np.rint(np.asarray(b) - (x0, y0)).astype(np.int32)
    cv2.fillPoly(m1, [p1], 1)
    cv2.fillPoly(m2, [p2], 1)
    intersection = np.count_nonzero(m1 & m2)
    union = np.count_nonzero(m1 | m2)
    return intersection / union if union else 0.0


def match(gt, pred, threshold):
    # Сопоставляем предсказания и эталон один-к-одному по IoU масок.
    candidates = []
    for i, g in enumerate(gt):
        gb = polygon_box(g)
        for j, p in enumerate(pred):
            if box_iou(gb, p['box']) == 0:
                continue
            score = mask_iou(g, p['poly'])
            if score >= threshold:
                candidates.append((score, i, j))
    candidates.sort(reverse=True)
    matched_gt, matched_pred, scores = set(), set(), []
    for score, i, j in candidates:
        if i not in matched_gt and j not in matched_pred:
            matched_gt.add(i)
            matched_pred.add(j)
            scores.append(score)
    return len(scores), len(gt)-len(scores), len(pred)-len(scores), scores


def draw(frame, gt, pred, matched_threshold=0.5):
    image = frame.copy()
    for g in gt:
        cv2.polylines(image, [np.rint(g).astype(np.int32)], True, (255, 150, 0), 2)
    for d in pred:
        cv2.polylines(image, [np.rint(d['poly']).astype(np.int32)], True, (0, 220, 0), 2)
    return image


def main():
    parser = argparse.ArgumentParser(description='Independent full-frame test: v1 vs v2')
    parser.add_argument('--split', default='dataset/yolo_mussels_v2_split_balanced')
    parser.add_argument('--v1', default='runs/segment/runs/mussels/tiles_v1/weights/best.pt')
    parser.add_argument('--v2', default='runs/segment/runs/mussels/tiles_v2/weights/best.pt')
    parser.add_argument('--output', default='results/compare_tiles_v1_v2_test')
    parser.add_argument('--tile', type=int, default=640)
    parser.add_argument('--overlap', type=int, default=128)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.5)
    parser.add_argument('--device', default='0')
    parser.add_argument('--no-images', action='store_true')
    args = parser.parse_args()
    if args.tile < 64 or not 0 <= args.overlap < args.tile:
        parser.error('Invalid tile/overlap')
    root = Path(args.split)
    image_dir, label_dir = root/'images/test', root/'labels/test'
    if not image_dir.is_dir() or not label_dir.is_dir():
        parser.error(f'Test split missing: {image_dir}')
    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'})
    if len(files) != 9:
        parser.error(f'Expected 9 test frames, found {len(files)}; inspect split')
    for path in (args.v1, args.v2):
        if not Path(path).is_file():
            parser.error(f'Model not found: {path}')
    out = Path(args.output)
    if out.exists():
        parser.error(f'Output already exists (no overwrite): {out}')
    out.mkdir(parents=True)
    rows = []
    for version, weight in [('v1', args.v1), ('v2', args.v2)]:
        print(f'Loading {version}: {weight}', flush=True)
        model = YOLO(weight)
        if not args.no_images:
            (out/version).mkdir()
        for index, path in enumerate(files, 1):
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f'Cannot read: {path}')
            h, w = frame.shape[:2]
            gt = [np.asarray(p, dtype=np.float32) for p in read_labels(label_dir/(path.stem+'.txt'), w, h)]
            pred = infer(model, frame, args.tile, args.overlap, args.conf, args.device, args.iou)
            tp50, fn50, fp50, scores = match(gt, pred, 0.50)
            tp75, fn75, fp75, _ = match(gt, pred, 0.75)
            row = dict(model=version, image=path.name, gt=len(gt), predicted=len(pred),
                       count_error=len(pred)-len(gt), tp50=tp50, fn50=fn50, fp50=fp50,
                       tp75=tp75, fn75=fn75, fp75=fp75,
                       matched_mean_iou50=round(float(np.mean(scores)), 4) if scores else '')
            rows.append(row)
            print(f'[{version} {index}/{len(files)}] {path.name}: GT={len(gt)}, pred={len(pred)}, '
                  f'TP50={tp50}, FN50={fn50}, FP50={fp50}, TP75={tp75}', flush=True)
            if not args.no_images:
                vis = draw(frame, gt, pred)
                cv2.imwrite(str(out/version/f'{index:02d}_{path.stem}.png'), vis)
        del model
    fields = list(rows[0])
    with (out/'per_frame.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('\nSUMMARY (same 9 independent test frames):')
    for version in ('v1', 'v2'):
        subset = [r for r in rows if r['model'] == version]
        gt = sum(r['gt'] for r in subset)
        pred = sum(r['predicted'] for r in subset)
        tp = sum(r['tp50'] for r in subset)
        fp = sum(r['fp50'] for r in subset)
        fn = sum(r['fn50'] for r in subset)
        precision = tp/(tp+fp) if tp+fp else 0
        recall = tp/(tp+fn) if tp+fn else 0
        print(f'{version}: GT={gt}, predicted={pred}, TP50={tp}, FP50={fp}, FN50={fn}, '
              f'precision50={precision:.4f}, recall50={recall:.4f}, '
              f'TP75={sum(r["tp75"] for r in subset)}, '
              f'absolute_count_error={sum(abs(r["count_error"]) for r in subset)}')
    print('DONE:', out.resolve())
    print('Orange contours = manual GT; green contours = prediction.')
    print('FP/FN at IoU 0.50 may include inaccurate contours, not only missing/extra mussels.')

if __name__ == '__main__':
    main()
