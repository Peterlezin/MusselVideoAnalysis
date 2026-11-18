"""Распознавание мидий на полном кадре с помощью перекрывающихся тайлов YOLO11-seg."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def positions(length: int, tile: int, overlap: int) -> list[int]:
    """Позиции тайлов с полным покрытием кадра и без узкой полосы на краю."""
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, length - tile + 1, step))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def box_iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def overlap_of_smaller(a, b):
    """Доля пересечения относительно меньшего прямоугольника: полезна для обрезанных дублей."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (min(area_a, area_b) + 1e-9)


def main():
    parser = argparse.ArgumentParser(description="Tiled YOLO mussel segmentation")
    parser.add_argument("--source", required=True, help="Image file or directory")
    parser.add_argument("--model", default="runs/segment/runs/mussels/tiles_v1/weights/best.pt")
    parser.add_argument("--output", default="results/tiled_prediction_v1")
    parser.add_argument("--tile", type=int, default=640)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for global duplicate suppression")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.tile < 64 or not (0 <= args.overlap < args.tile):
        parser.error("Require tile >= 64 and 0 <= overlap < tile")

    src = Path(args.source)
    if src.is_file():
        files = [src]
    elif src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
    else:
        parser.error(f"Source not found: {src}")
    if not files:
        parser.error("No images found")
    if not Path(args.model).is_file():
        parser.error(f"Model not found: {args.model}")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    summary = []

    for index, file in enumerate(files, 1):
        frame = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"WARNING: Cannot read {file}")
            continue
        h, w = frame.shape[:2]
        xs = positions(w, args.tile, args.overlap)
        ys = positions(h, args.tile, args.overlap)
        detections = []
        for y in ys:
            for x in xs:
                crop = frame[y:min(y + args.tile, h), x:min(x + args.tile, w)]
                result = model.predict(crop, imgsz=args.tile, conf=args.conf, device=args.device, verbose=False)[0]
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
                    if (xmax - xmin) < 2 or (ymax - ymin) < 2:
                        continue
                    # Предпочитаем контуры, не обрезанные границей тайла.
                    margin = 3
                    local = polygon
                    touches_edge = bool(np.any(local[:, 0] <= margin) or np.any(local[:, 1] <= margin)
                                        or np.any(local[:, 0] >= crop.shape[1] - 1 - margin)
                                        or np.any(local[:, 1] >= crop.shape[0] - 1 - margin))
                    detections.append({"polygon": points, "box": (float(xmin), float(ymin), float(xmax), float(ymax)),
                                       "confidence": float(confidence), "edge": touches_edge})

        # Удаляем дубли из соседних перекрывающихся тайлов.
        # Это предварительный алгоритм; при плотных скоплениях необходим визуальный контроль.
        detections.sort(key=lambda d: (not d["edge"], d["confidence"]), reverse=True)
        kept = []
        for det in detections:
            duplicate = any(box_iou(det["box"], old["box"]) >= args.iou or
                            overlap_of_smaller(det["box"], old["box"]) >= 0.75
                            for old in kept)
            if not duplicate:
                kept.append(det)
        kept.sort(key=lambda d: ((d["box"][1] + d["box"][3]) / 2, (d["box"][0] + d["box"][2]) / 2))

        annotated = frame.copy()
        rows = []
        for n, det in enumerate(kept, 1):
            pts = np.rint(det["polygon"]).astype(np.int32)
            cv2.polylines(annotated, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
            moments = cv2.moments(pts)
            if moments["m00"]:
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
            else:
                cx = (det["box"][0] + det["box"][2]) / 2
                cy = (det["box"][1] + det["box"][3]) / 2
            cv2.putText(annotated, str(n), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(annotated, str(n), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2, cv2.LINE_AA)
            rows.append((n, f"{cx:.2f}", f"{cy:.2f}", f"{det['confidence']:.4f}",
                         *(f"{v:.2f}" for v in det["box"])))
        # Добавляем индекс для исключения коллизий имён файлов из разных папок.
        stem = f"{index:03d}_{file.stem}"
        cv2.imwrite(str(out / f"{stem}_pred.png"), annotated)
        with (out / f"{stem}_objects.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "center_x", "center_y", "confidence", "xmin", "ymin", "xmax", "ymax"])
            writer.writerows(rows)
        summary.append((file.name, w, h, len(xs) * len(ys), len(detections), len(kept)))
        print(f"[{index}/{len(files)}] {file.name}: {len(xs)*len(ys)} tiles, "
              f"{len(detections)} raw, {len(kept)} mussels after deduplication")

    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "width", "height", "tiles", "raw_detections", "mussels_after_deduplication"])
        writer.writerows(summary)
    print(f"DONE: {out.resolve()}")
    print("NOTE: Counts are preliminary; visually inspect overlapping and clustered mussels.")


if __name__ == "__main__":
    main()
