"""Подготовка тайлов для YOLO segmentation из уже разделённого датасета.

Исходные images/train, images/val, labels/train, labels/val не изменяются.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image


def positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    result = list(range(0, length - tile + 1, stride))
    end = length - tile
    if result[-1] != end:
        result.append(end)
    return result


def area(poly: list[tuple[float, float]]) -> float:
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))) / 2 if len(poly) >= 3 else 0.0


def clip(poly: list[tuple[float, float]], xmin: float, ymin: float, xmax: float, ymax: float) -> list[tuple[float, float]]:
    """Отсечение произвольного простого полигона четырьмя границами тайла."""
    def edge(points, inside, intersection):
        if not points:
            return []
        out = []
        prev = points[-1]
        prev_in = inside(prev)
        for cur in points:
            cur_in = inside(cur)
            if cur_in != prev_in:
                out.append(intersection(prev, cur))
            if cur_in:
                out.append(cur)
            prev, prev_in = cur, cur_in
        return out

    def cross_x(a, b, x):
        t = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + t * (b[1] - a[1]))

    def cross_y(a, b, y):
        t = (y - a[1]) / (b[1] - a[1])
        return (a[0] + t * (b[0] - a[0]), y)

    poly = edge(poly, lambda p: p[0] >= xmin, lambda a, b: cross_x(a, b, xmin))
    poly = edge(poly, lambda p: p[0] <= xmax, lambda a, b: cross_x(a, b, xmax))
    poly = edge(poly, lambda p: p[1] >= ymin, lambda a, b: cross_y(a, b, ymin))
    poly = edge(poly, lambda p: p[1] <= ymax, lambda a, b: cross_y(a, b, ymax))
    # Убираем совпадающие соседние вершины.
    clean = []
    for p in poly:
        if not clean or math.dist(p, clean[-1]) > 1e-5:
            clean.append(p)
    if len(clean) > 1 and math.dist(clean[0], clean[-1]) < 1e-5:
        clean.pop()
    return clean


def read_labels(path: Path, width: int, height: int):
    polys = []
    if not path.exists():
        raise FileNotFoundError(f"Missing label: {path}")
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 7 or (len(fields) - 1) % 2:
            raise ValueError(f"Bad polygon: {path}:{line_no}")
        if int(fields[0]) != 0:
            raise ValueError(f"Unexpected class: {path}:{line_no}")
        nums = [float(v) for v in fields[1:]]
        if not all(math.isfinite(v) and -1e-5 <= v <= 1.00001 for v in nums):
            raise ValueError(f"Coordinates out of range: {path}:{line_no}")
        poly = [(max(0.0, min(1.0, nums[i])) * width, max(0.0, min(1.0, nums[i+1])) * height) for i in range(0, len(nums), 2)]
        if area(poly) <= 0:
            raise ValueError(f"Zero-area polygon: {path}:{line_no}")
        polys.append(poly)
    return polys


def run(args):
    source = Path(args.source).resolve()
    target = Path(args.output).resolve()
    if source == target or source in target.parents and target.name in {"train", "val"}:
        raise ValueError("Invalid output directory")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Output is not empty: {target}. Use a new output folder.")
    if args.overlap >= args.tile:
        raise ValueError("Overlap must be smaller than tile size")
    if not 0 <= args.min_fraction <= 1:
        raise ValueError("min-fraction must be between 0 and 1")
    stride = args.tile - args.overlap
    records = []
    totals = Counter()
    # Проверяем входные файлы до создания выходного каталога.
    sources = []
    for split in ("train", "val"):
        imgdir = source / "images" / split
        labdir = source / "labels" / split
        if not imgdir.is_dir() or not labdir.is_dir():
            raise FileNotFoundError(f"Missing split folders: {split}")
        images = sorted(p for p in imgdir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
        if not images:
            raise ValueError(f"No images in {imgdir}")
        for img in images:
            with Image.open(img) as im:
                width, height = im.size
            labels = read_labels(labdir / (img.stem + ".txt"), width, height)
            sources.append((split, img, width, height, labels))
    for split in ("train", "val"):
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "labels" / split).mkdir(parents=True, exist_ok=True)
    for split, img, width, height, polygons in sources:
        with Image.open(img) as raw:
            im = raw.convert("RGB")
            for y in positions(height, args.tile, stride):
                for x in positions(width, args.tile, stride):
                    tw = min(args.tile, width)
                    th = min(args.tile, height)
                    lines = []
                    for poly in polygons:
                        original_area = area(poly)
                        clipped = clip(poly, x, y, x + tw, y + th)
                        clipped_area = area(clipped)
                        if len(clipped) < 3 or clipped_area < args.min_area or clipped_area / original_area < args.min_fraction:
                            continue
                        coords = []
                        for px, py in clipped:
                            coords.extend((max(0.0, min(1.0, (px-x)/tw)), max(0.0, min(1.0, (py-y)/th))))
                        lines.append("0 " + " ".join(f"{v:.6f}" for v in coords))
                    if not lines and not args.include_empty:
                        totals[f"{split}_empty_skipped"] += 1
                        continue
                    stem = f"{img.stem}__x{x:04d}_y{y:04d}"
                    out_img = target / "images" / split / f"{stem}.png"
                    out_lab = target / "labels" / split / f"{stem}.txt"
                    crop = im.crop((x, y, x + tw, y + th))
                    if crop.size != (args.tile, args.tile):
                        # Маленькие входные изображения дополняем чёрным полем.
                        padded = Image.new("RGB", (args.tile, args.tile))
                        padded.paste(crop, (0, 0))
                        crop = padded
                    crop.save(out_img, compress_level=3)
                    out_lab.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    records.append({"split": split, "source_image": img.name, "tile_image": out_img.name, "x": x, "y": y, "width": tw, "height": th, "objects": len(lines)})
                    totals[f"{split}_tiles"] += 1
                    totals[f"{split}_objects"] += len(lines)
        totals[f"{split}_source_images"] += 1
    yaml_path = target / "data.yaml"
    # Абсолютный путь исключает неоднозначность интерпретации data.yaml в Ultralytics.
    yaml_path.write_text(f"path: '{target.as_posix()}'\ntrain: images/train\nval: images/val\nnames:\n  0: mussel\n", encoding="utf-8")
    (target / "tiles_manifest.json").write_text(json.dumps({"tile_size": args.tile, "overlap": args.overlap, "min_fraction": args.min_fraction, "min_area": args.min_area, "source": str(source), "tiles": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DATASET READY:", target)
    for split in ("train", "val"):
        print(f"{split.upper()}: {totals[f'{split}_source_images']} source frames, {totals[f'{split}_tiles']} tiles, {totals[f'{split}_objects']} polygon instances, {totals[f'{split}_empty_skipped']} empty tiles skipped")
    print("NOTE: overlapping tiles duplicate some objects; polygon instances are not unique mussels.")
    print("CONFIG:", yaml_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare YOLO segmentation tiles from an existing train/val dataset")
    parser.add_argument("--source", default="dataset/yolo_mussels_v1")
    parser.add_argument("--output", default="dataset/yolo_mussels_tiles_v1")
    parser.add_argument("--tile", type=int, default=640)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--min-fraction", type=float, default=0.6, help="Minimum retained polygon area fraction")
    parser.add_argument("--min-area", type=float, default=25, help="Minimum clipped polygon area in pixels")
    parser.add_argument("--include-empty", action="store_true", help="Keep tiles without valid polygons")
    run(parser.parse_args())
