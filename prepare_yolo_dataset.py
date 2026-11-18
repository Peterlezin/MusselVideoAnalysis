"""Проверка подтверждённой разметки и подготовка YOLO11 segmentation dataset.

Запуск из каталога проекта: .venv-ml\\Scripts\\python.exe prepare_yolo_dataset.py
Исходные файлы training_pool не изменяются.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
POOL = BASE / 'dataset' / 'training_pool'
MANIFEST = POOL / 'manifest.json'
OUTPUT = BASE / 'dataset' / 'yolo_mussels_v1'


def fail(message):
    raise ValueError(message)


def check_label(path):
    """Проверка YOLO segmentation: class x1 y1 x2 y2 ..."""
    if not path.is_file():
        fail(f'Missing label: {path}')
    count = 0
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 7 or (len(fields) - 1) % 2:
            fail(f'Invalid polygon at {path.name}:{number}: expected >=3 XY pairs')
        if fields[0] != '0':
            fail(f'Unexpected class at {path.name}:{number}: {fields[0]}')
        try:
            coords = [float(v) for v in fields[1:]]
        except ValueError:
            fail(f'Non-numeric coordinate at {path.name}:{number}')
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            fail(f'Out-of-range coordinate at {path.name}:{number}')
        points = list(zip(coords[::2], coords[1::2]))
        # Отсекаем вырожденные полигоны без площади.
        area2 = abs(sum(x1*y2 - x2*y1 for (x1,y1),(x2,y2) in zip(points, points[1:]+points[:1])))
        if area2 < 1e-10:
            fail(f'Degenerate polygon at {path.name}:{number}')
        count += 1
    return count


def safe_path(relative, root):
    if not isinstance(relative, str):
        fail(f'Invalid relative path: {relative!r}')
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        fail(f'Unsafe path: {relative}')
    resolved = (root / p).resolve()
    if not resolved.is_relative_to(root.resolve()):
        fail(f'Unsafe path: {relative}')
    return resolved


def load_records():
    if not MANIFEST.is_file():
        fail(f'Missing manifest: {MANIFEST}. Save annotated frames in Qt editor first.')
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    frames = data.get('frames')
    if not isinstance(frames, dict) or not frames:
        fail('Manifest contains no confirmed frames')
    records, errors, warnings = [], [], []
    for name, meta in sorted(frames.items()):
        try:
            if not isinstance(meta, dict):
                fail('Invalid manifest entry')
            image = safe_path(meta.get('image'), POOL)
            label = safe_path(meta.get('label'), POOL)
            if not image.is_file():
                fail(f'Missing image: {image}')
            if image.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
                fail(f'Unsupported image extension: {image.name}')
            # Проверяем декодирование изображения, а не только существование файла.
            import cv2
            img = cv2.imread(str(image))
            if img is None or img.size == 0:
                fail(f'Unreadable image: {image}')
            count = check_label(label)
            if count == 0:
                warnings.append(f'{name}: empty annotation')
            expected = meta.get('objects')
            if expected is not None and int(expected) != count:
                warnings.append(f'{name}: manifest objects={expected}, label objects={count}')
            # Группируем по исходному ролику, включая путь для защиты от совпадений имён.
            source = meta.get('source_path') or meta.get('source_video')
            if not source:
                # Старые кадры без метаданных нельзя безопасно распределить по роликам.
                fail('No source video metadata; cannot safely split by video')
            density = meta.get('density')
            if density is not None:
                try:
                    density = int(density)
                except (ValueError, TypeError):
                    fail(f'Invalid density: {density!r}')
            else:
                warnings.append(f'{name}: density unknown')
            records.append(dict(name=name, image=image, label=label, count=count,
                                source=str(source).replace('\\', '/').casefold(),
                                source_display=meta.get('source_path') or meta.get('source_video'),
                                density=density))
        except (ValueError, OSError, TypeError) as exc:
            errors.append(f'{name}: {exc}')
    return records, errors, warnings


def split_records(records, seed, val_fraction):
    groups = defaultdict(list)
    for rec in records:
        groups[rec['source']].append(rec)
    if len(groups) < 2:
        fail('At least 2 different source videos are needed for a train/val split')
    # Сначала по плотностям, чтобы не смешивать группы при распределении.
    by_density = defaultdict(list)
    for source, items in groups.items():
        densities = {r['density'] for r in items}
        if len(densities) != 1:
            fail(f'Conflicting densities for source video: {source}')
        by_density[next(iter(densities))].append(source)
    rng = random.Random(seed)
    val_sources = set()
    for density, sources in sorted(by_density.items(), key=lambda x: str(x[0])):
        sources = sorted(sources)
        rng.shuffle(sources)
        if len(sources) >= 2:
            n_val = min(len(sources)-1, max(1, round(len(sources)*val_fraction)))
            val_sources.update(sources[:n_val])
    # Если по каждой плотности лишь один ролик, честный stratified split невозможен.
    if not val_sources:
        sources = sorted(groups)
        rng.shuffle(sources)
        n_val = min(len(sources)-1, max(1, round(len(sources)*val_fraction)))
        val_sources.update(sources[:n_val])
    train = [r for r in records if r['source'] not in val_sources]
    val = [r for r in records if r['source'] in val_sources]
    if not train or not val:
        fail('Cannot produce non-empty train and val splits')
    return train, val, by_density


def prepare(output, train, val, seed):
    # Не удаляем и не перезаписываем ранее подготовленный датасет.
    if output.exists():
        fail(f'Output already exists: {output}. Choose a new --output directory.')
    output.mkdir(parents=True)
    try:
        for split, items in [('train', train), ('val', val)]:
            imgdir = output / 'images' / split
            lbldir = output / 'labels' / split
            imgdir.mkdir(parents=True)
            lbldir.mkdir(parents=True)
            for r in items:
                shutil.copy2(r['image'], imgdir / r['image'].name)
                shutil.copy2(r['label'], lbldir / (r['image'].stem + '.txt'))
        # YAML без дополнительной зависимости PyYAML.
        yaml_path = str(output.resolve()).replace('\\', '/')
        (output / 'data.yaml').write_text(
            f'path: {json.dumps(yaml_path, ensure_ascii=False)}\n'
            'train: images/train\nval: images/val\n'
            'names:\n  0: mussel\n', encoding='utf-8')
        report = {
            'seed': seed,
            'train': [{k: (str(v) if isinstance(v, Path) else v) for k,v in r.items()} for r in train],
            'val': [{k: (str(v) if isinstance(v, Path) else v) for k,v in r.items()} for r in val],
        }
        (output / 'split_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception:
        shutil.rmtree(output)
        raise


def summarize(title, items):
    sources = {r['source'] for r in items}
    densities = Counter(str(r['density']) if r['density'] is not None else 'unknown' for r in items)
    print(f'{title}: {len(items)} frames, {len(sources)} videos, {sum(r["count"] for r in items)} objects')
    print('  Density frames:', ', '.join(f'{k}={v}' for k,v in sorted(densities.items())))


def main():
    parser = argparse.ArgumentParser(description='Validate training pool and prepare YOLO segmentation dataset')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--val-fraction', type=float, default=0.25)
    parser.add_argument('--check-only', action='store_true', help='Validate pool without creating dataset')
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error('--val-fraction must be between 0 and 1')
    records, errors, warnings = load_records()
    print(f'Confirmed frames: {len(records)}')
    print(f'Polygons: {sum(r["count"] for r in records)}')
    for warning in warnings:
        print('WARNING:', warning)
    if errors:
        for error in errors:
            print('ERROR:', error)
        print(f'FAILED: {len(errors)} invalid entries. No dataset created.')
        return 1
    if args.check_only:
        print('CHECK PASSED. No dataset created.')
        return 0
    train, val, by_density = split_records(records, args.seed, args.val_fraction)
    summarize('TRAIN', train)
    summarize('VAL', val)
    if any(len(sources) < 2 for sources in by_density.values()):
        print('WARNING: Some densities have fewer than 2 source videos; not every density can appear in both splits.')
    prepare(args.output.resolve(), train, val, args.seed)
    print('DATASET READY:', args.output.resolve())
    print('CONFIG:', (args.output.resolve() / 'data.yaml'))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print('ERROR:', exc)
        sys.exit(1)
