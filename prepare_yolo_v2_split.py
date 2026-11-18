"""Разделение подтверждённых кадров на train/val/test по исходным видеороликам.

TEST сохраняет группы роликов из прежней валидации v1; данные training_pool не меняются.
"""
from __future__ import annotations
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from prepare_yolo_dataset import load_records, check_label

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Prepare video-disjoint v2 split with locked v1 test set')
    parser.add_argument('--old-val', type=Path, default=BASE / 'dataset/yolo_mussels_v1/images/val')
    parser.add_argument('--output', type=Path, default=BASE / 'dataset/yolo_mussels_v2_split')
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--val-fraction', type=float, default=0.20)
    args = parser.parse_args()
    records, errors, warnings = load_records()
    if errors:
        raise ValueError('\n'.join(errors))
    if not records:
        raise ValueError('Training pool is empty')
    old_dir = args.old_val.resolve()
    if not old_dir.is_dir():
        raise FileNotFoundError(f'Old validation folder not found: {old_dir}')
    old_names = {p.name.casefold() for p in old_dir.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}}
    if len(old_names) != 5:
        raise ValueError(f'Expected 5 old validation frames, found {len(old_names)} in {old_dir}')
    by_name = {r['image'].name.casefold(): r for r in records}
    missing = old_names - set(by_name)
    if missing:
        raise ValueError('Old validation images not found in training pool: ' + ', '.join(sorted(missing)))
    # Исключаем из train/val ВСЕ кадры роликов, содержащих старую валидацию.
    test_sources = {by_name[name]['source'] for name in old_names}
    test = [r for r in records if r['source'] in test_sources]
    rest = [r for r in records if r['source'] not in test_sources]
    groups = defaultdict(list)
    for r in rest:
        groups[r['source']].append(r)
    if len(groups) < 2:
        raise ValueError('Not enough independent source videos after reserving test set')
    # Для внутренней валидации выбираем целые ролики. Стараемся покрыть разные плотности.
    density_groups = defaultdict(list)
    for source, items in groups.items():
        density_groups[items[0]['density']].append(source)
    rng = random.Random(args.seed)
    candidates = []
    for density in sorted(density_groups, key=lambda v: (v is None, str(v))):
        sources = sorted(density_groups[density])
        rng.shuffle(sources)
        candidates.extend(sources)
    val_count = max(1, round(len(groups) * args.val_fraction))
    val_count = min(val_count, len(groups) - 1)
    val_sources = set(candidates[:val_count])
    train = [r for r in rest if r['source'] not in val_sources]
    val = [r for r in rest if r['source'] in val_sources]
    if not train or not val or not test:
        raise ValueError('Empty split detected')
    assert not ({r['source'] for r in train} & {r['source'] for r in val})
    assert not ({r['source'] for r in train} & {r['source'] for r in test})
    assert not ({r['source'] for r in val} & {r['source'] for r in test})
    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(f'Output already exists; will not overwrite: {target}')
    # Сначала выводим план, чтобы было видно, сколько роликов зарезервировано.
    for split, items in [('TRAIN', train), ('VAL', val), ('TEST', test)]:
        counts = Counter(str(r['density']) for r in items)
        print(f'{split}: {len(items)} frames, {len({r["source"] for r in items})} videos, '
              f'{sum(r["count"] for r in items)} mussels; densities={dict(sorted(counts.items()))}')
    print(f'Locked old validation: {len(old_names)} frames, {len(test_sources)} complete video groups')
    target.mkdir(parents=True)
    try:
        for split, items in [('train', train), ('val', val), ('test', test)]:
            image_dir = target / 'images' / split
            label_dir = target / 'labels' / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            for r in items:
                shutil.copy2(r['image'], image_dir / r['image'].name)
                shutil.copy2(r['label'], label_dir / (r['image'].stem + '.txt'))
        path_yaml = target.as_posix()
        (target / 'data.yaml').write_text(f'path: {json.dumps(path_yaml)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: mussel\n', encoding='utf-8')
        report = {
            'seed': args.seed, 'old_validation_images': sorted(old_names),
            'locked_test_sources': sorted(test_sources),
            'splits': {split: [{'image': r['image'].name, 'source': r['source_display'],
                                'density': r['density'], 'objects': r['count']} for r in items]
                       for split, items in [('train', train), ('val', val), ('test', test)]}
        }
        (target / 'split_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    except Exception:
        shutil.rmtree(target)
        raise
    print('SPLIT READY:', target)
    print('No training or model files changed.')


if __name__ == '__main__':
    main()
