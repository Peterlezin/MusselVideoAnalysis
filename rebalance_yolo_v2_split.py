"""Перераспределение v2 по роликам без изменения training_pool и прежних датасетов."""
from __future__ import annotations
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from prepare_yolo_dataset import load_records

BASE = Path(__file__).resolve().parent
OLD = BASE / 'dataset/yolo_mussels_v2_split/split_report.json'
OUT = BASE / 'dataset/yolo_mussels_v2_split_balanced'

def main():
    if OUT.exists():
        raise FileExistsError(f'Output exists: {OUT}')
    report = json.loads(OLD.read_text(encoding='utf-8'))
    records, errors, warnings = load_records()
    if errors:
        raise ValueError('\n'.join(errors))
    # Восстанавливаем плотность старого тестового ролика только в новом отчёте.
    for r in records:
        if Path(str(r['source_display'])).stem.casefold() == '082324aa' and r['density'] is None:
            r['density'] = 40
    by_source = defaultdict(list)
    for r in records:
        by_source[r['source']].append(r)
    locked = {s.replace('\\', '/').casefold() for s in report['locked_test_sources']}
    if len(locked) != 3 or not locked.issubset(by_source):
        raise ValueError('Locked test sources do not match the current training pool')
    rest = {s: items for s, items in by_source.items() if s not in locked}
    # Валидация: один независимый ролик плотности 20 и один плотности 40.
    # Ролик 082324AA с 8 кадрами оставляем в обучении.
    chosen = {}
    for density in (20, 40):
        options = [(s, items) for s, items in rest.items()
                   if {r['density'] for r in items} == {density}
                   and Path(str(items[0]['source_display'])).stem.casefold() != '082324aa']
        if not options:
            raise ValueError(f'No eligible video for validation at density {density}')
        # Детерминированный выбор, предпочтительно ролик из трёх кадров.
        options.sort(key=lambda pair: (abs(len(pair[1])-3), pair[0]))
        chosen[density] = options[0][0]
    val_sources = set(chosen.values())
    splits = {
        'train': [r for r in records if r['source'] not in locked | val_sources],
        'val': [r for r in records if r['source'] in val_sources],
        'test': [r for r in records if r['source'] in locked],
    }
    if sum(map(len, splits.values())) != len(records):
        raise ValueError('Frame counts do not match')
    train_densities = {r['density'] for r in splits['train']}
    if train_densities != {5, 10, 15, 20, 30, 40, 50}:
        raise ValueError(f'Train does not cover all densities: {train_densities}')
    for name, items in splits.items():
        print(f'{name.upper()}: {len(items)} frames, {len({r["source"] for r in items})} videos, '
              f'{sum(r["count"] for r in items)} mussels; densities='
              f'{dict(sorted(Counter(r["density"] for r in items).items()))}')
    print('Validation sources:', *[str(rest[s][0]['source_display']) for s in sorted(val_sources)], sep='\n  ')
    print('Locked test sources:', len(locked))
    OUT.mkdir(parents=True)
    try:
        for split, items in splits.items():
            images = OUT / 'images' / split
            labels = OUT / 'labels' / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for r in items:
                shutil.copy2(r['image'], images / r['image'].name)
                shutil.copy2(r['label'], labels / (r['image'].stem + '.txt'))
        (OUT / 'data.yaml').write_text(
            f'path: {json.dumps(OUT.as_posix())}\ntrain: images/train\nval: images/val\n'
            'test: images/test\nnames:\n  0: mussel\n', encoding='utf-8')
        out_report = {
            'source_split_report': str(OLD),
            'locked_test_sources': sorted(locked),
            'density_correction': {'082324AA': 40},
            'splits': {name: [dict(image=r['image'].name, source=r['source_display'],
                                  density=r['density'], objects=r['count']) for r in items]
                       for name, items in splits.items()}
        }
        (OUT / 'split_report.json').write_text(
            json.dumps(out_report, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception:
        shutil.rmtree(OUT)
        raise
    print('SPLIT READY:', OUT)
    print('Source data and previous split unchanged.')

if __name__ == '__main__':
    main()
