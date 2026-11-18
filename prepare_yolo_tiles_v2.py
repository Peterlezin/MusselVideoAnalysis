"""Тайлы v2: положительные + безопасные пустые, с разделением по видео.

Читает готовый balanced split; исходные файлы не изменяет.
"""
from __future__ import annotations
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from PIL import Image
from prepare_yolo_tiles import positions, area, clip, read_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default='dataset/yolo_mussels_v2_split_balanced')
    ap.add_argument('--output', default='dataset/yolo_mussels_tiles_v2')
    ap.add_argument('--tile', type=int, default=640)
    ap.add_argument('--overlap', type=int, default=128)
    ap.add_argument('--min-fraction', type=float, default=0.6)
    ap.add_argument('--min-area', type=float, default=25)
    ap.add_argument('--empty-ratio', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    src, dst = Path(args.source).resolve(), Path(args.output).resolve()
    if not src.is_dir() or not (src / 'split_report.json').exists():
        raise FileNotFoundError(f'Balanced split missing: {src}')
    if dst.exists():
        raise FileExistsError(f'Output already exists: {dst}')
    if not (0 <= args.overlap < args.tile and 0 <= args.empty_ratio <= 1 and 0 <= args.min_fraction <= 1):
        raise ValueError('Invalid tile/overlap/ratio parameters')
    # Валидацию разделения проверяем до создания файлов.
    report = json.loads((src / 'split_report.json').read_text(encoding='utf-8'))
    source_sets = {s: {str(r['source']).replace('\\','/').casefold() for r in report['splits'][s]} for s in ('train','val','test')}
    if any(source_sets[a] & source_sets[b] for a,b in (('train','val'),('train','test'),('val','test'))):
        raise ValueError('Source video leakage between splits')
    if len(report['splits']['train']) != 35 or len(report['splits']['val']) != 6 or len(report['splits']['test']) != 9:
        raise ValueError('Unexpected split sizes; inspect before proceeding')
    rng = random.Random(args.seed)
    totals = Counter()
    records = []
    stride = args.tile - args.overlap
    for split in ('train','val'):
        img_dir, lab_dir = src/'images'/split, src/'labels'/split
        for im_path in sorted(img_dir.iterdir()):
            if im_path.suffix.lower() not in ('.png','.jpg','.jpeg','.tif','.tiff','.bmp'):
                continue
            with Image.open(im_path) as source_image:
                im = source_image.convert('RGB')
            width, height = im.size
            polygons = read_labels(lab_dir/(im_path.stem+'.txt'), width, height)
            positive, safe_empty = [], []
            for y in positions(height,args.tile,stride):
                for x in positions(width,args.tile,stride):
                    tw,th = min(width,args.tile),min(height,args.tile)
                    lines = []
                    intersects_any = False
                    for poly in polygons:
                        clipped = clip(poly,x,y,x+tw,y+th)
                        clipped_area = area(clipped)
                        if clipped_area > 1e-6:
                            intersects_any = True
                        if len(clipped) < 3 or clipped_area < args.min_area or clipped_area/area(poly) < args.min_fraction:
                            continue
                        coords = []
                        for px,py in clipped:
                            coords += [min(1,max(0,(px-x)/tw)),min(1,max(0,(py-y)/th))]
                        lines.append('0 '+' '.join(f'{v:.6f}' for v in coords))
                    item = (im_path, im, x,y,tw,th,lines)
                    if lines:
                        positive.append(item)
                    elif not intersects_any:
                        safe_empty.append(item)
                    else:
                        totals[f'{split}_ambiguous_skipped'] += 1
            # Ограничиваем фоновые примеры на уровне каждого кадра, чтобы
            # они не концентрировались в нескольких малоплотных видеозаписях.
            n_empty = min(len(safe_empty), math.floor(len(positive)*args.empty_ratio))
            rng.shuffle(safe_empty)
            selected = positive + safe_empty[:n_empty]
            for path, image, x,y,tw,th,lines in selected:
                stem=f'{path.stem}__x{x:04d}_y{y:04d}'
                out_img=dst/'images'/split/(stem+'.png')
                out_lab=dst/'labels'/split/(stem+'.txt')
                out_img.parent.mkdir(parents=True,exist_ok=True)
                out_lab.parent.mkdir(parents=True,exist_ok=True)
                crop=image.crop((x,y,x+tw,y+th))
                if crop.size != (args.tile,args.tile):
                    padded=Image.new('RGB',(args.tile,args.tile))
                    padded.paste(crop,(0,0))
                    crop=padded
                crop.save(out_img,compress_level=3)
                out_lab.write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
                records.append(dict(split=split,source_image=path.name,tile_image=out_img.name,x=x,y=y,objects=len(lines),empty=not bool(lines)))
                totals[f'{split}_tiles']+=1
                totals[f'{split}_objects']+=len(lines)
                if not lines: totals[f'{split}_empty']+=1
            totals[f'{split}_frames']+=1
            totals[f'{split}_empty_candidates']+=len(safe_empty)
    (dst/'data.yaml').write_text(f"path: '{dst.as_posix()}'\ntrain: images/train\nval: images/val\nnames:\n  0: mussel\n",encoding='utf-8')
    (dst/'tiles_manifest.json').write_text(json.dumps(dict(source=str(src),tile_size=args.tile,overlap=args.overlap,empty_ratio=args.empty_ratio,seed=args.seed,tiles=records),ensure_ascii=False,indent=2),encoding='utf-8')
    print('DATASET READY:',dst)
    for s in ('train','val'):
        print(f"{s.upper()}: {totals[s+'_frames']} frames, {totals[s+'_tiles']} tiles, "
              f"{totals[s+'_objects']} polygon instances, {totals[s+'_empty']} empty tiles "
              f"({totals[s+'_empty_candidates']} candidates), {totals[s+'_ambiguous_skipped']} ambiguous skipped")
    print('TEST unchanged in balanced split:',len(report['splits']['test']),'frames')
    print('Overlapping tiles duplicate polygon instances; these are not unique animals.')

if __name__=='__main__':
    main()
