"""Постпроцессинг v7: восстановление EXTRA и проверка аномальных перемещений."""
import argparse
import json
from pathlib import Path
from mussel_postprocessing_v5 import run as recover
from mussel_motion_qc_v1 import run as motion_qc
from mussel_motion_swap_v1 import run as motion_swap


def run(folder, min_missing=10, min_extra=10, search_radius=80., max_step=40.,
        start_window=100, area_weight=15., dry_run=False):
    result = recover(folder, min_missing=min_missing, min_extra=min_extra,
                     search_radius=search_radius, max_step=max_step,
                     start_window=start_window, area_weight=area_weight,
                     dry_run=dry_run)
    if not dry_run:
        correction = motion_swap(folder)
        result['motion_corrections'] = correction
        qc = motion_qc(folder)
        result['motion_qc'] = qc
        path = Path(folder) / f'{Path(folder).name}_postprocessing_summary.json'
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Mussel post-processing v6')
    p.add_argument('experiment_folder')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    print(json.dumps(run(a.experiment_folder, dry_run=a.dry_run), indent=2))
