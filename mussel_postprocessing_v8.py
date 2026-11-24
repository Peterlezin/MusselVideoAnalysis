"""Постпроцессинг v8: v7 + диагностические предложения для EXTRA."""
import argparse
import json
from pathlib import Path
from mussel_postprocessing_v7 import run as run_v7
from mussel_fragment_review_v1 import run as review
from mussel_population_review_v1 import run as population_review


def run(folder, **kwargs):
    result = run_v7(folder, **kwargs)
    if not kwargs.get('dry_run', False):
        result['fragment_review'] = review(folder)
        result['population_review'] = population_review(folder)
        p = Path(folder) / f'{Path(folder).name}_postprocessing_summary.json'
        p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    print(json.dumps(run(args.folder, dry_run=args.dry_run), indent=2))
