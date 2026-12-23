"""Unchanged traced episode/aggregation with acquisition diagnostics.

The shared worker is imported from the frozen trace executor. This module only
extends CSV serialization. Candidate calculations add no physical contacts.
"""
from __future__ import annotations

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import yaml

from explore import dataset
from explore.run_experiment import CURVE_FIELDS, SCENE_FIELDS
from explore.traced_experiment import _job, TRACE_FIELDS as ORIGINAL_TRACE_FIELDS

TRACE_FIELDS = [*ORIGINAL_TRACE_FIELDS, 'recovery_vertex',
                'acquisition_kind', 'acquisition_score', 'legacy_boundary_vertex']


def run_experiment(cfg: dict, out_dir: Path | None = None, workers: int | None = None) -> Path:
    out_dir = Path(out_dir or Path(cfg.get('output_root', 'results')) / cfg['name'])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset.build(cfg)
    dataset.save(ds, out_dir / 'dataset.npz')
    (out_dir / 'dataset_card.md').write_text(dataset.card(ds, cfg))
    jobs = [(cfg, method, prior, seed, ds['felt'])
            for method in cfg['methods'] for prior in cfg['priors'] for seed in cfg['seeds']]
    workers = workers if workers is not None else int(cfg.get('workers', 4))
    results = []
    if workers <= 1:
        for job in jobs:
            results.append(_job(job))
            print(f'Completed {len(results)}/{len(jobs)}: {job[1]["name"]}/{job[2]["name"]}/{job[3]}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(_job, jobs):
                results.append(result)
                print(f'Completed {len(results)}/{len(jobs)}', flush=True)
    for filename, fields, position in [('curve.csv', CURVE_FIELDS, 0),
                                       ('metrics.csv', SCENE_FIELDS, 1),
                                       ('decisions.csv', TRACE_FIELDS, 2)]:
        with (out_dir / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, restval='')
            writer.writeheader()
            for result in results:
                writer.writerows(result[position])
    (out_dir / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f'결과: {run_experiment(cfg, workers=args.workers)}')


if __name__ == '__main__':
    main()
