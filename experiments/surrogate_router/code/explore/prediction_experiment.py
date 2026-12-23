"""Prediction-head comparison; raw trajectories and original aggregation preserved.

One H=40 trajectory per scene; other budgets are prefixes. No extra expert contacts.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # 프로세스 병렬과 BLAS 스레드가 겹치지 않게(numpy import 전)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from explore import dataset
from explore.prediction_episode import run_rows
from explore.run_experiment import TAGS, CURVE_FIELDS, SCENE_FIELDS

TRACE_FIELDS = TAGS + ["scene_id", "step", "peak_probability", "boundary_vertices",
    "uncertain_fraction", "mean_sd", "uncovered_fraction", "belief_change", "mode", "reason",
    "coverage_vertex", "uncertainty_vertex", "boundary_vertex", "selected_vertex",
    "focus_run_before", "cooldown_before", "recovery_vertex"]


def _job(payload) -> tuple[list[dict], list[dict]]:
    cfg, method, prior, seed, felt = payload
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(prior.get("override", {})))
    c.update(policy=method["policy"], seed=seed, scene_seed=cfg["scene_seed"], budget=max(cfg["budgets"]),
             name=f"{method['name']}_{prior['name']}_{seed}")
    c["prediction_head"] = method.get("prediction_head")
    trace = []
    if method.get("per_budget"):
        raise ValueError("Trace study requires one horizon; use episode prefixes")
    rows = run_rows(c, felt, decision_trace=trace)
    tag = {"method": method["name"], "prior": prior["name"], "seed": seed}

    by_step = defaultdict(list)
    for r in rows:
        by_step[r["step"]].append(r)
    curve = []
    for step, sel in sorted(by_step.items()):
        abn = [r for r in sel if r["n_gt_abnormal"] > 0]
        clean = [r for r in sel if r["n_gt_abnormal"] == 0]
        feltable = [r for r in sel if r["n_felt_abnormal"] > 0]
        curve.append({
            **tag, "step": step,
            "felt_rmse": np.mean([r["felt_rmse"] for r in sel]),
            "dice_felt": np.mean([r["felt_dice"] for r in feltable]) if feltable else np.nan,
            "auroc": np.mean([r["auroc"] for r in abn]) if abn else np.nan,
            "sd_coverage": np.mean([r["sd_coverage"] for r in sel]),
            "n_felt_scenes": len(feltable),
            "dice_abn": np.mean([r["dice"] for r in abn]) if abn else np.nan,
            "detect_rate": np.mean([r["detected"] for r in abn]) if abn else np.nan,
            "dice_all": np.mean([r["dice"] for r in sel]),
            "false_alarm_rate": np.mean([r["false_alarm_rate"] for r in sel]),
            "logE_rmse": np.mean([r["logE_rmse"] for r in sel]),
            "clean_fp": np.mean([r["clean_scene_false_positive"] for r in clean]) if clean else np.nan,
            "n_scenes": len(sel), "n_abn_scenes": len(abn),
        })
    keep = set(cfg["budgets"]) | {0}
    scene_rows = [{**tag, **{k: r[k] for k in SCENE_FIELDS if k not in TAGS}} for r in rows if r["step"] in keep]
    return curve, scene_rows, [{**tag, **r} for r in trace]


def run_experiment(cfg: dict, out_dir: Path | None = None, workers: int | None = None) -> Path:
    out_dir = Path(out_dir or Path(cfg.get("output_root", "results")) / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset.build(cfg)  # 장면 + 느껴지는 강성 지도. 모든 방법이 같은 것을 쓴다
    dataset.save(ds, out_dir / "dataset.npz")
    (out_dir / "dataset_card.md").write_text(dataset.card(ds, cfg))
    jobs = [(cfg, m, p, s, ds["felt"]) for m in cfg["methods"] for p in cfg["priors"] for s in cfg["seeds"]]
    workers = workers if workers is not None else int(cfg.get("workers", 4))
    if workers <= 1:
        results = []
        for j in jobs:
            results.append(_job(j))
            print(f"Completed {len(results)}/{len(jobs)}: {j[1]['name']}/{j[2]['name']}/{j[3]}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = []
            for result in ex.map(_job, jobs):
                results.append(result)
                print(f"Completed {len(results)}/{len(jobs)}", flush=True)

    with open(out_dir / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        w.writeheader()
        for curve, _, _ in results:
            w.writerows(curve)
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCENE_FIELDS)
        w.writeheader()
        for _, scene_rows, _ in results:
            w.writerows(scene_rows)
    with open(out_dir / "decisions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
        w.writeheader()
        for _, _, traces in results:
            w.writerows(traces)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    out = run_experiment(cfg, workers=args.workers)
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
