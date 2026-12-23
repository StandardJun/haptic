"""실험 실행기: 방법(정책) × 사전 조건 × 시드를 같은 장면에서 돌린다.

실행: python -m explore.run_experiment --config configs/baseline.yaml
결과: results/<name>/
  curve.csv    (방법, 사전, 시드, 스텝)별 장면 평균. 접촉 횟수에 따른 성능 곡선용
  metrics.csv  (방법, 사전, 시드, 장면)별 지표. 보고 예산과 스텝 0만
  config.yaml  사용한 설정
  dataset.npz, dataset_card.md  평가에 쓴 합성 데이터셋(장면, 정답, 느껴지는 강성 지도)

지표 (docs/EVALUATION.md)
- felt_rmse: 추정 지도와 느껴지는 강성 지도의 RMSE [log10 Pa]. 지도 일치의 주 지표
- dice_felt: 느껴질 수 있는 이상 영역과의 Dice(그런 영역이 있는 장면만)
- auroc: p_abnormal이 이상 꼭짓점을 정상보다 높게 매기는 정도(이상 장면만)
- sd_coverage: |평균 − 느껴지는 값| ≤ 2·sd인 꼭짓점 비율
- detect_rate: 이상이 있는 장면 중 예측이 정답 이상 영역과 한 꼭짓점이라도 겹친 비율(탐지율). 오탐과 함께 본다
- dice_abn: 이상이 있는 장면만의 Dice
- dice_all: 모든 장면의 Dice(이상 없는 장면을 맞히면 1.0)
- clean_fp: 이상 없는 장면 중 하나라도 이상으로 칠한 비율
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
from explore.run_episode import run_rows

TAGS = ["method", "prior", "seed"]
CURVE_FIELDS = TAGS + ["step", "felt_rmse", "detect_rate", "dice_abn", "dice_felt", "auroc", "sd_coverage", "clean_fp", "false_alarm_rate",
                       "logE_rmse", "dice_all", "n_scenes", "n_abn_scenes", "n_felt_scenes", "actual_contacts", "early_stop_rate"]
SCENE_FIELDS = TAGS + ["scene_id", "organ", "n_inclusions", "step", "felt_rmse", "dice", "detected", "felt_dice", "auroc", "sd_coverage",
                       "false_alarm_rate", "logE_rmse", "clean_scene_false_positive", "n_pred_abnormal", "n_gt_abnormal", "n_felt_abnormal",
                       "candidate_count", "actual_contacts", "termination_reason"]


def _budget_rows(rows, max_budget):
    """Carry stopped scenes' last estimates forward, without inventing presses.

    Here step is the offered budget; actual_contacts remains the number really
    executed. Otherwise empty/exhausted scenes disappear and bias later means.
    The episode runner's raw CSV always contains only actual contacts.
    """
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene_id"]].append(row)
    out = []
    for scene_rows in by_scene.values():
        lookup = {row["step"]: row for row in scene_rows}
        last = lookup[0]
        for step in range(max_budget + 1):
            if step in lookup:
                last = lookup[step]
                out.append(last)
            else:
                out.append({**last, "step": step, "vertex_id": "", "logE_hat": "", "obs_sd_logE": "", "contact_allowed": ""})
    return out


def _job(payload) -> tuple[list[dict], list[dict]]:
    cfg, method, prior, seed, felt = payload
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(prior.get("override", {})))
    c.update(policy=method["policy"], seed=seed, scene_seed=cfg["scene_seed"], budget=max(cfg["budgets"]),
             name=f"{method['name']}_{prior['name']}_{seed}")
    if method.get("prediction_head"):  # 학습된 판정 단계(explore/anomaly_head.py). 정책·지도는 그대로, 보고하는 p_abnormal만 바뀐다
        c["prediction_head"] = method["prediction_head"]
    region = c.get("contact_region") is not None
    if method.get("per_budget"):
        # 남은 횟수를 아는 정책은 총 예산에 따라 누르는 순서가 달라진다. 보고 예산마다 에피소드를 따로 돌리고 마지막 스텝만 남긴다.
        rows = []
        for i, b in enumerate(sorted(cfg["budgets"])):
            c["budget"] = b
            part = run_rows(c, felt)
            if region:  # 후보가 떨어져 일찍 끝난 장면도 예산 b의 행으로 남긴다
                part = _budget_rows(part, b)
            rows += [r for r in part if r["step"] == b or (i == 0 and r["step"] == 0)]
    else:
        rows = run_rows(c, felt)
        if region:
            rows = _budget_rows(rows, c["budget"])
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
            "actual_contacts": np.mean([r["actual_contacts"] for r in sel]),
            "early_stop_rate": np.mean([r["actual_contacts"] < step for r in sel]),
        })
    keep = set(cfg["budgets"]) | {0}
    scene_rows = [{**tag, **{k: r[k] for k in SCENE_FIELDS if k not in TAGS}} for r in rows if r["step"] in keep]
    return curve, scene_rows


def run_experiment(cfg: dict, out_dir: Path | None = None, workers: int | None = None) -> Path:
    out_dir = Path(out_dir or Path(cfg.get("output_root", "results")) / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = dataset.build(cfg)  # 장면 + 느껴지는 강성 지도. 모든 방법이 같은 것을 쓴다
    dataset.save(ds, out_dir / "dataset.npz")
    (out_dir / "dataset_card.md").write_text(dataset.card(ds, cfg))
    jobs = [(cfg, m, p, s, ds["felt"]) for m in cfg["methods"] for p in cfg["priors"] for s in cfg["seeds"]]
    workers = workers if workers is not None else int(cfg.get("workers", 4))
    if workers <= 1:
        results = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_job, jobs))

    with open(out_dir / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        w.writeheader()
        for curve, _ in results:
            w.writerows(curve)
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCENE_FIELDS)
        w.writeheader()
        for _, scene_rows in results:
            w.writerows(scene_rows)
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
