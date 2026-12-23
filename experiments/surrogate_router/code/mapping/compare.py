"""C 비교 실험: 같은 장면·같은 정책에서 지도 모델과 사전 조건만 바꿔 접촉 예산별 지표를 비교한다.

실행: python -m mapping.compare --config configs/mapping_compare.yaml
결과: results/<name>/<조건>/seed<s>/metrics.csv, results/<name>/table.md

지표
- dice_abn: 이상이 있는 장면만의 Dice. 이상 없는 장면이 1.0으로 섞여 부풀지 않게 따로 낸다(C-016).
- false_alarm_rate, logE_rmse: 모든 장면
- clean_fp: 이상 없는 장면에서 하나라도 이상으로 칠한 비율
"""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import yaml

from explore.run_episode import run

METRICS = ("dice_abn", "false_alarm_rate", "logE_rmse", "clean_fp")
METRIC_LABELS = {"dice_abn": "Dice(이상 장면)", "false_alarm_rate": "오경보율", "logE_rmse": "logE RMSE", "clean_fp": "깨끗한 장면 오탐"}


def load_rows(metrics_csv: Path, seed: int) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(metrics_csv)):
        has_abn = int(r["n_gt_abnormal"]) > 0
        rows.append({
            "seed": seed,
            "scene_id": int(r["scene_id"]),
            "step": int(r["step"]),
            "has_abn": has_abn,
            "dice_abn": float(r["dice"]) if has_abn else np.nan,
            "false_alarm_rate": float(r["false_alarm_rate"]),
            "logE_rmse": float(r["logE_rmse"]),
            "clean_fp": np.nan if has_abn else float(r["clean_scene_false_positive"]),
        })
    return rows


def run_condition(base: dict, cond: dict, seeds: list[int], budget: int, out_root: Path) -> list[dict]:
    """한 조건을 여러 시드로 돌려 행을 모은다. 시드가 다르면 장면 집합이 다르다."""
    rows = []
    for seed in seeds:
        c = copy.deepcopy(base)
        c.update(copy.deepcopy(cond.get("override", {})))
        c["name"], c["seed"], c["budget"] = cond["name"], seed, budget
        out = run(c, out_root / cond["name"] / f"seed{seed}")
        rows += load_rows(out / "metrics.csv", seed)
    return rows


def mean_sd(vals) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    return (float(v.mean()), float(v.std())) if len(v) else (np.nan, np.nan)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    budgets, seeds = cfg["report_budgets"], cfg["seeds"]
    root = Path(cfg.get("output_root", "results")) / cfg["name"]
    base = cfg["base"]

    lines = [
        f"# {cfg['name']}",
        "",
        f"조건: 장면 {base['n_scenes']}개 × 시드 {seeds}, 정책 {base['policy']['name']}, 조직 {base['tissue']['name']}, "
        f"메시 {base['mesh']['name']}. 값은 장면 평균 ± 표준편차.",
        "",
        "| 조건 | 예산 | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + " |",
        "| --- | --- | " + " | ".join("---" for _ in METRICS) + " |",
    ]
    for cond in cfg["conditions"]:
        rows = run_condition(base, cond, seeds, max(budgets), root)
        for b in budgets:
            sel = [r for r in rows if r["step"] == b]
            cells = [f"{m:.3f} ± {s:.3f}" for m, s in (mean_sd([r[k] for r in sel]) for k in METRICS)]
            lines.append(f"| {cond['name']} | {b} | " + " | ".join(cells) + " |")

    root.mkdir(parents=True, exist_ok=True)
    (root / "table.md").write_text("\n".join(lines) + "\n")
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print("\n".join(lines))
    print(f"\n결과: {root}")


if __name__ == "__main__":
    main()
