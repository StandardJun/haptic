"""극단 사례 점검: 장면 생성 규칙만 바꿔 가며 같은 실험을 돌리고 사례별 표를 만든다. docs/DECISIONS.md D-015.

실행: python -m explore.stress --config configs/stress.yaml
결과: results/stress/<사례>/ (curve.csv 등, run_experiment와 같음), results/stress/table.md

설정 파일은 run_experiment 형식에 cases를 더한 것이다. cases의 각 항목은 {name, note, scenes: {장면 생성기 params}}.
사례는 평균 내지 않고 따로 보고한다. 이 결과를 보고 계수를 고르지 않는다(확인용).
"""

from __future__ import annotations

import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import yaml

from explore.run_experiment import run_experiment

COLUMNS = [("detect_rate", "탐지율"), ("dice_abn", "Dice(투영 정답)"), ("clean_fp", "깨끗한 장면 오탐"), ("felt_rmse", "지도 RMSE")]


def _mean_curve(path: Path) -> dict:
    """{(method, prior, step): {지표: 시드 평균}}"""
    acc: dict = {}
    for r in csv.DictReader(open(path)):
        d = acc.setdefault((r["method"], r["prior"], int(r["step"])), {k: [] for k, _ in COLUMNS})
        for k, _ in COLUMNS:
            d[k].append(float(r[k]))
    return {key: {k: float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan") for k, v in d.items()} for key, d in acc.items()}


def run(cfg: dict, workers: int | None = None) -> Path:
    root = Path(cfg.get("output_root", "results")) / cfg["name"]
    lines = [f"# {cfg['name']}: 극단 사례 점검", "",
             f"조건: 사례마다 장면 {cfg['base']['n_scenes']}개(scene_seed {cfg['scene_seed']}) × 시드 {cfg['seeds']}, 조직 {cfg['base']['tissue']['name']}. "
             "값은 시드 평균. 탐지율과 Dice는 이상이 있는 장면만, 오탐은 이상 없는 장면만.", ""]
    for case in cfg["cases"]:
        c = copy.deepcopy({k: v for k, v in cfg.items() if k != "cases"})
        c["name"] = f"{cfg['name']}/{case['name']}"
        scenes = copy.deepcopy(c["base"]["scenes"])
        scenes["params"] = {**scenes.get("params", {}), **case.get("scenes", {})}
        c["base"]["scenes"] = scenes
        out = run_experiment(c, workers=workers)
        curve = _mean_curve(out / "curve.csv")
        lines += [f"## {case['name']}", "", case.get("note", ""), "",
                  "| 방법 | 사전 | 예산 | " + " | ".join(label for _, label in COLUMNS) + " |",
                  "| --- | --- | --- | " + " | ".join("---" for _ in COLUMNS) + " |"]
        for m in cfg["methods"]:
            for p in cfg["priors"]:
                for b in cfg["budgets"]:
                    d = curve[(m["name"], p["name"], b)]
                    lines.append(f"| {m['name']} | {p['name']} | {b} | " + " | ".join(f"{d[k]:.3f}" for k, _ in COLUMNS) + " |")
        lines.append("")
    root.mkdir(parents=True, exist_ok=True)
    (root / "table.md").write_text("\n".join(lines))
    return root


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/stress.yaml")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    out = run(yaml.safe_load(open(args.config)), workers=args.workers)
    print((out / "table.md").read_text())
    print(f"결과: {out}")


if __name__ == "__main__":
    main()
