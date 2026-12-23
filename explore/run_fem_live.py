"""실제 FEM으로 누르면서 전체 파이프라인(Perception 사전 → Exploration 정책 → Contact FEM → Mapping 지도 → 판정)을 돌린다.

실행: python -m explore.run_fem_live --config configs/d_fem_live.yaml [--n-scenes 3] [--workers 6]
결과: results/<name>/
  metrics.csv  (사전, 시드, 장면, 스텝)별 지표와 누른 위치
  summary.csv  (사전, 판정, 스텝)별 평균. 판정 raw = 강성 지도 그대로, head = 판정 모델을 거친 지도
  config.yaml  사용한 설정

explore/run_experiment.py를 쓰지 않는 이유: 그 실행기는 모든 꼭짓점을 한 번씩 눌러 '느껴지는 강성 지도'를 만드는데,
FEM은 가장자리 꼭짓점을 누를 수 없다(탐침이 몸체 옆면 밖으로 나간다).
집계: Dice는 이상이 있는 장면, 정상 위치 오경보율·강성 RMSE는 모든 장면, 정상 장면 오탐은 이상이 없는 장면의 평균.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from explore.metrics import evaluate
from explore.regions import NoContactCandidate
from explore.run_episode import Episode

FIELDS = ["prior", "seed", "scene_id", "organ", "n_inclusions", "step", "vertex_id", "logE_hat", "output",
          "dice", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive", "n_pred_abnormal", "n_gt_abnormal"]
KEYS = ["dice", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive", "n_pred_abnormal", "n_gt_abnormal"]


def _job(payload):
    cfg, prior, seed, scene_slice = payload
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(prior["override"]))
    c.update(seed=seed, scene_seed=cfg["scene_seed"])
    episode = Episode(c)
    rows = []
    for scene in episode.scenes[scene_slice]:
        episode.reset(scene)
        base = {"prior": prior["name"], "seed": seed, "scene_id": scene.scene_id, "organ": scene.organ,
                "n_inclusions": len(scene.inclusions)}
        exhausted = False
        for step in range(episode.budget + 1):
            vertex, logE = "", ""
            if step and not exhausted:
                try:
                    result, obs = episode.next_contact(episode.budget - step + 1)
                    vertex, logE = result.command.vertex_id, obs.logE_hat
                except NoContactCandidate:
                    # 허용된 접촉 위치가 예산보다 적은 장면(A가 영상에서 추론한 영역을 쓸 때). 더 누르지 않고
                    # 마지막 지도를 남은 스텝에 그대로 둔다(explore.run_experiment._budget_rows와 같은 규칙).
                    exhausted = True
            for output, smap in (("raw", episode.smap), ("head", episode.report_map())):
                m = evaluate(smap, scene)
                rows.append({**base, "step": step, "vertex_id": vertex, "logE_hat": logE, "output": output,
                             **{k: m[k] for k in KEYS}})
    return rows


def summarize(rows, steps):
    out = []
    for prior in sorted({r["prior"] for r in rows}):
        for output in ("raw", "head"):
            for step in steps:
                sel = [r for r in rows if r["prior"] == prior and r["output"] == output and r["step"] == step]
                abn = [r for r in sel if r["n_gt_abnormal"] > 0]
                clean = [r for r in sel if r["n_gt_abnormal"] == 0]
                out.append({"prior": prior, "output": output, "step": step,
                            "dice_abn": np.mean([r["dice"] for r in abn]) if abn else np.nan,
                            "false_alarm_rate": np.mean([r["false_alarm_rate"] for r in sel]),
                            "logE_rmse": np.mean([r["logE_rmse"] for r in sel]),
                            "clean_fp": np.mean([r["clean_scene_false_positive"] for r in clean]) if clean else np.nan,
                            "n_rows": len(sel), "n_abn": len(abn), "n_clean": len(clean)})
    return out


def run(cfg, out_dir=None, workers=None):
    out_dir = Path(out_dir or Path(cfg.get("output_root", "results")) / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(cfg["base"]["n_scenes"])
    chunk = int(cfg.get("scene_chunk", 10))
    jobs = [(cfg, p, s, slice(a, min(a + chunk, n))) for p in cfg["priors"] for s in cfg["seeds"] for a in range(0, n, chunk)]
    workers = workers if workers is not None else int(cfg.get("workers", 4))
    if workers <= 1:
        parts = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_job, jobs))
    rows = [r for part in parts for r in part]
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, [s for s in cfg["report_steps"] if s <= int(cfg["base"]["budget"])])
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out_dir, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-scenes", type=int, default=None, help="장면 수를 줄여 빠르게 확인")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.n_scenes is not None:
        cfg["base"]["n_scenes"] = args.n_scenes
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    out, summary = run(cfg, args.out, args.workers)
    print(f"결과: {out}")
    for r in summary:
        print(f"{r['prior']:9} {r['output']:5} {r['step']:3d}회  Dice {r['dice_abn']:.3f}  오경보 {100 * r['false_alarm_rate']:.3f}%  "
              f"RMSE {r['logE_rmse']:.4f}  정상 장면 오탐 {r['clean_fp']:.2f}")


if __name__ == "__main__":
    main()
