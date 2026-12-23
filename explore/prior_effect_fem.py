"""장기 사전의 효과를 실제 FEM 파이프라인의 초기 탐색에서 잰다(configs/prior_effect_fem.yaml).

실행: python -m explore.prior_effect_fem --config configs/prior_effect_fem.yaml [--n-scenes 6] [--workers 10]
결과: results/<name>/
  rows.csv      (조건, 시드, 장면, 스텝)별: 배경 추정 오차, 지도 RMSE(강성 지도 / 판정 모델을 거친 지도), Dice, 사전이 맞았는지
  summary.csv   (조건, 묶음, 스텝)별 평균. 묶음 = all / prior_right / prior_wrong
  prior_effect.png  누르기 전 ~ 10회의 배경 추정 오차와 지도 RMSE

조건들은 사전 정보만 다르다. 같은 (장면, 꼭짓점)의 FEM 결과는 한 번만 풀어 조건끼리 나눠 쓴다(contact/cache.py).
재는 것
  bg_abs_err   |지도가 추정한 환자 배경 강성 − 실제 배경 강성| [log10 Pa]. 사전이 직접 작용하는 양이다
  raw_rmse     강성 지도(graph GP 평균)와 정답 강성의 RMSE
  head_rmse    판정 모델의 강성 재구성을 거친 지도의 RMSE(관측이 1개 이상이면 사전을 쓰지 않는다)
  dice         판정 모델의 이상 영역 Dice(병변 있는 장면만 평균한다)
  prior_right  사전이 가장 높게 본 장기가 실제 장기와 같은가(flat은 장기를 고르지 않으므로 빈칸)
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
from explore.run_episode import Episode

FIELDS = ["condition", "seed", "scene_id", "organ", "n_inclusions", "step", "prior_right", "prior_p_true_organ",
          "bg_abs_err", "bg_sd", "raw_rmse", "head_rmse", "dice", "n_gt_abnormal"]


def _job(payload):
    cfg, condition, seed, start, stop = payload
    c = copy.deepcopy(cfg["base"])
    c.update(prior=copy.deepcopy(condition["prior"]), seed=seed, scene_seed=cfg["scene_seed"], n_scenes=stop)
    c["tissue"] = {"name": "cached", "params": {"tissue": c["tissue"], "cache_dir": cfg["cache_dir"]}}
    episode = Episode(c)
    rows = []
    for scene in episode.scenes[start:stop]:
        episode.reset(scene)
        probs = episode.prior.organ_probs
        flat = len(set(round(p, 9) for p in probs.values())) == 1
        base = {"condition": condition["name"], "seed": seed, "scene_id": scene.scene_id, "organ": scene.organ,
                "n_inclusions": len(scene.inclusions), "prior_p_true_organ": probs[scene.organ],
                "prior_right": "" if flat else int(max(probs, key=probs.get) == scene.organ),
                "n_gt_abnormal": int(scene.gt_abnormal.sum())}
        for step in range(episode.budget + 1):
            if step:
                episode.next_contact(episode.budget - step + 1)
            raw, head = episode.smap, episode.report_map()
            rows.append({**base, "step": step, "bg_abs_err": abs(raw.background_logE[0] - scene.background_logE),
                         "bg_sd": raw.background_logE[1], "raw_rmse": evaluate(raw, scene)["logE_rmse"],
                         "head_rmse": evaluate(head, scene)["logE_rmse"], "dice": evaluate(head, scene)["dice"]})
    return rows


def summarize(rows):
    out = []
    budget = max(r["step"] for r in rows)
    for condition in dict.fromkeys(r["condition"] for r in rows):
        for group in ("all", "prior_right", "prior_wrong"):
            sel = [r for r in rows if r["condition"] == condition and (
                group == "all" or r["prior_right"] == (1 if group == "prior_right" else 0))]
            if not sel:
                continue
            for step in range(budget + 1):
                s = [r for r in sel if r["step"] == step]
                lesion = [r["dice"] for r in s if r["n_gt_abnormal"] > 0]
                out.append({"condition": condition, "group": group, "step": step, "n_rows": len(s),
                            "n_scenes": len({r["scene_id"] for r in s}),
                            "bg_abs_err": float(np.mean([r["bg_abs_err"] for r in s])),
                            "raw_rmse": float(np.mean([r["raw_rmse"] for r in s])),
                            "head_rmse": float(np.mean([r["head_rmse"] for r in s])),
                            "dice": float(np.mean(lesion)) if lesion else float("nan")})
    return out


def figure(summary, path, upto=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10, "axes.linewidth": 0.8})
    styles = {"flat": ((0, (1, 2)), 1.2, "no organ prior (flat)"), "oracle": ("-", 1.7, "organ known (oracle)"),
              "classifier": ((0, (5, 2)), 1.2, "classifier (confusion matrix)"), "image": ((0, (3, 1, 1, 1)), 1.2, "image inference (always liver)")}
    panels = [("all", "bg_abs_err", "Patient-background error, all scenes"), ("all", "raw_rmse", "Graph-GP map RMSE, all scenes"),
              ("prior_right", "raw_rmse", "Map RMSE, scenes where the prior is right"),
              ("prior_wrong", "raw_rmse", "Map RMSE, scenes where the prior is wrong")]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.1), layout="constrained")
    for ax, (group, key, title) in zip(axes, panels):
        for condition, (ls, lw, label) in styles.items():
            use = "all" if condition == "flat" else group  # flat은 장기를 고르지 않으므로 같은 장면 묶음과 비교할 수 없다. 전체 평균을 기준선으로 둔다
            pts = sorted((r["step"], r[key]) for r in summary if r["condition"] == condition and r["group"] == use and r["step"] <= upto)
            if pts:
                ax.plot(*zip(*pts), color="black", ls=ls, lw=lw, marker="o", ms=2.5, label=label)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("number of presses")
        ax.set_ylabel(r"[$\log_{10}$ Pa]")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run(cfg, out_dir=None, workers=None):
    out_dir = Path(out_dir or Path("results") / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n, chunk = int(cfg["base"]["n_scenes"]), int(cfg.get("scene_chunk", 9))
    start_id = int(cfg["base"]["scenes"]["params"]["scene_id_start"])
    if any(c["prior"]["name"] == "rgb_prior" for c in cfg["conditions"]):
        from perception import scene_rgb
        missing = [s for s in range(start_id, start_id + n)
                   if not (scene_rgb.scene_dir(cfg["perception_root"], s) / "prediction.json").is_file()]
        if missing:
            scene_rgb.perceive_scenes(cfg["base"]["mesh"], missing, cfg["perception_root"], cfg["base"]["contact_region"]["path"])
    jobs = [(cfg, c, s, a, min(a + chunk, n)) for c in cfg["conditions"] for s in c["seeds"] for a in range(0, n, chunk)]
    workers = workers if workers is not None else int(cfg.get("workers", 4))
    if workers <= 1:
        parts = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_job, jobs))
    rows = [r for part in parts for r in part]
    with open(out_dir / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    figure(summary, out_dir / "prior_effect.png")
    return out_dir, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-scenes", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.n_scenes is not None:
        cfg["base"]["n_scenes"] = args.n_scenes
    out, summary = run(cfg, args.out, args.workers)
    print(f"결과: {out}")
    for r in summary:
        if r["step"] in (0, 1, 3, 5, 10, 40):
            print(f"{r['condition']:10} {r['group']:11} {r['step']:2d}회  배경 오차 {r['bg_abs_err']:.4f}  지도 RMSE {r['raw_rmse']:.4f}  "
                  f"판정 후 RMSE {r['head_rmse']:.4f}  Dice {r['dice']:.3f}  (장면 {r['n_scenes']})")


if __name__ == "__main__":
    main()
