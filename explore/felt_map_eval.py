"""강성 지도를 '표면에서 느껴지는 강성'(felt stiffness)을 정답으로 평가한다.

실행: python -m explore.felt_map_eval --config configs/felt_map_pipeline.yaml [--n-scenes 6] [--workers 10]
결과: results/<name>/rows.csv, summary.csv, felt_map.png

배경: 장면의 정답 강성(scene.gt_logE)은 병변 재료 자체의 강성을 표면에 투영한 값이다. 지도가 예측하는 것은
표면을 눌렀을 때 느껴지는 강성이고, 깊이 있는 병변은 표면에서 훨씬 약하게 느껴진다. 두 값은 다르다.
여기서는 누를 수 있는 모든 꼭짓점을 실제 FEM으로 한 번씩 눌러 느껴지는 지도를 만들고(정답. 탐침이 옆면에 걸치는 가장자리 꼭짓점은 뺀다), 예산 안에서
몇 번만 눌러 만든 지도가 그 값을 얼마나 맞히는지 잰다. 느껴지는 지도는 평가에만 쓰고 정책·지도·판정에는 주지 않는다.

재는 것 (모두 log10 Pa, 누를 수 있는 꼭짓점만)
  felt_rmse           강성 지도(graph GP 평균) 대 느껴지는 강성, 전체 꼭짓점
  felt_rmse_unpressed 같은 값을 아직 누르지 않은 꼭짓점에서만(지도가 안 눌러 본 곳을 맞히는가)
  const_rmse_unpressed 비교 기준: 지금까지 잰 값의 중앙값 하나로 전체를 채운 지도
  coverage_2sd        아직 누르지 않은 꼭짓점 중 |오차| ≤ 2·표준편차인 비율(불확실성이 정직한가, 이상적으로 약 0.95)
  head_felt_rmse      판정 모델의 강성 재구성을 거친 지도 대 느껴지는 강성(재구성은 병변 자체의 강성을 겨냥하므로 참고용)
  intrinsic_rmse      강성 지도 대 병변 자체의 강성(기존 지표, 비교용)
설정 형식은 configs/prior_effect_fem.yaml 과 같다. 조건마다 contact_region을 따로 줄 수 있다.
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

from explore.regions import NoContactCandidate
from explore.run_episode import Episode
from haptic.contracts import PressCommand

KEYS = ["felt_rmse", "felt_rmse_unpressed", "const_rmse_unpressed", "coverage_2sd", "head_felt_rmse", "intrinsic_rmse"]
FIELDS = ["condition", "seed", "scene_id", "organ", "n_inclusions", "step", "n_pressable", "felt_range"] + KEYS


def interior_vertices(mesh, margin_m):
    """탐침(반지름 5 mm)이 몸체 옆면에 걸치지 않는 꼭짓점. 가장자리에서는 조직이 옆으로 밀려나 같은 재료도 무르게 느껴진다."""
    xy = mesh.vertices[:, :2]
    return np.flatnonzero(np.all((xy >= xy.min(axis=0) + margin_m - 1e-9) & (xy <= xy.max(axis=0) - margin_m + 1e-9), axis=1))


def felt_map(episode, scene, vertices):
    """주어진 꼭짓점의 느껴지는 강성. 나머지와 누르지 못한 곳은 NaN."""
    felt = np.full(episode.mesh.n_vertices, np.nan)
    for v in vertices:
        v = int(v)
        try:
            result = episode.tissue.press(PressCommand(scene.scene_id, v, episode.max_depth_m, episode.max_force_N))
            felt[v] = episode.estimator(result).logE_hat
        except Exception:  # 탐침이 몸체 옆면 밖으로 나가는 가장자리 꼭짓점
            pass
    return felt


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


def _job(payload):
    cfg, condition, seed, start, stop = payload
    c = copy.deepcopy(cfg["base"])
    c.update(prior=copy.deepcopy(condition["prior"]), seed=seed, scene_seed=cfg["scene_seed"], n_scenes=stop)
    if "contact_region" in condition:
        c["contact_region"] = copy.deepcopy(condition["contact_region"])
    if "mapper_params" in condition:  # 이 조건에서만 바꾸는 지도 설정
        c["mapper"]["params"] = {**c["mapper"]["params"], **condition["mapper_params"]}
    c["tissue"] = {"name": "cached", "params": {"tissue": c["tissue"], "cache_dir": cfg["cache_dir"]}}
    episode = Episode(c)
    rows = []
    for scene in episode.scenes[start:stop]:
        episode.reset(scene)
        felt = felt_map(episode, scene, interior_vertices(episode.mesh, float(cfg.get("felt_margin_m", 0.005))))
        ok = np.isfinite(felt)
        base = {"condition": condition["name"], "seed": seed, "scene_id": scene.scene_id, "organ": scene.organ,
                "n_inclusions": len(scene.inclusions), "n_pressable": int(ok.sum()),
                "felt_range": float(np.nanmax(felt) - np.nanmin(felt))}
        observed, exhausted = [], False
        for step in range(episode.budget + 1):
            if step and not exhausted:
                try:
                    _, obs = episode.next_contact(episode.budget - step + 1)
                    observed.append(obs.logE_hat)
                except NoContactCandidate:
                    exhausted = True
            raw, head = episode.smap, episode.report_map()
            unpressed = ok.copy()
            unpressed[raw.observed_vertices] = False
            err = raw.mean_logE - felt
            rows.append({**base, "step": step,
                         "felt_rmse": _rmse(raw.mean_logE[ok], felt[ok]),
                         "felt_rmse_unpressed": _rmse(raw.mean_logE[unpressed], felt[unpressed]),
                         "const_rmse_unpressed": _rmse(np.full(int(unpressed.sum()), np.median(observed)), felt[unpressed]) if observed else float("nan"),
                         "coverage_2sd": float(np.mean(np.abs(err[unpressed]) <= 2 * raw.sd_logE[unpressed])) if unpressed.any() else float("nan"),
                         "head_felt_rmse": _rmse(head.mean_logE[ok], felt[ok]),
                         "intrinsic_rmse": _rmse(raw.mean_logE, scene.gt_logE)})
    return rows


def summarize(rows):
    out = []
    budget = max(r["step"] for r in rows)
    for condition in dict.fromkeys(r["condition"] for r in rows):
        for group, keep in (("all", lambda r: True), ("lesion", lambda r: r["n_inclusions"] > 0), ("clean", lambda r: r["n_inclusions"] == 0)):
            for step in range(budget + 1):
                s = [r for r in rows if r["condition"] == condition and r["step"] == step and keep(r)]
                if s:
                    out.append({"condition": condition, "group": group, "step": step, "n_scenes": len({r["scene_id"] for r in s}),
                                **{k: float(np.nanmean([r[k] for r in s])) for k in KEYS}})
    return out


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10, "axes.linewidth": 0.8})
    conditions = list(dict.fromkeys(r["condition"] for r in summary))
    line_styles = ["-", (0, (5, 2)), (0, (1, 2)), (0, (3, 1, 1, 1))]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), layout="constrained")

    def curve(condition, key, group="all"):
        pts = sorted((r["step"], r[key]) for r in summary if r["condition"] == condition and r["group"] == group and np.isfinite(r[key]))
        return zip(*pts) if pts else ([], [])

    for i, condition in enumerate(conditions):
        ls = line_styles[i % len(line_styles)]
        axes[0].plot(*curve(condition, "felt_rmse_unpressed"), color="black", ls=ls, lw=1.5, label=f"graph-GP map ({condition})")
        axes[1].plot(*curve(condition, "felt_rmse"), color="black", ls=ls, lw=1.5, label=f"vs felt stiffness ({condition})")
        axes[2].plot(*curve(condition, "coverage_2sd"), color="black", ls=ls, lw=1.5, label=condition)
    first = conditions[0]
    axes[0].plot(*curve(first, "const_rmse_unpressed"), color="gray", lw=1.1, label="constant map (median of presses)")
    axes[1].plot(*curve(first, "intrinsic_rmse"), color="gray", lw=1.1, label=f"vs lesion material stiffness ({first})")
    axes[2].axhline(0.95, color="gray", lw=0.8, ls=(0, (4, 3)))
    axes[0].set_title("Error at vertices not yet pressed", fontsize=10)
    axes[1].set_title("Same map, two ground truths (all vertices)", fontsize=10)
    axes[2].set_title(r"Unpressed vertices within $\pm 2\sigma$", fontsize=10)
    for ax in axes[:2]:
        ax.set_ylabel(r"RMSE [$\log_{10}$ Pa]")
    axes[2].set_ylabel("fraction")
    axes[2].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("number of presses")
        ax.legend(fontsize=7.5, frameon=False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def run(cfg, out_dir=None, workers=None):
    out_dir = Path(out_dir or Path("results") / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    n, chunk = int(cfg["base"]["n_scenes"]), int(cfg.get("scene_chunk", 9))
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
    figure(summary, out_dir / "felt_map.png")
    return out_dir, summary, rows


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
    out, summary, rows = run(cfg, args.out, args.workers)
    print(f"결과: {out}  (누를 수 있는 꼭짓점 {rows[0]['n_pressable']}개)")
    for r in summary:
        if r["step"] in (0, 1, 5, 10, 20, 40):
            print(f"{r['condition']:10} {r['group']:6} {r['step']:2d}회  느껴지는 강성 RMSE {r['felt_rmse']:.4f}  안 누른 곳 {r['felt_rmse_unpressed']:.4f}  "
                  f"(상수 지도 {r['const_rmse_unpressed']:.4f})  ±2σ 안 {r['coverage_2sd']:.2f}  재구성 {r['head_felt_rmse']:.4f}  병변 재료 기준 {r['intrinsic_rmse']:.4f}")


if __name__ == "__main__":
    main()
