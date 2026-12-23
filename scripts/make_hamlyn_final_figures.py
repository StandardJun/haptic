"""Hamlyn 최종 평가의 발표용 그림(영어, STIX, 300 dpi, 제목 줄 없음)과 그 숫자(CSV)를 만든다.

실행(저장소 루트): python scripts/make_hamlyn_final_figures.py [--out docs/figs/hamlyn_final]
먼저 필요한 것
    python scripts/summarize_hamlyn_final.py                         experiments/hamlyn_final/eval/*.csv, median_scene.json
    results/hamlyn_final/maps_eval/<장면>__<조건>__s<시드>.npz        explore.hamlyn_final_eval --maps (저장소에 올리지 않는다)
만드는 것(<out>/, 숫자는 <out>/data/)
    schematic_overview_hamlyn.png    Hamlyn 흐름의 전체 도식. 점선 상자와 점선 화살표는 합성인 부분(조직 강성, 병변, 누르기)
    hamlyn_final_curves.png          접촉 횟수별 Dice(사전 조건 셋)와 지도 RMSE
    felt_map_final_<조건>.png             지도 오차: graph GP 대 측정값 중앙값 (모든 꼭짓점). 조건 = no_prior, perception
    felt_map_vs_interpolation_<조건>.png  같은 접촉 위치·같은 측정값에서 graph GP 대 역거리 / 최근접 보간 / 중앙값 (안 누른 꼭짓점)
    felt_map_vs_interpolation_combined.png  위 두 장을 한 장으로: graph GP(사전 없음, Perception 사전), 역거리 보간, 중앙값
    stiffness_mapping_hamlyn_median.png   중앙값 장면의 0·5·10·20·40회 지도 평균과 불확실성, 정답
    decomposition_hamlyn_<장면>.png       같은 장면의 40회 뒤 b, g(v), f(v), 정답
중앙값 장면을 고른 기준은 experiments/hamlyn_final/eval/median_scene.json 에 있다.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_final_deck_figures as deck  # noqa: E402  (rcParams: STIX, 300 dpi)
import make_presentation_schematics as sch  # noqa: E402

EVAL = ROOT / "experiments" / "hamlyn_final" / "eval"
CONDITION_LABELS = {"no_prior": "no prior", "perception": "Perception prior", "organ_known": "organ known"}
STYLES = {"no_prior": "--", "perception": "-", "organ_known": ":"}


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def threshold():
    """문턱용 장면에서 고정한 문턱 k (experiments/hamlyn_final/threshold/selected.json)."""
    return float(json.loads((EVAL.parent / "threshold" / "selected.json").read_text(encoding="utf-8"))["selected"])


def number(value):
    return float(value) if value != "" else np.nan


def schematic(out):
    box, arrow, line = sch.box, sch.arrow, sch.line
    fig, ax = sch.canvas(11.5, 7.0)
    # 위 줄: 합성 조직(점선) / 영상 → Perception → 장기 사전, 3D 표면 → FEM 블록
    box(ax, 5, 49.5, 12.5, 8, "Synthetic tissue", ["background stiffness,", r"one lesion ($6\times$)"], dashed=True, size=8.3)
    box(ax, 20.5, 49.5, 13.5, 8, "Laparoscopic video", ["Hamlyn stereo frame"], size=8.3, title_size=10)
    box(ax, 37, 49.5, 15.5, 8, "Perception", ["SegFormer-B0:", "organ mask, organ class"], size=8.5)
    box(ax, 55.5, 54.2, 15.5, 5, "Organ prior", [r"$p(o)$; $\mu_o,\ \sigma_o$ from literature"], size=8, title_size=10)
    box(ax, 55.5, 47.8, 15.5, 5, "3D surface", ["stereo depth inside the mask"], size=8.3, title_size=10)
    box(ax, 74, 47.8, 15, 5, "FEM block", [r"$15\times15$ top mesh $\mathcal{M}$, 40 mm"], size=8.3, title_size=10)
    arrow(ax, (34, 53.5), (37, 53.5))
    arrow(ax, (52.5, 55), (55.5, 56.7))
    arrow(ax, (52.5, 52), (55.5, 50.3))
    arrow(ax, (71, 50.3), (74, 50.3))
    sch.legend(ax, 76, 60, [(False, "from the video; online data flow"), (True, "synthetic: tissue, lesion, presses")], size=8)
    # 반복
    ax.add_patch(Rectangle((5.5, 17.5), 92.5, 22, fc="none", ec=sch.K, lw=0.9, ls=(0, (4, 3)), zorder=1))
    ax.text(7, 19.3, r"repeat for $t = 1,\ \ldots,\ T$  (contact budget $T = 40$)", fontsize=8.5, style="italic")
    box(ax, 9, 24, 21, 10, "Exploration", [r"next vertex $v_t \in \mathcal{M}$", "budget-aware straddle:", "uncertainty vs. boundary"])
    box(ax, 40, 24, 23, 10, "Contact physics", [r"simulated FEM press $\rightarrow F(\delta)$", r"Hertz fit $\rightarrow \log_{10}\hat{E}$, minus the",
                                              "homogeneous press at the same vertex"], dashed=True, size=8.3)
    box(ax, 73, 24, 22, 10, "Stiffness mapping", [r"$f(v)=b+g(v)$, graph GP on $\mathcal{M}$", r"$\mu(v),\ \sigma(v)$"])
    arrow(ax, (30, 29), (40, 29), label=r"$v_t$, depth")
    arrow(ax, (63, 29), (73, 29), label=r"$y_t$")
    line(ax, [(81, 34), (81, 37), (22, 37)])
    arrow(ax, (22, 37), (22, 34))
    ax.text(51.5, 38.1, r"updated map $S_t$", ha="center", fontsize=8.5)
    # 표면 메시와 사전이 반복으로 들어간다
    arrow(ax, (81.5, 47.8), (81.5, 39.5))
    ax.text(80.5, 43.6, r"surface mesh $\mathcal{M}$", ha="right", va="center", fontsize=8.5)
    line(ax, [(71, 55.2), (92, 55.2)])
    arrow(ax, (92, 55.2), (92, 34))
    ax.text(93, 43.6, "prior", ha="left", va="center", fontsize=8.5)
    # 아래: 문턱 판정, 결과, 평가
    box(ax, 73, 6, 22, 8.5, "Threshold detection", [rf"apparent stiffness ratio $> k$ (= {threshold():g}),", r"$k$ fixed on separate scenes"], size=8.5)
    box(ax, 40, 6, 23, 8.5, r"Stiffness map $S_T$", ["+ anomaly region"])
    box(ax, 9, 6, 21, 8.5, "Evaluation", ["Dice, false alarm,", "map RMSE, clean-scene FP"], size=8.5)
    arrow(ax, (84, 24), (84, 14.5), label=r"$S_T$", label_offset=(2.2, 0.6))
    arrow(ax, (73, 10.2), (63, 10.2))
    arrow(ax, (40, 10.2), (30, 10.2))
    # 합성 조직: 누르기의 응답과 평가의 정답
    line(ax, [(5, 53.5), (3, 53.5), (3, 10.2)], dashed=True)
    arrow(ax, (3, 10.2), (9, 10.2), dashed=True)
    ax.text(2.2, 30, "ground truth", ha="center", va="center", fontsize=8, style="italic", rotation=90)
    line(ax, [(11.25, 49.5), (11.25, 42), (46, 42)], dashed=True)
    arrow(ax, (46, 42), (46, 34), dashed=True)
    ax.text(29, 43, "tissue response", ha="center", fontsize=8, style="italic")
    fig.savefig(out / "schematic_overview_hamlyn.png", dpi=300)
    plt.close(fig)


def curves(out):
    """왼쪽: 접촉 횟수별 Dice(병변 장면 32개, 정한 문턱). 오른쪽: 지도 RMSE(48개 장면). 띠는 표준오차."""
    summary = [r for r in read(EVAL / "summary.csv") if r["threshold"] == "selected" and r["group"] == "all"]
    rmse = [r for r in read(EVAL / "map_rmse.csv") if r["group"] == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), layout="constrained")
    for condition, label in CONDITION_LABELS.items():
        part = sorted((r for r in summary if r["condition"] == condition), key=lambda r: int(r["step"]))
        x = np.array([int(r["step"]) for r in part])
        mean, se = np.array([number(r["dice_mean"]) for r in part]), np.array([number(r["dice_se"]) for r in part])
        axes[0].plot(x, mean, "k", ls=STYLES[condition], lw=1.5, label=label)
        axes[0].fill_between(x, mean - se, mean + se, color="0.5", alpha=0.18, lw=0)
        part = sorted((r for r in rmse if r["condition"] == condition), key=lambda r: int(r["step"]))
        axes[1].plot(x, [number(r["gp_rmse_all"]) for r in part], "k", ls=STYLES[condition], lw=1.5, label=label)
    axes[0].set_xlabel("number of presses")
    axes[0].set_ylabel("Dice (lesion scenes)")
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_xlabel("number of presses")
    axes[1].set_ylabel(r"map RMSE [$\log_{10}$ Pa]")
    deck.log_axis(axes[1], [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        deck.clean(ax)
    fig.savefig(out / "hamlyn_final_curves.png")
    plt.close(fig)


def interpolation(out, condition, group="all"):
    suffix = f"_{condition}"
    rows = sorted((r for r in read(EVAL / "map_rmse.csv") if r["condition"] == condition and r["group"] == group),
                  key=lambda r: int(r["step"]))
    steps = np.array([int(r["step"]) for r in rows])
    get = lambda key: np.array([number(r[key]) for r in rows])  # noqa: E731
    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    ax.plot(steps, get("gp_rmse_all"), "k-", lw=1.6, label="graph-GP map")
    ax.plot(steps[1:], get("constant_rmse_all")[1:], "k--", lw=1.6, label="map filled with the median of presses")
    deck.log_axis(ax, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_xlabel("number of presses")
    ax.set_ylabel(r"map RMSE [$\log_{10}$ Pa]")
    ax.legend(frameon=False, fontsize=9)
    deck.clean(ax)
    fig.savefig(out / f"felt_map_final{suffix}.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    for key, style, label in (("gp", "-", "graph-GP map"), ("idw", "--", "inverse-distance interpolation"),
                              ("nearest", ":", "nearest-press interpolation"), ("constant", "-.", "median of presses")):
        ax.plot(steps[1:], get(f"{key}_rmse_unpressed")[1:], "k", ls=style, lw=1.5, label=label)
    deck.log_axis(ax, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    ax.set_xlabel("number of presses")
    ax.set_ylabel(r"RMSE at unpressed vertices [$\log_{10}$ Pa]")
    ax.legend(frameon=False, fontsize=8.5)
    deck.clean(ax)
    fig.savefig(out / f"felt_map_vs_interpolation{suffix}.png")
    plt.close(fig)
    keys = [f"{m}_rmse_{s}" for m in ("gp", "constant", "nearest", "idw") for s in ("all", "unpressed")]
    deck.write_csv(out / "data" / f"felt_map_final{suffix}.csv", ["step", "n_scenes"] + keys,
                   [[int(r["step"]), int(r["n_scenes"])] + [r[k] for k in keys] for r in rows])


def interpolation_combined(out, group="all"):
    """보간 비교 한 장: 안 누른 꼭짓점의 RMSE. 역거리 보간과 중앙값은 사전을 쓰지 않지만 누르는 순서가 조건마다 달라 값이 조금 다르다.
    그림에는 사전 없음 실행의 접촉 위치에서 계산한 값을 그리고, CSV에는 두 조건의 값을 모두 적는다."""
    table = {}
    for condition in ("no_prior", "perception"):
        rows = sorted((r for r in read(EVAL / "map_rmse.csv") if r["condition"] == condition and r["group"] == group),
                      key=lambda r: int(r["step"]))
        table[condition] = {int(r["step"]): r for r in rows}
    steps = np.array([s for s in sorted(table["no_prior"]) if s >= 1])
    get = lambda condition, key: np.array([number(table[condition][s][key]) for s in steps])  # noqa: E731
    fig, ax = plt.subplots(figsize=(4.8, 3.3), layout="constrained")
    ax.plot(steps, get("perception", "gp_rmse_unpressed"), "-", color="0.6", lw=3.0, label="graph GP, Perception prior")
    ax.plot(steps, get("no_prior", "gp_rmse_unpressed"), "k-", lw=1.6, label="graph GP, no prior")
    ax.plot(steps, get("no_prior", "idw_rmse_unpressed"), "k--", lw=1.4, label="inverse-distance interpolation")
    ax.plot(steps, get("no_prior", "constant_rmse_unpressed"), "k-.", lw=1.4, label="median of presses")
    deck.log_axis(ax, [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_xlabel("number of presses")
    ax.set_ylabel(r"RMSE at unpressed vertices [$\log_{10}$ Pa]")
    ax.legend(frameon=False, fontsize=8.5)
    deck.clean(ax)
    fig.savefig(out / "felt_map_vs_interpolation_combined.png")
    plt.close(fig)
    columns = [("no_prior", "gp"), ("perception", "gp"), ("no_prior", "idw"), ("no_prior", "constant"),
               ("perception", "idw"), ("perception", "constant")]
    deck.write_csv(out / "data" / "felt_map_vs_interpolation_combined.csv",
                   ["step", "n_scenes"] + [f"{m}_rmse_unpressed__{c}" for c, m in columns],
                   [[s, int(table["no_prior"][s]["n_scenes"])] + [table[c][s][f"{m}_rmse_unpressed"] for c, m in columns]
                    for s in steps])


def scene_trace(case, condition, seed, maps):
    """저장해 둔 지도(npz)와 장면(병변 위치)을 그림 함수가 받는 형태로 묶는다. FEM을 다시 풀지 않는다."""
    from contact.interactive_explore import SurfacePipelineSimulator
    from explore.hamlyn_final_eval import build_episode

    config = yaml.safe_load((ROOT / "configs" / "hamlyn_final_eval.yaml").read_text(encoding="utf-8"))
    sim = SurfacePipelineSimulator(config, {})
    try:
        episode, _ = build_episode(sim, case, condition, seed)
        mesh, scene = episode.mesh, episode.scene
    finally:
        sim.close()
    data = np.load(Path(maps) / f"{case}__{condition}__s{seed}.npz")
    pressed = [int(v) for v in data["pressed"]]
    frames = [{"mean": data["mean"][k].astype(float), "sd": data["sd"][k].astype(float),
               "background": float(data["background"][k]), "pressed": pressed[:k]} for k in range(len(data["mean"]))]
    name = f"hamlyn_{case}"
    return {"scene": SimpleNamespace(scene_id=name, inclusions=scene.inclusions), "mesh": mesh, "frames": frames,
            "felt": data["truth"].astype(float), "label": f"{case} ({condition}, seed {seed})", "n_hypotheses": 1,
            "kalman_background": float("nan")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="docs/figs/hamlyn_final", type=Path)
    parser.add_argument("--maps", default="results/hamlyn_final/maps_eval")
    args = parser.parse_args()
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    schematic(args.out)
    curves(args.out)
    for condition in ("no_prior", "perception"):
        interpolation(args.out, condition)
    interpolation_combined(args.out)
    median = json.loads((EVAL / "median_scene.json").read_text(encoding="utf-8"))
    t = scene_trace(median["case"], "perception", median["seed"], args.maps)
    print("mapping", deck.mapping_figure(t, args.out, "stiffness_mapping_hamlyn_median"))
    print("decomposition", deck.decomposition_figure(t, args.out))


if __name__ == "__main__":
    main()
