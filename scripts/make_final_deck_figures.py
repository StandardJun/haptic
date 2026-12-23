"""최종 발표 덱에 추가로 필요한 그림(흑백, 세리프, 300 dpi)과 그 숫자(CSV)를 만든다.

실행(저장소 루트): python scripts/make_final_deck_figures.py [--scene 15026] [--out docs/figs/pipeline]
먼저 필요한 것
  results/felt_map_baselines_single/summary.csv   python -m explore.felt_map_baselines --config configs/felt_map_prior_table_single.yaml --out results/felt_map_baselines_single
  SegFormer 가중치와 AMOS 테스트 렌더(장면을 다시 누르는 그림에 필요. README의 드라이브 링크)
만드는 것(<out>/, 숫자는 <out>/data/)
  felt_map_final.png              99개 장면의 지도 오차: graph GP 지도 대 측정값 중앙값으로 채운 지도 (가설 하나)
  felt_map_vs_interpolation.png   같은 장면·같은 접촉에서 graph GP 대 최근접 / 역거리 보간 (아직 안 누른 꼭짓점)
  stiffness_mapping.png           dome 한 장면에서 0·5·10·20·40회의 지도 평균과 불확실성, 정답 (가설 하나)
  stiffness_mapping_hamlyn14.png  같은 형식으로 Hamlyn 14 표면의 한 장면 (configs/hamlyn_prior_scenes.yaml)
  decomposition_<장면>.png        40회 뒤의 추정 배경 b, 국소 편차 g(v), 합, 정답
지도 그림의 정답은 표면에서 느껴지는 강성이다(안쪽 꼭짓점을 FEM으로 한 번씩 눌러 잰 값).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle
from matplotlib.tri import Triangulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explore.felt_map_eval import felt_map, interior_vertices  # noqa: E402
from explore.run_episode import Episode  # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
                     "axes.linewidth": 0.8, "savefig.dpi": 300, "figure.dpi": 110})
STEPS = (0, 5, 10, 20, 40)


def read_summary(path):
    with open(path, encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def log_axis(ax, ticks):
    ax.set_yscale("log")
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()


def error_curves(summary, out):
    steps = np.array([r["step"] for r in summary])
    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    ax.plot(steps, [r["gp_rmse_all"] for r in summary], "k-", lw=1.6, label="graph-GP map")
    ax.plot(steps[1:], [r["constant_rmse_all"] for r in summary[1:]], "k--", lw=1.6, label="map filled with the median of presses")
    log_axis(ax, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax.set_xlabel("number of presses")
    ax.set_ylabel(r"map RMSE [$\log_{10}$ Pa]")
    ax.legend(frameon=False, fontsize=9)
    clean(ax)
    fig.savefig(out / "felt_map_final.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    for key, style, label in (("gp", "-", "graph-GP map"), ("idw", "--", "inverse-distance interpolation"),
                              ("nearest", ":", "nearest-press interpolation"), ("constant", "-.", "median of presses")):
        ax.plot(steps[1:], [r[f"{key}_rmse_unpressed"] for r in summary[1:]], "k", ls=style, lw=1.5, label=label)
    log_axis(ax, [0.005, 0.01, 0.02, 0.05, 0.1])
    ax.set_xlabel("number of presses")
    ax.set_ylabel(r"RMSE at unpressed vertices [$\log_{10}$ Pa]")
    ax.legend(frameon=False, fontsize=8.5)
    clean(ax)
    fig.savefig(out / "felt_map_vs_interpolation.png")
    plt.close(fig)
    keys = [k for k in summary[0] if k not in ("step", "n_scenes")]
    write_csv(out / "data" / "felt_map_final.csv", ["step", "n_scenes"] + keys,
              [[int(r["step"]), int(r["n_scenes"])] + [r[k] for k in keys] for r in summary])


def trace(cfg, condition, scene_id):
    """장면 하나를 실제 FEM으로 40회 누르며 스텝별 지도를 모으고, 느껴지는 강성(정답)도 잰다."""
    prior = next(p for p in cfg["priors"] if p["name"] == condition)
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(prior["override"]))
    index = int(scene_id) - int(c["scenes"]["params"]["scene_id_start"])
    c.update(seed=cfg["seeds"][0], scene_seed=cfg["scene_seed"], n_scenes=index + 1)
    episode = Episode(c)
    scene = episode.scenes[index]
    episode.reset(scene)
    frames = []

    def snapshot():
        m = episode.smap
        frames.append({"mean": m.mean_logE.copy(), "sd": m.sd_logE.copy(), "background": float(m.background_logE[0]),
                       "pressed": list(m.observed_vertices)})

    snapshot()
    for step in range(1, episode.budget + 1):
        episode.next_contact(episode.budget - step + 1)
        snapshot()
    felt = felt_map(episode, scene, interior_vertices(episode.mesh, 0.005))
    return {"scene": scene, "mesh": episode.mesh, "frames": frames, "felt": felt, "label": f"dome scene {scene.scene_id}",
            "n_hypotheses": len(episode.mapper.hyps), "kalman_background": float(episode.mapper.hyps[0].theta[0])}


def hamlyn_trace(config_path, case):
    """Hamlyn 표면 장면 하나를 40회 누른다. 지도는 형상 보정을 거친 것(FEMReferenceMap), 정답은 저장해 둔 표면 강성."""
    from contact.interactive_explore import SurfacePipelineSimulator

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    sim = SurfacePipelineSimulator(config, {})
    try:
        settings = sim._surface_config(case)
        settings["mapper"]["params"]["single_hypothesis"] = True
        episode = sim._episode(settings)
        frames = []

        def snapshot():
            m = episode.report_map()
            frames.append({"mean": m.mean_logE.copy(), "sd": m.sd_logE.copy(), "background": float(m.background_logE[0]),
                           "pressed": list(m.observed_vertices)})

        snapshot()
        for step in range(1, episode.budget + 1):
            episode.next_contact(episode.budget - step + 1)
            snapshot()
        return {"scene": episode.scene, "mesh": episode.mesh, "frames": frames, "felt": episode.surface_truth.copy(),
                "label": case, "n_hypotheses": len(episode.mapper.hyps)}
    finally:
        sim.close()


class Surface:
    """dome을 위에서 본 그림. 좌표는 mm."""

    def __init__(self, t):
        self.xy = t["mesh"].vertices[:, :2] * 1000
        self.faces = t["mesh"].faces
        self.scene = t["scene"]

    def field(self, ax, values, vmin, vmax, title=None, cmap="Greys", lesions=True, color=False):
        tri = Triangulation(self.xy[:, 0], self.xy[:, 1], self.faces)
        tri.set_mask(~np.isfinite(values)[self.faces].all(axis=1))
        ax.set_facecolor("white")
        image = ax.tripcolor(tri, np.nan_to_num(values, nan=vmin), cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_xlim(self.xy[:, 0].min(), self.xy[:, 0].max())
        ax.set_ylim(self.xy[:, 1].min(), self.xy[:, 1].max())
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=10)
        for inc in self.scene.inclusions if lesions else ():
            style = ({"ec": "white", "lw": 1.3} if color else
                     {"ec": "k", "lw": 1.0, "path_effects": [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]})
            ax.add_patch(Circle(inc.center[:2] * 1000, inc.radius * 1000, fill=False, ls=(0, (3, 2)), **style))
        return image

    def points(self, ax, ids):
        if ids:
            ax.scatter(self.xy[ids, 0], self.xy[ids, 1], s=8, color="white", edgecolor="k", lw=0.3, zorder=3)


def mapping_figure(t, out, name="stiffness_mapping"):
    """1행 지도 평균, 2행 불확실성, 마지막 열 정답. 평균과 정답은 같은 색 눈금(정답의 최솟값–최댓값)."""
    surface, frames, felt = Surface(t), t["frames"], t["felt"]
    ok = np.isfinite(felt)
    kpa = lambda v: 10 ** np.asarray(v) / 1000  # noqa: E731
    rmse = lambda step: float(np.sqrt(np.mean((frames[step]["mean"][ok] - felt[ok]) ** 2)))  # noqa: E731
    lo, hi = float(kpa(felt[ok].min())), float(kpa(felt[ok].max()))
    # 누르기 전의 불확실성이 훨씬 크면(Hamlyn의 넓은 사전) 뒤 칸이 안 보인다. 그때는 눈금을 5회 시점에 맞추고 위를 자른다.
    sd_first, sd_next = float(frames[0]["sd"].max()), float(frames[STEPS[1]]["sd"].max())
    sd_max = min(sd_first, 1.5 * sd_next)
    aspect = np.ptp(surface.xy[:, 1]) / np.ptp(surface.xy[:, 0])
    fig, axes = plt.subplots(2, len(STEPS) + 1, figsize=(2.3 * (len(STEPS) + 1), 2.3 * 2 * aspect + 0.9), layout="constrained")
    for col, step in enumerate(STEPS):
        f = frames[step]
        mean = surface.field(axes[0, col], kpa(f["mean"]), lo, hi, f"{step} presses\nRMSE {rmse(step):.3f}", cmap="viridis", color=True)
        sd = surface.field(axes[1, col], f["sd"], 0, sd_max, cmap="magma", color=True)
        for row in range(2):
            surface.points(axes[row, col], f["pressed"])
    surface.field(axes[0, -1], kpa(felt), lo, hi, "ground truth\n(surface stiffness)", cmap="viridis", color=True)
    axes[1, -1].axis("off")
    axes[0, 0].set_ylabel("graph-GP mean")
    axes[1, 0].set_ylabel("graph-GP uncertainty")
    fig.colorbar(mean, ax=axes[0, :], shrink=0.85, pad=0.01, label="stiffness [kPa]")
    fig.colorbar(sd, ax=axes[1, :], shrink=0.85, pad=0.01, label=r"standard deviation [$\log_{10}$ Pa]",
                 extend="max" if sd_max < sd_first else "neither")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    write_csv(out / "data" / f"{name}.csv",
              ["scene", "step", "n_hypotheses", "map_rmse_log10Pa", "mean_sd_log10Pa", "background_log10Pa",
               "truth_min_kPa", "truth_max_kPa", "n_truth_vertices"],
              [[t["label"], s, t["n_hypotheses"], rmse(s), float(frames[s]["sd"].mean()), frames[s]["background"],
                lo, hi, int(ok.sum())] for s in STEPS])
    return {s: round(rmse(s), 4) for s in STEPS}


def decomposition_figure(t, out):
    surface, last, felt = Surface(t), t["frames"][-1], t["felt"]
    b = last["background"]
    g = last["mean"] - b
    n = len(g)
    lo = float(min(np.nanmin(felt), last["mean"].min(), b)) - 0.005
    hi = float(max(np.nanmax(felt), last["mean"].max())) + 0.005
    g_lo, g_hi = float(min(g.min(), 0.0)), float(g.max())
    fig = plt.figure(figsize=(11.6, 3.0))
    width, gap, x0 = 0.165, 0.045, 0.02
    lefts = [x0, x0 + width + gap, x0 + 2 * (width + gap), x0 + 3 * (width + gap) + 0.075]
    axes = [fig.add_axes([left, 0.2, width, 0.62]) for left in lefts]
    im_b = surface.field(axes[0], np.full(n, b), lo, hi, r"patient background $b$", lesions=False)
    im_g = surface.field(axes[1], g, g_lo, g_hi, r"local deviation $g(v)$")
    surface.field(axes[2], last["mean"], lo, hi, r"map $f(v) = b + g(v)$")
    surface.field(axes[3], felt, lo, hi, "surface stiffness (ground truth)")
    surface.points(axes[2], last["pressed"])
    for left, sign in ((lefts[0] + width, "+"), (lefts[1] + width, "=")):
        fig.text(left + gap / 2, 0.51, sign, ha="center", va="center", fontsize=18)
    for ax, image, label in ((axes[0], im_b, r"$\log_{10}$ (E / Pa)"), (axes[1], im_g, r"$\log_{10}$ (E ratio)"),
                             (axes[2], im_b, r"$\log_{10}$ (E / Pa)"), (axes[3], im_b, r"$\log_{10}$ (E / Pa)")):
        box = ax.get_position()
        cax = fig.add_axes([box.x0, 0.09, box.width, 0.035])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal")
        bar.set_label(label, fontsize=9)
        bar.ax.tick_params(labelsize=8)
    fig.savefig(out / f"decomposition_{t['scene'].scene_id}.png")
    plt.close(fig)
    xy = surface.xy
    write_csv(out / "data" / f"decomposition_{t['scene'].scene_id}.csv",
              ["vertex_id", "x_mm", "y_mm", "background_b_log10Pa", "local_g_log10", "map_f_log10Pa", "surface_truth_log10Pa", "pressed"],
              [[i, xy[i, 0], xy[i, 1], b, g[i], last["mean"][i], felt[i], int(i in last["pressed"])] for i in range(n)])
    return {"b": b, "kalman_b": t["kalman_background"], "g_max": float(g.max()), "truth_range": (float(np.nanmin(felt)), float(np.nanmax(felt)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/pipeline_amos_final.yaml")
    parser.add_argument("--condition", default="perception")
    parser.add_argument("--scene", type=int, default=15026)
    parser.add_argument("--baselines", default="results/felt_map_baselines_single/summary.csv")
    parser.add_argument("--hamlyn-config", default="configs/hamlyn_prior_scenes.yaml")
    parser.add_argument("--hamlyn-case", default="h14_a80_d15")
    parser.add_argument("--out", default="docs/figs/pipeline", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    error_curves(read_summary(args.baselines), args.out)
    t = trace(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.condition, args.scene)
    print("dome", mapping_figure(t, args.out))
    print(decomposition_figure(t, args.out), "hypotheses", t["n_hypotheses"])
    h = hamlyn_trace(args.hamlyn_config, args.hamlyn_case)
    print("hamlyn", mapping_figure(h, args.out, "stiffness_mapping_hamlyn14"), "hypotheses", h["n_hypotheses"])


if __name__ == "__main__":
    main()
