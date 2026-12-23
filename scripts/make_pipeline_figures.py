"""통합 파이프라인(configs/pipeline.yaml)의 발표용 그림과 GIF를 만든다.

실행: python scripts/make_pipeline_figures.py --config configs/pipeline.yaml --run results/pipeline --out docs/figs/pipeline
      [--scenes 12001 12004]  (안 주면 실행 결과에서 40회 Dice가 이상 장면 중앙값에 가장 가까운 장면과 가장 높은 장면)
먼저 python -m explore.run_pipeline 으로 <run>/metrics.csv 와 인지 결과가 있어야 한다.

장면마다 실제 FEM으로 40회를 다시 눌러(약 15초) 스텝별 지도와 힘–변위 곡선을 모은다. 저장해 둔 지도를 읽지 않는다.
만드는 것(<out>/)
  overview_<장면>.png      한 장면의 전체 흐름: RGB → 마스크 → 접촉 영역 → 누른 순서 → 힘–변위 곡선 → 강성 지도 → 이상 판정
  episode_<장면>.gif       누를 때마다 지도와 판정이 바뀌는 과정
  perception.png           Perception(A): 여러 장면의 RGB·예측 마스크·메시로 옮긴 영역, 마스크 IoU 분포
  contact_physics.png      Contact physics(B): 힘–변위 곡선과 Hertz 피팅, 위치별 추정 강성
  stiffness_mapping.png    Stiffness mapping(C): 접촉 0·5·10·20·40회의 강성 평균과 불확실성
  exploration.png          Exploration(D): 누른 순서, 원래 지도의 이상 확률과 판정 모델을 거친 이상 점수, 정답
그림 안의 파트 이름은 발표 용어다: Perception(A), Contact physics(B), Stiffness mapping(C), Exploration(D).
  results.png              전체 결과: 접촉 횟수에 따른 네 지표(조건 rgb / no_a, 판정 전 / 후)
  summary.json             그림에 쓴 장면과 수치
그림 글자는 영어다(발표 자료에 옮길 때 글꼴 문제를 피하려고).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
from matplotlib.tri import Triangulation
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contact.mock import hertz_force  # noqa: E402
from explore.metrics import evaluate  # noqa: E402
from explore.run_episode import Episode  # noqa: E402
from perception import scene_rgb  # noqa: E402

TEAL, AMBER, RED, GRAY = "#00897b", "#f9a825", "#c62828", "#607d8b"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 110, "savefig.dpi": 170})


def trace(cfg, condition, scene_id, seed=0):
    """장면 하나를 실제 FEM으로 끝까지 누르며 스텝별 상태를 모은다."""
    prior = next(p for p in cfg["priors"] if p["name"] == condition)
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(prior["override"]))
    index = int(scene_id) - int(c["scenes"]["params"]["scene_id_start"])
    c.update(seed=seed, scene_seed=cfg["scene_seed"], n_scenes=index + 1)  # 장면 생성 규칙이 순서에 묶여 있어 그 장면까지 만든다
    episode = Episode(c)
    scene = episode.scenes[index]
    assert scene.scene_id == scene_id
    episode.reset(scene)
    frames = []

    def snapshot(vertex=None, result=None, obs=None):
        raw, rep = episode.smap, episode.report_map()
        frames.append(dict(vertex=vertex, raw_mean=raw.mean_logE.copy(), raw_sd=raw.sd_logE.copy(), raw_p=raw.p_abnormal.copy(),
                           mean=rep.mean_logE.copy(), sd=rep.sd_logE.copy(), p=rep.p_abnormal.copy(),
                           depth=None if result is None else result.depth_m.copy(),
                           force=None if result is None else result.force_N.copy(),
                           radius=None if result is None else result.probe_radius_m,
                           poisson=None if result is None else result.poisson_ratio,
                           logE=None if obs is None else obs.logE_hat,
                           raw_metrics=evaluate(raw, scene), metrics=evaluate(rep, scene)))

    snapshot()
    for step in range(1, episode.budget + 1):
        result, obs = episode.next_contact(episode.budget - step + 1)
        snapshot(result.command.vertex_id, result, obs)
    root = prior["override"]["prior"]["params"].get("root")
    return dict(scene=scene, mesh=episode.mesh, region=episode.region.allowed_vertices.copy(), frames=frames,
                prior=episode.prior, perception_dir=None if root is None else scene_rgb.scene_dir(root, scene_id))


class Dome:
    """dome을 위에서 본 2D 그림 도우미. 좌표는 mm."""

    def __init__(self, mesh, scene):
        self.xy = mesh.vertices[:, :2] * 1000
        self.tri = Triangulation(self.xy[:, 0], self.xy[:, 1], mesh.faces)
        self.scene = scene

    def field(self, ax, values, cmap, vmin, vmax, title=None):
        im = ax.tripcolor(self.tri, values, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title)
        return im

    def lesions(self, ax, color="white", lw=1.4):
        for inc in self.scene.inclusions:
            ax.add_patch(Circle(inc.center[:2] * 1000, inc.radius * 1000, fill=False, ec=color, lw=lw, ls="--"))

    def gt(self, ax, color="k"):
        ax.tricontour(self.tri, self.scene.gt_abnormal.astype(float), levels=[0.5], colors=[color], linewidths=1.2)

    def points(self, ax, ids, **kw):
        ax.scatter(self.xy[ids, 0], self.xy[ids, 1], **kw)


def kpa(logE):
    return 10 ** np.asarray(logE) / 1000


def stiffness_limits(t):
    values = np.r_[t["scene"].gt_logE, t["frames"][-1]["mean"]]
    return float(kpa(values.min()) * 0.9), float(kpa(values.max()) * 1.05)


def presses(t, upto=None):
    return [f["vertex"] for f in t["frames"][1:(None if upto is None else upto + 1)]]


def overview(t, out):
    scene, mesh, frames = t["scene"], t["mesh"], t["frames"]
    dome, last = Dome(mesh, scene), frames[-1]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), layout="constrained")
    rgb = np.asarray(Image.open(t["perception_dir"] / "rgb.png"))
    mask = np.asarray(Image.open(t["perception_dir"] / "mask.png")) > 0
    pred = json.loads((t["perception_dir"] / "prediction.json").read_text())
    ax = axes[0, 0]
    organ_path = t["perception_dir"] / "organ_view.png"
    if organ_path.is_file():  # 장기 인식은 AMOS 장기 영상에서 한다(configs/pipeline_amos.yaml)
        view = json.loads((t["perception_dir"] / "organ_view.json").read_text())
        ax.imshow(np.asarray(Image.open(organ_path)))
        mask_path = t["perception_dir"] / "organ_view_mask.png"
        if mask_path.is_file():
            organ_mask = np.asarray(Image.open(mask_path)) > 0
            organ_tint = np.zeros((*organ_mask.shape, 4))
            organ_tint[organ_mask] = (0.0, 0.54, 0.48, 0.35)
            ax.imshow(organ_tint)
        p_label = max(view["probabilities"]) if view["probabilities"] else float("nan")
        ax.set_title(f"1  Perception | organ view: {view['label']} (p={p_label:.2f})")
    else:
        ax.imshow(rgb)
        ax.set_title("1  Input RGB (rendered surface)")
    ax.axis("off")
    ax = axes[0, 1]
    ax.imshow(rgb)
    tint = np.zeros((*mask.shape, 4))
    tint[mask] = (0.0, 0.54, 0.48, 0.45)
    ax.imshow(tint)
    ax.set_title(f"2  Perception | surface mask, IoU {pred['mask_iou_vs_render']:.2f}")
    ax.axis("off")
    ax = axes[0, 2]
    dome.field(ax, mesh.vertices[:, 2] * 1000, "Greys", None, None, f"3  Perception → Exploration | contact region: {int(t['region'].sum())} vertices")
    dome.points(ax, np.arange(mesh.n_vertices), s=4, color="#b0bec5")
    dome.points(ax, np.flatnonzero(t["region"]), s=26, color=TEAL, edgecolor="white", lw=0.5)
    ax = axes[0, 3]
    dome.field(ax, mesh.vertices[:, 2] * 1000, "Greys", None, None, "4  Exploration | press order (1–40)")
    order = presses(t)
    sc = ax.scatter(dome.xy[order, 0], dome.xy[order, 1], c=np.arange(1, len(order) + 1), cmap="plasma", s=42, edgecolor="k", lw=0.4)
    for i, v in enumerate(order[:5]):
        ax.annotate(str(i + 1), dome.xy[v], color="white", fontsize=7, ha="center", va="center")
    dome.lesions(ax, color=RED)
    fig.colorbar(sc, ax=ax, shrink=0.75, label="press number")

    ax = axes[1, 0]
    logs = np.array([f["logE"] for f in frames[1:]])
    hi, lo = int(np.argmax(logs)) + 1, int(np.argmin(np.abs(logs - np.median(logs)))) + 1
    for idx, color, label in ((lo, GRAY, "typical site"), (hi, RED, "stiffest site")):
        f = frames[idx]
        ax.plot(f["depth"] * 1000, f["force"] * 1000, "o", color=color, ms=5, label=f"{label} (press {idx}): {kpa(f['logE']):.1f} kPa")
        d = np.linspace(0, f["depth"][-1], 50)
        ax.plot(d * 1000, hertz_force(10 ** f["logE"], d, f["radius"], f["poisson"]) * 1000, color=color, lw=1)
    ax.set(title="5  Contact physics | FEM force–indentation + Hertz fit", xlabel="indentation [mm]", ylabel="force [mN]")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.25)
    vmin, vmax = stiffness_limits(t)
    ax = axes[1, 1]
    im = dome.field(ax, kpa(scene.gt_logE), "viridis", vmin, vmax, "Ground truth stiffness")
    dome.lesions(ax)
    fig.colorbar(im, ax=ax, shrink=0.75, label="kPa")
    ax = axes[1, 2]
    im = dome.field(ax, kpa(last["mean"]), "viridis", vmin, vmax, f"6  Stiffness mapping | map after 40 presses (RMSE {last['metrics']['logE_rmse']:.3f})")
    dome.points(ax, order, s=8, color="white", alpha=0.7)
    dome.lesions(ax)
    fig.colorbar(im, ax=ax, shrink=0.75, label="kPa")
    ax = axes[1, 3]
    im = dome.field(ax, last["p"], "Reds", 0, 1, f"7  Exploration | detection score (Dice {last['metrics']['dice']:.2f})")
    dome.gt(ax)
    ax.tricontour(dome.tri, last["p"], levels=[0.5], colors=["#1565c0"], linewidths=1.2)
    ax.plot([], [], color="k", label="ground truth")
    ax.plot([], [], color="#1565c0", label="predicted (score > 0.5)")
    ax.legend(fontsize=7, loc="lower left")
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(f"HAPTIC full pipeline on one synthetic scene (id {scene.scene_id}, {len(scene.inclusions)} lesion(s)): "
                 "perception → contact region → exploration → FEM contact → stiffness map → detection", fontsize=11)
    fig.savefig(out / f"overview_{scene.scene_id}.png")
    plt.close(fig)


def episode_gif(t, out, fps=3):
    scene, mesh, frames = t["scene"], t["mesh"], t["frames"]
    dome = Dome(mesh, scene)
    vmin, vmax = stiffness_limits(t)
    rgb = np.asarray(Image.open(t["perception_dir"] / "rgb.png"))
    mask = np.asarray(Image.open(t["perception_dir"] / "mask.png")) > 0
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), layout="constrained")

    def draw(i):
        f = frames[i]
        for ax in axes:
            ax.clear()
        axes[0].imshow(rgb)
        tint = np.zeros((*mask.shape, 4))
        tint[mask] = (0.0, 0.54, 0.48, 0.4)
        axes[0].imshow(tint)
        axes[0].set_title("Perception | RGB + predicted mask")
        axes[0].axis("off")
        dome.field(axes[1], kpa(f["mean"]), "viridis", vmin, vmax, f"Stiffness mapping | map [kPa], press {i}/{len(frames) - 1}")
        done = presses(t, i)
        dome.points(axes[1], np.flatnonzero(t["region"]), s=5, color="white", alpha=0.35)
        if done:
            dome.points(axes[1], done[:-1], s=14, color="white", edgecolor="k", lw=0.3)
            dome.points(axes[1], done[-1:], s=90, color=AMBER, edgecolor="k", lw=0.8, marker="*")
        dome.lesions(axes[1])
        dome.field(axes[2], f["sd"], "magma", 0, max(frames[0]["sd"].max(), 1e-3), "Stiffness mapping | uncertainty (sd of log10 E)")
        dome.field(axes[3], f["p"], "Reds", 0, 1, f"Exploration | detection score, Dice {f['metrics']['dice']:.2f}")
        dome.gt(axes[3])
        if (f["p"] > 0.5).any() and (f["p"] <= 0.5).any():
            axes[3].tricontour(dome.tri, f["p"], levels=[0.5], colors=["#1565c0"], linewidths=1.2)
        ax = axes[4]
        if f["depth"] is not None:
            for g in frames[1:i]:
                ax.plot(g["depth"] * 1000, g["force"] * 1000, color="#cfd8dc", lw=0.8)
            ax.plot(f["depth"] * 1000, f["force"] * 1000, "o-", color=RED, ms=4)
            ax.set_title(f"Contact physics | FEM press: {kpa(f['logE']):.1f} kPa")
        else:
            ax.set_title("Contact physics | FEM force–indentation")
        ax.set(xlabel="indentation [mm]", ylabel="force [mN]", xlim=(0, 0.52),
               ylim=(0, 1.08 * max(g["force"][-1] for g in frames[1:]) * 1000))
        ax.grid(alpha=0.25)

    animation = FuncAnimation(fig, draw, frames=list(range(len(frames))) + [len(frames) - 1] * 6)
    animation.save(out / f"episode_{scene.scene_id}.gif", writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def perception_figure(cfg, scene_ids, out):
    root = cfg["perception"]["root"]
    start = int(cfg["base"]["scenes"]["params"]["scene_id_start"])
    records = [json.loads((scene_rgb.scene_dir(root, s) / "prediction.json").read_text())
               for s in range(start, start + int(cfg["base"]["n_scenes"]))]
    iou = np.array([r["mask_iou_vs_render"] for r in records])
    worst = int(records[int(iou.argmin())]["scene_id"])
    shown = list(dict.fromkeys([*scene_ids[:2], *(r["scene_id"] for r in records[:3]), worst]))
    shown = [s for s in shown if s != worst][:3] + [worst]
    fig, axes = plt.subplots(3, 5, figsize=(15, 8.6), layout="constrained")
    for col, sid in enumerate(shown):
        d = scene_rgb.scene_dir(root, sid)
        rgb = np.asarray(Image.open(d / "rgb.png"))
        mask = np.asarray(Image.open(d / "mask.png")) > 0
        r = json.loads((d / "prediction.json").read_text())
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"scene {sid}" + (" (lowest IoU)" if sid == worst else ""))
        axes[1, col].imshow(rgb)
        tint = np.zeros((*mask.shape, 4))
        tint[mask] = (0.0, 0.54, 0.48, 0.45)
        axes[1, col].imshow(tint)
        axes[1, col].set_title(f"{r['label']} p={r['probabilities'][0]:.2f} | IoU {r['mask_iou_vs_render']:.2f}")
        with np.load(d / "region.npz") as region:
            xy = region["vertices"][:, :2] * 1000
            a_allowed, allowed = region["a_allowed_vertices"], region["allowed_vertices"]
        ax = axes[2, col]
        ax.scatter(*xy.T, s=5, color="#cfd8dc")
        ax.scatter(*xy[a_allowed].T, s=10, color="#80cbc4", label=f"inside mask & visible: {int(a_allowed.sum())}")
        ax.scatter(*xy[allowed].T, s=24, color=TEAL, edgecolor="white", lw=0.4, label=f"contact candidates: {int(allowed.sum())}/49")
        ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.02))
        for a in (axes[0, col], axes[1, col], ax):
            a.set_xticks([])
            a.set_yticks([])
    for col in range(len(shown), 4):
        for row in range(3):
            axes[row, col].axis("off")
    axes[0, 0].set_ylabel("input RGB")
    axes[1, 0].set_ylabel("predicted mask")
    axes[2, 0].set_ylabel("mask → mesh vertices")
    ax = axes[0, 4]
    ax.hist(iou, bins=np.linspace(0, 1, 26), color=TEAL)
    ax.set(title=f"mask IoU over {len(records)} scenes (median {np.median(iou):.3f})", xlabel="IoU vs rendered surface")
    ax = axes[1, 4]
    probs = np.array([r["probabilities"] for r in records])
    ax.boxplot(probs, tick_labels=["liver", "spleen", "pancreas", "other"], showfliers=True)
    ax.set(title=f"organ probabilities ({sum(r['label'] == 'liver' for r in records)}/{len(records)} labelled liver)", ylim=(0, 1.02))
    ax = axes[2, 4]
    counts = np.array([r["allowed_vertices"] for r in records])
    ax.hist(counts, bins=np.arange(0, 51) - 0.5, color=TEAL)
    ax.set(title=f"contact candidates per scene (all 49 in {int((counts == 49).sum())} scenes)", xlabel="allowed vertices of 49")
    fig.suptitle("Perception | rendered synthetic scenes: SegFormer-B0 full-frame detection + segmentation → mesh region + organ prior")
    fig.savefig(out / "perception.png")
    plt.close(fig)
    return {"scenes": len(records), "iou_median": float(np.median(iou)), "iou_min": float(iou.min()),
            "liver": int(sum(r["label"] == "liver" for r in records)), "all49": int((counts == 49).sum()),
            "candidates_min": int(counts.min()), "shown": shown}


def organ_view_figure(cfg, out, per_organ=4):
    """장기 인식: AMOS 테스트 환자 영상의 예측 마스크·장기와, 장면 전체의 예측 분포."""
    root = cfg["perception"]["root"]
    start = int(cfg["base"]["scenes"]["params"]["scene_id_start"])
    views = []
    for s in range(start, start + int(cfg["base"]["n_scenes"])):
        path = scene_rgb.scene_dir(root, s) / "organ_view.json"
        if not path.is_file():
            return None
        views.append(json.loads(path.read_text()))
    organs = ["liver", "spleen", "pancreas"]
    labels = ["liver", "spleen", "pancreas", "other"]
    fig, axes = plt.subplots(len(organs), per_organ + 1, figsize=(3.1 * (per_organ + 1), 2.6 * len(organs)), layout="constrained",
                             gridspec_kw={"width_ratios": [1] * per_organ + [1.15]})
    for row, organ in enumerate(organs):
        mine = [v for v in views if v["scene_organ"] == organ]
        wrong = [v for v in mine if not v["correct"]]
        shown = [v for v in mine if v["correct"]][:per_organ - 1] + wrong[:1]
        shown = (shown + mine)[:per_organ]
        for col, v in enumerate(shown):
            d = scene_rgb.scene_dir(root, v["scene_id"])
            ax = axes[row, col]
            ax.imshow(np.asarray(Image.open(d / "organ_view.png")))
            if (d / "organ_view_mask.png").is_file():
                m = np.asarray(Image.open(d / "organ_view_mask.png")) > 0
                tint = np.zeros((*m.shape, 4))
                tint[m] = (0.0, 0.54, 0.48, 0.4) if v["correct"] else (0.78, 0.16, 0.16, 0.4)
                ax.imshow(tint)
            ax.set_title(f"predicted {v['label']} (p={max(v['probabilities']):.2f})", fontsize=8.5, color="k" if v["correct"] else RED)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(f"true: {organ}", fontsize=10)
        ax = axes[row, -1]
        counts = [sum(v["label"] == label for v in mine) for label in labels]
        ax.bar(labels, counts, color=[TEAL if label == organ else "#b0bec5" for label in labels])
        for x, c in enumerate(counts):
            ax.text(x, c + 0.4, str(c), ha="center", fontsize=8)
        ax.set_title(f"{organ}: {counts[labels.index(organ)]}/{len(mine)} correct", fontsize=9)
        ax.set_ylim(0, len(mine) * 1.15)
        ax.tick_params(labelsize=8)
    accuracy = np.mean([v["correct"] for v in views])
    fig.suptitle(f"Perception | organ recognition on rendered images of AMOS test patients (4 patients unseen in training): "
                 f"{int(sum(v['correct'] for v in views))}/{len(views)} correct ({100 * accuracy:.0f}%)", fontsize=10.5)
    fig.savefig(out / "perception_organ_views.png")
    plt.close(fig)
    return {"scenes": len(views), "accuracy": float(accuracy),
            "by_organ": {o: float(np.mean([v["correct"] for v in views if v["scene_organ"] == o])) for o in organs}}


def contact_figure(t, out):
    scene, mesh, frames = t["scene"], t["mesh"], t["frames"]
    dome = Dome(mesh, scene)
    order = presses(t)
    logs = np.array([f["logE"] for f in frames[1:]])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    ax = axes[0]
    norm = plt.Normalize(kpa(logs.min()), kpa(logs.max()))
    for f in frames[1:]:
        ax.plot(f["depth"] * 1000, f["force"] * 1000, "-o", ms=3, lw=1, color=plt.cm.viridis(norm(kpa(f["logE"]))))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="Hertz-fit stiffness [kPa]")
    ax.set(title="FEM force–indentation curves of the 40 presses", xlabel="indentation [mm]", ylabel="force [mN]")
    ax.grid(alpha=0.25)
    ax = axes[1]
    hi, lo = int(np.argmax(logs)) + 1, int(np.argmin(logs)) + 1
    for idx, color, label in ((lo, GRAY, "softest site"), (hi, RED, "stiffest site")):
        f = frames[idx]
        d = np.linspace(0, f["depth"][-1], 60)
        ax.plot(f["depth"] * 1000, f["force"] * 1000, "o", color=color, label=f"FEM, {label} (vertex {f['vertex']})")
        ax.plot(d * 1000, hertz_force(10 ** f["logE"], d, f["radius"], f["poisson"]) * 1000, color=color,
                label=f"Hertz fit: E = {kpa(f['logE']):.2f} kPa")
    ax.set(title="Local stiffness estimate: least-squares Hertz fit", xlabel="indentation [mm]", ylabel="force [mN]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[2]
    dome.field(ax, kpa(scene.gt_logE), "Greys", None, None, "Estimated stiffness at each pressed site")
    sc = ax.scatter(dome.xy[order, 0], dome.xy[order, 1], c=kpa(logs), cmap="viridis", s=70, edgecolor="k", lw=0.5)
    dome.lesions(ax, color=RED)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="kPa")
    fig.suptitle(f"Contact physics | finite-element press (0.5 mm) at each chosen vertex, scene {scene.scene_id} "
                 f"(background {kpa(scene.background_logE):.1f} kPa, dashed = lesions)")
    fig.savefig(out / "contact_physics.png")
    plt.close(fig)


def map_figure(t, out, steps=(0, 5, 10, 20, 40)):
    scene, frames = t["scene"], t["frames"]
    dome = Dome(t["mesh"], scene)
    vmin, vmax = stiffness_limits(t)
    fig, axes = plt.subplots(3, len(steps) + 1, figsize=(3.0 * (len(steps) + 1), 8.6), layout="constrained")
    sd_max = frames[0]["raw_sd"].max()
    for col, step in enumerate(steps):
        f = frames[step]
        im0 = dome.field(axes[0, col], kpa(f["raw_mean"]), "viridis", vmin, vmax, f"{step} presses")
        im1 = dome.field(axes[1, col], f["raw_sd"], "magma", 0, sd_max)
        im2 = dome.field(axes[2, col], kpa(f["mean"]), "viridis", vmin, vmax, f"RMSE {f['metrics']['logE_rmse']:.3f}")
        for row in range(3):
            done = presses(t, step)
            if done:
                dome.points(axes[row, col], done, s=9, color="white", edgecolor="k", lw=0.3)
            dome.lesions(axes[row, col])
    im = dome.field(axes[0, -1], kpa(scene.gt_logE), "viridis", vmin, vmax, "ground truth")
    dome.lesions(axes[0, -1])
    axes[1, -1].axis("off")
    dome.field(axes[2, -1], kpa(scene.gt_logE), "viridis", vmin, vmax, "ground truth")
    dome.lesions(axes[2, -1])
    fig.colorbar(im0, ax=axes[0, :], shrink=0.8, label="kPa")
    fig.colorbar(im1, ax=axes[1, :], shrink=0.8, label="sd of log10 E")
    fig.colorbar(im2, ax=axes[2, :], shrink=0.8, label="kPa")
    axes[0, 0].set_ylabel("graph-GP mean")
    axes[1, 0].set_ylabel("graph-GP uncertainty")
    axes[2, 0].set_ylabel("calibrated reconstruction")
    fig.suptitle(f"Stiffness mapping | map from sparse presses (scene {scene.scene_id}): graph Gaussian process over the mesh; "
                 "bottom row = reconstruction (exploration part) that corrects the attenuated lesion response")
    fig.savefig(out / "stiffness_mapping.png")
    plt.close(fig)


def explore_figure(t, out):
    scene, frames = t["scene"], t["frames"]
    dome = Dome(t["mesh"], scene)
    order = presses(t)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), layout="constrained")
    ax = axes[0]
    dome.field(ax, kpa(scene.gt_logE), "Greys", None, None, "press order: first 5 fixed coverage, then adaptive")
    dome.points(ax, np.flatnonzero(t["region"]), s=8, color="#b0bec5")
    ax.plot(dome.xy[order, 0], dome.xy[order, 1], color=GRAY, lw=0.5, alpha=0.6)
    sc = ax.scatter(dome.xy[order, 0], dome.xy[order, 1], c=np.arange(1, len(order) + 1), cmap="plasma", s=46, edgecolor="k", lw=0.4)
    dome.lesions(ax, color=RED)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="press number")
    dome.field(axes[1], frames[-1]["raw_p"], "Reds", 0, 1, f"graph-GP abnormal probability (Dice {frames[-1]['raw_metrics']['dice']:.2f})")
    dome.gt(axes[1])
    im = dome.field(axes[2], frames[-1]["p"], "Reds", 0, 1, f"FEM detection head score (Dice {frames[-1]['metrics']['dice']:.2f})")
    dome.gt(axes[2])
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    ax = axes[3]
    steps = np.arange(len(frames))
    ax.plot(steps, [f["metrics"]["dice"] for f in frames], color=RED, label="with detection head")
    ax.plot(steps, [f["raw_metrics"]["dice"] for f in frames], color=GRAY, label="graph-GP only")
    ax.set(title="Dice vs number of presses (this scene)", xlabel="presses", ylabel="Dice", ylim=(-0.02, 1.02))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.suptitle(f"Exploration | where to press and what is abnormal (scene {scene.scene_id}): where to press next, and which vertices are abnormal (black = ground truth)")
    fig.savefig(out / "exploration.png")
    plt.close(fig)


def load_rows(run):
    with open(Path(run) / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("seed", "scene_id", "n_inclusions", "step", "n_pred_abnormal", "n_gt_abnormal"):
            r[k] = int(r[k])
        for k in ("dice", "false_alarm_rate", "logE_rmse"):
            r[k] = float(r[k])
        r["clean_scene_false_positive"] = float(r["clean_scene_false_positive"]) if r["clean_scene_false_positive"] not in ("", "nan") else np.nan
    return rows


def results_figure(rows, out, baseline_rows=None, full="rgb", without="no_a"):
    budget = max(r["step"] for r in rows)
    head_name = "detection head" if baseline_rows is None else "detection head + correction"
    if baseline_rows is not None:  # 보정 전 판정 모델의 같은 장면 결과를 함께 그린다
        rows = rows + [{**r, "output": "head0"} for r in baseline_rows if r["prior"] == full and r["output"] == "head"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), layout="constrained")
    styles = {(full, "head"): (RED, "-", f"full pipeline (perception region + organ prior), {head_name}"),
              (without, "head"): ("#1565c0", "--", f"without perception (all 49 sites, flat prior), {head_name}"),
              (full, "head0"): (AMBER, "-", "full pipeline, detection head without correction"),
              (full, "raw"): (GRAY, "-", "full pipeline, graph-GP only")}
    table = {}
    for (prior, output), (color, ls, label) in styles.items():
        sel = [r for r in rows if r["prior"] == prior and r["output"] == output]
        if not sel:
            continue
        curves = {k: [] for k in ("dice", "far", "rmse", "clean")}
        for step in range(budget + 1):
            s = [r for r in sel if r["step"] == step]
            abn = [r["dice"] for r in s if r["n_gt_abnormal"] > 0]
            clean = [r["clean_scene_false_positive"] for r in s if r["n_gt_abnormal"] == 0]
            curves["dice"].append(np.mean(abn))
            curves["far"].append(100 * np.mean([r["false_alarm_rate"] for r in s]))
            curves["rmse"].append(np.mean([r["logE_rmse"] for r in s]))
            curves["clean"].append(100 * np.mean(clean) if clean else np.nan)
        table[f"{prior}/{output}"] = {k: {str(st): float(v[st]) for st in (5, 10, 20, 30, 40) if st <= budget} for k, v in curves.items()}
        for ax, key in zip(axes, ("dice", "far", "rmse", "clean")):
            ax.plot(range(budget + 1), curves[key], color=color, ls=ls, label=label)
    titles = ("Dice on scenes with lesions ↑", "false-alarm rate on normal vertices [%] ↓",
              "stiffness-map RMSE [log10 Pa] ↓", "lesion-free scenes with any false positive [%] ↓")
    for ax, title in zip(axes, titles):
        ax.set(title=title, xlabel="number of presses")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[3].set_ylim(-0.5, 10)
    n_scenes = len({r["scene_id"] for r in rows})
    n_abn = len({r["scene_id"] for r in rows if r["n_gt_abnormal"] > 0})
    fig.suptitle(f"Full-pipeline results: {n_scenes} synthetic scenes ({n_abn} with lesions) × {len({r['seed'] for r in rows})} seeds, "
                 "real FEM at every press, 0.5 mm indentation")
    fig.savefig(out / "results.png")
    plt.close(fig)
    return table


def pick_scenes(rows, full="rgb"):
    final = [r for r in rows if r["prior"] == full and r["output"] == "head" and r["step"] == max(x["step"] for x in rows)
             and r["seed"] == 0 and r["n_gt_abnormal"] > 0]
    dice = np.array([r["dice"] for r in final])
    typical = final[int(np.argmin(np.abs(dice - np.median(dice))))]["scene_id"]
    best = final[int(dice.argmax())]["scene_id"]
    return [typical] if typical == best else [typical, best]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--run", default="results/pipeline")
    ap.add_argument("--out", default="docs/figs/pipeline")
    ap.add_argument("--scenes", type=int, nargs="*", default=None)
    ap.add_argument("--baseline-run", default=None, help="보정 없는 판정 모델의 실행 폴더(결과 곡선에 함께 그린다)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    full, without = cfg["priors"][0]["name"], cfg["priors"][1]["name"]  # 첫 조건 = 전체 연결, 둘째 = 비교 조건
    rows = load_rows(args.run) if (Path(args.run) / "metrics.csv").is_file() else None
    if rows is not None:
        summary["results"] = results_figure(rows, out, load_rows(args.baseline_run) if args.baseline_run else None, full, without)
    scenes = args.scenes or pick_scenes(rows, full)
    summary["scenes"] = {}
    for i, sid in enumerate(scenes):
        t = trace(cfg, full, sid)
        last = t["frames"][-1]
        summary["scenes"][str(sid)] = {"lesions": len(t["scene"].inclusions), "dice_40": last["metrics"]["dice"],
                                       "rmse_40": last["metrics"]["logE_rmse"], "candidates": int(t["region"].sum()),
                                       "choice": "typical (median Dice)" if i == 0 and not args.scenes else "chosen"}
        overview(t, out)
        episode_gif(t, out)
        if i == 0:
            contact_figure(t, out)
            map_figure(t, out)
            explore_figure(t, out)
    summary["perception"] = perception_figure(cfg, scenes, out)
    organ_summary = organ_view_figure(cfg, out)
    if organ_summary is not None:
        summary["organ_views"] = organ_summary
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
