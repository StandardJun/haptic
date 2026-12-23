"""에피소드 하나를 3D로 본다: 접촉이 늘어날 때 강성 지도가 정답에 가까워지는 과정.

실행 예
  python scripts/view_episode.py --scene 6                       # results/view/ 에 PNG + GIF 저장
  python scripts/view_episode.py --scene 6 --method gp_straddle --prior no_prior --budget 30
  python scripts/view_episode.py --scene 6 --show                # 창을 띄워 슬라이더로 접촉 횟수를 움직인다(화면이 있을 때)
  python scripts/view_episode.py --list                          # 장면 목록(내포물 수, 장기)

패널: 정답(내포물 자체 강성) / 느껴지는 강성(모든 점을 눌렀을 때) / 추정 평균 / 추정 불확실성 / 이상 확률 / 지표 곡선.
검은 점 = 누른 곳, 초록 선 = 정답 이상 영역 윤곽.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import copy

import matplotlib
import numpy as np
import yaml

from explore import dataset
from explore.metrics import evaluate
from haptic import registry
from haptic.contracts import PressCommand

PANELS = [  # (키, 제목, 색 범위, 색상표)
    ("gt", "true log10(E/Pa)\n(inclusion stiffness)", (2.5, 5.0), "magma"),
    ("felt", "felt log10(E/Pa)\n(press every vertex)", (2.5, 5.0), "magma"),
    ("mean", "estimated mean log10(E/Pa)", (2.5, 5.0), "magma"),
    ("sd", "estimated sd log10(E/Pa)", (0.0, 0.6), "viridis"),
    ("p", "P(abnormal)", (0.0, 1.0), "RdBu_r"),
]


def run_episode(cfg: dict, scene_index: int, method: str, prior_name: str, seed: int, budget: int) -> dict:
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(next(p for p in cfg["priors"] if p["name"] == prior_name).get("override", {})))
    policy_spec = next(m for m in cfg["methods"] if m["name"] == method)["policy"]
    ds = dataset.build({**cfg, "base": {**cfg["base"], "n_scenes": max(scene_index + 1, 1)}})
    mesh, scene = ds["mesh"], ds["scenes"][scene_index]
    felt = ds["felt"][scene.scene_id]
    perception = registry.build("prior", c["prior"], seed=seed)
    prior = perception.for_scene(scene)
    tissue = registry.build("tissue", c["tissue"], seed=seed)
    estimator = registry.build("estimator", c["estimator"])
    mapper = registry.build("mapper", c["mapper"])
    policy = registry.build("policy", policy_spec, seed=seed)
    tissue.reset(scene, mesh)
    policy.reset(mesh, prior)
    smap = mapper.reset(mesh, prior)
    snaps = [smap]
    for step in range(1, budget + 1):
        v = policy.select(smap, mesh, prior, budget - step + 1)
        smap = mapper.update(estimator(tissue.press(PressCommand(scene.scene_id, v, c["press"]["max_depth_m"], c["press"]["max_force_N"]))))
        snaps.append(smap)
    metrics = [evaluate(s, scene, felt_logE=felt, abnormal_ratio=prior.abnormal_ratio) for s in snaps]
    return {"mesh": mesh, "scene": scene, "felt": felt, "snaps": snaps, "metrics": metrics, "prior": prior,
            "title": f"scene {scene_index} (id {scene.scene_id}): {scene.organ}, {len(scene.inclusions)} inclusion(s) | "
                     f"tissue={c['tissue']['name']}, mapper={c['mapper']['name']}, policy={method}, prior={prior_name}, seed={seed}"}


class Viewer:
    def __init__(self, ep: dict, plt):
        self.ep, self.plt = ep, plt
        mesh, scene = ep["mesh"], ep["scene"]
        V, F = mesh.vertices * 1000, mesh.faces
        self.V, self.F = V, F
        self.fig = plt.figure(figsize=(15, 8.6))
        self.fig.suptitle(ep["title"] + "\nblack dots: contacts, green: true abnormal outline", fontsize=9)
        self.surfs = {}
        # 정답 이상 영역 윤곽: 면의 세 꼭짓점 중 일부만 이상인 면의 변 중점들을 잇는 대신, 경계 꼭짓점을 점으로 찍는다
        A = mesh.adjacency
        boundary = scene.gt_abnormal & (np.asarray(A @ (~scene.gt_abnormal).astype(float)).ravel() > 0)
        for i, (key, title, (vmin, vmax), cmap) in enumerate(PANELS):
            ax = self.fig.add_subplot(2, 3, i + 1, projection="3d", computed_zorder=False)  # 점이 곡면에 가려지지 않게
            surf = ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=F, cmap=cmap, linewidth=0, antialiased=False, shade=False, zorder=1)
            surf.set_clim(vmin, vmax)
            self.fig.colorbar(surf, ax=ax, fraction=0.03, pad=0.02)
            if boundary.any():
                ax.plot(V[boundary, 0], V[boundary, 1], V[boundary, 2] + 0.3, ".", color="lime", ms=2.5, zorder=5)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("x [mm]", fontsize=7)
            ax.set_ylabel("y [mm]", fontsize=7)
            ax.set_zticks([])
            ax.tick_params(labelsize=6)
            ax.set_box_aspect((np.ptp(V[:, 0]), np.ptp(V[:, 1]), max(np.ptp(V[:, 2]), 1e-9) * 1.5))
            ax.view_init(elev=55, azim=-60)
            self.surfs[key] = (ax, surf, ax.plot([], [], [], "o", color="black", mec="white", mew=0.5, ms=4, zorder=10)[0] if key in ("mean", "sd", "p") else None)
        self._set("gt", scene.gt_logE)
        self._set("felt", ep["felt"])

        self.axm = self.fig.add_subplot(2, 3, 6)
        steps = np.arange(len(ep["snaps"]))
        m = ep["metrics"]
        self.axm.plot(steps, [x["felt_rmse"] for x in m], color="#0072B2", label="map error: RMSE vs felt map [log10 Pa]")
        self.axm.plot(steps, [x["dice"] for x in m], color="#D55E00", label="Dice vs true abnormal region")
        self.axm.plot(steps, [x["felt_dice"] for x in m], color="#009E73", ls="--", label="Dice vs felt abnormal region")
        self.cursor = self.axm.axvline(0, color="0.3", lw=1)
        self.axm.set_xlabel("number of contacts")
        self.axm.set_ylabel("metric value")
        self.axm.set_ylim(-0.02, 1.02)
        self.axm.grid(alpha=0.3)
        self.axm.legend(fontsize=7, loc="upper right")
        self.fig.subplots_adjust(left=0.02, right=0.97, bottom=0.08, top=0.9, wspace=0.12, hspace=0.18)
        pos = self.axm.get_position()
        self.axm.set_position([pos.x0 + 0.035, pos.y0 + 0.02, pos.width - 0.04, pos.height - 0.06])
        self.update(0)

    def _set(self, key: str, vertex_values: np.ndarray) -> None:
        self.surfs[key][1].set_array(vertex_values[self.F].mean(axis=1))  # 면 색 = 세 꼭짓점 평균

    def update(self, step: int) -> None:
        step = int(step)
        smap, m = self.ep["snaps"][step], self.ep["metrics"][step]
        self._set("mean", smap.mean_logE)
        self._set("sd", smap.sd_logE)
        self._set("p", smap.p_abnormal)
        P = self.V[smap.observed_vertices] if smap.observed_vertices else np.empty((0, 3))
        for key in ("mean", "sd", "p"):
            dots = self.surfs[key][2]
            dots.set_data(P[:, 0], P[:, 1])
            dots.set_3d_properties(P[:, 2] + 0.5)
        self.cursor.set_xdata([step, step])
        self.axm.set_title(f"contacts = {step}:  map RMSE {m['felt_rmse']:.3f},  Dice {m['dice']:.2f},  "
                           f"background {smap.background_logE[0]:.2f} (true {self.ep['scene'].background_logE:.2f})", fontsize=9)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--scene", type=int, default=6, help="장면 순번(0부터)")
    ap.add_argument("--method", default=None, help="설정 파일 methods의 이름(기본: 마지막 방법)")
    ap.add_argument("--prior", default=None, help="설정 파일 priors의 이름(기본: 첫 번째)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=None, help="접촉 횟수(기본: 설정의 최대 예산)")
    ap.add_argument("--out", default="results/view")
    ap.add_argument("--show", action="store_true", help="창을 띄워 슬라이더로 본다")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--list", action="store_true", help="장면 목록만 출력")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))

    if args.list:
        ds = dataset.build({**cfg, "reference_tissue": cfg.get("reference_tissue", cfg["base"]["tissue"])})
        log_k = np.log10(ds["table"].abnormal_ratio)
        print("순번  장기      내포물  이상 꼭짓점  그중 느껴지는 것")
        for i, s in enumerate(ds["scenes"]):
            felt_abn = (ds["felt"][s.scene_id] - s.background_logE) > log_k
            print(f"{i:4d}  {s.organ:9s} {len(s.inclusions):3d} {int(s.gt_abnormal.sum()):10d} {int((felt_abn & s.gt_abnormal).sum()):12d}")
        return

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    method = args.method or cfg["methods"][-1]["name"]
    prior = args.prior or cfg["priors"][0]["name"]
    budget = args.budget or max(cfg["budgets"])
    ep = run_episode(cfg, args.scene, method, prior, args.seed, budget)
    viewer = Viewer(ep, plt)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"scene{args.scene}_{method}_{prior}"
    viewer.update(budget)
    viewer.fig.savefig(out / f"{stem}_final.png", dpi=110)
    print(out / f"{stem}_final.png")
    if not args.no_gif:
        from matplotlib.animation import FuncAnimation, PillowWriter

        anim = FuncAnimation(viewer.fig, viewer.update, frames=list(range(budget + 1)) + [budget] * 5)
        anim.save(out / f"{stem}.gif", writer=PillowWriter(fps=4), dpi=70)
        print(out / f"{stem}.gif")
    if args.show:
        from matplotlib.widgets import Slider

        viewer.fig.subplots_adjust(bottom=0.12)
        slider = Slider(viewer.fig.add_axes([0.2, 0.03, 0.6, 0.03]), "contacts", 0, budget, valinit=budget, valstep=1)
        slider.on_changed(lambda v: (viewer.update(v), viewer.fig.canvas.draw_idle()))
        plt.show()


if __name__ == "__main__":
    main()
