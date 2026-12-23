"""C 지도 시각화: 정답 logE, mean_logE, sd_logE, p_abnormal을 접촉 스텝별로 그린다.

평면 투영(x, y)으로 그리므로 지금의 평면 격자 메시용이다. 곡면 메시는 PyVista로 바꿔야 한다(C-009).
색 범위는 모든 그림에서 고정(COLOR_RANGES).

실행: python -m mapping.viz --config configs/mapping_viz.yaml
결과: results/<name>/map_scene<id>.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import yaml

from haptic import registry
from haptic.contracts import PressCommand, Scene, StiffnessMap, SurfaceMesh

COLOR_RANGES = {
    "gt_logE": (2.5, 5.0),
    "mean_logE": (2.5, 5.0),
    "sd_logE": (0.0, 0.6),
    "p_abnormal": (0.0, 1.0),
}
LABELS = {
    "gt_logE": "true log10(E / Pa)",
    "mean_logE": "mean log10(E / Pa)",
    "sd_logE": "sd log10(E / Pa)",
    "p_abnormal": "P(abnormal)",
}


def plot_maps(mesh: SurfaceMesh, scene: Scene, snapshots: list[tuple[int, StiffnessMap]], path: Path, title: str = "") -> None:
    tri = mtri.Triangulation(mesh.vertices[:, 0] * 1000, mesh.vertices[:, 1] * 1000, mesh.faces)
    cols = ["gt_logE", "mean_logE", "sd_logE", "p_abnormal"]
    fig, axes = plt.subplots(len(snapshots), len(cols), figsize=(3.6 * len(cols), 3.2 * len(snapshots)), squeeze=False)
    for r, (step, smap) in enumerate(snapshots):
        values = {"gt_logE": scene.gt_logE, "mean_logE": smap.mean_logE, "sd_logE": smap.sd_logE, "p_abnormal": smap.p_abnormal}
        for c, key in enumerate(cols):
            ax = axes[r, c]
            vmin, vmax = COLOR_RANGES[key]
            im = ax.tripcolor(tri, values[key], shading="gouraud", vmin=vmin, vmax=vmax, cmap="magma" if key != "p_abnormal" else "RdBu_r")
            if scene.gt_abnormal.any():
                ax.tricontour(tri, scene.gt_abnormal.astype(float), levels=[0.5], colors="lime", linewidths=1.2)
            if smap.observed_vertices:
                pv = mesh.vertices[smap.observed_vertices] * 1000
                ax.plot(pv[:, 0], pv[:, 1], "x", color="cyan", ms=5, mew=1.5)
            ax.set_aspect("equal")
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            ax.set_title(f"{LABELS[key]}\ncontacts = {step}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title + "  (green: true abnormal outline, cyan x: contacts)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    seed = int(cfg["seed"])
    mesh = registry.build("mesh", cfg["mesh"])
    perception = registry.build("prior", cfg["prior"])
    scenes = registry.build("scenes", cfg["scenes"]).generate(mesh, perception.table(), int(cfg["n_scenes"]), seed)
    tissue = registry.build("tissue", cfg["tissue"], seed=seed)
    estimator = registry.build("estimator", cfg["estimator"])
    out_dir = Path(cfg.get("output_root", "results")) / cfg["name"]

    for sid in cfg["scene_ids"]:
        scene = scenes[sid]
        prior = perception.for_scene(scene)
        mapper = registry.build("mapper", cfg["mapper"])
        policy = registry.build("policy", cfg["policy"], seed=seed)
        tissue.reset(scene, mesh)
        policy.reset(mesh, prior)
        smap = mapper.reset(mesh, prior)
        snaps = [(0, smap)] if 0 in cfg["steps"] else []
        for step in range(1, max(cfg["steps"]) + 1):
            v = policy.select(smap, mesh, prior, max(cfg["steps"]) - step + 1)
            smap = mapper.update(estimator(tissue.press(PressCommand(scene.scene_id, v, 0.004, 1.0))))
            if step in cfg["steps"]:
                snaps.append((step, smap))
        title = f"scene {scene.scene_id}: {scene.organ}, {len(scene.inclusions)} inclusion(s), mapper={cfg['mapper']['name']}, policy={cfg['policy']['name']}"
        path = out_dir / f"map_scene{scene.scene_id}.png"
        plot_maps(mesh, scene, snaps, path, title)
        print(path)


if __name__ == "__main__":
    main()
