"""Run the real episode loop with A's GT contact mask and plot the result.

First: py -3.11 -X utf8 -m perception.demo_projection
Then:  py -3.11 -X utf8 -m explore.demo_region_episode
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from explore.run_episode import run


def _plot(path, mesh, scene, smap, region, contacts, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(11.5, 9), layout="constrained")
    ax = fig.add_subplot(221)
    with np.load(region.source, allow_pickle=False) as data:
        if "source_mask" in data and "uv" in data:
            ax.imshow(data["source_mask"], cmap="gray", vmin=0, vmax=1)
            pixels = data["uv"][contacts]
            ax.scatter(pixels[:, 0], pixels[:, 1], c="#ec407a", marker="x", s=30, label="Actual presses")
        else:
            ax.text(0.5, 0.5, "No image preview in region file", ha="center", transform=ax.transAxes)
    ax.set(title="A: source target mask + actual contact pixels", xlabel="u [px]", ylabel="v [px]")
    if len(contacts):
        ax.legend(loc="lower left", fontsize=8)

    ax = fig.add_subplot(222, projection="3d")
    V = mesh.vertices * 1000
    ax.add_collection3d(Poly3DCollection(V[mesh.faces], facecolor="#d9d9d9", edgecolor="#999999", linewidth=0.1, alpha=0.15))
    for take, colour, label in ((~region.allowed_vertices, "#9ba2af", "Not contactable"),
                                (region.allowed_vertices, "#62b98c", "Allowed")):
        ax.scatter(*V[take].T, s=5, c=colour, label=label, depthshade=False)
    if len(contacts):
        ax.scatter(*V[contacts].T, s=35, c="#d81b60", marker="x", label="Actual presses", depthshade=False)
    ax.auto_scale_xyz(V[:, 0], V[:, 1], V[:, 2])
    ax.set_box_aspect(np.maximum(np.ptp(V, axis=0), 1), zoom=0.80)
    ax.view_init(elev=35, azim=-55)
    ax.set(title=f"D: {len(contacts)} presses / {region.allowed_vertices.sum()} candidates", xlabel="X [mm]", ylabel="Y [mm]")
    ax.text2D(0.87, 0.5, "Z [mm]", transform=ax.transAxes, rotation=90, fontsize=8)
    ax.set_zticks([-15, -10, -5, 0])
    ax.tick_params(labelsize=7)
    ax.legend(loc="upper left", fontsize=7)

    tri = mtri.Triangulation(V[:, 0], V[:, 1], mesh.faces)
    for position, values, title, cmap, limits in (
        (223, smap.mean_logE, "C: inferred stiffness on the FULL mesh", "magma", {}),
        (224, smap.p_abnormal, "C: abnormal probability on the FULL mesh", "RdBu_r", {"vmin": 0, "vmax": 1}),
    ):
        ax = fig.add_subplot(position)
        image = ax.tripcolor(tri, values, shading="gouraud", cmap=cmap, **limits)
        if len(contacts):
            ax.scatter(V[contacts, 0], V[contacts, 1], marker="x", c="cyan", s=20)
        if scene.gt_abnormal.any():
            ax.tricontour(tri, scene.gt_abnormal.astype(float), levels=[0.5], colors="lime", linewidths=1.0)
        ax.set(title=title, xlabel="X [mm]", ylabel="Y [mm]", aspect="equal")
        fig.colorbar(image, ax=ax, label="log10(E / Pa)" if position == 223 else "P(abnormal)", fraction=0.046)
    names = {key: config[key] if isinstance(config[key], str) else config[key]["name"] for key in ("tissue", "policy", "prior")}
    fig.suptitle(f"Contact-region integration: tissue={names['tissue']}, policy={names['policy']}, prior={names['prior']}\n"
                 "Green outlines = true abnormal regions; classification/segmentation models are not used in this fixture", fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def run_demo(config, out_dir=None):
    if int(config["n_scenes"]) != 1 or config.get("contact_region") is None:
        raise ValueError("This visual demo needs one scene and contact_region; use run_episode for batches")
    latest = {}

    def observe(scene, mesh, smap, region):
        latest.update(scene=scene, mesh=mesh, smap=copy.deepcopy(smap), region=region)

    out = run(config, out_dir, on_step=observe)
    with (out / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    contacts = np.array([int(row["vertex_id"]) for row in rows if row["vertex_id"] != ""], dtype=np.int64)
    mesh, scene, smap, region = (latest[key] for key in ("mesh", "scene", "smap", "region"))
    if not np.all(region.allowed_vertices[contacts]):
        raise AssertionError("A recorded press is outside the region")
    np.savez_compressed(out / "episode.npz", mesh_id=np.array(mesh.mesh_id), vertices=mesh.vertices,
                        faces=mesh.faces, allowed_vertices=region.allowed_vertices,
                        pressed_vertex_ids=contacts, mean_logE=smap.mean_logE, sd_logE=smap.sd_logE,
                        p_abnormal=smap.p_abnormal, gt_abnormal=scene.gt_abnormal, gt_logE=scene.gt_logE)
    _plot(out / "episode.png", mesh, scene, smap, region, contacts, config)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/perception_region.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--policy", choices=("random", "grid", "grid_geodesic", "gp_uncertainty", "gp_ucb", "gp_straddle"))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--region", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.policy:
        config["policy"] = {"name": args.policy}
    if args.budget is not None:
        config["budget"] = args.budget
    if args.region:
        config["contact_region"] = {"path": str(args.region)}
    out = run_demo(config, args.out)
    print((out / "summary.json").read_text(encoding="utf-8"))
    print(f"Output: {out.resolve()}")


if __name__ == "__main__":
    main()
