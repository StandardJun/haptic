"""Verify saved contact traces against both surface exports and summarize paired validation results."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from perception.camera import PinholeCamera
from perception.diagnose_liver_rgb import write_csv
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import OUT, ROOT
from perception.vision_cache import sha256


def average(rows, key):
    values = [float(r[key]) for r in rows if r[key] != ""]
    return float(np.mean(values)) if values else None


def surface_scores(rows):
    return {
        "frames": len(rows), "subjects": len({r["subject"] for r in rows}),
        "box_hits": sum(r["located"] == "True" for r in rows),
        "name_hits": sum(r["label"] == r["predicted_label"] for r in rows),
        "empty_auto": sum(int(r["auto_vertices"]) == 0 for r in rows),
        "empty_gt": sum(int(r["gt_vertices"]) == 0 for r in rows),
        **{k: average(rows, k) for k in ("native_dice", "precision", "coverage", "area_iou")},
        **{k: sum(int(r[k]) for r in rows) for k in ("predicted_pixels", "background_fp_pixels", "occluder_fp_pixels")},
    }


def contact_scores(rows):
    return {
        "episodes": len(rows), "contacts": sum(int(r["contacts"]) for r in rows),
        "outside_gt": sum(int(r["outside_gt"]) for r in rows),
        "episodes_outside_gt": sum(int(r["outside_gt"]) > 0 for r in rows),
        "stops": dict(Counter(r["stop"] for r in rows)),
        **{k: average(rows, k) for k in ("whole_mesh_felt_rmse", "whole_mesh_logE_rmse")},
    }


def plot_example(out, row, episode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ann = next(r for r in json.loads((ROOT / "manifest.json").read_text())["rows"] if r["sample"] == row["sample"])
    rgb = np.asarray(Image.open(ROOT / ann["rgb"]).convert("RGB"))
    truth = np.asarray(Image.open(ROOT / ann["mask"]).convert("L")) > 0
    mask = np.asarray(Image.open(out / "masks" / (row["sample"] + ".png"))) > 0
    with np.load(ROOT / ann["geometry"]) as geo:
        camera = PinholeCamera(rgb.shape[1], rgb.shape[0], geo["K"], geo["T_cw"])
    with np.load(out / row["auto_region"]) as region, np.load(out / row["gt_region"]) as ref:
        uv, _ = camera.project(region["vertices"])
        gt, auto = ref["allowed_vertices"], region["allowed_vertices"]
    ids = np.asarray(json.loads(episode["vertex_ids"]), dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    for ax in axes:
        ax.imshow(rgb)
        ax.set(xlabel="Image x (px)", ylabel="Image y (px)")
    axes[0].contour(truth, levels=[.5], colors=["#48f4b2"], linewidths=1)
    axes[0].contour(mask, levels=[.5], colors=["#ffae32"], linewidths=1)
    axes[0].legend(handles=[Line2D([], [], color=color, label=label) for color, label in
                   (("#48f4b2", "GT outline"), ("#ffae32", "RGB prediction"))], loc="lower right", fontsize=8)
    axes[0].set_title(f"Native mask | Dice {float(row['native_dice']):.3f}")
    for inside, color, title in ((gt & ~auto, "#1bbce0", "GT only"), (auto & ~gt, "#ffac30", "RGB only")):
        axes[1].scatter(*uv[inside].T, s=4, c=color, label=title)
    for inside, color, title in ((gt[ids], "white", "Contact inside GT"), (~gt[ids], "#eb2353", "Contact outside GT")):
        axes[1].scatter(*uv[ids[inside]].T, s=23, c=color, edgecolors="black", linewidths=.6, label=title)
    axes[1].legend(fontsize=7, loc="lower right")
    axes[1].set_title(f"Original vertices | area IoU {float(row['area_iou']):.3f}")
    fig.suptitle(f"Lowest surface IoU: {row['sample']}  |  RGB label: {row['predicted_label']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "lowest_surface_iou.png", dpi=160)
    plt.close(fig)


def report(out):
    frames = read_csv(out / "surfaces.csv")
    episodes = read_csv(out / "episodes.csv")
    cfg = json.loads((out / "contact_config.json").read_text())
    if cfg["surfaces_sha256"] != sha256(out / "surfaces.csv"):
        raise ValueError("Surface results changed since the contact experiment")
    arms = cfg["arms"]
    by_sample = defaultdict(dict)
    for ep in episodes:
        key = ep["arm"]
        if key in by_sample[ep["sample"]] or key not in arms:
            raise ValueError("Duplicate or unknown arm")
        by_sample[ep["sample"]][key] = ep
    if set(by_sample) != {r["sample"] for r in frames}:
        raise ValueError("Contact traces and frame IDs differ")
    paired = []
    misses = []
    annotations = {r["sample"]: r for r in json.loads((ROOT / "manifest.json").read_text())["rows"]
                   if r["split"] == "validation"}
    for row in frames:
        group = by_sample[row["sample"]]
        if set(group) != set(arms):
            raise ValueError("Missing paired episode")
        with np.load(out / row["gt_region"]) as ref, np.load(out / row["auto_region"]) as pred:
            gt, auto = ref["allowed_vertices"], pred["allowed_vertices"]
            vertices = ref["vertices"]
        ann = annotations[row["sample"]]
        with np.load(ROOT / ann["geometry"]) as geo:
            geom_ids = geo["geometry_id"]
            camera = PinholeCamera(geom_ids.shape[1], geom_ids.shape[0], geo["K"], geo["T_cw"])
        distances = distance_transform_edt(geom_ids != 0)
        for arm in arms:
            ep = group[arm]
            ids = np.array(json.loads(ep["vertex_ids"]), dtype=int)
            allowed = gt if arm == "gt_mask_gt_prior" else auto
            if (len(ids) != len(set(ids)) or len(ids) != int(ep["contacts"]) or np.any((ids < 0) | (ids >= len(gt)))
                    or not allowed[ids].all() or int((~gt[ids]).sum()) != int(ep["outside_gt"])
                    or len(ids) != min(int(allowed.sum()), cfg["budget"])):
                raise ValueError(f"Invalid contact trace: {row['sample']} {arm}")
            outside = ids[~gt[ids]]
            if len(outside):
                uv, _ = camera.project(vertices[outside])
                for vertex, (x, y) in zip(outside, np.floor(uv + .5).astype(int), strict=True):
                    pixel_id = int(geom_ids[y, x])
                    if pixel_id == 0:
                        raise ValueError("GT-exterior contact projects to a GT-interior pixel")
                    misses.append({"sample": row["sample"], "arm": arm, "vertex_id": int(vertex),
                                   "x_px": x, "y_px": y, "geometry_id_at_pixel": pixel_id,
                                   "distance_to_gt_pixel_px": distances[y, x]})
        oracle, mask, model = (group[a] for a in arms)
        if len({e["scene_id"] for e in group.values()}) != 1:
            raise ValueError("Paired arms used different scenes")
        changes = {}
        for k in ("whole_mesh_felt_rmse", "whole_mesh_logE_rmse"):
            changes[k + "_mask_delta"] = float(mask[k]) - float(oracle[k])
            changes[k + "_prior_delta"] = float(model[k]) - float(mask[k])
        paired.append({"sample": row["sample"], "subject": row["subject"], "organ": row["organ"],
                       "rgb_name_correct": row["label"] == row["predicted_label"], **changes})
    write_csv(out / "paired_deltas.csv", paired)
    if misses:
        write_csv(out / "outside_gt_contacts.csv", misses)
    grouped = defaultdict(list)
    for r in frames:
        for k in ("organ", "subject", "occluded"):
            grouped[k, r[k]].append(r)
    summary = {
        "surface": surface_scores(frames),
        "surface_by_group": [{"group": k, "value": v, **surface_scores(rows)} for (k, v), rows in grouped.items()],
        "contacts": {arm: contact_scores([e for e in episodes if e["arm"] == arm]) for arm in arms},
        "outside_gt_pixels": {arm: {
            "background": sum(r["geometry_id_at_pixel"] < 0 for r in subset),
            "occluder": sum(r["geometry_id_at_pixel"] > 0 for r in subset),
            "max_distance_to_gt_pixel_px": float(max((r["distance_to_gt_pixel_px"] for r in subset), default=0)),
        } for arm in arms if (subset := [r for r in misses if r["arm"] == arm])},
        "contact_deltas_by_name": [
            {"correct": flag, "frames": len(rows), **{k: average(rows, k) for k in paired[0] if k.endswith("_delta")}}
            for flag in (True, False) if (rows := [r for r in paired if r["rgb_name_correct"] == flag])
        ],
        "dsad": next(r for r in read_csv(out / "dsad_groups.csv") if r["axis"] == "all"),
    }
    worst = min((r for r in frames if r["area_iou"] != ""), key=lambda r: float(r["area_iou"]))
    plot_example(out, worst, by_sample[worst["sample"]]["auto_mask_rgb_prior"])
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    report(parser.parse_args().out)
