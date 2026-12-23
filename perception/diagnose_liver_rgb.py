"""Paired appearance interventions on the frozen AMOS validation scenes and DSAD models."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from perception.camera import PinholeCamera
from perception.demo_projection import make_occluder
from perception.dsad_data import LABELS
from perception.evaluate_organ_rgb import BASE, JOINT, OUT, ROOT, checkpoint, prepare_sample
from perception.raycast import render_scene
from perception.render_organ_rgb import load_mesh, shade
from perception.train_vision import write_json
from perception.vision_metrics import VisionMetrics

# Fixed before inference. The same material changes are applied to every organ.
SETTINGS = {"original": {}, "albedo_low": {"albedo_gain": .70},
            "albedo_high": {"albedo_gain": 1.30}, "gloss_low": {"specular_gain": .25},
            "background_low": {"background_gain": .70}, "background_high": {"background_gain": 1.30}}


def check_intervention(before, after, allowed):
    changed = np.any(before != after, axis=2)
    if not changed.any() or np.any(changed & ~allowed):
        raise ValueError("Intervention must change RGB only on the intended surface")


def measure(model, image, batch):
    output = model(image)
    if not all(torch.isfinite(t).all() for t in output.values()):
        raise ValueError("Non-finite joint model output")
    probabilities = output["class_logits"][0].softmax(dim=0).tolist()
    metrics = VisionMetrics()
    metrics.update(output, batch, {})
    return {"predicted": LABELS[int(np.argmax(probabilities))], "dice": metrics.segmentation[0][2],
            **{f"p_{label}": p for label, p in zip(LABELS, probabilities)}}


def paired_summary(before, after):
    if not before or len(before) != len(after):
        raise ValueError("Expected complete matched pairs")
    liver_pairs = []
    false_before = false_after = 0
    for a, b in zip(before, after):
        if any(a[k] != b[k] for k in ("subject", "organ", "view", "occluded", "run")):
            raise ValueError("Mismatched anatomical scene")
        if a["target"] == "liver":
            liver_pairs.append((a, b))
        else:
            false_before += a["predicted"] == "liver"
            false_after += b["predicted"] == "liver"
    def liver_result(pairs):
        prob = np.array([[r["p_liver"] for r in pair] for pair in pairs])
        dice = np.array([[r["dice"] for r in pair] for pair in pairs])
        counts = [Counter(pair[i]["predicted"] for pair in pairs) for i in range(2)]
        return {"n": len(pairs), "correct_before": counts[0]["liver"], "correct_after": counts[1]["liver"],
                "predicted_before": dict(counts[0]), "predicted_after": dict(counts[1]),
                "p_liver_before": prob[:, 0].mean(), "p_liver_after": prob[:, 1].mean(),
                "delta_p_liver": (prob[:, 1]-prob[:, 0]).mean(),
                "dice_before": dice[:, 0].mean(), "dice_after": dice[:, 1].mean(),
                "delta_dice": (dice[:, 1]-dice[:, 0]).mean(),
                "label_changes": sum(a["predicted"] != b["predicted"] for a, b in pairs)}
    subjects = defaultdict(list)
    for pair in liver_pairs:
        subjects[pair[0]["subject"]].append(pair)
    return {"liver": liver_result(liver_pairs), "by_subject": {s: liver_result(p) for s, p in subjects.items()},
            "non_liver_n": len(before)-len(liver_pairs), "false_liver_before": false_before,
            "false_liver_after": false_after}


def compare(rows):
    scores = {}
    for run in JOINT:
        indexed = {(r["sample"], r["setting"]): r for r in rows if r["run"] == run}
        original = [r for (s, k), r in indexed.items() if k == "original"]
        comparisons = {key: paired_summary(original, [indexed[r["sample"], key] for r in original])
                       for key in SETTINGS if key != "original"}
        lighting = {(r["geometry"], r["light"]): r for r in original}
        front = [r for r in original if r["light"] == "front"]
        comparisons["front_to_side"] = paired_summary(front, [lighting[r["geometry"], "side"] for r in front])
        scores[run] = comparisons
    return scores


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_subjects(scores, path):
    """Plot within-subject differences; repeated views share the same anatomy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"albedo_low": "Surface brightness ×0.70", "albedo_high": "Surface brightness ×1.30",
              "gloss_low": "Highlight intensity ×0.25", "background_low": "Background brightness ×0.70",
              "background_high": "Background brightness ×1.30", "front_to_side": "Front → side light"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True, layout="constrained")
    for ax, run, name in zip(axes, JOINT, ("SegFormer-B0", "MobileNetV4 + U-Net")):
        comparisons = scores[run]
        ax.axvline(0, color="#555555", linewidth=1)
        for i, key in enumerate(labels):
            data = comparisons[key]
            points = [s["delta_p_liver"] * 100 for s in data["by_subject"].values()]
            ax.scatter(points, i + np.linspace(-.15, .15, len(points)), color="#4485a5", s=25,
                       label="Individual anatomy" if i == 0 else None)
            ax.scatter(data["liver"]["delta_p_liver"] * 100, i, marker="D", s=40, color="#282433",
                       label="Mean" if i == 0 else None)
        ax.set(title=name, xlabel="Change in liver probability (percentage points)")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_yticks(range(len(labels)), labels.values())
    axes[0].invert_yaxis()
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("Liver classification under paired rendering changes | 5 AMOS anatomies")
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.inference_mode()
def diagnose(root, reference, out):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_summary = json.loads((reference / "summary.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if digest != original_summary["manifest_sha256"]:
        raise ValueError("Baseline and diagnostic validation manifests differ")
    previous = {(r["run"], r["sample"]): r for r in json.loads((reference / "predictions.json").read_text())}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    models, weights = {}, {}
    for run in JOINT:
        model, _, sha = checkpoint(BASE / run, device)
        if sha != original_summary["runs"][run]["sha256"]:
            raise ValueError(f"Checkpoint changed: {run}")
        models[run], weights[run] = model, sha

    groups = defaultdict(list)
    validation = manifest["source"]["splits"]["validation"]
    for row in manifest["rows"]:
        if row["split"] == "validation":
            if row["subject"] not in validation:
                raise ValueError("Unexpected validation subject")
            groups[row["geometry"]].append(row)
    actual = Counter((r["subject"], r["label"], r["view"], r["occluded"], r["light"])
                     for group in groups.values() for r in group)
    expected = {(s, label, v, oc, light) for s in validation for label in LABELS
                for v in (0, 1) for oc in (False, True) for light in ("front", "side")}
    if set(actual) != expected or any(n != 1 for n in actual.values()):
        raise ValueError("Validation is missing a matched class, view, light or occlusion")
    results = []
    plan = {"seed": manifest["seed"], "subjects": validation, "settings": SETTINGS,
            "lighting_pair": ["front", "side"], "checkpoint_sha256": weights, "manifest_sha256": digest,
            "device": str(device), "roi_gt_assisted": True, "optimizer_steps": 0, "test_accessed": False}
    write_json(out / "config.json", plan)
    for geometry, group in groups.items():
        first = group[0]
        if len(group) != 2 or {r["light"] for r in group} != {"front", "side"} or any(
            first[k] != group[1][k] for k in ("subject", "organ", "view", "occluded", "mesh", "mask", "material_seed")
        ):
            raise ValueError(f"Lighting pair differs in geometry or material: {geometry}")
        mesh = load_mesh(root / first["mesh"])
        with Image.open(root / first["mask"]) as annotation:
            mask = np.asarray(annotation) != 0
        with np.load(root / geometry) as data:
            camera = PinholeCamera(mask.shape[1], mask.shape[0], data["K"], data["T_cw"])
            meshes = [mesh, make_occluder(camera)] if first["occluded"] else [mesh]
            hit = render_scene(meshes, camera)
            if (not np.array_equal(hit.geometry_id == 0, mask)
                    or not np.array_equal(hit.face_id, data["face_id"])
                    or not np.array_equal(hit.geometry_id, data["geometry_id"])
                    or not np.array_equal(hit.depth_m.astype(np.float32), data["depth_m"])):
                raise ValueError(f"Original surface or occlusion changed: {geometry}")
        original_lights = []
        for row in group:
            with Image.open(root / row["rgb"]) as im:
                archived = np.array(im.convert("RGB"))
            original_lights.append(archived)
            for setting, params in SETTINGS.items():
                rgb = shade(mesh, camera, hit, row["material_seed"], row["light"], **params)
                if setting == "original":
                    if not np.array_equal(rgb, archived):
                        raise ValueError(f"Original RGB replay differs: {row['sample']}")
                else:
                    allowed = hit.geometry_id < 0 if "background_gain" in params else mask
                    check_intervention(archived, rgb, allowed)
                image, batch, _, _ = prepare_sample(Image.fromarray(rgb), mask, row, device)
                for run, model in models.items():
                    metrics = measure(model, image, batch)
                    if setting == "original":
                        baseline = previous[run, row["sample"]]
                        if metrics["predicted"] != baseline["predicted"] or metrics["dice"] != baseline["dice"]:
                            raise ValueError(f"Baseline prediction changed: {row['sample']} / {run}")
                    results.append({k: row[k] for k in ("sample", "subject", "organ", "view", "occluded",
                                                        "geometry", "light")} |
                                   {"run": run, "target": row["label"], "setting": setting, **metrics})
        check_intervention(*original_lights, mask)
    scores = compare(results)
    write_csv(out / "predictions.csv", results)
    table = [{"run": run, "setting": key, **{k: v for k, v in values["liver"].items() if not isinstance(v, dict)},
              **{k: values[k] for k in ("non_liver_n", "false_liver_before", "false_liver_after")}}
             for run, comparisons in scores.items() for key, values in comparisons.items()]
    write_csv(out / "paired.csv", table)
    plot_subjects(scores, out / "liver_probability.png")
    write_json(out / "summary.json", {"conditions": scores, "original_frames_verified": sum(actual.values()),
               "unique_appearances": sum(actual.values()) * len(SETTINGS), "model_predictions": len(results)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "rendered")
    parser.add_argument("--reference", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.parent / "liver_appearance_seed311")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists. Choose a new --out for a rerun.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / "diagnostic"
        staged.mkdir()
        diagnose(args.root, args.reference, staged)
        staged.rename(args.out)
    print(args.out / "paired.csv")
