"""Inference only: compare frozen DSAD checkpoints on fixed simulated validation RGB."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from perception.amos_assets import ROOT
from perception.camera import PinholeCamera
from perception.demo_projection import make_occluder
from perception.dsad_data import LABELS, expand_roi, prepare_roi, target_bbox
from perception.projection import map_mask_to_mesh
from perception.render_organ_rgb import load_mesh, shade
from perception.raycast import render_scene
from perception.mock import adjacency_from_faces
from haptic.contracts import SurfaceMesh
from perception.train_vision import write_json
from perception.vision_data import normalize_image
from perception.vision_metrics import VisionMetrics
from perception.vision_models import build_model

BASE = Path("results/perception_vision/full_seed0_20261120")
JOINT = ("segformer_b0_joint_seed0", "mobilenetv4_unet_joint_seed0")
CONTROLS = ("resnet18_classification_seed0", "segformer_b0_classification_seed0",
            "mobilenetv4_unet_classification_seed0")
OUT = Path("results/perception_sim_amos/seed311")


def checkpoint(directory, device):
    summary = json.loads((directory / "summary.json").read_text())
    kind = summary["run_kind"]
    if not summary["eligible_for_comparison"] or kind not in ("training", "domain_adaptation"):
        raise ValueError(f"Expected a completed vision training run: {directory}")
    path = directory / "best.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if (cfg["smoke"] or cfg["image_size"] != 512 or cfg["model"] != summary["model"]
            or list(LABELS) != state["model_metadata"]["labels"]
            or state["model_metadata"]["task"] != summary["task"]):
        raise ValueError(f"Incompatible checkpoint: {path}")
    if kind == "training" and state["epoch"] != summary["best_epoch"]:
        raise ValueError(f"DSAD checkpoint epoch differs: {path}")
    if kind == "domain_adaptation" and (state.get("run_kind") != kind or state.get("steps", 0) <= 0
            or state["steps"] != summary["optimizer_steps"]):
        raise ValueError(f"Adaptation checkpoint step differs: {path}")
    model = build_model(cfg["model"], task=summary["task"], pretrained=False,
                        mask_class_residual=cfg.get("mask_class_residual", False))
    model.load_state_dict(state["model_state"], strict=True)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if kind == "domain_adaptation" and digest != summary["checkpoint_sha256"]:
        raise ValueError(f"Adaptation checkpoint hash differs: {path}")
    return model.eval().to(device), summary, digest


def sample(root, row, device):
    with Image.open(root / row["rgb"]) as image, Image.open(root / row["mask"]) as annotation:
        return prepare_sample(image.convert("RGB"), np.asarray(annotation) != 0, row, device)


def prepare_sample(image, mask, row, device):
    box = expand_roi(target_bbox(mask), *image.size, margin=0.25)
    canvas, truth, transform = prepare_roi(image, mask, box, 512)
    raw = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255
    image = normalize_image(raw).unsqueeze(0).to(device)
    valid = transform.apply_nearest(np.ones_like(mask))
    batch = {"label": torch.tensor([LABELS.index(row["label"])], device=device),
             "surgery_id": [row["subject"]], "mask": torch.from_numpy(truth)[None, None].to(device),
             "valid_pixels": torch.from_numpy(valid)[None, None].to(device)}
    return image, batch, mask, transform


def check_geometry(mesh, camera, geometry, mask):
    """Check saved hits independently against the original indexed triangle plane and extent."""
    if not np.array_equal(geometry["geometry_id"] == 0, mask):
        raise ValueError("Exported mask and visible geometry differ")
    y, x = np.where(mask)
    take = np.linspace(0, len(y)-1, min(256, len(y)), dtype=int)
    y, x = y[take], x[take]
    z = geometry["depth_m"][y, x]
    ids = geometry["face_id"][y, x]
    if np.any(ids < 0) or np.any(ids >= len(mesh.faces)):
        raise ValueError("Missing original mesh face")
    points = camera.ray_directions(np.column_stack([x, y])) * z[:, None]
    triangles = camera.to_camera(mesh.vertices)[mesh.faces[ids]]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    error = np.abs(np.einsum("ij,ij->i", points-a, normals))
    outside = np.zeros(len(points), bool)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end-start
        signed = np.einsum("ij,ij->i", np.cross(edge, points-start), normals)
        outside |= signed < -1e-6*np.linalg.norm(edge, axis=1)
    if not np.isfinite(error).all() or error.max() > 1e-6 or outside.any():
        raise ValueError("Depth does not back-project to its indexed triangle")
    return float(error.max())


def save_region(path, mesh, region, transform, **extra):
    # Keep the geometry and indices required by explore.regions.load_contact_region.
    np.savez_compressed(path, mesh_id=mesh.mesh_id, vertices=mesh.vertices, faces=mesh.faces,
                        normals=mesh.normals, vertex_id=np.arange(mesh.n_vertices),
                        allowed_vertices=region.allowed_vertices, vertex_ids=region.vertex_ids,
                        visible_ids=np.flatnonzero(region.visible), roi_xyxy=transform.crop_xyxy,
                        resized_shape=transform.resized_shape, padding=transform.padding, **extra)


def project_pilot(root, out, row, name, probability, mask, transform):
    mesh = load_mesh(root / row["mesh"])
    with np.load(root / row["geometry"]) as geo:
        camera = PinholeCamera(mask.shape[1], mask.shape[0], geo["K"], geo["T_cw"])
        error = check_geometry(mesh, camera, geo, mask)
    occluders = (make_occluder(camera),) if row["occluded"] else ()
    region = map_mask_to_mesh(mesh, camera, probability, transform=transform, occluders=occluders)
    left, top, _, _ = transform.padding
    h, w = transform.resized_shape
    x0, y0, x1, y1 = transform.crop_xyxy
    inside = probability[top:top+h, left:left+w]
    restored = Image.fromarray((inside >= .5).astype(np.uint8)*255).resize((x1-x0, y1-y0), Image.Resampling.NEAREST)
    source_mask = Image.new("L", (mask.shape[1], mask.shape[0]))
    source_mask.paste(restored, (x0, y0))
    prefix = out / "pilot" / f"{row['sample']}_{name}"
    source_mask.save(prefix.with_suffix(".png"))
    save_region(prefix.with_suffix(".npz"), mesh, region, transform)
    return {"sample": row["sample"], "model": name, "mesh": mesh.mesh_id,
            "vertices": mesh.n_vertices, "visible_vertices": int(region.visible.sum()),
            "selected_vertices": len(region.vertex_ids), "max_sampled_plane_error_m": error}


def project_saved_dome(path, out, model, name, device):
    """Project a learned mask onto the exact vertices in the existing geometry demo archive."""
    with np.load(path) as src:
        def surface(key, vertices, faces, normals):
            return SurfaceMesh(key, vertices, faces, normals, adjacency_from_faces(faces, len(vertices)))
        mesh = surface(str(src["mesh_id"]), src["vertices"], src["faces"], src["normals"])
        reference = src["source_mask"]
        camera = PinholeCamera(reference.shape[1], reference.shape[0], src["K"], src["T_cw"])
        plate = surface("plate", src["occluder_vertices"], src["occluder_faces"],
                        np.tile(-camera.T_cw[2, :3], (len(src["occluder_vertices"]), 1)))
        hits = render_scene([mesh, plate], camera)
        if (not np.array_equal(hits.geometry_id == 0, reference)
                or not np.allclose(hits.depth_m, src["rendered_depth_m"], rtol=0, atol=1e-9)):
            raise ValueError("Saved dome visibility differs from the rendered surface")
        rgb = Image.fromarray(shade(mesh, camera, hits, 311, "front"))
        canvas, _, transform = prepare_roi(rgb, reference, expand_roi(target_bbox(reference), *rgb.size), 512)
        tensor = torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1).float()/255
        mask = model(normalize_image(tensor)[None].to(device))["mask_logits"].sigmoid()[0, 0].cpu().numpy()
        region = map_mask_to_mesh(mesh, camera, mask, transform=transform, occluders=(plate,))
        if not np.array_equal(src["vertex_id"], np.arange(mesh.n_vertices)):
            raise ValueError("Unexpected original vertex indexing")
    rgb.save(out / "dome_rgb.png")
    save_region(out / f"dome_{name}.npz", mesh, region, transform, roi_probability=mask)
    return {"mesh": mesh.mesh_id, "vertices": mesh.n_vertices, "visible": int(region.visible.sum()),
            "selected": len(region.vertex_ids), "model": name}


def plot_pilot(root, out, rows, joint_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = [r for r in rows if r["split"] == "development" and r["light"] == "front"
              and ((r["view"] == 0 and not r["occluded"]) or (r["view"] == 1 and r["occluded"]))]
    columns = 2 + 2 * len(joint_names)
    fig = plt.figure(figsize=(3.2*columns, 6.3), layout="constrained")
    for i, row in enumerate(chosen):
        def axes(col, **kwargs):
            return fig.add_subplot(len(chosen), columns, i*columns+col+1, **kwargs)
        def show(col, path, title):
            ax = axes(col)
            with Image.open(path) as im:
                ax.imshow(np.asarray(im), cmap="gray", vmin=0, vmax=255)
            ax.set(title=title, xlabel="u [px]", ylabel="v [px]")
            ax.tick_params(labelsize=7)
        show(0, root / row["rgb"], f"RGB | view {row['view']} | " + ("occluded" if row["occluded"] else "clear"))
        show(1, root / row["mask"], "Visible liver | reference")
        mesh = load_mesh(root / row["mesh"])
        points = mesh.vertices * 1000
        for j, name in enumerate(joint_names):
            prefix = out / "pilot" / f"{row['sample']}_{name}"
            display = {"segformer_b0": "SegFormer-B0", "mobilenetv4_unet": "MobileNetV4 + U-Net",
                       "deeplabv3_resnet50": "DeepLabv3"}.get(name, name)
            show(2+2*j, prefix.with_suffix(".png"), display + " | mask")
            with np.load(prefix.with_suffix(".npz")) as region:
                ids = region["vertex_ids"]
            ax = axes(3+2*j, projection="3d")
            ax.scatter(*points.T, color="#777777", s=1, alpha=.14)
            ax.scatter(*points[ids].T, color="#007e74", s=4)
            ax.set(xlabel="x [mm]", ylabel="y [mm]", zlabel="z [mm]",
                   title=f"Selected surface | {len(ids)} vertices")
            ax.view_init(elev=25, azim=65 if row["view"] == 0 else 117)
            ax.tick_params(labelsize=7, pad=0)
            ax.set_box_aspect(np.ptp(points, axis=0), zoom=.75)
    fig.savefig(out / "liver_projection.png", dpi=135)
    plt.close(fig)


@torch.inference_mode()
def evaluate(root, out, runs, dome_fixture=None):
    root, out = Path(root), Path(out)
    (out / "pilot").mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = manifest["rows"]
    splits = manifest["source"]["splits"]
    ids = [s for group in splits.values() for s in group]
    if len(ids) != len(set(ids)) or len(rows) != len({r["sample"] for r in rows}):
        raise ValueError("Duplicate subject or frame")
    for row in rows:
        if row["split"] not in ("development", "validation") or row["subject"] not in splits[row["split"]]:
            raise ValueError("Unexpected subject/split")
    if {r["label"] for r in rows if r["split"] == "validation"} != set(LABELS):
        raise ValueError("Generated validation must cover all four labels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    scores, audit, pilot, predictions, joint_names, dome = [], {}, [], [], [], []
    for directory in runs:
        model, summary, digest = checkpoint(Path(directory), device)
        name, task = summary["model"], summary["task"]
        run_id = Path(directory).name
        if run_id in audit or (task == "joint" and name in joint_names):
            raise ValueError("Supply one selected run per model/task")
        if task == "joint":
            joint_names.append(name)
            if dome_fixture:
                dome.append(project_saved_dome(dome_fixture, out, model, name, device))
        groups = defaultdict(VisionMetrics)
        for row in rows:
            if row["split"] == "development" and task != "joint":
                continue
            image, batch, mask, transform = sample(root, row, device)
            result = model(image)
            if any(not torch.isfinite(t).all() for t in result.values() if t is not None):
                raise ValueError(f"Nonfinite prediction: {run_id}/{row['sample']}")
            if row["split"] == "development":
                probability = result["mask_logits"].sigmoid()[0, 0].cpu().numpy()
                pilot.append(project_pilot(root, out, row, name, probability, mask, transform))
                continue
            logits = result["class_logits"]
            keys = ["all", *(f"{k}={row[k]}" for k in ("view", "light", "occluded", "subject"))]
            for key in keys:
                groups[key].update(result, batch, {})
            pred = {"sample": row["sample"], "run": run_id, "target": row["label"],
                    "predicted": LABELS[logits.argmax(1).item()]}
            if task == "joint":
                _, _, pred["dice"], pred["iou"] = groups["all"].segmentation[-1]
            predictions.append(pred)
        reports = {key: group.compute() for key, group in groups.items()}
        audit[run_id] = {"checkpoint": str(Path(directory) / "best.pt"), "sha256": digest,
                         "epoch": summary["best_epoch"], "validation": reports}
        if summary["run_kind"] == "domain_adaptation":
            audit[run_id].update(training_kind="domain_adaptation", adaptation_steps=summary["optimizer_steps"],
                                 dsad_source_sha256=summary["source_sha256"])
        sim, real = reports["all"], summary["best_validation"]
        scores.append(dict(model=name, task=task, epoch=summary["best_epoch"],
                           real_macro_f1=real["macro_f1"], sim_macro_f1=sim["macro_f1"],
                           real_dice=real.get("dice_macro_class"), sim_dice=sim.get("dice_macro_class"),
                           sim_iou=sim.get("iou_macro_class"), sim_samples=sim["samples"]))
        print(scores[-1], flush=True)
    if joint_names:
        plot_pilot(root, out, rows, joint_names)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    write_json(out / "predictions.json", predictions)
    write_json(out / "summary.json", {"seed": manifest["seed"], "splits": splits,
               "roi_gt_assisted": True, "input_px": 512, "mask_threshold": 0.5,
               "optimizer_steps": 0, "test_accessed": False, "device": str(device),
               "other_structures": ["stomach"], "source_licence": manifest["source_licence"],
               "source_doi": manifest["source"]["source_doi"],
               "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
               "comparison": scores, "runs": audit, "pilot": pilot, "legacy_dome": dome})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "rendered")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--runs", type=Path, nargs="+", default=[BASE / r for r in JOINT+CONTROLS])
    parser.add_argument("--dome-fixture", type=Path, help="Existing perception.demo_projection projection.npz")
    args = parser.parse_args()
    evaluate(args.root, args.out, args.runs, args.dome_fixture)
