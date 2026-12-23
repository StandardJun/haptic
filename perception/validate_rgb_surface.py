"""Replay the frozen RGB detector on canonical AMOS validation and export original mesh IDs."""

import argparse
from ast import literal_eval
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import torch

from mapping.spectral import cotan_laplacian
from perception.camera import MaskTransform, PinholeCamera
from perception.demo_projection import make_occluder
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS, target_bbox
from perception.evaluate_organ_detector import box_iou, native_dice
from perception.evaluate_organ_rgb import check_geometry, save_region
from perception.organ_detector import FullFrameOrgans, MAX_BOXES, SCORE_THRESHOLD
from perception.projection import mesh_visibility
from perception.render_organ_rgb import load_mesh
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.vision_cache import sha256


BENCH = Path("results/perception_detection/dense_seed311")
LOCK = BENCH / "final_comparison/frozen.json"
ROOT = Path("data/sim_amos/rendered")
OUT = Path("results/perception_surface_validation/segformer_seed311")


def frozen_validation():
    lock = json.loads(LOCK.read_text())
    model = lock["candidates"][lock["selected"]]
    archive = BENCH / lock["selected"] / "combined/validation"
    protocol = json.loads((archive / "config.json").read_text())
    if (protocol["test_accessed"] or lock["test_used_for_selection"]
            or sha256(LOCK.with_name("validation.csv")) != lock["validation_sha256"]
            or model["sha256"] != protocol["detector_sha256"]
            or protocol["segmenter_sha256"] != lock["fixed_segmenter_sha256"]
            or lock["max_candidates"] != MAX_BOXES or lock["score_threshold"] != SCORE_THRESHOLD
            or lock["box_iou"] != protocol["match_iou"] or model["fused"] != protocol["combine_class_evidence"]):
        raise ValueError("Frozen selection and archived validation protocol disagree")
    return lock, model, archive, protocol


def region_metrics(predicted, truth, mass):
    both = predicted & truth
    union = predicted | truth
    return {
        "gt_vertices": int(truth.sum()), "auto_vertices": int(predicted.sum()),
        "intersection_vertices": int(both.sum()), "outside_gt_vertices": int((predicted & ~truth).sum()),
        "precision": float(both.sum() / predicted.sum()) if predicted.any() else None,
        "coverage": float(both.sum() / truth.sum()) if truth.any() else None,
        "area_iou": float(mass[both].sum() / mass[union].sum()) if union.any() else None,
    }


def project(out, grouping="union", contact_inset_px=0):
    if contact_inset_px not in (0, 1):
        raise ValueError("This validation compares 0 and 1 native pixel of contact inset")
    if (grouping != "union" or contact_inset_px) and out.resolve() == OUT.resolve():
        raise ValueError("Use a separate output directory for experimental grouping or contact inset")
    lock, selected, archive, protocol = frozen_validation()
    manifest = ROOT / "manifest.json"
    if sha256(manifest) != protocol["sim_manifests_sha256"][ROOT.name] or sha256(selected["detector"]) != selected["sha256"]:
        raise ValueError("Changed render manifest or detector")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    model = FullFrameOrgans(selected["detector"], lock["fixed_segmenter"], device,
                           combine_class_evidence=selected["fused"], grouping=grouping)
    if model.segmenter_sha != lock["fixed_segmenter_sha256"]:
        raise ValueError("Fixed mask checkpoint mismatch")
    rows = [r for r in json.loads(manifest.read_text())["rows"] if r["split"] == "validation"]
    reference = {r["sample"]: r for r in read_csv(archive / "paired.csv") if r["panel"] == "sim"}
    if len(rows) != len(reference) or {r["sample"] for r in rows} != set(reference):
        raise ValueError("Canonical validation rows differ")
    for folder in ("regions", "masks"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    write_json(out / "projection_config.json", {
        "device": device, "render_seed": json.loads(manifest.read_text())["seed"], "manifest": str(manifest),
        "manifest_sha256": sha256(manifest), "frozen_sha256": sha256(LOCK), "detector": selected,
        "segmenter_sha256": model.segmenter_sha, "labels": list(LABELS), "archive_sha256": sha256(archive / "paired.csv"),
        "split": "validation", "grouping": grouping, "contact_inset_px": contact_inset_px,
        "test_accessed": False, "mask_sampling": "nearest native pixel",
        "visibility_tolerance_m": 1e-6, "area_weight": "one third of each adjacent triangle's area",
    })
    frames, meshes, geometries = [], {}, {}
    for row in rows:
        name = row["sample"]
        with Image.open(ROOT / row["rgb"]) as image:
            predictions = model.predict(image)
            native_shape = (image.height, image.width)
        top = predictions[0] if predictions else None
        mask = top["mask"] if top else np.zeros(native_shape, bool)
        label = top["label"] if top else "missing"
        probabilities = top["probabilities"] if top else [1 / len(LABELS)] * len(LABELS)
        with Image.open(ROOT / row["mask"]) as image:
            truth = np.asarray(image.convert("L")) > 0
        dice = native_dice(mask, truth)
        ref = reference[name]
        overlap = box_iou(top["box"], target_bbox(truth)) if top else 0.
        if grouping == "union" and (label != ref["auto_label"] or (tuple(top["box"]) if top else None) != literal_eval(ref["auto_box"] or "None")
                or abs(dice - float(ref["auto_dice"])) > 1e-6):
            raise ValueError(f"Native prediction differs from the frozen validation result for {name}")
        if row["mesh"] not in meshes:
            mesh = load_mesh(ROOT / row["mesh"])
            meshes[row["mesh"]] = mesh, cotan_laplacian(mesh)[1]
        mesh, mass = meshes[row["mesh"]]
        transform = MaskTransform(native_shape)
        if row["geometry"] not in geometries:
            with np.load(ROOT / row["geometry"]) as geo:
                ids = geo["geometry_id"]
                camera = PinholeCamera(native_shape[1], native_shape[0], geo["K"], geo["T_cw"])
                error = check_geometry(mesh, camera, geo, truth)
            surfaces = (make_occluder(camera),) if row["occluded"] else ()
            hits = mesh_visibility(mesh, camera, occluders=surfaces)
            oracle = hits.project_mask(truth)
            gt_path = Path("regions") / (Path(row["geometry"]).stem + "_gt.npz")
            save_region(out / gt_path, mesh, oracle, transform)
            geometries[row["geometry"]] = hits, oracle, gt_path, ids, error
        hits, oracle, gt_path, ids, error = geometries[row["geometry"]]
        if not np.array_equal(ids == 0, truth):
            raise ValueError(f"Target mask differs across lights at {name}")
        contact_mask = binary_erosion(mask, structure=np.ones((3, 3), bool)) if contact_inset_px else mask
        auto = hits.project_mask(contact_mask)
        auto_path = Path("regions") / (name + "_auto.npz")
        save_region(out / auto_path, mesh, auto, transform)
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / "masks" / (name + ".png"))
        frames.append({
            **{k: row[k] for k in ("sample", "subject", "organ", "label", "mesh", "view", "occluded", "light")},
            "predicted_label": label, "located": overlap >= lock["box_iou"], "box_iou": overlap,
            "native_dice": dice, "candidates": len(predictions), "visible_vertices": int(hits.visible.sum()),
            "predicted_pixels": int(mask.sum()), "background_fp_pixels": int((mask & (ids < 0)).sum()),
            "occluder_fp_pixels": int((mask & (ids > 0)).sum()), "max_plane_error_m": error,
            "gt_region": gt_path.as_posix(), "auto_region": auto_path.as_posix(),
            **dict(zip(("p_" + organ for organ in LABELS), probabilities, strict=True)),
            **region_metrics(auto.allowed_vertices, oracle.allowed_vertices, mass),
        })
        if len(frames) % 8 == 0:
            print(f"Projected {len(frames)}/{len(rows)} frames", flush=True)
    write_csv(out / "surfaces.csv", frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--grouping", choices=("union", "split", "hybrid"), default="union")
    parser.add_argument("--contact-inset-px", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    project(args.out, args.grouping, args.contact_inset_px)
