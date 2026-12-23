"""Add the other three registered AMOS organs only to visible backdrop pixels."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from perception.camera import PinholeCamera
from perception.diagnose_liver_rgb import measure, write_csv
from perception.diagnose_tissue_context import ORGANS, summarize, valid_area
from perception.dsad_data import LABELS, expand_roi, prepare_roi, target_bbox
from perception.evaluate_organ_rgb import BASE, JOINT, OUT, ROOT, checkpoint
from perception.raycast import RaycastResult, render_scene
from perception.render_organ_rgb import load_mesh, shade
from perception.train_vision import write_json
from perception.vision_cache import sha256
from perception.vision_data import normalize_image


def centre(path):
    with np.load(path) as asset:
        return asset["centre_ras_m"]


@torch.inference_mode()
def run(root, reference, out):
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text())
    archive = json.loads((reference / "summary.json").read_text())
    if sha256(manifest) != archive["manifest_sha256"]:
        raise ValueError("Different validation manifest")
    prev = {(r["run"], r["sample"]): r for r in json.loads((reference / "predictions.json").read_text())}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    models, hashes = {}, {}
    for name in JOINT:
        models[name], _, hashes[name] = checkpoint(BASE / name, device)
        if hashes[name] != archive["runs"][name]["sha256"]:
            raise ValueError("Different checkpoint")
    groups = defaultdict(list)
    for r in data["rows"]:
        if r["split"] == "validation":
            if r["subject"] not in data["source"]["splits"]["validation"]:
                raise ValueError("Wrong validation subject")
            groups[r["subject"], r["organ"], r["view"]].append(r)
    results, coverage = [], []
    for (subject, organ, view), group in groups.items():
        first = group[0]
        origin = centre(root / first["mesh"])
        others = []
        for other in ORGANS:
            if other != organ:
                path = root / "meshes" / f"{subject}_{other}.npz"
                mesh = load_mesh(path)
                others.append(replace(mesh, vertices=mesh.vertices + (centre(path)-origin)))
        with np.load(root / first["geometry"]) as geom:
            h, w = geom["depth_m"].shape
            camera = PinholeCamera(w, h, geom["K"], geom["T_cw"])
        hit = render_scene(others, camera)
        layers = {}
        for r in group:
            light = r["light"]
            if light not in layers:
                layer = np.zeros((h,w,3), dtype=np.uint8)
                for i, mesh in enumerate(others):
                    selected = hit.geometry_id == i
                    if selected.any():
                        ray = RaycastResult(hit.depth_m, np.where(selected, 0, -1), hit.face_id)
                        layer[selected] = shade(mesh, camera, ray, r["material_seed"], light)[selected]
                layers[light] = layer
            with np.load(root / r["geometry"]) as g:
                if not np.array_equal(camera.T_cw, g["T_cw"]) or not np.array_equal(camera.K, g["K"]):
                    raise ValueError("Camera changed within pose")
                mask = g["geometry_id"] == 0
                inserted = (g["geometry_id"] < 0) & (hit.geometry_id >= 0)
                would_occlude = float(np.mean(hit.depth_m[mask] < g["depth_m"][mask]))
            with Image.open(root / r["rgb"]) as im:
                src = np.array(im.convert("RGB"))
            box = expand_roi(target_bbox(mask), w, h)
            base, fg, transform = prepare_roi(Image.fromarray(src), mask, box, 512)
            src[inserted] = layers[light][inserted]
            candidate, _, _ = prepare_roi(Image.fromarray(src), mask, box, 512)
            inside = transform.apply_nearest(inserted).astype(bool)
            changed = np.array(base)
            changed[inside] = np.asarray(candidate)[inside]
            valid = valid_area(transform.padding)
            if (inside & (fg | ~valid)).any():
                raise ValueError("Neighbor modified target or padding")
            coverage.append({"sample": r["sample"], "organ": organ, "subject": subject,
                             "neighbor_roi_fraction": float(inside.sum()/valid.sum()),
                             "natural_target_occlusion_fraction": would_occlude})
            meta = {k: r[k] for k in ("sample", "subject", "organ", "view", "occluded")}
            batch = {"label": torch.tensor([LABELS.index(r["label"])], device=device), "surgery_id": [subject],
                     "mask": torch.from_numpy(fg)[None, None].to(device), "valid_pixels": torch.from_numpy(valid)[None, None].to(device)}
            for setting, array in (("original", np.array(base)), ("neighbor_meshes", changed)):
                image = normalize_image(torch.from_numpy(array).permute(2, 0, 1).float()/255)[None].to(device)
                for name, model in models.items():
                    pred = measure(model, image, batch)
                    if setting == "original":
                        old = prev[name, r["sample"]]
                        if old["predicted"] != pred["predicted"] or old["dice"] != pred["dice"]:
                            raise ValueError("Original prediction differs")
                    results.append({**meta, "domain": "sim", "run": name, "setting": setting,
                                    "target": r["label"], "donor": "", **pred})
    reports, table = summarize(results)
    write_csv(out / "coverage.csv", coverage)
    write_csv(out / "predictions.csv", results)
    write_csv(out / "paired.csv", table)
    write_json(out / "summary.json", {"conditions": reports, "predictions": len(results)})
    write_json(out / "config.json", {"seed": data["seed"], "source_manifest_sha256": sha256(manifest),
               "checkpoints": hashes, "device": str(device), "organs": ORGANS,
               "geometry": "original RAS centre offsets; modify only previous backdrop at fixed ROI",
               "roi_gt_assisted": True, "optimizer_steps": 0, "test_accessed": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "rendered")
    parser.add_argument("--reference", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.parent / "mesh_context_seed311")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new --out to preserve the previous run")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "diagnostic"
        stage.mkdir()
        run(args.root, args.reference, stage)
        stage.rename(args.out)
    print(args.out / "paired.csv")
