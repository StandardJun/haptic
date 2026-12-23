"""Compare AMOS reference and camera-derived front surfaces in the team's organ FEM."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import yaml

from perception.camera import PinholeCamera
from perception.projection import mesh_visibility
from perception.raycast import cast_pixels, render_scene
from perception.render_organ_rgb import load_mesh, shade
from perception.surface_recon import _compute_vertex_normals, evaluate_reconstruction, reconstruct_surface_from_depth


RENDER = Path("data/sim_amos/rendered")
VALIDATION = Path("results/perception_surface_validation/segformer_seed311")
SAMPLE = "amos_0016_liver_v0_clear_front"
STEM = "amos_0016_liver_v0_clear"
OUTPUT = Path("results/perception_fem_integration/amos_0016")
B_REF = "73f24f5"
MAX_SHIFT_M = 0.005
TAPER_PX = 4
STEREO_BASELINE_M = 0.024


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_inputs(out, mesh, allowed):
    arrays = dict(mesh_id=np.array(mesh.mesh_id), vertices=mesh.vertices,
                  faces=mesh.faces, normals=mesh.normals)
    np.savez_compressed(out / "mesh.npz", **arrays)
    np.savez_compressed(out / "region.npz", **arrays, vertex_id=np.arange(mesh.n_vertices),
                        allowed_vertices=allowed)


def region(path, mesh):
    with np.load(path, allow_pickle=False) as record:
        if (record["mesh_id"].item() != mesh.mesh_id
                or not np.array_equal(record["vertex_id"], np.arange(mesh.n_vertices))
                or any(not np.array_equal(record[key], getattr(mesh, key))
                       for key in ("vertices", "faces", "normals"))):
            raise ValueError(f"Original mesh mismatch in {path}")
        return record["allowed_vertices"].copy()


def stereo_depth(out, left_rgb, camera, mesh, seed):
    import cv2

    # Translate along camera X without rotating. The scanlines remain rectified.
    transform = camera.T_cw.copy()
    transform[0, 3] -= STEREO_BASELINE_M
    right_camera = replace(camera, T_cw=transform)
    right_rgb = shade(mesh, right_camera, render_scene((mesh,), right_camera), seed, "front")
    Image.fromarray(left_rgb).save(out / "left_rgb.png")
    Image.fromarray(right_rgb).save(out / "right_rgb.png")
    left, right = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (left_rgb, right_rgb))
    span = 64
    matcher = dict(numDisparities=span, blockSize=5, P1=200, P2=800,
                   uniquenessRatio=10, speckleWindowSize=50, speckleRange=2,
                   mode=cv2.STEREO_SGBM_MODE_SGBM)
    disparity = cv2.StereoSGBM_create(minDisparity=0, **matcher).compute(left, right) / 16.0
    reverse = cv2.StereoSGBM_create(minDisparity=-span, **matcher).compute(right, left) / 16.0
    y, x = np.indices(disparity.shape)
    match_x = np.rint(x - disparity).astype(int)
    back = reverse[y, np.clip(match_x, 0, camera.width - 1)]
    valid = ((disparity > 0) & (match_x >= 0) & (match_x < camera.width)
             & (back < 0) & (back >= -span) & (np.abs(disparity + back) <= 1))
    return np.divide(camera.K[0, 0] * STEREO_BASELINE_M, disparity,
                     out=np.full(disparity.shape, np.inf), where=valid)


def fit_visible_surface(reference, patch, camera, valid_depth, visible, support_cutoff, axis, mesh_id,
                        *, smooth_iterations=0):
    """Move original vertex IDs along first-camera rays, tapering at open boundaries."""
    uv, ref_depth = camera.project(reference.vertices)
    away_from_support = reference.vertices[:, axis] > support_cutoff + MAX_SHIFT_M
    candidates = np.flatnonzero(visible & away_from_support)
    depth = cast_pixels((patch,), camera, uv[candidates]).depth_m
    shifts = depth - ref_depth[candidates]
    use = np.isfinite(shifts) & (np.abs(shifts) <= MAX_SHIFT_M)
    ids = candidates[use]
    distance = distance_transform_edt(valid_depth)
    px = np.rint(uv[ids]).astype(int)
    weights = np.clip((distance[px[:, 1], px[:, 0]] - 1) / TAPER_PX, 0.0, 1.0)
    fitted, observed, stats = apply_optical_offsets(
        reference, camera, ids, shifts[use], weights, mesh_id, smooth_iterations=smooth_iterations)
    return fitted, observed, {
        "candidate_vertices": len(candidates), "matches_within_limit": len(ids),
        "patch_misses": int((~np.isfinite(depth)).sum()),
        "above_depth_shift_limit": int((np.isfinite(depth) & ~use).sum()), **stats}


def apply_optical_offsets(reference, camera, ids, shifts, weights, mesh_id, *, smooth_iterations=0):
    """Close an updated front on the unchanged reference topology and reject folded faces."""
    uv, _ = camera.project(reference.vertices[ids])
    camera_rays = camera.ray_directions(uv)
    world_rays = camera_rays @ camera.T_cw[:3, :3]
    fitted_ids = np.zeros(reference.n_vertices, dtype=bool)
    fitted_ids[ids[weights > 0]] = True
    depth_shift = np.zeros(reference.n_vertices)
    depth_shift[ids] = shifts * weights
    if smooth_iterations:
        # Regularize only camera-ray shifts. Unobserved vertices stay anchored.
        degree = np.asarray(reference.adjacency.sum(axis=1)).ravel()
        for _ in range(smooth_iterations):
            mean = (reference.adjacency @ depth_shift)[ids] / np.maximum(degree[ids], 1)
            depth_shift[ids] = .5 * (depth_shift[ids] + mean) * (weights > 0)
    displacement = np.zeros_like(reference.vertices)
    displacement[ids] = world_rays * depth_shift[ids, None]
    old = reference.vertices[reference.faces]
    old_cross = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    rejected = 0
    initial_fold_faces = None
    while True:
        vertices = reference.vertices + displacement
        new = vertices[reference.faces]
        new_cross = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
        unsafe = np.einsum("ij,ij->i", old_cross, new_cross) <= 0
        if initial_fold_faces is None:
            initial_fold_faces = int(unsafe.sum())
        if not unsafe.any():
            break
        reset = np.unique(reference.faces[unsafe])
        reset = reset[fitted_ids[reset]]
        if not reset.size:
            raise ValueError(f"{mesh_id}: baseline has a triangle with undefined orientation")
        fitted_ids[reset] = False
        displacement[reset] = 0.0
        rejected += len(reset)
    normal = _compute_vertex_normals(vertices, reference.faces)
    unchanged = np.all(displacement[reference.faces] == 0, axis=(1, 2))
    # Preserve imported normals on vertices that do not touch a displaced face.
    changed_vertices = np.unique(reference.faces[~unchanged])
    keep_normal = np.ones(reference.n_vertices, dtype=bool)
    keep_normal[changed_vertices] = False
    normal[keep_normal] = reference.normals[keep_normal]
    fitted = replace(reference, mesh_id=mesh_id, vertices=vertices, normals=normal)
    fitted.validate()
    stats = {"fitted_vertices": int(fitted_ids.sum()), "unsafe_faces_before_rejection": initial_fold_faces,
             "rejected_for_face_rotation": rejected}
    return fitted, fitted_ids, stats


def pick_contacts(mesh, eligible, camera, pixel_mask, radius, first):
    uv, _ = camera.project(mesh.vertices)
    clearance = distance_transform_edt(pixel_mask)
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return []
    px = np.rint(uv[ids]).astype(int)
    depth = clearance[px[:, 1], px[:, 0]]
    most_interior = ids[np.lexsort((ids, -depth))]
    nearest_boundary = ids[np.lexsort((ids, depth))]
    sites = [int(first)] if eligible[first] else []
    orders = (most_interior, nearest_boundary, most_interior)
    for order in orders:
        if len(sites) == 3:
            break
        for point in order:
            if not sites or np.min(np.linalg.norm(mesh.vertices[sites] - mesh.vertices[point], axis=1)) >= 2 * radius:
                sites.append(int(point))
                break
    return sites


def prepare(out, config, b_sha, stereo):
    record = next(row for row in json.loads((RENDER / "manifest.json").read_text())["rows"]
                  if row["sample"] == SAMPLE and row["split"] == "validation")
    mesh_path = RENDER / record["mesh"]
    mesh = load_mesh(mesh_path)
    auto_path = VALIDATION / "regions" / f"{SAMPLE}_auto.npz"
    auto = region(auto_path, mesh)
    oracle = region(VALIDATION / "regions" / f"{STEM}_gt.npz", mesh)
    with Image.open(VALIDATION / "masks" / f"{SAMPLE}.png") as im:
        mask = np.asarray(im.convert("L")) > 0
    with np.load(RENDER / record["geometry"], allow_pickle=False) as record_geo:
        truth = record_geo["depth_m"]
        camera = PinholeCamera(mask.shape[1], mask.shape[0], record_geo["K"], record_geo["T_cw"])
    axis = config["fem"]["support_axis"]
    radius = config["fem"]["probe_radius_m"]
    fraction = config["fem"]["support_fraction"]
    cut = mesh.vertices[:, axis].min() + fraction * np.ptp(mesh.vertices[:, axis])
    auto_id, oracle_id = (int(ids[np.argmax(mesh.vertices[ids, axis])])
                          for ids in map(np.flatnonzero, (auto, oracle)))
    visible = mesh_visibility(mesh, camera).visible
    depths = {"rendered_depth": truth}
    if stereo:
        with Image.open(RENDER / record["rgb"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        depths["stereo_rgb"] = stereo_depth(out, rgb, camera, mesh, record["material_seed"])
    meshes = {"original": (mesh, auto)}
    metrics = {}
    for name, depth in depths.items():
        valid = mask & np.isfinite(depth) & (depth > 0)
        patch = reconstruct_surface_from_depth(depth, camera, valid_mask=valid, mesh_id=name)
        fitted, ids, stats = fit_visible_surface(mesh, patch, camera, valid, visible, cut, axis, name)
        valid_truth = valid & np.isfinite(truth)
        error_mm = (depth[valid_truth] - truth[valid_truth]) * 1000
        np.savez_compressed(out / f"{name}_patch.npz", vertices=patch.vertices, faces=patch.faces,
                            normals=patch.normals, depth_m=depth, valid_mask=valid, fitted_vertices=ids)
        meshes[name] = fitted, auto & ids
        metrics[name] = {**stats, "patch_vertices": patch.n_vertices, "valid_depth_pixels": int(valid.sum()),
                         "depth_pixels_in_reference_foreground": int(valid_truth.sum()),
                         "depth_rmse_mm": float(np.sqrt(np.mean(error_mm**2))) if error_mm.size else None,
                         "paired_candidate_vertices": int((auto & ids).sum()),
                         "visible_patch_error": evaluate_reconstruction(patch, mesh)}

    common = np.logical_and.reduce([allowed for _, allowed in meshes.values()])
    sites = pick_contacts(mesh, common, camera, mask, radius, auto_id)
    for name, (candidate, allowed) in meshes.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        save_inputs(folder, candidate, allowed)
    plan = {"sample": SAMPLE, "b_commit": b_sha, "background_E_Pa": config["background_E_Pa"],
            "source_mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
            "seed": config["seed"], "support_axis": axis, "support_cutoff_m": float(cut),
            "max_fit_optical_depth_shift_m": MAX_SHIFT_M, "mask_boundary_taper_pixels": TAPER_PX,
            "stereo_baseline_m": STEREO_BASELINE_M if stereo else None,
            "auto_candidates": int(auto.sum()), "oracle_candidates": int(oracle.sum()),
            "auto_outside_oracle": int((auto & ~oracle).sum()),
            "auto_missed_oracle": int((oracle & ~auto).sum()),
            "auto_first_vertex": auto_id, "oracle_first_vertex": oracle_id,
            "paired_vertices": sites, "common_supported_candidates": int(common.sum()),
            "geometry": metrics}
    write_json(out / "protocol.json", plan)
    return plan, meshes


def run_fem(out, config, plan, meshes, dependencies):
    # Run B's pinned source in isolation. No branch switch and no A/B code merge.
    source_paths = ("contact", "haptic", "perception/__init__.py", "perception/mock.py")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if dependencies is not None:
        env["PYTHONPATH"] = str(dependencies.resolve())
    worker = ("from pathlib import Path; import sys, yaml; from contact.run_organ import run; "
              "run(yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf8')), Path(sys.argv[2]))")
    cases = {name: plan["paired_vertices"] for name in meshes}
    cases["original"] = list(dict.fromkeys([
        plan["auto_first_vertex"], plan["oracle_first_vertex"], *plan["paired_vertices"]]))
    failures = {}
    with TemporaryDirectory(prefix="haptic-b-organ-") as src:
        archive = subprocess.check_output(["git", "archive", "--format=zip", plan["b_commit"], *source_paths])
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            z.extractall(src)
        for name, vertices in cases.items():
            mesh, _ = meshes[name]
            axis = plan["support_axis"]
            fraction = (plan["support_cutoff_m"] - mesh.vertices[:, axis].min()) / np.ptp(mesh.vertices[:, axis])
            for vertex in vertices:
                case = out / name / f"vertex_{vertex}"
                case.mkdir(exist_ok=True)
                settings = {**config, "vertex_id": vertex, "mesh_path": str(case.parent / "mesh.npz"),
                            "region_path": str(case.parent / "region.npz"),
                            "fem": {**config["fem"], "support_fraction": float(fraction)}}
                if name == "original" and vertex == plan["oracle_first_vertex"] and vertex != plan["auto_first_vertex"]:
                    oracle = region(VALIDATION / "regions" / f"{STEM}_gt.npz", mesh)
                    save_inputs(case, mesh, oracle)
                    settings["region_path"] = str(case / "region.npz")
                inputs = case / "input.yaml"
                inputs.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
                with (case / "solve.log").open("w", encoding="utf-8") as log:
                    run = subprocess.run([sys.executable, "-c", worker, str(inputs), str(case)],
                                         cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT)
                print(f"{name} vertex {vertex}: {'OK' if not run.returncode else 'FAILED'}", flush=True)
                if run.returncode:
                    failures[f"{name}/{vertex}"] = str(case / "solve.log")
    return failures


def compare(out, plan, meshes, failures):
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read_case(kind, vertex):
        folder = out / kind / f"vertex_{vertex}"
        signature = f"{kind}/{vertex}"
        if signature in failures or not (folder / "states.npz").exists():
            return None
        with np.load(folder / "states.npz", allow_pickle=False) as f:
            return f["depth_m"], f["force_N"], f["fixed_points_m"], json.loads(f["metadata"].item())

    baseline = read_case("original", plan["auto_first_vertex"])
    rows = []
    samples = list(dict.fromkeys([plan["auto_first_vertex"], *plan["paired_vertices"]]))
    fig, axes = plt.subplots(1, len(samples), figsize=(4.2 * len(samples), 3.6), squeeze=False)
    for vertex, ax in zip(samples, axes[0], strict=True):
        original = read_case("original", vertex)
        ax.set(title=f"Vertex {vertex}", xlabel="Indentation (mm)", ylabel="Force (mN)")
        if original is None:
            continue
        a_depth, a_force, a_support, a_info = original
        ax.plot(a_depth * 1000, a_force * 1000, marker="o", label="original")
        missing = []
        for kind, (mesh, _) in meshes.items():
            if kind == "original" or vertex not in plan["paired_vertices"]:
                continue
            other = read_case(kind, vertex)
            if other is None:
                missing.append(kind)
                continue
            depth, force, support, info = other
            ax.plot(depth * 1000, force * 1000, marker=".", label=kind)
            shared = min(a_depth[-1], depth[-1])
            samples_m = np.linspace(0, shared, 9)
            delta = np.interp(samples_m, depth, force) - np.interp(samples_m, a_depth, a_force)
            position = mesh.vertices[vertex] - meshes["original"][0].vertices[vertex]
            dot = np.dot(mesh.normals[vertex], meshes["original"][0].normals[vertex])
            rows.append({"condition": kind, "vertex": vertex, "common_depth_mm": shared * 1000,
                         "reference_force_mN": np.interp(shared, a_depth, a_force) * 1000,
                         "fitted_force_mN": np.interp(shared, depth, force) * 1000,
                         "force_difference_mN": delta[-1] * 1000,
                         "curve_rmse_mN": np.sqrt(np.mean(delta**2)) * 1000,
                         "reference_apparent_E_kPa": 10**a_info["observation"]["logE_hat"] / 1000,
                         "fitted_apparent_E_kPa": 10**info["observation"]["logE_hat"] / 1000,
                         "position_difference_mm": np.linalg.norm(position) * 1000,
                         "normal_difference_deg": np.degrees(np.arccos(np.clip(dot, -1, 1))),
                         "same_fixed_points": {tuple(p) for p in a_support} == {tuple(p) for p in support},
                         "reference_volume_m3": a_info["diagnostics"]["volume_m3"],
                         "fitted_volume_m3": info["diagnostics"]["volume_m3"]})
        ax.legend()
        if missing:
            ax.text(.02, .96, f"FEM rejected: {', '.join(missing)}", transform=ax.transAxes,
                    ha="left", va="top", color="firebrick", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "force_curves.png", dpi=160)
    plt.close(fig)
    if rows:
        with (out / "paired.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(out / "result.json", {
        "baseline_completed": baseline is not None,
        "baseline_final_depth_mm": float(baseline[0][-1] * 1000) if baseline else None,
        "baseline_final_force_mN": float(baseline[1][-1] * 1000) if baseline else None,
        "baseline_apparent_E_kPa": float(10**baseline[3]["observation"]["logE_hat"] / 1000) if baseline else None,
        "paired_comparisons": rows, "failed_solves": failures})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--b-ref", default=B_REF)
    parser.add_argument("--fem-dependencies", type=Path)
    parser.add_argument("--generated-depth-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    b_sha = subprocess.check_output(["git", "rev-parse", args.b_ref], text=True).strip()
    config = yaml.safe_load(subprocess.check_output(["git", "show", f"{b_sha}:configs/contact_organ.yaml"]))
    # Homogeneous material from the B example, with the inclusion disabled.
    config.update(prior_path=None, background_E_Pa=5720.0, inclusion=None)
    plan, meshes = prepare(out, config, b_sha, stereo=not args.generated_depth_only)
    if args.prepare_only:
        return
    failures = run_fem(out, config, plan, meshes, args.fem_dependencies)
    compare(out, plan, meshes, failures)
    if failures or not plan["paired_vertices"]:
        raise SystemExit("Incomplete FEM comparison. See result.json and per-site solve logs.")


if __name__ == "__main__":
    main()
