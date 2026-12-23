"""Re-estimate camera depth from joint RGB patch costs on the frozen FEM fixtures."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import yaml

from perception.camera import PinholeCamera
from perception.compare_fem_reconstruction import (
    B_REF, MAX_SHIFT_M, OUTPUT, STEREO_BASELINE_M, TAPER_PX, apply_optical_offsets,
    fit_visible_surface, save_inputs, write_json,
)
from perception.projection import mesh_visibility
from perception.raycast import render_scene
from perception.render_organ_rgb import load_mesh
from perception.study_multiview_fem import AMPS_MM, SCENES, compare, shape_metrics, write_rows
from perception.study_reconstruction_contact import run_worker
from perception.surface_recon import reconstruct_surface_from_depth


BASE = OUTPUT.parent / "multiview_agreement"
DESTINATION = OUTPUT.parent / "joint_depth"
OFFSETS_MM = tuple(np.linspace(-5., 5., 21))
PATCH_SIZE = 9
MIN_COST_MARGIN = .005
MIN_CORRELATION = .35
PATCH_METHODS = ("rgb_joint", "rgb_joint_smooth")
VERTEX_METHODS = ("rgb_joint_vertex", "rgb_joint_vertex_smooth")
METHODS = (*PATCH_METHODS, *VERTEX_METHODS)
COMPARATORS = ("prior", "rgb_single", "rgb_single_smooth", "rgb_agree_2mm", "depth_agree_2mm")
NEIGHBOR_PX = 2
MIN_SAMPLES = 3
MAX_NEIGHBOR_MAD_M = .001
MAX_PRIOR_DEPTH_DELTA_M = .003


def box(array):
    return cv2.boxFilter(array, ddepth=-1, ksize=(PATCH_SIZE, PATCH_SIZE),
                         normalize=False, borderType=cv2.BORDER_CONSTANT)


def patch_cost(reference, source, valid):
    """Zero-mean normalized cross-correlation on shared foreground samples."""
    n = box(valid.astype(np.float32))
    divisor = np.maximum(n, 1)
    x = np.where(valid, reference, 0)
    y = np.where(valid, source, 0)
    sx, sy = box(x), box(y)
    variance_x = box(x * x) - sx * sx / divisor
    variance_y = box(y * y) - sy * sy / divisor
    covariance = box(x * y) - sx * sy / divisor
    min_var = (2 / 255)**2 * n
    use = ((n >= .75 * PATCH_SIZE**2) & (variance_x > min_var) & (variance_y > min_var))
    denom = np.sqrt(np.maximum(variance_x * variance_y, 1e-12))
    correlation = np.clip(covariance / denom, -1, 1)
    return np.where(use, 1 - correlation, np.inf)


def sweep(reference, camera, prior_depth, foreground, sources):
    """Evaluate original stereo and joint costs for the same optical-depth candidates."""
    y, x = np.indices(reference.shape)
    rays = camera.ray_directions(np.column_stack((x.ravel(), y.ravel())))
    rays = (rays @ camera.T_cw[:3, :3]).reshape(*reference.shape, 3)
    projection = [(rays @ view.T_cw[:3, :3].T @ view.K.T,
                   view.to_camera(camera.centre_world[None])[0] @ view.K.T, image, mask)
                  for view, image, mask in sources]
    eligible = foreground & np.isfinite(prior_depth) & (prior_depth > 0)
    safe_prior = np.where(eligible, prior_depth, 1.)
    joint, stereo = [], []
    for offset_mm in OFFSETS_MM:
        depth = safe_prior + offset_mm / 1000
        costs = []
        for ray, origin, image, mask in projection:
            projected = ray * depth[..., None] + origin
            z = np.maximum(projected[..., 2], 1e-8)
            u = (projected[..., 0] / z).astype(np.float32)
            v = (projected[..., 1] / z).astype(np.float32)
            warped = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            src_valid = cv2.remap(mask.astype(np.uint8), u, v, cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT).astype(bool)
            valid = eligible & src_valid & (projected[..., 2] > 0)
            cost = patch_cost(reference, warped, valid)
            costs.append(np.where(valid, cost, np.inf))
        stereo.append(costs[0])
        # Every depth must use the same views. A hypothesis cannot win by
        # projecting out of the frame and thereby discarding a difficult view.
        joint.append(np.mean(costs, axis=0))
    return np.stack(stereo), np.stack(joint), eligible


def estimate(cost, prior_depth, eligible):
    offsets = np.asarray(OFFSETS_MM)
    winner = np.argmin(cost, axis=0)
    at = lambda index: np.take_along_axis(cost, index[None], axis=0)[0]
    best = at(winner)
    separated = np.abs(offsets[:, None, None] - offsets[winner]) >= 1.
    second = np.min(np.where(separated, cost, np.inf), axis=0)
    margin = np.zeros_like(best)
    np.subtract(second, best, out=margin, where=np.isfinite(second) & np.isfinite(best))
    valid = (eligible & (winner > 0) & (winner < len(offsets) - 1)
             & (best <= 1 - MIN_CORRELATION) & (margin >= MIN_COST_MARGIN))
    selected = offsets[winner].copy()
    if valid.any():
        left, right = at(np.maximum(winner - 1, 0)), at(np.minimum(winner + 1, len(offsets) - 1))
        refine = valid & np.isfinite(left) & np.isfinite(right)
        curvature = left[refine] + right[refine] - 2 * best[refine]
        fraction = .5 * (left[refine] - right[refine]) / np.maximum(curvature, 1e-8)
        selected[refine] += (offsets[1] - offsets[0]) * np.clip(fraction, -.5, .5)
    depth = np.full_like(prior_depth, np.inf)
    depth[valid] = prior_depth[valid] + selected[valid] / 1000
    return depth, valid, best, margin


def read_view(scene, index):
    path = scene / f"view_{index}"
    with Image.open(path / "left_rgb.png") as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    with np.load(path / "depth.npz", allow_pickle=False) as calibration:
        camera = PinholeCamera(gray.shape[1], gray.shape[0], calibration["K"], calibration["T_cw"])
        mask = calibration["foreground"]
    return camera, gray, mask


def match_vertex_offsets(mesh, camera, visible, foreground, depth, prior, valid, floor, support_axis):
    """Read locally consistent photometric depth offsets without triangulating confidence holes."""
    uv, vertex_depth = camera.project(mesh.vertices)
    candidates = np.flatnonzero(visible & (mesh.vertices[:, support_axis] > floor + MAX_SHIFT_M))
    ids, displacement, counts = [], [], []
    radius = NEIGHBOR_PX
    for vertex in candidates:
        u, v = uv[vertex]
        x0, y0 = max(0, int(np.ceil(u - radius))), max(0, int(np.ceil(v - radius)))
        x1, y1 = min(camera.width, int(np.floor(u + radius)) + 1), min(camera.height, int(np.floor(v + radius)) + 1)
        area = np.s_[y0:y1, x0:x1]
        y, x = np.ogrid[y0:y1, x0:x1]
        observed = valid[area] & ((x - u)**2 + (y - v)**2 <= radius**2)
        observed &= np.abs(prior[area] - vertex_depth[vertex]) <= MAX_PRIOR_DEPTH_DELTA_M
        if observed.sum() < MIN_SAMPLES:
            continue
        offsets = depth[area][observed] - prior[area][observed]
        center = np.median(offsets)
        if np.median(np.abs(offsets - center)) <= MAX_NEIGHBOR_MAD_M:
            ids.append(vertex)
            displacement.append(center)
            counts.append(len(offsets))
    ids = np.array(ids, dtype=int)
    px = np.rint(uv[ids]).astype(int)
    distance = distance_transform_edt(foreground)
    weights = np.clip((distance[px[:, 1], px[:, 0]] - 1) / TAPER_PX, 0., 1.)
    return ids, np.asarray(displacement), weights, np.asarray(counts)


def prepare(scene, out, sites, config, vertices_only):
    out.mkdir(parents=True, exist_ok=True)
    mesh = load_mesh(scene / "prior/mesh.npz")
    camera, left, foreground = read_view(scene, 0)
    right_pose = camera.T_cw.copy()
    right_pose[0, 3] -= STEREO_BASELINE_M
    with Image.open(scene / "view_0/right_rgb.png") as image:
        right = np.asarray(image.convert("L"), dtype=np.float32) / 255
    # The previous RGB baseline consumed an unmasked right image as well.
    sources = [(replace(camera, T_cw=right_pose), right, np.ones(right.shape, bool)),
               read_view(scene, 1), read_view(scene, 2)]
    if vertices_only:
        with np.load(out / "rgb_joint_depth.npz", allow_pickle=False) as saved:
            prior_depth = saved["prior_depth_m"]
            estimates = {"rgb_joint": tuple(saved[f] for f in ("depth_m", "valid", "best_cost", "margin"))}
        eligible = np.isfinite(prior_depth) & foreground
    else:
        prior_depth = render_scene((mesh,), camera).depth_m
        stereo_cost, cost, eligible = sweep(left, camera, prior_depth, foreground, sources)
        # Truth is read only after producing and storing the RGB estimates.
        estimates = {"rgb_sweep_stereo": estimate(stereo_cost, prior_depth, eligible),
                     "rgb_joint": estimate(cost, prior_depth, eligible)}
        for name, (depth, valid, best, margin) in estimates.items():
            np.savez_compressed(out / f"{name}_depth.npz", depth_m=depth, valid=valid, best_cost=best,
                                margin=margin, prior_depth_m=prior_depth)
    truth = load_mesh(scene / "truth/mesh.npz")
    with np.load(scene / "reprojection.npz", allow_pickle=False) as oracle:
        footprint, direction = oracle["footprint"], oracle["direction"]
    with np.load(scene / "view_0/depth.npz", allow_pickle=False) as calibration:
        exact_depth = calibration["exact_depth_m"]
    axis = config["fem"]["support_axis"]
    coords = mesh.vertices[:, axis]
    floor = coords.min() + config["fem"]["support_fraction"] * np.ptp(coords)
    visible = mesh_visibility(mesh, camera).visible
    fixed = np.zeros(mesh.n_vertices, dtype=bool)
    fixed[list(sites)] = True
    geometry_path = out / "geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))["geometry"] if vertices_only else {}
    jobs = []
    names = VERTEX_METHODS if vertices_only else ("rgb_sweep_stereo", *METHODS)
    for name in names:
        depth, valid, best, margin = estimates["rgb_sweep_stereo" if name == "rgb_sweep_stereo" else "rgb_joint"]
        counts = {}
        smooth = 2 if name.endswith("_smooth") else 0
        if name in VERTEX_METHODS:
            ids, shifts, weights, support = match_vertex_offsets(mesh, camera, visible, foreground, depth,
                                                               prior_depth, valid, floor, axis)
            fitted, observed, counts = apply_optical_offsets(mesh, camera, ids, shifts, weights, name,
                                                            smooth_iterations=smooth)
            counts["local_matches"] = len(ids)
            np.savez_compressed(out / f"{name}_matches.npz", vertex_id=ids, optical_shift_m=shifts,
                                mask_weights=weights, matched_pixels=support)
        else:
            try:
                patch = reconstruct_surface_from_depth(depth, camera, valid_mask=valid)
            except ValueError as exc:
                fitted = replace(mesh, mesh_id=name)
                observed = np.zeros(mesh.n_vertices, bool)
                counts["reconstruction_failure"] = str(exc)
            else:
                fitted, observed, counts = fit_visible_surface(mesh, patch, camera, valid, visible, floor, axis, name,
                                                               smooth_iterations=smooth)
        if not np.any(observed):
            counts.setdefault("reconstruction_failure", "No reference vertex supported by the reconstructed patch")
        overlap = valid & np.isfinite(exact_depth)
        optical_error = (depth[overlap] - exact_depth[overlap]) * 1000
        geometry[name] = {**counts, **shape_metrics(mesh, fitted, truth, footprint, direction, sites[0], observed),
                          "accepted_pixels": int(valid.sum()),
                          "depth_rmse_mm": float(np.sqrt(np.mean(optical_error**2))) if optical_error.size else None,
                          "median_cost_margin": float(np.median(margin[valid])) if valid.any() else None,
                          "median_patch_correlation": float(np.median(1 - best[valid])) if valid.any() else None}
        folder = out / name
        folder.mkdir(exist_ok=True)
        save_inputs(folder, fitted, fixed)
        np.savez_compressed(folder / "surface_support.npz", observed=observed, fitted_vertices_m=fitted.vertices)
        if name not in METHODS:
            continue
        coord = fitted.vertices[:, axis]
        fraction = (floor - coord.min()) / np.ptp(coord)
        for vertex in sites:
            case = f"{name}_{vertex}"
            settings = {**config, "vertex_id": vertex, "mesh_path": str(folder / "mesh.npz"),
                        "region_path": str(folder / "region.npz"),
                        "fem": {**config["fem"], "support_fraction": float(fraction)}}
            settings_file = folder / f"vertex_{vertex}.yaml"
            settings_file.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
            jobs.append({"case": case, "config": str(settings_file), "method": name,
                         "observed_here": bool(observed[vertex])})
    write_json(geometry_path, {"reference_depth_pixels": int(eligible.sum()), "geometry": geometry})
    return jobs


def report(base, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (base / "comparisons.csv").open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["method"] in COMPARATORS]
    for subject in SCENES:
        with (out / subject / "comparisons.csv").open(encoding="utf-8", newline="") as file:
            rows.extend(csv.DictReader(file))
    write_rows(out / "comparisons.csv", rows)
    aggregates, pairs, shape_rows = [], [], []
    for amplitude in AMPS_MM:
        trials = [r for r in rows if int(r["deformation_mm"]) == amplitude and r["truth_status"] == "ok"]
        for name in (*COMPARATORS, *METHODS):
            eligible = [r for r in trials if r["method"] == name]
            success = [r for r in eligible if r["status"] == "ok"]
            supported = [r for r in success if r["observed"] == "True"]
            overlaps = [r for r in eligible if "intersects the undeformed surface" in r["failure"]]
            aggregates.append({
                "deformation_mm": amplitude, "method": name, "valid_truth_sites": len(eligible),
                "initial_overlap": len(overlaps),
                "supported_overlap": sum(r["observed"] == "True" for r in overlaps),
                "other_fem_failures": len(eligible) - len(success) - len(overlaps),
                "success_with_support": len(supported), "success_at_prior_position": len(success) - len(supported)})
        for old in ("rgb_single", "rgb_agree_2mm"):
            lookup = {(r["subject"], r["vertex"]): r for r in trials if r["method"] == old}
            for r in (r for r in trials if r["method"] in METHODS):
                baseline = lookup[r["subject"], r["vertex"]]
                if r["force_error_pct"] and baseline["force_error_pct"]:
                    pairs.append({"deformation_mm": amplitude, "subject": r["subject"], "vertex": r["vertex"],
                                  "method": r["method"], "baseline": old,
                                  "both_supported": r["observed"] == baseline["observed"] == "True",
                                  "baseline_absolute_error_pct": abs(float(baseline["force_error_pct"])),
                                  "method_absolute_error_pct": abs(float(r["force_error_pct"]))})
    write_rows(out / "contact_summary.csv", aggregates)
    if pairs:
        write_rows(out / "force_pairs.csv", pairs)
    for subject, sites in SCENES.items():
        src, local = base / subject, out / subject
        with np.load(src / "deformation_2mm/reprojection.npz", allow_pickle=False) as target:
            footprint, direction, delta = target["footprint"], target["direction"], target["target_displacement_m"]
        for name in (*COMPARATORS, "rgb_sweep_stereo", *METHODS):
            parent = src if name in COMPARATORS else local
            with np.load(parent / "deformation_0mm" / name / "surface_support.npz") as a, np.load(
                    parent / "deformation_2mm" / name / "surface_support.npz") as b:
                change = b["fitted_vertices_m"] - a["fitted_vertices_m"]
                both = a["observed"] & b["observed"]
            g = json.loads((parent / "deformation_2mm/geometry.json").read_text(encoding="utf-8"))["geometry"][name]
            shape_rows.append({
                "subject": subject, "method": name, **{k: g[k] for k in
                 ("center_estimate_mm", "center_observed", "footprint_rmse_mm", "off_footprint_rmse_mm",
                  "observed_footprint_vertices", "footprint_vertices", "deformation_recovery_fraction")},
                "center_change_mm": float(1000 * change[sites[0]] @ direction),
                "center_observed_at_both": bool(both[sites[0]]),
                "footprint_observed_at_both": int((footprint & both).sum()),
                "change_rmse_mm": float(1000 * np.sqrt(np.mean(np.sum((change[footprint] - delta[footprint])**2, axis=1))))})
    write_rows(out / "deformation.csv", shape_rows)
    diagnostics = []
    for subject, sites in SCENES.items():
        scene = base / subject / "deformation_2mm"
        camera, _, mask = read_view(scene, 0)
        mesh = load_mesh(scene / "prior/mesh.npz")
        uv, _ = camera.project(mesh.vertices[[sites[0]]])
        x, y = np.rint(uv[0]).astype(int)
        with np.load(out / subject / "deformation_2mm/rgb_joint_depth.npz") as rgb:
            score, margin = float(rgb["best_cost"][y, x]), float(rgb["margin"][y, x])
            eligible = bool(mask[y, x] and np.isfinite(rgb["prior_depth_m"][y, x]))
            valid = rgb["valid"]
            accepted = bool(valid[y, x])
            region = valid[max(0, y-NEIGHBOR_PX):y+NEIGHBOR_PX+1, max(0, x-NEIGHBOR_PX):x+NEIGHBOR_PX+1]
            cause = ("retained" if accepted else "outside prior or foreground" if not eligible else
                     "patch correlation" if score > 1 - MIN_CORRELATION else
                     "score margin" if margin < MIN_COST_MARGIN else "search endpoint")
            diagnostics.append({"subject": subject, "vertex": sites[0], "x": x, "y": y,
                                "best_correlation": 1 - score, "margin": margin,
                                "center_pixel_accepted": accepted, "accepted_in_5x5_window": int(region.sum()),
                                "reason": cause})
    write_rows(out / "center_diagnostics.csv", diagnostics)

    selections = ("rgb_single", "rgb_agree_2mm", "rgb_joint", *VERTEX_METHODS)
    labels = ("Single RGB", "Depth agreement", "Joint patch", "Joint vertices", "Joint vertices + smooth")
    x = np.arange(len(selections))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    for k, subject in enumerate(SCENES):
        data = {r["method"]: r for r in shape_rows if r["subject"] == subject}
        for ax, key in ((axes[0], "center_estimate_mm"), (axes[1], "footprint_rmse_mm")):
            ax.bar(x + (k - .5) * .36, [data[m][key] for m in selections], width=.36, label=subject)
    axes[0].axhline(2, color="black", linestyle=":", label="2 mm truth")
    axes[0].set(title="Center displacement", ylabel="Signed displacement (mm)")
    axes[1].set(title="Error across deformed region", ylabel="RMSE (mm)")
    contacts = {r["method"]: r for r in aggregates if r["deformation_mm"] == 2}
    physical = [m for m in selections if m in contacts]
    xx = np.array([selections.index(m) for m in physical])
    with_depth = [contacts[m]["success_with_support"] for m in physical]
    fallback = [contacts[m]["success_at_prior_position"] for m in physical]
    axes[2].bar(xx, with_depth, width=.54, label="Depth supported")
    axes[2].bar(xx, fallback, bottom=with_depth, width=.54, fill=False, edgecolor="#d86e20", label="Prior position")
    axes[2].set(title="B succeeds at deformed sites", ylabel="Sites of five with valid truth", ylim=(0, 5.5))
    for ax in axes:
        ax.set_xticks(x, labels, rotation=28, ha="right")
        ax.legend(fontsize=7)
    fig.savefig(out / "joint_depth_summary.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    parser.add_argument("--fem-dependencies", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--vertices-only", action="store_true",
                        help="Use saved joint depth to test vertex updates, preserving the patch runs.")
    args = parser.parse_args()
    base, out = args.baseline.resolve(), args.out.resolve()
    if args.report_only:
        report(base, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    b_ref = subprocess.check_output(["git", "rev-parse", B_REF], text=True).strip()
    historical_protocol = json.loads((base / "protocol.json").read_text(encoding="utf-8"))
    if historical_protocol["b_commit"] != b_ref:
        raise ValueError("Previous and current FEM must use the same B commit")
    plan = {
        "baseline_comparisons_sha256": hashlib.sha256((base / "comparisons.csv").read_bytes()).hexdigest(),
        "subjects": SCENES, "deformation_amplitudes_mm": AMPS_MM, "b_commit": b_ref,
        "hypothesis": "A depth chosen from joint RGB patch scores preserves a known deformation better than vetoing a single estimate.",
        "camera_inputs": ["reference left", "reference right", "left at -12 degrees", "left at +12 degrees"],
        "depth_offsets_mm": OFFSETS_MM, "window_pixels": PATCH_SIZE, "min_score_margin": MIN_COST_MARGIN,
        "min_correlation": MIN_CORRELATION, "margin_comparison_distance_mm": 1,
        "controls": "Same depth search using only reference stereo; primary joint; joint with 2 existing smoothing passes.",
        "test": "Same known geometry, masks, floor, material and fixed sites as the prior experiment; report unsupported success separately.",
    }
    if not args.vertices_only:
        write_json(out / "protocol.json", plan)
    write_json(out / "vertex_protocol.json", {
        "hypothesis": "Sparse valid RGB depths may be lost by open-patch triangulation and taper around confidence holes.",
        "change": "Estimate each reference vertex's optical shift from the median in its projected neighborhood.",
        "pixel_radius": NEIGHBOR_PX, "min_samples": MIN_SAMPLES, "max_offset_mad_m": MAX_NEIGHBOR_MAD_M,
        "max_parent_depth_difference_m": MAX_PRIOR_DEPTH_DELTA_M,
        "boundary_taper": "Use the shared organ silhouette, not internal confidence holes.",
        "conditions": VERTEX_METHODS, "b_commit": b_ref,
    })
    config = yaml.safe_load(subprocess.check_output(["git", "show", f"{b_ref}:configs/contact_organ.yaml"]))
    config.update(prior_path=None, background_E_Pa=5720., inclusion=None)
    cv2.setNumThreads(1)
    for subject, sites in SCENES.items():
        rows = []
        csv_path = out / subject / "comparisons.csv"
        if args.vertices_only:
            with csv_path.open(encoding="utf-8", newline="") as existing:
                rows = [row for row in csv.DictReader(existing) if row["method"] not in VERTEX_METHODS]
        for amplitude in AMPS_MM:
            name = f"deformation_{amplitude}mm"
            scene, dest = base / subject / name, out / subject / name
            jobs = prepare(scene, dest, sites, config, args.vertices_only)
            old_results = json.loads((scene / "fem/results.json").read_text(encoding="utf-8"))
            # compare() uses only the same completed truth cases for this scene.
            truth = [row for row in old_results if row["case"].startswith("truth_")]
            folder = "fem_vertices" if args.vertices_only else "fem"
            results = run_worker(dest / folder, jobs, b_ref, args.fem_dependencies)
            rows.extend(compare([*results, *truth], jobs + [
                {"case": row["case"], "method": "truth"} for row in truth], subject, amplitude))
            print(f"{subject} {amplitude} mm: RGB and B comparisons completed", flush=True)
        write_rows(csv_path, rows)
    report(base, out)


if __name__ == "__main__":
    main()
