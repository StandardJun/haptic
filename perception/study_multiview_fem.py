"""Compare a fixed multi-view depth agreement rule with single-view RGB in organ FEM."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import yaml

from perception.camera import PinholeCamera
from perception.compare_fem_reconstruction import (
    B_REF, OUTPUT, RENDER, STEREO_BASELINE_M, fit_visible_surface, save_inputs, stereo_depth, write_json,
)
from perception.projection import mesh_visibility
from perception.raycast import cast_pixels, render_scene
from perception.render_organ_rgb import load_mesh, shade
from perception.study_reconstruction_contact import run_worker
from perception.surface_recon import _compute_vertex_normals, reconstruct_surface_from_depth


SCENES = {"amos_0016": (940, 69, 859), "amos_0127": (738, 1011, 178)}
AMPS_MM = (0, 2)
RADIUS_M = .018
VIEW_DEGREES = (0, -12, 12)
TOLERANCES_MM = (1, 2, 4)
METHODS = ("prior", "truth", "rgb_single", "rgb_single_smooth", "rgb_agree_2mm", "depth_agree_2mm")


def protocol(ref):
    return {
        "b_commit": ref, "subjects_and_fixed_sites": SCENES, "deformation_center": "first site of each subject",
        "amplitudes_mm": AMPS_MM, "deformation_profile": "raised cosine in Euclidean radius, toward primary camera",
        "deformation_radius_m": RADIUS_M, "view_degrees": VIEW_DEGREES,
        "stereo_baseline_m": STEREO_BASELINE_M, "foreground_masks": "equal renderer silhouette control",
        "methods": METHODS, "geometry_only_sensitivity_mm": [1, 4],
        "agreement": ("Reproject the first view's unblended candidate into views ±12 degrees. "
                      "At least one other depth must exist and every finite auxiliary comparison must be within "
                      "2 mm. Keep the unchanged prior where support is missing; log this separately."),
        "physical_comparison": ("Force all predeclared sites as diagnostics using the unchanged B contact guard. "
                                "Without RGB support, mark the estimate as a fallback and exclude that site "
                                "from the count of RGB-supported successful contacts."),
        "force_reference": "FEM on the true rendered shell, with identical material, fixed floor and depth.",
        "gate": ("Compare supported completion, overlap and force error on shared valid sites; assess recovery "
                 "of the known displacement using all deformation vertices, including unobserved ones."),
    }


def make_truth(mesh, sites, primary, amplitude_mm):
    direction = -primary.T_cw[2, :3]
    distance = np.linalg.norm(mesh.vertices - mesh.vertices[sites[0]], axis=1)
    weights = .5 * (1 + np.cos(np.pi * np.minimum(distance / RADIUS_M, 1)))
    move = weights[:, None] * (amplitude_mm / 1000) * direction
    moved = weights > 0 if amplitude_mm else np.zeros(len(weights), dtype=bool)
    vertices = mesh.vertices + move
    normals = mesh.normals.copy()
    adjacent = np.unique(mesh.faces[moved[mesh.faces].any(axis=1)])
    normals[adjacent] = _compute_vertex_normals(vertices, mesh.faces)[adjacent]
    truth = replace(mesh, mesh_id=f"{mesh.mesh_id}_truth{amplitude_mm}", vertices=vertices, normals=normals)
    truth.validate()
    return truth, weights > 0, direction


def rotated_view(primary, degrees):
    angle = np.deg2rad(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    return PinholeCamera.look_at(rotation @ primary.centre_world, np.zeros(3), width=primary.width,
                                 height=primary.height, focal_px=primary.K[0, 0])


def view_surfaces(out, cameras, truth, seed):
    rgb_patches, exact_patches, masks = [], [], []
    for index, camera in enumerate(cameras):
        dest = out / f"view_{index}"
        dest.mkdir(exist_ok=True)
        rendered = render_scene((truth,), camera)
        mask = rendered.geometry_id == 0
        left = shade(truth, camera, rendered, seed, "front")
        depth = stereo_depth(dest, left, camera, truth, seed)
        rgb_valid = mask & np.isfinite(depth) & (depth > 0)
        for patches, pixels, valid in ((rgb_patches, depth, rgb_valid),
                                        (exact_patches, rendered.depth_m, mask)):
            patches.append(reconstruct_surface_from_depth(pixels, camera, valid_mask=valid))
        masks.append((rgb_valid, mask))
        Image.fromarray(mask.astype(np.uint8) * 255).save(dest / "foreground.png")
        np.savez_compressed(dest / "depth.npz", stereo_depth_m=depth, exact_depth_m=rendered.depth_m,
                            rgb_valid=rgb_valid, foreground=mask, K=camera.K, T_cw=camera.T_cw)
    return rgb_patches, exact_patches, masks


def residuals(mesh, cameras, patches, visible):
    """Compare the same proposed world point with measured optical depth in other views."""
    camera = cameras[0]
    ids = np.flatnonzero(visible)
    uv, _ = camera.project(mesh.vertices[ids])
    depth = cast_pixels((patches[0],), camera, uv).depth_m
    keep = np.isfinite(depth)
    ids, uv, depth = ids[keep], uv[keep], depth[keep]
    points_camera = camera.ray_directions(uv) * depth[:, None]
    world = (points_camera - camera.T_cw[:3, 3]) @ camera.T_cw[:3, :3]
    errors = np.full((mesh.n_vertices, len(cameras) - 1), np.nan)
    for column, (view, patch) in enumerate(zip(cameras[1:], patches[1:], strict=True)):
        coords, predicted = view.project(world)
        inside = view.in_frame(coords) & (predicted > 0)
        observed = cast_pixels((patch,), view, coords[inside]).depth_m
        error = np.where(np.isfinite(observed), observed - predicted[inside], np.nan)
        errors[ids[inside], column] = error
    return errors


def agreement_mask(errors, tolerance_mm):
    observed = np.isfinite(errors)
    inconsistent = observed & (np.abs(errors) > tolerance_mm / 1000)
    return observed.any(axis=1) & ~inconsistent.any(axis=1)


def shape_metrics(mesh, surface, truth, footprint, direction, center, observed):
    wanted = truth.vertices - mesh.vertices
    predicted = surface.vertices - mesh.vertices
    error = np.linalg.norm(predicted - wanted, axis=1) * 1000
    norm = np.sum(wanted[footprint] ** 2)
    return {
        "force_candidates_with_observation": int(observed.sum()),
        "footprint_vertices": int(footprint.sum()),
        "observed_footprint_vertices": int((footprint & observed).sum()),
        "footprint_rmse_mm": float(np.sqrt(np.mean(error[footprint] ** 2))),
        "off_footprint_rmse_mm": float(np.sqrt(np.mean(error[~footprint] ** 2))),
        "center_estimate_mm": float(predicted[center] @ direction * 1000),
        "center_observed": bool(observed[center]),
        "deformation_recovery_fraction": (float(np.sum(predicted[footprint] * wanted[footprint]) / norm)
                                          if norm else None),
    }


def prepare(out, subject, amplitude, config):
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((RENDER / "manifest.json").read_text(encoding="utf-8"))["rows"]
    record = next(r for r in records if r["sample"] == f"{subject}_liver_v0_clear_front")
    mesh_path = RENDER / record["mesh"]
    mesh = load_mesh(mesh_path)
    sites = SCENES[subject]
    with np.load(RENDER / record["geometry"], allow_pickle=False) as geo:
        height, width = geo["depth_m"].shape
        primary = PinholeCamera(width, height, geo["K"], geo["T_cw"])
    cameras = [primary, *(rotated_view(primary, angle) for angle in VIEW_DEGREES[1:])]
    truth, footprint, direction = make_truth(mesh, sites, primary, amplitude)
    rgb, exact, masks = view_surfaces(out, cameras, truth, record["material_seed"])
    axis = config["fem"]["support_axis"]
    z = mesh.vertices[:, axis]
    support = z.min() + config["fem"]["support_fraction"] * np.ptp(z)
    visible = mesh_visibility(mesh, primary).visible
    rgb_errors = residuals(mesh, cameras, rgb, visible)
    exact_errors = residuals(mesh, cameras, exact, visible)
    np.savez_compressed(out / "reprojection.npz", rgb_residual_m=rgb_errors, exact_residual_m=exact_errors,
                        footprint=footprint, direction=direction, target_displacement_m=truth.vertices - mesh.vertices)

    empty = np.zeros(mesh.n_vertices, dtype=bool)
    surfaces = {"prior": (mesh, empty, {}), "truth": (truth, visible, {})}
    conditions = {
        "rgb_single": (rgb[0], masks[0][0], visible, 0),
        "rgb_single_smooth": (rgb[0], masks[0][0], visible, 2),
        **{f"rgb_agree_{mm}mm": (rgb[0], masks[0][0], visible & agreement_mask(rgb_errors, mm), 0)
           for mm in TOLERANCES_MM},
        "depth_agree_2mm": (exact[0], masks[0][1], visible & agreement_mask(exact_errors, 2), 0),
    }
    for name, (patch, valid, permit, passes) in conditions.items():
        surfaces[name] = fit_visible_surface(mesh, patch, primary, valid, permit, support, axis, name,
                                             smooth_iterations=passes)
    geometry = {}
    jobs = []
    for name, (surface, observed, stats) in surfaces.items():
        geometry[name] = {**stats, **shape_metrics(mesh, surface, truth, footprint, direction, sites[0], observed)}
        dest = out / name
        dest.mkdir(exist_ok=True)
        # All fixed sites are attempted for the mechanical diagnostic. The
        # observation flags below keep fallback presses out of supported success.
        fixed_sites = np.zeros(mesh.n_vertices, dtype=bool)
        fixed_sites[list(sites)] = True
        save_inputs(dest, surface, fixed_sites)
        np.savez_compressed(dest / "surface_support.npz", observed=observed, fitted_vertices_m=surface.vertices)
        if name not in METHODS:
            continue
        z = surface.vertices[:, axis]
        fraction = (support - z.min()) / np.ptp(z)
        for vertex in sites:
            case = f"{name}_{vertex}"
            settings = {**config, "vertex_id": vertex, "mesh_path": str(dest / "mesh.npz"),
                        "region_path": str(dest / "region.npz"),
                        "fem": {**config["fem"], "support_fraction": float(fraction)}}
            file = dest / f"vertex_{vertex}.yaml"
            file.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
            jobs.append({"case": case, "config": str(file), "method": name, "observed_here": bool(observed[vertex])})
    write_json(out / "geometry.json", {
        "subject": subject, "deformation_mm": amplitude, "sites": sites, "geometry": geometry,
        "reference_mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        "visible_primary_vertices": int(visible.sum()), "material_render_seed": record["material_seed"]})
    return jobs


def compare(results, jobs, subject, amplitude):
    specs = {job["case"]: job for job in jobs}
    refs = {r["vertex"]: r for r in results if r["case"].startswith("truth_")}
    rows = []
    for result in results:
        job = specs[result["case"]]
        if job["method"] == "truth":
            continue
        ref = refs[result["vertex"]]
        success = result["status"] == "ok"
        paired = (success and ref["status"] == "ok" and ref["final_force_mN"] > 0
                  and ref["final_depth_mm"] == result["final_depth_mm"]
                  and ref["fixed_points_fingerprint"] == result["fixed_points_fingerprint"])
        force = result.get("final_force_mN")
        depth = result.get("min_gap_mm")
        rows.append({
            "subject": subject, "deformation_mm": amplitude, "method": job["method"], "vertex": result["vertex"],
            "status": result["status"], "truth_status": ref["status"], "observed": job["observed_here"],
            "supported_success": job["observed_here"] and success, "min_initial_gap_mm": depth,
            "truth_min_initial_gap_mm": ref.get("min_gap_mm"), "overlapping_nodes": result.get("overlapping_nodes"),
            "force_mN": force, "truth_force_mN": ref.get("final_force_mN"),
            "force_error_pct": float(100 * (force / ref["final_force_mN"] - 1)) if paired else None,
            "apparent_E_kPa": result.get("apparent_E_kPa"), "truth_apparent_E_kPa": ref.get("apparent_E_kPa"),
            "failure": result.get("failure"),
        })
    return rows


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out):
    """Aggregate the fixed-site outcomes without mixing fallback with supported contact."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for subject in SCENES:
        with (out / subject / "comparisons.csv").open(encoding="utf-8", newline="") as file:
            rows.extend(csv.DictReader(file))
    write_rows(out / "comparisons.csv", rows)
    summary = {}
    for amplitude in AMPS_MM:
        subset = [r for r in rows if int(r["deformation_mm"]) == amplitude]
        baseline = {(r["subject"], r["vertex"]): r for r in subset if r["method"] == "rgb_single"}
        cells = {}
        for method in (name for name in METHODS if name != "truth"):
            trials = [r for r in subset if r["method"] == method]
            valid = [r for r in trials if r["truth_status"] == "ok"]
            matches, rescues = [], []
            for row in valid:
                key = (row["subject"], row["vertex"])
                base = baseline[key]
                if row["force_error_pct"] and base["force_error_pct"]:
                    matches.append({"subject": key[0], "vertex": int(key[1]),
                                    "single_absolute_error_pct": abs(float(base["force_error_pct"])),
                                    "method_absolute_error_pct": abs(float(row["force_error_pct"])),
                                    "both_observed": base["observed"] == row["observed"] == "True"})
                if ("intersects the undeformed surface" in base["failure"] and row["status"] == "ok"):
                    rescues.append({"subject": key[0], "vertex": int(key[1]),
                                    "observed": row["observed"] == "True"})
            cells[method] = {
                "fixed_sites": len(trials), "truth_solved": len(valid),
                "mechanical_success": sum(row["status"] == "ok" for row in valid),
                "supported_success": sum(row["supported_success"] == "True" for row in valid),
                "initial_overlap_failures": sum("intersects the undeformed surface" in row["failure"] for row in valid),
                "common_force_pairs_vs_single": matches, "overlap_rescues_vs_single": rescues,
            }
        summary[f"{amplitude}mm"] = cells
    write_json(out / "summary.json", summary)

    # Remove persistent stereo bias by also scoring estimated change from 0 to 2 mm.
    changes = []
    decision_geometry = {}
    for subject, sites in SCENES.items():
        base = out / subject / "deformation_0mm"
        moved = out / subject / "deformation_2mm"
        with np.load(moved / "reprojection.npz") as z:
            target, support, direction = z["target_displacement_m"], z["footprint"], z["direction"]
        values = json.loads((moved / "geometry.json").read_text(encoding="utf-8"))["geometry"]
        decision_geometry[subject] = (values["rgb_agree_2mm"]["footprint_rmse_mm"]
                                      < values["prior"]["footprint_rmse_mm"])
        for name in values:
            with np.load(base / name / "surface_support.npz") as a, np.load(moved / name / "surface_support.npz") as b:
                estimated = b["fitted_vertices_m"] - a["fitted_vertices_m"]
                jointly_observed = a["observed"] & b["observed"]
            error_m = estimated[support] - target[support]
            changes.append({"subject": subject, "method": name,
                            "center_change_mm": float(1000 * (estimated[sites[0]] @ direction)),
                            "whole_footprint_change_rmse_mm": float(1000 * np.sqrt(np.mean(np.sum(error_m**2, axis=1)))),
                            "change_recovery_fraction": float(np.sum(estimated[support] * target[support])
                                                              / np.sum(target[support]**2)),
                            "footprint_observed_in_both": int((support & jointly_observed).sum()),
                            "center_observed_in_both": bool(jointly_observed[sites[0]])})
    write_rows(out / "deformation_change.csv", changes)
    checks = {}
    for name, values in summary.items():
        base, gated = values["rgb_single"], values["rgb_agree_2mm"]
        paired = [p for p in gated["common_force_pairs_vs_single"] if p["both_observed"]]
        checks[name] = {
            "supported_success_preserved": gated["supported_success"] >= base["supported_success"],
            "supported_overlap_rescue": any(r["observed"] for r in gated["overlap_rescues_vs_single"]),
            "paired_supported_force_count": len(paired),
            "paired_supported_force_improved": (sum(p["method_absolute_error_pct"] for p in paired)
                                                < sum(p["single_absolute_error_pct"] for p in paired)) if paired else None,
        }
    write_json(out / "decision.json", {"rgb_agreement_beats_unchanged_prior_on_deformation": decision_geometry,
                                       "contact_checks": checks})

    show = ("prior", "rgb_single", "rgb_single_smooth", "rgb_agree_2mm", "depth_agree_2mm")
    labels = ("Prior", "Single RGB", "Smooth RGB", "RGB agreement", "Exact depth")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), layout="constrained")
    positions = np.arange(len(show))
    geometry = {subject: json.loads((out / subject / "deformation_2mm/geometry.json").read_text(encoding="utf-8"))
                ["geometry"] for subject in SCENES}
    for k, (subject, values) in enumerate(geometry.items()):
        axes[0].bar(positions + (k - .5) * .35, [values[m]["center_estimate_mm"] for m in show],
                    width=.35, label=subject)
        axes[1].bar(positions + (k - .5) * .35, [values[m]["observed_footprint_vertices"] / values[m]["footprint_vertices"]
                                               for m in show], width=.35, label=subject)
    axes[0].axhline(2, color="black", linestyle=":", label="True displacement")
    axes[0].axhline(0, color="gray", linewidth=.5)
    axes[0].set(title="Displacement at deformation center", ylabel="Signed motion (mm)")
    axes[1].set(title="Observed part of deformed region", ylabel="Fraction of footprint vertices", ylim=(0, 1.05))
    for k, (condition, values) in enumerate(summary.items()):
        natural = [values[m]["mechanical_success"] for m in show]
        supported = [values[m]["supported_success"] for m in show]
        xs = positions + (k - .5) * .35
        color = f"C{k}"
        axes[2].bar(xs, natural, width=.35, fill=False, edgecolor=color, label=f"{condition} diagnostic")
        axes[2].bar(xs, supported, width=.35, color=color, label=f"{condition} supported")
    axes[2].set(title="B successes at valid truth sites", ylabel="Fixed sites solving", ylim=(0, 6))
    for ax in axes:
        ax.set_xticks(positions, labels, rotation=27, ha="right")
        ax.legend(fontsize=7)
    fig.savefig(out / "agreement_summary.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT.parent / "multiview_agreement")
    parser.add_argument("--fem-dependencies", type=Path)
    parser.add_argument("--b-ref", default=B_REF)
    parser.add_argument("--subject", choices=SCENES)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.report_only:
        report(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    ref = subprocess.check_output(["git", "rev-parse", args.b_ref], text=True).strip()
    write_json(out / "protocol.json", protocol(ref))
    config = yaml.safe_load(subprocess.check_output(["git", "show", f"{ref}:configs/contact_organ.yaml"]))
    config.update(prior_path=None, background_E_Pa=5720., inclusion=None)
    for subject in (args.subject,) if args.subject else SCENES:
        rows = []
        for amplitude in AMPS_MM:
            dest = out / subject / f"deformation_{amplitude}mm"
            jobs = prepare(dest, subject, amplitude, config)
            if not args.prepare_only:
                results = run_worker(dest / "fem", jobs, ref, args.fem_dependencies)
                rows.extend(compare(results, jobs, subject, amplitude))
            print(f"{subject}: {amplitude} mm {'prepared' if args.prepare_only else 'measured'}", flush=True)
        if rows:
            write_rows(out / subject / "comparisons.csv", rows)
    if not args.prepare_only and args.subject is None:
        report(out)


if __name__ == "__main__":
    main()
