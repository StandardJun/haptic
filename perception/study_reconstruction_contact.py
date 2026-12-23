"""Diagnose and compare RGB reconstruction changes at identical FEM contact sites."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
import yaml

from perception.camera import PinholeCamera
from perception.compare_fem_reconstruction import (
    B_REF, OUTPUT, RENDER, SAMPLE, STEREO_BASELINE_M, VALIDATION, fit_visible_surface,
    pick_contacts, region, save_inputs, stereo_depth, write_json,
)
from perception.projection import mesh_visibility
from perception.render_organ_rgb import load_mesh
from perception.surface_recon import reconstruct_surface_from_depth


PROBE = Path(__file__).with_name("reconstruction_fem_probe.py").resolve()
RADIUS_M = 0.005
HOLDOUTS = ("amos_0016_liver_v1_clear_front", "amos_0127_liver_v0_clear_front")
# Exclude one source of variation at a time, then test geometry regularization.
METHODS = {
    "rgb_raw": (False, 0, False),
    "reject_spikes": (True, 0, False),
    "local_axis": (False, 0, True),
    "reject_spikes_local_axis": (True, 0, True),
    "smooth_surface": (False, 2, False),
}


def run_worker(out, jobs, b_ref, dependencies):
    out.mkdir(parents=True, exist_ok=True)
    request = out / "request.json"
    write_json(request, jobs)
    with TemporaryDirectory(prefix="haptic-b-probe-") as tmp:
        extracted = subprocess.check_output(["git", "archive", "--format=zip", b_ref, "contact", "haptic",
                                             "perception/__init__.py", "perception/mock.py"])
        with zipfile.ZipFile(io.BytesIO(extracted)) as archive:
            archive.extractall(tmp)
        paths = [tmp]
        if dependencies is not None:
            paths.append(str(dependencies.resolve()))
        if os.environ.get("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "PYTHONUTF8": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        result = out / "results.json"
        with (out / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(PROBE), str(request), str(result)],
                           cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(result.read_text(encoding="utf-8"))


def diagnose(baseline, out, b_ref, dependencies):
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for vertex in (940, 859):
        original = baseline / "original" / f"vertex_{vertex}"
        stereo = baseline / "stereo_rgb" / f"vertex_{vertex}"
        clean_depth = baseline / "rendered_depth" / f"vertex_{vertex}"
        with np.load(original / "states.npz") as state:
            original_axis = state["probe_normal"].tolist()
        for label, case in (("original", original), ("rendered_depth", clean_depth), ("rgb", stereo)):
            spec = {"case": f"{vertex}_{label}", "config": str(case / "input.yaml")}
            if (case / "states.npz").exists():
                spec["volume"] = str(case / "states.npz")
            jobs.append(spec)
        jobs.append({"case": f"{vertex}_rgb_reference_axis", "config": str(stereo / "input.yaml"),
                     "axis": original_axis})
    write_json(out / "protocol.json", {
        "hypothesis": "The RGB-derived axis may explain the force shift at 940 and the initial overlap at 859.",
        "controls": "Original and rendered-depth shapes. RGB axis pairs share world tetrahedra, origin, material and support.",
        "reason_for_sites": "940 had largest completed RGB force error; 859 failed initial clearance.",
        "validation": "B's fixed support node positions and the grid must match between RGB axis pairs.",
        "radius_m": RADIUS_M, "b_commit": b_ref})
    rows = run_worker(out, jobs, b_ref, dependencies)
    values = {row["case"]: row for row in rows}
    for vertex in (940, 859):
        original = values[f"{vertex}_rgb"]
        substitute = values[f"{vertex}_rgb_reference_axis"]
        for key in ("volume_fingerprint", "fixed_points_fingerprint"):
            if not original.get(key) or original[key] != substitute.get(key):
                raise ValueError(f"{vertex} invalid axis comparison: {key} changed")
    with np.load(baseline / "stereo_rgb/vertex_940/states.npz") as reference:
        replay = np.loadtxt(out / "940_rgb/curve.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(replay[:, 1], reference["force_N"], rtol=0, atol=1e-10)
    plot_diagnosis(out, values)
    return rows


def plot_diagnosis(out, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7), layout="constrained")
    for index, vertex in enumerate((940, 859)):
        for column, choice in enumerate(("rgb", "rgb_reference_axis")):
            ax = axes[index, column]
            name = f"{vertex}_{choice}"
            with np.load(out / name / "contact_geometry.npz") as state:
                local = state["candidate_local_m"] * 1000
                radius = np.linalg.norm(local[:, :2], axis=1)
                bad = state["gap0_m"] < -1e-9
            span = np.linspace(0, RADIUS_M * 1000, 300)
            sphere = RADIUS_M * 1000 - np.sqrt((RADIUS_M * 1000)**2 - span**2)
            ax.scatter(radius[~bad], local[~bad, 2], s=6, alpha=.4, label="Surface nodes")
            ax.scatter(radius[bad], local[bad, 2], s=16, color="firebrick", label="Initial overlap")
            ax.plot(span, sphere, color="black", label="Probe surface at zero depth")
            label = "RGB axis" if column == 0 else "Reference axis on RGB shell"
            ax.set(title=f"{vertex} | {label}", xlabel="Radius from probe axis (mm)", ylabel="Axial position (mm)",
                   ylim=(-3, 2))
            ax.legend(fontsize=7, loc="lower right")
        curves = axes[index, 2]
        for choice in ("original", "rendered_depth", "rgb", "rgb_reference_axis"):
            name = f"{vertex}_{choice}"
            if rows[name]["status"] != "ok":
                curves.text(.02, .95 if choice == "rgb" else .87, f"{choice}: overlap",
                            transform=curves.transAxes, va="top", color="firebrick", fontsize=8)
                continue
            depth, force = np.loadtxt(out / name / "curve.csv", delimiter=",", skiprows=1).T
            curves.plot(depth * 1000, force * 1000, label=choice)
        curves.set(title=f"{vertex} | Force response", xlabel="Indentation (mm)", ylabel="Force (mN)")
        curves.legend(fontsize=7, loc="lower right")
    fig.savefig(out / "contact_diagnosis.png", dpi=160)
    plt.close(fig)


def reject_spikes(depth, valid, focal_px):
    """Drop inconsistent disparity samples without inpainting or consulting reference depth."""
    disparity = np.divide(focal_px * STEREO_BASELINE_M, depth, where=valid,
                          out=np.full(depth.shape, np.nan))
    y, x = np.nonzero(valid)
    windows = sliding_window_view(np.pad(disparity, 2, constant_values=np.nan), (5, 5))
    neighbors = windows[y, x].reshape(-1, 25)
    median = np.nanmedian(neighbors, axis=1)
    mad = np.nanmedian(np.abs(neighbors - median[:, None]), axis=1)
    limit = np.maximum(.5, 3 * 1.4826 * mad)
    reject = ((np.isfinite(neighbors).sum(axis=1) >= 12)
              & (np.abs(disparity[y, x] - median) > limit))
    filtered = valid.copy()
    filtered[y[reject], x[reject]] = False
    return filtered


def area_axis(mesh, vertex, radius):
    """Average nearby outward face normals with area and distance weights."""
    tri = mesh.vertices[mesh.faces]
    base = mesh.normals[vertex]
    centers = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    d = np.linalg.norm(centers - mesh.vertices[vertex], axis=1)
    use = (d < radius) & ((normals @ base) > 0)
    if use.sum() < 3:
        return base, int(use.sum())
    total = (normals[use] * (1 - d[use, None] / radius)).sum(axis=0)
    return total / np.linalg.norm(total), int(use.sum())


def prepare_case(out, sample, methods, config, baseline):
    out.mkdir(parents=True, exist_ok=True)
    record = next(row for row in json.loads((RENDER / "manifest.json").read_text())["rows"]
                  if row["sample"] == sample and row["split"] == "validation")
    mesh = load_mesh(RENDER / record["mesh"])
    auto = region(VALIDATION / "regions" / f"{sample}_auto.npz", mesh)
    with Image.open(VALIDATION / "masks" / f"{sample}.png") as mask_file:
        mask = np.asarray(mask_file.convert("L")) > 0
    with np.load(RENDER / record["geometry"], allow_pickle=False) as geo:
        camera = PinholeCamera(mask.shape[1], mask.shape[0], geo["K"], geo["T_cw"])
    if baseline is not None:
        with np.load(baseline / "stereo_rgb_patch.npz", allow_pickle=False) as stored:
            depth = stored["depth_m"]
    else:
        with Image.open(RENDER / record["rgb"]) as left:
            depth = stereo_depth(out, np.asarray(left.convert("RGB")), camera, mesh, record["material_seed"])
    raw = mask & np.isfinite(depth) & (depth > 0)
    filtered = reject_spikes(depth, raw, camera.K[0, 0])
    visible = mesh_visibility(mesh, camera).visible
    axis, radius = config["fem"]["support_axis"], config["fem"]["probe_radius_m"]
    z = mesh.vertices[:, axis]
    cutoff = z.min() + config["fem"]["support_fraction"] * np.ptp(z)
    candidates = {"reference": (mesh, auto)}
    stats = {}
    computed = {}
    for method in methods:
        drop, passes, _ = METHODS[method]
        combo = (drop, passes)
        if combo not in computed:
            valid = filtered if drop else raw
            surface = reconstruct_surface_from_depth(depth, camera, valid_mask=valid)
            name = f"rgb_filter{int(drop)}_smooth{passes}"
            fitted, observed, counts = fit_visible_surface(
                mesh, surface, camera, valid, visible, cutoff, axis, name, smooth_iterations=passes)
            move = np.linalg.norm(fitted.vertices[observed] - mesh.vertices[observed], axis=1) * 1000
            computed[combo] = (fitted, auto & observed, {
                **counts, "depth_pixels": int(valid.sum()),
                "median_surface_shift_mm": float(np.median(move)) if move.size else None})
        fitted, allowed, counts = computed[combo]
        candidates[method] = fitted, allowed
        stats[method] = {**counts, "contact_candidates": int(allowed.sum())}

    raw_allowed = candidates["rgb_raw"][1]
    if baseline is not None:
        vertices = [940, 69, 859]
    else:
        ids = np.flatnonzero(raw_allowed)
        high = int(ids[np.argmax(z[ids])]) if ids.size else 0
        vertices = pick_contacts(mesh, raw_allowed, camera, mask, radius, high)
        if len(vertices) != 3:
            raise ValueError(f"{sample}: could not select three sufficiently separated raw contact sites")
    write_json(out / "geometry.json", {"sample": sample, "auto_candidates": int(auto.sum()),
               "fixed_sites": vertices, "rgb_pixels_rejected": int((raw & ~filtered).sum()), "methods": stats})

    jobs, unavailable, sites = [], [], {}
    for method, (surface, allowed) in candidates.items():
        geometry = (False, 0) if method == "reference" else METHODS[method][:2]
        folder = out / ("reference" if method == "reference" else surface.mesh_id)
        if not folder.exists():
            folder.mkdir()
        save_inputs(folder, surface, allowed)
        z = surface.vertices[:, axis]
        fraction = (cutoff - z.min()) / np.ptp(z)
        for vertex in vertices:
            case = f"{method}_{vertex}"
            sites[case] = (method, vertex)
            if not allowed[vertex]:
                unavailable.append({"case": case, "vertex": vertex, "status": "no_supported_depth"})
                continue
            settings = {**config, "vertex_id": vertex, "mesh_path": str(folder / "mesh.npz"),
                        "region_path": str(folder / "region.npz"),
                        "fem": {**config["fem"], "support_fraction": float(fraction)}}
            path = out / f"{case}.yaml"
            path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
            job = {"case": case, "config": str(path)}
            if method != "reference" and METHODS[method][2]:
                direction, faces = area_axis(surface, vertex, radius)
                job["axis"] = direction.tolist()
                job["local_axis_support_faces"] = faces
            if baseline is not None and (method == "reference" or geometry == (False, 0)):
                kind = "original" if method == "reference" else "stereo_rgb"
                states = baseline / kind / f"vertex_{vertex}/states.npz"
                if states.exists():
                    job["volume"] = str(states)
            jobs.append(job)
    return jobs, unavailable, sites, stats


def compare_methods(out, sample, methods, config, b_ref, dependencies, baseline=None):
    jobs, absent, sites, stats = prepare_case(out, sample, methods, config, baseline)
    solved = run_worker(out, jobs, b_ref, dependencies)
    rows = []
    ref_by_vertex = {row["vertex"]: row for row in solved if row["case"].startswith("reference_")}
    for result in [*solved, *absent]:
        method, vertex = sites[result["case"]]
        if method == "reference":
            continue
        ref = ref_by_vertex[vertex]
        force = result.get("final_force_mN")
        e = result.get("apparent_E_kPa")
        ref_force = ref.get("final_force_mN")
        ref_e = ref.get("apparent_E_kPa")
        comparable = (ref_force is not None and force is not None and ref_force > 0
                      and result["final_depth_mm"] == ref["final_depth_mm"]
                      and result["fixed_points_fingerprint"] == ref["fixed_points_fingerprint"])
        rows.append({"sample": sample, "method": method, "vertex": vertex, "status": result["status"],
                     "reference_status": ref["status"], "paired": comparable, "reference_force_mN": ref_force,
                     "force_mN": force, "relative_force_error_pct": (100 * (force / ref_force - 1)
                                                                     if comparable else None),
                     "reference_apparent_E_kPa": ref_e, "apparent_E_kPa": e,
                     "relative_apparent_E_error_pct": (100 * (e / ref_e - 1) if comparable else None),
                     "min_initial_gap_mm": result.get("min_gap_mm"),
                     "overlapping_nodes": result.get("overlapping_nodes"),
                     "contact_candidates": stats[method]["contact_candidates"],
                     "failure": result.get("failure", "")})
    with (out / "comparisons.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows):
    result = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        selected = [row for row in rows if row["method"] == method]
        errors = [abs(row["relative_force_error_pct"]) for row in selected if row["paired"]]
        result[method] = {"planned": len(selected), "solved": sum(row["status"] == "ok" for row in selected),
                          "paired": len(errors), "worst_force_error_pct": max(errors, default=None),
                          "median_force_error_pct": float(np.median(errors)) if errors else None,
                          "no_supported_depth": sum(row["status"] == "no_supported_depth" for row in selected)}
    return result


def development(out, baseline, b_ref, dependencies, config):
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "protocol.json", {
        "hypothesis": "Separating outlier rejection, wider axis estimation, and smooth shape updates identifies the useful change.",
        "sites": [940, 69, 859], "methods": METHODS, "local_axis_radius_m": RADIUS_M,
        "outlier_rule": "5x5 disparity neighborhood, >=12 valid samples, median +/− max(0.5 px, 3 robust sigma).",
        "smooth_rule": "Two 50% neighbor-average passes on the displacement along camera rays; unobserved vertices stay fixed.",
        "gate": "All three paired; reduce 940's absolute force error; 69's absolute error does not grow; recover 859.",
        "holdout_samples": HOLDOUTS, "b_commit": b_ref})
    rows = compare_methods(out, SAMPLE, METHODS, config, b_ref, dependencies, baseline=baseline)
    values = {(row["method"], row["vertex"]): row["relative_force_error_pct"] for row in rows}
    passed = []
    for method in METHODS:
        trial = [values[method, vertex] for vertex in (940, 69, 859)]
        if (all(value is not None for value in trial)
                and abs(trial[0]) < abs(values["rgb_raw", 940])
                and abs(trial[1]) <= abs(values["rgb_raw", 69]) + 1e-8):
            passed.append((max(abs(value) for value in trial), method))
    chosen = min(passed)[1] if passed else None
    write_json(out / "decision.json", {"selected": chosen, "gate_passers": [name for _, name in sorted(passed)],
                                     "summary": summarize(rows)})
    return chosen


def holdout(out, chosen, b_ref, dependencies, config):
    out.mkdir(parents=True, exist_ok=True)
    methods = ("rgb_raw", chosen) if chosen else tuple(METHODS)
    write_json(out / "protocol.json", {"samples": HOLDOUTS, "methods": {m: METHODS[m] for m in methods},
               "selected_in_development": chosen, "mode": "confirmation" if chosen else "exploratory",
               "sites": "Three per scene selected from the raw RGB support before solving any force curves.",
               "report": "Fixed-site success, no-depth/collision failures, coverage, and paired force error.",
               "b_commit": b_ref})
    rows = []
    for sample in HOLDOUTS:
        rows.extend(compare_methods(out / sample, sample, methods, config, b_ref, dependencies))
    write_json(out / "summary.json", summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT.parent / "rgb_followup")
    parser.add_argument("--b-ref", default=B_REF)
    parser.add_argument("--fem-dependencies", type=Path)
    parser.add_argument("--stage", choices=("diagnosis", "development", "holdout", "all"), default="all")
    args = parser.parse_args()
    b_ref = subprocess.check_output(["git", "rev-parse", args.b_ref], text=True).strip()
    out, baseline = args.out.resolve(), args.baseline.resolve()
    if args.stage in ("all", "diagnosis"):
        diagnose(baseline, out / "diagnosis", b_ref, args.fem_dependencies)
    if args.stage == "diagnosis":
        return
    config = yaml.safe_load(subprocess.check_output(["git", "show", f"{b_ref}:configs/contact_organ.yaml"]))
    config.update(prior_path=None, background_E_Pa=5720.0, inclusion=None)
    if args.stage in ("all", "development"):
        chosen = development(out / "development", baseline, b_ref, args.fem_dependencies, config)
    else:
        chosen = json.loads((out / "development/decision.json").read_text(encoding="utf-8"))["selected"]
    if args.stage in ("all", "holdout"):
        holdout(out / "holdout", chosen, b_ref, args.fem_dependencies, config)


if __name__ == "__main__":
    main()
