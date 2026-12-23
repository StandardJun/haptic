"""Controlled material, mesh and support studies on the actual A organ shell.

python -X utf8 -m contact.verify_organ --config configs/contact_validation.yaml
Material and support comparisons use identical tetrahedra. Mesh comparisons
include BOTH homogeneous and inclusion cases on each independently refined mesh.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import yaml

from contact.mock import hertz_force
from contact.organ_fem import OrganFEMTissue
from contact.organ_mesh import contains_point, surface_distance, tetrahedralize
from contact.run_organ import run as run_curve, setup
from haptic.contracts import Inclusion


class FixedMeshOrganFEM(OrganFEMTissue):
    """Use the normal solver with explicitly archived, immutable geometry."""
    def __init__(self, volume, **kwargs):
        super().__init__(**kwargs)
        self.volume = volume

    def _volume_mesh(self, vertex):
        return self.volume


def array_hash(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


def condition_cases(cfg, mesh, background_E):
    """Change one parameter at a time, with an explicit centre-depth convention."""
    vertex = cfg["vertex_id"]
    p, n = mesh.vertices[vertex], mesh.normals[vertex]
    ref = (cfg["reference_radius_m"], cfg["reference_center_depth_m"], cfg["reference_stiffness_ratio"])
    cases = {"normal": None}
    groups = {}
    for group, values, index in (("stiffness", cfg["stiffness_ratios"], 2),
                                 ("size", cfg["radii_m"], 0), ("depth", cfg["center_depths_m"], 1)):
        groups[group] = []
        for value in values:
            params = list(ref); params[index] = value
            radius, depth, ratio = params
            key = "normal" if ratio == 1 else f"r{radius*1000:g}_z{depth*1000:g}_e{ratio:g}"
            if key not in cases:
                inc = Inclusion(p-n*depth, radius, float(np.log10(background_E*ratio)))
                if not contains_point(mesh, inc.center) or surface_distance(mesh, inc.center) <= radius:
                    raise ValueError(f"{key}: configured inclusion is not contained in this organ")
                cases[key] = inc
            groups[group].append((float(value), key))
    reference = f"r{ref[0]*1000:g}_z{ref[1]*1000:g}_e{ref[2]:g}"
    return cases, groups, reference


def make_volume(mesh, vertex, fem, refinements, folder):
    started = time.perf_counter()
    volume = tetrahedralize(mesh, mesh.vertices[vertex], fem["mesh_size_m"],
                            max(fem.get("refinement_radius_m", .0065), fem.get("probe_radius_m", .005)*1.3),
                            fem["coarse_size_m"], fem.get("max_dofs", 180000), refinements,
                            inclusion_divisions=fem.get("inclusion_divisions", 4))
    folder.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder, points_m=volume[0], tetrahedra=volume[1], original_map=volume[2])
    return volume, time.perf_counter()-started


def summarize(data, inc, vertex):
    meta = json.loads(str(data["metadata"]))
    v, t, u = (data[k] for k in ("vertices_m", "tetrahedra", "displacement_m"))
    bg, d = meta["config"]["background_E_Pa"], meta["diagnostics"]
    last = u[-1]
    tetra, du = v[t], last[t]
    jac = (tetra[:, 1:]-tetra[:, :1]).transpose(0, 2, 1)
    grad = (du[:, 1:]-du[:, :1]).transpose(0, 2, 1) @ np.linalg.inv(jac)
    strains = np.linalg.norm((grad+grad.transpose(0, 2, 1))/2, axis=(1, 2))
    ratio = np.linalg.det(np.eye(3)+grad)
    stiff = data["element_E_Pa"] > bg*(1+1e-8)
    stiff_volume = float(np.abs(np.linalg.det(jac[stiff])).sum()/6)
    force = float(data["force_N"][-1])
    estimated = 10**meta["observation"]["logE_hat"]
    fitted = hertz_force(estimated, data["depth_m"], meta["config"]["fem"]["probe_radius_m"], meta["config"]["fem"]["poisson_ratio"])
    reference = v[data["surface_to_volume_vertex"][vertex]]
    remote = np.linalg.norm(v-reference, axis=1) > .03
    if not np.isfinite(last).all() or ratio.min() <= 0 or not force > 0:
        raise RuntimeError("Nonfinite displacement, inverted physical element, or nonpositive force; inspect before continuing")
    if np.any(np.diff(data["force_N"]) < -1e-10):
        raise RuntimeError("Force decreases during this loading curve; inspect before continuing")
    return {"vertex_id": vertex, "background_E_Pa": bg, "peak_force_N": force,
            "E_app_Pa": estimated, "sd_logE": meta["observation"]["sd_logE"],
            "hertz_relative_residual": float(np.linalg.norm(fitted-data["force_N"])/np.linalg.norm(data["force_N"])),
            "radius_m": inc.radius if inc else 0.,
            "center_depth_m": float(np.linalg.norm(inc.center-reference)) if inc else 0.,
            "stiffness_ratio": float(10**inc.logE/bg) if inc else 1.,
            "stiff_cells": int(stiff.sum()), "stiff_volume_m3": stiff_volume,
            "sphere_volume_relative_error": stiff_volume/(4*np.pi*inc.radius**3/3)-1 if inc else 0.,
            "max_displacement_m": float(np.linalg.norm(last, axis=1).max()),
            "remote_max_displacement_m": float(np.linalg.norm(last[remote], axis=1).max()) if remote.any() else 0.,
            "max_strain_frobenius": float(strains.max()), "strain_p99": float(np.quantile(strains, .99)),
            "min_deformed_volume_ratio": float(ratio.min()),
            "force_balance_relative_error": abs(d["support_force_N"]-force)/force,
            "solve_seconds": meta["solve_seconds"], "nodes": len(v), "elements": len(t),
            "fixed_nodes": len(data["fixed_points_m"]), "contact_nodes": d["contact_nodes"],
            "actual_mesh_sha256": array_hash(v, np.sort(t, axis=1)),
            "mesh_size_m": meta["config"]["fem"]["mesh_size_m"],
            "coarse_size_m": meta["config"]["fem"]["coarse_size_m"],
            "inclusion_divisions": meta["config"]["fem"].get("inclusion_divisions", 4),
            "support_fraction": meta["config"]["fem"].get("support_fraction", .1)}


def compute_case(base, volume, inc, folder, tag, rerun=False, *, tissue=None):
    cfg = deepcopy(base)
    cfg["verification_mesh_sha256"] = array_hash(*volume)
    cfg["inclusion"] = ({"center_m": inc.center.tolist(), "radius_m": inc.radius,
                         "stiffness_ratio": float(10**inc.logE/cfg["background_E_Pa"])} if inc else None)
    if tissue is None:
        tissue = FixedMeshOrganFEM(volume, **{**cfg["fem"], "n_samples": 2, "seed": cfg["seed"]})
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "solve.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        data = run_curve(cfg, folder, rerun, tissue=tissue)
    row = {"case": tag, **summarize(data, inc, cfg["vertex_id"])}
    (folder / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"{tag}: F={row['peak_force_N']*1000:.5f} mN E_app={row['E_app_Pa']/1000:.4f} kPa "
          f"{row['elements']} cells, {row['solve_seconds']:.2f} s", flush=True)
    return row, (data["depth_m"], data["force_N"])


def compare_order(groups, rows):
    expected = {"stiffness": 1, "size": 1, "depth": -1}
    checks = {}
    for group, entries in groups.items():
        for metric in ("peak_force_N", "E_app_Pa"):
            values = [rows[key][metric] for _, key in entries]
            checks[f"{group}_{metric}"] = {"passed": bool(np.all(expected[group]*np.diff(values) >= -max(values)*1e-8)),
                                            "values": values}
    return checks


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def plot_results(out, cfg, groups, rows, curves, supports, levels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"stiffness": ("Inclusion stiffness / background", 1),
              "size": ("Inclusion radius [mm] (centre depth fixed)", 1000),
              "depth": ("Centre depth along probe normal [mm]", 1000)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for j, (group, entries) in enumerate(groups.items()):
        for x, key in entries:
            depth, force = curves[key]
            axes[0, j].plot(depth*1000, force*1000, marker=".", label=f"{x*labels[group][1]:g}")
        axes[0, j].set(xlabel="Indentation [mm]", ylabel="Force [mN]", title=group.title())
        axes[0, j].legend(title=labels[group][0], fontsize=8, title_fontsize=8)
        axes[1, j].plot([x*labels[group][1] for x, _ in entries], [rows[key]["E_app_Pa"]/1000 for _, key in entries], "o-")
        axes[1, j].set(xlabel=labels[group][0], ylabel="Apparent E [kPa]")
    for ax in axes.flat: ax.grid(alpha=.25)
    fig.suptitle("Controlled inclusion comparisons: identical organ, contact and tetrahedra")
    fig.savefig(out / "inclusion_comparison.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for kind, label in (("normal", "Homogeneous"), ("reference", "Inclusion 5x")):
        selected = [r for r in supports if r["material"] == kind]
        x = [r["support_fraction"]*100 for r in selected]
        for ax, metric, scale, ylabel in zip(axes, ("peak_force_N", "E_app_Pa", "remote_max_displacement_m"), (1000, .001, 1000), ("Force at 0.5 mm [mN]", "Apparent E [kPa]", "Max motion >30 mm from press [mm]")):
            ax.plot(x, [r[metric]*scale for r in selected], "o-", label=label)
            ax.set(xlabel="Fixed lower height band [%]", ylabel=ylabel); ax.grid(alpha=.25); ax.legend()
    fig.suptitle("Support sensitivity: same tetrahedra; support band is a synthetic assumption")
    fig.savefig(out / "support_sensitivity.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for kind, label in (("normal", "Homogeneous"), ("reference", "Inclusion 5x")):
        selected = [r for r in levels if r["material"] == kind]
        for ax, metric, scale, ylabel in zip(axes, ("peak_force_N", "E_app_Pa", "elements"), (1000, .001, 1), ("Force at 0.5 mm [mN]", "Apparent E [kPa]", "Tetrahedra [count]")):
            ax.plot(range(len(selected)), [r[metric]*scale for r in selected], "o-", label=label)
            ax.set(xticks=range(len(selected)), xticklabels=[r["level"] for r in selected], ylabel=ylabel)
            ax.grid(alpha=.25); ax.legend()
    fig.suptitle("Mesh study: refine probe spacing, volume target and inclusion seed spacing together")
    fig.savefig(out / "mesh_convergence.png", dpi=160); plt.close(fig)


def run(cfg, out, rerun=False):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    base.update(seed=cfg["seed"], vertex_id=cfg["vertex_id"])
    mesh, initial, vertex = setup(base)
    base["background_E_Pa"] = float(10**initial.background_logE)
    (out / "base_config.yaml").write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    cases, groups, reference = condition_cases(cfg, mesh, base["background_E_Pa"])
    # Union of refinement clouds is GEOMETRY ONLY. Materials use each scene's
    # actual inclusion list, never these additional refinement regions.
    refinements = list({(tuple(inc.center), inc.radius): inc for inc in cases.values() if inc is not None}.values())
    volume, mesh_seconds = make_volume(mesh, vertex, base["fem"], refinements, out / "meshes/common.npz")
    rows, curves = {}, {}
    for key, inc in cases.items():
        rows[key], curves[key] = compute_case(base, volume, inc, out / "conditions" / key, key, rerun)
    order = compare_order(groups, rows)
    save_table(out / "conditions.csv", list(rows.values()))
    if not all(c["passed"] for c in order.values()):
        (out / "unexpected_trend.json").write_text(json.dumps(order, indent=2), encoding="utf-8")
        raise RuntimeError("Unexpected controlled material trend: inspect unexpected_trend.json before continuing")
    supports = []
    for frac in cfg["support_fractions"]:
        study = deepcopy(base); study["fem"]["support_fraction"] = frac
        for kind, key in (("normal", "normal"), ("reference", reference)):
            if frac == base["fem"].get("support_fraction", .1):
                row = dict(rows[key])
            else:
                row, _ = compute_case(study, volume, cases[key], out / "supports" / f"s{frac:g}_{kind}", f"support_{frac:g}_{kind}", rerun)
            supports.append({**row, "material": kind})
    save_table(out / "supports.csv", supports)
    levels = []
    for level in cfg["mesh_levels"]:
        study = deepcopy(base); study["fem"].update({k: v for k, v in level.items() if k != "name"})
        volume_level, seconds = make_volume(mesh, vertex, study["fem"], [cases[reference]], out / "meshes" / f"{level['name']}.npz")
        for kind, key in (("normal", "normal"), ("reference", reference)):
            row, _ = compute_case(study, volume_level, cases[key], out / "convergence" / f"{level['name']}_{kind}", f"{level['name']}_{kind}", rerun)
            levels.append({**row, "material": kind, "level": level["name"], "meshing_seconds": seconds})
    save_table(out / "convergence.csv", levels)
    convergence = {}
    for kind in ("normal", "reference"):
        last = [r for r in levels if r["material"] == kind][-2:]
        convergence[kind] = {m: abs(last[1][m]/last[0][m]-1) for m in ("peak_force_N", "E_app_Pa")}
        convergence[kind]["passed"] = all(v <= cfg["convergence_relative_tolerance"] for v in convergence[kind].values())
    summary = {"seed": cfg["seed"], "vertex_id": vertex, "common_meshing_seconds": mesh_seconds,
               "mesh_sha256": hashlib.sha256(Path(base["mesh_path"]).read_bytes()).hexdigest(),
               "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), *[Path(__file__).with_name(n) for n in ("fem.py", "organ_fem.py", "organ_mesh.py", "run_organ.py", "mock.py")]]},
               "runtime": {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "scikit-fem", "gmsh", "matplotlib")}},
               "material_checks": order, "convergence": convergence, "conditions": rows, "supports": supports, "levels": levels,
               "limitations": ["One actual CT organ shell and one contact point; not clinical validation.",
                               "Support is a lower world-Z height band, not inferred anatomy.",
                               "Apparent E is not inclusion E; residual sd does not include model bias.",
                               "Surface geometry remains A's original piecewise planar shell."]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_results(out, cfg, groups, rows, curves, supports, levels)
    from contact.validation_report import write_report
    write_report(out)
    print("Completed:", out.resolve(), "convergence:", convergence, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/contact_validation.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/contact_validation"))
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.out, args.rerun)


if __name__ == "__main__":
    main()
