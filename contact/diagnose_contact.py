"""Separate contact constraints, volume and inclusion resolution on A's shell.

python -X utf8 -m contact.diagnose_contact --config configs/contact_mesh_diagnosis.yaml
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from scipy.linalg import cholesky
import yaml

from contact.fem import _frame
from contact.organ_mesh import contains_point, surface_distance, refine_boundary, tetrahedralize
from contact.run_organ import setup
from contact.verify_organ import FixedMeshOrganFEM, array_hash, compute_case, save_table
from haptic.contracts import Inclusion


def spaced_subset(points, gap, spacing):
    """Nested farthest-point sets, always including the initial touching node."""
    if spacing == 0:
        return np.arange(len(points))
    if spacing < 0:
        raise ValueError("spacing must be nonnegative")
    keep = [int(np.argmin(gap))]
    distance = np.sum((points-points[keep[0]])**2, axis=1)
    while distance.max() > spacing**2*(1+1e-12):
        i = int(np.argmax(distance)); keep.append(i)
        distance = np.minimum(distance, np.sum((points-points[i])**2, axis=1))
    return np.array(keep)


class SubsetContactFEM(FixedMeshOrganFEM):
    """Reuse the identical elastic operator; vary only obstacle constraints.

    This is a diagnostic, not a production contact coarsening algorithm.
    Omitted constraints are checked afterwards for missed penetration.
    """
    contact_spacing_m = 0.

    def _prepare(self, vertex):
        full = super()._prepare(vertex)
        self.full_system = full
        keep = spaced_subset(full.contact_points.T, full.gap0, self.contact_spacing_m)
        self.keep = keep
        G = full.compliance[np.ix_(keep, keep)]
        self.diagnostics.update(candidate_nodes=len(keep), full_candidate_nodes=len(full.gap0))
        return replace(full, contact_dofs=full.contact_dofs[keep], contact_free=full.contact_free[keep],
                       contact_points=full.contact_points[:, keep], gap0=full.gap0[keep],
                       compliance=G, chol=cholesky(G, lower=True))


def probe_volume_points(mesh, origin, normal, spacing, radius, depth):
    """Explicit interior cylinder; preserves the supplied surface exactly."""
    a = np.arange(-int(np.floor(radius/spacing)), int(np.floor(radius/spacing))+1)*spacing
    z = np.arange(spacing/2, depth, spacing)
    local = np.stack(np.meshgrid(a, a, z, indexing="ij"), axis=-1).reshape(-1, 3)
    local = local[np.sum(local[:, :2]**2, axis=1) <= radius**2]
    local[:, 2] *= -1
    points = origin+local @ _frame(normal).T
    # Node insertion needs strictly interior points, including at a faceted tip.
    return np.array([p for p in points if contains_point(mesh, p) and surface_distance(mesh, p) > 1e-8]).reshape(-1, 3)


def canonical_points(points):
    p = np.round(points, 11)
    return p[np.lexsort(p.T[::-1])]


def footprint(data, radius, bin_mm=1.):
    Q = _frame(data["probe_normal"])
    xy = ((data["contact_points_m"]-data["probe_origin_m"]) @ Q)[:, :2]
    forces = data["contact_force_N"][-1]
    edges = np.linspace(-radius*1000, radius*1000, int(round(2*radius*1000/bin_mm))+1)
    grid, _, _ = np.histogram2d(xy[:, 0]*1000, xy[:, 1]*1000, bins=(edges, edges), weights=forces)
    grid /= grid.sum()
    return xy, forces, grid


def mesh_volume(mesh, p, cfg, boundary, divisions, coarse, extra, path):
    start = time.perf_counter()
    volume = tetrahedralize(mesh, p, cfg["volume_field_spacing_m"], cfg["surface_radius_m"], coarse, 180000,
                            [cfg["_reference"]], inclusion_divisions=divisions, boundary=boundary,
                            volume_points_m=extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, points_m=volume[0], tetrahedra=volume[1], original_map=volume[2])
    return volume, time.perf_counter()-start


def load_case(folder):
    with np.load(folder / "states.npz", allow_pickle=False) as d:
        return dict(d)


def contact_metrics(data, radius):
    xy, f, grid = footprint(data, radius)
    weights = f/f.sum()
    active = f > f.max()*1e-8
    return {"candidate_coordinate_hash": array_hash(canonical_points(data["contact_points_m"])),
            "fixed_coordinate_hash": array_hash(canonical_points(data["fixed_points_m"])),
            "active_nodes": int(active.sum()),
            "force_centroid_x_mm": float(weights @ xy[:, 0]*1000),
            "force_centroid_y_mm": float(weights @ xy[:, 1]*1000),
            "force_rms_radius_mm": float(np.sqrt(weights @ np.sum(xy**2, axis=1))*1000)}, grid


def run(cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    base = yaml.safe_load(Path(cfg["base_config"]).read_text(encoding="utf-8"))
    base.update(seed=cfg["seed"], vertex_id=cfg["vertex_id"])
    mesh, scene, vertex = setup(base)
    base["background_E_Pa"] = 10**scene.background_logE
    base["verification_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base["fem"].update(mesh_size_m=cfg["surface_spacing_m"], coarse_size_m=cfg["volume_coarse_size_m"],
                        inclusion_divisions=cfg["inclusion_divisions"])
    p, n = mesh.vertices[vertex], mesh.normals[vertex]
    inc = Inclusion(p-n*cfg["reference_center_depth_m"], cfg["reference_radius_m"],
                    scene.background_logE+np.log10(cfg["reference_stiffness_ratio"]))
    if not contains_point(mesh, inc.center) or surface_distance(mesh, inc.center) <= inc.radius:
        raise ValueError("Reference inclusion is not contained")
    boundary = refine_boundary(mesh.vertices, mesh.faces, p, cfg["surface_spacing_m"], cfg["surface_radius_m"])
    boundary_key = array_hash(*boundary)
    working = {**cfg, "_reference": inc}
    radius = base["fem"]["probe_radius_m"]
    volume, _ = mesh_volume(mesh, p, working, boundary, cfg["inclusion_divisions"], cfg["volume_coarse_size_m"], None, out / "meshes/base.npz")
    subsets, all_rows, grids = [], [], {}
    materials = (("normal", None), ("inclusion", inc))
    for kind, material in materials:
        tissue = SubsetContactFEM(volume, **{**base["fem"], "n_samples": 2, "seed": cfg["seed"]})
        for spacing in cfg["contact_subset_spacings_m"]:
            tag = f"contact_{kind}_{spacing*1000:g}mm"
            study = deepcopy(base); study["verification_contact_spacing_m"] = spacing
            tissue.contact_spacing_m = spacing
            folder = out / "cases" / tag
            row, _ = compute_case(study, volume, material, folder, tag, tissue=tissue)
            data = load_case(folder)
            # Replaying a disk cache may skip preparation. Only needed for the
            # diagnostic omitted-node gap, so prepare explicitly in that case.
            if not hasattr(tissue, "full_system"):
                actual_cfg = dict(study, inclusion=({"center_m": material.center.tolist(), "radius_m": material.radius,
                                 "stiffness_ratio": 10**material.logE/base["background_E_Pa"]} if material else None))
                tissue.reset(setup(actual_cfg)[1], mesh)
            system = tissue._prepare(vertex)
            full, keep = tissue.full_system, tissue.keep
            gaps = full.gap0[None]-data["depth_m"][:, None]+(full.compliance[:, keep] @ (data["contact_force_N"]/base["background_E_Pa"]).T).T
            cm, grid = contact_metrics(data, radius)
            row.update(study="contact_constraints", material=kind, value=spacing, **cm,
                       omitted_penetration_mm=float(max(0., -gaps.min())*1000), boundary_sha256=boundary_key)
            subsets.append(row); all_rows.append(row); grids[tag] = grid
            (out / "progress.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    # The same saved shell and field settings are used in every interior study.
    # A size FIELD is checked separately from actual embedded interior points.
    groups = {"volume_field": cfg["coarse_field_sizes_m"],
              "probe_volume": cfg["probe_volume_spacings_m"],
              "inclusion_grid": cfg["inclusion_division_levels"],
              "focused_surface": cfg["focused_surface_spacings_m"]}
    extras = {h: probe_volume_points(mesh, p, n, h, cfg["probe_volume_radius_m"], cfg["probe_volume_depth_m"])
              for h in set([*cfg["probe_volume_spacings_m"], cfg["focused_volume_spacing_m"]])}
    for group, values in groups.items():
        for value in values:
            div = value if group == "inclusion_grid" else cfg["inclusion_divisions"]
            coarse = value if group == "volume_field" else cfg["volume_coarse_size_m"]
            shell = refine_boundary(mesh.vertices, mesh.faces, p, value, cfg["focused_surface_radius_m"]) if group == "focused_surface" else boundary
            extra = (extras[value] if group == "probe_volume" else extras[cfg["focused_volume_spacing_m"]]
                     if group in ("inclusion_grid", "focused_surface") else None)
            vol, seconds = mesh_volume(mesh, p, working, shell, div, coarse, extra, out / "meshes" / f"{group}_{value:g}.npz")
            for kind, material in materials:
                tag = f"{group}_{value:g}_{kind}"
                study = deepcopy(base); study["fem"].update(inclusion_divisions=div, coarse_size_m=coarse)
                if group == "focused_surface":
                    study["fem"]["mesh_size_m"] = value
                row, _ = compute_case(study, vol, material, out / "cases" / tag, tag)
                data = load_case(out / "cases" / tag)
                cm, grid = contact_metrics(data, radius)
                row.update(study=group, material=kind, value=value, boundary_sha256=array_hash(*shell),
                           embedded_probe_points=0 if extra is None else len(extra), meshing_seconds=seconds,
                           omitted_penetration_mm=0., **cm)
                all_rows.append(row); grids[tag] = grid
            # Save progress after each geometry, even if a later case fails.
            (out / "progress.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    # Put dense/least-spacing result last and compare distributions on common bins.
    for group in ("contact_constraints", *groups):
        for kind, _ in materials:
            selected = [r for r in all_rows if r["study"] == group and r["material"] == kind]
            reference = selected[-1]
            for row in selected:
                row["force_relative_to_last"] = row["peak_force_N"]/reference["peak_force_N"]-1
                row["E_relative_to_last"] = row["E_app_Pa"]/reference["E_app_Pa"]-1
                row["footprint_total_variation"] = float(np.abs(grids[row["case"]]-grids[reference["case"]]).sum()/2)
    # Missing extras on contact rows are explicit blanks in the common CSV.
    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    save_table(out / "comparison.csv", [{k: r.get(k, "") for k in keys} for r in all_rows])
    for group in ("volume_field", "probe_volume", "inclusion_grid"):
        selected = [r for r in all_rows if r["study"] == group]
        if len({r["boundary_sha256"] for r in selected}) != 1 or len({r["candidate_coordinate_hash"] for r in selected}) != 1:
            raise RuntimeError(f"{group}: shell/contact coordinates changed in an interior-only study")
    if len({r["fixed_coordinate_hash"] for r in all_rows}) != 1:
        raise RuntimeError("Support coordinates changed across studies")
    excluded = json.loads((out / "excluded_cases.json").read_text(encoding="utf-8")) if (out / "excluded_cases.json").exists() else []
    summary = {"config": cfg, "rows": all_rows, "excluded_cases": excluded, "original_surface_sha256": array_hash(mesh.vertices, mesh.faces),
               "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("diagnose_contact.py", "organ_mesh.py", "organ_fem.py", "fem.py", "verify_organ.py")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(out / "footprints.npz", **grids)
    plot(out, summary, grids)
    from contact.contact_diagnosis_report import build_report
    build_report(out)
    print("Saved:", out.resolve(), flush=True)
    return summary


def plot(out, summary, grids):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [("contact_constraints", "Contact constraints [mm], 0=all"), ("volume_field", "Background target [mm]"),
              ("probe_volume", "Interior probe grid [mm]"), ("inclusion_grid", "Inclusion radius divisions"),
              ("focused_surface", "Local shell spacing [mm], radius=3 mm")]
    fig, axes = plt.subplots(2, len(groups), figsize=(19, 7), constrained_layout=True)
    for j, (group, xlabel) in enumerate(groups):
        for kind, label in (("normal", "Homogeneous"), ("inclusion", "Inclusion 5x")):
            selected = [r for r in summary["rows"] if r["study"] == group and r["material"] == kind]
            x = [r["value"]*(1 if group=="inclusion_grid" else 1000) for r in selected]
            for i, (metric, scale, ylabel) in enumerate((("peak_force_N",1000,"Force [mN]"),("E_app_Pa",.001,"Apparent E [kPa]"))):
                axes[i,j].plot(x,[r[metric]*scale for r in selected],"o-",label=label)
                axes[i,j].set(xlabel=xlabel,ylabel=ylabel);axes[i,j].grid(alpha=.25)
        axes[0,j].legend(fontsize=8)
    fig.suptitle("Separate contact constraints, interior resolution and focused contact refinement")
    fig.savefig(out / "separated_studies.png",dpi=150);plt.close(fig)
    selected = [r for r in summary["rows"] if r["study"]=="contact_constraints" and r["material"]=="inclusion"]
    fig,axes=plt.subplots(1,len(selected),figsize=(max(5,3*len(selected)),4),constrained_layout=True,squeeze=False)
    axes=axes[0]
    vmax=max(grids[r["case"]].max() for r in selected)*100
    for ax,r in zip(axes,selected):
        im=ax.imshow(grids[r["case"]].T*100,origin="lower",extent=(-5,5,-5,5),vmin=0,vmax=vmax,cmap="magma")
        ax.set(title=f"h={r['value']*1000:g} mm, {r['active_nodes']} active",xlabel="Probe x [mm]",ylabel="Probe y [mm]")
    fig.colorbar(im,ax=list(axes),label="Total force share per 1 mm bin [%]")
    fig.savefig(out / "contact_footprints.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/contact_mesh_diagnosis.yaml"))
    parser.add_argument("--out",type=Path,default=Path("results/contact_mesh_diagnosis"))
    args=parser.parse_args();run(yaml.safe_load(args.config.read_text(encoding="utf-8")),args.out)


if __name__=="__main__":
    main()
