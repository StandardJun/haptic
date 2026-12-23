"""Create same-site healthy FEM force references for the surface D head."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import yaml

from contact.geometry_calibration import REFERENCE_LOGE, mesh_sha256
from explore.regions import load_contact_region
from explore.surface_curve_head import REFERENCE_SCHEMA
from haptic import registry
from haptic.contracts import PressCommand, Scene
from haptic.errors import InfeasibleContactError


def _measure(config, vertices):
    mesh = registry.build("mesh", config["mesh"])
    tissue = registry.build("tissue", config["tissue"], seed=int(config.get("seed", 0)))
    scene = Scene(
        0, "other", REFERENCE_LOGE, [], np.zeros(mesh.n_vertices, dtype=bool),
        np.full(mesh.n_vertices, REFERENCE_LOGE), 0, mesh.mesh_id,
    )
    tissue.reset(scene, mesh)
    press = config.get("press", {})
    rows, excluded = {}, {}
    for vertex in vertices:
        command = PressCommand(
            scene.scene_id, vertex, float(press.get("max_depth_m", 0.004)),
            float(press.get("max_force_N", 1.0)),
        )
        try:
            result = tissue.press(command)
            result.validate()
            if (not result.contact_ok or result.force_N[-1] <= 0
                    or not np.isclose(result.depth_m[-1], command.max_depth_m, rtol=1e-6, atol=1e-12)):
                raise InfeasibleContactError("Normal press did not reach the target depth")
        except InfeasibleContactError as exc:
            excluded[str(vertex)] = str(exc)
            continue
        rows[str(vertex)] = {
            "depth_m": result.depth_m.tolist(),
            "force_N": result.force_N.tolist(),
            "probe_radius_m": result.probe_radius_m,
            "poisson_ratio": result.poisson_ratio,
            "backend": result.backend,
        }
    return rows, excluded


def build_reference(config, out_path, region_out=None, workers=1):
    mesh = registry.build("mesh", config["mesh"])
    configured_region = load_contact_region(config["contact_region"], mesh)
    sites = np.flatnonzero(configured_region.allowed_vertices).tolist()
    if not sites:
        raise ValueError("The configured contact region has no candidate vertices")
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        parts = [_measure(config, sites)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = [sites[i::workers] for i in range(min(len(sites), workers))]
            parts = list(pool.map(_measure, [config]*len(chunks), chunks))
    curves = {key: value for rows, _ in parts for key, value in rows.items()}
    excluded = {key: value for _, rejected in parts for key, value in rejected.items()}
    if not curves:
        raise RuntimeError("No successful normal reference curves")
    if excluded and region_out is None:
        raise ValueError("Some normal presses failed; provide --region-out for the reduced contact region")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "schema": REFERENCE_SCHEMA,
        "mesh_sha256": mesh_sha256(mesh),
        "reference_logE": REFERENCE_LOGE,
        "curves": curves,
        "excluded": excluded,
    }, indent=2, allow_nan=False), encoding="utf-8")
    if region_out is not None:
        allowed = np.zeros(mesh.n_vertices, dtype=bool)
        allowed[list(map(int, curves))] = True
        np.savez_compressed(region_out, mesh_id=np.array(mesh.mesh_id), vertices=mesh.vertices,
                            faces=mesh.faces, normals=mesh.normals,
                            vertex_id=np.arange(mesh.n_vertices), allowed_vertices=allowed)
    return len(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--region-out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    count = build_reference(cfg, args.out, args.region_out, args.workers)
    print(f"Saved {count} normal force curves to {args.out}")


if __name__ == "__main__":
    main()
