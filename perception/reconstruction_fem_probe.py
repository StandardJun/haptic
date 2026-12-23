"""Experiment worker executed from the pinned B source tree."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import yaml


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


def run(request_path, output_path):
    from contact.mock import HertzLSEstimator
    from contact.organ_fem import OrganFEMTissue
    from contact.run_organ import setup
    from haptic.contracts import PressCommand

    jobs = json.loads(request_path.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    class Probe(OrganFEMTissue):
        def _volume_mesh(self, vertex):
            if self.volume is None:
                self.volume = super()._volume_mesh(vertex)
            return self.volume

        def _assemble_system(self, m, points, Q, p, top_facets, base_facets, start, key):
            # P1 displacements lie at mesh nodes. Reproduce B's exact candidate gap
            # calculation before its zero-indentation guard, even for a failed solve.
            nodes = np.unique(m.facets[:, top_facets])
            xyz = m.p[:, nodes]
            radial2 = np.sum(xyz[:2] ** 2, axis=0)
            under = radial2 < self.probe_radius_m ** 2 * (1 - 1e-12)
            xyz, radial2, nodes = xyz[:, under], radial2[under], nodes[under]
            gap = self.probe_radius_m - np.sqrt(self.probe_radius_m ** 2 - radial2) - xyz[2]
            self.geometry = dict(candidate_world_m=points[:, nodes].T, candidate_local_m=xyz.T,
                                 gap0_m=gap, fixed_world_m=points[:, np.unique(m.facets[:, base_facets])].T,
                                 probe_origin_m=p, probe_axis=Q[:, 2])
            return super()._assemble_system(m, points, Q, p, top_facets, base_facets, start, key)

    grids = {}
    rows = []
    for spec in jobs:
        name = spec["case"]
        config = yaml.safe_load(Path(spec["config"]).read_text(encoding="utf-8"))
        mesh, scene, vertex = setup(config)
        probe = Probe(**config["fem"], seed=config["seed"], n_samples=config["frames"])
        probe.reset(scene, mesh)
        direction = np.asarray(spec.get("axis", mesh.normals[vertex]), dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
            raise ValueError(f"{name}: invalid axis")
        direction = direction / np.linalg.norm(direction)
        if np.dot(direction, mesh.normals[vertex]) <= 0:
            raise ValueError(f"{name}: inward axis")
        normals = mesh.normals.copy()
        normals[vertex] = direction
        # Only the axis supplied to B's solver changes. The loaded shell passed its
        # original validation and the world tetrahedra below are identical across axes.
        probe.mesh = replace(mesh, normals=normals)
        grid_key = (config["mesh_path"], vertex)
        if spec.get("volume"):
            with np.load(spec["volume"], allow_pickle=False) as cached:
                volume = cached["vertices_m"].T, cached["tetrahedra"].T, cached["surface_to_volume_vertex"]
            if not np.array_equal(volume[0].T[volume[2]], mesh.vertices):
                raise ValueError(f"{name}: archived grid does not match original shell")
            grids[grid_key] = volume
        probe.volume = grids.get(grid_key)
        probe.geometry = {}
        row = {"case": name, "vertex": vertex, "axis": direction.tolist(), "status": "failed"}
        folder = output_path.parent / name
        folder.mkdir(exist_ok=True)
        try:
            result = probe.press(PressCommand(scene.scene_id, vertex, config["max_depth_m"], config["max_force_N"]))
            observation = HertzLSEstimator()(result)
            np.savetxt(folder / "curve.csv", np.column_stack((result.depth_m, result.force_N)),
                       delimiter=",", header="depth_m,force_N", comments="")
            row.update(status="ok", final_depth_mm=float(result.depth_m[-1] * 1000),
                       final_force_mN=float(result.force_N[-1] * 1000),
                       apparent_E_kPa=10**observation.logE_hat / 1000,
                       active_nodes=probe.diagnostics["contact_nodes"])
        except ValueError as exc:
            row["failure"] = str(exc)
            (folder / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        if probe.volume is not None:
            grids[grid_key] = probe.volume
            row["volume_fingerprint"] = fingerprint(*probe.volume)
        if probe.geometry:
            np.savez_compressed(folder / "contact_geometry.npz", **probe.geometry)
            gap = probe.geometry["gap0_m"]
            row.update(candidate_nodes=len(gap), min_gap_mm=float(gap.min() * 1000) if len(gap) else None,
                       overlapping_nodes=int((gap < -1e-9).sum()),
                       fixed_points_fingerprint=fingerprint(np.unique(probe.geometry["fixed_world_m"], axis=0)))
            if len(gap):
                worst = int(np.argmin(gap))
                row["worst_node_world_m"] = probe.geometry["candidate_world_m"][worst].tolist()
                row["worst_node_offset_mm"] = float(np.linalg.norm(
                    probe.geometry["candidate_local_m"][worst]) * 1000)
        rows.append(row)
        output_path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{name}: {row['status']} {row.get('final_force_mN', row.get('failure', ''))}", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
