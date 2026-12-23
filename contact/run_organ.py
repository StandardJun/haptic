"""A NPZ -> closed-volume FEM -> PressResult -> Hertz observation -> replay.

This B-owned entry point consumes A's files; importing the ML environment or
changes to the other modules are unnecessary. All mechanics stay in SI coordinates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import webbrowser
from importlib.metadata import version

import numpy as np
import yaml

from contact.organ_mesh import load_organ_mesh
from contact.organ_fem import OrganFEMTissue
from contact.mock import HertzLSEstimator, ray_hits_inclusion
from haptic.contracts import Inclusion, PressCommand, Scene


def signature(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for file in [Path(config["mesh_path"]), *[Path(__file__).with_name(n) for n in ("fem.py", "organ_fem.py", "organ_mesh.py", "run_organ.py")]]:
        digest.update(file.read_bytes())
    if config.get("prior_path"):
        digest.update(Path(config["prior_path"]).read_bytes())
    if config.get("region_path"):
        digest.update(Path(config["region_path"]).read_bytes())
    return digest.hexdigest()


def setup(config):
    mesh = load_organ_mesh(config["mesh_path"])
    candidates = np.arange(mesh.n_vertices)
    if config.get("region_path"):
        # A's projected region identifies this exact full mesh, never a crop.
        with np.load(config["region_path"], allow_pickle=False) as region:
            required = {"mesh_id", "vertex_id", "vertices", "faces", "normals", "allowed_vertices"}
            if required-set(region.files):
                raise ValueError("A contact region is missing mesh registration arrays")
            if str(region["mesh_id"].item()) != mesh.mesh_id or not np.array_equal(region["vertex_id"], np.arange(mesh.n_vertices)):
                raise ValueError("A contact region mesh_id or original vertex order mismatch")
            for key in ("vertices", "faces", "normals"):
                if not np.array_equal(region[key], getattr(mesh, key)):
                    raise ValueError(f"A contact region {key} mismatch")
            allowed = region["allowed_vertices"]
            if allowed.dtype != np.bool_ or allowed.shape != (mesh.n_vertices,):
                raise ValueError("allowed_vertices must be a bool mask over the original mesh")
            candidates = np.flatnonzero(allowed)
        if not len(candidates):
            raise ValueError("no_valid_contact: A's region is empty; no unrestricted fallback")
    vertex = config.get("vertex_id")
    if vertex is None:
        vertex = int(candidates[np.argmax(mesh.vertices[candidates, 2])])
    if int(vertex) != vertex or vertex not in candidates:
        raise ValueError("Requested original vertex_id is not an allowed mesh vertex")
    vertex = int(vertex)
    E = config.get("background_E_Pa")
    if E is None:
        if not config.get("prior_path"):
            raise ValueError("Supply background_E_Pa or A's prior_path")
        table = yaml.safe_load(Path(config["prior_path"]).read_text(encoding="utf-8"))
        E = 10**float(table["organs"][config["organ"]]["mu_logE"])
    if not np.isfinite(E) or E <= 0:
        raise ValueError("background_E_Pa must be finite and positive")
    inclusions = []
    inc = config.get("inclusion")
    if inc:
        anchor = int(inc.get("anchor_vertex_id", np.argmax(mesh.vertices[:, 2])))
        if not 0 <= anchor < mesh.n_vertices:
            raise ValueError("Inclusion anchor_vertex_id is outside the original mesh")
        center = (np.asarray(inc["center_m"], dtype=float) if "center_m" in inc else
                  mesh.vertices[anchor]-mesh.normals[anchor]*(inc["surface_depth_m"]+inc["radius_m"]))
        inclusions = [Inclusion(center, inc["radius_m"], float(np.log10(E*inc["stiffness_ratio"])))]
    logE = float(np.log10(E))
    gt = np.zeros(mesh.n_vertices, dtype=bool)
    labels = np.full(mesh.n_vertices, logE)
    for inclusion in inclusions:
        hit = ray_hits_inclusion(mesh, inclusion, .025)
        gt |= hit
        labels[hit] = np.maximum(labels[hit], inclusion.logE)
    scene = Scene(0, config["organ"], logE, inclusions, gt, labels, config["seed"], mesh.mesh_id)
    scene.validate(mesh.n_vertices)
    return mesh, scene, vertex


def build_press_tissue(config):
    return OrganFEMTissue(**{**config["fem"], **config.get("contact_probe", {}),
                            "n_samples": 2, "seed": config["seed"]})


class FixedOrganSceneGenerator:
    """Reuse a single FEM scene, including its material and inclusion placement."""

    def __init__(self, config_path):
        self.config_path = Path(config_path)

    def generate(self, mesh, _table, n, _seed):
        if n != 1:
            raise ValueError("fixed_organ requires n_scenes: 1")
        config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        source_mesh, scene, _ = setup(config)
        if mesh.mesh_id != source_mesh.mesh_id or any(
            not np.array_equal(getattr(mesh, name), getattr(source_mesh, name))
            for name in ("vertices", "faces", "normals")
        ):
            raise ValueError("The episode mesh does not match the fixed organ scene")
        return [scene]


def run(config, folder, rerun=False, *, tissue=None, on_progress=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    key = signature(config)
    archive = folder / "states.npz"
    if archive.exists() and not rerun:
        with np.load(archive, allow_pickle=False) as stored:
            cached = dict(stored)
        if json.loads(str(cached["metadata"]))["fingerprint"] == key:
            print(f"Replaying {archive}", flush=True)
            if on_progress:
                on_progress(len(cached["depth_m"])-1, len(cached["depth_m"])-1)
            return cached
    frames = int(config["frames"])
    if frames < 3:
        raise ValueError("frames must be >= 3")
    mesh, scene, vertex = setup(config)
    if tissue is None:
        tissue = build_press_tissue(config)
    tissue.reset(scene, mesh)
    displacements, contacts = [], []
    started = time.perf_counter()
    if on_progress:
        on_progress(0, frames - 1)

    def record_sample(index, depth, force, state):
        displacements.append(state["displacement_m"])
        contacts.append(state["contact_force_N"])
        print(f"Original vertex {vertex}: {depth*1000:.3f} mm -> {force*1000:.4f} mN", flush=True)
        if on_progress:
            on_progress(index, frames - 1)

    command = PressCommand(scene.scene_id, vertex, config["max_depth_m"], config["max_force_N"])
    curve = tissue.press(command, n_samples=frames, on_sample=record_sample)
    state = tissue.last_solution
    observation = HertzLSEstimator()(curve)
    observation.validate()
    resolved = {**config, "background_E_Pa": tissue.background_E, "vertex_id": vertex, "view_kind": "organ"}
    metadata = {"config": resolved, "fingerprint": key, "solve_seconds": time.perf_counter()-started,
                "probe_radius_m": curve.probe_radius_m,
                "mesh_sha256": hashlib.sha256(Path(config["mesh_path"]).read_bytes()).hexdigest(),
                "runtime": {package: version(package) for package in ("numpy", "scipy", "scikit-fem", "gmsh")},
                "diagnostics": tissue.diagnostics, "observation": observation.__dict__}
    if config.get("prior_path"):
        metadata["prior_sha256"] = hashlib.sha256(Path(config["prior_path"]).read_bytes()).hexdigest()
    data = {**state, "depth_m": curve.depth_m, "force_N": curve.force_N,
            "displacement_m": np.stack([np.zeros_like(displacements[0]), *displacements]),
            "contact_force_N": np.stack([np.zeros_like(contacts[0]), *contacts]),
            "inclusion_centers_m": np.array([i.center for i in scene.inclusions]).reshape(-1, 3),
            "gt_abnormal": scene.gt_abnormal, "gt_logE": scene.gt_logE,
            "metadata": np.array(json.dumps(metadata))}
    np.savez_compressed(archive, **data)
    (folder / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    (folder / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.savetxt(folder / "curve.csv", np.column_stack((curve.depth_m, curve.force_N)),
               delimiter=",", header="depth_m,force_N", comments="")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/contact_organ.yaml"))
    parser.add_argument("--mesh", type=Path, help="Override with another A-format NPZ")
    parser.add_argument("--vertex", type=int, help="Original surface vertex ID selected by D")
    parser.add_argument("--region", type=Path, help="A's projected allowed-vertices NPZ")
    parser.add_argument("--out", type=Path, default=Path("results/contact_organ"))
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--html", action="store_true")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for arg, key in ((args.mesh, "mesh_path"), (args.vertex, "vertex_id"), (args.region, "region_path")):
        if arg is not None:
            config[key] = str(arg) if isinstance(arg, Path) else arg
    data = run(config, args.out, args.rerun)
    from contact.view_organ import export
    export(data, args.out, html=args.html or args.open, gif=args.gif)
    print(f"Saved to {args.out.resolve()}", flush=True)
    if args.open:
        webbrowser.open((args.out / "fem_view.html").resolve().as_uri())


if __name__ == "__main__":
    main()
