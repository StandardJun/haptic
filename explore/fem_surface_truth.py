"""Measure a dense surface stiffness reference for the Hamlyn GUI with FEM."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from haptic.contracts import PressCommand
from haptic.errors import InfeasibleContactError


def _reference_key(episode, config):
    mesh, scene = episode.mesh, episode.scene
    metadata = {
        "version": 1,
        "tissue": config["tissue"],
        "estimator": config["estimator"],
        "depth": episode.max_depth_m,
        "force": episode.max_force_N,
        "background": scene.background_logE,
        "inclusions": [(inc.center.tolist(), inc.radius, inc.logE) for inc in scene.inclusions],
    }
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for values, dtype in ((mesh.vertices, "<f8"), (mesh.faces, "<i8"), (mesh.normals, "<f8"),
                          (episode.region.allowed_vertices, "?")):
        digest.update(np.asarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def load_surface_truth(path, episode, config):
    key = _reference_key(episode, config)
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive:
            raise ValueError(f"No matching surface stiffness measurements in {path}")
        truth = archive[key]
    finite = np.isfinite(truth)
    if (truth.shape != (episode.mesh.n_vertices,) or not finite.any()
            or np.any(np.isinf(truth)) or np.any(finite & ~episode.region.allowed_vertices)):
        raise ValueError(f"Invalid surface stiffness measurements in {path}")
    return truth


def _measure_chunk(config, case_names, vertices):
    from contact.interactive_explore import SurfacePipelineSimulator

    sim = SurfacePipelineSimulator(config, {})
    try:
        episodes = {}
        for name in case_names:
            settings = sim._surface_config(name)
            episode = sim._episode(settings)
            episodes[_reference_key(episode, settings)] = episode
        reference = next(iter(episodes.values())).head
        rows = {key: np.full(len(vertices), np.nan) for key in episodes}
        for i, vertex in enumerate(vertices):
            bias_by_limits = {}
            for key, episode in episodes.items():
                command = PressCommand(episode.scene.scene_id, int(vertex), episode.max_depth_m, episode.max_force_N)
                try:
                    result = episode.tissue.press(command)
                    limits = (float(result.depth_m[-1]), command.max_force_N)
                    if limits not in bias_by_limits:
                        baseline = reference.tissue.press(PressCommand(reference.reference.scene_id, int(vertex), *limits))
                        bias_by_limits[limits] = reference.estimator(baseline).logE_hat - reference.reference.background_logE
                except InfeasibleContactError:
                    continue
                rows[key][i] = episode.estimator(result).logE_hat - bias_by_limits[limits]
        return vertices, rows
    finally:
        sim.close()


def generate_surface_truth(config, workers):
    from contact.interactive_explore import SurfacePipelineSimulator

    config = {**config, "base": {key: value for key, value in config["base"].items() if key != "surface_truth"}}
    groups = {}
    truth = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sim = SurfacePipelineSimulator(config, {})
        try:
            for name in sim.surfaces:
                settings = sim._surface_config(name)
                episode = sim._episode(settings)
                key = _reference_key(episode, settings)
                truth[key] = np.full(episode.mesh.n_vertices, np.nan)
                reference_settings = {name: settings[name] for name in ("mesh", "tissue", "estimator")}
                group = (json.dumps(reference_settings, sort_keys=True),
                         tuple(np.flatnonzero(episode.region.allowed_vertices)))
                groups.setdefault(group, []).append(name)
        finally:
            sim.close()
        jobs = [
            pool.submit(_measure_chunk, config, names, chunk)
            for (_, vertices), names in groups.items()
            for chunk in np.array_split(vertices, max(1, (len(vertices) + 11) // 12))
        ]
        for index, job in enumerate(as_completed(jobs), 1):
            vertices, measurements = job.result()
            for key, values in measurements.items():
                truth[key][vertices] = values
            print(f"Measured {index}/{len(jobs)} FEM batches", flush=True)
    return truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/contact_surfaces.yaml", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    truth = generate_surface_truth(config, args.workers)
    for values in truth.values():
        n_measurable = np.isfinite(values).sum()
        if not n_measurable:
            raise ValueError("A scene has no measurable surface stiffness")
        print(f"{n_measurable}/{len(values)} measurable vertices")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **truth)


if __name__ == "__main__":
    main()
