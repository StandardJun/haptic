"""Paired contact experiments on the original AMOS meshes exported by validate_rgb_surface."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import yaml

from explore.dataset import felt_map
from explore.metrics import evaluate
from explore.regions import NoContactCandidate, load_contact_region
from haptic import registry
from haptic.contracts import PressCommand
from perception.diagnose_liver_rgb import write_csv
from perception.dsad_data import LABELS
from perception.render_organ_rgb import load_mesh
from perception.report_organ_detector import read_csv
from perception.train_vision import write_json
from perception.validate_rgb_surface import OUT, ROOT
from perception.vision_cache import sha256


def episode(mesh, scene, prior, region, mapper, estimator, tissue, config, felt):
    """Policy consumes only its assigned region, prior, map and remaining budget."""
    prior.validate()
    policy = registry.build("policy", config["policy"], seed=config["seed"])
    policy.set_contact_region(region)
    policy.reset(mesh, prior)
    tissue.reset(scene, mesh)
    smap = mapper.reset(mesh, prior)
    contacts = []
    termination = "budget_complete"
    for step in range(config["budget"]):
        try:
            vertex = int(policy.select(smap, mesh, prior, config["budget"] - step))
        except NoContactCandidate as exc:
            termination = exc.reason
            break
        if not 0 <= vertex < mesh.n_vertices or not region.allowed_vertices[vertex] or vertex in contacts:
            raise ValueError("Invalid constrained policy selection")
        command = PressCommand(scene.scene_id, vertex, **config["press"])
        command.validate(mesh.n_vertices)
        result = tissue.press(command)
        result.validate()
        if not result.contact_ok:
            raise ValueError("Surrogate press failed")
        observation = estimator(result)
        observation.validate()
        smap = mapper.update(observation)
        contacts.append(vertex)
    smap.validate(mesh.n_vertices)
    scores = evaluate(smap, scene, felt_logE=felt, abnormal_ratio=prior.abnormal_ratio)
    return contacts, termination, scores


def run(out):
    cfg = yaml.safe_load(Path("configs/perception_region.yaml").read_text(encoding="utf-8"))
    source = out / "surfaces.csv"
    frames = read_csv(source)
    protocol = json.loads((out / "projection_config.json").read_text())
    manifest = ROOT / "manifest.json"
    if protocol["manifest_sha256"] != sha256(manifest) or protocol["test_accessed"]:
        raise ValueError("Rendered validation provenance differs")
    expected = {r["sample"] for r in json.loads(manifest.read_text())["rows"] if r["split"] == "validation"}
    if len(frames) != len(expected) or {r["sample"] for r in frames} != expected:
        raise ValueError("Incomplete surface projection")
    by_mesh = defaultdict(list)
    for row in frames:
        by_mesh[row["mesh"]].append(row)
    table = registry.build("prior", cfg["prior"]).table()
    arms = ("gt_mask_gt_prior", "auto_mask_gt_prior", "auto_mask_rgb_prior")
    write_json(out / "contact_config.json", {
        **{k: cfg[k] for k in ("seed", "scene_seed", "policy", "tissue", "estimator", "mapper", "press", "budget", "prior")},
        "arms": arms, "surfaces_sha256": sha256(source), "scene_order": sorted(by_mesh),
        "scenes": cfg["scenes"], "scene_rule": "one scene per sorted original mesh, constrained to its label; stomach uses other",
        "truth": "same scene, seed and sensor reset for all views and arms; score against GT visible region",
        "prior_source": table.source, "mu_logE": table.mu_logE, "sd_logE": table.sd_logE,
        "full_model_prior": "four fused RGB probabilities; uniform with empty region on missing detection",
        "felt_reference": "all original vertices, noiseless surrogate and Hertz LS per explore.dataset.felt_map",
    })
    tissue = registry.build("tissue", cfg["tissue"], seed=cfg["seed"])
    noiseless = registry.build("tissue", cfg["tissue"], noise_rel=0., noise_abs_N=0., seed=cfg["seed"])
    estimator = registry.build("estimator", cfg["estimator"])
    rows = []
    for i, (path, views) in enumerate(sorted(by_mesh.items())):
        mesh = load_mesh(ROOT / path)
        mesh.validate()
        label = views[0]["label"]
        if any(v["label"] != label for v in views):
            raise ValueError("Inconsistent organ identity on a shared mesh")
        params = dict(cfg["scenes"].get("params", {}))
        params.update(organs=(label,), scene_id_start=params.get("scene_id_start", 0) + i)
        generator = registry.build("scenes", {"name": cfg["scenes"]["name"], "params": params})
        scene, = generator.generate(mesh, table, 1, cfg["scene_seed"])
        scene.validate(mesh.n_vertices)
        felt = felt_map(noiseless, estimator, mesh, scene, cfg["press"]["max_depth_m"])
        mapper = registry.build("mapper", cfg["mapper"])
        truth_prior = replace(table, organ_probs={k: float(k == label) for k in LABELS})
        for v in views:
            gt = load_contact_region(out / v["gt_region"], mesh)
            auto = load_contact_region(out / v["auto_region"], mesh)
            model_prior = replace(table, organ_probs={k: float(v["p_" + k]) for k in LABELS})
            for arm, region, prior in zip(arms, (gt, auto, auto), (truth_prior, truth_prior, model_prior), strict=True):
                ids, stop, scores = episode(mesh, scene, prior, region, mapper, estimator, tissue, cfg, felt)
                outside = int(np.count_nonzero(~gt.allowed_vertices[np.asarray(ids, dtype=int)]))
                rows.append({
                    "sample": v["sample"], "subject": v["subject"], "organ": v["organ"], "true_label": label,
                    "rgb_label": v["predicted_label"], "scene_id": scene.scene_id, "inclusions": len(scene.inclusions),
                    "arm": arm, "candidate_vertices": int(region.allowed_vertices.sum()), "contacts": len(ids),
                    "outside_gt": outside, "stop": stop, "whole_mesh_logE_rmse": scores["logE_rmse"],
                    "whole_mesh_felt_rmse": scores["felt_rmse"], "vertex_ids": json.dumps(ids),
                })
        print(f"Completed {i + 1}/{len(by_mesh)} meshes ({len(rows)} episodes)", flush=True)
    write_csv(out / "episodes.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
