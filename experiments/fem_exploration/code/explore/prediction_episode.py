"""Prediction-only evaluation over the unchanged raw policy/mapper trajectory.

Decision trace is read before the real contact and never fed back to the policy.
Equivalence is tested against the unmodified runner.
"""
from __future__ import annotations

import copy
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from haptic.contracts import PressCommand
from explore.metrics import evaluate

CSV_FIELDS = [
    "scene_id", "organ", "n_inclusions", "step", "vertex_id", "logE_hat", "obs_sd_logE",
    "dice", "detected", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive", "auroc", "n_pred_abnormal", "n_gt_abnormal",
    "felt_rmse", "felt_dice", "sd_coverage", "n_felt_abnormal",
]


def run_rows(config: dict, felt: dict | None = None, decision_trace: list | None = None, frame_callback=None) -> list[dict]:
    """모든 장면을 돌려 (장면, 스텝)별 행을 돌려준다. 파일은 쓰지 않는다.

    felt: {scene_id: 느껴지는 강성 지도 (N,)}(explore/dataset.py). 주면 지도 일치 지표(felt_*)도 계산한다.
    """
    if config.get("contact_region") is not None:
        raise ValueError(
            "This legacy full-surface runner does not support contact_region constraints; "
            "use a region-aware adapter before selecting or pressing contacts."
        )
    seed = int(config["seed"])
    scene_seed = int(config.get("scene_seed", seed))
    budget = int(config["budget"])
    check = bool(config.get("validate", True))
    press_cfg = config.get("press", {})

    mesh = registry.build("mesh", config["mesh"])
    perception = registry.build("prior", config["prior"], seed=seed)
    scene_gen = registry.build("scenes", config["scenes"])
    tissue = registry.build("tissue", config["tissue"], seed=seed)
    estimator = registry.build("estimator", config["estimator"])
    mapper = registry.build("mapper", config["mapper"])
    policy = registry.build("policy", config["policy"], seed=seed)
    head = None
    if config.get("prediction_head"):
        from explore.anomaly_head import LearnedAnomalyHead
        head = LearnedAnomalyHead(config["prediction_head"], mesh)

    if check:
        mesh.validate()
    scenes = scene_gen.generate(mesh, perception.table(), int(config["n_scenes"]), scene_seed)

    def evaluate_frame(raw_map, prior, scene, ev, step):
        # Collector sees raw public features; labels are accessible only to its
        # offline callback, never to the head or physical policy.
        if frame_callback is not None:
            frame_callback(raw_map, mesh, prior, scene, step)
        evaluated = raw_map
        if head is not None and raw_map.n_obs > 10 and float(np.max(raw_map.p_abnormal)) > .5:
            # A prediction implementation cannot mutate the map/prior that will
            # drive the next physical choice, even if it mistakenly writes input.
            evaluated = head.predict_map(copy.deepcopy(raw_map), copy.deepcopy(prior))
            evaluated.validate(mesh.n_vertices)
            if (evaluated.mesh_id != raw_map.mesh_id or evaluated.n_obs != raw_map.n_obs or
                    evaluated.observed_vertices != raw_map.observed_vertices or
                    evaluated.background_logE != raw_map.background_logE or
                    not np.array_equal(evaluated.mean_logE, raw_map.mean_logE) or
                    not np.array_equal(evaluated.sd_logE, raw_map.sd_logE)):
                raise ValueError("Prediction head changed a non-probability map field")
        return evaluate(evaluated, scene, **ev)

    rows = []
    for scene in scenes:
        prior = perception.for_scene(scene)
        if check:
            scene.validate(mesh.n_vertices)
            prior.validate()
        tissue.reset(scene, mesh)
        smap = mapper.reset(mesh, prior)
        policy.reset(mesh, prior)
        base = {"scene_id": scene.scene_id, "organ": scene.organ, "n_inclusions": len(scene.inclusions)}
        ev = {"felt_logE": felt[scene.scene_id], "abnormal_ratio": prior.abnormal_ratio} if felt is not None else {}
        rows.append({**base, "step": 0, "vertex_id": "", "logE_hat": "", "obs_sd_logE": "", **evaluate_frame(smap, prior, scene, ev, 0)})

        for step in range(1, budget + 1):
            v = policy.select(smap, mesh, prior, budget - step + 1)
            if decision_trace is not None and hasattr(policy, "last_decision"):
                decision_trace.append({"scene_id": scene.scene_id, "step": step,
                                       **copy.deepcopy(policy.last_decision)})
            cmd = PressCommand(
                scene_id=scene.scene_id,
                vertex_id=int(v),
                max_depth_m=float(press_cfg.get("max_depth_m", 0.004)),
                max_force_N=float(press_cfg.get("max_force_N", 1.0)),
            )
            result = tissue.press(cmd)
            obs = estimator(result)
            smap = mapper.update(obs)
            if check:
                cmd.validate(mesh.n_vertices)
                result.validate()
                obs.validate()
                smap.validate(mesh.n_vertices)
            rows.append({**base, "step": step, "vertex_id": v, "logE_hat": obs.logE_hat, "obs_sd_logE": obs.sd_logE, **evaluate_frame(smap, prior, scene, ev, step)})
    return rows

