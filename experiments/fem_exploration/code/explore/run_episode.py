"""에피소드 루프.

reset → 예산만큼 [select → press → estimate_local → update] → 평가.
구현은 설정 파일의 이름으로만 고른다(haptic/registry.py). 특정 구현을 직접 import하지 않는다.

실행: python -m explore.run_episode --config configs/smoke.yaml
결과: results/<name>/metrics.csv(스텝별), config.yaml(사용한 설정), summary.json(마지막 스텝 평균)

설정의 seed는 조직 잡음·정책·분류기 샘플링에 쓰인다. 장면은 scene_seed로 만든다(없으면 seed와 같다).
같은 장면을 여러 시드로 돌리려면 scene_seed를 고정하고 seed만 바꾼다.
"""

from __future__ import annotations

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


def run_rows(config: dict, felt: dict | None = None) -> list[dict]:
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

    if check:
        mesh.validate()
    scenes = scene_gen.generate(mesh, perception.table(), int(config["n_scenes"]), scene_seed)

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
        rows.append({**base, "step": 0, "vertex_id": "", "logE_hat": "", "obs_sd_logE": "", **evaluate(smap, scene, **ev)})

        for step in range(1, budget + 1):
            v = policy.select(smap, mesh, prior, budget - step + 1)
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
            rows.append({**base, "step": step, "vertex_id": v, "logE_hat": obs.logE_hat, "obs_sd_logE": obs.sd_logE, **evaluate(smap, scene, **ev)})
    return rows


def run(config: dict, out_dir: Path | None = None) -> Path:
    rows = run_rows(config)
    budget = int(config["budget"])
    out_dir = Path(out_dir or Path(config.get("output_root", "results")) / config["name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

    final = [r for r in rows if r["step"] == budget]

    def mean_of(key):
        vals = [r[key] for r in final if not (isinstance(r[key], float) and math.isnan(r[key]))]
        return float(np.mean(vals)) if vals else None

    summary = {
        "name": config["name"],
        "n_scenes": len(final),
        "budget": budget,
        "final_step_mean": {k: mean_of(k) for k in ("dice", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive")},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="결과 폴더(기본: results/<name>)")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        config = yaml.safe_load(f)
    out = run(config, Path(args.out) if args.out else None)
    print(f"결과: {out}")
    print(json.dumps(json.load(open(out / "summary.json")), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
