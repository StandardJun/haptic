"""B 분석: 탐지 가능성 상한. 모든 꼭짓점을 잡음 없이 눌렀을 때 "배경의 k배 초과"로 판정하면 Dice가 얼마인가.

지도 모델과 정책이 아무리 좋아도 이 값을 넘기 어렵다. 깊은 내포물은 겉보기 강성이 k배에 못 미치기 때문이다.
조직 백엔드(서로게이트 계수, 나중에는 FEM)가 바뀌면 다시 잰다.

실행: python -m contact.detectability --config configs/baseline.yaml [--depth-scales 2 4 8]
"""

from __future__ import annotations

import argparse

import numpy as np
import yaml

from haptic import registry
from haptic.contracts import PressCommand


def ceiling(cfg: dict, tissue_params: dict) -> dict:
    b = cfg["base"]
    mesh = registry.build("mesh", b["mesh"])
    table = registry.build("prior", cfg["priors"][0]["override"]["prior"], seed=0).table()
    scenes = registry.build("scenes", b["scenes"]).generate(mesh, table, int(b["n_scenes"]), cfg["scene_seed"])
    spec = {"name": b["tissue"]["name"], "params": {**(b["tissue"].get("params") or {}), "noise_rel": 0.0, "noise_abs_N": 0.0, **tissue_params}}
    tissue = registry.build("tissue", spec)
    est = registry.build("estimator", b["estimator"])
    log_k = np.log10(table.abnormal_ratio)
    dice, frac, any_hit = [], [], []
    for s in scenes:
        if not s.gt_abnormal.any():
            continue
        tissue.reset(s, mesh)
        app = np.array([est(tissue.press(PressCommand(s.scene_id, v, b["press"]["max_depth_m"], 1e9))).logE_hat for v in range(mesh.n_vertices)])
        pred = (app - s.background_logE) > log_k
        dice.append(2 * (pred & s.gt_abnormal).sum() / (pred.sum() + s.gt_abnormal.sum()))
        frac.append((pred & s.gt_abnormal).sum() / s.gt_abnormal.sum())
        any_hit.append(pred.any())
    return {"dice_ceiling": float(np.mean(dice)), "abnormal_vertices_felt": float(np.mean(frac)),
            "scenes_with_any_felt": float(np.mean(any_hit)), "n_abnormal_scenes": len(dice)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--depth-scales", type=float, nargs="*", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    for params in ([{"depth_scale": d} for d in args.depth_scales] if args.depth_scales else [{}]):
        r = ceiling(cfg, params)
        print(f"{params or '기본값'}: Dice 상한 {r['dice_ceiling']:.3f}, 이상 꼭짓점 중 k배 넘게 느껴지는 비율 {r['abnormal_vertices_felt']:.3f}, "
              f"한 곳이라도 느껴지는 장면 {r['scenes_with_any_felt']:.3f} (이상 장면 {r['n_abnormal_scenes']}개)")


if __name__ == "__main__":
    main()
