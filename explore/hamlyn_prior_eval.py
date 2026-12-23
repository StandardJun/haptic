"""Hamlyn 복원 표면에서 사전 정보(또는 탐색 정책)만 바꿔 접촉 횟수별 Dice와 표면 강성 RMSE를 잰다.

실행(저장소 루트):
    python -m explore.hamlyn_prior_eval --out experiments/hamlyn_prior/rows.csv
    python -m explore.hamlyn_prior_eval --out experiments/hamlyn_prior/rows_grid.csv --conditions no_prior \\
        --policy '{"name": "grid_geodesic"}' --tag grid
장면: configs/hamlyn_prior_scenes.yaml (Hamlyn 14·19 표면, 병변 1개, 위치와 깊이를 바꾼 32개).
정답: 병변 위치(Dice)와 FEM으로 잰 표면 강성(RMSE, explore/fem_surface_truth.py 로 만든
    experiments/hamlyn_prior/surface_truth.npz). 정답은 평가에만 쓴다.
조건
    no_prior      장기 모름(segformer_prior flat)
    organ_known   장기를 정확히 앎(segformer_prior oracle). 장면의 배경 강성이 그 장기의 평균과 같아서
                  사전에 가장 유리한 경우다.
지도는 가설 하나(single_hypothesis)로 돌린다. --multi 를 주면 가설을 나눈 원래 설정으로 돌린다.
--policy 는 설정의 policy 를 통째로 바꾼다(JSON). --tag 는 결과의 policy 열에 적는 이름이다.
    설정의 정책(gp_straddle_budget)은 접촉 불가 꼭짓점을 만나면 예산을 쓰지 않고 다시 고른다. 그 기능이 없는
    정책은 표면 강성 정답에서 누를 수 있다고 확인된 꼭짓점만 후보로 받는다(Hamlyn 14: 169곳, Hamlyn 19: 105곳).
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

CONDITIONS = {
    "no_prior": {"name": "segformer_prior", "params": {"mode": "flat", "domain": "sim"}},
    "organ_known": {"name": "segformer_prior", "params": {"mode": "oracle", "domain": "sim"}},
}


def _job(args):
    config_path, case, condition, policy, tag, multi, apparent_ratio = args
    from contact.interactive_explore import SurfacePipelineSimulator
    from explore.metrics import dice
    from haptic import registry

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    sim = SurfacePipelineSimulator(config, {})
    try:
        settings = sim._surface_config(case)
        settings["prior"] = deepcopy(CONDITIONS[condition])
        if not multi:
            settings["mapper"]["params"]["single_hypothesis"] = True
        if apparent_ratio is not None:
            settings["reconstruction_apparent_ratio"] = float(apparent_ratio)
        preselect = False
        if policy is not None:
            settings["policy"] = deepcopy(policy)
            # 접촉 불가 꼭짓점을 건너뛰지 못하는 정책(grid_geodesic 등)은 누를 수 있는 곳만 후보로 준다.
            preselect = not callable(getattr(registry.build("policy", deepcopy(policy), seed=0), "reject_vertex", None))
            if preselect:
                settings["press"] = {**settings["press"], "retry_infeasible_contacts": False}
        episode = sim._episode(settings)
        if preselect:
            if episode.surface_truth is None:
                raise ValueError("이 정책은 surface_truth 가 있는 설정에서만 돌릴 수 있다(누를 수 있는 곳을 거기서 읽는다)")
            episode.region = replace(episode.region, allowed_vertices=episode.region.allowed_vertices
                                     & np.isfinite(episode.surface_truth))
            episode.policy.set_contact_region(episode.region)
        truth = episode.surface_truth  # 설정에 surface_truth 가 없으면 None: Dice만 잰다
        vertex_ids = np.arange(episode.mesh.n_vertices)
        measured = np.isfinite(truth) if truth is not None else np.zeros(len(vertex_ids), dtype=bool)
        rows = []

        def record(step, vertex):
            report = episode.report_map()
            predicted = report.p_abnormal > .5
            unpressed = measured & ~np.isin(vertex_ids, report.observed_vertices)
            error = report.mean_logE - truth if truth is not None else np.zeros(len(vertex_ids))
            rows.append({
                "case": case, "condition": condition, "policy": tag, "step": step, "vertex_id": vertex,
                "apparent_ratio": settings.get("reconstruction_apparent_ratio", ""),
                "n_hypotheses": len(episode.mapper.hyps), "n_gt_abnormal": int(episode.scene.gt_abnormal.sum()),
                "n_pred_abnormal": int(predicted.sum()), "dice": dice(predicted, episode.scene.gt_abnormal),
                "scene_background_logE": float(episode.scene.background_logE),
                "surface_rmse": float(np.sqrt(np.mean(error[measured] ** 2))) if measured.any() else "",
                "surface_rmse_unpressed": float(np.sqrt(np.mean(error[unpressed] ** 2))) if unpressed.any() else "",
                "background_logE": float(report.background_logE[0]),
            })

        record(0, "")
        for step in range(1, episode.budget + 1):
            result, _ = episode.next_contact(episode.budget - step + 1)
            record(step, int(result.command.vertex_id))
        return rows
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/hamlyn_prior_scenes.yaml")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--policy", type=json.loads, default=None)
    parser.add_argument("--tag", default="config")
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--apparent-ratio", type=float, default=None,
                        help="이상 판정 문턱(표면에서 보이는 강성비). 안 주면 설정의 값(1.102)")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cases = list(yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["surfaces"])
    jobs = [(args.config, case, condition, args.policy, args.tag, args.multi, args.apparent_ratio)
            for case in cases for condition in args.conditions]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(_job, jobs), 1):
            rows += result
            print(f"{index}/{len(jobs)} {result[0]['case']} {result[0]['condition']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
