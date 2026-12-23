"""Hamlyn 복원 표면의 최종 평가: 사전 조건 세 가지, 병변 없는 장면, 여러 이상 판정 문턱, 단순 보간 비교.

실행(저장소 루트):
    python -m explore.hamlyn_final_eval --truth                     # 표면 강성 정답 파일을 만든다(FEM 없음)
    python -m explore.hamlyn_final_eval --config configs/hamlyn_final_threshold.yaml --out experiments/hamlyn_final/threshold
    python -m explore.hamlyn_final_eval --config configs/hamlyn_final_eval.yaml --out experiments/hamlyn_final/eval
결과: <out>/steps.csv (장면 × 조건 × 접촉 횟수), <out>/thresholds.csv (같은 행 × 문턱), --maps 폴더에 장면별 지도(npz)

조건(지도의 사전만 다르다. 장면·정책·FEM·지도 설정은 같다)
    no_prior      장기 모름
    perception    그 표면의 Hamlyn 프레임에 SegFormer-B0를 돌린 장기 확률 + 문헌 강성 표
    organ_known   장기를 정확히 앎 + 문헌 강성 표
지도는 가설 하나(single_hypothesis). 누를 때마다 같은 위치의 균질 조직 누르기를 빼서 모양의 영향을 없앤다(FEMReferenceMap).

문턱: 보고용 지도는 '표면에서 보이는 강성비'가 문턱을 넘을 확률 > 0.5 인 곳을 이상으로 표시한다. 정책은 보고용 지도를
    보지 않으므로 누르는 순서는 문턱과 무관하다. 그래서 한 번의 실행에서 보정된 측정값을 문턱마다 다른 지도에 똑같이
    넣어 여러 문턱의 결과를 함께 낸다(RATIOS). 첫 번째 문턱(설정 파일의 값, 1.102)이 실제 실행에 쓰인 지도다.
정답: Dice와 오경보율은 병변의 표면 투영, RMSE는 FEM으로 잰 표면 강성(experiments/hamlyn_final/surface_truth.npz).
    정답은 평가에만 쓴다.
행동 종류: 정책의 점수는 kappa·sd − |평균 − 배경 − log10 2|. 고른 곳이 후보 중 sd가 가장 큰 곳이면 'uncertainty',
    아니면 경계 항이 선택을 바꾼 것이므로 'boundary'로 적는다.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

PERCEPTION_ROOT = "experiments/hamlyn_final/perception"
TRUTH_PATH = Path("experiments/hamlyn_final/surface_truth.npz")
FIXED_CONFIG = "configs/hamlyn_prior_scenes.yaml"      # 배경이 고정된 같은 32개 장면. 표면 강성 정답이 있다.
FIXED_TRUTH = "experiments/hamlyn_prior/surface_truth.npz"
CONDITIONS = {
    "no_prior": {"name": "segformer_prior", "params": {"mode": "flat", "domain": "sim"}},
    "perception": {"name": "rgb_prior", "params": {"root": PERCEPTION_ROOT, "source": "organ_view"}},
    "organ_known": {"name": "segformer_prior", "params": {"mode": "oracle", "domain": "sim"}},
}
# 첫 값은 설정 파일의 문턱. 나머지는 문턱 후보(1.03–1.30).
RATIOS = (1.102, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09, 1.10, 1.11, 1.12, 1.14, 1.16, 1.18, 1.20, 1.25, 1.30)
STEP_FIELDS = ["case", "surface", "condition", "seed", "step", "vertex_id", "n_rejected", "n_inclusions", "n_gt_abnormal",
               "scene_background_logE", "map_background_logE", "action", "sd_selected", "sd_max_candidates", "margin_selected",
               "kappa", "gp_rmse_all", "gp_rmse_unpressed", "constant_rmse_all", "constant_rmse_unpressed",
               "nearest_rmse_all", "nearest_rmse_unpressed", "idw_rmse_all", "idw_rmse_unpressed"]
THRESHOLD_FIELDS = ["case", "surface", "condition", "seed", "step", "apparent_ratio", "n_inclusions", "n_gt_abnormal",
                    "n_pred_abnormal", "dice", "false_alarm_rate", "any_pred_abnormal"]


class _FanOut:
    """보정된 측정값 하나를 문턱만 다른 여러 지도에 똑같이 넣는다. 첫 지도가 보고용 지도다."""

    def __init__(self, mappers):
        self.mappers = mappers
        self.maps, self.observations = [], []

    def reset(self, mesh, prior):
        self.maps = [mapper.reset(mesh, prior) for mapper in self.mappers]
        self.observations = []
        return self.maps[0]

    def update(self, obs):
        self.observations.append(obs)
        self.maps = [mapper.update(obs) for mapper in self.mappers]
        return self.maps[0]


def _rmse(error):
    return float(np.sqrt(np.mean(error ** 2))) if error.size else ""


def build_episode(sim, case, condition, seed, ratios=RATIOS):
    """(episode, fan). episode.head 의 지도를 문턱별 지도 묶음으로 바꿔 둔다."""
    from haptic import registry

    settings = sim._surface_config(case)
    settings["prior"] = deepcopy(CONDITIONS[condition])
    settings["mapper"]["params"]["single_hypothesis"] = True
    settings.update(seed=int(seed), scene_seed=0)  # 시드를 바꿔도 장면은 같다
    settings.pop("surface_truth", None)
    settings["reconstruction_apparent_ratio"] = float(ratios[0])
    episode = sim._episode(settings)
    mappers = []
    for ratio in ratios:
        spec = deepcopy(settings["mapper"])
        spec["params"]["apparent_contrast_scale"] = float(np.log(ratio) / np.log(episode.prior.abnormal_ratio))
        mappers.append(registry.build("mapper", spec))
    fan = _FanOut(mappers)
    episode.head.mapper = fan
    return episode, fan


def _job(args):
    config_path, case, condition, seed, maps_dir = args
    from contact.interactive_explore import SurfacePipelineSimulator
    from explore.felt_map_baselines import interpolate
    from explore.metrics import dice, false_alarm_rate

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    sim = SurfacePipelineSimulator(config, {})
    try:
        episode, fan = build_episode(sim, case, condition, seed)
        mesh, scene, policy = episode.mesh, episode.scene, episode.policy
        gt = scene.gt_abnormal
        truth = None
        if TRUTH_PATH.exists():
            with np.load(TRUTH_PATH) as archive:
                truth = archive[case] if case in archive else None
        measured = np.isfinite(truth) if truth is not None else np.zeros(mesh.n_vertices, dtype=bool)
        vertex_ids = np.arange(mesh.n_vertices)
        common = {"case": case, "surface": case[:3], "condition": condition, "seed": seed,
                  "n_inclusions": len(scene.inclusions), "n_gt_abnormal": int(gt.sum())}
        steps, thresholds, kept = [], [], {"mean": [], "sd": [], "background": [], "p": []}
        decision = {}

        def on_attempt(vertex):
            raw = episode.smap
            pool = episode.region.allowed_vertices.copy()
            pool[raw.observed_vertices] = False
            pool[list(policy.rejected_vertex_ids)] = False
            margin = np.abs(raw.mean_logE - raw.background_logE[0] - np.log10(episode.prior.abnormal_ratio))
            sd_max = float(raw.sd_logE[pool].max())
            decision.update(action="uncertainty" if raw.sd_logE[vertex] >= sd_max - 1e-12 else "boundary",
                            sd_selected=float(raw.sd_logE[vertex]), sd_max_candidates=sd_max,
                            margin_selected=float(margin[vertex]), kappa=float(policy.kappa(decision["left"])))
            decision["attempts"] += 1

        def record(step, vertex):
            report = episode.report_map()
            pressed = [int(obs.vertex_id) for obs in fan.observations]
            values = [float(obs.logE_hat) for obs in fan.observations]
            row = {**common, "step": step, "vertex_id": vertex, "n_rejected": max(decision.get("attempts", 1) - 1, 0),
                   "scene_background_logE": float(scene.background_logE), "map_background_logE": float(report.background_logE[0]),
                   **{k: decision.get(k, "") for k in ("action", "sd_selected", "sd_max_candidates", "margin_selected", "kappa")}}
            if truth is not None:
                unpressed = measured & ~np.isin(vertex_ids, pressed)
                maps = {"gp": report.mean_logE}
                if pressed:
                    maps["constant"] = np.full(mesh.n_vertices, np.median(values))
                    maps["nearest"], maps["idw"] = interpolate(mesh, pressed, values)
                for method in ("gp", "constant", "nearest", "idw"):
                    for scope, mask in (("all", measured), ("unpressed", unpressed)):
                        row[f"{method}_rmse_{scope}"] = _rmse((maps[method] - truth)[mask]) if method in maps else ""
            steps.append(row)
            for ratio, smap in zip(RATIOS, fan.maps):
                predicted = smap.p_abnormal > .5
                thresholds.append({**common, "step": step, "apparent_ratio": ratio, "n_pred_abnormal": int(predicted.sum()),
                                   "dice": dice(predicted, gt), "false_alarm_rate": false_alarm_rate(predicted, gt),
                                   "any_pred_abnormal": int(predicted.any())})
            kept["mean"].append(report.mean_logE)
            kept["sd"].append(report.sd_logE)
            kept["background"].append(report.background_logE[0])
            kept["p"].append([smap.p_abnormal for smap in fan.maps])

        record(0, "")
        for step in range(1, episode.budget + 1):
            decision.clear()
            decision.update(left=episode.budget - step + 1, attempts=0)
            result, _ = episode.next_contact(episode.budget - step + 1, on_attempt=on_attempt)
            record(step, int(result.command.vertex_id))
        if maps_dir:
            out = Path(maps_dir)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out / f"{case}__{condition}__s{seed}.npz", ratios=np.array(RATIOS), vertices=mesh.vertices, faces=mesh.faces,
                allowed=episode.region.allowed_vertices, gt_abnormal=gt, truth=truth if truth is not None else np.array([]),
                scene_background_logE=float(scene.background_logE),
                pressed=np.array([int(obs.vertex_id) for obs in fan.observations]),
                values=np.array([float(obs.logE_hat) for obs in fan.observations]),
                mean=np.array(kept["mean"], dtype=np.float32), sd=np.array(kept["sd"], dtype=np.float32),
                background=np.array(kept["background"]), p=np.array(kept["p"], dtype=np.float32))
        return steps, thresholds
    finally:
        sim.close()


def make_truth(configs, out=TRUTH_PATH):
    """표면 강성 정답. FEM을 새로 풀지 않는다.

    병변 없는 장면: 보정한 값이 배경 강성과 같다(FEM이 강성에 선형이라 균질 조직 누르기를 빼면 배경만 남는다).
    병변 장면: 배경이 고정된 같은 장면의 정답(experiments/hamlyn_prior/surface_truth.npz)에 배경 차이를 더한다.
    두 성질은 explore.hamlyn_final_eval --check 로 직접 눌러 확인한다.
    """
    from contact.interactive_explore import SurfacePipelineSimulator

    fixed_config = yaml.safe_load(Path(FIXED_CONFIG).read_text(encoding="utf-8"))
    fixed_config["base"]["surface_truth"] = FIXED_TRUTH
    fixed = SurfacePipelineSimulator(fixed_config, {})
    truth, masks = {}, {}
    try:
        reference = {}
        for case in fixed.surfaces:
            episode = fixed._episode(fixed._surface_config(case))
            reference[case] = (episode.surface_truth, float(episode.scene.background_logE))
            masks.setdefault(case[:3], np.isfinite(episode.surface_truth))
        for path in configs:
            config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            sim = SurfacePipelineSimulator(config, {})
            try:
                for case in sim.surfaces:
                    settings = sim._surface_config(case)
                    episode = sim._episode(settings)
                    background = float(episode.scene.background_logE)
                    if not episode.scene.inclusions:
                        truth[case] = np.where(masks[case[:3]], background, np.nan)
                    elif case in reference:
                        values, fixed_background = reference[case]
                        truth[case] = values + (background - fixed_background)
            finally:
                sim.close()
    finally:
        fixed.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **truth)
    print(f"{len(truth)}개 장면의 정답 → {out}")


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/hamlyn_final_eval.yaml")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--maps", default=None, help="장면별 지도(npz)를 둘 폴더")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--truth", action="store_true", help="표면 강성 정답 파일만 만든다")
    args = parser.parse_args()
    if args.truth:
        make_truth(["configs/hamlyn_final_eval.yaml", "configs/hamlyn_final_threshold.yaml"])
        return
    cases = args.cases or list(yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["surfaces"])
    jobs = [(args.config, case, condition, seed, args.maps) for case in cases for condition in args.conditions for seed in args.seeds]
    steps, thresholds = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (a, b) in enumerate(pool.map(_job, jobs), 1):
            steps += a
            thresholds += b
            print(f"{index}/{len(jobs)} {a[0]['case']} {a[0]['condition']} seed {a[0]['seed']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "steps.csv", STEP_FIELDS, steps)
    _write(args.out / "thresholds.csv", THRESHOLD_FIELDS, thresholds)


if __name__ == "__main__":
    main()
