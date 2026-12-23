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
import copy
import csv
import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from haptic.contracts import PressCommand
from haptic.errors import InfeasibleContactError
from explore.metrics import evaluate
from explore.regions import NoContactCandidate, RegionAwarePolicy, load_contact_region

CSV_FIELDS = [
    "scene_id", "organ", "n_inclusions", "step", "vertex_id", "logE_hat", "obs_sd_logE",
    "dice", "detected", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive", "auroc", "n_pred_abnormal", "n_gt_abnormal",
    "felt_rmse", "felt_dice", "sd_coverage", "n_felt_abnormal",
    "candidate_count", "actual_contacts", "termination_reason", "contact_allowed",
]


class Episode:
    """배치 지표와 대화형 보기가 같이 쓰는 접촉 루프.

    contact_region이 설정에 있으면 장면마다 A가 내보낸 허용 영역을 읽어 정책에 넣는다(explore/regions.py).
    press.retry_infeasible_contacts가 참이면 접촉 불가(InfeasibleContactError) 꼭짓점은 예산을 쓰지 않고 다시 고른다.
    prediction_head가 설정에 있으면 report_map()이 학습된 판정 단계(explore/anomaly_head.py)를 거친 지도를 준다.
    지도 갱신과 기본 정책은 원래 지도(self.smap)를 쓴다. boundary_from_report가 참이면 경계 탐색에
    보고용 지도를 쓰며, 'probability_only'이면 보고용 지도의 이상 확률만 가져온다.
    """

    def __init__(self, config):
        seed = int(config["seed"])
        scene_seed = int(config.get("scene_seed", seed))
        self.budget = int(config["budget"])
        if self.budget < 0:
            raise ValueError("budget must be nonnegative")
        self.check = bool(config.get("validate", True))
        press_cfg = config.get("press", {})
        self.max_depth_m = float(press_cfg.get("max_depth_m", 0.004))
        self.max_force_N = float(press_cfg.get("max_force_N", 1.0))
        self.retry_infeasible_contacts = bool(press_cfg.get("retry_infeasible_contacts", False))

        self.mesh = registry.build("mesh", config["mesh"])
        self.perception = registry.build("prior", config["prior"], seed=seed)
        scene_gen = registry.build("scenes", config["scenes"])
        self.tissue = registry.build("tissue", config["tissue"], seed=seed)
        self.estimator = registry.build("estimator", config["estimator"])
        self.mapper = registry.build("mapper", config["mapper"])
        self.policy = registry.build("policy", config["policy"], seed=seed)
        if self.retry_infeasible_contacts and not callable(getattr(self.policy, "reject_vertex", None)):
            raise ValueError("retry_infeasible_contacts requires a policy that can exclude rejected vertices")
        self.region_spec = config.get("contact_region")
        if self.region_spec is not None and not isinstance(self.policy, RegionAwarePolicy):
            raise ValueError("This policy does not support contact regions; no unrestricted fallback is allowed")
        self.region = None
        self.head = None
        head_spec = config.get("prediction_head")
        if isinstance(head_spec, dict):
            # 곡선을 쓰는 판정 모델(FEM용). 지금까지 고른 위치의 관측과 힘–변위 곡선을 순서대로 받는다.
            name = head_spec.get("name")
            kwargs = {key: value for key, value in head_spec.items() if key != "name"}
            if name == "fem_residual_curve":
                from explore.fem_method import FEMCurveHead
                self.head = FEMCurveHead(self.mesh, **kwargs)
            elif name == "fem_surface_curve":
                from explore.surface_curve_head import FEMSurfaceCurveHead
                self.head = FEMSurfaceCurveHead(self.mesh, **kwargs)
            else:
                raise ValueError(f"Unknown prediction_head {name!r}")
        elif head_spec:
            from explore.anomaly_head import LearnedAnomalyHead
            self.head = LearnedAnomalyHead(head_spec, self.mesh)
        self.boundary_from_report = config.get("boundary_from_report", False)
        if self.boundary_from_report and (self.head is None or not callable(getattr(self.policy, "select_with_report", None))):
            raise ValueError("boundary_from_report requires a prediction head and a compatible policy")
        self.observations, self.presses, self._report = [], [], None
        if self.check:
            self.mesh.validate()
        # 장면은 scene_prior의 표로 만든다(없으면 prior의 표). 지도의 사전에 문헌 표가 아닌 표를 쓸 때,
        # 장면 생성까지 그 표를 따라가지 않게 하려는 것이다(configs/pipeline_amos.yaml).
        scene_table = (registry.build("prior", config["scene_prior"], seed=seed) if config.get("scene_prior")
                       else self.perception).table()
        self.scenes = scene_gen.generate(self.mesh, scene_table, int(config["n_scenes"]), scene_seed)

    def reset(self, scene):
        self.scene = scene
        self.region = (load_contact_region(self.region_spec, self.mesh, scene.scene_id)
                       if self.region_spec is not None else None)
        check_region = getattr(self.head, "validate_contact_region", None)
        if check_region is not None:
            check_region(self.region)
        if isinstance(self.policy, RegionAwarePolicy):
            self.policy.set_contact_region(self.region)
        self.prior = self.perception.for_scene(scene)
        if self.check:
            scene.validate(self.mesh.n_vertices)
            self.prior.validate()
        self.tissue.reset(scene, self.mesh)
        self.smap = self.mapper.reset(self.mesh, self.prior)
        self.policy.reset(self.mesh, self.prior)
        self.observations, self.presses, self._report = [], [], None
        self._advance_curve_head()

    def _advance_curve_head(self):
        """곡선을 쓰는 판정 모델은 5·10회 시점의 결과를 기억하므로, 보고를 건너뛰어도 접촉마다 한 번씩 불러 둔다."""
        if getattr(self.head, "uses_selected_curves", False):
            self.report_map()

    def report_map(self):
        """평가·보고용 지도. 판정 단계가 없으면 self.smap 그대로다."""
        raw = self.smap
        if getattr(self.head, "uses_selected_curves", False):
            # 이 판정 모델은 안에 5·10회 시점의 기억이 있어 접촉 수마다 한 번만 부른다. 강성 평균·표준편차도 바꾼다.
            if self._report is None or self._report[0] != raw.n_obs:
                out = self.head.report(copy.deepcopy(raw), copy.deepcopy(self.prior),
                                       list(self.observations), list(self.presses))
                out.validate(self.mesh.n_vertices)
                if out.mesh_id != raw.mesh_id or out.n_obs != raw.n_obs or out.observed_vertices != raw.observed_vertices:
                    raise ValueError("Prediction head changed the contact history")
                self._report = (raw.n_obs, out)
            return self._report[1]
        if self.head is None or raw.n_obs <= 10 or not np.any(raw.p_abnormal > .5):
            return raw  # 판정 단계의 보호 구간(첫 10회)과 후보 문턱. anomaly_head.predict_map과 같은 조건
        out = self.head.predict_map(copy.deepcopy(raw), copy.deepcopy(self.prior))
        if out is raw:
            return raw
        out.validate(self.mesh.n_vertices)
        if (out.mesh_id != raw.mesh_id or out.n_obs != raw.n_obs or out.observed_vertices != raw.observed_vertices
                or out.background_logE != raw.background_logE or not np.array_equal(out.mean_logE, raw.mean_logE)
                or not np.array_equal(out.sd_logE, raw.sd_logE)):
            raise ValueError("Prediction head changed a non-probability map field")
        return out

    def select(self, budget_left):
        if self.boundary_from_report:
            boundary_map = self.report_map()
            if self.boundary_from_report == "probability_only":
                boundary_map = replace(self.smap, p_abnormal=boundary_map.p_abnormal)
            v = self.policy.select_with_report(self.smap, boundary_map, self.mesh, self.prior, budget_left)
        else:
            v = self.policy.select(self.smap, self.mesh, self.prior, budget_left)
        region = self.region
        if region is not None and (not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                                   or not 0 <= int(v) < self.mesh.n_vertices or not region.allowed_vertices[int(v)]):
            raise ValueError("Policy selected a vertex outside the allowed contact region; press aborted")
        return int(v)

    def press(self, vertex):
        cmd = PressCommand(self.scene.scene_id, vertex, self.max_depth_m, self.max_force_N)
        if self.check:
            cmd.validate(self.mesh.n_vertices)
        result = self.tissue.press(cmd)
        obs = self.estimator(result)
        self.smap = self.mapper.update(obs)
        self.observations.append(obs)
        self.presses.append(result)
        self._advance_curve_head()
        if self.check:
            result.validate()
            obs.validate()
            self.smap.validate(self.mesh.n_vertices)
        return result, obs

    def next_contact(self, budget_left, *, on_attempt=None, on_rejected=None):
        """Pick and press one valid contact without consuming the budget on rejected sites."""
        while True:
            vertex = self.select(budget_left)
            if on_attempt:
                on_attempt(vertex)
            try:
                return self.press(vertex)
            except InfeasibleContactError as exc:
                if not self.retry_infeasible_contacts:
                    raise
                self.policy.reject_vertex(vertex)
                if on_rejected:
                    on_rejected(vertex, str(exc))


def run_rows(config: dict, felt: dict | None = None, *, on_step=None) -> list[dict]:
    """모든 장면을 돌려 (장면, 스텝)별 행을 돌려준다. 파일은 쓰지 않는다.

    felt: {scene_id: 느껴지는 강성 지도 (N,)}(explore/dataset.py). 주면 지도 일치 지표(felt_*)도 계산한다.
    contact_region.path는 A가 내보낸 원래 메시 기준 NPZ. {scene_id} 치환을 지원한다.
    on_step(scene, mesh, smap, region)는 시각화용 선택적 관찰자다.
    """
    episode = Episode(config)
    mesh = episode.mesh

    rows = []
    for scene in episode.scenes:
        episode.reset(scene)
        region = episode.region
        base = {"scene_id": scene.scene_id, "organ": scene.organ, "n_inclusions": len(scene.inclusions),
                "candidate_count": int(region.allowed_vertices.sum()) if region is not None else mesh.n_vertices}
        ev = {"felt_logE": felt[scene.scene_id], "abnormal_ratio": episode.prior.abnormal_ratio} if felt is not None else {}
        rows.append({**base, "step": 0, "actual_contacts": 0, "vertex_id": "", "logE_hat": "", "obs_sd_logE": "",
                     "termination_reason": "running", "contact_allowed": "", **evaluate(episode.report_map(), scene, **ev)})
        if on_step is not None:
            on_step(scene, mesh, episode.smap, region)

        for step in range(1, episode.budget + 1):
            try:
                result, obs = episode.next_contact(episode.budget - step + 1)
            except NoContactCandidate as exc:
                if region is None:
                    raise
                rows[-1]["termination_reason"] = exc.reason
                break
            v = result.command.vertex_id
            rows.append({**base, "step": step, "actual_contacts": step, "vertex_id": v,
                         "logE_hat": obs.logE_hat, "obs_sd_logE": obs.sd_logE,
                         "termination_reason": "running",
                         "contact_allowed": bool(region is None or region.allowed_vertices[int(v)]),
                         **evaluate(episode.report_map(), scene, **ev)})
            if on_step is not None:
                on_step(scene, mesh, episode.smap, region)
        else:
            rows[-1]["termination_reason"] = "budget_complete"
    return rows


def run(config: dict, out_dir: Path | None = None, *, on_step=None) -> Path:
    rows = run_rows(config, on_step=on_step)
    budget = int(config["budget"])
    out_dir = Path(out_dir or Path(config.get("output_root", "results")) / config["name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

    # Include zero-contact and exhausted scenes in the denominator.
    final = list({r["scene_id"]: r for r in rows}.values())

    def mean_of(key):
        vals = [r[key] for r in final if not (isinstance(r[key], float) and math.isnan(r[key]))]
        return float(np.mean(vals)) if vals else None

    summary = {
        "name": config["name"],
        "n_scenes": len(final),
        "budget": budget,
        "final_step_mean": {k: mean_of(k) for k in ("dice", "false_alarm_rate", "logE_rmse", "clean_scene_false_positive")},
    }
    if config.get("contact_region") is not None:
        summary.update(actual_contacts=sum(r["actual_contacts"] for r in final),
                       termination_counts=dict(Counter(r["termination_reason"] for r in final)),
                       region_violations=sum(not r["contact_allowed"] for r in rows if r["step"] > 0))
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return out_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="결과 폴더(기본: results/<name>)")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out = run(config, Path(args.out) if args.out else None)
    print(f"결과: {out}")
    print(json.dumps(json.load(open(out / "summary.json")), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
