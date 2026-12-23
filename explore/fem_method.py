"""FEM용 탐색·판정 방법을 루트 파이프라인에서 쓰기 위한 연결부.

방법 자체(코드와 고정 계수)는 experiments/fem_exploration/code 에 그대로 둔다. 계수 파일들이 서로의 SHA와
소스 파일의 SHA로 묶여 있어서, 파일을 옮기거나 한 글자라도 고치면 로딩 검사가 실패하기 때문이다.
이 모듈은 그 폴더의 explore/ 를 루트 explore 패키지의 탐색 경로 뒤에 붙인다. 이름이 겹치는 모듈
(policies, regions, state_selector, anomaly_head 등)은 루트 것이 먼저 잡히고, 그 폴더에만 있는
모듈(fem_*, ab_*)만 거기서 읽힌다. 접촉 해석(contact/fem.py)·지도(mapping/)·사전(perception/)은 루트 것이다.

적용 조건(이 조건 밖에서는 계수가 맞지 않는다. 로딩 때 메시 지문을 검사한다)
- 메시: dome n=15, size 0.06 m, 곡률 반경 0.06 m (225점)
- 접촉 가능 위치: 보정 파일의 49점 (fem_region_dome15.npz)
- 조직: fem, mesh_size 0.75 mm, refinement_radius 2 mm, growth 1.7, n_samples 4, 1차 요소
- 누르기: 최대 깊이 0.5 mm, 추정기 hertz_ls
- 지도: graph_gp, n_modes 80, background robust, ℓ 16 mm, σ_g 0.2, τ 0.02

설정에서 쓰는 이름
- policy: fem_curve_coverage            (첫 5회 고정 위치 → 이후 초반 경계 라우터, 40회 뒤에도 같은 규칙으로 계속)
- scenes: fem_valid_scenes              (FEM이 풀 수 있는 장면만 뽑는다)
- prediction_head: {name: fem_residual_curve, budget: 40 또는 45}
- contact_region: {path: explore/fem_region_dome15.npz}

판정 단계는 고른 위치의 힘–변위 곡선을 입력으로 받는다. 정책과 지도 갱신은 원래 지도만 쓴다.
보고용 지도는 이상 확률뿐 아니라 강성 평균·표준편차도 보정된 값으로 바뀐다(재구성 단계).
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np

import explore
from explore.regions import NoContactCandidate
from haptic import registry

BUNDLE = Path(__file__).resolve().parents[1] / "experiments" / "fem_exploration" / "code"
REGION_PATH = Path(__file__).resolve().parent / "fem_region_dome15.npz"
if str(BUNDLE / "explore") not in explore.__path__:
    explore.__path__.append(str(BUNDLE / "explore"))

from explore.ab_geometry_check import MaterialResolutionChecker  # noqa: E402
from explore.ab_policies import RegionEarlyPolicy, RegionUncertaintyPolicy, _RegionBoundaryPolicy  # noqa: E402
from explore.fem_budget_extension import FEMBudgetExtensionPolicy  # noqa: E402
from explore.fem_calibrated_reconstruction import FEMCalibratedReconstruction  # noqa: E402
from explore.fem_residual_curve_head import FEMResidualCurveHead  # noqa: E402

MESH = {"name": "dome", "params": {"n": 15, "size_m": 0.06, "curvature_radius_m": 0.06}}
FEM_PARAMS = {"mesh_size_m": 0.00075, "refinement_radius_m": 0.002, "growth": 1.7,
              "n_samples": 4, "element_order": 1, "max_dofs": 180000}


@contextmanager
def _bundle_cwd():
    """계수 파일 안의 경로가 묶음 폴더 기준 상대 경로라서, 읽는 동안만 그 폴더로 들어간다."""
    previous = os.getcwd()
    os.chdir(BUNDLE)
    try:
        yield json.loads(Path("bundle_paths.json").read_text(encoding="utf-8"))
    finally:
        os.chdir(previous)


def allowed_vertex_ids() -> list[int]:
    with _bundle_cwd() as paths:
        model = json.loads(Path(paths["reconstruction"]).read_text(encoding="utf-8"))
        return list(json.loads(Path(model["calibration_path"]).read_text(encoding="utf-8"))["vertex_ids"])


class _TopUncertaintyPolicy(RegionUncertaintyPolicy):
    def __init__(self, seed, fraction, exclude_boundary):
        super().__init__(seed=seed)
        self.seed = seed
        self.fraction = fraction
        self.exclude_boundary = exclude_boundary
        self.rejected_vertex_ids: set[int] = set()

    def reset(self, mesh, prior):
        self.rng = np.random.default_rng(self.seed)
        self.rejected_vertex_ids.clear()
        self.last_decision = {}
        self.mesh_candidates = np.arange(mesh.n_vertices)
        if self.exclude_boundary:
            faces = mesh.faces
            edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
            unique_edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
            # Edges shared by only one face form the open surface's boundary.
            self.mesh_candidates = np.setdiff1d(self.mesh_candidates, unique_edges[counts == 1].ravel())

    def reject_vertex(self, vertex_id):
        self.rejected_vertex_ids.add(vertex_id)

    def contact_candidates(self, smap, mesh):
        if self.has_contact_region:
            pool = np.intersect1d(self.mesh_candidates, super().contact_candidates(smap, mesh))
        else:
            pool = np.setdiff1d(self.mesh_candidates, smap.observed_vertices)
        available = np.setdiff1d(pool, tuple(self.rejected_vertex_ids))
        if not available.size:
            raise NoContactCandidate("candidates_exhausted")
        return available

    def select(self, smap, mesh, prior, budget_left):
        pool = self.rng.permutation(self.contact_candidates(smap, mesh))
        count = ceil(self.fraction * len(pool))
        # Shuffling before the stable sort breaks ties without favoring low vertex IDs.
        ranked = np.argsort(-smap.sd_logE[pool], kind="stable")
        selected = int(self.rng.choice(pool[ranked[:count]]))
        self.last_decision = dict(mode="uncertainty", reason="top_uncertainty", selected_vertex=selected,
                                  candidate_count=len(pool), shortlist_count=count)
        return selected


class _TopBoundaryPolicy(_RegionBoundaryPolicy):
    def __init__(self, seed, fraction, kappa, uncertainty, exclude_last_neighbors, prioritize_abnormal):
        super().__init__(seed=seed, kappa=kappa)
        self.fraction = fraction
        self.uncertainty = uncertainty
        self.exclude_last_neighbors = exclude_last_neighbors
        self.prioritize_abnormal = prioritize_abnormal
        self.acquisition_sd = None

    def reset(self, mesh, prior):
        super().reset(mesh, prior)
        if self.exclude_last_neighbors:
            x_cells = np.unique(mesh.vertices[:, 0], return_inverse=True)[1]
            y_cells = np.unique(mesh.vertices[:, 1], return_inverse=True)[1]
            self.grid_cells = np.column_stack((x_cells, y_cells))

    def _candidates(self, smap, mesh):
        pool = self.uncertainty.contact_candidates(smap, mesh)
        if self.exclude_last_neighbors and smap.observed_vertices:
            last = smap.observed_vertices[-1]
            # The dome grid includes both diagonals regardless of triangulation.
            offset = np.abs(self.grid_cells[pool] - self.grid_cells[last])
            pool = pool[np.any(offset > 1, axis=1)]
        return pool

    def _pool(self, smap, mesh, spacing=0.):
        return self._shortlist(smap, self._candidates(smap, mesh))

    def _shortlist(self, smap, pool):
        if not pool.size:
            return pool
        count = ceil(self.fraction * len(pool))
        if self.prioritize_abnormal:
            sd = smap.sd_logE if self.acquisition_sd is None else self.acquisition_sd
            tie_break = sd[pool]
        else:
            tie_break = -smap.sd_logE[pool]
        ranked = np.lexsort((tie_break, -smap.p_abnormal[pool]))
        shortlist = pool[ranked[:count]]
        if self.acquisition_sd is None or self.prioritize_abnormal:
            return shortlist
        median = np.median(self.acquisition_sd[pool])
        return shortlist[self.acquisition_sd[shortlist] >= median]

    def select(self, smap, mesh, prior, budget_left):
        pool = self._pool(smap, mesh)
        if not pool.size:
            return None
        if self.prioritize_abnormal:
            sd = smap.sd_logE if self.acquisition_sd is None else self.acquisition_sd
            score = smap.p_abnormal[pool] / (1 + sd[pool])
            return int(pool[score.argmax()])
        return super().select(smap, mesh, prior, budget_left)


class _FEMBoundaryRouter(RegionEarlyPolicy):
    def __init__(self, reference, uncertainty, seed, fraction, min_probability, exclude_last_neighbors,
                 prioritize_abnormal):
        threshold = reference.p_enter if min_probability is None else min_probability
        super().__init__(seed=seed, variant=reference.variant, early_steps=reference.early_steps,
                         early_enter=reference.early_enter, early_exit=reference.early_exit,
                         max_uncertainty_run=reference.max_uncertainty_run,
                         probe_boundary_low=reference.probe_boundary_low, p_enter=threshold,
                         p_exit=threshold)
        self.experts["uncertainty"] = uncertainty
        self.experts["boundary"] = _TopBoundaryPolicy(seed, fraction, self.experts["boundary"].kappa,
                                                      uncertainty, exclude_last_neighbors, prioritize_abnormal)
        self._boundary_report = None

    def select_with_report(self, smap, report, mesh, prior, budget_left):
        self._boundary_report = report
        boundary = self.experts["boundary"]
        boundary.acquisition_sd = smap.sd_logE
        try:
            return self.select(smap, mesh, prior, budget_left)
        finally:
            self._boundary_report = None
            boundary.acquisition_sd = None

    def _map_for_boundary(self, smap):
        return smap if self._boundary_report is None else self._boundary_report

    @property
    def _full_region(self):
        # Routing features must use the same geometry and rejected-point filters as ranking.
        return False

    def _pool(self, smap, mesh, spacing=0.):
        return self.experts["uncertainty"].contact_candidates(smap, mesh)

    def features(self, smap, mesh):
        features = super().features(smap, mesh)
        boundary = self.experts["boundary"]
        pool = boundary._candidates(smap, mesh)
        features["peak_probability"] = float(smap.p_abnormal[pool].max()) if pool.size else 0.
        features["boundary_vertices"] = len(boundary._shortlist(smap, pool))
        return features

    def route(self, features, n_obs):
        mode, reason = super().route(features, n_obs)
        if (mode == "boundary" and features["peak_probability"] >= self.p_enter
                and features["boundary_vertices"] >= self.min_boundary_vertices):
            return mode, reason
        return "uncertainty", "stagnation_escape" if reason == "stagnation_escape" else "top_uncertainty"


class FEMCurveCoveragePolicy(FEMBudgetExtensionPolicy):
    """Packaged fixed prefix with optional uncertainty and boundary ranking.

    Boundary can exclude the eight surrounding dome grid points of the last contact.
    """

    def __init__(self, seed: int = 0, uncertainty_top_fraction: float | None = None,
                 exclude_boundary: bool = False, boundary_top_fraction: float | None = None,
                 boundary_min_probability: float | None = None, exclude_last_neighbors: bool = False,
                 boundary_prioritize_abnormal: bool = False):
        with _bundle_cwd() as paths:
            super().__init__(paths["coverage"], seed=seed)
        self.uncertainty = None
        if boundary_min_probability is not None and boundary_top_fraction is None:
            raise ValueError("boundary_min_probability requires a boundary shortlist")
        if boundary_top_fraction is not None:
            if uncertainty_top_fraction is None or not 0 < boundary_top_fraction <= 1:
                raise ValueError("boundary_top_fraction needs uncertainty sampling and a fraction in (0, 1]")
        if uncertainty_top_fraction is not None:
            if not 0 < uncertainty_top_fraction <= 1:
                raise ValueError("uncertainty_top_fraction must be in (0, 1]")
            self.uncertainty = _TopUncertaintyPolicy(seed, uncertainty_top_fraction, exclude_boundary)
            self.tail = (self.uncertainty if boundary_top_fraction is None
                         else _FEMBoundaryRouter(self.tail, self.uncertainty, seed,
                                                 boundary_top_fraction, boundary_min_probability,
                                                 exclude_last_neighbors, boundary_prioritize_abnormal))
            self.reject_vertex = self.uncertainty.reject_vertex

    def contact_candidates(self, smap, mesh):
        if self.uncertainty is not None:
            return self.uncertainty.contact_candidates(smap, mesh)
        return super().contact_candidates(smap, mesh)

    # 아래 둘은 A가 영상에서 추론한 접촉 영역을 쓸 때를 위한 것이다(explore/run_pipeline.py).
    # A의 마스크가 고정된 첫 5회 위치 중 하나를 놓치면 원래 정책은 오류로 멈춘다. 여기서는 멈추지 않고
    # 허용된 위치 중 그 자리와 가장 가까운 곳을 대신 누른다. 49점이 모두 허용되면 원래 정책과 선택이 같다.
    def reset(self, mesh, prior):
        from explore.ab_fem_cache import mesh_fingerprint
        if self.descriptor["mesh_fingerprint"] != mesh_fingerprint(mesh):
            raise ValueError("Coverage prefix geometry differs")
        if not self.has_contact_region and self.uncertainty is None:
            raise ValueError("FEM 정책은 접촉 영역이 필요하다")
        self.tail.reset(mesh, prior)
        self.last_decision = {}

    def select(self, smap, mesh, prior, remaining):
        if smap.n_obs < 5:
            pool = self.contact_candidates(smap, mesh)
            wanted = int(self.descriptor["first5"][smap.n_obs])
            if wanted not in pool:
                v = int(pool[np.linalg.norm(mesh.vertices[pool] - mesh.vertices[wanted], axis=1).argmin()])
                self.last_decision = dict(mode="latent_geometry_coverage_substitute", selected_vertex=v,
                                          wanted_vertex=wanted, actual_contacts=smap.n_obs)
                return v
        return super().select(smap, mesh, prior, remaining)

    def select_with_report(self, smap, report, mesh, prior, remaining):
        if not isinstance(self.tail, _FEMBoundaryRouter):
            raise ValueError("Boundary report selection requires a boundary shortlist")
        if smap.n_obs < len(self.descriptor["first5"]):
            return self.select(smap, mesh, prior, remaining)
        selected = self.tail.select_with_report(smap, report, mesh, prior, max(40 - smap.n_obs, 1))
        self.last_decision = dict(self.tail.last_decision)
        return selected


class FEMCurveHead:
    """판정 모델(잔차 보정형) + 강성 재구성. 0회부터 순서대로 매 스텝 불러야 한다(안에 5·10회 기억이 있다)."""

    uses_selected_curves = True

    def __init__(self, mesh, budget: int = 40, subset_mapper: dict | str | None = None):
        if int(budget) not in (40, 45):
            raise ValueError("FEM 판정 모델은 40회용과 45회용만 있다")
        with _bundle_cwd() as paths:
            self.head = FEMResidualCurveHead(paths["models"][str(int(budget))], mesh)
            self.reconstruction = FEMCalibratedReconstruction(paths["reconstruction"], mesh)
        self.mesh = mesh
        self.subset_mapper = registry.build("mapper", subset_mapper) if subset_mapper is not None else None
        self.calibrated_count = 0 if self.subset_mapper is not None else None
        self._ensure_reference_bias = None

    def use_reference_calibration(self, reference_observation, cache):
        """Refresh the existing 49 vertices with a homogeneous FEM under the active supports."""
        if self.subset_mapper is None:
            raise ValueError("Reference calibration requires calibrated-subset reporting")
        classifier = self.head.base.base
        curve = classifier.features
        template = curve.physics.head
        geometry = (self.reconstruction.calibration, curve.physics.base, classifier.reference.base.features)
        for features in geometry:
            features.bias = features.bias.copy()
        applied = set()

        def ensure_bias(vertex):
            if vertex in applied:
                return
            if vertex not in cache:
                cache[vertex] = reference_observation(vertex)
            bias, shape = cache[vertex]
            for features in geometry:
                features.bias[vertex] = bias
            template.bias[template.lookup[vertex]] = bias
            curve.bias[curve.lookup[vertex]] = shape
            applied.add(vertex)

        self._ensure_reference_bias = ensure_bias

    def _predict(self, raw, prior, observations, presses):
        prediction = self.head.predict_map(raw, prior, observations, presses)
        return self.reconstruction.reconstruct(prediction, observations)

    def report(self, raw, prior, observations, presses):
        if self.subset_mapper is None:
            return self._predict(raw, prior, observations, presses)
        if raw.n_obs == 0:
            self._subset_observations = []
            self._subset_presses = []
            self._processed_contacts = 0
            self._subset_report = self._predict(self.subset_mapper.reset(self.mesh, prior), prior, [], [])

        bias = self.reconstruction.calibration.bias
        new_obs = observations[self._processed_contacts:]
        new_presses = presses[self._processed_contacts:]
        for obs, press in zip(new_obs, new_presses, strict=True):
            if not np.isfinite(bias[obs.vertex_id]):
                continue
            if self._ensure_reference_bias is not None:
                self._ensure_reference_bias(obs.vertex_id)
            subset_map = self.subset_mapper.update(obs)
            self._subset_observations.append(obs)
            self._subset_presses.append(press)
            self._subset_report = self._predict(subset_map, prior, self._subset_observations, self._subset_presses)
        self._processed_contacts = raw.n_obs
        self.calibrated_count = len(self._subset_observations)
        # Preserve the GUI episode's complete contact history for pins and playback.
        return replace(self._subset_report, n_obs=raw.n_obs, observed_vertices=list(raw.observed_vertices))


def scene_organ(position: int, organs=("liver", "spleen", "pancreas")) -> str:
    """장면 순번 → 장기. FEMValidSceneGenerator와 인식 단계(perception/scene_rgb.py)가 같은 규칙을 쓴다."""
    return tuple(organs)[(position // 3 + position % 3) % len(organs)]


class FEMValidSceneGenerator:
    """FEM이 풀 수 있는 장면만 뽑는다. 장면 묶음 생성(ab_data.make_bundle)과 같은 거르기 규칙이다.

    장면 i는 병변 수 i % 3, 장기는 (간, 비장, 췌장)을 돌아가며 정한다. 병변이 몸체 밖으로 나가거나,
    49개 접촉 위치 중 한 곳에서라도 병변 안에 요소가 하나도 없으면 다시 뽑는다. 정답은 거르기에 쓰지 않는다.
    scene_params는 contact.mock.MockSceneGenerator의 인자다. 원래 실험에서 쓴 값은 폴더에 남아 있지 않아 기본값을 쓴다.
    """

    def __init__(self, scene_id_start: int = 0, scene_params: dict | None = None, fem_params: dict | None = None,
                 organs: tuple[str, ...] = ("liver", "spleen", "pancreas")):
        # organs: 장면에 돌아가며 배정할 장기. 통합 파이프라인은 영상이 간으로 인식되는 표면만 다루므로 ("liver",)를 쓴다.
        self.organs = tuple(organs)
        self.scene_id_start = int(scene_id_start)
        self.generator = registry.build("scenes", {"name": "mock_scenes", "params": {"organs": self.organs, **dict(scene_params or {})}})
        self.fem_params = dict(fem_params or FEM_PARAMS)

    def generate(self, mesh, table, n, seed):
        checker = MaterialResolutionChecker(mesh, sorted(allowed_vertex_ids()), self.fem_params)
        scenes = []
        for position in range(int(n)):
            sid = self.scene_id_start + position
            count = position % 3
            organ = scene_organ(position, self.organs)
            for attempt in range(10000):
                s = int(np.random.SeedSequence([int(seed), sid, attempt]).generate_state(1)[0])
                scene = self.generator._one(mesh, table, sid, s)
                if len(scene.inclusions) != count or scene.organ != organ:
                    continue
                try:
                    if checker.check(scene)["valid"]:
                        scenes.append(scene)
                        break
                except ValueError:
                    continue
            else:
                raise RuntimeError(f"FEM이 풀 수 있는 장면을 만들지 못했다: {sid}")
        return scenes


def write_region(path: Path = REGION_PATH) -> Path:
    """보정 파일의 49점을 A→D 영역 파일 형식(explore/regions.py)으로 쓴다."""
    mesh = registry.build("mesh", MESH)
    allowed = np.zeros(mesh.n_vertices, dtype=bool)
    allowed[allowed_vertex_ids()] = True
    np.savez_compressed(path, mesh_id=np.array(mesh.mesh_id), vertex_id=np.arange(mesh.n_vertices, dtype=np.int64),
                        vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals, allowed_vertices=allowed)
    return path


if __name__ == "__main__":
    print(write_region())
