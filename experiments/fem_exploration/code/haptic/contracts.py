"""HAPTIC 모듈 간 규약 v1.

이 파일은 조장만 수정한다. 변경이 필요하면 docs/CONTRACT_REQUESTS.md에 제안을 적고 멈춘다.

규칙
- 단위는 SI(m, N, Pa, s). 강성은 항상 log10(E / Pa)로 주고받는다.
- 월드 좌표는 Z축이 위. 메시 꼭짓점은 월드 기준 m, 법선은 장기 바깥 방향.
- 누르는 방향은 법선의 반대.
- 모든 자료형은 validate()로 모양, dtype, 범위를 검사한다. 위반 시 ContractError.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp

CONTRACT_VERSION = "1.0"

ORGANS: tuple[str, ...] = ("liver", "spleen", "pancreas", "other")

# log10(E/Pa)의 물리적으로 말이 되는 범위(10 Pa ~ 10 GPa). 이 밖이면 단위 실수일 가능성이 높다.
LOGE_RANGE = (1.0, 10.0)


class ContractError(ValueError):
    """규약 위반."""


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractError(msg)


def _check_array(name: str, a, shape: tuple, dtype_kind: str) -> None:
    """shape의 None은 아무 길이나 허용. dtype_kind는 numpy kind 문자('f', 'i', 'b')."""
    _check(isinstance(a, np.ndarray), f"{name}: np.ndarray가 아님 ({type(a).__name__})")
    _check(a.ndim == len(shape), f"{name}: 차원 {a.ndim} != {len(shape)}")
    for i, (got, want) in enumerate(zip(a.shape, shape)):
        _check(want is None or got == want, f"{name}: shape[{i}] = {got} != {want}")
    _check(a.dtype.kind == dtype_kind, f"{name}: dtype {a.dtype} (kind '{dtype_kind}' 필요)")
    if dtype_kind == "f":
        _check(bool(np.all(np.isfinite(a))), f"{name}: NaN 또는 inf 포함")


def _check_logE(name: str, x) -> None:
    lo, hi = LOGE_RANGE
    arr = np.asarray(x, dtype=float)
    _check(bool(np.all(np.isfinite(arr))), f"{name}: NaN 또는 inf 포함")
    _check(bool(np.all((arr >= lo) & (arr <= hi))), f"{name}: log10(E/Pa)가 [{lo}, {hi}] 밖")


# ---------------------------------------------------------------- 자료형


@dataclass
class OrganPrior:
    """장기 인식 결과 + 장기별 정상 강성 표.

    organ_probs: 장기 → 확률(합 1). 분류기의 출력.
    mu_logE, sd_logE: 장기 → 환자 배경 강성 log10(E/Pa)의 모집단 평균과 표준편차.
    abnormal_ratio: k. 배경 강성의 k배를 넘으면 이상. k > 1.
    source: 숫자의 출처. 임시값이면 반드시 "placeholder" 또는 "unverified"를 포함.
    """

    organ_probs: dict[str, float]
    mu_logE: dict[str, float]
    sd_logE: dict[str, float]
    abnormal_ratio: float
    source: str

    def validate(self) -> None:
        for name in ("organ_probs", "mu_logE", "sd_logE"):
            d = getattr(self, name)
            _check(isinstance(d, dict), f"OrganPrior.{name}: dict가 아님")
            _check(set(d) == set(ORGANS), f"OrganPrior.{name}: 키 {sorted(d)} != {sorted(ORGANS)}")
        p = np.array([self.organ_probs[o] for o in ORGANS], dtype=float)
        _check(bool(np.all(p >= 0)), "OrganPrior.organ_probs: 음수 확률")
        _check(abs(p.sum() - 1.0) < 1e-6, f"OrganPrior.organ_probs: 합 {p.sum():.6f} != 1")
        _check_logE("OrganPrior.mu_logE", [self.mu_logE[o] for o in ORGANS])
        _check(all(self.sd_logE[o] > 0 for o in ORGANS), "OrganPrior.sd_logE: 0 이하 값")
        _check(float(self.abnormal_ratio) > 1.0, "OrganPrior.abnormal_ratio: k > 1이어야 함")
        _check(isinstance(self.source, str) and self.source != "", "OrganPrior.source: 빈 문자열")


@dataclass
class SurfaceMesh:
    """장기 표면 메시. vertices [m], normals는 바깥 방향 단위 벡터, adjacency는 대칭 CSR."""

    mesh_id: str
    vertices: np.ndarray  # (N, 3) float64 [m]
    faces: np.ndarray  # (M, 3) int64
    normals: np.ndarray  # (N, 3) float64, 단위 벡터
    adjacency: sp.csr_matrix  # (N, N) 대칭

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    def validate(self) -> None:
        _check(isinstance(self.mesh_id, str) and self.mesh_id != "", "SurfaceMesh.mesh_id: 빈 문자열")
        _check_array("SurfaceMesh.vertices", self.vertices, (None, 3), "f")
        _check(self.vertices.dtype == np.float64, "SurfaceMesh.vertices: float64 필요")
        n = self.n_vertices
        _check(n >= 3, "SurfaceMesh: 꼭짓점이 3개 미만")
        _check_array("SurfaceMesh.faces", self.faces, (None, 3), "i")
        _check(self.faces.dtype == np.int64, "SurfaceMesh.faces: int64 필요")
        _check(bool(np.all((self.faces >= 0) & (self.faces < n))), "SurfaceMesh.faces: 인덱스 범위 밖")
        _check_array("SurfaceMesh.normals", self.normals, (n, 3), "f")
        norms = np.linalg.norm(self.normals, axis=1)
        _check(bool(np.all(np.abs(norms - 1.0) < 1e-6)), "SurfaceMesh.normals: 단위 벡터가 아님")
        A = self.adjacency
        _check(sp.issparse(A) and A.format == "csr", "SurfaceMesh.adjacency: scipy.sparse CSR이 아님")
        _check(A.shape == (n, n), f"SurfaceMesh.adjacency: shape {A.shape} != ({n}, {n})")
        _check(abs(A - A.T).max() < 1e-12 if A.nnz else True, "SurfaceMesh.adjacency: 대칭이 아님")


@dataclass
class Inclusion:
    """조직 속 단단한 내포물(구)."""

    center: np.ndarray  # (3,) [m]
    radius: float  # [m]
    logE: float

    def validate(self) -> None:
        _check_array("Inclusion.center", self.center, (3,), "f")
        _check(float(self.radius) > 0, "Inclusion.radius: 0 이하")
        _check_logE("Inclusion.logE", self.logE)


@dataclass
class Scene:
    """시뮬레이션 장면 1개(정답 포함). 정답 필드(gt_*)는 평가에만 쓰고 정책·지도에 넘기지 않는다."""

    scene_id: int
    organ: str
    background_logE: float
    inclusions: list[Inclusion]
    gt_abnormal: np.ndarray  # (N,) bool
    gt_logE: np.ndarray  # (N,) float
    seed: int
    mesh_id: str

    def validate(self, n_vertices: int | None = None) -> None:
        _check(self.organ in ORGANS, f"Scene.organ: {self.organ!r}는 ORGANS에 없음")
        _check_logE("Scene.background_logE", self.background_logE)
        for inc in self.inclusions:
            _check(isinstance(inc, Inclusion), "Scene.inclusions: Inclusion이 아닌 원소")
            inc.validate()
        n = n_vertices if n_vertices is not None else (self.gt_abnormal.shape[0] if isinstance(self.gt_abnormal, np.ndarray) else None)
        _check_array("Scene.gt_abnormal", self.gt_abnormal, (n,), "b")
        _check_array("Scene.gt_logE", self.gt_logE, (n,), "f")
        _check_logE("Scene.gt_logE", self.gt_logE)
        _check(isinstance(self.mesh_id, str) and self.mesh_id != "", "Scene.mesh_id: 빈 문자열")


@dataclass
class PressCommand:
    """한 번 누르기 명령. 꼭짓점 vertex_id에서 법선 반대 방향으로 누른다."""

    scene_id: int
    vertex_id: int
    max_depth_m: float
    max_force_N: float

    def validate(self, n_vertices: int | None = None) -> None:
        _check(int(self.vertex_id) >= 0, "PressCommand.vertex_id: 음수")
        if n_vertices is not None:
            _check(int(self.vertex_id) < n_vertices, "PressCommand.vertex_id: 꼭짓점 수 이상")
        _check(float(self.max_depth_m) > 0, "PressCommand.max_depth_m: 0 이하")
        _check(float(self.max_force_N) > 0, "PressCommand.max_force_N: 0 이하")


@dataclass
class PressResult:
    """누르기 결과: 힘-변위 곡선."""

    command: PressCommand
    depth_m: np.ndarray  # (T,)
    force_N: np.ndarray  # (T,)
    contact_ok: bool
    peak_force_N: float
    probe_radius_m: float
    poisson_ratio: float
    backend: str

    def validate(self) -> None:
        self.command.validate()
        _check_array("PressResult.depth_m", self.depth_m, (None,), "f")
        _check(self.depth_m.shape[0] >= 2, "PressResult.depth_m: 샘플이 2개 미만")
        _check_array("PressResult.force_N", self.force_N, self.depth_m.shape, "f")
        _check(bool(np.all(self.depth_m >= 0)), "PressResult.depth_m: 음수 깊이")
        _check(bool(np.all(self.depth_m <= self.command.max_depth_m * (1 + 1e-9))), "PressResult.depth_m: max_depth_m 초과")
        _check(np.isfinite(self.peak_force_N), "PressResult.peak_force_N: NaN 또는 inf")
        _check(float(self.probe_radius_m) > 0, "PressResult.probe_radius_m: 0 이하")
        _check(0.0 <= float(self.poisson_ratio) < 0.5, "PressResult.poisson_ratio: [0, 0.5) 밖")
        _check(isinstance(self.backend, str) and self.backend != "", "PressResult.backend: 빈 문자열")


@dataclass
class LocalStiffnessObs:
    """한 꼭짓점에서 느껴지는 강성의 추정값(내포물 자체 강성이 아님)."""

    vertex_id: int
    logE_hat: float
    sd_logE: float  # > 0
    method: str

    def validate(self) -> None:
        _check(int(self.vertex_id) >= 0, "LocalStiffnessObs.vertex_id: 음수")
        _check_logE("LocalStiffnessObs.logE_hat", self.logE_hat)
        _check(np.isfinite(self.sd_logE) and float(self.sd_logE) > 0, "LocalStiffnessObs.sd_logE: 0 이하 또는 NaN")
        _check(isinstance(self.method, str) and self.method != "", "LocalStiffnessObs.method: 빈 문자열")


@dataclass
class StiffnessMap:
    """3D 강성 지도: 꼭짓점별 log 강성 평균, 불확실성, 이상 확률.

    background_logE: 환자 배경 강성 (평균, 표준편차).
    observed_vertices: 지금까지 누른 꼭짓점을 누른 순서대로(중복 허용). n_obs == len(observed_vertices).
    """

    mesh_id: str
    mean_logE: np.ndarray  # (N,)
    sd_logE: np.ndarray  # (N,), > 0
    p_abnormal: np.ndarray  # (N,), [0, 1]
    background_logE: tuple[float, float]
    n_obs: int
    observed_vertices: list[int] = field(default_factory=list)

    def validate(self, n_vertices: int | None = None) -> None:
        n = n_vertices if n_vertices is not None else (self.mean_logE.shape[0] if isinstance(self.mean_logE, np.ndarray) else None)
        _check_array("StiffnessMap.mean_logE", self.mean_logE, (n,), "f")
        _check_array("StiffnessMap.sd_logE", self.sd_logE, (n,), "f")
        _check_array("StiffnessMap.p_abnormal", self.p_abnormal, (n,), "f")
        _check(bool(np.all(self.sd_logE > 0)), "StiffnessMap.sd_logE: 0 이하 값")
        _check(bool(np.all((self.p_abnormal >= 0) & (self.p_abnormal <= 1))), "StiffnessMap.p_abnormal: [0, 1] 밖")
        _check(len(self.background_logE) == 2, "StiffnessMap.background_logE: (평균, 표준편차)가 아님")
        _check_logE("StiffnessMap.background_logE[0]", self.background_logE[0])
        _check(float(self.background_logE[1]) > 0, "StiffnessMap.background_logE[1]: 표준편차 0 이하")
        _check(int(self.n_obs) == len(self.observed_vertices), "StiffnessMap: n_obs != len(observed_vertices)")
        _check(all(0 <= int(v) < len(self.mean_logE) for v in self.observed_vertices), "StiffnessMap.observed_vertices: 범위 밖")


# ---------------------------------------------------------------- 인터페이스


@runtime_checkable
class Tissue(Protocol):
    def reset(self, scene: Scene, mesh: SurfaceMesh) -> None: ...

    def press(self, cmd: PressCommand) -> PressResult: ...


@runtime_checkable
class LocalEstimator(Protocol):
    """estimate_local(result) -> LocalStiffnessObs 형태의 호출 가능 객체."""

    def __call__(self, result: PressResult) -> LocalStiffnessObs: ...


@runtime_checkable
class Mapper(Protocol):
    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> StiffnessMap: ...

    def update(self, obs: LocalStiffnessObs) -> StiffnessMap: ...


@runtime_checkable
class Policy(Protocol):
    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None: ...

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int: ...
