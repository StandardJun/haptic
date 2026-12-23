"""B 접촉 물리 목업: 무작위 장면 생성, Hertz 식 조직, Hertz 최소제곱 국소 강성 추정.

실구현으로 바꿀 때: surrogate/fem 백엔드는 같은 Tissue 인터페이스(reset, press)로 새 파일에 만들고
haptic/registry.py의 tissue에 등록한다. 장면 생성 규칙은 contact/CLAUDE.md "장면 생성"을 따른다.
"""

from __future__ import annotations

import numpy as np

from haptic.contracts import (
    Inclusion,
    LocalStiffnessObs,
    OrganPrior,
    PressCommand,
    PressResult,
    Scene,
    SurfaceMesh,
)


def hertz_force(E_pa, depth_m, probe_radius_m: float, poisson_ratio: float):
    """강체 구 압자의 Hertz 식 F = (4/3)·E/(1−ν²)·√R·δ^(3/2) [N]."""
    return (4.0 / 3.0) * np.asarray(E_pa) / (1.0 - poisson_ratio**2) * np.sqrt(probe_radius_m) * np.asarray(depth_m) ** 1.5


def ray_hits_inclusion(mesh: SurfaceMesh, inc: Inclusion, max_dist_m: float) -> np.ndarray:
    """꼭짓점에서 법선 반대 방향 광선이 max_dist_m 안에서 내포물 구와 만나는지. (N,) bool."""
    P, D = mesh.vertices, -mesh.normals
    w = inc.center[None, :] - P
    t = np.einsum("ij,ij->i", w, D)  # 광선 위에서 구 중심에 가장 가까운 지점까지 거리
    d2 = np.einsum("ij,ij->i", w, w) - t**2  # 광선과 구 중심 사이 거리²
    r2 = inc.radius**2
    t_hit = t - np.sqrt(np.clip(r2 - d2, 0.0, None))  # 첫 교차점
    inside = np.einsum("ij,ij->i", w, w) <= r2
    return inside | ((d2 <= r2) & (t_hit >= 0) & (t_hit <= max_dist_m))


class MockSceneGenerator:
    """contact/CLAUDE.md "장면 생성"의 단순판.

    depth_m은 표면에서 내포물 윗면까지의 깊이로 해석한다(중심 깊이 = depth + radius).
    이렇게 해야 반지름 10 mm, 깊이 5 mm여도 내포물이 표면을 뚫지 않는다.
    """

    def __init__(
        self,
        organs: tuple[str, ...] = ("liver", "spleen", "pancreas"),
        atypical_frac: float = 0.2,
        atypical_shift: float = 0.5,
        max_inclusions: int = 2,
        radius_m: tuple[float, float] = (0.005, 0.010),
        depth_m: tuple[float, float] = (0.005, 0.020),
        stiffness_ratio: tuple[float, float] = (3.0, 10.0),
        max_ray_m: float = 0.025,
        scene_id_start: int = 0,
        table_mu_offset: dict[str, float] | None = None,
        table_sd_scale: float = 1.0,
        atypical_shift_sd: float = 0.0,
    ):
        # 아래 셋은 "모델이 아는 표와 실제 모집단이 어긋난" 장면을 만들 때 쓴다(docs/DECISIONS.md D-014). 기본값이면 표 그대로.
        self.table_mu_offset = dict(table_mu_offset or {})  # 장기 → 실제 모집단 평균 − 표의 평균 [log10 Pa]
        self.table_sd_scale = table_sd_scale  # 실제 모집단 표준편차 / 표의 표준편차
        self.atypical_shift_sd = atypical_shift_sd  # 비전형 상승폭의 장면 간 표준편차 [log10 Pa]
        self.organs = tuple(organs)
        self.atypical_frac = atypical_frac
        self.atypical_shift = atypical_shift
        self.max_inclusions = max_inclusions
        self.radius_m = radius_m
        self.depth_m = depth_m
        self.stiffness_ratio = stiffness_ratio
        self.max_ray_m = max_ray_m
        self.scene_id_start = scene_id_start

    def generate(self, mesh: SurfaceMesh, table: OrganPrior, n: int, seed: int) -> list[Scene]:
        return [self._one(mesh, table, self.scene_id_start + i, seed) for i in range(n)]

    def _one(self, mesh: SurfaceMesh, table: OrganPrior, scene_id: int, seed: int) -> Scene:
        rng = np.random.default_rng([seed, scene_id])
        organ = str(rng.choice(self.organs))
        bg = rng.normal(table.mu_logE[organ] + self.table_mu_offset.get(organ, 0.0), table.sd_logE[organ] * self.table_sd_scale)
        if rng.random() < self.atypical_frac:
            bg += self.atypical_shift
            if self.atypical_shift_sd > 0:  # 별도 난수열: 기본 설정의 장면이 바뀌지 않게
                bg += np.random.default_rng([seed, scene_id, 1]).normal(0.0, self.atypical_shift_sd)

        inclusions = []
        for _ in range(rng.integers(0, self.max_inclusions + 1)):
            v = rng.integers(mesh.n_vertices)
            r = rng.uniform(*self.radius_m)
            depth = rng.uniform(*self.depth_m)
            center = mesh.vertices[v] - mesh.normals[v] * (depth + r)
            # 배수는 항상 이상 판정 배수 k보다 크게(3~10배 > k=2)
            ratio = max(rng.uniform(*self.stiffness_ratio), table.abnormal_ratio * 1.01)
            inclusions.append(Inclusion(center=center.astype(np.float64), radius=float(r), logE=float(bg + np.log10(ratio))))

        gt_abnormal = np.zeros(mesh.n_vertices, dtype=bool)
        gt_logE = np.full(mesh.n_vertices, bg, dtype=np.float64)
        for inc in inclusions:
            hit = ray_hits_inclusion(mesh, inc, self.max_ray_m)
            gt_abnormal |= hit
            gt_logE[hit] = np.maximum(gt_logE[hit], inc.logE)  # 겹치면 더 단단한 쪽

        return Scene(
            scene_id=int(scene_id),
            organ=organ,
            background_logE=float(bg),
            inclusions=inclusions,
            gt_abnormal=gt_abnormal,
            gt_logE=gt_logE,
            seed=int(seed),
            mesh_id=mesh.mesh_id,
        )


class MockTissue:
    """꼭짓점의 gt_logE로 Hertz 힘을 계산하고 잡음을 더한다. 내포물 깊이 효과는 없다(목업)."""

    backend = "mock"

    def __init__(
        self,
        probe_radius_m: float = 0.005,
        poisson_ratio: float = 0.45,
        n_samples: int = 20,
        noise_rel: float = 0.03,
        noise_abs_N: float = 1e-3,
        seed: int = 0,
    ):
        self.probe_radius_m = probe_radius_m
        self.poisson_ratio = poisson_ratio
        self.n_samples = n_samples
        self.noise_rel = noise_rel
        self.noise_abs_N = noise_abs_N
        self.seed = seed
        self.scene: Scene | None = None

    def reset(self, scene: Scene, mesh: SurfaceMesh) -> None:
        self.scene, self.mesh = scene, mesh
        self.rng = np.random.default_rng([self.seed, scene.scene_id])

    def press(self, cmd: PressCommand) -> PressResult:
        assert self.scene is not None, "reset()을 먼저 호출"
        E = 10.0 ** self.scene.gt_logE[cmd.vertex_id]
        depth = np.linspace(0.0, cmd.max_depth_m, self.n_samples)
        f_true = hertz_force(E, depth, self.probe_radius_m, self.poisson_ratio)
        keep = f_true <= cmd.max_force_N  # 힘 한계에 닿으면 거기서 멈춤
        keep[:2] = True
        depth, f_true = depth[keep], f_true[keep]
        noise_sd = self.noise_rel * f_true + self.noise_abs_N
        force = f_true + self.rng.normal(0.0, 1.0, size=f_true.shape) * noise_sd
        return PressResult(
            command=cmd,
            depth_m=depth,
            force_N=force,
            contact_ok=True,
            peak_force_N=float(force.max()),
            probe_radius_m=self.probe_radius_m,
            poisson_ratio=self.poisson_ratio,
            backend=self.backend,
        )


class HertzLSEstimator:
    """힘-변위 곡선을 Hertz 식에 최소제곱 피팅. F = E·a(δ)라 E에 대해 선형이다.

    sd_logE는 잔차에서 E의 표준오차를 구해 log10으로 옮긴 값. 과신을 막으려고 sd_floor 아래로는 안 내린다.
    """

    method = "hertz_ls"

    def __init__(self, sd_floor: float = 0.02):
        self.sd_floor = sd_floor

    def __call__(self, result: PressResult) -> LocalStiffnessObs:
        a = hertz_force(1.0, result.depth_m, result.probe_radius_m, result.poisson_ratio)
        F = result.force_N
        saa = float(np.dot(a, a))
        E_hat = max(float(np.dot(a, F)) / saa, 10.0)  # 10 Pa 아래는 피팅 실패로 보고 바닥값
        dof = max(len(F) - 1, 1)
        resid_sd = float(np.sqrt(np.sum((F - E_hat * a) ** 2) / dof))
        sd_E = resid_sd / np.sqrt(saa)
        sd_logE = max(sd_E / (E_hat * np.log(10.0)), self.sd_floor)
        return LocalStiffnessObs(
            vertex_id=int(result.command.vertex_id),
            logE_hat=float(np.log10(E_hat)),
            sd_logE=float(sd_logE),
            method=self.method,
        )
