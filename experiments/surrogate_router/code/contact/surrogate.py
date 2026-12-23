"""B 접촉 baseline: 해석식 서로게이트 조직.

목업과의 차이: 내포물이 깊을수록, 작을수록, 옆으로 비켜 누를수록 약하게 느껴진다.

    E_app(δ) = E_bg · (1 + Σ_i (ratio_i − 1) · w_i(δ))
    w_i(δ)   = exp(−h_i / (c_d · a)) · exp(−½ (d_i / (c_l · (r_i + a)))²),   a = √(R δ) (접촉 반경)
    F(δ)     = Hertz(E_app(δ), δ)

h_i는 누르는 축을 따라 잰 내포물 윗면 깊이, d_i는 누르는 축과 내포물 중심 사이 거리, r_i는 내포물 반지름.
깊게 누를수록 접촉 반경이 커져 더 깊은 곳까지 느낀다.

!! c_d(depth_scale = 4), c_l(lateral_scale = 0.5)는 임시값이다. 물리적으로 검증되지 않았다.
결과가 c_d에 매우 민감하다: 모든 꼭짓점을 눌러도 얻는 Dice 상한이 c_d = 2면 0.31, 4면 0.81이다
(python -m contact.detectability, docs/DECISIONS.md D-008).
B 담당이 FEM 결과에 맞춰 보정한다(contact/CLAUDE.md "surrogate: FEM 결과로 보정").
바닥 효과(유한 두께)는 없다.
"""

from __future__ import annotations

import numpy as np

from contact.mock import hertz_force
from haptic.contracts import PressCommand, PressResult, Scene, SurfaceMesh


class SurrogateTissue:
    backend = "surrogate"

    def __init__(
        self,
        probe_radius_m: float = 0.005,
        poisson_ratio: float = 0.45,
        n_samples: int = 20,
        noise_rel: float = 0.03,
        noise_abs_N: float = 1e-3,
        depth_scale: float = 4.0,
        lateral_scale: float = 0.5,
        seed: int = 0,
    ):
        self.probe_radius_m = probe_radius_m
        self.poisson_ratio = poisson_ratio
        self.n_samples = n_samples
        self.noise_rel = noise_rel
        self.noise_abs_N = noise_abs_N
        self.depth_scale = depth_scale
        self.lateral_scale = lateral_scale
        self.seed = seed
        self.scene: Scene | None = None

    def reset(self, scene: Scene, mesh: SurfaceMesh) -> None:
        self.scene = scene
        self.rng = np.random.default_rng([self.seed, scene.scene_id])
        P, D = mesh.vertices, -mesh.normals
        self._geom = []  # 내포물별 (윗면 깊이 h (N,), 축 거리 d (N,), 반지름, 강성 배수 − 1)
        for inc in scene.inclusions:
            w = inc.center[None, :] - P
            t = np.einsum("ij,ij->i", w, D)
            d = np.sqrt(np.clip(np.einsum("ij,ij->i", w, w) - t**2, 0.0, None))
            h = np.where(t > 0, np.clip(t - inc.radius, 0.0, None), np.inf)  # 표면 바깥쪽이면 느끼지 못함
            self._geom.append((h, d, inc.radius, 10.0 ** (inc.logE - scene.background_logE) - 1.0))

    def apparent_E(self, vertex_id: int, depth_m) -> np.ndarray:
        """누른 깊이별 겉보기 강성 [Pa]."""
        a = np.sqrt(self.probe_radius_m * np.maximum(np.asarray(depth_m, dtype=float), 1e-12))
        gain = np.zeros_like(a)
        for h, d, r, excess in self._geom:
            gain += excess * np.exp(-h[vertex_id] / (self.depth_scale * a)) * np.exp(-0.5 * (d[vertex_id] / (self.lateral_scale * (r + a))) ** 2)
        return 10.0**self.scene.background_logE * (1.0 + gain)

    def press(self, cmd: PressCommand) -> PressResult:
        assert self.scene is not None, "reset()을 먼저 호출"
        depth = np.linspace(0.0, cmd.max_depth_m, self.n_samples)
        f_true = hertz_force(self.apparent_E(cmd.vertex_id, depth), depth, self.probe_radius_m, self.poisson_ratio)
        keep = f_true <= cmd.max_force_N  # 힘 한계에 닿으면 거기서 멈춤
        keep[:2] = True
        depth, f_true = depth[keep], f_true[keep]
        force = f_true + self.rng.normal(0.0, 1.0, size=f_true.shape) * (self.noise_rel * f_true + self.noise_abs_N)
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
