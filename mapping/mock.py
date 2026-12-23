"""C 추론·지도 목업: 관측값을 가까운 꼭짓점으로 퍼뜨리는 단순 Mapper.

실구현은 mapping/graph_gp.py(계층적 그래프 GP). 이 목업은 main이 언제나 돌게 하는 대체품이다.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from haptic.contracts import ORGANS, LocalStiffnessObs, OrganPrior, StiffnessMap, SurfaceMesh


def background_mixture(prior: OrganPrior) -> tuple[float, float]:
    """장기 확률로 섞은 배경 강성의 평균과 표준편차."""
    p = np.array([prior.organ_probs[o] for o in ORGANS])
    mu = np.array([prior.mu_logE[o] for o in ORGANS])
    sd = np.array([prior.sd_logE[o] for o in ORGANS])
    mean = float(p @ mu)
    var = float(p @ (sd**2 + mu**2) - mean**2)
    return mean, float(np.sqrt(max(var, 1e-12)))


class NearestMapper:
    def __init__(self, spread_radius_m: float = 0.005):
        self.spread_radius_m = spread_radius_m

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> StiffnessMap:
        self.mesh, self.prior = mesh, prior
        self.bg = background_mixture(prior)
        self.obs: list[LocalStiffnessObs] = []
        return self._map()

    def update(self, obs: LocalStiffnessObs) -> StiffnessMap:
        self.obs.append(obs)
        return self._map()

    def _map(self) -> StiffnessMap:
        n = self.mesh.n_vertices
        bg_mean, bg_sd = self.bg
        mean = np.full(n, bg_mean)
        sd = np.full(n, bg_sd)
        if self.obs:
            latest = {o.vertex_id: o for o in self.obs}  # 같은 꼭짓점은 마지막 관측
            ids = np.array(list(latest))
            d = np.linalg.norm(self.mesh.vertices[:, None, :] - self.mesh.vertices[ids][None, :, :], axis=2)
            nearest, dist = d.argmin(axis=1), d.min(axis=1)
            near = dist <= self.spread_radius_m
            mean[near] = [latest[ids[j]].logE_hat for j in nearest[near]]
            sd[near] = [latest[ids[j]].sd_logE for j in nearest[near]]
        k = np.log10(self.prior.abnormal_ratio)
        p = ndtr((mean - bg_mean - k) / np.sqrt(sd**2 + bg_sd**2))
        return StiffnessMap(
            mesh_id=self.mesh.mesh_id,
            mean_logE=mean,
            sd_logE=sd,
            p_abnormal=np.clip(p, 0.0, 1.0),
            background_logE=(bg_mean, bg_sd),
            n_obs=len(self.obs),
            observed_vertices=[o.vertex_id for o in self.obs],
        )
