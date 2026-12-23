"""Exploration 목업: random, grid, gp_uncertainty 기준선 정책의 단순판.

grid는 3D 직선 거리 기준 farthest point sampling이다. 곡면에서는 측지 거리로 바꿔야 한다(explore/policies.py의 grid_geodesic).
gp_ucb는 아직 없다.
"""

from __future__ import annotations

import numpy as np

from haptic.contracts import OrganPrior, StiffnessMap, SurfaceMesh
from explore.regions import RegionAwarePolicy


class RandomPolicy(RegionAwarePolicy):
    """아직 누르지 않은 꼭짓점 중 무작위."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        pass

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        if self.has_contact_region:
            return int(self.rng.choice(self.contact_candidates(smap, mesh)))
        free = np.setdiff1d(np.arange(mesh.n_vertices), smap.observed_vertices)
        pool = free if len(free) else np.arange(mesh.n_vertices)
        return int(self.rng.choice(pool))


class GridPolicy(RegionAwarePolicy):
    """첫 점은 메시 중심에 가장 가까운 꼭짓점, 이후 이미 누른 점들에서 가장 먼 꼭짓점."""

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        pass

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        V = mesh.vertices
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else np.arange(mesh.n_vertices)
        if not smap.observed_vertices:
            return int(pool[np.linalg.norm(V[pool] - V.mean(axis=0), axis=1).argmin()])
        d = np.linalg.norm(V[pool, None, :] - V[smap.observed_vertices][None, :, :], axis=2).min(axis=1)
        return int(pool[d.argmax()])


class UncertaintyPolicy(RegionAwarePolicy):
    """sd_logE가 가장 큰 꼭짓점. 동점이면 무작위."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        pass

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        sd = smap.sd_logE
        if self.has_contact_region:
            pool = self.contact_candidates(smap, mesh)
            best = pool[sd[pool] >= sd[pool].max() - 1e-12]
            return int(self.rng.choice(best))
        best = np.flatnonzero(sd >= sd.max() - 1e-12)
        return int(self.rng.choice(best))
