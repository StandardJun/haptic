"""Exploration baseline 정책: 측지 거리 grid, gp_ucb. (random, gp_uncertainty는 explore/mock.py 것을 그대로 쓴다.)

남은 횟수를 아는 경계 찾기 gp_straddle_budget도 여기 있다.

아직 없는 것: 학습 정책(PPO), 여러 수 앞을 보는 계획.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from haptic.contracts import OrganPrior, StiffnessMap, SurfaceMesh
from explore.regions import NoContactCandidate, RegionAwarePolicy


class GeodesicGridPolicy(RegionAwarePolicy):
    """표면을 따라간 거리(변 길이 그래프의 최단 경로) 기준 farthest point sampling.

    첫 점은 메시 중심에 가장 가까운 꼭짓점. 이후 이미 누른 점들에서 가장 먼 꼭짓점.
    예산을 미리 알고 배치하는 것이 아니라서, 예산 N의 접촉점은 예산 2N의 앞쪽 N개와 같다.
    """

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        A = mesh.adjacency.tocoo()
        length = np.linalg.norm(mesh.vertices[A.row] - mesh.vertices[A.col], axis=1)
        self.graph = sp.csr_matrix((length, (A.row, A.col)), shape=A.shape)
        self.min_dist = np.full(mesh.n_vertices, np.inf)
        self.n_seen = 0

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        obs = smap.observed_vertices
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else np.arange(mesh.n_vertices)
        if not obs:
            return int(pool[np.linalg.norm(mesh.vertices[pool] - mesh.vertices.mean(axis=0), axis=1).argmin()])
        for v in obs[self.n_seen:]:
            self.min_dist = np.minimum(self.min_dist, dijkstra(self.graph, indices=int(v)))
        self.n_seen = len(obs)
        return int(pool[self.min_dist[pool].argmax()])


def _pick(score: np.ndarray, smap: StiffnessMap, mesh: SurfaceMesh, min_spacing_m: float, rng, candidates=None,
          allowed_vertex_ids: np.ndarray | None = None, rejected_vertex_ids: set[int] | None = None) -> int:
    """이미 누른 꼭짓점(과 그 주변 min_spacing_m 이내)을 빼고 점수가 가장 큰 꼭짓점. 동점이면 무작위.

    candidates: 접촉 영역(explore/regions.py)이 걸렸을 때 아직 안 누른 허용 꼭짓점.
    allowed_vertex_ids, rejected_vertex_ids: 정책 설정의 허용 목록과, 이번 장면에서 접촉 불가로 판정된 꼭짓점.
    둘 다 걸리면 교집합에서 고른다.
    """
    if candidates is not None:
        pool = candidates
        if allowed_vertex_ids is not None:
            pool = pool[np.isin(pool, allowed_vertex_ids)]
        if rejected_vertex_ids:
            pool = pool[~np.isin(pool, list(rejected_vertex_ids))]
        if not pool.size:
            raise NoContactCandidate("candidates_exhausted")
        if smap.observed_vertices and min_spacing_m > 0:
            d = np.linalg.norm(mesh.vertices[pool, None, :] - mesh.vertices[smap.observed_vertices][None, :, :], axis=2).min(axis=1)
            # Spacing is a preference. Relax it only within the allowed pool.
            if (d >= min_spacing_m).any():
                pool = pool[d >= min_spacing_m]
        best = pool[score[pool] >= score[pool].max() - 1e-12]
        return int(rng.choice(best))
    score = score.copy()
    if allowed_vertex_ids is not None:
        allowed = np.zeros(mesh.n_vertices, dtype=bool)
        allowed[allowed_vertex_ids] = True
        score[~allowed] = -np.inf
    if rejected_vertex_ids:
        score[list(rejected_vertex_ids)] = -np.inf
    restricted = allowed_vertex_ids is not None or bool(rejected_vertex_ids)
    obs = smap.observed_vertices
    if obs and (restricted or len(obs) < mesh.n_vertices):
        score[obs] = -np.inf
        if min_spacing_m > 0:
            d = np.linalg.norm(mesh.vertices[:, None, :] - mesh.vertices[obs][None, :, :], axis=2).min(axis=1)
            if ((d >= min_spacing_m) & np.isfinite(score)).any():
                score[d < min_spacing_m] = -np.inf
    if restricted and not np.isfinite(score).any():
        raise ValueError("No unobserved allowed contact vertices remain")
    best = np.flatnonzero(score >= score.max() - 1e-12)
    return int(rng.choice(best))


class UCBPolicy(RegionAwarePolicy):
    """점수 = p_abnormal + beta · sd_logE / max(sd_logE).

    p_abnormal 항은 이상해 보이는 곳 주변을 더 누르게 하고(활용), sd 항은 모르는 곳을 누르게 한다(탐색).
    min_spacing_m > 0이면 이미 누른 점에서 그 거리 안은 다시 누르지 않는다(접촉 몰림 방지).
    """

    def __init__(self, beta: float = 1.0, min_spacing_m: float = 0.0, seed: int = 0):
        self.beta = beta
        self.min_spacing_m = min_spacing_m
        self.rng = np.random.default_rng(seed)

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        pass

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        score = smap.p_abnormal + self.beta * smap.sd_logE / smap.sd_logE.max()
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else None
        return _pick(score, smap, mesh, self.min_spacing_m, self.rng, pool)


class StraddlePolicy(RegionAwarePolicy):
    """경계 찾기(level-set estimation, straddle 휴리스틱): 점수 = kappa · sd − |평균 − 배경 − log10 k|.

    "이상인지 아닌지 가장 애매한 곳"을 누른다. 문턱(배경의 k배)에 가깝고 불확실한 꼭짓점일수록 점수가 높다.
    이미 확실히 이상이거나 확실히 정상인 곳은 다시 누르지 않으므로, 찾은 내포물 한가운데에 접촉이 몰리지 않는다.
    """

    def __init__(self, kappa: float = 1.96, min_spacing_m: float = 0.0, seed: int = 0):
        self.kappa = kappa
        self.min_spacing_m = min_spacing_m
        self.rng = np.random.default_rng(seed)

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        pass

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else None
        return _pick(self.kappa * smap.sd_logE - margin, smap, mesh, self.min_spacing_m, self.rng, pool)


class BudgetStraddlePolicy(RegionAwarePolicy):
    """남은 접촉 횟수를 아는 경계 찾기. 점수 = kappa(남은 횟수) · sd − |평균 − 배경 − log10 k| + 덮기 항.

    gp_straddle은 kappa가 고정이라 "넓게 살피기"와 "찾은 혹의 경계 다듬기"의 비율이 예산과 무관하다.
    여기서는 남은 횟수가 많으면 kappa를 키워 넓게 살피고, 얼마 안 남으면 kappa_end로 줄여 경계를 다듬는다.
        kappa(left) = kappa_end + (kappa_far − kappa_end) · min(1, (left − 1) / (horizon − 1)) ** power
    cover_weight > 0이면 "가장 가까운 누른 점까지의 거리"(최댓값으로 나눈 값)에 비례한 점수를 남은 횟수 비율만큼 더한다.
    지도의 sd와 무관한 탐색 항이라서, 지도가 길이 척도를 길게 잡아 sd가 일찍 작아져도 안 누른 곳을 살핀다.
    allowed_vertex_ids를 지정하면 원본 메시의 해당 꼭짓점만 접촉 후보가 된다.
    접촉 불가로 기록한 꼭짓점은 현재 장면의 후보에서 제외한다.
    """

    def __init__(self, kappa_end: float = 1.96, kappa_far: float = 8.0, horizon: int = 40, power: float = 1.0,
                 cover_weight: float = 0.0, min_spacing_m: float = 0.0, seed: int = 0,
                 allowed_vertex_ids: list[int] | None = None):
        self.kappa_end = kappa_end
        self.kappa_far = kappa_far
        self.horizon = max(int(horizon), 2)
        self.power = power
        self.cover_weight = cover_weight
        self.min_spacing_m = min_spacing_m
        self.rng = np.random.default_rng(seed)
        self.allowed_vertex_ids = None
        self.rejected_vertex_ids: set[int] = set()
        if allowed_vertex_ids is not None:
            ids = np.asarray(allowed_vertex_ids, dtype=object)
            if ids.ndim != 1 or not ids.size or any(
                isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in ids
            ):
                raise ValueError("allowed_vertex_ids must be a nonempty list of integer vertex IDs")
            self.allowed_vertex_ids = np.asarray(ids, dtype=np.intp)

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        self.rejected_vertex_ids.clear()
        ids = self.allowed_vertex_ids
        if ids is not None and (ids.min() < 0 or ids.max() >= mesh.n_vertices):
            raise ValueError("allowed_vertex_ids contains a vertex outside the mesh")

    def reject_vertex(self, vertex_id: int) -> None:
        self.rejected_vertex_ids.add(vertex_id)

    def kappa(self, budget_left: int) -> float:
        frac = min(1.0, max(0.0, (budget_left - 1) / (self.horizon - 1)))
        return self.kappa_end + (self.kappa_far - self.kappa_end) * frac ** self.power

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh, prior: OrganPrior, budget_left: int) -> int:
        margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
        score = self.kappa(budget_left) * smap.sd_logE - margin
        obs = smap.observed_vertices
        if self.cover_weight > 0 and obs:
            d = np.linalg.norm(mesh.vertices[:, None, :] - mesh.vertices[obs][None, :, :], axis=2).min(axis=1)
            frac = min(1.0, max(0.0, (budget_left - 1) / (self.horizon - 1)))
            score = score + self.cover_weight * frac * d / max(d.max(), 1e-12)
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else None
        return _pick(score, smap, mesh, self.min_spacing_m, self.rng, pool,
                     allowed_vertex_ids=self.allowed_vertex_ids, rejected_vertex_ids=self.rejected_vertex_ids)
