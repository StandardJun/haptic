"""D policies constrained before ranking to A's registered contact candidates.

The full mesh/map is retained. Empty or exhausted regions stop; no selected
vertex is replaced after a policy decision. No scene/lesion truth is an input.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.special import ndtr, ndtri

from explore.regions import RegionAwarePolicy, NoContactCandidate
from explore.mock import RandomPolicy, UncertaintyPolicy
from explore.policies import GeodesicGridPolicy, UCBPolicy, StraddlePolicy, BudgetStraddlePolicy
from explore.early_boundary_selector import EarlyBoundarySelectorPolicy
from explore.early_info_policy import EarlyInfoStraddlePolicy, binary_entropy
from explore.first_five_recovery_policy import RecoveringFirstFivePolicy


class _RegionPool(RegionAwarePolicy):
    def _pool(self, smap, mesh, spacing=0.):
        if self.has_contact_region:
            pool = self.contact_candidates(smap, mesh)
        else:
            pool = np.setdiff1d(np.arange(mesh.n_vertices), smap.observed_vertices)
            if not len(pool):
                raise NoContactCandidate('candidates_exhausted')
        if spacing > 0 and smap.observed_vertices:
            distance = np.linalg.norm(mesh.vertices[pool, None] -
                mesh.vertices[smap.observed_vertices][None], axis=2).min(axis=1)
            if np.any(distance >= spacing):
                pool = pool[distance >= spacing]
        return pool

    def _pick(self, score, smap, mesh, spacing=0.):
        pool = self._pool(smap, mesh, spacing)
        best = pool[score[pool] >= score[pool].max() - 1e-12]
        return int(self.rng.choice(best))

    @property
    def _full_region(self):
        return not self.has_contact_region or bool(self._contact_region.allowed_vertices.all())


class RegionRandomPolicy(_RegionPool, RandomPolicy):
    def select(self, smap, mesh, prior, budget_left):
        return int(self.rng.choice(self._pool(smap, mesh)))


class RegionGridPolicy(_RegionPool, GeodesicGridPolicy):
    def select(self, smap, mesh, prior, budget_left):
        pool = self._pool(smap, mesh)
        if not smap.observed_vertices:
            distance = np.linalg.norm(mesh.vertices[pool] - mesh.vertices.mean(axis=0), axis=1)
            return int(pool[distance.argmin()])
        for vertex in smap.observed_vertices[self.n_seen:]:
            self.min_dist = np.minimum(self.min_dist, dijkstra(self.graph, indices=int(vertex)))
        self.n_seen = len(smap.observed_vertices)
        return int(pool[self.min_dist[pool].argmax()])


class RegionUncertaintyPolicy(_RegionPool, UncertaintyPolicy):
    def select(self, smap, mesh, prior, budget_left):
        return self._pick(smap.sd_logE, smap, mesh)


class RegionUCBPolicy(_RegionPool, UCBPolicy):
    def select(self, smap, mesh, prior, budget_left):
        score = smap.p_abnormal + self.beta * smap.sd_logE / smap.sd_logE.max()
        return self._pick(score, smap, mesh, self.min_spacing_m)


class _RegionBoundaryPolicy(_RegionPool, StraddlePolicy):
    def select(self, smap, mesh, prior, budget_left):
        margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
        return self._pick(self.kappa * smap.sd_logE - margin, smap, mesh, self.min_spacing_m)


def _budget_select(policy, smap, mesh, prior, budget_left):
    margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
    score = policy.kappa(budget_left) * smap.sd_logE - margin
    if policy.cover_weight > 0 and smap.observed_vertices:
        distance = np.linalg.norm(mesh.vertices[:, None] -
            mesh.vertices[smap.observed_vertices][None], axis=2).min(axis=1)
        fraction = min(1., max(0., (budget_left - 1) / (policy.horizon - 1)))
        score = score + policy.cover_weight * fraction * distance / max(distance.max(), 1e-12)
    return policy._pick(score, smap, mesh, policy.min_spacing_m)


class RegionBudgetPolicy(_RegionPool, BudgetStraddlePolicy):
    def select(self, smap, mesh, prior, budget_left):
        return _budget_select(self, smap, mesh, prior, budget_left)


class RegionEarlyPolicy(_RegionPool, EarlyBoundarySelectorPolicy):
    """Unchanged routing rules; observable fractions and experts use the region."""
    def __init__(self, seed=0, **kwargs):
        super().__init__(seed=seed, **kwargs)
        kappa = self.experts['boundary'].kappa
        self.experts = {'coverage': RegionGridPolicy(),
                        'uncertainty': RegionUncertaintyPolicy(seed=seed),
                        'boundary': _RegionBoundaryPolicy(kappa=kappa, seed=seed)}

    def set_contact_region(self, region):
        super().set_contact_region(region)
        for expert in self.experts.values():
            expert.set_contact_region(region)

    def features(self, smap, mesh):
        pool = self._pool(smap, mesh)
        if self._full_region:
            return EarlyBoundarySelectorPolicy.features(self, smap, mesh)
        if smap.observed_vertices:
            distance = np.linalg.norm(mesh.vertices[pool, None] -
                mesh.vertices[smap.observed_vertices][None], axis=2).min(axis=1)
            uncovered = float(np.mean(distance > self.coverage_radius_m))
        else:
            uncovered = 1.
        probability = smap.p_abnormal[pool]
        self._probe_boundary_vertices = 0
        if self.variant == 'probe' and 0 < smap.n_obs < self.early_steps:
            self._probe_boundary_vertices = int(np.count_nonzero(
                (probability >= self.probe_boundary_low) & (probability <= self.boundary_high)))
        return dict(peak_probability=float(probability.max()),
            boundary_vertices=int(np.count_nonzero((probability >= self.boundary_low) &
                                                   (probability <= self.boundary_high))),
            uncertain_fraction=float(np.mean(smap.sd_logE[pool] >= self.sd_threshold)),
            mean_sd=float(smap.sd_logE[pool].mean()), uncovered_fraction=uncovered,
            belief_change=1. if self._previous_p is None else
                float(np.abs(smap.p_abnormal[pool] - self._previous_p[pool]).mean()))


class RegionScheduledPolicy(_RegionPool, RecoveringFirstFivePolicy):
    """Same focus/information/PR phases, with ranking restricted to candidates."""
    def reset(self, mesh, prior):
        super().reset(mesh, prior)
        if self.info_weight == 0 or self._full_region:
            self._region_anchors = None
            return
        self._contact_region.validate_mesh(mesh)
        pool = np.flatnonzero(self._contact_region.allowed_vertices)
        if not len(pool):
            self._region_anchors = np.array([], dtype=int)
            return
        centre = int(pool[np.linalg.norm(mesh.vertices[pool] - mesh.vertices.mean(axis=0), axis=1).argmin()])
        anchors = [centre]
        nearest = np.sum((mesh.vertices[pool] - mesh.vertices[centre]) ** 2, axis=1)
        for _ in range(min(len(pool), self.candidate_count) - 1):
            nearest[np.isin(pool, anchors)] = -np.inf
            vertex = int(pool[nearest.argmax()])
            anchors.append(vertex)
            nearest = np.minimum(nearest, np.sum((mesh.vertices[pool] - mesh.vertices[vertex]) ** 2, axis=1))
        self._region_anchors = np.asarray(anchors, dtype=int)

    def expected_gain(self, smap, candidates):
        if self._full_region:
            return EarlyInfoStraddlePolicy.expected_gain(self, smap, candidates)
        probability = np.clip(smap.p_abnormal, 1e-9, 1 - 1e-9)
        sd = np.maximum(smap.sd_logE, 1e-8)
        active = self._contact_region.allowed_vertices.copy()
        active[smap.observed_vertices] = False
        if not active.any():
            return np.zeros(len(candidates))
        latent_mean = ndtri(probability) * sd
        covariance = self._rho[np.ix_(active, candidates)] * sd[active, None] * sd[candidates][None]
        observation_var = sd[candidates] ** 2 + self.observation_sd ** 2
        future_sd = np.sqrt(np.maximum(sd[active, None] ** 2 - covariance ** 2 / observation_var[None], 1e-16))
        future_mean = latent_mean[active, None, None] + covariance[:, :, None] / np.sqrt(observation_var)[None, :, None] * self.nodes[None, None]
        future_probability = ndtr(future_mean / future_sd[:, :, None])
        entropy = binary_entropy(future_probability) @ self.weights
        return np.maximum((binary_entropy(probability[active])[:, None] - entropy).mean(axis=0), 0.)

    def select(self, smap, mesh, prior, budget_left):
        self._pool(smap, mesh)  # Empty/exhausted even if a legacy path could repeat.
        if self._full_region:
            return RecoveringFirstFivePolicy.select(self, smap, mesh, prior, budget_left)
        if self.pr_after_focus and smap.n_obs >= self.focus_until:
            vertex = _budget_select(self, smap, mesh, prior, budget_left)
            self.last_diagnostics = dict(phase='global_pr_recovery', kappa=self.kappa(budget_left))
            return vertex
        margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
        if self.explore_contacts <= smap.n_obs < self.focus_until:
            self.last_diagnostics = dict(phase='brief_boundary_focus', kappa=self.focus_kappa, contact=smap.n_obs + 1)
            return self._pick(self.focus_kappa * smap.sd_logE - margin, smap, mesh, self.min_spacing_m)
        weight = self.info_weight * max(0., 1 - smap.n_obs / self.early_steps)
        if weight == 0:
            self.last_diagnostics = dict(weight=0., delegated_to_pr7=True, phase='reference_policy')
            return _budget_select(self, smap, mesh, prior, budget_left)
        pool = self._pool(smap, mesh, self.min_spacing_m)
        allowed = np.zeros(mesh.n_vertices, bool)
        allowed[pool] = True
        base = self.kappa(budget_left) * smap.sd_logE - margin
        shuffled = self.rng.permutation(pool)
        ranked = shuffled[np.argsort(-base[shuffled], kind='stable')]
        first = list(ranked[:max(1, self.candidate_count // 2)])
        anchors = self._anchors if self._region_anchors is None else self._region_anchors
        candidates = np.asarray(list(dict.fromkeys(first + [int(v) for v in anchors if allowed[v]] +
                                  list(ranked)))[:self.candidate_count], dtype=int)
        gains = self.expected_gain(smap, candidates)
        if gains.max() <= 1e-12:
            return self._pick(base, smap, mesh, self.min_spacing_m)
        normalized = base[candidates]
        normalized = (normalized - normalized.min()) / max(float(np.ptp(normalized)), 1e-12)
        score = np.full(mesh.n_vertices, -np.inf)
        score[candidates] = normalized + weight * gains / gains.max()
        self.last_diagnostics = dict(weight=weight, candidate_count=len(candidates),
            max_proxy_gain_bits=float(gains.max()), delegated_to_pr7=False, phase='reference_policy')
        return self._pick(score, smap, mesh, self.min_spacing_m)
