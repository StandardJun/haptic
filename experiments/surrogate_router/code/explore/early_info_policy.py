"""Early entropy-reduction proxy added to the unchanged budget Straddle policy.

The shared map exposes marginal probabilities/SD, not posterior covariances.
Look-ahead therefore uses an explicitly approximate Gaussian/probit spatial
surrogate. It is not an exact hypothetical update of the hierarchical mapper.
No ground truth, oracle Dice, or future actual observations enter selection.
"""
from __future__ import annotations

import hashlib
from numbers import Integral

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr, ndtri

from explore.policies import BudgetStraddlePolicy, _pick


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class EarlyInfoStraddlePolicy(BudgetStraddlePolicy):
    """Blend normalized Straddle and expected entropy reduction for 10 contacts.

    Proxy latent X_i has mean Phi^-1(p_i)*sd_i, variance sd_i^2, and covariance
    exp(-distance^2/(2*l^2))*sd_i*sd_j. For candidate j, integrate the conditional
    binary entropy over Gaussian observations Y_j=X_j+epsilon. This defines an
    internally coherent proxy, but its spatial covariance is not C's posterior.
    The entropy term fades to zero after early_steps; later selection delegates
    directly to PR #7. info_weight=0 exactly reproduces PR #7, including RNG use.
    """

    def __init__(self, info_weight=0.5, early_steps=10, candidate_count=16,
                 spatial_scale_m=0.016, observation_sd=0.05, quadrature_points=8,
                 kappa_end=1.0, kappa_far=16.0, horizon=40, power=1.0,
                 min_spacing_m=0.0, seed=0):
        for name, x in (("info_weight", info_weight), ("spatial_scale_m", spatial_scale_m),
                        ("observation_sd", observation_sd)):
            if not np.isfinite(x) or x < 0 or (name != "info_weight" and x == 0):
                raise ValueError(f"Invalid {name}")
        for name, x in (("early_steps", early_steps), ("candidate_count", candidate_count),
                        ("quadrature_points", quadrature_points)):
            if isinstance(x, bool) or not isinstance(x, Integral) or x < (1 if name == "early_steps" else 2):
                raise ValueError(f"Invalid {name}")
        if quadrature_points % 2 or quadrature_points > 32:
            raise ValueError("Use an even quadrature order between 2 and 32")
        super().__init__(kappa_end=kappa_end, kappa_far=kappa_far, horizon=horizon,
                         power=power, min_spacing_m=min_spacing_m, seed=seed)
        self.info_weight = float(info_weight)
        self.early_steps, self.candidate_count = int(early_steps), int(candidate_count)
        self.spatial_scale_m, self.observation_sd = float(spatial_scale_m), float(observation_sd)
        nodes, weights = hermgauss(quadrature_points)
        self.nodes, self.weights = nodes * np.sqrt(2), weights / np.sqrt(np.pi)
        self._geometry_key = None
        self.last_diagnostics = {}

    def reset(self, mesh, prior):
        self.last_diagnostics = {}
        if self.info_weight == 0:
            return
        key = (mesh.mesh_id, hashlib.sha256(mesh.vertices.tobytes()).digest())
        if key == self._geometry_key:
            return
        delta = mesh.vertices[:, None, :] - mesh.vertices[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", delta, delta)
        self._rho = np.exp(-0.5 * d2 / self.spatial_scale_m**2)
        # A fixed spatial spread supplements the highest Straddle candidates.
        center = int(np.linalg.norm(mesh.vertices - mesh.vertices.mean(axis=0), axis=1).argmin())
        anchors, nearest = [center], d2[:, center].copy()
        for _ in range(min(mesh.n_vertices, self.candidate_count) - 1):
            nearest[anchors] = -np.inf
            v = int(nearest.argmax())
            anchors.append(v)
            nearest = np.minimum(nearest, d2[:, v])
        self._anchors = np.asarray(anchors, dtype=int)
        self._geometry_key = key

    def expected_gain(self, smap, candidates):
        """Average expected entropy decrease over unobserved vertices, in bits."""
        p = np.clip(smap.p_abnormal, 1e-9, 1 - 1e-9)
        sd = np.maximum(smap.sd_logE, 1e-8)
        active = np.ones(len(p), dtype=bool)
        active[smap.observed_vertices] = False
        if not active.any():
            return np.zeros(len(candidates))
        latent_mean = ndtri(p) * sd
        cov = self._rho[np.ix_(active, candidates)] * sd[active, None] * sd[candidates][None, :]
        obs_var = sd[candidates]**2 + self.observation_sd**2
        future_sd = np.sqrt(np.maximum(sd[active, None]**2 - cov**2 / obs_var[None, :], 1e-16))
        future_mean = (latent_mean[active, None, None]
                       + cov[:, :, None] / np.sqrt(obs_var)[None, :, None] * self.nodes[None, None, :])
        future_p = ndtr(future_mean / future_sd[:, :, None])
        expected_entropy = binary_entropy(future_p) @ self.weights
        gain = (binary_entropy(p[active])[:, None] - expected_entropy).mean(axis=0)
        return np.maximum(gain, 0.0)

    def select(self, smap, mesh, prior, budget_left):
        weight = self.info_weight * max(0.0, 1 - smap.n_obs / self.early_steps)
        if weight == 0:
            self.last_diagnostics = {"weight": 0.0, "delegated_to_pr7": True}
            return super().select(smap, mesh, prior, budget_left)
        allowed = np.ones(mesh.n_vertices, dtype=bool)
        allowed[smap.observed_vertices] = False
        if self.min_spacing_m > 0 and smap.observed_vertices:
            d = np.linalg.norm(mesh.vertices[:, None] - mesh.vertices[smap.observed_vertices][None], axis=2).min(axis=1)
            if (allowed & (d >= self.min_spacing_m)).any():
                allowed &= d >= self.min_spacing_m
        if not allowed.any():
            return super().select(smap, mesh, prior, budget_left)
        margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
        base = self.kappa(budget_left) * smap.sd_logE - margin
        shuffled = self.rng.permutation(np.flatnonzero(allowed))
        ranked = shuffled[np.argsort(-base[shuffled], kind="stable")]
        first = list(ranked[: max(1, self.candidate_count // 2)])
        candidates = list(dict.fromkeys(first + [int(v) for v in self._anchors if allowed[v]] + list(ranked)))[: self.candidate_count]
        candidates = np.asarray(candidates, dtype=int)
        gains = self.expected_gain(smap, candidates)
        if gains.max() <= 1e-12:
            return _pick(base, smap, mesh, self.min_spacing_m, self.rng)
        b = base[candidates]
        b = (b - b.min()) / max(float(np.ptp(b)), 1e-12)
        score = np.full(mesh.n_vertices, -np.inf)
        score[candidates] = b + weight * gains / gains.max()
        self.last_diagnostics = {"weight": weight, "candidate_count": len(candidates),
                                 "max_proxy_gain_bits": float(gains.max()), "delegated_to_pr7": False}
        return _pick(score, smap, mesh, self.min_spacing_m, self.rng)
