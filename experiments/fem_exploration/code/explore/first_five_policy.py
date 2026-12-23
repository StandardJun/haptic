"""Brief exploration followed by low-kappa boundary refinement, then recovery.

Only the contact policy changes. Probabilities and map outputs are not filtered,
thresholded differently, locked, or selected using ground-truth Dice.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from explore.early_info_policy import EarlyInfoStraddlePolicy
from explore.policies import _pick


class FirstFiveStraddlePolicy(EarlyInfoStraddlePolicy):
    """Keep 1-2 original exploratory contacts, then briefly refine boundaries.

    Contacts explore_contacts+1 .. focus_until use fixed focus_kappa.
    Before/after that interval the previously selected early-information policy
    is used unchanged. At no point are actual observations or the map reset.
    An empty focus interval exactly reproduces the reference, including RNG.
    """

    def __init__(self, explore_contacts=1, focus_until=5, focus_kappa=1.0, **kwargs):
        for name, value in (("explore_contacts", explore_contacts), ("focus_until", focus_until)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"Invalid {name}")
        if focus_until < explore_contacts:
            raise ValueError("Focus interval ends before exploration")
        if not np.isfinite(focus_kappa) or focus_kappa < 0:
            raise ValueError("Invalid focus_kappa")
        super().__init__(**kwargs)
        self.explore_contacts, self.focus_until = int(explore_contacts), int(focus_until)
        self.focus_kappa = float(focus_kappa)

    def select(self, smap, mesh, prior, budget_left):
        if self.explore_contacts <= smap.n_obs < self.focus_until:
            margin = np.abs(smap.mean_logE - smap.background_logE[0] - np.log10(prior.abnormal_ratio))
            score = self.focus_kappa * smap.sd_logE - margin
            self.last_diagnostics = {"phase": "brief_boundary_focus", "kappa": self.focus_kappa,
                                     "contact": smap.n_obs + 1}
            return _pick(score, smap, mesh, self.min_spacing_m, self.rng)
        value = super().select(smap, mesh, prior, budget_left)
        self.last_diagnostics["phase"] = "reference_policy"
        return value
