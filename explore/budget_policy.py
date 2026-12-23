"""남은 접촉 예산에 따라 탐색 가중치를 선형으로 바꾸는 GP-UCB 정책."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from explore.policies import UCBPolicy, _pick
from haptic.contracts import OrganPrior, StiffnessMap, SurfaceMesh


class BudgetUCBPolicy(UCBPolicy):
    """시작 beta에서 종료 beta로 선형 보간한다. 정답 정보는 사용하지 않는다.

    첫 select의 budget_left를 이번 에피소드의 총예산 H로 기록한다.
    progress = (H - budget_left) / (H - 1), beta = start + progress*(end-start).
    H=1이면 첫 접촉이므로 beta_start를 쓴다. reset마다 H만 초기화하고,
    RNG는 기존 UCB와 같이 시드별로 이어가므로 상수 스케줄은 고정 UCB와 같다.
    """

    def __init__(self, beta_start: float = 1.0, beta_end: float = 0.5,
                 min_spacing_m: float = 0.0, seed: int = 0):
        for name, value in (("beta_start", beta_start), ("beta_end", beta_end)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not np.isfinite(min_spacing_m) or min_spacing_m < 0:
            raise ValueError("min_spacing_m must be finite and non-negative")
        super().__init__(beta=beta_start, min_spacing_m=min_spacing_m, seed=seed)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self._initial_budget: int | None = None

    def reset(self, mesh: SurfaceMesh, prior: OrganPrior) -> None:
        self._initial_budget = None

    def beta_for(self, budget_left: int) -> float:
        """첫 호출에서 총예산을 정하고 이번 접촉에 쓸 beta를 반환한다."""
        if isinstance(budget_left, bool) or not isinstance(budget_left, Integral) or budget_left < 1:
            raise ValueError("budget_left must be a positive integer")
        if self._initial_budget is None:
            self._initial_budget = int(budget_left)
        if budget_left > self._initial_budget:
            raise ValueError("budget increased within an episode; call reset first")
        progress = (self._initial_budget - budget_left) / max(self._initial_budget - 1, 1)
        return self.beta_start + progress * (self.beta_end - self.beta_start)

    def select(self, smap: StiffnessMap, mesh: SurfaceMesh,
               prior: OrganPrior, budget_left: int) -> int:
        beta = self.beta_for(budget_left)
        score = smap.p_abnormal + beta * smap.sd_logE / smap.sd_logE.max()
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else None
        return _pick(score, smap, mesh, self.min_spacing_m, self.rng, pool)
