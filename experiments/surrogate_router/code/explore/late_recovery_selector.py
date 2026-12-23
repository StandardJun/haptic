"""Preserve the six-contact prefix and leave a stagnant boundary later.

Only the routing decision changes. Experts, posterior probabilities, threshold,
physical measurements, and evaluation remain the same as the frozen baseline.
"""
from __future__ import annotations
from numbers import Integral
import numpy as np

from explore.early_boundary_selector import EarlyBoundarySelectorPolicy

EARLY_PARAMS=dict(variant='probe',early_steps=6,early_enter=.10,early_exit=.05,
                  max_uncertainty_run=1,probe_boundary_low=.05)


class LateRecoverySelectorPolicy(EarlyBoundarySelectorPolicy):
    """One remote contact after boundary stagnation, optionally cap dwell.

    The first recovery-eligible choice is contact7. A recovered contact resets
    the boundary streak through the parent's normal state update. Strong current
    evidence can then select boundary again. No map is rolled back or frozen.
    """
    def __init__(self, recovery_after_obs=6, late_patience=3,
                 progress_tolerance=.002, min_uncovered=.10,
                 recovery_mode='uncertainty', max_focus_run=0,
                 recovery_enabled=True, **kwargs):
        for key,value in EARLY_PARAMS.items():kwargs.setdefault(key,value)
        super().__init__(**kwargs)
        for name,value,minimum in [('recovery_after_obs',recovery_after_obs,6),
                                  ('late_patience',late_patience,1),('max_focus_run',max_focus_run,0)]:
            if isinstance(value,bool) or not isinstance(value,Integral) or value<minimum:
                raise ValueError(f'Invalid {name}')
        if recovery_after_obs<self.early_steps:raise ValueError('Recovery cannot precede early-window end')
        if not np.isfinite(progress_tolerance) or progress_tolerance<0:raise ValueError('Invalid progress_tolerance')
        if not np.isfinite(min_uncovered) or not 0<=min_uncovered<=1:raise ValueError('Invalid min_uncovered')
        if recovery_mode not in ('coverage','uncertainty'):raise ValueError('Invalid recovery_mode')
        if not isinstance(recovery_enabled,bool):raise ValueError('recovery_enabled must be boolean')
        if max_focus_run and max_focus_run<late_patience:raise ValueError('Cap must not precede patience')
        self.recovery_after_obs=int(recovery_after_obs)
        self.late_patience=int(late_patience)
        self.progress_tolerance=float(progress_tolerance)
        self.min_uncovered=float(min_uncovered)
        self.recovery_mode=recovery_mode
        self.max_focus_run=int(max_focus_run)
        self.recovery_enabled=recovery_enabled

    def route(self, f, n_obs):
        if self.recovery_enabled and self.force_mode is None and n_obs>=self.recovery_after_obs and self._mode=='boundary':
            stagnant=(self._focus_run>=self.late_patience and
                      f['belief_change']<=self.progress_tolerance and
                      f['uncovered_fraction']>=self.min_uncovered)
            capped=self.max_focus_run>0 and self._focus_run>=self.max_focus_run
            if stagnant or capped:
                return self.recovery_mode,('late_stagnation_recovery' if stagnant else 'late_focus_cap')
        return super().route(f,n_obs)
