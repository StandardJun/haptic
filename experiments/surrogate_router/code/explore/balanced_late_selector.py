"""State-gated budget Straddle recovery after an unchanged six-contact prefix."""
from __future__ import annotations
from numbers import Integral
import numpy as np
from haptic import registry
from explore.early_boundary_selector import EarlyBoundarySelectorPolicy
from explore.late_recovery_selector import EARLY_PARAMS


class _RecordedExpert:
    def __init__(self,inner):
        self.inner=inner;self.last_vertex=None
    def reset(self,mesh,prior):
        self.inner.reset(mesh,prior);self.last_vertex=None
    def select(self,smap,mesh,prior,budget_left):
        self.last_vertex=int(self.inner.select(smap,mesh,prior,budget_left))
        return self.last_vertex


class BalancedLateSelectorPolicy(EarlyBoundarySelectorPolicy):
    """A fourth expert balances SD and distance from the anomaly threshold.

    The recovery expert is unavailable until after six real contacts. Its
    kappa decreases with remaining H=40 budget, using the existing PR7 rule.
    The state gate tests probability change and unsampled spatial extent.
    'always' is an explicit fixed-tail development control, not a state gate.
    """
    def __init__(self,recovery_after_obs=6,recovery_gate='state',
                 progress_tolerance=.002,min_uncovered=.10,
                 kappa_far=16.,kappa_end=1.,horizon=40,
                 recovery_enabled=True,seed=0,**kwargs):
        for key,value in EARLY_PARAMS.items():kwargs.setdefault(key,value)
        super().__init__(seed=seed,**kwargs)
        if isinstance(recovery_after_obs,bool) or not isinstance(recovery_after_obs,Integral) or recovery_after_obs<max(6,self.early_steps):
            raise ValueError('Recovery cannot change the protected prefix')
        if recovery_gate not in ('state','always'):raise ValueError('Invalid recovery_gate')
        if not np.isfinite(progress_tolerance) or progress_tolerance<0:raise ValueError('Invalid progress_tolerance')
        if not np.isfinite(min_uncovered) or not 0<=min_uncovered<=1:raise ValueError('Invalid min_uncovered')
        if not isinstance(recovery_enabled,bool):raise ValueError('Invalid recovery_enabled')
        self.recovery_after_obs=int(recovery_after_obs);self.recovery_gate=recovery_gate
        self.progress_tolerance=float(progress_tolerance);self.min_uncovered=float(min_uncovered)
        self.recovery_enabled=recovery_enabled
        inner=registry.build('policy',{'name':'gp_straddle_budget','params':dict(kappa_far=kappa_far,kappa_end=kappa_end,horizon=horizon)},seed=seed)
        self.recovery_expert=_RecordedExpert(inner)

    def reset(self,mesh,prior):
        self.experts.pop('recovery',None)
        super().reset(mesh,prior)
        self.recovery_expert.reset(mesh,prior)

    def route(self,f,n_obs):
        mode,reason=super().route(f,n_obs)
        if self.recovery_enabled and self.force_mode is None and n_obs>=self.recovery_after_obs:
            eligible=(f['belief_change']<=self.progress_tolerance and f['uncovered_fraction']>=self.min_uncovered)
            if self.recovery_gate=='always' or eligible:
                return 'recovery',('late_budget_state_recovery' if self.recovery_gate=='state' else 'late_budget_fixed_tail')
        return mode,reason

    def select(self,smap,mesh,prior,budget_left):
        if self.recovery_enabled and smap.n_obs>=self.recovery_after_obs:
            self.experts['recovery']=self.recovery_expert
        v=super().select(smap,mesh,prior,budget_left)
        if 'recovery' in self.experts:
            self.last_decision['recovery_vertex']=self.recovery_expert.last_vertex
        return v
