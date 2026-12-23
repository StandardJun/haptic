"""Earlier evidence-gated boundary checks without changing map probabilities.

Two development variants share the same experts as the frozen state router.
No truth/evaluation score is an input. Lowering a routing gate does not lower
p_abnormal > .5 used by the separate evaluator.

출처: experiments/surrogate_router/code/explore/early_boundary_selector.py (2026-11-28 보존본). 내용 변경 없음.
보존본의 최종 방법(head_model)이 쓰는 정책: variant=probe, early_steps=6, early_enter=0.1, early_exit=0.05,
max_uncertainty_run=1, probe_boundary_low=0.05 (configs/d_router_head.yaml).
"""
from __future__ import annotations

from numbers import Integral
import numpy as np

from explore.state_selector import StateSelectorPolicy


class EarlyBoundarySelectorPolicy(StateSelectorPolicy):
    """Relax early routing evidence, or briefly probe after uncertainty dwell.

    Weak entry is tracked separately. At the end of the early window it must
    satisfy the original strong entry condition to remain boundary-focused.
    History can change future measurements, so late trajectories need not equal
    the frozen router even though its routing thresholds are restored.
    """
    def __init__(self, variant='threshold', early_steps=10, early_enter=.20,
                 early_exit=.15, max_uncertainty_run=2, probe_boundary_low=.10,
                 **kwargs):
        super().__init__(**kwargs)
        if variant not in ('threshold', 'probe'):
            raise ValueError('Unknown early-boundary variant')
        if isinstance(early_steps, bool) or not isinstance(early_steps, Integral) or early_steps < 0:
            raise ValueError('early_steps must be a nonnegative integer')
        if isinstance(max_uncertainty_run, bool) or not isinstance(max_uncertainty_run, Integral) or max_uncertainty_run < 1:
            raise ValueError('max_uncertainty_run must be a positive integer')
        for name, value in [('early_enter', early_enter), ('early_exit', early_exit), ('probe_boundary_low', probe_boundary_low)]:
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid {name}')
        if early_exit > early_enter or early_enter > self.p_enter or probe_boundary_low >= self.boundary_high:
            raise ValueError('Inconsistent early probability thresholds')
        self.variant=variant
        self.early_steps=int(early_steps)
        self.early_enter,self.early_exit=float(early_enter),float(early_exit)
        self.max_uncertainty_run=int(max_uncertainty_run)
        self.probe_boundary_low=float(probe_boundary_low)

    def reset(self, mesh, prior):
        super().reset(mesh, prior)
        self._uncertainty_run=0
        self._weak_entry=False
        self._probe_recovery=False
        self._probe_boundary_vertices=0

    def features(self, smap, mesh):
        f=super().features(smap, mesh)
        self._probe_boundary_vertices=0
        if self.variant=='probe' and 0 < smap.n_obs < self.early_steps:
            free=np.ones(mesh.n_vertices,dtype=bool)
            free[smap.observed_vertices]=False
            if not free.any(): free[:]=True
            p=smap.p_abnormal[free]
            self._probe_boundary_vertices=int(np.count_nonzero((p>=self.probe_boundary_low)&(p<=self.boundary_high)))
        return f

    def route(self, f, n_obs):
        if self.early_steps==0 or self.force_mode is not None or n_obs==0:
            return super().route(f,n_obs)
        early=n_obs < self.early_steps
        previous_mode=self._mode
        # A weak check cannot silently inherit the original hysteresis on exit
        # from the early window, nor can a one-contact probe latch without .55.
        revalidate=self._weak_entry and (not early or self.variant=='probe')
        if revalidate: previous_mode=None
        blind=f['uncovered_fraction']>=self.coverage_threshold
        stagnant=f['belief_change']<=self.belief_change_tolerance
        if previous_mode=='boundary' and self._focus_run>=self.focus_patience and stagnant and blind:
            self._cooldown=self.cooldown_contacts
            return ('uncertainty' if f['uncertain_fraction']>=self.uncertain_fraction else 'coverage'),'stagnation_escape'
        enter=self.early_enter if early and self.variant=='threshold' else self.p_enter
        exit_gate=self.early_exit if early and self.variant=='threshold' else self.p_exit
        threshold=exit_gate if previous_mode=='boundary' else enter
        evidence=f['peak_probability']>=threshold and f['boundary_vertices']>=self.min_boundary_vertices
        if self._cooldown==0 and evidence:
            weak=f['peak_probability'] < (self.p_exit if previous_mode=='boundary' and not self._weak_entry else self.p_enter)
            return 'boundary','early_relaxed_evidence' if early and weak else 'ambiguous_abnormal_boundary'
        # At least one recovery contact after a weak probe; credible strong
        # evidence above always wins. A new probe also needs the configured
        # uncertainty streak again (two uncertainty contacts by default).
        recovering=self.variant=='probe' and self._probe_recovery
        weak_evidence=f['peak_probability']>=self.early_enter and self._probe_boundary_vertices>=self.min_boundary_vertices
        if early and self.variant=='probe' and not recovering and self._cooldown==0 and self._uncertainty_run>=self.max_uncertainty_run and weak_evidence:
            return 'boundary','early_patience_probe'
        if f['uncertain_fraction']>=self.uncertain_fraction:
            return 'uncertainty','probe_recovery' if recovering else 'broad_model_uncertainty'
        return 'coverage','probe_recovery' if recovering else ('confident_map_with_unobserved_space' if blind else 'remaining_spatial_gaps')

    def select(self, smap, mesh, prior, budget_left):
        was_strong=self._mode=='boundary' and not self._weak_entry
        v=super().select(smap,mesh,prior,budget_left)
        mode=self.last_decision['mode']
        peak=self.last_decision['peak_probability']
        self._uncertainty_run=self._uncertainty_run+1 if mode=='uncertainty' else 0
        strong=peak>=self.p_enter and self.last_decision['boundary_vertices']>=self.min_boundary_vertices
        self._weak_entry=mode=='boundary' and not was_strong and not strong
        self._probe_recovery=self.variant=='probe' and self._weak_entry
        return v
