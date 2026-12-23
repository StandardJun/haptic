"""Choose a contact policy from observable map state, not an episode timetable.

Experts receive the current public map by default. A boundary router can supply
a separate report for boundary evidence and scoring. Only one proposal is pressed.
No ground-truth field or evaluation score is available to this class.

출처: experiments/surrogate_router/code/explore/state_selector.py (2026-11-28 보존본)를 그대로 옮겼다.
루트에서 더한 것은 접촉 영역 제한(explore/regions.py)뿐이다. 영역이 없으면 선택 결과가 보존본과 같다.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from haptic import registry
from explore.policies import _pick
from explore.regions import RegionAwarePolicy


class UnobservedUncertaintyPolicy(RegionAwarePolicy):
    """Maximum marginal SD with already observed vertices excluded."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, mesh, prior):
        pass

    def select(self, smap, mesh, prior, budget_left):
        pool = self.contact_candidates(smap, mesh) if self.has_contact_region else None
        return _pick(smap.sd_logE, smap, mesh, 0.0, self.rng, pool)


class StateSelectorPolicy(RegionAwarePolicy):
    """Observable-state router with probability hysteresis and stagnation escape.

    coverage: geometric blind spots; uncertainty: a broad uncertain map;
    boundary: credible abnormal evidence with ambiguous unobserved vertices.
    An unchanged mode may be selected again. No fixed 1..2/3..5 phase is used.
    """
    MODES = ("coverage", "uncertainty", "boundary")

    def __init__(self, p_enter=.55, p_exit=.35, sd_threshold=.15,
                 uncertain_fraction=.35, coverage_radius_m=.012,
                 coverage_threshold=.4, boundary_low=.2, boundary_high=.8,
                 min_boundary_vertices=3, belief_change_tolerance=.002,
                 focus_patience=3, cooldown_contacts=2, boundary_kappa=1.0,
                 force_mode=None, seed=0):
        for name, value in (("p_enter",p_enter),("p_exit",p_exit),
                            ("uncertain_fraction",uncertain_fraction),("coverage_threshold",coverage_threshold),
                            ("boundary_low",boundary_low),("boundary_high",boundary_high)):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {name}")
        if p_exit > p_enter or boundary_low >= boundary_high:
            raise ValueError("Invalid probability thresholds")
        for name,value in (("sd_threshold",sd_threshold),("coverage_radius_m",coverage_radius_m),
                           ("belief_change_tolerance",belief_change_tolerance),("boundary_kappa",boundary_kappa)):
            if not np.isfinite(value) or value < 0 or (name in ("sd_threshold","coverage_radius_m") and value == 0):
                raise ValueError(f"Invalid {name}")
        for name,value in (("min_boundary_vertices",min_boundary_vertices),("focus_patience",focus_patience),
                           ("cooldown_contacts",cooldown_contacts)):
            if isinstance(value,bool) or not isinstance(value,Integral) or value < (0 if name=="cooldown_contacts" else 1):
                raise ValueError(f"Invalid {name}")
        if force_mode is not None and force_mode not in self.MODES:
            raise ValueError("Unknown forced mode")
        self.p_enter,self.p_exit = float(p_enter),float(p_exit)
        self.sd_threshold,self.uncertain_fraction = float(sd_threshold),float(uncertain_fraction)
        self.coverage_radius_m,self.coverage_threshold = float(coverage_radius_m),float(coverage_threshold)
        self.boundary_low,self.boundary_high = float(boundary_low),float(boundary_high)
        self.min_boundary_vertices = int(min_boundary_vertices)
        self.belief_change_tolerance,self.focus_patience = float(belief_change_tolerance),int(focus_patience)
        self.cooldown_contacts,self.force_mode = int(cooldown_contacts),force_mode
        self.experts = {
            "coverage": registry.build("policy","grid_geodesic",seed=seed),
            "uncertainty": registry.build("policy","gp_uncertainty_unobserved",seed=seed),
            "boundary": registry.build("policy",{"name":"gp_straddle","params":{"kappa":boundary_kappa}},seed=seed)}
        self.last_decision = {}

    def set_contact_region(self, region):
        """세 전문가가 모두 같은 허용 영역 안에서 추천하게 한다. 상태 특징은 메시 전체에서 계산한다."""
        super().set_contact_region(region)
        for expert in self.experts.values(): expert.set_contact_region(region)

    def reset(self, mesh, prior):
        for expert in self.experts.values(): expert.reset(mesh,prior)
        self._mode,self._focus_run,self._cooldown,self._previous_p = None,0,0,None
        self.last_decision = {}

    def features(self, smap, mesh):
        free = np.ones(mesh.n_vertices,dtype=bool)
        free[smap.observed_vertices] = False
        if not free.any(): free[:] = True
        if smap.observed_vertices:
            dist = np.linalg.norm(mesh.vertices[:,None,:]-mesh.vertices[smap.observed_vertices][None,:,:],axis=2).min(axis=1)
            uncovered = float(np.mean(dist[free] > self.coverage_radius_m))
        else:
            uncovered = 1.0
        probability = smap.p_abnormal[free]
        return {"peak_probability":float(probability.max()),
                "boundary_vertices":int(np.count_nonzero((probability>=self.boundary_low)&(probability<=self.boundary_high))),
                "uncertain_fraction":float(np.mean(smap.sd_logE[free] >= self.sd_threshold)),
                "mean_sd":float(smap.sd_logE[free].mean()),
                "uncovered_fraction":uncovered,
                "belief_change":1.0 if self._previous_p is None else float(np.abs(smap.p_abnormal[free]-self._previous_p[free]).mean())}

    def route(self, f, n_obs):
        """Only observable features/history enter the decision; no truth labels."""
        if self.force_mode is not None:
            return self.force_mode,"forced_control"
        if n_obs == 0:
            return "coverage","empty_map"
        stagnant = f["belief_change"] <= self.belief_change_tolerance
        blind_spots = f["uncovered_fraction"] >= self.coverage_threshold
        if self._mode == "boundary" and self._focus_run >= self.focus_patience and stagnant and blind_spots:
            self._cooldown = self.cooldown_contacts
            return ("uncertainty" if f["uncertain_fraction"]>=self.uncertain_fraction else "coverage"),"stagnation_escape"
        threshold = self.p_exit if self._mode=="boundary" else self.p_enter
        evidence = f["peak_probability"] >= threshold and f["boundary_vertices"] >= self.min_boundary_vertices
        if self._cooldown == 0 and evidence:
            return "boundary","ambiguous_abnormal_boundary"
        if f["uncertain_fraction"] >= self.uncertain_fraction:
            return "uncertainty","broad_model_uncertainty"
        return "coverage","confident_map_with_unobserved_space" if blind_spots else "remaining_spatial_gaps"

    def _map_for_boundary(self, smap):
        return smap

    def select(self, smap, mesh, prior, budget_left):
        boundary_map = self._map_for_boundary(smap)
        f = self.features(boundary_map, mesh)
        proposals = {}
        for name, expert in self.experts.items():
            proposal_map = boundary_map if name == "boundary" else smap
            vertex = expert.select(proposal_map, mesh, prior, budget_left)
            proposals[name] = None if vertex is None else int(vertex)
        mode,reason = self.route(f,smap.n_obs)
        v = proposals[mode]
        if v is None:
            raise RuntimeError("The selected expert did not propose a contact")
        if v in smap.observed_vertices and len(set(smap.observed_vertices)) < mesh.n_vertices:
            raise RuntimeError("An expert recommended an already observed vertex")
        self.last_decision = {**f,"mode":mode,"reason":reason,
            "coverage_vertex":proposals["coverage"],"uncertainty_vertex":proposals["uncertainty"],
            "boundary_vertex":proposals["boundary"],"selected_vertex":v,
            "focus_run_before":self._focus_run,"cooldown_before":self._cooldown}
        self._focus_run = self._focus_run+1 if mode=="boundary" else 0
        self._mode = mode
        if self._cooldown > 0: self._cooldown -= 1
        self._previous_p = boundary_map.p_abnormal.copy()
        return v
