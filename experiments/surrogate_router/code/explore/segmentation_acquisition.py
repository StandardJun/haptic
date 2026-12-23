"""Classification-risk reduction and spatial verification for contact choice.

The existing router and early ten contacts are retained. Only the boundary
expert's proposal changes later. Hypothetical updates are algebra on public
map marginals and an approximate spatial correlation, never real contacts or
calls to mapper.update. This is NOT the exact hierarchical-GP posterior.
"""
from __future__ import annotations
import hashlib
from numbers import Integral
import numpy as np
from scipy.special import ndtri, owens_t

from explore.early_boundary_selector import EarlyBoundarySelectorPolicy
from explore.late_recovery_selector import EARLY_PARAMS


def classification_risk(p):
    return np.minimum(p,1-np.asarray(p))


def sur_gain(p,candidate_sd,rho,weights,observation_sd):
    """Exact expected min-risk reduction WITHIN the Gaussian/probit proxy.

    With z=Phi^-1(p) and r=rho*sd_j/sqrt(sd_j^2+noise^2), expected future
    sign-error probability is 2*T(|z|,sqrt(1-r^2)/|r|), Owen's T function.
    This avoids quadrature bias at the kink of min(p,1-p). Geometry/marginals
    remain an approximation to C's model, so no exact-C or true-Dice claim.
    """
    p=np.clip(np.asarray(p,dtype=float),1e-9,1-1e-9)
    sd=np.asarray(candidate_sd,dtype=float)
    r=np.clip(np.abs(rho*sd[None,:]/np.sqrt(sd[None,:]**2+observation_sd**2)),0.,1.)
    a=np.sqrt(np.maximum(1-r*r,0.))/np.maximum(r,1e-15)
    expected=2*owens_t(np.abs(ndtri(p))[:,None],a)
    base=classification_risk(p)[:,None]
    expected=np.where(r<1e-14,base,expected)
    gain=(weights[:,None]*(base-expected)).sum(axis=0)/weights.sum()
    return np.maximum(gain,0.)


class SpatialRiskExpert:
    """Approximate SUR, positive-support weighted SUR, or support verification.

    K is a squared-exponential geometric kernel, conditioned on already sampled
    locations with a fixed normalized noise. Its posterior correlation is
    rescaled by the mapper's public marginal SDs. Spatial support uses K and
    posterior probabilities at sampled vertices, not independently observed
    positive labels. Weights are held fixed within each hypothetical update.
    """
    def __init__(self,legacy,kind='sur',positive_weight=1.,candidate_count=24,
                 spatial_scale_m=.016,geometry_noise=.25,observation_sd=.05,
                 min_active_probability=.35,seed=0):
        if kind not in ('sur','positive_sur','verify'):raise ValueError('Unknown acquisition kind')
        for name,value in [('positive_weight',positive_weight),('spatial_scale_m',spatial_scale_m),('geometry_noise',geometry_noise),('observation_sd',observation_sd)]:
            if not np.isfinite(value) or value<0 or (name!='positive_weight' and value==0):raise ValueError(f'Invalid {name}')
        if isinstance(candidate_count,bool) or not isinstance(candidate_count,Integral) or candidate_count<6:raise ValueError('candidate_count>=6 required')
        self.legacy,self.kind=legacy,kind
        self.positive_weight=float(positive_weight);self.candidate_count=int(candidate_count)
        self.spatial_scale_m=float(spatial_scale_m);self.geometry_noise=float(geometry_noise);self.observation_sd=float(observation_sd)
        self.min_active_probability=float(min_active_probability)
        self.rng=np.random.default_rng(seed)
        self._geometry_key=None
        self.last_legacy=None;self.last_score=0.

    def reset(self,mesh,prior):
        key=(mesh.mesh_id,hashlib.sha256(mesh.vertices.tobytes()).digest())
        if self._geometry_key!=key:
            d=mesh.vertices[:,None,:]-mesh.vertices[None,:,:]
            self.kernel=np.exp(-.5*np.einsum('ijk,ijk->ij',d,d)/self.spatial_scale_m**2)
            self._geometry_key=key
        self.last_legacy=None;self.last_score=0.

    def support(self,smap):
        if not smap.observed_vertices:return np.zeros(len(smap.p_abnormal))
        obs=np.asarray(smap.observed_vertices,dtype=int)
        return np.max(self.kernel[:,obs]*smap.p_abnormal[obs][None,:],axis=1)

    def correlation(self,smap,candidates):
        if not smap.observed_vertices:return self.kernel[:,candidates].copy()
        obs=np.asarray(smap.observed_vertices,dtype=int)
        ko=self.kernel[:,obs]
        a=self.kernel[np.ix_(obs,obs)]+np.eye(len(obs))*self.geometry_noise**2
        solved=np.linalg.solve(a,ko.T)
        diagonal=np.maximum(1-np.sum(ko*solved.T,axis=1),1e-10)
        cov=self.kernel[:,candidates]-ko@solved[:,candidates]
        return np.clip(cov/np.sqrt(diagonal[:,None]*diagonal[candidates][None,:]),-1,1)

    def candidate_pool(self,smap,prior,legacy,support):
        free=np.ones(len(smap.p_abnormal),dtype=bool);free[smap.observed_vertices]=False
        ids=np.flatnonzero(free)
        margin=np.abs(smap.mean_logE-smap.background_logE[0]-np.log10(prior.abnormal_ratio))
        base=self.legacy.kappa*smap.sd_logE-margin
        verify=smap.p_abnormal*(1-support)
        positive=ids[smap.p_abnormal[ids]>.5]
        order=lambda indices,score:indices[np.argsort(-score[indices],kind='stable')]
        ranks=[order(ids,base),order(positive,verify),order(ids,smap.sd_logE)]
        chosen=[int(legacy)] if free[legacy] else []
        per=max(1,self.candidate_count//3)
        for position in range(per):
            for ranked in ranks:
                if position<len(ranked) and int(ranked[position]) not in chosen:chosen.append(int(ranked[position]))
        for v in np.concatenate([ranks[0],ranks[2]]):
            if int(v) not in chosen:chosen.append(int(v))
            if len(chosen)>=self.candidate_count:break
        return np.asarray(chosen[:self.candidate_count],dtype=int)

    def select(self,smap,mesh,prior,budget_left):
        legacy=int(self.legacy.select(smap,mesh,prior,budget_left));self.last_legacy=legacy;self.last_score=0.
        free=np.ones(mesh.n_vertices,dtype=bool);free[smap.observed_vertices]=False
        if not free.any() or smap.p_abnormal[free].max()<self.min_active_probability:return legacy
        support=self.support(smap)
        if self.kind=='verify':
            allowed=free&(smap.p_abnormal>.5)
            if not allowed.any():return legacy
            values=smap.p_abnormal*(1-support)
            best=np.flatnonzero(allowed&(values>=values[allowed].max()-1e-12))
            v=int(self.rng.choice(best));self.last_score=float(values[v]);return v
        candidates=self.candidate_pool(smap,prior,legacy,support)
        weights=np.ones(mesh.n_vertices)
        if self.kind=='positive_sur':weights+=self.positive_weight*(smap.p_abnormal>.5)*(1-support)
        gains=sur_gain(smap.p_abnormal,smap.sd_logE[candidates],self.correlation(smap,candidates),weights,self.observation_sd)
        if not len(gains) or gains.max()<=1e-10:return legacy
        best=np.flatnonzero(gains>=gains.max()-1e-12);j=int(self.rng.choice(best));self.last_score=float(gains[j])
        return int(candidates[j])


class SegmentationAcquisitionPolicy(EarlyBoundarySelectorPolicy):
    """Unchanged route() and thresholds; replace only boundary point ranking."""
    def __init__(self,acquisition_kind='sur',change_after_obs=10,
                 positive_weight=1.,candidate_count=24,spatial_scale_m=.016,
                 geometry_noise=.25,observation_sd=.05,
                 acquisition_enabled=True,seed=0,**kwargs):
        for key,value in EARLY_PARAMS.items():kwargs.setdefault(key,value)
        super().__init__(seed=seed,**kwargs)
        if isinstance(change_after_obs,bool) or not isinstance(change_after_obs,Integral) or change_after_obs<10:raise ValueError('Protect first10 contacts')
        if not isinstance(acquisition_enabled,bool):raise ValueError('Invalid acquisition_enabled')
        self.change_after_obs=int(change_after_obs);self.acquisition_enabled=acquisition_enabled
        self.original_boundary=self.experts['boundary']
        minimum=0. if self.force_mode=='boundary' else min(self.p_enter,self.p_exit)
        self.acquisition=SpatialRiskExpert(self.original_boundary,kind=acquisition_kind,positive_weight=positive_weight,candidate_count=candidate_count,spatial_scale_m=spatial_scale_m,geometry_noise=geometry_noise,observation_sd=observation_sd,min_active_probability=minimum,seed=seed+24011)

    def reset(self,mesh,prior):
        self.experts['boundary']=self.original_boundary
        super().reset(mesh,prior)
        self.acquisition.reset(mesh,prior)

    def select(self,smap,mesh,prior,budget_left):
        active=self.acquisition_enabled and smap.n_obs>=self.change_after_obs
        if active:self.experts['boundary']=self.acquisition
        v=super().select(smap,mesh,prior,budget_left)
        if active:
            self.last_decision.update(acquisition_kind=self.acquisition.kind,
                acquisition_score=self.acquisition.last_score,legacy_boundary_vertex=self.acquisition.last_legacy)
        return v
