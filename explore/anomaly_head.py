"""Learned projected-anomaly decision layer over an unchanged raw GP map.

Features use only public map/mesh/contact state. The head never feeds the
exploration policy. Its output is a learned classification score, not C's
physical GP posterior. Stiffness means/SD and the evaluation rule are unchanged.

출처: experiments/surrogate_router/code/explore/anomaly_head.py (2026-11-28 보존본). 내용 변경 없음.
고정 계수: explore/anomaly_head_spatial_l2_0p01_w0p25.json (보존본 results/d_anomaly_head_training/models/ 의 사본).
학습 조건: 서로게이트 조직, dome 961점, 지도 설정 ℓ 16 mm · σ_g 0.2 · τ 0.02 · background robust, 임시 강성 표.
다른 조직 모형·메시·지도 설정에서는 다시 학습하지 않은 계수이므로 성능을 보장하지 않는다.
설정에서 prediction_head: <json 경로>로 켠다(explore/run_episode.py). 정책이 보는 지도는 바뀌지 않는다.
"""
from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.special import expit

FEATURE_NAMES=['gp_logit','relative_logE','log10_sd','background_sd','contacts_fraction',
    'relative_to_map_median','contrast_hop2','contrast_hop8','contrast_hop24',
    'neighbor_difference_rms','neighbor_probability_hop8','distance_to_contact_scaled',
    'relative_logE_squared','contrast_hop8_squared','gp_logit_times_contrast_hop8',
    'standardized_margin','smoothed_hop8_minus24']


class MapFeatures:
    """Fixed multiscale graph features; no scene labels or hidden mapper state."""
    def __init__(self,mesh):
        self.mesh=mesh
        a=mesh.adjacency.astype(float).tocsr()
        degree=np.asarray(a.sum(axis=1)).ravel()
        self.p=sp.diags(1/np.maximum(degree,1.))@a
        self.isolated=degree==0

    def _smooth(self,v):
        out=np.asarray(self.p@v).ravel()
        if self.isolated.any():out[self.isolated]=v[self.isolated]
        return out

    def transform(self,smap,prior):
        mu=np.asarray(smap.mean_logE,dtype=float);sd=np.asarray(smap.sd_logE,dtype=float)
        prob=np.clip(np.asarray(smap.p_abnormal,dtype=float),1e-5,1-1e-5)
        logit=np.log(prob)-np.log1p(-prob)
        margin=mu-smap.background_logE[0]-np.log10(prior.abnormal_ratio)
        current=mu.copy();smooth={}
        for k in range(1,25):
            current=self._smooth(current)
            if k in (1,2,8,24):smooth[k]=current.copy()
        q=prob.copy()
        for _ in range(8):q=self._smooth(q)
        neighbor_diff=np.sqrt(np.maximum(self._smooth(mu*mu)-2*mu*smooth[1]+mu*mu,0.))
        if smap.observed_vertices:
            d=np.linalg.norm(self.mesh.vertices[:,None,:]-self.mesh.vertices[smap.observed_vertices][None,:,:],axis=2).min(axis=1)
            d=np.minimum(d/.016,4.)
        else:d=np.full(len(mu),4.)
        c8=mu-smooth[8]
        x=np.column_stack([logit,margin,np.log10(np.maximum(sd,1e-6)),
            np.full(len(mu),smap.background_logE[1]),np.full(len(mu),smap.n_obs/40.),
            mu-np.median(mu),mu-smooth[2],c8,mu-smooth[24],neighbor_diff,q,d,
            margin*margin,c8*c8,logit*c8,
            margin/np.sqrt(sd*sd+smap.background_logE[1]**2),smooth[8]-smooth[24]])
        if not np.isfinite(x).all():raise ValueError('Nonfinite public map feature')
        return x.astype(np.float32)


class LearnedAnomalyHead:
    """Frozen logistic head; conservative candidate gate and protected first10.

    If the raw GP predicts no positives, its map is returned unchanged. Thus
    new-any-positive implies raw-any-positive for the same raw trajectory.
    This bounds clean-scene any-FP, not per-vertex false alarms or true recall.
    """
    def __init__(self,model_path,mesh):
        self.model_path=str(model_path)
        self.model=json.loads(Path(model_path).read_text(encoding='utf-8'))
        if self.model.get('feature_names')!=FEATURE_NAMES:raise ValueError('Feature schema mismatch')
        self.mean=np.asarray(self.model['feature_mean'],dtype=float)
        self.scale=np.asarray(self.model['feature_scale'],dtype=float)
        self.weights=np.asarray(self.model['weights'],dtype=float)
        self.bias=float(self.model['bias'])
        if any(a.shape!=(len(FEATURE_NAMES),) for a in [self.mean,self.scale,self.weights]):raise ValueError('Bad coefficient shape')
        if not all(np.isfinite(a).all() for a in [self.mean,self.scale,self.weights]) or not np.isfinite(self.bias) or not (self.scale>0).all():raise ValueError('Invalid model coefficients')
        if self.model.get('protected_contacts')!=10 or self.model.get('candidate_gate')!='raw_any_p_gt_0.5':raise ValueError('Unsupported head gate')
        self.effective_weights=self.weights/self.scale
        self.effective_bias=self.bias-float(self.mean@self.effective_weights)
        self.features=MapFeatures(mesh)

    def predict_features(self,x):
        return expit(np.asarray(x)@self.effective_weights+self.effective_bias)

    def predict_map(self,smap,prior):
        if smap.n_obs<=10 or not np.any(smap.p_abnormal>.5):return smap
        predicted=self.predict_features(self.features.transform(smap,prior))
        return replace(smap,p_abnormal=np.asarray(predicted,dtype=float))
