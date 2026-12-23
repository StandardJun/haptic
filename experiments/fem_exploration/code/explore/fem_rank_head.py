"""Range-normalized selected-contact contrasts over the frozen 36-feature base.

The physical hypothesis is that depth changes weak FEM contrast amplitudes,
while relative ordering within the actually observed range can remain useful.
This module does not claim a performance gain. It adds fixed dimensionless
features, preserves the complete original36 prefix, and retains the exact
minimum-three-contact and corrected-range evidence gates.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.special import expit

from explore.fem_early_head import (
    FEATURE_NAMES as _BASE_NAMES, RANGE_EPSILON, RANGE_FEATURE_INDEX,
    FEMEarlyFeatures,
)


BASE_FEATURE_NAMES=list(_BASE_NAMES)
if len(BASE_FEATURE_NAMES)!=36:
    raise RuntimeError('Rank augmentation requires the exact original36 feature schema')
FEATURE_MODE='rank_contact'
NORMALIZED_SOURCES=[
    'contact_nearest_minus_median_logE','contact_nearest_minus_q25_logE',
    *[name for mm in (5,10,20) for name in (
        f'contact_median_residual_{mm}mm',f'contact_q25_residual_{mm}mm',
        f'contact_max_positive_contrast_{mm}mm')],
]
NORMALIZED_NAMES=['range_normalized_'+name for name in NORMALIZED_SOURCES]
INTERACTIONS=[]
for _mm in (5,10,20):
    for _kind in ('median_residual','q25_residual','max_positive_contrast'):
        _source=f'contact_{_kind}_{_mm}mm';_support=f'contact_support_{_mm}mm'
        INTERACTIONS.append((_source,_support,f'range_normalized_{_source}_times_support_{_mm}mm'))
for _source in NORMALIZED_SOURCES[:2]:
    for _mm in (5,10):
        INTERACTIONS.append((_source,f'contact_support_{_mm}mm',f'range_normalized_{_source}_times_support_{_mm}mm'))
FEATURE_NAMES=BASE_FEATURE_NAMES+NORMALIZED_NAMES+[name for _,_,name in INTERACTIONS]
if len(FEATURE_NAMES)>64 or len(set(FEATURE_NAMES))!=len(FEATURE_NAMES):
    raise RuntimeError('Rank feature schema must be unique and have at most64 entries')
_BASE_INDEX={name:i for i,name in enumerate(BASE_FEATURE_NAMES)}


def augment_features(x36):
    """Return (...,60) public features without modifying input or base columns.

    Range-normalization is applied only to eleven selected-contact contrast
    columns. Map features, prior evidence, support, distance and the range
    itself remain exactly in their original prefix positions.
    """
    original=np.asarray(x36)
    if original.ndim<1 or original.shape[-1]!=36 or original.dtype.kind not in 'fiu':
        raise ValueError('Rank augmentation needs numeric (...,36) features')
    dtype=np.float32 if original.dtype==np.float32 else np.float64
    x=np.asarray(original,dtype=dtype)
    if not np.isfinite(x).all() or np.any(x[...,RANGE_FEATURE_INDEX]<0):
        raise ValueError('Rank base features need finite values and a nonnegative observed range')
    for mm in (5,10,20):
        support=x[...,_BASE_INDEX[f'contact_support_{mm}mm']]
        if np.any((support<0)|(support>1)):
            raise ValueError('Contact support must lie between zero and one')
    denominator=np.maximum(x[...,RANGE_FEATURE_INDEX],RANGE_EPSILON)
    # TRAIN can contain millions of node rows. Allocate one output matrix and
    # fill derived columns in place, rather than retaining 24 temporary arrays
    # or an enlarged float64 copy of an original float32 feature archive.
    result=np.empty((*x.shape[:-1],len(FEATURE_NAMES)),dtype=dtype)
    result[...,:36]=x
    normalized_index={name:36+i for i,name in enumerate(NORMALIZED_SOURCES)}
    with np.errstate(over='ignore'):
        for name in NORMALIZED_SOURCES:
            target=result[...,normalized_index[name]]
            np.divide(x[...,_BASE_INDEX[name]],denominator,out=target)
            np.clip(target,-1.,1.,out=target)
    for i,(source,support,_) in enumerate(INTERACTIONS):
        np.multiply(result[...,normalized_index[source]],x[...,_BASE_INDEX[support]],
                    out=result[...,36+len(NORMALIZED_SOURCES)+i])
    if not np.isfinite(result).all():raise ValueError('Nonfinite augmented rank features')
    return result


def _model_arrays(model):
    if model.get('feature_mode',FEATURE_MODE)!=FEATURE_MODE or model.get('feature_names')!=FEATURE_NAMES:
        raise ValueError('Rank model feature names/order or feature mode differ')
    arrays=[np.asarray(model[key],dtype=float) for key in ('feature_mean','feature_scale','weights')]
    if any(array.shape!=(len(FEATURE_NAMES),) or not np.isfinite(array).all() for array in arrays):
        raise ValueError('Invalid rank coefficient/scaler dimensions or values')
    mean,scale,weight=arrays;bias=float(model['bias'])
    if np.any(scale<=0) or not np.isfinite(bias):raise ValueError('Invalid rank scale or bias')
    minimum=model.get('min_contacts',3)
    if isinstance(minimum,bool) or not isinstance(minimum,Integral) or minimum!=3:
        raise ValueError('Rank head min_contacts must be exactly3')
    if model.get('protected_contacts',2)!=2:raise ValueError('Rank protected prefix must be two contacts')
    if model.get('candidate_gate','always')!='always':raise ValueError('Rank candidate gate must be always')
    if model.get('evidence_gate','corrected_range')!='corrected_range' or model.get('range_epsilon',RANGE_EPSILON)!=RANGE_EPSILON:
        raise ValueError('Rank head requires the unchanged corrected-range gate and epsilon1e-5')
    indices=model.get('feature_indices')
    if indices is not None and (not indices or len(set(indices))!=len(indices) or any(
            isinstance(i,bool) or not isinstance(i,Integral) or not 0<=i<len(FEATURE_NAMES) for i in indices)):
        raise ValueError('Invalid rank feature subset indices')
    effective=weight/scale
    return effective,bias-float(mean@effective)


def _features(x):
    values=np.asarray(x)
    if values.ndim<1 or values.shape[-1] not in (36,len(FEATURE_NAMES)):
        raise ValueError('Rank prediction needs original36 or augmented60 features')
    if values.shape[-1]==36:return augment_features(values)
    if values.dtype.kind not in 'fiu' or not np.isfinite(values).all() or np.any(values[...,RANGE_FEATURE_INDEX]<0):
        raise ValueError('Invalid augmented rank feature input')
    return values


def predict_features(model,x):
    """Offline score transform with the exact original observed-range gate."""
    weight,bias=_model_arrays(model);features=_features(x)
    predicted=expit(features@weight+bias)
    return np.where(features[...,RANGE_FEATURE_INDEX]>RANGE_EPSILON,predicted,0.)


def predict_frames(model,x,raw_p,actual_contacts):
    """Match online min3 behavior using actual observations, not offered time."""
    predicted=predict_features(model,x);raw=np.asarray(raw_p);steps=np.asarray(actual_contacts)
    if raw.shape!=predicted.shape or steps.shape!=predicted.shape[:-1]:
        raise ValueError('Rank feature/raw probability/actual-contact frame axes differ')
    if not np.isfinite(raw).all() or np.any((raw<0)|(raw>1)):
        raise ValueError('Raw probabilities must be finite and in[0,1]')
    if steps.dtype.kind=='b' or not np.isfinite(steps).all() or np.any(steps<0) or np.any(steps!=np.floor(steps)):
        raise ValueError('Actual contact counts must be nonnegative integers')
    return np.where((steps>=3)[...,None],predicted,raw)


def _calibration_value(value):
    if isinstance(value,(str,Path)):return json.loads(Path(value).read_text())
    if not isinstance(value,dict):raise ValueError('Rank calibration must be a JSON path or dictionary')
    return dict(value)


class FEMRankHead:
    """Probability-only rank head over public maps and selected observations."""
    def __init__(self,model_path,mesh,calibration=None):
        self.model_path=Path(model_path);self.model=json.loads(self.model_path.read_text())
        _model_arrays(self.model)
        self.min_contacts=3;self.evidence_gate='corrected_range'
        embedded=self.model.get('calibration')
        if embedded is not None:
            if calibration is not None and _calibration_value(calibration)!=embedded:
                raise ValueError('Supplied calibration differs from rank model-bound calibration')
            calibration=embedded
        else:
            supplied=calibration
            path=Path(self.model.get('calibration_path','') if isinstance(supplied,dict) else supplied or self.model.get('calibration_path',''))
            if not path.is_absolute():path=self.model_path.parent/path
            expected=self.model.get('calibration_sha256')
            if not expected or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError('Missing or mismatched rank model-bound calibration SHA')
            if isinstance(supplied,dict) and supplied!=_calibration_value(path):
                raise ValueError('Supplied calibration differs from rank model-bound calibration')
            calibration=path
        self.features=FEMEarlyFeatures(mesh,calibration,feature_mode='map_contact')

    def predict_map(self,smap,prior,observations):
        obs=self.features.validate_observations(smap,observations)
        if smap.n_obs<3:return smap
        x36=self.features.transform(smap,prior,obs)
        p=predict_features(self.model,x36)
        return replace(smap,p_abnormal=np.asarray(p,dtype=float))

    def predict_features(self,x):return predict_features(self.model,x)
