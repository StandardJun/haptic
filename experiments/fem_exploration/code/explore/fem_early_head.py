"""Early FEM anomaly classification from public maps and selected observations.

Geometry calibration uses only designated homogeneous TRAIN cases. At inference
the API accepts the public map, OrganPrior and the ordered observations actually
selected so far. It never accepts Scene, a response bank, labels or true
background stiffness. Outputs are learned classification scores, not GP
posteriors; physical means/SD and the evaluation threshold remain unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.special import expit

from explore.ab_fem_cache import mesh_fingerprint
from explore.anomaly_head import FEATURE_NAMES as _MAP_NAMES, MapFeatures
from haptic.contracts import LocalStiffnessObs, ORGANS

MAP_FEATURE_NAMES = list(_MAP_NAMES)
SCALES_M = (.005, .010, .020)
CONTACT_FEATURE_NAMES = [
    'contact_nearest_minus_median_logE', 'contact_nearest_minus_q25_logE',
    'contact_observed_range_logE', 'contact_nearest_distance_over_5mm',
]
for _mm in (5, 10, 20):
    CONTACT_FEATURE_NAMES += [f'contact_median_residual_{_mm}mm',
        f'contact_q25_residual_{_mm}mm', f'contact_support_{_mm}mm',
        f'contact_max_positive_contrast_{_mm}mm']
CONTACT_FEATURE_NAMES += ['contact_raw_prior_z_evidence_10mm',
    'contact_corrected_prior_z_evidence_10mm', 'contact_median_prior_z']
FEATURE_NAMES = MAP_FEATURE_NAMES + CONTACT_FEATURE_NAMES
RANGE_FEATURE_INDEX = FEATURE_NAMES.index('contact_observed_range_logE')
FEATURE_MODES = ('map17', 'map_contact')
CALIBRATION_SCHEMA = 'haptic-fem-geometry-calibration-v1'
LOG_CONTRAST_CLIP = 1.
PRIOR_Z_CLIP = 5.
DISTANCE_CLIP = 8.
RANGE_EPSILON = 1e-5


def feature_names(mode='map_contact'):
    if mode not in FEATURE_MODES:
        raise ValueError('Unknown FEM early feature mode')
    return list(MAP_FEATURE_NAMES if mode == 'map17' else FEATURE_NAMES)


def _read_calibration(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text())
    if not isinstance(value, dict):
        raise ValueError('Contact features need a calibration JSON path or dictionary')
    return dict(value)


class FEMEarlyFeatures:
    """Unmodified MAP17 plus 19 interpretable contact-evidence features.

    Corrected observations are c_i=logE_hat_i-bias(vertex_i). Residual kernels
    use c_i-median(c), c_i-q25(c), and 5/10/20mm Euclidean surface distances.
    The range is computed from selected contacts only. Prior-z evidence is
    clipped to +/-5 and shrinks toward zero without spatial support. These
    deterministic-FEM features do not establish robustness to sensor noise.
    """
    def __init__(self, mesh, calibration=None, feature_mode='map_contact'):
        mesh.validate()
        self.mesh, self.feature_mode = mesh, feature_mode
        self.feature_names = feature_names(feature_mode)
        self.map_features = MapFeatures(mesh)
        self.bias = self.bias_sd = None
        self.calibration = None
        if feature_mode == 'map17':
            return
        data = _read_calibration(calibration)
        if data.get('schema') != CALIBRATION_SCHEMA or data.get('mesh_fingerprint') != mesh_fingerprint(mesh):
            raise ValueError('Geometry calibration schema or full mesh fingerprint differs')
        ids = np.asarray(data.get('vertex_ids'))
        bias = np.asarray(data.get('bias_logE'), dtype=float)
        sd = np.asarray(data.get('bias_sd_logE'), dtype=float)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids) or
                len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= mesh.n_vertices) or
                bias.shape != ids.shape or sd.shape != ids.shape or
                not np.isfinite(bias).all() or not np.isfinite(sd).all() or np.any(sd < 0)):
            raise ValueError('Invalid geometry calibration vertex/bias arrays')
        if not isinstance(data.get('training_provenance'), dict) or not data['training_provenance']:
            raise ValueError('Geometry calibration needs explicit training provenance')
        self.bias = np.full(mesh.n_vertices, np.nan)
        self.bias_sd = np.full(mesh.n_vertices, np.nan)
        self.bias[ids], self.bias_sd[ids] = bias, sd
        self.bias.flags.writeable = self.bias_sd.flags.writeable = False
        self.calibration = data

    def validate_observations(self, smap, observations):
        smap.validate(self.mesh.n_vertices)
        if smap.mesh_id != self.mesh.mesh_id:
            raise ValueError('Map and feature mesh identities differ')
        obs = list(observations)
        if len(obs) != smap.n_obs:
            raise ValueError('Observation history must exactly match actual map contact count')
        ids = []
        for item in obs:
            if not isinstance(item, LocalStiffnessObs):
                raise TypeError('History must contain public LocalStiffnessObs objects')
            if isinstance(item.vertex_id, bool) or not isinstance(item.vertex_id, Integral):
                raise ValueError('Contact vertex must be an original integer ID')
            item.validate()
            ids.append(int(item.vertex_id))
        if ids != list(smap.observed_vertices):
            raise ValueError('Observation order/IDs differ from the selected map history')
        if self.bias is not None and ids and not np.isfinite(self.bias[ids]).all():
            raise ValueError('A selected contact has no geometry calibration')
        return obs

    def transform(self, smap, prior, observations):
        obs = self.validate_observations(smap, observations)
        prior.validate()
        base = self.map_features.transform(smap, prior)
        if self.feature_mode == 'map17':
            return base
        n = self.mesh.n_vertices
        if not obs:
            extra = np.zeros((n, len(CONTACT_FEATURE_NAMES)))
            extra[:, CONTACT_FEATURE_NAMES.index('contact_nearest_distance_over_5mm')] = DISTANCE_CLIP
            return np.column_stack([base, extra]).astype(np.float32)
        ids = np.asarray([item.vertex_id for item in obs], dtype=int)
        raw = np.asarray([item.logE_hat for item in obs], dtype=float)
        obs_sd = np.asarray([item.sd_logE for item in obs], dtype=float)
        corrected = raw - self.bias[ids]
        median, q25 = float(np.median(corrected)), float(np.quantile(corrected, .25))
        residual = np.clip(corrected - median, -LOG_CONTRAST_CLIP, LOG_CONTRAST_CLIP)
        lower_residual = np.clip(corrected - q25, -LOG_CONTRAST_CLIP, LOG_CONTRAST_CLIP)
        distance2 = np.sum((self.mesh.vertices[:, None] - self.mesh.vertices[ids][None]) ** 2, axis=2)
        nearest = distance2.argmin(axis=1)
        columns = [residual[nearest], lower_residual[nearest],
            np.full(n, min(float(np.ptp(corrected)), LOG_CONTRAST_CLIP)),
            np.minimum(np.sqrt(distance2[np.arange(n), nearest]) / .005, DISTANCE_CLIP)]
        kernels = {}
        for scale in SCALES_M:
            weight = np.exp(-distance2 / (2 * scale * scale))
            kernels[scale] = weight
            normalizer = np.maximum(weight.sum(axis=1), 1e-12)
            columns += [weight @ residual / normalizer, weight @ lower_residual / normalizer,
                weight.max(axis=1), (weight * np.maximum(residual, 0.)[None]).max(axis=1)]
        probabilities = np.array([prior.organ_probs[organ] for organ in ORGANS])
        means = np.array([prior.mu_logE[organ] for organ in ORGANS])
        deviations = np.array([prior.sd_logE[organ] for organ in ORGANS])
        prior_mean = float(probabilities @ means)
        prior_variance = float(probabilities @ (deviations ** 2 + (means - prior_mean) ** 2))
        variance = np.maximum(prior_variance + obs_sd ** 2 + self.bias_sd[ids] ** 2, 1e-12)
        raw_z = np.clip((raw - prior_mean) / np.sqrt(variance), -PRIOR_Z_CLIP, PRIOR_Z_CLIP)
        corrected_z = np.clip((corrected - prior_mean) / np.sqrt(variance), -PRIOR_Z_CLIP, PRIOR_Z_CLIP)
        weight = kernels[.010]
        normalizer = 1. + weight.sum(axis=1)
        median_z = np.clip((median - prior_mean) / np.sqrt(max(prior_variance + float(np.median(obs_sd ** 2 + self.bias_sd[ids] ** 2)), 1e-12)),
                           -PRIOR_Z_CLIP, PRIOR_Z_CLIP)
        columns += [weight @ raw_z / normalizer, weight @ corrected_z / normalizer, np.full(n, median_z)]
        result = np.column_stack([base, *columns]).astype(np.float32)
        if result.shape != (n, len(self.feature_names)) or not np.isfinite(result).all():
            raise ValueError('Invalid early FEM public feature matrix')
        return result


def transform_features(smap, mesh, prior, observations, calibration=None, feature_mode='map_contact'):
    return FEMEarlyFeatures(mesh, calibration, feature_mode).transform(smap, prior, observations)


def _model_arrays(model):
    mode = model.get('feature_mode', 'map17')
    names = feature_names(mode)
    if model.get('feature_names') != names:
        raise ValueError('Early head feature names/order differ')
    arrays = [np.asarray(model[key], dtype=float) for key in ('feature_mean', 'feature_scale', 'weights')]
    if any(array.shape != (len(names),) or not np.isfinite(array).all() for array in arrays):
        raise ValueError('Invalid early head coefficient/scaler shape')
    mean, scale, weight = arrays
    bias = float(model['bias'])
    if np.any(scale <= 0) or not np.isfinite(bias):
        raise ValueError('Invalid early head scale or bias')
    minimum = model.get('min_contacts', 11 if model.get('protected_contacts') == 10 else 1)
    if isinstance(minimum, bool) or not isinstance(minimum, Integral) or minimum not in (1, 3, 11):
        raise ValueError('min_contacts must be 1, 3 or 11')
    if 'protected_contacts' in model and model['protected_contacts'] != minimum - 1:
        raise ValueError('Protected-prefix metadata differs from min_contacts')
    if model.get('candidate_gate', 'always') != 'always':
        raise ValueError('Early head candidate gate must be explicitly always')
    gate = model.get('evidence_gate', 'always')
    if gate not in ('always', 'corrected_range'):
        raise ValueError('Unknown early evidence gate')
    if gate == 'corrected_range':
        if mode != 'map_contact' or minimum != 3 or model.get('range_epsilon', RANGE_EPSILON) != RANGE_EPSILON:
            raise ValueError('Corrected-range gate requires map_contact, min_contacts3 and fixed epsilon1e-5')
    indices = model.get('feature_indices')
    if indices is not None and (not indices or len(set(indices)) != len(indices) or
            any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(names) for i in indices)):
        raise ValueError('Invalid early head feature subset indices')
    effective = weight / scale
    return mode, int(minimum), gate, effective, bias - float(mean @ effective)


def predict_features(model, x):
    """Exact offline score transform, including the optional range evidence gate.

    x may have (..., D) axes. Contact-count/prefix bypass belongs in
    predict_frames(), where the corresponding raw probabilities are available.
    """
    _, _, gate, weight, bias = _model_arrays(model)
    x = np.asarray(x)
    if x.ndim < 1 or x.shape[-1] != len(weight) or not np.isfinite(x).all():
        raise ValueError('Invalid early head feature input')
    p = expit(x @ weight + bias)
    if gate == 'corrected_range':
        p = np.where(x[..., RANGE_FEATURE_INDEX] > RANGE_EPSILON, p, 0.)
    return p


def predict_frames(model, x, raw_p, actual_contacts):
    """Match online output using actual contact counts, never offered budgets."""
    _, minimum, _, _, _ = _model_arrays(model)
    predicted = predict_features(model, x)
    raw_p = np.asarray(raw_p)
    steps = np.asarray(actual_contacts)
    if raw_p.shape != predicted.shape or steps.shape != predicted.shape[:-1]:
        raise ValueError('Feature frame, raw probability and actual-contact axes differ')
    if not np.isfinite(steps).all() or np.any(steps < 0) or np.any(steps != np.floor(steps)):
        raise ValueError('Actual contact counts must be nonnegative integers')
    return np.where((steps >= minimum)[..., None], predicted, raw_p)


class FEMEarlyHead:
    def __init__(self, model_path, mesh, calibration=None):
        self.model_path = Path(model_path)
        self.model = json.loads(self.model_path.read_text())
        mode, self.min_contacts, self.evidence_gate, _, _ = _model_arrays(self.model)
        if mode == 'map_contact':
            declared = self.model.get('calibration')
            if declared is not None:
                if calibration is not None and _read_calibration(calibration) != declared:
                    raise ValueError('Supplied calibration differs from the model-bound calibration')
                calibration = declared
            else:
                supplied = calibration
                path = Path(self.model.get('calibration_path', '') if isinstance(supplied, dict) else
                            supplied or self.model.get('calibration_path', ''))
                if not path.is_absolute():
                    path = self.model_path.parent / path
                expected = self.model.get('calibration_sha256')
                if not expected or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError('Missing or mismatched model-bound calibration file SHA')
                if isinstance(supplied, dict) and supplied != _read_calibration(path):
                    raise ValueError('Supplied calibration differs from the model-bound calibration')
                calibration = path
        self.features = FEMEarlyFeatures(mesh, calibration, mode)

    def predict_map(self, smap, prior, observations):
        obs = self.features.validate_observations(smap, observations)
        if smap.n_obs < self.min_contacts:
            return smap
        x = self.features.transform(smap, prior, obs)
        p = predict_features(self.model, x)
        return replace(smap, p_abnormal=np.asarray(p, dtype=float))

    def predict_features(self, x):
        return predict_features(self.model, x)
