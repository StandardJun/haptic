"""TRAIN-only error correction with an exact unchanged protected prefix."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from explore.fem_curve_boosting import bin_features, tree_predict
from explore.fem_curve_retraining import augment, predict
from explore.fem_early_area_head_v2 import FEMEarlyAreaHeadV2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def residual_predict(model, features, raw_probability, steps, base_model):
    """Same selected-public-feature calculation in online and batched replay."""
    if model['schema'] != 'haptic-curve-residual-booster-v1':
        raise ValueError('Unknown residual curve model')
    initial = predict(base_model, features, raw_probability, steps)
    margin = logit(np.clip(initial, 1e-5, 1 - 1e-5))
    x = np.concatenate([augment(features), np.clip(margin[..., None], -10, 10)], axis=-1)
    bins = bin_features(x.reshape(-1, 82), [np.asarray(e) for e in model['edges']])
    score = margin.ravel().copy()
    for tree in model['trees']:
        score += model['learning_rate'] * tree_predict(tree, bins)
    probability = expit(score).reshape(initial.shape)
    probability = np.where(np.maximum(features[..., 19], features[..., 69]) > 1e-5,
                           probability, 0.)
    return np.where((np.asarray(steps) >= 5)[:, None], probability, raw_probability)


def blend_scores(reference, correction, steps, parameters):
    steps = np.asarray(steps)
    fraction = np.clip((steps - parameters['ramp_start'])
                       / (parameters['ramp_end'] - parameters['ramp_start']), 0., 1.)
    alpha = parameters['weight'] * fraction[:, None]
    result = (1 - alpha) * reference + alpha * correction ** parameters['power']
    # Explicit assignment keeps every early score bitwise equal, including zeros.
    result[steps <= parameters['ramp_start']] = reference[steps <= parameters['ramp_start']]
    return result


class FEMResidualCurveHead:
    uses_selected_curves = True

    def __init__(self, path, mesh):
        self.model = json.loads(Path(path).read_text())
        model = self.model
        if (model.get('schema') != 'haptic-dual-budget-residual-head-v1'
                or model['max_contacts'] not in [40, 45]
                or not 10 <= model['ramp_start'] < model['ramp_end'] <= 40
                or not np.isfinite(model['weight']) or not 0 < model['weight'] <= 1
                or not np.isfinite(model['power']) or model['power'] < 1):
            raise ValueError('Invalid dual-budget residual descriptor')
        for key in ['base', 'residual_model']:
            if sha(model[key + '_path']) != model[key + '_sha256']:
                raise ValueError('Residual head asset SHA mismatch')
        for source, expected in model['source_sha256'].items():
            if sha(source) != expected:
                raise ValueError('Residual head source SHA mismatch')
        self.base = FEMEarlyAreaHeadV2(model['base_path'], mesh)
        self.residual = json.loads(Path(model['residual_model_path']).read_text())
        if sha(self.residual['base_model_path']) != self.residual['base_model_sha256']:
            raise ValueError('Residual initial model SHA mismatch')
        self.initial = json.loads(Path(self.residual['base_model_path']).read_text())
        self.mesh = mesh

    def predict_map(self, raw, prior, observations, presses):
        if raw.n_obs > self.model['max_contacts']:
            raise ValueError('Contact count exceeds this40/45 descriptor budget')
        reference = self.base.predict_map(raw, prior, observations, presses)
        if raw.n_obs <= self.model['ramp_start']:
            return reference
        features = self.base.base.features.transform(raw, prior, observations, presses)
        correction = residual_predict(self.residual, features[None], raw.p_abnormal[None],
                                      np.array([raw.n_obs]), self.initial)
        score = blend_scores(reference.p_abnormal[None], correction,
                             np.array([raw.n_obs]), self.model)[0]
        result = replace(reference, p_abnormal=score)
        result.validate(self.mesh.n_vertices)
        return result
