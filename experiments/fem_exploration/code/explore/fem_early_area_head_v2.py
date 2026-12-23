"""Expand early detections near measured contacts, then check their evidence.

Only selected force curves enter the classifier. At contacts 5--10 an existing
TRAIN154 classifier may add vertices within 5 mm of a measured contact. Positive
vertices at contact 10 are retained while the frozen late classifier supports
them. Its required score rises to the late model's operating point at contact
40, where the frozen model is returned exactly.

These are classification scores, not calibrated probabilities. The memory
reduces abrupt handoff losses; it cannot guarantee monotonic true Dice. This
wrapper never changes the physical map or feeds predictions into acquisition.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from explore.fem_curve_head_v2 import FEMCurveHeadV2, expert_predict
from explore.fem_curve_retraining import predict


class FEMEarlyAreaHeadV2:
    uses_selected_curves = True

    def __init__(self, path, mesh):
        self.model = json.loads(Path(path).read_text())
        model = self.model
        if (model.get('schema') != 'haptic-early-area-head-v2'
                or model['start_contacts'] != 5
                or model['memory_contacts'] != 10
                or model['final_contacts'] != 40):
            raise ValueError('Unsupported early-area memory contract')
        for key in ['base', 'early_model']:
            digest = hashlib.sha256(Path(model[key + '_path']).read_bytes()).hexdigest()
            if digest != model[key + '_sha256']:
                raise ValueError('Early-area asset SHA mismatch')
        for source, expected in model['source_sha256'].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
                raise ValueError('Early-area source binding mismatch')
        if (not np.isfinite(model['power']) or model['power'] < 1
                or not 0 < model['radius_m'] < .04
                or not 0 < model['handoff_raw_score_start'] < .5):
            raise ValueError('Invalid early-area operating parameters')
        self.base = FEMCurveHeadV2(model['base_path'], mesh)
        self.early = json.loads(Path(model['early_model_path']).read_text())
        self.mesh = mesh
        self.memory = None
        self.prefix = None

    def predict_map(self, raw, prior, observations, presses):
        # Advance the original model with the same actual history at every call.
        # Its own 5-contact memory never receives this wrapper's predictions.
        original = self.base.predict_map(raw, prior, observations, presses)
        n_contacts = raw.n_obs
        if n_contacts == 0:
            self.memory = None
            self.prefix = None
        if n_contacts < 5 or n_contacts >= 40:
            return original

        features = self.base.features.transform(raw, prior, observations, presses)
        if n_contacts <= 10:
            early_score = predict(self.early, features[None],
                                  raw.p_abnormal[None], np.array([n_contacts]))[0]
            distances = np.linalg.norm(
                self.mesh.vertices[:, None]
                - self.mesh.vertices[raw.observed_vertices][None], axis=2)
            measured_neighborhood = distances.min(axis=1) <= self.model['radius_m']
            added_score = np.where(measured_neighborhood,
                                   early_score ** self.model['power'], 0.)
            score = np.maximum(original.p_abnormal, added_score)
            if n_contacts == 10:
                self.memory = np.where(score > .5, score, 0.).copy()
                self.prefix = tuple(raw.observed_vertices)
        else:
            if (self.memory is None
                    or tuple(raw.observed_vertices[:10]) != self.prefix):
                raise ValueError('Early-area handoff requires actual 10-contact snapshot')
            late_score = expert_predict(self.base.late, features, raw)
            fraction = (n_contacts - 10) / 30
            start = self.model['handoff_raw_score_start']
            final = .5 ** (1 / self.base.late['power'])
            threshold = start + (final - start) * fraction
            retained_score = np.where(late_score > threshold, self.memory, 0.)
            score = np.maximum(original.p_abnormal, retained_score)

        result = replace(original, p_abnormal=score)
        result.validate(self.mesh.n_vertices)
        return result
