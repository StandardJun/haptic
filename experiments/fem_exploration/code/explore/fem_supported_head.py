"""Conservative classification support on actual observed mesh vertices.

This changes output scores only. Unobserved vertices remain in the complete
evaluation surface and have classification score zero while support is active.
The coefficient artifacts, physics map, contact policy and threshold stay fixed.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from explore.ab_experiment import ABHead
from explore.fem_early_head import FEMEarlyHead

SCHEMA = 'haptic-fem-supported-head-v1'
SUPPORT_MODES = ('observed_all', 'observed_early_then_old', 'observed_at5_memory_then_old')
MIN_CONTACTS = 3
EARLY_CONTACTS_MAX = 5


def support_frames(p, raw_p, actual_contacts, observed_mask, mode,
                   reference_p=None, frame_groups=None):
    """Apply support to full-surface offline outputs with actual contact counts."""
    if mode not in SUPPORT_MODES:
        raise ValueError('Unknown classification support mode')
    p, raw_p, mask = np.asarray(p), np.asarray(raw_p), np.asarray(observed_mask)
    steps = np.asarray(actual_contacts)
    if (p.ndim != 2 or raw_p.shape != p.shape or mask.shape != p.shape or
            mask.dtype != np.bool_ or steps.shape != (len(p),)):
        raise ValueError('Support requires frame,node probabilities and a boolean observed mask')
    if (not np.isfinite(steps).all() or np.any(steps < 0) or
            np.any(steps != np.floor(steps)) or not np.array_equal(mask.sum(1), steps)):
        raise ValueError('Observed support and actual contact counts differ')
    for value in (p, raw_p):
        if not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
            raise ValueError('Invalid classification probabilities')
    supported = np.where(mask, p, 0.)
    result = np.where((steps >= MIN_CONTACTS)[:, None], supported, raw_p)
    if mode in ('observed_early_then_old', 'observed_at5_memory_then_old'):
        reference_p = np.asarray(reference_p)
        if (reference_p.shape != p.shape or not np.isfinite(reference_p).all() or
                np.any((reference_p < 0) | (reference_p > 1))):
            raise ValueError('Staged support needs exact full-surface reference probabilities')
        if mode == 'observed_early_then_old':
            result = np.where((steps > EARLY_CONTACTS_MAX)[:, None], reference_p, result)
        else:
            groups = np.asarray(frame_groups)
            if groups.ndim != 2 or len(groups) != len(p) or groups.dtype.kind not in 'iu':
                raise ValueError('Memory support requires explicit integer episode group identities')
            result = reference_p.copy()
            for group in np.unique(groups, axis=0):
                use = np.all(groups == group, axis=1)
                if len(np.unique(steps[use])) != use.sum():
                    raise ValueError('Repeated memory frame step within one episode')
                anchor = np.flatnonzero(use & (steps == EARLY_CONTACTS_MAX))
                if (steps[use] >= EARLY_CONTACTS_MAX).any() and len(anchor) != 1:
                    raise ValueError('Memory support requires exactly one contact5 frame per episode')
                if not len(anchor):
                    continue
                frozen = supported[anchor[0]]
                result[anchor[0]] = frozen
                memory = np.where(frozen > .5, frozen, 0.)
                later = use & (steps > EARLY_CONTACTS_MAX)
                result[later] = np.maximum(reference_p[later], memory)
    return result


class FEMSupportedHead:
    """SHA-bound wrapper around an unchanged fitted FEMEarlyHead artifact."""
    def __init__(self, model_path, mesh):
        self.model_path = Path(model_path)
        self.model = json.loads(self.model_path.read_text())
        if self.model.get('schema') != SCHEMA:
            raise ValueError('Unknown supported-head descriptor schema')
        self.mode = self.model.get('support_mode')
        if self.mode not in SUPPORT_MODES:
            raise ValueError('Unknown classification support mode')
        self.min_contacts = EARLY_CONTACTS_MAX if self.mode == 'observed_at5_memory_then_old' else MIN_CONTACTS
        if self.model.get('min_contacts', self.min_contacts) != self.min_contacts:
            raise ValueError('Predeclared wrapper minimum contact count differs')
        if self.model.get('minimum_contacts', self.min_contacts) != self.min_contacts:
            raise ValueError('Predeclared wrapper minimum contact count differs')
        if self.model.get('early_contacts_max', EARLY_CONTACTS_MAX) != EARLY_CONTACTS_MAX:
            raise ValueError('Predeclared early support ends at actual contact5')
        self.base = FEMEarlyHead(self._bound_path('base_model'), mesh)
        if self.base.min_contacts != MIN_CONTACTS:
            raise ValueError('Support requires the predeclared min_contacts3 base model')
        self.reference = (ABHead(self._bound_path('reference_model'), mesh)
            if self.mode in ('observed_early_then_old', 'observed_at5_memory_then_old') else None)
        self.n_vertices = mesh.n_vertices
        self._history = ()
        self._memory = None

    def _bound_path(self, stem):
        value = self.model.get(stem+'_path')
        digest = self.model.get(stem+'_sha256')
        if not isinstance(value, str) or not value or not isinstance(digest, str):
            raise ValueError('Missing SHA-bound '+stem+' artifact')
        path = Path(value)
        if not path.is_absolute():
            path = self.model_path.parent/path
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Mismatched SHA-bound '+stem+' artifact')
        return path

    def predict_map(self, smap, prior, observations):
        history = self.base.features.validate_observations(smap, observations)
        if self.mode == 'observed_at5_memory_then_old':
            signatures = tuple((int(o.vertex_id),float(o.logE_hat),float(o.sd_logE),o.method) for o in history)
            if smap.n_obs == 0:
                self._history, self._memory = (), None
            elif (len(signatures) < len(self._history) or
                    signatures[:len(self._history)] != self._history):
                raise ValueError('Memory head requires one strict public history prefix; reset at n_obs0')
            self._history = signatures
            if smap.n_obs < EARLY_CONTACTS_MAX:
                return self.reference.predict_map(smap, prior)
            if smap.n_obs > EARLY_CONTACTS_MAX:
                if self._memory is None:
                    raise ValueError('Memory head must observe the actual contact5 output first')
                reference = self.reference.predict_map(smap, prior)
                return replace(reference,p_abnormal=np.maximum(reference.p_abnormal,self._memory))
        if smap.n_obs < MIN_CONTACTS:
            return smap
        if self.reference is not None and smap.n_obs > EARLY_CONTACTS_MAX:
            return self.reference.predict_map(smap, prior)
        predicted = self.base.predict_map(smap, prior, history)
        mask = np.zeros(self.n_vertices, dtype=bool)
        mask[np.asarray(smap.observed_vertices, dtype=int)] = True
        p = np.where(mask, predicted.p_abnormal, 0.)
        if self.mode == 'observed_at5_memory_then_old':
            self._memory = np.where(p > .5,p,0.).copy()
        return replace(predicted, p_abnormal=p)
