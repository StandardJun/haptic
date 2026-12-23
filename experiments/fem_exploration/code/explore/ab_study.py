"""Audit region-aware A/B integration and report four independent outcomes.

One directory describes one backend/cohort. Offered budgets stay on the full
0..H axis even when the allowed contact candidates are exhausted. Repeated
seeds are averaged within each scene before the paired scene bootstrap.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import re

import numpy as np
import yaml


CORE = ('dice', 'false_alarm_rate', 'logE_rmse', 'clean_scene_false_positive')
REPORT = (5, 10, 20, 40)
DIRECTIONS = dict(dice=1, false_alarm_rate=-1, logE_rmse=-1, clean_scene_false_positive=-1)
LABELS = {
    'dice': 'Dice on abnormal scenes (higher is better)',
    'false_alarm_rate': 'Normal-vertex false alarm fraction (lower is better)',
    'logE_rmse': 'True stiffness RMSE [log10(E/Pa)] (lower is better)',
    'clean_scene_false_positive': 'Clean-scene false positive fraction (lower is better)',
}
KOREAN = dict(dice='이상 장면 Dice', false_alarm_rate='정상 꼭짓점 오경보율',
              logE_rmse='실제 강성 RMSE [log10(E/Pa)]',
              clean_scene_false_positive='정상 장면 오탐률')
OBSERVATIONS = ('vertex_id', 'logE_hat', 'obs_sd_logE')
TAGS = ('method', 'prior', 'seed', 'scene_id', 'step')
REQUIRED = set(TAGS) | {'organ', 'n_gt_abnormal', 'n_pred_abnormal',
    'actual_contacts', 'exhausted', 'termination_reason', *CORE}
HEX256 = re.compile(r'^[0-9a-fA-F]{64}$')
HEAD_GATES = ('raw_any_p_gt_0.5', 'always_after_10')


@dataclass
class Study:
    out: Path
    config: dict
    manifest: dict
    methods: list[str]
    priors: list[str]
    seeds: list[int]
    scene_ids: list[int]
    horizon: int
    report_contacts: list[int]
    abnormal: np.ndarray
    arrays: dict
    actual: dict
    exhausted: dict
    rows: dict
    traces: dict
    audit: dict


def _unique(values, label):
    if not values or len(set(values)) != len(values):
        raise ValueError(f'{label} must be nonempty and unique')
    return values


def _integer(value, label):
    try:
        result = int(value)
        if isinstance(value, bool) or float(value) != result:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Invalid integer {label}: {value!r}') from exc
    return result


def _flag(value):
    if str(value).lower() in ('1', 'true'):
        return True
    if str(value).lower() in ('0', 'false'):
        return False
    raise ValueError(f'Invalid exhausted flag: {value!r}')


def _equal(a, b):
    if a == '' or b == '':
        return a == b
    try:
        return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-12, equal_nan=True))
    except (TypeError, ValueError):
        return a == b


def _read_csv(path, required):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not required <= set(fields):
            raise ValueError(f'Missing or duplicate columns in {path.name}: {sorted(required - set(fields))}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Malformed CSV row in {path.name}')
    return rows, fields


def _row_key(row):
    return (row['method'], row['prior'], _integer(row['seed'], 'seed'),
            _integer(row['scene_id'], 'scene_id'), _integer(row['step'], 'step'))


def _sha_binding(out, manifest, name):
    digest = manifest.get(f'{name}_sha256', '')
    if not isinstance(digest, str) or not HEX256.fullmatch(digest):
        raise ValueError(f'Missing or invalid {name}_sha256')
    path_value = manifest.get(f'{name}_path')
    if not path_value:
        return 'declared identifier; bytes not supplied'
    path = Path(path_value)
    if not path.is_absolute():
        path = out / path
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest.lower():
        raise ValueError(f'{name} artifact SHA mismatch')
    return 'artifact bytes verified'


def audit_provenance(out, config, manifest, methods):
    """Check scene identities as (generation seed, scene id), never id alone."""
    provenance = manifest.get('model_provenance') or {}
    phase = str(provenance.get('phase', manifest.get('phase', 'exploratory')))
    split_for_phase = dict(train='train', training='train', validation='validation', val='validation',
        holdout='holdout', test='holdout', evaluation='holdout',
        confirmatory='holdout', confirmation='holdout', locked='holdout')
    config_split = split_for_phase.get(str(config.get('phase', '')).lower())
    manifest_split = split_for_phase.get(str(manifest.get('phase', '')).lower())
    if config_split and manifest_split and config_split != manifest_split:
        raise ValueError('Configuration and manifest evaluation phases differ')
    data_split = config_split or manifest_split
    confirmatory = phase.lower() in ('confirmatory', 'confirmation', 'holdout', 'locked') or data_split == 'holdout'
    if confirmatory and data_split in ('train', 'validation'):
        raise ValueError('Confirmatory provenance cannot evaluate training/validation scenes')
    evaluated_split = 'holdout' if confirmatory else data_split
    splits = manifest.get('splits') or {}
    normalized = {}
    for original_name, split in splits.items():
        name = 'holdout' if original_name in ('evaluation', 'test') else original_name
        if name not in ('train', 'validation', 'holdout'):
            continue
        if name in normalized or not isinstance(split, dict):
            raise ValueError('Ambiguous provenance split definition')
        seed = _integer(split.get('scene_seed'), 'split scene_seed')
        ids = [_integer(value, 'split scene_id') for value in split.get('scene_ids', [])]
        if len(set(ids)) != len(ids) or any(sid < 0 for sid in ids):
            raise ValueError('Duplicate or negative scene identity in provenance split')
        normalized[name] = {(seed, sid) for sid in ids}
    for a, b in combinations(normalized, 2):
        if normalized[a] & normalized[b]:
            raise ValueError(f'Provenance split overlap: {a}/{b}')
    scene_seed = _integer(config.get('scene_seed', manifest.get('scene_seed')), 'scene_seed')
    if manifest.get('scene_seed') is not None and _integer(manifest['scene_seed'], 'manifest scene_seed') != scene_seed:
        raise ValueError('Configuration and manifest generation seeds differ')
    current = {(scene_seed, sid) for sid in manifest['scene_ids']}
    if evaluated_split is not None:
        if evaluated_split in normalized and normalized[evaluated_split] != current:
            raise ValueError(f'{evaluated_split.capitalize()} provenance does not describe the evaluated scenes')
        for name, identities in normalized.items():
            if name != evaluated_split and identities & current:
                raise ValueError(f'Evaluation overlaps {name} scenes')
    else:
        # An unlabeled exploratory cohort keeps the original strict holdout-style guard.
        if 'holdout' in normalized and normalized['holdout'] != current:
            raise ValueError('Holdout provenance does not describe the evaluated scenes')
        for name in ('train', 'validation'):
            if normalized.get(name, set()) & current:
                raise ValueError(f'Evaluation overlaps {name} scenes')
    digest = provenance.get('model_sha256')
    model_path = provenance.get('model_path')
    artifact_gates = set()
    if digest is not None and (not isinstance(digest, str) or not HEX256.fullmatch(digest)):
        raise ValueError('Invalid model SHA')
    model_binding = 'not supplied'
    if model_path:
        path = Path(model_path)
        if not path.is_absolute():
            path = out / path
        if not digest or hashlib.sha256(path.read_bytes()).hexdigest() != digest.lower():
            raise ValueError('Model artifact SHA mismatch')
        artifact_gates.add(json.loads(path.read_text()).get('candidate_gate'))
        model_binding = 'artifact bytes verified'
    elif digest:
        model_binding = 'declared identifier; bytes not supplied'
    configured_models = 0
    for method in config['methods']:
        configured_path = method.get('prediction_head')
        if not configured_path:
            continue
        path = Path(configured_path)
        if not path.is_absolute():
            local = out / path
            path = local if local.exists() else Path(__file__).resolve().parents[1] / path
        if not digest or hashlib.sha256(path.read_bytes()).hexdigest() != digest.lower():
            raise ValueError('Configured prediction head differs from model provenance SHA')
        artifact_gates.add(json.loads(path.read_text()).get('candidate_gate'))
        configured_models += 1
    pair = manifest.get('reference_pair', ['early_router', 'head_model'])
    learned = bool(configured_models) or (isinstance(pair, list) and len(pair) == 2 and pair[1] in methods)
    declared_gate = provenance.get('candidate_gate')
    if artifact_gates and (len(artifact_gates) != 1 or not artifact_gates <= set(HEAD_GATES)):
        raise ValueError('Unsupported or inconsistent verified model candidate gate')
    artifact_gate = next(iter(artifact_gates)) if artifact_gates else None
    if artifact_gate is not None and declared_gate is not None and artifact_gate != declared_gate:
        raise ValueError('Declared candidate gate differs from verified model artifact')
    candidate_gate = artifact_gate or declared_gate
    if learned and candidate_gate not in HEAD_GATES:
        raise ValueError('Learned-head study requires an explicit supported candidate_gate')
    if configured_models and not model_path:
        model_binding = 'configured artifact bytes verified'
    if confirmatory:
        required_splits = ('train', 'validation', 'holdout') if learned else ('holdout',)
        if any(not normalized.get(name) for name in required_splits):
            raise ValueError('Confirmatory study is missing required scene-split provenance')
        if learned and (not digest or not (provenance.get('selection') or provenance.get('selection_rationale'))):
            raise ValueError('Confirmatory learned model requires SHA and fixed-validation selection provenance')
    return dict(phase=phase, evaluated_split=evaluated_split, scene_seed=scene_seed,
        confirmatory=confirmatory,
        split_sizes={name: len(values) for name, values in normalized.items()},
        split_overlap=False, model_sha256=digest, model_binding=model_binding,
        configured_model_artifacts_checked=configured_models,
        candidate_gate=candidate_gate,
        candidate_gate_source='verified model artifact' if artifact_gate else 'manifest declaration' if candidate_gate else 'not applicable',
        note='Exploratory results are not a frozen holdout confirmation.' if not confirmatory else 'Separate scene identities verified.')


def read_study(out):
    out = Path(out)
    config = yaml.safe_load((out / 'config.yaml').read_text())
    manifest = json.loads((out / 'study_manifest.json').read_text())
    methods = _unique([item['name'] for item in config['methods']], 'methods')
    priors = _unique([item['name'] for item in config['priors']], 'priors')
    seeds = _unique([_integer(value, 'seed') for value in config['seeds']], 'seeds')
    scene_ids = _unique([_integer(value, 'scene_id') for value in manifest['scene_ids']], 'scene IDs')
    if any(sid < 0 for sid in scene_ids):
        raise ValueError('Scene IDs cannot be negative')
    horizon = _integer(max(config['budgets']), 'horizon')
    if horizon < 1:
        raise ValueError('Study horizon must be positive')
    report_contacts = list(config.get('report_contacts', [step for step in REPORT if step <= horizon]))
    if not report_contacts:
        report_contacts = [horizon]
    report_contacts = _unique([_integer(step, 'report contact') for step in report_contacts], 'report contacts')
    if any(step < 0 or step > horizon for step in report_contacts):
        raise ValueError('Report contact outside offered-budget horizon')
    expected_n = config.get('base', {}).get('n_scenes', config.get('n_scenes'))
    if expected_n is not None and _integer(expected_n, 'n_scenes') != len(scene_ids):
        raise ValueError('Configured and manifest scene counts differ')
    backend = manifest.get('backend')
    backend_names = set(re.findall(r'\b(?:surrogate|fem|mock|isaac)\b', backend.lower())) if isinstance(backend, str) else set()
    if not isinstance(backend, str) or not backend.strip() or len(backend_names) > 1 or 'mixed' in backend.lower():
        raise ValueError('Each study must declare one unmixed backend/cohort')
    tissue = config.get('base', {}).get('tissue')
    tissue_name = tissue.get('name') if isinstance(tissue, dict) else tissue
    if tissue_name in ('surrogate', 'fem', 'mock') and tissue_name.lower() not in backend.lower():
        raise ValueError('Configured tissue backend differs from study manifest')
    allowed = [_integer(vertex, 'allowed vertex') for vertex in manifest['allowed_vertex_ids']]
    if len(set(allowed)) != len(allowed) or any(vertex < 0 for vertex in allowed):
        raise ValueError('Allowed vertex IDs must be unique and nonnegative')
    n_vertices = manifest.get('n_vertices')
    if n_vertices is not None:
        n_vertices = _integer(n_vertices, 'n_vertices')
        if n_vertices < 1 or any(vertex >= n_vertices for vertex in allowed):
            raise ValueError('Allowed vertex outside full mesh')
    bindings = {name: _sha_binding(out, manifest, name) for name in ('mesh', 'region')}
    if _integer(manifest.get('protected_contacts', 10), 'protected_contacts') != 10:
        raise ValueError('The learned head must preserve the first 10 actual contacts')
    provenance = audit_provenance(out, config, manifest, methods)
    shape = (len(seeds), len(scene_ids), horizon + 1)
    arrays = {(method, prior): np.full((*shape, len(CORE)), np.nan)
              for method, prior in product(methods, priors)}
    actual = {key: np.full(shape, -1, dtype=int) for key in arrays}
    exhausted = {key: np.zeros(shape, dtype=bool) for key in arrays}
    si, di = ({value: i for i, value in enumerate(values)} for values in (seeds, scene_ids))
    raw, fields = _read_csv(out / 'metrics.csv', REQUIRED)
    rows, truths, organs = {}, {}, {}
    for row in raw:
        key = _row_key(row)
        method, prior, seed, sid, step = key
        if (method, prior) not in arrays or seed not in si or sid not in di or not 0 <= step <= horizon or key in rows:
            raise ValueError(f'Unexpected or duplicate raw metric row: {key}')
        count = _integer(row['n_gt_abnormal'], 'n_gt_abnormal')
        n_pred = _integer(row['n_pred_abnormal'], 'n_pred_abnormal')
        if min(count, n_pred) < 0 or (n_vertices is not None and max(count, n_pred) > n_vertices):
            raise ValueError('Abnormal vertex count outside full mesh')
        if sid in truths and (truths[sid] != count or organs[sid] != row['organ']):
            raise ValueError('Ground-truth scene identity differs between paired jobs')
        truths[sid], organs[sid] = count, row['organ']
        for metric in CORE:
            try:
                value = float(row[metric])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Invalid raw metric: {metric}') from exc
            if metric == 'clean_scene_false_positive' and count:
                if not np.isnan(value):
                    raise ValueError('Abnormal scenes must have undefined clean-scene FP')
            elif not np.isfinite(value) or value < 0 or (metric != 'logE_rmse' and value > 1):
                raise ValueError(f'Nonfinite or invalid evaluated {metric}')
            if metric == 'clean_scene_false_positive' and not count and value != float(n_pred > 0):
                raise ValueError('Clean-scene FP disagrees with predicted-positive count')
            arrays[method, prior][si[seed], di[sid], step, CORE.index(metric)] = value
        current = _integer(row['actual_contacts'], 'actual_contacts')
        if current != min(step, len(allowed)):
            raise ValueError('Actual contacts do not match offered budget/candidate exhaustion')
        flag = _flag(row['exhausted'])
        if (step > len(allowed) and not flag) or (step < len(allowed) and flag):
            raise ValueError('Exhausted flag disagrees with candidate capacity')
        if flag and not row['termination_reason'].strip():
            raise ValueError('Exhausted rows require an explicit termination reason')
        active_reasons = {'', 'running'} | ({'budget_complete'} if step == horizon else set())
        if not flag and row['termination_reason'].strip() not in active_reasons:
            raise ValueError('Active termination reason is invalid; budget_complete is only valid at the horizon')
        for name in ('mesh', 'region'):
            if f'{name}_sha256' in row and row[f'{name}_sha256'].lower() != manifest[f'{name}_sha256'].lower():
                raise ValueError(f'Raw row {name} identity differs from manifest')
        actual[method, prior][si[seed], di[sid], step] = current
        exhausted[method, prior][si[seed], di[sid], step] = flag
        rows[key] = row
    expected_count = len(methods) * len(priors) * len(seeds) * len(scene_ids) * (horizon + 1)
    if len(rows) != expected_count:
        raise ValueError('Incomplete offered-budget raw trajectories')
    carried = 0
    for method, prior, seed, sid in product(methods, priors, seeds, scene_ids):
        for step in range(horizon + 1):
            row = rows[method, prior, seed, sid, step]
            padding = step == 0 or step > len(allowed)
            for field in OBSERVATIONS:
                if field not in fields:
                    continue
                if padding and row[field] != '':
                    raise ValueError('Prior-only/carry-forward row contains a fake observation')
                if not padding and row[field] == '':
                    raise ValueError('Actual contact is missing its observation field')
                if not padding and field != 'vertex_id':
                    try:
                        value = float(row[field])
                    except ValueError as exc:
                        raise ValueError('Actual contact contains an invalid observation') from exc
                    if not np.isfinite(value) or (field == 'obs_sd_logE' and value <= 0):
                        raise ValueError('Actual contact contains an invalid observation')
            if step > len(allowed):
                previous = rows[method, prior, seed, sid, step - 1]
                ignored = {'step', 'actual_contacts', 'exhausted', 'termination_reason', *OBSERVATIONS}
                for field in fields:
                    if field not in ignored and not _equal(row[field], previous[field]):
                        raise ValueError(f'Carry-forward metric changed without contact: {field}')
                carried += 1
    dataset_path = out / 'dataset.npz'
    dataset_checked = False
    if dataset_path.exists():
        with np.load(dataset_path, allow_pickle=False) as ds:
            ids = list(map(int, ds['scene_id']))
            if len(set(ids)) != len(ids) or set(ids) != set(scene_ids):
                raise ValueError('Dataset and manifest scene identities differ')
            truth_counts = dict(zip(ids, np.asarray(ds['gt_abnormal'], dtype=bool).sum(axis=1)))
            if any(int(truth_counts[sid]) != truths[sid] for sid in scene_ids):
                raise ValueError('Raw abnormal count differs from full-mesh dataset truth')
            if n_vertices is not None and ds['gt_abnormal'].shape[1] != n_vertices:
                raise ValueError('Dataset and manifest full-mesh vertex counts differ')
        dataset_checked = True
    traces, trace_audit = _audit_trace(out, rows, fields, methods, priors, seeds, scene_ids, horizon, allowed)
    abnormal = np.array([truths[sid] > 0 for sid in scene_ids])
    if provenance['confirmatory'] and (not abnormal.any() or abnormal.all()):
        raise ValueError('Four-metric confirmation requires both abnormal and clean scenes')
    prediction = _audit_prediction(manifest, methods, rows, traces, horizon, fields,
                                   provenance['candidate_gate'])
    audit = dict(raw_metric_rows=len(rows), carried_scene_steps=carried,
        offered_horizon=horizon, allowed_candidate_count=len(allowed),
        full_mesh_evaluation=True, n_abnormal_scenes=int(abnormal.sum()),
        n_clean_scenes=int((~abnormal).sum()), four_populations_available=bool(abnormal.any() and not abnormal.all()),
        artifact_bindings=bindings, dataset_truth_checked=dataset_checked,
        provenance=provenance, trace=trace_audit, prediction=prediction)
    return Study(out, config, manifest, methods, priors, seeds, scene_ids, horizon,
                 report_contacts, abnormal, arrays, actual, exhausted, rows, traces, audit)


def _audit_trace(out, rows, fields, methods, priors, seeds, scene_ids, horizon, allowed):
    raw, trace_fields = _read_csv(out / 'decisions.csv', set(TAGS) | {'selected_vertex'})
    allowed = set(allowed)
    expected = {key for key in rows if 1 <= key[-1] <= len(allowed)}
    traces, chosen, modes = {}, {}, Counter()
    for row in raw:
        key = _row_key(row)
        if key not in expected or key in traces:
            raise ValueError('Unexpected, padded, or duplicate actual-contact trace row')
        vertex = _integer(row['selected_vertex'], 'selected_vertex')
        if vertex not in allowed:
            raise ValueError('Selected vertex is outside the allowed contact region')
        episode = key[:-1]
        if vertex in chosen.setdefault(episode, set()):
            raise ValueError('Actual contact repeats a previously observed vertex')
        chosen[episode].add(vertex)
        if 'vertex_id' in fields and _integer(rows[key]['vertex_id'], 'vertex_id') != vertex:
            raise ValueError('Raw observation vertex disagrees with actual-contact trace')
        for selector in ('mode', 'expert'):
            name = row.get(selector, '')
            proposal = row.get(f'{name}_vertex', '') if name else ''
            if proposal != '' and _integer(proposal, 'expert proposal') != vertex:
                raise ValueError('Selected expert proposal differs from actual contact')
        modes[row.get('mode') or row.get('expert') or 'unspecified'] += 1
        traces[key] = row
    if set(traces) != expected:
        raise ValueError('Incomplete actual-contact trace')
    return traces, dict(actual_contacts=len(traces),
        episode_count=len(methods) * len(priors) * len(seeds) * len(scene_ids),
        no_repeats=True, all_contacts_in_region=True, no_padded_actions=True,
        mode_usage=dict(sorted(modes.items())), fields=trace_fields)


def _audit_prediction(manifest, methods, rows, traces, horizon, fields, candidate_gate):
    pair = manifest.get('reference_pair', ['early_router', 'head_model'])
    if not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError('reference_pair must identify distinct raw/head methods')
    if not set(pair) <= set(methods):
        return dict(applicable=False, reference_pair=pair)
    reference, head = pair
    protected = int(manifest.get('protected_contacts', 10))
    prefix_checks = invariant_checks = gate_checks = clean_checks = trajectory_checks = 0
    opened_zero_frames = increased_clean_frames = 0
    physical = ['organ', 'n_gt_abnormal', 'actual_contacts', 'exhausted', 'termination_reason',
                'logE_rmse', 'n_inclusions', *OBSERVATIONS, 'felt_rmse', 'sd_coverage', 'n_felt_abnormal']
    for key, a in rows.items():
        if key[0] != reference:
            continue
        other = (head, *key[1:])
        b = rows[other]
        for field in physical:
            if field in fields and not _equal(a[field], b[field]):
                raise ValueError(f'Prediction-only physical invariant differs: {field}')
        invariant_checks += 1
        if int(a['actual_contacts']) <= protected:
            for field in fields:
                if field != 'method' and not _equal(a[field], b[field]):
                    raise ValueError(f'Protected first-10-contact output differs: {field}')
            prefix_checks += 1
        if int(a['n_pred_abnormal']) == 0:
            if int(b['n_pred_abnormal']) != 0:
                opened_zero_frames += 1
                if candidate_gate == 'raw_any_p_gt_0.5':
                    raise ValueError('Learned head opened a raw-zero-positive gate')
            gate_checks += 1
        if int(a['n_gt_abnormal']) == 0:
            if float(b['clean_scene_false_positive']) > float(a['clean_scene_false_positive']):
                increased_clean_frames += 1
                if candidate_gate == 'raw_any_p_gt_0.5':
                    raise ValueError('Raw-gated head increased clean-scene FP')
            clean_checks += 1
        if key in traces:
            ta, tb = traces[key], traces[other]
            if ta.keys() != tb.keys() or any(not _equal(ta[field], tb[field]) for field in ta if field != 'method'):
                raise ValueError('Prediction-only head changed an actual contact or policy decision')
            trajectory_checks += 1
    return dict(applicable=True, reference_pair=pair, protected_actual_contacts=protected,
        candidate_gate=candidate_gate, raw_zero_preservation_required=candidate_gate == 'raw_any_p_gt_0.5',
        paired_scene_steps=invariant_checks, protected_scene_steps=prefix_checks,
        paired_actual_contacts=trajectory_checks, raw_zero_positive_frames=gate_checks,
        raw_zero_frames_newly_positive=opened_zero_frames,
        clean_scene_fp_increased_frames=increased_clean_frames,
        clean_scene_steps=clean_checks, all_paths_and_observations_identical=True,
        true_and_optional_felt_rmse_unchanged=True, head_does_not_feed_back=True)


def population(metric, abnormal):
    if metric == 'dice':
        return np.flatnonzero(abnormal)
    if metric == 'clean_scene_false_positive':
        return np.flatnonzero(~abnormal)
    return np.arange(len(abnormal))


def seed_curves(values, metric, abnormal):
    """Keep seed, scene, and time axes explicit through population selection."""
    idx = population(metric, abnormal)
    if not len(idx):
        return np.full((values.shape[0], values.shape[2]), np.nan)
    selected = np.take(values, idx, axis=1)[..., CORE.index(metric)]
    return selected.mean(axis=1)


def metric_records(study):
    records = []
    for method, prior, step, metric in product(study.methods, study.priors, study.report_contacts, CORE):
        idx = population(metric, study.abnormal)
        if len(idx):
            seed_means = seed_curves(study.arrays[method, prior], metric, study.abnormal)[:, step]
            mean, sd = float(seed_means.mean()), float(seed_means.std(ddof=0))
        else:
            mean = sd = None
        records.append(dict(method=method, prior=prior, offered_budget=step, metric=metric,
            mean=mean, seed_sd=sd, n_scenes=len(idx), n_seeds=len(study.seeds), seed_sd_ddof=0))
    return records


def paired_scene_interval(a, b, metric, abnormal, step, rng, draws=5000):
    idx = population(metric, abnormal)
    if not len(idx):
        return dict(delta=None, ci_low=None, ci_high=None, n_scenes=0, bootstrap_draws=draws)
    # Seed repetitions are not independent experimental units.
    delta = (np.take(a, idx, axis=1)[:, :, step, CORE.index(metric)]
             - np.take(b, idx, axis=1)[:, :, step, CORE.index(metric)]).mean(axis=0)
    estimates = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(axis=1)
    low, high = np.quantile(estimates, [.025, .975])
    return dict(delta=float(delta.mean()), ci_low=float(low), ci_high=float(high),
                n_scenes=len(delta), bootstrap_draws=draws)


def paired_comparisons(study, draws=5000):
    if draws < 1:
        raise ValueError('Bootstrap draws must be positive')
    pairs = study.manifest.get('comparisons')
    if pairs is None:
        focus = 'head_model' if 'head_model' in study.methods else study.methods[-1]
        pairs = [[focus, reference] for reference in study.methods if reference != focus]
        if {'early_router', 'scheduled_latest'} <= set(study.methods) and focus != 'early_router':
            pairs.append(['early_router', 'scheduled_latest'])
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1]
           or not set(pair) <= set(study.methods) for pair in pairs):
        raise ValueError('Invalid pairwise comparison methods')
    if len({tuple(pair) for pair in pairs}) != len(pairs):
        raise ValueError('Duplicate pairwise comparison')
    rng = np.random.default_rng(2026112831)
    records = []
    for (method, reference), prior, step, metric in product(pairs, study.priors, study.report_contacts, CORE):
        interval = paired_scene_interval(study.arrays[method, prior], study.arrays[reference, prior],
                                        metric, study.abnormal, step, rng, draws)
        delta = interval['delta']
        signed = None if delta is None else delta * DIRECTIONS[metric]
        direction = 'unavailable' if signed is None else ('better' if signed > 1e-12 else 'worse' if signed < -1e-12 else 'tie')
        records.append(dict(method=method, reference=reference, prior=prior,
            offered_budget=step, metric=metric, **interval, observed_direction=direction,
            interval_contains_zero=None if delta is None else interval['ci_low'] <= 0 <= interval['ci_high']))
    return records


def contact_records(study):
    result = []
    for method, prior, step in product(study.methods, study.priors, study.report_contacts):
        actual = study.actual[method, prior][:, :, step]
        flags = study.exhausted[method, prior][:, :, step]
        result.append(dict(method=method, prior=prior, offered_budget=step,
            actual_contacts_mean=float(actual.mean()), actual_contacts_min=int(actual.min()),
            actual_contacts_max=int(actual.max()), exhausted_episodes=int(flags.sum()),
            n_episodes=int(flags.size), exhausted_fraction=float(flags.mean())))
    return result


def _write_csv(path, rows):
    with path.open('w', newline='') as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(study):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, len(study.priors), figsize=(6 * len(study.priors), 14), squeeze=False)
    colors = plt.get_cmap('tab10')
    plot_labels = {
        'dice': 'Dice on abnormal scenes\n(higher is better)',
        'false_alarm_rate': 'Normal-vertex false alarm fraction\n(lower is better)',
        'logE_rmse': 'True stiffness RMSE [log10(E/Pa)]\n(lower is better)',
        'clean_scene_false_positive': 'Clean-scene false positive fraction\n(lower is better)',
    }
    x = np.arange(study.horizon + 1)
    for col, prior in enumerate(study.priors):
        for row, metric in enumerate(CORE):
            axis = axes[row, col]
            idx = population(metric, study.abnormal)
            if len(idx):
                for i, method in enumerate(study.methods):
                    seed_means = seed_curves(study.arrays[method, prior], metric, study.abnormal)
                    mean, sd = seed_means.mean(axis=0), seed_means.std(axis=0, ddof=0)
                    axis.plot(x, mean, label=method, color=colors(i % 10))
                    axis.fill_between(x, mean - sd, mean + sd, color=colors(i % 10), alpha=.12)
            else:
                axis.text(.5, .5, 'No scenes in this population', transform=axis.transAxes, ha='center')
            axis.set_title(f'{prior}; {len(idx)} scenes')
            axis.set_xlabel('Offered contact budget (carry-forward after exhaustion)')
            axis.set_ylabel(plot_labels[metric], fontsize=10)
            axis.grid(alpha=.25)
            capacity = len(study.manifest['allowed_vertex_ids'])
            if capacity < study.horizon:
                axis.axvline(capacity, color='.4', linestyle=':', linewidth=1)
            if row == 0 and len(idx):
                axis.legend(fontsize=8)
    fig.suptitle(f"{study.manifest['backend']} | {len(study.scene_ids)} scenes x {len(study.seeds)} seeds\n"
                 f"full-mesh metrics; {len(study.manifest['allowed_vertex_ids'])} allowed contacts; band = SD of seed means")
    fig.tight_layout(rect=(0, 0, 1, .955))
    fig.savefig(study.out / 'fig_four_metrics.png', dpi=160)
    plt.close(fig)


def _number(value):
    return '자료 없음' if value is None else f'{value:.5f}'


def write_report(study, summary):
    audit = summary['guardrails']
    phase = audit['provenance']['phase']
    lines = ['# A/B 통합: 네 가지 지표 비교', '',
        f"백엔드: {study.manifest['backend']}. 단계: {phase}. 서로게이트와 FEM 결과는 별도 폴더에서 해석한다.", '',
        f"장면 {len(study.scene_ids)}개(이상 {int(study.abnormal.sum())}, 정상 {int((~study.abnormal).sum())}), "
        f"반복 시드 {len(study.seeds)}개, 제공 예산 {study.horizon}회, 허용 접촉 꼭짓점 {len(study.manifest['allowed_vertex_ids'])}개.", '',
        '접촉 허용 영역은 행동만 제한한다. 네 지표의 평가 대상은 원래 전체 표면이다. '
        'Dice는 이상 장면만, 오경보율은 각 장면의 정상 꼭짓점 비율을 모든 장면에서 평균, '
        '강성 RMSE는 실제 gt_logE와 비교해 모든 장면에서 평균, 정상 장면 오탐률은 정상 장면만 사용한다.', '',
        '예산이 허용 후보 수를 넘으면 추가 접촉 없이 마지막 결과를 유지한다. 아래 예산은 제공 횟수이며 실제 접촉 수를 별도로 표시한다. '
        '후보가 소진된 뒤의 수평선은 새 측정으로 얻은 개선을 뜻하지 않는다.', '',
        '표의 변동은 시드별 장면 평균의 표준편차(ddof=0)다. 비교 구간은 같은 장면의 시드 평균을 먼저 만든 뒤 '
        f"장면을 짝지어 {summary['bootstrap_draws']}회 재표집한 95% 구간이다. 시드를 독립 장면으로 세지 않는다. "
        '차이는 후보−기준이며 Dice는 양수, 나머지 지표는 음수가 개선 방향이다. 네 지표를 합친 점수나 단일 승자는 정하지 않는다.', '',
        '## 실행 및 자료 검사', '',
        f"실제 접촉 {audit['trace']['actual_contacts']}건: 허용 영역, 중복 없음, 기록 일치 확인. "
        f"추가 관측 없이 유지한 장면·단계 {audit['carried_scene_steps']}건.", '',
        f"메시 식별자: `{study.manifest['mesh_sha256']}` ({audit['artifact_bindings']['mesh']}).  "
        f"영역 식별자: `{study.manifest['region_sha256']}` ({audit['artifact_bindings']['region']}).", '',
        f"학습 자료 출처: {audit['provenance']['note']} 분할별 장면 수: {audit['provenance']['split_sizes']}. "
        f"모델 식별 검사: {audit['provenance']['model_binding']}.", '']
    if audit['prediction']['applicable']:
        prediction = audit['prediction']
        lines += [f"출력 판별기와 원본 정책의 실제 경로·관측 {prediction['paired_actual_contacts']}쌍 및 "
            f"물리 지표 {prediction['paired_scene_steps']}쌍이 같다. 실제 접촉 10회까지의 출력 "
            f"{prediction['protected_scene_steps']}쌍도 보존했다. "
            '후반 분류 지표의 차이는 같은 관측의 출력 판별 차이이며, 새로운 접촉 경로나 강성 지도 개선으로 해석하지 않는다.', '']
        lines += [f"출력 게이트: `{prediction['candidate_gate']}` "
            f"({audit['provenance']['candidate_gate_source']}). raw 이상 예측이 없는 프레임 "
            f"{prediction['raw_zero_positive_frames']}개 중 새 양성 출력 {prediction['raw_zero_frames_newly_positive']}개, "
            f"정상 장면의 단계별 오탐 증가 {prediction['clean_scene_fp_increased_frames']}개. "
            + ('raw 게이트에서는 두 증가가 허용되지 않는다.' if prediction['raw_zero_preservation_required'] else
               '접촉 10회 이후 항상 적용하는 판별기는 이 증가를 구조적으로 막지 않는다. 검증 집합의 평균 조건 통과가 새 평가 집합의 오탐 비증가를 보장하지 않는다.'), '']
    if not audit['four_populations_available']:
        lines += ['이 코호트에는 이상 또는 정상 장면이 없다. 해당 지표는 자료 없음으로 표시하며 네 지표 전체를 확인했다고 해석하지 않는다.', '']
    lines += ['## 제공 예산과 실제 접촉', '',
        '| 방법 | 사전 | 제공 예산 | 실제 접촉 평균 (최소–최대) | 소진 에피소드 / 전체 |',
        '|---|---|---:|---:|---:|']
    for row in summary['contact_counts']:
        lines.append(f"| {row['method']} | {row['prior']} | {row['offered_budget']} | "
            f"{row['actual_contacts_mean']:.1f} ({row['actual_contacts_min']}–{row['actual_contacts_max']}) | "
            f"{row['exhausted_episodes']} / {row['n_episodes']} |")
    for metric in CORE:
        lines += ['', f'## {KOREAN[metric]}', '',
            '| 방법 | 사전 | 제공 예산 | 평균 ± 시드 SD | 장면 수 |', '|---|---|---:|---:|---:|']
        for row in summary['records']:
            if row['metric'] == metric:
                lines.append(f"| {row['method']} | {row['prior']} | {row['offered_budget']} | "
                    f"{_number(row['mean'])} ± {_number(row['seed_sd'])} | {row['n_scenes']} |")
        lines += ['', '| 후보 | 기준 | 사전 | 제공 예산 | 차이 (짝지은 95% 구간) |', '|---|---|---|---:|---:|']
        for row in summary['paired_comparisons']:
            if row['metric'] == metric:
                lines.append(f"| {row['method']} | {row['reference']} | {row['prior']} | {row['offered_budget']} | "
                    f"{_number(row['delta'])} ({_number(row['ci_low'])}, {_number(row['ci_high'])}) |")
    lines += ['', '![네 가지 지표](fig_four_metrics.png)', '']
    (study.out / 'REPORT.md').write_text('\n'.join(lines))


def analyze(out, bootstrap_draws=5000):
    study = read_study(out)
    records = metric_records(study)
    comparisons = paired_comparisons(study, bootstrap_draws)
    contacts = contact_records(study)
    summary = dict(backend=study.manifest['backend'], scene_seed=study.audit['provenance']['scene_seed'],
        n_scenes=len(study.scene_ids), n_seeds=len(study.seeds), horizon=study.horizon,
        report_contacts=study.report_contacts, metrics=list(CORE),
        analysis='Four separate full-surface outcomes; no composite score or winner.',
        bootstrap_unit='paired scene after averaging seeds', bootstrap_draws=bootstrap_draws,
        guardrails=study.audit, records=records, paired_comparisons=comparisons,
        contact_counts=contacts)
    make_plots(study)
    _write_csv(study.out / 'all_metrics.csv', records)
    _write_csv(study.out / 'paired_comparison.csv', comparisons)
    _write_csv(study.out / 'contact_counts.csv', contacts)
    (study.out / 'guardrails.json').write_text(json.dumps(study.audit, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (study.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    write_report(study, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    summary = analyze(args.out)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ('records', 'paired_comparisons', 'contact_counts')},
                     indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
