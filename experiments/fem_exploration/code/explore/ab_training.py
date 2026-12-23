"""Train scene-disjoint A/B classifiers and select with separate metric guards.

Only the explicitly supplied training and validation feature archives are read.
Validation never updates normalization or coefficients. No test/confirmation
archive is accepted, and historical experiment configs are never rewritten.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from explore.anomaly_head import FEATURE_NAMES
from explore.train_anomaly_head import fit_head, frame_metrics, aggregate, write_csv


GATES = ('raw_any_p_gt_0.5', 'always_after_10')
L2_VALUES = (.01, .001)
POSITIVE_WEIGHTS = (.125, .25, .5, 1.)
SAMPLING_SEED = 2026112821
CORE = ('dice', 'false_alarm_rate', 'logE_rmse', 'clean_scene_false_positive')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_frames(directory, phase):
    directory = Path(directory)
    manifest_path, archive_path = directory / 'manifest.json', directory / 'features.npz'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('phase') != phase:
        raise ValueError(f'Expected {phase} phase manifest; refusing other phases')
    required = ('scene_seed', 'scene_ids', 'prior_names', 'seeds', 'steps', 'feature_names', 'features_sha256')
    if any(key not in manifest for key in required):
        raise ValueError('Incomplete feature manifest identities')
    if manifest['feature_names'] != list(FEATURE_NAMES):
        raise ValueError('Feature names differ from the public 17-feature schema')
    if sha256(archive_path) != manifest['features_sha256']:
        raise ValueError('Feature archive SHA-256 mismatch')
    if len(manifest['prior_names']) != 2 or len(set(manifest['prior_names'])) != 2:
        raise ValueError('Need exactly two named prior conditions')
    for key in ('scene_ids', 'seeds', 'steps'):
        values = manifest[key]
        if not values or len(set(values)) != len(values) or any(isinstance(v, bool) or not isinstance(v, int) for v in values):
            raise ValueError(f'Manifest {key} must be unique nonempty integer identities')
    if not {20, 40} <= set(manifest['steps']):
        raise ValueError('Validation and training cohorts must include contacts 20 and 40')
    with np.load(archive_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('X', 'y', 'raw_p', 'tags', 'logE_rmse')}
        data['actual_contacts'] = archive['actual_contacts'] if 'actual_contacts' in archive else data['tags'][:, 3].copy()
    x, y, raw, tags, rmse = (data[key] for key in ('X', 'y', 'raw_p', 'tags', 'logE_rmse'))
    if x.dtype != np.float32 or x.ndim != 3 or x.shape[-1] != len(FEATURE_NAMES):
        raise ValueError('X must have float32 frame, vertex, 17-feature axes')
    frames, vertices, _ = x.shape
    if not frames or not vertices or y.shape != (frames, vertices) or y.dtype != np.uint8 or not np.isin(y, (0, 1)).all():
        raise ValueError('Invalid full-node binary label array')
    if raw.shape != y.shape or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError('Invalid raw GP probabilities')
    if not np.isfinite(x).all() or rmse.shape != (frames,) or not np.isfinite(rmse).all() or np.any(rmse < 0):
        raise ValueError('Nonfinite feature or stiffness-error data')
    if tags.shape != (frames, 4) or not np.issubdtype(tags.dtype, np.integer):
        raise ValueError('Tags must be integer scene, prior-index, seed, offered-step rows')
    actual = data['actual_contacts']
    if actual.shape != (frames,) or not np.isfinite(actual).all() or np.any(actual != np.floor(actual)) or np.any(actual < 0) or np.any(actual > tags[:, 3]):
        raise ValueError('Invalid actual contact counts')
    expected = set(product(manifest['scene_ids'], range(2), manifest['seeds'], manifest['steps']))
    actual_tags = [tuple(map(int, row)) for row in tags]
    if len(set(actual_tags)) != len(actual_tags) or set(actual_tags) != expected:
        raise ValueError('Duplicate, missing, or unexpected feature frame identities')
    for sid in manifest['scene_ids']:
        selected = y[tags[:, 0] == sid]
        if not np.all(selected == selected[0]):
            raise ValueError('Scene truth differs across prior, seed, or offered step')
    if not np.any(y.any(axis=1)) or not np.any(~y.any(axis=1)):
        raise ValueError('Need both abnormal and clean scenes in each cohort')
    data.update(manifest=manifest, archive_path=archive_path, manifest_path=manifest_path)
    return data


def validate_split(train, validation):
    a, b = train['manifest'], validation['manifest']
    if train['archive_path'].resolve() == validation['archive_path'].resolve():
        raise ValueError('Training and validation use the same archive')
    if a['features_sha256'] == b['features_sha256']:
        raise ValueError('Training and validation archive content is identical')
    if set(a['scene_ids']) & set(b['scene_ids']):
        raise ValueError('Training and validation numeric scene identities overlap')
    if a['scene_seed'] == b['scene_seed']:
        raise ValueError('Training and validation generation seeds must be disjoint')
    if a['prior_names'] != b['prior_names'] or train['X'].shape[1:] != validation['X'].shape[1:]:
        raise ValueError('Training and validation public schemas differ')
    ah = a.get('cohort_sha256', a.get('cohort_hash'))
    bh = b.get('cohort_sha256', b.get('cohort_hash'))
    if not ah or ah != bh:
        raise ValueError('Training and validation cohort configuration fingerprints differ')


def training_rows(data, max_nodes=192, sampling_seed=SAMPLING_SEED):
    if max_nodes is not None and (isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1):
        raise ValueError('max_nodes must be positive or None for all nodes')
    active = np.flatnonzero(data['actual_contacts'] > 10)
    if not len(active):
        raise ValueError('No training frames after ten actual contacts')
    vertices = data['X'].shape[1]
    count = vertices if max_nodes is None else min(vertices, max_nodes)
    rng = np.random.default_rng(sampling_seed)
    node_ids = np.concatenate([np.arange(vertices) if count == vertices else
        np.sort(rng.choice(vertices, count, replace=False)) for _ in active])
    frame_ids = np.repeat(active, count)
    # No label or raw-positive gate influences frame/node sampling.
    return data['X'][frame_ids, node_ids], data['y'][frame_ids, node_ids], frame_ids, node_ids


def predict_frames(model, x, raw_p, actual_contacts):
    gate = model['candidate_gate']
    if gate not in GATES:
        raise ValueError('Unknown output candidate gate')
    mean, scale, weights = (np.asarray(model[key]) for key in ('feature_mean', 'feature_scale', 'weights'))
    effective = weights / scale
    predicted = expit(np.asarray(x) @ effective + model['bias'] - float(mean @ effective))
    active = np.asarray(actual_contacts) > 10
    if gate == 'raw_any_p_gt_0.5':
        active &= np.any(raw_p > .5, axis=1)
    return np.where(active[:, None], predicted, raw_p)


def guard_checks(rows, name, priors):
    lookup = {(r['model'], r['prior'], r['contact'], r['metric']): r['mean'] for r in rows}
    checks = []
    for prior, step, metric in product(priors, (20, 40), CORE):
        delta = lookup[name, prior, step, metric] - lookup['raw_gp', prior, step, metric]
        relation = '>=' if metric == 'dice' else ('==' if metric == 'logE_rmse' else '<=')
        passes = delta >= -1e-12 if relation == '>=' else (abs(delta) <= 1e-12 if relation == '==' else delta <= 1e-12)
        checks.append(dict(model=name, prior=prior, contact=step, metric=metric,
            criterion='metric_nonworsening', delta=delta, limit=0., relation=relation, passes=bool(passes)))
    for prior in priors:
        delta = lookup[name, prior, 40, 'dice'] - lookup['raw_gp', prior, 40, 'dice']
        checks.append(dict(model=name, prior=prior, contact=40, metric='dice',
            criterion='dice40_minimum_gain', delta=delta, limit=.005, relation='>=', passes=bool(delta >= .005 - 1e-12)))
    return checks


def _number(value):
    return str(value).replace('.', 'p')


def train(train_dir, validation_dir, out_dir, *, max_nodes=192, sampling_seed=SAMPLING_SEED, maxiter=400):
    training, validation = load_frames(train_dir, 'train'), load_frames(validation_dir, 'validation')
    validate_split(training, validation)
    x, y, frame_ids, node_ids = training_rows(training, max_nodes=max_nodes, sampling_seed=sampling_seed)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Sampled training nodes need both binary classes')
    out = Path(out_dir)
    if out.resolve() in (Path(train_dir).resolve(), Path(validation_dir).resolve()):
        raise ValueError('Model output must be separate from input cohorts')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Refusing to overwrite a nonempty model output directory')
    out.mkdir(parents=True, exist_ok=True)
    models_dir = out / 'models'
    models_dir.mkdir()
    priors = validation['manifest']['prior_names']
    vx, vy, vp, vt, vr = (validation[key] for key in ('X', 'y', 'raw_p', 'tags', 'logE_rmse'))
    baseline = frame_metrics(vp, vy, vr)
    rows = aggregate('raw_gp', baseline, vt, priors)
    checks, model_files, model_hashes, eligible, failures = [], {}, {}, [], {}
    np.savez_compressed(out / 'training_selection.npz', frame_index=frame_ids, node_index=node_ids)
    provenance = dict(training=dict(directory=str(Path(train_dir).resolve()),
        archive_sha256=sha256(training['archive_path']), manifest_sha256=sha256(training['manifest_path']),
        scene_seed=training['manifest']['scene_seed'], scene_ids=training['manifest']['scene_ids']),
        validation=dict(directory=str(Path(validation_dir).resolve()),
        archive_sha256=sha256(validation['archive_path']), manifest_sha256=sha256(validation['manifest_path']),
        scene_seed=validation['manifest']['scene_seed'], scene_ids=validation['manifest']['scene_ids']),
        source_sha256={str(Path(__file__).resolve()): sha256(__file__),
                       str(Path(__file__).with_name('train_anomaly_head.py').resolve()): sha256(Path(__file__).with_name('train_anomaly_head.py'))},
        sampling_seed=sampling_seed, max_nodes_per_frame=max_nodes,
        training_selection_sha256=sha256(out / 'training_selection.npz'),
        feature_names=list(FEATURE_NAMES), gates=list(GATES), l2_values=list(L2_VALUES),
        positive_class_weights=list(POSITIVE_WEIGHTS), evaluation_threshold=.5,
        normalization_training_only=True, refit_with_validation=False,
        selection_rule='First passing candidate: gated before ungated, stronger regularization before weaker, conservative positive cost first; no scalar score',
        final_test_read=False)
    (out / 'training_protocol.json').write_text(json.dumps(provenance, indent=2) + '\n')
    fits = {}
    for l2, weight in product(L2_VALUES, POSITIVE_WEIGHTS):
        fits[l2, weight] = fit_head(x, y, l2, weight, list(range(len(FEATURE_NAMES))), maxiter=maxiter)
    for gate, l2, weight in product(GATES, L2_VALUES, POSITIVE_WEIGHTS):
        name = ('gated' if gate == GATES[0] else 'ungated') + f'_l2_{_number(l2)}_w{_number(weight)}'
        model = copy.deepcopy(fits[l2, weight])
        model.update(name=name, candidate_gate=gate,
            training_scene_ids=training['manifest']['scene_ids'],
            training_scene_seed=training['manifest']['scene_seed'],
            training_source_sha256=provenance['training']['archive_sha256'])
        model_path = models_dir / (name + '.json')
        model_path.write_text(json.dumps(model, indent=2) + '\n')
        model_files[name], model_hashes[name] = str(model_path), sha256(model_path)
        predicted = predict_frames(model, vx, vp, validation['actual_contacts'])
        protected = validation['actual_contacts'] <= 10
        if not np.array_equal(predicted[protected], vp[protected]):
            raise ValueError('Protected actual-contact prefix changed')
        metrics = frame_metrics(predicted, vy, vr)
        if not np.array_equal(metrics['logE_rmse'], baseline['logE_rmse']):
            raise ValueError('Probability-only classifier changed stiffness RMSE')
        rows.extend(aggregate(name, metrics, vt, priors))
        candidate_checks = guard_checks(rows, name, priors)
        checks.extend(candidate_checks)
        failed = [row for row in candidate_checks if not row['passes']]
        if not model['optimizer_success']:
            failed.append(dict(criterion='optimizer_convergence', passes=False,
                               message=model['optimizer_message']))
        failures[name] = failed
        if not failed:
            eligible.append(name)
        print(name, 'converged', model['optimizer_success'], 'all_metric_guards', not failed, flush=True)
    selected = eligible[0] if eligible else None
    write_csv(out / 'validation_metrics.csv', rows)
    write_csv(out / 'validation_guardrails.csv', checks)
    result = dict(selected_model=selected, model_path=model_files[selected] if selected else None,
        model_sha256=model_hashes[selected] if selected else None,
        all_guardrails_passed=bool(selected), eligible_models=eligible, model_files=model_files,
        model_sha256_by_name=model_hashes, failed_checks_by_model=failures,
        normalization_training_only=True, refit_with_validation=False, final_test_read=False,
        n_training_rows=len(y), n_training_frames=len(set(map(int, frame_ids))),
        n_validation_frames=len(vt), n_validation_vertices_per_frame=vy.shape[1],
        training_positive_fraction=float(y.mean()), protected_contacts=10,
        training_protocol_sha256=sha256(out / 'training_protocol.json'),
        fallback='raw_gp' if selected is None else None)
    (out / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(selected_model=selected, eligible_models=eligible, n_training_rows=len(y)), indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train', required=True)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-nodes', type=int, default=192, help='Uniform nodes per frame; 0 uses every node')
    parser.add_argument('--sampling-seed', type=int, default=SAMPLING_SEED)
    args = parser.parse_args()
    train(args.train, args.validation, args.out, max_nodes=args.max_nodes or None, sampling_seed=args.sampling_seed)


if __name__ == '__main__':
    main()
