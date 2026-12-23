"""Train early FEM classifiers without reading the fresh evaluation bank."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit

from explore.train_anomaly_head import fit_head, frame_metrics


CORE = ('dice', 'false_alarm_rate', 'logE_rmse', 'clean_scene_false_positive')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(directory, phase):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['phase'] != phase or sha(directory/'features.npz') != manifest['features_sha256']:
        raise ValueError('Feature phase/content mismatch')
    with np.load(directory/'features.npz', allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    result['manifest'] = manifest
    if result['X'].ndim != 3 or result['y'].shape != result['X'].shape[:2]:
        raise ValueError('Invalid feature/target axes')
    if result['tags'].shape != (len(result['X']), 6):
        raise ValueError('Expected scene,prior,seed,step,policy,fold tags')
    if not np.isfinite(result['X']).all():
        raise ValueError('Nonfinite features')
    for field in ['raw_p', 'reference_p']:
        a = result[field]
        if a.dtype != np.float64 or a.shape != result['y'].shape or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
            raise ValueError('Probabilities must retain exact float64 decision boundaries')
    return result


def validate_development(training, validation, protocol, calibration_path):
    from explore.fem_early_head import feature_names
    if sha(protocol['prior_reference_model']) != protocol['reference_model_sha256']:
        raise ValueError('Previous reference-model bytes changed')
    expected_train = {i for fold in protocol['splits']['train']['folds'] for i in fold['scene_ids']}
    expected_val = set(protocol['splits']['historical_validation']['scene_ids'])
    a, b = (set(map(int, data['tags'][:, 0])) for data in [training, validation])
    if a != expected_train or b != expected_val or a & b:
        raise ValueError('Exact registered training/validation identities differ')
    for data, expected_folds in [(training, protocol['splits']['train']['folds']),
            (validation, [protocol['splits']['historical_validation']])]:
        manifest = data['manifest']
        actual_folds = [(r['scene_seed'], set(r['scene_ids'])) for r in manifest['source_records']]
        expected_folds = [(r['scene_seed'], set(r['scene_ids'])) for r in expected_folds]
        if actual_folds != expected_folds or manifest['splits'] != protocol['splits']:
            raise ValueError('Generation seed/fold provenance differs')
        if manifest['feature_names'] != feature_names('map_contact'):
            raise ValueError('Public feature schema changed')
        for path in ['explore/fem_early_head.py', 'explore/anomaly_head.py', 'mapping/graph_gp.py', 'explore/metrics.py']:
            if manifest['source_sha256'][path] != sha(path):
                raise ValueError('Feature-generation source changed: '+path)
        if manifest['calibration_sha256'] != sha(calibration_path):
            raise ValueError('Feature calibration bytes changed')
    if training['manifest']['mesh_sha256'] != validation['manifest']['mesh_sha256']:
        raise ValueError('Training/validation geometry differs')
    calibration = json.loads(Path(calibration_path).read_text())['training_provenance']
    clean = set(calibration['clean_scene_ids'])
    if set(calibration['training_scene_ids']) != expected_train or not clean or not clean <= expected_train or clean & expected_val:
        raise ValueError('Calibration is not bound exclusively to TRAIN')
    for sid in clean:
        if training['y'][training['tags'][:, 0] == sid].any():
            raise ValueError('Geometry calibration used an abnormal training scene')


def summarize(name, p, data):
    metrics = frame_metrics(p, data['y'], data['logE_rmse'])
    metrics['detected'] = np.where(metrics['n_gt'] > 0,
        ((p > .5) & data['y'].astype(bool)).any(axis=1).astype(float), np.nan)
    rows = []
    tags = data['tags']
    for pi, prior in enumerate(data['manifest']['prior_names']):
        for step in sorted(set(tags[:, 3])):
            selected = (tags[:, 1] == pi) & (tags[:, 3] == step)
            for metric in (*CORE, 'detected'):
                use = selected.copy()
                if metric in ('dice', 'detected'):
                    use &= metrics['n_gt'] > 0
                if metric == 'clean_scene_false_positive':
                    use &= metrics['n_gt'] == 0
                values = [float(metrics[metric][use & (tags[:, 2] == s)].mean())
                          for s in sorted(set(tags[use, 2]))]
                rows.append(dict(model=name, prior=prior, contact=int(step), metric=metric,
                    mean=float(np.mean(values)), seed_sd=float(np.std(values, ddof=0)),
                    n_scenes=len(set(tags[use, 0]))))
    return rows


def checks(rows, name, priors):
    lookup = {(r['model'], r['prior'], r['contact'], r['metric']): r['mean'] for r in rows}
    result = []
    for prior in priors:
        for step, metric, relation, limit, absolute in [
            (5, 'dice', '>=', .02, False), (5, 'detected', '>=', .1, False),
            (5, 'false_alarm_rate', '<=', 0., False),
            (5, 'logE_rmse', '<=', 0., False),
            (5, 'clean_scene_false_positive', '<=', 0., False),
            (40, 'dice', '>=', 0., False),
            (40, 'false_alarm_rate', '<=', 0., False),
            (40, 'logE_rmse', '<=', 0., False),
            (40, 'clean_scene_false_positive', '<=', 0., False)]:
            value = lookup[name, prior, step, metric]
            delta = value - lookup['old_head', prior, step, metric]
            tested = value if absolute else delta
            result.append(dict(model=name, prior=prior, contact=step, metric=metric,
                value=value, delta=delta, tested='value' if absolute else 'delta', limit=limit,
                relation=relation, passes=bool(tested >= limit-1e-12 if relation == '>=' else tested <= limit+1e-12)))
    return result


def probability(model, x, raw_p, steps):
    from explore.fem_early_head import predict_frames
    n = len(model['weights'])
    return predict_frames(model, x[:, :, :n], raw_p, steps)


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(train_path, validation_path, out, protocol_path, calibration_path):
    from explore.fem_early_head import feature_names
    training = load(train_path, 'train')
    validation = load(validation_path, 'historical_validation')
    train_ids, validation_ids = (set(map(int, data['tags'][:, 0])) for data in [training, validation])
    if train_ids & validation_ids:
        raise ValueError('Training/validation scene overlap')
    protocol = json.loads(Path(protocol_path).read_text())
    validate_development(training, validation, protocol, calibration_path)
    if len(train_ids) != 54 or len(validation_ids) != 100:
        raise ValueError('Unexpected registered development cohorts')
    for p, digest in protocol['source_sha256'].items():
        if sha(p) != digest:
            raise ValueError('Source changed: '+p)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new training output')
    (out/'models').mkdir(parents=True)
    active = np.flatnonzero(training['tags'][:, 3] >= protocol['minimum_contacts_new'])
    rng = np.random.default_rng(2026112835)
    node_indices = np.stack([np.sort(rng.choice(training['X'].shape[1], 96, replace=False)) for _ in active])
    x = training['X'][active[:, None], node_indices].reshape(-1, training['X'].shape[-1])
    y = training['y'][active[:, None], node_indices].ravel()
    np.savez_compressed(out/'training_sample.npz', frames=active, nodes=node_indices)
    old = validation['reference_p']
    rows = summarize('old_head', old, validation)
    rows += summarize('raw_gp', validation['raw_p'], validation)
    # Causal control: applying OLD coefficients before11 does not relearn them.
    old_model = json.loads(Path(protocol['prior_reference_model']).read_text())
    ew = np.asarray(old_model['weights'])/np.asarray(old_model['feature_scale'])
    eb = old_model['bias']-float(np.asarray(old_model['feature_mean'])@ew)
    early_old = np.where((validation['tags'][:, 3] >= 3)[:, None],
        expit(validation['X'][:, :, :17]@ew+eb), validation['raw_p'])
    rows += summarize('old_coefficients_early_diagnostic', early_old, validation)
    guard_rows, models, passing = [], {}, []
    provenance = dict(protocol_sha256=sha(protocol_path), calibration_path=str(Path(calibration_path).resolve()),
        calibration_sha256=sha(calibration_path), train_features_sha256=sha(Path(train_path)/'features.npz'),
        historical_validation_features_sha256=sha(Path(validation_path)/'features.npz'),
        training_scene_ids=sorted(train_ids), historical_validation_scene_ids=sorted(validation_ids),
        normalization_training_only=True, refit_with_validation=False, fresh_holdout_read=False,
        source_sha256={p: sha(p) for p in ['explore/fem_early_training.py','explore/fem_early_head.py','explore/fem_early_experiment.py']})
    (out/'training_protocol.json').write_text(json.dumps(provenance, indent=2)+'\n')
    for mode, l2, positive_weight in product(['map17', 'map_contact'], protocol['l2_values'], protocol['positive_weights']):
        size = len(feature_names(mode))
        model = fit_head(x[:, :size], y, l2, positive_weight, list(range(size)))
        name = f'{mode}_l2_{l2}_w_{positive_weight}'.replace('.', 'p')
        model.update(name=name, feature_names=feature_names(mode), feature_mode=mode,
            min_contacts=protocol['minimum_contacts_new'], protected_contacts=protocol['minimum_contacts_new']-1,
            candidate_gate='always', evidence_gate='corrected_range' if mode == 'map_contact' else 'always',
            range_epsilon=1e-5, calibration_path=str(Path(calibration_path).resolve()),
            calibration_sha256=sha(calibration_path), training_scene_ids=sorted(train_ids))
        path = out/'models'/(name+'.json')
        path.write_text(json.dumps(model, indent=2)+'\n')
        models[name] = str(path.resolve())
        p = probability(model, validation['X'], validation['raw_p'], validation['tags'][:, 3])
        rows += summarize(name, p, validation)
        candidate_checks = checks(rows, name, validation['manifest']['prior_names'])
        guard_rows += candidate_checks
        passed = model['optimizer_success'] and all(r['passes'] for r in candidate_checks)
        if passed:
            passing.append(name)
        print(name, 'optimizer', model['optimizer_success'], 'all_guards', passed,
              'failed', sum(not r['passes'] for r in candidate_checks), flush=True)
    lookup = {(r['model'], r['prior'], r['contact'], r['metric']): r['mean'] for r in rows}
    priors = validation['manifest']['prior_names']
    rank = lambda name: (min(lookup[name, p, 5, 'dice'] for p in priors), min(lookup[name, p, 40, 'dice'] for p in priors))
    passing.sort(key=rank, reverse=True)
    selected = passing[0] if passing else None
    result = dict(selected_model=selected, selected_path=models.get(selected),
        selected_sha256=sha(models[selected]) if selected else None,
        passing_models=passing, model_files=models, fresh_holdout_read=False,
        all_guards_passed=bool(selected), n_training_rows=len(y), n_training_scenes=len(train_ids),
        n_validation_scenes=len(validation_ids), validation_is_reused_historical_data=True,
        failed_checks={name: [r for r in guard_rows if r['model']==name and not r['passes']] for name in models})
    write_csv(out/'validation_metrics.csv', rows)
    write_csv(out/'validation_guardrails.csv', guard_rows)
    (out/'selection.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--validation', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--calibration', required=True)
    args = ap.parse_args()
    result = train(args.train, args.validation, args.out, args.protocol, args.calibration)
    print(json.dumps({k: result[k] for k in ['selected_model', 'passing_models', 'n_training_rows']}, indent=2))


if __name__ == '__main__':
    main()
