"""Round3: dimensionless contact contrasts, fitted on the fixed TRAIN sample."""
from __future__ import annotations
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from explore.fem_early_training import load, validate_development, summarize, checks, write_csv
from explore.train_anomaly_head import fit_head


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def train(train_path, validation_path, sample_path, protocol_path, plan_path, calibration_path, out):
    from explore.fem_rank_head import augment_features, FEATURE_NAMES, predict_frames
    protocol = json.loads(Path(protocol_path).read_text())
    plan = json.loads(Path(plan_path).read_text())
    training, validation = load(train_path, 'train'), load(validation_path, 'historical_validation')
    validate_development(training, validation, protocol, calibration_path)
    with np.load(sample_path) as a:
        frames, nodes = a['frames'], a['nodes']
    # The same label-independent uniform sample as round1, not a fresh search.
    x36 = training['X'][frames[:, None], nodes].reshape(-1, 36)
    y = training['y'][frames[:, None], nodes].ravel()
    x = augment_features(x36)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Refusing to replace a prior round')
    (out/'models').mkdir(parents=True)
    rows = summarize('old_head', validation['reference_p'], validation)
    guard_rows, models, passing = [], {}, []
    provenance = dict(protocol_sha256=sha(protocol_path), plan_sha256=sha(plan_path),
        train_features_sha256=sha(Path(train_path)/'features.npz'),
        historical_validation_features_sha256=sha(Path(validation_path)/'features.npz'),
        sample_sha256=sha(sample_path), calibration_sha256=sha(calibration_path),
        normalization_training_only=True, refit_with_validation=False, fresh_holdout_read=False,
        source_sha256={p: sha(p) for p in ['explore/fem_rank_training.py','explore/fem_rank_head.py',
            'explore/fem_early_head.py','explore/train_anomaly_head.py']})
    (out/'training_protocol.json').write_text(json.dumps(provenance, indent=2)+'\n')
    for subset, l2, cost in product(plan['subsets'], plan['l2_values'], plan['positive_weights']):
        indices = list(range(len(FEATURE_NAMES))) if subset == 'full' else list(range(17, 33))+list(range(36, len(FEATURE_NAMES)))
        model = fit_head(x, y, l2, cost, indices)
        name = f'rank_{subset}_l2_{l2}_w_{cost}'.replace('.', 'p')
        model.update(name=name, feature_names=list(FEATURE_NAMES), feature_mode='rank_contact',
            min_contacts=3, protected_contacts=2, candidate_gate='always', evidence_gate='corrected_range',
            range_epsilon=1e-5, calibration_path=str(Path(calibration_path).resolve()),
            calibration_sha256=sha(calibration_path), training_scene_ids=sorted(set(map(int, training['tags'][:, 0]))),
            training_folds=protocol['splits']['train']['folds'])
        path = out/'models'/(name+'.json')
        path.write_text(json.dumps(model, indent=2)+'\n')
        models[name] = str(path.resolve())
        predicted = np.empty(validation['raw_p'].shape, dtype=float)
        for begin in range(0, len(predicted), 128):
            end = begin+128
            predicted[begin:end] = predict_frames(model, validation['X'][begin:end],
                validation['raw_p'][begin:end], validation['tags'][begin:end, 3])
        rows += summarize(name, predicted, validation)
        candidate = checks(rows, name, validation['manifest']['prior_names'])
        guard_rows += candidate
        if model['optimizer_success'] and all(r['passes'] for r in candidate):
            passing.append(name)
        # Incremental evidence permits progress inspection without refitting.
        write_csv(out/'validation_metrics.csv', rows)
        write_csv(out/'validation_guardrails.csv', guard_rows)
        print(name, 'optimizer', model['optimizer_success'], 'failed', sum(not r['passes'] for r in candidate), flush=True)
    lookup = {(r['model'],r['prior'],r['contact'],r['metric']):r['mean'] for r in rows}
    priors = validation['manifest']['prior_names']
    passing.sort(key=lambda m:(min(lookup[m,p,5,'dice'] for p in priors),min(lookup[m,p,40,'dice'] for p in priors)),reverse=True)
    selected = passing[0] if passing else None
    result = dict(selected_model=selected, selected_path=models.get(selected),
        selected_sha256=sha(models[selected]) if selected else None, model_files=models,
        passing_models=passing, fresh_holdout_read=False, all_guards_passed=bool(selected),
        failed_checks={m:[r for r in guard_rows if r['model']==m and not r['passes']] for m in models})
    (out/'selection.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser()
    for name in ['train','validation','sample','protocol','plan','calibration','out']:
        ap.add_argument('--'+name,required=True)
    a=ap.parse_args()
    result=train(a.train,a.validation,a.sample,a.protocol,a.plan,a.calibration,a.out)
    print(json.dumps({k:result[k] for k in ['selected_model','passing_models']},indent=2))


if __name__=='__main__':
    main()
