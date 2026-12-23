"""Pair two heads on genuinely selected cached curves, with40/45 stop points.

Inference reads public features and the original sequential head output only.
Truth is loaded afterward for the unchanged whole225 evaluation. The same
first40 observations serve the standalone40 choice and the45 continuation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from explore.ab_data import load_bundle
from explore.fem_residual_curve_head import FEMResidualCurveHead, blend_scores, residual_predict
from explore.metrics import auroc
from explore.train_anomaly_head import frame_metrics


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(capture, model40, model45, output):
    capture, output = Path(capture), Path(output)
    config = yaml.safe_load((capture / 'config.yaml').read_text())
    manifest = json.loads((capture / 'manifest.json').read_text())
    output.mkdir(exist_ok=False)
    phase = ('previous100_dual_recheck' if manifest['phase'] == 'previous100_dual_capture'
             else 'development_dual_recheck')
    assert manifest['horizon'] == 45 and manifest['n_vertices'] == 225
    for filename, key in [('features.npz', 'features_sha256'),
                          ('predicted_maps.npz', 'predicted_maps_sha256')]:
        assert sha(capture / filename) == manifest[key]
    a, b = json.loads(Path(model40).read_text()), json.loads(Path(model45).read_text())
    assert a['max_contacts'] == 40 and b['max_contacts'] == 45
    assert {k: v for k, v in a.items() if k != 'max_contacts'} == {
        k: v for k, v in b.items() if k != 'max_contacts'}
    mesh, _, _, _ = load_bundle(config['data_sources'][0]['data_path'])
    head = FEMResidualCurveHead(model45, mesh)
    with np.load(capture / 'predicted_maps.npz') as archive:
        maps = {key: archive[key] for key in archive.files}
    tags = maps['tags']
    later = tags[:, 3] > b['ramp_start']
    # Load once, then release the dense early features before prediction.
    with np.load(capture / 'features.npz') as archive:
        assert np.array_equal(tags, archive['tags'])
        x = archive['X'][later]
        raw = archive['raw_p'][later]
    correction = np.empty((len(x), mesh.n_vertices))
    selected_steps = tags[later, 3]
    for start in range(0, len(x), 64):
        end = start + 64
        correction[start:end] = residual_predict(head.residual, x[start:end], raw[start:end],
                                                selected_steps[start:end], head.initial)
    scores = maps['p_abnormal'].copy()
    scores[later] = blend_scores(scores[later], correction, selected_steps, b)
    assert np.array_equal(scores[~later], maps['p_abnormal'][~later])
    del x, raw, correction
    # Evaluation-only truth follows inference; it cannot affect classification.
    with np.load(capture / 'dataset.npz') as archive:
        truth = {int(s): y for s, y in zip(archive['scene_id'], archive['gt_abnormal'])}
        stiffness = {int(s): y for s, y in zip(archive['scene_id'], archive['gt_logE'])}
    y = np.stack([truth[int(t[0])] for t in tags]).astype(bool)
    rmse = np.array([np.sqrt(np.mean((m - stiffness[int(t[0])])**2))
                     for m, t in zip(maps['mean_logE'], tags)])
    values = frame_metrics(scores, y, rmse)
    detected = ((scores > .5) & y).any(axis=1)
    lookup = {tuple(map(int, t[:4])): i for i, t in enumerate(tags)}
    source_rows = list(csv.DictReader((capture / 'metrics.csv').open()))
    assert len(source_rows) == len(tags)
    rows = []
    for row in source_rows:
        i = lookup[(int(row['scene_id']), manifest['prior_names'].index(row['prior']),
                    int(row['seed']), int(row['step']))]
        rows.append(dict(row, method='reference'))
        updated = dict(row, method='residual')
        for key in ['dice', 'false_alarm_rate', 'logE_rmse', 'clean_scene_false_positive']:
            updated[key] = float(values[key][i])
        updated['detected'] = float(detected[i]) if y[i].any() else float('nan')
        updated['n_pred_abnormal'] = int((scores[i] > .5).sum())
        updated['auroc'] = auroc(scores[i], y[i])
        rows.append(updated)
    source_decisions = list(csv.DictReader((capture / 'decisions.csv').open()))
    for budget, descriptor in [(40, model40), (45, model45)]:
        destination = output / f'budget{budget}'
        destination.mkdir()
        included = tags[:, 3] <= budget
        outtags = np.r_[tags[included].copy(), tags[included].copy()]
        outtags[len(outtags) // 2:, 4] = 1
        np.savez_compressed(destination / 'predicted_maps.npz', tags=outtags,
                            p_abnormal=np.r_[maps['p_abnormal'][included], scores[included]],
                            mean_logE=np.tile(maps['mean_logE'][included], (2, 1)),
                            sd_logE=np.tile(maps['sd_logE'][included], (2, 1)))
        filtered = [dict(row, termination_reason='budget_complete' if int(row['step']) == budget
                         else 'running') for row in rows if int(row['step']) <= budget]
        write_csv(destination / 'metrics.csv', filtered)
        decisions = [dict(row, method=method) for row in source_decisions
                     if int(row['step']) <= budget for method in ['reference', 'residual']]
        write_csv(destination / 'decisions.csv', decisions)
        for filename in ['dataset.npz', 'mesh.npz']:
            shutil.copy2(capture / filename, destination / filename)
        shutil.copytree(capture / 'source_snapshot', destination / 'source_snapshot')
        relative_source = Path('explore/fem_residual_curve_head.py')
        (destination / 'source_snapshot' / relative_source).write_bytes(relative_source.read_bytes())
        used = yaml.safe_load(yaml.safe_dump(config))
        used['horizon'] = budget
        used['evaluation_steps'] = [t for t in config['evaluation_steps'] if t <= budget]
        used['methods'][0]['name'] = 'reference'
        candidate = dict(used['methods'][0], name='residual', head_type='residual_curve',
                         prediction_head=str(Path(descriptor).resolve()))
        used['methods'].append(candidate)
        used['phase'] = phase
        (destination / 'config.yaml').write_text(yaml.safe_dump(used, sort_keys=False))
        provenance = dict(manifest, phase=phase, horizon=budget,
                          evaluation_steps=used['evaluation_steps'],
                          source_capture_manifest_sha256=sha(capture / 'manifest.json'),
                          residual_descriptor=str(Path(descriptor).resolve()),
                          residual_descriptor_sha256=sha(descriptor),
                          predicted_maps_sha256=sha(destination / 'predicted_maps.npz'),
                          standalone40_45_prefix_equivalence='Verified in online TRAIN trace test',
                          classification='Batched replay of selected public features, same online formula',
                          newly_independent_validation=False)
        provenance['source_sha256'] = dict(manifest['source_sha256'])
        provenance['source_sha256'][str(relative_source)] = sha(relative_source)
        provenance['source_snapshot_path'] = str((destination / 'source_snapshot').resolve())
        (destination / 'manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', required=True)
    parser.add_argument('--model40', required=True)
    parser.add_argument('--model45', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(compare(args.capture, args.model40, args.model45, args.out))
