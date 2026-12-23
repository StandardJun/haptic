"""Recompute native whole-surface metrics and verify paired replay fidelity."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(result, previous):
    result, previous = Path(result), Path(previous)
    manifest = json.loads((result / 'manifest.json').read_text())
    config = yaml.safe_load((result / 'config.yaml').read_text())
    previous_manifest = json.loads((previous / 'manifest.json').read_text())
    assert manifest['phase'] == 'previous100_recheck'
    assert manifest['n_vertices'] == 225 and manifest['horizon'] == 40
    assert manifest['scene_ids'] == previous_manifest['scene_ids']
    assert manifest['source_records'] == previous_manifest['source_records']
    assert not set(config['splits']['train']['scene_ids']) & set(manifest['scene_ids'])
    assert sha(config['protocol_path']) == config['protocol_sha256']
    protocol = json.loads(Path(config['protocol_path']).read_text())
    assert sha(protocol['model_path']) == protocol['model_sha256']
    for file, key in [('dataset.npz', 'dataset_sha256'), ('mesh.npz', 'mesh_sha256'),
                      ('predicted_maps.npz', 'predicted_maps_sha256')]:
        assert sha(result / file) == manifest[key]
    for source, digest in manifest['source_sha256'].items():
        assert sha(result / 'source_snapshot' / source) == digest
    with np.load(result / 'dataset.npz') as archive:
        truth = {int(s): y for s, y in zip(archive['scene_id'], archive['gt_abnormal'])}
        stiffness = {int(s): y for s, y in zip(archive['scene_id'], archive['gt_logE'])}
    with np.load(result / 'predicted_maps.npz') as archive:
        tags = archive['tags']
    lookup = {tuple(map(int, t[:5])): i for i, t in enumerate(tags)}
    rows = list(csv.DictReader((result / 'metrics.csv').open()))
    assert len(rows) == len(lookup) == 2 * 2 * 5 * 100 * 41
    priors = manifest['prior_names']
    methods = [m['name'] for m in config['methods']]
    y = np.stack([truth[int(t[0])] for t in tags]).astype(bool)
    with np.load(result / 'predicted_maps.npz') as archive:
        probability = archive['p_abnormal']
    assert np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1))
    prediction = probability > .5
    n_gt, n_pred = y.sum(axis=1), prediction.sum(axis=1)
    tp = (prediction & y).sum(axis=1)
    metrics = dict(
        dice=np.where(n_gt + n_pred > 0, 2 * tp / np.maximum(n_gt + n_pred, 1), 1.),
        false_alarm_rate=(prediction & ~y).sum(axis=1) / np.maximum((~y).sum(axis=1), 1),
        detected=tp > 0,
        clean_scene_false_positive=prediction.any(axis=1))
    del probability, prediction, y
    with np.load(result / 'predicted_maps.npz') as archive:
        mean = archive['mean_logE']
    assert np.isfinite(mean).all()
    metrics['logE_rmse'] = np.array([
        np.sqrt(np.mean((mean[i] - stiffness[int(t[0])])**2)) for i, t in enumerate(tags)])
    del mean
    max_error = {key: 0. for key in metrics}
    for row in rows:
        key = (int(row['scene_id']), priors.index(row['prior']), int(row['seed']),
               int(row['step']), methods.index(row['method']))
        i = lookup[key]
        assert int(row['actual_contacts']) == int(row['step'])
        assert int(row['n_gt_abnormal']) == n_gt[i]
        assert int(row['n_pred_abnormal']) == n_pred[i]
        for name, recomputed in metrics.items():
            ineligible = ((name == 'detected' and n_gt[i] == 0)
                          or (name == 'clean_scene_false_positive' and n_gt[i] > 0))
            if ineligible:
                assert np.isnan(float(row[name]))
                continue
            delta = abs(float(row[name]) - float(recomputed[i]))
            assert delta < 1e-12, (key, name, delta)
            max_error[name] = max(delta, max_error[name])

    with np.load(previous / 'predicted_maps.npz') as archive:
        previous_tags = archive['tags']
    paired = [(lookup[(int(t[0]), int(t[1]), int(t[2]), int(t[3]), 0)], i)
              for i, t in enumerate(previous_tags) if t[4] == 1]
    old_indices = np.array([j for _, j in paired])
    new_indices = np.array([i for i, _ in paired])
    candidate_indices = np.flatnonzero(tags[:, 4] == 1)
    base_indices = np.array([lookup[(*map(int, tags[i, :4]), 0)] for i in candidate_indices])
    final_mask = tags[candidate_indices, 3] == 40
    for field in ['p_abnormal', 'mean_logE', 'sd_logE']:
        with np.load(result / 'predicted_maps.npz') as archive:
            values = archive[field]
        with np.load(previous / 'predicted_maps.npz') as archive:
            old_values = archive[field]
        assert np.array_equal(values[new_indices], old_values[old_indices]), field
        assert np.array_equal(values[candidate_indices[final_mask]],
                              values[base_indices[final_mask]]), field
        if field != 'p_abnormal':
            assert np.array_equal(values[candidate_indices], values[base_indices]), field
        if field == 'sd_logE':
            assert np.isfinite(values).all() and (values > 0).all()
        del values, old_values
    with np.load(result / 'mesh.npz') as archive:
        allowed = archive['allowed_vertices']
    histories = {}
    for row in csv.DictReader((result / 'decisions.csv').open()):
        key = (row['method'], row['prior'], int(row['seed']), int(row['scene_id']))
        vertex = int(row['selected_vertex'])
        sequence = histories.setdefault(key, [])
        assert allowed[vertex] and vertex not in sequence
        sequence.append(vertex)
    assert len(histories) == 2000 and all(len(v) == 40 for v in histories.values())
    for key, sequence in histories.items():
        other = ('current_frozen', *key[1:])
        assert sequence == histories[other]
    old_histories = {}
    for row in csv.DictReader((previous / 'decisions.csv').open()):
        if row['method'] != 'curve_staged154':
            continue
        key = ('current_frozen', row['prior'], int(row['seed']), int(row['scene_id']))
        old_histories.setdefault(key, []).append(int(row['selected_vertex']))
    assert all(histories[k] == v for k, v in old_histories.items())
    output = dict(
        phase=manifest['phase'], newly_independent_validation=False,
        inference_episodes=1000, recorded_paired_method_episodes=2000,
        native_metric_rows=len(rows), whole_surface_vertices=225,
        contacts_per_episode=40, unique_allowed_contacts=True,
        selection_on_previous100=False, frozen_descriptor_verified=True,
        actual_early_start_contacts=5,
        source_snapshots_verified=True, input_data_cache_identities_unchanged=True,
        recomputed_metric_max_error=max_error,
        original_baseline_native_frames_bitwise_equal=len(paired),
        final40_probability_mean_sd_bitwise_equal=True,
        physical_mean_sd_equal_at_all_contacts=True,
        acquisition_paths_equal_between_methods_and_original=True,
        note='Early false-alarm tradeoff must be assessed with the Dice gains; no claim of all-four dominance.')
    (result / 'final_audit.json').write_text(json.dumps(output, indent=2) + '\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--previous', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.results, args.previous), indent=2))
