"""Independent metric recomputation and40/45 prefix/provenance checks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(results, freeze, previous):
    results, freeze, previous = Path(results), Path(freeze), Path(previous)
    locked = json.loads(freeze.read_text())
    checks, saved = {}, {}
    with np.load(previous / 'predicted_maps.npz') as archive:
        original = {k: archive[k] for k in archive.files}
    original_lookup = {tuple(t[:4]): i for i, t in enumerate(original['tags']) if t[4] == 1}
    for budget in [40, 45]:
        directory = results / f'budget{budget}'
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert sha(manifest['residual_descriptor']) == locked[f'model{budget}_sha256']
        assert sha(directory / 'predicted_maps.npz') == manifest['predicted_maps_sha256']
        for source, digest in manifest['source_sha256'].items():
            assert sha(directory / 'source_snapshot' / source) == digest
        with np.load(directory / 'dataset.npz') as archive:
            truth = {int(s): y for s, y in zip(archive['scene_id'], archive['gt_abnormal'])}
            stiffness = {int(s): y for s, y in zip(archive['scene_id'], archive['gt_logE'])}
        with np.load(directory / 'predicted_maps.npz') as archive:
            data = {k: archive[k] for k in archive.files}
        assert data['p_abnormal'].shape[1] == 225
        assert np.isfinite(data['p_abnormal']).all()
        assert ((data['p_abnormal'] >= 0) & (data['p_abnormal'] <= 1)).all()
        assert (data['sd_logE'] > 0).all()
        tags = data['tags']
        lookup = {tuple(map(int, t[:5])): i for i, t in enumerate(tags)}
        y = np.stack([truth[int(t[0])] for t in tags]).astype(bool)
        p = data['p_abnormal'] > .5
        n_gt, n_pred = y.sum(axis=1), p.sum(axis=1)
        tp = (p & y).sum(axis=1)
        recomputed = dict(dice=np.where(n_gt + n_pred > 0,
                                       2 * tp / np.maximum(n_gt + n_pred, 1), 1.),
                          false_alarm_rate=(p & ~y).sum(axis=1) / np.maximum((~y).sum(axis=1), 1),
                          clean_scene_false_positive=p.any(axis=1), detected=tp > 0,
                          logE_rmse=np.array([np.sqrt(np.mean((m - stiffness[int(t[0])])**2))
                                              for m, t in zip(data['mean_logE'], tags)]))
        errors = {k: 0. for k in recomputed}
        rows = list(csv.DictReader((directory / 'metrics.csv').open()))
        assert len(rows) == len(tags) == 2000 * len(manifest['evaluation_steps'])
        for row in rows:
            i = lookup[(int(row['scene_id']), manifest['prior_names'].index(row['prior']),
                        int(row['seed']), int(row['step']),
                        ['reference', 'residual'].index(row['method']))]
            assert int(row['actual_contacts']) == int(row['step']) <= budget
            for key in errors:
                if ((key == 'detected' and n_gt[i] == 0)
                        or (key == 'clean_scene_false_positive' and n_gt[i] > 0)):
                    assert np.isnan(float(row[key]))
                    continue
                delta = abs(float(row[key]) - float(recomputed[key][i]))
                assert delta < 1e-12, (budget, i, key, delta)
                errors[key] = max(errors[key], delta)
        compared = 0
        for i, t in enumerate(tags):
            if t[4] == 1:
                j = lookup[(*map(int, t[:4]), 0)]
                for field in ['mean_logE', 'sd_logE']:
                    assert np.array_equal(data[field][i], data[field][j])
                if t[3] <= 30:
                    assert np.array_equal(data['p_abnormal'][i], data['p_abnormal'][j])
            elif t[3] <= 40:
                j = original_lookup[tuple(t[:4])]
                for field in ['p_abnormal', 'mean_logE', 'sd_logE']:
                    assert np.array_equal(data[field][i], original[field][j])
                compared += 1
        with np.load(directory / 'mesh.npz') as archive:
            allowed = archive['allowed_vertices']
        histories = {}
        for row in csv.DictReader((directory / 'decisions.csv').open()):
            key = (row['method'], row['prior'], row['seed'], row['scene_id'])
            vertex = int(row['selected_vertex'])
            sequence = histories.setdefault(key, [])
            assert allowed[vertex] and vertex not in sequence
            sequence.append(vertex)
        assert len(histories) == 2000 and all(len(v) == budget for v in histories.values())
        for key, sequence in histories.items():
            assert sequence == histories[('reference', *key[1:])]
        checks[str(budget)] = dict(metric_rows=len(rows), metric_recomputation_max_error=errors,
                                  genuine_unique_allowed_contacts=budget,
                                  original_reference_frames_bitwise_equal=compared,
                                  first30_probability_scores_bitwise_unchanged=True,
                                  physical_mean_sd_bitwise_unchanged=True)
        saved[budget] = (data, lookup)
    data40, _ = saved[40]
    data45, lookup45 = saved[45]
    for i, tag in enumerate(data40['tags']):
        j = lookup45[tuple(map(int, tag[:5]))]
        for field in ['p_abnormal', 'mean_logE', 'sd_logE']:
            assert np.array_equal(data40[field][i], data45[field][j])
    output = dict(budgets=checks, first40_equal_in_both_deployment_choices=True,
                  model_selection_after_previous100_scores=False,
                  new_independent_validation=False,
                  provenance='Same genuinely selected prefix; no future measurements enter40-contact output.')
    (results / 'audit.json').write_text(json.dumps(output, indent=2) + '\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', required=True)
    parser.add_argument('--freeze', required=True)
    parser.add_argument('--previous', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.results, args.freeze, args.previous), indent=2))
