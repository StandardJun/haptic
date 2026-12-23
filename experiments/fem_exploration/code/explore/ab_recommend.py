"""Choose a practical frozen system using validation means and separate guards.

No holdout observations, composite score, or performance-ranked tie-break is
used. A learned comparison is adoptable only if the separate training selector
actually selected that same model artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import yaml

from explore.anomaly_head import FEATURE_NAMES


CORE = ('dice', 'false_alarm_rate', 'logE_rmse', 'clean_scene_false_positive')
LIMIT_KEYS = dict(dice='dice_min_delta', false_alarm_rate='far_max_delta',
                  logE_rmse='true_rmse_max_delta', clean_scene_false_positive='clean_fp_max_delta')
PRIOR_NAMES = ('prior', 'no_prior')
EPS = 1e-12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def _integer(value, name):
    try:
        result = int(value)
        if isinstance(value, bool) or result != float(value):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Invalid integer {name}') from exc
    return result


def _artifact(path_value, directory):
    path = Path(path_value)
    if not path.is_absolute():
        local = directory / path
        path = local if local.exists() else Path(__file__).resolve().parents[1] / path
    return path.resolve()


def _scene_identity(spec):
    seed = _integer(spec.get('scene_seed'), 'scene_seed')
    ids = [_integer(value, 'scene_id') for value in spec.get('scene_ids', [])]
    if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
        raise ValueError('Scene identities must be nonempty, nonnegative, and unique')
    return seed, ids


def _rules(protocol):
    rules = protocol.get('policy_selection_rules_before_validation_metrics')
    if not isinstance(rules, dict):
        raise ValueError('Missing prospective policy-selection rules')
    if rules.get('reference') != 'early_router' or rules.get('fallback') != 'early_router':
        raise ValueError('Reference and fallback must be the frozen early_router')
    if rules.get('prefix_contacts') != [5, 10] or rules.get('final_contact') != 40:
        raise ValueError('Practical selection requires the declared 5/10/40 contact guards')
    preference = rules.get('fixed_preference')
    expected = ['eligible_head_model', 'scheduled_latest', 'budget_straddle',
                'grid', 'uncertainty', 'ucb', 'random']
    if preference != expected:
        raise ValueError('Fixed preference must match the prospective policy order')
    for name in ('prefix_tolerances', 'final_limits'):
        values = rules.get(name, {})
        if set(values) != set(LIMIT_KEYS.values()):
            raise ValueError('Four independent metric limits are required')
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in values.values()):
            raise ValueError('Metric limits must be finite numeric values')
    return rules


def _validation_metadata(directory, protocol):
    config = yaml.safe_load((directory / 'config.yaml').read_text())
    manifest_path = directory / 'study_manifest.json'
    manifest = _json(manifest_path)
    if manifest.get('phase') != 'validation' or config.get('phase') != 'validation':
        raise ValueError('Only explicit validation-phase inputs are accepted; refusing holdout/confirmatory data')
    model_phase = str((manifest.get('model_provenance') or {}).get('phase', '')).lower()
    if any(name in model_phase for name in ('holdout', 'confirm', 'test')):
        raise ValueError('Refusing holdout/confirmatory model-provenance phase for practical selection')
    scene_seed, scene_ids = _scene_identity(manifest)
    expected_seed, expected_ids = _scene_identity(protocol['data']['validation'])
    if scene_seed != expected_seed or scene_ids != expected_ids:
        raise ValueError('Input scenes differ from the frozen validation population')
    if 'scene_seed' in config and _integer(config['scene_seed'], 'config scene_seed') != scene_seed:
        raise ValueError('Configuration and manifest validation generation seeds differ')
    priors = [item['name'] for item in config['priors']]
    if len(priors) != 2 or set(priors) != set(PRIOR_NAMES):
        raise ValueError('Practical selection requires both prior and no_prior conditions')
    seeds = [_integer(value, 'seed') for value in config['seeds']]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Validation seeds must be unique and nonempty')
    if 'seeds' in manifest and list(manifest['seeds']) != seeds:
        raise ValueError('Configuration and manifest validation seeds differ')
    methods = [item['name'] for item in config['methods']]
    if not methods or len(set(methods)) != len(methods):
        raise ValueError('Validation methods must be unique and nonempty')
    baselines = protocol.get('baselines') or ['random', 'grid', 'uncertainty', 'ucb',
                                              'budget_straddle', 'scheduled_latest', 'early_router']
    if not set(baselines) <= set(methods) or set(methods) - set(baselines) - {'head_model'}:
        raise ValueError('Validation must compare the frozen baselines and optional head_model only')
    return config, manifest, methods, priors, seeds, scene_seed, scene_ids


def _metrics(directory, methods, priors, seeds, manifest):
    required = {'method', 'prior', 'offered_budget', 'metric', 'mean', 'n_scenes', 'n_seeds'}
    result, populations = {}, {}
    with (directory / 'all_metrics.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not required <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError('Invalid all_metrics.csv schema; need original four metric names and offered_budget')
        for row in reader:
            method, prior, metric = row['method'], row['prior'], row['metric']
            step = _integer(row['offered_budget'], 'offered_budget')
            key = method, prior, step, metric
            if method not in methods or prior not in priors or metric not in CORE or step not in (5, 10, 20, 40) or key in result:
                raise ValueError('Duplicate or unexpected validation aggregate identity')
            try:
                value = float(row['mean'])
            except (TypeError, ValueError) as exc:
                raise ValueError('Missing evaluated validation metric') from exc
            if not math.isfinite(value) or value < 0 or (metric != 'logE_rmse' and value > 1):
                raise ValueError('Nonfinite or out-of-range validation mean')
            n_scenes = _integer(row['n_scenes'], 'n_scenes')
            n_seeds = _integer(row['n_seeds'], 'n_seeds')
            if n_seeds != len(seeds) or n_scenes < 1:
                raise ValueError('Validation aggregate has invalid scene/seed population')
            expected = (manifest.get('n_abnormal') if metric == 'dice' else
                        manifest.get('n_clean') if metric == 'clean_scene_false_positive' else len(manifest['scene_ids']))
            if expected is not None and n_scenes != expected:
                raise ValueError('Metric population differs from validation scene manifest')
            if metric in populations and populations[metric] != n_scenes:
                raise ValueError('Metric scene population differs across methods/priors/budgets')
            populations[metric] = n_scenes
            result[key] = value
    expected = set(product(methods, priors, (5, 10, 20, 40), CORE))
    if set(result) != expected:
        raise ValueError('Incomplete validation aggregate coverage')
    if populations['dice'] + populations['clean_scene_false_positive'] != len(manifest['scene_ids']):
        raise ValueError('Abnormal and clean populations do not partition validation scenes')
    return result, populations


def _model_details(path):
    model = _json(path)
    if model.get('feature_names') != list(FEATURE_NAMES):
        raise ValueError('Learned model feature origins differ from the public 17-feature schema')
    if model.get('candidate_gate') not in ('raw_any_p_gt_0.5', 'always_after_10') or model.get('protected_contacts') != 10:
        raise ValueError('Learned model has an unsupported gate/protected-contact contract')
    return dict(path=str(path), sha256=sha256(path), name=model.get('name'),
        feature_names=model['feature_names'], candidate_gate=model.get('candidate_gate'),
        protected_contacts=model.get('protected_contacts'),
        training_scene_seed=model.get('training_scene_seed'),
        training_scene_ids=model.get('training_scene_ids'),
        training_source_sha256=model.get('training_source_sha256'),
        classifier_semantics=model.get('classifier_semantics'))


def _head_provenance(selection_path, validation_directory, config, manifest, protocol):
    selection = _json(selection_path)
    if selection.get('final_test_read') is not False:
        raise ValueError('Training selection must explicitly confirm final_test_read=false')
    if selection.get('normalization_training_only') is not True or selection.get('refit_with_validation') is not False:
        raise ValueError('Learned feature normalization/coefficients must use training data only')
    selected = selection.get('selected_model')
    passed = selection.get('all_guardrails_passed')
    if not isinstance(passed, bool) or (selected is not None and (not isinstance(selected, str) or not selected.strip())):
        raise ValueError('Invalid learned selection identity or eligibility flag')
    if bool(selected) != (passed is True):
        raise ValueError('Inconsistent selected learned model and eligibility flag')
    if selected and selected not in selection.get('eligible_models', []):
        raise ValueError('Selected learned model is absent from eligible_models')
    training_protocol_path = selection_path.parent / 'training_protocol.json'
    training_protocol = None
    protocol_sha = selection.get('training_protocol_sha256')
    if protocol_sha:
        if not training_protocol_path.exists() or sha256(training_protocol_path) != protocol_sha:
            raise ValueError('Training protocol SHA mismatch')
        training_protocol = _json(training_protocol_path)
    elif selected:
        raise ValueError('Eligible learned head requires a bound training protocol')
    if training_protocol is not None:
        for name in ('training', 'validation'):
            actual_seed, actual_ids = _scene_identity(training_protocol[name])
            target_seed, target_ids = _scene_identity(protocol['data']['train' if name == 'training' else 'validation'])
            if actual_seed != target_seed or actual_ids != target_ids:
                raise ValueError(f'Learned {name} scene origins differ from the frozen protocol')
        if training_protocol.get('final_test_read') is not False or training_protocol.get('feature_names') != list(FEATURE_NAMES):
            raise ValueError('Training protocol has invalid holdout/feature provenance')
    comparison = None
    method = next((item for item in config['methods'] if item['name'] == 'head_model'), None)
    if method and method.get('prediction_head'):
        model_path = _artifact(method['prediction_head'], validation_directory)
        comparison = _model_details(model_path)
        declared_sha = (manifest.get('model_provenance') or {}).get('model_sha256')
        if declared_sha and declared_sha != comparison['sha256']:
            raise ValueError('Validation comparison model differs from manifest SHA')
    selected_model = None
    if selected:
        if not selection.get('model_path') or not selection.get('model_sha256'):
            raise ValueError('Eligible learned head requires model path and SHA')
        model_path = _artifact(selection['model_path'], selection_path.parent)
        selected_model = _model_details(model_path)
        if selected_model['sha256'] != selection['model_sha256']:
            raise ValueError('Selected model artifact SHA mismatch')
        if comparison is None or comparison['sha256'] != selected_model['sha256']:
            raise ValueError('Validation head_model did not use the training-selected artifact')
        source = training_protocol['training']
        if (selected_model['training_scene_seed'] != source['scene_seed'] or
                selected_model['training_scene_ids'] != source['scene_ids'] or
                selected_model['training_source_sha256'] != source.get('archive_sha256')):
            raise ValueError('Selected model training feature/scene origins disagree')
    return dict(training_selected_model=selected, training_eligible=bool(selected),
        training_all_guardrails_passed=passed is True,
        comparison_model=comparison, adoptable_model=selected_model,
        training_protocol_sha256=protocol_sha,
        training_feature_origin=training_protocol.get('training') if training_protocol else None,
        validation_feature_origin=training_protocol.get('validation') if training_protocol else None,
        feature_names=list(FEATURE_NAMES),
        reason='Training selector adopted this artifact.' if selected else
               'Training selector adopted no model; any exploratory head comparison remains ineligible.')


def recommend(validation, training_selection, protocol, out):
    directory, selection_path, protocol_path = Path(validation), Path(training_selection), Path(protocol)
    protocol_data = _json(protocol_path)
    rules = _rules(protocol_data)
    config, manifest, methods, priors, seeds, scene_seed, scene_ids = _validation_metadata(directory, protocol_data)
    means, populations = _metrics(directory, methods, priors, seeds, manifest)
    head = _head_provenance(selection_path, directory, config, manifest, protocol_data)
    reference = rules['reference']
    checks, eligibility = [], {}
    ordered_methods = ['head_model' if item == 'eligible_head_model' else item for item in rules['fixed_preference']]
    for method in ordered_methods:
        if method not in methods:
            if method == 'head_model' and not head['training_eligible']:
                eligibility[method] = dict(eligible=False, metrics_passed=False,
                    training_adoption_required=True, training_eligible=False, reason='No adopted learned model in comparison.')
                continue
            raise ValueError(f'Missing required frozen comparison method: {method}')
        individual = []
        for prior, step, metric in product(priors, [*rules['prefix_contacts'], rules['final_contact']], CORE):
            limit_group = rules['final_limits'] if step == rules['final_contact'] else rules['prefix_tolerances']
            limit = float(limit_group[LIMIT_KEYS[metric]])
            candidate_mean, reference_mean = means[method, prior, step, metric], means[reference, prior, step, metric]
            delta = candidate_mean - reference_mean
            relation = '>=' if metric == 'dice' else '<='
            passed = delta >= limit - EPS if relation == '>=' else delta <= limit + EPS
            row = dict(method=method, reference=reference, prior=prior, offered_budget=step,
                metric=metric, candidate_mean=candidate_mean, reference_mean=reference_mean,
                delta=delta, limit=limit, relation=relation, passes=passed)
            individual.append(row)
            checks.append(row)
        metrics_passed = all(row['passes'] for row in individual)
        adopted = method != 'head_model' or head['training_eligible']
        eligibility[method] = dict(eligible=metrics_passed and adopted,
            metrics_passed=metrics_passed, training_adoption_required=method == 'head_model',
            training_eligible=head['training_eligible'] if method == 'head_model' else None,
            failed_metric_checks=[row for row in individual if not row['passes']],
            reason='All separate metric guards and required adoption checks passed.' if metrics_passed and adopted else
                   'Learned head was not adopted by the training selector.' if not adopted else 'One or more metric guards failed.')
    eligible = [method for method in ordered_methods if eligibility[method]['eligible']]
    selected = eligible[0] if eligible else rules['fallback']
    result = dict(selected_method=selected,
        reason='first_eligible_in_frozen_preference' if eligible else 'no_candidate_passed_predeclared_fallback',
        fixed_preference=rules['fixed_preference'], eligible_methods=eligible,
        method_eligibility=eligibility, individual_checks=checks,
        rules=rules, interpretation=rules.get('interpretation',
            'Separate observed-mean guards, not a composite score or statistical noninferiority claim.'),
        decision_population='validation only', final_test_read=False,
        validation=dict(scene_seed=scene_seed, scene_ids=scene_ids, seeds=seeds,
            priors=priors, metric_population_sizes=populations),
        learned_head=head,
        deployed_learned_model=head['adoptable_model'] if selected == 'head_model' else None,
        input_sha256=dict(validation_config=sha256(directory/'config.yaml'),
            validation_manifest=sha256(directory/'study_manifest.json'),
            validation_all_metrics=sha256(directory/'all_metrics.csv'),
            training_selection=sha256(selection_path), protocol=sha256(protocol_path)),
        selector_source_sha256=sha256(__file__))
    destination = Path(out)
    if destination.suffix.lower() != '.json':
        destination = destination / 'recommendation.json'
    input_paths = [directory/'config.yaml', directory/'study_manifest.json', directory/'all_metrics.csv', selection_path, protocol_path]
    if destination.resolve() in {path.resolve() for path in input_paths}:
        raise ValueError('Recommendation output cannot overwrite an input artifact')
    content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if destination.exists() and destination.read_text() != content:
        raise FileExistsError('Refusing to replace a different frozen recommendation')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--validation', required=True)
    parser.add_argument('--training-selection', required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    result = recommend(args.validation, args.training_selection, args.protocol, args.out)
    print(json.dumps({key: result[key] for key in ('selected_method', 'reason', 'eligible_methods', 'final_test_read')}, indent=2))


if __name__ == '__main__':
    main()
