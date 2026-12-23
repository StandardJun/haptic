"""Early FEM experiments with selected-contact features and unchanged physics.

The old response banks are immutable inputs. Only a chosen vertex's physical
observation is passed to the map and optional classifier. Truth is confined to
offline feature targets and the existing evaluate() function.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from explore.ab_data import load_bundle
from explore.ab_experiment import ABHead, FEMBank
from haptic.contracts import PressCommand, PressResult
from explore.ab_fem_cache import build_cache, mesh_fingerprint
from explore.metrics import evaluate
from explore.regions import RegionAwarePolicy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReferenceCapture:
    """Record the frozen prediction already computed inside the early wrapper."""
    def __init__(self, head):
        self.head = head
        self.last = None

    def __getattr__(self, name):
        return getattr(self.head, name)

    def predict_map(self, *args):
        self.last = self.head.predict_map(*args)
        return self.last


def inputs(specs, physics):
    """Validate sources without new PDE solves; keep each original identity."""
    mesh0 = region0 = None
    scenes = []
    providers = {}
    records = []
    for fold, spec in enumerate(specs):
        mesh, fold_scenes, region, data = load_bundle(spec['data_path'])
        if mesh0 is None:
            mesh0, region0 = mesh, region
        elif mesh_fingerprint(mesh) != mesh_fingerprint(mesh0) or not np.array_equal(region.allowed_vertices, region0.allowed_vertices):
            raise ValueError('Different mesh or allowed actions across folds')
        build_cache(mesh, fold_scenes, data['allowed_vertex_ids'], physics,
                    spec['cache_path'], workers=1, scene_ids=[], data_manifest=data)
        provider = FEMBank(spec['cache_path'], data)
        for scene in fold_scenes:
            if scene.scene_id in providers:
                raise ValueError('Repeated numeric scene ID; use explicit distinct IDs')
            providers[scene.scene_id] = provider
            scenes.append((fold, scene))
        records.append(dict(data_path=str(Path(spec['data_path']).resolve()),
            cache_path=str(Path(spec['cache_path']).resolve()), phase=data['phase'],
            scene_seed=data['scene_seed'], scene_ids=data['scene_ids'],
            data_manifest_sha256=sha(Path(spec['data_path'])/'manifest.json'),
            cache_manifest_sha256=sha(Path(spec['cache_path'])/'manifest.json')))
    return mesh0, region0, scenes, providers, records


def selected_curve(provider, scene_id, vertex, physical):
    """Expose exactly the already selected press; no extra observation or solve."""
    data, lookup = provider.loaded[int(scene_id)]
    j = lookup[int(vertex)]
    command = PressCommand(int(scene_id), int(vertex), float(physical['press']['max_depth_m']), float(physical['press']['max_force_N']))
    press = PressResult(command, data['depth_m'][j].copy(), data['force_N'][j].copy(),
        bool(data['contact_ok'][j]), float(data['peak_force_N'][j]),
        float(data['probe_radius_m'][j]), float(data['poisson_ratio'][j]), str(data['backend'][j]))
    press.validate()
    return press


def predict(head, raw, prior, observations, presses):
    if head is None:
        return raw
    # The exact old model is the original protected-first10 reference.
    if isinstance(head, ABHead):
        out = head.predict_map(copy.deepcopy(raw), copy.deepcopy(prior))
    elif getattr(head, "uses_selected_curves", False):
        out = head.predict_map(copy.deepcopy(raw), copy.deepcopy(prior), tuple(observations), tuple(presses))
    else:
        out = head.predict_map(copy.deepcopy(raw), copy.deepcopy(prior), tuple(observations))
    for field in ['mean_logE', 'sd_logE']:
        if not np.array_equal(getattr(out, field), getattr(raw, field)):
            raise ValueError('Classifier changed physical map')
    for field in ['mesh_id', 'n_obs', 'observed_vertices', 'background_logE']:
        if getattr(out, field) != getattr(raw, field):
            raise ValueError('Classifier changed physical metadata')
    return out


def build_head(method, mesh):
    path = method.get('prediction_head')
    if not path:
        return None
    kind = method.get('head_type', 'early')
    if kind == 'residual_curve':
        from explore.fem_residual_curve_head import FEMResidualCurveHead
        return FEMResidualCurveHead(path, mesh)
    if kind == 'early_area_memory':
        from explore.fem_early_area_head_v2 import FEMEarlyAreaHeadV2
        return FEMEarlyAreaHeadV2(path, mesh)
    if kind == 'early_area':
        from explore.fem_early_area_head import FEMEarlyAreaHead
        return FEMEarlyAreaHead(path, mesh)
    if kind == 'curve_v2':
        from explore.fem_curve_head_v2 import FEMCurveHeadV2
        return FEMCurveHeadV2(path, mesh)
    if kind == 'curve':
        from explore.fem_curve_head import FEMCurveHead
        return FEMCurveHead(path, mesh)
    if kind == 'old':
        return ABHead(path, mesh)
    if kind == 'early':
        from explore.fem_early_head import FEMEarlyHead
        return FEMEarlyHead(path, mesh)
    if kind == 'supported':
        from explore.fem_supported_head import FEMSupportedHead
        return FEMSupportedHead(path, mesh)
    if kind == 'rank':
        from explore.fem_rank_head import FEMRankHead
        return FEMRankHead(path, mesh)
    if kind == 'template':
        from explore.fem_template_head import FEMTemplateHead
        return FEMTemplateHead(path, mesh)
    raise ValueError('Unknown classifier kind: '+kind)


def build_policy(method, seed):
    if method['policy']['name'] == 'curve_coverage_extended':
        from explore.fem_budget_extension import FEMBudgetExtensionPolicy
        return FEMBudgetExtensionPolicy(seed=seed, **method['policy'].get('params', {}))
    if method['policy']['name'] == 'curve_coverage':
        from explore.fem_coverage_policy import FEMCoveragePolicy
        return FEMCoveragePolicy(seed=seed, **method['policy'].get('params', {}))
    return registry.build('policy', method['policy'], seed=seed)


def run(config, out, collect=False):
    from explore.fem_curve_features import SelectedCurveFeatures, FEATURE_NAMES
    from explore.fem_early_head import FEMEarlyHead
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new result directory')
    out.mkdir(parents=True, exist_ok=True)
    physical = yaml.safe_load(Path(config['physics_config']).read_text())
    mesh, region, scenes, providers, source_records = inputs(config['data_sources'], physical)
    if 'scene_ids' in config:
        requested = set(map(int, config['scene_ids']))
        scenes = [(fold, scene) for fold, scene in scenes if scene.scene_id in requested]
        if {s.scene_id for _, s in scenes} != requested:
            raise ValueError('Requested scene IDs do not match validated input folds')
    horizon = int(config.get('horizon', 40))
    paired_name = config.get('paired_reference_name')
    paired_index = None
    if paired_name:
        if collect or len(config['methods']) != 2:
            raise ValueError('Paired replay supports two inference methods only')
        paired_index = [m['name'] for m in config['methods']].index(paired_name)
        reference_method = config['methods'][paired_index]
        candidate_method = config['methods'][1 - paired_index]
        candidate_model = json.loads(Path(candidate_method['prediction_head']).read_text())
        if (reference_method['head_type'] != 'curve_v2'
                or candidate_method['head_type'] != 'early_area_memory'
                or candidate_model['base_sha256'] != sha(reference_method['prediction_head'])
                or reference_method['policy'] != candidate_method['policy']
                or reference_method.get('reconstruction_path') != candidate_method.get('reconstruction_path')
                or any(m.get('geometry_correct_mean') for m in config['methods'])):
            raise ValueError('Paired replay requires identical acquisition/reconstruction and exact base')
    evaluation_steps = set(map(int, config.get('evaluation_steps', range(horizon+1))))
    if not {0,5,horizon} <= evaluation_steps or not evaluation_steps <= set(range(horizon+1)):
        raise ValueError('Evaluation steps must include reset,5-contact snapshot and final budget')
    if collect and not set(config['capture_steps']) <= evaluation_steps:
        raise ValueError('Feature snapshots must be evaluated')
    if int(region.allowed_vertices.sum()) < horizon:
        raise ValueError('This fixed early study requires enough unique contacts')
    extractor = SelectedCurveFeatures(mesh, config['calibration_path'], config['curve_calibration_path'], config['curve_calibration_sha256']) if collect else None
    old_head = build_head({'prediction_head': config['reference_head'], 'head_type': 'supported'}, mesh) if collect else None
    frames, tags, targets, raw_p, reference_p, errors = [], [], [], [], [], []
    raw_means, raw_sds = [], []
    recorded_p, recorded_mean, recorded_sd, recorded_tags = [], [], [], []
    model_artifacts = []
    core_sources = ['explore/fem_curve_experiment.py', 'explore/fem_curve_features.py', 'explore/fem_physics_features.py', 'explore/fem_early_head.py',
        'explore/anomaly_head.py', 'explore/ab_policies.py', 'explore/ab_experiment.py',
        'explore/metrics.py', 'mapping/graph_gp.py', 'contact/fem.py', 'haptic/contracts.py']
    core_sources += ['explore/fem_coverage_policy.py', 'explore/fem_curve_head.py', 'explore/fem_curve_boosting.py', 'explore/fem_calibrated_reconstruction.py', 'explore/fem_curve_head_v2.py']
    core_sources += [p for p in ['explore/fem_supported_head.py', 'explore/fem_rank_head.py',
        'explore/fem_template_head.py', 'explore/fem_early_study.py'] if Path(p).is_file()]
    from explore.fem_early_head import FEMEarlyFeatures as GeometryCalibration
    geometry = GeometryCalibration(mesh, config['calibration_path'])
    core_sources += ['explore/fem_early_area_head.py', 'explore/fem_early_area_head_v2.py']
    if any(m['policy']['name'] == 'curve_coverage_extended' for m in config['methods']):
        core_sources += ['explore/fem_budget_extension.py']
    if any(m.get('head_type') == 'residual_curve' for m in config['methods']):
        core_sources += ['explore/fem_residual_curve_head.py']
    core_sources += ['explore/fem_curve_training.py', 'explore/fem_curve_retraining.py', 'explore/fem_contact_curve_training.py', 'explore/fem_early5_curve_training.py']
    runtime_source_sha256 = {}
    for source in dict.fromkeys(core_sources):
        payload = Path(source).read_bytes()
        runtime_source_sha256[source] = hashlib.sha256(payload).hexdigest()
        destination = out/'source_snapshot'/source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    metric_writer = trace_writer = None
    jobs = (1 if paired_name else len(config['methods']))*len(config['priors'])*len(config['seeds'])
    completed = 0
    with (out/'metrics.csv').open('w', newline='') as metric_stream, (out/'decisions.csv').open('w', newline='') as trace_stream:
        for method_index, method in enumerate(config['methods']):
            if method.get('prediction_head'):
                model_path = Path(method['prediction_head'])
                model = json.loads(model_path.read_text())
                model_artifacts.append(dict(method=method['name'], path=str(model_path.resolve()),
                    sha256=sha(model_path), feature_mode=model.get('feature_mode',
                        'supported:'+model['support_mode'] if model.get('support_mode') else 'map17'),
                    min_contacts=model.get('min_contacts', model.get('protected_contacts', 10)+1)))
            if paired_name and method['name'] == paired_name:
                continue
            for prior_index, pspec in enumerate(config['priors']):
                for seed in config['seeds']:
                    perception = registry.build('prior', pspec['prior'], seed=seed)
                    mspec = copy.deepcopy(config['mapper'])
                    mspec.setdefault('params', {}).update(pspec.get('mapper_override', {}))
                    mapper = registry.build('mapper', mspec)
                    corrected_mapper = registry.build('mapper', copy.deepcopy(mspec)) if method.get('geometry_correct_mean') else None
                    policy = build_policy(method, seed)
                    if not isinstance(policy, RegionAwarePolicy):
                        raise ValueError('Region-aware policy required')
                    head = build_head(method, mesh)
                    if paired_name:
                        head.base = ReferenceCapture(head.base)
                    reconstruction = None
                    if method.get('reconstruction_path'):
                        if corrected_mapper is not None:
                            raise ValueError('Choose exactly one reconstruction model')
                        from explore.fem_calibrated_reconstruction import FEMCalibratedReconstruction
                        reconstruction = FEMCalibratedReconstruction(method['reconstruction_path'], mesh)
                    for fold, scene in scenes:
                        prior = perception.for_scene(scene)
                        raw = mapper.reset(mesh, prior)
                        corrected_raw = corrected_mapper.reset(mesh, prior) if corrected_mapper is not None else None
                        if collect: old_head.predict_map(raw, prior, ())
                        policy.set_contact_region(region)
                        policy.reset(mesh, prior)
                        observations = []
                        presses = []
                        for step in range(horizon+1):
                            vertex = loge = sd = ''
                            if step:
                                vertex = policy.select(raw, mesh, prior, horizon-step+1)
                                if isinstance(vertex, (bool, np.bool_)) or not isinstance(vertex, (int, np.integer)):
                                    raise ValueError('Invalid selected vertex')
                                vertex = int(vertex)
                                if not 0 <= vertex < mesh.n_vertices or not region.allowed_vertices[vertex] or vertex in raw.observed_vertices:
                                    raise ValueError('Forbidden/repeated contact')
                                obs = providers[scene.scene_id].observation(scene, vertex, seed)
                                if obs.vertex_id != vertex:
                                    raise ValueError('Wrong observation vertex')
                                observations.append(obs)
                                presses.append(selected_curve(providers[scene.scene_id], scene.scene_id, vertex, physical))
                                diagnostic = copy.deepcopy(getattr(policy, 'last_decision', {}))
                                trace = dict(method=method['name'], prior=pspec['name'], seed=seed,
                                    scene_id=scene.scene_id, step=step, selected_vertex=vertex,
                                    mode=diagnostic.get('mode', type(policy).__name__),
                                    diagnostic_json=json.dumps(diagnostic, sort_keys=True))
                                if trace_writer is None:
                                    trace_writer = csv.DictWriter(trace_stream, fieldnames=list(trace))
                                    trace_writer.writeheader()
                                trace_writer.writerow(trace)
                                if paired_name:
                                    trace_writer.writerow(dict(trace, method=paired_name))
                                raw = mapper.update(obs)
                                if corrected_mapper is not None:
                                    from haptic.contracts import LocalStiffnessObs
                                    calibrated = LocalStiffnessObs(vertex, obs.logE_hat-float(geometry.bias[vertex]), float(np.hypot(obs.sd_logE,geometry.bias_sd[vertex])), 'geometry_calibrated_hertz_ls')
                                    corrected_raw = corrected_mapper.update(calibrated)
                                    if corrected_raw.observed_vertices != raw.observed_vertices:
                                        raise ValueError('Calibrated map uses a different press history')
                                loge, sd = obs.logE_hat, obs.sd_logE
                            if step not in evaluation_steps:
                                continue
                            predicted = predict(head, raw, prior, observations, presses)
                            if corrected_raw is not None:
                                predicted = replace(predicted, mean_logE=corrected_raw.mean_logE.copy(), sd_logE=corrected_raw.sd_logE.copy(), background_logE=corrected_raw.background_logE)
                            if reconstruction is not None:
                                predicted = reconstruction.reconstruct(predicted, tuple(observations))
                            outputs = [(method_index, method['name'], predicted)]
                            if paired_name:
                                # Physical reconstruction and actual press path are identical.
                                # The frozen scores come from its own original predictor call.
                                reference = replace(predicted, p_abnormal=head.base.last.p_abnormal.copy())
                                outputs.append((paired_index, paired_name, reference))
                            for output_index, output_name, output_map in outputs:
                                if config.get('record_maps'):
                                    recorded_p.append(output_map.p_abnormal.copy())
                                    recorded_mean.append(output_map.mean_logE.copy())
                                    recorded_sd.append(output_map.sd_logE.copy())
                                    recorded_tags.append([scene.scene_id, prior_index, seed, step, output_index, fold])
                                row = dict(method=output_name, prior=pspec['name'], seed=seed,
                                    scene_id=scene.scene_id, organ=scene.organ,
                                    n_inclusions=len(scene.inclusions), step=step, actual_contacts=step,
                                    exhausted=0, termination_reason='budget_complete' if step == horizon else 'running',
                                    vertex_id=vertex, logE_hat=loge, obs_sd_logE=sd, **evaluate(output_map, scene))
                                if metric_writer is None:
                                    metric_writer = csv.DictWriter(metric_stream, fieldnames=list(row))
                                    metric_writer.writeheader()
                                metric_writer.writerow(row)
                            if collect and step in config['capture_steps']:
                                frames.append(extractor.transform(raw, prior, tuple(observations), tuple(presses)))
                                raw_means.append(raw.mean_logE.copy())
                                raw_sds.append(raw.sd_logE.copy())
                                targets.append(scene.gt_abnormal.astype(np.uint8))
                                raw_p.append(raw.p_abnormal.copy())
                                reference_p.append(old_head.predict_map(raw, prior, tuple(observations)).p_abnormal.copy())
                                errors.append(evaluate(predicted if reconstruction is not None else corrected_raw if corrected_raw is not None else raw, scene)['logE_rmse'])
                                tags.append([scene.scene_id, prior_index, seed, step, method_index, fold])
                    completed += 1
                    print(f'Completed {completed}/{jobs}', flush=True)
    np.savez_compressed(out/'dataset.npz', scene_id=np.array([s.scene_id for _, s in scenes]),
        gt_abnormal=np.stack([s.gt_abnormal for _, s in scenes]),
        gt_logE=np.stack([s.gt_logE for _, s in scenes]))
    np.savez_compressed(out/'mesh.npz', vertices=mesh.vertices, faces=mesh.faces,
        normals=mesh.normals, allowed_vertices=region.allowed_vertices)
    if collect:
        np.savez_compressed(out/'features.npz', X=np.asarray(frames, dtype=np.float32),
            y=np.asarray(targets, dtype=np.uint8), raw_p=np.asarray(raw_p, dtype=np.float64),
            reference_p=np.asarray(reference_p, dtype=np.float64), tags=np.asarray(tags, dtype=np.int64),
            logE_rmse=np.asarray(errors), raw_mean_logE=np.asarray(raw_means), raw_sd_logE=np.asarray(raw_sds))
    if config.get('record_maps'):
        np.savez_compressed(out/'predicted_maps.npz', p_abnormal=np.asarray(recorded_p), mean_logE=np.asarray(recorded_mean), sd_logE=np.asarray(recorded_sd), tags=np.asarray(recorded_tags,dtype=np.int64))
    manifest = dict(phase=config['phase'], backend='fem', scene_ids=[s.scene_id for _, s in scenes],
        n_vertices=mesh.n_vertices, allowed_vertex_ids=np.flatnonzero(region.allowed_vertices).tolist(),
        scene_seed=source_records[0]['scene_seed'] if len(source_records) == 1 else None,
        evaluation_steps=sorted(evaluation_steps),
        prior_names=[p['name'] for p in config['priors']], seeds=config['seeds'], horizon=horizon,
        source_records=source_records, source_sha256=runtime_source_sha256,
        source_snapshot_path=str((out/'source_snapshot').resolve()),
        dataset_sha256=sha(out/'dataset.npz'), mesh_sha256=sha(out/'mesh.npz'),
        model_artifacts=model_artifacts, splits=config.get('splits', {}),
        protocol_path=config.get('protocol_path'), protocol_sha256=config.get('protocol_sha256'),
        guard_reference=config.get('guard_reference', 'old_head'),
        selection_provenance=config.get('selection_provenance'),
        recommended_method=config.get('recommended_method'), comparisons=config.get('comparisons', []),
        path_preservation_groups=config.get('path_preservation_groups', []),
        reconstruction_artifacts=[dict(method=m['name'],path=str(Path(m['reconstruction_path']).resolve()),sha256=sha(m['reconstruction_path'])) for m in config['methods'] if m.get('reconstruction_path')],
        mean_semantics_by_method={m['name']:('TRAIN-fitted calibrated intrinsic kernel reconstruction' if m.get('reconstruction_path') else 'geometry-calibrated selected Hertz observations through unchanged GraphGP' if m.get('geometry_correct_mean') else 'original GraphGP mean') for m in config['methods']},
        evaluation='Full225vertices; GTonlyoffline training/evaluation; genuine selected FEM responses',
        paired_reference_name=paired_name,
        feature_names=list(FEATURE_NAMES) if collect else None,
        calibration_path=str(Path(config['calibration_path']).resolve()) if config.get('calibration_path') else None,
        calibration_sha256=sha(config['calibration_path']) if config.get('calibration_path') else None)
    if config.get('record_maps'):
        manifest['predicted_maps_sha256'] = sha(out/'predicted_maps.npz')
    if collect:
        manifest['features_sha256'] = sha(out/'features.npz')
        manifest['curve_calibration_path'] = str(Path(config['curve_calibration_path']).resolve())
        manifest['curve_calibration_sha256'] = sha(config['curve_calibration_path'])
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'study_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (out/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--collect-features', action='store_true')
    args = ap.parse_args()
    print(run(yaml.safe_load(Path(args.config).read_text()), args.out, args.collect_features))


if __name__ == '__main__':
    main()
