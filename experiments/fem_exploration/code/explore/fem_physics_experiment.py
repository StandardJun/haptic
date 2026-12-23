"""Early FEM experiments with selected-contact features and unchanged physics.

The old response banks are immutable inputs. Only a chosen vertex's physical
observation is passed to the map and optional classifier. Truth is confined to
offline feature targets and the existing evaluate() function.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from explore.ab_data import load_bundle
from explore.ab_experiment import ABHead, FEMBank
from explore.ab_fem_cache import build_cache, mesh_fingerprint
from explore.metrics import evaluate
from explore.regions import RegionAwarePolicy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def predict(head, raw, prior, observations):
    if head is None:
        return raw
    # The exact old model is the original protected-first10 reference.
    if isinstance(head, ABHead):
        out = head.predict_map(copy.deepcopy(raw), copy.deepcopy(prior))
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


def run(config, out, collect=False):
    from explore.fem_physics_features import FEMEarlyFeatures, feature_names
    from explore.fem_early_head import FEMEarlyHead
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new result directory')
    out.mkdir(parents=True, exist_ok=True)
    physical = yaml.safe_load(Path(config['physics_config']).read_text())
    mesh, region, scenes, providers, source_records = inputs(config['data_sources'], physical)
    horizon = int(config.get('horizon', 40))
    if int(region.allowed_vertices.sum()) < horizon:
        raise ValueError('This fixed early study requires enough unique contacts')
    extractor = FEMEarlyFeatures(mesh, config.get('calibration_path'), feature_mode='map_contact') if collect else None
    old_head = build_head({'prediction_head': config['reference_head'], 'head_type': 'supported'}, mesh) if collect else None
    frames, tags, targets, raw_p, reference_p, errors = [], [], [], [], [], []
    model_artifacts = []
    core_sources = ['explore/fem_physics_experiment.py', 'explore/fem_physics_features.py', 'explore/fem_early_head.py',
        'explore/anomaly_head.py', 'explore/ab_policies.py', 'explore/ab_experiment.py',
        'explore/metrics.py', 'mapping/graph_gp.py', 'contact/fem.py', 'haptic/contracts.py']
    core_sources += [p for p in ['explore/fem_supported_head.py', 'explore/fem_rank_head.py',
        'explore/fem_template_head.py', 'explore/fem_early_study.py'] if Path(p).is_file()]
    metric_writer = trace_writer = None
    jobs = len(config['methods'])*len(config['priors'])*len(config['seeds'])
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
            for prior_index, pspec in enumerate(config['priors']):
                for seed in config['seeds']:
                    perception = registry.build('prior', pspec['prior'], seed=seed)
                    mspec = copy.deepcopy(config['mapper'])
                    mspec.setdefault('params', {}).update(pspec.get('mapper_override', {}))
                    mapper = registry.build('mapper', mspec)
                    policy = registry.build('policy', method['policy'], seed=seed)
                    if not isinstance(policy, RegionAwarePolicy):
                        raise ValueError('Region-aware policy required')
                    head = build_head(method, mesh)
                    for fold, scene in scenes:
                        prior = perception.for_scene(scene)
                        raw = mapper.reset(mesh, prior)
                        if collect: old_head.predict_map(raw, prior, ())
                        policy.set_contact_region(region)
                        policy.reset(mesh, prior)
                        observations = []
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
                                diagnostic = copy.deepcopy(getattr(policy, 'last_decision', {}))
                                trace = dict(method=method['name'], prior=pspec['name'], seed=seed,
                                    scene_id=scene.scene_id, step=step, selected_vertex=vertex,
                                    mode=diagnostic.get('mode', type(policy).__name__),
                                    diagnostic_json=json.dumps(diagnostic, sort_keys=True))
                                if trace_writer is None:
                                    trace_writer = csv.DictWriter(trace_stream, fieldnames=list(trace))
                                    trace_writer.writeheader()
                                trace_writer.writerow(trace)
                                raw = mapper.update(obs)
                                loge, sd = obs.logE_hat, obs.sd_logE
                            predicted = predict(head, raw, prior, observations)
                            row = dict(method=method['name'], prior=pspec['name'], seed=seed,
                                scene_id=scene.scene_id, organ=scene.organ,
                                n_inclusions=len(scene.inclusions), step=step, actual_contacts=step,
                                exhausted=0, termination_reason='budget_complete' if step == horizon else 'running',
                                vertex_id=vertex, logE_hat=loge, obs_sd_logE=sd, **evaluate(predicted, scene))
                            if metric_writer is None:
                                metric_writer = csv.DictWriter(metric_stream, fieldnames=list(row))
                                metric_writer.writeheader()
                            metric_writer.writerow(row)
                            if collect and step in config['capture_steps']:
                                frames.append(extractor.transform(raw, prior, tuple(observations)))
                                targets.append(scene.gt_abnormal.astype(np.uint8))
                                raw_p.append(raw.p_abnormal.copy())
                                reference_p.append(old_head.predict_map(raw, prior, tuple(observations)).p_abnormal.copy())
                                errors.append(evaluate(raw, scene)['logE_rmse'])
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
            logE_rmse=np.asarray(errors))
    manifest = dict(phase=config['phase'], backend='fem', scene_ids=[s.scene_id for _, s in scenes],
        n_vertices=mesh.n_vertices, allowed_vertex_ids=np.flatnonzero(region.allowed_vertices).tolist(),
        scene_seed=source_records[0]['scene_seed'] if len(source_records) == 1 else None,
        prior_names=[p['name'] for p in config['priors']], seeds=config['seeds'], horizon=horizon,
        source_records=source_records, source_sha256={p: sha(p) for p in core_sources},
        dataset_sha256=sha(out/'dataset.npz'), mesh_sha256=sha(out/'mesh.npz'),
        model_artifacts=model_artifacts, splits=config.get('splits', {}),
        protocol_path=config.get('protocol_path'), protocol_sha256=config.get('protocol_sha256'),
        guard_reference=config.get('guard_reference', 'old_head'),
        selection_provenance=config.get('selection_provenance'),
        recommended_method=config.get('recommended_method'), comparisons=config.get('comparisons', []),
        path_preservation_groups=config.get('path_preservation_groups', []),
        evaluation='Full225vertices; GTonlyoffline training/evaluation; genuine selected FEM responses',
        feature_names=feature_names('map_contact') if collect else None,
        calibration_path=str(Path(config['calibration_path']).resolve()) if config.get('calibration_path') else None,
        calibration_sha256=sha(config['calibration_path']) if config.get('calibration_path') else None)
    if collect:
        manifest['features_sha256'] = sha(out/'features.npz')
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
