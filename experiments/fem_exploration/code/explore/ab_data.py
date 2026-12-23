"""Frozen, registered A/B experiment inputs, with B-valid synthetic geometry.

Truth is used only to generate and evaluate the offline scenes. A's region is
computed from geometry before seeing any scene; the full surface is retained.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from haptic import registry
from haptic.contracts import Inclusion, Scene, SurfaceMesh
from perception.mock import adjacency_from_faces
from explore.regions import ContactRegion, load_contact_region


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def scene_record(scene):
    return dict(scene_id=scene.scene_id, organ=scene.organ,
                background_logE=scene.background_logE, seed=scene.seed, mesh_id=scene.mesh_id,
                inclusions=[dict(center=i.center.tolist(), radius=i.radius, logE=i.logE)
                            for i in scene.inclusions])


def make_bundle(config, out):
    from explore.ab_perception import build_geometric_contact_region
    from explore.ab_geometry_check import MaterialResolutionChecker
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    mesh = registry.build('mesh', config['mesh']); mesh.validate()
    prior = registry.build('prior', config['generation_prior'], seed=0).table()
    generator = registry.build('scenes', {'name': 'mock_scenes', 'params': config['scene_params']})
    # reset validates inclusion containment without performing a FEM solve.
    validator = registry.build('tissue', {'name': 'fem', 'params': config['fem_params']})
    geometry = build_geometric_contact_region(mesh, out/'a_projection.npz',
        with_occluder=bool(config.get('region', {}).get('with_occluder', True)))
    region = load_contact_region(out/'a_projection.npz', mesh)
    radius = float(config['fem_params'].get('probe_radius_m', .005))
    xy = mesh.vertices[:, :2]
    # Center clearance keeps the whole nominal probe away from the free sides.
    allowed = region.allowed_vertices.copy()
    allowed &= np.all((xy >= xy.min(axis=0)+radius) & (xy <= xy.max(axis=0)-radius), axis=1)
    pool = np.flatnonzero(allowed)
    count = int(config.get('region', {}).get('candidate_count', len(pool)))
    if len(pool) < count: raise ValueError('Insufficient geometric contact candidates')
    # Geometry-only FPS discretizes actions; never use lesions or stiffness.
    first = int(pool[np.linalg.norm(mesh.vertices[pool]-mesh.vertices.mean(axis=0), axis=1).argmin()])
    selected = [first]
    distance = np.linalg.norm(mesh.vertices[pool]-mesh.vertices[first], axis=1)
    while len(selected) < count:
        distance[np.isin(pool, selected)] = -np.inf
        vertex = int(pool[distance.argmax()]); selected.append(vertex)
        distance = np.minimum(distance, np.linalg.norm(mesh.vertices[pool]-mesh.vertices[vertex], axis=1))
    allowed[:] = False; allowed[selected] = True
    np.savez_compressed(out/'region.npz', mesh_id=np.array(mesh.mesh_id),
        vertex_id=np.arange(mesh.n_vertices), vertices=mesh.vertices, faces=mesh.faces,
        normals=mesh.normals, allowed_vertices=allowed)
    np.savez_compressed(out/'mesh.npz', mesh_id=np.array(mesh.mesh_id),
        vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals)
    checker = MaterialResolutionChecker(mesh, sorted(selected), config['fem_params'])
    scenes = []; rejected = {'stratum': 0, 'containment': 0, 'material_resolution': 0}
    resolution_rejections = []; resolution_min_counts = []
    for position, sid in enumerate(config['scene_ids']):
        target_count = position % 3
        target_organ = ('liver', 'spleen', 'pancreas')[(position//3+position%3) % 3]
        for attempt in range(10000):
            seed = int(np.random.SeedSequence([config['scene_seed'], sid, attempt]).generate_state(1)[0])
            scene = generator._one(mesh, prior, int(sid), seed)
            if len(scene.inclusions) != target_count or scene.organ != target_organ:
                rejected['stratum'] += 1; continue
            try: validator.reset(scene, mesh)
            except ValueError:
                rejected['containment'] += 1; continue
            resolution = checker.check(scene)
            if not resolution['valid']:
                rejected['material_resolution'] += 1
                resolution_rejections.append(dict(scene=scene_record(scene),
                    failed_vertex_ids=resolution['failed_vertex_ids'],
                    reason='At least one physical inclusion has no material tetrahedron at these contact meshes'))
                continue
            resolution_min_counts.append(resolution['min_count'])
            scenes.append(scene); break
        else: raise RuntimeError(f'Cannot construct B-valid scene {sid}')
    np.savez_compressed(out/'scenes.npz', scene_ids=np.array([s.scene_id for s in scenes]),
        organ=np.array([s.organ for s in scenes]), background_logE=np.array([s.background_logE for s in scenes]),
        gt_logE=np.stack([s.gt_logE for s in scenes]), gt_abnormal=np.stack([s.gt_abnormal for s in scenes]))
    (out/'scenes.json').write_text(json.dumps([scene_record(s) for s in scenes], indent=2))
    source_paths = ['perception/artifacts/organ_priors_literature.yaml',
        'perception/artifacts/confusion.json', 'perception/calibrated_prior.py',
        'perception/baseline.py', 'contact/mock.py', 'contact/fem.py',
        'explore/ab_perception.py', 'explore/ab_data.py', 'explore/ab_geometry_check.py', 'haptic/contracts.py']
    sources = {s: hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in source_paths}
    stable = {k: config[k] for k in ('mesh', 'generation_prior', 'scene_params', 'fem_params', 'region')}
    stable['source_sha256'] = sources
    manifest = dict(phase=config['phase'], scene_seed=config['scene_seed'], scene_ids=config['scene_ids'],
        n_scenes=len(scenes), n_abnormal=sum(bool(s.gt_abnormal.any()) for s in scenes),
        n_clean=sum(not s.gt_abnormal.any() for s in scenes),
        backend='fem', allowed_vertex_ids=sorted(selected), n_vertices=mesh.n_vertices,
        mesh_sha256=hashlib.sha256((out/'mesh.npz').read_bytes()).hexdigest(),
        region_sha256=hashlib.sha256((out/'region.npz').read_bytes()).hexdigest(),
        scenes_sha256=hashlib.sha256((out/'scenes.npz').read_bytes()+(out/'scenes.json').read_bytes()).hexdigest(),
        cohort_signature=digest(stable), source_sha256=sources, generation_rejections=rejected,
        minimum_material_elements_per_scene=resolution_min_counts,
        geometry=geometry, action_region='A projection AND probe clearance, geometry-only FPS',
        evaluation_region='Entire original surface',
        sources={'A': '6b8148acaf7b735b929079692cf79e3657395faa',
                 'B': 'df53390528a92e8fc3265aa536af516f3f21df63'})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (out/'resolution_rejections.json').write_text(json.dumps(resolution_rejections, indent=2))
    (out/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    return load_bundle(out)


def load_bundle(path):
    path = Path(path)
    manifest = json.loads((path/'manifest.json').read_text())
    for name, expected in manifest.get('source_sha256', {}).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Input source changed: {name}')
    for name, key in [('mesh.npz', 'mesh_sha256'), ('region.npz', 'region_sha256')]:
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f'Input hash mismatch: {name}')
    if hashlib.sha256((path/'scenes.npz').read_bytes()+(path/'scenes.json').read_bytes()).hexdigest() != manifest['scenes_sha256']:
        raise ValueError('Input scene hash mismatch')
    with np.load(path/'mesh.npz', allow_pickle=False) as d:
        mesh = SurfaceMesh(str(d['mesh_id'].item()), d['vertices'], d['faces'], d['normals'],
            adjacency_from_faces(d['faces'], len(d['vertices'])))
    region = load_contact_region(path/'region.npz', mesh)
    records = json.loads((path/'scenes.json').read_text())
    with np.load(path/'scenes.npz', allow_pickle=False) as d:
        scenes = [Scene(scene_id=int(r['scene_id']), organ=r['organ'], background_logE=r['background_logE'],
            inclusions=[Inclusion(np.asarray(i['center'], dtype=float), i['radius'], i['logE']) for i in r['inclusions']],
            gt_abnormal=d['gt_abnormal'][j], gt_logE=d['gt_logE'][j], seed=int(r['seed']), mesh_id=r['mesh_id'])
            for j, r in enumerate(records)]
    if [s.scene_id for s in scenes] != manifest['scene_ids']: raise ValueError('Scene order mismatch')
    if sorted(np.flatnonzero(region.allowed_vertices).tolist()) != manifest['allowed_vertex_ids']:
        raise ValueError('Contact region mismatch')
    return mesh, scenes, region, manifest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    args = ap.parse_args(); _, _, _, manifest = make_bundle(yaml.safe_load(Path(args.config).read_text()), args.out)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__': main()
