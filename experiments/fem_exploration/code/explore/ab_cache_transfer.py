"""Derive a new FEM point cache from identically fingerprinted physical cases.

Collection/provenance may change; physics, implementations, packages, mesh,
candidate IDs and each reused physical scene must remain exactly identical.
Only complete, validated source scenes are eligible. No PDE or estimator is
run. Original curves, observations and diagnostic metadata remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import yaml

from explore import ab_fem_cache as engine
from haptic.contracts import LocalStiffnessObs, PressCommand, PressResult


LINEAGE = 'transfer_provenance_json'
GLOBAL_INVARIANTS = ('schema', 'config', 'source_sha256', 'environment',
                     'implementations', 'mesh_id', 'mesh_fingerprint',
                     'n_vertices', 'allowed_vertex_ids')
SCALARS = ('logE_hat', 'sd_logE', 'peak_force_N', 'contact_ok', 'force_limited',
           'probe_radius_m', 'poisson_ratio', 'backend')


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _same_array(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _payload_digest(arrays, *, numeric_only=False):
    selected = [(key, value) for key, value in sorted(arrays.items())
                if key != 'fingerprint' and (not numeric_only or value.dtype.kind in 'biufc')]
    return engine._arrays_hash(selected)


def _verify_point(point, aggregate, index, diagnostics, manifest, sid, vid):
    if LINEAGE in point:
        raise engine.CacheMismatch('Chained transfers are unsupported; use the original PDE cache')
    for key in (*SCALARS, 'scene_id', 'vertex_id', 'fingerprint', 'diagnostics_json'):
        if key not in point or point[key].shape != ():
            raise engine.CacheMismatch(f'Invalid source point scalar: {key}')
    for key in SCALARS:
        if not _same_array(point[key], aggregate[key][index]):
            raise engine.CacheMismatch(f'Source point/scene aggregate disagreement: {key}')
    count = int(aggregate['curve_lengths'][index])
    for key in ('depth_m', 'force_N'):
        if not _same_array(point[key], aggregate[key][index, :count]):
            raise engine.CacheMismatch(f'Source point/scene aggregate disagreement: {key}')
    point_diagnostics = json.loads(str(point['diagnostics_json'].item()))
    if point_diagnostics != diagnostics:
        raise engine.CacheMismatch('Source point/scene diagnostic disagreement')
    if (str(point['backend'].item()) != 'fem' or not bool(point['contact_ok'].item()) or
            point_diagnostics.get('cache_hit') is not False or
            int(point_diagnostics.get('dofs', 0)) <= 0 or
            not np.isfinite(float(point_diagnostics.get('press_seconds', np.nan)))):
        raise engine.CacheMismatch('Source point lacks genuine cold-FEM diagnostic provenance')
    command = PressCommand(sid, vid, **manifest['config']['press'])
    result = PressResult(command, point['depth_m'], point['force_N'],
        bool(point['contact_ok'].item()), float(point['peak_force_N']),
        float(point['probe_radius_m']), float(point['poisson_ratio']), 'fem')
    result.validate()
    LocalStiffnessObs(vid, float(point['logE_hat']), float(point['sd_logE']), 'hertz_ls').validate()
    # These checks validate the stored values; no Hertz fit or force edit occurs.
    if not np.isclose(float(point['peak_force_N']), float(np.max(point['force_N'])), rtol=1e-12, atol=1e-12):
        raise engine.CacheMismatch('Stored FEM peak force disagrees with its curve')


def transfer_cache(old_cache, new_mesh, new_scenes, allowed, config, newout, data_manifest=None):
    """Stage exact source point arrays under a new, explicitly derived identity.

    The destination must be absent or empty. Different collection lists or
    data-manifest provenance are permitted. A changed scene is skipped in full,
    including already completed points. The ordinary cache engine can then
    aggregate transferred points and solve only genuinely missing cases.
    """
    source, destination = Path(old_cache).resolve(), Path(newout).resolve()
    if source == destination or source in destination.parents:
        raise ValueError('Derived output must be separate from the source cache')
    if not source.is_dir() or (source / '.writer.lock').exists():
        raise engine.CacheMismatch('Source cache is missing or still has a writer lock')
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError('Derived cache destination must be absent or empty')
    manifest_path = source / 'manifest.json'
    source_manifest_bytes = manifest_path.read_bytes()
    source_manifest_sha = hashlib.sha256(source_manifest_bytes).hexdigest()
    old = json.loads(source_manifest_bytes)
    old_identity = {key: value for key, value in old.items() if key != 'fingerprint'}
    if old.get('fingerprint') != engine._digest(old_identity):
        raise engine.CacheMismatch('Source manifest digest is invalid')
    if (source / 'transfer_provenance.json').exists():
        raise engine.CacheMismatch('Use the original PDE cache rather than a derived source cache')
    new_scenes = list(new_scenes)
    new = engine.make_manifest(new_mesh, new_scenes, allowed, config, data_manifest=data_manifest)
    for key in GLOBAL_INVARIANTS:
        if old.get(key) != new.get(key):
            raise engine.CacheMismatch(f'Physical cache invariant differs: {key}')
    if yaml.safe_load((source / 'config.yaml').read_text()) != old['config']:
        raise engine.CacheMismatch('Source physical configuration sidecar differs')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-transfer-', dir=destination.parent))
    copied, scene_records = [], []
    try:
        for scene in new_scenes:
            sid = int(scene.scene_id)
            original_scene = old['scene_fingerprints'].get(str(sid))
            source_points = source / 'points' / f'scene_{sid}'
            available = sorted(source_points.glob('vertex_*.npz')) if source_points.exists() else []
            record = dict(scene_id=sid, source_scene_fingerprint=original_scene,
                destination_scene_fingerprint=new['scene_fingerprints'][str(sid)],
                source_points_present=len(available), transferred_points=0)
            if original_scene != new['scene_fingerprints'][str(sid)]:
                record.update(status='skipped', reason='changed_or_new_scene_fingerprint')
                scene_records.append(record)
                continue
            if not (source / f'scene_{sid}.npz').exists():
                record.update(status='skipped', reason='source_scene_incomplete_no_aggregate')
                scene_records.append(record)
                continue
            aggregate = engine.load_scene_cache(source, sid, expected_fingerprint=old['fingerprint'])
            metadata = json.loads(str(aggregate['metadata_json'].item()))
            if (metadata['source_sha256'] != old['source_sha256'] or metadata['config'] != old['config'] or
                    metadata['mesh_fingerprint'] != old['mesh_fingerprint'] or
                    metadata['scene_fingerprint'] != original_scene or metadata['fingerprint'] != old['fingerprint'] or
                    len(metadata['diagnostics']) != len(allowed)):
                raise engine.CacheMismatch('Source scene aggregate metadata differs from its manifest')
            aggregate_sha = _sha(source / f'scene_{sid}.npz')
            for index, vid in enumerate(new['allowed_vertex_ids']):
                point_path = source_points / f'vertex_{vid}.npz'
                if point_path.is_symlink():
                    raise engine.CacheMismatch('Source point symlinks are unsupported')
                point_sha = _sha(point_path)
                point = engine._read_point(point_path, engine._point_identity(old, sid, vid), sid, vid)
                _verify_point(point, aggregate, index, metadata['diagnostics'][index], old, sid, vid)
                if _sha(point_path) != point_sha:
                    raise engine.CacheMismatch('Source point changed while reading')
                preserved = _payload_digest(point)
                numeric = _payload_digest(point, numeric_only=True)
                lineage = dict(schema='haptic-ab-exact-pde-point-transfer-v1',
                    source_cache=str(source), source_cache_manifest_sha256=source_manifest_sha,
                    source_global_fingerprint=old['fingerprint'], source_scene_fingerprint=original_scene,
                    source_point=str(point_path.relative_to(source)), source_point_sha256=point_sha,
                    source_scene_aggregate_sha256=aggregate_sha,
                    destination_global_fingerprint=new['fingerprint'],
                    destination_point_fingerprint=engine._point_identity(new, sid, vid),
                    preserved_payload_sha256=preserved, numeric_arrays_sha256=numeric,
                    original_diagnostics_preserved=True, new_pde_solves=0, new_hertz_fits=0)
                derived = dict(point, fingerprint=np.array(lineage['destination_point_fingerprint']))
                derived[LINEAGE] = np.array(engine._json(lineage))
                target = staging / 'points' / f'scene_{sid}' / f'vertex_{vid}.npz'
                engine._atomic_npz(target, **derived)
                checked = engine._read_point(target, lineage['destination_point_fingerprint'], sid, vid)
                for key in point:
                    if key != 'fingerprint' and not _same_array(point[key], checked[key]):
                        raise engine.CacheMismatch(f'Derived cache changed original array: {key}')
                if _payload_digest({key: checked[key] for key in point}) != preserved:
                    raise engine.CacheMismatch('Derived payload digest differs')
                copied.append(dict(scene_id=sid, vertex_id=vid,
                    source_point_sha256=point_sha, source_point=lineage['source_point'],
                    destination_point=str(target.relative_to(staging)),
                    destination_point_sha256=_sha(target), preserved_payload_sha256=preserved,
                    numeric_arrays_sha256=numeric))
            if _sha(source / f'scene_{sid}.npz') != aggregate_sha:
                raise engine.CacheMismatch('Source scene aggregate changed while reading')
            record.update(status='transferred', transferred_points=len(new['allowed_vertex_ids']))
            scene_records.append(record)
        if manifest_path.read_bytes() != source_manifest_bytes or (source / '.writer.lock').exists():
            raise engine.CacheMismatch('Source cache identity or writer state changed during transfer')
        provenance = dict(schema='haptic-ab-derived-fem-cache-v1',
            source_cache=str(source), source_cache_manifest_sha256=source_manifest_sha,
            source_global_fingerprint=old['fingerprint'], destination_global_fingerprint=new['fingerprint'],
            destination_cache=str(destination), invariants_verified=list(GLOBAL_INVARIANTS),
            destination_manifest_sha256=hashlib.sha256((engine._json(new) + '\n').encode()).hexdigest(),
            transfer_tool_sha256=_sha(__file__), n_transferred_points=len(copied),
            n_transferred_scenes=sum(row['status'] == 'transferred' for row in scene_records),
            new_pde_solves=0, new_hertz_fits=0,
            note='Derived cache of original cold-PDE curves; inherited cache_hit=false records original solves, not new solves. Only fingerprint and added lineage differ.',
            scenes=scene_records, points=copied)
        engine._atomic_json(staging / 'manifest.json', new)
        # Hash the exact written bytes, rather than an alternate JSON layout.
        provenance['destination_manifest_sha256'] = _sha(staging / 'manifest.json')
        (staging / 'config.yaml').write_text(yaml.safe_dump(new['config'], sort_keys=False))
        (staging / 'source_manifest.json').write_bytes(source_manifest_bytes)
        engine._atomic_json(staging / 'transfer_provenance.json', provenance)
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError('Derived destination became nonempty during staging')
        os.replace(staging, destination)
        return provenance
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--old-cache', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    from explore.ab_data import load_bundle
    mesh, scenes, region, data = load_bundle(args.data)
    result = transfer_cache(args.old_cache, mesh, scenes, data['allowed_vertex_ids'],
        yaml.safe_load(Path(args.config).read_text()), args.out, data_manifest=data)
    print(json.dumps({key: value for key, value in result.items() if key != 'points'}, indent=2))


if __name__ == '__main__':
    main()
