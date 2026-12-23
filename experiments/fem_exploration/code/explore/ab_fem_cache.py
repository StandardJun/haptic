"""Cache genuine deterministic B FEM curves for a fixed physical scene bank.

Each process owns one scene at a time. Every stored observation comes from an
actual ``Tissue.press`` and the configured Hertz estimator. Reusing that curve
across policies does not provide it to a policy before the corresponding query.
This module does not create a full-surface reference map or interpolate forces.

python -m explore.ab_fem_cache --data BUNDLE --out CACHE --config CONFIG --workers 4
"""
from __future__ import annotations

import os
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'VECLIB_MAXIMUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import platform
import socket
import tempfile
import time

import numpy as np
import yaml

from haptic import registry
from haptic.contracts import PressCommand


SCHEMA = 'haptic-ab-fem-cache-v1'
_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_PATHS = ('contact/fem.py', 'contact/mock.py', 'haptic/contracts.py',
                 'explore/ab_fem_cache.py')


class CacheMismatch(ValueError):
    """A cache cannot be reused for a different physical experiment."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _arrays_hash(named_arrays):
    digest = hashlib.sha256()
    for name, array in named_arrays:
        array = np.ascontiguousarray(array)
        digest.update(_json([name, array.dtype.str, list(array.shape)]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def mesh_fingerprint(mesh):
    """Include the original IDs/order, SI geometry and graph registration."""
    return _digest(dict(mesh_id=mesh.mesh_id, arrays=_arrays_hash([
        ('vertices', mesh.vertices), ('faces', mesh.faces), ('normals', mesh.normals),
        ('adjacency_data', mesh.adjacency.data),
        ('adjacency_indices', mesh.adjacency.indices),
        ('adjacency_indptr', mesh.adjacency.indptr)])))


def scene_fingerprint(scene):
    # GT is provenance only: it never enters Tissue.press through this engine.
    # B receives Scene under the existing contract and ignores its gt_* fields.
    return _digest(dict(scene_id=int(scene.scene_id), organ=scene.organ,
        seed=int(scene.seed), mesh_id=scene.mesh_id,
        background_logE=float(scene.background_logE),
        inclusions=[dict(center=np.asarray(inc.center).tolist(), radius=float(inc.radius),
                         logE=float(inc.logE)) for inc in scene.inclusions],
        gt=_arrays_hash([('gt_logE', scene.gt_logE), ('gt_abnormal', scene.gt_abnormal)])))


def _source_hashes():
    return {name: hashlib.sha256((_ROOT / name).read_bytes()).hexdigest()
            for name in _SOURCE_PATHS}


def normalize_config(config):
    """Reject silent spec typos; only physical/cache estimator settings matter."""
    config = config.get('base', config)
    normalized = {}
    for kind, expected in (('tissue', 'fem'), ('estimator', 'hertz_ls')):
        value = config[kind]
        spec = dict(name=value) if isinstance(value, str) else dict(value)
        if set(spec) - {'name', 'params'}:
            raise ValueError(f'{kind} parameters must be nested under params')
        if spec.get('name') != expected:
            raise ValueError(f'This physical cache requires {kind}={expected!r}')
        params = spec.get('params') or {}
        if not isinstance(params, dict):
            raise ValueError(f'{kind}.params must be a mapping')
        normalized[kind] = dict(name=expected, params=params)
    press = dict(config['press'])
    if set(press) != {'max_depth_m', 'max_force_N'}:
        raise ValueError('press requires exactly max_depth_m and max_force_N')
    normalized['press'] = {name: float(value) for name, value in press.items()}
    if not all(np.isfinite(value) and value > 0 for value in normalized['press'].values()):
        raise ValueError('Press limits must be finite and positive')
    # JSON conversion also rejects nonfinite physical parameters and objects.
    return json.loads(_json(normalized))


def _vertex_ids(allowed_vertex_ids, n_vertices):
    vertices = np.asarray(allowed_vertex_ids)
    if vertices.ndim != 1 or vertices.dtype.kind not in 'iu' or not len(vertices):
        raise ValueError('allowed_vertex_ids must be a nonempty integer vector')
    if len(np.unique(vertices)) != len(vertices) or np.any(vertices < 0) or np.any(vertices >= n_vertices):
        raise ValueError('Allowed vertex IDs must be unique and inside the original mesh')
    return vertices.astype(np.int64)


def make_manifest(mesh, scenes, allowed_vertex_ids, config, *, data_manifest=None):
    mesh.validate()
    vertices = _vertex_ids(allowed_vertex_ids, mesh.n_vertices)
    ids = [int(scene.scene_id) for scene in scenes]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Scene identities must be nonempty and unique')
    if any(scene_id < 0 for scene_id in ids):
        raise ValueError('Scene identities must be nonnegative')
    for scene in scenes:
        scene.validate(mesh.n_vertices)
        if scene.mesh_id != mesh.mesh_id:
            raise ValueError('Scene and mesh registration differ')
    normalized = normalize_config(config)
    # Check the configured implementations now, before any long generation.
    tissue = registry.build('tissue', normalized['tissue'])
    estimator = registry.build('estimator', normalized['estimator'])
    targets = {name: f'{value.__class__.__module__}:{value.__class__.__qualname__}'
               for name, value in [('tissue', tissue), ('estimator', estimator)]}
    if targets != {'tissue': 'contact.fem:FEMTissue',
                   'estimator': 'contact.mock:HertzLSEstimator'}:
        raise ValueError('Registry names must resolve to the verified B FEM/Hertz implementations')
    for scene in scenes:
        tissue.reset(scene, mesh)  # Geometry/material validation, without a solve.
    identity = dict(schema=SCHEMA, config=normalized,
        mesh_id=mesh.mesh_id, mesh_fingerprint=mesh_fingerprint(mesh),
        n_vertices=mesh.n_vertices, allowed_vertex_ids=vertices.tolist(),
        scene_ids=ids, scene_fingerprints={str(scene.scene_id): scene_fingerprint(scene) for scene in scenes},
        implementations=targets, source_sha256=_source_hashes(),
        environment=dict(python=platform.python_version(),
                         **{name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'scikit-fem')}))
    if data_manifest is not None:
        identity['data_manifest_sha256'] = _digest(data_manifest)
    return {**identity, 'fingerprint': _digest(identity)}


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix=f'.{path.name}.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix=f'.{path.name}.',
                                     suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


@contextmanager
def _writer_lock(out):
    """One writer; automatically recover only a same-host dead process lock."""
    path = out / '.writer.lock'
    owner = dict(pid=os.getpid(), host=socket.gethostname(), started_unix=time.time())
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        previous = json.loads(path.read_text())
        dead = False
        if previous.get('host') == owner['host']:
            try:
                os.kill(int(previous['pid']), 0)
            except ProcessLookupError:
                dead = True
            except PermissionError:
                pass
        if not dead:
            raise RuntimeError(f'Cache already has a writer: {previous}') from None
        path.unlink()
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(owner, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _point_identity(manifest, scene_id, vertex_id):
    return _digest([manifest['fingerprint'], manifest['scene_fingerprints'][str(scene_id)], int(vertex_id)])


def _read_point(path, expected, scene_id, vertex_id):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    if (str(arrays['fingerprint'].item()) != expected or
            int(arrays['scene_id']) != scene_id or int(arrays['vertex_id']) != vertex_id):
        raise CacheMismatch(f'Point fingerprint/identity mismatch: {path}')
    depths, forces = arrays['depth_m'], arrays['force_N']
    if (depths.ndim != 1 or depths.shape != forces.shape or len(depths) < 2 or
            not np.isfinite(depths).all() or not np.isfinite(forces).all() or
            not np.isfinite(float(arrays['logE_hat'])) or
            not np.isfinite(float(arrays['sd_logE'])) or float(arrays['sd_logE']) <= 0):
        raise CacheMismatch(f'Invalid stored observation/curve: {path}')
    return arrays


def _scene_job(payload):
    mesh, scene, manifest, out_string = payload
    out = Path(out_string)
    sid = int(scene.scene_id)
    cfg = manifest['config']
    new_solves = 0
    reused = 0
    started = time.perf_counter()
    points = []
    try:
        if _source_hashes() != manifest['source_sha256']:
            raise CacheMismatch('Physical/cache source changed during generation')
        if scene_fingerprint(scene) != manifest['scene_fingerprints'][str(sid)]:
            raise CacheMismatch('Scene changed after cache identity was frozen')
        if (out / f'scene_{sid}.npz').exists():
            saved = load_scene_cache(out, sid, expected_fingerprint=manifest['fingerprint'])
            metadata = json.loads(str(saved['metadata_json'].item()))
            return dict(scene_id=sid, n_points=len(saved['vertex_ids']), new_cold_solves=0,
                reused_points=len(saved['vertex_ids']), wall_seconds=time.perf_counter()-started,
                total_stored_solve_seconds=metadata['total_stored_solve_seconds'])
        tissue = registry.build('tissue', cfg['tissue'])
        estimator = registry.build('estimator', cfg['estimator'])
        tissue.reset(scene, mesh)
        for vertex_id in manifest['allowed_vertex_ids']:
            point_path = out / 'points' / f'scene_{sid}' / f'vertex_{vertex_id}.npz'
            fingerprint = _point_identity(manifest, sid, vertex_id)
            if point_path.exists():
                point = _read_point(point_path, fingerprint, sid, vertex_id)
                reused += 1
            else:
                command = PressCommand(sid, vertex_id, **cfg['press'])
                command.validate(mesh.n_vertices)
                result = tissue.press(command)
                result.validate()
                observation = estimator(result)
                observation.validate()
                if observation.vertex_id != vertex_id or not result.contact_ok:
                    raise RuntimeError('FEM/estimator returned an invalid contact identity/status')
                diagnostics = json.loads(_json(tissue.diagnostics))
                if result.backend != 'fem' or diagnostics.get('cache_hit') is not False:
                    raise RuntimeError('Each new candidate must be a genuine cold B FEM solve')
                point = dict(scene_id=np.array(sid, dtype=np.int64),
                    vertex_id=np.array(vertex_id, dtype=np.int64), fingerprint=np.array(fingerprint),
                    logE_hat=np.array(observation.logE_hat), sd_logE=np.array(observation.sd_logE),
                    depth_m=result.depth_m.copy(), force_N=result.force_N.copy(),
                    peak_force_N=np.array(result.peak_force_N), contact_ok=np.array(result.contact_ok),
                    force_limited=np.array(bool(diagnostics['force_limited'])),
                    probe_radius_m=np.array(result.probe_radius_m),
                    poisson_ratio=np.array(result.poisson_ratio), backend=np.array(result.backend),
                    diagnostics_json=np.array(_json(diagnostics)))
                _atomic_npz(point_path, **point)
                new_solves += 1
            points.append(point)
        if _source_hashes() != manifest['source_sha256']:
            raise CacheMismatch('Physical/cache source changed during generation')
        lengths = np.array([len(point['depth_m']) for point in points], dtype=np.int64)
        depths = np.full((len(points), int(lengths.max())), np.nan)
        forces = np.full_like(depths, np.nan)
        diagnostics = []
        for index, point in enumerate(points):
            depths[index, :lengths[index]] = point['depth_m']
            forces[index, :lengths[index]] = point['force_N']
            diagnostics.append(json.loads(str(point['diagnostics_json'].item())))
        metadata = dict(schema=SCHEMA, fingerprint=manifest['fingerprint'],
            scene_id=sid, scene_fingerprint=manifest['scene_fingerprints'][str(sid)],
            mesh_fingerprint=manifest['mesh_fingerprint'], n_points=len(points),
            vertex_ids=manifest['allowed_vertex_ids'], source_sha256=manifest['source_sha256'],
            config=cfg, diagnostics=diagnostics,
            total_stored_solve_seconds=sum(float(row['press_seconds']) for row in diagnostics),
            max_dofs=max(int(row['dofs']) for row in diagnostics),
            min_dofs=min(int(row['dofs']) for row in diagnostics),
            n_force_limited=sum(bool(row['force_limited']) for row in diagnostics))
        _atomic_npz(out / f'scene_{sid}.npz', scene_id=np.array(sid, dtype=np.int64),
            vertex_ids=np.asarray(manifest['allowed_vertex_ids'], dtype=np.int64),
            fingerprint=np.array(manifest['fingerprint']),
            scene_fingerprint=np.array(manifest['scene_fingerprints'][str(sid)]),
            curve_lengths=lengths, depth_m=depths, force_N=forces,
            metadata_json=np.array(_json(metadata)),
            **{key: np.asarray([point[key].item() for point in points]) for key in
               ('logE_hat', 'sd_logE', 'peak_force_N', 'contact_ok', 'force_limited',
                'probe_radius_m', 'poisson_ratio', 'backend')})
        _atomic_json(out / f'scene_{sid}.json', metadata)
        (out / 'failures' / f'scene_{sid}.json').unlink(missing_ok=True)
        return dict(scene_id=sid, n_points=len(points), new_cold_solves=new_solves,
            reused_points=reused, wall_seconds=time.perf_counter()-started,
            total_stored_solve_seconds=metadata['total_stored_solve_seconds'])
    except Exception as exc:
        _atomic_json(out / 'failures' / f'scene_{sid}.json',
            dict(scene_id=sid, fingerprint=manifest['fingerprint'], new_cold_solves=new_solves,
                 reused_points=reused, error_type=type(exc).__name__, error=str(exc)))
        raise


def load_scene_cache(cache_dir, scene_id, *, expected_fingerprint=None):
    """Read a complete validated observation bank; never fall back to fake data."""
    out = Path(cache_dir)
    manifest = json.loads((out / 'manifest.json').read_text())
    fingerprint = manifest['fingerprint']
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise CacheMismatch('Cache does not match the expected experiment fingerprint')
    sid = int(scene_id)
    with np.load(out / f'scene_{sid}.npz', allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    if (str(arrays['fingerprint'].item()) != fingerprint or int(arrays['scene_id']) != sid or
            str(arrays['scene_fingerprint'].item()) != manifest['scene_fingerprints'][str(sid)] or
            not np.array_equal(arrays['vertex_ids'], manifest['allowed_vertex_ids'])):
        raise CacheMismatch('Scene cache identity differs from its frozen manifest')
    n = len(arrays['vertex_ids'])
    if (arrays['logE_hat'].shape != (n,) or arrays['sd_logE'].shape != (n,) or
            not np.isfinite(arrays['logE_hat']).all() or not np.isfinite(arrays['sd_logE']).all() or
            np.any(arrays['sd_logE'] <= 0) or not arrays['contact_ok'].all()):
        raise CacheMismatch('Invalid completed observation bank')
    lengths = arrays['curve_lengths']
    if lengths.shape != (n,) or arrays['depth_m'].shape != arrays['force_N'].shape:
        raise CacheMismatch('Invalid padded force/depth curve shapes')
    for i, length in enumerate(lengths):
        if (length < 2 or length > arrays['depth_m'].shape[1] or
                not np.isfinite(arrays['depth_m'][i, :length]).all() or
                not np.isfinite(arrays['force_N'][i, :length]).all()):
            raise CacheMismatch('Missing or invalid actual FEM curve')
    return arrays


def validate_cache_manifest(mesh, scenes, allowed_vertex_ids, config, out_dir, *, data_manifest=None):
    """Validate full physical identity without creating files or computing FEM."""
    expected = make_manifest(mesh, list(scenes), allowed_vertex_ids, config, data_manifest=data_manifest)
    path = Path(out_dir) / 'manifest.json'
    if not path.exists() or json.loads(path.read_text()) != expected:
        raise CacheMismatch('Missing cache or different scene/mesh/config/source fingerprints')
    return expected


def build_cache(mesh, scenes, allowed_vertex_ids, config, out_dir, *, workers=1,
                scene_ids=None, data_manifest=None):
    """Generate requested scenes, while freezing identity over the full bundle."""
    scenes = list(scenes)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    manifest = make_manifest(mesh, scenes, allowed_vertex_ids, config, data_manifest=data_manifest)
    requested = manifest['scene_ids'] if scene_ids is None else list(map(int, scene_ids))
    if len(set(requested)) != len(requested) or not set(requested) <= set(manifest['scene_ids']):
        raise ValueError('Requested scene IDs must be unique and present in the bundle')
    out = Path(out_dir)
    if not requested:
        validate_cache_manifest(mesh, scenes, allowed_vertex_ids, config, out, data_manifest=data_manifest)
        return dict(schema=SCHEMA, fingerprint=manifest['fingerprint'], requested_scene_ids=[],
                    workers=workers, wall_seconds=0., new_cold_solves=0, reused_points=0,
                    completed_scenes=[], validation_only=True)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = []
    with _writer_lock(out):
        manifest_path = out / 'manifest.json'
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise CacheMismatch('Existing cache has different scene/mesh/config/source fingerprints; use a new output directory')
        elif any(out.glob('scene_*.npz')) or (out / 'points').exists():
            raise CacheMismatch('Refusing an existing unregistered cache with no immutable manifest')
        else:
            _atomic_json(manifest_path, manifest)
            (out / 'config.yaml').write_text(yaml.safe_dump(manifest['config'], sort_keys=False))
        selected = {int(scene.scene_id): scene for scene in scenes}
        jobs = [(mesh, selected[sid], manifest, str(out)) for sid in requested]
        if workers == 1:
            for payload in jobs:
                result = _scene_job(payload)
                results.append(result)
                print(_json(result), flush=True)
        else:
            # Spawn is explicit: no inherited mutable registry/dataset globals.
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(_scene_job, payload) for payload in jobs]
                try:
                    for future in as_completed(futures):
                        result = future.result()
                        results.append(result)
                        print(_json(result), flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
        summary = dict(schema=SCHEMA, fingerprint=manifest['fingerprint'],
            requested_scene_ids=requested, workers=workers, wall_seconds=time.perf_counter()-started,
            new_cold_solves=sum(row['new_cold_solves'] for row in results),
            reused_points=sum(row['reused_points'] for row in results),
            completed_scenes=sorted(results, key=lambda row: row['scene_id']))
        _atomic_json(out / 'summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--workers', default=1, type=int)
    parser.add_argument('--scene-ids', nargs='+', type=int, default=None)
    args = parser.parse_args(argv)
    from explore.ab_data import load_bundle
    mesh, scenes, region, data_manifest = load_bundle(args.data)
    allowed = _vertex_ids(data_manifest['allowed_vertex_ids'], mesh.n_vertices)
    region.validate_mesh(mesh)
    if not np.all(region.allowed_vertices[allowed]):
        raise ValueError('Candidate bank includes a vertex outside the registered A contact region')
    config = yaml.safe_load(args.config.read_text())
    summary = build_cache(mesh, scenes, allowed, config, args.out, workers=args.workers,
                          scene_ids=args.scene_ids, data_manifest=data_manifest)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
