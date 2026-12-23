"""Offline A geometry adapter for registered, visible contact candidates.

This fixture uses a geometric target mask. It is neither learned RGB perception
nor an anatomical organ reconstruction, and has no lesion/scene truth input.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from perception.camera import PinholeCamera
from perception.demo_projection import make_occluder
from perception.projection import map_mask_to_mesh
from perception.raycast import render_scene


def build_geometric_contact_region(mesh, out_path, *, image_size=(160, 128), with_occluder=True):
    """Save an A-projected mask NPZ using the ORIGINAL mesh vertex IDs.

    ``image_size`` is (width, height). The target silhouette comes only from
    camera-visible mesh geometry, with an optional foreground occluding plate.
    No stiffness, abnormal mask, inclusion, or future observation is consulted.
    Return metadata; use explore.regions.load_contact_region to load the file.
    """
    mesh.validate()
    width, height = map(int, image_size)
    if width < 16 or height < 16:
        raise ValueError('Image dimensions must be at least 16 pixels')
    camera = PinholeCamera.look_at(
        np.array([.025, -.080, .070]), np.array([0., 0., -.004]),
        width=width, height=height, focal_px=1.05 * width)
    occluders = (make_occluder(camera),) if with_occluder else ()
    rendered = render_scene((mesh, *occluders), camera)
    mask = (rendered.geometry_id == 0).astype(float)
    region = map_mask_to_mesh(mesh, camera, mask, occluders=occluders,
                              threshold=.5, interpolation='nearest')
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, mesh_id=np.array(mesh.mesh_id),
        vertex_id=np.arange(mesh.n_vertices, dtype=np.int64),
        vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals,
        allowed_vertices=region.allowed_vertices, probability=region.probability,
        visible=region.visible, target_mask=mask, K=camera.K, T_cw=camera.T_cw)
    return dict(path=str(path), n_vertices=mesh.n_vertices,
        n_allowed=int(region.allowed_vertices.sum()), n_visible=int(region.visible.sum()),
        image_size=[width, height], with_occluder=bool(with_occluder),
        source='A geometry projection of visible silhouette; no learned RGB or lesion truth',
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
