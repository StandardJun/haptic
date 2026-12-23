"""Small CPU triangle renderer for geometric checks, using only NumPy.

Intersections are two-sided. The image and arbitrary subpixel queries use the
same pinhole camera. Depth is optical camera Z [m], never Euclidean ray length.
This is a deterministic geometry fixture, not a realistic laparoscopic renderer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haptic.contracts import SurfaceMesh
from perception.camera import PinholeCamera


@dataclass
class RaycastResult:
    depth_m: np.ndarray  # inf = no surface
    geometry_id: np.ndarray  # index in meshes; -1 = background
    face_id: np.ndarray  # face index within that mesh; -1 = background


def _intersect(directions, triangle):
    """Moller-Trumbore intersections, ray origin (0,0,0) in camera space."""
    a, b, c = triangle
    e1, e2 = b - a, c - a
    p = np.cross(directions, e2)
    det = p @ e1
    scale = np.linalg.norm(e1) * np.linalg.norm(e2) * np.linalg.norm(directions, axis=1)
    nonparallel = np.abs(det) > 1e-12 * scale
    inv_det = np.divide(1.0, det, out=np.zeros_like(det), where=nonparallel)
    u = (p @ -a) * inv_det
    q = np.cross(-a, e1)
    v = (directions @ q) * inv_det
    depth = float(e2 @ q) * inv_det
    hit = nonparallel & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (depth > 1e-8)
    return np.where(hit, depth, np.inf)


def _triangles(meshes, camera):
    for geometry_id, mesh in enumerate(meshes):
        mesh.validate()
        triangles = camera.to_camera(mesh.vertices)[mesh.faces]
        for face_id, triangle in enumerate(triangles):
            if np.all(triangle[:, 2] <= 1e-8):
                continue
            yield geometry_id, face_id, triangle


def _bounds(triangle, camera):
    if np.any(triangle[:, 2] <= 1e-8):
        return None  # Near-plane crossing: intersect rays without a projected bbox.
    q = triangle @ camera.K.T
    uv = q[:, :2] / q[:, 2:3]
    return uv.min(axis=0) - 1e-7, uv.max(axis=0) + 1e-7


def cast_pixels(meshes: tuple[SurfaceMesh, ...] | list[SurfaceMesh], camera: PinholeCamera, uv) -> RaycastResult:
    """First hit at arbitrary pixel centres, including subpixel vertex projections."""
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("uv must be finite (N,2)")
    directions = camera.ray_directions(uv)
    depth = np.full(len(uv), np.inf)
    geometry = np.full(len(uv), -1, dtype=np.int64)
    faces = np.full(len(uv), -1, dtype=np.int64)
    for geometry_id, face_id, triangle in _triangles(meshes, camera):
        bounds = _bounds(triangle, camera)
        take = np.arange(len(uv)) if bounds is None else np.flatnonzero(np.all((uv >= bounds[0]) & (uv <= bounds[1]), axis=1))
        if not len(take):
            continue
        candidate = _intersect(directions[take], triangle)
        closer = candidate < depth[take]
        hit = take[closer]
        depth[hit], geometry[hit], faces[hit] = candidate[closer], geometry_id, face_id
    return RaycastResult(depth, geometry, faces)


def render_scene(meshes: tuple[SurfaceMesh, ...] | list[SurfaceMesh], camera: PinholeCamera) -> RaycastResult:
    """Depth/geometry-ID image. Triangle bboxes avoid a full ray x face matrix."""
    depth = np.full((camera.height, camera.width), np.inf)
    geometry = np.full(depth.shape, -1, dtype=np.int64)
    faces = np.full(depth.shape, -1, dtype=np.int64)
    for geometry_id, face_id, triangle in _triangles(meshes, camera):
        bounds = _bounds(triangle, camera)
        if bounds is None:
            x0, y0, x1, y1 = 0, 0, camera.width - 1, camera.height - 1
        else:
            lo, hi = bounds
            x0, y0 = max(0, int(np.ceil(lo[0]))), max(0, int(np.ceil(lo[1])))
            x1, y1 = min(camera.width - 1, int(np.floor(hi[0]))), min(camera.height - 1, int(np.floor(hi[1])))
        if x0 > x1 or y0 > y1:
            continue
        u, v = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        candidate = _intersect(camera.ray_directions(np.column_stack([u.ravel(), v.ravel()])), triangle).reshape(u.shape)
        old = depth[y0:y1 + 1, x0:x1 + 1]
        closer = candidate < old
        old[closer] = candidate[closer]
        geometry[y0:y1 + 1, x0:x1 + 1][closer] = geometry_id
        faces[y0:y1 + 1, x0:x1 + 1][closer] = face_id
    return RaycastResult(depth, geometry, faces)
