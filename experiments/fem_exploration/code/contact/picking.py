"""Visible triangle picking and exact mapping back to A's original shell."""
from __future__ import annotations
import numpy as np


def pick_triangle(xy, projected, faces, clip_w=None):
    """Pick the frontmost triangle, returning world-space barycentric weights.

    projected contains screen x/y and normalized projection depth (smaller is
    closer, matching Matplotlib mplot3d). clip_w enables perspective correction.
    """
    tri = projected[faces]
    a, b, c = tri[:, 0, :2], tri[:, 1, :2], tri[:, 2, :2]
    ab, ac, ap = b-a, c-a, np.asarray(xy)-a
    det = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
    valid = np.abs(det) > 1e-10
    safe = np.where(valid, det, 1.)
    u = (ap[:, 0]*ac[:, 1]-ap[:, 1]*ac[:, 0])/safe
    v = (ab[:, 0]*ap[:, 1]-ab[:, 1]*ap[:, 0])/safe
    weights = np.column_stack((1-u-v, u, v))
    valid &= np.all(weights >= -1e-8, axis=1)
    valid &= np.all(np.isfinite(tri), axis=(1, 2))
    if clip_w is not None:
        valid &= np.all(clip_w[faces] > 0, axis=1)
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return None
    depth = np.sum(weights[candidates]*tri[candidates, :, 2], axis=1)
    face = int(candidates[np.argmin(depth)])
    bary = weights[face]
    if clip_w is not None:
        bary = bary/clip_w[faces[face]]
        bary /= bary.sum()
    return face, bary


def original_vertex(point, vertices, faces):
    """Snap within the ORIGINAL containing triangle, never across a thin fold."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    ab, ac, ap = b-a, c-a, point-a
    aa, bb, cc = (np.einsum("ij,ij->i", x, y) for x, y in ((ab, ab), (ab, ac), (ac, ac)))
    d, e = np.einsum("ij,ij->i", ap, ab), np.einsum("ij,ij->i", ap, ac)
    denominator = aa*cc-bb*bb
    u, v = (cc*d-bb*e)/denominator, (aa*e-bb*d)/denominator
    projection = a+u[:, None]*ab+v[:, None]*ac
    distance = np.linalg.norm(projection-point, axis=1)
    within = (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7)
    eligible = np.flatnonzero(within & (distance < 1e-9))
    if not len(eligible):
        raise ValueError("Clicked FEM boundary cannot be registered to the original shell")
    face = int(eligible[np.argmin(distance[eligible])])
    ids = faces[face]
    distances = np.linalg.norm(vertices[ids]-point, axis=1)
    chosen = int(np.argmin(distances))
    return int(ids[chosen]), float(distances[chosen])
