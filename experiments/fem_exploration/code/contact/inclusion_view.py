"""Stable input inclusion surface, advected by the actual P1 FEM field.

This is a visualization of the configured boundary, not a replacement for the
centroid-assigned material interface. The latter remains available separately.
"""
from __future__ import annotations

import numpy as np


def inclusion_surface(inclusions, data=None, latitude=12, longitude=24):
    vertices, faces = [], []
    for inc in inclusions:
        start = len(vertices)
        vertices.append(inc.center + np.array([0., 0., inc.radius]))
        for i in range(1, latitude):
            a = np.pi*i/latitude
            for j in range(longitude):
                b = 2*np.pi*j/longitude
                vertices.append(inc.center+inc.radius*np.array([np.sin(a)*np.cos(b), np.sin(a)*np.sin(b), np.cos(a)]))
        bottom = len(vertices)
        vertices.append(inc.center-np.array([0., 0., inc.radius]))
        for j in range(longitude):
            k = (j+1) % longitude
            faces.append((start, start+1+j, start+1+k))
            faces.append((bottom, bottom-longitude+k, bottom-longitude+j))
        for i in range(latitude-2):
            for j in range(longitude):
                a = start+1+i*longitude+j
                b = start+1+i*longitude+(j+1) % longitude
                faces.extend(((a, a+longitude, b), (b, a+longitude, b+longitude)))
    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    result = {"vertices_mm": (points*1000).tolist(), "faces": faces}
    if data is not None:
        result["u_mm"] = (interpolate_displacement(data, points)*1000).tolist()
    return result


def interpolate_displacement(data, points):
    """Piecewise affine interpolation in containing tetrahedra; no smoothing.

    Chunked point location bounds the temporary arrays in scikit-fem's finder.
    Outside points raise rather than borrowing motion from an unrelated node.
    """
    from skfem import MeshTet
    motion = data["displacement_m"]
    if not len(points):
        return np.empty((len(motion), 0, 3))
    mesh = MeshTet(data["vertices_m"].T, data["tetrahedra"].T)
    finder = mesh.element_finder()
    chunks = []
    for chunk in np.array_split(points, max(1, int(np.ceil(len(points)/32)))):
        cells = finder(*chunk.T)
        nodes = mesh.t[:, cells].T
        tetra = mesh.p.T[nodes]
        local = np.linalg.solve((tetra[:, 1:]-tetra[:, :1]).transpose(0, 2, 1), (chunk-tetra[:, 0])[..., None])[..., 0]
        weights = np.column_stack((1-local.sum(axis=1), local))
        chunks.append(np.einsum("fpkd,pk->fpd", motion[:, nodes], weights))
    return np.concatenate(chunks, axis=1)
