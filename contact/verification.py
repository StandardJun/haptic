"""Small deterministic mechanical fixtures, not additional organ priors."""

import numpy as np

from haptic.contracts import Scene, SurfaceMesh
from perception.mock import adjacency_from_faces


def flat_surface(size_m: float = 0.1, n: int = 5) -> SurfaceMesh:
    if size_m <= 0 or n < 3 or n % 2 != 1:
        raise ValueError("Use positive size_m and odd n >= 3")
    a = np.linspace(-size_m / 2, size_m / 2, n)
    x, y = np.meshgrid(a, a, indexing="xy")
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(n*n)))
    ids = np.arange(n*n).reshape(n, n)
    a, b, c, d = (ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(),
                  ids[1:, :-1].ravel(), ids[1:, 1:].ravel())
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c)))).astype(np.int64)
    normals = np.tile([0., 0., 1.], (n*n, 1))
    mesh = SurfaceMesh(f"fem_flat_{size_m:.6g}_{n}", vertices, faces, normals,
                       adjacency_from_faces(faces, n*n))
    mesh.validate()
    return mesh


def homogeneous_scene(mesh: SurfaceMesh, E_pa: float = 3000., scene_id: int = 0) -> Scene:
    logE = float(np.log10(E_pa))
    scene = Scene(scene_id, "liver", logE, [], np.zeros(mesh.n_vertices, dtype=bool),
                  np.full(mesh.n_vertices, logE), 0, mesh.mesh_id)
    scene.validate(mesh.n_vertices)
    return scene
