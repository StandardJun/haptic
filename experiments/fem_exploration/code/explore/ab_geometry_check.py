"""Preflight B's discrete inclusion representation before any FEM PDE solve.

Acceptance depends only on physical mesh, inclusions and fixed FEM parameters.
Every sphere must contain at least one tetrahedral centroid at EVERY allowed
contact vertex, exactly as required by FEMTissue._assemble_system. No lesion is
removed, enlarged or moved, and neither predictions nor evaluation scores enter.
"""
from __future__ import annotations

import hashlib

import numpy as np

from contact.fem import FEMTissue, _focused_axis, _frame


def _mesh_signature(mesh):
    digest = hashlib.sha256(mesh.mesh_id.encode())
    for array in (mesh.vertices, mesh.faces, mesh.normals):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


class MaterialResolutionChecker:
    """Reuse candidate-specific world tetrahedral centroids across all scenes."""

    def __init__(self, mesh, allowed_vertex_ids, fem_params):
        mesh.validate()
        vertices = np.asarray(allowed_vertex_ids)
        if (vertices.ndim != 1 or vertices.dtype.kind not in 'iu' or not len(vertices)
                or len(np.unique(vertices)) != len(vertices)
                or np.any(vertices < 0) or np.any(vertices >= mesh.n_vertices)):
            raise ValueError('Allowed vertices must be unique original-mesh integer IDs')
        self.mesh = mesh
        self.vertex_ids = vertices.astype(np.int64)
        self.vertex_ids.flags.writeable = False
        self.tissue = FEMTissue(**dict(fem_params))
        self._signature = _mesh_signature(mesh)
        self._centroids = None

    def _build_geometry(self):
        """Same geometry operations and arithmetic order as B._prepare."""
        from skfem import MeshTet

        body = self.tissue
        result = {}
        for vertex_id in self.vertex_ids:
            p = self.mesh.vertices[vertex_id]
            frame = _frame(self.mesh.normals[vertex_id])
            h, radius = body.mesh_size_m, body.refinement_radius_m
            x = _focused_axis(*body.x_range, p[0], h, radius, body.growth)
            y = _focused_axis(*body.y_range, p[1], h, radius, body.growth)
            height_here = float(body.height(p[None, :2])[0] - body.base_z)
            depth = _focused_axis(0., height_here, 0., h, radius, body.growth)
            volume = MeshTet.init_tensor(x, y, depth / height_here)
            points = volume.p.copy()
            z_top = body.height(points[:2].T)
            points[2] = (1-points[2])*z_top + points[2]*body.base_z
            volume = MeshTet(frame.T @ (points-p[:, None]), volume.t)
            centers = points[:, volume.t].mean(axis=1).T
            centers.flags.writeable = False
            result[int(vertex_id)] = centers
        self._centroids = result

    def centroids(self, vertex_id):
        """Read-only geometry for parity audits; call check(scene) first."""
        if self._centroids is None:
            raise RuntimeError('Call check(scene) to validate the body before reading geometry')
        return self._centroids[int(vertex_id)]

    def check(self, scene):
        if _mesh_signature(self.mesh) != self._signature:
            raise ValueError('Physical surface changed after geometry checker initialization')
        # B validates SI/registration and strict sphere containment. It does not
        # assemble stiffness or solve the PDE in reset(). gt_* is only validated
        # as part of the unchanged Scene contract, never used for acceptance.
        self.tissue.reset(scene, self.mesh)
        if self._centroids is None:
            self._build_geometry()
        counts = np.empty((len(self.vertex_ids), len(scene.inclusions)), dtype=np.int64)
        for i, vertex_id in enumerate(self.vertex_ids):
            centers = self._centroids[int(vertex_id)]
            for j, inclusion in enumerate(scene.inclusions):
                # Exact B material assignment predicate, including <= boundary.
                counts[i, j] = np.count_nonzero(
                    np.sum((centers-inclusion.center)**2, axis=1) <= inclusion.radius**2)
        failed = np.any(counts == 0, axis=1)
        return dict(valid=not bool(failed.any()),
            min_count=int(counts.min()) if counts.size else None,
            min_counts=counts.min(axis=0).tolist() if counts.shape[1] else [],
            failed_vertex_ids=self.vertex_ids[failed].tolist(),
            vertex_ids=self.vertex_ids.tolist(), counts=counts.tolist())
