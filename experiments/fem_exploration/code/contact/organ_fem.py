"""FEM on A's closed organ shell, preserving original contact vertex IDs."""
from __future__ import annotations

import hashlib
import time
import numpy as np

from contact.fem import FEMTissue, _frame
from contact.organ_mesh import contains_point, surface_distance, tetrahedralize, validate_closed_surface


class OrganFEMTissue(FEMTissue):
    """Fixed lower surface patch + small-strain axial spherical indentation.

    ``support_axis`` is a WORLD axis (0,1,2); its lower ``support_fraction``
    fraction of the bounding-box extent selects boundary facet centroids.
    This experimental support is not inferred from the CT or RGB image.
    """
    backend = "fem_organ"
    supported_element_orders = (1,)

    def __init__(self, coarse_size_m=.008, support_axis=2, support_fraction=.10, inclusion_divisions=4, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(coarse_size_m) or coarse_size_m < self.mesh_size_m:
            raise ValueError("coarse_size_m must be finite and >= mesh_size_m")
        if support_axis not in (0, 1, 2) or not 0 < support_fraction < .5:
            raise ValueError("Use support_axis 0/1/2 and 0 < support_fraction < 0.5")
        if self.element_order not in self.supported_element_orders:
            raise ValueError("Imported organ backend currently supports P1 tetrahedra only")
        if isinstance(inclusion_divisions, bool) or int(inclusion_divisions) != inclusion_divisions or not 2 <= inclusion_divisions <= 12:
            raise ValueError("inclusion_divisions must be an integer from 2 to 12")
        self.inclusion_divisions = int(inclusion_divisions)
        self.coarse_size_m = float(coarse_size_m)
        self.support_axis, self.support_fraction = int(support_axis), float(support_fraction)

    def reset(self, scene, mesh):
        validate_closed_surface(mesh)
        scene.validate(mesh.n_vertices)
        if scene.mesh_id != mesh.mesh_id:
            raise ValueError("Scene and organ surface mesh_id do not match")
        for inc in scene.inclusions:
            if not contains_point(mesh, inc.center) or surface_distance(mesh, inc.center) <= inc.radius:
                raise ValueError("Inclusion sphere is not strictly contained in the organ; regenerate the scene")
        self.scene, self.mesh = scene, mesh
        self.background_E = float(10**scene.background_logE)
        digest = hashlib.blake2b(digest_size=16)
        for array in (mesh.vertices, mesh.faces, mesh.normals):
            digest.update(array.tobytes())
        for inc in scene.inclusions:
            digest.update(np.r_[inc.center, inc.radius, inc.logE-scene.background_logE].tobytes())
        self._geometry_key = digest.hexdigest()
        self.last_solution = None

    def _volume_mesh(self, vertex):
        """Separate geometry generation so verification can hold a mesh fixed."""
        return tetrahedralize(self.mesh, self.mesh.vertices[vertex], self.mesh_size_m,
                              max(self.refinement_radius_m, self.probe_radius_m*1.3),
                              self.coarse_size_m, self.max_dofs, self.scene.inclusions,
                              inclusion_divisions=self.inclusion_divisions)

    def _prepare(self, vertex):
        key = (self._geometry_key, vertex)
        if self._cache is not None and self._cache[0] == key:
            self.diagnostics["cache_hit"] = True
            return self._cache[1]
        from skfem import MeshTet
        start = time.perf_counter()
        p, n = self.mesh.vertices[vertex], self.mesh.normals[vertex]
        Q = _frame(n)
        points, cells, original_map = self._volume_mesh(vertex)
        meshed_at = time.perf_counter()
        m = MeshTet(Q.T @ (points-p[:, None]), cells)
        det = np.linalg.det((m.p[:, m.t[1:]]-m.p[:, m.t[0]][:, None, :]).transpose(2, 0, 1))
        if np.any(np.abs(det) < 1e-18):
            raise ValueError("Volume mesh contains degenerate tetrahedra")
        boundary = m.boundary_facets()
        facets = m.facets[:, boundary]
        world_centers = points[:, facets].mean(axis=1)
        lower = points[self.support_axis].min()
        cutoff = lower+self.support_fraction*np.ptp(points[self.support_axis])
        fixed_facets = boundary[world_centers[self.support_axis] <= cutoff]
        if not len(fixed_facets):
            raise ValueError("Fixed support patch is empty; increase support_fraction")
        # Orient each boundary normal away from its only neighboring tetrahedron.
        tri = m.p[:, facets].transpose(2, 1, 0)
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        owners = m.f2t[0, boundary]
        center_to_face = tri.mean(axis=1)-m.p[:, m.t[:, owners]].mean(axis=1).T
        cross *= np.where(np.einsum("ij,ij->i", cross, center_to_face) >= 0, 1, -1)[:, None]
        facing = cross[:, 2] > .05*np.linalg.norm(cross, axis=1)
        top_facets = boundary[facing]
        system = self._assemble_system(m, points, Q, p, top_facets, fixed_facets, start, key)
        self._original_map = original_map
        self.diagnostics.update(meshing_seconds=meshed_at-start, original_vertices=self.mesh.n_vertices,
                                vertex_id=int(vertex), support_axis=self.support_axis,
                                support_fraction=self.support_fraction, support_facets=len(fixed_facets),
                                surface_mapping_max_error_m=float(np.linalg.norm(points[:, original_map].T-self.mesh.vertices, axis=1).max()),
                                volume_m3=float(np.abs(det).sum()/6),
                                min_tetrahedron_volume_m3=float(np.abs(det).min()/6))
        return system

    def _snapshot(self, system, pressure, gaps):
        super()._snapshot(system, pressure, gaps)
        fixed_vertices = np.flatnonzero(np.all(np.isin(system.basis.nodal_dofs, system.fixed), axis=0))
        self.last_solution.update(original_vertices_m=self.mesh.vertices.copy(), original_faces=self.mesh.faces.copy(),
                                  surface_to_volume_vertex=self._original_map.copy(),
                                  fixed_points_m=system.points_world[:, fixed_vertices].T,
                                  probe_origin_m=system.origin.copy(), probe_normal=system.frame[:, 2].copy())
