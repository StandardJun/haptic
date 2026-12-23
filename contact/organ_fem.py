"""FEM on A's closed organ shell, preserving original contact vertex IDs."""
from __future__ import annotations

import hashlib
import time
from dataclasses import replace

import numpy as np

from contact.fem import FEMTissue, _frame, _initial_probe_gap, _probe_footprint
from contact.organ_mesh import contains_point, refine_boundary, surface_distance, tetrahedralize, validate_closed_surface
from haptic.errors import InfeasibleContactError


_PROBE_MESH_RATIO = 0.15
_PROBE_DEPTH_RATIO = 0.10
_PROBE_SCALES = (1.0, 0.8, 0.6, 0.4)


class OrganFEMTissue(FEMTissue):
    """Fixed lower surface patch + small-strain axial spherical indentation.

    ``support_axis`` is a WORLD axis (0,1,2); its lower ``support_fraction``
    fraction of the bounding-box extent selects boundary facet centroids.
    This experimental support is not inferred from the CT or RGB image.
    """
    backend = "fem_organ"
    supported_element_orders = (1,)

    def __init__(self, coarse_size_m=.008, support_axis=2, support_fraction=.10, inclusion_divisions=4,
                 adaptive_probe=False, **kwargs):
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
        self.adaptive_probe = adaptive_probe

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

    def _contact_mesh_size(self, probe_radius_m):
        if probe_radius_m is None:
            return self.mesh_size_m, max(self.refinement_radius_m, 1.3 * self.probe_radius_m)
        scale = probe_radius_m / self.probe_radius_m
        return min(self.mesh_size_m, _PROBE_MESH_RATIO * probe_radius_m), max(
            scale * self.refinement_radius_m, 1.3 * probe_radius_m
        )

    def _volume_mesh(self, vertex, *, probe_radius_m=None, boundary=None):
        """Separate geometry generation so verification can hold a mesh fixed."""
        size, reach = self._contact_mesh_size(probe_radius_m)
        return tetrahedralize(self.mesh, self.mesh.vertices[vertex], size, reach,
                              self.coarse_size_m, self.max_dofs, self.scene.inclusions, boundary=boundary,
                              inclusion_divisions=self.inclusion_divisions)

    def _support_faces(self, vertices, faces):
        axial = vertices[:, self.support_axis]
        cutoff = axial.min() + self.support_fraction * np.ptp(axial)
        return axial[faces].mean(axis=1) <= cutoff

    def _check_probe_on_shell(self, boundary, vertex, radius):
        vertices, faces = boundary
        frame = _frame(self.mesh.normals[vertex])
        local = (frame.T @ (vertices - self.mesh.vertices[vertex]).T).T
        triangles = local[faces]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        facing = cross[:, 2] > .05 * np.linalg.norm(cross, axis=1)
        candidates = np.unique(faces[facing])
        xyz = local[candidates].T
        under = _probe_footprint(xyz, radius)
        _initial_probe_gap(xyz[:, under], radius, self.max_initial_overlap_m)
        fixed = np.unique(faces[self._support_faces(vertices, faces)])
        if np.intersect1d(candidates[under], fixed).size:
            raise InfeasibleContactError("Probe contact overlaps the fixed support; choose another vertex")

    def press(self, cmd, *, n_samples=None, on_sample=None):
        if not self.adaptive_probe:
            return super().press(cmd, n_samples=n_samples, on_sample=on_sample)
        self._validate_press(cmd)
        started = time.perf_counter()
        max_radius = min(self.probe_radius_m, self.mesh_size_m / _PROBE_MESH_RATIO)
        vertex = cmd.vertex_id
        for scale in _PROBE_SCALES:
            radius = max_radius * scale
            size, reach = self._contact_mesh_size(radius)
            boundary = refine_boundary(self.mesh.vertices, self.mesh.faces, self.mesh.vertices[vertex], size, reach)
            try:
                self._check_probe_on_shell(boundary, vertex, radius)
                system = self._prepare(vertex, probe_radius_m=radius, boundary=boundary)
            except InfeasibleContactError as exc:
                last_reason = str(exc)
                continue
            actual_command = replace(cmd, max_depth_m=min(cmd.max_depth_m, _PROBE_DEPTH_RATIO * radius))
            return self._press_prepared(actual_command, system, radius, started,
                                        n_samples=n_samples, on_sample=on_sample)
        raise InfeasibleContactError(last_reason)

    def _prepare(self, vertex, *, probe_radius_m=None, boundary=None):
        key = (self._geometry_key, vertex, probe_radius_m)
        if self._cache is not None and self._cache[0] == key:
            self.diagnostics["cache_hit"] = True
            return self._cache[1]
        from skfem import MeshTet
        start = time.perf_counter()
        p, n = self.mesh.vertices[vertex], self.mesh.normals[vertex]
        Q = _frame(n)
        mesh_options = {"probe_radius_m": probe_radius_m, "boundary": boundary} if boundary is not None else {}
        points, cells, original_map = self._volume_mesh(vertex, **mesh_options)
        meshed_at = time.perf_counter()
        m = MeshTet(Q.T @ (points-p[:, None]), cells)
        det = np.linalg.det((m.p[:, m.t[1:]]-m.p[:, m.t[0]][:, None, :]).transpose(2, 0, 1))
        if np.any(np.abs(det) < 1e-18):
            raise InfeasibleContactError("Volume mesh contains degenerate tetrahedra")
        boundary = m.boundary_facets()
        facets = m.facets[:, boundary]
        fixed_facets = boundary[self._support_faces(points.T, facets.T)]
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
        probe_options = {"probe_radius_m": probe_radius_m} if probe_radius_m is not None else {}
        system = self._assemble_system(m, points, Q, p, top_facets, fixed_facets, start, key, **probe_options)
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
        normal = system.frame[:, 2]
        self.last_solution.update(original_vertices_m=self.mesh.vertices.copy(), original_faces=self.mesh.faces.copy(),
                                  surface_to_volume_vertex=self._original_map.copy(),
                                  fixed_points_m=system.points_world[:, fixed_vertices].T,
                                  probe_origin_m=system.origin + system.initial_probe_backoff_m * normal,
                                  probe_normal=normal.copy())
