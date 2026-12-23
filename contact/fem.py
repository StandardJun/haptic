"""CPU 3-D linear-elastic FEM with unilateral, linearized sphere contact.

The contact force is computed from the assembled elastic body, not from Hertz's
law.  Hertz is used only by the separate estimator and verification script.

Initial geometry support: a rectangular height-field surface, closed by free
sides and a fixed planar base.  Arbitrary closed organ meshes are not supported.
Contact normals are frozen along the probe axis (small-displacement contact).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from scipy.sparse.linalg import splu

from haptic.contracts import PressCommand, PressResult, Scene, SurfaceMesh
from haptic.errors import InfeasibleContactError


@dataclass
class _System:
    basis: object
    points_world: np.ndarray
    cells: np.ndarray
    frame: np.ndarray
    origin: np.ndarray
    stiffness: object
    factor: object
    free: np.ndarray
    fixed: np.ndarray
    contact_dofs: np.ndarray
    contact_free: np.ndarray
    contact_points: np.ndarray
    gap0: np.ndarray
    compliance: np.ndarray
    chol: np.ndarray
    element_ratios: np.ndarray
    setup_seconds: float
    initial_probe_backoff_m: float


def _focused_axis(lo: float, hi: float, focus: float, h: float, radius: float,
                  growth: float) -> np.ndarray:
    """Fine near the probe; geometrically graded towards the boundaries."""
    def side(end: float, sign: float) -> list[float]:
        distance, step, values = 0.0, h, []
        extent = abs(end - focus)
        while distance < extent:
            distance = min(distance + step, extent)
            # 뺄셈 오차로 focus ± extent가 몸체 밖으로 1 ULP 벗어나거나 경계에 겹친 조각이 생길 수 있어
            # 끝점은 계산하지 않고 그대로 쓴다(FEM 실험본 experiments/fem_exploration 에서 가져옴).
            values.append(end if distance == extent else focus + sign * distance)
            if distance >= radius:
                step *= growth
        return values
    return np.unique(np.asarray([lo, *side(lo, -1)[::-1], focus,
                                 *side(hi, 1), hi], dtype=float))


def _checkerboard_tensor(x, y, z, focus):
    """Conforming five-tet cells with face diagonals joined at even-parity vertices."""
    grid = np.arange(len(x) * len(y) * len(z)).reshape(len(x), len(y), len(z))
    origins = np.indices((len(x) - 1, len(y) - 1, len(z) - 1)).reshape(3, -1)
    offsets = np.indices((2, 2, 2)).reshape(3, -1)
    corners = grid[tuple(origins[:, :, None] + offsets[:, None, :])]
    # Anchor parity to the probe; coordinate reflections preserve parity relative to it.
    phase = np.searchsorted(x, focus[0]) + np.searchsorted(y, focus[1])
    parity = (origins.sum(axis=0) - phase) % 2
    # One central tetrahedron and four corner tetrahedra; flip z for odd cells.
    even = np.array([[0, 3, 5, 6], [1, 0, 3, 5], [2, 0, 3, 6], [4, 0, 5, 6], [7, 3, 5, 6]])
    splits = np.stack((even, even ^ 1))
    tetrahedra = np.ascontiguousarray(np.take_along_axis(corners[:, None, :], splits[parity], axis=2).reshape(-1, 4).T)
    points = np.asarray(np.meshgrid(x, y, z, indexing="ij")).reshape(3, -1)
    return points, tetrahedra


def _frame(normal: np.ndarray) -> np.ndarray:
    n = normal / np.linalg.norm(normal)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(n @ ref) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    t = ref - (ref @ n) * n
    t /= np.linalg.norm(t)
    return np.column_stack((t, np.cross(n, t), n))


def _probe_footprint(xyz, radius):
    return np.sum(xyz[:2]**2, axis=0) < radius**2 * (1 - 1e-12)


def _initial_probe_gap(xyz, radius, max_initial_overlap_m=None):
    if not xyz.shape[1]:
        raise InfeasibleContactError("No FEM node under the probe")
    radial_squared = np.sum(xyz[:2]**2, axis=0)
    gap = radius - np.sqrt(radius**2 - radial_squared) - xyz[2]
    backoff = max(0., -float(gap.min()))
    limit = 1e-9 if max_initial_overlap_m is None else max_initial_overlap_m
    if backoff > limit:
        raise InfeasibleContactError("Probe intersects the undeformed surface at zero indentation")
    if max_initial_overlap_m is None:
        return gap, 0.
    # Retract the probe along its axis until the closest contact node just touches.
    return gap + backoff, backoff


class FEMTissue:
    """Tissue.reset/press backend; forces [N], geometry [m], material E [Pa].

    ``thickness_m`` is the distance from the highest surface point to the base.
    Element material is assigned from each tetrahedron's centroid; overlapping
    spherical inclusions use the largest E, matching the scene convention.

    A surface-compliance matrix is built once per contact location.  Its bound-
    constrained quadratic problem is solved by an active-set NNLS algorithm at
    each depth.  This enforces compression-only contact without a penalty spring.
    The stiffness is normalized by background E; exact linear-elastic scaling
    lets the same system be reused for otherwise identical homogeneous scenes.
    """

    backend = "fem"

    def __init__(self, thickness_m: float = 0.04, probe_radius_m: float = 0.005,
                 poisson_ratio: float = 0.45, mesh_size_m: float = 0.0005,
                 refinement_radius_m: float = 0.003, growth: float = 1.5,
                 n_samples: int = 9, element_order: int = 1,
                 max_dofs: int = 180_000, seed: int = 0, max_initial_overlap_m: float | None = None,
                 fixed_support: str = "base", tetrahedralization: str = "tensor"):
        vals = (thickness_m, probe_radius_m, mesh_size_m, refinement_radius_m)
        if not all(np.isfinite(x) and x > 0 for x in vals):
            raise ValueError("FEM lengths must be finite and positive")
        if not 0 <= poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be in [0, 0.5)")
        if not 1 < growth <= 2 or n_samples < 2 or element_order not in (1, 2):
            raise ValueError("Require 1 < growth <= 2, n_samples >= 2 and order 1 or 2")
        if max_initial_overlap_m is not None and (not np.isfinite(max_initial_overlap_m) or max_initial_overlap_m < 0):
            raise ValueError("max_initial_overlap_m must be finite and nonnegative")
        if fixed_support not in ("base", "sides"):
            raise ValueError("fixed_support must be base or sides")
        if tetrahedralization not in ("tensor", "checkerboard"):
            raise ValueError("tetrahedralization must be tensor or checkerboard")
        self.thickness_m = float(thickness_m)
        self.probe_radius_m = float(probe_radius_m)
        self.poisson_ratio = float(poisson_ratio)
        self.mesh_size_m = float(mesh_size_m)
        self.refinement_radius_m = float(refinement_radius_m)
        self.growth = float(growth)
        self.n_samples = int(n_samples)
        self.element_order = int(element_order)
        self.max_dofs = int(max_dofs)
        self.max_initial_overlap_m = max_initial_overlap_m
        self.fixed_support = fixed_support
        self.tetrahedralization = tetrahedralization
        self.seed = seed  # deterministic backend; accepted by the existing registry
        self.scene: Scene | None = None
        self._cache: tuple[tuple, _System] | None = None
        self.last_solution: dict | None = None
        self.diagnostics: dict = {}

    def reset(self, scene: Scene, mesh: SurfaceMesh) -> None:
        mesh.validate()
        scene.validate(mesh.n_vertices)
        if scene.mesh_id != mesh.mesh_id:
            raise ValueError("Scene and surface mesh_id do not match")
        x, y = np.unique(mesh.vertices[:, 0]), np.unique(mesh.vertices[:, 1])
        if len(x) * len(y) != mesh.n_vertices or len(x) < 2 or len(y) < 2:
            raise ValueError("Initial FEM backend requires a rectangular height-field mesh")
        ix, iy = np.searchsorted(x, mesh.vertices[:, 0]), np.searchsorted(y, mesh.vertices[:, 1])
        if len(np.unique(ix * len(y) + iy)) != mesh.n_vertices:
            raise ValueError("Surface must have exactly one height per (x, y)")
        if np.any(mesh.normals[:, 2] <= 0):
            raise ValueError("Height-field normals must point upwards")
        z = np.empty((len(x), len(y)))
        z[ix, iy] = mesh.vertices[:, 2]
        base = float(z.max() - self.thickness_m)
        if np.any(z <= base):
            raise ValueError("Some surface points are at or below the base")
        self.height = RegularGridInterpolator((x, y), z, bounds_error=True)
        self.x_range, self.y_range = (x[0], x[-1]), (y[0], y[-1])
        self.base_z = base
        self.scene, self.mesh = scene, mesh
        self.background_E = float(10.0 ** scene.background_logE)
        # Strictly internal inclusions.  Do not silently clip or relocate lesions.
        for inc in scene.inclusions:
            c, r = inc.center, inc.radius
            if (c[0] - r < x[0] or c[0] + r > x[-1] or
                    c[1] - r < y[0] or c[1] + r > y[-1] or c[2] - r <= base):
                raise ValueError("Inclusion is not contained in the FEM body; regenerate the scene")
            # Sample the sphere upper hemisphere against the height field.
            a = np.linspace(-r, r, 17)
            xx, yy = np.meshgrid(a, a, indexing="ij")
            inside = xx**2 + yy**2 <= r**2
            xy = np.column_stack((c[0] + xx[inside], c[1] + yy[inside]))
            top = c[2] + np.sqrt(np.maximum(r*r - xx[inside]**2 - yy[inside]**2, 0))
            if np.any(top >= self.height(xy)):
                raise ValueError("Inclusion intersects the top surface; regenerate the scene")
        digest = hashlib.blake2b(digest_size=16)
        digest.update(mesh.vertices.tobytes())
        digest.update(mesh.faces.tobytes())
        digest.update(mesh.normals.tobytes())
        for inc in scene.inclusions:
            digest.update(np.r_[inc.center, inc.radius,
                                inc.logE - scene.background_logE].tobytes())
        self._geometry_key = digest.hexdigest()
        self.last_solution = None

    def _prepare(self, vertex: int) -> _System:
        key = (self._geometry_key, self.fixed_support, self.tetrahedralization, vertex)
        if self._cache is not None and self._cache[0] == key:
            self.diagnostics["cache_hit"] = True
            return self._cache[1]
        try:
            from skfem import Basis, ElementTetP1, ElementTetP2, ElementVector, MeshTet, asm
            from skfem.models.elasticity import lame_parameters, linear_elasticity
        except ImportError as exc:
            raise ImportError("Install contact/requirements-fem.txt in conda haptic") from exc
        start = time.perf_counter()
        p = self.mesh.vertices[vertex]
        Q = _frame(self.mesh.normals[vertex])
        h, r = self.mesh_size_m, self.refinement_radius_m
        x = _focused_axis(*self.x_range, p[0], h, r, self.growth)
        y = _focused_axis(*self.y_range, p[1], h, r, self.growth)
        height_here = float(self.height(p[None, :2])[0] - self.base_z)
        depth = _focused_axis(0.0, height_here, 0.0, h, r, self.growth)
        if self.tetrahedralization == "checkerboard":
            points, cells = _checkerboard_tensor(x, y, depth / height_here, p[:2])
        else:
            tensor = MeshTet.init_tensor(x, y, depth / height_here)
            points, cells = tensor.p.copy(), tensor.t
        at_top, at_base = np.isclose(points[2], 0), np.isclose(points[2], 1)
        z_top = self.height(points[:2].T)
        points[2] = (1 - points[2]) * z_top + points[2] * self.base_z
        local = Q.T @ (points - p[:, None])
        m = MeshTet(local, cells)
        boundary = m.boundary_facets()
        facet_nodes = m.facets[:, boundary]
        top_facets = boundary[np.all(at_top[facet_nodes], axis=0)]
        if self.fixed_support == "sides":
            x_face, y_face = points[:2, facet_nodes]
            fixed = (np.all(x_face == x[0], axis=0) | np.all(x_face == x[-1], axis=0)
                     | np.all(y_face == y[0], axis=0) | np.all(y_face == y[-1], axis=0))
        else:
            fixed = np.all(at_base[facet_nodes], axis=0)
        return self._assemble_system(m, points, Q, p, top_facets, boundary[fixed], start, key)

    def _contact_candidates(self, basis, dofs, xyz):
        """Default: every facing surface DOF under the probe; study hook only."""
        return dofs, xyz

    def _assemble_system(self, m, points, Q, p, top_facets, fixed_facets, start, key, *, probe_radius_m=None):
        """Shared elasticity/contact solve for structured and imported bodies."""
        from skfem import Basis, ElementTetP1, ElementTetP2, ElementVector, asm
        from skfem.models.elasticity import lame_parameters, linear_elasticity

        element = ElementTetP1() if self.element_order == 1 else ElementTetP2()
        # Affine P1 tetrahedra have constant strain and cellwise-constant E:
        # one integration point is exact (not reduced-integration softening).
        # P2 strain products are quadratic and require degree-two quadrature.
        basis = Basis(m, ElementVector(element), intorder=1 if self.element_order == 1 else 2)
        if basis.N > self.max_dofs:
            raise ValueError(f"FEM has {basis.N} DOFs, exceeding max_dofs={self.max_dofs}")
        centers = points[:, m.t].mean(axis=1).T
        ratios = np.ones(m.nelements)
        for inc in self.scene.inclusions:
            hit = np.sum((centers - inc.center)**2, axis=1) <= inc.radius**2
            if not hit.any():
                raise ValueError("Mesh does not resolve an inclusion; refine before using this scene")
            ratios[hit] = np.maximum(ratios[hit], 10.0 ** (inc.logE - self.scene.background_logE))
        lam, mu = lame_parameters(ratios[:, None], self.poisson_ratio)
        K = asm(linear_elasticity(lam, mu), basis).tocsc()
        assembled_at = time.perf_counter()
        fixed = basis.get_dofs(facets=fixed_facets).all()
        free = np.setdiff1d(np.arange(basis.N), fixed)
        z_dofs = basis.split_indices()[2]
        top_z = np.intersect1d(basis.get_dofs(facets=top_facets).all(), z_dofs)
        xyz = basis.doflocs[:, top_z]
        radius = self.probe_radius_m if probe_radius_m is None else probe_radius_m
        chosen = _probe_footprint(xyz, radius)
        contact_dofs, xyz = top_z[chosen], xyz[:, chosen]
        contact_dofs, xyz = self._contact_candidates(basis, contact_dofs, xyz)
        gap0, backoff = _initial_probe_gap(xyz, radius, self.max_initial_overlap_m)
        inverse = np.full(basis.N, -1, dtype=int)
        inverse[free] = np.arange(len(free))
        contact_free = inverse[contact_dofs]
        if np.any(contact_free < 0):
            raise InfeasibleContactError("Probe contact overlaps the fixed support; choose another vertex")
        # Symmetric minimum-degree ordering substantially reduces 3-D fill-in.
        # The constrained elasticity matrix is SPD; no numerical force correction.
        factor = splu(K[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A",
                      diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        factored_at = time.perf_counter()
        # Build compliance in small blocks, avoiding a huge dense inverse.
        count = len(contact_dofs)
        G = np.empty((count, count))
        for lo in range(0, count, 16):
            hi = min(lo + 16, count)
            rhs = np.zeros((len(free), hi - lo))
            rhs[contact_free[lo:hi], np.arange(hi - lo)] = 1.0
            G[:, lo:hi] = factor.solve(rhs)[contact_free]
        G = 0.5 * (G + G.T)
        L = cholesky(G, lower=True)
        sys = _System(basis, points, m.t.copy(), Q, p.copy(), K, factor, free, fixed,
                      contact_dofs, contact_free, xyz, gap0, G, L, ratios,
                      time.perf_counter() - start, backoff)
        self._cache = (key, sys)  # one location, bounded memory
        self.diagnostics = {"cache_hit": False, "setup_seconds": sys.setup_seconds,
                            "dofs": int(basis.N), "elements": int(m.nelements),
                            "candidate_nodes": int(count), "element_order": self.element_order,
                            "assembly_seconds": assembled_at - start,
                            "factor_seconds": factored_at - assembled_at,
                            "compliance_seconds": time.perf_counter() - factored_at}
        return sys

    def _solve_depth(self, sys: _System, depth: float) -> tuple[float, np.ndarray, np.ndarray]:
        gap = sys.gap0 - depth
        if depth == 0:
            pressure = np.zeros(len(gap))
        else:
            # min_{lambda >= 0} 1/2 lambda^T G lambda + gap^T lambda.
            # Cholesky transforms this exactly into an active-set NNLS problem.
            target = -solve_triangular(sys.chol, gap, lower=True)
            pressure, _ = nnls(sys.chol.T, target, maxiter=max(100, 10 * len(gap)))
        remaining_gap = gap + sys.compliance @ pressure
        tol = max(1e-10, self.mesh_size_m * 1e-6)
        active = pressure > max(float(pressure.max()) * 1e-8, 1e-18)
        if remaining_gap.min() < -tol or (active.any() and np.max(np.abs(remaining_gap[active])) > tol):
            raise RuntimeError("Contact complementarity did not converge")
        return float(pressure.sum() * self.background_E), pressure, remaining_gap

    def _snapshot(self, sys: _System, pressure: np.ndarray, gaps: np.ndarray) -> None:
        rhs = np.zeros(len(sys.free))
        rhs[sys.contact_free] = -pressure
        u = np.zeros(sys.basis.N)
        u[sys.free] = sys.factor.solve(rhs)
        reactions = np.asarray(sys.stiffness @ u).ravel() * self.background_E
        z = sys.basis.split_indices()[2]
        support = float(reactions[np.intersect1d(z, sys.fixed)].sum())
        applied = float(pressure.sum() * self.background_E)
        if abs(support - applied) > max(1e-9, applied * 1e-6):
            raise RuntimeError("FEM support reaction does not balance contact force")
        self.last_solution = {
            "vertices_m": sys.points_world.T.copy(), "tetrahedra": sys.cells.T.copy(),
            "displacement_m": (sys.frame @ u[sys.basis.nodal_dofs]).T,
            "element_E_Pa": sys.element_ratios * self.background_E,
            "contact_points_m": (sys.frame @ sys.contact_points + sys.origin[:, None]).T,
            "contact_force_N": pressure * self.background_E, "gap_m": gaps.copy(),
            "initial_probe_backoff_m": sys.initial_probe_backoff_m,
        }
        self.diagnostics.update({"contact_nodes": int(np.count_nonzero(pressure > 1e-18)),
                                 "min_gap_m": float(gaps.min()), "support_force_N": support,
                                 "force_N": applied})

    def _validate_press(self, cmd):
        if self.scene is None:
            raise RuntimeError("Call reset(scene, mesh) before press")
        cmd.validate(self.mesh.n_vertices)
        if cmd.scene_id != self.scene.scene_id:
            raise ValueError("Command scene_id does not match the prepared scene")

    def press(self, cmd: PressCommand, *, n_samples=None, on_sample=None) -> PressResult:
        self._validate_press(cmd)
        if cmd.max_depth_m >= self.probe_radius_m:
            raise ValueError("Indentation must be smaller than probe radius")
        started = time.perf_counter()
        return self._press_prepared(cmd, self._prepare(cmd.vertex_id), self.probe_radius_m, started,
                                    n_samples=n_samples, on_sample=on_sample)

    def _press_prepared(self, cmd, sys, radius, started, *, n_samples=None, on_sample=None):
        depths, forces = [0.0], [0.0]
        pressure = np.zeros(len(sys.gap0))
        gaps = sys.gap0.copy()
        limited = False
        samples = self.n_samples if n_samples is None else n_samples
        if samples < 2:
            raise ValueError("At least two depth samples are required")
        for depth in np.linspace(0, cmd.max_depth_m, samples)[1:]:
            force, trial, trial_gaps = self._solve_depth(sys, float(depth))
            if force > cmd.max_force_N:
                lo, hi = depths[-1], float(depth)
                for _ in range(35):
                    mid = 0.5 * (lo + hi)
                    f, pr, ga = self._solve_depth(sys, mid)
                    if f <= cmd.max_force_N:
                        lo, force, trial, trial_gaps = mid, f, pr, ga
                    else:
                        hi = mid
                depth = lo
                force, trial, trial_gaps = self._solve_depth(sys, lo)
                limited = True
            depths.append(float(depth))
            forces.append(float(force))
            pressure, gaps = trial, trial_gaps
            if on_sample is not None:
                self._snapshot(sys, pressure, gaps)
                on_sample(len(depths) - 1, float(depth), float(force), self.last_solution)
            if limited:
                break
        if on_sample is None:
            self._snapshot(sys, pressure, gaps)
        self.diagnostics.update({"press_seconds": time.perf_counter() - started,
                                 "force_limited": limited,
                                 "max_depth_over_radius": float(depths[-1] / radius)})
        result = PressResult(cmd, np.asarray(depths), np.asarray(forces), True, max(forces),
                             radius, self.poisson_ratio, self.backend)
        result.validate()
        return result

    def save_last_solution(self, path: str | Path) -> None:
        """Export actual FEM displacements/material/contact data for later viewing."""
        if self.last_solution is None:
            raise RuntimeError("No completed FEM contact to export")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.last_solution)
