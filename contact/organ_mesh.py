"""Read A's SI surface NPZ and tetrahedralize its original piecewise-flat shell.

No convex hull, missing-face repair, rescaling or surface vertex reordering is
performed. Gmsh fills an existing, locally subdivided boundary triangulation.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from haptic.contracts import SurfaceMesh
from perception.mock import adjacency_from_faces


def _read_surface_npz(path: str | Path) -> SurfaceMesh:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = {"vertices", "faces", "normals"}
        if required - set(data.files):
            raise ValueError(f"A mesh NPZ missing {sorted(required-set(data.files))}")
        vertices, faces, normals = (data[k].copy() for k in ("vertices", "faces", "normals"))
        mesh_id = str(data["mesh_id"].item()) if "mesh_id" in data else path.stem
    return SurfaceMesh(mesh_id, vertices, faces, normals,
                       adjacency_from_faces(faces, len(vertices)))


def load_surface_mesh(path: str | Path) -> SurfaceMesh:
    """Read an open or closed triangle mesh without changing its vertex IDs or units."""
    mesh = _read_surface_npz(path)
    mesh.validate()
    return mesh


def load_organ_mesh(path: str | Path) -> SurfaceMesh:
    """Read a closed organ shell, preserving vertex IDs and metres."""
    mesh = _read_surface_npz(path)
    validate_closed_surface(mesh)
    return mesh


def validate_closed_surface(mesh: SurfaceMesh) -> None:
    mesh.validate()
    v, f = mesh.vertices, mesh.faces
    if not np.isfinite(v).all() or not np.isfinite(mesh.normals).all():
        raise ValueError("Surface coordinates and normals must be finite")
    if len(np.unique(f)) != len(v) or len(np.unique(v, axis=0)) != len(v):
        raise ValueError("Surface has unused or duplicate vertices")
    tri = v[f]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    extent = float(np.ptp(v, axis=0).max())
    if extent <= 0 or np.any(np.linalg.norm(cross, axis=1) < extent**2*1e-12):
        raise ValueError("Surface contains degenerate triangles")
    directed = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    edges, inv, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts != 2):
        raise ValueError("Organ surface must be closed and manifold: each edge needs two faces")
    orientation = np.bincount(inv, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
    if np.any(orientation):
        raise ValueError("Surface triangle winding is inconsistent")
    graph = coo_matrix((np.ones(len(edges)*2),
                        (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(v), len(v))).tocsr()
    if connected_components(graph, directed=False)[0] != 1:
        raise ValueError("Use one connected closed organ surface")
    volume = np.einsum("ij,ij->", tri[:, 0]-v.mean(axis=0), cross)/6
    if volume <= extent**3*1e-12:
        raise ValueError("Surface faces must have outward winding and positive volume")
    accumulated = np.zeros_like(v)
    for column in f.T:
        np.add.at(accumulated, column, cross)
    if np.any(np.einsum("ij,ij->i", accumulated, mesh.normals) <= 0):
        raise ValueError("Surface vertex normals disagree with outward face normals")


def surface_distance(mesh: SurfaceMesh, point: np.ndarray) -> float:
    """Exact point-to-triangle distance over the supplied shell."""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    ab, ac, ap = b-a, c-a, point-a
    aa, bb, cc = (np.einsum("ij,ij->i", x, y) for x, y in ((ab, ab), (ab, ac), (ac, ac)))
    d, e = np.einsum("ij,ij->i", ap, ab), np.einsum("ij,ij->i", ap, ac)
    u, w = (cc*d-bb*e)/(aa*cc-bb*bb), (aa*e-bb*d)/(aa*cc-bb*bb)
    projected = a + u[:, None]*ab + w[:, None]*ac
    inside = (u >= 0) & (w >= 0) & (u+w <= 1)
    distances = np.where(inside, np.sum((projected-point)**2, axis=1), np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        edge = y-x
        t = np.clip(np.einsum("ij,ij->i", point-x, edge)/np.sum(edge**2, axis=1), 0, 1)
        distances = np.minimum(distances, np.sum((x+t[:, None]*edge-point)**2, axis=1))
    return float(np.sqrt(distances.min()))


def contains_point(mesh: SurfaceMesh, point: np.ndarray) -> bool:
    """Solid-angle winding test, including concave (non-convex) organs."""
    a, b, c = (mesh.vertices[mesh.faces]-point).transpose(1, 0, 2)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = la*lb*lc + np.einsum("ij,ij->i", a, b)*lc + np.einsum("ij,ij->i", b, c)*la + np.einsum("ij,ij->i", c, a)*lb
    return bool(abs(np.sum(2*np.arctan2(numerator, denominator))) > 2*np.pi)


def refine_boundary(vertices, faces, focus, h, radius, max_faces=180_000):
    """Conforming midpoint refinement on original triangles; originals stay first."""
    vertices, faces = vertices.copy(), faces.copy()
    for _ in range(16):
        edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        ends = vertices[edges]
        lengths = np.linalg.norm(ends[:, 1]-ends[:, 0], axis=1)
        near = np.linalg.norm(ends.mean(axis=1)-focus, axis=1) <= radius+lengths/2
        chosen = edges[near & (lengths > h*(1+1e-9))]
        if not len(chosen):
            return vertices, faces
        mids = {tuple(e): i+len(vertices) for i, e in enumerate(chosen)}
        vertices = np.vstack((vertices, vertices[chosen].mean(axis=1)))
        new = []
        for f in faces:
            m = [mids.get(tuple(sorted((int(f[i]), int(f[(i+1) % 3]))))) for i in range(3)]
            count = sum(x is not None for x in m)
            if count == 0:
                new.append(f)
            elif count == 3:
                a, b, c = f; x, y, z = m
                new.extend(((a, x, z), (x, b, y), (z, y, c), (x, y, z)))
            else:
                shift = (next(i for i, x in enumerate(m) if x is not None) if count == 1
                         else (next(i for i, x in enumerate(m) if x is None)+1) % 3)
                a, b, c = np.roll(f, -shift); x, y, z = np.roll(np.array(m, dtype=object), -shift)
                if count == 1:
                    new.extend(((a, x, c), (x, b, c)))
                else:
                    new.extend(((b, y, x), (a, x, c), (x, y, c)))
        faces = np.asarray(new, dtype=np.int64)
        if len(faces) > max_faces:
            raise ValueError("Boundary refinement exceeds max_faces; use a coarser mesh")
    raise ValueError("Boundary refinement did not terminate")


def inclusion_seed_points(mesh, inclusions, coarse_size, divisions=4):
    """Resolve the interior AND the exterior of a centroid-assigned inclusion.

    A size field alone can be missed by an initially coarse volume mesh. Seven
    interior points only guarantee a few stiff cells, with long spikes reaching
    toward distant background nodes. A bounded lattice through a surrounding
    background layer prevents that failure without changing A's surface.
    """
    clouds = []
    for inc in inclusions:
        spacing = min(inc.radius/divisions, coarse_size)
        clearance = surface_distance(mesh, inc.center)
        reach = min(inc.radius+2*spacing, (inc.radius+clearance)/2)
        axis = np.arange(-int(np.ceil(reach/spacing)), int(np.ceil(reach/spacing))+1)*spacing
        offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        offsets = offsets[np.linalg.norm(offsets, axis=1) <= reach*(1+1e-12)]
        clouds.append(inc.center+offsets)
    # Common verification meshes may include overlapping refinement clouds.
    # Collapse floating-point duplicates to picometre precision before embedding.
    return np.unique(np.round(np.vstack(clouds), 12), axis=0) if clouds else np.empty((0, 3))


def tetrahedralize(mesh, focus, h, radius, coarse_size, max_dofs, inclusions=(), *, inclusion_divisions=4,
                   boundary=None, volume_points_m=None):
    import gmsh
    if gmsh.isInitialized():
        raise RuntimeError("Gmsh is already initialized; run meshing in a separate process")
    # Verification can freeze the exact shell while changing interior points.
    vertices, faces = (refine_boundary(mesh.vertices, mesh.faces, focus, h, radius)
                       if boundary is None else boundary)
    if len(vertices)*3 > max_dofs:
        raise ValueError("Refined shell exceeds max_dofs before volume meshing")
    # Interactive FEM uses one worker; signal handlers require the main thread.
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MaxNumThreads3D", 1)
        gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.model.add("haptic_organ")
        tag = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, tag, np.arange(1, len(vertices)+1), vertices.ravel())
        gmsh.model.mesh.addElementsByType(tag, 2, [], (faces+1).ravel())
        loop = gmsh.model.geo.addSurfaceLoop([tag])
        volume_tag = gmsh.model.geo.addVolume([loop])
        cloud = inclusion_seed_points(mesh, inclusions, coarse_size, inclusion_divisions)
        if volume_points_m is not None:
            extra = np.asarray(volume_points_m, dtype=float)
            if extra.ndim != 2 or extra.shape[1] != 3 or not np.isfinite(extra).all():
                raise ValueError("volume_points_m must be finite (N,3) interior points")
            if any(not contains_point(mesh, point) or surface_distance(mesh, point) <= 1e-10 for point in extra):
                raise ValueError("volume_points_m must lie strictly inside the organ")
            cloud = np.unique(np.round(np.vstack((cloud, extra)), 12), axis=0)
        if (len(vertices)+len(cloud))*3 > max_dofs:
            raise ValueError("Inclusion refinement exceeds max_dofs; use fewer/smaller inclusions")
        seeds = [gmsh.model.geo.addPoint(*point) for point in cloud]
        gmsh.model.geo.synchronize()
        if seeds:
            gmsh.model.mesh.embed(0, seeds, 3, volume_tag)
        fields = []
        refinements = [(focus, h, radius), *[(inc.center, min(inc.radius/inclusion_divisions, coarse_size), inc.radius*1.5) for inc in inclusions]]
        for center, size, reach in refinements:
            ball = gmsh.model.mesh.field.add("Ball")
            for name, value in dict(XCenter=center[0], YCenter=center[1], ZCenter=center[2], Radius=reach, Thickness=reach, VIn=size, VOut=coarse_size).items():
                gmsh.model.mesh.field.setNumber(ball, name, value)
            fields.append(ball)
        minimum = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(minimum, "FieldsList", fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(minimum)
        gmsh.model.mesh.generate(3)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        _, tet_tags = gmsh.model.mesh.getElementsByType(4)
        if not len(tet_tags):
            raise ValueError("Gmsh produced no tetrahedra")
        points = np.asarray(coords).reshape(-1, 3)
        order = np.argsort(tags)
        sorted_tags = np.asarray(tags)[order]
        flat = np.asarray(tet_tags)
        found = np.searchsorted(sorted_tags, flat)
        if not np.array_equal(sorted_tags[found], flat):
            raise ValueError("Gmsh element has an unknown node tag")
        cells = order[found].reshape(-1, 4)
        # Ensure that filling did not replace a concave shell with another body.
        all_faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
        unique, count = np.unique(np.sort(all_faces, axis=1), axis=0, return_counts=True)
        boundary = unique[count == 1]
        # Embedded point entities may make Gmsh renumber node tags. Register the
        # immutable supplied shell by coordinates, not pre-generation tag values.
        shell_distance, input_nodes = cKDTree(points).query(vertices)
        if shell_distance.max() > 1e-11 or len(np.unique(input_nodes)) != len(vertices):
            raise ValueError("Volume meshing changed a supplied surface vertex")
        expected = np.sort(input_nodes[faces], axis=1)
        expected = expected[np.lexsort(expected.T[::-1])]
        if not np.array_equal(boundary, expected):
            raise ValueError("Tetrahedral boundary does not match the original subdivided shell")
        tetra = points[cells]
        volume = np.abs(np.linalg.det((tetra[:, 1:]-tetra[:, :1]).transpose(0, 2, 1))).sum()/6
        tri = mesh.vertices[mesh.faces]-mesh.vertices.mean(axis=0)
        surface_volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]))/6
        if abs(volume/surface_volume-1) > 1e-7:
            raise ValueError("Tetrahedral volume differs from the supplied closed shell")
        distance, original_map = cKDTree(points).query(mesh.vertices)
        if np.max(distance) > 1e-11 or len(np.unique(original_map)) != mesh.n_vertices:
            raise ValueError("Volume mesh did not preserve original surface vertices")
        if len(points)*3 > max_dofs:
            raise ValueError(f"Organ FEM exceeds max_dofs={max_dofs}; use a coarser mesh")
        return points.T, cells.T, original_map.astype(np.int64)
    finally:
        gmsh.finalize()
