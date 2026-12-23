"""Convert a masked Hamlyn camera-space surface NPZ into a rectangular FEM block."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from contact.fem import _frame
from haptic.contracts import SurfaceMesh
from perception.mock import make_grid_mesh
from perception.surface_recon import _compute_vertex_normals


GRID_POINTS = 15


def _surface_heights(points, vertices, faces):
    """Return the upper triangle intersection at each tangent-plane point."""
    triangles = vertices[faces]
    lower, upper = points.min(axis=0), points.max(axis=0)
    relevant = ((triangles[:, :, :2].max(axis=1) >= lower).all(axis=1)
                & (triangles[:, :, :2].min(axis=1) <= upper).all(axis=1))
    if not relevant.any():
        return np.full(len(points), -np.inf)
    a, b, c = triangles[relevant].transpose(1, 0, 2)
    ab, ac = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    nonvertical = abs(det) > 1e-12
    inverse = np.divide(1., det, out=np.zeros_like(det), where=nonvertical)
    aq = points[:, None] - a[:, :2]
    u = (aq[:, :, 0] * ac[:, 1] - aq[:, :, 1] * ac[:, 0]) * inverse
    v = (ab[:, 0] * aq[:, :, 1] - ab[:, 1] * aq[:, :, 0]) * inverse
    hits = nonvertical & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.00000001)
    heights = (1 - u - v) * a[:, 2] + u * b[:, 2] + v * c[:, 2]
    return np.where(hits, heights, -np.inf).max(axis=1)


def _crop_observed_surface(vertices, faces, grid):
    import cv2

    candidates = []
    pitch = .00025
    for angle in range(0, 180, 15):
        radians = np.deg2rad(angle)
        c, s = np.cos(radians), np.sin(radians)
        oriented = vertices.copy()
        oriented[:, :2] = vertices[:, :2] @ np.array([[c, -s], [s, c]])
        corner = oriented[:, :2].min(axis=0) - pitch
        width, height = np.ceil((oriented[:, :2].max(axis=0) - corner) / pitch).astype(int) + 2
        pixels = np.rint((oriented[:, :2] - corner) / pitch).astype(np.int32)
        observed = np.zeros((height, width), np.uint8)
        for triangle in pixels[faces]:
            cv2.fillConvexPoly(observed, triangle, 1)
        for w in range(14, 37, 2):
            for h in range(12, min(w, 26) + 1, 2):
                if w > 2 * h:
                    continue
                rw, rh = np.round(np.array([w, h]) * .001 / pitch).astype(int)
                valid = cv2.erode(observed, np.ones((rh + 3, rw + 3), np.uint8),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
                y, x = np.nonzero(valid)
                if len(x):
                    centers = np.column_stack((x, y)) * pitch + corner
                    distances = np.linalg.norm(centers, axis=1)
                    i = int(distances.argmin())
                    candidates.append((-w * h, float(distances[i]), w, h, centers[i], oriented))
    for _, _, w, h, center, oriented in sorted(candidates, key=lambda row: row[:2])[:40]:
        size = np.array([w, h]) / 1000
        test_grid = np.array(np.meshgrid(np.linspace(-w / 2, w / 2, 27),
                                         np.linspace(-h / 2, h / 2, 27))).reshape(2, -1).T * .001
        if np.isfinite(_surface_heights(test_grid + center, oriented, faces)).all():
            xy = grid.vertices[:, :2] * size
            heights = _surface_heights(xy + center, oriented, faces)
            if np.isfinite(heights).all():
                return xy, heights
    raise ValueError("No fully observed rectangular FEM contact patch")


def build_contact_surface(vertices, faces, camera_matrix, valid_mask, *, mesh_id="hamlyn_new_matched_block"):
    """Extract a local tangent patch and resample its observed upper surface."""
    import cv2

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 20
            or not np.isfinite(vertices).all() or (vertices[:, 2] <= 0).any()):
        raise ValueError("Expected finite camera-space surface vertices in metres")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected valid triangular mesh faces")
    if np.shape(camera_matrix) != (3, 3) or not np.isfinite(camera_matrix).all() or np.ndim(valid_mask) != 2:
        raise ValueError("Expected a 3x3 camera matrix and 2D valid-depth mask")
    projected = vertices @ camera_matrix.T
    pixels = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int)
    height, width = valid_mask.shape
    if not ((pixels >= 0) & (pixels < [width, height])).all():
        raise ValueError("Surface vertices must project inside the valid-depth image")
    clearance = cv2.distanceTransform(np.asarray(valid_mask, dtype=np.uint8), cv2.DIST_L2, 5)
    distances = clearance[pixels[:, 1], pixels[:, 0]]
    if not distances.max() > 0:
        raise ValueError("Surface does not intersect the valid-depth mask")
    anchor = vertices[int(distances.argmax())].copy()
    near = vertices[np.linalg.norm(vertices[:, :2] - anchor[:2], axis=1) < .010]
    if len(near) < 20:
        raise ValueError("Not enough samples for the local tangent plane")
    fit = np.linalg.lstsq(np.column_stack((near[:, :2] - anchor[:2], np.ones(len(near)))),
                          near[:, 2], rcond=None)[0]
    normal = np.r_[fit[:2], -1.]
    normal /= np.linalg.norm(normal)
    anchor[2] = fit[2]
    grid = make_grid_mesh(size_m=1, n=GRID_POINTS)
    xy, raw = _crop_observed_surface((vertices - anchor) @ _frame(normal), faces, grid)
    z = gaussian_filter(raw.reshape(GRID_POINTS, GRID_POINTS), sigma=.55, mode="nearest").ravel()
    top = np.column_stack((xy, z - z.max()))
    mesh = SurfaceMesh(mesh_id, top, grid.faces, _compute_vertex_normals(top, grid.faces), grid.adjacency)
    mesh.validate()
    return mesh


def closed_block(mesh, thickness_m):
    """Retain the observed top and add a flat base and manifold side faces."""
    top, faces = mesh.vertices, mesh.faces
    base_height = float(top[:, 2].max() - thickness_m)
    if not np.isfinite(base_height) or base_height >= top[:, 2].min():
        raise ValueError("Block thickness must put the base below the entire top surface")
    bottom = top.copy()
    bottom[:, 2] = base_height
    directed = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, indices, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    a, b = directed[counts[indices.reshape(-1)] == 1].T
    n = len(top)
    wall = np.vstack((np.c_[b, a, a + n], np.c_[b, a + n, b + n]))
    return np.vstack((top, bottom)), np.vstack((faces, faces[:, ::-1] + n, wall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", type=Path, required=True, help="Reconstructed surface NPZ: vertices, faces, K, valid_mask")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--thickness-mm", type=float, default=40.)
    args = parser.parse_args()
    with np.load(args.observed, allow_pickle=False) as observed:
        mesh = build_contact_surface(observed["vertices"], observed["faces"], observed["K"], observed["valid_mask"])
    vertices, faces = closed_block(mesh, args.thickness_mm / 1000)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "hamlyn_new_mesh.npz", mesh_id=mesh.mesh_id, vertices=mesh.vertices,
                        faces=mesh.faces, normals=mesh.normals)
    with (args.out / "closed_contact_block_mm.obj").open("w", encoding="ascii", newline="\n") as obj:
        obj.write("# Hamlyn FEM block, vertex coordinates in millimetres\n")
        np.savetxt(obj, vertices * 1000, fmt="v %.7f %.7f %.7f")
        np.savetxt(obj, faces + 1, fmt="f %d %d %d")
    print(f"Saved {mesh.n_vertices} calibrated top vertices and {len(faces)} closed-shell faces to {args.out}")


if __name__ == "__main__":
    main()
