"""Map a 2D target probability mask to ORIGINAL SurfaceMesh vertex IDs.

These dataclasses are A-internal, not additions to the shared v1 contract.
This module does not change Policy or issue press commands. Visibility uses
exact projected-vertex rays, avoiding nearest depth-pixel errors on slopes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haptic.contracts import SurfaceMesh
from perception.camera import MaskTransform, PinholeCamera
from perception.raycast import cast_pixels


@dataclass
class ProjectedRegion:
    mesh_id: str
    uv: np.ndarray  # (N,2), original-image pixel centres
    mask_uv: np.ndarray  # (N,2), transformed-mask pixel centres
    camera_depth_m: np.ndarray  # (N,)
    first_hit_depth_m: np.ndarray  # (N,), inf outside the query set
    in_frame: np.ndarray  # (N,) bool
    in_mask: np.ndarray  # (N,) bool; excludes ROI exterior and padding
    visible: np.ndarray  # (N,) bool; includes outward-facing test
    probability: np.ndarray  # (N,), zero outside valid image/mask coverage
    allowed_vertices: np.ndarray  # (N,) bool, original IDs preserved

    @property
    def vertex_ids(self):
        return np.flatnonzero(self.allowed_vertices)

    @property
    def status(self):
        return "ok" if self.allowed_vertices.any() else "no_valid_contact"


def _sample(mask, uv, interpolation):
    h, w = mask.shape
    if interpolation == "nearest":
        ix = np.clip(np.floor(uv[:, 0] + 0.5).astype(int), 0, w - 1)
        iy = np.clip(np.floor(uv[:, 1] + 0.5).astype(int), 0, h - 1)
        return mask[iy, ix].astype(float)
    if interpolation != "bilinear":
        raise ValueError("interpolation must be nearest or bilinear")
    x, y = np.clip(uv[:, 0], 0, w - 1), np.clip(uv[:, 1], 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = x - x0, y - y0
    return ((1 - dx) * (1 - dy) * mask[y0, x0] + dx * (1 - dy) * mask[y0, x1]
            + (1 - dx) * dy * mask[y1, x0] + dx * dy * mask[y1, x1])


@dataclass
class MeshVisibility:
    mesh_id: str
    image_shape: tuple[int, int]
    uv: np.ndarray
    depth: np.ndarray
    first_depth: np.ndarray
    in_frame: np.ndarray
    visible: np.ndarray

    def project_mask(self, mask, *, transform=None, threshold=0.5, interpolation="nearest"):
        """Reuse the exact ray hits for masks of the same calibrated scene."""
        if not np.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0,1]")
        if interpolation not in ("nearest", "bilinear"):
            raise ValueError("interpolation must be nearest or bilinear")
        transform = transform or MaskTransform(self.image_shape)
        if transform.source_shape != self.image_shape:
            raise ValueError("Mask transform source_shape differs from the camera image")
        mask = np.asarray(mask, dtype=float)
        if mask.shape != transform.mask_shape or not np.isfinite(mask).all() or np.any((mask < 0) | (mask > 1)):
            raise ValueError("Mask must have the declared 2D shape and finite probabilities in [0,1]")
        mask_uv, in_mask = transform.source_to_mask(self.uv)
        sample = self.visible & in_mask
        probability = np.zeros(len(self.uv))
        probability[sample] = _sample(mask, mask_uv[sample], interpolation)
        return ProjectedRegion(self.mesh_id, self.uv, mask_uv, self.depth, self.first_depth, self.in_frame,
                               in_mask, self.visible, probability, sample & (probability >= threshold))


def map_mask_to_mesh(
    mesh: SurfaceMesh,
    camera: PinholeCamera,
    probability_mask: np.ndarray,
    *,
    transform: MaskTransform | None = None,
    occluders: tuple[SurfaceMesh, ...] = (),
    threshold: float = 0.5,
    visibility_tolerance_m: float = 1e-6,
    interpolation: str = "nearest",
) -> ProjectedRegion:
    """Return semantic/geometric contact candidates, not robot reachability.

    All geometry must share the same world coordinate system as camera.T_cw.
    Every occluding surface (including instruments) must be supplied. Omitting
    an occluder cannot be fixed by camera projection alone. Threshold=0.5
    accepts probability >=0.5; an empty/zero mask always produces no candidates.
    No probe-radius boundary clearance is imposed in this first geometry demo.
    """
    hits = mesh_visibility(mesh, camera, occluders=occluders, visibility_tolerance_m=visibility_tolerance_m)
    return hits.project_mask(probability_mask, transform=transform, threshold=threshold, interpolation=interpolation)


def mesh_visibility(mesh, camera, *, occluders=(), visibility_tolerance_m=1e-6):
    mesh.validate()
    if not np.isfinite(visibility_tolerance_m) or visibility_tolerance_m < 0:
        raise ValueError("visibility_tolerance_m must be finite and nonnegative")

    uv, depth = camera.project(mesh.vertices)
    in_frame = camera.in_frame(uv) & (depth > 1e-8)
    facing = np.einsum("ij,ij->i", mesh.normals, camera.centre_world - mesh.vertices) > 0
    take = np.flatnonzero(in_frame & facing)
    first_depth = np.full(mesh.n_vertices, np.inf)
    visible = np.zeros(mesh.n_vertices, dtype=bool)
    if len(take):
        first = cast_pixels((mesh, *occluders), camera, uv[take])
        first_depth[take] = first.depth_m
        visible[take] = (first.geometry_id == 0) & (np.abs(first.depth_m - depth[take]) <= visibility_tolerance_m)

    return MeshVisibility(mesh.mesh_id, (camera.height, camera.width), uv, depth, first_depth, in_frame, visible)
