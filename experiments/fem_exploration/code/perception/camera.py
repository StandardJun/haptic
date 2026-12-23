"""Pinhole camera and explicit crop/resize/padding coordinates for A's geometry demo.

World coordinates follow contracts.py (metres, +Z up). Camera coordinates are
+X right, +Y down, +Z forward. Integer (u, v) coordinates denote pixel centres.
No camera distortion is modelled: real input must first be undistorted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    width: int
    height: int
    K: np.ndarray
    T_cw: np.ndarray

    def __post_init__(self):
        if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v <= 0
               for v in (self.width, self.height)):
            raise ValueError("Camera width/height must be positive integers")
        K, T = np.array(self.K, dtype=float, copy=True), np.array(self.T_cw, dtype=float, copy=True)
        if K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all():
            raise ValueError("Expected finite K (3,3) and T_cw (4,4)")
        if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
            raise ValueError("Invalid pinhole intrinsics")
        if abs(K[1, 0]) > 1e-12:
            raise ValueError("K[1,0] must be zero")
        R = T[:3, :3]
        if not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(R @ R.T, np.eye(3), atol=1e-9) or not np.isclose(np.linalg.det(R), 1.0):
            raise ValueError("T_cw must be a rigid world-to-camera transform")
        K.setflags(write=False)
        T.setflags(write=False)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "T_cw", T)

    @classmethod
    def look_at(cls, eye, target, *, width=400, height=320, focal_px=420.0, up=(0.0, 0.0, 1.0)):
        eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in (eye, target, up)):
            raise ValueError("eye, target and up must be finite 3-vectors")
        forward = target - eye
        if np.linalg.norm(forward) < 1e-12:
            raise ValueError("eye and target must differ")
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-12:
            raise ValueError("up must not be parallel to the viewing direction")
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(forward, right), forward])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, -R @ eye
        K = np.array([[focal_px, 0, (width - 1) / 2], [0, focal_px, (height - 1) / 2], [0, 0, 1]])
        return cls(width, height, K, T)

    @property
    def centre_world(self):
        return -self.T_cw[:3, :3].T @ self.T_cw[:3, 3]

    def to_camera(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be finite (N,3)")
        return points @ self.T_cw[:3, :3].T + self.T_cw[:3, 3]

    def project(self, points):
        xyz = self.to_camera(points)
        uv = np.full((len(xyz), 2), np.nan)
        front = xyz[:, 2] > 0
        q = xyz[front] @ self.K.T
        uv[front] = q[:, :2] / q[:, 2:3]
        return uv, xyz[:, 2]

    def in_frame(self, uv):
        uv = np.asarray(uv)
        return (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= -0.5) & (uv[:, 0] < self.width - 0.5)
                & (uv[:, 1] >= -0.5) & (uv[:, 1] < self.height - 0.5))

    def ray_directions(self, uv):
        """Camera-space rays with z=1; hit parameter is optical Z depth [m]."""
        uv = np.asarray(uv, dtype=float)
        return np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(self.K).T


@dataclass(frozen=True)
class MaskTransform:
    """Original image -> ROI crop -> resize -> integer padding.

    crop_xyxy uses half-open array indices, e.g. image[y0:y1, x0:x1].
    Shapes are (height,width); padding is (left,top,right,bottom). The +/-0.5
    terms preserve pixel centres for resize (the align_corners=False convention).
    Padding never counts as an observation of the original image.
    """

    source_shape: tuple[int, int]
    crop_xyxy: tuple[int, int, int, int] | None = None
    resized_shape: tuple[int, int] | None = None
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)

    def __post_init__(self):
        if len(self.source_shape) != 2 or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v <= 0 for v in self.source_shape):
            raise ValueError("source_shape must contain two positive integers")
        h, w = self.source_shape
        crop = self.crop_xyxy if self.crop_xyxy is not None else (0, 0, w, h)
        if len(crop) != 4 or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in crop):
            raise ValueError("crop_xyxy must contain four integers")
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("ROI must be nonempty and inside the source image")
        shape = self.resized_shape if self.resized_shape is not None else (y1 - y0, x1 - x0)
        if len(shape) != 2 or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v <= 0 for v in shape):
            raise ValueError("resized_shape must contain two positive integers")
        if len(self.padding) != 4 or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 0 for v in self.padding):
            raise ValueError("padding must contain four nonnegative integers")
        object.__setattr__(self, "source_shape", tuple(self.source_shape))
        object.__setattr__(self, "crop_xyxy", tuple(crop))
        object.__setattr__(self, "resized_shape", tuple(shape))
        object.__setattr__(self, "padding", tuple(self.padding))

    @property
    def mask_shape(self):
        h, w = self.resized_shape
        left, top, right, bottom = self.padding
        return h + top + bottom, w + left + right

    def source_to_mask(self, uv):
        uv = np.asarray(uv, dtype=float)
        x0, y0, x1, y1 = self.crop_xyxy
        h, w = self.resized_shape
        scale = np.array([w / (x1 - x0), h / (y1 - y0)])
        mapped = (uv - [x0, y0] + 0.5) * scale + np.array(self.padding[:2]) - 0.5
        inside = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= x0 - 0.5) & (uv[:, 0] < x1 - 0.5)
                  & (uv[:, 1] >= y0 - 0.5) & (uv[:, 1] < y1 - 0.5))
        return mapped, inside

    def mask_to_source(self, uv):
        uv = np.asarray(uv, dtype=float)
        x0, y0, x1, y1 = self.crop_xyxy
        h, w = self.resized_shape
        scale = np.array([w / (x1 - x0), h / (y1 - y0)])
        return (uv - np.array(self.padding[:2]) + 0.5) / scale + [x0, y0] - 0.5

    def apply_nearest(self, image):
        """Apply the declared transform to a 2D reference mask (no hidden crop)."""
        image = np.asarray(image)
        if image.shape != self.source_shape:
            raise ValueError("Reference mask shape differs from source_shape")
        x0, y0, x1, y1 = self.crop_xyxy
        h, w = self.resized_shape
        ix = np.floor((np.arange(w) + 0.5) * (x1 - x0) / w).astype(int) + x0
        iy = np.floor((np.arange(h) + 0.5) * (y1 - y0) / h).astype(int) + y0
        resized = image[np.ix_(iy, ix)]
        left, top, right, bottom = self.padding
        return np.pad(resized, ((top, bottom), (left, right)), constant_values=0)
