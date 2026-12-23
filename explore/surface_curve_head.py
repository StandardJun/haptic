"""D 판정용 힘–변위 특징. 접촉 위치는 입력 표면의 측지 거리로 해석한다."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit

from contact.geometry_calibration import mesh_sha256

REFERENCE_SCHEMA = "haptic-normal-force-curves-v1"
MODEL_SCHEMA = "haptic-surface-curve-head-v1"
FRACTIONS = np.linspace(0.25, 1.0, 4)
FEATURE_NAMES = (
    "gp_relative_log_stiffness",
    "gp_log_uncertainty",
    "nearest_curve_gain",
    "local_curve_gain",
    "local_max_curve_gain",
    "local_minus_broad_curve_gain",
    "nearest_curve_shape_change",
    "local_curve_shape_change",
    "normalized_geodesic_distance",
)


def _curve(depth, force):
    depth = np.asarray(depth, dtype=float)
    force = np.asarray(force, dtype=float)
    if depth.ndim != 1 or len(depth) < 3 or force.shape != depth.shape:
        raise ValueError("A force curve needs at least three aligned samples")
    if (not np.isfinite(depth).all() or not np.isfinite(force).all()
            or depth[0] != 0 or (np.diff(depth) <= 0).any() or (force < 0).any()):
        raise ValueError("Invalid force–depth samples")
    return depth, force


class SurfaceCurveFeatures:
    """Use same-site normal force curves and distances along the input surface."""

    def __init__(self, mesh, references):
        self.mesh = mesh
        if references.get("schema") != REFERENCE_SCHEMA or references.get("mesh_sha256") != mesh_sha256(mesh):
            raise ValueError("Normal force references must match the current surface mesh")
        self.references = {}
        for key, row in references["curves"].items():
            vertex = int(key)
            depth, force = _curve(row["depth_m"], row["force_N"])
            radius, poisson = float(row["probe_radius_m"]), float(row["poisson_ratio"])
            if (not 0 <= vertex < mesh.n_vertices or force[-1] <= 0 or not np.isfinite(radius)
                    or radius <= 0 or not 0 <= poisson < 0.5 or not row["backend"]):
                raise ValueError("Invalid normal contact reference")
            self.references[vertex] = (depth, force, radius, poisson, row["backend"])
        if not self.references:
            raise ValueError("At least one normal reference curve is required")

        edge = mesh.adjacency.tocoo()
        lengths = np.linalg.norm(mesh.vertices[edge.row] - mesh.vertices[edge.col], axis=1)
        self.graph = csr_matrix((np.maximum(lengths, 1e-12), (edge.row, edge.col)), shape=edge.shape)
        self._distance_from = lru_cache(maxsize=128)(self._geodesic_row)

        # Representative active-surface radius measured in the same coordinates as the kernel.
        sites = np.array(sorted(self.references))
        sample = sites[np.linspace(0, len(sites) - 1, min(24, len(sites)), dtype=int)]
        distances = dijkstra(self.graph, directed=False, indices=sample)[:, sample]
        positive = distances[np.isfinite(distances) & (distances > 0)]
        if positive.size:
            self.distance_scale_m = float(np.median(positive))
        else:
            tri = mesh.vertices[mesh.faces]
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum()
            if not np.isfinite(area) or area <= 0:
                raise ValueError("A nonempty surface is required for distance normalization")
            self.distance_scale_m = float(np.sqrt(area))

    def _geodesic_row(self, vertex):
        return dijkstra(self.graph, directed=False, indices=vertex) / self.distance_scale_m

    def transform(self, raw, presses):
        ids = [p.command.vertex_id for p in presses]
        if raw.mesh_id != self.mesh.mesh_id or ids != list(raw.observed_vertices) or raw.n_obs != len(ids):
            raise ValueError("The force curves and GP map must describe the same contact history")
        if not ids:
            raise ValueError("Force features need at least one observation")

        response = []
        for press in presses:
            press.validate()
            vertex = press.command.vertex_id
            if vertex not in self.references:
                raise ValueError(f"No normal force reference for vertex {vertex}")
            d_ref, f_ref, radius, poisson, backend = self.references[vertex]
            if (not press.contact_ok or press.backend != backend
                    or not np.isclose(press.probe_radius_m, radius, rtol=1e-6, atol=0)
                    or not np.isclose(press.poisson_ratio, poisson, rtol=0, atol=1e-6)):
                raise ValueError(f"Press physics differ from the normal reference at vertex {vertex}")
            d, f = _curve(press.depth_m, press.force_N)
            if not np.isclose(d[-1], press.command.max_depth_m, rtol=1e-6, atol=1e-12):
                raise ValueError(f"Press did not reach its target depth at vertex {vertex}")
            endpoint = min(d[-1], d_ref[-1])
            if endpoint < 0.95 * d[-1]:
                raise ValueError(f"Normal curve does not cover the simulated depth at vertex {vertex}")
            depth = endpoint * FRACTIONS
            normal_force = np.interp(depth, d_ref, f_ref)
            measured_force = np.interp(depth, d, f)
            if (normal_force <= 0).any() or (measured_force <= 0).any():
                raise ValueError(f"Nonpositive force in the comparison interval at vertex {vertex}")
            response.append(np.log10(measured_force / normal_force))

        curve = np.asarray(response)
        gain = curve.mean(axis=1)
        centered = gain - np.median(gain)
        shape = curve[:, -1] - curve[:, 0]
        distance = np.stack([self._distance_from(v) for v in ids], axis=1)
        closest = distance.argmin(axis=1)
        nearest = distance[np.arange(len(distance)), closest]
        local = np.exp(-0.5 * (distance / 0.20)**2)
        broad = np.exp(-0.5 * (distance / 0.48)**2)
        local_mean = (local @ centered) / np.maximum(local.sum(axis=1), 1e-12)
        broad_mean = (broad @ centered) / np.maximum(broad.sum(axis=1), 1e-12)
        features = np.column_stack((
            raw.mean_logE - raw.background_logE[0],
            np.log10(raw.sd_logE),
            centered[closest],
            local_mean,
            (local * np.maximum(centered, 0)[None, :]).max(axis=1),
            local_mean - broad_mean,
            shape[closest],
            (local @ shape) / np.maximum(local.sum(axis=1), 1e-12),
            np.minimum(nearest, 4.0),
        ))
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite surface force features")
        return features, nearest <= 0.75


class FEMSurfaceCurveHead:
    """Learned D scores over a C map; use calibration for the current mesh."""

    uses_selected_curves = True

    def __init__(self, mesh, model_path, reference_path):
        model = json.loads(Path(model_path).read_text(encoding="utf-8"))
        if model.get("schema") != MODEL_SCHEMA or model.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("Unsupported surface force classifier")
        self.mean = np.asarray(model["feature_mean"], dtype=float)
        self.scale = np.asarray(model["feature_scale"], dtype=float)
        self.weights = np.asarray(model["weights"], dtype=float)
        self.bias = float(model["bias"])
        self.min_contacts = model["min_contacts"]
        if (any(a.shape != (len(FEATURE_NAMES),) or not np.isfinite(a).all()
                for a in (self.mean, self.scale, self.weights))
                or (self.scale <= 0).any() or not np.isfinite(self.bias)
                or not isinstance(self.min_contacts, int) or self.min_contacts < 1):
            raise ValueError("Invalid surface force model coefficients")
        ref = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        self.features = SurfaceCurveFeatures(mesh, ref)

    def validate_contact_region(self, region):
        if region is None:
            raise ValueError("The surface force classifier requires a contact region")
        missing = set(np.flatnonzero(region.allowed_vertices)) - self.features.references.keys()
        if missing:
            raise ValueError(f"No normal force reference for allowed vertices {sorted(missing)}")

    def report(self, raw, prior, observations, presses):
        if raw.n_obs < self.min_contacts:
            return raw
        features, seen = self.features.transform(raw, presses)
        score = expit(((features - self.mean) / self.scale) @ self.weights + self.bias)
        return replace(raw, p_abnormal=np.where(seen, score, 0.0))
