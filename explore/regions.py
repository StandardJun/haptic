"""D-internal contact constraints loaded from A's projected-region NPZ.

The v1 Policy reset/select protocol stays unchanged. All built-in policies use
this optional mixin; the episode runner injects a region before reset. Mask
indices always refer to the original full mesh, never a reindexed submesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from haptic.contracts import StiffnessMap, SurfaceMesh


class NoContactCandidate(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ContactRegion:
    mesh_id: str
    allowed_vertices: np.ndarray
    source: str = "in-memory"

    def __post_init__(self):
        mask = np.asarray(self.allowed_vertices)
        if mask.ndim != 1 or mask.dtype != np.bool_:
            raise ValueError("allowed_vertices must be a 1D bool array")
        if not isinstance(self.mesh_id, str) or not self.mesh_id:
            raise ValueError("Contact region needs a nonempty mesh_id")
        mask = mask.copy()
        mask.setflags(write=False)
        object.__setattr__(self, "allowed_vertices", mask)

    def validate_mesh(self, mesh: SurfaceMesh):
        if self.mesh_id != mesh.mesh_id or len(self.allowed_vertices) != mesh.n_vertices:
            raise ValueError("Contact region does not match the current mesh")


def load_contact_region(spec: dict | str | Path, mesh: SurfaceMesh, scene_id: int = 0) -> ContactRegion:
    """Load a registered mask, or use only the interior of an open surface.

    Check geometry, normals, and vertex order as well as mesh_id. Equal vertex
    counts or equal human-readable mesh IDs alone do not establish registration.
    Missing/malformed files raise before a press; no implicit unrestricted mode.
    """
    if isinstance(spec, dict) and spec.get("interior_only") is True:
        if set(spec) != {"interior_only"}:
            raise ValueError("contact_region.interior_only cannot be combined with a saved region")
        faces = mesh.faces
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        unique_edges, incidence = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        mask = np.ones(mesh.n_vertices, dtype=bool)
        mask[unique_edges[incidence == 1].ravel()] = False
        return ContactRegion(mesh.mesh_id, mask, "surface interior")
    raw_path = spec.get("path") if isinstance(spec, dict) else spec
    if not isinstance(raw_path, (str, Path)) or not str(raw_path):
        raise ValueError("contact_region must specify a nonempty path")
    path = Path(str(raw_path).format(scene_id=scene_id))
    required = {"mesh_id", "vertex_id", "vertices", "faces", "normals", "allowed_vertices"}
    with np.load(path, allow_pickle=False) as data:
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Region {path} is missing {sorted(missing)}; regenerate the projection demo")
        if data["mesh_id"].ndim != 0 or str(data["mesh_id"].item()) != mesh.mesh_id:
            raise ValueError(f"Region {path}: mesh_id mismatch")
        ids = data["vertex_id"]
        if ids.dtype.kind not in "iu" or not np.array_equal(ids, np.arange(mesh.n_vertices)):
            raise ValueError(f"Region {path}: vertex order mismatch")
        for key in ("vertices", "faces", "normals"):
            if not np.array_equal(data[key], getattr(mesh, key)):
                raise ValueError(f"Region {path}: {key} differ from the episode mesh")
        region = ContactRegion(mesh.mesh_id, data["allowed_vertices"], str(path.resolve()))
    region.validate_mesh(mesh)
    return region


class RegionAwarePolicy:
    """Optional D-internal capability, not a replacement for contracts.Policy."""

    _contact_region: ContactRegion | None = None

    @property
    def has_contact_region(self):
        return self._contact_region is not None

    def set_contact_region(self, region: ContactRegion | None):
        if region is not None and not isinstance(region, ContactRegion):
            raise TypeError("region must be ContactRegion or None")
        self._contact_region = region

    def contact_candidates(self, smap: StiffnessMap, mesh: SurfaceMesh):
        if self._contact_region is None:
            raise RuntimeError("No region installed; use the policy's legacy selection path")
        self._contact_region.validate_mesh(mesh)
        available = self._contact_region.allowed_vertices.copy()
        if not available.any():
            raise NoContactCandidate("no_valid_contact")
        available[smap.observed_vertices] = False
        if not available.any():
            raise NoContactCandidate("candidates_exhausted")
        return np.flatnonzero(available)
