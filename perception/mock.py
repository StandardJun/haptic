"""Perception 목업: 평면 격자 메시와 균등 장기 확률 OrganPrior.

실구현으로 바꿀 때: 분류기 출력과 perception/organ_priors.yaml(출처 있는 강성 표)로 OrganPrior를,
depth 복원으로 SurfaceMesh를 만든다. 다른 모듈은 이 둘만 본다.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from haptic.contracts import ORGANS, OrganPrior, Scene, SurfaceMesh

# 임시값. 문헌 근거 없음. 실제 값은 perception/organ_priors.yaml에 있다.
# 장기끼리 구분이 되도록 평균을 일부러 벌려 둠(log10 Pa, 3.3 ≈ 2 kPa).
PLACEHOLDER_MU = {"liver": 3.3, "spleen": 3.5, "pancreas": 3.1, "other": 3.3}
PLACEHOLDER_SD = {"liver": 0.1, "spleen": 0.1, "pancreas": 0.1, "other": 0.3}
PLACEHOLDER_K = 2.0
PLACEHOLDER_SOURCE = "placeholder, unverified"


def make_grid_mesh(size_m: float = 0.04, n: int = 20, mesh_id: str | None = None) -> SurfaceMesh:
    """size_m × size_m 평면(z=0), n × n 꼭짓점, 바깥 법선 +Z."""
    xs = np.linspace(-size_m / 2, size_m / 2, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    vertices = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)]).astype(np.float64)

    idx = np.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    # 반시계 방향(위에서 볼 때) → 면 법선 +Z
    faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)

    normals = np.tile([0.0, 0.0, 1.0], (n * n, 1))
    return SurfaceMesh(
        mesh_id=mesh_id or f"grid_{n}x{n}_{size_m * 1000:.0f}mm",
        vertices=vertices,
        faces=faces,
        normals=normals,
        adjacency=adjacency_from_faces(faces, n * n),
    )


def adjacency_from_faces(faces: np.ndarray, n_vertices: int) -> sp.csr_matrix:
    """면의 변으로 이웃 관계를 만든다. 값은 1.0(가중치 없음)."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_vertices, n_vertices)).tocsr()
    A.data[:] = 1.0  # 중복 변 합산 제거
    return A


class MockPerception:
    """mode
    - uniform: 장기 확률 균등(분류기가 아무것도 모르는 상황)
    - oracle: 정답 장기 확률 1
    - flat: 사전 없음. 모든 장기에 같은 평균과 아주 넓은 표준편차
    """

    def __init__(self, mode: str = "uniform", abnormal_ratio: float = PLACEHOLDER_K):
        if mode not in ("uniform", "oracle", "flat"):
            raise ValueError(f"mode {mode!r}: uniform, oracle, flat 중 하나")
        self.mode = mode
        self.abnormal_ratio = abnormal_ratio

    def table(self) -> OrganPrior:
        """장기별 정상 강성 표(장면 생성용). 장기 확률은 균등."""
        return OrganPrior(
            organ_probs={o: 1.0 / len(ORGANS) for o in ORGANS},
            mu_logE=dict(PLACEHOLDER_MU),
            sd_logE=dict(PLACEHOLDER_SD),
            abnormal_ratio=self.abnormal_ratio,
            source=PLACEHOLDER_SOURCE,
        )

    def for_scene(self, scene: Scene) -> OrganPrior:
        prior = self.table()
        if self.mode == "oracle":
            prior.organ_probs = {o: float(o == scene.organ) for o in ORGANS}
        elif self.mode == "flat":
            mu = float(np.mean(list(PLACEHOLDER_MU.values())))
            prior.mu_logE = {o: mu for o in ORGANS}
            prior.sd_logE = {o: 1.0 for o in ORGANS}
        return prior
