"""메시 위 Laplace–Beltrami 고유모드와 Matérn 스펙트럼.

핵심: 표면 메시의 cotangent 라플라시안 L(= 막 방정식의 FEM 강성 행렬)과 집중 질량 행렬 M으로
일반화 고유값 문제 L φ = λ M φ를 푼다. 고유벡터 φ는 표면을 따라가는 "막 진동 모드"다.
Matérn GP는 이 모드들의 무작위 합으로 근사된다(docs/mapping/README.md 2절).
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg

from haptic.contracts import SurfaceMesh

DENSE_MAX_N = 2500  # 이 이하면 밀집 행렬 고유값 분해(빠르고 안정적), 넘으면 희소 shift-invert


def cotan_laplacian(mesh: SurfaceMesh) -> tuple[sp.csr_matrix, np.ndarray]:
    """(L, m): L은 cotangent 라플라시안(대칭, 양의 준정부호), m은 꼭짓점별 집중 질량(면적/3 합) [m²].

    삼각형 (i, j, k)의 꼭짓점 k 각도 θ에 대해 반대쪽 변 (i, j)에 cot(θ)/2를 더한다.
    P1 유한요소로 ∫∇f·∇g dA를 이산화한 강성 행렬과 같다.
    """
    V, F = mesh.vertices, mesh.faces
    n = mesh.n_vertices
    if F.shape[0] == 0:
        raise ValueError("cotan_laplacian: 면(faces)이 없는 메시")
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        i, j, k = F[:, a], F[:, b], F[:, c]
        u, v = V[i] - V[k], V[j] - V[k]  # 꼭짓점 k에서 i, j로 가는 변
        cross = np.linalg.norm(np.cross(u, v), axis=1)
        cot = np.einsum("ij,ij->i", u, v) / np.maximum(cross, 1e-30)
        rows += [i, j]
        cols += [j, i]
        vals += [-0.5 * cot, -0.5 * cot]
    off = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    L = off - sp.diags(np.asarray(off.sum(axis=1)).ravel())

    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    mass = np.bincount(F.ravel(), weights=np.repeat(area / 3.0, 3), minlength=n)
    return L.tocsr(), mass


def eigenmodes(mesh: SurfaceMesh, n_modes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """작은 고유값부터 n_modes + 1개(상수 모드 포함)를 구한다.

    반환: (lam (K,), phi (N, K), mass (N,)). phi는 M-정규직교(phiᵀ M phi = I).
    """
    L, mass = cotan_laplacian(mesh)
    n = mesh.n_vertices
    k = min(n_modes + 1, n)
    if n <= DENSE_MAX_N:
        lam, phi = scipy.linalg.eigh(L.toarray(), np.diag(mass), subset_by_index=[0, k - 1])
    else:
        # 상수 모드 때문에 L이 특이 행렬이라 sigma를 0보다 살짝 아래에 둔다
        lam, phi = scipy.sparse.linalg.eigsh(L, k=k, M=sp.diags(mass).tocsc(), sigma=-1e-6, which="LM")
        order = np.argsort(lam)
        lam, phi = lam[order], phi[:, order]
    return np.clip(lam, 0.0, None), phi, mass


def matern_spectrum(lam: np.ndarray, lengthscale_m: float, nu: float, dim: int = 2) -> np.ndarray:
    """정규화 전 Matérn 스펙트럼 밀도 S(λ) ∝ (2ν/ℓ² + λ)^-(ν + d/2). 표면이므로 d = 2."""
    return (2.0 * nu / lengthscale_m**2 + lam) ** (-(nu + dim / 2.0))
