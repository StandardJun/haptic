"""A 3D 표면 복원 및 실제 CT 장기 메시(AMOS v2) 제공 모듈.

- `amos_liver`: AMOS v2 공개 CT 간 주석(`amos_0127`)에서 추출한 실제 장기 표면 메시(2,490 꼭짓점, CC BY-SA 4.0).
- `reconstruct_surface_from_depth`: 가상 카메라(또는 Isaac Sim) depth 영상으로부터
  잡음·가림을 처리하여 점군 → 구조화 삼각화 → Taubin 스무딩 → 바깥 법선/CSR 인접 행렬을 갖춘
  `SurfaceMesh`(목표 2,000~5,000 꼭짓점)를 복원한다.

실행:
    python -X utf8 -m perception.surface_recon
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from haptic.contracts import PressCommand, SurfaceMesh
from perception.camera import PinholeCamera
from perception.demo_projection import make_occluder
from perception.mock import adjacency_from_faces
from perception.raycast import render_scene

DEFAULT_LIVER_OBJ = Path(__file__).resolve().parent / "artifacts" / "amos_0127_liver.obj"
SOURCE_AMOS_LIVER_NPZ = Path("data/sim_amos/rendered/meshes/amos_0127_liver.npz")
DEFAULT_OUT = Path("results/perception_surface_recon")
DOCS_FIGS = Path("docs/figs")


def export_mesh_obj(mesh: SurfaceMesh, path: Path | str, header_lines: Sequence[str] = ()) -> Path:
    """SurfaceMesh를 경량 Wavefront OBJ 텍스트 파일로 내보낸다(단위 m, 꼭짓점 법선 포함)."""
    mesh.validate()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {line}" for line in header_lines]
    for vx, vy, vz in mesh.vertices:
        lines.append(f"v {vx:.7f} {vy:.7f} {vz:.7f}")
    for nx, ny, nz in mesh.normals:
        lines.append(f"vn {nx:.7f} {ny:.7f} {nz:.7f}")
    for a, b, c in mesh.faces + 1:
        lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def load_mesh_obj(path: Path | str = DEFAULT_LIVER_OBJ, mesh_id: str | None = None) -> SurfaceMesh:
    """Wavefront OBJ 파일에서 SurfaceMesh를 읽는다."""
    p = Path(path)
    verts: list[list[float]] = []
    norms: list[list[float]] = []
    faces: list[list[int]] = []
    with open(p, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "vn":
                norms.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f":
                tri = [int(tok.split("/")[0]) - 1 for tok in parts[1:4]]
                faces.append(tri)
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if len(norms) == len(verts):
        n_arr = np.asarray(norms, dtype=np.float64)
        n_arr = n_arr / np.maximum(np.linalg.norm(n_arr, axis=1, keepdims=True), 1e-12)
    else:
        n_arr = _compute_vertex_normals(v_arr, f_arr)
    mesh = SurfaceMesh(
        mesh_id=mesh_id or p.stem,
        vertices=v_arr,
        faces=f_arr,
        normals=n_arr,
        adjacency=adjacency_from_faces(f_arr, len(v_arr)),
    )
    mesh.validate()
    return mesh


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(vertices, dtype=np.float64)
    for col in faces.T:
        np.add.at(vn, col, fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(lens, 1e-12)


def make_amos_liver_mesh(noise_m: float = 0.0, seed: int = 0, mesh_id: str | None = None) -> SurfaceMesh:
    """AMOS v2 실제 CT 간 표면 메시(amos_0127, 2,490 꼭짓점)를 로드한다.

    noise_m > 0이면 꼭짓점 법선 방향으로 가우시안 잡음을 더하고 법선을 재계산한다(기준선 오차 모형).
    """
    mesh = load_mesh_obj(DEFAULT_LIVER_OBJ, mesh_id=mesh_id or "amos_0127_liver")
    if noise_m > 0.0:
        rng = np.random.default_rng(seed)
        verts = mesh.vertices + mesh.normals * rng.normal(0.0, float(noise_m), size=(mesh.n_vertices, 1))
        normals = _compute_vertex_normals(verts, mesh.faces)
        mesh = SurfaceMesh(
            mesh_id=mesh.mesh_id,
            vertices=verts.astype(np.float64),
            faces=mesh.faces,
            normals=normals.astype(np.float64),
            adjacency=mesh.adjacency,
        )
        mesh.validate()
    return mesh


def make_virtual_camera(
    mesh: SurfaceMesh,
    view_dir: Sequence[float] = (0.30, 1.0, 0.48),
    width: int = 160,
    height: int = 128,
    focal_px: float = 142.0,
    distance_factor: float = 1.45,
) -> PinholeCamera:
    """장기 중심을 향하는 가상 핀홀 카메라를 생성한다."""
    centre = 0.5 * (mesh.vertices.max(axis=0) + mesh.vertices.min(axis=0))
    extent = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    direction = np.asarray(view_dir, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = centre + direction * (float(distance_factor) * extent)
    return PinholeCamera.look_at(eye, centre, width=int(width), height=int(height), focal_px=float(focal_px))


def render_depth_with_noise(
    mesh: SurfaceMesh,
    camera: PinholeCamera,
    *,
    noise_m: float = 0.0,
    occluded: bool = False,
    dropout_rate: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """가상 카메라로 깊이 영상을 렌더링하고 가림판·가우시안 깊이 잡음·결측을 적용한다."""
    surfaces = [mesh, make_occluder(camera)] if occluded else [mesh]
    hit = render_scene(surfaces, camera)
    valid = (hit.geometry_id == 0) & np.isfinite(hit.depth_m) & (hit.depth_m > 0.0)
    depth = np.where(valid, hit.depth_m, np.inf).astype(np.float64)
    rng = np.random.default_rng(seed)
    if dropout_rate > 0.0:
        drop = rng.random(size=valid.shape) < float(dropout_rate)
        valid &= ~drop
        depth[~valid] = np.inf
    if noise_m > 0.0:
        depth[valid] += rng.normal(0.0, float(noise_m), size=int(valid.sum()))
        depth[valid] = np.maximum(depth[valid], 1e-4)
    return depth, valid


def _bilateral_depth_filter(depth: np.ndarray, valid: np.ndarray, sigma_s: float, sigma_z: float) -> np.ndarray:
    """경계 보존 양방향 깊이 필터: 깊이 단차(> 3 * sigma_z)는 섞지 않는다."""
    if sigma_s <= 0.0 or sigma_z <= 0.0:
        return depth.copy()
    h, w = depth.shape
    safe_depth = np.where(valid, depth, 0.0)
    radius = max(1, int(np.ceil(2.0 * sigma_s)))
    acc_num = np.zeros_like(depth, dtype=np.float64)
    acc_den = np.zeros_like(depth, dtype=np.float64)
    inv_2s2 = 0.5 / (sigma_s**2)
    inv_2z2 = 0.5 / (sigma_z**2)
    jump = 3.0 * sigma_z

    for dy in range(-radius, radius + 1):
        y0_src = max(0, -dy)
        y1_src = min(h, h - dy)
        y0_dst = max(0, dy)
        y1_dst = min(h, h + dy)
        for dx in range(-radius, radius + 1):
            x0_src = max(0, -dx)
            x1_src = min(w, w - dx)
            x0_dst = max(0, dx)
            x1_dst = min(w, w + dx)

            v_nb = valid[y0_src:y1_src, x0_src:x1_src]
            v_ct = valid[y0_dst:y1_dst, x0_dst:x1_dst]
            both = v_nb & v_ct
            d_nb = safe_depth[y0_src:y1_src, x0_src:x1_src]
            d_ct = safe_depth[y0_dst:y1_dst, x0_dst:x1_dst]
            diff = np.abs(d_nb - d_ct)
            ok = both & (diff <= jump)
            wt = np.where(ok, np.exp(-(dx * dx + dy * dy) * inv_2s2 - (diff * diff) * inv_2z2), 0.0)
            acc_num[y0_dst:y1_dst, x0_dst:x1_dst] += wt * np.where(ok, d_nb, 0.0)
            acc_den[y0_dst:y1_dst, x0_dst:x1_dst] += wt

    out = depth.copy()
    mask = valid & (acc_den > 1e-12)
    out[mask] = acc_num[mask] / acc_den[mask]
    return out


def _taubin_smooth(vertices: np.ndarray, adjacency, iterations: int = 3, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """수축 없는 Taubin 표면 스무딩(lambda > 0 수축 + mu < 0 팽창 쌍)."""
    if iterations <= 0:
        return vertices
    deg = np.asarray(adjacency.sum(axis=1)).ravel()
    deg_safe = np.maximum(deg, 1.0)
    v = vertices.copy()
    for _ in range(iterations):
        for factor in (lam, mu):
            nb_mean = (adjacency @ v) / deg_safe[:, None]
            has_nb = deg > 0
            v[has_nb] = v[has_nb] + factor * (nb_mean[has_nb] - v[has_nb])
    return v


def reconstruct_surface_from_depth(
    depth_m: np.ndarray,
    camera: PinholeCamera,
    *,
    valid_mask: np.ndarray | None = None,
    target_vertices: int = 2500,
    max_edge_factor: float = 3.0,
    taubin_iters: int = 3,
    bilateral_sigma_s: float = 1.0,
    bilateral_sigma_z: float = 0.004,
    mesh_id: str = "reconstructed_surface",
) -> SurfaceMesh:
    """단일 깊이 영상(m) + 카메라 파라미터로부터 HAPTIC SurfaceMesh를 복원한다(Isaac depth 호환)."""
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.shape != (camera.height, camera.width):
        raise ValueError(f"depth 크기 {depth.shape} != camera ({camera.height}, {camera.width})")
    valid = np.isfinite(depth) & (depth > 0.0)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    n_valid_raw = int(valid.sum())
    if n_valid_raw < 16:
        raise ValueError(f"유효 깊이 픽셀 부족: {n_valid_raw}")

    if bilateral_sigma_s > 0.0 and bilateral_sigma_z > 0.0:
        depth_filt = _bilateral_depth_filter(depth, valid, bilateral_sigma_s, bilateral_sigma_z)
    else:
        depth_filt = depth

    # 목표 꼭짓점 수(target_vertices)에 맞춰 구조화 격자 간격 결정
    stride = max(1, int(np.floor(np.sqrt(n_valid_raw / max(int(target_vertices), 1)))))
    sub_valid = valid[::stride, ::stride]
    if int(sub_valid.sum()) < max(16, int(0.6 * target_vertices)) and stride > 1:
        stride -= 1
        sub_valid = valid[::stride, ::stride]
    sub_depth = depth_filt[::stride, ::stride]

    sh, sw = sub_depth.shape
    ys, xs = np.nonzero(sub_valid)
    uv = np.column_stack([xs * stride, ys * stride]).astype(np.float64)
    pts_cam = camera.ray_directions(uv) * sub_depth[ys, xs, None]
    rot = camera.T_cw[:3, :3]
    trans = camera.T_cw[:3, 3]
    pts_world = (pts_cam - trans) @ rot  # T_cw^-1

    idx_grid = np.full((sh, sw), -1, dtype=np.int64)
    idx_grid[ys, xs] = np.arange(len(pts_world), dtype=np.int64)

    # 4개 인접 유효 픽셀로 삼각형 쌍 생성
    i00 = idx_grid[:-1, :-1]
    i01 = idx_grid[:-1, 1:]
    i10 = idx_grid[1:, :-1]
    i11 = idx_grid[1:, 1:]
    quad_ok = (i00 >= 0) & (i01 >= 0) & (i10 >= 0) & (i11 >= 0)
    if not np.any(quad_ok):
        raise ValueError("유효한 사각 격자 셀이 없어 삼각화할 수 없음")

    t1 = np.column_stack([i00[quad_ok], i10[quad_ok], i11[quad_ok]])
    t2 = np.column_stack([i00[quad_ok], i11[quad_ok], i01[quad_ok]])
    faces = np.vstack([t1, t2]).astype(np.int64)

    # 가림/외곽 깊이 단차를 잇는 비정상 긴 삼각형 변 제거
    tri_pts = pts_world[faces]
    e01 = np.linalg.norm(tri_pts[:, 1] - tri_pts[:, 0], axis=1)
    e12 = np.linalg.norm(tri_pts[:, 2] - tri_pts[:, 1], axis=1)
    e20 = np.linalg.norm(tri_pts[:, 0] - tri_pts[:, 2], axis=1)
    max_e = np.maximum.reduce([e01, e12, e20])
    med_e = float(np.median(max_e))
    faces = faces[max_e <= max_edge_factor * med_e]
    if len(faces) == 0:
        raise ValueError("깊이 단차 필터 후 남은 삼각형이 없음")

    # 최대 연결 성분 유지 및 미사용 꼭짓점 정리
    adj_full = adjacency_from_faces(faces, len(pts_world))
    n_comp, labels = connected_components(adj_full, directed=False)
    if n_comp > 1:
        counts = np.bincount(labels)
        keep_comp = int(np.argmax(counts))
        vert_mask = labels == keep_comp
        face_keep = np.all(vert_mask[faces], axis=1)
        faces = faces[face_keep]
    used_verts = np.unique(faces)
    remap = np.full(len(pts_world), -1, dtype=np.int64)
    remap[used_verts] = np.arange(len(used_verts), dtype=np.int64)
    verts = pts_world[used_verts].astype(np.float64)
    faces = remap[faces].astype(np.int64)

    adj = adjacency_from_faces(faces, len(verts))
    if taubin_iters > 0:
        verts = _taubin_smooth(verts, adj, iterations=int(taubin_iters))

    # 삼각형 감긴 방향과 꼭짓점 법선을 카메라 쪽(바깥 방향)으로 일관 정렬
    tri = verts[faces]
    centroids = tri.mean(axis=1)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    to_cam = camera.centre_world[None, :] - centroids
    flip_tri = np.einsum("ij,ij->i", fn, to_cam) < 0.0
    if np.any(flip_tri):
        faces[flip_tri] = faces[flip_tri][:, ::-1]
    normals = _compute_vertex_normals(verts, faces)
    wrong = np.einsum("ij,ij->i", normals, camera.centre_world[None, :] - verts) < 0.0
    if np.any(wrong):
        normals[wrong] *= -1.0

    mesh = SurfaceMesh(
        mesh_id=mesh_id,
        vertices=verts.astype(np.float64),
        faces=faces.astype(np.int64),
        normals=normals.astype(np.float64),
        adjacency=adj,
    )
    mesh.validate()
    return mesh


def make_reconstructed_liver_mesh(
    noise_m: float = 0.001,
    occluded: bool = False,
    target_vertices: int = 2500,
    width: int = 160,
    height: int = 128,
    focal_px: float = 142.0,
    seed: int = 0,
    mesh_id: str | None = None,
) -> SurfaceMesh:
    """AMOS 실제 간 메시의 가상 깊이 영상에서 잡음·가림을 포함해 3D 표면을 복원한다."""
    gt = make_amos_liver_mesh()
    camera = make_virtual_camera(gt, width=width, height=height, focal_px=focal_px)
    depth, valid = render_depth_with_noise(gt, camera, noise_m=noise_m, occluded=occluded, seed=seed)
    bilateral_z = max(0.004, 3.0 * float(noise_m))
    taubin_iters = 0 if noise_m == 0.0 else 3
    return reconstruct_surface_from_depth(
        depth,
        camera,
        valid_mask=valid,
        target_vertices=target_vertices,
        taubin_iters=taubin_iters,
        bilateral_sigma_s=1.0 if noise_m > 0.0 else 0.0,
        bilateral_sigma_z=bilateral_z,
        mesh_id=mesh_id or f"reconstructed_liver_{int(round(noise_m * 1000))}mm",
    )


def _point_to_triangles_distance(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """각 점 p_i와 해당 삼각형 (a_i, b_i, c_i) 사이 정확한 최단 유클리드 거리(Ericson 알고리즘)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab = b - a
    ac = c - a
    ap = points - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = points - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = points - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    closest = np.empty_like(points)
    done = np.zeros(len(points), dtype=bool)

    # Vertex A
    m = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m] = a[m]
    done |= m

    # Vertex B
    m = (~done) & (d3 >= 0.0) & (d4 <= d3)
    closest[m] = b[m]
    done |= m

    # Edge AB
    m = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v = np.divide(d1, d1 - d3, out=np.zeros_like(d1), where=(d1 - d3) != 0)
    closest[m] = a[m] + v[m, None] * ab[m]
    done |= m

    # Vertex C
    m = (~done) & (d6 >= 0.0) & (d5 <= d6)
    closest[m] = c[m]
    done |= m

    # Edge AC
    m = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w = np.divide(d2, d2 - d6, out=np.zeros_like(d2), where=(d2 - d6) != 0)
    closest[m] = a[m] + w[m, None] * ac[m]
    done |= m

    # Edge BC
    m = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = np.divide(d4 - d3, (d4 - d3) + (d5 - d6), out=np.zeros_like(d4), where=((d4 - d3) + (d5 - d6)) != 0)
    closest[m] = b[m] + w_bc[m, None] * (c[m] - b[m])
    done |= m

    # Face interior
    m = ~done
    denom = va + vb + vc
    denom_safe = np.where(denom != 0.0, denom, 1.0)
    v_f = vb / denom_safe
    w_f = vc / denom_safe
    closest[m] = a[m] + v_f[m, None] * ab[m] + w_f[m, None] * ac[m]
    return np.linalg.norm(points - closest, axis=1)


def vertex_surface_errors(recon: SurfaceMesh, gt: SurfaceMesh, k_neighbors: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """복원 메시 꼭짓점별 정답 메시까지의 표면 거리[m]와 법선 각도 오차[deg]를 계산한다."""
    tree = cKDTree(gt.vertices)
    _, nn_idx = tree.query(recon.vertices, k=min(k_neighbors, gt.n_vertices))
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]

    # 각 GT 꼭짓점의 인접 면 목록
    inc: list[list[int]] = [[] for _ in range(gt.n_vertices)]
    for f_id, (a, b, c) in enumerate(gt.faces):
        inc[a].append(f_id)
        inc[b].append(f_id)
        inc[c].append(f_id)

    best_dist = np.full(recon.n_vertices, np.inf, dtype=np.float64)
    pair_v: list[int] = []
    pair_f: list[int] = []
    for vi in range(recon.n_vertices):
        cand_faces: set[int] = set()
        for gi in nn_idx[vi]:
            cand_faces.update(inc[int(gi)])
        for fid in cand_faces:
            pair_v.append(vi)
            pair_f.append(fid)

    if pair_v:
        pv = np.asarray(pair_v, dtype=np.int64)
        pf = np.asarray(pair_f, dtype=np.int64)
        dists = _point_to_triangles_distance(recon.vertices[pv], gt.vertices[gt.faces[pf]])
        np.minimum.at(best_dist, pv, dists)

    dots = np.einsum("ij,ij->i", recon.normals, gt.normals[nn_idx[:, 0]])
    angles_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return best_dist, angles_deg


def evaluate_reconstruction(recon: SurfaceMesh, gt: SurfaceMesh) -> dict[str, float]:
    """복원 메시의 표면 거리 오차(mm) 및 법선 각도 오차(deg) 요약 통계를 반환한다."""
    dists_m, angles_deg = vertex_surface_errors(recon, gt)
    dists_mm = dists_m * 1000.0
    dots = np.einsum("ij,ij->i", recon.normals, gt.normals[cKDTree(gt.vertices).query(recon.vertices, k=1)[1]])
    return {
        "n_vertices": int(recon.n_vertices),
        "n_faces": int(len(recon.faces)),
        "dist_mean_mm": float(np.mean(dists_mm)),
        "dist_median_mm": float(np.median(dists_mm)),
        "dist_rmse_mm": float(np.sqrt(np.mean(dists_mm**2))),
        "dist_p95_mm": float(np.percentile(dists_mm, 95)),
        "dist_max_mm": float(np.max(dists_mm)),
        "normal_mean_deg": float(np.mean(angles_deg)),
        "normal_median_deg": float(np.median(angles_deg)),
        "normal_p95_deg": float(np.percentile(angles_deg, 95)),
        "flipped_normal_frac": float(np.mean(dots < 0.0)),
    }


def _downstream_palpation_check(meshes: dict[str, SurfaceMesh], n_scenes: int = 20, budget: int = 20) -> list[dict[str, Any]]:
    from contact.mock import HertzLSEstimator, MockSceneGenerator
    from contact.surrogate import SurrogateTissue
    from explore.metrics import evaluate
    from explore.policies import StraddlePolicy
    from mapping.graph_gp import GraphGPMapper
    from perception.calibrated_prior import SegFormerPrior

    prior_provider = SegFormerPrior(mode="classifier", domain="real", seed=0)
    table = prior_provider.table()
    tissue = SurrogateTissue(seed=0)
    est = HertzLSEstimator()
    rows = []
    for name, mesh in meshes.items():
        scenes = MockSceneGenerator(organs=("liver",)).generate(mesh, table, n_scenes, seed=20261128)
        dices, dets, rmses, fps = [], [], [], []
        t0 = time.perf_counter()
        mapper = GraphGPMapper(n_modes=150)
        for scene in scenes:
            prior = prior_provider.for_scene(scene)
            tissue.reset(scene, mesh)
            smap = mapper.reset(mesh, prior)
            policy = StraddlePolicy(seed=0)
            policy.reset(mesh, prior)
            for step in range(budget):
                v = policy.select(smap, mesh, prior, budget - step)
                res = tissue.press(PressCommand(scene.scene_id, v, 0.004, 1.0))
                res.validate()
                obs = est(res)
                smap = mapper.update(obs)
            smap.validate(mesh.n_vertices)
            ev = evaluate(smap, scene, abnormal_ratio=prior.abnormal_ratio)
            if scene.gt_abnormal.any() and np.isfinite(ev["dice"]):
                dices.append(ev["dice"])
            if np.isfinite(ev["detected"]):
                dets.append(ev["detected"])
            rmses.append(ev["logE_rmse"])
            if np.isfinite(ev["clean_scene_false_positive"]):
                fps.append(ev["clean_scene_false_positive"])
        elapsed = time.perf_counter() - t0
        rows.append({
            "mesh_condition": name,
            "n_vertices": mesh.n_vertices,
            "n_scenes": n_scenes,
            "budget": budget,
            "dice_mean": float(np.mean(dices)) if dices else float("nan"),
            "detect_rate": float(np.mean(dets)) if dets else float("nan"),
            "logE_rmse": float(np.mean(rmses)),
            "clean_fp": float(np.mean(fps)) if fps else 0.0,
            "elapsed_s": elapsed,
        })
    return rows


def plot_surface_recon(
    records: list[dict[str, Any]],
    recon_vis: SurfaceMesh,
    gt: SurfaceMesh,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    conditions = [
        ("vertex_noise_baseline", "Baseline (GT + vertex noise)", "#7F7F7F", "o--"),
        ("depth_recon_clear", "Depth Recon (Clear)", "#0072B2", "s-"),
        ("depth_recon_occluded", "Depth Recon (Occluded)", "#D55E00", "^-"),
    ]

    # Panel A: Surface RMSE [mm]
    ax = axes[0]
    for key, lbl, col, style in conditions:
        sub = sorted([r for r in records if r["condition"] == key], key=lambda x: x["noise_mm"])
        xs = [r["noise_mm"] for r in sub]
        ys = [r["dist_rmse_mm"] for r in sub]
        ax.plot(xs, ys, style, color=col, lw=1.8, markersize=6, label=lbl)
    ax.set_xlabel("Input depth / vertex noise std [mm]")
    ax.set_ylabel("Surface distance RMSE [mm]")
    ax.set_title("A. Surface Reconstruction Error vs. Noise", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Normal angular error [deg]
    ax = axes[1]
    for key, lbl, col, style in conditions:
        sub = sorted([r for r in records if r["condition"] == key], key=lambda x: x["noise_mm"])
        xs = [r["noise_mm"] for r in sub]
        ys = [r["normal_mean_deg"] for r in sub]
        ax.plot(xs, ys, style, color=col, lw=1.8, markersize=6, label=lbl)
    ax.set_xlabel("Input depth / vertex noise std [mm]")
    ax.set_ylabel("Mean normal angle error [deg]")
    ax.set_title("B. Outward Normal Error vs. Noise", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel C: Error map on reconstructed occluded liver (1.0 mm noise)
    ax = axes[2]
    dists_m, _ = vertex_surface_errors(recon_vis, gt)
    dists_mm = dists_m * 1000.0
    pts_mm = recon_vis.vertices * 1000.0
    sc = ax.scatter(
        pts_mm[:, 0],
        pts_mm[:, 2],
        c=dists_mm,
        s=5.0,
        cmap="viridis",
        vmin=0.0,
        vmax=float(np.percentile(dists_mm, 98)),
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Z [mm]")
    ax.set_title(f"C. Reconstructed Occluded Liver (1.0 mm, V={recon_vis.n_vertices})", fontsize=10.5)
    ax.grid(alpha=0.2)
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Surface error [mm]")

    fig.suptitle("AMOS Real CT Liver (amos_0127) Depth-to-Surface Reconstruction Evaluation", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def ensure_exported_liver_obj() -> Path:
    """필요 시 data/sim_amos의 amos_0127_liver.npz를 경량 OBJ로 내보내고 왕복 일치를 검증한다."""
    if DEFAULT_LIVER_OBJ.is_file():
        return DEFAULT_LIVER_OBJ
    if not SOURCE_AMOS_LIVER_NPZ.is_file():
        raise FileNotFoundError(f"OBJ와 원본 NPZ 모두 없음: {DEFAULT_LIVER_OBJ}, {SOURCE_AMOS_LIVER_NPZ}")
    with np.load(SOURCE_AMOS_LIVER_NPZ) as data:
        faces = data["faces"]
        vertices = data["vertices"]
        src_mesh = SurfaceMesh(
            "amos_0127_liver",
            vertices,
            faces,
            data["normals"],
            adjacency_from_faces(faces, len(vertices)),
        )
    export_mesh_obj(
        src_mesh,
        DEFAULT_LIVER_OBJ,
        header_lines=[
            "HAPTIC Part A real CT organ surface mesh: human liver (amos_0127)",
            "Source: AMOS v2 public dataset (Ji et al., https://doi.org/10.5281/zenodo.7262581), License: CC BY-SA 4.0",
            "Units: meters (SI), centered at bounding-box midpoint, outward unit vertex normals",
        ],
    )
    reloaded = load_mesh_obj(DEFAULT_LIVER_OBJ)
    v_diff = float(np.max(np.abs(reloaded.vertices - src_mesh.vertices)))
    n_diff = float(np.max(np.abs(reloaded.normals - src_mesh.normals)))
    if v_diff > 1e-6 or n_diff > 1e-5 or not np.array_equal(reloaded.faces, src_mesh.faces):
        raise ValueError(f"OBJ 왕복 오차 초과: v_diff={v_diff}, n_diff={n_diff}")
    return DEFAULT_LIVER_OBJ


def run(out_dir: Path = DEFAULT_OUT, docs_figs: Path = DOCS_FIGS) -> dict[str, Any]:
    ensure_exported_liver_obj()
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_figs.mkdir(parents=True, exist_ok=True)

    gt = make_amos_liver_mesh()
    n_comp, _ = connected_components(gt.adjacency, directed=False)
    print(f"Loaded {DEFAULT_LIVER_OBJ}: V={gt.n_vertices}, F={len(gt.faces)}, components={n_comp}", flush=True)

    noise_levels_mm = (0.0, 0.5, 1.0, 2.0)
    records: list[dict[str, Any]] = []
    recon_occ_1mm: SurfaceMesh | None = None
    recon_clr_1mm: SurfaceMesh | None = None

    for n_mm in noise_levels_mm:
        n_m = n_mm / 1000.0
        # 1) Vertex-noise baseline
        noisy_gt = make_amos_liver_mesh(noise_m=n_m, seed=0)
        m_base = evaluate_reconstruction(noisy_gt, gt)
        records.append({"condition": "vertex_noise_baseline", "noise_mm": n_mm, **m_base})

        # 2) Depth reconstruction (clear)
        rec_clr = make_reconstructed_liver_mesh(noise_m=n_m, occluded=False, seed=0)
        m_clr = evaluate_reconstruction(rec_clr, gt)
        records.append({"condition": "depth_recon_clear", "noise_mm": n_mm, **m_clr})

        # 3) Depth reconstruction (occluded)
        rec_occ = make_reconstructed_liver_mesh(noise_m=n_m, occluded=True, seed=0)
        m_occ = evaluate_reconstruction(rec_occ, gt)
        records.append({"condition": "depth_recon_occluded", "noise_mm": n_mm, **m_occ})

        if abs(n_mm - 1.0) < 1e-9:
            recon_clr_1mm = rec_clr
            recon_occ_1mm = rec_occ

    assert recon_occ_1mm is not None and recon_clr_1mm is not None

    # 4) Downstream HAPTIC palpation verification
    palpation = _downstream_palpation_check(
        {
            "amos_liver_gt": gt,
            "reconstructed_liver_clear_1mm": recon_clr_1mm,
            "reconstructed_liver_occluded_1mm": recon_occ_1mm,
        },
        n_scenes=20,
        budget=20,
    )

    fig_path = out_dir / "surface_recon_eval.png"
    plot_surface_recon(records, recon_occ_1mm, gt, fig_path)
    shutil.copy2(fig_path, docs_figs / "perception_surface_recon.png")

    summary = {"gt_mesh": {"vertices": gt.n_vertices, "faces": len(gt.faces), "components": int(n_comp)}, "records": records, "palpation": palpation}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                          encoding="utf-8")

    lines = [
        "# AMOS Real Liver Surface Reconstruction Evaluation",
        "",
        "| 조건 | 입력 잡음 (mm) | 꼭짓점 수 | 면 수 | 평균 거리 (mm) | RMSE (mm) | P95 (mm) | 법선 오차 (deg) | 반전율 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        lines.append(
            f"| {r['condition']} | {r['noise_mm']:.1f} | {r['n_vertices']} | {r['n_faces']} | "
            f"{r['dist_mean_mm']:.3f} | {r['dist_rmse_mm']:.3f} | {r['dist_p95_mm']:.3f} | "
            f"{r['normal_mean_deg']:.2f} | {r['flipped_normal_frac']:.4f} |"
        )
    lines.extend(["", "## Downstream HAPTIC Palpation (gp_straddle + GraphGPMapper + SegFormerPrior, 20 scenes @ budget 20)"])
    lines.append("| 메시 조건 | 꼭짓점 수 | Dice | 탐지율 | logE RMSE | 깨끗한 장면 오탐 | 소요(s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in palpation:
        lines.append(
            f"| {p['mesh_condition']} | {p['n_vertices']} | {p['dice_mean']:.3f} | {p['detect_rate']:.3f} | "
            f"{p['logE_rmse']:.4f} | {p['clean_fp']:.3f} | {p['elapsed_s']:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(out_dir=parser.parse_args().out)


if __name__ == "__main__":
    main()
