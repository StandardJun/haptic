"""Perception baseline: 완만한 곡면 메시, 강성 표(yaml), 혼동 행렬 기반 장기 확률.

- 강성 표: perception/organ_priors.yaml (문헌 근거 MRE/SWE 통합 표).
아직 남은 항목
- 실제 분류기: 지금은 임시 혼동 행렬(perception/artifacts/confusion_placeholder.json)에서 샘플링만 한다.
- 3D 표면 복원: baseline 메시는 정답 메시(+ 선택적 꼭짓점 잡음)를 그대로 쓴다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from haptic.contracts import ORGANS, OrganPrior, Scene, SurfaceMesh
from perception.mock import adjacency_from_faces

_HERE = Path(__file__).resolve().parent
DEFAULT_TABLE = _HERE / "organ_priors.yaml"
DEFAULT_CONFUSION = _HERE / "artifacts" / "confusion_placeholder.json"


def make_dome_mesh(
    size_m: float = 0.06,
    n: int = 31,
    curvature_radius_m: float = 0.06,
    noise_m: float = 0.0,
    seed: int = 0,
    mesh_id: str | None = None,
) -> SurfaceMesh:
    """구면 캡 조각: (x, y) 정사각 격자를 반지름 curvature_radius_m인 구 위에 올린다. 꼭대기가 z = 0.

    noise_m > 0이면 꼭짓점에 법선 방향 잡음을 더한다(표면 복원 오차의 기준선).
    법선은 잡음 전의 해석해(구 중심에서 바깥 방향)를 쓴다.
    """
    Rc = curvature_radius_m
    if size_m / np.sqrt(2) >= Rc:
        raise ValueError("size_m이 곡률 반지름에 비해 너무 크다")
    xs = np.linspace(-size_m / 2, size_m / 2, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    x, y = X.ravel(), Y.ravel()
    zc = np.sqrt(Rc**2 - x**2 - y**2)  # 구 중심 기준 높이
    normals = np.column_stack([x, y, zc]) / Rc
    vertices = np.column_stack([x, y, zc - Rc]).astype(np.float64)
    if noise_m > 0:
        vertices = vertices + normals * np.random.default_rng(seed).normal(0.0, noise_m, size=(n * n, 1))

    idx = np.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])]).astype(np.int64)
    return SurfaceMesh(
        mesh_id=mesh_id or f"dome_{n}x{n}_{size_m * 1000:.0f}mm_R{Rc * 1000:.0f}mm",
        vertices=vertices,
        faces=faces,
        normals=normals.astype(np.float64),
        adjacency=adjacency_from_faces(faces, n * n),
    )


class ConfusionPerception:
    """강성 표(yaml)와 분류기 혼동 행렬로 OrganPrior를 만든다.

    mode
    - classifier: 정답 장기의 혼동 행렬 행에서 "분류기 출력"을 하나 뽑고, 그 출력이 나왔을 때
      실제 장기가 무엇일지의 확률 P(실제 | 출력)을 organ_probs로 준다(장기 사전확률은 균등 가정).
    - oracle: 정답 장기 확률 1
    - flat: 사전 없음. 모든 장기에 같은 평균과 아주 넓은 표준편차(1.0)
    """

    def __init__(self, mode: str = "classifier", table_path: str | None = None, confusion_path: str | None = None, seed: int = 0):
        if mode not in ("classifier", "oracle", "flat"):
            raise ValueError(f"mode {mode!r}: classifier, oracle, flat 중 하나")
        self.mode, self.seed = mode, seed
        with open(table_path or DEFAULT_TABLE, encoding="utf-8") as f:
            t = yaml.safe_load(f)
        self.mu = {o: float(t["organs"][o]["mu_logE"]) for o in ORGANS}
        self.sd = {o: float(t["organs"][o]["sd_logE"]) for o in ORGANS}
        self.k = float(t["abnormal_ratio"])
        sources = {t["organs"][o]["source"] for o in ORGANS} | {t["abnormal_ratio_source"]}
        self.source = "; ".join(sorted(sources))
        with open(confusion_path or DEFAULT_CONFUSION, encoding="utf-8") as f:
            c = json.load(f)
        order = [c["labels"].index(o) for o in ORGANS]
        C = np.asarray(c["rows_true_cols_pred"], dtype=float)[np.ix_(order, order)]
        self.confusion = C / C.sum(axis=1, keepdims=True)

    def table(self) -> OrganPrior:
        """장기별 정상 강성 표(장면 생성용). 장기 확률은 균등."""
        return OrganPrior(
            organ_probs={o: 1.0 / len(ORGANS) for o in ORGANS},
            mu_logE=dict(self.mu),
            sd_logE=dict(self.sd),
            abnormal_ratio=self.k,
            source=self.source,
        )

    def for_scene(self, scene: Scene) -> OrganPrior:
        prior = self.table()
        if self.mode == "oracle":
            prior.organ_probs = {o: float(o == scene.organ) for o in ORGANS}
        elif self.mode == "flat":
            mu = float(np.mean(list(self.mu.values())))
            prior.mu_logE = {o: mu for o in ORGANS}
            prior.sd_logE = {o: 1.0 for o in ORGANS}
        else:
            rng = np.random.default_rng([self.seed, scene.scene_id])
            pred = rng.choice(len(ORGANS), p=self.confusion[ORGANS.index(scene.organ)])
            post = self.confusion[:, pred] / self.confusion[:, pred].sum()
            prior.organ_probs = {o: float(p) for o, p in zip(ORGANS, post)}
        return prior
