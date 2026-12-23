"""학습·보정된 SegFormer-B0 테스트 혼동 행렬 기반 OrganPrior 제공자.

PyTorch 없이 순수 NumPy + JSON/YAML만 사용하여 에피소드 루프에 연결된다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from haptic.contracts import ORGANS, OrganPrior, Scene
from perception.baseline import ConfusionPerception

DEFAULT_SEGFORMER_CONFUSION = Path(__file__).resolve().parent / "artifacts" / "confusion.json"


class SegFormerPrior(ConfusionPerception):
    """SegFormer-B0 독립 테스트 혼동 행렬과 문헌 강성 표로 OrganPrior를 만든다.

    domain:
      - "real": DSAD 독립 테스트 8수술(3,328 표적) 혼동 행렬 사용
      - "sim":  AMOS CT 생성 독립 테스트 4환자(256 표적) 혼동 행렬 사용
    """

    def __init__(
        self,
        mode: str = "classifier",
        domain: str = "real",
        table_path: str | None = None,
        confusion_path: str | None = None,
        seed: int = 0,
    ):
        if domain not in ("real", "sim"):
            raise ValueError(f"domain {domain!r}: 'real' 또는 'sim'이어야 함")
        cpath = str(confusion_path or DEFAULT_SEGFORMER_CONFUSION)
        super().__init__(mode=mode, table_path=table_path, confusion_path=cpath, seed=seed)
        self.domain = domain

        with open(cpath, encoding="utf-8") as f:
            meta = json.load(f)

        self.temperature_T = float(meta["temperature_T"])
        order = [meta["labels"].index(o) for o in ORGANS]
        if domain == "sim":
            raw = np.asarray(meta["sim_test_rows_true_cols_pred"], dtype=float)[np.ix_(order, order)]
        else:
            raw = np.asarray(meta["rows_true_cols_pred"], dtype=float)[np.ix_(order, order)]

        row_sums = raw.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError(f"혼동 행렬 행 합이 0 이하: domain={domain}")
        self.confusion = raw / row_sums

        clf_src = str(meta.get("source", "")).strip()
        if clf_src:
            low = clf_src.lower()
            if "placeholder" in low or "unverified" in low:
                raise ValueError(f"임시 분류기 출처가 포함됨: {clf_src!r}")
            self.source = f"{self.source}; classifier({domain}): {clf_src}"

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
            pred = int(rng.choice(len(ORGANS), p=self.confusion[ORGANS.index(scene.organ)]))
            col = self.confusion[:, pred]
            total = float(col.sum())
            if total <= 0.0:
                post = np.full(len(ORGANS), 1.0 / len(ORGANS), dtype=float)
            else:
                post = col / total
            prior.organ_probs = {o: float(p) for o, p in zip(ORGANS, post)}
        return prior
