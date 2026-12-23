"""메시 위 평가 지표. explore/CLAUDE.md "평가 프로토콜", docs/EVALUATION.md.

정답은 두 가지다.
- 투영 정답(scene.gt_abnormal, scene.gt_logE): 내포물을 표면에 수직 투영한 영역과 내포물 자체의 강성.
  깊은 내포물은 눌러서 느낄 수 없으므로 어떤 방법도 다 맞힐 수 없다.
- 느껴지는 정답(felt_logE): 모든 꼭짓점을 잡음 없이 눌렀을 때의 국소 강성 지도(explore/dataset.py).
  접촉 예산이 무한할 때 파이프라인이 도달할 수 있는 지도다. "지도 일치"는 이것과 비교한다.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from haptic.contracts import Scene, StiffnessMap


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """2|A∩B| / (|A|+|B|). 둘 다 비어 있으면(이상 없는 장면을 맞힘) 1.0."""
    denom = int(pred.sum() + gt.sum())
    return 1.0 if denom == 0 else 2.0 * int((pred & gt).sum()) / denom


def false_alarm_rate(pred: np.ndarray, gt: np.ndarray) -> float:
    """정상 꼭짓점 중 이상으로 표시한 비율."""
    normal = ~gt
    return float((pred & normal).sum() / max(int(normal.sum()), 1))


def logE_rmse(smap: StiffnessMap, scene: Scene) -> float:
    return float(np.sqrt(np.mean((smap.mean_logE - scene.gt_logE) ** 2)))


def auroc(score: np.ndarray, gt: np.ndarray) -> float:
    """이상 꼭짓점의 점수가 정상 꼭짓점보다 높을 확률. 판정 문턱(0.5)과 무관한 지표. 한쪽이 비면 NaN."""
    n_pos, n_neg = int(gt.sum()), int((~gt).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[gt].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(smap: StiffnessMap, scene: Scene, threshold: float = 0.5, felt_logE: np.ndarray | None = None,
             abnormal_ratio: float | None = None) -> dict[str, float]:
    pred = smap.p_abnormal > threshold
    gt = scene.gt_abnormal
    out = {
        "dice": dice(pred, gt),
        # 탐지: 예측 이상 영역이 정답 이상 영역과 한 꼭짓점이라도 겹쳤나(이상 없는 장면은 NaN). "있는지, 대략 어디인지"의 지표.
        # 넓게 칠할수록 유리하므로 반드시 오탐(clean_scene_false_positive, false_alarm_rate)과 함께 본다.
        "detected": float((pred & gt).any()) if gt.any() else float("nan"),
        "false_alarm_rate": false_alarm_rate(pred, gt),
        "logE_rmse": logE_rmse(smap, scene),
        # 이상 없는 장면에서 하나라도 이상으로 표시했나(이상 있는 장면은 NaN)
        "clean_scene_false_positive": float(pred.any()) if not gt.any() else float("nan"),
        "auroc": auroc(smap.p_abnormal, gt),
        "n_pred_abnormal": int(pred.sum()),
        "n_gt_abnormal": int(gt.sum()),
    }
    if felt_logE is not None:
        err = smap.mean_logE - felt_logE
        felt_abn = (felt_logE - scene.background_logE) > np.log10(abnormal_ratio)
        out.update({
            "felt_rmse": float(np.sqrt(np.mean(err**2))),                 # 지도 일치(주 지표)
            "felt_dice": dice(pred, felt_abn),                            # 느껴질 수 있는 이상 영역과의 겹침
            "sd_coverage": float(np.mean(np.abs(err) <= 2.0 * smap.sd_logE)),  # 불확실성이 정직한가(이상적으로 약 0.95)
            "n_felt_abnormal": int(felt_abn.sum()),
        })
    return out
