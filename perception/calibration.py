"""순수 NumPy/SciPy 온도 스케일링(Temperature Scaling) 확률 보정 및 분류 지표 모듈.

PyTorch에 의존하지 않으므로 CPU 전용 환경 및 CI에서도 동작한다.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from haptic.contracts import ORGANS


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """온도 T > 0로 나눈 logits에 수치 안정 softmax를 적용한다."""
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature는 유한한 양수여야 한다: {temperature!r}")
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"logits는 2차원 (N, C)여야 한다: shape={z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits에 NaN 또는 inf가 포함되어 있다")
    scaled = z / t
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """평균 음의 로그 우도(Negative Log-Likelihood, cross-entropy)를 계산한다."""
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature는 유한한 양수여야 한다: {temperature!r}")
    z = np.asarray(logits, dtype=np.float64) / t
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2 or y.ndim != 1 or len(z) != len(y):
        raise ValueError(f"logits {z.shape}와 labels {y.shape} 크기가 맞지 않음")
    if len(y) == 0:
        raise ValueError("빈 배치에 대해 NLL을 계산할 수 없다")
    z_max = np.max(z, axis=1, keepdims=True)
    log_sum_exp = z_max[:, 0] + np.log(np.sum(np.exp(z - z_max), axis=1))
    correct_logits = z[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp - correct_logits))


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """다중 클래스 Brier 점수: 샘플당 sum_c (p_ic - 1[y_i == c])^2의 평균."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or len(p) != len(y):
        raise ValueError(f"probs {p.shape}와 labels {y.shape} 크기가 맞지 않음")
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> tuple[float, list[dict[str, Any]]]:
    """최대 예측 확률 기준 등간격 [0, 1] 구간으로 Expected Calibration Error(ECE)를 계산한다."""
    if int(n_bins) < 1:
        raise ValueError("n_bins는 1 이상이어야 한다")
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or len(p) != len(y) or len(y) == 0:
        raise ValueError("유효하지 않은 probs/labels 입력")
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    correct = (predictions == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    n = float(len(y))
    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(np.count_nonzero(mask))
        if cnt > 0:
            acc = float(np.mean(correct[mask]))
            conf = float(np.mean(confidences[mask]))
            ece += (cnt / n) * abs(acc - conf)
        else:
            acc = None
            conf = None
        bins.append({
            "bin_lower": lo,
            "bin_upper": hi,
            "count": cnt,
            "accuracy": acc,
            "confidence": conf,
        })
    return float(ece), bins


def fit_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """검증 세트의 NLL을 최소화하는 단일 온도 스칼라 T* > 0를 구한다."""
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo <= 0.0 or lo >= hi:
        raise ValueError(f"잘못된 temperature 탐색 범위: {bounds!r}")
    res = minimize_scalar(
        lambda log_t: compute_nll(val_logits, val_labels, math.exp(log_t)),
        bounds=(math.log(lo), math.log(hi)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not res.success:
        raise RuntimeError(f"온도 스케일링 최적화 실패: {res.message}")
    return float(math.exp(float(res.x)))


def classification_summary(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    class_names: Sequence[str] = ORGANS,
    n_bins: int = 15,
) -> dict[str, Any]:
    """주어진 온도 T에서의 정확도·Macro-F1·NLL·Brier·ECE·혼동 행렬을 계산한다."""
    probs = softmax_np(logits, temperature=temperature)
    y = np.asarray(labels, dtype=np.int64)
    n_classes = len(class_names)
    if probs.shape[1] != n_classes:
        raise ValueError(f"클래스 수 불일치: {probs.shape[1]} != {n_classes}")
    preds = np.argmax(probs, axis=1)

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, preds), 1)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)

    tp = cm.diagonal()
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(n_classes), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(n_classes), where=predicted > 0)
    f1 = np.divide(2.0 * tp, support + predicted, out=np.zeros(n_classes), where=(support + predicted) > 0)

    ece, bins = compute_ece(probs, y, n_bins=n_bins)
    return {
        "n_samples": int(len(y)),
        "temperature": float(temperature),
        "accuracy": float(tp.sum() / len(y)),
        "macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(recall)),
        "nll": compute_nll(logits, y, temperature=temperature),
        "brier": compute_brier(probs, y),
        "ece": ece,
        "bins": bins,
        "rows_true_cols_pred": cm.tolist(),
        "row_normalized": row_norm.tolist(),
        "per_class": {
            str(name): {
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, name in enumerate(class_names)
        },
    }
