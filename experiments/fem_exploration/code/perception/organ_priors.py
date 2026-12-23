"""장기별 정상 강성 표(organ_priors.yaml) 로드, 문헌 통계 변환 및 검증 도구.

실행:
    python -X utf8 -m perception.organ_priors
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from haptic.contracts import ORGANS

DEFAULT_TABLE = Path(__file__).resolve().parent / "artifacts" / "organ_priors_literature.yaml"
_LN10 = math.log(10.0)


def log10_from_modulus(mean_kpa: float, sd_kpa: float, g_to_e: float = 3.0) -> tuple[float, float]:
    """산술 평균±표준편차(kPa)를 log10(E / Pa)의 정규근사 (mu, sd)로 변환한다.

    비압축성 연조직(nu ≈ 0.5)에서 전단 탄성계수 G는 g_to_e=3.0으로 Young's modulus E = 3G로 바꾼다.
    """
    if mean_kpa <= 0 or sd_kpa <= 0 or g_to_e <= 0:
        raise ValueError("mean_kpa, sd_kpa, g_to_e는 양수여야 한다")
    mean_pa = float(mean_kpa) * 1000.0 * float(g_to_e)
    sd_pa = float(sd_kpa) * 1000.0 * float(g_to_e)
    cv2 = (sd_pa / mean_pa) ** 2
    sigma_ln = math.sqrt(math.log(1.0 + cv2))
    mu_ln = math.log(mean_pa) - 0.5 * sigma_ln**2
    return mu_ln / _LN10, sigma_ln / _LN10


def log10_from_shear_speed(c_ms: float, sd_ms: float, rho_kg_m3: float = 1000.0) -> tuple[float, float]:
    """전단파 속도 c_s(m/s)의 평균±표준편차를 E = 3 * rho * c_s^2 식을 통해 log10(E / Pa)로 변환한다."""
    if c_ms <= 0 or sd_ms <= 0 or rho_kg_m3 <= 0:
        raise ValueError("c_ms, sd_ms, rho_kg_m3는 양수여야 한다")
    cv2 = (float(sd_ms) / float(c_ms)) ** 2
    sigma_ln_c = math.sqrt(math.log(1.0 + cv2))
    mu_ln_c = math.log(float(c_ms)) - 0.5 * sigma_ln_c**2
    mu_ln_e = math.log(3.0 * float(rho_kg_m3)) + 2.0 * mu_ln_c
    sigma_ln_e = 2.0 * sigma_ln_c
    return mu_ln_e / _LN10, sigma_ln_e / _LN10


def pool_log10_studies(stats: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """여러 문헌의 (mu_logE, sd_logE)를 동등 가중 혼합분포(전체 분산 법칙)로 통합한다."""
    if not stats:
        raise ValueError("최소 1개 이상의 문헌 통계가 필요하다")
    mus = np.asarray([float(m) for m, _ in stats], dtype=float)
    sds = np.asarray([float(s) for _, s in stats], dtype=float)
    if np.any(sds <= 0):
        raise ValueError("문헌 표준편차는 양수여야 한다")
    mu = float(np.mean(mus))
    var = float(np.mean(sds**2) + np.var(mus, ddof=0))
    return mu, math.sqrt(var)


def _study_log10_stats(study: dict[str, Any]) -> tuple[float, float]:
    qty = study.get("quantity")
    if qty == "shear_modulus_kPa":
        return log10_from_modulus(float(study["mean"]), float(study["sd"]), g_to_e=float(study.get("g_to_e", 3.0)))
    if qty == "youngs_modulus_kPa":
        return log10_from_modulus(float(study["mean"]), float(study["sd"]), g_to_e=1.0)
    if qty == "shear_wave_speed_m_s":
        return log10_from_shear_speed(
            float(study["mean"]),
            float(study["sd"]),
            rho_kg_m3=float(study.get("rho_kg_m3", 1000.0)),
        )
    raise ValueError(f"지원하지 않는 문헌 quantity: {qty!r}")


def load_organ_priors(path: Path | str = DEFAULT_TABLE) -> dict[str, Any]:
    """UTF-8 인코딩으로 organ_priors.yaml을 읽는다."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML 루트가 dict가 아님: {path}")
    return data


def _require_verified_source(label: str, source: Any) -> None:
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{label}: source 문자열이 비어 있음")
    low = source.lower()
    if "placeholder" in low or "unverified" in low:
        raise ValueError(f"{label}: 임시 출처 표시 포함 ({source!r})")
    if "https://doi.org/" not in source:
        raise ValueError(f"{label}: DOI URL(https://doi.org/...) 누락 ({source!r})")


def verify_organ_priors(path: Path | str = DEFAULT_TABLE, tol: float = 1e-3) -> dict[str, dict[str, Any]]:
    """문헌 기반 강성 표의 출처, DOI, 수식 재계산 일치 여부 및 규약(OrganPrior.validate)을 검증한다."""
    from perception.baseline import ConfusionPerception

    table_path = Path(path)
    data = load_organ_priors(table_path)
    _require_verified_source("abnormal_ratio_source", data.get("abnormal_ratio_source"))
    if float(data["abnormal_ratio"]) <= 1.0:
        raise ValueError("abnormal_ratio는 1.0보다 커야 한다")

    organs = data.get("organs")
    if not isinstance(organs, dict) or set(organs) != set(ORGANS):
        raise ValueError(f"organs 키 불일치: {sorted(organs or {})} != {sorted(ORGANS)}")

    summary: dict[str, dict[str, Any]] = {}
    for organ in ORGANS:
        entry = organs[organ]
        _require_verified_source(f"organs.{organ}.source", entry.get("source"))
        studies = entry.get("studies")
        if not isinstance(studies, list) or not studies:
            raise ValueError(f"organs.{organ}.studies가 비어 있음")
        per_study = []
        for idx, st in enumerate(studies):
            doi = str(st.get("doi", ""))
            if "https://doi.org/" not in doi:
                raise ValueError(f"organs.{organ}.studies[{idx}]: DOI URL 누락 ({doi!r})")
            per_study.append(_study_log10_stats(st))
        calc_mu, calc_sd = pool_log10_studies(per_study)
        stored_mu = float(entry["mu_logE"])
        stored_sd = float(entry["sd_logE"])
        if abs(calc_mu - stored_mu) > tol or abs(calc_sd - stored_sd) > tol:
            raise ValueError(
                f"organs.{organ}: 재계산 ({calc_mu:.4f}, {calc_sd:.4f}) != 저장값 ({stored_mu:.4f}, {stored_sd:.4f})"
            )
        lo_kpa = 10.0 ** (stored_mu - 2.0 * stored_sd) / 1000.0
        hi_kpa = 10.0 ** (stored_mu + 2.0 * stored_sd) / 1000.0
        summary[organ] = {
            "mu_logE": stored_mu,
            "sd_logE": stored_sd,
            "calc_mu_logE": calc_mu,
            "calc_sd_logE": calc_sd,
            "E_mean_kPa": 10.0**stored_mu / 1000.0,
            "E_95_kPa": (lo_kpa, hi_kpa),
            "n_studies": len(studies),
        }

    # 규약 및 baseline 로더 호환성 확인
    ConfusionPerception(table_path=str(table_path)).table().validate()
    return summary


def diffuse_prior_summary(path: Path | str = DEFAULT_TABLE) -> dict[str, dict[str, Any]]:
    """R-002(미만성 질환 범위) 연계용 장기별 배경 상승 요약 정보를 반환한다."""
    data = load_organ_priors(path)
    out: dict[str, dict[str, Any]] = {}
    for organ in ORGANS:
        d = dict(data["organs"][organ].get("diffuse_disease") or {})
        if not d:
            raise ValueError(f"organs.{organ}.diffuse_disease 정보 누락")
        out[organ] = d
    return out


def main() -> None:
    summary = verify_organ_priors()
    data = load_organ_priors()
    print(f"Verified {DEFAULT_TABLE} (abnormal_ratio k = {data['abnormal_ratio']})")
    print("| organ | mu_logE | sd_logE | E_mean (kPa) | 95% range (kPa) | studies | diffuse_shift |")
    print("| --- | ---: | ---: | ---: | --- | ---: | ---: |")
    for organ in ORGANS:
        row = summary[organ]
        lo, hi = row["E_95_kPa"]
        dshift = data["organs"][organ]["diffuse_disease"]["shift_logE"]
        print(
            f"| {organ} | {row['mu_logE']:.4f} | {row['sd_logE']:.4f} | "
            f"{row['E_mean_kPa']:.2f} | [{lo:.2f}, {hi:.2f}] | {row['n_studies']} | +{dshift:.2f} |"
        )


if __name__ == "__main__":
    main()
