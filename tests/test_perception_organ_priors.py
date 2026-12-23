"""문헌 기반 장기 정상 강성 표(organ_priors.yaml) 및 변환/검증 테스트."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from haptic import registry
from haptic.contracts import ORGANS, Inclusion, PressCommand, Scene
from perception.organ_priors import (
    DEFAULT_TABLE,
    diffuse_prior_summary,
    load_organ_priors,
    log10_from_modulus,
    log10_from_shear_speed,
    pool_log10_studies,
    verify_organ_priors,
)


def test_organ_priors_verified_and_doi_backed():
    summary = verify_organ_priors(DEFAULT_TABLE, tol=1e-3)
    assert set(summary) == set(ORGANS)
    # 췌장 < 간 < 비장 순서와 'other'의 가장 넓은 표준편차 확인
    assert summary["pancreas"]["mu_logE"] < summary["liver"]["mu_logE"] < summary["spleen"]["mu_logE"]
    assert summary["other"]["sd_logE"] > max(
        summary[o]["sd_logE"] for o in ("liver", "spleen", "pancreas")
    )


def test_confusion_perception_loads_verified_table():
    for mode in ("classifier", "oracle", "flat"):
        per = registry.build("prior", {"name": "confusion_prior", "params": {"mode": mode}}, seed=0)
        table = per.table()
        table.validate()
        assert "placeholder" not in table.source.lower()
        assert "unverified" not in table.source.lower()
        assert "https://doi.org/" in table.source


def test_conversion_formulas_and_pooling():
    # G = 2.0 kPa -> E = 6.0 kPa, c_s = 1.36 m/s -> E = 5.5488 kPa
    mu_g, sd_g = log10_from_modulus(2.0, 0.3, g_to_e=3.0)
    mu_c, sd_c = log10_from_shear_speed(1.36, 0.10, rho_kg_m3=1000.0)
    assert abs(mu_g - 3.7733) < 5e-4 and abs(sd_g - 0.0648) < 5e-4
    assert abs(mu_c - 3.7419) < 5e-4 and abs(sd_c - 0.0638) < 5e-4
    mu, sd = pool_log10_studies([(mu_g, sd_g), (mu_c, sd_c)])
    assert abs(mu - 3.7576) < 5e-4 and abs(sd - 0.0662) < 5e-4


def test_diffuse_prior_summary_has_positive_shifts_and_dois():
    diffuse = diffuse_prior_summary(DEFAULT_TABLE)
    assert set(diffuse) == set(ORGANS)
    for o in ("liver", "spleen", "pancreas"):
        assert diffuse[o]["shift_logE"] > 0.2
        assert any("https://doi.org/" in s for s in diffuse[o]["sources"])


def test_literature_stiffness_works_with_surrogate_and_hertz_estimator():
    mesh = registry.build("mesh", "dome")
    table = registry.build("prior", "confusion_prior", seed=0).table()
    tissue = registry.build("tissue", {"name": "surrogate", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}})
    est = registry.build("estimator", "hertz_ls")
    v = int(np.linalg.norm(mesh.vertices, axis=1).argmin())

    for organ in ORGANS:
        bg = table.mu_logE[organ]
        scene = Scene(0, organ, bg, [], np.zeros(mesh.n_vertices, dtype=bool), np.full(mesh.n_vertices, bg), 0, mesh.mesh_id)
        tissue.reset(scene, mesh)
        res = tissue.press(PressCommand(0, v, 0.004, 1.0))
        res.validate()
        # 정상 강성(최대 ~13.3 kPa)에서 4 mm 압입 시 힘 상한(1.0 N)에 걸리지 않고 복원 가능해야 함
        assert res.peak_force_N < 1.0
        obs = est(res)
        obs.validate()
        assert abs(obs.logE_hat - bg) < 1e-6


def test_verify_organ_priors_rejects_placeholder_or_mismatch(tmp_path: Path):
    data = load_organ_priors(DEFAULT_TABLE)
    bad_src = dict(data)
    bad_src["abnormal_ratio_source"] = "placeholder"
    p1 = tmp_path / "bad_src.yaml"
    p1.write_text(yaml.safe_dump(bad_src, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_organ_priors(p1)

    bad_val = load_organ_priors(DEFAULT_TABLE)
    bad_val["organs"]["liver"]["mu_logE"] = 3.3000
    p2 = tmp_path / "bad_val.yaml"
    p2.write_text(yaml.safe_dump(bad_val, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_organ_priors(p2)
