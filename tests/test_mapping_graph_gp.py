"""계층적 그래프 GP 단위 테스트."""

import time

import numpy as np
import pytest

from haptic import registry
from haptic.contracts import LocalStiffnessObs, PressCommand
from mapping.graph_gp import GraphGPMapper
from mapping.spectral import eigenmodes
from perception.baseline import make_dome_mesh
from perception.mock import MockPerception, make_grid_mesh


@pytest.fixture(scope="module")
def mesh():
    return make_grid_mesh(0.04, 20)


@pytest.fixture(scope="module")
def table():
    return MockPerception().table()


def test_eigenvalues_match_membrane(mesh):
    """정사각형 막(자유 경계)의 해석해 λ = π²(a² + b²)/L²와 비교. 이산화 오차 2% 이내."""
    lam, phi, mass = eigenmodes(mesh, 5)
    exact = np.sort([np.pi**2 * (a * a + b * b) / 0.04**2 for a in range(3) for b in range(3)])[:6]
    assert lam[0] < 1e-6
    np.testing.assert_allclose(lam[1:6], exact[1:6], rtol=0.02)
    np.testing.assert_allclose(phi.T @ (mass[:, None] * phi), np.eye(phi.shape[1]), atol=1e-8)


def test_area_scaled_lengthscale_preserves_relative_locality(table):
    full = make_dome_mesh(n=9, size_m=0.06, curvature_radius_m=0.06)
    half = make_dome_mesh(n=9, size_m=0.03, curvature_radius_m=0.03)
    half.mesh_id = full.mesh_id
    reference_area = float(eigenmodes(full, 1)[2].sum())
    mapper = GraphGPMapper(lengthscale_m=0.016, lengthscale_reference_area_m2=reference_area, n_modes=20)
    obs = LocalStiffnessObs(vertex_id=40, logE_hat=3.7, sd_logE=0.02, method="test")

    mapper.reset(full, table)
    assert mapper.info["effective_lengthscale_m"] == pytest.approx(0.016)
    expected = mapper.update(obs)

    mapper.reset(half, table)
    assert mapper.info["effective_lengthscale_m"] == pytest.approx(0.008)
    actual = mapper.update(obs)
    np.testing.assert_allclose(actual.mean_logE, expected.mean_logE, atol=1e-10)
    np.testing.assert_allclose(actual.p_abnormal, expected.p_abnormal, atol=1e-10)

    mapper.reset(full, table)
    assert mapper.info["effective_lengthscale_m"] == pytest.approx(0.016)
    fixed = GraphGPMapper(lengthscale_m=0.016, n_modes=20)
    fixed.reset(half, table)
    assert fixed.info["effective_lengthscale_m"] == pytest.approx(0.016)
    assert not np.allclose(fixed.update(obs).p_abnormal, expected.p_abnormal)


@pytest.mark.parametrize("background", ["model", "robust"])
def test_apparent_contrast_changes_gp_decision_without_changing_map(table, background):
    mesh = make_grid_mesh(n=9)
    threshold = 0.12
    scale = threshold / np.log10(table.abnormal_ratio)
    fixed = GraphGPMapper(n_modes=30, background=background, diffuse_prob=0.0)
    calibrated = GraphGPMapper(n_modes=30, background=background, diffuse_prob=0.0,
                               apparent_contrast_scale=scale)
    for mapper in (fixed, calibrated):
        initial = mapper.reset(mesh, table)
        assert (initial.p_abnormal < 0.5).all()
        for vertex in (0, 8, 72, 80):
            mapper.update(LocalStiffnessObs(vertex, 3.5, 0.02, "test"))
    lesion = LocalStiffnessObs(40, 3.65, 0.02, "test")
    raw, adjusted = fixed.update(lesion), calibrated.update(lesion)
    np.testing.assert_array_equal(raw.mean_logE, adjusted.mean_logE)
    np.testing.assert_array_equal(raw.sd_logE, adjusted.sd_logE)
    assert raw.background_logE == adjusted.background_logE
    assert raw.p_abnormal[40] < 0.5 < adjusted.p_abnormal[40]
    assert (adjusted.p_abnormal[[0, 8, 72, 80]] < 0.5).all()


def test_no_obs_equals_prior(mesh, table):
    mu = np.mean([table.mu_logE[o] for o in table.organ_probs])  # 균등 혼합 평균
    for p_diffuse in (0.0, 0.2):
        mapper = GraphGPMapper(diffuse_prob=p_diffuse, diffuse_shift=0.5)
        smap = mapper.reset(mesh, table)
        smap.validate(mesh.n_vertices)
        np.testing.assert_allclose(smap.mean_logE, mu + p_diffuse * 0.5, atol=1e-12)
        assert smap.n_obs == 0
        assert abs(mapper.diffuse_probability - p_diffuse) < 1e-12
        # 사전에서 k배 초과 확률은 어디서나 0.5보다 작아야 한다(아무것도 안 눌렀는데 이상 판정 금지)
        assert smap.p_abnormal.max() < 0.5


def test_diffuse_hypothesis_absorbs_raised_background(mesh, table):
    """배경 전체가 +0.5 높은 환자: 미만성 가설로 옮겨 가고, 국소 이상으로 칠하지 않아야 한다."""
    oracle = MockPerception(mode="oracle")
    scene = registry.build("scenes", "mock_scenes").generate(mesh, table, 1, seed=0)[0]
    prior = oracle.for_scene(scene)
    rng = np.random.default_rng(0)
    level = prior.mu_logE[scene.organ] + 0.5
    for p_diffuse, expect_diffuse in ((0.2, True), (0.0, False)):
        mapper = GraphGPMapper(diffuse_prob=p_diffuse)
        mapper.reset(mesh, prior)
        for v in rng.choice(mesh.n_vertices, 5, replace=False):
            smap = mapper.update(LocalStiffnessObs(int(v), level + rng.normal(0, 0.03), 0.02, "test"))
        if expect_diffuse:
            assert mapper.diffuse_probability > 0.9
            assert abs(smap.background_logE[0] - level) < 0.1
        else:
            assert abs(smap.background_logE[0] - level) > 0.1  # 확신에 찬 정상 사전이 배경을 덜 따라감
    # 정상 배경이면 미만성 확률이 사전(0.2)보다 내려가야 한다
    mapper = GraphGPMapper()
    mapper.reset(mesh, prior)
    for v in rng.choice(mesh.n_vertices, 5, replace=False):
        mapper.update(LocalStiffnessObs(int(v), prior.mu_logE[scene.organ] + rng.normal(0, 0.03), 0.02, "test"))
    assert mapper.diffuse_probability < 0.05


def test_error_decreases_with_observations(mesh, table):
    perception = MockPerception(mode="uniform")
    scenes = registry.build("scenes", "mock_scenes").generate(mesh, table, 10, seed=1)
    tissue = registry.build("tissue", "mock", seed=0)
    est = registry.build("estimator", "hertz_ls")
    policy = registry.build("policy", "grid")
    rmse = {0: [], 5: [], 20: []}
    for scene in scenes:
        mapper = GraphGPMapper()
        tissue.reset(scene, mesh)
        smap = mapper.reset(mesh, perception.for_scene(scene))
        rmse[0].append(np.sqrt(np.mean((smap.mean_logE - scene.gt_logE) ** 2)))
        for step in range(1, 21):
            v = policy.select(smap, mesh, None, 21 - step)
            smap = mapper.update(est(tissue.press(PressCommand(scene.scene_id, v, 0.004, 1.0))))
            smap.validate(mesh.n_vertices)
            if step in rmse:
                rmse[step].append(np.sqrt(np.mean((smap.mean_logE - scene.gt_logE) ** 2)))
    m = {k: np.mean(v) for k, v in rmse.items()}
    assert m[0] > m[5] > m[20]


def test_observed_vertex_sd_shrinks(mesh, table):
    mapper = GraphGPMapper()
    s0 = mapper.reset(mesh, table)
    s1 = mapper.update(LocalStiffnessObs(vertex_id=210, logE_hat=3.3, sd_logE=0.02, method="test"))
    assert s1.sd_logE[210] < 0.5 * s0.sd_logE[210]
    # 먼 꼭짓점은 배경(b) 불확실성만 줄어든다: 가까운 곳보다 덜 줄어야 한다
    assert s1.sd_logE[0] / s0.sd_logE[0] > s1.sd_logE[211] / s0.sd_logE[211]


def test_bounds_hold_under_extreme_obs(mesh, table):
    mapper = GraphGPMapper()
    mapper.reset(mesh, table)
    for v, y in [(0, 9.0), (1, 1.5), (0, 9.0), (399, 5.0)]:
        smap = mapper.update(LocalStiffnessObs(v, y, 0.02, "test"))
        smap.validate(mesh.n_vertices)
        assert np.all((smap.p_abnormal >= 0) & (smap.p_abnormal <= 1))
        assert np.all(smap.sd_logE > 0)


def test_organ_posterior_finds_true_organ(mesh, table):
    """정상 배경만 20번 누르면 장기 가설이 맞는 장기로 모여야 한다(오인식 교정)."""
    rng = np.random.default_rng(0)
    for organ in ("liver", "spleen", "pancreas"):
        mapper = GraphGPMapper()
        mapper.reset(mesh, table)
        for v in rng.choice(mesh.n_vertices, 20, replace=False):
            mapper.update(LocalStiffnessObs(int(v), table.mu_logE[organ] + rng.normal(0, 0.03), 0.02, "test"))
        post = mapper.organ_posterior
        assert max(post, key=post.get) == organ, post


def test_detects_planted_bump(mesh, table):
    """배경 + 한 곳만 log10(5)만큼 단단한 장에서, 그 근처의 p_abnormal이 높아야 한다."""
    center = 210
    d = np.linalg.norm(mesh.vertices - mesh.vertices[center], axis=1)
    field = 3.3 + np.where(d < 0.006, np.log10(5.0), 0.0)
    mapper = GraphGPMapper()
    mapper.reset(mesh, table)
    for v in range(0, mesh.n_vertices, 7):
        smap = mapper.update(LocalStiffnessObs(v, float(field[v]), 0.02, "test"))
    inside, outside = d < 0.004, d > 0.012
    assert smap.p_abnormal[inside].mean() > 0.5
    assert smap.p_abnormal[outside].mean() < 0.1


def test_update_time_5000_vertices(table):
    """정책 학습에서 수천 번 불리므로 5,000 꼭짓점에서 update 1회 50 ms 이하(초기 목표)."""
    big = make_grid_mesh(0.04, 71)
    mapper = GraphGPMapper()
    mapper.reset(big, table)
    times = []
    for v in range(0, 5000, 125):
        t = time.perf_counter()
        mapper.update(LocalStiffnessObs(v, 3.3, 0.02, "test"))
        times.append(time.perf_counter() - t)
    assert np.median(times) < 0.05


def test_robust_background_removes_inclusion_leak():
    """혹이 있으면 칼만 배경 b는 높게 나온다. background="robust"는 정답 배경에 더 가깝고 지도 평균은 같다."""
    from contact.mock import MockSceneGenerator
    from contact.surrogate import SurrogateTissue
    from contact.mock import HertzLSEstimator
    from haptic.contracts import PressCommand
    from perception.baseline import ConfusionPerception, make_dome_mesh

    mesh = make_dome_mesh(n=21)
    perception = ConfusionPerception(mode="flat")
    scenes = MockSceneGenerator().generate(mesh, perception.table(), 30, 7)
    scene = max(scenes, key=lambda s: s.gt_abnormal.sum())
    tissue, est = SurrogateTissue(seed=0), HertzLSEstimator()
    tissue.reset(scene, mesh)
    # 문헌 기준 비장+내포물 강성(60~100 kPa)에서는 1.0 N 상한이 조기 클리핑되므로 test_baseline.py와 같이 10.0 N 사용
    obs = [est(tissue.press(PressCommand(scene.scene_id, v, 0.004, 10.0))) for v in range(0, mesh.n_vertices, 3)]
    maps = {}
    for mode in ("model", "robust"):
        m = GraphGPMapper(n_modes=100, diffuse_prob=0.0, background=mode)
        smap = m.reset(mesh, perception.for_scene(scene))
        for o in obs:
            smap = m.update(o)
        smap.validate(mesh.n_vertices)
        maps[mode] = smap
    err = {k: v.background_logE[0] - scene.background_logE for k, v in maps.items()}
    assert err["model"] > 0.03
    assert abs(err["robust"]) < 0.5 * err["model"]
    assert np.allclose(maps["model"].mean_logE, maps["robust"].mean_logE)
    assert maps["robust"].p_abnormal[scene.gt_abnormal].mean() > maps["model"].p_abnormal[scene.gt_abnormal].mean()


def test_broad_hypothesis_takes_over_when_prior_is_far_off(mesh, table):
    """배경이 장기 표보다 0.5 낮은 환자: 넓은 가설로 옮겨 가고 배경 추정이 더 빨리 따라간다. 평소 환자는 그대로."""
    oracle = MockPerception(mode="oracle")
    scene = registry.build("scenes", "mock_scenes").generate(mesh, table, 1, seed=0)[0]
    prior = oracle.for_scene(scene)
    rng = np.random.default_rng(1)
    vs = rng.choice(mesh.n_vertices, 5, replace=False)

    def run(level, **kw):
        m = GraphGPMapper(diffuse_prob=0.2, **kw)
        m.reset(mesh, prior)
        for v in vs:
            smap = m.update(LocalStiffnessObs(int(v), level, 0.02, "test"))
        return m, smap

    low = prior.mu_logE[scene.organ] - 0.5
    m_off, s_off = run(low)
    m_on, s_on = run(low, broad_prob=0.1)
    assert m_on.broad_probability > 0.5
    assert abs(s_on.background_logE[0] - low) < abs(s_off.background_logE[0] - low)
    m_typ, _ = run(prior.mu_logE[scene.organ], broad_prob=0.1)
    assert m_typ.broad_probability < 0.1
    with pytest.raises(ValueError):
        GraphGPMapper(diffuse_prob=0.6, broad_prob=0.5)


def test_fit_hyper_smoke(tmp_path):
    from mapping import fit_hyper

    cfg = {
        "name": "tune_test", "output_root": str(tmp_path), "scene_seed": 5, "contact_seed": 0, "budgets": [3, 6], "workers": 1,
        "base": {"n_scenes": 4, "mesh": {"name": "dome", "params": {"n": 11}}, "scenes": {"name": "mock_scenes"},
                 "tissue": {"name": "surrogate"}, "estimator": {"name": "hertz_ls"}, "press": {"max_depth_m": 0.004, "max_force_N": 1.0}},
        "priors": [{"name": "prior", "override": {"prior": {"name": "confusion_prior", "params": {"mode": "classifier"}}}}],
        "fixed": {"n_modes": 40}, "grid": {"sigma_g": [0.1, 0.3]},
    }
    out = fit_hyper.run(cfg, workers=1)
    assert (out / "summary.md").exists()
    assert len(open(out / "grid.csv").read().strip().splitlines()) == 3


def test_single_hypothesis_uses_moment_matched_background(mesh, table):
    mapper = GraphGPMapper(n_modes=30, single_hypothesis=True)
    first = mapper.reset(mesh, table)
    organs = [o for o in table.organ_probs if table.organ_probs[o] > 0]
    p = np.array([table.organ_probs[o] for o in organs])
    mu = np.array([table.mu_logE[o] for o in organs])
    sd = np.array([table.sd_logE[o] for o in organs])
    mean = float(p @ mu)
    assert len(mapper.hyps) == 1
    np.testing.assert_allclose(first.mean_logE, mean, atol=1e-12)
    assert mapper._b_prior[0][1] == pytest.approx(np.sqrt(p @ (sd**2 + mu**2) - mean**2))
    assert mapper.diffuse_probability == 0.0
    updated = mapper.update(LocalStiffnessObs(vertex_id=0, logE_hat=mean + 0.3, sd_logE=0.02, method="test"))
    assert updated.mean_logE[0] > mean + 0.2
    assert mapper.organ_posterior == {o: float(table.organ_probs[o]) for o in table.organ_probs}
