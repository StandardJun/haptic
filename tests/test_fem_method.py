"""FEM용 방법(experiments/fem_exploration)을 루트 파이프라인에 연결한 것의 검사.

묶음에 든 실제 장면 1개(TRAIN1001)의 기록과 같은 답이 나오는지, 루트의 FEM이 보정 파일과 같은 값을 내는지,
실제 FEM으로 누르는 에피소드가 끝까지 도는지 확인한다.
"""

import copy
import json
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np
import pytest
import yaml

from explore import fem_method as fm
from explore.regions import ContactRegion, load_contact_region
from explore.run_episode import Episode
from haptic import registry
from haptic.contracts import LocalStiffnessObs, OrganPrior, PressCommand, PressResult

ROOT = Path(__file__).resolve().parents[1]


def live_config(n_scenes=1, budget=6, head_budget=40):
    cfg = yaml.safe_load((ROOT / "configs" / "d_fem_live.yaml").read_text(encoding="utf-8"))
    c = copy.deepcopy(cfg["base"])
    c.update(copy.deepcopy(cfg["priors"][0]["override"]))
    c.update(n_scenes=n_scenes, budget=budget, seed=0, scene_seed=cfg["scene_seed"], name="t")
    c["contact_region"] = {"path": str(ROOT / c["contact_region"]["path"])}
    c["prediction_head"]["budget"] = head_budget
    return c


def test_region_file_matches_calibration_vertices():
    mesh = registry.build("mesh", fm.MESH)
    region = load_contact_region({"path": str(fm.REGION_PATH)}, mesh)
    assert np.flatnonzero(region.allowed_vertices).tolist() == sorted(fm.allowed_vertex_ids())
    assert int(region.allowed_vertices.sum()) == 49


@pytest.mark.parametrize(("restrict_region", "exclude_boundary"), [(True, False), (False, False), (False, True)])
def test_uncertainty_only_policy_keeps_fixed_prefix_and_ranks_remaining_candidates(restrict_region, exclude_boundary):
    mesh = registry.build("mesh", fm.MESH)
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}).table()
    fraction = .10
    policy = registry.build("policy", {"name": "fem_curve_coverage", "params": {
        "uncertainty_top_fraction": fraction, "exclude_boundary": exclude_boundary}}, seed=0)
    region = load_contact_region({"path": str(fm.REGION_PATH)}, mesh) if restrict_region else None
    policy.set_contact_region(region)
    policy.reset(mesh, prior)
    raw = registry.build("mapper", {"name": "graph_gp", "params": {"n_modes": 80}}).reset(mesh, prior)
    raw.sd_logE[:] = np.linspace(.01, .14, mesh.n_vertices)
    raw.p_abnormal.fill(.7)
    vertices = np.flatnonzero(region.allowed_vertices) if region else np.arange(mesh.n_vertices)
    if exclude_boundary:
        xy = mesh.vertices[:, :2]
        vertices = np.flatnonzero(np.all((xy > xy.min(axis=0)) & (xy < xy.max(axis=0)), axis=1))
        assert len(vertices) == 169
    np.testing.assert_array_equal(policy.contact_candidates(raw, mesh), vertices)
    for wanted in policy.descriptor["first5"]:
        assert policy.select(raw, mesh, prior, 40 - raw.n_obs) == wanted
        raw.observed_vertices.append(wanted)
        raw.n_obs += 1

    rejected = int(vertices[-1])
    policy.reject_vertex(rejected)
    remaining = np.setdiff1d(vertices, [*raw.observed_vertices, rejected])
    for _ in range(35):
        count = ceil(fraction * len(remaining))
        selected = policy.select(raw, mesh, prior, 40 - raw.n_obs)
        assert selected in remaining[-count:]  # Increasing SD by vertex index.
        assert policy.last_decision["mode"] == "uncertainty"
        assert policy.last_decision["shortlist_count"] == count
        raw.observed_vertices.append(selected)
        raw.n_obs += 1
        remaining = remaining[remaining != selected]


@pytest.mark.parametrize(("far_probability", "mode"), [(None, "uncertainty"), (.6, "uncertainty"), (.9, "boundary")])
def test_eight_last_neighbors_are_excluded_only_from_boundary(far_probability, mode):
    mesh = registry.build("mesh", fm.MESH)
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}).table()
    policy = registry.build("policy", {"name": "fem_curve_coverage", "params": {
        "uncertainty_top_fraction": .10, "boundary_top_fraction": 1., "boundary_min_probability": .70,
        "exclude_last_neighbors": True}}, seed=0)
    raw = registry.build("mapper", {"name": "graph_gp", "params": {"n_modes": 80}}).reset(mesh, prior)
    raw.observed_vertices = [49, 139, 63, 147, 112]
    raw.n_obs = len(raw.observed_vertices)
    raw.sd_logE.fill(.1)
    neighbors = np.array([96, 97, 98, 111, 113, 126, 127, 128])
    assert np.setdiff1d(neighbors, mesh.adjacency.getrow(112).indices).size > 0
    raw.sd_logE[neighbors] = .2
    far = [18, 19, 20, 21]
    allowed = np.zeros(mesh.n_vertices, dtype=bool)
    allowed[neighbors] = True
    if far_probability is not None:
        allowed[far] = True
    policy.set_contact_region(ContactRegion(mesh.mesh_id, allowed))
    policy.reset(mesh, prior)

    raw.p_abnormal[neighbors] = .99
    if far_probability is not None:
        raw.p_abnormal[far] = far_probability
    selected = policy.select(raw, mesh, prior, 35)

    decision = policy.last_decision
    assert decision["mode"] == mode
    assert decision["uncertainty_vertex"] in neighbors
    if far_probability is None:
        assert decision["boundary_vertex"] is None
        assert decision["boundary_vertices"] == 0
    else:
        assert decision["boundary_vertex"] in far
        assert decision["peak_probability"] == far_probability
    assert selected in (far if mode == "boundary" else neighbors)


@pytest.mark.parametrize(("use_report", "min_probability"), [(False, None), (True, None), (True, .70)])
def test_demo_boundary_routing_ranks_eligible_vertices_at_configured_threshold(use_report, min_probability):
    mesh = registry.build("mesh", fm.MESH)
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}).table()
    policy = registry.build("policy", {"name": "fem_curve_coverage", "params": {
        "uncertainty_top_fraction": .03, "exclude_boundary": True, "boundary_top_fraction": .10,
        "boundary_min_probability": min_probability}}, seed=0)
    policy.reset(mesh, prior)
    raw = registry.build("mapper", {"name": "graph_gp", "params": {"n_modes": 80}}).reset(mesh, prior)
    raw.observed_vertices = list(policy.descriptor["first5"])
    raw.n_obs = len(raw.observed_vertices)
    raw.sd_logE[:] = np.linspace(.02, .14, mesh.n_vertices)
    raw.p_abnormal.fill(.05)

    policy.reject_vertex(16)
    raw.p_abnormal[[0, 16]] = 1  # Highest values on a boundary point and a rejected point.
    eligible = policy.contact_candidates(raw, mesh)
    count = ceil(.1 * len(eligible))
    ranked = eligible[-count:] if use_report else eligible[:count]
    boundary_map = copy.deepcopy(raw) if use_report else raw
    if use_report:
        certain = eligible[:count]
        boundary_map.p_abnormal[certain] = .99
        assert policy.select_with_report(raw, boundary_map, mesh, prior, 35) in eligible[-ceil(.03 * len(eligible)):]
        assert policy.last_decision["mode"] == "uncertainty"
        assert policy.last_decision["boundary_vertices"] == 0
        assert policy.last_decision["boundary_vertex"] is None
        boundary_map.p_abnormal[certain] = .05
    if min_probability is not None:
        boundary_map.p_abnormal[ranked] = min_probability - .01
        assert policy.select_with_report(raw, boundary_map, mesh, prior, 35) in eligible[-ceil(.03 * len(eligible)):]
        assert policy.last_decision["mode"] == "uncertainty"
    peak = min_probability if min_probability is not None else .7
    boundary_map.p_abnormal[ranked] = np.linspace(peak, .6, len(ranked))
    if use_report:
        boundary_map.sd_logE[ranked[0]] = 1.
        selected = policy.select_with_report(raw, boundary_map, mesh, prior, 35)
        assert selected == ranked[0]
    else:
        selected = policy.select(raw, mesh, prior, 35)
    assert selected in ranked
    assert policy.last_decision["mode"] == "boundary"
    assert policy.last_decision["peak_probability"] == peak

    raw.observed_vertices.append(selected)
    raw.n_obs += 1
    eligible = policy.contact_candidates(raw, mesh)
    if use_report:
        raw.p_abnormal[eligible] = .9
        boundary_map = copy.deepcopy(raw)
        boundary_map.p_abnormal[eligible] = min_probability - .01 if min_probability is not None else .47
        boundary_map.sd_logE[:] = raw.sd_logE[::-1]
        selected = policy.select_with_report(raw, boundary_map, mesh, prior, 40 - raw.n_obs)
    else:
        raw.p_abnormal[eligible] = .47
        selected = policy.select(raw, mesh, prior, 34)
    assert selected in eligible[-ceil(.03 * len(eligible)):]
    assert policy.last_decision["mode"] == "uncertainty"


def test_boundary_can_focus_on_likely_abnormal_vertices_with_low_uncertainty():
    mesh = registry.build("mesh", fm.MESH)
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}).table()
    policy = registry.build("policy", {"name": "fem_curve_coverage", "params": {
        "uncertainty_top_fraction": .10, "exclude_boundary": True, "boundary_top_fraction": .10,
        "boundary_min_probability": .20, "exclude_last_neighbors": True,
        "boundary_prioritize_abnormal": True}}, seed=0)
    policy.reset(mesh, prior)
    raw = registry.build("mapper", {"name": "graph_gp", "params": {"n_modes": 80}}).reset(mesh, prior)
    raw.observed_vertices = list(policy.descriptor["first5"])
    raw.n_obs = len(raw.observed_vertices)
    raw.sd_logE.fill(.20)
    neighbors = mesh.adjacency.getrow(raw.observed_vertices[-1]).indices
    eligible = np.setdiff1d(policy.contact_candidates(raw, mesh), neighbors)
    confident, uncertain, weak = eligible[:3]
    raw.sd_logE[confident] = .02
    report = copy.deepcopy(raw)
    report.sd_logE[confident] = 1.
    report.p_abnormal.fill(.01)
    report.p_abnormal[[confident, uncertain, weak]] = [.18, .19, .15]

    policy.select_with_report(raw, report, mesh, prior, 35)
    assert policy.last_decision["mode"] == "uncertainty"

    report.p_abnormal[[confident, uncertain]] = [.21, .23]
    assert policy.select_with_report(raw, report, mesh, prior, 35) == confident
    assert policy.last_decision["mode"] == "boundary"
    assert policy.last_decision["boundary_vertex"] == confident


def test_dome_boundary_uses_only_the_corrected_probabilities(monkeypatch):
    from contact.interactive_explore import PipelineSimulator

    config = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    simulator = PipelineSimulator(config, {}, demo=True)
    try:
        episode = simulator._episode()
        assert episode.prior.abnormal_ratio ** episode.mapper.apparent_contrast_scale == pytest.approx(2.0)
        assert episode.mapper.info["effective_lengthscale_m"] == pytest.approx(.016)
        assert episode.head.subset_mapper.apparent_contrast_scale == 1.0
        raw = episode.smap
        np.testing.assert_array_equal(episode.policy.contact_candidates(raw, episode.mesh),
                                      np.arange(episode.mesh.n_vertices))
        report = replace(raw, p_abnormal=np.full_like(raw.p_abnormal, .9),
                         mean_logE=raw.mean_logE + .2, sd_logE=raw.sd_logE + .1)
        monkeypatch.setattr(episode, "report_map", lambda: report)

        def select_with_report(raw_map, boundary_map, mesh, prior, budget_left):
            assert raw_map is raw
            np.testing.assert_array_equal(boundary_map.p_abnormal, report.p_abnormal)
            np.testing.assert_array_equal(boundary_map.mean_logE, raw.mean_logE)
            np.testing.assert_array_equal(boundary_map.sd_logE, raw.sd_logE)
            return 98

        monkeypatch.setattr(episode.policy, "select_with_report", select_with_report)
        assert episode.select(episode.budget) == 98
    finally:
        simulator.close()


@pytest.mark.parametrize("budget", [40, 45])
def test_root_path_reproduces_bundled_scene(budget):
    """정책이 고르는 위치와 판정 결과가 원래 실행 기록과 같다. 루트의 정책·지도 코드를 거친다."""
    data = json.loads((fm.BUNDLE / "demo_input.json").read_text(encoding="utf-8"))
    mesh = registry.build("mesh", fm.MESH)
    prior = OrganPrior(**data["prior"])
    mapper = registry.build("mapper", data["mapper"])
    policy = registry.build("policy", "fem_curve_coverage", seed=0)
    policy.set_contact_region(load_contact_region({"path": str(fm.REGION_PATH)}, mesh))
    policy.reset(mesh, prior)
    head = fm.FEMCurveHead(mesh, budget)
    with np.load(fm.BUNDLE / "demo_expected.npz") as archive:
        expected = {key: archive[key] for key in archive.files}
    saved = {int(step): i for i, step in enumerate(expected["steps"])}
    raw, observations, presses = mapper.reset(mesh, prior), [], []
    for step in range(budget + 1):
        if step:
            obs = LocalStiffnessObs(**data["observations"][step - 1])
            assert policy.select(raw, mesh, prior, budget + 1 - step) == obs.vertex_id
            press = dict(data["presses"][step - 1])
            press["command"] = PressCommand(**press["command"])
            for key in ("depth_m", "force_N"):
                press[key] = np.asarray(press[key], dtype=float)
            observations.append(obs)
            presses.append(PressResult(**press))
            raw = mapper.update(obs)
        out = head.report(raw, prior, observations, presses)
        if step in saved:
            for field, tol in (("p_abnormal", 1e-8), ("mean_logE", 1e-12), ("sd_logE", 1e-12)):
                np.testing.assert_allclose(getattr(out, field), expected[field][saved[step]], rtol=0, atol=tol)


def test_root_fem_matches_calibration_bias():
    """균질 장면에서 (추정 강성 − 실제 강성)이 원래 보정값과 같다 = 루트 FEM이 계수를 학습한 FEM과 같은 물리다."""
    pytest.importorskip("skfem")
    with fm._bundle_cwd() as paths:
        model = json.loads(Path(paths["reconstruction"]).read_text(encoding="utf-8"))
        cal = json.loads(Path(model["calibration_path"]).read_text(encoding="utf-8"))
    mesh = registry.build("mesh", fm.MESH)
    table = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}, seed=0).table()
    scene = registry.build("scenes", {"name": "mock_scenes", "params": {"max_inclusions": 0}}).generate(mesh, table, 1, 0)[0]
    tissue = registry.build("tissue", {"name": "fem", "params": fm.FEM_PARAMS}, seed=0)
    estimator = registry.build("estimator", "hertz_ls")
    tissue.reset(scene, mesh)
    for i in (0, 6, 24, 48):  # 가장자리 쪽과 가운데 쪽을 섞는다
        obs = estimator(tissue.press(PressCommand(scene.scene_id, cal["vertex_ids"][i], 0.0005, 1.0)))
        assert obs.logE_hat - scene.background_logE == pytest.approx(cal["bias_logE"][i], abs=1e-9)


def test_calibrated_report_skips_unsupported_observations_without_losing_contact_history():
    data = json.loads((fm.BUNDLE / "demo_input.json").read_text(encoding="utf-8"))
    mesh = registry.build("mesh", fm.MESH)
    prior = OrganPrior(**data["prior"])
    mapper = registry.build("mapper", data["mapper"])
    raw = mapper.reset(mesh, prior)
    head = fm.FEMCurveHead(mesh, 40, subset_mapper=data["mapper"])
    cache = {}
    head.use_reference_calibration(lambda vertex: (.1, np.array([-1., -.5])), cache)
    observations, presses = [], []
    head.report(raw, prior, observations, presses)

    def press_from_data(index):
        measured = LocalStiffnessObs(**data["observations"][index])
        press = dict(data["presses"][index])
        press["command"] = PressCommand(**press["command"])
        for key in ("depth_m", "force_N"):
            press[key] = np.asarray(press[key], dtype=float)
        return measured, PressResult(**press)

    for index in range(5):
        measured, press = press_from_data(index)
        observations.append(measured)
        presses.append(press)
        raw = mapper.update(measured)
        before = head.report(raw, prior, observations, presses)

    measured, press = press_from_data(5)
    observations.append(replace(measured, vertex_id=144))
    presses.append(replace(press, command=replace(press.command, vertex_id=144)))
    raw = mapper.update(observations[-1])
    after = head.report(raw, prior, observations, presses)
    assert head.calibrated_count == 5
    assert after.n_obs == 6 and after.observed_vertices[-1] == 144
    assert set(cache) == set(raw.observed_vertices) - {144}
    first = raw.observed_vertices[0]
    curve = head.head.base.base.features
    assert head.reconstruction.calibration.bias[first] == .1
    assert curve.physics.head.bias[curve.physics.head.lookup[first]] == .1
    np.testing.assert_array_equal(curve.bias[curve.lookup[first]], [-1., -.5])
    np.testing.assert_array_equal(after.mean_logE, before.mean_logE)
    np.testing.assert_array_equal(after.p_abnormal, before.p_abnormal)

    observations.append(measured)
    presses.append(press)
    raw = mapper.update(measured)
    after = head.report(raw, prior, observations, presses)
    assert head.calibrated_count == 6 and after.n_obs == 7
    assert not np.array_equal(after.mean_logE, before.mean_logE)


def test_live_fem_episode_runs_end_to_end():
    """A 사전 → 정책 → 루트 FEM 누르기 → Mapping: → 판정 모델. 저장된 곡선을 읽지 않는다."""
    pytest.importorskip("skfem")
    episode = Episode(live_config(n_scenes=2, budget=6))
    scene = episode.scenes[1]  # 병변 1개 장면
    assert len(scene.inclusions) == 1
    episode.reset(scene)
    assert episode.prior.source and "SegFormer" in episode.prior.source
    first = episode.report_map()
    for step in range(1, 7):
        result, obs = episode.next_contact(7 - step)
        assert episode.region.allowed_vertices[result.command.vertex_id]
        assert len(result.depth_m) == 4 and np.isfinite(obs.logE_hat)
    assert episode.smap.observed_vertices[:5] == [98, 139, 63, 147, 41]  # 원래 고정된 첫 5회 위치
    raw = copy.deepcopy(episode.smap)
    report = episode.report_map()
    assert report is episode.report_map()  # 같은 접촉 수에서는 판정 모델을 다시 부르지 않는다
    assert report is not first and not np.array_equal(report.mean_logE, raw.mean_logE)  # 강성 재구성이 적용됐다
    assert np.array_equal(episode.smap.mean_logE, raw.mean_logE)  # 정책이 보는 지도는 그대로다
    assert np.array_equal(episode.smap.p_abnormal, raw.p_abnormal)
