"""전체 baseline 부품(A 곡면 메시·혼동 행렬 사전, B 서로게이트, D 정책·실험 실행기) 테스트."""

import csv
from pathlib import Path

import numpy as np
import yaml

from explore.run_experiment import run_experiment
from haptic import registry
from haptic.contracts import ORGANS, Inclusion, PressCommand, Scene

ROOT = Path(__file__).resolve().parents[1]


def _scene(mesh, inclusions, bg=3.3):
    n = mesh.n_vertices
    return Scene(0, "liver", bg, inclusions, np.zeros(n, dtype=bool), np.full(n, bg), 0, mesh.mesh_id)


def _apparent_logE(mesh, depth_m, radius_m, ratio=5.0, offset_vertex=None):
    """메시 중심 꼭짓점 아래에 내포물 하나를 두고, 누른 꼭짓점에서 Hertz 피팅한 겉보기 강성."""
    v = int(np.linalg.norm(mesh.vertices, axis=1).argmin())
    center = mesh.vertices[v] - mesh.normals[v] * (depth_m + radius_m)
    scene = _scene(mesh, [Inclusion(center, radius_m, 3.3 + np.log10(ratio))])
    tissue = registry.build("tissue", {"name": "surrogate", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}})
    tissue.reset(scene, mesh)
    res = tissue.press(PressCommand(0, v if offset_vertex is None else offset_vertex, 0.004, 10.0))
    res.validate()
    return registry.build("estimator", "hertz_ls")(res).logE_hat


def test_dome_mesh():
    mesh = registry.build("mesh", "dome")
    mesh.validate()
    assert mesh.vertices[:, 2].max() <= 1e-12 and mesh.vertices[:, 2].min() < -0.005  # 꼭대기 z=0, 가장자리는 아래
    assert np.all(mesh.normals[:, 2] > 0)
    # 면의 감긴 방향이 꼭짓점 법선과 같은 쪽
    V, F = mesh.vertices, mesh.faces
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    assert np.all(np.einsum("ij,ij->i", fn, mesh.normals[F[:, 0]]) > 0)
    registry.build("mesh", {"name": "dome", "params": {"noise_m": 0.0005}}).validate()


def test_confusion_prior():
    mesh = registry.build("mesh", "dome")
    scene = _scene(mesh, [])
    for mode in ("classifier", "oracle", "flat"):
        per = registry.build("prior", {"name": "confusion_prior", "params": {"mode": mode}}, seed=0)
        per.table().validate()
        per.for_scene(scene).validate()
    per = registry.build("prior", "confusion_prior", seed=0)
    src = per.table().source.lower()
    assert "unverified" not in src and "placeholder" not in src
    assert "doi.org" in src
    # 장면을 많이 뽑으면 정답 장기가 가장 높은 확률을 받는 비율이 혼동 행렬 대각(0.8) 근처
    hits = 0
    for sid in range(400):
        scene.scene_id = sid
        p = per.for_scene(scene).organ_probs
        hits += max(p, key=p.get) == "liver"
    assert 0.72 < hits / 400 < 0.88
    assert set(p) == set(ORGANS)


def test_surrogate_depth_size_lateral_effects():
    mesh = registry.build("mesh", "dome")
    # 내포물이 없으면 배경 강성을 그대로 되찾는다
    tissue = registry.build("tissue", {"name": "surrogate", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}})
    tissue.reset(_scene(mesh, []), mesh)
    obs = registry.build("estimator", "hertz_ls")(tissue.press(PressCommand(0, 5, 0.004, 10.0)))
    assert abs(obs.logE_hat - 3.3) < 1e-9
    # 깊을수록 약하게, 클수록 강하게, 항상 배경과 내포물 강성 사이
    by_depth = [_apparent_logE(mesh, d, 0.008) for d in (0.005, 0.010, 0.015, 0.020)]
    assert all(a > b for a, b in zip(by_depth, by_depth[1:]))
    by_size = [_apparent_logE(mesh, 0.008, r) for r in (0.005, 0.0075, 0.010)]
    assert all(a <= b for a, b in zip(by_size, by_size[1:]))
    assert all(3.3 < x < 3.3 + np.log10(5.0) for x in by_depth + by_size)
    # 옆으로 멀어지면 배경에 가까워진다
    center = int(np.linalg.norm(mesh.vertices, axis=1).argmin())
    near = _apparent_logE(mesh, 0.005, 0.008)
    far = _apparent_logE(mesh, 0.005, 0.008, offset_vertex=center + 12)  # 약 24 mm 옆
    assert near > far and far - 3.3 < 0.02


def test_geodesic_grid_spreads_points():
    mesh = registry.build("mesh", "dome")
    per = registry.build("prior", "confusion_prior", seed=0)
    prior = per.for_scene(_scene(mesh, []))
    mapper = registry.build("mapper", "mock_nearest")
    policy = registry.build("policy", "grid_geodesic")
    smap = mapper.reset(mesh, prior)
    policy.reset(mesh, prior)
    from haptic.contracts import LocalStiffnessObs
    picks = []
    for _ in range(9):
        v = policy.select(smap, mesh, prior, 1)
        picks.append(v)
        smap = mapper.update(LocalStiffnessObs(v, 3.3, 0.05, "test"))
    assert len(set(picks)) == 9
    P = mesh.vertices[picks]
    d = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(9)
    assert d.min() > 0.012  # 60 mm 조각에 9점이면 서로 12 mm 넘게 떨어진다


def test_run_experiment_tiny(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "configs" / "baseline.yaml"))
    cfg["seeds"], cfg["budgets"] = [0], [3]
    cfg["base"]["n_scenes"] = 3
    cfg["base"]["validate"] = True
    out = run_experiment(cfg, tmp_path / "exp", workers=1)
    curve = list(csv.DictReader(open(out / "curve.csv")))
    assert len(curve) == len(cfg["methods"]) * len(cfg["priors"]) * 4  # 스텝 0~3
    assert {r["method"] for r in curve} == {m["name"] for m in cfg["methods"]}
    scene_rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert len(scene_rows) == len(cfg["methods"]) * len(cfg["priors"]) * 3 * 2  # 장면 3개 × 스텝 {0, 3}


def test_map_agreement_metrics():
    """지도가 느껴지는 지도와 똑같으면 RMSE 0, 이상 영역을 정확히 칠하면 Dice 1, AUROC 1."""
    from explore.metrics import auroc, evaluate
    from haptic.contracts import StiffnessMap
    mesh = registry.build("mesh", "dome")
    n = mesh.n_vertices
    gt = np.zeros(n, dtype=bool)
    gt[:50] = True
    felt = np.where(gt, 3.3 + 0.5, 3.3)
    scene = Scene(0, "liver", 3.3, [], gt, felt.copy(), 0, mesh.mesh_id)
    perfect = StiffnessMap(mesh.mesh_id, felt.copy(), np.full(n, 0.05), gt.astype(float), (3.3, 0.05), 0, [])
    m = evaluate(perfect, scene, felt_logE=felt, abnormal_ratio=2.0)
    assert m["felt_rmse"] == 0 and m["dice"] == 1 and m["felt_dice"] == 1 and m["auroc"] == 1 and m["sd_coverage"] == 1
    flat = StiffnessMap(mesh.mesh_id, np.full(n, 3.3), np.full(n, 0.05), np.zeros(n), (3.3, 0.05), 0, [])
    m = evaluate(flat, scene, felt_logE=felt, abnormal_ratio=2.0)
    assert abs(m["felt_rmse"] - 0.5 * np.sqrt(50 / n)) < 1e-12 and m["dice"] == 0
    assert abs(m["sd_coverage"] - (n - 50) / n) < 1e-12
    assert abs(auroc(np.arange(n, dtype=float), gt) - 0.0) < 1e-12  # 이상 꼭짓점에 가장 낮은 점수 → 0
    assert np.isnan(auroc(np.zeros(n), np.zeros(n, dtype=bool)))


def test_dataset_is_reproducible():
    from explore import dataset
    cfg = yaml.safe_load(open(ROOT / "configs" / "baseline.yaml"))
    cfg["base"]["n_scenes"] = 8
    a, b = dataset.build(cfg), dataset.build(cfg)
    for sa, sb in zip(a["scenes"], b["scenes"]):
        assert sa.scene_id == sb.scene_id and np.array_equal(sa.gt_abnormal, sb.gt_abnormal)
        np.testing.assert_array_equal(a["felt"][sa.scene_id], b["felt"][sb.scene_id])
        # 느껴지는 강성은 배경과 내포물 강성 사이
        assert np.all(a["felt"][sa.scene_id] >= sa.background_logE - 1e-9)
        assert np.all(a["felt"][sa.scene_id] <= sa.gt_logE.max() + 1e-9)
    assert "데이터 카드" in dataset.card(a, cfg)


def test_view_episode_runs(tmp_path):
    import subprocess, sys
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "view_episode.py"), "--scene", "5", "--budget", "3", "--no-gif",
                        "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert list(tmp_path.glob("*_final.png"))


def test_scene_generator_mismatch_options_keep_default_scenes():
    """어긋남 옵션의 기본값은 장면을 바꾸지 않고, 켜면 배경만 바뀐다."""
    import numpy as np

    from contact.mock import MockSceneGenerator
    from perception.baseline import ConfusionPerception, make_dome_mesh

    mesh, table = make_dome_mesh(n=11), ConfusionPerception().table()
    a = MockSceneGenerator().generate(mesh, table, 20, 3)
    b = MockSceneGenerator(table_mu_offset={}, table_sd_scale=1.0, atypical_shift_sd=0.0).generate(mesh, table, 20, 3)
    c = MockSceneGenerator(table_mu_offset={"liver": 0.1, "spleen": 0.1, "pancreas": 0.1}).generate(mesh, table, 20, 3)
    assert all(x.background_logE == y.background_logE and (x.gt_abnormal == y.gt_abnormal).all() for x, y in zip(a, b))
    assert np.allclose([y.background_logE - x.background_logE for x, y in zip(a, c)], 0.1)
    assert all(x.organ == y.organ and len(x.inclusions) == len(y.inclusions) for x, y in zip(a, c))


def test_detected_metric():
    import numpy as np

    from explore.metrics import evaluate
    from haptic.contracts import Scene, StiffnessMap

    gt = np.array([True, True, False, False])
    scene = Scene(0, "liver", 3.3, [], gt, np.full(4, 3.3), 0, "m")
    def smap(p):
        return StiffnessMap("m", np.full(4, 3.3), np.full(4, 0.1), np.array(p, dtype=float), (3.3, 0.1), 0, [])
    assert evaluate(smap([0.9, 0.1, 0.1, 0.1]), scene)["detected"] == 1.0
    assert evaluate(smap([0.1, 0.1, 0.9, 0.9]), scene)["detected"] == 0.0
    clean = Scene(0, "liver", 3.3, [], np.zeros(4, dtype=bool), np.full(4, 3.3), 0, "m")
    assert np.isnan(evaluate(smap([0.9, 0.1, 0.1, 0.1]), clean)["detected"])


def test_budget_straddle_kappa_schedule():
    pol = registry.build("policy", {"name": "gp_straddle_budget", "params": {"kappa_end": 1.0, "kappa_far": 16, "horizon": 40}}, seed=0)
    assert pol.kappa(1) == 1.0  # 마지막 한 번은 경계 다듬기
    assert pol.kappa(40) == 16.0 and pol.kappa(100) == 16.0  # horizon 이상은 고정
    ks = [pol.kappa(n) for n in range(1, 41)]
    assert all(a < b for a, b in zip(ks, ks[1:]))  # 남은 횟수가 많을수록 넓게 살핀다


def test_run_experiment_per_budget(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "configs" / "d_budget.yaml"))
    cfg["seeds"], cfg["budgets"] = [0], [2, 4]
    cfg["base"]["n_scenes"] = 3
    cfg["base"]["validate"] = True
    cfg["methods"] = [m for m in cfg["methods"] if m["name"] == "gp_straddle_budget"]
    cfg["priors"] = cfg["priors"][:1]
    out = run_experiment(cfg, tmp_path / "exp", workers=1)
    curve = list(csv.DictReader(open(out / "curve.csv")))
    assert [int(r["step"]) for r in curve] == [0, 2, 4]  # 예산마다 에피소드를 따로 돌리고 마지막 스텝만 남긴다
