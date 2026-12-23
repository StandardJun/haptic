"""통합 파이프라인(인지 → 탐색 → 접촉 → 지도 → 판정)의 연결부 검사.

학습된 SegFormer 가중치는 저장소에 없으므로, 가중치가 필요한 검사는 가중치가 있을 때만 돈다.
나머지는 렌더가 아는 표면 마스크를 돌려주는 가짜 모델로 인지 단계의 저장 형식과 이후 연결을 확인한다.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from explore import fem_method as fm
from explore.regions import ContactRegion, load_contact_region
from haptic import registry
from perception import scene_rgb
from perception.raycast import render_scene

ROOT = Path(__file__).resolve().parents[1]


class RenderedSurfaceModel:
    """렌더가 아는 표면 픽셀을 그대로 마스크로 돌려준다(가중치 없이 연결만 확인하는 용도)."""

    def __init__(self, mesh, keep=None):
        mask = render_scene((mesh,), scene_rgb.camera_for()).geometry_id == 0
        if keep is not None:
            mask &= keep(*np.indices(mask.shape))
        self.mask = mask

    def predict(self, _rgb):
        return [{"mask": self.mask, "label": "liver", "probabilities": [0.9, 0.05, 0.03, 0.02], "score": 0.9,
                 "box": [0, 0, 10, 10]}]


class NoDetectionModel:
    def predict(self, _rgb):
        return []


@pytest.fixture(scope="module")
def mesh():
    return registry.build("mesh", fm.MESH)


@pytest.fixture(scope="module")
def candidates(mesh):
    return load_contact_region({"path": str(fm.REGION_PATH)}, mesh).allowed_vertices.copy()


def test_perception_writes_region_and_prior(tmp_path, mesh, candidates):
    record = scene_rgb.perceive(mesh, 5, tmp_path, RenderedSurfaceModel(mesh), {"device": "test"}, candidates)
    assert record["status"] == "ok" and record["label"] == "liver" and record["mask_iou_vs_render"] == 1.0
    region = load_contact_region({"path": str(tmp_path / "scene_{scene_id}" / "region.npz")}, mesh, 5)
    # 가림 없는 시점에서는 49개 접촉 위치가 모두 보인다. 영역은 원래 꼭짓점 번호 그대로다.
    assert np.array_equal(region.allowed_vertices, candidates) and record["allowed_vertices"] == 49
    assert (tmp_path / "scene_5" / "rgb.png").is_file() and (tmp_path / "scene_5" / "mask.png").is_file()

    prior_source = registry.build("prior", {"name": "rgb_prior", "params": {"root": str(tmp_path)}}, seed=0)
    scene = registry.build("scenes", {"name": "mock_scenes", "params": {"max_inclusions": 0, "scene_id_start": 5}}).generate(
        mesh, prior_source.table(), 1, 0)[0]
    prior = prior_source.for_scene(scene)
    prior.validate()
    assert prior.organ_probs["liver"] == pytest.approx(0.9) and "SegFormer" in prior.source
    assert prior.mu_logE == prior_source.table().mu_logE  # 강성 표는 문헌 표 그대로


def test_perception_failure_is_recorded_not_hidden(tmp_path, mesh, candidates):
    record = scene_rgb.perceive(mesh, 6, tmp_path, NoDetectionModel(), {"device": "test"}, candidates)
    assert record["status"] == "no_detection" and record["allowed_vertices"] == 0
    region = load_contact_region({"path": str(tmp_path / "scene_6" / "region.npz")}, mesh)
    assert not region.allowed_vertices.any()  # 인식이 실패하면 누를 곳이 없다. 다른 영역으로 몰래 바꾸지 않는다
    prior_source = registry.build("prior", {"name": "rgb_prior", "params": {"root": str(tmp_path)}}, seed=0)
    scene = registry.build("scenes", {"name": "mock_scenes", "params": {"max_inclusions": 0, "scene_id_start": 6}}).generate(
        mesh, prior_source.table(), 1, 0)[0]
    assert set(prior_source.for_scene(scene).organ_probs.values()) == {0.25}


def test_partial_mask_shrinks_region(tmp_path, mesh, candidates):
    half = RenderedSurfaceModel(mesh, keep=lambda y, x: x < 256)
    record = scene_rgb.perceive(mesh, 7, tmp_path, half, {"device": "test"}, candidates)
    assert 0 < record["allowed_vertices"] < 49
    region = load_contact_region({"path": str(tmp_path / "scene_7" / "region.npz")}, mesh)
    assert not (region.allowed_vertices & ~candidates).any()


def test_policy_substitutes_missing_fixed_site(mesh, candidates):
    policy = registry.build("policy", "fem_curve_coverage", seed=0)
    first5 = list(policy.descriptor["first5"])
    allowed = candidates.copy()
    allowed[first5[0]] = False
    policy.set_contact_region(ContactRegion(mesh.mesh_id, allowed))
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}, seed=0).table()
    mapper = registry.build("mapper", {"name": "graph_gp", "params": {"n_modes": 80}})
    smap = mapper.reset(mesh, prior)
    policy.reset(mesh, prior)
    chosen = policy.select(smap, mesh, prior, 40)
    assert allowed[chosen] and chosen != first5[0]
    others = np.flatnonzero(allowed)
    nearest = others[np.linalg.norm(mesh.vertices[others] - mesh.vertices[first5[0]], axis=1).argmin()]
    assert chosen == nearest and policy.last_decision["wanted_vertex"] == first5[0]


def test_liver_only_scenes_and_default_unchanged(mesh):
    table = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}, seed=0).table()
    liver = registry.build("scenes", {"name": "fem_valid_scenes", "params": {"organs": ["liver"]}}).generate(mesh, table, 6, 3)
    assert {s.organ for s in liver} == {"liver"} and [len(s.inclusions) for s in liver] == [0, 1, 2, 0, 1, 2]
    default = registry.build("scenes", "fem_valid_scenes").generate(mesh, table, 3, 3)
    explicit = registry.build("scenes", {"name": "fem_valid_scenes", "params": {"organs": ["liver", "spleen", "pancreas"]}}).generate(mesh, table, 3, 3)
    assert [(s.organ, s.background_logE) for s in default] == [(s.organ, s.background_logE) for s in explicit]
    assert [s.organ for s in default] == ["liver", "spleen", "pancreas"]


def test_runner_keeps_last_map_when_region_runs_out(tmp_path, mesh, candidates):
    """Perception 영역이 예산보다 작으면 있는 만큼만 누르고 마지막 지도를 남은 스텝에 둔다."""
    pytest.importorskip("skfem")
    from explore import run_fem_live

    small = RenderedSurfaceModel(mesh, keep=lambda y, x: x < 200)
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    cfg["base"]["n_scenes"], cfg["seeds"], cfg["priors"] = 1, [0], cfg["priors"][:1]
    start = cfg["base"]["scenes"]["params"]["scene_id_start"]
    record = scene_rgb.perceive(mesh, start, tmp_path, small, {"device": "test"}, candidates)
    n_allowed = record["allowed_vertices"]
    assert 0 < n_allowed < 40
    override = cfg["priors"][0]["override"]
    override["prior"]["params"]["root"] = str(tmp_path)
    override["contact_region"]["path"] = str(tmp_path / "scene_{scene_id}" / "region.npz")
    rows = run_fem_live._job((cfg, cfg["priors"][0], 0, slice(0, 1)))
    head = [r for r in rows if r["output"] == "head"]
    assert [r["step"] for r in head] == list(range(41))
    pressed = [r["vertex_id"] for r in head if r["vertex_id"] != ""]
    assert len(pressed) == len(set(pressed)) == n_allowed
    assert all(r["vertex_id"] == "" and r["dice"] == head[n_allowed]["dice"] for r in head[n_allowed + 1:])


@pytest.mark.skipif(not (ROOT / "results/perception_detection/dense_seed311/segformer_b0/detector.pt").is_file(), reason="SegFormer 가중치가 results/ 아래에 없다(드라이브에서 받아야 한다)")
def test_trained_model_segments_rendered_dome(tmp_path, mesh, candidates, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(ROOT)
    model, info = scene_rgb.load_model("cpu")
    record = scene_rgb.perceive(mesh, 12001, tmp_path, model, info, candidates)
    assert record["label"] == "liver" and record["mask_iou_vs_render"] > 0.9 and record["allowed_vertices"] >= 45


def test_scene_prior_keeps_scenes_when_map_prior_table_changes(tmp_path, mesh):
    """지도의 사전 표를 바꿔도 장면은 scene_prior(문헌 표)로 만들어진다."""
    from explore.run_episode import Episode

    table = yaml.safe_load((ROOT / "perception" / "organ_priors.yaml").read_text(encoding="utf-8"))
    table["organs"]["liver"]["mu_logE"] = 4.5
    other = tmp_path / "table.yaml"
    other.write_text(yaml.safe_dump(table, allow_unicode=True), encoding="utf-8")
    base = {"seed": 0, "n_scenes": 3, "budget": 1, "validate": True,
            "mesh": {"name": "mock_grid", "params": {"size_m": 0.04, "n": 5}},
            "scenes": {"name": "mock_scenes", "params": {"organs": ["liver"], "max_inclusions": 0}},
            "tissue": "surrogate", "estimator": "hertz_ls", "mapper": "graph_gp", "policy": "grid"}
    literature = {"name": "segformer_prior", "params": {"mode": "oracle", "domain": "sim"}}
    shifted = {"name": "segformer_prior", "params": {"mode": "oracle", "domain": "sim", "table_path": str(other)}}
    reference = Episode({**base, "prior": literature})
    separate = Episode({**base, "prior": shifted, "scene_prior": literature})
    coupled = Episode({**base, "prior": shifted})
    assert [s.background_logE for s in separate.scenes] == [s.background_logE for s in reference.scenes]
    assert [s.background_logE for s in coupled.scenes] != [s.background_logE for s in reference.scenes]
    separate.reset(separate.scenes[0])
    assert separate.prior.mu_logE["liver"] == 4.5  # 지도는 바뀐 표를 본다


def test_organ_view_prior_reads_saved_inference(tmp_path, mesh):
    record = {"scene_id": 9, "scene_organ": "spleen", "status": "ok", "label": "spleen", "probabilities": [0.1, 0.8, 0.05, 0.05], "correct": True}
    (tmp_path / "scene_9").mkdir()
    (tmp_path / "scene_9" / "organ_view.json").write_text(json.dumps(record), encoding="utf-8")
    source = registry.build("prior", {"name": "rgb_prior", "params": {"root": str(tmp_path), "source": "organ_view"}}, seed=0)
    scene = registry.build("scenes", {"name": "mock_scenes", "params": {"max_inclusions": 0, "scene_id_start": 9}}).generate(
        mesh, source.table(), 1, 0)[0]
    assert source.for_scene(scene).organ_probs["spleen"] == pytest.approx(0.8)


def test_felt_prior_table_loads_as_prior():
    path = ROOT / "perception" / "organ_priors_felt_dome.yaml"
    prior = registry.build("prior", {"name": "segformer_prior", "params": {"mode": "oracle", "domain": "sim", "table_path": str(path)}}, seed=0).table()
    prior.validate()
    literature = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "sim"}}, seed=0).table()
    assert prior.abnormal_ratio == literature.abnormal_ratio and prior.mu_logE["other"] == literature.mu_logE["other"]
    assert all(prior.sd_logE[o] > literature.sd_logE[o] for o in ("liver", "spleen", "pancreas"))
