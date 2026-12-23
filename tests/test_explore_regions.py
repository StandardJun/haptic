"""Constrained policies and the actual B/C episode loop; no learned model needed."""

import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest
import yaml

from contact.mock import MockTissue
from explore.demo_region_episode import run_demo as run_episode_demo
from explore.mock import GridPolicy
from explore.regions import ContactRegion, NoContactCandidate, load_contact_region
from explore.run_episode import run, run_rows
from explore.run_experiment import run_experiment
from haptic import registry
from haptic.contracts import LocalStiffnessObs, Policy
from perception.demo_projection import run_demo as run_projection_demo

ROOT = Path(__file__).resolve().parents[1]
# fem_curve_coverage는 정해진 메시(dome 225점)와 49점 영역에서만 동작한다. tests/test_fem_method.py에서 검사한다.
POLICIES = tuple(name for name in registry.REGISTRY["policy"] if name != "fem_curve_coverage")


def config(n_scenes=1, budget=5, policy="random"):
    return {
        "name": "region_test", "seed": 7, "scene_seed": 20261113, "n_scenes": n_scenes,
        "budget": budget, "validate": True,
        "mesh": {"name": "mock_grid", "params": {"n": 5, "size_m": 0.04}},
        "prior": {"name": "mock_prior", "params": {"mode": "uniform"}},
        "scenes": {"name": "mock_scenes"}, "tissue": {"name": "mock"},
        "estimator": {"name": "hertz_ls"}, "mapper": {"name": "mock_nearest"},
        "policy": {"name": policy}, "press": {"max_depth_m": 0.004, "max_force_N": 1.0},
    }


def save_region(path, mesh, mask, **overrides):
    values = dict(mesh_id=np.array(mesh.mesh_id), vertex_id=np.arange(mesh.n_vertices),
                  vertices=mesh.vertices, faces=mesh.faces, normals=mesh.normals,
                  allowed_vertices=np.asarray(mask, dtype=bool))
    values.update(overrides)
    np.savez_compressed(path, **values)
    return path


@pytest.fixture
def world():
    mesh = registry.build("mesh", config()["mesh"])
    prior = registry.build("prior", "mock_prior").table()
    return mesh, prior


@pytest.mark.parametrize("name", POLICIES)
def test_every_policy_exhausts_only_the_allowed_original_ids(world, name):
    mesh, prior = world
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[[1, 6, 18]] = True
    policy = registry.build("policy", name, seed=0)
    assert isinstance(policy, Policy)  # Shared v1 signatures still work.
    policy.set_contact_region(ContactRegion(mesh.mesh_id, mask))
    mapper = registry.build("mapper", "mock_nearest")
    smap = mapper.reset(mesh, prior)
    policy.reset(mesh, prior)
    picks = []
    for _ in range(3):
        vertex = policy.select(smap, mesh, prior, 5)
        picks.append(vertex)
        smap = mapper.update(LocalStiffnessObs(vertex, 3.3, 0.05, "test"))
    assert set(picks) == {1, 6, 18}
    with pytest.raises(NoContactCandidate, match="candidates_exhausted"):
        policy.select(smap, mesh, prior, 1)


@pytest.mark.parametrize("name", POLICIES)
def test_empty_region_never_falls_back(world, name):
    mesh, prior = world
    policy = registry.build("policy", name, seed=0)
    policy.set_contact_region(ContactRegion(mesh.mesh_id, np.zeros(mesh.n_vertices, dtype=bool)))
    policy.reset(mesh, prior)
    smap = registry.build("mapper", "mock_nearest").reset(mesh, prior)
    with pytest.raises(NoContactCandidate, match="no_valid_contact"):
        policy.select(smap, mesh, prior, 10)


@pytest.mark.parametrize("name", ("gp_ucb", "gp_straddle"))
def test_spacing_relaxes_inside_region_only(world, name):
    mesh, prior = world
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[[0, 1]] = True
    policy = registry.build("policy", {"name": name, "params": {"min_spacing_m": 0.025}}, seed=0)
    policy.set_contact_region(ContactRegion(mesh.mesh_id, mask))
    mapper = registry.build("mapper", "mock_nearest")
    mapper.reset(mesh, prior)
    smap = mapper.update(LocalStiffnessObs(0, 3.3, 0.05, "test"))
    policy.reset(mesh, prior)
    # Vertex 1 is close to 0. All well-spaced vertices are forbidden.
    assert policy.select(smap, mesh, prior, 1) == 1


@pytest.mark.parametrize("name", POLICIES)
def test_clearing_region_restores_legacy_selection(world, name):
    mesh, prior = world
    left = registry.build("policy", name, seed=123)
    right = registry.build("policy", name, seed=123)
    right.set_contact_region(ContactRegion(mesh.mesh_id, np.zeros(mesh.n_vertices, dtype=bool)))
    right.set_contact_region(None)
    left.reset(mesh, prior)
    right.reset(mesh, prior)
    mapper = registry.build("mapper", "mock_nearest")
    smap = mapper.reset(mesh, prior)
    for _ in range(6):
        a = left.select(smap, mesh, prior, 5)
        b = right.select(smap, mesh, prior, 5)
        assert a == b
        smap = mapper.update(LocalStiffnessObs(a, 3.3, 0.05, "test"))


def test_contact_region_copies_and_protects_mask(world):
    mesh, _ = world
    mask = np.ones(mesh.n_vertices, dtype=bool)
    region = ContactRegion(mesh.mesh_id, mask)
    mask[:] = False
    assert region.allowed_vertices.all()
    with pytest.raises(ValueError):
        region.allowed_vertices[0] = False
    with pytest.raises(ValueError):
        ContactRegion(mesh.mesh_id, np.ones(mesh.n_vertices))


@pytest.mark.parametrize("field", ("mesh_id", "vertex_id", "vertices", "faces", "normals", "allowed_vertices"))
def test_region_file_rejects_mismatched_metadata(tmp_path, world, field):
    mesh, _ = world
    bad = {
        "mesh_id": np.array("other_mesh"), "vertex_id": np.arange(mesh.n_vertices)[::-1],
        "vertices": mesh.vertices + 1e-6, "faces": mesh.faces[::-1], "normals": -mesh.normals,
        "allowed_vertices": np.ones(mesh.n_vertices),
    }
    path = save_region(tmp_path / "bad.npz", mesh, np.ones(mesh.n_vertices), **{field: bad[field]})
    with pytest.raises(ValueError):
        load_contact_region(path, mesh)


def test_region_file_requires_registration_metadata(tmp_path, world):
    mesh, _ = world
    path = tmp_path / "incomplete.npz"
    np.savez(path, allowed_vertices=np.ones(mesh.n_vertices, dtype=bool))
    with pytest.raises(ValueError, match="missing"):
        load_contact_region(path, mesh)


@pytest.mark.parametrize("name", POLICIES)
def test_actual_press_calls_respect_mask_and_stop_on_exhaustion(tmp_path, world, name):
    mesh, _ = world
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[[1, 6, 18]] = True
    cfg = config(budget=5, policy=name)
    cfg["contact_region"] = {"path": str(save_region(tmp_path / "region.npz", mesh, mask))}
    calls = []
    original = MockTissue.press

    def press(tissue, command):
        calls.append(command.vertex_id)
        return original(tissue, command)

    with patch.object(MockTissue, "press", new=press):
        rows = run_rows(cfg)
    assert set(calls) == {1, 6, 18}
    assert len(calls) == 3
    assert rows[-1]["termination_reason"] == "candidates_exhausted"
    assert rows[-1]["actual_contacts"] == 3
    assert len(rows) == 4  # initial state + actual contacts, no fake rows
    assert all(row["contact_allowed"] for row in rows[1:])


def test_empty_scenes_remain_in_summary_and_make_zero_presses(tmp_path, world):
    mesh, _ = world
    cfg = config(n_scenes=3)
    cfg["contact_region"] = str(save_region(tmp_path / "empty.npz", mesh, np.zeros(mesh.n_vertices)))
    with patch.object(MockTissue, "press", side_effect=AssertionError("press must not run")) as press:
        out = run(cfg, tmp_path / "out")
    press.assert_not_called()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_scenes"] == 3
    assert summary["actual_contacts"] == 0
    assert summary["termination_counts"] == {"no_valid_contact": 3}
    assert summary["final_step_mean"]["logE_rmse"] is not None


@pytest.mark.parametrize("invalid_vertex", (0, -1, 25, 1.5, True))
def test_runner_aborts_invalid_selection_before_press(tmp_path, world, invalid_vertex):
    mesh, _ = world
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[6] = True
    cfg = config(policy="grid")
    cfg["contact_region"] = str(save_region(tmp_path / "one.npz", mesh, mask))
    with patch.object(GridPolicy, "select", return_value=invalid_vertex):
        with patch.object(MockTissue, "press") as press:
            with pytest.raises(ValueError, match="press aborted"):
                run_rows(cfg)
        press.assert_not_called()


def test_missing_region_does_not_become_unrestricted(tmp_path):
    cfg = config()
    cfg["contact_region"] = str(tmp_path / "missing.npz")
    with patch.object(MockTissue, "press") as press:
        with pytest.raises(FileNotFoundError):
            run_rows(cfg)
    press.assert_not_called()


def test_scene_specific_files_are_applied_per_reset(tmp_path, world):
    mesh, _ = world
    for sid, indices in ((0, []), (1, [3, 4])):
        mask = np.zeros(mesh.n_vertices, dtype=bool)
        mask[indices] = True
        save_region(tmp_path / f"scene_{sid}.npz", mesh, mask)
    cfg = config(n_scenes=2)
    cfg["contact_region"] = {"path": str(tmp_path / "scene_{scene_id}.npz")}
    rows = run_rows(cfg)
    assert len([r for r in rows if r["scene_id"] == 0]) == 1
    actual = [r for r in rows if r["scene_id"] == 1 and r["step"] > 0]
    assert {r["vertex_id"] for r in actual} == {3, 4}


def test_evaluation_keeps_full_mesh_domain(tmp_path, world):
    mesh, _ = world
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[6] = True
    cfg = config(budget=1)
    cfg["contact_region"] = str(save_region(tmp_path / "one.npz", mesh, mask))
    latest = {}

    def observe(scene, current_mesh, smap, region):
        latest.update(scene=scene, mesh=current_mesh, smap=smap)

    rows = run_rows(cfg, on_step=observe)
    assert len(latest["smap"].mean_logE) == mesh.n_vertices
    expected = np.sqrt(np.mean((latest["smap"].mean_logE - latest["scene"].gt_logE) ** 2))
    assert_allclose(rows[-1]["logE_rmse"], expected)
    assert rows[-1]["n_gt_abnormal"] == latest["scene"].gt_abnormal.sum()


def test_experiment_keeps_stopped_scenes_in_all_budget_means(tmp_path, world):
    mesh, _ = world
    for sid, indices in ((0, []), (1, [3, 4]), (2, list(range(mesh.n_vertices)))):
        mask = np.zeros(mesh.n_vertices, dtype=bool)
        mask[indices] = True
        save_region(tmp_path / f"scene_{sid}.npz", mesh, mask)
    base = config(n_scenes=3)
    base["scenes"]["params"] = {"max_inclusions": 0}
    base["contact_region"] = {"path": str(tmp_path / "scene_{scene_id}.npz")}
    cfg = {
        "name": "budget_test", "scene_seed": base["scene_seed"], "seeds": [0], "budgets": [1, 3], "base": base,
        "methods": [{"name": "random", "policy": {"name": "random"}}],
        "priors": [{"name": "uniform", "override": {"prior": base["prior"]}}],
        "reference_tissue": {"name": "mock", "params": {"noise_rel": 0., "noise_abs_N": 0.}},
    }
    out = run_experiment(cfg, tmp_path / "experiment", workers=1)
    with (out / "curve.csv").open(encoding="utf-8") as file:
        curve = list(csv.DictReader(file))
    assert len(curve) == 4
    assert all(int(row["n_scenes"]) == 3 for row in curve)
    assert_allclose(float(curve[-1]["actual_contacts"]), 5 / 3)
    assert_allclose(float(curve[-1]["early_stop_rate"]), 2 / 3)
    with (out / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    empty_at_last_budget = next(r for r in rows if r["scene_id"] == "0" and r["step"] == "3")
    assert int(empty_at_last_budget["actual_contacts"]) == 0
    assert empty_at_last_budget["termination_reason"] == "no_valid_contact"


def test_unrestricted_smoke_still_matches_baseline(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    out = run(cfg, tmp_path / "smoke")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_scenes"] == 3
    assert_allclose(summary["final_step_mean"]["dice"], 2 / 3)
    assert_allclose(summary["final_step_mean"]["logE_rmse"], 0.26298054389599007)


def test_visual_demo_uses_real_episode_results(tmp_path):
    projection_dir = tmp_path / "projection"
    run_projection_demo(projection_dir, n=11, width=200, height=160)
    cfg = config(budget=4, policy="gp_straddle")
    cfg["mesh"] = {"name": "dome", "params": {"n": 11}}
    cfg["contact_region"] = {"path": str(projection_dir / "projection.npz")}
    cfg["mapper"] = {"name": "graph_gp", "params": {"n_modes": 20}}
    out = run_episode_demo(cfg, tmp_path / "episode")
    assert (out / "episode.png").is_file()
    with np.load(out / "episode.npz") as data:
        assert len(data["pressed_vertex_ids"]) == 4
        assert data["allowed_vertices"][data["pressed_vertex_ids"]].all()
        assert len(data["mean_logE"]) == 121
