"""누르기 결과 저장(contact/cache.py)과 위치별 기하 편차 보정(contact/geometry_calibration.py) 검사."""

import json
import time

import numpy as np
import pytest

from contact.geometry_calibration import SCHEMA, CalibratedHertzEstimator
from haptic import registry
from haptic.contracts import PressCommand
from haptic.errors import InfeasibleContactError


@pytest.fixture
def world():
    mesh = registry.build("mesh", {"name": "mock_grid", "params": {"size_m": 0.04, "n": 5}})
    table = registry.build("prior", {"name": "mock_prior", "params": {"mode": "uniform"}}, seed=0).table()
    scene = registry.build("scenes", {"name": "mock_scenes", "params": {"max_inclusions": 0}}).generate(mesh, table, 1, 0)[0]
    return mesh, scene


def test_cache_returns_identical_result_without_solving_again(tmp_path, world):
    mesh, scene = world
    spec = {"name": "cached", "params": {"tissue": {"name": "surrogate", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}},
                                         "cache_dir": str(tmp_path)}}
    first = registry.build("tissue", spec, seed=0)
    first.reset(scene, mesh)
    a = first.press(PressCommand(scene.scene_id, 3, 0.004, 1.0))
    second = registry.build("tissue", spec, seed=0)
    second.reset(scene, mesh)
    b = second.press(PressCommand(scene.scene_id, 3, 0.004, 1.0))
    assert (first.misses, first.hits, second.misses, second.hits) == (1, 0, 0, 1)
    assert np.array_equal(a.depth_m, b.depth_m) and np.array_equal(a.force_N, b.force_N)
    assert a.probe_radius_m == b.probe_radius_m and a.backend == b.backend
    second.press(PressCommand(scene.scene_id, 4, 0.004, 1.0))  # 다른 꼭짓점은 새로 푼다
    assert second.misses == 1


def test_timeout_becomes_infeasible_contact_and_is_remembered(tmp_path, world, monkeypatch):
    mesh, scene = world
    from contact import surrogate

    def stuck(self, cmd):
        time.sleep(30)

    monkeypatch.setattr(surrogate.SurrogateTissue, "press", stuck)
    spec = {"name": "cached", "params": {"tissue": "surrogate", "cache_dir": str(tmp_path), "timeout_s": 0.5}}
    tissue = registry.build("tissue", spec, seed=0)
    tissue.reset(scene, mesh)
    started = time.time()
    with pytest.raises(InfeasibleContactError):
        tissue.press(PressCommand(scene.scene_id, 2, 0.004, 1.0))
    with pytest.raises(InfeasibleContactError):  # 두 번째는 저장된 결과로 바로 실패한다
        tissue.press(PressCommand(scene.scene_id, 2, 0.004, 1.0))
    assert time.time() - started < 10 and tissue.hits == 1


def test_calibrated_estimator_subtracts_vertex_bias(tmp_path, world):
    mesh, scene = world
    path = tmp_path / "cal.json"
    path.write_text(json.dumps({"schema": SCHEMA, "vertex_ids": [3], "bias_logE": [-0.25]}), encoding="utf-8")
    tissue = registry.build("tissue", {"name": "surrogate", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}}, seed=0)
    tissue.reset(scene, mesh)
    result = tissue.press(PressCommand(scene.scene_id, 3, 0.004, 1.0))
    plain = registry.build("estimator", "hertz_ls")(result)
    calibrated = registry.build("estimator", {"name": "hertz_ls_calibrated", "params": {"calibration_path": str(path)}})(result)
    assert calibrated.logE_hat == pytest.approx(plain.logE_hat + 0.25) and calibrated.vertex_id == 3
    other = tissue.press(PressCommand(scene.scene_id, 4, 0.004, 1.0))
    with pytest.raises(ValueError):
        registry.build("estimator", {"name": "hertz_ls_calibrated", "params": {"calibration_path": str(path)}})(other)
