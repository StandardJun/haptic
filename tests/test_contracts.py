"""모든 목업 출력이 규약(validate)을 통과하는지, 위반은 잡아내는지."""

import numpy as np
import pytest

from haptic import registry
from haptic.contracts import (
    CONTRACT_VERSION,
    ContractError,
    LocalEstimator,
    Mapper,
    Policy,
    PressCommand,
    Tissue,
)
from haptic.registry import REGISTRY


@pytest.fixture(scope="module")
def world():
    mesh = registry.build("mesh", "mock_grid")
    perception = registry.build("prior", "mock_prior")
    scenes = registry.build("scenes", "mock_scenes").generate(mesh, perception.table(), 8, seed=0)
    return mesh, perception, scenes


def test_version():
    assert CONTRACT_VERSION == "1.0"


def test_registry_entries_import():
    for kind, entries in REGISTRY.items():
        for name in entries:
            registry.resolve(kind, name)


def test_mesh_and_prior(world):
    mesh, perception, scenes = world
    mesh.validate()
    assert mesh.n_vertices == 400
    perception.table().validate()
    for mode in ("uniform", "oracle", "flat"):
        registry.build("prior", {"name": "mock_prior", "params": {"mode": mode}}).for_scene(scenes[0]).validate()
    assert "placeholder" in perception.table().source


def test_scenes(world):
    mesh, _, scenes = world
    for s in scenes:
        s.validate(mesh.n_vertices)
    assert any(len(s.inclusions) > 0 for s in scenes)
    assert any(s.gt_abnormal.any() for s in scenes)


@pytest.mark.parametrize("mapper_name", sorted(REGISTRY["mapper"]))
# fem_curve_coverage는 정해진 메시(dome 225점)와 접촉 영역에서만 동작한다. tests/test_fem_method.py에서 검사한다.
@pytest.mark.parametrize("policy_name", sorted(set(REGISTRY["policy"]) - {"fem_curve_coverage"}))
def test_episode_objects(world, mapper_name, policy_name):
    mesh, perception, scenes = world
    scene = next(s for s in scenes if s.gt_abnormal.any())
    prior = perception.for_scene(scene)
    tissue = registry.build("tissue", "mock", seed=0)
    est = registry.build("estimator", "hertz_ls")
    mapper = registry.build("mapper", mapper_name)
    policy = registry.build("policy", policy_name, seed=0)
    assert isinstance(tissue, Tissue) and isinstance(est, LocalEstimator)
    assert isinstance(mapper, Mapper) and isinstance(policy, Policy)

    tissue.reset(scene, mesh)
    smap = mapper.reset(mesh, prior)
    smap.validate(mesh.n_vertices)
    policy.reset(mesh, prior)
    for left in range(5, 0, -1):
        v = policy.select(smap, mesh, prior, left)
        cmd = PressCommand(scene.scene_id, v, 0.004, 1.0)
        cmd.validate(mesh.n_vertices)
        res = tissue.press(cmd)
        res.validate()
        obs = est(res)
        obs.validate()
        smap = mapper.update(obs)
        smap.validate(mesh.n_vertices)
    assert smap.n_obs == 5


def test_hertz_estimate_recovers_stiffness(world):
    """잡음 없는 Hertz 곡선이면 추정 logE가 정답과 같아야 한다."""
    mesh, _, scenes = world
    scene = scenes[0]
    tissue = registry.build("tissue", {"name": "mock", "params": {"noise_rel": 0.0, "noise_abs_N": 0.0}})
    tissue.reset(scene, mesh)
    obs = registry.build("estimator", "hertz_ls")(tissue.press(PressCommand(scene.scene_id, 7, 0.004, 1.0)))
    assert abs(obs.logE_hat - scene.gt_logE[7]) < 1e-9


def test_violations_are_caught(world):
    mesh, perception, scenes = world
    bad = perception.table()
    bad.organ_probs = {**bad.organ_probs, "liver": 0.9}
    with pytest.raises(ContractError):
        bad.validate()

    smap = registry.build("mapper", "mock_nearest").reset(mesh, perception.for_scene(scenes[0]))
    smap.p_abnormal = smap.p_abnormal + 2.0
    with pytest.raises(ContractError):
        smap.validate()

    mesh.normals[0] *= 2.0
    try:
        with pytest.raises(ContractError):
            mesh.validate()
    finally:
        mesh.normals[0] /= 2.0

    s = scenes[0]
    saved = s.gt_logE
    s.gt_logE = np.full_like(saved, 3000.0)  # Pa를 log 없이 넣은 실수
    try:
        with pytest.raises(ContractError):
            s.validate()
    finally:
        s.gt_logE = saved
