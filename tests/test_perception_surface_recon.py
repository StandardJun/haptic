"""AMOS 실제 CT 간 메시(amos_liver) 및 깊이 영상 기반 3D 표면 복원(reconstructed_liver) 테스트."""

import numpy as np
from scipy.sparse.csgraph import connected_components

from haptic import registry
from haptic.contracts import PressCommand
from perception.surface_recon import (
    DEFAULT_LIVER_OBJ,
    evaluate_reconstruction,
    make_virtual_camera,
    reconstruct_surface_from_depth,
    render_depth_with_noise,
)


def test_amos_liver_mesh_registry_and_geometry():
    assert DEFAULT_LIVER_OBJ.is_file()
    mesh = registry.build("mesh", "amos_liver")
    mesh.validate()
    assert 2000 <= mesh.n_vertices <= 5000
    n_comp, _ = connected_components(mesh.adjacency, directed=False)
    assert n_comp == 1

    noisy = registry.build("mesh", {"name": "amos_liver", "params": {"noise_m": 0.001, "seed": 0}})
    noisy.validate()
    ev = evaluate_reconstruction(noisy, mesh)
    assert 0.5 < ev["dist_mean_mm"] < 1.2


def test_reconstruct_surface_from_dome_depth_clear_and_occluded():
    dome = registry.build("mesh", {"name": "dome", "params": {"n": 25}})
    cam = make_virtual_camera(dome, view_dir=(0.15, -0.25, 1.0), width=120, height=96, focal_px=140.0)
    depth0, valid0 = render_depth_with_noise(dome, cam, noise_m=0.0, occluded=False, seed=0)
    rec0 = reconstruct_surface_from_depth(depth0, cam, valid_mask=valid0, target_vertices=1200, taubin_iters=0)
    rec0.validate()
    m0 = evaluate_reconstruction(rec0, dome)
    assert m0["dist_mean_mm"] < 0.3
    assert m0["flipped_normal_frac"] == 0.0

    depth1, valid1 = render_depth_with_noise(dome, cam, noise_m=0.001, occluded=True, seed=1)
    rec1 = reconstruct_surface_from_depth(depth1, cam, valid_mask=valid1, target_vertices=1200, taubin_iters=3)
    rec1.validate()
    m1 = evaluate_reconstruction(rec1, dome)
    assert m1["dist_mean_mm"] < 1.5
    assert m1["flipped_normal_frac"] == 0.0


def test_reconstructed_liver_runs_haptic_episode():
    mesh = registry.build(
        "mesh",
        {"name": "reconstructed_liver", "params": {"noise_m": 0.001, "occluded": False, "width": 140, "height": 112, "focal_px": 124.0}},
    )
    mesh.validate()
    assert 1500 <= mesh.n_vertices <= 5000

    prior_provider = registry.build("prior", {"name": "segformer_prior", "params": {"domain": "real"}}, seed=0)
    scene = registry.build("scenes", {"name": "mock_scenes", "params": {"organs": ("liver",)}}).generate(mesh, prior_provider.table(), 1, seed=0)[0]
    prior = prior_provider.for_scene(scene)
    tissue = registry.build("tissue", "surrogate", seed=0)
    est = registry.build("estimator", "hertz_ls")
    mapper = registry.build("mapper", {"name": "graph_gp", "params": {"n_modes": 80}})
    policy = registry.build("policy", "gp_straddle", seed=0)

    tissue.reset(scene, mesh)
    smap = mapper.reset(mesh, prior)
    policy.reset(mesh, prior)
    for left in range(5, 0, -1):
        v = policy.select(smap, mesh, prior, left)
        res = tissue.press(PressCommand(scene.scene_id, v, 0.004, 1.0))
        res.validate()
        obs = est(res)
        obs.validate()
        smap = mapper.update(obs)
        smap.validate(mesh.n_vertices)
    assert smap.n_obs == 5
