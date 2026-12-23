"""Controlled study conventions and immutable-mesh material comparisons."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from contact.organ_fem import OrganFEMTissue
from contact.organ_mesh import inclusion_seed_points, surface_distance, tetrahedralize
from contact.verification import homogeneous_scene
from contact.verify_organ import FixedMeshOrganFEM, condition_cases, compare_order
from contact.validation_report import write_report
from haptic.contracts import SurfaceMesh, PressCommand
from perception.mock import adjacency_from_faces


@pytest.fixture
def example():
    v = np.array(list(product((-.02, .02), repeat=3)))
    f = ConvexHull(v).simplices.astype(np.int64)
    tri = v[f]
    inward = np.einsum("ij,ij->i", np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), tri.mean(axis=1)) < 0
    f[inward] = f[inward, ::-1]
    normals = v/np.linalg.norm(v, axis=1)[:, None]
    mesh = SurfaceMesh("cube", v, f, normals, adjacency_from_faces(f, len(v)))
    cfg = {"vertex_id": 7, "reference_radius_m": .002, "reference_center_depth_m": .008,
           "reference_stiffness_ratio": 5., "stiffness_ratios": [1., 3., 5., 10.],
           "radii_m": [.0015, .002, .0025], "center_depths_m": [.006, .008, .010]}
    return mesh, cfg


def test_radius_and_depth_studies_hold_other_parameters_fixed(example):
    mesh, cfg = example
    cases, groups, reference = condition_cases(cfg, mesh, 3000.)
    assert cases["normal"] is None
    assert reference in cases
    np.testing.assert_allclose([cases[k].center for _, k in groups["size"]], np.tile(cases[reference].center, (3, 1)))
    for depth, key in groups["depth"]:
        inc = cases[key]
        assert inc.radius == cfg["reference_radius_m"]
        np.testing.assert_allclose(inc.center, mesh.vertices[7]-mesh.normals[7]*depth)
    for ratio, key in groups["stiffness"]:
        if ratio > 1:
            assert 10**cases[key].logE == pytest.approx(3000*ratio)


def test_refinement_cloud_has_background_layer_and_deduplicates(example):
    mesh, cfg = example
    cases, _, ref = condition_cases(cfg, mesh, 3000.)
    inc = cases[ref]
    points = inclusion_seed_points(mesh, [inc], .01, divisions=4)
    np.testing.assert_array_equal(points, inclusion_seed_points(mesh, [inc, inc], .01, divisions=4))
    distances = np.linalg.norm(points-inc.center, axis=1)
    assert np.any(distances > inc.radius)
    assert distances.max() < surface_distance(mesh, inc.center)
    assert len(inclusion_seed_points(mesh, [inc], .01, divisions=6)) > len(points)
    for invalid in (True, 1, 2.5, 13):
        with pytest.raises(ValueError, match="inclusion_divisions"):
            OrganFEMTissue(inclusion_divisions=invalid)


def test_fixed_mesh_reassembles_material_without_changing_geometry(example):
    mesh, cfg = example
    cases, _, ref = condition_cases(cfg, mesh, 3000.)
    inc = cases[ref]
    volume = tetrahedralize(mesh, mesh.vertices[7], .004, .0065, .012, 180000, [inc], inclusion_divisions=3)
    tissue = FixedMeshOrganFEM(volume, mesh_size_m=.004, coarse_size_m=.012, n_samples=3)
    scene = homogeneous_scene(mesh)
    tissue.reset(scene, mesh)
    first = tissue.press(PressCommand(0, 7, .0003, 1.))
    before = {k: tissue.last_solution[k].copy() for k in ("vertices_m", "tetrahedra")}
    tissue.reset(replace(scene, inclusions=[inc]), mesh)
    second = tissue.press(PressCommand(0, 7, .0003, 1.))
    for k, v in before.items():
        np.testing.assert_array_equal(tissue.last_solution[k], v)
    assert second.peak_force_N > first.peak_force_N


def test_trend_checker_does_not_hide_a_reversal():
    groups = {"stiffness": [(1, "a"), (2, "b")], "size": [(1, "a"), (2, "b")], "depth": [(1, "b"), (2, "a")]}
    rows = {"a": {"peak_force_N": 1., "E_app_Pa": 10.}, "b": {"peak_force_N": 2., "E_app_Pa": 20.}}
    assert all(v["passed"] for v in compare_order(groups, rows).values())
    rows["b"]["peak_force_N"] = .5
    assert not compare_order(groups, rows)["stiffness_peak_force_N"]["passed"]


def test_report_refuses_material_comparisons_with_different_meshes(tmp_path):
    import json
    summary = {"conditions": {"normal": {"actual_mesh_sha256": "mesh_a"}},
               "supports": [{"actual_mesh_sha256": "mesh_b"}], "levels": [],
               "material_checks": {}, "convergence": {}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="meshes differ"):
        write_report(tmp_path)
