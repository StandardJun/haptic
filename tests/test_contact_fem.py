"""FEM-specific contract, physical equilibrium and force-limit checks."""

from dataclasses import replace

import numpy as np
import pytest

from contact.fem import FEMTissue, _initial_probe_gap
from contact.mock import HertzLSEstimator
from contact.verification import flat_surface, homogeneous_scene
from haptic import registry
from haptic.contracts import Inclusion, PressCommand, Tissue
from haptic.errors import InfeasibleContactError


@pytest.fixture(scope="module")
def body():
    mesh = flat_surface(size_m=.06)
    scene = homogeneous_scene(mesh)
    tissue = FEMTissue(mesh_size_m=.0015, refinement_radius_m=.002, n_samples=5)
    center = int(np.linalg.norm(mesh.vertices, axis=1).argmin())
    tissue.reset(scene, mesh)
    return mesh, scene, tissue, center


def test_fem_registry_and_contract(body):
    mesh, scene, tissue, v = body
    assert isinstance(registry.build("tissue", "fem"), Tissue)
    tissue.reset(scene, mesh)
    result = tissue.press(PressCommand(scene.scene_id, v, .0005, 1.))
    result.validate()
    HertzLSEstimator()(result).validate()
    assert result.backend == "fem" and result.contact_ok
    assert result.force_N[0] == 0 and np.all(np.diff(result.force_N) > 0)
    assert result.depth_m[-1] == .0005


def test_initial_contact_backoff_starts_unloaded_and_honors_overlap_limit():
    radius, limit = .002, .00002
    xyz = np.array([[0., .0001], [0., 0.], [limit, 0.]])

    with pytest.raises(InfeasibleContactError, match="zero indentation"):
        _initial_probe_gap(xyz, radius)

    gap, backoff = _initial_probe_gap(xyz, radius, limit)
    assert backoff == pytest.approx(limit)
    assert gap.min() == 0.
    assert np.all(gap >= 0.)

    xyz[2, 0] += .000001
    with pytest.raises(InfeasibleContactError, match="zero indentation"):
        _initial_probe_gap(xyz, radius, limit)


def test_compression_only_contact_and_equilibrium(body):
    mesh, scene, tissue, v = body
    tissue.reset(scene, mesh)
    result = tissue.press(PressCommand(scene.scene_id, v, .0005, 1.))
    sol = tissue.last_solution
    assert np.all(sol["contact_force_N"] >= 0)
    assert sol["gap_m"].min() >= -1e-9
    assert np.max(np.abs(sol["gap_m"] * sol["contact_force_N"])) < 1e-10
    bottom = np.isclose(sol["vertices_m"][:, 2], tissue.base_z)
    np.testing.assert_allclose(sol["displacement_m"][bottom], 0, atol=1e-14)
    assert tissue.diagnostics["support_force_N"] == pytest.approx(result.peak_force_N, rel=1e-6)
    assert tissue.diagnostics["cache_hit"]


def test_dome_side_support_fixes_all_four_walls():
    mesh = registry.build("mesh", {"name": "dome", "params": {"n": 7, "size_m": .06, "curvature_radius_m": .06}})
    scene = homogeneous_scene(mesh)
    tissue = FEMTissue(mesh_size_m=.0015, n_samples=4, fixed_support="sides")
    tissue.reset(scene, mesh)
    center = int(np.linalg.norm(mesh.vertices[:, :2], axis=1).argmin())
    result = tissue.press(PressCommand(scene.scene_id, center, .0005, 1.))
    points = tissue.last_solution["vertices_m"]
    motion = tissue.last_solution["displacement_m"]
    for axis in (0, 1):
        for edge in (points[:, axis].min(), points[:, axis].max()):
            np.testing.assert_allclose(motion[points[:, axis] == edge], 0, atol=1e-14)
    bottom_interior = np.isclose(points[:, 2], tissue.base_z) & np.all(np.abs(points[:, :2]) < .025, axis=1)
    assert np.any(np.linalg.norm(motion[bottom_interior], axis=1) > 1e-8)
    assert tissue.diagnostics["support_force_N"] == pytest.approx(result.peak_force_N, rel=1e-6)


def test_dome_checkerboard_mesh_matches_reflected_homogeneous_presses():
    mesh = registry.build("mesh", {"name": "dome", "params": {"n": 15, "size_m": .06, "curvature_radius_m": .06}})
    scene = homogeneous_scene(mesh)
    tissue = FEMTissue(mesh_size_m=.00075, refinement_radius_m=.002, growth=1.7, n_samples=4,
                       fixed_support="sides", tetrahedralization="checkerboard")
    tissue.reset(scene, mesh)
    # Same offset from each pair of fixed walls, and the same dome height.
    forces = [tissue.press(PressCommand(scene.scene_id, vertex, .0005, 1.)).force_N
              for vertex in (32, 42, 182, 192)]
    for force in forces[1:]:
        np.testing.assert_allclose(force, forces[0], rtol=1e-9, atol=1e-12)


def test_linear_material_scaling_and_no_oracle_surface_shortcut(body):
    mesh, scene, tissue, v = body
    tissue.reset(scene, mesh)
    command = PressCommand(scene.scene_id, v, .0005, 1.)
    original = tissue.press(command).force_N.copy()
    changed = homogeneous_scene(mesh, E_pa=9000.)
    # Deliberately make the *evaluation* surface label disagree with the material.
    changed.gt_logE[:] = 6.0
    tissue.reset(changed, mesh)
    result = tissue.press(command)
    np.testing.assert_allclose(result.force_N, 3 * original, rtol=1e-10, atol=1e-12)
    assert tissue.diagnostics["cache_hit"]


def test_force_limit_is_resolved_without_exceeding_it(body):
    mesh, scene, tissue, v = body
    tissue.reset(scene, mesh)
    original = tissue.press(PressCommand(0, v, .0005, 1.))
    limit = original.peak_force_N * .3
    stopped = tissue.press(PressCommand(0, v, .0005, limit))
    assert len(stopped.force_N) >= 2
    assert stopped.peak_force_N <= limit * (1 + 1e-9)
    assert stopped.peak_force_N == pytest.approx(limit, rel=1e-7)
    assert stopped.depth_m[-1] < .0005
    assert tissue.diagnostics["force_limited"]


def test_stiffer_internal_inclusion_changes_fem_response(body):
    mesh, scene, tissue, v = body
    tissue.reset(scene, mesh)
    baseline = tissue.press(PressCommand(0, v, .0005, 1.)).peak_force_N
    inc = Inclusion(np.array([0., 0., -.01]), .005, scene.background_logE + 1)
    embedded = replace(scene, inclusions=[inc])
    tissue.reset(embedded, mesh)
    observed = tissue.press(PressCommand(0, v, .0005, 1.)).peak_force_N
    assert observed > baseline
    assert tissue.last_solution["element_E_Pa"].max() == pytest.approx(30_000.)


def test_invalid_geometry_and_command_are_rejected(body):
    mesh, scene, tissue, v = body
    with pytest.raises(ValueError, match="mesh_id"):
        tissue.reset(replace(scene, mesh_id="another-mesh"), mesh)
    with pytest.raises(ValueError, match="contained"):
        tissue.reset(replace(scene, inclusions=[Inclusion(np.array([.03, 0., -.01]), .005, 4.)]), mesh)
    tissue.reset(scene, mesh)
    with pytest.raises(ValueError, match="scene_id"):
        tissue.press(PressCommand(999, v, .0005, 1.))
    with pytest.raises(ValueError, match="probe radius"):
        tissue.press(PressCommand(0, v, .005, 1.))
    with pytest.raises(ValueError, match="rectangular"):
        # Use a valid mesh with a triangular footprint, not broken indices.
        from perception.mock import adjacency_from_faces
        broken = replace(mesh, vertices=mesh.vertices[:3], normals=mesh.normals[:3],
                         faces=np.array([[0, 1, 2]], dtype=np.int64),
                         adjacency=adjacency_from_faces(np.array([[0, 1, 2]]), 3))
        tissue.reset(homogeneous_scene(broken), broken)


def test_solution_export_contains_real_displacements(body, tmp_path):
    mesh, scene, tissue, v = body
    tissue.reset(scene, mesh)
    tissue.press(PressCommand(0, v, .0005, 1.))
    path = tmp_path / "solution.npz"
    tissue.save_last_solution(path)
    with np.load(path) as data:
        assert data["tetrahedra"].shape[1] == 4
        assert np.linalg.norm(data["displacement_m"]) > 0
        assert data["element_E_Pa"].min() == pytest.approx(3000.)


@pytest.mark.parametrize("case", ["tilted_dome", "quadratic_tetrahedron"])
def test_probe_frame_and_quadratic_geometry(case):
    if case == "tilted_dome":
        from perception.baseline import make_dome_mesh
        mesh = make_dome_mesh(size_m=.04, n=9)
        vertex = 41
        params = {"mesh_size_m": .0015, "refinement_radius_m": .002}
        assert mesh.normals[vertex, 0] != 0
    else:
        mesh, vertex = flat_surface(size_m=.04), 12
        params = {"mesh_size_m": .004, "refinement_radius_m": .002, "element_order": 2}
    fem = FEMTissue(n_samples=4, **params)
    fem.reset(homogeneous_scene(mesh), mesh)
    result = fem.press(PressCommand(0, vertex, .0005, 1.))
    result.validate()
    sol = fem.last_solution
    i = np.linalg.norm(sol["vertices_m"] - mesh.vertices[vertex], axis=1).argmin()
    assert np.linalg.norm(sol["vertices_m"][i] - mesh.vertices[vertex]) < 1e-10
    axial_displacement = float(sol["displacement_m"][i] @ mesh.normals[vertex])
    assert axial_displacement == pytest.approx(-.0005, abs=1e-9)
    assert fem.diagnostics["support_force_N"] == pytest.approx(result.peak_force_N, rel=1e-6)
