"""Closed A-format NPZ -> preserved boundary -> real FEM -> unchanged C API."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from skfem import MeshTet

from contact.organ_mesh import (load_organ_mesh, validate_closed_surface, contains_point,
                                 surface_distance, refine_boundary, tetrahedralize)
from contact.organ_fem import OrganFEMTissue
from contact.verification import homogeneous_scene
from contact.mock import HertzLSEstimator
from haptic.contracts import SurfaceMesh, PressCommand, Inclusion, OrganPrior, ORGANS
from haptic.errors import InfeasibleContactError
from perception.mock import adjacency_from_faces


@pytest.fixture(scope="module")
def shell():
    m = MeshTet.init_ball(nrefs=2)
    boundary = m.boundary_facets()
    f = m.facets[:, boundary].T.copy()
    ids, inv = np.unique(f, return_inverse=True)
    v, f = m.p[:, ids].T*np.array([.028, .022, .024]), inv.reshape(-1, 3)
    tri = v[f]
    inward = np.einsum("ij,ij->i", np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), tri.mean(axis=1)) < 0
    f[inward] = f[inward, ::-1]
    n = v/np.array([.028, .022, .024])**2
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    mesh = SurfaceMesh("test_organ", v, f, n, adjacency_from_faces(f, len(v)))
    validate_closed_surface(mesh)
    return mesh


@pytest.fixture(scope="module")
def body(shell):
    tissue = OrganFEMTissue(mesh_size_m=.002, coarse_size_m=.008, n_samples=4)
    tissue.reset(homogeneous_scene(shell), shell)
    vertex = int(np.argmax(shell.vertices[:, 2]))
    curve = tissue.press(PressCommand(0, vertex, .0005, 1.))
    return tissue, curve, vertex


def test_a_npz_loader_preserves_metres_and_original_order(shell, tmp_path):
    path = tmp_path / "test_organ.npz"
    np.savez_compressed(path, vertices=shell.vertices, faces=shell.faces, normals=shell.normals,
                        centre_ras_m=np.array([.1, .2, .3]), nifti_affine_mm=np.eye(4))
    loaded = load_organ_mesh(path)
    from haptic import registry
    registered = registry.build("mesh", {"name": "organ_npz", "params": {"path": str(path)}})
    np.testing.assert_array_equal(registered.vertices, shell.vertices)
    assert loaded.mesh_id == shell.mesh_id
    for name in ("vertices", "faces", "normals"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(shell, name))


def test_rejects_holes_and_reversed_winding(shell):
    open_mesh = replace(shell, faces=shell.faces[:-1])
    with pytest.raises(ValueError, match="closed and manifold"):
        validate_closed_surface(open_mesh)
    with pytest.raises(ValueError, match="outward winding"):
        validate_closed_surface(replace(shell, faces=shell.faces[:, ::-1]))
    with pytest.raises(ValueError, match="normals disagree"):
        validate_closed_surface(replace(shell, normals=-shell.normals))


def test_local_refinement_is_conforming_without_changing_shell(shell):
    p = shell.vertices[np.argmax(shell.vertices[:, 2])]
    v, f = refine_boundary(shell.vertices, shell.faces, p, .002, .0065)
    np.testing.assert_array_equal(v[:shell.n_vertices], shell.vertices)
    edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    def volume(vertices, faces):
        t = vertices[faces]
        return np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2]))/6
    assert volume(v, f) == pytest.approx(volume(shell.vertices, shell.faces), rel=1e-12)


def test_inclusion_containment_is_geometric(shell):
    assert contains_point(shell, np.zeros(3))
    assert not contains_point(shell, np.array([.08, 0., 0.]))
    assert surface_distance(shell, np.zeros(3)) > .019
    scene = homogeneous_scene(shell)
    bad = replace(scene, inclusions=[Inclusion(np.array([0., 0., .024]), .004, 4.)])
    with pytest.raises(ValueError, match="contained"):
        OrganFEMTissue().reset(bad, shell)


def test_original_vertex_maps_to_loaded_surface_and_actual_contact(body, shell):
    tissue, curve, vertex = body
    curve.validate()
    assert curve.backend == "fem_organ"
    state = tissue.last_solution
    mapping = state["surface_to_volume_vertex"]
    np.testing.assert_allclose(state["vertices_m"][mapping], shell.vertices, atol=1e-12)
    actual = state["displacement_m"][mapping[vertex]] @ shell.normals[vertex]
    assert actual == pytest.approx(-curve.depth_m[-1], abs=1e-9)
    assert tissue.diagnostics["surface_mapping_max_error_m"] < 1e-12


def test_adaptive_probe_reduces_radius_and_depth_before_volume_meshing(shell, monkeypatch):
    tissue = OrganFEMTissue(mesh_size_m=.0006, coarse_size_m=.008, n_samples=3, adaptive_probe=True)
    tissue.reset(homogeneous_scene(shell), shell)
    vertex = int(np.argmax(shell.vertices[:, 2]))
    check_on_shell, volume_mesh = tissue._check_probe_on_shell, tissue._volume_mesh
    tested_radii, meshed_radii = [], []

    def check(boundary, vertex, radius):
        tested_radii.append(radius)
        if len(tested_radii) == 1:
            raise InfeasibleContactError("Blocked before volume meshing")
        check_on_shell(boundary, vertex, radius)

    def mesh(vertex, *, probe_radius_m, boundary):
        meshed_radii.append(probe_radius_m)
        return volume_mesh(vertex, probe_radius_m=probe_radius_m, boundary=boundary)

    monkeypatch.setattr(tissue, "_check_probe_on_shell", check)
    monkeypatch.setattr(tissue, "_volume_mesh", mesh)
    result = tissue.press(PressCommand(0, vertex, .0005, 1.))

    assert tested_radii == pytest.approx([.004, .0032])
    assert meshed_radii == pytest.approx([.0032])
    assert result.probe_radius_m == pytest.approx(.0032)
    assert result.command.max_depth_m == pytest.approx(.00032)
    assert result.depth_m[-1] == pytest.approx(.00032)
    assert result.peak_force_N > 0


def test_contact_complementarity_and_fixed_support(body):
    tissue, curve, vertex = body
    state = tissue.last_solution
    assert np.min(state["contact_force_N"]) >= 0
    assert np.min(state["gap_m"]) >= -1e-9
    assert np.max(np.abs(state["contact_force_N"]*state["gap_m"])) < 1e-11
    assert state["contact_force_N"].sum() == pytest.approx(curve.peak_force_N, rel=1e-10)
    assert tissue.diagnostics["support_force_N"] == pytest.approx(curve.peak_force_N, rel=1e-6)
    # Use exact coordinate tuples rather than approximate position matching.
    fixed = set(map(tuple, state["fixed_points_m"]))
    ids = [i for i, p in enumerate(state["vertices_m"]) if tuple(p) in fixed]
    assert len(ids) >= 3
    assert np.all(state["displacement_m"][ids] == 0)


def test_material_scaling_uses_volume_not_gt_labels(shell, body):
    tissue, curve, vertex = body
    base = curve.force_N.copy()
    scene = homogeneous_scene(shell, 9000.)
    scene.gt_logE[:] = 6.0
    tissue.reset(scene, shell)
    scaled = tissue.press(PressCommand(0, vertex, .0005, 1.))
    np.testing.assert_allclose(scaled.force_N, base*3, rtol=1e-9)
    assert tissue.diagnostics["cache_hit"]


def test_sphere_inclusion_changes_actual_assembled_response(shell):
    tissue = OrganFEMTissue(mesh_size_m=.002, coarse_size_m=.006, n_samples=3)
    vertex = int(np.argmax(shell.vertices[:, 2]))
    scene = homogeneous_scene(shell)
    # Keep the same geometric refinement for both material contrasts.
    scene = replace(scene, inclusions=[Inclusion(np.array([0., 0., .012]), .005, scene.background_logE)])
    tissue.reset(scene, shell)
    baseline = tissue.press(PressCommand(0, vertex, .0005, 1.)).peak_force_N
    scene = replace(scene, inclusions=[Inclusion(np.array([0., 0., .012]), .005, scene.background_logE+1)])
    tissue.reset(scene, shell)
    force = tissue.press(PressCommand(0, vertex, .0005, 1.)).peak_force_N
    assert force > baseline
    assert tissue.last_solution["element_E_Pa"].max() == pytest.approx(30_000.)


def test_concave_organ_volume_is_not_a_convex_hull():
    from scipy.spatial import ConvexHull
    xy = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]])*.01
    vertices = np.vstack((np.column_stack((xy, np.full(6, -.01))), np.column_stack((xy, np.full(6, .01)))))
    top = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])
    faces = [*top[:, ::-1], *(top+6)]
    for i in range(6):
        j = (i+1) % 6
        faces.extend(((i, j, j+6), (i, j+6, i+6)))
    faces = np.array(faces)
    triangle = vertices[faces]
    normals = np.zeros_like(vertices)
    cross = np.cross(triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0])
    for column in faces.T:
        np.add.at(normals, column, cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    mesh = SurfaceMesh("concave_L", vertices, faces, normals, adjacency_from_faces(faces, len(vertices)))
    validate_closed_surface(mesh)
    assert not contains_point(mesh, np.array([.015, .015, 0.]))
    points, cells, mapping = tetrahedralize(mesh, vertices[8], .004, .006, .008, 180000)
    tet = points.T[cells.T]
    volume = np.abs(np.linalg.det((tet[:, 1:]-tet[:, :1]).transpose(0, 2, 1))).sum()/6
    assert volume == pytest.approx(6e-6, rel=1e-8)
    assert volume < ConvexHull(vertices).volume*.9


def test_nonvertical_original_surface_normal(shell):
    candidates = np.flatnonzero((shell.normals[:, 2] > .45) & (np.abs(shell.normals[:, 0]) > .4))
    vertex = int(candidates[0])
    tissue = OrganFEMTissue(mesh_size_m=.002, coarse_size_m=.008, n_samples=3)
    tissue.reset(homogeneous_scene(shell), shell)
    curve = tissue.press(PressCommand(0, vertex, .0004, 1.))
    state = tissue.last_solution
    node = state["surface_to_volume_vertex"][vertex]
    assert state["displacement_m"][node] @ shell.normals[vertex] == pytest.approx(-curve.depth_m[-1], abs=1e-9)
    assert tissue.diagnostics["support_force_N"] == pytest.approx(curve.peak_force_N, rel=1e-6)


def test_force_limit_and_downstream_gp_keep_original_vertex(shell, body):
    from mapping.graph_gp import GraphGPMapper
    tissue, _, vertex = body
    tissue.reset(homogeneous_scene(shell), shell)
    curve = tissue.press(PressCommand(0, vertex, .0005, .0003))
    assert curve.peak_force_N <= .0003*(1+1e-9)
    assert curve.depth_m[-1] < .0005
    observation = HertzLSEstimator()(curve)
    prior = OrganPrior({o: 1/len(ORGANS) for o in ORGANS}, {o: 3.5 for o in ORGANS}, {o: .3 for o in ORGANS}, 2., "test fixture")
    mapper = GraphGPMapper(n_modes=15)
    mapper.reset(shell, prior)
    result = mapper.update(observation)
    result.validate(shell.n_vertices)
    assert result.observed_vertices == [vertex]


def test_region_registration_empty_region_and_gt_labels(shell, tmp_path):
    from contact.run_organ import setup
    path = tmp_path / "test_organ.npz"
    np.savez_compressed(path, vertices=shell.vertices, faces=shell.faces, normals=shell.normals)
    cfg = {"mesh_path": str(path), "organ": "liver", "background_E_Pa": 3000., "seed": 0,
           "inclusion": {"radius_m": .004, "surface_depth_m": .005, "stiffness_ratio": 5.}}
    _, scene, vertex = setup(cfg)
    assert scene.gt_abnormal[vertex]
    assert scene.gt_logE[vertex] == pytest.approx(np.log10(15_000.))
    region_path = tmp_path / "region.npz"
    np.savez_compressed(region_path, mesh_id=shell.mesh_id, vertex_id=np.arange(shell.n_vertices),
                        vertices=shell.vertices, faces=shell.faces, normals=shell.normals,
                        allowed_vertices=np.zeros(shell.n_vertices, dtype=bool))
    with pytest.raises(ValueError, match="no_valid_contact"):
        setup({**cfg, "region_path": str(region_path)})
    other_vertex = int(np.argmin(shell.vertices[:, 0]))
    _, other_scene, _ = setup({**cfg, "vertex_id": other_vertex})
    np.testing.assert_array_equal(other_scene.inclusions[0].center, scene.inclusions[0].center)


@pytest.mark.parametrize("adaptive", [False, True])
def test_organ_runner_archive_and_replay(shell, tmp_path, monkeypatch, adaptive):
    from contact import run_organ
    path = tmp_path / "test_organ.npz"
    np.savez_compressed(path, vertices=shell.vertices, faces=shell.faces, normals=shell.normals)
    cfg = {"mesh_path": str(path), "organ": "liver", "background_E_Pa": 3000., "seed": 0,
           "frames": 3, "max_depth_m": .0005, "max_force_N": 1.,
           "fem": {"mesh_size_m": .002, "coarse_size_m": .008, "probe_radius_m": .005, "poisson_ratio": .45}}
    if adaptive:
        cfg["fem"]["mesh_size_m"] = .0006
        cfg["contact_probe"] = {"adaptive_probe": True, "max_initial_overlap_m": .00002}
    folder = tmp_path / "run"
    data = run_organ.run(cfg, folder)
    metadata = json.loads(str(data["metadata"]))
    expected_radius = .004 if adaptive else .005
    assert metadata["probe_radius_m"] == pytest.approx(expected_radius)
    np.testing.assert_allclose(data["depth_m"], np.linspace(0, .1 * expected_radius, cfg["frames"]))
    assert metadata["observation"]["vertex_id"] == metadata["config"]["vertex_id"]
    np.testing.assert_allclose(data["contact_force_N"].sum(axis=1), data["force_N"], atol=1e-12)
    with np.load(folder / "states.npz", allow_pickle=False) as archive:
        assert archive["original_vertices_m"].shape == shell.vertices.shape
        assert np.all(archive["displacement_m"][0] == 0)
    def no_press(*args, **kwargs):
        raise AssertionError("A replay must not recompute FEM")
    monkeypatch.setattr(OrganFEMTissue, "press", no_press)
    replay = run_organ.run(cfg, folder)
    np.testing.assert_array_equal(replay["displacement_m"], data["displacement_m"])
    from contact.view_organ import export
    export(data, folder, html=True, gif=True)
    assert (folder / "fem_view.html").stat().st_size > 1000
    assert (folder / "fem_view.gif").stat().st_size > 1000
