"""Picking must select visible surfaces and keep the same scene across clicks."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from http.client import HTTPConnection
import json
import os
import sys
import threading
import time
from pathlib import Path
import numpy as np
import pytest
import yaml
from scipy.spatial import ConvexHull

from contact.interactive_explore import ExplorationSimulator, SurfacePipelineSimulator
from contact.interactive_organ import PressSession, Simulator, make_server, project, material_mesh, display_mesh
from contact.interactive_organ import main
from contact.organ_fem import OrganFEMTissue
from contact.picking import pick_triangle, original_vertex
from contact.inclusion_view import inclusion_surface, interpolate_displacement
from haptic.contracts import Inclusion
from haptic.errors import InfeasibleContactError


def test_surface_pipeline_selects_hamlyn_inclusion_scenes():
    config = yaml.safe_load(Path("configs/contact_surfaces.yaml").read_text(encoding="utf-8"))
    simulator = SurfacePipelineSimulator(config, {})
    try:
        hamlyn = simulator.scene_payload()
        assert hamlyn["surface"] == "hamlyn14"
        assert hamlyn["surfaces"] == {
            "hamlyn14": "Hamlyn 14 · 내포물 2개",
            "hamlyn14_one": "Hamlyn 14 · 내포물 1개",
            "hamlyn19": "Hamlyn 19 · 내포물 2개",
            "hamlyn19_one": "Hamlyn 19 · 내포물 1개",
        }
        assert hamlyn["extent_mm"] == pytest.approx([36., 26., 40.])
        assert hamlyn["n_contact_candidates"] == 169
        assert hamlyn["n_inclusions"] == 2
        assert hamlyn["geometry_calibrated"]
        body = hamlyn["body_render"]
        assert len(body["vertices_mm"]) == 450
        assert len(body["faces"]) == 896
        np.testing.assert_array_equal(body["vertices_mm"][:225], hamlyn["vertices_mm"])
        np.testing.assert_allclose(np.asarray(body["vertices_mm"])[225:, 2], -40.)
        assert len(hamlyn["initial_map"]["mean_logE"]) == 225
        assert len(hamlyn["initial_map"]["corrected_logE"]) == 225
        episode = simulator._episode()
        measured = np.isfinite(episode.surface_truth)
        assert 0 < measured.sum() <= hamlyn["n_contact_candidates"]
        assert np.all(episode.region.allowed_vertices[measured])
        errors = np.asarray(hamlyn["initial_map"]["corrected_logE"])[measured] - episode.surface_truth[measured]
        assert hamlyn["initial_map"]["surface_truth_vertices"] == measured.sum()
        assert hamlyn["initial_map"]["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))

        single = simulator.select_surface("hamlyn14_one")
        assert single["surface"] == "hamlyn14_one"
        assert single["n_inclusions"] == 1
        assert single["vertices_mm"] == hamlyn["vertices_mm"]
        assert single["body_render"] == body
        assert single["n_contact_candidates"] == hamlyn["n_contact_candidates"]
        assert single["initial_map"]["observed_vertices"] == []
        assert single["job_id"] is None
        for unavailable in ("liver", "spleen"):
            with pytest.raises(ValueError, match="선택한 표면"):
                simulator.select_surface(unavailable)
        assert simulator.scene_payload() == single
        assert simulator.select_surface("hamlyn14") == hamlyn
    finally:
        simulator.close()


def test_focus_camera_centers_selected_point_and_rejects_invalid_targets():
    center = np.array([10., 20., 30.])
    target = np.array([25., -5., 45.])
    camera = dict(width=800, height=520, yaw=-.6, pitch=.48, zoom=5., target_mm=target.tolist())
    projected = project(np.array([target, center]), camera, center, 100.)
    np.testing.assert_allclose(projected[0], [400., 520*.53, 0.], atol=1e-12)
    whole = project(np.array([target, center]), {**camera, "zoom": 1.}, center, 100.)
    np.testing.assert_allclose(projected[:, :2]-projected[0, :2], 5*(whole[:, :2]-whole[0, :2]), atol=1e-12)
    for invalid in ([0, 1], [0, np.nan, 0], [0, 0, 1000]):
        with pytest.raises(ValueError, match="중심"):
            project(np.array([target]), {**camera, "target_mm": invalid}, center, 100.)


def test_front_surface_wins_over_hidden_triangle_and_misses_are_empty():
    projected = np.array([[0., 0., -.9], [10, 0, -.9], [0, 10, -.9],
                          [0, 0, -1.1], [10, 0, -1.1], [0, 10, -1.1]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    face, bary = pick_triangle((2, 3), projected, faces)
    assert face == 1
    np.testing.assert_allclose(bary, [.5, .2, .3])
    assert pick_triangle((20, 20), projected, faces) is None


def test_perspective_correction_and_fold_registration():
    projected = np.array([[0., 0., -1.], [10, 0, -1.], [0, 10, -1.]])
    _, bary = pick_triangle((2, 3), projected, np.array([[0, 1, 2]]), np.array([1., 2., 4.]))
    expected = np.array([.5, .1, .075]); expected /= expected.sum()
    np.testing.assert_allclose(bary, expected)
    # A closer vertex on a second, hidden layer must NOT steal the surface ID.
    vertices = np.array([[0., 0., 0.], [1, 0, 0], [0, 1, 0],
                         [.2, .2, -.001], [.3, .2, -.001], [.2, .3, -.001]])
    vertex, _ = original_vertex(np.array([.2, .2, 0.]), vertices, np.array([[0, 1, 2], [3, 4, 5]]))
    assert vertex == 0


def test_material_view_is_actual_stiff_cell_boundary_with_actual_motion():
    vertices = np.array([[0., 0., 0.], [.01, 0, 0], [0, .01, 0], [0, 0, .01], [0, 0, -.01]])
    displacement = np.arange(2*5*3).reshape(2, 5, 3)*1e-6
    data = {"vertices_m": vertices, "tetrahedra": np.array([[0, 1, 2, 3], [0, 1, 2, 4]]),
            "element_E_Pa": np.array([3000., 15000.]), "displacement_m": displacement}
    body_before = display_mesh(data)
    material = material_mesh(data, 3000.)
    ids = np.array(material["original_ids"])
    assert set(ids) == {0, 1, 2, 4}
    assert len(material["faces"]) == 4
    np.testing.assert_array_equal(material["vertices_mm"], vertices[ids]*1000)
    np.testing.assert_array_equal(material["u_mm"], displacement[:, ids]*1000)
    assert display_mesh(data) == body_before


def test_material_view_is_empty_without_stiff_cells():
    data = {"vertices_m": np.eye(4, 3)*.01, "tetrahedra": np.array([[0, 1, 2, 3]]),
            "element_E_Pa": np.array([3000.]), "displacement_m": np.zeros((3, 4, 3))}
    material = material_mesh(data, 3000.)
    assert material["vertices_mm"] == [] and material["faces"] == []
    assert material["u_mm"] == [[], [], []]


def test_input_boundary_is_identical_before_after_and_follows_affine_fem_motion():
    vertices = np.array([[0., 0., 0.], [.1, 0, 0], [0, .1, 0], [0, 0, .1]])
    affine = np.array([[.01, .02, 0.], [0., -.01, .03], [.02, 0., .01]])
    motion = vertices @ affine.T + np.array([.001, -.002, .003])
    data = {"vertices_m": vertices, "tetrahedra": np.array([[0, 1, 2, 3]]),
            "displacement_m": np.array([np.zeros_like(motion), motion])}
    inclusions = [Inclusion(np.array([.02, .02, .02]), .005, 4.)]
    before = inclusion_surface(inclusions)
    after = inclusion_surface(inclusions, data)
    assert before["vertices_mm"] == after["vertices_mm"]
    assert before["faces"] == after["faces"]
    points = np.array(before["vertices_mm"])/1000
    expected = (points @ affine.T + np.array([.001, -.002, .003]))*1000
    np.testing.assert_allclose(after["u_mm"][1], expected, atol=1e-12)
    np.testing.assert_array_equal(after["u_mm"][0], np.zeros_like(points))
    edges = np.sort(np.array(before["faces"])[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    with pytest.raises(ValueError, match="outside"):
        interpolate_displacement(data, np.array([[.2, .2, .2]]))
    assert inclusion_surface([], data)["u_mm"] == [[], []]


@pytest.fixture
def session(tmp_path):
    vertices = np.array(list(product((-.02, .02), repeat=3)))
    faces = ConvexHull(vertices).simplices.astype(np.int64)
    tri = vertices[faces]
    inward = np.einsum("ij,ij->i", np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), tri.mean(axis=1)) < 0
    faces[inward] = faces[inward, ::-1]
    tri = vertices[faces]
    normals = np.zeros_like(vertices)
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    for col in faces.T:
        np.add.at(normals, col, cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    path = tmp_path / "cube.npz"
    np.savez_compressed(path, vertices=vertices, faces=faces, normals=normals)
    cfg = {"mesh_path": str(path), "organ": "liver", "background_E_Pa": 3000., "seed": 0,
           "frames": 3, "max_depth_m": .0005, "max_force_N": 1.,
           "inclusion": {"anchor_vertex_id": 7, "surface_depth_m": .005, "radius_m": .004, "stiffness_ratio": 5.},
           "fem": {"mesh_size_m": .003, "coarse_size_m": .01}}
    return PressSession(cfg, tmp_path / "interactive")


def test_worker_thread_computes_two_points_without_moving_inclusion(session):
    center = session.scene.inclusions[0].center.copy()
    progress = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(session.press, 7, .0005, lambda i, n: progress.append((i, n))).result(timeout=60)
        second = worker.submit(session.press, 5, .0003).result(timeout=60)
    assert progress[-1] == (2, 2)
    for data, vertex in ((first, 7), (second, 5)):
        np.testing.assert_array_equal(data["inclusion_centers_m"][0], center)
        np.testing.assert_allclose(data["contact_force_N"].sum(axis=1), data["force_N"], atol=1e-12)
        node = data["surface_to_volume_vertex"][vertex]
        assert data["displacement_m"][-1, node] @ session.mesh.normals[vertex] == pytest.approx(-data["depth_m"][-1], abs=1e-9)
        # A distant press must still resolve the lesion, without long spikes
        # joining a few interior seeds to remote background nodes.
        cells = data["tetrahedra"][data["element_E_Pa"] > 3000.01]
        radius = session.scene.inclusions[0].radius
        assert len(cells) > 200
        tetra = data["vertices_m"][cells]
        lengths = np.linalg.norm(tetra[:, :, None]-tetra[:, None, :], axis=-1)
        assert lengths.max() < .75*radius
        volume = np.abs(np.linalg.det((tetra[:, 1:]-tetra[:, :1]).transpose(0, 2, 1))).sum()/6
        assert volume == pytest.approx(4*np.pi*radius**3/3, rel=.15)
    with pytest.raises(ValueError, match="고정 영역"):
        session.press(0, .0005)
    with pytest.raises(ValueError, match="범위 밖"):
        session.press(7, .001)


def test_loopback_http_click_fem_result_and_busy_rejection(session, monkeypatch):
    sim = Simulator(session)
    server = make_server(sim, 0)
    assert server.server_address[0] == "127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    gate, started = threading.Event(), threading.Event()
    press = session.press
    def delayed(*args, **kwargs):
        started.set()
        assert gate.wait(10)
        return press(*args, **kwargs)
    monkeypatch.setattr(session, "press", delayed)
    def request(method, path, payload=None, headers=None):
        body = json.dumps(payload).encode() if payload is not None else None
        conn.request(method, path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    try:
        code, server_status = request("GET", "/api/status")
        assert code == 200 and server_status["pid"] == os.getpid()
        assert server_status["active_job"] is None
        assert server_status["application"] == "haptic.contact.interactive_organ"
        assert request("GET", "/api/status", headers={"Host": "other.invalid"})[0] == 403
        code, scene = request("GET", "/api/scene")
        assert code == 200 and len(scene["vertices_mm"]) == session.mesh.n_vertices
        np.testing.assert_allclose(scene["inclusions"][0]["center_mm"], session.scene.inclusions[0].center*1000)
        assert scene["inclusions"][0]["ratio"] == pytest.approx(5.)
        assert request("GET", "/api/scene", headers={"Host": "other.invalid"})[0] == 403
        assert request("POST", "/api/press", {"vertex_id": 7, "depth_mm": .5}, {"Origin": "https://other.invalid"})[0] == 403
        assert request("GET", "/../CLAUDE.local.md")[0] == 404
        assert request("POST", "/api/press", {"vertex_id": 0, "depth_mm": .5})[0] == 400
        camera = dict(width=800, height=520, yaw=-.6, pitch=.48, zoom=1.)
        xy = project(session.mesh.vertices*1000, camera, session.center, session.radius)[7, :2]
        code, job = request("POST", "/api/press", {"xy": xy.tolist(), "camera": camera, "depth_mm": .5})
        assert code == 202 and job["selection"]["vertex_id"] == 7
        assert started.wait(5)
        assert request("GET", "/api/status")[1]["active_job"] == job["id"]
        assert request("POST", "/api/press", {"vertex_id": 5, "depth_mm": .5})[0] == 409
        gate.set()
        for _ in range(600):
            code, completed = request("GET", "/api/jobs/"+job["id"])
            if completed["status"] != "running":
                break
            time.sleep(.05)
        assert completed["status"] == "done", completed
        result = completed["result"]
        assert result["peak_force_mN"] > 0
        assert result["depth_mm"][-1] == pytest.approx(.5)
        fit_depth = np.asarray(result["hertz_fit"]["depth_mm"])/1000
        fit_force = np.asarray(result["hertz_fit"]["force_mN"])/1000
        coefficient = 4/3/(1-session.tissue.poisson_ratio**2)*np.sqrt(session.tissue.probe_radius_m)
        measured_basis = coefficient*(np.asarray(result["depth_mm"])/1000)**1.5
        fitted_E = np.dot(measured_basis, np.asarray(result["force_mN"])/1000)/np.dot(measured_basis, measured_basis)
        assert result["apparent_E_kPa"]*1000 == pytest.approx(fitted_E)
        assert len(fit_depth) > len(result["depth_mm"])
        assert fit_depth[0] == 0 and fit_force[0] == 0
        assert fit_depth[-1]*1000 == pytest.approx(result["depth_mm"][-1])
        np.testing.assert_allclose(fit_force, coefficient*fitted_E*fit_depth**1.5, rtol=1e-12)
        sd_logE = result["hertz_fit"]["sd_logE"]
        assert sd_logE >= .02
        np.testing.assert_allclose(result["hertz_fit"]["force_lower_mN"], fit_force*1000*10**(-sd_logE))
        np.testing.assert_allclose(result["hertz_fit"]["force_upper_mN"], fit_force*1000*10**sd_logE)
        assert len(result["material_render"]["faces"]) > 0
        assert result["inclusion_render"]["vertices_mm"] == scene["inclusion_render"]["vertices_mm"]
        assert result["inclusion_render"]["faces"] == scene["inclusion_render"]["faces"]
        assert np.any(np.asarray(result["inclusion_render"]["u_mm"])[-1] != 0)
        archive_path = session.folder / "v00007_d500000nm" / "states.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            assert sd_logE == json.loads(str(archive["metadata"]))["observation"]["sd_logE"]
            material_ids = np.array(result["material_render"]["original_ids"])
            np.testing.assert_allclose(result["material_render"]["u_mm"], archive["displacement_m"][:, material_ids]*1000)
        node = result["selected_display_index"]
        np.testing.assert_allclose(np.array(result["render"]["u_mm"])[-1, node] @ session.mesh.normals[7], -.5, atol=1e-6)
        # Picking on the subdivided display still maps to the original surface ID.
        camera = {**camera, "zoom": 5., "target_mm": result["render"]["vertices_mm"][node]}
        xy = project(np.array(result["render"]["vertices_mm"]), camera, session.center, session.radius)[node, :2]
        np.testing.assert_allclose(xy, [camera["width"]/2, camera["height"]*.53], atol=1e-10)
        code, second = request("POST", "/api/press", {"xy": xy.tolist(), "camera": camera, "depth_mm": .3,
                                                      "display_id": job["id"], "frame": 0, "gain": 10})
        assert code == 202 and second["selection"]["vertex_id"] == 7
    finally:
        gate.set()
        conn.close()
        server.shutdown(); server.server_close(); sim.close(); thread.join(timeout=5)


def test_duplicate_server_fails_before_loading_or_writing_session(tmp_path, monkeypatch, capsys):
    server = make_server(None, 0)
    try:
        with pytest.raises(OSError):
            make_server(None, server.server_port)
        output = tmp_path / "must_not_be_created"
        monkeypatch.setattr(sys, "argv", ["interactive_organ", "--port", str(server.server_port),
                            "--config", str(tmp_path / "missing.yaml"), "--out", str(output)])
        with pytest.raises(SystemExit) as exited:
            main()
        assert exited.value.code == 1
        assert "already in use" in capsys.readouterr().err
        assert not output.exists()
    finally:
        server.server_close()


def test_auto_http_steps_then_runs_remaining_contacts(session, monkeypatch):
    attempts = []
    press = OrganFEMTissue.press

    def reject_first_contact(tissue, command):
        attempts.append(command.vertex_id)
        if len(attempts) == 1:
            raise InfeasibleContactError("test: initial probe collision")
        return press(tissue, command)

    monkeypatch.setattr(OrganFEMTissue, "press", reject_first_contact)
    config = {
        "seed": 0, "n_scenes": 1, "budget": 2,
        "mesh": {"name": "organ_npz", "params": {"path": session.config["mesh_path"]}},
        "prior": {"name": "confusion_prior", "params": {"mode": "oracle"}},
        "scenes": {"name": "fixed_organ", "params": {"config_path": str(session.folder / "session_config.yaml")}},
        "tissue": {"name": "fem_organ", "params": {**session.config["fem"], "n_samples": 4}},
        "estimator": "hertz_ls",
        "mapper": {"name": "graph_gp", "params": {"n_modes": 5}},
        "policy": {"name": "gp_straddle_budget", "params": {"allowed_vertex_ids": [3, 5, 7]}},
        "press": {"max_depth_m": .0005, "max_force_N": 1., "retry_infeasible_contacts": True},
    }
    simulator = ExplorationSimulator(config, {})
    server = make_server(simulator, 0, auto=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=10)

    def request(method, path, body=None):
        options = {"body": json.dumps(body), "headers": {"Content-Type": "application/json"}} if body is not None else {}
        conn.request(method, path, **options)
        response = conn.getresponse()
        return response.status, json.loads(response.read())

    def wait_until_idle(path):
        for _ in range(300):
            code, job = request("GET", path)
            assert code == 200
            if job["status"] != "running":
                return job
            time.sleep(.05)
        pytest.fail("Automatic exploration did not finish the requested work")

    try:
        conn.request("GET", "/")
        response = conn.getresponse()
        assert response.status == 200 and b"/explore.mjs" in response.read()
        code, scene = request("GET", "/api/scene")
        assert code == 200 and scene["initial_map"]["observed_vertices"] == []
        inclusion = scene["inclusion_render"]
        assert inclusion == json.loads(json.dumps(inclusion_surface(session.scene.inclusions)))
        code, job = request("POST", "/api/explore", {"mode": "step"})
        assert code == 202
        path = f"/api/jobs/{job['id']}"
        partial = wait_until_idle(path)
        assert partial["status"] == "paused", partial.get("error")
        assert partial["completed"] == len(partial["steps"]) == 1
        assert len(attempts) == 2
        assert request("GET", f"{path}?after=1")[1]["steps"] == []

        code, resumed = request("POST", "/api/explore", {"mode": "all"})
        assert code == 202 and resumed["id"] == job["id"]
        job = wait_until_idle(path)
        assert job["status"] == "done", job.get("error")
        assert job["completed"] == 2
        assert len(attempts) == 3 and set(attempts) == {3, 5, 7}
        assert job["rejected"] == [{"vertex_id": attempts[0], "reason": "test: initial probe collision"}]
        first, last = job["steps"]
        assert first == partial["steps"][0]
        assert [first["vertex_id"], last["vertex_id"]] == attempts[1:]
        assert first["map"]["observed_vertices"] == [first["vertex_id"]]
        assert last["map"]["observed_vertices"] == [first["vertex_id"], last["vertex_id"]]
        assert last["map"]["mean_logE"] != first["map"]["mean_logE"]
        assert last["map"]["sd_logE"] != scene["initial_map"]["sd_logE"]
        assert last["peak_force_mN"] > 0 and last["depth_mm"][-1] == pytest.approx(.5)
        assert last["probe_radius_mm"] == pytest.approx(session.tissue.probe_radius_m * 1000)
        assert last["initial_probe_backoff_mm"] == 0
        fit_depth = np.array(last["hertz_fit"]["depth_mm"]) / 1000
        assert len(fit_depth) > len(last["depth_mm"])
        assert fit_depth[-1] * 1000 == pytest.approx(last["depth_mm"][-1])
        coefficient = 4 / 3 * np.sqrt(session.tissue.probe_radius_m) / (1 - session.tissue.poisson_ratio**2)
        np.testing.assert_allclose(last["hertz_fit"]["force_mN"],
                                   coefficient * last["apparent_E_kPa"] * fit_depth**1.5 * 1e6)
        assert np.linalg.norm(last["displacement_mm"][last["vertex_id"]]) > .4
        inside_motion = np.asarray(last["inclusion_displacement_mm"])
        assert inside_motion.shape == np.shape(inclusion["vertices_mm"])
        assert np.isfinite(inside_motion).all() and np.linalg.norm(inside_motion) > 0
        assert request("GET", f"{path}?after=1")[1]["steps"] == [last]

        code, fresh = request("POST", "/api/explore", {})
        assert code == 202 and fresh["id"] != job["id"]
        new_job = wait_until_idle(f"/api/jobs/{fresh['id']}")
        assert new_job["status"] == "done" and new_job["completed"] == 2
        assert new_job["rejected"] == []

        assert request("POST", "/api/reset", {}) == (200, {"status": "ready"})
        assert request("GET", "/api/scene")[1] == scene
        assert request("GET", f"/api/jobs/{fresh['id']}")[0] == 404

        press_started, release_press = threading.Event(), threading.Event()

        def delayed_press(tissue, command):
            press_started.set()
            assert release_press.wait(timeout=10)
            return press(tissue, command)

        monkeypatch.setattr(OrganFEMTissue, "press", delayed_press)
        try:
            code, active = request("POST", "/api/explore", {})
            assert code == 202 and press_started.wait(timeout=10)
            assert request("POST", "/api/reset", {}) == (200, {"status": "ready"})
            assert request("GET", "/api/scene")[1] == scene
            assert request("GET", f"/api/jobs/{active['id']}")[0] == 404
            code, restarted = request("POST", "/api/explore", {"mode": "step"})
            assert code == 202 and restarted["id"] != active["id"]
        finally:
            release_press.set()
        reset_job = wait_until_idle(f"/api/jobs/{restarted['id']}")
        assert reset_job["status"] == "paused" and reset_job["completed"] == 1
        step, = reset_job["steps"]
        assert step["map"]["observed_vertices"] == [step["vertex_id"]]
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        simulator.close()
        thread.join(timeout=5)
