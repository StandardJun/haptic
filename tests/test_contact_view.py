"""Check that replayed pictures retain the actual FEM mechanical states."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml

from contact.view_fem import Viewer, boundary_faces, geometry, load_or_generate, export


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    cfg = yaml.safe_load(Path("configs/contact_view.yaml").read_text(encoding="utf-8"))
    cfg.update(frames=3, surface_n=5)
    cfg["fem"].update(mesh_size_m=.002, refinement_radius_m=.002)
    return load_or_generate(cfg, tmp_path_factory.mktemp("fem_view")), cfg


def test_faces_remove_shared_triangle_and_keep_parent():
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    faces, parents = boundary_faces(cells)
    assert len(faces) == 6
    assert not np.any(np.all(np.sort(faces, axis=1) == [0, 1, 2], axis=1))
    assert all(set(f).issubset(cells[p]) for f, p in zip(faces, parents))


def test_replay_equilibrium_and_zero_reference(replay):
    data, cfg = replay
    np.testing.assert_allclose(data["force_N"], data["contact_force_N"].sum(axis=1), atol=1e-12)
    assert np.all(data["displacement_m"][0] == 0)
    assert np.all(np.diff(data["force_N"]) > 0)
    vertices = data["vertices_m"]
    center = np.linalg.norm(vertices, axis=1).argmin()
    np.testing.assert_allclose(data["displacement_m"][:, center, 2], -data["depth_m"], atol=1e-9)
    base = np.isclose(vertices[:, 2], -cfg["fem"]["thickness_m"])
    assert np.all(data["displacement_m"][:, base] == 0)
    geo = geometry(data)
    assert len(geo["inclusion"]) > 0
    assert np.allclose(vertices[geo["section"], 1], 0)
    np.testing.assert_allclose(np.unique(geo["section_E"]), [3000., 15000.])


def test_cache_reuses_solution_and_invalidates_config(replay, tmp_path, monkeypatch):
    from contact import view_fem
    data, cfg = replay
    np.savez_compressed(tmp_path / "states.npz", **data)
    def no_solve(_):
        raise RuntimeError("solve requested")
    monkeypatch.setattr(view_fem, "generate", no_solve)
    cached = load_or_generate(cfg, tmp_path)
    np.testing.assert_array_equal(cached["displacement_m"], data["displacement_m"])
    with pytest.raises(RuntimeError, match="solve requested"):
        load_or_generate({**cfg, "seed": 123}, tmp_path)


def test_view_amplification_preserves_real_section_and_force(replay):
    data, _ = replay
    before = data["displacement_m"].copy()
    view = Viewer(data, controls=True)
    view.slider.set_val(2)
    view.gain.set_val(10)
    assert view.index == 2 and view.scale == 10
    np.testing.assert_array_equal(data["displacement_m"], before)
    assert view.dot.get_ydata()[0] == data["force_N"][2]*1000
    expected = ((data["vertices_m"]+before[2])*1000)[view.geo["section"]][:, :, [0, 2]]
    np.testing.assert_allclose(view.slice.get_paths()[0].vertices[:3], expected[0])
    plt.close(view.fig)


def test_offline_exports_are_complete(replay, tmp_path):
    from PIL import Image
    data, _ = replay
    export(data, tmp_path, html=True, gif=True)
    with Image.open(tmp_path / "fem_view.gif") as gif:
        assert gif.n_frames >= 3
    with Image.open(tmp_path / "fem_view.png") as png:
        assert png.width >= 1200
    html = (tmp_path / "fem_view.html").read_text(encoding="utf-8")
    payload = json.loads(html.split("const D=", 1)[1].split(";\n", 1)[0])
    assert len(payload["frames"]) == len(data["depth_m"])
    assert len(payload["u"]) == len(data["depth_m"])
    assert "__DATA__" not in html and "src=\"http" not in html
