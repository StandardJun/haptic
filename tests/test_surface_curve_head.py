import json

import numpy as np
import pytest

from contact.geometry_calibration import mesh_sha256
from explore.make_surface_force_reference import build_reference
from explore.run_episode import Episode
from explore.surface_curve_head import FEATURE_NAMES, MODEL_SCHEMA, REFERENCE_SCHEMA, SurfaceCurveFeatures
from haptic.contracts import PressCommand, PressResult, StiffnessMap
from perception.mock import make_grid_mesh


def test_surface_curve_features_are_invariant_to_uniform_mesh_scale():
    all_features = []
    for size in (0.024, 0.060):
        mesh = make_grid_mesh(size_m=size, n=5)
        ids = [6, 12, 18]
        depth = np.linspace(0, 0.0005, 5)
        force = np.linspace(0, .010, 5)
        ref = {"schema": REFERENCE_SCHEMA, "mesh_sha256": mesh_sha256(mesh), "curves": {
            str(vertex): {"depth_m": depth, "force_N": force, "probe_radius_m": .005,
                          "poisson_ratio": .45, "backend": "fem"} for vertex in ids
        }}
        features = SurfaceCurveFeatures(mesh, ref)
        curves = [
            PressResult(PressCommand(0, v, .0005, 1.), depth, force*r, True, float(force[-1]*r), .005, .45, "fem")
            for v, r in zip(ids, (1., 1.3, 1.05), strict=True)
        ]
        raw = StiffnessMap(mesh.mesh_id, np.full(25, 3.7), np.full(25, .1), np.full(25, .01),
                           (3.7, .1), len(ids), ids)
        all_features.append(features.transform(raw, curves))
        with pytest.raises(ValueError, match="match the current surface"):
            SurfaceCurveFeatures(make_grid_mesh(size_m=size, n=6), ref)

    (a, a_support), (b, b_support) = all_features
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(a_support, b_support)


def test_surface_curve_head_reports_from_regular_episode(tmp_path):
    spec = {"name": "mock_grid", "params": {"n": 5, "size_m": .024}}
    mesh = make_grid_mesh(size_m=.024, n=5)
    region = tmp_path / "region.npz"
    np.savez_compressed(region, mesh_id=np.array(mesh.mesh_id), vertices=mesh.vertices,
                        faces=mesh.faces, normals=mesh.normals, vertex_id=np.arange(mesh.n_vertices),
                        allowed_vertices=np.ones(mesh.n_vertices, dtype=bool))
    reference = tmp_path / "normal.json"
    model = tmp_path / "model.json"
    count = len(FEATURE_NAMES)
    model.write_text(json.dumps({
        "schema": MODEL_SCHEMA, "feature_names": FEATURE_NAMES, "feature_mean": [0]*count,
        "feature_scale": [1]*count, "weights": [0]*count, "bias": 1., "min_contacts": 1,
    }), encoding="utf-8")
    config = {
        "seed": 0, "budget": 2, "n_scenes": 1, "mesh": spec, "contact_region": str(region),
        "tissue": {"name": "mock", "params": {"noise_rel": 0, "noise_abs_N": 0}},
        "press": {"max_depth_m": .0005, "max_force_N": 1.},
        "prior": "mock_prior", "scenes": {"name": "mock_scenes", "params": {"max_inclusions": 0}},
        "policy": "gp_straddle_budget", "mapper": {"name": "graph_gp", "params": {"n_modes": 12}},
        "estimator": "hertz_ls",
        "prediction_head": {"name": "fem_surface_curve", "model_path": str(model),
                            "reference_path": str(reference)},
    }
    assert build_reference(config, reference) == mesh.n_vertices
    ep = Episode(config)
    ep.reset(ep.scenes[0])
    ep.next_contact(2)
    raw, predicted = ep.smap, ep.report_map()
    assert predicted.p_abnormal.max() > .5
    assert raw.p_abnormal.max() < .5
    assert predicted.observed_vertices == raw.observed_vertices
    np.testing.assert_array_equal(predicted.mean_logE, raw.mean_logE)
