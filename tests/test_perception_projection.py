"""Analytic geometry checks; runnable with unittest or the project's pytest suite.

No model weights, GPU, network, or additional rendering dependency is required.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haptic.contracts import SurfaceMesh
from perception.baseline import make_dome_mesh
from perception.camera import MaskTransform, PinholeCamera
from perception.demo_projection import run_demo
from perception.mock import adjacency_from_faces
from perception.projection import map_mask_to_mesh
from perception.raycast import cast_pixels, render_scene


def plane(z=1.0, xs=(-0.4, 0.0, 0.4), ys=(-0.4, 0.0, 0.4), mesh_id="plane"):
    x, y = np.meshgrid(xs, ys)
    vertices = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])
    idx = np.arange(x.size).reshape(x.shape)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.column_stack([a, d, b]), np.column_stack([a, c, d])]).astype(np.int64)
    return SurfaceMesh(mesh_id, vertices.astype(np.float64), faces,
                       np.tile([0.0, 0.0, -1.0], (len(vertices), 1)),
                       adjacency_from_faces(faces, len(vertices)))


def camera():
    return PinholeCamera(101, 101, np.array([[50.0, 0, 50], [0, 50, 50], [0, 0, 1]]), np.eye(4))


class CameraTests(unittest.TestCase):
    def test_known_projection_and_optical_depth(self):
        uv, z = camera().project([[0, 0, 1], [0.4, -0.2, 2]])
        assert_allclose(uv, [[50, 50], [60, 45]])
        assert_allclose(z, [1, 2])

    def test_behind_and_on_camera_plane_have_no_pixel(self):
        uv, z = camera().project([[0, 0, -1], [0, 0, 0]])
        self.assertTrue(np.isnan(uv).all())
        self.assertFalse(camera().in_frame(uv).any())
        assert_array_equal(z, [-1, 0])

    def test_look_at_world_pose(self):
        cam = PinholeCamera.look_at([0, 0, 1], [0, 0, 0], up=[0, 1, 0], width=101, height=101, focal_px=50)
        uv, depth = cam.project([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]])
        assert_allclose(cam.centre_world, [0, 0, 1])
        assert_allclose(uv, [[50, 50], [60, 50], [50, 40]])
        assert_allclose(depth, 1)

    def test_camera_rejects_nonrigid_transform(self):
        T = np.eye(4)
        T[0, 0] = 2
        with self.assertRaises(ValueError):
            PinholeCamera(100, 100, np.eye(3), T)

    def test_look_at_rejects_ambiguous_axes(self):
        with self.assertRaises(ValueError):
            PinholeCamera.look_at([0, 0, 0], [0, 0, 0])
        with self.assertRaises(ValueError):
            PinholeCamera.look_at([0, 0, 1], [0, 0, 0])


class TransformTests(unittest.TestCase):
    def test_pixel_centre_resize_is_explicit(self):
        tf = MaskTransform((100, 100), (10, 20, 30, 40), (40, 60), (5, 7, 0, 0))
        mapped, inside = tf.source_to_mask([[10, 20], [29, 39]])
        assert_allclose(mapped, [[6, 7.5], [63, 45.5]])
        self.assertTrue(inside.all())
        self.assertEqual(tf.mask_shape, (47, 65))

    def test_nonuniform_resize_and_padding_roundtrip(self):
        tf = MaskTransform((101, 101), (20, 10, 80, 90), (37, 113), (7, 9, 12, 3))
        pixels = np.array([[20, 10], [79, 89], [42.125, 62.75]])
        mapped, inside = tf.source_to_mask(pixels)
        assert_allclose(tf.mask_to_source(mapped), pixels, atol=1e-12)
        self.assertTrue(inside.all())

    def test_reference_mask_resize_preserves_identity(self):
        source = np.zeros((6, 8), dtype=bool)
        source[1:4, 2:5] = True
        tf = MaskTransform(source.shape)
        assert_array_equal(tf.apply_nearest(source), source)
        tf = MaskTransform(source.shape, (1, 1, 7, 5), (8, 12), (2, 1, 2, 1))
        transformed = tf.apply_nearest(source)
        u, v = np.meshgrid(np.arange(1, 7), np.arange(1, 5))
        mapped, _ = tf.source_to_mask(np.column_stack([u.ravel(), v.ravel()]))
        ix, iy = np.floor(mapped + 0.5).astype(int).T
        assert_array_equal(transformed[iy, ix], source[v.ravel(), u.ravel()])

    def test_invalid_roi_and_padding_rejected(self):
        for kwargs in ({"crop_xyxy": (10, 10, 10, 30)}, {"crop_xyxy": (-1, 0, 20, 20)},
                       {"padding": (-1, 0, 0, 0)}, {"resized_shape": (0, 20)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MaskTransform((101, 101), **kwargs)


class RaycastTests(unittest.TestCase):
    def test_front_surface_wins_independent_of_scene_order(self):
        near, far = plane(0.5), plane(1.0)
        pixels = np.array([[50.0, 50.0], [90.0, 90.0]])
        for meshes, expected_id in (((far, near), 1), ((near, far), 0)):
            with self.subTest(expected_id=expected_id):
                hit = cast_pixels(meshes, camera(), pixels)
                assert_allclose(hit.depth_m, 0.5)
                assert_array_equal(hit.geometry_id, expected_id)

    def test_depth_is_z_not_slanted_ray_length(self):
        hit = cast_pixels((plane(),), camera(), [[70.0, 70.0]])
        assert_allclose(hit.depth_m, [1.0])  # Euclidean distance would be sqrt(1.32).

    def test_render_matches_analytic_square_and_background(self):
        hit = render_scene((plane(),), camera())
        self.assertEqual(int((hit.geometry_id == 0).sum()), 41 * 41)
        assert_allclose(hit.depth_m[30:71, 30:71], 1)
        self.assertEqual(hit.geometry_id[0, 0], -1)
        self.assertTrue(np.isinf(hit.depth_m[0, 0]))

    def test_triangle_crossing_near_plane_is_intersected(self):
        vertices = np.array([[-0.2, -0.2, -0.1], [0.6, -0.2, 1.0], [-0.2, 0.6, 1.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        surface = SurfaceMesh("crossing", vertices, faces, np.tile([0., 0., -1.], (3, 1)), adjacency_from_faces(faces, 3))
        hit = cast_pixels((surface,), camera(), [[50., 50.]])
        # At x=y=0, barycentric weights are (0.5,0.25,0.25).
        assert_allclose(hit.depth_m, [0.45])
        image = render_scene((surface,), camera())
        self.assertAlmostEqual(image.depth_m[50, 50], 0.45)

    def test_degenerate_triangle_does_not_hit(self):
        vertices = np.array([[0., 0., 1.], [0.1, 0., 1.], [0.2, 0., 1.]])
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        surface = SurfaceMesh("line", vertices, faces, np.tile([0., 0., -1.], (3, 1)), adjacency_from_faces(faces, 3))
        hit = cast_pixels((surface,), camera(), [[50., 50.]])
        self.assertTrue(np.isinf(hit.depth_m).all())


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.mesh = plane()
        self.cam = camera()
        self.ones = np.ones((101, 101))

    def test_full_mask_preserves_original_vertex_ids_and_mesh(self):
        vertices, faces = self.mesh.vertices.copy(), self.mesh.faces.copy()
        region = map_mask_to_mesh(self.mesh, self.cam, self.ones)
        assert_array_equal(region.vertex_ids, np.arange(9))
        assert_array_equal(self.mesh.vertices, vertices)
        assert_array_equal(self.mesh.faces, faces)
        self.assertEqual(region.mesh_id, self.mesh.mesh_id)

    def test_half_mask_selects_known_original_indices(self):
        mask = np.zeros((101, 101), dtype=bool)
        mask[:, :50] = True
        region = map_mask_to_mesh(self.mesh, self.cam, mask)
        assert_array_equal(region.vertex_ids, [0, 3, 6])

    def test_empty_mask_has_no_fallback(self):
        region = map_mask_to_mesh(self.mesh, self.cam, np.zeros((101, 101)))
        self.assertEqual(region.status, "no_valid_contact")
        self.assertEqual(len(region.vertex_ids), 0)
        self.assertTrue(region.visible.all())

    def test_occluder_rejects_hidden_points_even_with_full_mask(self):
        blocker = plane(0.5, xs=(-0.12, 0.12), ys=(-0.3, 0.3), mesh_id="blocker")
        region = map_mask_to_mesh(self.mesh, self.cam, self.ones, occluders=(blocker,))
        assert_array_equal(region.vertex_ids, [0, 2, 3, 5, 6, 8])
        assert_allclose(region.first_hit_depth_m[[1, 4, 7]], 0.5)

    def test_object_behind_target_does_not_occlude(self):
        region = map_mask_to_mesh(self.mesh, self.cam, self.ones, occluders=(plane(1.5),))
        self.assertTrue(region.allowed_vertices.all())

    def test_self_occluded_vertices_are_rejected(self):
        front = plane(0.5, xs=(-0.12, 0, 0.12), ys=(-0.3, 0, 0.3))
        vertices = np.concatenate([front.vertices, self.mesh.vertices])
        faces = np.concatenate([front.faces, self.mesh.faces + 9])
        combined = SurfaceMesh("layers", vertices, faces, np.tile([0., 0., -1.], (18, 1)), adjacency_from_faces(faces, 18))
        region = map_mask_to_mesh(combined, self.cam, self.ones)
        self.assertTrue(region.allowed_vertices[:9].all())
        self.assertFalse(region.allowed_vertices[[10, 13, 16]].any())

    def test_backfacing_vertices_are_rejected(self):
        self.mesh.normals *= -1
        region = map_mask_to_mesh(self.mesh, self.cam, self.ones)
        self.assertFalse(region.visible.any())

    def test_out_of_frame_and_behind_camera_are_rejected(self):
        for surface in (plane(xs=(3., 3.5, 4.)), plane(z=-1)):
            with self.subTest(mesh=surface.vertices[0].tolist()):
                region = map_mask_to_mesh(surface, self.cam, self.ones)
                self.assertFalse(region.in_frame.any())
                self.assertFalse(region.allowed_vertices.any())

    def test_roi_resize_padding_never_adds_outside_vertices(self):
        tf = MaskTransform((101, 101), (45, 20, 75, 80), (120, 60), (30, 40, 30, 40))
        # Even positive padding must not leak into contact candidates.
        region = map_mask_to_mesh(self.mesh, self.cam, np.ones(tf.mask_shape), transform=tf)
        assert_array_equal(region.vertex_ids, [1, 2, 4, 5, 7, 8])

    def test_soft_mask_threshold_and_bilinear_interpolation(self):
        K = np.array([[50., 0, 50.5], [0, 50., 50.5], [0, 0, 1.]])
        cam = PinholeCamera(101, 101, K, np.eye(4))
        mask = np.zeros((101, 101))
        mask[50, 50] = 1
        region = map_mask_to_mesh(self.mesh, cam, mask, interpolation="bilinear", threshold=0.2)
        self.assertAlmostEqual(region.probability[4], 0.25)
        assert_array_equal(region.vertex_ids, [4])
        region = map_mask_to_mesh(self.mesh, cam, mask, interpolation="bilinear", threshold=0.3)
        self.assertFalse(region.allowed_vertices.any())

    def test_invalid_probabilities_and_thresholds_are_rejected(self):
        for mask in (np.full((101, 101), np.nan), np.full((101, 101), 255), np.zeros((100, 101))):
            with self.subTest(shape=mask.shape), self.assertRaises(ValueError):
                map_mask_to_mesh(self.mesh, self.cam, mask)
        for threshold in (0, -0.1, 1.1, np.nan):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                map_mask_to_mesh(self.mesh, self.cam, self.ones, threshold=threshold)

    def test_mask_source_camera_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            map_mask_to_mesh(self.mesh, self.cam, np.ones((100, 100)), transform=MaskTransform((100, 100)))


class DemoTests(unittest.TestCase):
    def test_demo_saves_reproducible_geometry_and_valid_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = run_demo(out, n=11, width=200, height=160)
            for filename in ("projection.png", "projection.npz", "summary.json", "config.yaml"):
                self.assertTrue((out / filename).is_file(), filename)
            stored = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(stored, summary)
            self.assertGreater(summary["allowed_vertices"], 0)
            self.assertGreater(summary["hidden_or_outside_view"], 0)
            self.assertLess(summary["max_coordinate_roundtrip_error_px"], 1e-9)
            self.assertLess(summary["max_visible_depth_error_m"], 1e-9)
            with np.load(out / "projection.npz") as data:
                mesh = make_dome_mesh(n=11)
                assert_array_equal(data["vertices"], mesh.vertices)
                assert_array_equal(data["faces"], mesh.faces)
                assert_array_equal(data["vertex_id"], np.arange(mesh.n_vertices))
                self.assertFalse(np.any(data["allowed_vertices"] & ~data["visible"]))


if __name__ == "__main__":
    unittest.main()
