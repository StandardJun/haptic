from dataclasses import replace

import numpy as np

from perception.camera import PinholeCamera
from perception.study_joint_depth_fem import estimate, patch_cost, sweep


def test_patch_cost_is_invariant_to_affine_brightness():
    y, x = np.indices((21, 21), dtype=np.float32)
    texture = .4 + .2 * np.cos(x) * np.sin(y)
    cost = patch_cost(texture, .6 * texture + .2, np.ones(texture.shape, bool))
    np.testing.assert_allclose(cost[10, 10], 0, atol=1e-5)
    assert np.isinf(patch_cost(texture * 0, texture, np.ones(texture.shape, bool))[10, 10])


def test_joint_sweep_recovers_textured_plane_shift_from_calibrated_images():
    shape, focal = (96, 128), 280.
    cy, cx = (np.asarray(shape) - 1) / 2
    k = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    anchor = PinholeCamera(shape[1], shape[0], k, np.eye(4))
    y, x = np.indices(shape)
    true_depth = .202
    foreground = np.ones(shape, bool)

    def image(center_x):
        u = ((x - cx) * true_depth / focal + center_x) * 1000
        v = (y - cy) * true_depth / focal * 1000
        return (.5 + .23 * np.cos(.9 * u + .6 * v) + .18 * np.sin(.71 * u - 1.1 * v)).astype(np.float32)

    sources = []
    for displacement in (.024, -.042, .042):
        pose = np.eye(4)
        pose[0, 3] = -displacement
        sources.append((replace(anchor, T_cw=pose), image(displacement), foreground))
    prior_depth = np.full(shape, .200)
    _, joint, eligible = sweep(image(0), anchor, prior_depth, foreground, sources)
    depth, valid, _, _ = estimate(joint, prior_depth, eligible)
    crop = (slice(24, -24), slice(54, 74))
    assert valid[crop].sum() > 100
    # One search interval permits bilinear sampling error without allowing
    # either the unchanged prior or the opposite sign to pass.
    np.testing.assert_allclose(np.median(depth[crop][valid[crop]]), true_depth, atol=.0005)
