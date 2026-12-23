from dataclasses import replace

import numpy as np

from perception.camera import PinholeCamera
from perception.mock import make_grid_mesh
from perception.study_multiview_fem import agreement_mask, residuals


def test_missing_view_is_not_a_vote_and_conflicting_depth_vetoes_update():
    errors_m = np.array([[np.nan, np.nan], [.002, np.nan], [-.0021, .001], [.001, -.002]])
    np.testing.assert_array_equal(agreement_mask(errors_m, 2), [False, True, False, True])


def test_reprojection_compares_depth_in_the_observing_camera():
    plane = make_grid_mesh(n=3)
    primary = PinholeCamera.look_at([0, -.15, .25], [0, 0, 0])
    auxiliary = PinholeCamera.look_at([.10, -.10, .25], [0, 0, 0])
    center = np.arange(plane.n_vertices) == 4
    aligned = residuals(plane, [primary, auxiliary], [plane, plane], center)
    np.testing.assert_allclose(aligned[center], 0, atol=1e-12)
    assert agreement_mask(aligned, 2)[center].item()
    shifted = replace(plane, vertices=plane.vertices + [0, 0, .004])
    inconsistent = residuals(plane, [primary, auxiliary], [plane, shifted], center)
    assert inconsistent[center].item() < -.004
    assert not agreement_mask(inconsistent, 2)[center].item()
