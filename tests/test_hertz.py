"""Independent analytic comparison and refinement of the 3-D FEM contact body."""

import numpy as np
import pytest

from contact.fem import FEMTissue
from contact.mock import HertzLSEstimator
from contact.verification import flat_surface, homogeneous_scene
from haptic.contracts import PressCommand


@pytest.fixture(scope="module")
def comparison():
    mesh = flat_surface(size_m=.1)
    center = int(np.linalg.norm(mesh.vertices, axis=1).argmin())
    out = {}
    for h in (.00075, .0005):
        fem = FEMTissue(mesh_size_m=h, refinement_radius_m=.003, n_samples=9)
        fem.reset(homogeneous_scene(mesh, 3000.), mesh)
        out[h] = fem.press(PressCommand(0, center, .0005, 10.))
    return out


def test_hertz_inverse_E_within_twenty_percent(comparison):
    result = comparison[.0005]
    obs = HertzLSEstimator()(result)
    assert abs(10**obs.logE_hat / 3000. - 1) <= .20


def test_hertz_power_law_in_shallow_indentation(comparison):
    result = comparison[.0005]
    fit = result.depth_m >= .00015
    slope = np.polyfit(np.log(result.depth_m[fit]), np.log(result.force_N[fit]), 1)[0]
    assert abs(slope - 1.5) <= .15


def test_refinement_changes_force_by_at_most_five_percent(comparison):
    coarse = comparison[.00075].force_N[-1]
    fine = comparison[.0005].force_N[-1]
    assert abs(fine / coarse - 1) <= .05
