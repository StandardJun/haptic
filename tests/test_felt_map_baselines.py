import numpy as np

from explore.felt_map_baselines import interpolate
from perception.mock import make_grid_mesh


def test_interpolation_returns_measurements_at_pressed_vertices():
    mesh = make_grid_mesh(n=5)
    nearest, idw = interpolate(mesh, [0, 24, 0], [3.0, 4.0, 3.5])
    assert nearest[0] == idw[0] == 3.5  # 같은 꼭짓점을 다시 누르면 마지막 값
    assert nearest[24] == idw[24] == 4.0
    assert nearest[1] == 3.5 and nearest[23] == 4.0
    assert np.all((idw >= 3.5) & (idw <= 4.0))
    assert idw[12] == np.float64(3.75)  # 두 점에서 같은 거리
