"""Cover native pixel transfer, padding, merging and the fixed review budget."""

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from perception.evaluate_ureter_tiles import tile_ceiling
from perception.ureter_tiles import SIZE, URETER, find_ureters, review_boxes, windows


class PixelDetector(torch.nn.Module):
    """A tagged red pixel is a ureter pixel; copy it through the real proposal decoder."""

    def forward(self, images):
        n, _, h, w = images.shape
        logits = torch.zeros(n, 11)
        logits[:, URETER] = 10
        masks = torch.full((n, 11, h, w), -10.)
        masks[:, URETER] = 20*images[:, 0] - 10
        return logits, masks


@pytest.mark.parametrize("size,box", [((530, 340), (223, 22, 247, 30)), ((220, 90), (199, 51, 220, 90))])
def test_native_detector_preserves_pixels_and_maps_duplicates_to_one_box(size, box):
    pixels = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    x, y, right, bottom = box
    pixels[y:bottom, x:right, 0] = 255
    proposals = find_ureters(PixelDetector(), Image.fromarray(pixels), "cpu", tiled=True)
    assert [p["box"] for p in proposals] == [box]


def test_grid_covers_borders_and_reports_long_target_limit():
    grid = windows((1280, 1024))
    assert grid[0] == (0, 0, *SIZE) and grid[-1][2:] == (1280, 1024)
    covered = np.zeros((1024, 1280), dtype=bool)
    for x, y, r, b in grid:
        assert (r-x, b-y) == SIZE
        covered[y:b, x:r] = True
    assert covered.all()
    assert tile_ceiling((0, 0, 1280, 1024), grid) == pytest.approx(384*320/(1280*1024))


def test_review_preserves_first_and_falls_back():
    a, b, c, d = [(x, 0, x+5, 10) for x in (0, 10, 20, 30)]
    assert review_boxes([], [{"box": d}]) == ([], None)
    assert review_boxes([a, b, c], [{"box": a}]) == ([a,b,c], None)
    proposals = [{"box": b}, {"box": d}]
    assert review_boxes([a,b,c], proposals) == ([a,b,d], proposals[1])
