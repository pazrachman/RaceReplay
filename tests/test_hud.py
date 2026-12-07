import numpy as np
import pytest

from racereplay.hud import ITEM, PLACE, Region, crop


@pytest.mark.parametrize(
    "region, width, height, expected",
    [
        (Region("r", 0.5, 0.5, 1.0, 1.0), 1280, 720, (640, 360, 1280, 720)),
        (Region("r", 0.0, 0.0, 0.25, 0.5), 1920, 1080, (0, 0, 480, 540)),
        (PLACE, 1280, 720, (1075, 569, 1229, 691)),
    ],
)
def test_to_pixels(region, width, height, expected):
    assert region.to_pixels(width, height) == expected


@pytest.mark.parametrize(
    "coords",
    [(0.5, 0.0, 0.4, 1.0), (0.0, 0.5, 1.0, 0.5), (-0.1, 0.0, 0.5, 0.5), (0.0, 0.0, 1.2, 0.5)],
)
def test_invalid_region_rejected(coords):
    with pytest.raises(ValueError):
        Region("bad", *coords)


@pytest.fixture
def frame_720p():
    return np.zeros((720, 1280, 3), np.uint8)


@pytest.mark.parametrize("region", [PLACE, ITEM])
def test_crop_shape_matches_region(frame_720p, region):
    left, top, right, bottom = region.to_pixels(1280, 720)
    assert crop(frame_720p, region).shape == (bottom - top, right - left, 3)


def test_crop_takes_the_right_pixels(frame_720p):
    frame_720p[650, 1150] = (255, 255, 255)  # one white pixel inside the place region
    assert crop(frame_720p, PLACE).max() == 255
    assert crop(frame_720p, ITEM).max() == 0
