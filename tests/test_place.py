import logging

import cv2
import numpy as np
import pytest

from racereplay.place import PlaceReader, load_templates

log = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def templates():
    return load_templates()


@pytest.fixture(scope="module")
def reader(templates):
    return PlaceReader(templates)


def as_crop(template, left=8, right=8, top=8, bottom=8):
    """Put a template back into a crop-sized image, padded like the real crops."""
    return cv2.copyMakeBorder(template, top, bottom, left, right, cv2.BORDER_REPLICATE)


def test_templates_cover_places_seen_in_recordings(templates):
    assert set(templates) >= {1, 2, 3, 4}


@pytest.mark.parametrize("place", [1, 2, 3, 4])
def test_each_template_is_read_as_its_own_place(reader, templates, place):
    reading = reader.read(as_crop(templates[place]))
    log.info("place %d -> %s", place, reading)
    assert reading.place == place
    assert reading.score > 0.99


@pytest.mark.parametrize("place", [1, 2, 3, 4])
@pytest.mark.parametrize("shift", [dict(left=2, right=14), dict(top=14, bottom=2)])
def test_small_shift_is_tolerated(reader, templates, place, shift):
    assert reader.read(as_crop(templates[place], **shift)).place == place


@pytest.mark.parametrize(
    "image",
    [np.full((122, 154), 128, np.uint8),
     np.random.default_rng(0).integers(0, 256, (122, 154), dtype=np.uint8)],
    ids=["flat_gray", "noise"],
)
def test_no_indicator_is_unknown(reader, image):
    assert reader.read(image).place is None


def test_color_crop_is_accepted(reader, templates):
    color = cv2.cvtColor(as_crop(templates[2]), cv2.COLOR_GRAY2BGR)
    assert reader.read(color).place == 2


def test_missing_templates_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_templates(tmp_path)


@pytest.mark.parametrize("scale", [0.5, 1.5], ids=["360p", "1080p"])
def test_other_video_sizes_are_scaled(reader, templates, scale):
    crop = as_crop(templates[1])
    resized = cv2.resize(crop, None, fx=scale, fy=scale)
    assert reader.read(resized).place == 1
