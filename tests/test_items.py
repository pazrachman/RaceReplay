import logging

import numpy as np
import pytest

from racereplay.items import (BoxReader, BoxReading, ItemClassifier, REFERENCE_SIZE, SIGNATURE_SIZE,
                              _load, box_episodes, content_image, find_held_items, find_items)

log = logging.getLogger(__name__)
RNG = np.random.default_rng(0)
A = RNG.normal(0, 40, (SIGNATURE_SIZE, SIGNATURE_SIZE)).astype(np.float32)
B = RNG.normal(0, 40, (SIGNATURE_SIZE, SIGNATURE_SIZE)).astype(np.float32)
EMPTY = np.zeros((SIGNATURE_SIZE, SIGNATURE_SIZE), np.float32)
NONE = "none"


def roulette():
    return RNG.normal(0, 40, (SIGNATURE_SIZE, SIGNATURE_SIZE)).astype(np.float32)


def readings(frames):
    """frames: a list of signatures, or NONE for 'box not drawn'."""
    return [BoxReading(i * 0.25, 0.0 if f is NONE else 0.9, EMPTY if f is NONE else f)
            for i, f in enumerate(frames)]


@pytest.fixture(scope="module")
def reader():
    return BoxReader()


def test_box_with_item(reader):
    reading = reader.read(0, _load("item_ring.png"))  # the ring template holds a banana
    assert reading.present and reading.has_item


def test_empty_box_is_drawn_but_has_no_item(reader):
    reading = reader.read(0, _load("item_empty.png"))
    assert reading.present and not reading.has_item


@pytest.mark.parametrize("value", [0, 128, 255])
def test_no_box(reader, value):
    flat = np.full((REFERENCE_SIZE[1], REFERENCE_SIZE[0]), value, np.uint8)
    assert not reader.read(0, flat).present


@pytest.mark.parametrize(
    "frames, expected",
    [
        ([NONE, A, A, A, A, NONE], [(0.25, 1.0, 1.25, "box empty")]),
        ([NONE] + [roulette() for _ in range(6)] + [A, A, A, NONE], [(1.75, 2.25, 2.5, "box empty")]),
        ([A, A, A, B, B, B, NONE], [(0.0, 0.5, 0.75, "next item"), (0.75, 1.25, 1.5, "box empty")]),
        ([NONE, A, A, A, A], [(0.25, 1.0, None, None)]),
        ([A, A, A, NONE, A, A, A, NONE], [(0.0, 1.5, 1.75, "box empty")]),
        ([NONE, A, A, NONE], []),
        ([EMPTY, EMPTY, EMPTY, EMPTY], []),
    ],
    ids=["simple", "after_roulette", "second_item_moves_up", "held_at_end",
         "one_odd_frame_bridged", "too_short", "empty_box"],
)
def test_find_held_items(frames, expected):
    items = find_held_items(readings(frames))
    log.info("%s", items)
    assert [(i.start, i.end, i.left_at, i.how_left) for i in items] == expected


def test_content_image_is_the_big_circle():
    crop = np.zeros((REFERENCE_SIZE[1], REFERENCE_SIZE[0], 3), np.uint8)
    assert content_image(crop).shape == (134, 134, 3)


class ItemClassifierStub(ItemClassifier):
    """Hardcoded answers instead of a vision model: no network, no cost."""

    def __init__(self, answers):
        self.answers = iter(answers)

    def classify(self, image):
        return next(self.answers)


def test_classifier_stub_can_replace_the_real_one():
    classifier: ItemClassifier = ItemClassifierStub(["banana", "mushroom"])
    image = np.zeros((10, 10, 3), np.uint8)
    assert [classifier.classify(image), classifier.classify(image)] == ["banana", "mushroom"]
    assert ItemClassifier().classify(image) == "unknown"


@pytest.mark.parametrize(
    "frames, expected",
    [
        ([NONE, A, A, A, A, NONE], [(1.25, False)]),                    # held: no extra quick item
        ([NONE, roulette(), roulette(), A, NONE], [(1.0, True)]),      # used as the roulette stopped
        ([NONE, roulette(), roulette(), NONE, roulette(), NONE], [(1.25, True)]),  # 1-frame gap joined
        ([NONE, A, A, A, NONE, NONE, NONE, roulette(), NONE], [(1.0, False), (2.0, True)]),
        ([NONE, roulette(), roulette()], [(None, True)]),               # box still up at the end
    ],
    ids=["held", "quick", "gap_joined", "held_then_quick", "at_end"],
)
def test_find_items(frames, expected):
    assert [(i.left_at, i.quick) for i in find_items(readings(frames))] == expected


def test_box_episodes():
    frames = [NONE, A, A, NONE, NONE, NONE, A, NONE]
    assert box_episodes(readings(frames)) == [(1, 2), (6, 6)]
