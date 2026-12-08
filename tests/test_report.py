import pytest

from racereplay.items import HeldItem
from racereplay.report import item_effects, place_at, render
from racereplay.timeline import fill_unknown, find_changes


@pytest.fixture
def race():
    """2nd for 10 s, 1st from 10 s to 12 s, 2nd from 12 s, at 1 frame per second."""
    raw = [2] * 10 + [1, 1] + [2] * 8
    points = fill_unknown([(float(t), p) for t, p in enumerate(raw)])
    return points, find_changes(points, end_time=20.0)


def item(left_at, quick=False):
    return HeldItem(left_at - 1, left_at - 1, left_at, "box empty", 0, quick=quick, name="mushroom")


@pytest.mark.parametrize("time, expected", [(0, 2), (9.9, 2), (10, 1), (11.5, 1), (12, 2), (99, 2), (-1, None)])
def test_place_at(race, time, expected):
    points, _ = race
    assert place_at(points, time) == expected


@pytest.mark.parametrize(
    "left_at, before, after, n_changes, outcome",
    [
        (6.0, 2, 1, 1, "gained"),          # 2nd -> 1st within 5 s
        (11.0, 1, 2, 1, "lost"),
        (14.0, 2, 2, 0, "held"),
        (9.0, 2, 2, 2, "back to same"),    # gained and lost again inside the window
    ],
)
def test_item_effects(race, left_at, before, after, n_changes, outcome):
    points, changes = race
    (effect,) = item_effects([item(left_at)], points, changes)
    assert (effect.place_before, effect.place_after, len(effect.changes), effect.outcome) == \
        (before, after, n_changes, outcome)


def test_item_still_held_at_the_end_is_skipped(race):
    points, changes = race
    still = HeldItem(18, 19, None, None, 0)
    assert item_effects([still], points, changes) == []


def test_render(race):
    points, changes = race
    text = render("Race", "https://example.com", points, changes,
                  item_effects([item(6.0), item(14.0, quick=True)], points, changes))
    assert "Started **2**, finished **2**" in text
    assert "| 0:06.00 | mushroom | 0.00s | 2 | 1 | 2→1 at 0:10.00 | gained |" in text
    assert "used at once" in text
    assert "After 2 item uses: 1 gained, 1 held." in text
    assert "not proof" in text
