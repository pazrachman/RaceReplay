import pytest

from racereplay.timeline import describe, fill_unknown, find_changes, format_time


def places(points):
    return [p.place for p in points]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ([2, None, 1, 1], [2, 1, 1, 1]),            # animation frame belongs to the new place
        ([2, None, None, 2], [2, 2, 2, 2]),         # gap inside the same place
        ([None, 4, 4], [4, 4, 4]),                  # unknown at the start
        ([1, 1, None], [1, 1, 1]),                  # unknown at the end: previous place
        ([None, None], [None, None]),               # nothing readable
        ([], []),
    ],
)
def test_fill_unknown(raw, expected):
    points = fill_unknown([(i * 0.25, p) for i, p in enumerate(raw)])
    assert places(points) == expected
    assert [p.filled for p in points] == [r is None and e is not None for r, e in zip(raw, expected)]


@pytest.fixture
def quick_swap():
    """1st, briefly 2nd (with a pop-in frame), back to 1st: like rec1 at 5:39."""
    raw = [1, 1, None, 2, 2, None, 1, 1, 1, 1, 1, 1]
    return fill_unknown([(100 + i * 0.25, p) for i, p in enumerate(raw)])


def test_quick_swap_is_kept_and_marked_brief(quick_swap):
    lost, regained = find_changes(quick_swap, end_time=103.0)
    assert (lost.time, lost.seen_at, lost.before, lost.after) == (100.5, 100.75, 1, 2)
    assert lost.held == pytest.approx(0.75) and lost.brief and not lost.gained
    assert (regained.time, regained.before, regained.after) == (101.25, 2, 1)
    assert regained.gained and regained.held == pytest.approx(1.75) and not regained.brief


@pytest.mark.parametrize(
    "raw, expected",
    [
        ([4, 3, 2, 2, 2], [(4, 3), (3, 2)]),        # passing through a place still counts
        ([1, 1, 1], []),
        ([None, None], []),
    ],
)
def test_change_pairs(raw, expected):
    points = fill_unknown([(i * 0.25, p) for i, p in enumerate(raw)])
    assert [(c.before, c.after) for c in find_changes(points, end_time=10)] == expected


@pytest.mark.parametrize("seconds, text", [(0, "0:00.00"), (339.25, "5:39.25"), (743, "12:23.00")])
def test_format_time(seconds, text):
    assert format_time(seconds) == text


def test_describe(quick_swap):
    lost, regained = find_changes(quick_swap, end_time=103.0)
    assert describe(lost) == "1:40.50  1 -> 2  lost (brief: held 0.75s)"
    assert describe(regained) == "1:41.25  2 -> 1  gained"
