import pytest

from racereplay.evaluate import compare, compare_item_uses, load_item_labels, load_labels
from racereplay.races import load_races


@pytest.fixture
def labels():
    return {1.0: 1, 2.0: 2, 3.0: None, 4.0: 1}


@pytest.mark.parametrize(
    "predicted, correct, unknown, wrong, accuracy",
    [
        ({1.0: 1, 2.0: 2, 3.0: 1, 4.0: 1}, 3, [], [], 1.0),
        ({1.0: 1, 2.0: 1, 4.0: 1}, 2, [], [(2.0, 2, 1)], 2 / 3),
        ({1.0: None, 2.0: 2, 4.0: 1}, 2, [1.0], [], 2 / 3),
        ({}, 0, [1.0, 2.0, 4.0], [], 0.0),
    ],
    ids=["all_correct", "one_wrong", "one_unknown", "nothing_read"],
)
def test_compare(labels, predicted, correct, unknown, wrong, accuracy):
    report = compare(predicted, labels)
    assert report.correct == correct
    assert report.unknown == unknown
    assert report.wrong == wrong
    assert report.skipped == 1  # the label at 3.0 was unreadable by eye: never scored
    assert report.accuracy == pytest.approx(accuracy)


def test_load_labels_skips_comments_and_reads_empty_as_none(tmp_path):
    path = tmp_path / "r.csv"
    path.write_text("# note\ntime,place\n294,2\n296,\n")
    assert load_labels(path) == {294.0: 2, 296.0: None}


def test_load_races(tmp_path):
    path = tmp_path / "races.csv"
    path.write_text("race,video_file,url,track,start,end\nr1,recordings/a.mp4,u,T,10.5,40\n")
    race = load_races(path)["r1"]
    assert race.duration == 29.5
    assert race.video.name == "a.mp4"


def test_repo_labels_match_races():
    """Every race in races.csv has labels, and all label times fall inside the race."""
    from pathlib import Path
    for name, race in load_races(Path("races.csv")).items():
        times = load_labels(Path("labels") / f"{name}.csv")
        assert times
        assert race.start <= min(times) and max(times) <= race.end


@pytest.mark.parametrize(
    "found, labels, matched, missed, extra",
    [
        ([10.0, 20.25], [10.25, 20.0], 2, [], []),
        ([10.0], [10.0, 10.5], 1, [10.5], []),          # one detection counts once
        ([10.0, 15.0], [10.0], 1, [], [15.0]),
        ([12.0], [10.0], 0, [10.0], [12.0]),            # outside the 0.75 s tolerance
    ],
)
def test_compare_item_uses(found, labels, matched, missed, extra):
    report = compare_item_uses(found, labels)
    assert (len(report.matched), report.missed, report.extra) == (matched, missed, extra)


def test_repo_item_labels_inside_races():
    from pathlib import Path
    for name, race in load_races(Path("races.csv")).items():
        times = [t for t, _ in load_item_labels(Path("labels") / f"items_{name}.csv")]
        assert times and race.start <= min(times) and max(times) <= race.end
