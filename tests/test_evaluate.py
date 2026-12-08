import pytest

from racereplay.evaluate import compare, load_labels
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
