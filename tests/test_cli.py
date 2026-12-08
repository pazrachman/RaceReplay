import argparse
import logging

import pytest

from racereplay.cli import build_parser, main, parse_time


@pytest.mark.parametrize(
    "value, expected", [("278", 278.0), ("4:38", 278.0), ("0:05.5", 5.5), ("12.25", 12.25)]
)
def test_parse_time(value, expected):
    assert parse_time(value) == expected


@pytest.mark.parametrize("value", ["abc", "1:2:3", "-5"])
def test_parse_time_rejects(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_time(value)


@pytest.mark.parametrize("argv", [["analyze", "x.mp4"], ["analyze", "--duration", "5"]],
                         ids=["no_duration", "no_source"])
def test_main_needs_source_and_duration(argv):
    with pytest.raises(SystemExit):
        main(argv)


def test_main_saves_crops_for_every_frame(tiny_video, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    code = main(["analyze", str(tiny_video), "--duration", "1", "--fps", "4", "--out", str(tmp_path)])
    out = tmp_path / "tiny_0"
    assert code == 0
    assert len(list((out / "place").glob("*.png"))) == 4
    assert len(list((out / "item").glob("*.png"))) == 4
    assert "saved HUD crops of 4 frames" in caplog.text
    assert (out / "timeline.csv").read_text().count("\n") == 5  # header + 4 frames
    assert (out / "events.csv").read_text().count("\n") == 1   # test video has no place sign
