from pathlib import Path

import pytest

from racereplay.frames import build_ffmpeg_command, probe_size, sample_frames


def test_command_seeks_and_limits_excerpt():
    cmd = build_ffmpeg_command(Path("v.mp4"), start=278, duration=165, fps=4)
    assert cmd[cmd.index("-ss") + 1] == "278"
    assert cmd[cmd.index("-t") + 1] == "165"
    assert cmd[cmd.index("-vf") + 1] == "fps=4"
    assert cmd.index("-ss") < cmd.index("-i")  # fast seek happens before the input


def test_probe_size(tiny_video):
    assert probe_size(tiny_video) == (320, 180)


@pytest.mark.parametrize("start, duration, fps, expected_count", [(0, 2, 4, 8), (0.5, 1, 2, 2)])
def test_sample_frames_count_and_timestamps(tiny_video, start, duration, fps, expected_count):
    frames = list(sample_frames(tiny_video, start, duration, fps))
    assert len(frames) == expected_count
    assert frames[0][0] == start
    assert frames[1][0] == pytest.approx(start + 1 / fps)
    assert frames[0][1].shape == (180, 320, 3)
