from pathlib import Path

import pytest

from racereplay.source import Downloader, is_url, resolve_source


class DownloaderStub(Downloader):
    """Stands in for yt-dlp: no network, just records the call."""

    def __init__(self):
        self.calls = []

    def download(self, url, out_dir):
        self.calls.append((url, out_dir))
        return out_dir / "fake.mp4"


@pytest.mark.parametrize(
    "value, expected",
    [("https://www.youtube.com/watch?v=x", True), ("http://a.b", True),
     ("recordings/a.mp4", False), ("youtube.com/watch?v=x", False)],
)
def test_is_url(value, expected):
    assert is_url(value) is expected


def test_local_file_is_returned_as_is(tmp_path):
    video = tmp_path / "race.mp4"
    video.write_bytes(b"")
    assert resolve_source(str(video), tmp_path) == video


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_source(str(tmp_path / "nope.mp4"), tmp_path)


def test_url_goes_to_downloader(tmp_path):
    stub = DownloaderStub()
    path = resolve_source("https://youtu.be/abc", tmp_path, downloader=stub)
    assert stub.calls == [("https://youtu.be/abc", tmp_path)]
    assert path == tmp_path / "fake.mp4"


def test_ytdlp_command_asks_for_720p_mp4():
    cmd = Downloader().build_command("https://youtu.be/abc", Path("rec"))
    assert cmd[0] == "yt-dlp"
    assert "height<=720" in cmd[cmd.index("-f") + 1]
    assert cmd[-1] == "https://youtu.be/abc"
