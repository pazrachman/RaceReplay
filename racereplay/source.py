"""Resolve the input: a local file, or a YouTube link downloaded with yt-dlp."""
import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


class Downloader:
    """Downloads a video link with yt-dlp (720p mp4) into a folder."""

    FORMAT = "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]"

    def build_command(self, url: str, out_dir: Path) -> list[str]:
        return [
            "yt-dlp", "-f", self.FORMAT, "--merge-output-format", "mp4",
            "-o", str(out_dir / "%(id)s.%(ext)s"), "--print", "after_move:filepath",
            url,
        ]

    def download(self, url: str, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s", url)
        result = subprocess.run(
            self.build_command(url, out_dir), check=True, capture_output=True, text=True
        )
        return Path(result.stdout.strip().splitlines()[-1])


def is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def resolve_source(value: str, downloads_dir: Path, downloader: Downloader | None = None) -> Path:
    """Return a local video path for a file path or a link."""
    if is_url(value):
        return (downloader or Downloader()).download(value, downloads_dir)
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"no such video file: {path}")
    return path
