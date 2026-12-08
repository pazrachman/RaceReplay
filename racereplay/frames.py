"""Sample frames from a video with FFmpeg.

FFmpeg writes raw BGR pixels to a pipe and we read them straight into numpy
arrays, so no frame images are written to disk.
"""
import json
import logging
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def probe_size(video: Path) -> tuple[int, int]:
    """Return (width, height) of the first video stream using ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    return stream["width"], stream["height"]


def build_ffmpeg_command(video: Path, start: float, duration: float, fps: float) -> list[str]:
    # -ss before -i seeks fast to the excerpt; fps filter keeps `fps` frames per second.
    return [
        "ffmpeg", "-v", "error", "-ss", f"{start}", "-t", f"{duration}", "-i", str(video),
        "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]


def sample_frames(video: Path, start: float, duration: float, fps: float = 4
                  ) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_in_video_seconds, frame) pairs."""
    width, height = probe_size(video)
    frame_bytes = width * height * 3
    cmd = build_ffmpeg_command(video, start, duration, fps)
    log.info("sampling %s from %.1fs for %.1fs at %s fps", video.name, start, duration, fps)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        index = 0
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            yield start + index / fps, frame
            index += 1
    if proc.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg failed with code {proc.returncode}")


def save_frame(video: Path, time: float, path: Path) -> None:
    """Save the full frame at `time` seconds as an image (evidence for an event)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{time}", "-i", str(video),
         "-frames:v", "1", str(path)],
        check=True,
    )
