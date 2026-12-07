"""Command line: python -m racereplay analyze <file|url> --start 4:38 --duration 165"""
import argparse
import logging
from pathlib import Path

import cv2

from racereplay.frames import sample_frames
from racereplay.hud import REGIONS, crop
from racereplay.source import resolve_source

log = logging.getLogger("racereplay")


def parse_time(value: str) -> float:
    """Accept seconds ("278", "278.5") or minutes:seconds ("4:38")."""
    try:
        if ":" in value:
            minutes, seconds = value.split(":")
            result = int(minutes) * 60 + float(seconds)
        else:
            result = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a time: {value!r}") from None
    if result < 0:
        raise argparse.ArgumentTypeError(f"time must be >= 0: {value!r}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="racereplay")
    sub = parser.add_subparsers(dest="command", required=True)
    analyze = sub.add_parser("analyze", help="analyze one race excerpt")
    analyze.add_argument("source", help="video file path or YouTube link")
    analyze.add_argument("--start", type=parse_time, default=0.0, help="excerpt start (s or m:ss)")
    analyze.add_argument("--duration", type=parse_time, required=True, help="excerpt length")
    analyze.add_argument("--fps", type=float, default=4.0, help="frames sampled per second")
    analyze.add_argument("--out", type=Path, default=Path("output"), help="output folder")
    return parser


def save_crops(video: Path, start: float, duration: float, fps: float, out_dir: Path) -> int:
    """Sample the excerpt and save the HUD crops of every frame. Returns frame count."""
    for region in REGIONS:
        (out_dir / region.name).mkdir(parents=True, exist_ok=True)
    count = 0
    for timestamp, frame in sample_frames(video, start, duration, fps):
        for region in REGIONS:
            cv2.imwrite(str(out_dir / region.name / f"t{timestamp:08.2f}.png"), crop(frame, region))
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    video = resolve_source(args.source, Path("recordings"))
    out_dir = args.out / f"{video.stem}_{int(args.start)}"
    count = save_crops(video, args.start, args.duration, args.fps, out_dir)
    log.info("saved HUD crops of %d frames to %s", count, out_dir)
    return 0
