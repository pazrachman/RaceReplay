"""Command line.

python -m racereplay analyze --race rec1
python -m racereplay analyze <file|url> --start 4:53 --duration 225
"""
import argparse
import csv
import logging
from pathlib import Path

import cv2

from racereplay.frames import sample_frames, save_frame
from racereplay.hud import PLACE, REGIONS, crop
from racereplay.place import PlaceReader
from racereplay.races import load_races
from racereplay.source import resolve_source
from racereplay.timeline import describe, fill_unknown, find_changes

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
    analyze.add_argument("source", nargs="?", help="video file path or YouTube link")
    analyze.add_argument("--race", help="a race name from races.csv (sets source, start, duration)")
    analyze.add_argument("--start", type=parse_time, default=0.0, help="excerpt start (s or m:ss)")
    analyze.add_argument("--duration", type=parse_time, help="excerpt length")
    analyze.add_argument("--fps", type=float, default=4.0, help="frames sampled per second")
    analyze.add_argument("--out", type=Path, default=Path("output"), help="output folder")
    return parser


def resolve_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """Fill source/start/duration from races.csv when --race is given."""
    if args.race:
        race = load_races()[args.race]
        args.source, args.start, args.duration = str(race.video), race.start, race.duration
    if not args.source or args.duration is None:
        parser.error("give --race, or a source with --duration")
    return args


def read_frames(video: Path, start: float, duration: float, fps: float, out_dir: Path,
                reader: PlaceReader) -> list[tuple[float, int | None]]:
    """Sample the excerpt, save the HUD crops and read the place of every frame."""
    for region in REGIONS:
        (out_dir / region.name).mkdir(parents=True, exist_ok=True)
    readings = []
    for timestamp, frame in sample_frames(video, start, duration, fps):
        for region in REGIONS:
            cv2.imwrite(str(out_dir / region.name / f"t{timestamp:08.2f}.png"), crop(frame, region))
        readings.append((round(timestamp, 2), reader.read(crop(frame, PLACE)).place))
    log.info("saved HUD crops of %d frames to %s", len(readings), out_dir)
    return readings


def write_csv(path: Path, header: list[str], rows) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = resolve_args(parser, parser.parse_args(argv))
    video = resolve_source(args.source, Path("recordings"))
    out_dir = args.out / f"{video.stem}_{int(args.start)}"

    readings = read_frames(video, args.start, args.duration, args.fps, out_dir, PlaceReader())
    points = fill_unknown(readings)
    changes = find_changes(points, end_time=args.start + len(readings) / args.fps)

    write_csv(out_dir / "timeline.csv", ["time", "raw", "place", "filled"],
              [(p.time, "" if p.raw is None else p.raw, "" if p.place is None else p.place,
                int(p.filled)) for p in points])
    write_csv(out_dir / "events.csv", ["time", "seen_at", "before", "after", "gained", "held", "brief"],
              [(c.time, c.seen_at, c.before, c.after, int(c.gained), round(c.held, 2), int(c.brief))
               for c in changes])
    for c in changes:
        save_frame(video, c.seen_at, out_dir / "events" / f"t{c.time:08.2f}_{c.before}to{c.after}.png")

    places = [p.place for p in points if p.place is not None]
    if places:
        log.info("start place %d, final place %d, %d place changes", places[0], places[-1], len(changes))
    for c in changes:
        print(describe(c))
    return 0
