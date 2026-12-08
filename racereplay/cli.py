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
from racereplay.hud import ITEM, PLACE, REGIONS, crop
from racereplay.items import BoxReader, BoxReading, ItemClassifier, content_image, find_items
from racereplay.place import PlaceReader
from racereplay.races import load_races
from racereplay.report import item_effects, render
from racereplay.source import resolve_source
from racereplay.timeline import describe, fill_unknown, find_changes, format_time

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
    analyze.add_argument("--classify-items", action="store_true",
                         help="name items with the vision model (needs OPENROUTER_API_KEY; costs a little)")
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
                reader: PlaceReader, box_reader: BoxReader
                ) -> tuple[list[tuple[float, int | None]], list[BoxReading]]:
    """Sample the excerpt, save the HUD crops, read the place and the item box of every frame."""
    for region in REGIONS:
        (out_dir / region.name).mkdir(parents=True, exist_ok=True)
    places, boxes = [], []
    for timestamp, frame in sample_frames(video, start, duration, fps):
        for region in REGIONS:
            cv2.imwrite(str(out_dir / region.name / f"t{timestamp:08.2f}.png"), crop(frame, region))
        time = round(timestamp, 2)
        places.append((time, reader.read(crop(frame, PLACE)).place))
        boxes.append(box_reader.read(time, crop(frame, ITEM)))
    log.info("saved HUD crops of %d frames to %s", len(places), out_dir)
    return places, boxes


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

    readings, boxes = read_frames(video, args.start, args.duration, args.fps, out_dir,
                                  PlaceReader(), BoxReader())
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

    items = find_items(boxes)
    if args.classify_items:
        from racereplay.classify import OpenRouterItemClassifier
        classifier: ItemClassifier = OpenRouterItemClassifier()
    else:
        classifier = ItemClassifier()  # no model: every item stays "unknown"
    (out_dir / "items").mkdir(exist_ok=True)
    for item in items:
        image = content_image(cv2.imread(str(out_dir / "item" / f"t{boxes[item.frame_index].time:08.2f}.png")))
        cv2.imwrite(str(out_dir / "items" / f"t{item.start:08.2f}.png"), image)
        item.name = classifier.classify(image)
    write_csv(out_dir / "items.csv", ["start", "end", "held", "left_at", "how_left", "quick", "name"],
              [(i.start, i.end, round(i.held, 2), "" if i.left_at is None else i.left_at,
                i.how_left or "", int(i.quick), i.name) for i in items])

    effects = item_effects(items, points, changes)
    title = f"RaceReplay: {args.race or video.stem} ({format_time(args.start)} to {format_time(args.start + args.duration)})"
    url = load_races()[args.race].url if args.race else (args.source if args.source.startswith("http") else "")
    (out_dir / "report.md").write_text(render(title, url, points, changes, effects))

    places = [p.place for p in points if p.place is not None]
    if places:
        log.info("start place %d, final place %d, %d place changes", places[0], places[-1], len(changes))
    print("Place changes:")
    for c in changes:
        print("  " + describe(c))
    print("Items:")
    for i in items:
        left = "still held at the end" if i.left_at is None else f"left {format_time(i.left_at)} ({i.how_left})"
        held = "used as soon as the roulette stopped" if i.quick else f"held {i.held:.2f}s"
        print(f"  {format_time(i.start)}  {i.name}, {held}, {left}")
    print("After each item:")
    for e in effects:
        print(f"  {format_time(e.item.left_at)} {e.item.name}: place {e.place_before} -> {e.place_after} "
              f"5 s later ({e.outcome})")
    print(f"Report: {out_dir / 'report.md'}")
    return 0
