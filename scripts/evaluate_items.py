"""Run the full pipeline on the item box and compare the moments items left the
box with the hand labels in labels/items_<race>.csv.

Usage: python scripts/evaluate_items.py [race ...]   (default: every race in races.csv)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from racereplay.evaluate import compare_item_uses, load_item_labels  # noqa: E402
from racereplay.frames import sample_frames  # noqa: E402
from racereplay.hud import ITEM, crop  # noqa: E402
from racereplay.items import BoxReader, find_items  # noqa: E402
from racereplay.races import load_races  # noqa: E402

FPS = 4


def main(names: list[str]) -> None:
    races = load_races()
    reader = BoxReader()
    for name in names or races:
        race = races[name]
        labels = load_item_labels(Path("labels") / f"items_{name}.csv")
        readings = [reader.read(round(t, 2), crop(frame, ITEM))
                    for t, frame in sample_frames(race.video, race.start, race.duration, FPS)]
        found = [item.left_at for item in find_items(readings) if item.left_at is not None]
        report = compare_item_uses(found, [time for time, _ in labels])
        print(f"{name} ({race.track}): found {len(report.matched)}/{len(labels)} item uses "
              f"(recall {report.recall:.0%}), precision {report.precision:.0%}")
        for time in report.missed:
            print(f"  MISSED use at {time:.2f}s")
        for time in report.extra:
            print(f"  EXTRA use at {time:.2f}s (not in the labels)")


if __name__ == "__main__":
    main(sys.argv[1:])
