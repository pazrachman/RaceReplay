"""Run the full pipeline (video -> frames -> crop -> place reader) and compare
with the hand labels in labels/<race>.csv.

Usage: python scripts/evaluate_place.py [race ...]   (default: every race in races.csv)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from racereplay.evaluate import compare, load_labels  # noqa: E402
from racereplay.races import load_races  # noqa: E402
from racereplay.frames import sample_frames  # noqa: E402
from racereplay.hud import PLACE, crop  # noqa: E402
from racereplay.place import PlaceReader  # noqa: E402

FPS = 4


def main(names: list[str]) -> None:
    races = load_races()
    reader = PlaceReader()
    for name in names or races:
        race = races[name]
        labels = load_labels(Path("labels") / f"{name}.csv")
        predicted = {
            round(t, 2): reader.read(crop(frame, PLACE)).place
            for t, frame in sample_frames(race.video, race.start, race.duration, FPS)
        }
        report = compare(predicted, labels)
        print(f"{name} ({race.track}): {report.correct}/{report.scored} correct "
              f"= {report.accuracy:.1%}, unknown {len(report.unknown)}, wrong {len(report.wrong)}, "
              f"not readable by eye {report.skipped}")
        for time, expected, got in report.wrong:
            print(f"  WRONG at {time:.2f}s: expected {expected}, read {got}")
        for time in report.unknown:
            print(f"  unknown at {time:.2f}s (expected {labels[time]})")


if __name__ == "__main__":
    main(sys.argv[1:])
