"""Run the full pipeline on the item box and compare with the hand labels in
labels/items_<race>.csv: were the moments items left the box found, and (with
--classify) did the vision model name them right?

Usage: python scripts/evaluate_items.py [--classify] [race ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from racereplay.evaluate import compare_item_uses, load_item_labels  # noqa: E402
from racereplay.frames import sample_frames  # noqa: E402
from racereplay.hud import ITEM, crop  # noqa: E402
from racereplay.items import BoxReader, content_image, find_items  # noqa: E402
from racereplay.races import load_races  # noqa: E402

FPS = 4


def main(args: list[str]) -> None:
    classify = "--classify" in args
    names = [a for a in args if not a.startswith("--")]
    classifier = None
    if classify:
        import logging
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        from racereplay.classify import OpenRouterItemClassifier
        classifier = OpenRouterItemClassifier()
    races = load_races()
    reader = BoxReader()
    named_right = named_total = 0
    for name in names or races:
        race = races[name]
        labels = load_item_labels(Path("labels") / f"items_{name}.csv")
        readings, crops = [], []
        for t, frame in sample_frames(race.video, race.start, race.duration, FPS):
            crops.append(crop(frame, ITEM).copy())
            readings.append(reader.read(round(t, 2), crops[-1]))
        items = find_items(readings)
        report = compare_item_uses([i.left_at for i in items if i.left_at is not None],
                                   [time for time, _ in labels])
        print(f"{name} ({race.track}): found {len(report.matched)}/{len(labels)} item uses "
              f"(recall {report.recall:.0%}), precision {report.precision:.0%}")
        for time in report.missed:
            print(f"  MISSED use at {time:.2f}s")
        for time in report.extra:
            print(f"  EXTRA use at {time:.2f}s (not in the labels)")
        if classifier:
            by_time = {i.left_at: i for i in items}
            label_names = dict(labels)
            for label_time, found_time in report.matched:
                item = by_time[found_time]
                got = classifier.classify(content_image(crops[item.frame_index]))
                expected = label_names[label_time]
                kind = "quick" if item.quick else "held"
                if expected == "unknown":
                    print(f"  {label_time:7.2f}s ({kind}) model: {got:18} label: not visible by eye either")
                    continue
                named_total += 1
                named_right += got == expected
                mark = "OK " if got == expected else "XX "
                print(f"  {mark}{label_time:7.2f}s ({kind}) model: {got:18} label: {expected}")
    if classifier:
        print(f"item names right: {named_right}/{named_total}; model calls this run: {classifier.calls}")


if __name__ == "__main__":
    main(sys.argv[1:])
