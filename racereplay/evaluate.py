"""Compare place readings with hand labels (ground truth)."""
import csv
from dataclasses import dataclass, field
from pathlib import Path

from racereplay.races import Race, load_races  # noqa: F401 (re-exported)


def load_labels(path: Path) -> dict[float, int | None]:
    """{time: place}; an empty place means it was not readable by eye."""
    with open(path, newline="") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {float(r["time"]): int(r["place"]) if r["place"] else None for r in rows}


@dataclass
class Report:
    correct: int = 0
    unknown: list[float] = field(default_factory=list)          # code said "not readable"
    wrong: list[tuple[float, int, int]] = field(default_factory=list)  # (time, expected, got)
    skipped: int = 0  # labels the eye could not read either

    @property
    def scored(self) -> int:
        return self.correct + len(self.unknown) + len(self.wrong)

    @property
    def accuracy(self) -> float:
        """Correct readings out of all frames the eye could read."""
        return self.correct / self.scored if self.scored else 0.0


def compare(predicted: dict[float, int | None], labels: dict[float, int | None]) -> Report:
    report = Report()
    for time, expected in sorted(labels.items()):
        if expected is None:
            report.skipped += 1
            continue
        got = predicted.get(time)
        if got is None:
            report.unknown.append(time)
        elif got == expected:
            report.correct += 1
        else:
            report.wrong.append((time, expected, got))
    return report


def load_item_labels(path: Path) -> list[tuple[float, str]]:
    """[(time the item left the box, item name)]."""
    with open(path, newline="") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return [(float(r["left_at"]), r["item"]) for r in rows]


@dataclass
class ItemReport:
    matched: list[tuple[float, float]] = field(default_factory=list)  # (label time, found time)
    missed: list[float] = field(default_factory=list)                 # labeled, not found
    extra: list[float] = field(default_factory=list)                  # found, not labeled

    @property
    def recall(self) -> float:
        total = len(self.matched) + len(self.missed)
        return len(self.matched) / total if total else 0.0

    @property
    def precision(self) -> float:
        total = len(self.matched) + len(self.extra)
        return len(self.matched) / total if total else 0.0


def compare_item_uses(found: list[float], labels: list[float], tolerance: float = 0.75) -> ItemReport:
    """Match each labeled use to the nearest unused detection within `tolerance` seconds."""
    report = ItemReport()
    free = sorted(found)
    for label in sorted(labels):
        candidates = [t for t in free if abs(t - label) <= tolerance]
        if candidates:
            best = min(candidates, key=lambda t: abs(t - label))
            free.remove(best)
            report.matched.append((label, best))
        else:
            report.missed.append(label)
    report.extra = free
    return report
