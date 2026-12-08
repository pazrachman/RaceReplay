"""Compare place readings with hand labels (ground truth)."""
import csv
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Race:
    name: str
    video: Path
    url: str
    track: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def load_races(path: Path = Path("races.csv")) -> dict[str, Race]:
    with open(path, newline="") as f:
        return {
            row["race"]: Race(row["race"], Path(row["video_file"]), row["url"], row["track"],
                              float(row["start"]), float(row["end"]))
            for row in csv.DictReader(f)
        }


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
