"""The analyzed races and their exact boundaries, kept in races.csv."""
import csv
from dataclasses import dataclass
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
