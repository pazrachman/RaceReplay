"""Read the player's place (1st, 2nd, ...) from the place-indicator crop.

Each known place has a grayscale template in racereplay/templates/. A crop is
compared with every template using OpenCV template matching; the best match
wins if its score is high enough, otherwise the place is unknown (for example
while Blooper ink or an animation covers the indicator).
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
# Measured on both recordings: frames with no indicator score at most 0.43,
# readable indicators score 0.45 and up (faded ones near the bottom).
DEFAULT_THRESHOLD = 0.5
# Templates were cut from 1280x720 frames, where the place crop is 154x122 px.
# Crops from videos of any other size are scaled to this size before matching.
REFERENCE_SIZE = (154, 122)  # (width, height)


@dataclass(frozen=True)
class PlaceReading:
    place: int | None  # None = not readable
    score: float       # best match score, -1..1


def to_gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize(crop: np.ndarray) -> np.ndarray:
    """Grayscale, at the size the templates were made for."""
    gray = to_gray(crop)
    if (gray.shape[1], gray.shape[0]) != REFERENCE_SIZE:
        gray = cv2.resize(gray, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
    return gray


def load_templates(folder: Path = TEMPLATES_DIR) -> dict[int, np.ndarray]:
    """Load place_<N>.png files as {N: grayscale image}."""
    templates = {
        int(path.stem.split("_")[1]): cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for path in folder.glob("place_*.png")
    }
    if not templates:
        raise FileNotFoundError(f"no place templates in {folder}")
    return templates


class PlaceReader:
    def __init__(self, templates: dict[int, np.ndarray] | None = None,
                 threshold: float = DEFAULT_THRESHOLD):
        self.templates = templates if templates is not None else load_templates()
        self.threshold = threshold

    def scores(self, crop: np.ndarray) -> dict[int, float]:
        """Best normalized-correlation score of every template inside the crop."""
        gray = normalize(crop)
        return {
            place: float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max())
            for place, template in self.templates.items()
        }

    def read(self, crop: np.ndarray) -> PlaceReading:
        scores = self.scores(crop)
        place = max(scores, key=scores.get)
        score = scores[place]
        return PlaceReading(place if score >= self.threshold else None, score)
