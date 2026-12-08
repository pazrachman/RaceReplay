"""Item box: when the player gets an item, holds it, and when it leaves the box.

The item crop (hud.ITEM) shows two circles; the big one holds the current item.
Measured on both recordings (rec1 at 5:16-5:21 and 6:31-6:38):
- no item: the box is not drawn at all, so the dark metal ring is missing;
- roulette: after an item box the picture inside the ring changes every frame
  for about 3 seconds;
- held: the picture inside the ring stays the same frame after frame;
- the item leaves the box: the ring disappears, or a different item appears
  without a roulette (second item moved up, or 3 bananas became 2).
During the roulette the big circle is often empty or blurred for a few frames;
those are not items. A hold must last MIN_HOLD_FRAMES frames showing the same
non-empty picture.
Short odd frames (a white flash when the roulette stops) are bridged.

Hand labels showed that about a third of the items are used right when the
roulette stops, before they are shown still for 3 frames. So every time the box
disappears counts as an item leaving it, even if no hold was seen; the item
picture is then the last frame that showed one, and it may be blurred.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

# Geometry of the big circle inside the 1280x720 item crop (205x169 px).
REFERENCE_SIZE = (205, 169)  # (width, height)
CENTER = (128, 98)           # (x, y)
RING = (55, 67)              # inner and outer radius of the metal ring
CONTENT_RADIUS = 46          # the item picture lies inside this radius

RING_THRESHOLD = 0.5   # ring score: absent frames < 0.2, present frames > 0.6
# The item area is compared after subtracting an EMPTY box (templates/item_empty.png),
# so the dark glass shading that every frame shares does not count.
EMPTY_ENERGY = 12.0  # what is left after subtracting: empty box < 10, an item 27-60
SAME_PICTURE = 0.8   # correlation of neighbors: held item 0.95-1.0, roulette 0.0-0.72
MIN_HOLD_FRAMES = 3
SIGNATURE_SIZE = 24


def _masks():
    height, width = REFERENCE_SIZE[1], REFERENCE_SIZE[0]
    yy, xx = np.mgrid[0:height, 0:width]
    radius = np.hypot(xx - CENTER[0], yy - CENTER[1])
    return (radius >= RING[0]) & (radius <= RING[1]), radius <= CONTENT_RADIUS


RING_MASK, CONTENT_MASK = _masks()


@dataclass(frozen=True)
class BoxReading:
    time: float
    ring: float            # ring score, -1..1
    signature: np.ndarray  # item area minus the empty box, small grayscale

    @property
    def present(self) -> bool:
        return self.ring >= RING_THRESHOLD

    @property
    def has_item(self) -> bool:
        return self.present and float(self.signature.std()) >= EMPTY_ENERGY


def normalize(crop: np.ndarray) -> np.ndarray:
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if (gray.shape[1], gray.shape[0]) != REFERENCE_SIZE:
        gray = cv2.resize(gray, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32)


def content_image(crop: np.ndarray) -> np.ndarray:
    """The square around the big circle, in color, for the item classifier."""
    if (crop.shape[1], crop.shape[0]) != REFERENCE_SIZE:
        crop = cv2.resize(crop, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
    r = RING[1]
    return crop[CENTER[1] - r:CENTER[1] + r, CENTER[0] - r:CENTER[0] + r].copy()


def _load(name: str) -> np.ndarray:
    return cv2.imread(str(TEMPLATES_DIR / name), cv2.IMREAD_GRAYSCALE)


class BoxReader:
    def __init__(self, ring_template: np.ndarray | None = None, empty_box: np.ndarray | None = None):
        ring_template = _load("item_ring.png") if ring_template is None else ring_template
        empty_box = _load("item_empty.png") if empty_box is None else empty_box
        self.ring = ring_template.astype(np.float32)[RING_MASK]
        self.ring -= self.ring.mean()
        self.empty = self._signature(normalize(empty_box))

    @staticmethod
    def _signature(gray: np.ndarray) -> np.ndarray:
        cx, cy, r = CENTER[0], CENTER[1], CONTENT_RADIUS
        content = np.where(CONTENT_MASK, gray, 0)[cy - r:cy + r + 1, cx - r:cx + r + 1]
        return cv2.resize(content, (SIGNATURE_SIZE, SIGNATURE_SIZE), interpolation=cv2.INTER_AREA)

    def ring_score(self, gray: np.ndarray) -> float:
        """Correlation of the ring area with the template, allowing a 3 px shift."""
        best = -1.0
        for dy in (-3, 0, 3):
            for dx in (-3, 0, 3):
                values = np.roll(gray, (dy, dx), axis=(0, 1))[RING_MASK]
                values = values - values.mean()
                denominator = np.sqrt((values ** 2).sum() * (self.ring ** 2).sum())
                if denominator > 0:
                    best = max(best, float((values * self.ring).sum() / denominator))
        return best

    def read(self, time: float, crop: np.ndarray) -> BoxReading:
        gray = normalize(crop)
        return BoxReading(time, self.ring_score(gray), self._signature(gray) - self.empty)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else 0.0


def same_picture(a: BoxReading, b: BoxReading) -> bool:
    return a.has_item and b.has_item and similarity(a.signature, b.signature) >= SAME_PICTURE


@dataclass
class HeldItem:
    start: float                 # first frame the item was shown still
    end: float                   # last frame it was shown
    left_at: float | None        # first frame it was gone (None: still held at the end)
    how_left: str | None         # "box empty" or "next item"
    frame_index: int             # the clearest frame of the hold, for the classifier
    quick: bool = False          # used as soon as the roulette stopped: no still hold seen
    name: str = "unknown"
    indices: list[int] = field(default_factory=list, repr=False)

    @property
    def held(self) -> float:
        return self.end - self.start


def find_held_items(readings: list[BoxReading]) -> list[HeldItem]:
    """Group frames into items that were held still, and say how each one left."""
    # 1. runs of consecutive frames showing the same non-empty picture
    runs: list[list[int]] = []
    for i in range(1, len(readings)):
        if not same_picture(readings[i - 1], readings[i]):
            continue
        if runs and runs[-1][-1] == i - 1:
            runs[-1].append(i)
        else:
            runs.append([i - 1, i])
    # 2. join runs of the same item split by up to 2 odd frames (the white flash, or
    #    the shine that sweeps over the box every 2 s); compare the runs' average pictures
    def average(run: list[int]) -> np.ndarray:
        return np.mean([readings[k].signature for k in run], axis=0)

    merged: list[list[int]] = []
    for run in runs:
        if (merged and run[0] - merged[-1][-1] <= 3
                and similarity(average(merged[-1]), average(run)) >= SAME_PICTURE):
            merged[-1].extend(range(merged[-1][-1] + 1, run[-1] + 1))
        else:
            merged.append(list(run))
    merged = [run for run in merged if len(run) >= MIN_HOLD_FRAMES]
    # 3. how each item left the box: a different item right after it with the box
    #    still drawn means the next item moved up; otherwise the box emptied.
    items = []
    for n, run in enumerate(merged):
        after = run[-1] + 1
        if after >= len(readings):
            left_at, how = None, None
        else:
            left_at = readings[after].time
            following = merged[n + 1] if n + 1 < len(merged) else None
            moved_up = (following is not None and following[0] - run[-1] <= 2
                        and all(readings[k].present for k in range(after, following[0] + 1)))
            how = "next item" if moved_up else "box empty"
        clearest = max(run, key=lambda k: (readings[k].ring, float(readings[k].signature.std())))
        items.append(HeldItem(readings[run[0]].time, readings[run[-1]].time, left_at, how,
                              clearest, indices=run))
    return items


def box_episodes(readings: list[BoxReading], max_gap: int = 2) -> list[tuple[int, int]]:
    """(first, last) frame indices of each stretch where the box is drawn,
    joining stretches split by up to `max_gap` frames."""
    episodes: list[list[int]] = []
    for i, reading in enumerate(readings):
        if not reading.present:
            continue
        if episodes and i - episodes[-1][1] <= max_gap + 1:
            episodes[-1][1] = i
        else:
            episodes.append([i, i])
    return [(a, b) for a, b in episodes]


def find_items(readings: list[BoxReading]) -> list[HeldItem]:
    """Every item that left the box: the held ones, plus one quick item for each
    time the box disappeared without a hold having ended there."""
    items = find_held_items(readings)
    for first, last in box_episodes(readings):
        after = last + 1
        left_at = readings[after].time if after < len(readings) else None
        if any(item.left_at == left_at for item in items if first <= item.indices[0] <= last):
            continue  # a held item already left the box at the end of this episode
        if any(item.left_at is None and first <= item.indices[0] <= last for item in items):
            continue  # still held at the end of the race
        shown = [k for k in range(first, last + 1) if readings[k].has_item]
        index = shown[-1] if shown else last
        items.append(HeldItem(readings[index].time, readings[index].time, left_at,
                              None if left_at is None else "box empty", index, quick=True,
                              indices=[index]))
    return sorted(items, key=lambda item: item.start)


class ItemClassifier:
    """Names the item shown in the box. The vision-model version replaces this
    placeholder; until then every item is "unknown"."""

    def classify(self, image: np.ndarray) -> str:
        return "unknown"
