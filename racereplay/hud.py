"""HUD regions: where the place indicator and item box sit on screen.

Regions are stored as fractions of the frame (0..1), not pixels, so the same
code works for 720p and 1080p recordings.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    """A rectangle in relative coordinates: (x0, y0) top-left, (x1, y1) bottom-right."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self):
        if not (0 <= self.x0 < self.x1 <= 1 and 0 <= self.y0 < self.y1 <= 1):
            raise ValueError(f"invalid region {self}")

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Return (left, top, right, bottom) in pixels for a frame of this size."""
        return (
            round(self.x0 * width),
            round(self.y0 * height),
            round(self.x1 * width),
            round(self.y1 * height),
        )


# Measured on 1280x720 frames of both recordings (see frames/r1_300.png, r2_560.png).
# Place digit ("1st", "2nd"...) sits bottom-right.
PLACE = Region("place", 0.84, 0.79, 0.96, 0.96)
# Item box sits top-left: a small circle (second item, top-left) and a big
# circle (current item). y0 starts below the "60 / 180" counter that the
# uploader burned into the top-left corner of both recordings.
ITEM = Region("item", 0.03, 0.035, 0.19, 0.27)

REGIONS = (PLACE, ITEM)


def crop(frame: np.ndarray, region: Region) -> np.ndarray:
    """Cut a region out of a frame (H x W x 3 array)."""
    height, width = frame.shape[:2]
    left, top, right, bottom = region.to_pixels(width, height)
    return frame[top:bottom, left:right]
