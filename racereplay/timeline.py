"""Turn per-frame place readings into a clean timeline and place-change events.

Measured on both recordings: an unreadable frame is almost always the pop-in
animation of a NEW place sign, and changes that last under a second are real
(quick swaps the game shows), not misreadings. So:
- an unknown frame takes the place read AFTER it (the change starts there);
  unknown frames at the very end take the place read before them;
- no change is dropped; changes whose new place lasts under BRIEF_UNDER
  seconds are only marked as brief.
"""
from dataclasses import dataclass

BRIEF_UNDER = 1.0  # seconds


@dataclass(frozen=True)
class Point:
    time: float
    raw: int | None     # what the place reader returned
    place: int | None   # after filling unknowns
    filled: bool


@dataclass(frozen=True)
class PlaceChange:
    time: float       # first frame of the new place (may be its pop-in animation)
    seen_at: float    # first frame where the new place was actually read
    before: int
    after: int
    held: float       # seconds the new place lasted

    @property
    def gained(self) -> bool:
        return self.after < self.before  # a smaller number is a better place

    @property
    def brief(self) -> bool:
        return self.held < BRIEF_UNDER


def fill_unknown(readings: list[tuple[float, int | None]]) -> list[Point]:
    """Fill unknown readings from the next known place (or the previous one at the end)."""
    places = [place for _, place in readings]
    next_known = None
    filled_places = [None] * len(places)
    for i in range(len(places) - 1, -1, -1):
        if places[i] is not None:
            next_known = places[i]
        filled_places[i] = next_known
    previous = None
    for i, place in enumerate(filled_places):
        if place is None:
            filled_places[i] = previous
        previous = filled_places[i]
    return [
        Point(time, raw, place, raw is None and place is not None)
        for (time, raw), place in zip(readings, filled_places)
    ]


def find_changes(points: list[Point], end_time: float) -> list[PlaceChange]:
    """Every change of the filled place, with how long the new place lasted."""
    starts = [i for i, p in enumerate(points)
              if p.place is not None and i > 0 and points[i - 1].place is not None
              and p.place != points[i - 1].place]
    changes = []
    for n, i in enumerate(starts):
        stop = starts[n + 1] if n + 1 < len(starts) else len(points)
        until = points[stop].time if stop < len(points) else end_time
        seen = next((p.time for p in points[i:stop] if p.raw == points[i].place), points[i].time)
        changes.append(PlaceChange(points[i].time, seen, points[i - 1].place,
                                   points[i].place, until - points[i].time))
    return changes


def format_time(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:05.2f}"


def describe(change: PlaceChange) -> str:
    verb = "gained" if change.gained else "lost"
    text = f"{format_time(change.time)}  {change.before} -> {change.after}  {verb}"
    if change.brief:
        text += f" (brief: held {change.held:.2f}s)"
    return text
