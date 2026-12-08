"""The answer to the question: how did the place change, which items were used,
and what happened to the place after each use?

"After" means the WINDOW seconds after the item left the box. This shows what
followed each use, not what the item caused: other karts, the track and the
other items in play also move the place.
"""
from dataclasses import dataclass

from racereplay.items import HeldItem
from racereplay.timeline import PlaceChange, Point, format_time

WINDOW = 5.0  # seconds after a use


@dataclass(frozen=True)
class ItemEffect:
    item: HeldItem
    place_before: int | None
    place_after: int | None          # WINDOW seconds later (or at the end of the race)
    changes: list[PlaceChange]       # place changes inside the window

    @property
    def outcome(self) -> str:
        if self.place_before is None or self.place_after is None:
            return "unknown"
        if self.place_after < self.place_before:
            return "gained"
        if self.place_after > self.place_before:
            return "lost"
        return "held" if not self.changes else "back to same"


def place_at(points: list[Point], time: float) -> int | None:
    """The place shown at `time` (the last frame at or before it)."""
    place = None
    for point in points:
        if point.time > time:
            break
        place = point.place
    return place


def item_effects(items: list[HeldItem], points: list[Point], changes: list[PlaceChange],
                 window: float = WINDOW) -> list[ItemEffect]:
    effects = []
    for item in items:
        if item.left_at is None:
            continue
        end = item.left_at + window
        effects.append(ItemEffect(
            item,
            place_at(points, item.left_at - 0.01),
            place_at(points, end),
            [c for c in changes if item.left_at <= c.time < end],
        ))
    return effects


def render(title: str, url: str, points: list[Point], changes: list[PlaceChange],
           effects: list[ItemEffect], window: float = WINDOW) -> str:
    places = [p.place for p in points if p.place is not None]
    gained = sum(c.gained for c in changes)
    lines = [f"# {title}", "", f"Video: {url}" if url else "", ""]
    if places:
        lines += [
            "## Place",
            f"Started **{places[0]}**, finished **{places[-1]}**, best {min(places)}, worst {max(places)}. "
            f"{len(changes)} place changes: {gained} gained, {len(changes) - gained} lost "
            f"({sum(c.brief for c in changes)} lasted under a second).",
            "",
            "| Time | Change | |",
            "|---|---|---|",
        ]
        lines += [f"| {format_time(c.time)} | {c.before} → {c.after} | "
                  f"{'gained' if c.gained else 'lost'}{', brief' if c.brief else ''} |" for c in changes]
        lines.append("")
    lines += [
        "## Items and what happened next",
        f"Place just before each item left the box, and {window:g} seconds later. "
        "This is what followed each use, not proof that the item caused it.",
        "",
        "| Used at | Item | Held | Place before | Place after | Changes in the window | Outcome |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in effects:
        held = "used at once" if e.item.quick else f"{e.item.held:.2f}s"
        moves = ", ".join(f"{c.before}→{c.after} at {format_time(c.time)}" for c in e.changes) or "none"
        lines.append(f"| {format_time(e.item.left_at)} | {e.item.name} | {held} | "
                     f"{e.place_before or '?'} | {e.place_after or '?'} | {moves} | {e.outcome} |")
    counts = {o: sum(e.outcome == o for e in effects) for o in ("gained", "lost", "held", "back to same")}
    lines += ["", f"After {len(effects)} item uses: " + ", ".join(f"{n} {o}" for o, n in counts.items() if n) + "."]
    return "\n".join(line for line in lines) + "\n"
