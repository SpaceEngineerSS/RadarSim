"""
Label placement for the scopes.

Each label may sit in one of eight positions around its symbol. Labels are
placed in the order given (most important first); each takes the first
position that touches neither a symbol nor a label placed before it. The
position a label had last time is tried first, so labels do not jump about
while the objects move. Pure geometry in pixels, no Qt.
"""

from typing import List, Optional, Sequence, Tuple

Rect = Tuple[float, float, float, float]  # left, top, right, bottom (y grows downwards)

# Preference order used on charts: upper right first, then the other corners,
# then the sides.
POSITIONS = ("NE", "SE", "NW", "SW", "E", "W", "N", "S")


def label_rect(anchor: Tuple[float, float], size: Tuple[float, float], position: int, gap: float) -> Rect:
    """Rectangle of a label of ``size`` at one of the eight positions around ``anchor``."""
    x, y = anchor
    width, height = size
    name = POSITIONS[position]
    if "E" in name:
        left = x + gap
    elif "W" in name:
        left = x - gap - width
    else:
        left = x - width / 2.0
    if "N" in name:
        top = y - gap - height
    elif "S" in name:
        top = y + gap
    else:
        top = y - height / 2.0
    return (left, top, left + width, top + height)


def overlap_area(a: Rect, b: Rect) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return width * height if width > 0.0 and height > 0.0 else 0.0


def place_labels(
    anchors: Sequence[Tuple[float, float]],
    sizes: Sequence[Tuple[float, float]],
    previous: Optional[Sequence[Optional[int]]] = None,
    gap: float = 7.0,
    symbol_radius: float = 6.0,
    bounds: Optional[Rect] = None,
) -> List[Tuple[Rect, int]]:
    """
    Choose a position for every label.

    Returns, for each label, its rectangle and the index of the position in
    ``POSITIONS``. When all eight positions are taken the one that covers the
    least is used. ``bounds`` keeps labels inside the picture where possible.
    """
    symbols = [
        (x - symbol_radius, y - symbol_radius, x + symbol_radius, y + symbol_radius)
        for x, y in anchors
    ]
    count = min(len(anchors), len(sizes))
    rects: List[Optional[Rect]] = [None] * count
    chosen: List[int] = [0] * count
    costs: List[float] = [0.0] * count

    def settle(index: int, first: Optional[int]) -> None:
        order = list(range(len(POSITIONS)))
        if first is not None and 0 <= first < len(POSITIONS):
            order.remove(first)
            order.insert(0, first)
        best: Optional[Tuple[float, Rect, int]] = None
        for position in order:
            rect = label_rect(anchors[index], sizes[index], position, gap)
            cost = sum(
                overlap_area(rect, other)
                for k, other in enumerate(rects)
                if k != index and other is not None
            )
            cost += sum(overlap_area(rect, symbol) for k, symbol in enumerate(symbols) if k != index)
            if bounds is not None:
                inside = overlap_area(rect, bounds)
                cost += (rect[2] - rect[0]) * (rect[3] - rect[1]) - inside
            if best is None or cost < best[0] - 1e-9:
                best = (cost, rect, position)
            if cost <= 0.0:
                break
        assert best is not None
        costs[index], rects[index], chosen[index] = best

    for index in range(count):
        last = previous[index] if previous is not None and index < len(previous) else None
        settle(index, last)
    # A label placed early may be in the way of a later one: let those that
    # still overlap, and their neighbours, choose again with everything in view.
    for _ in range(3):
        if all(cost <= 0.0 for cost in costs):
            break
        for index in range(count - 1, -1, -1):
            settle(index, chosen[index])
    return [(rect, position) for rect, position in zip(rects, chosen) if rect is not None]


def guide_line(anchor: Tuple[float, float], rect: Rect, symbol_radius: float = 6.0):
    """
    Line from the edge of the symbol to the nearest point of the label, or
    None when the label already touches the symbol.
    """
    x, y = anchor
    near_x = min(max(x, rect[0]), rect[2])
    near_y = min(max(y, rect[1]), rect[3])
    dx, dy = near_x - x, near_y - y
    distance = (dx * dx + dy * dy) ** 0.5
    if distance <= symbol_radius + 3.0:
        return None
    scale = symbol_radius / distance
    return (x + dx * scale, y + dy * scale, near_x, near_y)
