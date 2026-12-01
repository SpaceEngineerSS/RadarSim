"""Label placement: no overlaps while room is left, and no jumping about."""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from radarsim.ui.views.declutter import (  # noqa: E402
    POSITIONS,
    guide_line,
    label_rect,
    overlap_area,
    place_labels,
)

SIZE = (60.0, 14.0)


def _overlaps(result):
    rects = [rect for rect, _ in result]
    return sum(overlap_area(a, b) for i, a in enumerate(rects) for b in rects[i + 1 :])


def test_a_lone_label_goes_to_the_upper_right():
    ((rect, position),) = place_labels([(100.0, 100.0)], [SIZE])
    assert POSITIONS[position] == "NE"
    assert rect[0] > 100.0 and rect[3] < 100.0


def test_eight_positions_surround_the_symbol_without_covering_it():
    for position in range(len(POSITIONS)):
        rect = label_rect((0.0, 0.0), SIZE, position, gap=7.0)
        assert overlap_area(rect, (-6.0, -6.0, 6.0, 6.0)) == 0.0
        assert rect[2] - rect[0] == SIZE[0] and rect[3] - rect[1] == SIZE[1]


def test_neighbours_that_would_collide_are_moved_apart():
    anchors = [(100.0, 100.0), (130.0, 104.0), (118.0, 92.0), (104.0, 116.0)]
    naive = [(label_rect(a, SIZE, 0, 7.0), 0) for a in anchors]
    assert _overlaps(naive) > 0.0
    result = place_labels(anchors, [SIZE] * 4)
    assert _overlaps(result) == 0.0
    symbols = [(x - 6, y - 6, x + 6, y + 6) for x, y in anchors]
    assert all(overlap_area(rect, s) == 0.0 for rect, _ in result for s in symbols)


def test_random_scenes_of_twenty_labels_have_no_overlap():
    rng = np.random.default_rng(4)
    for _ in range(20):
        anchors = [tuple(p) for p in rng.uniform(0.0, 900.0, (20, 2))]
        result = place_labels(anchors, [SIZE] * 20)
        assert _overlaps(result) == 0.0


def test_a_label_keeps_its_place_while_it_is_free():
    anchors = [(100.0, 100.0), (300.0, 300.0)]
    result = place_labels(anchors, [SIZE] * 2, previous=[POSITIONS.index("SW"), None])
    assert POSITIONS[result[0][1]] == "SW" and POSITIONS[result[1][1]] == "NE"
    # ... and gives it up when another label has taken the spot.
    crowded = [(100.0, 100.0), (150.0, 88.0)]
    first = place_labels(crowded, [SIZE] * 2)
    again = place_labels(crowded, [SIZE] * 2, previous=[None, first[0][1]])
    assert _overlaps(again) == 0.0


def test_labels_stay_inside_the_picture_when_they_can():
    bounds = (0.0, 0.0, 400.0, 300.0)
    ((rect, position),) = place_labels([(390.0, 8.0)], [SIZE], bounds=bounds)
    assert POSITIONS[position] == "SW"
    assert overlap_area(rect, bounds) == SIZE[0] * SIZE[1]


def test_more_labels_than_room_still_returns_a_place_for_each():
    anchors = [(100.0 + i, 100.0) for i in range(12)]
    result = place_labels(anchors, [SIZE] * 12)
    assert len(result) == 12


def test_guide_line_joins_symbol_and_label_only_when_they_are_apart():
    near = label_rect((0.0, 0.0), SIZE, 0, gap=2.0)
    assert guide_line((0.0, 0.0), near) is None
    far = (40.0, -60.0, 100.0, -46.0)
    x0, y0, x1, y1 = guide_line((0.0, 0.0), far)
    assert (x1, y1) == (40.0, -46.0)
    assert np.hypot(x0, y0) == pytest.approx(6.0)
