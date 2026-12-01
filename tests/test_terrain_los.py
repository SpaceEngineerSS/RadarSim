"""Line of sight over the mountain-ambush terrain and the 4/3-Earth radar horizon."""

import numpy as np
import pytest

from radarsim.physics.terrain import create_ambush_terrain, create_flat_terrain

HIGH_TARGET = np.array([50_000.0, 60_000.0, 10_000.0])  # above the ridge peak
LOW_TARGET = np.array([60_000.0, 70_000.0, 500.0])  # behind the ridge, 500 m up


@pytest.fixture
def ambush():
    return create_ambush_terrain()


@pytest.fixture
def radar_on_ground(ambush):
    """Radar mast 20 m above the local ground at the origin."""
    return np.array([0.0, 0.0, ambush.get_elevation(0.0, 0.0) + 20.0])


def test_target_at_10_km_altitude_is_seen_over_the_ridge(ambush, radar_on_ground):
    visible, block_range, block_position = ambush.check_line_of_sight(radar_on_ground, HIGH_TARGET)
    assert visible is True
    assert block_range is None and block_position is None


def test_target_at_500_m_behind_the_ridge_is_masked(ambush, radar_on_ground):
    visible, block_range, block_position = ambush.check_line_of_sight(radar_on_ground, LOW_TARGET)
    assert visible is False
    assert 0.0 < block_range < np.linalg.norm(LOW_TARGET - radar_on_ground)
    assert block_position is not None


def test_flat_terrain_does_not_mask_the_same_low_target():
    # Both ends are inside the 4/3-Earth horizon (about 133 km for 100 m and 500 m).
    visible, _, _ = create_flat_terrain().check_line_of_sight(np.array([0.0, 0.0, 100.0]), LOW_TARGET)
    assert visible is True


def test_radar_horizon_for_two_100_m_heights_uses_four_thirds_earth():
    # d = sqrt(2 k Re h1) + sqrt(2 k Re h2), k = 4/3 (Skolnik 2008)
    effective_radius = 4.0 / 3.0 * 6_371_000.0
    expected = 2.0 * np.sqrt(2.0 * effective_radius * 100.0)  # about 82.4 km
    assert create_flat_terrain().get_horizon_range(100.0, 100.0) == pytest.approx(expected, rel=1e-12)
