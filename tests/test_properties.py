"""Properties that hold for any input: geometry, detection probability, OSPA, stepping."""

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")

from hypothesis import assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from radarsim.physics.geometry import (  # noqa: E402
    azimuth_from_enu,
    enu_from_polar,
    heading_from_velocity,
    polar_from_enu,
    wrap_to_pi,
)
from radarsim.physics.metrics import calculate_pd_swerling  # noqa: E402
from radarsim.signal.waveforms import doppler_mismatch, phase_code  # noqa: E402
from radarsim.simulation.analysis import ospa_distance  # noqa: E402

angles = st.floats(-50.0, 50.0, allow_nan=False)
ranges = st.floats(1.0, 500e3)
points = st.lists(
    st.tuples(st.floats(-50e3, 50e3), st.floats(-50e3, 50e3)), min_size=0, max_size=6
)


# ------------------------------------------------------------------ geometry


@given(angles)
def test_wrapped_angle_is_the_same_direction_in_range(angle):
    wrapped = wrap_to_pi(angle)
    assert -np.pi < wrapped <= np.pi
    assert np.cos(wrapped) == pytest.approx(np.cos(angle), abs=1e-9)
    assert np.sin(wrapped) == pytest.approx(np.sin(angle), abs=1e-9)


@given(angles)
def test_wrapping_twice_changes_nothing(angle):
    once = wrap_to_pi(angle)
    assert wrap_to_pi(once) == once


@given(ranges, st.floats(-np.pi + 1e-6, np.pi), st.floats(-1.5, 1.5))
def test_polar_to_enu_and_back(range_m, azimuth, elevation):
    back_range, back_azimuth, back_elevation = polar_from_enu(enu_from_polar(range_m, azimuth, elevation))
    assert back_range == pytest.approx(range_m, rel=1e-9)
    assert back_elevation == pytest.approx(elevation, abs=1e-9)
    assert wrap_to_pi(back_azimuth - azimuth) == pytest.approx(0.0, abs=1e-7)


@given(st.floats(-1e5, 1e5), st.floats(-1e5, 1e5), st.floats(-2e4, 2e4))
def test_enu_to_polar_and_back(east, north, up):
    assume(np.hypot(east, north) > 1e-3)
    offset = np.array([east, north, up])
    np.testing.assert_allclose(enu_from_polar(*polar_from_enu(offset)), offset, atol=1e-6)


@given(st.floats(0.1, 1e3), st.floats(-np.pi + 1e-6, np.pi))
def test_azimuth_is_clockwise_from_north(speed, heading):
    velocity = np.array([speed * np.sin(heading), speed * np.cos(heading), 0.0])
    assert wrap_to_pi(heading_from_velocity(velocity) - heading) == pytest.approx(0.0, abs=1e-9)
    # A quarter turn clockwise from north is east.
    assert azimuth_from_enu(1.0, 0.0) == pytest.approx(np.pi / 2)


# ------------------------------------------------------- detection probability

cases = st.sampled_from([0, 1, 2, 3, 4])
pulses = st.sampled_from([1, 2, 4, 8, 16, 32])
false_alarm = st.sampled_from([1e-3, 1e-4, 1e-6, 1e-8])


@settings(max_examples=150, deadline=None)
@given(st.floats(-30.0, 40.0), false_alarm, cases, pulses)
def test_pd_lies_between_pfa_and_one(snr_db, pfa, case, n):
    pd = calculate_pd_swerling(snr_db, pfa, case, n)
    assert pfa * (1.0 - 1e-6) <= pd <= 1.0


@settings(max_examples=150, deadline=None)
@given(st.floats(-30.0, 39.0), st.floats(0.05, 6.0), false_alarm, cases, pulses)
def test_pd_does_not_fall_as_snr_rises(snr_db, step_db, pfa, case, n):
    low = calculate_pd_swerling(snr_db, pfa, case, n)
    high = calculate_pd_swerling(snr_db + step_db, pfa, case, n)
    assert high >= low - 1e-9


@settings(max_examples=100, deadline=None)
@given(st.floats(-10.0, 25.0), cases, pulses)
def test_pd_rises_with_the_false_alarm_rate_allowed(snr_db, case, n):
    strict = calculate_pd_swerling(snr_db, 1e-8, case, n)
    loose = calculate_pd_swerling(snr_db, 1e-4, case, n)
    assert loose >= strict - 1e-9


@settings(max_examples=100, deadline=None)
@given(st.floats(-10.0, 25.0), false_alarm, cases, st.sampled_from([1, 2, 4, 8, 16]))
def test_more_pulses_at_the_same_snr_do_not_lower_pd(snr_db, pfa, case, n):
    assert calculate_pd_swerling(snr_db, pfa, case, 2 * n) >= calculate_pd_swerling(snr_db, pfa, case, n) - 1e-9


# ------------------------------------------------------------------ waveforms


@given(st.sampled_from([("barker", 2), ("barker", 13), ("frank", 4), ("frank", 16), ("frank", 64)]))
def test_phase_codes_have_unit_chips_and_a_peak_of_their_length(code):
    family, length = code
    chips = phase_code(family, length)
    np.testing.assert_allclose(np.abs(chips), 1.0)
    correlation = np.abs(np.correlate(chips, chips, mode="full"))
    assert correlation.max() == pytest.approx(length)
    assert int(np.argmax(correlation)) == length - 1


@given(st.floats(-5e4, 5e4), st.floats(1e-7, 1e-4))
def test_doppler_mismatch_is_a_loss_and_even_in_doppler(doppler_hz, tau):
    value = float(doppler_mismatch(doppler_hz, tau))
    assert 0.0 <= value <= 1.0 + 1e-12
    assert value == pytest.approx(float(doppler_mismatch(-doppler_hz, tau)))


# ----------------------------------------------------------------------- OSPA


@given(points, points, st.floats(100.0, 5e3))
def test_ospa_is_symmetric_and_bounded(a, b, cutoff):
    forward = ospa_distance(a, b, cutoff_m=cutoff)
    assert forward == pytest.approx(ospa_distance(b, a, cutoff_m=cutoff))
    assert 0.0 <= forward <= cutoff * (1.0 + 1e-9)


@given(points)
def test_ospa_of_a_set_with_itself_is_zero(a):
    assert ospa_distance(a, a) == pytest.approx(0.0, abs=1e-6)


@given(points, st.permutations(range(6)))
def test_ospa_does_not_depend_on_the_order_of_the_points(a, order):
    shuffled = [a[i] for i in order if i < len(a)]
    reference = [(x + 120.0, y - 80.0) for x, y in a]
    assert ospa_distance(a, reference) == pytest.approx(ospa_distance(shuffled, reference))


@settings(max_examples=60)
@given(points, points, points, st.floats(100.0, 5e3))
def test_ospa_obeys_the_triangle_inequality(a, b, c, cutoff):
    direct = ospa_distance(a, c, cutoff_m=cutoff)
    by_way_of = ospa_distance(a, b, cutoff_m=cutoff) + ospa_distance(b, c, cutoff_m=cutoff)
    assert direct <= by_way_of + 1e-6
