"""Extended Kalman update on range and azimuth."""

import numpy as np
import pytest

from radarsim.tracking.ekf import ExtendedKalmanFilter, polar_jacobian, polar_measurement
from radarsim.tracking.kalman import KalmanState, LinearKalmanFilter
from radarsim.tracking.measurement import converted_measurement


def state(x, y, vx=0.0, vy=0.0, sigma_pos=300.0, sigma_vel=50.0):
    return KalmanState(
        x=np.array([x, y, vx, vy], dtype=float),
        P=np.diag([sigma_pos**2, sigma_pos**2, sigma_vel**2, sigma_vel**2]),
    )


def test_measurement_is_range_and_azimuth_clockwise_from_north():
    assert polar_measurement(np.array([0.0, 10e3, 0.0, 0.0])) == pytest.approx([10e3, 0.0])
    assert polar_measurement(np.array([10e3, 0.0, 0.0, 0.0])) == pytest.approx([10e3, np.pi / 2])
    assert polar_measurement(np.array([-3e3, -4e3, 0.0, 0.0])) == pytest.approx([5e3, np.arctan2(-3.0, -4.0)])
    # From a radar that is not at the origin.
    assert polar_measurement(np.array([7e3, 4e3, 0.0, 0.0]), (4e3, 0.0)) == pytest.approx([5e3, np.arctan2(3.0, 4.0)])


@pytest.mark.parametrize(
    "x", [(10e3, 5e3, 100.0, -50.0), (-20e3, 8e3, 0.0, 200.0), (500.0, -300.0, 10.0, 10.0), (1e3, 80e3, -250.0, 0.0)]
)
@pytest.mark.parametrize("sensor", [(0.0, 0.0), (3e3, -2e3)])
def test_jacobian_matches_finite_differences(x, sensor):
    x = np.array(x)
    numeric = np.zeros((2, 4))
    for i in range(4):
        step = np.zeros(4)
        step[i] = 1e-3
        numeric[:, i] = (polar_measurement(x + step, sensor) - polar_measurement(x - step, sensor)) / 2e-3
    np.testing.assert_allclose(polar_jacobian(x, sensor), numeric, rtol=1e-6, atol=1e-10)
    assert np.all(polar_jacobian(x, sensor)[:, 2:] == 0.0)


def test_a_track_on_the_radar_does_not_divide_by_zero():
    assert np.all(np.isfinite(polar_jacobian(np.zeros(4))))
    assert polar_measurement(np.zeros(4))[0] > 0.0


def test_a_measurement_equal_to_the_prediction_leaves_the_state_and_shrinks_the_covariance():
    before = state(12e3, 30e3, 100.0, -200.0)
    rng, az = polar_measurement(before.x)
    after = ExtendedKalmanFilter().update(before, rng, az, 30.0, 0.003)
    np.testing.assert_allclose(after.x, before.x, atol=1e-9)
    assert np.all(np.diag(after.P)[:2] < np.diag(before.P)[:2])
    np.testing.assert_allclose(after.P, after.P.T)
    assert np.all(np.linalg.eigvalsh(after.P) > 0.0)


def test_the_update_knows_range_better_than_cross_range():
    """Due North of the radar range is the North error, azimuth the East error."""
    before = state(0.0, 100e3, sigma_pos=2000.0)
    after = ExtendedKalmanFilter().update(before, 100e3, 0.0, 30.0, 0.005)
    east_sigma, north_sigma = np.sqrt(np.diag(after.P)[:2])
    assert north_sigma == pytest.approx(30.0, rel=0.01)
    assert east_sigma == pytest.approx(100e3 * 0.005, rel=0.04)  # 500 m against a 2 km prior


def test_the_residual_takes_the_short_way_across_south():
    """A track just West of South and a plot just East of it are 0.02 rad apart, not 2 pi."""
    before = state(-100.0, -10e3, sigma_pos=500.0)
    after = ExtendedKalmanFilter().update(before, 10e3, np.pi - 0.01, 30.0, 0.002)
    assert -100.0 < after.x[0] < 110.0
    assert after.x[1] == pytest.approx(-10e3, abs=60.0)


def test_agrees_with_the_linear_filter_where_the_conversion_is_nearly_linear():
    """Short range and a fine beam: the converted measurement is as good as the polar one."""
    before = state(4e3, 3e3, 50.0, 20.0, sigma_pos=200.0)
    truth_range, truth_az = 5.05e3, np.arctan2(4.02e3, 3.05e3)
    sigma_r, sigma_az = 20.0, 0.001
    extended = ExtendedKalmanFilter().update(before, truth_range, truth_az, sigma_r, sigma_az)
    x, y, covariance = converted_measurement(truth_range, truth_az, sigma_r, sigma_az)
    linear = LinearKalmanFilter(process_noise=1.0, measurement_noise=20.0).update(before, (x, y), covariance)
    np.testing.assert_allclose(extended.x, linear.x, atol=0.5)
    np.testing.assert_allclose(extended.P, linear.P, rtol=0.02, atol=5.0)


def test_a_radar_elsewhere_gives_the_same_update_as_moving_the_scene():
    sensor = (20e3, -5e3)
    before = state(30e3, 40e3, 100.0, 0.0)
    moved = KalmanState(x=before.x - np.array([*sensor, 0.0, 0.0]), P=before.P.copy())
    here = ExtendedKalmanFilter().update(before, 46e3, 0.21, 40.0, 0.004, sensor_xy=sensor)
    there = ExtendedKalmanFilter().update(moved, 46e3, 0.21, 40.0, 0.004)
    np.testing.assert_allclose(here.x - np.array([*sensor, 0.0, 0.0]), there.x, atol=1e-6)
    np.testing.assert_allclose(here.P, there.P, atol=1e-6)


def test_estimation_error_is_consistent_with_the_covariance_over_many_runs():
    """
    A straight flight at 60 km seen every 5 s for 20 scans, 300 runs: the mean
    normalised position error squared at the end is that of a chi-square with
    two degrees of freedom, 2, within its sampling error.
    """
    rng = np.random.default_rng(11)
    predictor = LinearKalmanFilter(process_noise=0.5, measurement_noise=50.0)
    ekf = ExtendedKalmanFilter()
    sigma_r, sigma_az = 30.0, 0.004
    nees = []
    for _ in range(300):
        truth = np.array([20e3, 60e3, -80.0, -120.0])
        first = polar_measurement(truth) + rng.normal(0.0, [sigma_r, sigma_az])
        x0, y0, covariance = converted_measurement(first[0], first[1], sigma_r, sigma_az)
        estimate = KalmanState(
            x=np.array([x0, y0, 0.0, 0.0]),
            P=np.block([[covariance, np.zeros((2, 2))], [np.zeros((2, 2)), np.eye(2) * 300.0**2]]),
        )
        for _scan in range(20):
            truth = truth + np.array([truth[2], truth[3], 0.0, 0.0]) * 5.0
            estimate = predictor.predict(estimate, 5.0)
            z = polar_measurement(truth) + rng.normal(0.0, [sigma_r, sigma_az])
            estimate = ekf.update(estimate, z[0], z[1], sigma_r, sigma_az)
        error = estimate.x[:2] - truth[:2]
        nees.append(float(error @ np.linalg.inv(estimate.P[:2, :2]) @ error))
    # Mean of 300 chi-square(2) values: 2 with a standard error of 2 / sqrt(300) = 0.115.
    assert np.mean(nees) == pytest.approx(2.0, abs=0.4)
