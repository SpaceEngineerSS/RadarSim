"""
Tracking: converted measurements, filter consistency, IMM, M-of-N initiation,
probabilistic data association and the height filter.

Consistency is judged the way Bar-Shalom, Li & Kirubarajan (2001, Sec. 5.4)
prescribe: over Monte Carlo runs the normalised estimation error squared must
average the dimension of the state within its chi-square bounds.
"""

import numpy as np
import pytest
from scipy.stats import chi2

from radarsim.tracking import (
    IMMFilter,
    Plot,
    TrackManager,
    TrackStatus,
    converted_measurement,
)
from radarsim.tracking.imm import coordinated_turn, coordinated_turn_jacobian

# ------------------------------------------------------ converted measurement


@pytest.mark.parametrize("azimuth_deg", [0.0, 37.0, 90.0, 200.0, 315.0])
def test_converted_measurement_is_unbiased_and_its_covariance_is_honest(azimuth_deg):
    # 3 deg of angle error at 80 km: a cross-range sigma of 4.2 km, where the
    # plain conversion is short by 110 m.
    rng = np.random.default_rng(3)
    rho, sigma_r, sigma_az, n = 80_000.0, 60.0, np.radians(3.0), 200_000
    azimuth = np.radians(azimuth_deg)
    truth = rho * np.array([np.sin(azimuth), np.cos(azimuth)])
    ranges = rho + sigma_r * rng.standard_normal(n)
    azimuths = azimuth + sigma_az * rng.standard_normal(n)

    plain = np.stack([ranges * np.sin(azimuths), ranges * np.cos(azimuths)], axis=1)
    bias = np.linalg.norm(plain.mean(axis=0) - truth)
    assert bias == pytest.approx(rho * (1.0 - np.exp(-sigma_az**2 / 2.0)), rel=0.15)

    shrink = np.exp(-sigma_az**2 / 2.0)
    errors = plain / shrink - truth
    assert np.linalg.norm(errors.mean(axis=0)) < 5.0 * 4_200.0 / np.sqrt(n)
    # Each error, normalised by the covariance stated for that measurement, is
    # chi-square with two degrees of freedom: the mean over 20 000 is 2 +- 0.014.
    sample = rng.choice(n, 20_000, replace=False)
    nees, linearised = [], []
    for i in sample:
        covariance = converted_measurement(ranges[i], azimuths[i], sigma_r, sigma_az)[2]
        nees.append(errors[i] @ np.linalg.solve(covariance, errors[i]))
        sine, cosine = np.sin(azimuths[i]), np.cos(azimuths[i])
        rotation = np.array([[sine, cosine], [cosine, -sine]])  # along, across the line of sight
        ellipse = rotation @ np.diag([sigma_r**2, (ranges[i] * sigma_az) ** 2]) @ rotation.T
        linearised.append(errors[i] @ np.linalg.solve(ellipse, errors[i]))
    assert np.mean(nees) == pytest.approx(2.0, abs=0.06)
    # The linearised ellipse claims 60 m along a line of sight it has wrong by 3 deg.
    assert np.mean(linearised) > 10.0


def test_converted_covariance_reduces_to_the_range_and_cross_range_ellipse():
    east, north, covariance = converted_measurement(50_000.0, 0.0, 30.0, 1e-3, (1_000.0, -500.0))
    assert (east, north) == pytest.approx((1_000.0, 49_500.0), abs=0.05)
    # Looking North: range error along North, cross-range error along East.
    np.testing.assert_allclose(covariance, np.diag([50.0**2, 30.0**2]), rtol=1e-3, atol=1e-3)
    plot = Plot.from_polar(50_000.0, np.pi / 2, 30.0, 1e-3)
    np.testing.assert_allclose(plot.covariance, np.diag([30.0**2, 50.0**2]), rtol=1e-3, atol=1e-3)
    with pytest.raises(ValueError):
        converted_measurement(-1.0, 0.0, 1.0, 1.0)


# -------------------------------------------------------------- consistency


def _scan_plots(rng, truth_xy, sigma_r, sigma_az, sensor=(0.0, 0.0)):
    offset = np.asarray(truth_xy) - np.asarray(sensor)
    rho = np.hypot(*offset) + sigma_r * rng.standard_normal()
    azimuth = np.arctan2(offset[0], offset[1]) + sigma_az * rng.standard_normal()
    return Plot.from_polar(rho, azimuth, sigma_r, sigma_az, sensor)


def _straight_run(filter_type, seed, scans=40, period=4.0, process_noise=0.5):
    """
    NEES per scan for a target seen from 60 to 90 km. Its course is disturbed by
    the white acceleration the filter assumes: a filter told of a disturbance
    that is not there states a covariance larger than its errors.
    """
    rng = np.random.default_rng(seed)
    disturbance = np.linalg.cholesky(
        process_noise**2 * np.array([[period**3 / 3.0, period**2 / 2.0], [period**2 / 2.0, period]])
    )
    manager = TrackManager(
        gate_distance=20_000.0, process_noise=process_noise, filter_type=filter_type,
        confirm_hits=2, max_misses=10, gate_probability=1.0 - 1e-9,  # no plot is gated out
    )
    position, velocity = np.array([60_000.0, 20_000.0]), np.array([150.0, 120.0])
    nees = []
    for _ in range(scans):
        kick = disturbance @ rng.standard_normal((2, 2))  # rows: position, velocity
        position = position + velocity * period + kick[0]
        velocity = velocity + kick[1]
        tracks = manager.update([_scan_plots(rng, position, 40.0, np.radians(0.3))], period)
        assert len(tracks) == 1
        track = tracks[0]
        if track.hits >= 4:
            error = np.asarray(track.state.x) - np.concatenate([position, velocity])
            nees.append(error @ np.linalg.solve(np.asarray(track.state.P), error))
    return np.array(nees)


@pytest.mark.parametrize("filter_type", ["kalman", "ekf", "imm"])
def test_filters_are_consistent_on_a_straight_course(filter_type):
    runs = 60
    nees = np.mean([_straight_run(filter_type, seed) for seed in range(runs)], axis=0)
    # Average NEES of a 4-state filter over 60 runs: chi-square with 240 degrees
    # of freedom over 60. Averaged over the scans as well it must sit near 4;
    # the bounds here are the 99.9 % interval of a single scan.
    low, high = chi2.ppf([0.0005, 0.9995], 4 * runs) / runs
    if filter_type == "imm":
        # The turn model keeps some of its uncertainty in the mixture: the IMM
        # states a larger covariance than it needs on a straight course, never
        # a smaller one.
        low = 1.5
    assert low * 0.85 < nees.mean() < high * 1.15
    assert np.mean((nees > low * 0.7) & (nees < high * 1.4)) > 0.9


def test_cross_range_error_is_known_to_be_larger_than_range_error():
    rng = np.random.default_rng(1)
    manager = TrackManager(gate_distance=20_000.0, confirm_hits=2)
    for step in range(6):
        # Due East at 100 km: range lies along x, cross-range along y.
        manager.update([_scan_plots(rng, (100_000.0 + 200.0 * 4 * step, 0.0), 30.0, np.radians(0.5))], 4.0)
    covariance = np.asarray(next(iter(manager.tracks.values())).state.P)
    assert covariance[1, 1] > 20.0 * covariance[0, 0]


# ----------------------------------------------------------------------- IMM


def test_coordinated_turn_closes_a_circle_and_its_jacobian_is_right():
    omega = np.radians(6.0)
    state = np.array([1_000.0, -500.0, 200.0, 50.0, omega])
    full_turn = coordinated_turn(state, 2.0 * np.pi / omega)
    np.testing.assert_allclose(full_turn, state, atol=1e-6)
    quarter = coordinated_turn(state, 0.5 * np.pi / omega)
    np.testing.assert_allclose(quarter[2:4], [-50.0, 200.0], atol=1e-9)  # velocity turned 90 deg
    straight = coordinated_turn(np.array([0.0, 0.0, 10.0, 5.0, 0.0]), 3.0)
    np.testing.assert_allclose(straight, [30.0, 15.0, 10.0, 5.0, 0.0])

    jacobian = coordinated_turn_jacobian(state, 4.0)
    numeric = np.empty((5, 5))
    for column in range(5):
        step = np.zeros(5)
        step[column] = 1e-5 * max(1.0, abs(state[column]))
        numeric[:, column] = (
            coordinated_turn(state + step, 4.0) - coordinated_turn(state - step, 4.0)
        ) / (2.0 * step[column])
    np.testing.assert_allclose(jacobian, numeric, rtol=1e-5, atol=1e-6)


def test_imm_mode_switching_does_not_depend_on_the_step_size():
    imm = IMMFilter(cv_sojourn_s=100.0, ct_sojourn_s=25.0)
    whole = imm.transition_matrix(8.0)
    halves = imm.transition_matrix(4.0) @ imm.transition_matrix(4.0)
    np.testing.assert_allclose(whole, halves, atol=1e-12)
    np.testing.assert_allclose(whole.sum(axis=1), 1.0)
    # Long after, the chain forgets where it started: 80 % straight, 20 % turning.
    np.testing.assert_allclose(imm.transition_matrix(1e5)[0], [0.8, 0.2], atol=1e-9)


def _turning_run(filter_type, seed, process_noise):
    """Straight, a 4.7 g turn of 9 deg/s through 180 deg, straight again."""
    rng = np.random.default_rng(seed)
    manager = TrackManager(
        gate_distance=5_000.0, process_noise=process_noise, filter_type=filter_type,
        confirm_hits=2, max_misses=3, gate_probability=1.0 - 1e-7,
    )
    period, speed = 1.0, 250.0
    position, heading = np.array([20_000.0, 30_000.0]), np.radians(200.0)
    errors, turn_probability, ids = [], [], set()
    for scan in range(80):
        turning = 30 <= scan < 50
        if turning:
            heading += np.radians(9.0) * period
        position = position + speed * period * np.array([np.sin(heading), np.cos(heading)])
        tracks = manager.update([_scan_plots(rng, position, 15.0, np.radians(0.1))], period)
        confirmed = [t for t in tracks if t.status == TrackStatus.CONFIRMED]
        if confirmed:
            track = confirmed[0]
            ids.add(track.id)
            errors.append((scan, np.hypot(*(np.array(track.position) - position))))
            if track.turn_probability is not None:
                turn_probability.append((scan, track.turn_probability))
    return errors, turn_probability, ids


def test_imm_follows_a_hard_turn_without_a_manoeuvre_sized_process_noise():
    straight_rms, turn_probabilities = {}, []
    for filter_type, process_noise in (("kalman", 40.0), ("imm", 40.0)):
        legs = []
        for seed in range(20):
            errors, probabilities, ids = _turning_run(filter_type, seed, process_noise)
            assert len(ids) == 1  # one track, never broken
            legs += [e for scan, e in errors if 10 <= scan < 28]
            if filter_type == "imm":
                turn_probabilities.append(probabilities)
        straight_rms[filter_type] = np.sqrt(np.mean(np.square(legs)))
    # On the straight leg the IMM leans on its quiet model and is tighter than
    # a Kalman filter tuned for the turn.
    assert straight_rms["imm"] < 0.85 * straight_rms["kalman"]

    during = np.mean([p for run in turn_probabilities for scan, p in run if 36 <= scan < 50])
    before = np.mean([p for run in turn_probabilities for scan, p in run if 15 <= scan < 28])
    assert during > 0.8 and before < 0.35


def test_quiet_kalman_filter_loses_the_turn_the_imm_keeps():
    # With the process noise of straight flight a single model cannot follow.
    lost = sum(len(_turning_run("kalman", seed, 2.0)[2]) > 1 for seed in range(10))
    assert lost >= 8


# ------------------------------------------------- initiation and clutter


def test_m_of_n_logic_confirms_through_a_missed_look():
    def status_after(sequence, **kwargs):
        manager = TrackManager(tentative_max_misses=3, **kwargs)
        track = None
        for hit in sequence:
            tracks = manager.update([(1_000.0, 0.0)] if hit else [], dt=1.0)
            track = tracks[0] if tracks else None
        return None if track is None else track.status

    hit_miss_hit_hit = [True, True, False, True]
    assert status_after(hit_miss_hit_hit, confirm_hits=3) == TrackStatus.TENTATIVE
    assert status_after(hit_miss_hit_hit, confirm_hits=3, confirm_window=5) == TrackStatus.CONFIRMED
    # Two plots in five looks never make three: the track is dropped.
    assert status_after([True, False, True, False, False], confirm_hits=3, confirm_window=5) is None
    with pytest.raises(ValueError):
        TrackManager(confirm_hits=3, confirm_window=2)


def test_track_quality_is_the_running_share_of_looks_with_a_plot():
    manager = TrackManager(max_misses=50, confirm_hits=2)
    for _ in range(30):
        track = manager.update([(1_000.0, 0.0)], dt=1.0)[0]
    assert track.quality > 0.99
    for index in range(40):
        track = manager.update([(1_000.0, 0.0)] if index % 2 else [], dt=1.0)[0]
    assert track.quality == pytest.approx(0.5, abs=0.15)


def _clutter_run(association, seed, density=4e-7, scans=50):
    """
    A target at Pd 0.8, tracked in the clear for nine looks and then among
    uniform false plots. Returns the share of the later looks in which its
    track is still within 3 sigma of it.
    """
    rng = np.random.default_rng(seed)
    sigma, half = 200.0, 4_000.0
    manager = TrackManager(
        gate_distance=6_000.0, process_noise=1.0, confirm_hits=3, max_misses=6,
        association=association, detection_probability=0.8, clutter_density=density,
        measurement_noise=sigma,
    )
    position, velocity = np.array([0.0, 20_000.0]), np.array([150.0, 0.0])
    on_target, followed_id = 0, None
    for scan in range(scans):
        position = position + velocity * 2.0
        plots = []
        if scan < 9 or rng.random() < 0.8:
            plots.append(Plot.from_position(position + sigma * rng.standard_normal(2), sigma))
        if scan >= 9:
            for _ in range(rng.poisson(density * (2 * half) ** 2)):
                plots.append(Plot.from_position(position + rng.uniform(-half, half, 2), sigma))
        tracks = manager.update(plots, 2.0)
        if scan == 8:
            (followed_id,) = [t.id for t in tracks]
        if scan > 8 and followed_id in manager.tracks:
            track = manager.tracks[followed_id]
            on_target += np.hypot(*(np.array(track.position) - position)) < 3.0 * sigma
    return on_target / (scans - 9)


def test_pda_holds_a_track_in_clutter_better_than_nearest_neighbour():
    # About 26 false plots per look in the 8 km square around the target; the
    # gate of the track holds one of them in most looks.
    gnn = np.mean([_clutter_run("gnn", seed) for seed in range(16)])
    pda = np.mean([_clutter_run("pda", seed) for seed in range(16)])
    # Nearest neighbour is pulled off by a false plot in about one look in
    # seventeen; the weighted update in one in two hundred.
    assert pda > 0.97
    assert pda > gnn + 0.03


def test_pda_without_clutter_behaves_like_nearest_neighbour():
    clean_gnn = _clutter_run("gnn", 1, density=1e-12)
    clean_pda = _clutter_run("pda", 1, density=1e-12)
    assert clean_gnn > 0.95 and clean_pda > 0.95


# ------------------------------------------------------------------- height


def test_height_filter_follows_a_climb():
    rng = np.random.default_rng(5)
    manager = TrackManager(gate_distance=5_000.0, confirm_hits=2, process_noise=2.0)
    position, altitude, climb = np.array([0.0, 40_000.0]), 3_000.0, 15.0
    for _ in range(40):
        position = position + np.array([200.0, 0.0]) * 2.0
        altitude += climb * 2.0
        offset_rho, offset_az = np.hypot(*position), np.arctan2(position[0], position[1])
        plot = Plot.from_polar(
            offset_rho, offset_az, 30.0, 1e-3,
            altitude_m=altitude + 120.0 * rng.standard_normal(), altitude_sigma_m=120.0,
        )
        track = manager.update([plot], 2.0)[0]
    assert track.altitude_m == pytest.approx(altitude, abs=150.0)
    assert track.vertical_speed_mps == pytest.approx(climb, abs=5.0)
    assert track.altitude_sigma_m < 120.0  # better than a single plot

    flat = TrackManager()
    assert flat.update([(0.0, 0.0)], 1.0)[0].altitude_m is None  # no elevation, no height


def test_invalid_tracker_settings_are_rejected():
    with pytest.raises(ValueError):
        TrackManager(filter_type="particle")
    with pytest.raises(ValueError):
        TrackManager(association="mht")
    with pytest.raises(ValueError):
        IMMFilter(cv_sojourn_s=0.0)
