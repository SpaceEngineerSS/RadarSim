"""
Analysis helpers built on the engine's own physics.

``coverage_curve`` evaluates the SNR and Pd of one dwell against range for a probe
target by running the same per-look chain the simulation uses (propagation,
clutter, pulse compression, CFAR loss, receiver limiting, Swerling Pd), so the
curve and the live picture can never disagree.
"""

import copy
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from radarsim.physics.rcs import SwerlingModel

from .engine import DetectionResult, SimulationEngine


@dataclass(frozen=True)
class CoverageCurve:
    range_m: np.ndarray
    snr_db: np.ndarray
    pd: np.ndarray
    range_pd50_m: Optional[float]
    range_pd90_m: Optional[float]


def _crossing(ranges: np.ndarray, pd: np.ndarray, level: float) -> Optional[float]:
    """Largest range at which Pd is still at least ``level``."""
    above = np.nonzero(pd >= level)[0]
    if above.size == 0:
        return None
    i = above[-1]
    if i + 1 >= len(ranges):
        return float(ranges[i])
    # Linear interpolation between the last point above and the first below
    r0, r1, p0, p1 = ranges[i], ranges[i + 1], pd[i], pd[i + 1]
    return float(r0 + (level - p0) * (r1 - r0) / (p1 - p0)) if p1 != p0 else float(r0)


# Engine attributes outside the constructor that shape a look.
PROCESSING_SETTINGS = (
    "mti_enabled",
    "mti_order",
    "multipath_enabled",
    "multipath_rms_height_m",
    "integration_mode",
    "binary_m",
    "clutter_weibull_shape",
    "clutter_k_shape",
    "clutter_alarms_enabled",
    "monopulse_enabled",
    "frequency_agility_enabled",
)


def probe_engine(engine: SimulationEngine) -> SimulationEngine:
    """Copy of ``engine``'s radar, environment and processing without targets."""
    probe = SimulationEngine(
        radar=copy.deepcopy(engine.radar),
        targets=[],
        dt=engine.dt,
        enable_atmospheric=engine.enable_atmospheric,
        probability_false_alarm=engine.probability_false_alarm,
        pulses_integrated=engine.pulses_integrated,
        atmospheric_temperature_c=engine.atmospheric_temperature_c,
        atmospheric_pressure_hpa=engine.atmospheric_pressure_hpa,
        water_vapor_density_g_m3=engine.water_vapor_density_g_m3,
        enable_clutter=engine.clutter_enabled,
        terrain_type=engine.terrain_type,
        sea_state=engine.sea_state,
        rain_rate_mm_hr=engine.rain_rate_mm_hr,
        receiver_full_scale_dbm=engine.receiver_full_scale_dbm,
        ground_model=engine.ground_model,
        land_gamma_db=engine.land_gamma_db,
        ground_relative_permittivity=engine.ground_relative_permittivity,
        ground_rms_height_m=engine.ground_rms_height_m,
        scan_gated_detection=engine.scan_gated_detection,
        rain_height_m=engine.rain_height_m,
        clutter_velocity_spread_mps=engine.clutter_velocity_spread_mps,
        clutter_sectors=list(engine.clutter_sectors),
        cfar=engine.cfar,
        earth_curvature=engine.earth_curvature,
    )
    for name in PROCESSING_SETTINGS:
        setattr(probe, name, getattr(engine, name))
    probe.enable_tracking = False
    return probe


def _probe_look(
    probe: SimulationEngine,
    ground_range_m: float,
    azimuth_deg: float,
    altitude_m: float,
    rcs_m2: float,
    swerling: int,
    radial_speed_mps: float,
    draw: bool,
) -> DetectionResult:
    """One dwell of ``probe`` on an inbound point target of the given mean RCS."""
    origin = probe.radar.position
    az = np.radians(azimuth_deg)
    direction = np.array([np.sin(az), np.cos(az), 0.0])
    if probe.radar.scan_rate_rad_s <= 0.0:
        probe.radar.antenna_azimuth = az  # a staring beam is taken to point at the probe
    position = np.array([origin[0], origin[1], altitude_m]) + ground_range_m * direction
    return probe.evaluate_look(
        position,
        -radial_speed_mps * direction,
        rcs_m2,
        SwerlingModel(swerling),
        target_id=1,
        jammers=[],
        draw=draw,
    )


def coverage_curve(
    probe: SimulationEngine,
    rcs_m2: float = 1.0,
    swerling: int = 1,
    altitude_m: float = 3000.0,
    azimuth_deg: float = 0.0,
    max_range_m: float = 200e3,
    points: int = 160,
    radial_speed_mps: float = 200.0,
) -> CoverageCurve:
    """
    SNR and Pd of one dwell against range for a probe target (no jamming).

    The probe flies towards the radar at ``radial_speed_mps``, which matters
    only with MTI on (the canceller response depends on it).
    """
    ranges = np.linspace(max_range_m / points, max_range_m, points)
    snr = np.empty(points)
    pd = np.empty(points)
    for index, ground_range in enumerate(ranges):
        result = _probe_look(
            probe, ground_range, azimuth_deg, altitude_m, rcs_m2, swerling, radial_speed_mps, False
        )
        snr[index] = result.snr_db
        pd[index] = result.pd
    return CoverageCurve(
        range_m=ranges,
        snr_db=snr,
        pd=pd,
        range_pd50_m=_crossing(ranges, pd, 0.5),
        range_pd90_m=_crossing(ranges, pd, 0.9),
    )


@dataclass(frozen=True)
class MonteCarloResult:
    range_m: np.ndarray
    pd_empirical: np.ndarray
    pd_low: np.ndarray  # 95% Wilson interval
    pd_high: np.ndarray
    pd_theory: np.ndarray
    looks_per_point: int


def wilson_interval(successes: np.ndarray, trials: int, z: float = 1.96):
    """Wilson score interval for a binomial proportion (Wilson 1927)."""
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return centre - half, centre + half


def monte_carlo_pd(
    probe: SimulationEngine,
    ranges_m: np.ndarray,
    looks_per_point: int = 200,
    rcs_m2: float = 1.0,
    swerling: int = 1,
    altitude_m: float = 3000.0,
    seed: int = 1,
    progress=None,
) -> MonteCarloResult:
    """Empirical detection probability from repeated independent looks."""
    probe.rng = np.random.default_rng(seed)
    empirical = np.empty(len(ranges_m))
    theory = np.empty(len(ranges_m))
    for index, ground_range in enumerate(ranges_m):
        hits = 0
        for _ in range(looks_per_point):
            result = _probe_look(probe, ground_range, 0.0, altitude_m, rcs_m2, swerling, 200.0, True)
            hits += int(result.is_detected)
        empirical[index] = hits / looks_per_point
        theory[index] = result.pd
        if progress is not None:
            progress(index + 1, len(ranges_m))
    low, high = wilson_interval(empirical * looks_per_point, looks_per_point)
    return MonteCarloResult(
        range_m=np.asarray(ranges_m, dtype=float),
        pd_empirical=empirical,
        pd_low=low,
        pd_high=high,
        pd_theory=theory,
        looks_per_point=looks_per_point,
    )


def ospa_distance(
    truth: Sequence[Sequence[float]],
    estimates: Sequence[Sequence[float]],
    cutoff_m: float = 2000.0,
    order: float = 2.0,
) -> float:
    """
    Optimal sub-pattern assignment distance between two sets of positions [m].

    The points of the smaller set are paired with points of the larger one so
    that the distances, each cut off at ``cutoff_m``, are smallest; every point
    left without a partner counts as one cutoff. One number therefore charges
    both the position error of the tracks and the targets missed or invented:

        d = ((sum_i min(d_i, c)^p + c^p |n - m|) / max(m, n))^(1/p)

    Reference:
        Schuhmacher, D., Vo, B.-T. & Vo, B.-N., "A Consistent Metric for
            Performance Evaluation of Multi-Object Filters", IEEE Trans. Signal
            Processing, Vol. 56, No. 8, 2008
    """
    if cutoff_m <= 0.0 or order < 1.0:
        raise ValueError("cutoff_m must be positive and order at least 1")
    if len(truth) == 0 and len(estimates) == 0:
        return 0.0
    if len(truth) == 0 or len(estimates) == 0:
        return float(cutoff_m)
    a = np.asarray(truth, dtype=float).reshape(len(truth), -1)
    b = np.asarray(estimates, dtype=float).reshape(len(estimates), -1)
    distances = np.minimum(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2), cutoff_m)
    rows, columns = linear_sum_assignment(distances**order)
    total = float(np.sum(distances[rows, columns] ** order))
    total += cutoff_m**order * abs(len(a) - len(b))
    return float((total / max(len(a), len(b))) ** (1.0 / order))


@dataclass(frozen=True)
class TrackingAccuracy:
    time_s: np.ndarray
    ospa_m: np.ndarray
    targets: np.ndarray  # targets present at each sample
    tracks: np.ndarray  # established tracks at each sample
    cutoff_m: float

    @property
    def mean_ospa_m(self) -> float:
        return float(np.mean(self.ospa_m)) if len(self.ospa_m) else float("nan")


def tracking_accuracy(
    engine: SimulationEngine,
    duration_s: float,
    cutoff_m: float = 2000.0,
    sample_period_s: Optional[float] = None,
    progress=None,
) -> TrackingAccuracy:
    """
    Run ``engine`` for ``duration_s`` and compare its established tracks with
    the targets in plan position, once every ``sample_period_s`` (by default
    once per antenna revolution). The engine is advanced: pass a fresh one.

    A target the radar cannot yet see is still a target, so the distance starts
    at the cutoff and falls as tracks are confirmed.
    """
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    period = sample_period_s
    if period is None:
        period = engine.radar.revisit_period_s or 1.0
    stride = max(1, int(round(period / engine.dt)))
    steps = int(round(duration_s / engine.dt))
    times, distances, n_targets, n_tracks = [], [], [], []
    for step in range(1, steps + 1):
        engine.step()
        if step % stride and step != steps:
            continue
        truth = [
            (float(target.position[0]), float(target.position[1]))
            for target in engine.targets
            if target.is_active(engine.current_time)
        ]
        tracks: Sequence[Tuple[float, float]] = [
            track.position for track in engine.track_manager.get_confirmed_tracks()
        ]
        times.append(engine.current_time)
        distances.append(ospa_distance(truth, tracks, cutoff_m))
        n_targets.append(len(truth))
        n_tracks.append(len(tracks))
        if progress is not None:
            progress(step, steps)
    return TrackingAccuracy(
        time_s=np.array(times),
        ospa_m=np.array(distances),
        targets=np.array(n_targets, dtype=int),
        tracks=np.array(n_tracks, dtype=int),
        cutoff_m=float(cutoff_m),
    )


@dataclass(frozen=True)
class TrackingAccuracyRuns:
    """OSPA distance over time across repeated runs of one scenario."""

    time_s: np.ndarray
    mean_ospa_m: np.ndarray
    low_ospa_m: np.ndarray  # 10th percentile of the runs at each time
    high_ospa_m: np.ndarray  # 90th percentile
    mean_tracks: np.ndarray  # established tracks, averaged over the runs
    targets: np.ndarray  # targets present (the same in every run)
    runs: int
    cutoff_m: float

    @property
    def mean_ospa_m_overall(self) -> float:
        return float(np.mean(self.mean_ospa_m)) if len(self.mean_ospa_m) else float("nan")


def tracking_accuracy_runs(
    engine: SimulationEngine,
    runs: int = 20,
    duration_s: float = 120.0,
    cutoff_m: float = 2000.0,
    seed: int = 1,
    progress=None,
) -> TrackingAccuracyRuns:
    """
    Repeat ``engine``'s scenario from t = 0 with the seeds ``seed``, ``seed`` + 1, ...
    and collect the OSPA distance between targets and established tracks at
    every antenna revolution. ``engine`` itself is copied, not advanced.
    """
    if runs < 1:
        raise ValueError("at least one run is needed")
    results = []
    for run in range(runs):
        trial = copy.deepcopy(engine)
        trial.seed = seed + run
        trial.reset()
        results.append(tracking_accuracy(trial, duration_s, cutoff_m))
        if progress is not None:
            progress(run + 1, runs)
    ospa = np.array([result.ospa_m for result in results])
    return TrackingAccuracyRuns(
        time_s=results[0].time_s,
        mean_ospa_m=ospa.mean(axis=0),
        low_ospa_m=np.percentile(ospa, 10.0, axis=0),
        high_ospa_m=np.percentile(ospa, 90.0, axis=0),
        mean_tracks=np.mean([result.tracks for result in results], axis=0),
        targets=results[0].targets,
        runs=int(runs),
        cutoff_m=float(cutoff_m),
    )
