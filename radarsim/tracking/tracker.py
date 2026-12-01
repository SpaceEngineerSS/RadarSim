"""
Track manager for multi-target tracking.

Plots are associated with tracks by a global nearest-neighbour assignment or,
for established tracks in clutter, by probabilistic data association; tracks
are filtered by a Kalman filter on converted measurements, an extended Kalman
filter on the polar measurement, or an interacting multiple model filter.
Initiation is M-of-N.

Track lifecycle:
    TENTATIVE -> CONFIRMED -> COASTING -> DELETED

References:
    Blackman, S.S., "Multiple-Target Tracking with Radar Applications", 1986
    Bar-Shalom, Y., Li, X.R. & Kirubarajan, T., "Estimation with Applications to
        Tracking and Navigation", 2001
    Bar-Shalom, Y., Daum, F. & Huang, J., "The Probabilistic Data Association
        Filter", IEEE Control Systems Magazine, Vol. 29, No. 6, 2009
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from radarsim.physics.geometry import heading_from_velocity

from .ekf import ExtendedKalmanFilter
from .imm import IMMFilter, IMMState
from .kalman import KalmanState, LinearKalmanFilter
from .measurement import Plot

# Predicate telling whether a track position (x, y) was inside the radar's
# coverage during the current update (e.g. swept by the beam this step).
CoveragePredicate = Callable[[Tuple[float, float]], bool]

FILTER_TYPES = ("kalman", "ekf", "imm")
ASSOCIATION_TYPES = ("gnn", "pda")

# Weight of the latest look in the running hit ratio reported as track quality.
QUALITY_GAIN = 0.25

# Vertical speed a new altitude estimate allows for, 1 sigma [m/s].
INITIAL_VERTICAL_SPEED_SIGMA_MPS = 100.0

Detection = Union[Tuple[float, float], Plot]
FilterState = Union[KalmanState, IMMState]


class TrackStatus(Enum):
    """Track lifecycle states."""

    TENTATIVE = "tentative"  # New track, needs confirmation
    CONFIRMED = "confirmed"  # Established track
    COASTING = "coasting"  # No measurements, predicting only
    DELETED = "deleted"  # Marked for removal


@dataclass
class Track:
    """
    Single target track.

    Attributes:
        id: Unique track identifier
        state: Filter state; ``state.x`` is [x, y, vx, vy] and ``state.P`` its covariance
        status: Track lifecycle status
        hits: Number of associated plots
        misses: Consecutive looks without a plot
        quality: Running share of looks that produced a plot, 0 to 1
        altitude_m, vertical_speed_mps: Height estimate, when the radar measures elevation
        history: Position history for trail display
    """

    id: int
    state: Any  # KalmanState or IMMState
    status: TrackStatus = TrackStatus.TENTATIVE
    hits: int = 1
    consecutive_hits: int = 1
    misses: int = 0
    creation_time: float = 0.0
    last_update: float = 0.0
    current_time: float = 0.0
    history: List[Tuple[float, float]] = field(default_factory=list)
    # Last associated plot, used for two-point velocity initiation.
    last_measurement: Optional[Tuple[float, float]] = None
    last_covariance: Optional[np.ndarray] = field(default=None, repr=False)
    # Outcome of the latest looks at the track, newest last (M-of-N logic).
    recent: Deque[bool] = field(default_factory=deque, repr=False)
    quality: float = 0.5

    altitude_m: Optional[float] = None
    vertical_speed_mps: float = 0.0
    altitude_covariance: Optional[np.ndarray] = field(default=None, repr=False)
    altitude_time: float = 0.0

    # Optional classification metadata supplied by a caller.
    classification: str = "Unknown"
    confidence: float = 0.0

    @property
    def position(self) -> Tuple[float, float]:
        """Get current position (x, y) in meters."""
        x = self.state.x
        return (float(x[0]), float(x[1]))

    @property
    def velocity(self) -> Tuple[float, float]:
        """Get current velocity (vx, vy) in m/s."""
        x = self.state.x
        return (float(x[2]), float(x[3]))

    @property
    def speed_mps(self) -> float:
        """Get speed in m/s."""
        x = self.state.x
        return float(np.hypot(x[2], x[3]))

    @property
    def heading_rad(self) -> float:
        """Heading in radians, clockwise from North (ENU frame)."""
        return heading_from_velocity(np.asarray(self.state.x)[2:4])

    @property
    def age_seconds(self) -> float:
        """Get track age in seconds."""
        return self.current_time - self.creation_time

    @property
    def altitude_sigma_m(self) -> Optional[float]:
        if self.altitude_covariance is None:
            return None
        return float(np.sqrt(self.altitude_covariance[0, 0]))

    @property
    def turn_probability(self) -> Optional[float]:
        """Probability of the turn model (IMM only)."""
        return self.state.turn_probability if isinstance(self.state, IMMState) else None


class TrackManager:
    """
    Multi-target track manager.

    Example:
        >>> manager = TrackManager(gate_distance=1000, max_misses=5)
        >>> tracks = manager.update([(1000, 2000), (3000, 4000)], dt=0.1)
        >>> for track in tracks:
        ...     print(f"Track {track.id}: {track.position}")
    """

    def __init__(
        self,
        gate_distance: float = 500.0,
        max_misses: int = 5,
        confirm_hits: int = 3,
        max_history: int = 50,
        process_noise: float = 5.0,
        measurement_noise: float = 50.0,
        gate_probability: float = 0.9973,
        max_target_speed_mps: float = 2000.0,
        tentative_max_misses: int = 2,
        confirm_window: Optional[int] = None,
        filter_type: str = "kalman",
        association: str = "gnn",
        detection_probability: float = 0.9,
        clutter_density: float = 1e-10,
    ) -> None:
        """
        Args:
            gate_distance: Coarse gate on the distance plot to track [m]
            max_misses: Consecutive missed looks that delete an established track
            confirm_hits: Plots needed to confirm a tentative track (M)
            max_history: Maximum track history length
            process_noise: Acceleration noise of the motion model [m/s^2]; with
                the IMM, that of its turn model
            measurement_noise: Position sigma assumed for a bare (x, y) detection [m]
            gate_probability: Chi-square gate probability
            max_target_speed_mps: Velocity gate for two-point track initiation
            tentative_max_misses: Consecutive misses that delete a tentative track
            confirm_window: Looks within which the M plots must fall (N). None
                means N = M: M plots on consecutive looks
            filter_type: "kalman" (converted measurements), "ekf" (polar
                measurement) or "imm" (constant velocity + coordinated turn)
            association: "gnn" (one plot per track) or "pda" (established tracks
                weigh every plot in their gate against the clutter density)
            detection_probability: Pd assumed by the PDA weights
            clutter_density: False plots per square metre and look (PDA)
        """
        if gate_distance <= 0.0 or measurement_noise <= 0.0:
            raise ValueError("gate distance and measurement noise must be positive")
        if process_noise < 0.0:
            raise ValueError("process noise cannot be negative")
        if max_misses < 1 or confirm_hits < 1 or max_history < 1:
            raise ValueError("track count parameters must be at least one")
        if not 0.0 < gate_probability < 1.0:
            raise ValueError("gate_probability must be between zero and one")
        if max_target_speed_mps <= 0.0 or tentative_max_misses < 1:
            raise ValueError("max_target_speed_mps and tentative_max_misses must be positive")
        if confirm_window is not None and confirm_window < confirm_hits:
            raise ValueError("confirm_window cannot be smaller than confirm_hits")
        if filter_type not in FILTER_TYPES:
            raise ValueError(f"filter_type must be one of {FILTER_TYPES}")
        if association not in ASSOCIATION_TYPES:
            raise ValueError(f"association must be one of {ASSOCIATION_TYPES}")
        if not 0.0 < detection_probability <= 1.0 or clutter_density < 0.0:
            raise ValueError("invalid detection probability or clutter density")
        self.gate_distance = gate_distance
        self.max_misses = max_misses
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.max_history = max_history
        self.gate_probability = gate_probability
        self.gate_threshold = float(chi2.ppf(gate_probability, df=2))
        self.max_target_speed_mps = max_target_speed_mps
        self.tentative_max_misses = tentative_max_misses
        self.filter_type = filter_type
        self.association = association
        self.detection_probability = detection_probability
        self.clutter_density = clutter_density

        # The constant-velocity Kalman filter also initiates tracks and predicts
        # for the extended filter, which differs from it only in the update.
        self.kf = LinearKalmanFilter(
            process_noise=process_noise, measurement_noise=measurement_noise
        )
        self._ekf = ExtendedKalmanFilter(process_noise=process_noise, snr_adapt=False)
        self.imm_cv_process_noise = 1.0

        self.tracks: Dict[int, Track] = {}
        self._next_id = 1
        self.current_time = 0.0

    # ----------------------------------------------------------- filters

    @property
    def _imm(self) -> IMMFilter:
        return IMMFilter(
            cv_process_noise=min(self.imm_cv_process_noise, self.kf.process_noise),
            ct_process_noise=self.kf.process_noise,
        )

    def _as_plot(self, detection: Detection) -> Plot:
        if isinstance(detection, Plot):
            return detection
        return Plot(x=float(detection[0]), y=float(detection[1]), covariance=self.kf.R)

    def _predict(self, state: FilterState, dt: float) -> FilterState:
        if isinstance(state, IMMState):
            return self._imm.predict(state, dt)
        return self.kf.predict(state, dt)

    def _update(self, state: FilterState, plot: Plot) -> FilterState:
        if isinstance(state, IMMState):
            return self._imm.update(state, np.array(plot.position), plot.covariance)
        if self.filter_type == "ekf" and plot.has_polar:
            assert plot.ground_range_m is not None and plot.azimuth_rad is not None
            assert plot.range_sigma_m is not None and plot.azimuth_sigma_rad is not None
            return self._ekf.update_compass(
                state,
                plot.ground_range_m,
                plot.azimuth_rad,
                plot.range_sigma_m,
                plot.azimuth_sigma_rad,
                plot.sensor_xy,
            )
        return self.kf.update(state, plot.position, plot.covariance)

    def _innovation(self, state: FilterState, plot: Plot) -> Tuple[np.ndarray, np.ndarray]:
        """Innovation of a plot in Cartesian coordinates and its covariance."""
        return (
            np.array(plot.position) - np.asarray(state.x)[:2],
            np.asarray(state.P)[:2, :2] + plot.covariance,
        )

    # ------------------------------------------------------------ update

    def update(
        self,
        detections: Sequence[Detection],
        dt: float,
        detection_data: Optional[List[Dict]] = None,
        in_coverage: Optional[CoveragePredicate] = None,
        revisit_guard_s: float = 0.0,
        max_coast_time_s: Optional[float] = None,
    ) -> List[Track]:
        """
        Process new detections and update tracks.

        Track-while-scan: with ``in_coverage`` given, an unassociated track is
        charged a miss only if its predicted position was inside this update's
        coverage and it has not been updated within ``revisit_guard_s`` (it was
        already seen during the current scan). Other tracks are only predicted.
        Without ``in_coverage`` every unassociated track is charged a miss.

        Args:
            detections: (x, y) positions or ``Plot`` objects
            dt: Time since last update (seconds)
            detection_data: Optional metadata for each detection
            in_coverage: Optional coverage predicate (see above)
            revisit_guard_s: Minimum time between two looks at the same track [s]
            max_coast_time_s: Drop any track not updated for this long [s]
                (covers tracks that leave the radar's coverage for good)

        Returns:
            List of active tracks
        """
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        self.current_time += dt
        current_time = self.current_time
        covered = (lambda _position: True) if in_coverage is None else in_coverage
        plots = [self._as_plot(detection) for detection in detections]

        # 1. Predict all tracks
        for track in self.tracks.values():
            track.state = self._predict(track.state, dt)

        # 2. Data association
        gates = self._gate(plots)
        hit_tracks: Dict[int, int] = {}  # track id -> index of the plot that best explains it
        used_plots: set = set()
        if self.association == "pda":
            for track_id, gated in gates.items():
                track = self.tracks[track_id]
                if track.status == TrackStatus.TENTATIVE or not gated:
                    continue
                track.state, best = self._pda_update(track.state, [(i, plots[i]) for i in gated])
                hit_tracks[track_id] = best
                used_plots.update(gated)
        # Established tracks choose first, then tracks with a velocity, and a
        # lone plot takes what is left: its gate is wide enough to reach the
        # plot of a neighbouring track, which knows far better where to look.
        associations: Dict[int, int] = {}
        claimed = set(used_plots)
        for tier in self._association_tiers(hit_tracks):
            assigned, _, _ = self._assign(plots, tier, gates, claimed)
            associations.update(assigned)
            claimed.update(assigned.values())

        # 3. Update associated tracks
        for track_id, det_idx in associations.items():
            track = self.tracks[track_id]
            plot = plots[det_idx]
            if track.hits == 1 and track.last_measurement is not None:
                # Two-point differencing initiation (Bar-Shalom et al. 2001, Sec. 5.5)
                track.state = self._two_point_state(track, plot, current_time - track.last_update)
            else:
                track.state = self._update(track.state, plot)
            hit_tracks[track_id] = det_idx
            used_plots.add(det_idx)

        for track_id, det_idx in hit_tracks.items():
            track = self.tracks[track_id]
            plot = plots[det_idx]
            track.last_measurement = plot.position
            track.last_covariance = plot.covariance
            track.last_update = current_time
            track.hits += 1
            track.consecutive_hits += 1
            track.misses = 0
            track.current_time = current_time
            self._record_look(track, True)
            self._update_altitude(track, plot)

            if track.status == TrackStatus.COASTING or (
                track.status == TrackStatus.TENTATIVE and self._confirmed(track)
            ):
                track.status = TrackStatus.CONFIRMED

            track.history.append(track.position)
            if len(track.history) > self.max_history:
                track.history.pop(0)

            if detection_data and det_idx < len(detection_data):
                data = detection_data[det_idx]
                if "classification" in data:
                    track.classification = data["classification"]
                if "confidence" in data:
                    track.confidence = data["confidence"]

        # 4. Charge a miss to unassociated tracks the radar looked at this update
        for track_id, track in self.tracks.items():
            if track_id in hit_tracks:
                continue
            looked_at = covered(track.position) and (
                current_time - track.last_update >= revisit_guard_s
            )
            track.current_time = current_time
            if not looked_at:
                continue
            track.misses += 1
            track.consecutive_hits = 0
            self._record_look(track, False)

            if track.status == TrackStatus.CONFIRMED:
                track.status = TrackStatus.COASTING

            if track.status == TrackStatus.TENTATIVE:
                window = self.confirm_window or self.confirm_hits
                expired = len(track.recent) >= window and not self._confirmed(track)
                if track.misses >= self.tentative_max_misses or (
                    self.confirm_window is not None and expired
                ):
                    track.status = TrackStatus.DELETED
            elif track.misses >= self.max_misses:
                track.status = TrackStatus.DELETED

            track.history.append(track.position)
            if len(track.history) > self.max_history:
                track.history.pop(0)

        # 5. Initiate new tracks from plots nothing claimed
        for det_idx, plot in enumerate(plots):
            if det_idx not in used_plots:
                self._create_track(plot, detection_data, det_idx)

        if max_coast_time_s is not None:
            for track in self.tracks.values():
                if current_time - track.last_update > max_coast_time_s:
                    track.status = TrackStatus.DELETED

        # 6. Remove deleted tracks
        self.tracks = {
            tid: track
            for tid, track in self.tracks.items()
            if track.status != TrackStatus.DELETED
        }

        return list(self.tracks.values())

    def _association_tiers(self, already_updated: Dict[int, int]) -> List[List[int]]:
        established: List[int] = []
        tentative: List[int] = []
        single: List[int] = []
        for track_id, track in self.tracks.items():
            if track_id in already_updated:
                continue
            if track.status in (TrackStatus.CONFIRMED, TrackStatus.COASTING):
                established.append(track_id)
            elif track.hits >= 2:
                tentative.append(track_id)
            else:
                single.append(track_id)
        return [established, tentative, single]

    def _record_look(self, track: Track, hit: bool) -> None:
        window = self.confirm_window or self.confirm_hits
        track.recent.append(hit)
        while len(track.recent) > window:
            track.recent.popleft()
        track.quality += QUALITY_GAIN * (float(hit) - track.quality)

    def _confirmed(self, track: Track) -> bool:
        """M plots within the last N looks."""
        return sum(track.recent) >= self.confirm_hits

    # ------------------------------------------------------- association

    def _gate(self, plots: Sequence[Plot]) -> Dict[int, Dict[int, float]]:
        """
        Plots inside each track's gate, with their association cost.

        A track with a single plot has no velocity estimate yet, so it uses a
        velocity gate |dz| <= v_max * dt + 3 sigma instead of the chi-square gate.
        """
        gates: Dict[int, Dict[int, float]] = {}
        for track_id, track in self.tracks.items():
            if track.status == TrackStatus.DELETED:
                continue
            gated: Dict[int, float] = {}
            if track.hits == 1 and track.last_measurement is not None:
                elapsed = max(self.current_time - track.last_update, 0.0)
                first_sigma = np.sqrt(np.trace(track.last_covariance) / 2.0) if (
                    track.last_covariance is not None
                ) else self.kf.measurement_noise
                for index, plot in enumerate(plots):
                    sigma = np.hypot(first_sigma, np.sqrt(np.trace(plot.covariance) / 2.0))
                    velocity_gate = self.max_target_speed_mps * elapsed + 3.0 * sigma
                    distance = float(
                        np.hypot(plot.x - track.last_measurement[0], plot.y - track.last_measurement[1])
                    )
                    if distance <= velocity_gate:
                        # Scale to the chi-square gate so costs are comparable.
                        gated[index] = self.gate_threshold * (distance / velocity_gate) ** 2
            else:
                position = track.position
                for index, plot in enumerate(plots):
                    if np.hypot(plot.x - position[0], plot.y - position[1]) > self.gate_distance:
                        continue
                    innovation, covariance = self._innovation(track.state, plot)
                    nis = float(innovation @ np.linalg.solve(covariance, innovation))
                    if nis <= self.gate_threshold:
                        gated[index] = nis
            gates[track_id] = gated
        return gates

    def _assign(
        self,
        plots: Sequence[Plot],
        track_ids: List[int],
        gates: Dict[int, Dict[int, float]],
        excluded_plots: set,
    ) -> Tuple[Dict[int, int], List[int], List[int]]:
        """Global nearest-neighbour assignment (Hungarian) of plots to ``track_ids``."""
        track_ids = [
            tid for tid in track_ids if self.tracks[tid].status != TrackStatus.DELETED
        ]
        free = [i for i in range(len(plots)) if i not in excluded_plots]
        if not free or not track_ids:
            return {}, free, track_ids
        column_of = {plot_index: column for column, plot_index in enumerate(free)}
        cost = np.full((len(track_ids), len(free)), np.inf)
        for row, track_id in enumerate(track_ids):
            for plot_index, value in gates.get(track_id, {}).items():
                if plot_index in column_of:
                    cost[row, column_of[plot_index]] = value

        associations: Dict[int, int] = {}
        if np.isfinite(cost).any():
            rows, columns = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e12))
            for row, column in zip(rows, columns):
                if np.isfinite(cost[row, column]):
                    associations[track_ids[row]] = free[int(column)]
        assigned = set(associations.values())
        return (
            associations,
            [i for i in free if i not in assigned],
            [tid for tid in track_ids if tid not in associations],
        )

    def _associate(
        self,
        detections: Sequence[Detection],
        track_ids: Optional[List[int]] = None,
    ) -> Tuple[Dict[int, int], List[int], List[int]]:
        """
        Gate and assign ``detections`` to tracks without updating anything.

        Returns:
            - associations: {track_id: detection_index}
            - unassigned_detections: [detection indices]
            - unassigned_tracks: [track ids]
        """
        plots = [self._as_plot(detection) for detection in detections]
        ids = list(self.tracks.keys()) if track_ids is None else track_ids
        return self._assign(plots, ids, self._gate(plots), set())

    def _pda_update(
        self, state: FilterState, gated: List[Tuple[int, Plot]]
    ) -> Tuple[FilterState, int]:
        """
        Probabilistic data association over the plots in the gate.

        Each plot i is the target's with probability beta_i, proportional to
        Pd times its likelihood over the clutter density; with beta_0,
        proportional to 1 - Pd Pg, none is. The state becomes the mixture of
        the updates with each plot and of the prediction, reduced to its mean
        and covariance.
        """
        likelihoods = []
        for _, plot in gated:
            innovation, covariance = self._innovation(state, plot)
            exponent = -0.5 * innovation @ np.linalg.solve(covariance, innovation)
            likelihoods.append(
                self.detection_probability
                * np.exp(exponent)
                / (2.0 * np.pi * np.sqrt(np.linalg.det(covariance)))
                / max(self.clutter_density, 1e-300)
            )
        weights = np.array([1.0 - self.detection_probability * self.gate_probability] + likelihoods)
        weights = weights / weights.sum()
        best = gated[int(np.argmax(likelihoods))]
        if isinstance(state, IMMState):
            # The IMM carries its own mixture; it takes the likeliest plot.
            return self._imm.update(state, np.array(best[1].position), best[1].covariance), best[0]
        candidates = [state] + [self._update(state, plot) for _, plot in gated]
        mean = sum(w * np.asarray(c.x) for w, c in zip(weights, candidates))
        covariance = np.zeros((4, 4))
        for weight, candidate in zip(weights, candidates):
            spread = (np.asarray(candidate.x) - mean)[:, None]
            covariance += weight * (np.asarray(candidate.P) + spread @ spread.T)
        return KalmanState(x=np.asarray(mean), P=0.5 * (covariance + covariance.T)), best[0]

    # --------------------------------------------------------- initiation

    def _create_track(
        self,
        measurement: Detection,
        detection_data: Optional[List[Dict]],
        det_idx: int,
    ) -> Track:
        """Create a new tentative track from a plot nothing claimed."""
        plot = self._as_plot(measurement)
        state = self.kf.initialize(plot.position)
        state.P[:2, :2] = plot.covariance
        track = Track(
            id=self._next_id,
            state=state,
            status=TrackStatus.TENTATIVE,
            creation_time=self.current_time,
            last_update=self.current_time,
            current_time=self.current_time,
            last_measurement=plot.position,
            last_covariance=plot.covariance,
        )
        track.recent.append(True)
        track.history.append(plot.position)
        self._update_altitude(track, plot)

        if detection_data and det_idx < len(detection_data):
            data = detection_data[det_idx]
            if "classification" in data:
                track.classification = data["classification"]
            if "confidence" in data:
                track.confidence = data["confidence"]

        self.tracks[self._next_id] = track
        self._next_id += 1
        return track

    def _two_point_state(self, track: Track, plot: Plot, elapsed_s: float) -> FilterState:
        """
        State from two plots: position from the second, velocity by differencing.

        With plot covariances R1 and R2 and spacing T,
        P = [[R2, R2/T], [R2/T, (R1 + R2)/T^2]].
        """
        assert track.last_measurement is not None
        elapsed_s = max(elapsed_s, 1e-6)
        first = np.asarray(track.last_measurement, dtype=np.float64)
        second = np.asarray(plot.position, dtype=np.float64)
        first_covariance = plot.covariance if track.last_covariance is None else track.last_covariance
        velocity = (second - first) / elapsed_s
        covariance = np.zeros((4, 4))
        covariance[:2, :2] = plot.covariance
        covariance[:2, 2:] = covariance[2:, :2] = plot.covariance / elapsed_s
        covariance[2:, 2:] = (first_covariance + plot.covariance) / elapsed_s**2
        mean = np.array([second[0], second[1], velocity[0], velocity[1]])
        if self.filter_type == "imm":
            return self._imm.initialize(mean, covariance)
        return KalmanState(x=mean, P=covariance)

    # ----------------------------------------------------------- altitude

    def _update_altitude(self, track: Track, plot: Plot) -> None:
        """Two-state (height, vertical speed) Kalman filter, decoupled from the plan position."""
        if plot.altitude_m is None or plot.altitude_sigma_m is None:
            return
        variance = plot.altitude_sigma_m**2
        if track.altitude_m is None or track.altitude_covariance is None:
            track.altitude_m = float(plot.altitude_m)
            track.vertical_speed_mps = 0.0
            track.altitude_covariance = np.diag([variance, INITIAL_VERTICAL_SPEED_SIGMA_MPS**2])
            track.altitude_time = self.current_time
            return
        dt = max(self.current_time - track.altitude_time, 0.0)
        q = self.kf.process_noise**2
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        predicted = transition @ np.array([track.altitude_m, track.vertical_speed_mps])
        covariance = transition @ track.altitude_covariance @ transition.T + q * np.array(
            [[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]]
        )
        gain = covariance[:, 0] / (covariance[0, 0] + variance)
        updated = predicted + gain * (plot.altitude_m - predicted[0])
        track.altitude_m, track.vertical_speed_mps = float(updated[0]), float(updated[1])
        track.altitude_covariance = covariance - np.outer(gain, covariance[0, :])
        track.altitude_time = self.current_time

    # ------------------------------------------------------------- access

    def get_confirmed_tracks(self) -> List[Track]:
        """Get established tracks, including tracks currently coasting."""
        established = {TrackStatus.CONFIRMED, TrackStatus.COASTING}
        return [t for t in self.tracks.values() if t.status in established]

    def get_track_by_id(self, track_id: int) -> Optional[Track]:
        """Get track by ID."""
        return self.tracks.get(track_id)

    def clear(self) -> None:
        """Clear all tracks."""
        self.tracks.clear()
        self._next_id = 1
        self.current_time = 0.0
