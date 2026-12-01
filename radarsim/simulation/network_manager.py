"""
A network of radars: track exchange over a delayed link, track-to-track
association, covariance intersection, and jammer location from bearings.

Each radar keeps its own tracks. What it sends arrives after the link delay;
the fusion centre brings the tracks to a common time, decides which of them are
the same aircraft and combines those without assuming their errors independent
(two radars that tracked the same manoeuvre share its error). A noise jammer
gives each radar a bearing and no range; two bearings cross at the jammer.

References:
    Julier, S. & Uhlmann, J., "A Non-divergent Estimation Algorithm in the
        Presence of Unknown Correlations", American Control Conference, 1997
    Poisel, R., "Electronic Warfare Target Location Methods", 2nd ed., Artech
        House, 2012, Ch. 3 (triangulation)
    Blackman, S., "Multiple-Target Tracking with Radar Applications", Artech
        House, 1986, Ch. 13 (multiple sensors, ghosts in passive location)
"""

import copy
import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.stats import chi2

from radarsim.physics.geometry import azimuth_from_enu


@dataclass
class NetworkTrack:
    """
    Track data exchanged between radar nodes.

    Attributes:
        track_id: Unique track identifier (node_id:local_id)
        node_id: Source radar node
        state: State vector [x, y, vx, vy]
        covariance: 4×4 covariance matrix P
        timestamp: Time of last update [s]
        snr_db: SNR at source radar [dB]
    """

    track_id: str
    node_id: str
    state: np.ndarray  # [x, y, vx, vy]
    covariance: np.ndarray  # 4×4 P matrix
    timestamp: float
    snr_db: float = 20.0

    def __post_init__(self) -> None:
        self.state = np.asarray(self.state, dtype=np.float64)
        self.covariance = np.asarray(self.covariance, dtype=np.float64)
        if self.state.shape != (4,) or self.covariance.shape != (4, 4):
            raise ValueError("network tracks require a 4-state vector and 4x4 covariance")
        if not np.all(np.isfinite(self.state)) or not np.all(
            np.isfinite(self.covariance)
        ):
            raise ValueError("track state and covariance must be finite")
        if not np.allclose(self.covariance, self.covariance.T, atol=1e-10):
            raise ValueError("track covariance must be symmetric")
        if np.any(np.linalg.eigvalsh(self.covariance) <= 0.0):
            raise ValueError("track covariance must be positive definite")


@dataclass
class StrobeReport:
    """
    Noise strobe (AOA-only) report from a radar detecting a jammer.

    Attributes:
        node_id: Source radar node
        radar_position: Radar (x, y) position [m]
        bearing_rad: Bearing to jammer [rad]
        timestamp: Time of measurement [s]
        jsr_db: Jam-to-signal ratio [dB]
    """

    node_id: str
    radar_position: np.ndarray  # [x, y]
    bearing_rad: float
    timestamp: float
    jsr_db: float = 20.0
    bearing_sigma_rad: float = 0.01  # 1-sigma accuracy of the bearing

    def __post_init__(self) -> None:
        self.radar_position = np.asarray(self.radar_position, dtype=np.float64)
        if self.radar_position.shape != (2,):
            raise ValueError("radar_position must contain x and y")
        if not np.isfinite(self.bearing_rad) or not np.isfinite(self.timestamp):
            raise ValueError("strobe bearing and timestamp must be finite")
        if not self.bearing_sigma_rad > 0.0:
            raise ValueError("bearing_sigma_rad must be positive")


@dataclass
class JammerFix:
    """
    A jammer located by crossing bearings.

    ``covariance`` follows from the bearing accuracies and the geometry: long
    ranges and a shallow crossing angle stretch it. ``ambiguous`` marks a fix
    that the bearings alone cannot tell from a ghost: with two radars and two
    jammers the four bearings cross at four points, two of them empty.
    """

    fix_id: int
    position: np.ndarray  # [x, y]
    covariance: np.ndarray  # 2 x 2 [m^2]
    residual_m: float  # RMS miss of the bearing lines
    node_ids: List[str]
    ambiguous: bool = False
    timestamp: float = 0.0

    @property
    def sigma_m(self) -> float:
        """Radial 1-sigma position error [m]."""
        return float(np.sqrt(max(np.trace(self.covariance), 0.0)))


@dataclass
class FusedTrack:
    """
    Track produced by Covariance Intersection fusion.

    Attributes:
        fused_id: Unique fused track identifier
        state: Fused state vector [x, y, vx, vy]
        covariance: Fused 4×4 covariance matrix
        source_nodes: List of contributing radar node IDs
        fusion_gain_db: Covariance reduction vs best single source [dB]
        timestamp: Fusion timestamp [s]
    """

    fused_id: int
    state: np.ndarray
    covariance: np.ndarray
    source_nodes: List[str]
    fusion_gain_db: float = 0.0
    timestamp: float = 0.0


@dataclass
class RadarNode:
    """
    A radar node in the sensor network.

    Attributes:
        node_id: Unique identifier (e.g., "RADAR_01")
        position_xy: Radar position [x, y] in meters
        tracks: Current local track list
        strobes: Current AOA-only jammer strobe reports
        lat_lon: Geographic coordinates (optional)
    """

    node_id: str
    position_xy: np.ndarray
    tracks: List[NetworkTrack] = field(default_factory=list)
    strobes: List[StrobeReport] = field(default_factory=list)
    lat_lon: Optional[Tuple[float, float]] = None




class LatencyModel:
    """
    Configurable delay model for tactical data link simulation.

    Simulates real-world communication latency:
        - Link-16: ~12s update cycle
        - JTIDS:   ~1-3s update cycle
        - Direct:  ~50-200ms

    Uses a FIFO queue with time-delayed release.

    Reference: MIL-STD-6016 (Link-16)
    """

    def __init__(self, delay_ms: float = 100.0) -> None:
        """
        Initialize latency model.

        Args:
            delay_ms: Communication delay [ms]
        """
        if delay_ms < 0.0:
            raise ValueError("delay_ms cannot be negative")
        self.delay_s = delay_ms / 1000.0
        self._queue: List[Tuple[float, int, Any]] = []
        self._sequence = 0

    def enqueue(self, data: Any, timestamp: float) -> None:
        """
        Enqueue data with timestamp.

        Args:
            data: Track/strobe data to delay
            timestamp: Current simulation time [s]
        """
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        delivery_time = timestamp + self.delay_s
        heapq.heappush(self._queue, (delivery_time, self._sequence, data))
        self._sequence += 1

    def dequeue(self, current_time: float) -> List[Any]:
        """
        Release data that has exceeded the delay.

        Args:
            current_time: Current simulation time [s]

        Returns:
            List of data items ready for consumption
        """
        ready = []
        while self._queue and self._queue[0][0] <= current_time:
            _, _, data = heapq.heappop(self._queue)
            ready.append(data)
        return ready

    @property
    def pending_count(self) -> int:
        """Number of items still in the delay queue."""
        return len(self._queue)




class CovarianceIntersection:
    """
    Covariance Intersection fusion algorithm.

    Provides CONSISTENT track fusion when cross-correlations between
    estimates are unknown. Standard Kalman fusion assumes P_cross = 0,
    which leads to overconfident (divergent) estimates.

    CI guarantees:
        tr(P_fused) ≤ min(tr(P₁), tr(P₂))

    Algorithm:
        P_fused = (ω·P₁⁻¹ + (1-ω)·P₂⁻¹)⁻¹
        x_fused = P_fused · (ω·P₁⁻¹·x₁ + (1-ω)·P₂⁻¹·x₂)

        where ω ∈ [0, 1] minimizes tr(P_fused)

    Reference: Julier & Uhlmann (1997)
    """

    @staticmethod
    def fuse_two(
        x1: np.ndarray,
        P1: np.ndarray,
        x2: np.ndarray,
        P2: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Fuse two estimates using Covariance Intersection.

        Args:
            x1: State estimate 1 [n]
            P1: Covariance 1 [n×n]
            x2: State estimate 2 [n]
            P2: Covariance 2 [n×n]

        Returns:
            (x_fused, P_fused, omega): Fused state, covariance, optimal weight

        Reference: Julier & Uhlmann (1997), Eq. 3-5
        """
        CovarianceIntersection._validate_estimate(x1, P1)
        CovarianceIntersection._validate_estimate(x2, P2)
        if x1.shape != x2.shape:
            raise ValueError("CI state dimensions must match")
        P1_inv = np.linalg.inv(P1)
        P2_inv = np.linalg.inv(P2)

        def _trace_objective(omega: float) -> float:
            """Minimize tr(P_fused) over omega."""
            P_fused_inv = omega * P1_inv + (1 - omega) * P2_inv
            P_fused = np.linalg.inv(P_fused_inv)
            return np.trace(P_fused)

        # Optimize omega ∈ [0, 1]
        result = minimize_scalar(
            _trace_objective,
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        omega = result.x

        # Compute fused estimate
        P_fused_inv = omega * P1_inv + (1 - omega) * P2_inv
        P_fused = np.linalg.inv(P_fused_inv)
        x_fused = P_fused @ (omega * P1_inv @ x1 + (1 - omega) * P2_inv @ x2)

        # Ensure symmetry
        P_fused = 0.5 * (P_fused + P_fused.T)

        return x_fused, P_fused, omega

    @staticmethod
    def _validate_estimate(state: np.ndarray, covariance: np.ndarray) -> None:
        if state.ndim != 1 or covariance.shape != (state.size, state.size):
            raise ValueError("state and covariance dimensions do not match")
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(covariance)):
            raise ValueError("state and covariance must be finite")
        if not np.allclose(covariance, covariance.T, atol=1e-10):
            raise ValueError("covariance must be symmetric")
        if np.any(np.linalg.eigvalsh(covariance) <= 0.0):
            raise ValueError("covariance must be positive definite")

    @staticmethod
    def fuse_multiple(
        states: List[np.ndarray],
        covariances: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fuse N estimates with a jointly optimized covariance-intersection weight vector.

        Args:
            states: List of state vectors
            covariances: List of covariance matrices

        Returns:
            (x_fused, P_fused): Fused state and covariance
        """
        if len(states) != len(covariances):
            raise ValueError("states and covariances must have equal length")
        if len(states) == 0:
            raise ValueError("Need at least one estimate to fuse")
        if len(states) == 1:
            CovarianceIntersection._validate_estimate(states[0], covariances[0])
            return states[0].copy(), covariances[0].copy()
        for state, covariance in zip(states, covariances):
            CovarianceIntersection._validate_estimate(state, covariance)
            if state.shape != states[0].shape:
                raise ValueError("all CI state dimensions must match")

        identity = np.eye(states[0].size)
        information_matrices = [
            np.linalg.solve(covariance, identity) for covariance in covariances
        ]

        def objective(weights: np.ndarray) -> float:
            information = sum(
                weight * matrix
                for weight, matrix in zip(weights, information_matrices)
            )
            return float(np.trace(np.linalg.solve(information, identity)))

        def gradient(weights: np.ndarray) -> np.ndarray:
            information = sum(
                weight * matrix
                for weight, matrix in zip(weights, information_matrices)
            )
            covariance = np.linalg.solve(information, identity)
            return -np.array(
                [
                    np.trace(covariance @ matrix @ covariance)
                    for matrix in information_matrices
                ]
            )

        n_estimates = len(states)
        initial = np.full(n_estimates, 1.0 / n_estimates)
        result = minimize(
            objective,
            initial,
            jac=gradient,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_estimates,
            constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
            options={"ftol": 1e-10, "maxiter": 1000},
        )
        best_index = int(np.argmin([np.trace(value) for value in covariances]))
        fallback = np.zeros(n_estimates)
        fallback[best_index] = 1.0
        candidate = np.asarray(result.x, dtype=float)
        if np.all(np.isfinite(candidate)):
            candidate = np.clip(candidate, 0.0, 1.0)
            total = candidate.sum()
            if total > 0.0:
                candidate /= total
        if (
            not np.all(np.isfinite(candidate))
            or not np.isclose(candidate.sum(), 1.0, atol=1e-8)
            or objective(candidate) > objective(fallback) + 1e-8
        ):
            candidate = fallback
        weights = candidate
        fused_information = sum(
            weight * matrix
            for weight, matrix in zip(weights, information_matrices)
        )
        P_fused = np.linalg.solve(fused_information, identity)
        information_state = sum(
            weight * matrix @ state
            for weight, matrix, state in zip(weights, information_matrices, states)
        )
        x_fused = P_fused @ information_state
        return x_fused, 0.5 * (P_fused + P_fused.T)

    @staticmethod
    def fusion_gain_db(P_fused: np.ndarray, P_best: np.ndarray) -> float:
        """
        Calculate fusion gain in dB.

        Gain = 10·log₁₀(tr(P_best) / tr(P_fused))

        Args:
            P_fused: Fused covariance
            P_best: Best single-source covariance

        Returns:
            Fusion gain [dB] (positive = improvement)
        """
        tr_fused = np.trace(P_fused)
        tr_best = np.trace(P_best)
        if tr_fused <= 0 or tr_best <= 0:
            return 0.0
        return 10.0 * np.log10(tr_best / tr_fused)




class StrobeTriangulator:
    """
    Jammer localization via AOA (Angle of Arrival) triangulation.

    When a jammer is active, radars can measure bearing (AOA) but not
    range. With 2+ radars, the jammer position can be estimated by
    intersecting the bearing lines.

    Algorithm (Least Squares):
        For each radar i at (x_i, y_i) measuring bearing θ_i (clockwise from
        North, ENU frame), the bearing line has direction (sin θ_i, cos θ_i):

        Line equation: cos(θ_i)·x - sin(θ_i)·y = x_i·cos(θ_i) - y_i·sin(θ_i)

        System: A·p = b
        Solution: p = (A^T·A)⁻¹·A^T·b

    For 3+ bearings, the system is overdetermined → LS gives robust estimate.

    Reference: Poisel, "EW Target Location Methods", 2012, Ch. 3
    """

    @staticmethod
    def triangulate(strobes: List[StrobeReport]) -> Optional[Tuple[np.ndarray, float]]:
        """
        Triangulate jammer position from multiple bearing strobes.

        Args:
            strobes: List of StrobeReport (≥2 required)

        Returns:
            ((x, y), residual_m) or None if insufficient data

        Reference: Poisel (2012), Eq. 3.14
        """
        if len(strobes) < 2:
            return None

        n = len(strobes)
        A = np.zeros((n, 2))
        b = np.zeros(n)

        for i, strobe in enumerate(strobes):
            sin_t = np.sin(strobe.bearing_rad)
            cos_t = np.cos(strobe.bearing_rad)
            xi, yi = strobe.radar_position[0], strobe.radar_position[1]

            A[i, 0] = cos_t
            A[i, 1] = -sin_t
            b[i] = xi * cos_t - yi * sin_t

        # Least Squares: p = (A^T·A)⁻¹·A^T·b
        ATA = A.T @ A
        det = np.linalg.det(ATA)
        if abs(det) < 1e-12:
            return None  # Degenerate geometry (parallel bearings)

        p = np.linalg.solve(ATA, A.T @ b)

        # Residual (RMS distance from bearing lines)
        residuals = A @ p - b
        rms_residual = np.sqrt(np.mean(residuals**2))

        return p, rms_residual

    @staticmethod
    def gdop(
        radar_positions: List[np.ndarray],
        target_position: np.ndarray,
    ) -> float:
        """
        Calculate Geometric Dilution of Precision (GDOP).

        GDOP quantifies how radar geometry affects triangulation accuracy.
        Lower GDOP = better geometry.

        GDOP ∝ 1/sin(Δθ) for 2 radars.

        Args:
            radar_positions: List of radar [x, y] positions
            target_position: Target [x, y] position

        Returns:
            GDOP factor (1.0 = ideal, >5 = poor)

        Reference: Blackman (1986), Ch. 8
        """
        if len(radar_positions) < 2:
            return float("inf")

        # A bearing fixes the position across its line of sight only: one row
        # per radar, the unit normal of its bearing line. Ranges are taken as
        # equal here; ``position_covariance`` weights them.
        n = len(radar_positions)
        H = np.zeros((n, 2))
        for i, pos in enumerate(radar_positions):
            dx = target_position[0] - pos[0]
            dy = target_position[1] - pos[1]
            distance = float(np.hypot(dx, dy))
            if distance <= 0.0:
                return float("inf")
            H[i, 0] = dy / distance
            H[i, 1] = -dx / distance

        HTH = H.T @ H
        det = np.linalg.det(HTH)
        if det < 1e-12:
            return float("inf")

        G = np.linalg.inv(HTH)
        gdop = np.sqrt(np.trace(G))
        return float(gdop)

    @staticmethod
    def position_covariance(strobes: List[StrobeReport], position: np.ndarray) -> np.ndarray:
        """
        Covariance of a fix at ``position`` from the bearings that made it [m^2].

        A bearing error of sigma moves the line by r sigma at range r, across
        the line of sight. With n_i the unit normal of line i,

            P = (sum_i n_i n_i^T / (r_i sigma_i)^2)^-1

        Two lines crossing at right angles from equal range give a circle of
        radius r sigma; lines that are nearly parallel leave the fix unknown
        along them.
        """
        information = np.zeros((2, 2))
        for strobe in strobes:
            offset = np.asarray(position, dtype=float) - strobe.radar_position
            distance = float(np.hypot(*offset))
            if distance <= 0.0:
                continue
            normal = np.array([offset[1], -offset[0]]) / distance
            information += np.outer(normal, normal) / (distance * strobe.bearing_sigma_rad) ** 2
        if np.linalg.det(information) <= 0.0 or np.linalg.cond(information) > 1e12:
            return np.full((2, 2), np.inf)
        return np.linalg.inv(information)

    @staticmethod
    def bearing_miss_rad(strobe: StrobeReport, position: np.ndarray) -> float:
        """Angle between a strobe and the direction from its radar to ``position``."""
        offset = np.asarray(position, dtype=float) - strobe.radar_position
        to_point = np.arctan2(offset[0], offset[1])  # clockwise from North
        return float(abs((strobe.bearing_rad - to_point + np.pi) % (2.0 * np.pi) - np.pi))

    @classmethod
    def locate(
        cls,
        strobes: List[StrobeReport],
        max_range_m: float = 500_000.0,
        gate_sigmas: float = 3.0,
    ) -> List[Tuple[np.ndarray, float, List[StrobeReport], bool]]:
        """
        Sort the bearings of several radars into jammers and locate each.

        Every pair of bearings from two radars that cross in front of both is a
        candidate. A candidate that a third radar also sees along one of its
        bearings is a jammer; the bearings that support it are fitted together
        and taken out of play. What is left are crossings of two bearings: one
        such crossing per pair of radars is a fix, but where a bearing takes
        part in several crossings the jammers cannot be told from the ghosts,
        and every crossing is returned marked ambiguous.

        Returns:
            (position, RMS residual [m], supporting strobes, ambiguous) per fix.
        """
        candidates = []
        for a in range(len(strobes)):
            for b in range(a + 1, len(strobes)):
                first, second = strobes[a], strobes[b]
                if first.node_id == second.node_id:
                    continue
                crossing = cls.triangulate([first, second])
                if crossing is None:
                    continue
                point = crossing[0]
                if not all(cls._in_front(strobe, point, max_range_m) for strobe in (first, second)):
                    continue
                support = {a, b}
                nodes = {first.node_id, second.node_id}
                for c, other in enumerate(strobes):
                    if other.node_id in nodes or not cls._in_front(other, point, max_range_m):
                        continue
                    if cls.bearing_miss_rad(other, point) <= gate_sigmas * other.bearing_sigma_rad:
                        support.add(c)
                        nodes.add(other.node_id)
                candidates.append((support, point))

        fixes: List[Tuple[np.ndarray, float, List[StrobeReport], bool]] = []
        used: set = set()
        confirmed = sorted(
            (c for c in candidates if len(c[0]) >= 3), key=lambda c: (-len(c[0]), sorted(c[0]))
        )
        for support, _ in confirmed:
            if support & used:
                continue
            members = [strobes[i] for i in sorted(support)]
            fitted = cls.triangulate(members)
            if fitted is None:
                continue
            used |= support
            fixes.append((fitted[0], float(fitted[1]), members, False))

        pairs = [c for c in candidates if len(c[0]) == 2 and not (c[0] & used)]
        appearances: Dict[int, int] = {}
        for support, _ in pairs:
            for index in support:
                appearances[index] = appearances.get(index, 0) + 1
        for support, point in pairs:
            ambiguous = any(appearances[index] > 1 for index in support)
            fixes.append((point, 0.0, [strobes[i] for i in sorted(support)], ambiguous))
        return fixes

    @staticmethod
    def _in_front(strobe: StrobeReport, point: np.ndarray, max_range_m: float) -> bool:
        offset = np.asarray(point, dtype=float) - strobe.radar_position
        along = offset[0] * np.sin(strobe.bearing_rad) + offset[1] * np.cos(strobe.bearing_rad)
        return bool(0.0 < along <= max_range_m)




class TrackAssociator:
    """
    Track-to-Track Association (T2TA) for multi-radar fusion.

    Associates tracks from different radars that correspond to the
    same physical target using Euclidean distance gating.

    Args:
        gate_distance_m: Maximum association distance [m]

    Reference: Blackman (1986), Ch. 6
    """

    def __init__(
        self, gate_distance_m: float = 1000.0, gate_probability: float = 0.9973
    ) -> None:
        if gate_distance_m <= 0.0:
            raise ValueError("gate_distance_m must be positive")
        if not 0.0 < gate_probability < 1.0:
            raise ValueError("gate_probability must be between zero and one")
        self.gate_distance_m = gate_distance_m
        self.gate_probability = gate_probability
        self.gate_threshold = float(chi2.ppf(gate_probability, df=2))

    def associate(
        self,
        tracks_a: List[NetworkTrack],
        tracks_b: List[NetworkTrack],
    ) -> List[Tuple[NetworkTrack, NetworkTrack]]:
        """
        Associate tracks between two radar nodes.

        Uses greedy nearest-neighbor matching with distance gating.

        Args:
            tracks_a: Tracks from radar A
            tracks_b: Tracks from radar B

        Returns:
            List of matched (track_a, track_b) pairs
        """
        if not tracks_a or not tracks_b:
            return []

        cost = np.full((len(tracks_a), len(tracks_b)), np.inf)
        for row, track_a in enumerate(tracks_a):
            for col, track_b in enumerate(tracks_b):
                innovation = track_a.state[:2] - track_b.state[:2]
                if np.linalg.norm(innovation) > self.gate_distance_m:
                    continue
                innovation_covariance = (
                    track_a.covariance[:2, :2] + track_b.covariance[:2, :2]
                )
                nis = float(
                    innovation
                    @ np.linalg.solve(innovation_covariance, innovation)
                )
                if nis <= self.gate_threshold:
                    cost[row, col] = nis

        if not np.isfinite(cost).any():
            return []
        assignment_cost = np.where(np.isfinite(cost), cost, 1e12)
        rows, columns = linear_sum_assignment(assignment_cost)
        return [
            (tracks_a[row], tracks_b[col])
            for row, col in zip(rows, columns)
            if np.isfinite(cost[row, col])
        ]




class NetworkManager:
    """
    Multi-Radar Network Manager.

    Orchestrates data exchange, track fusion, and jammer triangulation
    across multiple radar systems.

    Features:
        1. Radar node registration with geographic/Cartesian positions
        2. Track exchange with configurable Link-16 latency
        3. Track-to-Track Association (T2TA)
        4. Covariance Intersection fusion
        5. Strobe triangulation for jammer localization
        6. Common Tactical Picture (CTP) generation

    Example:
        >>> nm = NetworkManager(link_delay_ms=100)
        >>> nm.register_node("R1", position_xy=np.array([0, 0]))
        >>> nm.register_node("R2", position_xy=np.array([50000, 0]))
        >>> nm.submit_tracks("R1", [track1])
        >>> nm.submit_tracks("R2", [track2])
        >>> fused = nm.fuse(current_time=1.0)

    Reference: Blackman (1986); Julier & Uhlmann (1997)
    """

    def __init__(
        self,
        link_delay_ms: float = 100.0,
        association_gate_m: float = 1000.0,
        process_noise_accel_mps2: float = 5.0,
        association_gate_probability: float = 0.9973,
        max_strobe_age_s: float = 2.0,
    ) -> None:
        """
        Initialize network manager.

        Args:
            link_delay_ms: Communication delay [ms]
            association_gate_m: Track association gate [m]
        """
        self.nodes: Dict[str, RadarNode] = {}
        self.latency = LatencyModel(delay_ms=link_delay_ms)
        if process_noise_accel_mps2 < 0.0:
            raise ValueError("process_noise_accel_mps2 cannot be negative")
        if max_strobe_age_s <= 0.0:
            raise ValueError("max_strobe_age_s must be positive")
        self.associator = TrackAssociator(
            gate_distance_m=association_gate_m,
            gate_probability=association_gate_probability,
        )
        self.process_noise_accel_mps2 = process_noise_accel_mps2
        self.max_strobe_age_s = max_strobe_age_s
        self.ci = CovarianceIntersection()
        self.triangulator = StrobeTriangulator()

        self._fused_tracks: List[FusedTrack] = []
        self._jammer_fixes: List[JammerFix] = []
        self._fused_id_counter = 0
        self._fused_id_of: Dict[str, int] = {}  # source track id -> fused track id
        self._fix_id_counter = 0

    def register_node(
        self,
        node_id: str,
        position_xy: np.ndarray,
        lat_lon: Optional[Tuple[float, float]] = None,
    ) -> RadarNode:
        """
        Register a radar node in the network.

        Args:
            node_id: Unique node identifier
            position_xy: Position [x, y] in meters
            lat_lon: Geographic coordinates (optional)

        Returns:
            Registered RadarNode
        """
        node = RadarNode(
            node_id=node_id,
            position_xy=np.asarray(position_xy, dtype=np.float64),
            lat_lon=lat_lon,
        )
        self.nodes[node_id] = node
        return node

    def submit_tracks(
        self,
        node_id: str,
        tracks: List[NetworkTrack],
        current_time: float = 0.0,
    ) -> None:
        """
        Submit track data from a radar node (enters latency queue).

        Args:
            node_id: Source node ID
            tracks: Track list from this node
            current_time: Current simulation time [s]
        """
        if node_id in self.nodes:
            self.latency.enqueue(
                {
                    "node_id": node_id,
                    "tracks": copy.deepcopy(tracks),
                    "type": "tracks",
                },
                current_time,
            )

    def submit_strobes(
        self,
        node_id: str,
        strobes: List[StrobeReport],
        current_time: float = 0.0,
    ) -> None:
        """
        Submit jammer strobe reports from a radar node.

        Args:
            node_id: Source node ID
            strobes: Strobe reports
            current_time: Current simulation time [s]
        """
        if node_id in self.nodes:
            self.latency.enqueue(
                {
                    "node_id": node_id,
                    "strobes": copy.deepcopy(strobes),
                    "type": "strobes",
                },
                current_time,
            )

    def _process_ready_messages(self, current_time: float) -> None:
        for message in self.latency.dequeue(current_time):
            node = self.nodes.get(message["node_id"])
            if node is None:
                continue
            if message["type"] == "tracks":
                node.tracks = message["tracks"]
            elif message["type"] == "strobes":
                node.strobes = message["strobes"]

    def _propagate_track(self, track: NetworkTrack, current_time: float) -> NetworkTrack:
        dt = current_time - track.timestamp
        if dt < -1e-12:
            raise ValueError("cannot fuse a track from the future")
        if dt <= 0.0:
            return copy.deepcopy(track)
        F = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
        dt2 = dt * dt
        G = np.array(
            [[dt2 / 2.0, 0.0], [0.0, dt2 / 2.0], [dt, 0.0], [0.0, dt]]
        )
        Q = G @ G.T * self.process_noise_accel_mps2**2
        return NetworkTrack(
            track_id=track.track_id,
            node_id=track.node_id,
            state=F @ track.state,
            covariance=F @ track.covariance @ F.T + Q,
            timestamp=current_time,
            snr_db=track.snr_db,
        )

    def fuse(self, current_time: float) -> List[FusedTrack]:
        """
        Execute fusion cycle: process delayed data, associate, fuse.

        Args:
            current_time: Current simulation time [s]

        Returns:
            List of fused tracks (Common Tactical Picture)
        """
        self._process_ready_messages(current_time)

        # Collect all tracks from all nodes
        all_node_tracks: Dict[str, List[NetworkTrack]] = {}
        for node_id, node in self.nodes.items():
            if node.tracks:
                all_node_tracks[node_id] = [
                    self._propagate_track(track, current_time) for track in node.tracks
                ]

        node_ids = list(all_node_tracks.keys())
        self._fused_tracks = []
        if not node_ids:
            self._fused_id_of = {}
            return self._fused_tracks

        clusters: List[List[NetworkTrack]] = [
            [track] for track in all_node_tracks[node_ids[0]]
        ]
        for node_id in node_ids[1:]:
            node_tracks = all_node_tracks[node_id]
            representatives = [cluster[0] for cluster in clusters]
            matches = self.associator.associate(representatives, node_tracks)
            cluster_by_representative = {
                id(representative): index
                for index, representative in enumerate(representatives)
            }
            matched_node_tracks = set()
            for representative, node_track in matches:
                clusters[cluster_by_representative[id(representative)]].append(node_track)
                matched_node_tracks.add(id(node_track))
            clusters.extend(
                [track]
                for track in node_tracks
                if id(track) not in matched_node_tracks
            )

        # A fused track keeps its number for as long as any of the tracks that
        # made it is still in it. Clusters with the most members choose first.
        taken: set = set()
        identities: Dict[str, int] = {}
        numbered: List[Tuple[int, List[NetworkTrack]]] = []
        for cluster in sorted(clusters, key=len, reverse=True):
            known = sorted(
                {
                    self._fused_id_of[track.track_id]
                    for track in cluster
                    if track.track_id in self._fused_id_of
                }
                - taken
            )
            if known:
                fused_id = known[0]
            else:
                self._fused_id_counter += 1
                fused_id = self._fused_id_counter
            taken.add(fused_id)
            for track in cluster:
                identities[track.track_id] = fused_id
            numbered.append((fused_id, cluster))
        self._fused_id_of = identities

        for fused_id, cluster in sorted(numbered, key=lambda item: item[0]):
            states = [track.state for track in cluster]
            covs = [track.covariance for track in cluster]
            if len(cluster) == 1:
                x_fused, P_fused, gain = states[0].copy(), covs[0].copy(), 0.0
            else:
                x_fused, P_fused = self.ci.fuse_multiple(states, covs)
                gain = self.ci.fusion_gain_db(P_fused, min(covs, key=np.trace))
            self._fused_tracks.append(
                FusedTrack(
                    fused_id=fused_id,
                    state=x_fused,
                    covariance=P_fused,
                    source_nodes=[track.node_id for track in cluster],
                    fusion_gain_db=gain,
                    timestamp=current_time,
                )
            )

        return self._fused_tracks

    def triangulate_jammers(
        self, current_time: float = 0.0, max_range_m: float = 500_000.0
    ) -> List[JammerFix]:
        """
        Locate the jammers the radars currently report bearings to.

        The bearings are sorted into jammers by ``StrobeTriangulator.locate``.
        A fix keeps its number while it stays within three of its own sigmas
        (at least 2 km) of where it was.
        """
        self._process_ready_messages(current_time)
        all_strobes: List[StrobeReport] = []
        for node in self.nodes.values():
            all_strobes.extend(
                strobe
                for strobe in node.strobes
                if 0.0 <= current_time - strobe.timestamp <= self.max_strobe_age_s
            )

        previous = list(self._jammer_fixes)
        fixes: List[JammerFix] = []
        for position, residual, members, ambiguous in self.triangulator.locate(
            all_strobes, max_range_m
        ):
            covariance = self.triangulator.position_covariance(members, position)
            sigma = float(np.sqrt(np.trace(covariance))) if np.all(np.isfinite(covariance)) else 0.0
            fix_id = None
            if previous:
                distances = [float(np.hypot(*(old.position - position))) for old in previous]
                nearest = int(np.argmin(distances))
                if distances[nearest] <= max(3.0 * sigma, 2_000.0):
                    fix_id = previous.pop(nearest).fix_id
            if fix_id is None:
                self._fix_id_counter += 1
                fix_id = self._fix_id_counter
            fixes.append(
                JammerFix(
                    fix_id=fix_id,
                    position=np.asarray(position, dtype=float),
                    covariance=covariance,
                    residual_m=residual,
                    node_ids=[strobe.node_id for strobe in members],
                    ambiguous=ambiguous,
                    timestamp=current_time,
                )
            )
        self._jammer_fixes = fixes
        return fixes

    def reset(self) -> None:
        """Forget everything received and fused; the nodes stay registered."""
        self.latency = LatencyModel(delay_ms=self.latency.delay_s * 1000.0)
        for node in self.nodes.values():
            node.tracks = []
            node.strobes = []
        self._fused_tracks = []
        self._jammer_fixes = []
        self._fused_id_counter = 0
        self._fused_id_of = {}
        self._fix_id_counter = 0

    @property
    def fused_tracks(self) -> List[FusedTrack]:
        """Get current fused track list."""
        return self._fused_tracks

    @property
    def jammer_fixes(self) -> List[JammerFix]:
        """Jammers located in the last call of ``triangulate_jammers``."""
        return self._jammer_fixes

    @property
    def jammer_positions(self) -> List[Tuple[np.ndarray, float]]:
        """(position, residual) of each located jammer."""
        return [(fix.position, fix.residual_m) for fix in self._jammer_fixes]

    def get_status(self) -> dict:
        """Get network status for UI."""
        return {
            "n_nodes": len(self.nodes),
            "node_ids": list(self.nodes.keys()),
            "n_fused_tracks": len(self._fused_tracks),
            "n_jammer_locs": len(self._jammer_fixes),
            "link_delay_ms": self.latency.delay_s * 1000,
            "pending_messages": self.latency.pending_count,
        }




def validate_network_fusion() -> dict:
    """
    Self-validation of network fusion algorithms.

    Reference: Julier & Uhlmann (1997); Poisel (2012)
    """
    results = {}

    # Test 1: CI — fused covariance ≤ min(P1, P2) by trace
    P1 = np.diag([100.0, 200.0, 10.0, 20.0])
    P2 = np.diag([150.0, 100.0, 15.0, 10.0])
    x1 = np.array([1000.0, 2000.0, 50.0, 30.0])
    x2 = np.array([1010.0, 1990.0, 48.0, 32.0])

    x_f, P_f, omega = CovarianceIntersection.fuse_two(x1, P1, x2, P2)
    tr_fused = np.trace(P_f)
    tr_min = min(np.trace(P1), np.trace(P2))

    results["ci_trace_reduction"] = {
        "tr_P1": np.trace(P1),
        "tr_P2": np.trace(P2),
        "tr_fused": tr_fused,
        "omega": omega,
        "pass": tr_fused <= tr_min + 1e-6,
    }

    # Test 2: Triangulation
    jammer_true = np.array([25000.0, 15000.0])
    strobes = []
    radar_positions = [
        np.array([0.0, 0.0]),
        np.array([50000.0, 0.0]),
        np.array([25000.0, 40000.0]),
    ]
    for pos in radar_positions:
        bearing = azimuth_from_enu(jammer_true[0] - pos[0], jammer_true[1] - pos[1])
        strobes.append(
            StrobeReport(
                node_id="test",
                radar_position=pos,
                bearing_rad=bearing,
                timestamp=0.0,
            )
        )

    tri_result = StrobeTriangulator.triangulate(strobes)
    if tri_result:
        pos_est, residual = tri_result
        error = np.linalg.norm(pos_est - jammer_true)
        rel_error = error / np.linalg.norm(jammer_true)
        results["triangulation"] = {
            "error_m": error,
            "relative_error": rel_error,
            "pass": rel_error < 0.01,  # <1% for perfect bearings
        }

    return results


if __name__ == "__main__":
    results = validate_network_fusion()
    print("=" * 60)
    print("Network Fusion Validation")
    print("=" * 60)
    for test_name, test_result in results.items():
        status = "✓ PASS" if test_result.get("pass", False) else "✗ FAIL"
        print(f"\n{status} | {test_name}")
        for k, v in test_result.items():
            if k != "pass":
                print(f"    {k}: {v}")
