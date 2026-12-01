"""
Simulation Objects

Core kinematic objects for radar simulation: Target and Radar.

References:
    - Bar-Shalom, Y. (2001). "Estimation with Applications to Tracking and Navigation"
    - Zarchan, P. (2012). "Tactical and Strategic Missile Guidance"

Features:
    - 3D position, velocity, acceleration kinematics
    - Constant Velocity (CV) and Constant Acceleration (CA) motion models
    - RCS model integration with aspect angle and Swerling models
"""


# Import physics modules
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numba
import numpy as np

from radarsim.physics.constants import SPEED_OF_LIGHT
from radarsim.physics.geometry import (
    heading_from_velocity,
    polar_from_enu,
    wrap_to_pi,
)
from radarsim.physics.rcs import (
    AspectProfile,
    SwerlingModel,
    SwerlingRCS,
    calculate_aspect_angle,
    interpolate_rcs_table,
    sphere_rcs_m2,
)
from radarsim.signal.antenna_pattern import PATTERN_KINDS, AntennaPattern
from radarsim.signal.waveforms import MODULATIONS

AFFILIATIONS = ("friend", "hostile", "neutral", "unknown")


class ScanType(Enum):
    """Antenna scan patterns."""

    CIRCULAR = "circular"  # Continuous 360 deg mechanical rotation
    SECTOR = "sector"  # Back-and-forth raster between two azimuth limits
    STARE = "stare"  # Fixed pointing


class MotionModel(Enum):
    """Target motion models."""

    STATIC = "static"  # No motion
    CONSTANT_VELOCITY = "cv"  # Constant velocity
    CONSTANT_ACCELERATION = "ca"  # Constant acceleration
    COORDINATED_TURN = "ct"  # Constant-rate horizontal turn
    ROUTE = "route"  # Flies to waypoints in turn, then straight on


@dataclass
class KinematicState:
    """
    3D Kinematic state vector.

    State: [x, y, z, vx, vy, vz, ax, ay, az]

    Coordinate system: East-North-Up (ENU), see ``radarsim.physics.geometry``
    - x: East [m]
    - y: North [m]
    - z: Up [m] (altitude above the local ground plane)

    Attributes:
        position: [x, y, z] position [m]
        velocity: [vx, vy, vz] velocity [m/s]
        acceleration: [ax, ay, az] acceleration [m/s²]
    """

    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        """Ensure arrays are numpy float64."""
        self.position = np.asarray(self.position, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)
        self.acceleration = np.asarray(self.acceleration, dtype=np.float64)

        # Pad to 3D if 2D
        if len(self.position) == 2:
            self.position = np.array([self.position[0], self.position[1], 0.0])
        if len(self.velocity) == 2:
            self.velocity = np.array([self.velocity[0], self.velocity[1], 0.0])
        if len(self.acceleration) == 2:
            self.acceleration = np.array(
                [self.acceleration[0], self.acceleration[1], 0.0]
            )

    def to_state_vector(self) -> np.ndarray:
        """Return full 9-element state vector."""
        return np.concatenate([self.position, self.velocity, self.acceleration])

    @classmethod
    def from_state_vector(cls, state: np.ndarray) -> "KinematicState":
        """Create from 9-element state vector."""
        if len(state) == 6:
            return cls(
                position=state[0:3], velocity=state[3:6], acceleration=np.zeros(3)
            )
        elif len(state) == 9:
            return cls(
                position=state[0:3], velocity=state[3:6], acceleration=state[6:9]
            )
        else:
            raise ValueError(f"State vector must be 6 or 9 elements, got {len(state)}")

    @property
    def speed(self) -> float:
        """Total speed [m/s]."""
        return float(np.linalg.norm(self.velocity))

    @property
    def heading(self) -> float:
        """Heading angle [rad], clockwise from North (0 = North, π/2 = East)."""
        return heading_from_velocity(self.velocity)

    @property
    def altitude(self) -> float:
        """Altitude above the local ground plane [m]."""
        return float(self.position[2])


@numba.jit(nopython=True, cache=True)
def _update_kinematics_cv(
    pos: np.ndarray, vel: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    JIT-compiled Constant Velocity (CV) motion model.

    x_new = x + v * dt
    v_new = v (unchanged)

    Args:
        pos: Current position [x, y, z]
        vel: Current velocity [vx, vy, vz]
        dt: Time step [s]

    Returns:
        Tuple of (new_position, new_velocity)
    """
    new_pos = pos + vel * dt
    new_vel = vel.copy()
    return new_pos, new_vel


@numba.jit(nopython=True, cache=True)
def _update_kinematics_ca(
    pos: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    JIT-compiled Constant Acceleration (CA) motion model.

    x_new = x + v*dt + 0.5*a*dt²
    v_new = v + a*dt
    a_new = a (unchanged)

    Reference: Bar-Shalom

    Args:
        pos: Current position [x, y, z]
        vel: Current velocity [vx, vy, vz]
        acc: Current acceleration [ax, ay, az]
        dt: Time step [s]

    Returns:
        Tuple of (new_position, new_velocity, new_acceleration)
    """
    dt2 = dt * dt
    new_pos = pos + vel * dt + 0.5 * acc * dt2
    new_vel = vel + acc * dt
    new_acc = acc.copy()
    return new_pos, new_vel, new_acc


def _update_kinematics_ct(
    pos: np.ndarray, vel: np.ndarray, turn_rate_rad_s: float, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact constant-rate coordinated-turn propagation in the horizontal plane.

    ``turn_rate_rad_s`` is the heading rate, positive clockwise (right turn), matching
    the azimuth convention. Vertical motion is constant velocity.

    Reference: Bar-Shalom, Li & Kirubarajan (2001)
    """
    # Bar-Shalom's Omega is counter-clockwise in the x-y plane.
    omega = -turn_rate_rad_s
    if abs(omega) < 1e-12:
        return _update_kinematics_cv(pos, vel, dt)
    s, c = np.sin(omega * dt), np.cos(omega * dt)
    vx, vy = vel[0], vel[1]
    new_pos = pos.copy()
    new_pos[0] += (s * vx - (1.0 - c) * vy) / omega
    new_pos[1] += ((1.0 - c) * vx + s * vy) / omega
    new_pos[2] += vel[2] * dt
    new_vel = vel.copy()
    new_vel[0] = c * vx - s * vy
    new_vel[1] = s * vx + c * vy
    return new_pos, new_vel


STANDARD_GRAVITY = 9.80665  # m/s^2


def route_step(
    position: np.ndarray,
    velocity: np.ndarray,
    waypoints: Sequence[np.ndarray],
    index: int,
    load_factor_g: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    One step along a route of fly-by waypoints at constant ground speed.

    The object turns toward the waypoint ``index`` at the rate of a level
    coordinated turn pulling ``load_factor_g``, omega = g sqrt(n^2 - 1) / V,
    and no faster than is needed to point at it; each step is an exact arc.
    A waypoint counts as reached within one turn radius V / omega (closer
    than that it could be circled for ever), and the next one is taken. It
    climbs or descends toward the waypoint's height so as to arrive level,
    at no more than a fifth of its speed. Past the last waypoint it flies
    straight and level.

    Returns the new position, velocity and waypoint index.
    """
    speed = float(np.hypot(velocity[0], velocity[1]))
    if speed < 1e-6 or index >= len(waypoints):
        level = velocity.copy()
        if index >= len(waypoints):
            level[2] = 0.0
        new_position, new_velocity = _update_kinematics_cv(position, level, dt)
        return new_position, new_velocity, index
    max_rate = STANDARD_GRAVITY * np.sqrt(max(load_factor_g**2 - 1.0, 0.0)) / speed
    capture = max(speed / max_rate if max_rate > 0.0 else 0.0, 2.0 * speed * dt)
    while index < len(waypoints):
        offset = waypoints[index][:2] - position[:2]
        if float(np.hypot(offset[0], offset[1])) > capture:
            break
        index += 1
    if index >= len(waypoints):
        return route_step(position, velocity, waypoints, index, load_factor_g, dt)
    distance = float(np.hypot(offset[0], offset[1]))
    heading = np.arctan2(velocity[0], velocity[1])
    wanted = np.arctan2(offset[0], offset[1])
    error = (wanted - heading + np.pi) % (2.0 * np.pi) - np.pi
    rate = float(np.clip(error / dt, -max_rate, max_rate))
    climb = (waypoints[index][2] - position[2]) / max(distance / speed, dt)
    stepped = velocity.copy()
    stepped[2] = float(np.clip(climb, -0.2 * speed, 0.2 * speed))
    new_position, new_velocity = _update_kinematics_ct(position, stepped, rate, dt)
    return new_position, new_velocity, index


class Target:
    """
    An object the radar can see: an aircraft, a missile, a ship, a chaff cloud
    or a decoy.

    It has a position and a velocity in ENU, a motion model (constant
    velocity, constant acceleration, a constant turn or a route of waypoints),
    a radar cross-section with a Swerling fluctuation model, and optionally a
    jammer.
    """

    def __init__(
        self,
        target_id: int,
        position: np.ndarray,
        velocity: np.ndarray = None,
        acceleration: np.ndarray = None,
        rcs_m2: float = 1.0,
        target_type: str = "aircraft",
        swerling_model: SwerlingModel = SwerlingModel.SWERLING_1,
        motion_model: MotionModel = MotionModel.CONSTANT_VELOCITY,
        has_jammer: bool = False,
        jammer_power_watts: float = 1000.0,
        jammer_bandwidth_hz: float = 100e6,
        ecm_type: str = "noise_barrage",
        drfm_gain_over_skin_db: float = 10.0,
        drfm_capture_dwell_s: float = 2.0,
        drfm_pull_rate_mps: float = 50.0,
        drfm_max_pull_m: float = 2000.0,
        drfm_mode: str = "rgpo",
        drfm_vgpo_rate_hz_per_s: float = 50.0,
        drfm_max_doppler_pull_hz: float = 500.0,
        drfm_inherent_delay_s: float = 0.0,
        turn_rate_rad_s: float = 0.0,
        name: Optional[str] = None,
        active_from_s: float = 0.0,
        rcs_bloom_time_s: float = 0.0,
        rcs_decay_time_s: float = 0.0,
        affiliation: str = "unknown",
        rcs_aspect: Optional[AspectProfile] = None,
        rcs_table: Optional[Sequence[Tuple[float, float]]] = None,
        sphere_radius_m: Optional[float] = None,
        waypoints: Optional[Sequence[Sequence[float]]] = None,
        load_factor_g: float = 3.0,
    ):
        """
        Initialize target.

        Args:
            target_id: Unique target identifier
            position: Initial position [x, y, z] [m]
            velocity: Initial velocity [vx, vy, vz] [m/s]
            acceleration: Initial acceleration [ax, ay, az] [m/s²]
            rcs_m2: Mean RCS value [m²]
            target_type: Target classification (aircraft, missile, etc.)
            swerling_model: RCS fluctuation model
            motion_model: Kinematic motion model
            has_jammer: Whether target carries an active jammer
            jammer_power_watts: Jammer ERP if has_jammer is True [W]
            jammer_bandwidth_hz: Jammer bandwidth [Hz]
            ecm_type: Jammer or deception technique identifier
            turn_rate_rad_s: Heading rate for COORDINATED_TURN, positive clockwise
            name: Display name (defaults to "<type> <id>")
            rcs_aspect: Mean RCS against aspect relative to nose-on; with it
                ``rcs_m2`` is the nose-on value, without it the RCS is the same
                from every side
            rcs_table: (frequency [Hz], RCS [m^2]) pairs that replace ``rcs_m2``
                with a frequency-dependent value
            sphere_radius_m: Treat the target as a conducting sphere of this
                radius (Mie series); replaces ``rcs_m2``
            active_from_s: Simulation time the object appears (deployment) [s]
            rcs_bloom_time_s: RCS rise time constant after deployment (chaff) [s]
            rcs_decay_time_s: RCS decay time constant after deployment (chaff) [s]
            affiliation: "friend", "hostile", "neutral" or "unknown" (display only)
            waypoints: Points (x, y, z) [m] flown to in turn with the ROUTE
                motion model; see ``route_step``
            load_factor_g: Load factor of the turns between waypoints
        """
        self.target_id = target_id
        self.target_type = target_type
        self.name = name if name else f"{target_type} {target_id}"
        self.turn_rate_rad_s = float(turn_rate_rad_s)
        if active_from_s < 0.0 or rcs_bloom_time_s < 0.0 or rcs_decay_time_s < 0.0:
            raise ValueError("deployment and RCS time constants cannot be negative")
        self.active_from_s = float(active_from_s)
        self.rcs_bloom_time_s = float(rcs_bloom_time_s)
        self.rcs_decay_time_s = float(rcs_decay_time_s)
        self.age_s = 0.0  # Time since deployment
        if affiliation not in AFFILIATIONS:
            raise ValueError(f"affiliation must be one of {AFFILIATIONS}")
        self.affiliation = affiliation
        self.rcs_mean = rcs_m2
        if rcs_table is not None:
            rcs_table = tuple(sorted((float(f), float(v)) for f, v in rcs_table))
            if len(rcs_table) < 2 or any(f <= 0.0 or v <= 0.0 for f, v in rcs_table):
                raise ValueError("rcs_table needs at least two positive (frequency, RCS) pairs")
        if sphere_radius_m is not None and sphere_radius_m <= 0.0:
            raise ValueError("sphere_radius_m must be positive")
        if rcs_table is not None and sphere_radius_m is not None:
            raise ValueError("give either rcs_table or sphere_radius_m, not both")
        self.rcs_aspect = rcs_aspect
        self.rcs_table = rcs_table
        self.sphere_radius_m = sphere_radius_m
        self.swerling_model = swerling_model
        self.motion_model = motion_model
        if load_factor_g <= 1.0:
            raise ValueError("load_factor_g must exceed 1 (a turn needs more than 1 g)")
        self.load_factor_g = float(load_factor_g)
        self.waypoints: List[np.ndarray] = []
        self.waypoint_index = 0
        self.set_waypoints(waypoints or ())

        # ECM capability
        self.has_jammer = has_jammer
        if jammer_power_watts < 0.0 or jammer_bandwidth_hz <= 0.0:
            raise ValueError(
                "jammer power cannot be negative and bandwidth must be positive"
            )
        self.jammer_power_watts = jammer_power_watts
        self.jammer_bandwidth_hz = jammer_bandwidth_hz
        self.ecm_type = ecm_type
        self.jammer_active = has_jammer  # Active by default if equipped
        drfm_mode = drfm_mode.lower()
        if drfm_mode not in {"rgpo", "vgpo"}:
            raise ValueError("drfm_mode must be 'rgpo' or 'vgpo'")
        if drfm_capture_dwell_s < 0.0 or drfm_inherent_delay_s < 0.0:
            raise ValueError("DRFM timing parameters cannot be negative")
        if drfm_pull_rate_mps < 0.0 or drfm_vgpo_rate_hz_per_s < 0.0:
            raise ValueError("DRFM pull rates cannot be negative")
        if drfm_max_pull_m <= 0.0 or drfm_max_doppler_pull_hz <= 0.0:
            raise ValueError("DRFM maximum offsets must be positive")
        self.drfm_gain_over_skin_db = drfm_gain_over_skin_db
        self.drfm_capture_dwell_s = drfm_capture_dwell_s
        self.drfm_pull_rate_mps = drfm_pull_rate_mps
        self.drfm_max_pull_m = drfm_max_pull_m
        self.drfm_mode = drfm_mode
        self.drfm_vgpo_rate_hz_per_s = drfm_vgpo_rate_hz_per_s
        self.drfm_max_doppler_pull_hz = drfm_max_doppler_pull_hz
        self.drfm_inherent_delay_s = drfm_inherent_delay_s

        # Initialize kinematic state
        if velocity is None:
            velocity = np.zeros(3)
        if acceleration is None:
            acceleration = np.zeros(3)

        self.state = KinematicState(
            position=np.asarray(position, dtype=np.float64),
            velocity=np.asarray(velocity, dtype=np.float64),
            acceleration=np.asarray(acceleration, dtype=np.float64),
        )

    def update(self, dt: float) -> None:
        """
        Update target kinematics by one time step.

        Uses equations of motion:
        - CV: x = x + v*dt
        - CA: x = x + v*dt + 0.5*a*dt²

        Args:
            dt: Time step [s]
        """
        self.age_s += dt
        if self.motion_model == MotionModel.STATIC:
            # No motion
            pass

        elif self.motion_model == MotionModel.CONSTANT_VELOCITY:
            new_pos, new_vel = _update_kinematics_cv(
                self.state.position, self.state.velocity, dt
            )
            self.state.position = new_pos
            self.state.velocity = new_vel

        elif self.motion_model == MotionModel.CONSTANT_ACCELERATION:
            new_pos, new_vel, new_acc = _update_kinematics_ca(
                self.state.position, self.state.velocity, self.state.acceleration, dt
            )
            self.state.position = new_pos
            self.state.velocity = new_vel
            self.state.acceleration = new_acc

        elif self.motion_model == MotionModel.COORDINATED_TURN:
            new_pos, new_vel = _update_kinematics_ct(
                self.state.position, self.state.velocity, self.turn_rate_rad_s, dt
            )
            self.state.position = new_pos
            self.state.velocity = new_vel

        elif self.motion_model == MotionModel.ROUTE:
            self.state.position, self.state.velocity, self.waypoint_index = route_step(
                self.state.position,
                self.state.velocity,
                self.waypoints,
                self.waypoint_index,
                self.load_factor_g,
                dt,
            )

    def set_waypoints(self, waypoints: Sequence[Sequence[float]]) -> None:
        """Replace the route; the object heads for the first point again."""
        points = [np.asarray(point, dtype=np.float64) for point in waypoints]
        if any(point.shape != (3,) or not np.all(np.isfinite(point)) for point in points):
            raise ValueError("a waypoint is three finite numbers (x, y, z) in metres")
        self.waypoints = points
        self.waypoint_index = 0

    def is_active(self, time_s: float) -> bool:
        """Whether the object has been deployed at ``time_s``."""
        return time_s >= self.active_from_s

    def rcs_time_factor(self) -> float:
        """
        Temporal RCS profile after deployment (1 when no profile is set).

        Chaff: (1 - exp(-t/tau_bloom)) * exp(-t/tau_decay), the cloud blooming
        as dipoles separate and decaying as it disperses and falls out.
        Reference: Schleher (1999).
        """
        factor = 1.0
        if self.rcs_bloom_time_s > 0.0:
            factor *= 1.0 - np.exp(-self.age_s / self.rcs_bloom_time_s)
        if self.rcs_decay_time_s > 0.0:
            factor *= np.exp(-self.age_s / self.rcs_decay_time_s)
        return float(factor)

    def mean_rcs(
        self, radar_position: np.ndarray = None, frequency_hz: Optional[float] = None
    ) -> float:
        """
        Mean RCS seen from ``radar_position`` at ``frequency_hz`` [m²].

        The base value is ``rcs_m2``, or the frequency table or the sphere when
        the target has one and a frequency is given. The aspect profile, if any,
        scales it by the horizontal aspect angle of a moving target. The
        Swerling fluctuation is *not* applied here: the detection model averages
        over it, and sampling it as well would count it twice.
        """
        mean_rcs = self.rcs_mean
        if frequency_hz is not None:
            if self.rcs_table is not None:
                mean_rcs = interpolate_rcs_table(frequency_hz, self.rcs_table)
            elif self.sphere_radius_m is not None:
                mean_rcs = sphere_rcs_m2(self.sphere_radius_m, SPEED_OF_LIGHT / frequency_hz)
        mean_rcs *= self.rcs_time_factor()
        if self.rcs_aspect is not None and radar_position is not None and self.speed > 1e-3:
            mean_rcs *= self.rcs_aspect.factor(
                calculate_aspect_angle(self.state.position, self.state.heading, radar_position)
            )
        return mean_rcs

    def get_rcs(
        self,
        radar_position: np.ndarray = None,
        rng: Optional[np.random.Generator] = None,
        frequency_hz: Optional[float] = None,
    ) -> float:
        """One Swerling-fluctuated RCS realization [m²] (for signal-level simulation)."""
        return SwerlingRCS.generate_rcs(
            self.mean_rcs(radar_position, frequency_hz), self.swerling_model, rng=rng
        )

    @property
    def position(self) -> np.ndarray:
        """Current position [m]."""
        return self.state.position

    @property
    def velocity(self) -> np.ndarray:
        """Current velocity [m/s]."""
        return self.state.velocity

    @property
    def speed(self) -> float:
        """Current speed [m/s]."""
        return self.state.speed

    def range_to(self, other_position: np.ndarray) -> float:
        """
        Calculate range to another position.

        Args:
            other_position: Target position [x, y, z]

        Returns:
            Slant range [m]
        """
        return float(np.linalg.norm(self.state.position - other_position))

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "target_id": self.target_id,
            "name": self.name,
            "affiliation": self.affiliation,
            "target_type": self.target_type,
            "position": self.state.position.tolist(),
            "velocity": self.state.velocity.tolist(),
            "acceleration": self.state.acceleration.tolist(),
            "rcs_mean": self.rcs_mean,
            "rcs_aspect": (
                None
                if self.rcs_aspect is None
                else [list(self.rcs_aspect.aspect_deg), list(self.rcs_aspect.relative_db)]
            ),
            "rcs_table": None if self.rcs_table is None else [list(row) for row in self.rcs_table],
            "sphere_radius_m": self.sphere_radius_m,
            "swerling_model": self.swerling_model.name,
            "motion_model": self.motion_model.value,
            "turn_rate_rad_s": self.turn_rate_rad_s,
            "active_from_s": self.active_from_s,
            "rcs_bloom_time_s": self.rcs_bloom_time_s,
            "rcs_decay_time_s": self.rcs_decay_time_s,
            "has_jammer": self.has_jammer,
            "jammer_active": self.jammer_active,
            "jammer_power_watts": self.jammer_power_watts,
            "jammer_bandwidth_hz": self.jammer_bandwidth_hz,
            "ecm_type": self.ecm_type,
            "drfm_gain_over_skin_db": self.drfm_gain_over_skin_db,
            "drfm_capture_dwell_s": self.drfm_capture_dwell_s,
            "drfm_pull_rate_mps": self.drfm_pull_rate_mps,
            "drfm_max_pull_m": self.drfm_max_pull_m,
            "drfm_mode": self.drfm_mode,
            "drfm_vgpo_rate_hz_per_s": self.drfm_vgpo_rate_hz_per_s,
            "drfm_max_doppler_pull_hz": self.drfm_max_doppler_pull_hz,
            "drfm_inherent_delay_s": self.drfm_inherent_delay_s,
        }


class Radar:
    """
    A radar: transmitter, antenna, receiver and scan, at a position that may move.

    The constructor takes SI units, with angles of the antenna in degrees as
    their names say. Quantities that follow from the parameters (wavelength,
    unambiguous range, revisit period) are properties, so changing a parameter
    changes them.
    """

    def __init__(
        self,
        radar_id: str,
        position: np.ndarray,
        velocity: np.ndarray = None,
        frequency_hz: float = 10e9,
        power_watts: float = 100e3,
        antenna_gain_db: float = 30.0,
        beamwidth_deg: float = 2.0,
        scan_rate_rpm: float = 6.0,
        beamwidth_el_deg: float = None,
        prf_hz: float = 1000.0,
        pulse_width_s: float = 1e-6,
        receiver_bandwidth_hz: float = None,
        noise_figure_db: float = 4.0,
        antenna_temperature_k: float = 290.0,
        system_losses_db: float = 4.0,
        polarization_tilt_deg: float = 0.0,
        sidelobe_level_db: float = -30.0,
        scan_type: ScanType = ScanType.CIRCULAR,
        sector_az_min_deg: float = -60.0,
        sector_az_max_deg: float = 60.0,
        scan_speed_deg_s: Optional[float] = None,
        stare_azimuth_deg: float = 0.0,
        elevation_pattern: str = "stacked",
        elevation_boresight_deg: float = 0.0,
        elevation_min_deg: float = -90.0,
        elevation_max_deg: float = 90.0,
        resolve_range_ambiguity: bool = False,
        instrumented_range_m: Optional[float] = None,
        prf_stagger: Tuple[float, ...] = (),
        azimuth_pattern: str = "gaussian",
        modulation: str = "lfm",
    ):
        """
        Initialize radar.

        Args:
            radar_id: Radar identifier
            position: Radar position [x, y, z] [m]
            velocity: Radar velocity [vx, vy, vz] [m/s] (for mobile radars)
            frequency_hz: Operating frequency [Hz]
            power_watts: Transmit power [W]
            antenna_gain_db: Antenna gain [dB]
            beamwidth_deg: 3dB beamwidth [degrees]
            scan_rate_rpm: Antenna rotation rate [RPM]
            beamwidth_el_deg: Elevation 3dB beamwidth [degrees]
            prf_hz: Pulse repetition frequency [Hz]
            pulse_width_s: Transmitted pulse width [s]
            receiver_bandwidth_hz: Equivalent receiver noise bandwidth [Hz]
            noise_figure_db: Receiver noise figure [dB]
            antenna_temperature_k: Antenna noise temperature Ta [K]; the system
                noise temperature is Ta + 290 (F - 1)
            system_losses_db: Combined transmit and receive losses [dB]
            polarization_tilt_deg: Polarization tilt relative to horizontal [degrees]
            sidelobe_level_db: One-way peak sidelobe level relative to the main beam [dB]
            scan_type: Circular rotation, sector raster or stare
            sector_az_min_deg, sector_az_max_deg: Sector limits, clockwise from North
            scan_speed_deg_s: Sector scan speed (default: scan_rate_rpm * 6)
            stare_azimuth_deg: Pointing direction in stare mode
            elevation_pattern: How the antenna covers elevation.
                "stacked": beams of width beamwidth_el follow the target between
                elevation_min_deg and elevation_max_deg (3-D radar, phased array);
                "csc2": one fan beam, full gain from the boresight to half a
                beamwidth above it and cosecant-squared up to elevation_max_deg;
                "pencil": one Gaussian beam fixed at elevation_boresight_deg
            elevation_boresight_deg: Elevation of the beam axis (csc2, pencil)
            elevation_min_deg, elevation_max_deg: Elevation coverage limits
            resolve_range_ambiguity: True if the waveform (PRF switching, FM
                ranging) removes the range ambiguity; otherwise echoes from beyond
                c/(2 PRF) are reported folded into the first interval
            instrumented_range_m: Largest displayed range (default c/(2 PRF))
            prf_stagger: Relative pulse intervals of a staggered PRF, e.g. (25, 30, 27, 31)
            azimuth_pattern: Shape of the azimuth pattern: "gaussian" (main lobe
                with a floor at sidelobe_level_db), "uniform" (sinc^2) or "taylor"
                (n-bar = 4 distribution designed for sidelobe_level_db)
            modulation: Modulation inside the pulse: "lfm", or a "barker" or
                "frank" phase code whose chip count is pulse width x bandwidth
        """
        positive_parameters = {
            "frequency_hz": frequency_hz,
            "power_watts": power_watts,
            "beamwidth_deg": beamwidth_deg,
            "prf_hz": prf_hz,
            "pulse_width_s": pulse_width_s,
            "antenna_temperature_k": antenna_temperature_k,
        }
        for name, value in positive_parameters.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and greater than zero")

        if beamwidth_el_deg is None:
            beamwidth_el_deg = beamwidth_deg
        if receiver_bandwidth_hz is None:
            receiver_bandwidth_hz = 1.0 / pulse_width_s
        if beamwidth_el_deg <= 0.0 or receiver_bandwidth_hz <= 0.0:
            raise ValueError(
                "beamwidth_el_deg and receiver_bandwidth_hz must be positive"
            )
        if noise_figure_db < 0.0 or system_losses_db < 0.0:
            raise ValueError("noise_figure_db and system_losses_db cannot be negative")
        if sidelobe_level_db >= 0.0:
            raise ValueError("sidelobe_level_db must be negative")
        scan_type = ScanType(scan_type)
        if scan_rate_rpm < 0.0:
            raise ValueError("scan_rate_rpm cannot be negative")
        if scan_type == ScanType.SECTOR:
            if not -180.0 <= sector_az_min_deg < sector_az_max_deg <= 180.0:
                raise ValueError("sector limits must satisfy -180 <= min < max <= 180 deg")
            if scan_speed_deg_s is None:
                scan_speed_deg_s = scan_rate_rpm * 6.0
            if scan_speed_deg_s <= 0.0:
                raise ValueError("sector scan speed must be positive")

        self.radar_id = radar_id
        self.frequency_hz = frequency_hz
        self.power_watts = power_watts
        self.antenna_gain_db = antenna_gain_db
        self.beamwidth_rad = np.radians(beamwidth_deg)
        self.beamwidth_el_rad = np.radians(beamwidth_el_deg)
        self.scan_rate_rpm = scan_rate_rpm
        self.prf_hz = prf_hz
        self.pulse_width_s = pulse_width_s
        self.receiver_bandwidth_hz = receiver_bandwidth_hz
        self.noise_figure_db = noise_figure_db
        self.antenna_temperature_k = antenna_temperature_k
        self.system_losses_db = system_losses_db
        self.polarization_tilt_deg = polarization_tilt_deg
        self.sidelobe_level_db = sidelobe_level_db
        self.scan_type = scan_type
        self.sector_az_min_rad = np.radians(sector_az_min_deg)
        self.sector_az_max_rad = np.radians(sector_az_max_deg)
        self.scan_speed_deg_s = scan_speed_deg_s
        self.stare_azimuth_rad = np.radians(stare_azimuth_deg)
        if elevation_pattern not in ("stacked", "csc2", "pencil"):
            raise ValueError("elevation_pattern must be 'stacked', 'csc2' or 'pencil'")
        if not elevation_min_deg < elevation_max_deg:
            raise ValueError("elevation_min_deg must be below elevation_max_deg")
        if instrumented_range_m is not None and instrumented_range_m <= 0.0:
            raise ValueError("instrumented_range_m must be positive")
        if any(interval <= 0.0 for interval in prf_stagger):
            raise ValueError("prf_stagger intervals must be positive")
        self.elevation_pattern = elevation_pattern
        self.elevation_boresight_rad = np.radians(elevation_boresight_deg)
        self.elevation_min_rad = np.radians(elevation_min_deg)
        self.elevation_max_rad = np.radians(elevation_max_deg)
        self.resolve_range_ambiguity = bool(resolve_range_ambiguity)
        self._instrumented_range_m = instrumented_range_m
        self.prf_stagger = tuple(float(v) for v in prf_stagger)
        if azimuth_pattern not in PATTERN_KINDS:
            raise ValueError(f"azimuth_pattern must be one of {PATTERN_KINDS}")
        self.azimuth_pattern = azimuth_pattern
        if modulation not in MODULATIONS:
            raise ValueError(f"modulation must be one of {MODULATIONS}")
        self.modulation = modulation

        # Kinematic state
        if velocity is None:
            velocity = np.zeros(3)

        self.state = KinematicState(
            position=np.asarray(position, dtype=np.float64),
            velocity=np.asarray(velocity, dtype=np.float64),
        )

        # Antenna pointing, azimuth clockwise from North
        self.antenna_elevation = 0.0  # Current elevation [rad]
        self._sector_direction = 1.0
        if scan_type == ScanType.SECTOR:
            self.antenna_azimuth = self.sector_az_min_rad
        elif scan_type == ScanType.STARE:
            self.antenna_azimuth = self.stare_azimuth_rad
        else:
            self.antenna_azimuth = 0.0
        self.previous_antenna_azimuth = self.antenna_azimuth
        # Beam sweeps of the last update: (start azimuth, signed sweep angle) [rad]
        self.swept_legs: List[Tuple[float, float]] = []

    def update(self, dt: float) -> None:
        """
        Update radar state (position and antenna rotation).

        Args:
            dt: Time step [s]
        """
        # Update position if moving
        if np.any(self.state.velocity != 0):
            new_pos, _ = _update_kinematics_cv(
                self.state.position, self.state.velocity, dt
            )
            self.state.position = new_pos

        self.previous_antenna_azimuth = self.antenna_azimuth
        if self.scan_type == ScanType.CIRCULAR:
            sweep = self.scan_rate_rpm * 2 * np.pi / 60 * dt  # clockwise
            self.swept_legs = [(self.antenna_azimuth, sweep)] if sweep > 0.0 else []
            self.antenna_azimuth = (self.antenna_azimuth + sweep) % (2 * np.pi)
        elif self.scan_type == ScanType.SECTOR:
            assert self.scan_speed_deg_s is not None  # set in __init__ for sector scans
            self.swept_legs = self._advance_sector(np.radians(self.scan_speed_deg_s) * dt)
        else:
            self.swept_legs = []

    def _advance_sector(self, sweep: float) -> List[Tuple[float, float]]:
        """Move the beam along the sector raster, reversing at the limits."""
        legs = []
        angle = wrap_to_pi(self.antenna_azimuth)
        while sweep > 1e-12:
            limit = self.sector_az_max_rad if self._sector_direction > 0 else self.sector_az_min_rad
            room = (limit - angle) * self._sector_direction
            if room <= 1e-12:
                self._sector_direction = -self._sector_direction
                continue
            step = min(room, sweep)
            legs.append((angle, self._sector_direction * step))
            angle += self._sector_direction * step
            sweep -= step
        self.antenna_azimuth = angle
        return legs

    @property
    def revisit_period_s(self) -> float:
        """Time between consecutive looks at a fixed azimuth (nominal) [s]."""
        if self.scan_type == ScanType.CIRCULAR and self.scan_rate_rpm > 0.0:
            return 60.0 / self.scan_rate_rpm
        if self.scan_type == ScanType.SECTOR:
            width_deg = np.degrees(self.sector_az_max_rad - self.sector_az_min_rad)
            return 2.0 * width_deg / self.scan_speed_deg_s
        return 0.0

    @property
    def unambiguous_range_m(self) -> float:
        return SPEED_OF_LIGHT / (2.0 * self.prf_hz)

    @property
    def instrumented_range_m(self) -> float:
        """Largest range the receiver displays: the unambiguous range unless set."""
        if self._instrumented_range_m is not None:
            return self._instrumented_range_m
        return self.unambiguous_range_m

    @property
    def scan_rate_rad_s(self) -> float:
        """Angular speed of the beam; zero for a staring antenna."""
        if self.scan_type == ScanType.CIRCULAR:
            return self.scan_rate_rpm * 2.0 * np.pi / 60.0
        if self.scan_type == ScanType.SECTOR and self.scan_speed_deg_s is not None:
            return float(np.radians(self.scan_speed_deg_s))
        return 0.0

    def azimuth_gain(self, offset_rad: float) -> float:
        """One-way power gain ``offset_rad`` off the beam axis in azimuth, relative to the peak."""
        return float(
            AntennaPattern(
                float(np.degrees(self.beamwidth_rad)), self.sidelobe_level_db, self.azimuth_pattern
            ).gain(float(offset_rad))
        )

    def elevation_gain(self, elevation_rad: float) -> float:
        """One-way power gain toward ``elevation_rad`` relative to the peak gain."""
        if not self.elevation_min_rad <= elevation_rad <= self.elevation_max_rad:
            return 0.0 if self.elevation_pattern == "stacked" else 10.0 ** (self.sidelobe_level_db / 10.0)
        if self.elevation_pattern == "stacked":
            return 1.0
        floor = 10.0 ** (self.sidelobe_level_db / 10.0)
        offset = elevation_rad - self.elevation_boresight_rad
        gaussian = float(np.exp(-4.0 * np.log(2.0) * (offset / self.beamwidth_el_rad) ** 2))
        if self.elevation_pattern == "pencil" or offset <= 0.0:
            return max(gaussian, floor)
        # Cosecant-squared: flat for half a beamwidth above the axis, then shaped.
        shaped_from = max(self.elevation_boresight_rad + 0.5 * self.beamwidth_el_rad, 1e-3)
        if elevation_rad <= shaped_from:
            return 1.0
        return max(float((np.sin(shaped_from) / np.sin(elevation_rad)) ** 2), floor)

    def beam_swept(self, azimuth_rad: float) -> bool:
        """
        True if the beam centre crossed ``azimuth_rad`` during the last update.

        Each azimuth is crossed once per circular revolution (twice per sector
        cycle), giving one detection opportunity per pass. A staring or
        non-rotating antenna looks at whatever lies inside its main lobe.
        """
        if not self.swept_legs:
            return abs(wrap_to_pi(azimuth_rad - self.antenna_azimuth)) <= 0.5 * self.beamwidth_rad
        for start, sweep in self.swept_legs:
            if abs(sweep) >= 2.0 * np.pi:
                return True
            if sweep > 0.0:
                offset = (azimuth_rad - start) % (2.0 * np.pi)
            else:
                offset = (start - azimuth_rad) % (2.0 * np.pi)
            if 0.0 < offset <= abs(sweep):
                return True
        return False

    def calculate_target_geometry(
        self, target_position: np.ndarray, target_velocity: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Calculate relative geometry to a target (ENU frame).

        Returns:
            Dict with slant range, azimuth (clockwise from North, (-π, π]),
            elevation and radial velocity (positive = receding)
        """
        delta = np.asarray(target_position, dtype=np.float64) - self.state.position
        range_m, azimuth, elevation = polar_from_enu(delta)

        # Radial velocity (if target has velocity)
        radial_velocity = 0.0
        if target_velocity is not None and range_m > 1e-6:
            relative_vel = target_velocity - self.state.velocity
            range_unit = delta / range_m
            radial_velocity = np.dot(relative_vel, range_unit)

        return {
            "range_m": range_m,
            "azimuth_rad": azimuth,
            "azimuth_deg": np.degrees(azimuth),
            "elevation_rad": elevation,
            "elevation_deg": np.degrees(elevation),
            "radial_velocity_mps": radial_velocity,
        }

    def is_target_in_beam(self, target_position: np.ndarray) -> bool:
        """
        Check if target is within antenna beam.

        Args:
            target_position: Target position [x, y, z]

        Returns:
            True if target is in beam
        """
        geom = self.calculate_target_geometry(target_position)

        az_diff = abs(wrap_to_pi(geom["azimuth_rad"] - self.antenna_azimuth))
        el_diff = abs(geom["elevation_rad"] - self.antenna_elevation)

        # Check if within beamwidth
        return bool(
            az_diff <= self.beamwidth_rad / 2 and el_diff <= self.beamwidth_el_rad / 2
        )

    @property
    def position(self) -> np.ndarray:
        """Current radar position [m]."""
        return self.state.position

    @property
    def wavelength(self) -> float:
        """Wavelength [m]."""
        return SPEED_OF_LIGHT / self.frequency_hz

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "radar_id": self.radar_id,
            "position": self.state.position.tolist(),
            "velocity": self.state.velocity.tolist(),
            "frequency_hz": self.frequency_hz,
            "power_watts": self.power_watts,
            "antenna_gain_db": self.antenna_gain_db,
            "beamwidth_deg": np.degrees(self.beamwidth_rad),
            "beamwidth_el_deg": np.degrees(self.beamwidth_el_rad),
            "scan_rate_rpm": self.scan_rate_rpm,
            "prf_hz": self.prf_hz,
            "pulse_width_s": self.pulse_width_s,
            "receiver_bandwidth_hz": self.receiver_bandwidth_hz,
            "noise_figure_db": self.noise_figure_db,
            "antenna_temperature_k": self.antenna_temperature_k,
            "system_losses_db": self.system_losses_db,
            "polarization_tilt_deg": self.polarization_tilt_deg,
            "sidelobe_level_db": self.sidelobe_level_db,
            "scan_type": self.scan_type.value,
            "sector_az_min_deg": float(np.degrees(self.sector_az_min_rad)),
            "sector_az_max_deg": float(np.degrees(self.sector_az_max_rad)),
            "scan_speed_deg_s": self.scan_speed_deg_s,
            "stare_azimuth_deg": float(np.degrees(self.stare_azimuth_rad)),
            "elevation_pattern": self.elevation_pattern,
            "elevation_boresight_deg": float(np.degrees(self.elevation_boresight_rad)),
            "elevation_min_deg": float(np.degrees(self.elevation_min_rad)),
            "elevation_max_deg": float(np.degrees(self.elevation_max_rad)),
            "resolve_range_ambiguity": self.resolve_range_ambiguity,
            "instrumented_range_m": self.instrumented_range_m,
            "prf_stagger": list(self.prf_stagger),
            "azimuth_pattern": self.azimuth_pattern,
            "modulation": self.modulation,
        }


@dataclass
class SimulationState:
    """
    Complete simulation state at a point in time.

    Contains radar, all targets, and simulation metadata.
    """

    time: float = 0.0
    radar: Optional[Radar] = None
    targets: Dict[int, Target] = field(default_factory=dict)
    detections: Dict[int, bool] = field(default_factory=dict)
    snr_values: Dict[int, float] = field(default_factory=dict)
    terrain_masked: Dict[int, bool] = field(default_factory=dict)

    def add_target(self, target: Target) -> None:
        """Add a target to the simulation."""
        self.targets[target.target_id] = target

    def remove_target(self, target_id: int) -> None:
        """Remove a target from the simulation."""
        if target_id in self.targets:
            del self.targets[target_id]

    def update_all(self, dt: float) -> None:
        """Update all objects by one time step."""
        self.time += dt

        if self.radar:
            self.radar.update(dt)

        for target in self.targets.values():
            if target.is_active(self.time):
                # Only the time since deployment counts in the deployment step.
                target.update(min(dt, self.time - target.active_from_s))
