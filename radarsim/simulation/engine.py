"""
Simulation Engine

Main time-stepping loop for radar simulation execution.

Features:
    - Discrete time evolution
    - Physics integration (radar equation, atmospheric loss)
    - Detection logic with probability of detection
    - Truth vs Measured data logging

Reference: Skolnik, "Radar Handbook", 3rd Ed., Chapter 2
"""

import collections
import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from radarsim.physics.clutter import ClutterModel
from radarsim.physics.constants import SPEED_OF_LIGHT
from radarsim.physics.dwell import (
    apparent_range_m,
    beam_shape_loss_db,
    binary_integration_pd,
    eclipsing_factor,
    hits_per_scan,
    independent_samples,
    integration_improvement_factor,
    mti_response,
    optimum_binary_m,
)
from radarsim.physics.ecm import (
    DRFMConfig,
    DRFMJammer,
    DRFMState,
    ECMSimulator,
    apply_receiver_hard_limiter,
    jammer_received_power_watts,
)
from radarsim.physics.geometry import azimuth_from_enu, enu_from_polar, wrap_to_pi
from radarsim.physics.metrics import calculate_pd_swerling, cfar_loss_for_dwell_db
from radarsim.physics.propagation import (
    beyond_horizon,
    grazing_angle_rad,
    propagation_factor,
    sea_permittivity,
    sea_rms_height_m,
    slant_path_gas_attenuation_db,
)
from radarsim.physics.radar_equation import (
    RadarParameters,
    calculate_received_power,
    calculate_snr,
    noise_power_watts,
)
from radarsim.physics.rain import ITU_R_P838
from radarsim.physics.rcs import SwerlingModel
from radarsim.physics.terrain import TerrainMap
from radarsim.signal.pulse_doppler import PulseDopplerProcessor, RangeDopplerMap
from radarsim.tracking import Plot, TrackManager
from radarsim.tracking.monopulse import MonopulseEstimator

from .events import JAMMED_LOSS_DB, EventKind, SimEvent
from .network_manager import FusedTrack, JammerFix, NetworkManager, NetworkTrack, StrobeReport
from .objects import MotionModel, Radar, SimulationState, Target


@dataclass
class DetectionResult:
    """
    Detection result for a single target at a point in time.

    Contains both truth (ground truth) and measured (with noise) data.
    """

    target_id: int
    time: float

    # Truth data (exact values)
    true_range_m: float
    true_azimuth_rad: float
    true_elevation_rad: float
    true_velocity_mps: float
    true_rcs_m2: float

    # Measured data (with noise)
    measured_range_m: float
    measured_azimuth_rad: float
    measured_elevation_rad: float

    # Detection status
    snr_db: float
    is_detected: bool
    pd: float  # Probability of detection

    illuminated: bool = True  # Beam swept the target during this step
    terrain_masked: bool = False  # No line of sight (terrain or the horizon)
    below_horizon: bool = False
    apparent_range_m: float = float("nan")  # Range the receiver assigns to the echo
    range_trip: int = 0  # Pulses transmitted between this echo's pulse and its return
    pulses_integrated: int = 1
    beam_shape_loss_db: float = 0.0
    elevation_pattern_loss_db: float = 0.0
    propagation_factor_db: float = 0.0  # Multipath, 40 log10(F)
    eclipsing_loss_db: float = 0.0
    mti_response_db: float = 0.0
    range_sigma_m: float = float("nan")  # 1-sigma accuracy of this measurement
    azimuth_sigma_rad: float = float("nan")
    elevation_sigma_rad: float = float("nan")  # nan: the plot carries no elevation
    atmospheric_loss_db: float = 0.0
    rain_attenuation_db: float = 0.0
    surface_clutter_loss_db: float = 0.0
    surface_sigma0_db: Optional[float] = None
    surface_cell_area_m2: float = 0.0
    surface_clutter_rcs_m2: float = 0.0
    surface_clutter_model: str = "disabled"
    rain_clutter_loss_db: float = 0.0
    pulse_compression_gain_db: float = 0.0
    jammer_jsr_db: Optional[float] = None
    jammer_loss_db: float = 0.0
    receiver_input_power_dbm: Optional[float] = None
    receiver_headroom_db: Optional[float] = None
    receiver_clipping_loss_db: float = 0.0
    receiver_overloaded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "target_id": self.target_id,
            "time": self.time,
            "true_range_m": self.true_range_m,
            "true_azimuth_deg": np.degrees(self.true_azimuth_rad),
            "true_elevation_deg": np.degrees(self.true_elevation_rad),
            "measured_range_m": self.measured_range_m,
            "measured_azimuth_deg": np.degrees(self.measured_azimuth_rad),
            "snr_db": self.snr_db,
            "is_detected": self.is_detected,
            "pd": self.pd,
            "illuminated": self.illuminated,
            "terrain_masked": self.terrain_masked,
            "below_horizon": self.below_horizon,
            "apparent_range_m": self.apparent_range_m,
            "range_trip": self.range_trip,
            "pulses_integrated": self.pulses_integrated,
            "beam_shape_loss_db": self.beam_shape_loss_db,
            "elevation_pattern_loss_db": self.elevation_pattern_loss_db,
            "propagation_factor_db": self.propagation_factor_db,
            "eclipsing_loss_db": self.eclipsing_loss_db,
            "mti_response_db": self.mti_response_db,
            "atmospheric_loss_db": self.atmospheric_loss_db,
            "rain_attenuation_db": self.rain_attenuation_db,
            "surface_clutter_loss_db": self.surface_clutter_loss_db,
            "surface_sigma0_db": self.surface_sigma0_db,
            "surface_cell_area_m2": self.surface_cell_area_m2,
            "surface_clutter_rcs_m2": self.surface_clutter_rcs_m2,
            "surface_clutter_model": self.surface_clutter_model,
            "rain_clutter_loss_db": self.rain_clutter_loss_db,
            "pulse_compression_gain_db": self.pulse_compression_gain_db,
            "jammer_jsr_db": self.jammer_jsr_db,
            "jammer_loss_db": self.jammer_loss_db,
            "receiver_input_power_dbm": self.receiver_input_power_dbm,
            "receiver_headroom_db": self.receiver_headroom_db,
            "receiver_clipping_loss_db": self.receiver_clipping_loss_db,
            "receiver_overloaded": self.receiver_overloaded,
        }


@dataclass
class FalseTarget:
    """
    ECM-generated false target (Chaff, DRFM ghost, Decoy).

    These are radar returns from countermeasures that appear as
    additional targets on the radar display.

    Attributes:
        position: [x, y, z] position [m]
        velocity: [vx, vy, vz] velocity [m/s]
        rcs_m2: Radar cross section [m²]
        ecm_type: Type of ECM (chaff, drfm, decoy)
        parent_target_id: ID of the real target that deployed this
        creation_time: Simulation time when created [s]
        lifetime_s: How long the false target persists [s]
    """

    position: np.ndarray
    velocity: np.ndarray
    rcs_m2: float
    ecm_type: str  # 'chaff', 'drfm', 'decoy', 'noise'
    parent_target_id: int
    creation_time: float
    lifetime_s: float = 60.0

    # Unique ID for this false target
    false_id: int = -1
    last_look_time: float = float("-inf")

    def is_expired(self, current_time: float) -> bool:
        """Check if false target has expired."""
        return (current_time - self.creation_time) > self.lifetime_s

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for UI."""
        return {
            "target_id": self.false_id,
            "position": self.position.tolist(),
            "velocity": self.velocity.tolist(),
            "rcs_m2": self.rcs_m2,
            "ecm_type": self.ecm_type,
            "is_false_target": True,
            "parent_id": self.parent_target_id,
        }


@dataclass
class SimulationLog:
    """
    Complete simulation log with all detection results.
    """

    detection_history: List[DetectionResult] = field(default_factory=list)

    # Statistics
    total_opportunities: int = 0
    total_detections: int = 0

    @property
    def detection_ratio(self) -> float:
        """Overall detection ratio."""
        if self.total_opportunities == 0:
            return 0.0
        return self.total_detections / self.total_opportunities

    def add_result(self, result: DetectionResult) -> None:
        """Add a detection result to the log."""
        self.detection_history.append(result)
        self.total_opportunities += 1
        if result.is_detected:
            self.total_detections += 1

    def get_target_history(self, target_id: int) -> List[DetectionResult]:
        """Get detection history for a specific target."""
        return [r for r in self.detection_history if r.target_id == target_id]


# Number of events kept in SimulationEngine.event_log.
EVENT_LOG_LENGTH = 5000

# ECM mode in which every jammer uses its own technique.
ECM_PER_TARGET = "per_target"

# Euclidean pre-gate for confirmed-track association [m]; the chi-square gate
# does the statistical work, this only bounds the search.
TRACK_GATE_DISTANCE_M = 5000.0

# Shortest time a track may coast without an update before it is dropped [s].
MIN_TRACK_COAST_TIME_S = 3.0

# SNR reported for a target hidden by terrain [dB].
MASKED_SNR_DB = -100.0

# Rain height h_R = h_0 + 0.36 km with a mid-latitude 0 deg C isotherm h_0 = 3 km.
# Reference: ITU-R P.839-4.
DEFAULT_RAIN_HEIGHT_M = 3360.0

# Clutter velocity spread sigma_v: wooded land in light wind and sea clutter.
# Reference: Nathanson, "Radar Design Principles", 2nd Ed., Table 7.5 / Ch. 7.
LAND_CLUTTER_SIGMA_V_MPS = 0.25
SEA_CLUTTER_SIGMA_V_MPS = 1.0

# Velocity spread of rain echoes (turbulence and wind shear across the beam);
# a mid value of the 1 to 4 m/s Nathanson (1991) tabulates for precipitation.
RAIN_CLUTTER_SIGMA_V_MPS = 2.0

# The rain reflectivity eta = pi^5 |K|^2 Z / lambda^4 assumes drops much smaller
# than the wavelength; above about X band the larger drops leave that regime.
RAIN_RAYLEIGH_MAX_FREQUENCY_GHZ = 12.0

# Angle accuracy sigma = theta_3 / (k sqrt(2 SNR)); k = 1.6 is the slope of a
# beam-splitting estimate on a scanning beam (Barton 2005, radar measurement).
ANGLE_ERROR_SLOPE = 1.6
# Jammer noise over receiver noise, beam on the jammer, that paints a strobe (6 dB).
STROBE_MIN_JNR = 10.0**0.6

# Target ids carried by plots that no target produced: noise and clutter.
FALSE_ALARM_ID = -1
CLUTTER_PLOT_ID = -2

# Range bins in which the clutter false-alarm rate is evaluated along a beam.
CLUTTER_ALARM_RANGE_BINS = 24

# Largest fast-time record of the range-Doppler map.
PULSE_DOPPLER_MAX_RANGE_BINS = 2048

# Noise and clutter plots drawn in one step at most; a guard against settings
# that would bury the display and the tracker.
MAX_FALSE_ALARMS_PER_STEP = 64
MAX_CLUTTER_ALARMS_PER_STEP = 12

# Frequency-agile band the barrage jammer must cover, as a carrier fraction.
FREQUENCY_AGILITY_BANDWIDTH_FRACTION = 0.1

@dataclass(frozen=True)
class ClutterSector:
    """
    Region of the surface with its own terrain class.

    Azimuths run clockwise from North; the sector spans start -> end clockwise.
    ``sigma0_adjustment_db`` is added to the model sigma0 (e.g. a measured
    calibration offset).
    """

    azimuth_start_deg: float
    azimuth_end_deg: float
    range_start_m: float
    range_end_m: float
    terrain_type: str
    sigma0_adjustment_db: float = 0.0

    def contains(self, azimuth_rad: float, range_m: float) -> bool:
        if not self.range_start_m <= range_m <= self.range_end_m:
            return False
        width = (self.azimuth_end_deg - self.azimuth_start_deg) % 360.0
        offset = (np.degrees(azimuth_rad) - self.azimuth_start_deg) % 360.0
        return offset <= width


@dataclass(frozen=True)
class CFARConfig:
    """Adaptive-threshold detector configuration (loss applied to every look)."""

    cfar_type: str = "CA"
    reference_cells: int = 16
    guard_cells: int = 2


# Oh-1992 bare-soil model validity: 10-70 deg incidence = 20-80 deg grazing.
OH1992_MIN_GRAZING_RAD = np.radians(20.0)
OH1992_MAX_GRAZING_RAD = np.radians(80.0)
# Frequency and roughness limits of the same model (Oh, Sarabandi & Ulaby 1992).
OH1992_MIN_FREQUENCY_GHZ = 1.0
OH1992_MAX_FREQUENCY_GHZ = 10.0
OH1992_MIN_KS = 0.1
OH1992_MAX_KS = 6.0

# Band of the NRL sea-reflectivity model (Gregers-Hansen & Mital 2012).
NRL_MIN_FREQUENCY_GHZ = 0.5
NRL_MAX_FREQUENCY_GHZ = 35.0

# A jammer renews its false targets at this interval [s].
FALSE_TARGET_REFRESH_S = 1.0

# Detections kept for the display between two frames.
PENDING_PLOT_LIMIT = 4096


def _is_water(terrain_type: str) -> bool:
    name = terrain_type.lower()
    return "sea" in name or "water" in name


class SimulationEngine:
    """
    Main simulation engine - the heartbeat of the radar simulation.

    Orchestrates time evolution, physics calculations, and detection logic.

    Reference: Skolnik, "Radar Handbook", 3rd Ed.
    """

    def __init__(
        self,
        radar: Radar,
        targets: List[Target] = None,
        dt: float = 0.01,
        enable_atmospheric: bool = True,
        detection_threshold_db: float = 13.0,
        range_noise_std_m: float = 50.0,
        angle_noise_std_rad: float = 0.001,
        terrain: "TerrainMap" = None,
        probability_false_alarm: float = 1e-6,
        pulses_integrated: int = 1,
        atmospheric_temperature_c: float = 15.0,
        atmospheric_pressure_hpa: float = 1013.25,
        water_vapor_density_g_m3: float = 7.5,
        enable_clutter: bool = False,
        terrain_type: str = "rural",
        sea_state: int = 3,
        rain_rate_mm_hr: float = 0.0,
        receiver_full_scale_dbm: float = -20.0,
        ground_model: str = "gamma",
        land_gamma_db: Optional[float] = None,
        ground_relative_permittivity: complex = complex(8.0, -0.8),
        ground_rms_height_m: float = 0.01,
        seed: Optional[int] = None,
        scan_gated_detection: bool = True,
        rain_height_m: float = DEFAULT_RAIN_HEIGHT_M,
        clutter_velocity_spread_mps: Optional[float] = None,
        clutter_sectors: Optional[List[ClutterSector]] = None,
        cfar: Optional[CFARConfig] = None,
        earth_curvature: bool = True,
    ):
        """
        Initialize simulation engine.

        Args:
            radar: Radar object
            targets: List of Target objects
            dt: Time step [s]
            enable_atmospheric: Enable ITU-R atmospheric loss
            detection_threshold_db: Legacy nominal SNR threshold retained for compatibility
            range_noise_std_m: Range measurement noise [m]
            angle_noise_std_rad: Angle measurement noise [rad]
            terrain: Optional TerrainMap for LOS calculations
            probability_false_alarm: Probability of false alarm per resolution cell
            pulses_integrated: Pulses integrated by the square-law detector
            atmospheric_temperature_c: Path temperature [degrees Celsius]
            atmospheric_pressure_hpa: Barometric (total) path pressure [hPa]
            water_vapor_density_g_m3: Water-vapor density [g/m^3]
            enable_clutter: Enable surface and volume clutter losses
            terrain_type: Surface classification used by the clutter model
            sea_state: Douglas sea-state index from 0 through 6
            rain_rate_mm_hr: Rain rate [mm/h]
            receiver_full_scale_dbm: Complex-envelope hard-limiter threshold [dBm]
            ground_model: Land reflectivity model, either gamma or oh1992
            land_gamma_db: Measured or calibrated gamma value for the gamma model [dB]
            ground_relative_permittivity: Passive complex soil permittivity eps'-j eps''
            ground_rms_height_m: RMS soil surface height used by Oh-1992 [m]
            seed: Seed for every random draw (None = non-reproducible)
            scan_gated_detection: Detect a target only while the beam sweeps it
            rain_height_m: Top of the rain layer (ITU-R P.839) [m]
            clutter_velocity_spread_mps: Clutter spectrum std-dev for MTI
                (None = land/sea default by terrain type)
            clutter_sectors: Regions overriding ``terrain_type`` (first match wins)
            cfar: Adaptive-threshold detector; its CFAR loss is applied to Pd
            earth_curvature: Smooth 4/3-Earth horizon and grazing angles. Off, the
                surface is a plane through z = 0 (bench geometries with the
                antenna at the origin)
        """
        if dt <= 0.0:
            raise ValueError("dt must be greater than zero")
        if not 0.0 < probability_false_alarm < 1.0:
            raise ValueError("probability_false_alarm must be between 0 and 1")
        if pulses_integrated < 1:
            raise ValueError("pulses_integrated must be at least 1")
        if atmospheric_pressure_hpa <= 0.0:
            raise ValueError("atmospheric_pressure_hpa must be greater than zero")
        if water_vapor_density_g_m3 < 0.0 or rain_rate_mm_hr < 0.0:
            raise ValueError("water-vapor density and rain rate cannot be negative")
        if not 0 <= sea_state <= 6:
            raise ValueError("sea_state must be between 0 and 6")
        ground_model = ground_model.lower()
        if ground_model not in {"gamma", "oh1992"}:
            raise ValueError("ground_model must be 'gamma' or 'oh1992'")
        if ground_relative_permittivity.real <= 1.0 or ground_relative_permittivity.imag > 0.0:
            raise ValueError("ground_relative_permittivity must use eps'-j eps''")
        if ground_rms_height_m <= 0.0:
            raise ValueError("ground_rms_height_m must be greater than zero")
        if rain_height_m <= 0.0:
            raise ValueError("rain_height_m must be greater than zero")
        if clutter_velocity_spread_mps is not None and clutter_velocity_spread_mps <= 0.0:
            raise ValueError("clutter_velocity_spread_mps must be positive")

        self.radar = radar
        self.targets = targets or []
        self.dt = dt
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        # Noise plots draw from their own stream, so switching them on or off
        # leaves the detections of the targets as they were.
        self._alarm_rng = self._spawn_alarm_rng(seed)
        self.scan_gated_detection = scan_gated_detection
        self.earth_curvature = earth_curvature
        self.rain_height_m = rain_height_m
        self.clutter_velocity_spread_mps = clutter_velocity_spread_mps
        self.clutter_sectors: List[ClutterSector] = list(clutter_sectors or [])
        self.cfar = cfar

        # Snapshots for reset()
        self._initial_radar_state = copy.deepcopy(radar.state)
        self._initial_antenna_azimuth = radar.antenna_azimuth
        self._initial_target_states = {
            target.target_id: copy.deepcopy(target.state) for target in self.targets
        }
        self.enable_atmospheric = enable_atmospheric
        self.detection_threshold_db = detection_threshold_db
        self.range_noise_std = range_noise_std_m
        self.angle_noise_std = angle_noise_std_rad
        self.probability_false_alarm = probability_false_alarm
        self.pulses_integrated = int(pulses_integrated)
        self.atmospheric_temperature_c = atmospheric_temperature_c
        self.atmospheric_pressure_hpa = atmospheric_pressure_hpa
        self.water_vapor_density_g_m3 = water_vapor_density_g_m3

        # Terrain for line-of-sight calculations
        self.terrain = terrain
        self.enable_terrain_masking = terrain is not None

        # Simulation state
        self.current_time = 0.0
        self.state = SimulationState(radar=radar)
        for target in self.targets:
            self.state.add_target(target)

        # Logging
        self.log = SimulationLog()

        # Radar parameters are accessed dynamically via self._radar_params property
        # to ensure real-time synchronization with self.radar changes.

        # ECM false targets (chaff, DRFM ghosts, decoys)
        self.false_targets: List[FalseTarget] = []
        self._next_false_id = 1000  # IDs start at 1000 to distinguish from real targets

        # ═══ PERFORMANCE: Hard limit to prevent freezing ═══
        self.MAX_FALSE_TARGETS = 20  # Never exceed this count

        # ECM state
        self.ecm_active = False
        # ECM_PER_TARGET: every jammer uses its own technique (target.ecm_type);
        # any other value overrides all jammers ('noise_barrage', 'drfm', ...).
        self.ecm_type = ECM_PER_TARGET
        self.ecm_activation_time = 0.0  # When ECM was activated (for RGPO drift)
        self._ecm_simulator = ECMSimulator(radar_wavelength=radar.wavelength)
        self._drfm_jammers: Dict[int, DRFMJammer] = {}

        # ═══ TRACK-WHILE-SCAN (TWS) ═══
        # Last full evaluation per target, reused between beam passes
        self._last_looks: Dict[int, DetectionResult] = {}

        self.tracks: list = []
        # Events raised during the last step, and a bounded history of all events
        self.events: List[SimEvent] = []
        self.event_log: collections.deque[SimEvent] = collections.deque(
            maxlen=EVENT_LOG_LENGTH
        )
        self._detected_once: set = set()
        self._detected_last_look: set = set()
        self._masked_targets: set = set()
        self._jammed_targets: set = set()
        self._track_status: Dict[int, str] = {}
        self._announced_tracks: set = set()
        self.track_manager = TrackManager(
            gate_distance=TRACK_GATE_DISTANCE_M,
            max_misses=3,  # Missed scans before a confirmed track is dropped
            confirm_hits=3,  # Consecutive scan hits to confirm
            process_noise=10.0,  # CWNA acceleration noise [m/s^2]
            measurement_noise=max(range_noise_std_m, 1.0),
        )
        self.enable_tracking = True

        # Other radars watching the same scene (see ``add_peer``). They are
        # engines of their own that follow this one's clock and targets.
        self.peers: List[SimulationEngine] = []
        self.leader: Optional[SimulationEngine] = None
        self.network: Optional[NetworkManager] = None
        self.fused_tracks: List[FusedTrack] = []
        self.jammer_fixes: List[JammerFix] = []
        self.strobes: List[StrobeReport] = []  # bearings measured this step
        self.view_index = 0  # which radar of the network the displays show
        self._located_jammers: set = set()

        # ═══ ADVANCED MODULE STATE (LPI & Fusion) ═══
        # These are set by the GUI via SimulationThread.set_lpi_mode() / set_fusion_mode()
        self.lpi_enabled = False
        self.lpi_technique = "FHSS"  # 'FHSS', 'DSSS', 'Costas'
        self.fusion_enabled = False
        self.fusion_method = "covariance_intersection"

        # Clutter, MTI, and ECCM state
        # Clutter: Adds environmental noise (ground/sea clutter)
        self.clutter_enabled = enable_clutter
        self.terrain_type = terrain_type
        self.sea_state = sea_state
        self.rain_rate_mm_hr = rain_rate_mm_hr
        self.receiver_full_scale_dbm = receiver_full_scale_dbm
        self.ground_model = ground_model
        self.land_gamma_db = land_gamma_db
        self.ground_relative_permittivity = ground_relative_permittivity
        self.ground_rms_height_m = ground_rms_height_m
        problems = self.configuration_problems()
        if problems:
            raise ValueError("; ".join(problems))

        # MTI: an n-delay canceller ahead of the detector (see dwell.mti_response)
        self.mti_enabled = False
        self.mti_order = 1

        # Two-ray multipath over the surface (see propagation.propagation_factor);
        # the rms height defaults to the sea state or the ground roughness.
        self.multipath_enabled = False
        self.multipath_rms_height_m: Optional[float] = None

        # Threshold crossings by noise alone become plots and reach the tracker.
        self.false_alarms_enabled = True

        # Amplitude statistics of the surface clutter, which set how often it
        # crosses the threshold: Weibull shape of land clutter (2 = Rayleigh)
        # and K shape of sea clutter (None = empirical fit, see sea_k_shape).
        self.clutter_weibull_shape = 2.0
        self.clutter_k_shape: Optional[float] = None
        # Off, the threshold is taken to hold the design Pfa in clutter as it does
        # in noise. On, it is the threshold of a detector designed for Gaussian
        # interference, and the clutter crosses it far more often.
        self.clutter_alarms_enabled = False
        self._clutter_alarm_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._clutter_alarm_signature: Tuple = ()

        # "noncoherent": the detector sums the pulses of the dwell;
        # "binary": M-of-N second threshold (binary_m None = optimum M).
        self.integration_mode = "noncoherent"
        self.binary_m: Optional[int] = None

        # ECCM: Electronic Counter-Countermeasures
        self.frequency_agility_enabled = False
        self.base_frequency_hz = radar.frequency_hz  # Store original frequency

        # Monopulse angle measurement (replaces the fixed angle noise when enabled)
        self.monopulse_enabled = False
        self._monopulse: Optional[MonopulseEstimator] = None

        # Frame counter for throttled signal processing and display updates
        self._frame_count = 0

        # Pulse-Doppler processing
        self.pulse_doppler_enabled = False
        self._pd_processor: Optional[PulseDopplerProcessor] = None
        self._rd_map: Optional[RangeDopplerMap] = None
        self._pd_mti_order = 0  # MTI canceller order
        self._pd_n_pulses = 64  # Coherent pulses per CPI
        self._pd_prf_hz = radar.prf_hz
        self._pd_key: Tuple[float, ...] = ()
        # Looks and plots made since the last frame was built (see frame.build_frame)
        self.pending_looks: Dict[int, DetectionResult] = {}
        self.pending_plots: collections.deque[DetectionResult] = collections.deque(
            maxlen=PENDING_PLOT_LIMIT
        )
        self._last_false_generation: Dict[int, float] = {}
        self._burned_through: set = set()
        self._warned_models: set = set()
        self._ambiguous_targets: set = set()

    @staticmethod
    def _spawn_alarm_rng(seed: Optional[int]) -> np.random.Generator:
        if seed is None:
            return np.random.default_rng()
        return np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])

    @property
    def seed(self) -> Optional[int]:
        """Seed of the random generator; assigning it restarts the random stream."""
        return self._seed

    @seed.setter
    def seed(self, value: Optional[int]) -> None:
        self._seed = value
        self.rng = np.random.default_rng(value)
        self._alarm_rng = self._spawn_alarm_rng(value)
        for index, peer in enumerate(self.peers, start=1):
            # Each radar has its own receiver noise: its own stream.
            peer.seed = None if value is None else value + index

    @property
    def receiver_full_scale_power_watts(self) -> float:
        return 1e-3 * 10.0 ** (self.receiver_full_scale_dbm / 10.0)

    def configuration_problems(self) -> List[str]:
        """
        Reasons the current settings fall outside a model's validity range.

        Empty when everything is usable. The GUI calls this after each change and
        undoes a change that produces a problem; ``step`` never raises for these.
        """
        problems: List[str] = []
        frequency_ghz = self.radar.frequency_hz / 1e9
        if self.clutter_enabled:
            surfaces = {self.terrain_type} | {s.terrain_type for s in self.clutter_sectors}
            if any(_is_water(name) for name in surfaces) and not (
                NRL_MIN_FREQUENCY_GHZ <= frequency_ghz <= NRL_MAX_FREQUENCY_GHZ
            ):
                problems.append(
                    "The NRL sea-clutter model covers 0.5 to 35 GHz; "
                    f"the radar is at {frequency_ghz:.2f} GHz"
                )
        if not 0.0 < self.probability_false_alarm < 1.0:
            problems.append("The false-alarm probability must lie between 0 and 1")
        if self.pulses_integrated < 1:
            problems.append("At least one pulse must be integrated")
        if getattr(self, "integration_mode", "noncoherent") not in ("noncoherent", "binary"):
            problems.append("integration_mode must be 'noncoherent' or 'binary'")
        if self.radar.pulse_width_s * self.radar.prf_hz >= 1.0:
            problems.append("The pulse is longer than the pulse repetition interval")
        return problems

    def _oh1992_applicable(self, frequency_ghz: float, grazing_rad: float) -> bool:
        """Oh et al. (1992): 1-10 GHz, 20-80 deg grazing, 0.1 <= ks <= 6."""
        if not OH1992_MIN_GRAZING_RAD <= grazing_rad <= OH1992_MAX_GRAZING_RAD:
            return False
        if not OH1992_MIN_FREQUENCY_GHZ <= frequency_ghz <= OH1992_MAX_FREQUENCY_GHZ:
            return False
        ks = 2.0 * np.pi * frequency_ghz * 1e9 / SPEED_OF_LIGHT * self.ground_rms_height_m
        return OH1992_MIN_KS <= ks <= OH1992_MAX_KS

    # ------------------------------------------------------------ network

    def add_peer(self, peer: "SimulationEngine", link_delay_ms: float = 100.0) -> None:
        """
        Add another radar that watches this engine's scene.

        ``peer`` is a complete engine with its own radar, receiver, random
        stream and tracker. From now on it takes its targets, clock and jammer
        switch from this engine and is stepped by it. After every step the
        radars send their established tracks and their bearings on noise
        jammers over a link with ``link_delay_ms`` of delay; the fused picture
        is in ``fused_tracks`` and ``jammer_fixes``.
        """
        if peer is self or peer.leader is not None or peer.peers or self.leader is not None:
            raise ValueError("a peer must be a separate engine that leads and follows no other")
        names = {engine.radar.radar_id for engine in self.network_engines}
        if peer.radar.radar_id in names:
            raise ValueError(f"radar id '{peer.radar.radar_id}' is already in the network")
        if abs(peer.dt - self.dt) > 1e-12:
            raise ValueError("every radar of a network must use the same time step")
        if self.network is None:
            self.network = NetworkManager(link_delay_ms=link_delay_ms)
            self.network.register_node(self.radar.radar_id, self.radar.position[:2])
        peer.leader = self
        peer._adopt_scene(self)
        self.peers.append(peer)
        peer.seed = None if self.seed is None else self.seed + len(self.peers)
        self.network.register_node(peer.radar.radar_id, peer.radar.position[:2])
        # A bearing is renewed once per revolution of the radar that took it.
        slowest = max(engine.radar.revisit_period_s for engine in self.network_engines)
        self.network.max_strobe_age_s = max(2.0, 1.5 * slowest)

    @property
    def network_engines(self) -> List["SimulationEngine"]:
        """This engine and its peers."""
        return [self, *self.peers]

    @property
    def viewed_engine(self) -> "SimulationEngine":
        """The engine of the radar the displays show (``view_index``)."""
        members = self.network_engines
        return members[min(max(self.view_index, 0), len(members) - 1)]

    def _adopt_scene(self, leader: "SimulationEngine") -> None:
        """Take the leader's targets (the same objects) and its jammer switch."""
        ids = {target.target_id for target in leader.targets}
        if self.targets is not leader.targets or set(self.state.targets) != ids:
            self.targets = leader.targets
            self.state.targets = {target.target_id: target for target in leader.targets}
        if (self.ecm_active, self.ecm_type) != (leader.ecm_active, leader.ecm_type):
            self.set_ecm_mode(leader.ecm_active, leader.ecm_type)

    def _strobe_reports(self, jammers: List[Dict[str, Any]]) -> List[StrobeReport]:
        """
        Bearings on the noise jammers the beam swept this step.

        A jammer whose noise stands 6 dB above the receiver's own with the beam
        on it paints a strobe. Its centre is read to the beamwidth over
        1.6 sqrt(2 J/N), as the angle of an echo is, but no better than a
        twentieth of the beamwidth: the strobe of a strong jammer is as wide as
        the main lobe and its edges are set by the pattern, not by noise.
        """
        radar = self.radar
        noise_watts = noise_power_watts(
            radar.antenna_temperature_k, radar.receiver_bandwidth_hz, radar.noise_figure_db
        )
        reports = []
        for jammer in jammers:
            ratio = jammer["on_axis_watts"] / noise_watts
            if ratio < STROBE_MIN_JNR or not self._beam_swept(jammer["azimuth"]):
                continue
            sigma = max(
                radar.beamwidth_rad / (ANGLE_ERROR_SLOPE * np.sqrt(2.0 * ratio)),
                radar.beamwidth_rad / 20.0,
            )
            reports.append(
                StrobeReport(
                    node_id=radar.radar_id,
                    radar_position=np.array(radar.position[:2], dtype=float),
                    bearing_rad=float(jammer["azimuth"] + sigma * self.rng.standard_normal()),
                    timestamp=self.current_time,
                    jsr_db=float(10.0 * np.log10(ratio)),
                    bearing_sigma_rad=float(sigma),
                )
            )
        return reports

    def _network_cycle(self) -> None:
        """Send every radar's tracks and bearings over the link and fuse what has arrived."""
        network = self.network
        assert network is not None
        now = self.current_time
        for engine in self.network_engines:
            node_id = engine.radar.radar_id
            network.nodes[node_id].position_xy = np.array(engine.radar.position[:2], dtype=float)
            if engine.track_manager is not None and engine.enable_tracking:
                tracks = []
                for track in engine.track_manager.get_confirmed_tracks():
                    covariance = np.asarray(track.state.P, dtype=float)[:4, :4]
                    tracks.append(
                        NetworkTrack(
                            track_id=f"{node_id}:{track.id}",
                            node_id=node_id,
                            state=np.asarray(track.state.x, dtype=float)[:4],
                            covariance=0.5 * (covariance + covariance.T),
                            timestamp=now,
                        )
                    )
                network.submit_tracks(node_id, tracks, now)
            if engine.strobes:
                network.submit_strobes(node_id, engine.strobes, now)
        self.fused_tracks = list(network.fuse(now))
        instrumented = max(engine.radar.instrumented_range_m for engine in self.network_engines)
        self.jammer_fixes = list(network.triangulate_jammers(now, max_range_m=2.0 * instrumented))
        for fix in self.jammer_fixes:
            if fix.ambiguous or fix.fix_id in self._located_jammers:
                continue
            self._located_jammers.add(fix.fix_id)
            self._emit(
                EventKind.JAMMER_LOCATED,
                f"Jammer located by {' and '.join(sorted(set(fix.node_ids)))}, "
                f"+/- {fix.sigma_m / 1000.0:.1f} km",
            )

    def add_target(self, target: Target) -> None:
        """Add a target to the simulation."""
        self.targets.append(target)
        self.state.add_target(target)
        self._initial_target_states[target.target_id] = copy.deepcopy(target.state)

    def set_pulse_doppler_mode(
        self,
        enabled: bool,
        n_pulses: int = 64,
        prf_hz: Optional[float] = None,
        mti_order: int = 0,
    ) -> None:
        """
        Enable or disable signal-level pulse-Doppler processing.

        When enabled, generates a true Range-Doppler map from coherent
        pulse train processing instead of parametric detection only.

        Args:
            enabled: Enable pulse-Doppler processing
            n_pulses: Pulses per CPI (slow-time dimension)
            prf_hz: Pulse repetition frequency [Hz] (None = the radar's PRF)
            mti_order: MTI canceller order (0=off, 1=2-pulse, 2=3-pulse)

        Reference: Richards (2005), "Fundamentals of Radar Signal Processing"
        """
        if prf_hz is None:
            prf_hz = self.radar.prf_hz
        self.pulse_doppler_enabled = enabled
        self._pd_n_pulses = n_pulses
        self._pd_prf_hz = prf_hz
        self._pd_mti_order = mti_order

        if self.pulse_doppler_enabled:
            radar = self.radar
            self._pd_key = self._pulse_doppler_key()
            resolution_m = SPEED_OF_LIGHT / (2.0 * radar.receiver_bandwidth_hz)
            reference_samples = int(round(radar.pulse_width_s * radar.receiver_bandwidth_hz))
            self._pd_processor = PulseDopplerProcessor(
                prf_hz=prf_hz,
                n_pulses=n_pulses,
                # The whole unambiguous interval if it fits, else a window that
                # follows the targets in the beam.
                n_range_bins=int(
                    np.clip(
                        np.ceil(SPEED_OF_LIGHT / (2.0 * prf_hz) / resolution_m),
                        max(64, 2 * reference_samples),
                        PULSE_DOPPLER_MAX_RANGE_BINS,
                    )
                ),
                bandwidth_hz=radar.receiver_bandwidth_hz,
                pulse_width_s=radar.pulse_width_s,
                frequency_hz=radar.frequency_hz,
                mti_order=mti_order,
                window_type="hamming",
            )
            self._rd_map = None
        else:
            self._pd_processor = None
            self._rd_map = None

    def _pulse_doppler_key(self) -> Tuple[float, ...]:
        radar = self.radar
        return (radar.prf_hz, radar.pulse_width_s, radar.frequency_hz, radar.receiver_bandwidth_hz)

    def _thermal_snr(self, look: DetectionResult) -> float:
        """Per-pulse SNR against thermal noise alone, on the beam axis, from a look."""
        return 10.0 ** (
            (
                look.snr_db
                + look.surface_clutter_loss_db
                + look.rain_clutter_loss_db
                + look.jammer_loss_db
                + look.receiver_clipping_loss_db
                + look.beam_shape_loss_db
                - look.mti_response_db
            )
            / 10.0
        )

    def _run_pulse_doppler(self) -> None:
        """
        Form the range-Doppler map of the coherent interval the beam is on.

        Echoes are synthesised at signal level for every target in or near the
        main lobe, weighted by the two-way pattern, on top of receiver noise,
        the noise jamming entering at this pointing angle and the surface
        clutter of each range bin; the processor then compresses, cancels and
        transforms them as a receiver would.
        """
        if not self.pulse_doppler_enabled or self._pd_processor is None:
            return
        if self._pd_key != self._pulse_doppler_key():
            # The radar was retuned: rebuild the processor for the new waveform.
            self.set_pulse_doppler_mode(
                True, self._pd_n_pulses, self.radar.prf_hz, self._pd_mti_order
            )
        assert self._pd_processor is not None

        # One map every fifth step is enough for the display.
        if self._frame_count % 5 != 0:
            return
        radar = self.radar
        processor = self._pd_processor
        unambiguous = processor.max_unambiguous_range_m

        ranges_m, velocities_mps, snrs = [], [], []
        for target in self.active_targets:
            look = self._last_looks.get(target.target_id)
            if look is None or look.terrain_masked:
                continue
            geom = radar.calculate_target_geometry(target.position, target.velocity)
            offset = wrap_to_pi(geom["azimuth_rad"] - radar.antenna_azimuth)
            if abs(offset) > 2.0 * radar.beamwidth_rad or geom["range_m"] < 100.0:
                continue
            two_way = radar.azimuth_gain(offset) ** 2
            ranges_m.append(geom["range_m"])
            velocities_mps.append(geom["radial_velocity_mps"])
            snrs.append(max(self._thermal_snr(look) * two_way, 1e-12))
        # A repeater's false echo and a chaff cloud are echoes like any other.
        for false_target in self.false_targets:
            geom = radar.calculate_target_geometry(false_target.position, false_target.velocity)
            offset = wrap_to_pi(geom["azimuth_rad"] - radar.antenna_azimuth)
            if abs(offset) > 2.0 * radar.beamwidth_rad or geom["range_m"] < 100.0:
                continue
            thermal = (
                10.0 ** (calculate_snr(self._radar_params, false_target.rcs_m2, geom["range_m"]) / 10.0)
                * self.pulse_compression_gain
            )
            ranges_m.append(geom["range_m"])
            velocities_mps.append(geom["radial_velocity_mps"])
            snrs.append(max(thermal * radar.azimuth_gain(offset) ** 2, 1e-12))

        # Open the receive window on the nearest echo if the map cannot hold
        # the whole unambiguous interval.
        span = (processor.n_range_bins - 1) * processor.range_sample_spacing_m
        if span < unambiguous - processor.range_sample_spacing_m and ranges_m:
            nearest = min(r % unambiguous for r in ranges_m)
            start = float(np.clip(nearest - 0.2 * span, 0.0, unambiguous - span))
            if not processor.range_start_m <= nearest <= processor.range_start_m + 0.8 * span:
                processor.set_range_window(start)

        noise_watts = noise_power_watts(
            radar.antenna_temperature_k, radar.receiver_bandwidth_hz, radar.noise_figure_db
        )
        jamming = self._jamming_power_watts(self._jammer_states(), radar.antenna_azimuth, 0.0)
        noise_power = 1.0 + jamming / noise_watts
        amplitudes = [
            processor.amplitude_for_output_snr(snr * processor.n_pulses) for snr in snrs
        ]

        clutter_power = None
        spread_hz = 0.0
        clutter_doppler_hz = 0.0
        if self.clutter_enabled:
            clutter_power, spread_mps = self._clutter_to_noise_profile(
                radar.antenna_azimuth, processor.range_axis_m
            )
            spread_hz = 2.0 * spread_mps / radar.wavelength
            # A moving platform sees the surface close at its own speed along the beam.
            along_beam = float(
                radar.state.velocity[0] * np.sin(radar.antenna_azimuth)
                + radar.state.velocity[1] * np.cos(radar.antenna_azimuth)
            )
            clutter_doppler_hz = 2.0 * along_beam / radar.wavelength

        self._rd_map = processor.process_cpi(
            target_ranges_m=np.array(ranges_m),
            target_velocities_mps=np.array(velocities_mps),
            target_amplitudes=np.array(amplitudes),
            noise_power=noise_power,
            seed=int(self.rng.integers(0, 2**31 - 2)),
            clutter_power=clutter_power,
            clutter_doppler_std_hz=spread_hz,
            clutter_doppler_hz=clutter_doppler_hz,
        )

    def _clutter_to_noise_profile(
        self, azimuth_rad: float, ranges_m: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Surface clutter-to-noise ratio ahead of any canceller at each of
        ``ranges_m`` along ``azimuth_rad``, and the clutter's velocity spread.
        """
        radar = self.radar
        radar_height = max(float(radar.position[2]), 0.0)
        beam_elevation = max(radar.elevation_min_rad, 0.0) + 0.5 * radar.beamwidth_el_rad
        geom = {"azimuth_rad": float(azimuth_rad), "elevation_rad": float(beam_elevation)}
        params = self._radar_params
        blind_m = SPEED_OF_LIGHT * radar.pulse_width_s / 2.0
        # sigma0 varies slowly with range: evaluate on a coarse grid, interpolate.
        usable = ranges_m[ranges_m > max(blind_m, 100.0)]
        profile = np.zeros(len(ranges_m))
        spread = self._clutter_velocity_spread_mps(self.terrain_type)
        if usable.size == 0:
            return profile, spread
        grid = np.geomspace(usable[0], usable[-1], min(48, usable.size))
        values = np.zeros(len(grid))
        for index, range_m in enumerate(grid):
            if self.earth_curvature:
                grazing = grazing_angle_rad(radar_height, float(range_m))
            else:
                grazing = float(np.arcsin(np.clip(radar_height / range_m, 0.0, 1.0)))
            if grazing <= 0.0:
                break
            _, _, clutter_rcs, _, spread, _ = self._surface_clutter(geom, float(range_m), grazing)
            if clutter_rcs > 0.0:
                values[index] = (
                    10.0 ** (calculate_snr(params, clutter_rcs, float(range_m)) / 10.0)
                    * self.pulse_compression_gain
                )
        profile[ranges_m > max(blind_m, 100.0)] = np.interp(usable, grid, values)
        return profile, spread

    def effective_ecm_type(self, target: Target) -> str:
        """Technique a jammer-equipped target uses under the current ECM mode."""
        if self.ecm_type == ECM_PER_TARGET:
            return target.ecm_type
        return self.ecm_type

    def set_ecm_mode(self, active: bool, ecm_type: str = ECM_PER_TARGET) -> None:
        """
        Switch electronic attack on or off.

        Args:
            active: Master switch for all jammer-equipped targets
            ecm_type: ECM_PER_TARGET ("per_target", default; legacy alias "noise")
                to let every jammer use its own technique, or one technique
                ('noise_barrage', 'noise_spot', 'drfm', 'chaff', 'decoy') for all
        """
        normalized_type = ecm_type.lower().replace(" ", "_")
        if normalized_type in ("noise", "scenario"):
            normalized_type = ECM_PER_TARGET
        previous_type = self.ecm_type
        if active and not self.ecm_active:
            self.ecm_activation_time = self.current_time

        self.ecm_active = active
        self.ecm_type = normalized_type

        if previous_type != normalized_type:
            self.false_targets = []
            for jammer in self._drfm_jammers.values():
                jammer.deactivate()

        if active:
            for target in self.targets:
                if not target.jammer_active or not self.effective_ecm_type(
                    target
                ).startswith("drfm"):
                    continue
                jammer = DRFMJammer(
                    DRFMConfig(
                        power_watts=max(target.jammer_power_watts, 1e-12),
                        gain_over_skin_db=target.drfm_gain_over_skin_db,
                        pull_rate_mps=target.drfm_pull_rate_mps,
                        max_pull_m=target.drfm_max_pull_m,
                        capture_dwell_s=target.drfm_capture_dwell_s,
                        mode=target.drfm_mode,
                        vgpo_accel_hz_per_s=target.drfm_vgpo_rate_hz_per_s,
                        max_doppler_pull_hz=target.drfm_max_doppler_pull_hz,
                        inherent_delay_s=target.drfm_inherent_delay_s,
                    )
                )
                jammer.activate()
                self._drfm_jammers[target.target_id] = jammer

        # Clear false targets when ECM is deactivated
        if not active:
            self.false_targets = []
            self._last_false_generation = {}
            self.ecm_activation_time = 0.0
            for jammer in self._drfm_jammers.values():
                jammer.deactivate()

    def generate_ecm_false_targets(self, parent_target: Target) -> List[FalseTarget]:
        """
        Generate false targets based on ECM type.

        5 Distinct ECM Behaviors:
        1. NOISE_BARRAGE: No false targets, wide sector noise (handled by UI)
        2. NOISE_SPOT: No false targets, narrow focused noise (handled by UI)
        3. DRFM: 1-2 ghost targets at delayed range
        4. CHAFF: 3-5 slow-moving dipole clouds
        5. DECOY: 1 high-RCS diverging target

        Reference: Schleher, "Electronic Warfare in the Information Age"

        Args:
            parent_target: The real target deploying ECM

        Returns:
            List of FalseTarget objects (empty for noise types)
        """
        false_targets: List[FalseTarget] = []

        if not parent_target.jammer_active:
            return false_targets

        ecm_type = self.effective_ecm_type(parent_target)

        # ═══ CASE 1 & 2: NOISE TYPES ═══
        # Noise Barrage and Noise Spot don't create false targets
        # They create visual strobes only (handled by UI)
        if "noise" in ecm_type:
            return false_targets

        # ═══ CASE 3: CHAFF CLOUD ═══
        elif ecm_type == "chaff" or ecm_type == "chaff_cloud":
            # CHAFF: Deploy 3-5 slow-moving dipole clouds
            # Physics: Chaff falls slowly (wind drift ~5 m/s), RCS ~5-10 m²
            # Key: Velocity drops to near-zero, separates from fast aircraft
            n_clouds = int(self.rng.integers(3, 6))

            for _ in range(n_clouds):
                # Random offset from parent (within 500m sphere)
                offset = self.rng.uniform(-300, 300, 3)
                offset[2] = -abs(offset[2]) * 0.3  # Chaff tends to fall (z is up)

                # Wind drift velocity - CRITICAL: near-zero velocity!
                # This makes chaff appear stationary on Doppler display
                wind_vel = np.array(
                    [
                        self.rng.uniform(-3, 3),  # Slow horizontal drift
                        self.rng.uniform(-3, 3),
                        self.rng.uniform(-1, -0.2),  # Slow falling
                    ]
                )

                false_target = FalseTarget(
                    position=parent_target.position + offset,
                    velocity=wind_vel,  # Near-ZERO velocity (key difference from aircraft)
                    rcs_m2=self.rng.uniform(5.0, 12.0),  # Large blooming RCS
                    ecm_type="chaff",
                    parent_target_id=parent_target.target_id,
                    creation_time=self.current_time,
                    lifetime_s=45.0,  # Chaff disperses after ~45s
                    false_id=self._next_false_id,
                )
                self._next_false_id += 1
                false_targets.append(false_target)

        # ═══ CASE 4: DRFM REPEATER with RGPO ═══
        elif ecm_type == "drfm" or ecm_type == "drfm_repeater":
            jammer = self._drfm_jammers.get(parent_target.target_id)
            if jammer is None or not jammer.is_active:
                return false_targets

            line_of_sight = parent_target.position - self.radar.position
            target_range = np.linalg.norm(line_of_sight)
            if target_range <= 0.0:
                return false_targets
            radial_unit = line_of_sight / target_range
            range_offset = jammer.false_range_offset_m
            ghost_position = parent_target.position + radial_unit * range_offset
            ghost_velocity = parent_target.velocity.copy()
            if jammer.state == DRFMState.PULL:
                if jammer.config.mode == "rgpo":
                    ghost_velocity = (
                        ghost_velocity + radial_unit * jammer.config.pull_rate_mps
                    )
                else:
                    # Doppler pull dfd shifts apparent radial velocity by -dfd*lambda/2.
                    ghost_velocity = ghost_velocity - radial_unit * (
                        jammer.pull_offset_hz * self.radar.wavelength / 2.0
                    )

            false_target = FalseTarget(
                position=ghost_position,
                velocity=ghost_velocity,
                rcs_m2=parent_target.rcs_mean
                * 10.0 ** (jammer.config.gain_over_skin_db / 10.0),
                ecm_type="drfm",
                parent_target_id=parent_target.target_id,
                creation_time=self.current_time,
                lifetime_s=max(1.1, 2.0 * self.dt),
                false_id=self._next_false_id,
            )
            self._next_false_id += 1
            false_targets.append(false_target)

        # ═══ CASE 5: DECOY ═══
        elif ecm_type == "decoy":
            # DECOY: Towed or expendable decoy (e.g., ALE-50)
            # Physics: High-RCS target that DIVERGES from main aircraft
            # Key: Maintains high speed but separates by ~5 degrees

            # Calculate divergence direction (perpendicular + slight outward)
            parent_dir = parent_target.velocity / (
                np.linalg.norm(parent_target.velocity) + 1e-6
            )

            # Create perpendicular divergence vector
            perp = np.array([-parent_dir[1], parent_dir[0], 0])
            if np.linalg.norm(perp) < 0.1:
                perp = np.array([1, 0, 0])
            perp = perp / (np.linalg.norm(perp) + 1e-6)

            # Diverge by ~5 degrees (sin(5°) ≈ 0.087)
            diverge_vel = (
                parent_target.velocity
                + perp * np.linalg.norm(parent_target.velocity) * 0.09
            )

            # Position slightly behind and to side
            offset = -parent_dir * 150 + perp * 50  # 150m behind, 50m to side

            false_target = FalseTarget(
                position=parent_target.position + offset,
                velocity=diverge_vel,  # High speed but diverging path
                rcs_m2=parent_target.rcs_mean * 2.5,  # Decoys intentionally high RCS
                ecm_type="decoy",
                parent_target_id=parent_target.target_id,
                creation_time=self.current_time,
                lifetime_s=180.0,  # Decoys persist long time
                false_id=self._next_false_id,
            )
            self._next_false_id += 1
            false_targets.append(false_target)

        return false_targets

    def get_jamming_info(self, target: Target) -> dict:
        """
        Get jamming strobe parameters for UI visualization.

        Returns strobe width and intensity based on ECM type:
        - Noise Barrage: Wide strobe (+/- 15°)
        - Noise Spot: Narrow strobe (+/- 2°), 10x intensity

        Args:
            target: Target with active jammer

        Returns:
            Dict with 'strobe_width_deg', 'intensity', 'ecm_type'
        """
        if not target.jammer_active or not self.ecm_active:
            return {"active": False}

        ecm_type = self.effective_ecm_type(target)

        if ecm_type == "noise_barrage" or ecm_type == "noise":
            return {
                "active": True,
                "ecm_type": "noise_barrage",
                "strobe_width_deg": 30.0,  # Wide +/- 15°
                "intensity": 0.6,
                "is_noise_type": True,
            }
        elif ecm_type == "noise_spot":
            return {
                "active": True,
                "ecm_type": "noise_spot",
                "strobe_width_deg": 4.0,  # Narrow +/- 2°
                "intensity": 1.0,  # 10x power density = max intensity
                "is_noise_type": True,
            }
        else:
            # DRFM, Chaff, Decoy - no noise strobe, show false targets instead
            return {
                "active": True,
                "ecm_type": ecm_type,
                "is_noise_type": False,
                "false_target_count": len(self.false_targets),
            }

    def _beam_swept(self, azimuth_rad: float) -> bool:
        """
        True if the beam centre crossed ``azimuth_rad`` during the last step.

        Each azimuth is crossed exactly once per revolution, so every target gets
        one detection opportunity (one dwell) per scan; the dwell's pulses are
        represented by ``pulses_integrated``. A non-rotating (staring) antenna
        illuminates whatever lies inside its main lobe.
        """
        return self.radar.beam_swept(azimuth_rad)

    def _rain_path_length_m(self, radar_z: float, target_z: float, range_m: float) -> float:
        """Length of the slant path below the rain height (ITU-R P.839 h_R)."""
        low, high = min(radar_z, target_z), max(radar_z, target_z)
        if high <= self.rain_height_m:
            return range_m
        if low >= self.rain_height_m:
            return 0.0
        return range_m * (self.rain_height_m - low) / (high - low)

    def _emit(self, kind: EventKind, message: str, **ids) -> None:
        event = SimEvent(time=self.current_time, kind=kind, message=message, **ids)
        self.events.append(event)
        self.event_log.append(event)

    def _look_events(self, target: Target, result: DetectionResult) -> None:
        tid = target.target_id
        if result.is_detected and tid not in self._detected_once:
            self._detected_once.add(tid)
            self._emit(
                EventKind.FIRST_DETECTION,
                f"{target.name} first detected at {result.true_range_m / 1000:.1f} km",
                target_id=tid,
            )
        was_masked = tid in self._masked_targets
        if result.terrain_masked:
            self._masked_targets.add(tid)
        else:
            self._masked_targets.discard(tid)
        if result.terrain_masked != was_masked:
            kind = EventKind.MASKED if result.terrain_masked else EventKind.UNMASKED
            if result.below_horizon:
                verb = "below the radar horizon"
            elif result.terrain_masked:
                verb = "hidden by terrain"
            else:
                verb = "in line of sight"
            self._emit(kind, f"{target.name} {verb}", target_id=tid)
        ambiguous = result.range_trip > 0 and not self.radar.resolve_range_ambiguity
        if not ambiguous:
            self._ambiguous_targets.discard(tid)
        elif result.is_detected and tid not in self._ambiguous_targets:
            self._ambiguous_targets.add(tid)
            self._emit(
                EventKind.RANGE_AMBIGUOUS,
                f"{target.name} at {result.true_range_m / 1000:.1f} km is beyond the unambiguous "
                f"range and shows at {result.apparent_range_m / 1000:.1f} km",
                target_id=tid,
            )
        jammed = result.jammer_loss_db > JAMMED_LOSS_DB
        was_jammed = tid in self._jammed_targets
        if jammed:
            self._jammed_targets.add(tid)
        else:
            self._jammed_targets.discard(tid)
        if jammed and not was_jammed:
            self._emit(
                EventKind.JAMMED,
                f"{target.name} jamming costs {result.jammer_loss_db:.0f} dB",
                target_id=tid,
            )
        if not jammed:
            self._burned_through.discard(tid)
        elif result.is_detected and tid not in self._burned_through:
            self._burned_through.add(tid)
            self._emit(
                EventKind.BURN_THROUGH,
                f"Burn-through on {target.name} at {result.true_range_m / 1000:.1f} km",
                target_id=tid,
            )
        if result.is_detected:
            self._detected_last_look.add(tid)
        else:
            self._detected_last_look.discard(tid)

    def _track_events(self) -> None:
        current = {track.id: track.status.value for track in self.tracks}
        for track in self.tracks:
            # A lone plot is not yet a track: most of them are noise. The track
            # is announced when a second plot has given it a velocity.
            if track.hits >= 2 and track.id not in self._announced_tracks:
                self._announced_tracks.add(track.id)
                self._emit(EventKind.TRACK_INITIATED, f"Track {track.id} initiated", track_id=track.id)
        self._announced_tracks &= set(current)
        for track_id, status in current.items():
            before = self._track_status.get(track_id)
            if status == "confirmed" and before not in ("confirmed", "coasting"):
                self._emit(EventKind.TRACK_CONFIRMED, f"Track {track_id} confirmed", track_id=track_id)
        for track_id, before in self._track_status.items():
            if track_id not in current and before in ("confirmed", "coasting"):
                self._emit(EventKind.TRACK_LOST, f"Track {track_id} lost", track_id=track_id)
        self._track_status = current

    def _monopulse_estimator(self) -> MonopulseEstimator:
        beamwidth_deg = float(np.degrees(self.radar.beamwidth_rad))
        if (
            self._monopulse is None
            or self._monopulse.beamwidth_deg != beamwidth_deg
        ):
            self._monopulse = MonopulseEstimator(beamwidth_deg=beamwidth_deg)
        return self._monopulse

    def _clutter_velocity_spread_mps(self, terrain_type: str) -> float:
        if self.clutter_velocity_spread_mps is not None:
            return self.clutter_velocity_spread_mps
        return SEA_CLUTTER_SIGMA_V_MPS if _is_water(terrain_type) else LAND_CLUTTER_SIGMA_V_MPS

    def _surface_class(self, azimuth_rad: float, range_m: float) -> Tuple[str, float]:
        """Terrain type and sigma0 adjustment of the surface cell at (az, range)."""
        for sector in self.clutter_sectors:
            if sector.contains(azimuth_rad, range_m):
                return sector.terrain_type, sector.sigma0_adjustment_db
        return self.terrain_type, 0.0

    @property
    def pulse_compression_gain(self) -> float:
        """Matched-filter time-bandwidth gain tau * B (1 for an unmodulated pulse)."""
        return max(1.0, self.radar.pulse_width_s * self.radar.receiver_bandwidth_hz)

    @property
    def compressed_pulse_width_s(self) -> float:
        """
        Matched-filter output pulse width, which sets the range resolution c*tau/2.

        A pulse-compression waveform whose receiver bandwidth B exceeds 1/tau
        compresses to about 1/B (Richards 2005, Sec. 4.6); an unmodulated pulse
        keeps its length.
        """
        return min(self.radar.pulse_width_s, 1.0 / self.radar.receiver_bandwidth_hz)

    @property
    def active_targets(self) -> List[Target]:
        """Targets deployed at the current simulation time."""
        return [t for t in self.targets if t.is_active(self.current_time)]

    def cfar_loss_for(self, n_pulses: Optional[int] = None) -> float:
        """
        CFAR loss of the configured detector for a dwell of ``n_pulses`` [dB].

        Evaluated for a Swerling-1 target at Pd = 0.5; across the Swerling cases
        and Pd from 0.2 to 0.9 the loss moves by less than 0.01 dB.
        """
        if self.cfar is None:
            return 0.0
        return cfar_loss_for_dwell_db(
            self.cfar.cfar_type,
            self.cfar.reference_cells,
            self.probability_false_alarm,
            n_pulses=self.effective_pulses if n_pulses is None else n_pulses,
        )

    @property
    def cfar_loss_db(self) -> float:
        """CFAR loss at the current dwell [dB]."""
        return self.cfar_loss_for()

    # ------------------------------------------------------------------ dwell

    @property
    def effective_pulses(self) -> int:
        """
        Pulses integrated in one dwell.

        ``pulses_integrated`` is what the processor is set to; a scanning beam
        cannot deliver more than theta_az PRF / omega_scan hits on a point.
        """
        if not self.scan_gated_detection:
            return self.pulses_integrated
        hits = hits_per_scan(self.radar.beamwidth_rad, self.radar.prf_hz, self.radar.scan_rate_rad_s)
        return int(max(1, min(self.pulses_integrated, np.floor(hits))))

    @property
    def dwell_time_s(self) -> float:
        return self.effective_pulses / self.radar.prf_hz

    def _azimuth_gain(self, azimuth_rad: float) -> Tuple[float, float]:
        """
        Two-way azimuth pattern gain of a look and the beam-shape loss in it [dB].

        A scanning beam is evaluated as it crosses the target, so the integrated
        pulses straddle the axis and lose the beam-shape loss; a staring beam
        keeps whatever off-axis angle the target has.
        """
        radar = self.radar
        if not self.scan_gated_detection:
            return 1.0, 0.0
        if radar.scan_rate_rad_s > 0.0:
            hits = hits_per_scan(radar.beamwidth_rad, radar.prf_hz, radar.scan_rate_rad_s)
            loss_db = beam_shape_loss_db(self.effective_pulses / hits)
            return 10.0 ** (-loss_db / 10.0), loss_db
        one_way = max(radar.azimuth_gain(wrap_to_pi(azimuth_rad - radar.antenna_azimuth)), 1e-12)
        return one_way**2, -20.0 * np.log10(one_way)

    def _surface_reflection(self, azimuth_rad: float, range_m: float) -> Tuple[complex, float]:
        """Permittivity and rms height of the reflecting surface for multipath."""
        terrain_type, _ = self._surface_class(azimuth_rad, range_m)
        if _is_water(terrain_type):
            permittivity = sea_permittivity(self.radar.wavelength)
            rms = sea_rms_height_m(self.sea_state)
        else:
            permittivity = self.ground_relative_permittivity
            rms = self.ground_rms_height_m
        if self.multipath_rms_height_m is not None:
            rms = self.multipath_rms_height_m
        return permittivity, rms

    def _gas_loss_db(self, elevation_rad: float, range_m: float, two_way: bool = True) -> float:
        """Gaseous absorption along the slant path (ITU-R P.676 valid from 1 GHz)."""
        frequency_ghz = self.radar.frequency_hz / 1e9
        if not self.enable_atmospheric or frequency_ghz < 1.0 or range_m <= 100.0:
            return 0.0
        return slant_path_gas_attenuation_db(
            frequency_ghz,
            max(float(self.radar.position[2]), 0.0),
            elevation_rad,
            range_m,
            self.atmospheric_temperature_c,
            self.atmospheric_pressure_hpa,
            self.water_vapor_density_g_m3,
            two_way=two_way,
        )

    def _line_of_sight(self, position: np.ndarray, range_m: float) -> Tuple[bool, bool]:
        """(hidden by terrain, below the smooth-Earth horizon) for a point."""
        radar_position = self.radar.position
        ground_range = float(np.hypot(position[0] - radar_position[0], position[1] - radar_position[1]))
        below_horizon = self.earth_curvature and beyond_horizon(
            max(float(radar_position[2]), 0.0), max(float(position[2]), 0.0), ground_range
        )
        masked = False
        if not below_horizon and self.enable_terrain_masking and self.terrain is not None:
            visible, _, _ = self.terrain.check_line_of_sight(radar_position, position)
            masked = not visible
        return masked, below_horizon

    def _jammer_states(self) -> List[Dict[str, Any]]:
        """Noise jammers radiating this step, with what the radar needs to know of each."""
        states: List[Dict[str, Any]] = []
        if not self.ecm_active:
            return states
        for target in self.active_targets:
            if not (
                target.jammer_active
                and target.jammer_power_watts > 0.0
                and "noise" in self.effective_ecm_type(target)
            ):
                continue
            geom = self.radar.calculate_target_geometry(target.position, target.velocity)
            masked, below_horizon = self._line_of_sight(target.position, geom["range_m"])
            if masked or below_horizon or geom["range_m"] < 1.0:
                continue
            bandwidth = target.jammer_bandwidth_hz
            if self.frequency_agility_enabled:
                # A noise jammer cannot follow pulse-to-pulse agility and has to
                # cover the whole agile band.
                bandwidth = max(bandwidth, FREQUENCY_AGILITY_BANDWIDTH_FRACTION * self.radar.frequency_hz)
            rain_db = 0.0
            rain_path_m = self._rain_path_length_m(
                float(self.radar.position[2]), float(target.position[2]), geom["range_m"]
            )
            frequency_ghz = self.radar.frequency_hz / 1e9
            if self.rain_rate_mm_hr > 0.0 and rain_path_m > 100.0 and frequency_ghz >= 1.0:
                rain_db = ITU_R_P838.path_attenuation(
                    rain_path_m / 1000.0,
                    frequency_ghz,
                    self.rain_rate_mm_hr,
                    elevation_angle_deg=geom["elevation_deg"],
                    polarization_tilt_deg=self.radar.polarization_tilt_deg,
                    two_way=False,
                )
            states.append(
                {
                    "target_id": target.target_id,
                    "azimuth": geom["azimuth_rad"],
                    "elevation": geom["elevation_rad"],
                    "on_axis_watts": jammer_received_power_watts(
                        erp_watts=target.jammer_power_watts,
                        range_m=geom["range_m"],
                        wavelength_m=self.radar.wavelength,
                        receive_gain=10.0 ** (self.radar.antenna_gain_db / 10.0),
                        bandwidth_ratio=self.radar.receiver_bandwidth_hz / bandwidth,
                        loss_db=self._gas_loss_db(geom["elevation_rad"], geom["range_m"], two_way=False)
                        + rain_db
                        + 0.5 * self.radar.system_losses_db,
                    ),
                }
            )
        return states

    def _jamming_power_watts(
        self, jammers: List[Dict[str, Any]], beam_azimuth: float, beam_elevation: float
    ) -> float:
        """Noise power all jammers put into the receiver with the beam at the given angles."""
        radar = self.radar
        floor = 10.0 ** (radar.sidelobe_level_db / 10.0)
        total = 0.0
        for jammer in jammers:
            d_az = wrap_to_pi(jammer["azimuth"] - beam_azimuth)
            d_el = jammer["elevation"] - beam_elevation
            # Separable pattern: the azimuth cut times a Gaussian elevation cut.
            elevation = np.exp(-4.0 * np.log(2.0) * (d_el / radar.beamwidth_el_rad) ** 2)
            total += jammer["on_axis_watts"] * radar.azimuth_gain(d_az) * max(float(elevation), floor)
        return total

    def evaluate_look(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        rcs: float,
        swerling_model: SwerlingModel,
        target_id: int,
        jammers: Optional[List[Dict[str, Any]]] = None,
        illuminated: bool = True,
        draw: bool = True,
    ) -> DetectionResult:
        """
        Run the detection chain for one dwell on an echo at ``position``.

        Geometry and line of sight; absorption, antenna pattern, multipath and
        eclipsing on the thermal SNR; the MTI response; surface and rain clutter;
        noise jamming through main lobe and sidelobes; the receiver limiter; then
        the Swerling Pd for the pulses of the dwell. With ``draw`` the detection
        decision and the measurement noise are sampled from the engine's
        generator; without it the result carries Pd only (analysis).
        """
        radar = self.radar
        geom = radar.calculate_target_geometry(position, velocity)
        range_m = geom["range_m"]
        freq_ghz = radar.frequency_hz / 1e9
        radar_z = float(radar.position[2])
        target_z = float(position[2])
        if jammers is None:
            jammers = self._jammer_states()

        terrain_masked, below_horizon = self._line_of_sight(position, range_m)
        hidden = terrain_masked or below_horizon

        # Propagation losses
        atm_loss_db = self._gas_loss_db(geom["elevation_rad"], range_m)
        rain_loss_db = 0.0
        rain_path_m = self._rain_path_length_m(radar_z, target_z, range_m)
        if self.rain_rate_mm_hr > 0.0 and rain_path_m > 100.0 and freq_ghz >= 1.0:
            rain_loss_db = ITU_R_P838.path_attenuation(
                rain_path_m / 1000.0,
                freq_ghz,
                self.rain_rate_mm_hr,
                elevation_angle_deg=geom["elevation_deg"],
                polarization_tilt_deg=radar.polarization_tilt_deg,
                two_way=True,
            )
        propagation_loss_db = atm_loss_db + rain_loss_db

        # Antenna pattern, multipath and eclipsing scale the echo itself.
        elevation_gain = radar.elevation_gain(geom["elevation_rad"])
        azimuth_gain, beam_shape_db = self._azimuth_gain(geom["azimuth_rad"])
        apparent_range, trip = apparent_range_m(range_m, radar.prf_hz)
        eclipse = eclipsing_factor(range_m, radar.prf_hz, radar.pulse_width_s)
        beyond_instrumented = (
            radar.resolve_range_ambiguity and range_m > radar.instrumented_range_m
        )
        propagation_factor_db = 0.0
        if self.multipath_enabled and not hidden:
            permittivity, rms_height = self._surface_reflection(geom["azimuth_rad"], range_m)
            ground_range = float(np.hypot(position[0] - radar.position[0], position[1] - radar.position[1]))
            geometry_grazing = np.arctan2(max(radar_z, 0.0) + max(target_z, 0.0), max(ground_range, 1.0))
            # The reflected ray leaves the antenna below the horizon by about the
            # grazing angle; the elevation pattern weights it accordingly.
            reflected_gain = radar.elevation_gain(-geometry_grazing)
            direct_field = np.sqrt(elevation_gain) if elevation_gain > 0.0 else 0.0
            factor = propagation_factor(
                max(radar_z, 0.0),
                max(target_z, 0.0),
                ground_range,
                radar.wavelength,
                permittivity,
                rms_height,
                "V" if abs(radar.polarization_tilt_deg) > 45.0 else "H",
                direct_pattern=1.0,
                reflected_pattern=(np.sqrt(reflected_gain) / direct_field) if direct_field > 0.0 else 0.0,
            )
            propagation_factor_db = 40.0 * np.log10(max(factor, 1e-6))
        echo_factor = (
            elevation_gain**2
            * azimuth_gain
            * eclipse**2
            * 10.0 ** (propagation_factor_db / 10.0)
        )
        if beyond_instrumented:
            echo_factor = 0.0

        # MTI: the canceller weights the echo by its Doppler relative to the
        # surface; noise passes with unit gain.
        mti_response_db = 0.0
        mti_gain = 1.0
        ground_radial_velocity = geom["radial_velocity_mps"]
        if self.mti_enabled:
            if range_m > 1e-6:
                line_of_sight = (np.asarray(position, dtype=float) - radar.position) / range_m
                ground_radial_velocity = float(np.dot(velocity, line_of_sight))
            mti_gain = max(
                mti_response(
                    ground_radial_velocity,
                    radar.wavelength,
                    radar.prf_hz,
                    self.mti_order,
                    radar.prf_stagger,
                ),
                1e-12,
            )
            mti_response_db = 10.0 * np.log10(mti_gain)

        # Inverse SNR terms referred to the matched-filter output of one pulse
        # (Richards 2005, Secs. 2.4 and 4.6): thermal noise and noise jamming are
        # white over the receiver band and gain nothing from pulse compression;
        # clutter is an echo of the same waveform and compresses like the target.
        compression_gain = self.pulse_compression_gain
        n_pulses = self.effective_pulses
        # The Pd calculation integrates n_pulses independent noise samples.
        # Clutter decorrelates more slowly, so each clutter term is weighted by
        # the integration gain it does not receive.
        integration_gain = integration_improvement_factor(n_pulses, self.probability_false_alarm)
        inverse_noise = inverse_clutter = inverse_jamming = 0.0
        clutter_to_signal_input = 0.0
        signal_input_power_watts = 0.0
        visible = False
        if hidden or echo_factor <= 0.0:
            snr_db = MASKED_SNR_DB
            input_snr = 0.0
        else:
            params = self._radar_params
            input_snr = echo_factor * 10.0 ** (
                calculate_snr(params, rcs, range_m, atmospheric_loss_db=propagation_loss_db) / 10.0
            )
            signal_input_power_watts = echo_factor * calculate_received_power(
                params, rcs, range_m, atmospheric_loss_db=propagation_loss_db
            )
            inverse_noise = 1.0 / (input_snr * compression_gain * mti_gain)
            visible = True
            snr_db = -10.0 * np.log10(inverse_noise)

        # Surface clutter in the target's range cell, entering through the
        # elevation pattern and reduced by the MTI improvement factor.
        clutter_snr_loss_db = 0.0
        surface_sigma0_db = None
        surface_cell_area_m2 = 0.0
        surface_clutter_rcs_m2 = 0.0
        surface_clutter_model = "disabled"
        clutter_range_m = range_m if radar.resolve_range_ambiguity else apparent_range
        if clutter_range_m <= 100.0:
            geometric_grazing = -1.0
        elif self.earth_curvature:
            geometric_grazing = grazing_angle_rad(max(radar_z, 0.0), clutter_range_m)
        else:
            geometric_grazing = float(np.arcsin(np.clip(max(radar_z, 0.0) / clutter_range_m, 0.0, 1.0)))
        if self.clutter_enabled and visible and geometric_grazing > 0.0:
            (
                surface_sigma0_db,
                surface_cell_area_m2,
                surface_clutter_rcs_m2,
                mti_improvement,
                surface_spread_mps,
                surface_clutter_model,
            ) = self._surface_clutter(geom, clutter_range_m, geometric_grazing)
            # Clutter in the same range cell is eclipsed with the echo; the
            # echo alone carries its pattern, beam-shape and multipath factors.
            surface_ratio = surface_clutter_rcs_m2 * eclipse**2 / (rcs * echo_factor)
            if surface_ratio > 0.0:
                thermal_snr_db = snr_db
                clutter_to_signal_input += surface_ratio
                inverse_clutter += (
                    self._clutter_weight(n_pulses, surface_spread_mps)
                    * surface_ratio
                    / (mti_improvement * mti_gain)
                )
                snr_db = -10.0 * np.log10(inverse_noise + inverse_clutter)
                clutter_snr_loss_db = thermal_snr_db - snr_db
            surface_clutter_rcs_m2 /= mti_improvement
        elif self.clutter_enabled and visible and clutter_range_m > 100.0:
            surface_clutter_model = "beyond_clutter_horizon"

        # Noise jamming from every active jammer, through whichever part of the
        # pattern points at it while the beam is on this echo.
        jammer_snr_loss_db = 0.0
        jsr_db = None
        if visible and jammers:
            jamming_watts = self._jamming_power_watts(jammers, geom["azimuth_rad"], geom["elevation_rad"])
            if jamming_watts > 0.0:
                jsr = jamming_watts / signal_input_power_watts
                jsr_db = float(10.0 * np.log10(jsr))
                pre_jamming_snr_db = snr_db
                inverse_jamming = jsr / (compression_gain * mti_gain)
                snr_db = -10.0 * np.log10(inverse_noise + inverse_clutter + inverse_jamming)
                jammer_snr_loss_db = pre_jamming_snr_db - snr_db

        # Rain volume clutter in the target's resolution cell
        rain_clutter_loss_db = 0.0
        if self.rain_rate_mm_hr > 0.0 and range_m > 100.0 and target_z < self.rain_height_m and visible:
            if freq_ghz > RAIN_RAYLEIGH_MAX_FREQUENCY_GHZ and "rain_mie" not in self._warned_models:
                self._warned_models.add("rain_mie")
                self._emit(
                    EventKind.MODEL_LIMIT,
                    f"Rain echo at {freq_ghz:.0f} GHz is computed with Rayleigh scattering, "
                    "which overestimates it once the drops are no longer small against the wavelength",
                )
            eta = ClutterModel.rain_reflectivity_marshall_palmer(self.rain_rate_mm_hr, freq_ghz)
            rain_clutter_rcs = ClutterModel.volume_clutter_rcs(
                eta,
                range_m,
                radar.beamwidth_rad,
                self.compressed_pulse_width_s,
                elevation_beamwidth_rad=radar.beamwidth_el_rad,
            )
            if rain_clutter_rcs > 0.0:
                pre_volume_clutter_snr_db = snr_db
                # Rain fills the beam at the target's elevation, so the elevation
                # pattern and eclipsing are common to both. Its mean Doppler is
                # the wind's, not zero: the canceller is taken to pass it with
                # the average (unit) gain.
                rain_ratio = rain_clutter_rcs * elevation_gain**2 * eclipse**2 / (rcs * echo_factor)
                clutter_to_signal_input += rain_ratio
                inverse_clutter += (
                    self._clutter_weight(n_pulses, RAIN_CLUTTER_SIGMA_V_MPS) * rain_ratio / mti_gain
                )
                snr_db = -10.0 * np.log10(inverse_noise + inverse_clutter + inverse_jamming)
                rain_clutter_loss_db = pre_volume_clutter_snr_db - snr_db

        # Receiver hard limiter
        receiver_input_power_dbm = None
        receiver_headroom_db = None
        receiver_clipping_loss_db = 0.0
        receiver_overloaded = False
        if visible:
            # The limiter sits ahead of pulse compression and the canceller:
            # the clutter echo is still spread over the full pulse, i.e.
            # compression_gain times its compressed-cell power, and uncancelled.
            inverse_input = (
                1.0 / input_snr
                + inverse_jamming * compression_gain * mti_gain
                + clutter_to_signal_input * compression_gain
            )
            limiter = apply_receiver_hard_limiter(
                signal_input_power_watts,
                signal_input_power_watts * inverse_input,
                self.receiver_full_scale_power_watts,
            )
            snr_db -= limiter.clipping_loss_db
            receiver_input_power_dbm = limiter.input_power_dbm
            receiver_headroom_db = limiter.headroom_db
            receiver_clipping_loss_db = limiter.clipping_loss_db
            receiver_overloaded = limiter.overloaded

        pd = self._calculate_pd(
            snr_db - self.cfar_loss_for(n_pulses), swerling_model, n_pulses=n_pulses
        )
        is_detected = bool(draw and illuminated and self.rng.random() < pd)

        measured_range = measured_az = measured_el = float("nan")
        range_sigma = azimuth_sigma = elevation_sigma = float("nan")
        if is_detected:
            # Thermal accuracy of a matched-filter estimate, sigma = resolution /
            # sqrt(2 SNR) with the SNR after integration (Barton 2005, Sec. 8.1),
            # on top of the instrument's own error.
            integrated_snr = max(10.0 ** (snr_db / 10.0) * integration_gain, 1.0)
            resolution_m = SPEED_OF_LIGHT * self.compressed_pulse_width_s / 2.0
            range_sigma = float(np.hypot(self.range_noise_std, resolution_m / np.sqrt(2.0 * integrated_snr)))
            azimuth_sigma = float(
                np.hypot(
                    self.angle_noise_std,
                    radar.beamwidth_rad / (ANGLE_ERROR_SLOPE * np.sqrt(2.0 * integrated_snr)),
                )
            )
            reported_range = range_m if radar.resolve_range_ambiguity else apparent_range
            measured_range = reported_range + self.rng.normal(0.0, range_sigma)
            if self.monopulse_enabled:
                # Sum/difference estimate relative to the current beam pointing;
                # the elevation beam is assumed centred on the target.
                monopulse = self._monopulse_estimator().measure_angle(
                    radar.antenna_azimuth,
                    geom["elevation_rad"],
                    geom["azimuth_rad"],
                    geom["elevation_rad"],
                    snr_db=snr_db,
                    rng=self.rng,
                )
                measured_az = monopulse.measured_azimuth_rad
                measured_el = monopulse.measured_elevation_rad
                azimuth_sigma = elevation_sigma = float(
                    self._monopulse_estimator().angular_accuracy(10.0 ** (snr_db / 10.0))
                )
            else:
                measured_az = wrap_to_pi(geom["azimuth_rad"] + self.rng.normal(0.0, azimuth_sigma))
                elevation_sigma = float(
                    np.hypot(
                        self.angle_noise_std,
                        radar.beamwidth_el_rad / (ANGLE_ERROR_SLOPE * np.sqrt(2.0 * integrated_snr)),
                    )
                )
                measured_el = geom["elevation_rad"] + self.rng.normal(0.0, elevation_sigma)

        return DetectionResult(
            target_id=target_id,
            time=self.current_time,
            true_range_m=range_m,
            true_azimuth_rad=geom["azimuth_rad"],
            true_elevation_rad=geom["elevation_rad"],
            true_velocity_mps=geom["radial_velocity_mps"],
            true_rcs_m2=rcs,
            measured_range_m=measured_range,
            measured_azimuth_rad=measured_az,
            measured_elevation_rad=measured_el,
            snr_db=snr_db,
            is_detected=is_detected,
            pd=pd,
            illuminated=illuminated,
            terrain_masked=hidden,
            below_horizon=below_horizon,
            apparent_range_m=range_m if radar.resolve_range_ambiguity else apparent_range,
            atmospheric_loss_db=atm_loss_db,
            rain_attenuation_db=rain_loss_db,
            surface_clutter_loss_db=clutter_snr_loss_db,
            surface_sigma0_db=surface_sigma0_db,
            surface_cell_area_m2=surface_cell_area_m2,
            surface_clutter_rcs_m2=surface_clutter_rcs_m2,
            surface_clutter_model=surface_clutter_model,
            rain_clutter_loss_db=rain_clutter_loss_db,
            pulse_compression_gain_db=10.0 * np.log10(compression_gain),
            jammer_jsr_db=jsr_db,
            jammer_loss_db=jammer_snr_loss_db,
            receiver_input_power_dbm=receiver_input_power_dbm,
            receiver_headroom_db=receiver_headroom_db,
            receiver_clipping_loss_db=receiver_clipping_loss_db,
            receiver_overloaded=receiver_overloaded,
            pulses_integrated=n_pulses,
            beam_shape_loss_db=beam_shape_db,
            elevation_pattern_loss_db=-20.0 * np.log10(max(elevation_gain, 1e-12)),
            propagation_factor_db=propagation_factor_db,
            eclipsing_loss_db=-20.0 * np.log10(max(eclipse, 1e-12)),
            mti_response_db=mti_response_db,
            range_trip=trip,
            range_sigma_m=range_sigma,
            azimuth_sigma_rad=azimuth_sigma,
            # A fan beam shaped in elevation does not measure it.
            elevation_sigma_rad=elevation_sigma if radar.elevation_pattern != "csc2" else float("nan"),
        )

    def _surface_clutter(
        self, geom: Dict[str, float], range_m: float, geometric_grazing: float
    ) -> Tuple[Optional[float], float, float, float, float, str]:
        """
        Surface clutter in one range cell.

        Returns sigma0 [dB], the cell area [m^2], the clutter RCS ahead of the
        canceller [m^2], the MTI improvement factor (linear, 1 without MTI), the
        velocity spread of the clutter [m/s] and the name of the model used.
        """
        radar = self.radar
        freq_ghz = radar.frequency_hz / 1e9
        # Surface-cell geometry is undefined at exactly normal incidence (radar
        # overhead), so the grazing angle is capped just below 90 deg.
        geometric_grazing = min(geometric_grazing, np.radians(89.9))
        terrain_type, sigma0_adjustment_db = self._surface_class(geom["azimuth_rad"], range_m)
        is_water = _is_water(terrain_type)

        if is_water and not NRL_MIN_FREQUENCY_GHZ <= freq_ghz <= NRL_MAX_FREQUENCY_GHZ:
            # Outside the NRL model's band there is no sea reflectivity to use;
            # the look goes ahead without it and the log says so.
            if "sea_out_of_band" not in self._warned_models:
                self._warned_models.add("sea_out_of_band")
                self._emit(
                    EventKind.MODEL_LIMIT,
                    f"Sea clutter ignored: {freq_ghz:.2f} GHz is outside 0.5-35 GHz",
                )
            return None, 0.0, 0.0, 1.0, self._clutter_velocity_spread_mps(terrain_type), "sea_out_of_band"
        if is_water:
            model_grazing = np.clip(geometric_grazing, np.radians(0.1), np.radians(60.0))
            sigma_h_db = ClutterModel.sea_clutter_sigma0(
                model_grazing, sea_state=self.sea_state, frequency_ghz=freq_ghz, polarization="HH"
            )
            sigma_v_db = ClutterModel.sea_clutter_sigma0(
                model_grazing, sea_state=self.sea_state, frequency_ghz=freq_ghz, polarization="VV"
            )
            model = "nrl_five_parameter"
        elif self.ground_model == "oh1992" and self._oh1992_applicable(freq_ghz, geometric_grazing):
            # Outside the Oh-1992 domain (frequency, incidence, roughness) the
            # constant-gamma branch below is used instead.
            model_grazing = geometric_grazing
            sigma_h_db = ClutterModel.bare_soil_oh1992_sigma0(
                model_grazing, freq_ghz, self.ground_relative_permittivity, self.ground_rms_height_m, "HH"
            )
            sigma_v_db = ClutterModel.bare_soil_oh1992_sigma0(
                model_grazing, freq_ghz, self.ground_relative_permittivity, self.ground_rms_height_m, "VV"
            )
            model = "oh1992_bare_soil"
        else:
            model_grazing = max(geometric_grazing, np.radians(0.1))
            sigma_h_db = ClutterModel.ground_clutter_sigma0(
                model_grazing,
                terrain_type=terrain_type,
                frequency_ghz=freq_ghz,
                polarization="HH",
                gamma_db=self.land_gamma_db,
            )
            sigma_v_db = sigma_h_db
            model = "constant_gamma"

        tilt = np.radians(radar.polarization_tilt_deg)
        sigma0_linear = (
            10.0 ** (sigma_h_db / 10.0) * np.cos(tilt) ** 2
            + 10.0 ** (sigma_v_db / 10.0) * np.sin(tilt) ** 2
        ) * 10.0 ** (sigma0_adjustment_db / 10.0)
        cell_area = ClutterModel.surface_resolution_cell_area(
            range_m,
            self.compressed_pulse_width_s,
            radar.beamwidth_rad,
            radar.beamwidth_el_rad,
            model_grazing,
        )
        # The patch lies at depression angle -grazing. A stacked beam points at
        # the target's elevation; a fixed beam keeps its own boresight.
        if radar.elevation_pattern == "stacked":
            pattern_gain = ClutterModel.elevation_two_way_gain(
                geom["elevation_rad"] + geometric_grazing,
                radar.beamwidth_el_rad,
                radar.sidelobe_level_db,
            )
        else:
            pattern_gain = radar.elevation_gain(-geometric_grazing) ** 2
        clutter_rcs = sigma0_linear * cell_area * pattern_gain
        # A moving platform sweeps the beam across the clutter's Doppler and
        # widens its spectrum.
        spread = self._clutter_velocity_spread_mps(terrain_type)
        platform_speed = float(np.hypot(radar.state.velocity[0], radar.state.velocity[1]))
        if platform_speed > 0.0:
            course = np.arctan2(radar.state.velocity[0], radar.state.velocity[1])
            spread = float(
                np.hypot(
                    spread,
                    ClutterModel.platform_motion_spread_mps(
                        platform_speed, radar.beamwidth_rad, geom["azimuth_rad"] - course
                    ),
                )
            )
        improvement = 1.0
        if self.mti_enabled:
            improvement = 10.0 ** (
                ClutterModel.mti_improvement_factor_db(
                    self.mti_order, radar.prf_hz, radar.wavelength, spread
                )
                / 10.0
            )
        sigma0_db = float(10.0 * np.log10(sigma0_linear)) if sigma0_linear > 0.0 else None
        return sigma0_db, cell_area, clutter_rcs, improvement, spread, model

    def _clutter_weight(self, n_pulses: int, velocity_spread_mps: float) -> float:
        """
        Factor by which a clutter-to-signal ratio counts against the per-pulse SNR.

        Integration of n pulses improves signal-to-noise by I(n). Clutter with
        n_e independent samples in the dwell improves only by I(n_e), so against
        the noise reference it weighs I(n) / I(n_e): one for fast-decorrelating
        clutter, I(n) for clutter frozen over the dwell.
        """
        if n_pulses <= 1:
            return 1.0
        independent = independent_samples(
            n_pulses, self.radar.prf_hz, self.radar.wavelength, velocity_spread_mps
        )
        pfa = self.probability_false_alarm
        return integration_improvement_factor(n_pulses, pfa) / integration_improvement_factor(
            max(1, int(round(independent))), pfa
        )

    # ------------------------------------------------------------ false alarms

    def _false_alarm_looks(self, dt: float) -> List[DetectionResult]:
        """
        Threshold crossings by noise alone in the cells examined during this step.

        The beam covers swept angle / theta_az beam positions, each with
        instrumented range / range resolution cells, and every cell crosses the
        threshold with probability Pfa: the count is Poisson with that mean and
        the plots are uniform over the cells (Skolnik 2001, Sec. 2.5).
        """
        radar = self.radar
        if not (self.false_alarms_enabled and self.scan_gated_detection):
            return []
        resolution_m = SPEED_OF_LIGHT * self.compressed_pulse_width_s / 2.0
        blind_m = SPEED_OF_LIGHT * radar.pulse_width_s / 2.0
        max_range = radar.instrumented_range_m
        if max_range <= blind_m:
            return []
        range_cells = (max_range - blind_m) / resolution_m
        legs = radar.swept_legs
        if legs:
            beam_positions = sum(abs(sweep) for _, sweep in legs) / radar.beamwidth_rad
        else:
            beam_positions = min(dt / self.dwell_time_s, 1.0)  # at most one dwell is evaluated
        expected = self.probability_false_alarm * range_cells * beam_positions
        count = int(min(self._alarm_rng.poisson(expected), MAX_FALSE_ALARMS_PER_STEP))
        looks: List[DetectionResult] = []
        for _ in range(count):
            if legs:
                weights = np.array([abs(sweep) for _, sweep in legs])
                start, sweep = legs[int(self._alarm_rng.choice(len(legs), p=weights / weights.sum()))]
                azimuth = wrap_to_pi(start + sweep * self._alarm_rng.random())
            else:
                azimuth = wrap_to_pi(radar.antenna_azimuth + radar.beamwidth_rad * (self._alarm_rng.random() - 0.5))
            looks.append(
                self._empty_cell_plot(
                    FALSE_ALARM_ID,
                    float(self._alarm_rng.uniform(blind_m, max_range)),
                    float(azimuth),
                    resolution_m,
                )
            )
        return looks

    def _clutter_alarm_settings(self) -> Tuple:
        radar = self.radar
        return (
            radar.frequency_hz, radar.power_watts, radar.prf_hz, radar.pulse_width_s,
            radar.receiver_bandwidth_hz, radar.antenna_gain_db, radar.beamwidth_rad,
            radar.beamwidth_el_rad, radar.noise_figure_db, radar.antenna_temperature_k,
            radar.system_losses_db, radar.polarization_tilt_deg, radar.sidelobe_level_db,
            radar.elevation_pattern, radar.elevation_boresight_rad, radar.elevation_min_rad,
            radar.instrumented_range_m, round(float(radar.position[2]), -1),
            tuple(np.round(radar.state.velocity, 0)), self.probability_false_alarm,
            self.effective_pulses, self.mti_enabled, self.mti_order, self.terrain_type,
            self.sea_state, self.ground_model, self.land_gamma_db,
            self.ground_relative_permittivity, self.ground_rms_height_m,
            self.clutter_velocity_spread_mps, tuple(self.clutter_sectors),
            self.clutter_weibull_shape, self.clutter_k_shape, self.earth_curvature,
            self.enable_atmospheric,
        )

    def _clutter_alarm_profile(self, azimuth_rad: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Range-bin edges [m] and the clutter alarms expected in each bin for one
        beam position at ``azimuth_rad``, in excess of the noise alarms.
        """
        radar = self.radar
        settings = self._clutter_alarm_settings()
        if settings != self._clutter_alarm_signature:
            self._clutter_alarm_signature = settings
            self._clutter_alarm_cache = {}
        moving = bool(np.any(radar.state.velocity[:2] != 0.0))
        key = int(round(azimuth_rad / radar.beamwidth_rad)) if (self.clutter_sectors or moving) else 0
        cached = self._clutter_alarm_cache.get(key)
        if cached is not None:
            return cached

        resolution_m = SPEED_OF_LIGHT * self.compressed_pulse_width_s / 2.0
        start = max(SPEED_OF_LIGHT * radar.pulse_width_s / 2.0, 100.0)
        edges = np.linspace(start, max(radar.instrumented_range_m, start + 1.0), CLUTTER_ALARM_RANGE_BINS + 1)
        expected = np.zeros(CLUTTER_ALARM_RANGE_BINS)
        radar_height = max(float(radar.position[2]), 0.0)
        n_pulses = self.effective_pulses
        pfa = self.probability_false_alarm
        # The lowest beam of a stacked antenna looks along the surface.
        beam_elevation = max(radar.elevation_min_rad, 0.0) + 0.5 * radar.beamwidth_el_rad
        geom = {"azimuth_rad": float(azimuth_rad), "elevation_rad": float(beam_elevation)}
        tilt = np.radians(radar.polarization_tilt_deg)
        params = self._radar_params
        for index in range(CLUTTER_ALARM_RANGE_BINS):
            range_m = 0.5 * (edges[index] + edges[index + 1])
            if self.earth_curvature:
                grazing = grazing_angle_rad(radar_height, range_m)
            else:
                grazing = float(np.arcsin(np.clip(radar_height / range_m, 0.0, 1.0)))
            if grazing <= 0.0:
                break  # beyond the clutter horizon, and so is every bin after it
            _, _, clutter_rcs, improvement, _, model = self._surface_clutter(geom, range_m, grazing)
            if clutter_rcs <= 0.0:
                continue
            clutter_to_noise = (
                10.0
                ** (
                    calculate_snr(
                        params,
                        clutter_rcs / improvement,
                        range_m,
                        atmospheric_loss_db=self._gas_loss_db(0.0, range_m),
                    )
                    / 10.0
                )
                * self.pulse_compression_gain
            )
            if model == "nrl_five_parameter":
                shape = self.clutter_k_shape
                if shape is None:
                    shape = ClutterModel.sea_k_shape(
                        grazing, range_m * radar.beamwidth_rad, "VV" if abs(tilt) > np.pi / 4 else "HH"
                    )
                family = "k"
            else:
                family, shape = "weibull", self.clutter_weibull_shape
            excess = (
                ClutterModel.false_alarm_probability(pfa, clutter_to_noise, family, shape, n_pulses)
                - pfa
            )
            expected[index] = max(excess, 0.0) * (edges[index + 1] - edges[index]) / resolution_m
        self._clutter_alarm_cache[key] = (edges, expected)
        return edges, expected

    def _clutter_alarm_looks(self, dt: float) -> List[DetectionResult]:
        """
        Threshold crossings by surface clutter in the cells swept during this step.

        Clutter that keeps its value over the dwell does not average down like
        noise, and spiky clutter has a longer tail than the Gaussian interference
        the threshold was set for; both raise the false-alarm probability of a
        cell above the design value (``ClutterModel.false_alarm_probability``).
        """
        radar = self.radar
        if not (
            self.false_alarms_enabled
            and self.clutter_enabled
            and self.scan_gated_detection
            and self.clutter_alarms_enabled
        ):
            return []
        legs = radar.swept_legs or [(radar.antenna_azimuth, 0.0)]
        resolution_m = SPEED_OF_LIGHT * self.compressed_pulse_width_s / 2.0
        looks: List[DetectionResult] = []
        for start, sweep in legs:
            positions = abs(sweep) / radar.beamwidth_rad if sweep else min(dt / self.dwell_time_s, 1.0)
            edges, expected = self._clutter_alarm_profile(wrap_to_pi(start + 0.5 * sweep))
            counts = self._alarm_rng.poisson(expected * positions)
            for index in np.nonzero(counts)[0]:
                for _ in range(int(counts[index])):
                    if len(looks) >= MAX_CLUTTER_ALARMS_PER_STEP:
                        return looks
                    if sweep:
                        azimuth = wrap_to_pi(start + sweep * self._alarm_rng.random())
                    else:
                        azimuth = wrap_to_pi(start + radar.beamwidth_rad * (self._alarm_rng.random() - 0.5))
                    looks.append(
                        self._empty_cell_plot(
                            CLUTTER_PLOT_ID,
                            float(self._alarm_rng.uniform(edges[index], edges[index + 1])),
                            float(azimuth),
                            resolution_m,
                        )
                    )
        return looks

    def _empty_cell_plot(
        self, plot_id: int, range_m: float, azimuth_rad: float, resolution_m: float
    ) -> DetectionResult:
        """A plot in a cell that holds no target; its accuracy is that of the cell."""
        return DetectionResult(
            target_id=plot_id,
            time=self.current_time,
            true_range_m=float("nan"),
            true_azimuth_rad=float("nan"),
            true_elevation_rad=float("nan"),
            true_velocity_mps=float("nan"),
            true_rcs_m2=0.0,
            measured_range_m=range_m,
            measured_azimuth_rad=azimuth_rad,
            measured_elevation_rad=0.0,
            snr_db=float("nan"),
            is_detected=True,
            pd=self.probability_false_alarm,
            range_sigma_m=float(np.hypot(self.range_noise_std, resolution_m / np.sqrt(12.0))),
            azimuth_sigma_rad=float(
                np.hypot(self.angle_noise_std, self.radar.beamwidth_rad / np.sqrt(12.0))
            ),
        )

    def _plot_position(self, look: DetectionResult) -> Tuple[float, float]:
        offset = enu_from_polar(
            look.measured_range_m, look.measured_azimuth_rad, look.measured_elevation_rad
        )
        return (
            float(self.radar.position[0] + offset[0]),
            float(self.radar.position[1] + offset[1]),
        )

    def _tracker_plot(self, look: DetectionResult) -> Plot:
        """
        The plot as the tracker receives it: plan position with the covariance
        of the range and azimuth measurement, and height where the radar
        measures elevation. Without elevation the slant range stands in for the
        ground range, as it does on a two-coordinate radar.
        """
        slant, sigma_r = look.measured_range_m, look.range_sigma_m
        altitude = altitude_sigma = None
        ground, ground_sigma = slant, sigma_r
        if np.isfinite(look.elevation_sigma_rad):
            elevation, sigma_el = look.measured_elevation_rad, look.elevation_sigma_rad
            ground = slant * np.cos(elevation)
            ground_sigma = float(np.hypot(sigma_r * np.cos(elevation), slant * np.sin(elevation) * sigma_el))
            altitude = float(self.radar.position[2] + slant * np.sin(elevation))
            altitude_sigma = float(
                np.hypot(sigma_r * np.sin(elevation), slant * np.cos(elevation) * sigma_el)
            )
        return Plot.from_polar(
            float(ground),
            look.measured_azimuth_rad,
            float(ground_sigma),
            look.azimuth_sigma_rad,
            (float(self.radar.position[0]), float(self.radar.position[1])),
            altitude_m=altitude,
            altitude_sigma_m=altitude_sigma,
            source_id=look.target_id,
        )

    def _false_plot_density(self) -> float:
        """Noise plots per square metre in one pass of the beam, for the PDA weights."""
        radar = self.radar
        if not self.false_alarms_enabled:
            return 1e-14
        resolution_m = SPEED_OF_LIGHT * self.compressed_pulse_width_s / 2.0
        # Pfa per cell over the plan area of a cell, R dR dtheta, at mid range.
        cell_area = resolution_m * 0.5 * radar.instrumented_range_m * radar.beamwidth_rad
        return max(self.probability_false_alarm / cell_area, 1e-14)

    def step(self, dt: float = None) -> List[DetectionResult]:
        """
        Advance simulation by one time step.

        Kinematics first; then one dwell on every target the beam sweeps during
        the step (see ``evaluate_look``), on the jammers' false targets and on
        empty cells that cross the threshold by noise; then the tracker.

        Args:
            dt: Time step [s] (uses default if None)

        Returns:
            List of DetectionResult for this time step (one per active target)
        """
        if dt is None:
            dt = self.dt

        results = []

        # 1. Update all object kinematics
        previous_time = self.current_time
        self.events = []
        if self.leader is None:
            self.state.update_all(dt)
        else:
            # The leader has already moved the targets; only the antenna turns.
            self._adopt_scene(self.leader)
            self.state.time = self.leader.state.time
            self.radar.update(dt)
        self.current_time = self.state.time
        for target in self.targets:
            if target.active_from_s > 0.0 and previous_time < target.active_from_s <= self.current_time:
                self._emit(EventKind.DEPLOYED, f"{target.name} deployed", target_id=target.target_id)

        if self.ecm_active:
            for jammer in self._drfm_jammers.values():
                jammer.step(dt)

        self._frame_count += 1
        tracker_plots: List[DetectionResult] = []
        jammers = self._jammer_states()
        self.strobes = self._strobe_reports(jammers) if (self.peers or self.leader) else []
        staring = self.scan_gated_detection and self.radar.scan_rate_rad_s <= 0.0

        # 2. One dwell on each target the beam reaches
        for target in self.active_targets:
            geom = self.radar.calculate_target_geometry(target.position, target.velocity)
            illuminated = (not self.scan_gated_detection) or self._beam_swept(geom["azimuth_rad"])
            previous = self._last_looks.get(target.target_id)
            if illuminated and staring and previous is not None and previous.illuminated:
                # A staring beam starts a new dwell only when the last one is over.
                illuminated = self.current_time - previous.time >= self.dwell_time_s - 1e-9
            if not illuminated and previous is not None:
                # The radar did not look at this target this step: its SNR is
                # only re-measured on the next look (no new detection decision).
                results.append(
                    dataclasses.replace(
                        previous,
                        time=self.current_time,
                        true_range_m=geom["range_m"],
                        true_azimuth_rad=geom["azimuth_rad"],
                        true_elevation_rad=geom["elevation_rad"],
                        true_velocity_mps=geom["radial_velocity_mps"],
                        measured_range_m=float("nan"),
                        measured_azimuth_rad=float("nan"),
                        measured_elevation_rad=float("nan"),
                        is_detected=False,
                        illuminated=False,
                    )
                )
                self.state.detections[target.target_id] = False
                continue

            result = self.evaluate_look(
                target.position,
                target.velocity,
                target.mean_rcs(self.radar.position, self.radar.frequency_hz),
                target.swerling_model,
                target.target_id,
                jammers=jammers,
                illuminated=illuminated,
            )
            if illuminated:
                self._look_events(target, result)
                self.pending_looks[target.target_id] = result
                self.log.add_result(result)
                if result.is_detected:
                    self.pending_plots.append(result)
                    tracker_plots.append(result)
            results.append(result)
            self._last_looks[target.target_id] = result

            self.state.detections[target.target_id] = result.is_detected
            self.state.snr_values[target.target_id] = result.snr_db
            self.state.terrain_masked[target.target_id] = result.terrain_masked

        # 3. ECM false targets: each jammer refreshes its own once per second,
        #    whether or not the beam is on it.
        if self.ecm_active:
            for target in self.active_targets:
                if not target.jammer_active:
                    continue
                last = self._last_false_generation.get(target.target_id)
                if last is None or self.current_time - last >= FALSE_TARGET_REFRESH_S - 1e-9:
                    self._last_false_generation[target.target_id] = self.current_time
                    self.false_targets.extend(self.generate_ecm_false_targets(target))

        # Enforce FIFO cap on false targets
        while len(self.false_targets) > self.MAX_FALSE_TARGETS:
            self.false_targets.pop(0)

        # 4. Move the false targets, drop the expired ones and look at those the
        #    beam reaches: to the receiver they are echoes like any other.
        active_false_targets = []
        for ft in self.false_targets:
            if ft.is_expired(self.current_time):
                continue
            if ft.creation_time < self.current_time:
                ft.position = ft.position + ft.velocity * dt
            active_false_targets.append(ft)
            if self.scan_gated_detection:
                azimuth = self.radar.calculate_target_geometry(ft.position, ft.velocity)["azimuth_rad"]
                if not self._beam_swept(azimuth):
                    continue
            if self.current_time - ft.last_look_time < self.dwell_time_s - 1e-9:
                continue
            ft.last_look_time = self.current_time
            look = self.evaluate_look(
                ft.position,
                ft.velocity,
                ft.rcs_m2,
                SwerlingModel.SWERLING_2 if ft.ecm_type == "chaff" else SwerlingModel.SWERLING_1,
                ft.false_id,
                jammers=jammers,
            )
            if look.is_detected:
                self.pending_plots.append(look)
                tracker_plots.append(look)
        self.false_targets = active_false_targets

        for look in self._false_alarm_looks(dt) + self._clutter_alarm_looks(dt):
            self.pending_plots.append(look)
            tracker_plots.append(look)

        # 5. Track-while-scan: only tracks inside the swept sector can be updated
        #    or charged a miss this step.
        if self.enable_tracking and self.track_manager is not None:
            coverage = None
            if self.scan_gated_detection:

                def coverage(position: Tuple[float, float]) -> bool:
                    return self._beam_swept(
                        azimuth_from_enu(
                            position[0] - self.radar.position[0],
                            position[1] - self.radar.position[1],
                        )
                    )

            revisit_s = self.radar.revisit_period_s if self.scan_gated_detection else 0.0
            # A sector raster passes each azimuth twice per cycle at uneven
            # intervals, so only the shorter half-cycle is guarded.
            revisit_guard_s = 0.25 * revisit_s
            self.track_manager.clutter_density = self._false_plot_density()
            self.tracks = self.track_manager.update(
                [self._tracker_plot(plot) for plot in tracker_plots],
                dt,
                in_coverage=coverage,
                revisit_guard_s=revisit_guard_s,
                max_coast_time_s=max(3.5 * revisit_s, MIN_TRACK_COAST_TIME_S),
            )
            self._track_events()

        # 6. Pulse-Doppler processing
        self._run_pulse_doppler()

        # 7. The other radars of the network look at the same scene, then the
        #    fusion centre works on what the link has delivered.
        for peer in self.peers:
            peer.step(dt)
        if self.network is not None:
            own_events = self.events
            self.events = []
            self._network_cycle()
            if 0 < self.view_index <= len(self.peers):
                # The displays follow another radar: its events, not this one's.
                own_events = list(self.peers[self.view_index - 1].events)
            self.events = own_events + self.events

        return results

    def run(self, duration_s: float) -> SimulationLog:
        """
        Run simulation for a specified duration.

        Args:
            duration_s: Simulation duration [s]

        Returns:
            SimulationLog with all results
        """
        n_steps = int(round(duration_s / self.dt))

        for _ in range(n_steps):
            self.step()

        return self.log

    def reset(self) -> None:
        """Rewind to t = 0 (kinematics, jammer timelines, tracks, RNG); settings stay."""
        was_jamming = self.ecm_active
        self.radar.state = copy.deepcopy(self._initial_radar_state)
        self.radar.antenna_azimuth = self._initial_antenna_azimuth
        self.radar.previous_antenna_azimuth = self._initial_antenna_azimuth
        self.radar.swept_legs = []
        self.radar._sector_direction = 1.0
        if self.leader is None:
            for target in self.targets:
                initial = self._initial_target_states.get(target.target_id)
                if initial is not None:
                    target.state = copy.deepcopy(initial)
                target.age_s = 0.0
                target._position_history.clear()
        self.current_time = 0.0
        self.state = SimulationState(radar=self.radar)
        for target in self.targets:
            self.state.add_target(target)
        self.log = SimulationLog()
        self.rng = np.random.default_rng(self.seed)
        self._alarm_rng = self._spawn_alarm_rng(self.seed)
        self._ambiguous_targets = set()
        self.false_targets = []
        self._next_false_id = 1000
        for jammer in self._drfm_jammers.values():
            jammer.deactivate()
        self._drfm_jammers = {}
        self.ecm_active = False
        self.ecm_activation_time = 0.0
        self._frame_count = 0
        self._rd_map = None
        self.tracks = []
        self._last_looks = {}
        self.events = []
        self.event_log.clear()
        self._detected_once = set()
        self._detected_last_look = set()
        self._masked_targets = set()
        self._jammed_targets = set()
        self._track_status = {}
        self._announced_tracks = set()
        self.pending_looks = {}
        self.pending_plots.clear()
        self._last_false_generation = {}
        self._burned_through = set()
        self._warned_models = set()
        if self.track_manager is not None:
            self.track_manager.clear()
        if was_jamming:
            # Rewinding restarts the jammers; it does not switch them off.
            self.set_ecm_mode(True, self.ecm_type)
        self.strobes = []
        self.fused_tracks = []
        self.jammer_fixes = []
        self._located_jammers = set()
        for peer in self.peers:
            peer.reset()
        if self.network is not None:
            self.network.reset()

    def _calculate_pd(
        self,
        snr_db: float,
        swerling_model: SwerlingModel,
        pfa: Optional[float] = None,
        n_pulses: Optional[int] = None,
    ) -> float:
        """
        Probability of detection for a per-pulse SNR.

        Square-law detector with the threshold set by Pfa. The pulses of the
        dwell are summed ahead of the threshold ("noncoherent") or thresholded
        one by one and counted, M of N ("binary"); the Swerling fluctuation is
        averaged over its RCS distribution either way.
        """
        pfa = self.probability_false_alarm if pfa is None else pfa
        n = self.effective_pulses if n_pulses is None else n_pulses
        if self.integration_mode == "binary" and n > 1:
            m = optimum_binary_m(n) if self.binary_m is None else int(np.clip(self.binary_m, 1, n))
            return binary_integration_pd(snr_db, pfa, swerling_model.value, n, m)
        return calculate_pd_swerling(
            snr_db, pfa=pfa, swerling_case=swerling_model.value, n_pulses=n
        )

    @property
    def simulation_time(self) -> float:
        """Current simulation time [s]."""
        return self.current_time

    @property
    def _radar_params(self) -> RadarParameters:
        """
        Dynamic radar parameters synchronized with self.radar in real time.

        Ensures that interactive UI controls or runtime API changes to
        radar frequency, power, bandwidth, or losses are immediately
        reflected in SNR and detection calculations.
        """
        return RadarParameters(
            frequency=self.radar.frequency_hz,
            power_transmitted=self.radar.power_watts,
            antenna_gain_tx=self.radar.antenna_gain_db,
            antenna_gain_rx=self.radar.antenna_gain_db,
            system_losses_tx=self.radar.system_losses_db / 2.0,
            system_losses_rx=self.radar.system_losses_db / 2.0,
            noise_figure=self.radar.noise_figure_db,
            temperature=self.radar.antenna_temperature_k,
            pulse_width=self.radar.pulse_width_s,
            prf=self.radar.prf_hz,
            noise_bandwidth=self.radar.receiver_bandwidth_hz,
        )


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================


def validate_linear_motion(
    velocity_mps: float = 100.0, duration_s: float = 10.0, dt: float = 0.01
) -> dict:
    """
    Validate constant velocity motion model.

    A target starting at x=0 with velocity v should be at x=v*t after time t.

    Args:
        velocity_mps: Target velocity [m/s]
        duration_s: Simulation duration [s]
        dt: Time step [s]

    Returns:
        Validation result
    """
    # Create target at origin with velocity in x direction
    target = Target(
        target_id=1,
        position=np.array([0.0, 0.0, 0.0]),
        velocity=np.array([velocity_mps, 0.0, 0.0]),
        motion_model=MotionModel.CONSTANT_VELOCITY,
    )

    # Run kinematic updates
    n_steps = int(duration_s / dt)
    for _ in range(n_steps):
        target.update(dt)

    # Expected position
    expected_x = velocity_mps * duration_s
    actual_x = target.position[0]

    # Tolerance (allow small numerical error)
    tolerance_m = 0.1  # 10 cm
    is_valid = abs(actual_x - expected_x) <= tolerance_m

    return {
        "parameters": {
            "velocity_mps": velocity_mps,
            "duration_s": duration_s,
            "dt": dt,
            "n_steps": n_steps,
        },
        "computed_values": {
            "final_position": target.position.tolist(),
            "actual_x": actual_x,
            "expected_x": expected_x,
            "error_m": abs(actual_x - expected_x),
        },
        "validation": {
            "is_valid": is_valid,
            "tolerance_m": tolerance_m,
            "reference": "Kinematic equation: x = x0 + v*t",
        },
    }


def validate_detection_logic(
    close_range_km: float = 10.0, far_range_km: float = 500.0
) -> dict:
    """
    Validate detection logic at different ranges.

    Close targets (high SNR) should be detected.
    Far targets (low SNR) should not be detected.

    Args:
        close_range_km: Close range for high SNR test [km]
        far_range_km: Far range for low SNR test [km]

    Returns:
        Validation result
    """
    # Create radar
    radar = Radar(
        radar_id="test_radar",
        position=np.array([0.0, 0.0, 0.0]),
        frequency_hz=10e9,
        power_watts=100e3,
        antenna_gain_db=30.0,
    )

    # Create close target (should detect)
    close_target = Target(
        target_id=1,
        position=np.array([close_range_km * 1000, 0.0, 0.0]),
        rcs_m2=10.0,
        swerling_model=SwerlingModel.SWERLING_0,  # No fluctuation for test
    )

    # Create far target (should not detect)
    far_target = Target(
        target_id=2,
        position=np.array([far_range_km * 1000, 0.0, 0.0]),
        rcs_m2=1.0,
        swerling_model=SwerlingModel.SWERLING_0,
    )

    # Run simulation
    engine = SimulationEngine(
        radar=radar,
        targets=[close_target, far_target],
        dt=0.1,
        detection_threshold_db=13.0,
        earth_curvature=False,  # antenna and targets on the z = 0 plane
    )

    # Single step
    results = engine.step()

    close_result = next(r for r in results if r.target_id == 1)
    far_result = next(r for r in results if r.target_id == 2)

    # Validate
    close_detected = close_result.snr_db > engine.detection_threshold_db
    far_not_detected = far_result.snr_db < engine.detection_threshold_db

    is_valid = close_detected and far_not_detected

    return {
        "parameters": {
            "close_range_km": close_range_km,
            "far_range_km": far_range_km,
            "detection_threshold_db": engine.detection_threshold_db,
        },
        "computed_values": {
            "close_snr_db": close_result.snr_db,
            "far_snr_db": far_result.snr_db,
            "close_above_threshold": close_detected,
            "far_below_threshold": far_not_detected,
        },
        "validation": {
            "is_valid": is_valid,
            "reference": "Radar equation: SNR decreases with R^4",
        },
    }
