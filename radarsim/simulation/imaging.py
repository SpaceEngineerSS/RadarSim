"""
Images from the scenario: an ISAR image of one target and a stripmap SAR image
of a patch of ground.

A search radar's bandwidth of a megahertz or two resolves 100 m: no image. Both
functions therefore take an imaging bandwidth, as a radar switched to a
wideband mode would use, and keep everything else (frequency, PRF, antenna,
the target's motion and its echo strength) from the scenario.

ISAR needs the target to turn in front of the radar. A target flying past does
so at the rate its line of sight turns, v_cross / R, plus its own turn rate;
one flying straight at the radar does not, and gives no cross-range
resolution. The target is a set of point scatterers laid out along a fuselage,
wings and tail of representative size for its type; their amplitudes share the
target's RCS.

SAR needs the radar to move. A radar that flies uses its own speed and height;
for one that stands, a platform speed and height are assumed and the image is
the one an aircraft carrying this radar would make flying past the scene. Its
noise follows from the radar equation in free space. The scene is a set of
reference reflectors around its centre, which show the resolution in both
axes, and whatever targets of the scenario lie in it. A target that moves is
displaced along the track by R v_r / V and smeared: the processor takes its
Doppler for a position.
"""

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from radarsim.physics.constants import SPEED_OF_LIGHT
from radarsim.physics.radar_equation import noise_power_watts
from radarsim.signal.sar_isar import ISARProcessor, SarProcessor, isar_range_profiles

from .analysis import probe_engine
from .engine import SimulationEngine

# Representative length and span [m] by target type.
TARGET_SIZES_M: Dict[str, Tuple[float, float]] = {
    "fighter": (15.0, 10.0),
    "aircraft": (38.0, 34.0),
    "bomber": (45.0, 50.0),
    "missile": (5.5, 1.2),
    "drone": (8.0, 15.0),
    "helicopter": (15.0, 14.0),
    "ship": (150.0, 20.0),
}
DEFAULT_SIZE_M = (15.0, 10.0)
MIN_ROTATION_RAD_S = 2e-4
MAX_ISAR_PULSES = 4096
MAX_ISAR_CPI_S = 8.0
MAX_SAR_PULSES = 16384
REFERENCE_RCS_M2 = 100.0
PAIR_SPACING_CELLS = 2.5  # spacing of the reflector pairs, in resolution cells


@dataclass(frozen=True)
class Marker:
    """A point drawn over an image: where something is, or where it shows."""

    range_m: float
    cross_range_m: float
    label: str
    kind: str = "true"  # "true" or "apparent"


@dataclass
class ImagingResult:
    kind: str  # "isar" or "sar"
    image_db: np.ndarray  # (cross-range, range), 0 dB at the peak
    range_axis_m: np.ndarray
    cross_range_axis_m: np.ndarray
    range_resolution_m: float
    cross_range_resolution_m: float
    title: str
    markers: List[Marker] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    parameters: Dict[str, float] = field(default_factory=dict)


def imaging_snapshot(engine: SimulationEngine) -> SimulationEngine:
    """
    A copy of ``engine``'s radar, environment and targets at this instant, for
    imaging on another thread while the simulation runs on.
    """
    snapshot = probe_engine(engine)
    for target in engine.active_targets:
        snapshot.add_target(copy.deepcopy(target))
    snapshot._last_looks = dict(engine._last_looks)
    snapshot.current_time = engine.current_time
    snapshot.state.time = engine.current_time
    return snapshot


def target_scatterers(target_type: str, rcs_m2: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Point scatterers of a target in body axes (x along the nose, y to the left)
    and their amplitudes, whose squares add up to ``rcs_m2``.

    Fuselage, swept wings and tailplane for aircraft; a hull with a
    superstructure for a ship; a body with small fins for a missile. The nose,
    the wing roots and the tail are given more weight, as the stronger
    scattering centres of an airframe are.
    """
    if rcs_m2 <= 0.0:
        raise ValueError("rcs_m2 must be positive")
    length, span = TARGET_SIZES_M.get(target_type, DEFAULT_SIZE_M)
    points: List[Tuple[float, float]] = []
    weights: List[float] = []

    def add(x: float, y: float, weight: float) -> None:
        points.append((x, y))
        weights.append(weight)

    for along in np.linspace(-0.5, 0.5, 11):
        add(along * length, 0.0, 1.5 if abs(along) > 0.45 else 1.0)
    if target_type == "ship":
        for along in np.linspace(-0.45, 0.45, 9):
            for y in (-0.5, 0.5):
                add(along * length, y * span, 0.8)
        for x in (-0.1, 0.0, 0.1):
            add(x * length, 0.0, 2.5)  # superstructure
    elif target_type == "missile":
        for y in (-0.5, 0.5):
            add(-0.45 * length, y * span, 0.6)
            add(0.0, y * span, 0.4)
    elif target_type == "helicopter":
        for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
            add(0.5 * span * np.cos(angle), 0.5 * span * np.sin(angle), 0.5)  # rotor disc
    else:
        sweep = 0.25 * length  # wing tips lie aft of the roots
        for fraction in np.linspace(0.15, 1.0, 6):
            for side in (-1.0, 1.0):
                add(0.05 * length - sweep * fraction, side * 0.5 * span * fraction, 1.2 if fraction < 0.2 else 0.8)
        for side in (-1.0, 1.0):
            add(-0.46 * length, side * 0.18 * span, 0.9)  # tailplane
    amplitudes = np.asarray(weights, dtype=float)
    amplitudes *= np.sqrt(rcs_m2 / np.sum(amplitudes**2))
    return np.asarray(points, dtype=float), amplitudes


def aspect_and_rotation(
    radar_position: np.ndarray,
    radar_velocity: np.ndarray,
    target_position: np.ndarray,
    target_velocity: np.ndarray,
    turn_rate_rad_s: float = 0.0,
) -> Tuple[float, float, float]:
    """
    Ground range [m], aspect [rad] and its rate [rad/s] of a target seen by a radar.

    The aspect is the angle from the line of sight (radar to target) to the
    target's nose, counter-clockwise seen from above: 0 flying directly away,
    pi head-on. Its rate is the target's own heading rate (``turn_rate_rad_s``
    is positive clockwise) less the rate at which the line of sight turns.
    """
    offset = np.asarray(target_position, dtype=float)[:2] - np.asarray(radar_position, dtype=float)[:2]
    ground_range = float(np.hypot(*offset))
    velocity = np.asarray(target_velocity, dtype=float)[:2]
    if ground_range <= 0.0 or float(np.hypot(*velocity)) <= 0.0:
        raise ValueError("the target must be away from the radar and moving")
    relative = velocity - np.asarray(radar_velocity, dtype=float)[:2]
    line_of_sight = np.arctan2(offset[1], offset[0])
    heading = np.arctan2(velocity[1], velocity[0])
    line_of_sight_rate = float(offset[0] * relative[1] - offset[1] * relative[0]) / ground_range**2
    aspect = float((heading - line_of_sight + np.pi) % (2.0 * np.pi) - np.pi)
    return ground_range, aspect, float(-turn_rate_rad_s - line_of_sight_rate)


def isar_image(
    engine: SimulationEngine,
    target_id: int,
    bandwidth_hz: float = 300e6,
    cpi_s: Optional[float] = None,
    seed: Optional[int] = 0,
) -> ImagingResult:
    """
    ISAR image of the target ``target_id`` as ``engine``'s radar sees it now.

    Without ``cpi_s`` the coherent interval is chosen for a cross-range
    resolution equal to the range resolution, between 0.2 s and
    ``MAX_ISAR_CPI_S``. The target's Doppler spread is a small part of the
    PRF, so pulses are added in groups (presummed) down to four times that
    spread; at most ``MAX_ISAR_PULSES`` groups are processed. The noise is that
    of the last look at the target (thermal, per pulse); with no look yet, a
    look is computed.

    Raises:
        ValueError: the target is unknown, out of view, or does not turn in
            front of the radar.
    """
    target = next((t for t in engine.targets if t.target_id == target_id), None)
    if target is None:
        raise ValueError(f"no target with id {target_id}")
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz must be positive")
    radar = engine.radar
    _, aspect, rotation = aspect_and_rotation(
        radar.position, radar.state.velocity, target.position, target.velocity, target.turn_rate_rad_s
    )
    if abs(rotation) < MIN_ROTATION_RAD_S:
        raise ValueError(
            f"{target.name} hardly turns in front of the radar "
            f"({np.degrees(rotation):.3f} deg/s): there is no cross-range resolution to be had"
        )
    wavelength = radar.wavelength
    range_resolution = SPEED_OF_LIGHT / (2.0 * bandwidth_hz)
    points, amplitudes = target_scatterers(target.target_type, float(target.rcs_mean))
    extent = float(np.max(np.hypot(points[:, 0], points[:, 1])))
    if cpi_s is None:
        cpi_s = float(
            np.clip(wavelength / (2.0 * abs(rotation) * range_resolution), 0.2, MAX_ISAR_CPI_S)
        )
    if cpi_s <= 0.0:
        raise ValueError("cpi_s must be positive")
    doppler_spread = 4.0 * abs(rotation) * extent / wavelength
    presum = max(1, int(np.floor(radar.prf_hz / (4.0 * doppler_spread + 20.0))))
    prf = float(radar.prf_hz) / presum
    n_pulses = int(np.clip(round(cpi_s * prf), 32, MAX_ISAR_PULSES))
    cpi_s = n_pulses / prf
    sample_rate = 1.5 * bandwidth_hz
    range_spacing = SPEED_OF_LIGHT / (2.0 * sample_rate)
    n_range = int(2 ** np.ceil(np.log2(max(128.0, 3.0 * extent / range_spacing))))

    look = engine._last_looks.get(target_id)
    if look is None or not np.isfinite(look.snr_db):
        look = engine.evaluate_look(
            target.position,
            target.velocity,
            target.mean_rcs(radar.position, radar.frequency_hz),
            target.swerling_model,
            target_id,
            draw=False,
        )
    if look.below_horizon or look.terrain_masked:
        raise ValueError(f"{target.name} is not in view of the radar: there is no echo to image")
    snr = max(float(engine._thermal_snr(look)) * presum, 1e-6)  # presumming adds coherently
    profiles = isar_range_profiles(
        points,
        amplitudes,
        fc_hz=radar.frequency_hz,
        bandwidth_hz=bandwidth_hz,
        prf_hz=prf,
        n_pulses=n_pulses,
        rotation_rate_rad_s=rotation,
        aspect_rad=aspect,
        n_range=n_range,
        sample_rate_hz=sample_rate,
        noise_power=float(np.sum(amplitudes**2)) / snr,
        seed=seed,
    )
    processor = ISARProcessor(
        fc_hz=radar.frequency_hz, bandwidth_hz=bandwidth_hz, prf_hz=prf, n_pulses=n_pulses,
        sample_rate_hz=sample_rate,
    )
    focused = processor.process_isar(profiles, rotation, range_compressed=True, align=False)
    range_axis = (np.arange(n_range, dtype=float) - n_range // 2) * range_spacing
    cross_axis = focused.cross_range_axis_m
    image = focused.image_db
    if cross_axis[0] > cross_axis[-1]:  # the body turned clockwise
        cross_axis, image = cross_axis[::-1], image[::-1]

    # Show the target and a margin, not the whole unambiguous Doppler band.
    half = max(1.5 * extent, 8.0 * focused.azimuth_resolution_m, 10.0)
    rows = np.abs(cross_axis) <= half
    columns = np.abs(range_axis) <= half
    notes = []
    unambiguous = wavelength * prf / (2.0 * abs(rotation))
    if 2.0 * extent > unambiguous:
        notes.append(
            f"The target is wider than the {unambiguous:.0f} m the PRF covers in cross-range: it folds over."
        )
    if range_resolution * focused.azimuth_resolution_m < wavelength * 2.0 * extent / 4.0:
        notes.append(
            "Scatterers at the ends of the target move through resolution cells during the interval "
            "and are smeared."
        )
    if focused.azimuth_resolution_m > extent:
        notes.append(
            f"The aspect changes by {np.degrees(abs(rotation) * cpi_s):.2f} deg in {cpi_s:.1f} s: too "
            "little to resolve the target across the line of sight."
        )
    if snr * n_pulses < 10.0:
        notes.append("The echo is too weak for an image even after integration.")
    turn = aspect
    markers = [
        Marker(
            float(x * np.cos(turn) - y * np.sin(turn)),
            float(x * np.sin(turn) + y * np.cos(turn)),
            label,
        )
        for (x, y), label in (
            ((points[:, 0].max(), 0.0), "nose"),
            ((points[:, 0].min(), 0.0), "tail"),
        )
    ]
    return ImagingResult(
        kind="isar",
        image_db=image[np.ix_(rows, columns)],
        range_axis_m=range_axis[columns],
        cross_range_axis_m=cross_axis[rows],
        range_resolution_m=range_resolution,
        cross_range_resolution_m=float(focused.azimuth_resolution_m),
        title=target.name,
        markers=markers,
        notes=notes,
        parameters={
            "bandwidth_hz": float(bandwidth_hz),
            "cpi_s": float(cpi_s),
            "pulses": float(n_pulses * presum),
            "rotation_deg_s": float(np.degrees(rotation)),
            "aspect_deg": float(np.degrees(aspect)),
            "snr_per_pulse_db": float(10.0 * np.log10(snr)),
        },
    )


def sar_image(
    engine: SimulationEngine,
    target_id: Optional[int] = None,
    centre_range_m: Optional[float] = None,
    centre_azimuth_rad: float = 0.0,
    bandwidth_hz: float = 150e6,
    platform_speed_mps: Optional[float] = None,
    platform_altitude_m: Optional[float] = None,
    swath_m: float = 500.0,
    seed: Optional[int] = 0,
) -> ImagingResult:
    """
    Stripmap SAR image of a patch of ground, broadside to the track.

    The patch is centred on the target ``target_id`` or, without one, at
    ``centre_range_m`` (default: a quarter of the instrumented range) on the
    bearing ``centre_azimuth_rad``. The track is at right angles to the line to
    the centre. The antenna is as long as the radar's azimuth beamwidth
    implies, L = 0.886 lambda / theta_3, so the azimuth resolution is L / 2
    whatever the range. Pulses are presummed down to no less than 1.25 times
    the Doppler band of the beam.

    A radar that moves is its own platform. For a standing radar
    ``platform_speed_mps`` and ``platform_altitude_m`` (default 3000 m above
    it) describe the aircraft that carries it. The noise is thermal, from the
    radar equation in free space for the energy of the radar's pulse.

    Raises:
        ValueError: the scene needs more pulses than ``MAX_SAR_PULSES``, or the
            radar stands still and no platform speed is given.
    """
    radar = engine.radar
    own_speed = float(np.hypot(radar.state.velocity[0], radar.state.velocity[1]))
    speed = platform_speed_mps if platform_speed_mps is not None else own_speed
    if speed is None or speed < 10.0:
        raise ValueError("SAR needs a moving radar: give a platform speed of at least 10 m/s")
    if bandwidth_hz <= 0.0 or swath_m <= 0.0:
        raise ValueError("bandwidth_hz and swath_m must be positive")

    origin = np.asarray(radar.position, dtype=float)
    selected = next((t for t in engine.targets if t.target_id == target_id), None)
    if target_id is not None and selected is None:
        raise ValueError(f"no target with id {target_id}")
    if selected is not None:
        centre = np.array([selected.position[0], selected.position[1], 0.0])
    else:
        ground = centre_range_m if centre_range_m is not None else 0.25 * radar.instrumented_range_m
        if ground <= 0.0:
            raise ValueError("centre_range_m must be positive")
        centre = np.array(
            [origin[0] + ground * np.sin(centre_azimuth_rad), origin[1] + ground * np.cos(centre_azimuth_rad), 0.0]
        )
    across = centre[:2] - origin[:2]
    ground_range = float(np.hypot(*across))
    if ground_range < 500.0:
        raise ValueError("the scene centre must be at least 500 m from the radar")
    across /= ground_range
    along = np.array([across[1], -across[0]])  # the track: to the right of the line to the scene
    if platform_altitude_m is not None:
        height = float(platform_altitude_m)
    else:
        height = float(origin[2]) if own_speed >= 10.0 else float(origin[2]) + 3000.0
    if height < 0.0:
        raise ValueError("platform_altitude_m cannot be negative")
    slant_range = float(np.hypot(ground_range, height))

    wavelength = radar.wavelength
    antenna_length = 0.886 * wavelength / radar.beamwidth_rad
    doppler_band = 2.0 * speed / antenna_length
    presum = max(1, int(np.floor(radar.prf_hz / (1.25 * doppler_band))))
    prf = radar.prf_hz / presum
    notes = []
    if prf < 1.1 * doppler_band:
        notes.append(
            f"The PRF of {radar.prf_hz:.0f} Hz undersamples the {doppler_band:.0f} Hz Doppler band of the "
            "beam: azimuth ambiguities."
        )
    footprint = 2.0 * wavelength * slant_range / antenna_length  # between the first nulls
    spacing = speed / prf
    scene_half = min(0.5 * swath_m, 400.0)
    azimuth_samples = int(np.ceil((footprint + 2.0 * scene_half) * 1.1 / spacing))
    if azimuth_samples > MAX_SAR_PULSES:
        raise ValueError(
            f"the beam is {footprint / 1000.0:.1f} km wide at this range: the aperture needs "
            f"{azimuth_samples} pulses, more than {MAX_SAR_PULSES}. Choose a closer scene."
        )
    azimuth_samples = max(azimuth_samples, 64)

    pulse_width = 2e-6
    sample_rate = 1.5 * bandwidth_hz
    range_spacing = SPEED_OF_LIGHT / (2.0 * sample_rate)
    chirp_samples = int(round(pulse_width * sample_rate))
    range_samples = int(np.ceil(swath_m * 1.2 / range_spacing)) + chirp_samples
    gate_start = slant_range - 0.6 * swath_m

    # Reference reflectors: a cross of five, and two pairs two and a half
    # resolution cells apart. Echoes add in amplitude: two equal reflectors in
    # phase one cell apart make a single blob, and it takes about two cells
    # before the image shows a gap between them.
    range_resolution = SPEED_OF_LIGHT / (2.0 * bandwidth_hz)
    azimuth_resolution = antenna_length / 2.0
    arm = 0.3 * min(swath_m, 2.0 * scene_half)
    reflectors = [(0.0, 0.0), (arm, 0.0), (-arm, 0.0), (0.0, arm), (0.0, -arm)]
    reflectors += [(0.5 * arm, 0.5 * arm), (0.5 * arm + PAIR_SPACING_CELLS * azimuth_resolution, 0.5 * arm)]
    reflectors += [(-0.5 * arm, -0.5 * arm), (-0.5 * arm, -0.5 * arm + PAIR_SPACING_CELLS * range_resolution)]
    positions = [[x, np.sqrt(max((slant_range + r) ** 2 - height**2, 1.0)), -height] for x, r in reflectors]
    velocities = [[0.0, 0.0, 0.0]] * len(positions)
    rcs = [REFERENCE_RCS_M2] * len(positions)
    markers = [Marker(float(r), float(x), "", "true") for x, r in reflectors[:5]]

    for target in engine.active_targets:
        offset = np.asarray(target.position, dtype=float)[:2] - origin[:2]
        x, y = float(offset @ along), float(offset @ across)
        z = float(target.position[2]) - height
        target_slant = float(np.sqrt(x**2 + y**2 + z**2))
        if abs(x) > scene_half or abs(target_slant - slant_range) > 0.5 * swath_m:
            continue
        velocity = np.asarray(target.velocity, dtype=float)
        vx, vy = float(velocity[:2] @ along), float(velocity[:2] @ across)
        positions.append([x, y, z])
        velocities.append([vx, vy, float(velocity[2])])
        rcs.append(float(target.rcs_mean))
        radial = (y * vy + z * velocity[2]) / target_slant
        markers.append(Marker(target_slant - slant_range, x, target.name, "true"))
        shift = -target_slant * radial / speed
        if abs(shift) > azimuth_resolution:
            markers.append(Marker(target_slant - slant_range, x + shift, target.name, "apparent"))
            notes.append(
                f"{target.name} moves at {radial:+.0f} m/s along the line of sight and shows "
                f"{abs(shift):.0f} m from where it is."
            )

    # Energy of one pulse on a reference reflector at the scene centre, over
    # the noise density: the SNR a matched filter gives, whatever the bandwidth.
    noise_density = noise_power_watts(radar.antenna_temperature_k, 1.0, radar.noise_figure_db)
    gain = 10.0 ** (radar.antenna_gain_db / 10.0)
    snr = (
        radar.power_watts
        * radar.pulse_width_s
        * gain**2
        * wavelength**2
        * REFERENCE_RCS_M2
        / ((4.0 * np.pi) ** 3 * slant_range**4 * noise_density * 10.0 ** (radar.system_losses_db / 10.0))
    )
    noise_power = REFERENCE_RCS_M2 / (snr * presum)  # presumming adds the pulses coherently

    processor = SarProcessor(
        fc=radar.frequency_hz, bandwidth=bandwidth_hz, prf=prf, pulse_width=pulse_width,
        platform_velocity=speed, antenna_length_m=antenna_length, sample_rate_hz=sample_rate,
    )
    raw = processor.generate_sar_raw_data(
        np.asarray(positions, dtype=float),
        np.asarray(rcs, dtype=float),
        range_samples=range_samples,
        azimuth_samples=azimuth_samples,
        noise_power=noise_power,
        seed=seed,
        range_gate_start_m=gate_start,
        target_velocities=np.asarray(velocities, dtype=float),
    )
    processor._last_reference_range_m = slant_range
    focused = processor.focus(raw)
    range_axis = focused.range_axis_m - slant_range
    cross_axis = focused.cross_range_axis_m
    rows = np.abs(range_axis) <= 0.5 * swath_m
    columns = np.abs(cross_axis) <= scene_half
    if own_speed < 10.0:
        notes.insert(
            0,
            f"The radar stands still: the image is that of a platform flying at {speed:.0f} m/s, "
            f"{height:.0f} m up.",
        )
    return ImagingResult(
        kind="sar",
        image_db=focused.image_db[np.ix_(rows, columns)].T,
        range_axis_m=range_axis[rows],
        cross_range_axis_m=cross_axis[columns],
        range_resolution_m=range_resolution,
        cross_range_resolution_m=azimuth_resolution,
        title=selected.name if selected is not None else f"{ground_range / 1000.0:.1f} km",
        markers=markers,
        notes=notes,
        parameters={
            "bandwidth_hz": float(bandwidth_hz),
            "platform_speed_mps": float(speed),
            "antenna_length_m": float(antenna_length),
            "prf_hz": float(prf),
            "pulses": float(azimuth_samples),
            "aperture_s": float(azimuth_samples / prf),
            "slant_range_m": slant_range,
            "platform_altitude_m": height,
            "snr_per_pulse_db": float(10.0 * np.log10(snr)),
        },
    )
