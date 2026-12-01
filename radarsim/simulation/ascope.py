"""
Range profile along the beam, as an A-scope shows it.

The profile is the single-pulse video after the matched filter, in units of the
mean thermal noise power: complex receiver noise (raised by any noise jamming
entering at this pointing angle), the surface clutter of each range cell after
the canceller, and the echoes of the objects in or near the main lobe at the
per-pulse SNR of their last look, weighted by the two-way azimuth pattern.
The threshold drawn over it is the one a single-pulse detector would use for
the configured false-alarm probability: fixed above the known noise level, or
the adaptive threshold of the configured CFAR run over this very profile.

Detection in the engine integrates the pulses of a dwell, so an echo may be
declared although one pulse of it stays under the line drawn here.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from radarsim.physics.clutter import ClutterModel
from radarsim.physics.constants import SPEED_OF_LIGHT
from radarsim.physics.geometry import wrap_to_pi
from radarsim.physics.radar_equation import calculate_snr, noise_power_watts
from radarsim.signal.cfar import CFARDetector, CFARType

MAX_BINS = 4000


@dataclass(frozen=True)
class RangeProfile:
    range_m: np.ndarray
    power: np.ndarray  # relative to the mean thermal noise power
    threshold: np.ndarray  # same units; nan where a CFAR window does not fit
    noise_level: float  # mean of noise plus jamming
    azimuth_rad: float
    pfa: float
    cfar: str  # "" for a fixed threshold


def range_profile(engine, max_range_m: Optional[float] = None) -> RangeProfile:
    """Single-pulse range profile of ``engine``'s radar at its present pointing angle."""
    radar = engine.radar
    resolution = SPEED_OF_LIGHT * engine.compressed_pulse_width_s / 2.0
    blind = SPEED_OF_LIGHT * radar.pulse_width_s / 2.0
    reach = float(radar.instrumented_range_m)
    if max_range_m is not None:
        reach = min(reach, float(max_range_m))
    reach = max(reach, blind + 2.0 * resolution)
    count = int(min(np.ceil((reach - blind) / resolution), MAX_BINS))
    spacing = (reach - blind) / count
    ranges = blind + (np.arange(count) + 0.5) * spacing
    azimuth = float(radar.antenna_azimuth)

    # The draw depends on the step alone, so a paused picture does not flicker
    # and the engine's own random stream is left as it was.
    rng = np.random.default_rng([int(engine.seed or 0) & 0xFFFFFFFF, int(engine._frame_count), 7])

    def complex_noise() -> np.ndarray:
        return (rng.standard_normal(count) + 1j * rng.standard_normal(count)) / np.sqrt(2.0)

    noise_watts = noise_power_watts(
        radar.antenna_temperature_k, radar.receiver_bandwidth_hz, radar.noise_figure_db
    )
    jamming = engine._jamming_power_watts(engine._jammer_states(), azimuth, 0.0)
    noise_level = 1.0 + jamming / noise_watts
    video = np.sqrt(noise_level) * complex_noise()

    if engine.clutter_enabled:
        clutter, spread = engine._clutter_to_noise_profile(azimuth, ranges)
        if engine.mti_enabled:
            clutter = clutter / 10.0 ** (
                ClutterModel.mti_improvement_factor_db(
                    engine.mti_order, radar.prf_hz, radar.wavelength, spread
                )
                / 10.0
            )
        video = video + np.sqrt(np.maximum(clutter, 0.0)) * complex_noise()

    def add_echo(range_m: float, snr: float) -> None:
        if not (ranges[0] - spacing <= range_m <= ranges[-1] + spacing) or snr <= 0.0:
            return
        phase = np.exp(2j * np.pi * rng.random())
        if spacing <= 1.001 * resolution:
            video[:] += np.sqrt(snr) * phase * np.sinc((ranges - range_m) / resolution)
        else:  # the display is coarser than a cell: keep the peak
            video[int(np.argmin(np.abs(ranges - range_m)))] += np.sqrt(snr) * phase

    for target in engine.active_targets:
        look = engine._last_looks.get(target.target_id)
        if look is None or look.terrain_masked:
            continue
        geom = radar.calculate_target_geometry(target.position, target.velocity)
        offset = wrap_to_pi(geom["azimuth_rad"] - azimuth)
        if abs(offset) > 2.0 * radar.beamwidth_rad:
            continue
        shown = look.apparent_range_m if np.isfinite(look.apparent_range_m) else geom["range_m"]
        add_echo(float(shown), engine._thermal_snr(look) * radar.azimuth_gain(offset) ** 2)
    for false_target in engine.false_targets:
        geom = radar.calculate_target_geometry(false_target.position, false_target.velocity)
        offset = wrap_to_pi(geom["azimuth_rad"] - azimuth)
        if abs(offset) > 2.0 * radar.beamwidth_rad or geom["range_m"] < 100.0:
            continue
        thermal = (
            10.0 ** (calculate_snr(engine._radar_params, false_target.rcs_m2, geom["range_m"]) / 10.0)
            * engine.pulse_compression_gain
        )
        add_echo(float(geom["range_m"]), thermal * radar.azimuth_gain(offset) ** 2)

    power = np.abs(video) ** 2
    pfa = float(engine.probability_false_alarm)
    if engine.cfar is not None:
        detector = CFARDetector(
            guard_cells=int(engine.cfar.guard_cells),
            reference_cells=max(1, int(engine.cfar.reference_cells) // 2),
            pfa=pfa,
            cfar_type=CFARType[engine.cfar.cfar_type],
        )
        _, threshold = detector.detect(power)
        threshold = np.where(threshold > 0.0, threshold, np.nan)
        cfar = engine.cfar.cfar_type
    else:
        threshold = np.full(count, -np.log(pfa) * noise_level)
        cfar = ""
    return RangeProfile(
        range_m=ranges,
        power=power,
        threshold=threshold,
        noise_level=float(noise_level),
        azimuth_rad=azimuth,
        pfa=pfa,
        cfar=cfar,
    )
