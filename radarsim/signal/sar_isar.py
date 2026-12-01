"""
Broadside stripmap SAR and turntable ISAR.

SAR: ``SarProcessor`` makes the raw echoes of point scatterers seen from a
platform on a straight track, with the two-way pattern of its antenna, and
``range_doppler_focus`` turns them into an image by the range-Doppler
algorithm: range compression, secondary range compression, range cell
migration correction and azimuth compression with the hyperbolic phase of each
range gate.

ISAR: ``isar_range_profiles`` makes the range profiles of a rigid set of
scatterers turning in front of the radar and ``ISARProcessor`` resolves them in
cross-range by their Doppler.

Limits: zero squint, a straight track at constant speed, no autofocus. The
translation of an ISAR target is taken as already removed; only the envelope is
re-aligned.

References:
    Cumming, I.G. & Wong, F.H., "Digital Processing of Synthetic Aperture Radar
        Data", Artech House, 2005, Ch. 6 (range-Doppler algorithm, SRC)
    Chen, V.C. & Martorella, M., "Inverse Synthetic Aperture Radar Imaging",
        SciTech, 2014, Ch. 2-3
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import fftconvolve, windows

from radarsim.physics.constants import SPEED_OF_LIGHT as c

RCMC_TAPS = 8  # length of the windowed-sinc interpolator


@dataclass
class SARImageResult:
    image_db: np.ndarray
    range_axis_m: np.ndarray
    cross_range_axis_m: np.ndarray
    range_resolution_m: float
    azimuth_resolution_m: float
    complex_image: np.ndarray | None = None
    metadata: dict[str, Any] | None = None


def _validate_positive(**values: float) -> None:
    for name, value in values.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")


def _lfm_chirp(bandwidth_hz: float, pulse_width_s: float, sample_rate_hz: float) -> np.ndarray:
    sample_count = max(1, int(round(pulse_width_s * sample_rate_hz)))
    fast_time = (
        np.arange(sample_count, dtype=float) - (sample_count - 1.0) / 2.0
    ) / sample_rate_hz
    chirp_rate = bandwidth_hz / pulse_width_s
    return np.exp(1j * np.pi * chirp_rate * fast_time**2)


def _range_compress(raw_data: np.ndarray, reference: np.ndarray, axis: int) -> np.ndarray:
    matched = np.conj(reference[::-1]) / np.linalg.norm(reference)
    shape = [1] * raw_data.ndim
    shape[axis] = matched.size
    full = fftconvolve(raw_data, matched.reshape(shape), mode="full", axes=axis)
    slices = [slice(None)] * raw_data.ndim
    start = matched.size - 1
    slices[axis] = slice(start, start + raw_data.shape[axis])
    return full[tuple(slices)]


def _normalized_db(image: np.ndarray, floor_db: float = -120.0) -> np.ndarray:
    magnitude = np.abs(image)
    peak = float(magnitude.max(initial=0.0))
    if peak == 0.0:
        return np.full(magnitude.shape, floor_db)
    return np.maximum(20.0 * np.log10(np.maximum(magnitude / peak, 1e-15)), floor_db)


def _interpolation_kernel(steps: int = 64) -> np.ndarray:
    """Kaiser-windowed sinc weights, (steps + 1, RCMC_TAPS), for fractions 0 ... 1."""
    half = RCMC_TAPS // 2
    fraction = np.arange(steps + 1, dtype=float)[:, np.newaxis] / steps
    taps = np.arange(-half + 1, half + 1, dtype=float)[np.newaxis, :]
    distance = taps - fraction
    window = np.i0(2.5 * np.sqrt(np.clip(1.0 - (distance / half) ** 2, 0.0, None))) / np.i0(2.5)
    kernel = np.sinc(distance) * window
    # The truncated sinc does not sum to exactly one; keep the gain flat.
    return kernel / kernel.sum(axis=1, keepdims=True)


_KERNEL = _interpolation_kernel()


def _sinc_shift_columns(data: np.ndarray, query_bins: np.ndarray) -> np.ndarray:
    """
    Resample every column of ``data`` at the fractional row positions
    ``query_bins`` (same shape) with a Kaiser-windowed sinc of ``RCMC_TAPS``
    points. Rows outside the data read as zero.
    """
    n_rows = data.shape[0]
    steps = _KERNEL.shape[0] - 1
    base = np.floor(query_bins).astype(np.intp)
    fraction_index = np.rint((query_bins - base) * steps).astype(np.intp)
    result = np.zeros_like(data)
    half = RCMC_TAPS // 2
    for tap_index, tap in enumerate(range(-half + 1, half + 1)):
        rows = base + tap
        weight = _KERNEL[fraction_index, tap_index]
        weight[(rows < 0) | (rows >= n_rows)] = 0.0
        result += weight * np.take_along_axis(data, np.clip(rows, 0, n_rows - 1), axis=0)
    return result


def range_doppler_focus(
    raw_data: np.ndarray,
    bandwidth_hz: float,
    prf_hz: float,
    fc_hz: float,
    platform_velocity_mps: float,
    antenna_length_m: float = 1.0,
    *,
    sample_rate_hz: float | None = None,
    pulse_width_s: float = 1e-6,
    reference_range_m: float | None = None,
    range_gate_start_m: float = 0.0,
    secondary_range_compression: bool = True,
    azimuth_window: str = "none",
) -> SARImageResult:
    """
    Focus broadside, constant-velocity stripmap data with the range-Doppler
    algorithm.

    ``raw_data`` is (range samples, pulses). With D(f) = sqrt(1 - (lambda f /
    2V)^2) at Doppler frequency f, a scatterer whose closest range is R0 lies
    at R0 / D: every range gate is read back from there (range cell migration
    correction) and the azimuth phase 4 pi R0 D / lambda is removed, for each
    gate with its own R0. Secondary range compression removes the range
    broadening the range-azimuth coupling leaves at the edges of the Doppler
    band; it uses the reference range for the whole swath.

    ``azimuth_window`` ("none" or "hamming") weights the processed Doppler band
    of 2V / antenna length to lower the azimuth sidelobes at the cost of
    resolution.
    """
    sample_rate_hz = bandwidth_hz if sample_rate_hz is None else sample_rate_hz
    _validate_positive(
        bandwidth_hz=bandwidth_hz,
        prf_hz=prf_hz,
        fc_hz=fc_hz,
        platform_velocity_mps=platform_velocity_mps,
        antenna_length_m=antenna_length_m,
        sample_rate_hz=sample_rate_hz,
        pulse_width_s=pulse_width_s,
    )
    if sample_rate_hz < bandwidth_hz:
        raise ValueError("sample_rate_hz must be at least the complex bandwidth")
    if range_gate_start_m < 0.0 or not np.isfinite(range_gate_start_m):
        raise ValueError("range_gate_start_m must be finite and non-negative")
    if azimuth_window not in ("none", "hamming"):
        raise ValueError("azimuth_window must be 'none' or 'hamming'")
    raw_data = np.asarray(raw_data, dtype=np.complex128)
    if raw_data.ndim != 2 or min(raw_data.shape) < 2:
        raise ValueError("raw_data must be a two-dimensional complex array")
    if not np.all(np.isfinite(raw_data)):
        raise ValueError("raw_data must be finite")

    n_range, n_azimuth = raw_data.shape
    wavelength = c / fc_hz
    range_spacing = c / (2.0 * sample_rate_hz)
    range_resolution = c / (2.0 * bandwidth_hz)
    aperture_length = platform_velocity_mps * n_azimuth / prf_hz
    range_axis = range_gate_start_m + np.arange(n_range, dtype=float) * range_spacing
    if reference_range_m is None:
        reference_range_m = range_gate_start_m + range_spacing * (n_range - 1) / 2.0
    if reference_range_m <= 0.0 or not np.isfinite(reference_range_m):
        raise ValueError("reference_range_m must be finite and positive")

    chirp = _lfm_chirp(bandwidth_hz, pulse_width_s, sample_rate_hz)
    range_compressed = _range_compress(raw_data, chirp, axis=0)
    doppler_data = np.fft.fft(range_compressed, axis=1)
    doppler_hz = np.fft.fftfreq(n_azimuth, d=1.0 / prf_hz)
    normalized = wavelength * doppler_hz / (2.0 * platform_velocity_mps)
    visible = np.abs(normalized) < 1.0
    migration_factor = np.ones_like(doppler_hz)  # D(f)
    migration_factor[visible] = np.sqrt(1.0 - normalized[visible] ** 2)

    if secondary_range_compression:
        # The coupling adds a range chirp of rate K_src to the Doppler bin f;
        # it is taken out in the range-frequency domain.
        range_hz = np.fft.fftfreq(n_range, d=1.0 / sample_rate_hz)
        inverse_rate = (
            c
            * reference_range_m
            * doppler_hz**2
            / (2.0 * platform_velocity_mps**2 * fc_hz**3 * migration_factor**3)
        )
        spectrum = np.fft.fft(doppler_data, axis=0)
        spectrum *= np.exp(-1j * np.pi * range_hz[:, np.newaxis] ** 2 * inverse_rate[np.newaxis, :])
        doppler_data = np.fft.ifft(spectrum, axis=0)

    # Only the Doppler band of the main lobe is processed.
    processed_bandwidth = min(2.0 * platform_velocity_mps / antenna_length_m, prf_hz)
    weight = (visible & (np.abs(doppler_hz) <= processed_bandwidth / 2.0)).astype(float)
    if azimuth_window == "hamming":
        weight *= 0.54 + 0.46 * np.cos(2.0 * np.pi * doppler_hz / processed_bandwidth)
    used = np.flatnonzero(weight > 0.0)
    factor = migration_factor[used][np.newaxis, :]

    # Range cell migration: the gate of closest range R0 reads from R0 / D.
    bins = np.arange(n_range, dtype=float)[:, np.newaxis]
    shift_bins = range_axis[:, np.newaxis] * (1.0 / factor - 1.0) / range_spacing
    corrected = _sinc_shift_columns(doppler_data[:, used], bins + shift_bins)

    azimuth_filter = np.exp(1j * 4.0 * np.pi * range_axis[:, np.newaxis] * (factor - 1.0) / wavelength)
    spectrum_out = np.zeros_like(doppler_data)
    spectrum_out[:, used] = corrected * azimuth_filter * weight[used][np.newaxis, :]
    focused = np.fft.ifft(spectrum_out, axis=1)

    real_aperture_limit = antenna_length_m / 2.0
    sampled_aperture_limit = wavelength * reference_range_m / (2.0 * aperture_length)
    azimuth_resolution = max(real_aperture_limit, sampled_aperture_limit)
    cross_range_axis = (
        np.arange(n_azimuth, dtype=float) - (n_azimuth - 1.0) / 2.0
    ) * platform_velocity_mps / prf_hz

    return SARImageResult(
        image_db=_normalized_db(focused),
        complex_image=focused,
        range_axis_m=range_axis,
        cross_range_axis_m=cross_range_axis,
        range_resolution_m=range_resolution,
        azimuth_resolution_m=azimuth_resolution,
        metadata={
            "sample_rate_hz": sample_rate_hz,
            "reference_range_m": reference_range_m,
            "aperture_length_m": aperture_length,
            "range_sample_spacing_m": range_spacing,
            "range_gate_start_m": range_gate_start_m,
            "processed_doppler_bandwidth_hz": processed_bandwidth,
            "secondary_range_compression": bool(secondary_range_compression),
            "azimuth_window": azimuth_window,
            "algorithm": "range_doppler",
        },
    )


class SarProcessor:
    """A stripmap SAR on a straight track: raw data of point scatterers and their image."""

    def __init__(
        self,
        fc: float = 10e9,
        bandwidth: float = 100e6,
        prf: float = 1000.0,
        pulse_width: float = 1e-6,
        platform_velocity: float = 100.0,
        antenna_length_m: float = 1.0,
        sample_rate_hz: float | None = None,
    ) -> None:
        sample_rate_hz = bandwidth if sample_rate_hz is None else sample_rate_hz
        _validate_positive(
            fc=fc,
            bandwidth=bandwidth,
            prf=prf,
            pulse_width=pulse_width,
            platform_velocity=platform_velocity,
            antenna_length_m=antenna_length_m,
            sample_rate_hz=sample_rate_hz,
        )
        if sample_rate_hz < bandwidth:
            raise ValueError("sample_rate_hz must be at least the complex bandwidth")
        self.fc = float(fc)
        self.bandwidth = float(bandwidth)
        self.prf = float(prf)
        self.pulse_width = float(pulse_width)
        self.v = float(platform_velocity)
        self.antenna_length = float(antenna_length_m)
        self.sample_rate_hz = float(sample_rate_hz)
        self.wavelength = c / self.fc
        self.range_resolution = c / (2.0 * self.bandwidth)
        self.azimuth_resolution = self.antenna_length / 2.0
        self._last_reference_range_m: float | None = None
        self._last_range_gate_start_m = 0.0

    @property
    def doppler_bandwidth_hz(self) -> float:
        """Doppler band the main lobe of the antenna spans: 2 V / L."""
        return 2.0 * self.v / self.antenna_length

    def generate_chirp_reference(self) -> np.ndarray:
        return _lfm_chirp(self.bandwidth, self.pulse_width, self.sample_rate_hz)

    def generate_sar_raw_data(
        self,
        target_positions: np.ndarray,
        target_rcs: np.ndarray,
        range_samples: int = 1024,
        azimuth_samples: int = 512,
        noise_power: float = 0.0,
        seed: int | None = None,
        range_gate_start_m: float | None = None,
        target_velocities: np.ndarray | None = None,
        antenna_pattern: bool = True,
    ) -> np.ndarray:
        """
        Raw echoes, (range samples, pulses), of point scatterers.

        The platform flies along x through the origin at the middle pulse;
        positions are (x along track, y across, z) at that instant and
        ``target_velocities``, if given, move the scatterers during the
        aperture. Each echo is the transmitted chirp at its true, fractional
        delay with the phase -4 pi R / lambda, weighted (``antenna_pattern``)
        by the two-way pattern of a uniform aperture of the antenna's length,
        sinc^2(L sin(theta) / lambda), theta off broadside.
        """
        positions = np.asarray(target_positions, dtype=float)
        rcs = np.asarray(target_rcs, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("target_positions must have shape (n, 3)")
        if rcs.shape != (positions.shape[0],):
            raise ValueError("target_rcs must have one value per target")
        if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(rcs)):
            raise ValueError("target data must be finite")
        if np.any(rcs < 0.0) or range_samples < 2 or azimuth_samples < 2:
            raise ValueError("RCS must be non-negative and sample counts at least two")
        if noise_power < 0.0 or not np.isfinite(noise_power):
            raise ValueError("noise_power must be finite and non-negative")
        if target_velocities is None:
            velocities = np.zeros_like(positions)
        else:
            velocities = np.asarray(target_velocities, dtype=float)
            if velocities.shape != positions.shape or not np.all(np.isfinite(velocities)):
                raise ValueError("target_velocities must match target_positions and be finite")

        rng = np.random.default_rng(seed)
        noise_std = np.sqrt(noise_power / 2.0)
        raw = noise_std * (
            rng.standard_normal((range_samples, azimuth_samples))
            + 1j * rng.standard_normal((range_samples, azimuth_samples))
        )
        chirp_samples = max(1, int(round(self.pulse_width * self.sample_rate_hz)))
        chirp_rate = self.bandwidth / self.pulse_width
        slow_time = (
            np.arange(azimuth_samples, dtype=float) - (azimuth_samples - 1.0) / 2.0
        ) / self.prf
        platform_x = self.v * slow_time
        ranges_at_center = np.linalg.norm(positions, axis=1)
        range_spacing = c / (2.0 * self.sample_rate_hz)
        if range_gate_start_m is None:
            gate_center = float(np.median(ranges_at_center)) if ranges_at_center.size else 0.0
            gate_span = (range_samples - 1) * range_spacing
            range_gate_start_m = max(0.0, gate_center - gate_span / 2.0)
        if range_gate_start_m < 0.0 or not np.isfinite(range_gate_start_m):
            raise ValueError("range_gate_start_m must be finite and non-negative")
        self._last_range_gate_start_m = float(range_gate_start_m)

        sample_index = np.arange(range_samples, dtype=float)[:, np.newaxis]
        for position, velocity, target_rcs_m2 in zip(positions, velocities, rcs):
            if target_rcs_m2 == 0.0:
                continue
            along = position[0] + velocity[0] * slow_time - platform_x
            across = position[1] + velocity[1] * slow_time
            height = position[2] + velocity[2] * slow_time
            slant_range = np.sqrt(along**2 + across**2 + height**2)
            amplitude = np.sqrt(target_rcs_m2) * np.exp(-1j * 4.0 * np.pi * slant_range / self.wavelength)
            if antenna_pattern:
                amplitude = amplitude * np.sinc(self.antenna_length * along / (slant_range * self.wavelength)) ** 2
            # First sample of the echo, fractional; the chirp is centred half
            # its length later, as in ``generate_chirp_reference``.
            delay = (slant_range - self._last_range_gate_start_m) / range_spacing
            first = int(np.floor(delay.min()))
            last = int(np.ceil(delay.max())) + chirp_samples
            rows = slice(max(first, 0), min(last + 1, range_samples))
            if rows.start >= rows.stop:
                continue
            offset = sample_index[rows] - delay[np.newaxis, :]  # samples into the echo
            inside = (offset > -0.5) & (offset < chirp_samples - 0.5)
            fast_time = (offset - (chirp_samples - 1.0) / 2.0) / self.sample_rate_hz
            raw[rows] += np.where(
                inside, amplitude[np.newaxis, :] * np.exp(1j * np.pi * chirp_rate * fast_time**2), 0.0
            )

        if ranges_at_center.size:
            self._last_reference_range_m = float(np.median(ranges_at_center))
        return raw

    def focus(
        self,
        raw_data: np.ndarray,
        secondary_range_compression: bool = True,
        azimuth_window: str = "none",
    ) -> SARImageResult:
        """Image of the raw data last made by ``generate_sar_raw_data``."""
        return range_doppler_focus(
            raw_data,
            self.bandwidth,
            self.prf,
            self.fc,
            self.v,
            self.antenna_length,
            sample_rate_hz=self.sample_rate_hz,
            pulse_width_s=self.pulse_width,
            reference_range_m=self._last_reference_range_m,
            range_gate_start_m=self._last_range_gate_start_m,
            secondary_range_compression=secondary_range_compression,
            azimuth_window=azimuth_window,
        )

    def range_doppler_algorithm(self, raw_data: np.ndarray) -> np.ndarray:
        """Complex image of ``raw_data`` (see ``focus`` for the axes)."""
        result = self.focus(raw_data)
        assert result.complex_image is not None  # range_doppler_focus always sets it
        return result.complex_image

    def calculate_image_quality(self, image: np.ndarray) -> dict[str, float]:
        magnitude = np.abs(np.asarray(image, dtype=np.complex128))
        if magnitude.ndim != 2 or magnitude.size == 0 or not np.all(np.isfinite(magnitude)):
            raise ValueError("image must be a finite non-empty two-dimensional array")
        power = magnitude**2
        noise_power = float(np.median(power) / np.log(2.0))
        peak_power = float(power.max())
        signal_power = max(peak_power - noise_power, 0.0)
        snr_db = 10.0 * np.log10(max(signal_power / max(noise_power, 1e-30), 1e-30))
        mean_magnitude = float(magnitude.mean())
        nonzero = magnitude[magnitude > 0.0]
        floor = float(np.percentile(nonzero, 1.0)) if nonzero.size else 1e-30
        dynamic_range = 20.0 * np.log10(max(float(magnitude.max()) / max(floor, 1e-30), 1.0))
        return {
            "SNR_dB": snr_db,
            "Contrast": float(magnitude.std() / max(mean_magnitude, 1e-30)),
            "Range_Resolution_m": self.range_resolution,
            "Azimuth_Resolution_m": self.azimuth_resolution,
            "Resolution_m2": self.range_resolution * self.azimuth_resolution,
            "Dynamic_Range_dB": dynamic_range,
        }


def half_power_width(profile: np.ndarray, spacing: float, oversample: int = 16) -> float:
    """
    Width of the main lobe of a complex ``profile`` at -3 dB, in the units of
    ``spacing``. The profile is first interpolated ``oversample`` times by
    padding its spectrum, so that a lobe one or two samples wide is measured
    and not the straight line between its samples.
    """
    values = np.asarray(profile)
    if values.size < 3 or np.abs(values).max() <= 0.0:
        raise ValueError("profile needs at least three samples and a peak")
    if oversample > 1:
        count = values.size
        spectrum = np.fft.fftshift(np.fft.fft(values.astype(complex)))
        padded = np.zeros(count * oversample, dtype=complex)
        low = (count * oversample - count) // 2
        padded[low : low + count] = spectrum
        values = np.fft.ifft(np.fft.ifftshift(padded)) * oversample
        spacing = spacing / oversample
    magnitude = np.abs(values)
    peak = int(np.argmax(magnitude))
    level = magnitude[peak] / np.sqrt(2.0)

    def crossing(step: int) -> float:
        index = peak
        while 0 <= index + step < magnitude.size and magnitude[index + step] >= level:
            index += step
        neighbour = index + step
        if not 0 <= neighbour < magnitude.size:
            return float(abs(index - peak))
        inner, outer = magnitude[index], magnitude[neighbour]
        return abs(index - peak) + (inner - level) / max(inner - outer, 1e-30)

    return float((crossing(-1) + crossing(1)) * spacing)


def isar_range_profiles(
    scatterers_m: np.ndarray,
    amplitudes: np.ndarray,
    *,
    fc_hz: float,
    bandwidth_hz: float,
    prf_hz: float,
    n_pulses: int,
    rotation_rate_rad_s: float,
    aspect_rad: float = 0.0,
    n_range: int = 256,
    sample_rate_hz: float | None = None,
    noise_power: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """
    Compressed range profiles, (pulses, range samples), of a turning rigid body.

    ``scatterers_m`` are (x, y) in the body, x along the nose. At the middle
    pulse the nose points ``aspect_rad`` away from the direction to the radar,
    and the body turns at ``rotation_rate_rad_s`` about the vertical. With the
    turn angle a, a scatterer lies x cos a - y sin a down range of the centre
    and x sin a + y cos a across; its echo is a sinc of the range resolution
    with the phase -4 pi r / lambda. The centre of the body sits in the middle
    range sample.
    """
    sample_rate_hz = bandwidth_hz if sample_rate_hz is None else sample_rate_hz
    _validate_positive(
        fc_hz=fc_hz, bandwidth_hz=bandwidth_hz, prf_hz=prf_hz, sample_rate_hz=sample_rate_hz
    )
    points = np.asarray(scatterers_m, dtype=float)
    weights = np.asarray(amplitudes, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or weights.shape != (points.shape[0],):
        raise ValueError("scatterers_m must have shape (n, 2) with one amplitude each")
    if n_pulses < 2 or n_range < 2:
        raise ValueError("n_pulses and n_range must be at least two")
    if noise_power < 0.0 or not np.isfinite(noise_power):
        raise ValueError("noise_power must be finite and non-negative")
    wavelength = c / fc_hz
    range_spacing = c / (2.0 * sample_rate_hz)
    slow_time = (np.arange(n_pulses, dtype=float) - (n_pulses - 1.0) / 2.0) / prf_hz
    angle = aspect_rad + rotation_rate_rad_s * slow_time
    gates = (np.arange(n_range, dtype=float) - n_range // 2) * range_spacing

    rng = np.random.default_rng(seed)
    noise_std = np.sqrt(noise_power / 2.0)
    profiles = noise_std * (
        rng.standard_normal((n_pulses, n_range)) + 1j * rng.standard_normal((n_pulses, n_range))
    )
    for (x, y), weight in zip(points, weights):
        down_range = x * np.cos(angle) - y * np.sin(angle)
        envelope = np.sinc(2.0 * bandwidth_hz * (gates[np.newaxis, :] - down_range[:, np.newaxis]) / c)
        profiles += weight * envelope * np.exp(-1j * 4.0 * np.pi * down_range / wavelength)[:, np.newaxis]
    return profiles


class ISARProcessor:
    """Range-align and Doppler-focus turntable ISAR measurements."""

    def __init__(
        self,
        fc_hz: float = 10e9,
        bandwidth_hz: float = 100e6,
        prf_hz: float = 1000.0,
        n_pulses: int = 64,
        pulse_width_s: float = 1e-6,
        sample_rate_hz: float | None = None,
    ) -> None:
        sample_rate_hz = bandwidth_hz if sample_rate_hz is None else sample_rate_hz
        _validate_positive(
            fc_hz=fc_hz,
            bandwidth_hz=bandwidth_hz,
            prf_hz=prf_hz,
            pulse_width_s=pulse_width_s,
            sample_rate_hz=sample_rate_hz,
        )
        if n_pulses < 2:
            raise ValueError("n_pulses must be at least two")
        if sample_rate_hz < bandwidth_hz:
            raise ValueError("sample_rate_hz must be at least the complex bandwidth")
        self.fc_hz = float(fc_hz)
        self.bandwidth_hz = float(bandwidth_hz)
        self.prf_hz = float(prf_hz)
        self.n_pulses = int(n_pulses)
        self.pulse_width_s = float(pulse_width_s)
        self.sample_rate_hz = float(sample_rate_hz)
        self.wavelength_m = c / self.fc_hz
        self.range_res_m = c / (2.0 * self.bandwidth_hz)

    def process_isar(
        self,
        cpi_data: np.ndarray,
        rotation_rate_rps: float = 0.01,
        *,
        range_compressed: bool = False,
        align: bool = True,
    ) -> SARImageResult:
        """
        Image of (pulses, range samples) data from a body turning at
        ``rotation_rate_rps`` [rad/s]. ``align`` re-aligns the envelopes of the
        profiles by correlation, which a target with residual range walk
        needs; data already aligned (``isar_range_profiles``) should pass
        ``align=False``, since correlating profiles of a turning body also
        follows its strongest scatterer.
        """
        data = np.asarray(cpi_data, dtype=np.complex128)
        if data.ndim != 2 or min(data.shape) < 2 or not np.all(np.isfinite(data)):
            raise ValueError("cpi_data must be a finite two-dimensional array")
        if rotation_rate_rps == 0.0 or not np.isfinite(rotation_rate_rps):
            raise ValueError("rotation_rate_rps must be finite and nonzero")
        n_pulses, n_range = data.shape
        if not range_compressed:
            chirp = _lfm_chirp(
                self.bandwidth_hz, self.pulse_width_s, self.sample_rate_hz
            )
            profiles = _range_compress(data, chirp, axis=1)
        else:
            profiles = data.copy()
        aligned = self._motion_compensate(profiles) if align else profiles
        window = windows.hamming(n_pulses, sym=False)
        focused = np.fft.fftshift(
            np.fft.fft(aligned * window[:, np.newaxis], axis=0), axes=0
        ) / window.sum()

        doppler_hz = np.fft.fftshift(
            np.fft.fftfreq(n_pulses, d=1.0 / self.prf_hz)
        )
        cross_range_axis = (
            self.wavelength_m * doppler_hz / (2.0 * rotation_rate_rps)
        )
        angular_span = abs(rotation_rate_rps) * n_pulses / self.prf_hz
        cross_range_resolution = self.wavelength_m / (2.0 * angular_span)
        range_axis = np.arange(n_range, dtype=float) * c / (
            2.0 * self.sample_rate_hz
        )
        return SARImageResult(
            image_db=_normalized_db(focused),
            complex_image=focused,
            range_axis_m=range_axis,
            cross_range_axis_m=cross_range_axis,
            range_resolution_m=self.range_res_m,
            azimuth_resolution_m=cross_range_resolution,
            metadata={
                "rotation_rate_rad_s": rotation_rate_rps,
                "angular_span_rad": angular_span,
                "algorithm": "range_aligned_doppler",
            },
        )

    @staticmethod
    def _shift_without_wrap(profile: np.ndarray, shift: int) -> np.ndarray:
        shifted = np.zeros_like(profile)
        if shift == 0:
            shifted[:] = profile
        elif shift > 0:
            shifted[shift:] = profile[:-shift]
        else:
            shifted[:shift] = profile[-shift:]
        return shifted

    def _motion_compensate(self, range_profiles: np.ndarray) -> np.ndarray:
        n_pulses, n_range = range_profiles.shape
        reference = np.abs(range_profiles[n_pulses // 2])
        aligned = np.zeros_like(range_profiles)
        for pulse_index, profile in enumerate(range_profiles):
            correlation = np.correlate(np.abs(profile), reference, mode="full")
            displacement = int(np.argmax(correlation) - (n_range - 1))
            aligned[pulse_index] = self._shift_without_wrap(profile, -displacement)
        return aligned
