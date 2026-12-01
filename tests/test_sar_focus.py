"""
Stripmap SAR and ISAR against what theory gives for a point scatterer: the
-3 dB widths 0.886 c / 2B in range and about L / 2 in azimuth, the position of
the peak, the gain of secondary range compression where the beam is wide, and
the azimuth displacement of a scatterer that moves across the track.
"""

import numpy as np
import pytest

from radarsim.physics.constants import SPEED_OF_LIGHT
from radarsim.signal.sar_isar import (
    ISARProcessor,
    SarProcessor,
    half_power_width,
    isar_range_profiles,
)


def _focused_points(sar, positions, range_samples, azimuth_samples, **focus):
    raw = sar.generate_sar_raw_data(
        positions, np.ones(len(positions)), range_samples=range_samples, azimuth_samples=azimuth_samples
    )
    result = sar.focus(raw, **focus)
    image = result.complex_image
    range_spacing = result.range_axis_m[1] - result.range_axis_m[0]
    azimuth_spacing = result.cross_range_axis_m[1] - result.cross_range_axis_m[0]
    measured = []
    for x, y, _ in positions:
        row = int(round((y - result.range_axis_m[0]) / range_spacing))
        column = int(np.argmin(np.abs(result.cross_range_axis_m - x)))
        window = np.abs(image[row - 6 : row + 7, column - 20 : column + 21])
        peak = np.unravel_index(np.argmax(window), window.shape)
        r, a = row - 6 + peak[0], column - 20 + peak[1]
        measured.append(
            {
                "range_m": result.range_axis_m[r],
                "cross_range_m": result.cross_range_axis_m[a],
                "peak": float(np.abs(image[r, a])),
                "range_width_m": half_power_width(image[:, a], range_spacing),
                "azimuth_width_m": half_power_width(image[r, :], azimuth_spacing),
                "row": r,
                "column": a,
            }
        )
    return result, measured


def test_half_power_width_of_a_sinc_is_0_886_of_its_null_spacing():
    samples = np.arange(-64, 64) / 1.5  # 1.5 samples per null spacing
    assert half_power_width(np.sinc(samples - 0.31), 1.0 / 1.5) == pytest.approx(0.886, abs=0.005)
    with pytest.raises(ValueError):
        half_power_width(np.zeros(8), 1.0)


def test_point_scatterers_focus_to_the_theoretical_widths_at_l_band():
    # 2 m antenna at 1.25 GHz: a beam of 6.9 deg, 7 range gates of migration.
    sar = SarProcessor(
        fc=1.25e9, bandwidth=50e6, prf=400.0, pulse_width=2e-6, platform_velocity=100.0,
        antenna_length_m=2.0, sample_rate_hz=75e6,
    )
    positions = np.array([[0.0, 8_000.0, 0.0], [20.0, 8_040.0, 0.0], [-30.0, 7_940.0, 0.0]])
    result, measured = _focused_points(sar, positions, 512, 8_192)
    for point, (x, y, _) in zip(measured, positions):
        assert point["range_m"] == pytest.approx(y, abs=2.0)  # one range sample
        assert point["cross_range_m"] == pytest.approx(x, abs=0.26)  # one azimuth sample
        assert point["range_width_m"] == pytest.approx(0.886 * SPEED_OF_LIGHT / (2 * 50e6), rel=0.03)
        assert point["azimuth_width_m"] == pytest.approx(1.0, rel=0.05)  # L / 2
    peaks = [point["peak"] for point in measured]
    assert max(peaks) / min(peaks) < 1.05  # equal scatterers, equal brightness
    assert result.azimuth_resolution_m == pytest.approx(1.0)
    assert result.metadata["processed_doppler_bandwidth_hz"] == pytest.approx(100.0)


def test_secondary_range_compression_restores_the_focus_of_a_wide_beam():
    # 1.5 m antenna at 400 MHz: a beam of 29 deg. Without SRC the coupling of
    # range and azimuth spreads the point in both.
    sar = SarProcessor(
        fc=0.4e9, bandwidth=100e6, prf=300.0, pulse_width=2e-6, platform_velocity=100.0,
        antenna_length_m=1.5, sample_rate_hz=150e6,
    )
    positions = np.array([[0.0, 3_000.0, 0.0], [20.0, 3_040.0, 0.0]])
    theory_range = 0.886 * SPEED_OF_LIGHT / (2 * 100e6)
    _, with_src = _focused_points(sar, positions, 768, 8_192, secondary_range_compression=True)
    _, without = _focused_points(sar, positions, 768, 8_192, secondary_range_compression=False)
    for good, poor in zip(with_src, without):
        assert good["range_width_m"] == pytest.approx(theory_range, rel=0.06)
        assert good["azimuth_width_m"] == pytest.approx(0.75, rel=0.05)
        assert poor["range_width_m"] > 1.2 * good["range_width_m"]
        assert poor["azimuth_width_m"] > 1.2 * good["azimuth_width_m"]
        assert 20.0 * np.log10(good["peak"] / poor["peak"]) > 3.0


def test_raw_data_carries_the_two_way_antenna_pattern():
    sar = SarProcessor(
        fc=10e9, bandwidth=20e6, prf=1000.0, pulse_width=2e-6, platform_velocity=100.0,
        antenna_length_m=1.0,
    )
    position, samples = np.array([[0.0, 2_000.0, 0.0]]), 2_048
    raw = sar.generate_sar_raw_data(position, np.array([4.0]), range_samples=256, azimuth_samples=samples)
    flat = sar.generate_sar_raw_data(
        position, np.array([4.0]), range_samples=256, azimuth_samples=samples, antenna_pattern=False
    )
    energy, flat_energy = np.sum(np.abs(raw) ** 2, axis=0), np.sum(np.abs(flat) ** 2, axis=0)
    chirp_samples = len(sar.generate_chirp_reference())
    assert flat_energy[samples // 2] == pytest.approx(4.0 * chirp_samples, rel=1e-6)
    assert np.ptp(flat_energy) / flat_energy.mean() < 1e-6
    assert energy[samples // 2] == pytest.approx(4.0 * chirp_samples, rel=1e-3)
    # First null where L sin(theta) / lambda = 1: 60 m along track at 2 km.
    along = (np.arange(samples) - (samples - 1) / 2) * 0.1
    null = int(np.argmin(np.abs(along - 0.03 * 2_000.0)))
    assert energy[null] < 1e-4 * energy[samples // 2]
    # Half-way to the null the two-way power is sinc^4(0.5) = (2 / pi)^4 = -7.8 dB.
    half = int(np.argmin(np.abs(along - 0.015 * 2_000.0)))
    assert 10.0 * np.log10(energy[half] / energy[samples // 2]) == pytest.approx(-7.84, abs=0.15)


def test_scatterer_moving_across_the_track_is_displaced_along_it():
    # A radial speed v_r shifts the Doppler history by 2 v_r / lambda, which the
    # processor reads as an along-track offset of R v_r / V.
    sar = SarProcessor(
        fc=10e9, bandwidth=50e6, prf=1000.0, pulse_width=2e-6, platform_velocity=100.0,
        antenna_length_m=1.0, sample_rate_hz=75e6,
    )
    position = np.array([[0.0, 5_000.0, 0.0]])
    radial_speed = 0.4  # m/s, moving away
    raw = sar.generate_sar_raw_data(
        position, np.ones(1), range_samples=512, azimuth_samples=4_096,
        target_velocities=np.array([[0.0, radial_speed, 0.0]]),
    )
    image = np.abs(sar.focus(raw).complex_image)
    column = int(np.argmax(image.max(axis=0)))
    axis = (np.arange(4_096) - (4_096 - 1) / 2) * 0.1
    assert axis[column] == pytest.approx(-5_000.0 * radial_speed / 100.0, abs=0.5)


def test_hamming_weighting_trades_azimuth_resolution_for_sidelobes():
    sar = SarProcessor(
        fc=1.25e9, bandwidth=50e6, prf=400.0, pulse_width=2e-6, platform_velocity=100.0,
        antenna_length_m=2.0, sample_rate_hz=75e6,
    )
    positions = np.array([[0.0, 8_000.0, 0.0]])
    _, plain = _focused_points(sar, positions, 512, 8_192)
    _, weighted = _focused_points(sar, positions, 512, 8_192, azimuth_window="hamming")
    assert weighted[0]["azimuth_width_m"] > 1.15 * plain[0]["azimuth_width_m"]
    with pytest.raises(ValueError):
        sar.focus(np.zeros((8, 8), dtype=complex), azimuth_window="taylor")


def test_isar_places_scatterers_at_their_range_and_cross_range():
    wavelength = SPEED_OF_LIGHT / 10e9
    rotation, prf, pulses = 0.02, 500.0, 512
    scatterers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 4.0], [-5.0, -3.0]])
    profiles = isar_range_profiles(
        scatterers, np.array([1.0, 0.8, 0.8, 0.6]), fc_hz=10e9, bandwidth_hz=300e6, prf_hz=prf,
        n_pulses=pulses, rotation_rate_rad_s=rotation, n_range=128, sample_rate_hz=450e6,
    )
    processor = ISARProcessor(fc_hz=10e9, bandwidth_hz=300e6, prf_hz=prf, n_pulses=pulses, sample_rate_hz=450e6)
    result = processor.process_isar(profiles, rotation, range_compressed=True, align=False)
    assert result.azimuth_resolution_m == pytest.approx(wavelength / (2 * rotation * pulses / prf))
    image = np.abs(result.complex_image)
    range_axis = result.range_axis_m - result.range_axis_m[128 // 2]
    for x, y in scatterers:
        row = int(np.argmin(np.abs(result.cross_range_axis_m - y)))
        column = int(np.argmin(np.abs(range_axis - x)))
        window = image[row - 2 : row + 3, column - 2 : column + 3]
        assert window.max() > 0.5 * image.max() * 0.6  # every scatterer is there
    # Nothing as bright anywhere else.
    brightest = np.unravel_index(np.argmax(image), image.shape)
    assert result.cross_range_axis_m[brightest[0]] == pytest.approx(0.0, abs=result.azimuth_resolution_m)
    assert range_axis[brightest[1]] == pytest.approx(0.0, abs=0.5)


def test_isar_profiles_reject_bad_input_and_add_the_requested_noise():
    with pytest.raises(ValueError):
        isar_range_profiles(
            np.zeros((2, 3)), np.ones(2), fc_hz=10e9, bandwidth_hz=1e8, prf_hz=1e3, n_pulses=8,
            rotation_rate_rad_s=0.01,
        )
    noise = isar_range_profiles(
        np.zeros((1, 2)), np.zeros(1), fc_hz=10e9, bandwidth_hz=1e8, prf_hz=1e3, n_pulses=64,
        rotation_rate_rad_s=0.01, n_range=256, noise_power=2.0, seed=1,
    )
    assert np.mean(np.abs(noise) ** 2) == pytest.approx(2.0, rel=0.05)
