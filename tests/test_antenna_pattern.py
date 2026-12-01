"""
Antenna patterns against the landmarks of aperture theory: the half-power
point, the -13.26 dB first sidelobe of the uniform aperture, and the design
sidelobe level and beam broadening of the Taylor distribution.
"""

import numpy as np
import pytest

from radarsim.signal.antenna_pattern import AntennaPattern, taylor_voltage, taylor_zeros
from radarsim.simulation.objects import Radar


def _sidelobe_peaks_db(pattern: AntennaPattern, out_to_deg: float = 30.0) -> np.ndarray:
    theta = np.radians(np.linspace(0.0, out_to_deg, 60_001))
    gain_db = 10.0 * np.log10(np.maximum(pattern.gain(theta), 1e-15))
    peaks = (gain_db[1:-1] > gain_db[:-2]) & (gain_db[1:-1] > gain_db[2:])
    return gain_db[1:-1][peaks]


@pytest.mark.parametrize("kind", ["gaussian", "uniform", "taylor"])
@pytest.mark.parametrize("beamwidth_deg", [0.5, 2.0, 10.0])
def test_every_pattern_is_half_power_at_half_the_beamwidth(kind, beamwidth_deg):
    pattern = AntennaPattern(beamwidth_deg, -30.0, kind)
    assert pattern.gain(0.0) == pytest.approx(1.0)
    assert pattern.gain(np.radians(beamwidth_deg / 2.0)) == pytest.approx(0.5, abs=1e-6)
    assert pattern.gain(-np.radians(beamwidth_deg / 2.0)) == pytest.approx(0.5, abs=1e-6)


def test_uniform_aperture_first_sidelobe():
    peaks = _sidelobe_peaks_db(AntennaPattern(2.0, -30.0, "uniform"))
    assert peaks[0] == pytest.approx(-13.26, abs=0.01)
    assert peaks[1] == pytest.approx(-17.83, abs=0.02)  # second lobe of sinc^2


@pytest.mark.parametrize("design_db, nbar", [(-25.0, 4), (-30.0, 5), (-35.0, 6)])
def test_taylor_sidelobes_sit_at_the_design_level(design_db, nbar):
    peaks = _sidelobe_peaks_db(AntennaPattern(2.0, design_db, "taylor", nbar=nbar))
    # The first lobe is at the design level; the near-in ones droop slightly below it.
    assert peaks[0] == pytest.approx(design_db, abs=0.5)
    assert np.all(peaks[: nbar - 1] <= design_db + 0.05)
    assert np.all(peaks[: nbar - 1] > design_db - 2.5)
    # Far out they fall away like those of the uniform aperture.
    assert peaks[-1] < design_db - 8.0


def test_taylor_weighting_broadens_the_beam():
    from radarsim.signal.antenna_pattern import _half_power_u

    uniform = _half_power_u("uniform", -30.0, 4)
    assert 2.0 * uniform == pytest.approx(0.886, abs=0.001)  # theta_3 = 0.886 lambda / L
    # Lower sidelobes are paid for in aperture: a 30 dB design needs roughly a
    # quarter more length for the same beam, a 40 dB design more still.
    broadening_30 = _half_power_u("taylor", -30.0, 5) / uniform
    assert 1.15 < broadening_30 < 1.35
    assert _half_power_u("taylor", -40.0, 8) / uniform > broadening_30


def test_taylor_pattern_is_continuous_through_its_removable_singularities():
    zeros, sigma = taylor_zeros(-30.0, 5)
    assert sigma > 1.0 and np.all(np.diff(zeros) > 0.0)
    assert taylor_voltage(zeros, -30.0, 5) == pytest.approx(np.zeros(4), abs=1e-12)
    for integer in (1.0, 2.0, 3.0, 4.0):
        at, beside = taylor_voltage(np.array([integer, integer + 1e-6]), -30.0, 5)
        assert at == pytest.approx(beside, rel=1e-4)
    # Beyond n-bar the zeros are those of the uniform aperture.
    assert taylor_voltage(np.array([5.0, 6.0, 9.0]), -30.0, 5) == pytest.approx(np.zeros(3), abs=1e-12)


def test_invalid_patterns_are_rejected():
    with pytest.raises(ValueError):
        AntennaPattern(2.0, -30.0, "cosecant")
    with pytest.raises(ValueError):
        AntennaPattern(2.0, 3.0)
    with pytest.raises(ValueError):
        taylor_zeros(-30.0, 1)
    with pytest.raises(ValueError):
        Radar("r", np.zeros(3), azimuth_pattern="cosecant")


def test_radar_azimuth_gain_uses_the_chosen_pattern():
    gaussian = Radar("r", np.zeros(3), beamwidth_deg=2.0, sidelobe_level_db=-30.0)
    taylor = Radar("r", np.zeros(3), beamwidth_deg=2.0, sidelobe_level_db=-30.0, azimuth_pattern="taylor")
    half = np.radians(1.0)
    assert gaussian.azimuth_gain(half) == pytest.approx(0.5)
    assert taylor.azimuth_gain(half) == pytest.approx(0.5, abs=1e-6)
    assert gaussian.azimuth_gain(np.radians(40.0)) == pytest.approx(1e-3)  # the floor
    assert taylor.azimuth_gain(np.radians(40.0)) < 1e-4  # far sidelobes are below the design level
