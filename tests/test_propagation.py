"""
Spherical-Earth propagation: horizon, two-ray multipath, slant-path absorption.

The reference results are textbook identities (Blake 1986, Ch. 6; Skolnik 2008,
Sec. 2.12) and limits that the general formulas must reduce to.
"""

import numpy as np
import pytest

from radarsim.physics.atmospheric import ITU_R_P676
from radarsim.physics.propagation import (
    beyond_horizon,
    fresnel_reflection_coefficient,
    grazing_angle_rad,
    horizon_range_m,
    lobe_elevations_rad,
    propagation_factor,
    reference_atmosphere,
    reflection_geometry,
    roughness_factor,
    sea_permittivity,
    slant_path_gas_attenuation_db,
)

FLAT = 1e13  # Earth radius large enough to be flat
PERFECT = complex(1.0, -1e12)  # perfect conductor


# -------------------------------------------------------------------- horizon


def test_horizon_distance_matches_the_4_12_root_h_rule():
    # d [km] = 4.12 sqrt(h [m]) for the 4/3 Earth (Skolnik 2001, Sec. 8.5).
    for height in (10.0, 100.0, 1000.0, 10_000.0):
        assert horizon_range_m(height) / 1000.0 == pytest.approx(4.12 * np.sqrt(height), rel=2e-3)


def test_target_below_the_horizon_is_blocked_and_one_above_is_not():
    # Radar at 20 m sees the surface out to 18.4 km; a 100 m target adds 41.2 km.
    assert not beyond_horizon(20.0, 100.0, 59_000.0)
    assert beyond_horizon(20.0, 100.0, 60_500.0)


def test_grazing_angle_is_flat_earth_at_short_range_and_zero_at_the_horizon():
    assert grazing_angle_rad(100.0, 1000.0) == pytest.approx(np.arcsin(0.1), rel=1e-3)
    horizon_slant = np.sqrt(horizon_range_m(100.0) ** 2 + 100.0**2)
    assert grazing_angle_rad(100.0, horizon_slant) == pytest.approx(0.0, abs=2e-5)
    assert grazing_angle_rad(100.0, 2.0 * horizon_slant) < 0.0


# ------------------------------------------------------------------ multipath


def test_reflection_point_reduces_to_the_flat_earth_image_solution():
    geometry = reflection_geometry(30.0, 300.0, 20_000.0, FLAT)
    assert geometry.d1_m == pytest.approx(20_000.0 * 30.0 / 330.0, rel=1e-6)
    assert np.tan(geometry.grazing_rad) == pytest.approx(330.0 / 20_000.0, rel=1e-6)
    assert geometry.path_difference_m == pytest.approx(2 * 30.0 * 300.0 / 20_000.0, rel=1e-6)
    assert geometry.divergence == pytest.approx(1.0, abs=1e-6)


def test_reflection_obeys_the_law_of_reflection_on_the_sphere():
    h1, h2, ground = 30.0, 2000.0, 60_000.0
    geometry = reflection_geometry(h1, h2, ground)
    a = 6_371_000.0 * 4 / 3
    graze_from_radar = np.arctan((h1 - geometry.d1_m**2 / (2 * a)) / geometry.d1_m)
    graze_from_target = np.arctan((h2 - geometry.d2_m**2 / (2 * a)) / geometry.d2_m)
    assert graze_from_radar == pytest.approx(graze_from_target, rel=1e-3)
    assert 0.0 < geometry.divergence < 1.0


def test_no_two_ray_solution_beyond_the_horizon():
    assert reflection_geometry(20.0, 100.0, 80_000.0) is None


def test_lobes_and_nulls_over_a_perfect_flat_reflector():
    height, wavelength, ground = 20.0, 0.1, 50_000.0
    # Elevation is measured at the foot of the antenna, as in the far-field formula.
    for elevation in lobe_elevations_rad(height, wavelength, 4):
        target_height = ground * np.tan(elevation)
        f = propagation_factor(height, target_height, ground, wavelength, PERFECT, earth_radius_m=FLAT)
        assert f == pytest.approx(2.0, abs=0.02)  # +12 dB on the echo
    for n in (1, 2, 3):
        null_elevation = np.arcsin(n * wavelength / (2.0 * height))
        target_height = ground * np.tan(null_elevation)
        f = propagation_factor(height, target_height, ground, wavelength, PERFECT, earth_radius_m=FLAT)
        assert f == pytest.approx(0.0, abs=0.03)


def test_horizontal_polarisation_reverses_phase_and_vertical_has_a_pseudo_brewster_minimum():
    wavelength = 0.03
    sea = sea_permittivity(wavelength)
    assert fresnel_reflection_coefficient(np.radians(0.05), sea, "H") == pytest.approx(-1.0, abs=0.02)
    angles = np.radians(np.linspace(0.5, 30.0, 600))
    magnitude = np.array([abs(fresnel_reflection_coefficient(a, sea, "V")) for a in angles])
    brewster = np.degrees(angles[np.argmin(magnitude)])
    assert brewster == pytest.approx(np.degrees(np.arcsin(1 / np.sqrt(abs(sea)))), abs=0.5)
    horizontal = np.array([abs(fresnel_reflection_coefficient(a, sea, "H")) for a in angles])
    assert np.all(horizontal >= magnitude - 1e-12)


def test_rough_surface_suppresses_the_reflected_ray():
    wavelength, grazing = 0.03, np.radians(2.0)
    assert roughness_factor(0.0, grazing, wavelength) == 1.0
    # Rayleigh roughness sigma_h sin(psi) = lambda / 8: phase spread pi/2, factor exp(-pi^2/8).
    rms = wavelength / (8.0 * np.sin(grazing))
    assert roughness_factor(rms, grazing, wavelength) == pytest.approx(np.exp(-np.pi**2 / 8.0))
    smooth = propagation_factor(20.0, 500.0, 30_000.0, wavelength, sea_permittivity(wavelength), 0.0)
    rough = propagation_factor(20.0, 500.0, 30_000.0, wavelength, sea_permittivity(wavelength), 2.0)
    assert abs(rough - 1.0) < 0.02 < abs(smooth - 1.0)


def test_antenna_pattern_toward_the_surface_scales_the_reflected_ray():
    f = propagation_factor(20.0, 300.0, 40_000.0, 0.1, PERFECT, reflected_pattern=0.0)
    assert f == pytest.approx(1.0)


# ----------------------------------------------------------------- absorption


def test_reference_atmosphere_reproduces_the_standard_values():
    # ITU-R P.835-6 mean annual global atmosphere: 226.32 hPa / 216.65 K at 11 km,
    # 54.75 hPa at 20 km; vapour falls by e every 2 km.
    t, p, rho = reference_atmosphere(11_000.0)
    assert t + 273.15 == pytest.approx(216.65, abs=0.01)
    assert p == pytest.approx(226.32, rel=1e-3)
    assert rho == pytest.approx(7.5 * np.exp(-5.5), rel=1e-9)
    assert reference_atmosphere(20_000.0)[1] == pytest.approx(54.75, rel=1e-3)


def test_short_horizontal_path_equals_the_surface_specific_attenuation():
    dry = ITU_R_P676.dry_air_pressure_hpa(1013.25, 15.0, 7.5)
    surface = ITU_R_P676.specific_attenuation_oxygen(
        10.0, 15.0, dry, 7.5
    ) + ITU_R_P676.specific_attenuation_water_vapor(10.0, 15.0, 7.5, dry)
    assert slant_path_gas_attenuation_db(10.0, 0.0, 0.0, 1000.0, two_way=False) == pytest.approx(
        surface, rel=2e-3
    )


def test_zenith_attenuation_agrees_with_an_independent_integration_and_with_p676():
    def zenith(frequency):
        heights = np.arange(0.0, 30_000.0, 10.0)
        gamma = []
        for h in heights:
            t, p, rho = reference_atmosphere(h)
            dry = ITU_R_P676.dry_air_pressure_hpa(p, t, rho)
            gamma.append(
                ITU_R_P676.specific_attenuation_oxygen(frequency, t, dry, rho)
                + ITU_R_P676.specific_attenuation_water_vapor(frequency, t, rho, dry)
            )
        return float(np.trapezoid(gamma, heights / 1000.0))

    for frequency in (3.0, 10.0, 35.0):
        value = slant_path_gas_attenuation_db(
            frequency, 0.0, np.pi / 2, 30_000.0, two_way=False, earth_radius_m=1e13
        )
        assert value == pytest.approx(zenith(frequency), rel=0.02)
    # ITU-R P.676-13 Fig. 6: total zenith attenuation is about 0.05 dB at 10 GHz.
    assert 0.04 < slant_path_gas_attenuation_db(10.0, 0.0, np.pi / 2, 30_000.0, two_way=False) < 0.07


def test_a_climbing_path_loses_less_than_the_same_length_at_sea_level():
    level = slant_path_gas_attenuation_db(10.0, 0.0, 0.0, 100_000.0, earth_radius_m=1e13)
    climbing = slant_path_gas_attenuation_db(10.0, 0.0, np.radians(6.0), 100_000.0)
    assert climbing < 0.6 * level
    # Even a horizontal ray leaves the dense air as the Earth curves away.
    assert slant_path_gas_attenuation_db(10.0, 0.0, 0.0, 100_000.0) < level
