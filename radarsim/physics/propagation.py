"""
Propagation over a spherical Earth: horizon, multipath and slant-path absorption.

Geometry uses the effective Earth radius k R_E with k = 4/3 (standard refraction).

References:
    - Blake, L.V. "Radar Range-Performance Analysis", Artech House, 1986, Ch. 6
      (pattern-propagation factor, reflection point on a spherical Earth)
    - Kerr, D.E. (ed.) "Propagation of Short Radio Waves", MIT Rad. Lab. Vol. 13,
      1951, Sec. 2.13 (divergence factor)
    - Ament, W.S. "Toward a theory of reflection by a rough surface", Proc. IRE
      41(1), 1953 (roughness factor)
    - ITU-R P.676-13 Annex 1 (line-by-line slant paths), ITU-R P.835-6 (mean
      annual global reference atmosphere)
"""

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .atmospheric import ITU_R_P676
from .constants import EARTH_RADIUS_EFFECTIVE, SPEED_OF_LIGHT

# Significant wave height H_1/3 by Douglas sea state [m] (WMO code 3700, band
# midpoints); the rms surface height is H_1/3 / 4.
SIGNIFICANT_WAVE_HEIGHT_M = (0.0, 0.05, 0.3, 0.875, 1.875, 3.25, 5.0)

# Sea water at microwave frequencies: relative permittivity and conductivity
# (Blake 1986, Ch. 6; about 10 deg C and 3.5 % salinity, usable to X band).
SEA_PERMITTIVITY = 80.0
SEA_CONDUCTIVITY_S_M = 4.3

# Top of the atmosphere for absorption [m]; above it the gases contribute nothing
# measurable at radar frequencies.
ATMOSPHERE_TOP_M = 30_000.0
_ATMOSPHERE_STEP_M = 250.0
_PATH_NODES, _PATH_WEIGHTS = np.polynomial.legendre.leggauss(24)


def horizon_range_m(height_m: float, earth_radius_m: float = EARTH_RADIUS_EFFECTIVE) -> float:
    """Ground distance to the horizon from ``height_m`` over a smooth Earth [m]."""
    return float(np.sqrt(2.0 * earth_radius_m * max(height_m, 0.0)))


def beyond_horizon(
    radar_height_m: float,
    target_height_m: float,
    ground_range_m: float,
    earth_radius_m: float = EARTH_RADIUS_EFFECTIVE,
) -> bool:
    """True when the smooth Earth blocks the line of sight (Skolnik 2008, Sec. 2.12)."""
    return ground_range_m > horizon_range_m(radar_height_m, earth_radius_m) + horizon_range_m(
        target_height_m, earth_radius_m
    )


def grazing_angle_rad(
    height_m: float, slant_range_m: float, earth_radius_m: float = EARTH_RADIUS_EFFECTIVE
) -> float:
    """
    Grazing angle at the surface point ``slant_range_m`` away from an antenna at
    ``height_m`` [rad]; negative beyond the horizon.

    sin(psi) = h/R + h^2/(2 a R) - R/(2 a)   (law of cosines in the Earth-centre triangle)
    """
    if slant_range_m <= 0.0:
        raise ValueError("slant_range_m must be positive")
    sine = (
        height_m / slant_range_m
        + height_m**2 / (2.0 * earth_radius_m * slant_range_m)
        - slant_range_m / (2.0 * earth_radius_m)
    )
    return float(np.arcsin(np.clip(sine, -1.0, 1.0)))


# ------------------------------------------------------------------ multipath


@dataclass(frozen=True)
class ReflectionGeometry:
    """Specular reflection point between two antennas over a spherical Earth."""

    d1_m: float  # ground range radar -> reflection point
    d2_m: float  # ground range reflection point -> target
    grazing_rad: float
    path_difference_m: float  # reflected minus direct
    divergence: float


def reflection_geometry(
    h1_m: float, h2_m: float, ground_range_m: float, earth_radius_m: float = EARTH_RADIUS_EFFECTIVE
) -> Optional[ReflectionGeometry]:
    """
    Solve the reflection point (Blake 1986, Ch. 6; Kerr 1951, Sec. 2.13).

    Returns None when either end is at or below the surface or the path is beyond
    the horizon, where the two-ray picture no longer applies.
    """
    if h1_m <= 0.0 or h2_m <= 0.0 or ground_range_m <= 0.0:
        return None
    if beyond_horizon(h1_m, h2_m, ground_range_m, earth_radius_m):
        return None
    a, g = earth_radius_m, ground_range_m
    p = 2.0 / np.sqrt(3.0) * np.sqrt(a * (h1_m + h2_m) + g * g / 4.0)
    xi = np.arcsin(np.clip(2.0 * a * g * (h2_m - h1_m) / p**3, -1.0, 1.0))
    d1 = g / 2.0 - p * np.sin(xi / 3.0)
    d2 = g - d1
    if d1 <= 0.0 or d2 <= 0.0:
        return None
    # Heights above the plane tangent at the reflection point.
    t1 = h1_m - d1 * d1 / (2.0 * a)
    t2 = h2_m - d2 * d2 / (2.0 * a)
    if t1 <= 0.0 or t2 <= 0.0:
        return None
    grazing = np.arctan(t1 / d1)
    path_difference = 2.0 * t1 * t2 / g
    divergence = 1.0 / np.sqrt(1.0 + 2.0 * d1 * d2 / (a * g * np.sin(grazing)))
    return ReflectionGeometry(float(d1), float(d2), float(grazing), float(path_difference), float(divergence))


def fresnel_reflection_coefficient(
    grazing_rad: float, relative_permittivity: complex, polarization: str = "H"
) -> complex:
    """
    Smooth-surface Fresnel reflection coefficient (Blake 1986, Ch. 6).

    ``relative_permittivity`` is eps' - j eps'' (for a conductor eps'' = 60 lambda sigma).
    """
    sin_psi, cos_psi = np.sin(grazing_rad), np.cos(grazing_rad)
    root = np.sqrt(relative_permittivity - cos_psi**2)
    if polarization.upper().startswith("H"):
        return complex((sin_psi - root) / (sin_psi + root))
    if polarization.upper().startswith("V"):
        return complex(
            (relative_permittivity * sin_psi - root) / (relative_permittivity * sin_psi + root)
        )
    raise ValueError("polarization must be 'H' or 'V'")


def sea_permittivity(wavelength_m: float) -> complex:
    """Complex relative permittivity of sea water, eps' - j 60 lambda sigma."""
    return complex(SEA_PERMITTIVITY, -60.0 * wavelength_m * SEA_CONDUCTIVITY_S_M)


def roughness_factor(rms_height_m: float, grazing_rad: float, wavelength_m: float) -> float:
    """Specular scattering factor exp(-2 (2 pi sigma_h sin(psi) / lambda)^2) (Ament 1953)."""
    return float(np.exp(-2.0 * (2.0 * np.pi * rms_height_m * np.sin(grazing_rad) / wavelength_m) ** 2))


def sea_rms_height_m(sea_state: int) -> float:
    return SIGNIFICANT_WAVE_HEIGHT_M[int(np.clip(sea_state, 0, 6))] / 4.0


def propagation_factor(
    radar_height_m: float,
    target_height_m: float,
    ground_range_m: float,
    wavelength_m: float,
    relative_permittivity: complex,
    rms_height_m: float = 0.0,
    polarization: str = "H",
    direct_pattern: float = 1.0,
    reflected_pattern: float = 1.0,
    earth_radius_m: float = EARTH_RADIUS_EFFECTIVE,
) -> float:
    """
    One-way pattern-propagation factor F = |E / E_free space| (Blake 1986, Ch. 6).

    F = | f_d + f_r rho D exp(-j (2 pi delta / lambda)) |, with rho the complex
    reflection coefficient times the roughness factor, D the divergence factor
    and f_d, f_r the antenna's field pattern toward the target and toward the
    reflection point. The echo power scales with F^4.

    Outside the interference region (geometry unsolvable) F = f_d.
    """
    geometry = reflection_geometry(radar_height_m, target_height_m, ground_range_m, earth_radius_m)
    if geometry is None:
        return float(abs(direct_pattern))
    rho = fresnel_reflection_coefficient(geometry.grazing_rad, relative_permittivity, polarization)
    rho *= roughness_factor(rms_height_m, geometry.grazing_rad, wavelength_m)
    phase = 2.0 * np.pi * geometry.path_difference_m / wavelength_m
    field = direct_pattern + reflected_pattern * rho * geometry.divergence * np.exp(-1j * phase)
    return float(abs(field))


def lobe_elevations_rad(radar_height_m: float, wavelength_m: float, count: int = 5) -> np.ndarray:
    """
    Elevation of the first interference maxima over a flat, perfectly reflecting
    surface with a 180 deg phase reversal: sin(theta_n) = (2n - 1) lambda / (4 h).
    """
    n = np.arange(1, count + 1)
    return np.arcsin(np.clip((2 * n - 1) * wavelength_m / (4.0 * radar_height_m), -1.0, 1.0))


# ---------------------------------------------------------- gaseous absorption


def reference_atmosphere(
    height_m: float,
    surface_temperature_c: float = 15.0,
    surface_pressure_hpa: float = 1013.25,
    surface_vapour_density: float = 7.5,
) -> Tuple[float, float, float]:
    """
    Temperature [deg C], total pressure [hPa] and vapour density [g/m^3] at
    ``height_m``, scaled from the surface values with the profiles of the ITU-R
    P.835-6 mean annual global reference atmosphere (troposphere lapse rate
    6.5 K/km, isothermal 216.65 K from 11 to 20 km, +1 K/km above; water vapour
    scale height 2 km).
    """
    h_km = max(height_m, 0.0) / 1000.0
    t0 = surface_temperature_c + 273.15
    if h_km <= 11.0:
        temperature = t0 - 6.5 * h_km
        pressure = surface_pressure_hpa * (temperature / t0) ** (34.1632 / 6.5)
    else:
        t11 = t0 - 71.5
        p11 = surface_pressure_hpa * (t11 / t0) ** (34.1632 / 6.5)
        if h_km <= 20.0:
            temperature = t11
            pressure = p11 * np.exp(-34.1632 * (h_km - 11.0) / t11)
        else:
            p20 = p11 * np.exp(-34.1632 * 9.0 / t11)
            temperature = t11 + (h_km - 20.0)
            pressure = p20 * (t11 / temperature) ** 34.1632
    vapour = surface_vapour_density * np.exp(-h_km / 2.0)
    return float(temperature - 273.15), float(pressure), float(vapour)


@functools.lru_cache(maxsize=32)
def _attenuation_profile(
    frequency_ghz: float, temperature_c: float, pressure_hpa: float, vapour_density: float
) -> np.ndarray:
    """Specific gaseous attenuation [dB/km] every 250 m from the surface up."""
    heights = np.arange(0.0, ATMOSPHERE_TOP_M + _ATMOSPHERE_STEP_M, _ATMOSPHERE_STEP_M)
    profile = np.empty_like(heights)
    for i, height in enumerate(heights):
        t, p, rho = reference_atmosphere(height, temperature_c, pressure_hpa, vapour_density)
        dry = ITU_R_P676.dry_air_pressure_hpa(p, t, rho)
        profile[i] = ITU_R_P676.specific_attenuation_oxygen(
            frequency_ghz, t, dry, rho
        ) + ITU_R_P676.specific_attenuation_water_vapor(frequency_ghz, t, rho, dry)
    return profile


def slant_path_gas_attenuation_db(
    frequency_ghz: float,
    start_height_m: float,
    elevation_rad: float,
    slant_range_m: float,
    surface_temperature_c: float = 15.0,
    surface_pressure_hpa: float = 1013.25,
    surface_vapour_density: float = 7.5,
    two_way: bool = True,
    earth_radius_m: float = EARTH_RADIUS_EFFECTIVE,
) -> float:
    """
    Gaseous attenuation along a ray leaving ``start_height_m`` at ``elevation_rad``.

    The specific attenuation of ITU-R P.676-13 Annex 1 is evaluated in the P.835
    reference atmosphere and integrated along the ray, whose height over the
    4/3 Earth is h(s) = sqrt((a + h0)^2 + s^2 + 2 s (a + h0) sin(el)) - a.
    Valid from 1 GHz upward.
    """
    if slant_range_m <= 0.0:
        return 0.0
    profile = _attenuation_profile(
        round(frequency_ghz, 4),
        round(surface_temperature_c, 1),
        round(surface_pressure_hpa, 1),
        round(surface_vapour_density, 2),
    )
    s = 0.5 * slant_range_m * (_PATH_NODES + 1.0)
    radius = earth_radius_m + start_height_m
    heights = np.sqrt(radius**2 + s**2 + 2.0 * s * radius * np.sin(elevation_rad)) - earth_radius_m
    gamma = np.interp(
        np.clip(heights, 0.0, None) / _ATMOSPHERE_STEP_M,
        np.arange(len(profile)),
        profile,
        right=0.0,
    )
    one_way = 0.5 * slant_range_m / 1000.0 * float(np.dot(_PATH_WEIGHTS, gamma))
    return 2.0 * one_way if two_way else one_way


def wavelength_m(frequency_hz: float) -> float:
    return SPEED_OF_LIGHT / frequency_hz
