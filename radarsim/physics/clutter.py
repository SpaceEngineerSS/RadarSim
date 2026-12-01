"""
Surface and rain clutter.

Mean reflectivity of land (constant gamma, and Oh's model for bare soil) and
sea (the NRL model), the area of the resolution cell, rain reflectivity, the
clutter seen through the elevation pattern, the improvement factor of an MTI
canceller, and the false-alarm probability of a threshold set for noise when
the cell holds Weibull or K-distributed clutter.

References:
    Oh, Y., Sarabandi, K. & Ulaby, F. T., "An Empirical Model and an Inversion
        Technique for Radar Scattering from Bare Soil Surfaces", IEEE Trans.
        Geoscience and Remote Sensing, Vol. 30, No. 2, 1992
    Gregers-Hansen, V. & Mital, R., "An Improved Empirical Model for Radar Sea
        Clutter Reflectivity", IEEE Trans. Aerospace and Electronic Systems,
        Vol. 48, No. 4, 2012
    Sekine, M. & Mao, Y., "Weibull Radar Clutter", Peter Peregrinus, 1990
    Ward, K., Tough, R. & Watts, S., "Sea Clutter: Scattering, the K
        Distribution and Radar Performance", 2nd Ed., IET, 2013
    Marshall, J. S. & Palmer, W. M., "The Distribution of Raindrops with Size",
        Journal of Meteorology, Vol. 5, 1948
    Skolnik, M. I. (ed.), "Radar Handbook", 3rd Ed., McGraw-Hill, 2008
    Nathanson, F. E., "Radar Design Principles", 2nd Ed., 1999
"""

import functools
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np

from .constants import SPEED_OF_LIGHT


class TerrainType(Enum):
    """Terrain classification for ground clutter."""

    URBAN = "urban"
    SUBURBAN = "suburban"
    RURAL = "rural"
    FOREST = "forest"
    DESERT = "desert"
    MOUNTAINS = "mountains"


class SeaState(Enum):
    """Douglas Sea State scale."""

    CALM = 0  # Mirror-like
    SMOOTH = 1  # Ripples
    SLIGHT = 2  # Small wavelets
    MODERATE = 3  # Large wavelets
    ROUGH = 4  # Moderate waves
    VERY_ROUGH = 5  # Large waves
    HIGH = 6  # Very large waves


LAND_GAMMA_PRIORS_DB: Dict[str, float] = {
    "urban": -5.0,
    "suburban": -12.0,
    "rural": -20.0,
    "forest": -15.0,
    "desert": -30.0,
    "mountains": -8.0,
    "mountain": -8.0,
}



def _tail_grid(distribution, points: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Values and probability weights of a random variable on a grid that is even
    in logit(probability), so both tails are resolved down to 1e-13.
    """
    logit = np.linspace(-30.0, 30.0, points + 1)
    # Below the median work with the CDF, above it with the survival function,
    # so neither tail loses its digits to 1 - x.
    below = logit[logit <= 0.0]
    above = logit[logit > 0.0]
    edges = np.concatenate(
        [distribution.ppf(1.0 / (1.0 + np.exp(-below))), distribution.isf(1.0 / (1.0 + np.exp(above)))]
    )
    weights = np.concatenate(
        [
            np.diff(distribution.cdf(edges[: len(below)])),
            [distribution.sf(edges[len(below) - 1]) - distribution.sf(edges[len(below)])],
            -np.diff(distribution.sf(edges[len(below) :])),
        ]
    )
    return 0.5 * (edges[1:] + edges[:-1]), weights


@functools.lru_cache(maxsize=4096)
def _clutter_false_alarm_probability(
    design_pfa: float, cnr_db: float, family: str, shape: float, n_pulses: int
) -> float:
    from scipy import special, stats

    cnr = 10.0 ** (cnr_db / 10.0)
    if family == "weibull":
        k = shape / 2.0  # shape of the power
        intensity, weights = _tail_grid(
            stats.weibull_min(k, scale=1.0 / special.gamma(1.0 + 1.0 / k)), 800
        )
    else:
        speckle, speckle_weights = _tail_grid(stats.expon(), 240)
        if shape > 200.0:
            intensity, weights = speckle, speckle_weights
        else:
            texture, texture_weights = _tail_grid(stats.gamma(shape, scale=1.0 / shape), 240)
            intensity = np.outer(texture, speckle).ravel()
            weights = np.outer(texture_weights, speckle_weights).ravel()
    # Threshold on the sum of N pulses, scaled to the mean interference power.
    threshold = special.gammainccinv(n_pulses, design_pfa) * (1.0 + cnr)
    crossing = stats.ncx2.sf(2.0 * threshold, 2 * n_pulses, 2.0 * n_pulses * cnr * intensity)
    return float(np.sum(weights * crossing) / np.sum(weights))


class ClutterModel:
    """Clutter reflectivity, cell sizes and statistics, as static methods."""

    @staticmethod
    def ground_clutter_sigma0(
        grazing_angle_rad: float,
        terrain_type: str = "rural",
        frequency_ghz: float = 10.0,
        polarization: str = "HH",
        gamma_db: Optional[float] = None,
    ) -> float:
        """
        Ground clutter backscatter coefficient (σ0).

        Uses the constant-gamma engineering model σ0 = γ sin(ψ).

        Args:
            grazing_angle_rad: Grazing angle [rad]
            terrain_type: Terrain classification
            frequency_ghz: Radar frequency [GHz]
            polarization: 'HH' or 'VV'

        Returns:
            σ0 in dB (dB relative to 1 m²/m²)

        Terrain-name values are nominal priors, not site calibration. Pass gamma_db from
        measured clutter whenever quantitative accuracy is required.
        """
        if not 0.0 < grazing_angle_rad <= np.pi / 2.0:
            raise ValueError("grazing_angle_rad must be between 0 and pi/2")
        if frequency_ghz <= 0.0:
            raise ValueError("frequency_ghz must be positive")
        if polarization.upper() not in {"HH", "VV"}:
            raise ValueError("polarization must be 'HH' or 'VV'")
        if gamma_db is None:
            try:
                gamma_db = LAND_GAMMA_PRIORS_DB[terrain_type.lower()]
            except KeyError as error:
                raise ValueError(f"unknown terrain type: {terrain_type}") from error
        return float(gamma_db + 10.0 * np.log10(np.sin(grazing_angle_rad)))

    @staticmethod
    def bare_soil_oh1992_sigma0(
        grazing_angle_rad: float,
        frequency_ghz: float,
        relative_permittivity: complex,
        rms_height_m: float,
        polarization: str = "HH",
    ) -> float:
        """Oh-Sarabandi-Ulaby (1992) bare-soil normalized backscatter."""
        incidence = np.pi / 2.0 - grazing_angle_rad
        incidence_deg = float(np.degrees(incidence))
        if not 10.0 <= incidence_deg <= 70.0:
            raise ValueError("Oh-1992 model requires 10-70 degree incidence")
        if not 1.0 <= frequency_ghz <= 10.0:
            raise ValueError("Oh-1992 measurement domain is L-, C-, and X-band")
        if relative_permittivity.real <= 1.0 or relative_permittivity.imag > 0.0:
            raise ValueError("permittivity must use the passive convention eps'-j eps''")
        if rms_height_m <= 0.0:
            raise ValueError("rms_height_m must be positive")

        wavelength = SPEED_OF_LIGHT / (frequency_ghz * 1e9)
        ks = 2.0 * np.pi / wavelength * rms_height_m
        if not 0.1 <= ks <= 6.0:
            raise ValueError("Oh-1992 model requires 0.1 <= k*s <= 6")

        root_eps = np.sqrt(relative_permittivity)
        gamma_0 = abs((1.0 - root_eps) / (1.0 + root_eps)) ** 2
        root_term = np.sqrt(relative_permittivity - np.sin(incidence) ** 2)
        r_h = (np.cos(incidence) - root_term) / (np.cos(incidence) + root_term)
        r_v = (
            relative_permittivity * np.cos(incidence) - root_term
        ) / (relative_permittivity * np.cos(incidence) + root_term)
        gamma_h = abs(r_h) ** 2
        gamma_v = abs(r_v) ** 2

        sqrt_p = 1.0 - (2.0 * incidence / np.pi) ** (1.0 / (3.0 * gamma_0)) * np.exp(
            -ks
        )
        if sqrt_p <= 0.0:
            raise ValueError("Oh-1992 co-polarization ratio is outside its physical domain")
        p = sqrt_p**2
        q = 0.23 * np.sqrt(gamma_0) * (1.0 - np.exp(-ks))
        g = 0.7 * (1.0 - np.exp(-0.65 * ks**1.8))
        sigma_vv = g * np.cos(incidence) ** 3 * (gamma_v + gamma_h) / sqrt_p
        sigma = {"VV": sigma_vv, "HH": p * sigma_vv, "HV": q * sigma_vv}
        try:
            return float(10.0 * np.log10(sigma[polarization.upper()]))
        except KeyError as error:
            raise ValueError("polarization must be HH, VV, or HV") from error

    @staticmethod
    def sea_clutter_sigma0(
        grazing_angle_rad: float,
        sea_state: int = 3,
        frequency_ghz: float = 10.0,
        polarization: str = "HH",
    ) -> float:
        """
        Sea clutter backscatter coefficient using the NRL five-parameter model.

        Args:
            grazing_angle_rad: Grazing angle [rad]
            sea_state: Douglas sea state (0-6)
            frequency_ghz: Radar frequency [GHz]
            polarization: 'HH' or 'VV'

        Returns:
            σ0 in dB

        Valid for 0.5-35 GHz, 0.1-60 degree grazing, and sea states 0-6.

        Reference: Gregers-Hansen and Mital, IEEE TAES, 2012.
        """
        grazing_angle_deg = float(np.degrees(grazing_angle_rad))
        if not 0.1 <= grazing_angle_deg <= 60.0:
            raise ValueError("NRL sea clutter model requires 0.1-60 degree grazing")
        if not 0.5 <= frequency_ghz <= 35.0:
            raise ValueError("NRL sea clutter model requires 0.5-35 GHz")
        if not 0 <= sea_state <= 6:
            raise ValueError("sea_state must be between 0 and 6")

        coefficients = {
            "HH": (-73.00, 20.781, 7.351, 25.65, 0.00540),
            "VV": (-50.796, 25.93, 0.7093, 21.588, 0.00211),
        }
        try:
            c1, c2, c3, c4, c5 = coefficients[polarization.upper()]
        except KeyError as error:
            raise ValueError("polarization must be 'HH' or 'VV'") from error

        frequency_term = (
            (27.5 + c3 * grazing_angle_deg)
            * np.log10(frequency_ghz)
            / (1.0 + 0.95 * grazing_angle_deg)
        )
        sea_state_term = c4 * (1.0 + sea_state) ** (
            1.0 / (2.0 + 0.085 * grazing_angle_deg + 0.033 * sea_state)
        )
        return float(
            c1
            + c2 * np.log10(np.sin(grazing_angle_rad))
            + frequency_term
            + sea_state_term
            + c5 * grazing_angle_deg**2
        )

    @staticmethod
    def surface_resolution_cell_area(
        range_m: float,
        pulse_width_s: float,
        azimuth_beamwidth_rad: float,
        elevation_beamwidth_rad: float,
        grazing_angle_rad: float,
    ) -> float:
        """
        Surface area that contributes clutter to one resolution cell [m^2].

        Pulse-limited (the usual case at low grazing angles): a strip of width
        R theta_az and depth (c tau / 2) sec(psi) (Skolnik 2008). When
        the elevation beam's footprint is the shorter of the two, the cell is the
        beam's elliptical footprint, pi/4 times the product of its axes.
        """
        positive = (
            range_m,
            pulse_width_s,
            azimuth_beamwidth_rad,
            elevation_beamwidth_rad,
        )
        if any(value <= 0.0 for value in positive):
            raise ValueError("range, pulse width, and beamwidths must be positive")
        if not 0.0 < grazing_angle_rad < np.pi / 2.0:
            raise ValueError("grazing_angle_rad must be between 0 and pi/2")

        range_gate_m = SPEED_OF_LIGHT * pulse_width_s / 2.0
        ground_range_extent = range_gate_m / np.cos(grazing_angle_rad)
        elevation_limited_extent = (
            2.0
            * range_m
            * np.tan(elevation_beamwidth_rad / 2.0)
            / np.sin(grazing_angle_rad)
        )
        cross_range_extent = 2.0 * range_m * np.tan(azimuth_beamwidth_rad / 2.0)
        if ground_range_extent <= elevation_limited_extent:
            return float(cross_range_extent * ground_range_extent)
        return float(np.pi / 4.0 * cross_range_extent * elevation_limited_extent)

    @staticmethod
    def platform_motion_spread_mps(
        platform_speed_mps: float, azimuth_beamwidth_rad: float, azimuth_off_velocity_rad: float
    ) -> float:
        """
        Clutter velocity spread caused by the radar's own motion [m/s].

        Scatterers across the beam have radial velocities v cos(alpha); over the
        two-way Gaussian pattern, whose angular standard deviation is
        theta_3 / (4 sqrt(ln 2)) = 0.30 theta_3, the spread is
        sigma_v = 0.30 v theta_3 |sin(alpha)|, i.e. sigma_f = 0.6 (v / lambda)
        theta_3 sin(alpha) (Skolnik 2001). The mean Doppler of the
        clutter is assumed removed (TACCAR).
        """
        angular_std = azimuth_beamwidth_rad / (4.0 * np.sqrt(np.log(2.0)))
        return float(abs(platform_speed_mps * np.sin(azimuth_off_velocity_rad)) * angular_std)

    @staticmethod
    def weibull_exceedance(threshold_over_mean: float, amplitude_shape: float) -> float:
        """
        Probability that Weibull clutter power exceeds ``threshold_over_mean`` times
        its mean.

        ``amplitude_shape`` is the Weibull shape of the amplitude (2 = Rayleigh);
        the power then has shape c/2 and P = exp(-(T Gamma(1 + 2/c))^(c/2))
        (Sekine & Mao, "Weibull Radar Clutter", 1990).
        """
        from scipy.special import gamma as gamma_func

        k = amplitude_shape / 2.0
        return float(np.exp(-((threshold_over_mean * gamma_func(1.0 + 1.0 / k)) ** k)))

    @staticmethod
    def k_distribution_exceedance(threshold_over_mean: float, shape_nu: float) -> float:
        """
        Probability that K-distributed clutter power exceeds ``threshold_over_mean``
        times its mean: P = 2 (nu T)^(nu/2) K_nu(2 sqrt(nu T)) / Gamma(nu)
        (Ward, Tough & Watts, "Sea Clutter", 2nd Ed., 2013; single pulse).
        """
        from scipy.special import gammaln, kve

        if shape_nu > 200.0:  # indistinguishable from Rayleigh clutter
            return float(np.exp(-threshold_over_mean))
        x = 2.0 * np.sqrt(shape_nu * threshold_over_mean)
        log_p = (
            np.log(2.0)
            + 0.5 * shape_nu * np.log(shape_nu * threshold_over_mean)
            + np.log(kve(shape_nu, x))
            - x
            - gammaln(shape_nu)
        )
        return float(min(np.exp(log_p), 1.0))

    @staticmethod
    def false_alarm_probability(
        design_pfa: float,
        clutter_to_noise: float,
        family: str,
        shape: float,
        n_pulses: int = 1,
    ) -> float:
        """
        Probability that a cell of clutter plus noise crosses a threshold set for
        ``design_pfa`` in Gaussian interference of the same mean power.

        The clutter echo keeps its value over the dwell (slow clutter): with
        intensity p times the mean clutter power, the sum of N square-law pulses
        of clutter plus unit noise is non-central chi-square with 2N degrees of
        freedom and non-centrality 2 N c p, and the result is its exceedance
        averaged over p. ``family`` is "k" (``shape`` = nu, gamma texture times
        exponential speckle) or "weibull" (``shape`` of the amplitude, 2 =
        Rayleigh). With N = 1 and Rayleigh clutter the answer is ``design_pfa``.
        """
        if not 0.0 < design_pfa < 1.0 or clutter_to_noise < 0.0 or n_pulses < 1 or shape <= 0.0:
            raise ValueError("invalid false-alarm parameters")
        if family not in ("k", "weibull"):
            raise ValueError("family must be 'k' or 'weibull'")
        if clutter_to_noise < 1e-4:
            return float(design_pfa)
        return _clutter_false_alarm_probability(
            float(design_pfa),
            round(10.0 * np.log10(clutter_to_noise), 1),
            family,
            round(float(shape), 3),
            int(n_pulses),
        )

    @staticmethod
    def sea_k_shape(
        grazing_angle_rad: float, cell_cross_range_m: float, polarization: str = "HH"
    ) -> float:
        """
        Shape parameter nu of K-distributed sea clutter (smaller = spikier).

        log10(nu) = (2/3) log10(psi_deg) + (5/8) log10(A_c) - k_pol, with A_c the
        cross-range cell width [m] and k_pol = 1.39 (VV) or 2.09 (HH); swell
        direction term omitted. Empirical fit for 0.1 deg < psi < 10 deg at
        I band with 4.2 m range resolution (Ward, Tough & Watts 2013).
        """
        k_pol = 1.39 if polarization.upper() == "VV" else 2.09
        psi_deg = float(np.clip(np.degrees(grazing_angle_rad), 0.1, 10.0))
        return float(
            10.0 ** ((2.0 / 3.0) * np.log10(psi_deg) + 0.625 * np.log10(max(cell_cross_range_m, 1.0)) - k_pol)
        )

    @staticmethod
    def signal_to_noise_plus_clutter_db(
        snr_db: float, target_rcs_m2: float, clutter_rcs_m2: float
    ) -> float:
        """Combine thermal-noise SNR with co-range clutter using echo-power ratios."""
        if target_rcs_m2 <= 0.0:
            raise ValueError("target_rcs_m2 must be positive")
        if clutter_rcs_m2 < 0.0:
            raise ValueError("clutter_rcs_m2 cannot be negative")
        snr_linear = 10.0 ** (snr_db / 10.0)
        inverse_sinr = 1.0 / snr_linear + clutter_rcs_m2 / target_rcs_m2
        return float(-10.0 * np.log10(inverse_sinr))

    @staticmethod
    def ground_clutter_weibull(
        sigma0_db: float,
        cell_area_m2: float,
        shape: float = 2.0,
        size: int = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Generate Weibull-distributed ground clutter RCS values.

        Args:
            sigma0_db: Backscatter coefficient [dB]
            cell_area_m2: Radar resolution cell area [m²]
            shape: Weibull shape parameter (1.5-3.0 typical)
            size: Number of samples
            rng: Random generator for reproducible samples

        Returns:
            Array of clutter RCS values [m²]

        Reference: Sekine & Mao, "Weibull Radar Clutter"
        """
        # Mean clutter RCS
        sigma0_linear = 10 ** (sigma0_db / 10)
        mean_rcs = sigma0_linear * cell_area_m2

        # Weibull scale from mean and shape
        # E[X] = scale * Γ(1 + 1/shape)
        from scipy.special import gamma as gamma_func

        scale = mean_rcs / gamma_func(1 + 1 / shape)

        if rng is None:
            rng = np.random.default_rng()
        return scale * rng.weibull(shape, size)

    @staticmethod
    def sea_clutter_k_distribution(
        sigma0_db: float,
        cell_area_m2: float,
        sea_state: int = 3,
        size: int = 1,
        rng: Optional[np.random.Generator] = None,
        shape_nu: Optional[float] = None,
    ) -> np.ndarray:
        """
        Generate K-distributed sea clutter RCS values.

        ``shape_nu`` sets the texture shape (see ``sea_k_shape``); without it a
        coarse value 10 - sea_state is used.

        Args:
            sigma0_db: Backscatter coefficient [dB]
            cell_area_m2: Radar resolution cell area [m²]
            sea_state: Douglas sea state (determines shape)
            size: Number of samples
            rng: Random generator for reproducible samples

        Returns:
            Array of clutter RCS values [m²]

        Reference: Ward, 1981
        """
        # Mean clutter RCS
        sigma0_linear = 10 ** (sigma0_db / 10)
        mean_rcs = sigma0_linear * cell_area_m2

        shape_nu = float(shape_nu) if shape_nu is not None else max(0.5, 10.0 - sea_state)

        if rng is None:
            rng = np.random.default_rng()
        # Compound model: gamma texture times exponential (Rayleigh-power) speckle
        texture = rng.gamma(shape_nu, mean_rcs / shape_nu, size)
        return texture * rng.exponential(1.0, size)

    @staticmethod
    def rain_reflectivity_marshall_palmer(
        rain_rate_mm_hr: float, frequency_ghz: float
    ) -> float:
        """
        Rain radar reflectivity using Marshall-Palmer Z-R relationship.

        Z = 200 * R^1.6 (mm^6/m^3)
        Eta = pi^5 * K_squared * Z / lambda^4 (m^-1)

        Args:
            rain_rate_mm_hr: Rain rate [mm/hr]
            frequency_ghz: Radar frequency [GHz]

        Returns:
            Volume reflectivity η [m²/m³]

        Reference: Marshall & Palmer, 1948
        """
        if rain_rate_mm_hr <= 0:
            return 0.0

        # Marshall-Palmer Z-R relationship
        Z = 200 * (rain_rate_mm_hr**1.6)  # mm^6/m^3

        # Convert to radar reflectivity
        wavelength_m = SPEED_OF_LIGHT / (frequency_ghz * 1e9)
        K_squared = 0.93  # for water at radar frequencies

        # η = π^5 * |K|^2 * Z / λ^4
        eta = (np.pi**5) * K_squared * Z * 1e-18 / (wavelength_m**4)

        return eta

    @staticmethod
    def volume_clutter_rcs(
        eta: float,
        range_m: float,
        beamwidth_rad: float,
        pulse_width_s: float,
        elevation_beamwidth_rad: float = None,
    ) -> float:
        """
        Volume clutter RCS of one resolution cell.

        σ_c = η · V_cell,  V_cell = (π/4) · R² · θ_az · θ_el · (c·τ/2)

        Args:
            eta: Volume reflectivity [m²/m³]
            range_m: Range to clutter cell [m]
            beamwidth_rad: Azimuth 3-dB beamwidth [rad]
            pulse_width_s: Pulse width [s]
            elevation_beamwidth_rad: Elevation 3-dB beamwidth [rad] (default: azimuth)

        Returns:
            Volume clutter RCS [m²]

        Reference: Richards (2005); Skolnik (2008)
        """
        if elevation_beamwidth_rad is None:
            elevation_beamwidth_rad = beamwidth_rad
        range_resolution = SPEED_OF_LIGHT * pulse_width_s / 2
        volume = (
            (np.pi / 4)
            * range_m**2
            * beamwidth_rad
            * elevation_beamwidth_rad
            * range_resolution
        )
        return eta * volume

    @staticmethod
    def elevation_two_way_gain(
        off_boresight_rad: float,
        elevation_beamwidth_rad: float,
        sidelobe_level_db: float = -30.0,
    ) -> float:
        """
        Two-way (transmit x receive) elevation-pattern power gain, normalized to 1.

        Main lobe: Gaussian beam G(Δ) = exp(-4 ln2 · Δ²/θ_el²) (one way, power),
        floored at the one-way sidelobe level. Used to weight surface clutter that
        enters through the elevation pattern when the beam points at the target.

        Reference: Skolnik (2008) (clutter through the antenna pattern);
        Barton (2005) (Gaussian beam)
        """
        if elevation_beamwidth_rad <= 0.0:
            raise ValueError("elevation_beamwidth_rad must be positive")
        one_way = np.exp(
            -4.0 * np.log(2.0) * (off_boresight_rad / elevation_beamwidth_rad) ** 2
        )
        one_way = max(one_way, 10.0 ** (sidelobe_level_db / 10.0))
        return float(one_way**2)

    @staticmethod
    def mti_improvement_factor_db(
        canceller_order: int,
        prf_hz: float,
        wavelength_m: float,
        clutter_velocity_spread_mps: float,
        stability_limit_db: float = 50.0,
    ) -> float:
        """
        MTI improvement factor of an N-delay canceller against Gaussian clutter.

        Spectral limit with clutter spread σ_c = 2σ_v/λ [Hz]:
            single canceller  I = 2 (f_r / 2πσ_c)²
            double canceller  I = 2 (f_r / 2πσ_c)⁴
        combined with the coherent-system stability limit as 1/I = 1/I_c + 1/I_s.

        Reference: Skolnik (2008), Radar Handbook 3rd Ed.;
        Nathanson (1999) for σ_v
        """
        if canceller_order not in (1, 2):
            raise ValueError("canceller_order must be 1 or 2")
        if min(prf_hz, wavelength_m, clutter_velocity_spread_mps) <= 0.0:
            raise ValueError("PRF, wavelength and clutter spread must be positive")
        sigma_c_hz = 2.0 * clutter_velocity_spread_mps / wavelength_m
        ratio = prf_hz / (2.0 * np.pi * sigma_c_hz)
        spectral = 2.0 * ratio ** (2 * canceller_order)
        stability = 10.0 ** (stability_limit_db / 10.0)
        return float(10.0 * np.log10(1.0 / (1.0 / spectral + 1.0 / stability)))
