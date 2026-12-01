"""
Radar Cross Section (RCS) and Swerling Fluctuation Models

Swerling fluctuation statistics, aspect profiles, frequency tables and the
conducting sphere.

References:
    - Swerling, P., "Probability of Detection for Fluctuating Targets",
      IRE Transactions on Information Theory, Vol. IT-6, pp. 269-308, April 1960
    - Skolnik, "Radar Handbook", 3rd Ed., Chapter 14
    - IEEE Std 686-2008, "IEEE Standard Radar Definitions"
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from radarsim.physics.geometry import azimuth_from_enu


class SwerlingModel(Enum):
    """
    Swerling RCS Fluctuation Models

    Reference: Swerling, 1960, IRE Transactions

    Model 0 (Marcum): Non-fluctuating target (deterministic RCS)
    Model 1: Scan-to-scan fluctuation, Rayleigh distribution (many small scatterers)
    Model 2: Pulse-to-pulse fluctuation, Rayleigh distribution
    Model 3: Scan-to-scan fluctuation, Chi-squared 4 DoF (one dominant + small)
    Model 4: Pulse-to-pulse fluctuation, Chi-squared 4 DoF
    """

    SWERLING_0 = 0  # Non-fluctuating (Marcum)
    SWERLING_1 = 1  # Slow fluctuation, Rayleigh
    SWERLING_2 = 2  # Fast fluctuation, Rayleigh
    SWERLING_3 = 3  # Slow fluctuation, Chi-squared
    SWERLING_4 = 4  # Fast fluctuation, Chi-squared


class SwerlingRCS:
    """
    Swerling RCS Fluctuation Models

    Generates fluctuating RCS values based on statistical models.

    Reference: Swerling, P., "Probability of Detection for Fluctuating Targets"
               IRE Transactions on Information Theory, Vol. IT-6, April 1960
    """

    @staticmethod
    def generate_rcs(
        mean_rcs: float,
        model: SwerlingModel,
        n_pulses: int = 1,
        correlation: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """
        Generate fluctuating RCS based on Swerling model.

        Args:
            mean_rcs: Mean RCS value [m²]
            model: Swerling model type (0-4)
            n_pulses: Number of pulses for integration
            correlation: Scan-to-scan correlation (0-1)
            rng: Random generator for reproducible draws (default: fresh generator)

        Returns:
            Fluctuated RCS value [m²]

        Reference: Swerling, 1960, Eqs. 3-8
        """
        if mean_rcs <= 0:
            return 0.0
        if rng is None:
            rng = np.random.default_rng()

        if model == SwerlingModel.SWERLING_0:
            # Non-fluctuating (Marcum case)
            return mean_rcs

        elif model == SwerlingModel.SWERLING_1:
            # Slow fluctuation, exponential (Rayleigh amplitude)
            # PDF: p(σ) = (1/σ_avg) * exp(-σ/σ_avg)
            return rng.exponential(mean_rcs)

        elif model == SwerlingModel.SWERLING_2:
            # Fast fluctuation, exponential
            # Pulse-to-pulse decorrelation
            if n_pulses > 1:
                samples = rng.exponential(mean_rcs, n_pulses)
                return float(np.mean(samples))
            return rng.exponential(mean_rcs)

        elif model == SwerlingModel.SWERLING_3:
            # Slow fluctuation, Chi-squared 4 DoF
            # One dominant scatterer + many small
            # PDF: p(σ) = (4σ/σ_avg²) * exp(-2σ/σ_avg)
            return rng.gamma(2, mean_rcs / 2)

        elif model == SwerlingModel.SWERLING_4:
            # Fast fluctuation, Chi-squared 4 DoF
            if n_pulses > 1:
                samples = rng.gamma(2, mean_rcs / 2, n_pulses)
                return float(np.mean(samples))
            return rng.gamma(2, mean_rcs / 2)

        return mean_rcs

    @staticmethod
    def get_pdf(
        rcs_values: np.ndarray, mean_rcs: float, model: SwerlingModel
    ) -> np.ndarray:
        """
        Get probability density function for RCS values.

        Args:
            rcs_values: Array of RCS values to evaluate [m²]
            mean_rcs: Mean RCS value [m²]
            model: Swerling model type

        Returns:
            PDF values for each RCS value
        """
        sigma = np.asarray(rcs_values)
        sigma = np.maximum(sigma, 1e-10)  # Avoid division by zero
        sigma_avg = max(mean_rcs, 1e-10)

        if model in [SwerlingModel.SWERLING_1, SwerlingModel.SWERLING_2]:
            # Exponential (Rayleigh power)
            pdf = (1 / sigma_avg) * np.exp(-sigma / sigma_avg)

        elif model in [SwerlingModel.SWERLING_3, SwerlingModel.SWERLING_4]:
            # Chi-squared with 4 degrees of freedom
            pdf = (4 * sigma / (sigma_avg**2)) * np.exp(-2 * sigma / sigma_avg)

        else:
            # Non-fluctuating (delta function approximation)
            pdf = np.zeros_like(sigma)
            idx = np.argmin(np.abs(sigma - sigma_avg))
            if len(pdf) > 0:
                pdf[idx] = 1.0

        return pdf

    @staticmethod
    def get_fluctuation_loss(
        model: SwerlingModel, pd: float = 0.9, pfa: float = 1e-6
    ) -> float:
        """
        Get fluctuation loss compared to Swerling 0 (non-fluctuating).

        Args:
            model: Swerling model type
            pd: Probability of detection
            pfa: Probability of false alarm

        Returns:
            Fluctuation loss [dB] (additional SNR required)

        Reference: Skolnik, Table 2.2
        """
        # Approximate fluctuation losses (Pd=0.9, Pfa=1e-6)
        fluctuation_loss = {
            SwerlingModel.SWERLING_0: 0.0,
            SwerlingModel.SWERLING_1: 8.4,
            SwerlingModel.SWERLING_2: 7.5,
            SwerlingModel.SWERLING_3: 5.8,
            SwerlingModel.SWERLING_4: 5.5,
        }

        return fluctuation_loss.get(model, 0.0)


def calculate_aspect_angle(
    target_position: np.ndarray, target_heading: float, radar_position: np.ndarray
) -> float:
    """
    Calculate aspect angle between radar and target.

    Aspect angle = 0° when radar is looking at target nose
    Aspect angle = 90° when radar is looking at target beam (side)
    Aspect angle = 180° when radar is looking at target tail

    Args:
        target_position: Target position [x, y, z] [m]
        target_heading: Target heading [rad], clockwise from North
        radar_position: Radar position [x, y, z] [m]

    Returns:
        Aspect angle [rad] (0 to π)
    """
    # Vector from target to radar
    delta = np.asarray(radar_position) - np.asarray(target_position)

    # Bearing from target to radar
    bearing_to_radar = azimuth_from_enu(delta[0], delta[1])

    # Aspect angle is difference between target heading and bearing to radar
    aspect = bearing_to_radar - target_heading

    # Normalize to [0, π]
    aspect = abs(aspect) % (2 * np.pi)
    if aspect > np.pi:
        aspect = 2 * np.pi - aspect

    return aspect


@dataclass(frozen=True)
class AspectProfile:
    """
    Mean RCS against aspect angle, in dB relative to the nose-on value.

    ``aspect_deg`` runs from 0 (nose-on) to 180 (tail-on) and the pattern is
    taken as symmetric about the fuselage axis; values in between are
    interpolated linearly in dB.
    """

    aspect_deg: Tuple[float, ...]
    relative_db: Tuple[float, ...]

    def __post_init__(self) -> None:
        angles = np.asarray(self.aspect_deg, dtype=float)
        if len(angles) < 2 or len(angles) != len(self.relative_db):
            raise ValueError("an aspect profile needs matching lists of at least two points")
        if np.any(np.diff(angles) <= 0.0) or angles[0] < 0.0 or angles[-1] > 180.0:
            raise ValueError("aspect angles must increase within 0 to 180 degrees")

    def factor(self, aspect_rad: float) -> float:
        """Linear factor on the nose-on RCS at ``aspect_rad`` (0 = nose-on)."""
        aspect = abs(float(np.degrees(aspect_rad))) % 360.0
        if aspect > 180.0:
            aspect = 360.0 - aspect
        return float(10.0 ** (np.interp(aspect, self.aspect_deg, self.relative_db) / 10.0))


# Broad features of measured aircraft patterns: a broadside flash some 10 dB
# above the nose-on level and a tail aspect a few dB above it (Skolnik 2001,
# Sec. 2.7; Knott, Shaeffer & Tuley, "Radar Cross Section", 2nd Ed., 2004).
# Not the pattern of any particular aircraft.
ASPECT_PRESETS: Dict[str, AspectProfile] = {
    "aircraft": AspectProfile((0.0, 60.0, 90.0, 120.0, 180.0), (0.0, 2.0, 12.0, 2.0, 3.0)),
}


def sphere_rcs_m2(radius_m: float, wavelength_m: float, terms: Optional[int] = None) -> float:
    """
    Monostatic RCS of a perfectly conducting sphere from the Mie series [m^2].

        sigma = (lambda^2 / pi) | sum_n (-1)^n (n + 1/2) (b_n - a_n) |^2

    with a_n = j_n(x) / h_n(x), b_n = [x j_n(x)]' / [x h_n(x)]', x = 2 pi a / lambda
    and h_n the spherical Hankel function of the second kind (Knott, Shaeffer &
    Tuley 2004, on the sphere; Ruck et al., "Radar Cross Section Handbook", 1970).
    Limits: 9 pi a^2 x^4 for x << 1 (Rayleigh), pi a^2 for x >> 1 (optical).
    """
    if radius_m <= 0.0 or wavelength_m <= 0.0:
        raise ValueError("radius and wavelength must be positive")
    x = 2.0 * np.pi * radius_m / wavelength_m
    if x < 0.05:
        # The series loses its digits to cancellation here; the Rayleigh term
        # is exact to better than 0.5 %.
        return float(9.0 * np.pi * radius_m**2 * x**4)
    count = terms if terms is not None else int(np.ceil(x + 4.05 * x ** (1.0 / 3.0) + 2.0))
    n = np.arange(1, count + 1)
    jn = spherical_jn(n, x)
    hn = jn - 1j * spherical_yn(n, x)
    d_jn = x * spherical_jn(n, x, derivative=True) + jn
    d_hn = d_jn - 1j * (x * spherical_yn(n, x, derivative=True) + spherical_yn(n, x))
    total = np.sum((-1.0) ** n * (n + 0.5) * (d_jn / d_hn - jn / hn))
    return float(wavelength_m**2 / np.pi * abs(total) ** 2)


def interpolate_rcs_table(
    frequency_hz: float, table: Sequence[Tuple[float, float]]
) -> float:
    """
    RCS at ``frequency_hz`` from (frequency [Hz], RCS [m^2]) pairs.

    Interpolated linearly in log-log (a power law between neighbours) and held
    at the end values outside the table.
    """
    frequencies = np.log10([f for f, _ in table])
    values = np.log10([v for _, v in table])
    return float(10.0 ** np.interp(np.log10(frequency_hz), frequencies, values))


# =============================================================================
# VALIDATION FUNCTIONS (Reference: Swerling, 1960)
# =============================================================================


def validate_swerling_distribution(
    model: SwerlingModel,
    mean_rcs: float = 10.0,
    n_samples: int = 10000,
    significance_level: float = 0.05,
    random_seed: int = 314159,
) -> dict:
    """
    Monte Carlo validation of Swerling RCS distributions

    Reference: Swerling, P. (1960). "Probability of Detection for Fluctuating Targets"
               IRE Transactions on Information Theory, Vol. IT-6, pp. 269-308

    Uses Kolmogorov-Smirnov test to verify:
        - Swerling 0: Constant (deterministic)
        - Swerling I/II: Exponential distribution (Chi-squared k=2)
        - Swerling III/IV: Chi-squared k=4 (Gamma with shape=2)

    Args:
        model: Swerling model type to validate
        mean_rcs: Mean RCS value for testing [m²]
        n_samples: Number of Monte Carlo samples
        significance_level: KS test significance level (p > this to pass)
        random_seed: Reproducible seed used only by the validation sample

    Returns:
        Dict containing validation results and statistics
    """
    from scipy import stats

    rng = np.random.default_rng(random_seed)
    samples = np.array(
        [SwerlingRCS.generate_rcs(mean_rcs, model, rng=rng) for _ in range(n_samples)]
    )

    if model == SwerlingModel.SWERLING_0:
        # Non-fluctuating: all samples should equal mean_rcs
        is_constant = np.allclose(samples, mean_rcs)
        std_dev = np.std(samples)

        return {
            "model": "SWERLING_0",
            "n_samples": n_samples,
            "mean_rcs_input": mean_rcs,
            "statistics": {
                "sample_mean": np.mean(samples),
                "sample_std": std_dev,
                "all_equal_to_mean": is_constant,
            },
            "validation": {
                "is_valid": is_constant,
                "test_type": "constant_check",
                "reference": "Swerling (1960) - Non-fluctuating (Marcum) case",
            },
        }

    elif model in [SwerlingModel.SWERLING_1, SwerlingModel.SWERLING_2]:
        # Exponential distribution: p(σ) = (1/σ_avg) * exp(-σ/σ_avg)
        # Equivalent to scipy.stats.expon with scale=mean_rcs

        ks_stat, p_value = stats.kstest(
            samples, lambda x: stats.expon.cdf(x, scale=mean_rcs)
        )

        is_valid = p_value > significance_level

        return {
            "model": model.name,
            "distribution": "Exponential (Rayleigh power)",
            "pdf": "p(σ) = (1/σ_avg) × exp(-σ/σ_avg)",
            "n_samples": n_samples,
            "mean_rcs_input": mean_rcs,
            "statistics": {
                "sample_mean": np.mean(samples),
                "sample_std": np.std(samples),
                "theoretical_mean": mean_rcs,
                "theoretical_std": mean_rcs,  # For exponential, std = mean
            },
            "ks_test": {
                "statistic": ks_stat,
                "p_value": p_value,
                "significance_level": significance_level,
            },
            "validation": {
                "is_valid": is_valid,
                "test_type": "Kolmogorov-Smirnov",
                "reference": "Swerling (1960), Eq. 4 - Exponential PDF",
            },
        }

    elif model in [SwerlingModel.SWERLING_3, SwerlingModel.SWERLING_4]:
        # Chi-squared k=4 distribution: p(σ) = (4σ/σ_avg²) × exp(-2σ/σ_avg)
        # Equivalent to Gamma(shape=2, scale=σ_avg/2)

        ks_stat, p_value = stats.kstest(
            samples, lambda x: stats.gamma.cdf(x, 2, scale=mean_rcs / 2)
        )

        is_valid = p_value > significance_level

        return {
            "model": model.name,
            "distribution": "Chi-squared (k=4) / Gamma(2, σ_avg/2)",
            "pdf": "p(σ) = (4σ/σ_avg²) × exp(-2σ/σ_avg)",
            "n_samples": n_samples,
            "mean_rcs_input": mean_rcs,
            "statistics": {
                "sample_mean": np.mean(samples),
                "sample_std": np.std(samples),
                "theoretical_mean": mean_rcs,
                "theoretical_std": mean_rcs
                / np.sqrt(2),  # For Gamma(2), std = mean/sqrt(2)
            },
            "ks_test": {
                "statistic": ks_stat,
                "p_value": p_value,
                "significance_level": significance_level,
            },
            "validation": {
                "is_valid": is_valid,
                "test_type": "Kolmogorov-Smirnov",
                "reference": "Swerling (1960), Eq. 5 - Chi-squared PDF",
            },
        }

    else:
        return {
            "error": f"Unknown Swerling model: {model}",
            "validation": {"is_valid": False},
        }
