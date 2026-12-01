"""
What happens to an echo during one dwell of a pulsed radar.

Hits per scan and beam-shape loss, range ambiguity and eclipsing, the response
of an MTI canceller, the integration improvement factor and binary (M-of-N)
integration.

References:
    - Skolnik, M.I. "Introduction to Radar Systems", 3rd Ed., 2001: Sec. 2.6
      (integration of pulses, binary integration), Sec. 2.10 (beam-shape loss),
      Sec. 3.1-3.2 (delay-line cancellers, blind speeds, staggered PRF)
    - Blake, L.V. "The effective number of pulses per beamwidth for a scanning
      radar", Proc. IRE 41(6), 1953 (1.6 dB beam-shape loss)
    - Barton, D.K. "Radar System Analysis and Modeling", 2005, Sec. 2.6 (eclipsing)
"""

import functools
from typing import Sequence, Tuple

import numpy as np
from scipy import special, stats

from .constants import SPEED_OF_LIGHT
from .metrics import albersheim_snr, calculate_pd_swerling

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def hits_per_scan(beamwidth_rad: float, prf_hz: float, scan_rate_rad_s: float) -> float:
    """Pulses returned while the 3 dB beam sweeps a point: n = theta_B f_p / omega_s."""
    if scan_rate_rad_s <= 0.0:
        return float("inf")
    return beamwidth_rad * prf_hz / scan_rate_rad_s


def beam_shape_loss_db(dwell_fraction: float = 1.0) -> float:
    """
    Loss from the two-way Gaussian pattern when the integrated pulses span
    ``dwell_fraction`` of the 3 dB beamwidth, centred on the beam axis.

    The mean two-way gain over u in [-x/2, x/2] (u in beamwidths) of
    exp(-8 ln2 u^2) is sqrt(pi / (8 ln2)) erf(x sqrt(2 ln2)) / x; for x = 1 this
    is -1.67 dB, Blake's 1.6 dB. A single pulse on the axis (x -> 0) loses nothing.
    """
    x = float(np.clip(dwell_fraction, 0.0, None))
    if x < 1e-6:
        return 0.0
    mean_gain = np.sqrt(np.pi / (8.0 * np.log(2.0))) * special.erf(x * np.sqrt(2.0 * np.log(2.0))) / x
    return float(-10.0 * np.log10(mean_gain))


def gaussian_pattern_gain(off_axis_rad: float, beamwidth_rad: float, sidelobe_level_db: float) -> float:
    """One-way power gain relative to the peak: Gaussian main lobe over a sidelobe floor."""
    main = np.exp(-4.0 * np.log(2.0) * (off_axis_rad / beamwidth_rad) ** 2)
    return float(max(main, 10.0 ** (sidelobe_level_db / 10.0)))


def cosecant_squared_gain(elevation_rad: float, shaped_from_rad: float, shaped_to_rad: float) -> float:
    """
    One-way power gain of a cosecant-squared fan beam relative to its peak.

    Full gain up to ``shaped_from_rad``, then csc^2(el)/csc^2(el_0) up to
    ``shaped_to_rad`` so that a target at constant height returns a constant
    echo (Skolnik 2001, Sec. 2.11); nothing above.
    """
    if elevation_rad <= shaped_from_rad:
        return 1.0
    if elevation_rad > shaped_to_rad:
        return 0.0
    return float((np.sin(shaped_from_rad) / np.sin(elevation_rad)) ** 2)


# ---------------------------------------------------------- range ambiguity


def unambiguous_range_m(prf_hz: float) -> float:
    return SPEED_OF_LIGHT / (2.0 * prf_hz)


def apparent_range_m(range_m: float, prf_hz: float) -> Tuple[float, int]:
    """Range the radar reports without ambiguity resolution, and the trip number (0 = first)."""
    unambiguous = unambiguous_range_m(prf_hz)
    trip = int(range_m // unambiguous)
    return range_m - trip * unambiguous, trip


def eclipsing_factor(range_m: float, prf_hz: float, pulse_width_s: float) -> float:
    """
    Fraction of the echo pulse that arrives while the receiver is on (0 to 1).

    The receiver is blanked for the transmitted pulse at the start of every
    repetition interval. With matched filtering the output voltage is
    proportional to the received fraction, so the SNR scales with its square
    (Barton 2005, Sec. 2.6). The same expression covers the minimum range
    R < c tau / 2.
    """
    interval = 1.0 / prf_hz
    if pulse_width_s >= interval:
        return 0.0
    delay = (2.0 * range_m / SPEED_OF_LIGHT) % interval
    lost_at_start = max(pulse_width_s - delay, 0.0)
    lost_at_end = max(delay + pulse_width_s - interval, 0.0)
    return float(np.clip(1.0 - (lost_at_start + lost_at_end) / pulse_width_s, 0.0, 1.0))


# ------------------------------------------------------------------------ MTI


def mti_response(
    radial_velocity_mps: float,
    wavelength_m: float,
    prf_hz: float,
    order: int = 1,
    stagger_ratios: Sequence[float] = (),
) -> float:
    """
    Signal power gain of an ``order``-delay canceller relative to its noise gain.

    |H(f)|^2 = (2 sin(pi f / f_p))^(2n), divided by the average gain C(2n, n)
    (2 for a single canceller, 6 for a double) so that white noise passes with
    unit gain (Skolnik 2001, Sec. 3.2). The response vanishes at the
    blind speeds v = k lambda f_p / 2. ``stagger_ratios`` lists the repetition
    intervals of a staggered PRF relative to the mean; the response is then the
    mean over the intervals, which fills the nulls.
    """
    if order < 1:
        return 1.0
    doppler = 2.0 * abs(radial_velocity_mps) / wavelength_m
    ratios = np.asarray(stagger_ratios, dtype=float) if len(stagger_ratios) else np.ones(1)
    ratios = ratios / ratios.mean()
    gain = (2.0 * np.sin(np.pi * doppler * ratios / prf_hz)) ** (2 * order)
    return float(gain.mean() / special.comb(2 * order, order))


def first_blind_speed_mps(wavelength_m: float, prf_hz: float) -> float:
    return wavelength_m * prf_hz / 2.0


# ---------------------------------------------------------------- integration


@functools.lru_cache(maxsize=512)
def integration_improvement_factor(n_pulses: int, pfa: float, pd: float = 0.5) -> float:
    """
    Reduction in the single-pulse SNR needed when ``n_pulses`` are integrated
    non-coherently (linear ratio, between sqrt(n) and n; Skolnik 2001, Sec. 2.6),
    from Albersheim's equation for a steady target.
    """
    if n_pulses <= 1:
        return 1.0
    return float(10.0 ** ((albersheim_snr(pd, pfa, 1) - albersheim_snr(pd, pfa, int(n_pulses))) / 10.0))


def binary_pulse_pfa(pfa: float, n_pulses: int, m_required: int) -> float:
    """Per-pulse false-alarm probability that gives ``pfa`` after M-of-N integration."""
    return _solve_binomial(pfa, n_pulses, m_required)


def _solve_binomial(probability: float, n: int, m: int) -> float:
    # P(K >= m) = I_p(m, n - m + 1) (regularised incomplete beta), inverted in p.
    return float(special.betaincinv(m, n - m + 1, probability))


def binary_integration_pd(
    snr_db: float, pfa: float, swerling_case: int, n_pulses: int, m_required: int
) -> float:
    """
    Detection probability of an M-of-N (double-threshold) detector.

    Each pulse is compared with a first threshold set for the per-pulse
    false-alarm probability p_fa that yields ``pfa`` after M-of-N; a detection
    is declared when at least M pulses cross it (Skolnik 2001, Sec. 2.6). The
    per-pulse crossing probabilities are independent for steady and
    pulse-to-pulse fluctuating targets (Swerling 0, 2, 4); for scan-to-scan
    fluctuation (1, 3) the binomial is averaged over the RCS of the dwell.
    """
    if not 1 <= m_required <= n_pulses:
        raise ValueError("m_required must lie between 1 and n_pulses")
    pulse_pfa = _solve_binomial(pfa, n_pulses, m_required)

    def m_of_n(pulse_pd):
        return special.betainc(m_required, n_pulses - m_required + 1, pulse_pd)

    if swerling_case in (0, 2, 4):
        single = {0: 0, 2: 1, 4: 3}[swerling_case]  # one pulse of a fast fluctuator
        return float(m_of_n(calculate_pd_swerling(snr_db, pulse_pfa, single, 1)))
    if swerling_case not in (1, 3):
        raise ValueError("swerling_case must be one of 0, 1, 2, 3, or 4")

    shape = 1.0 if swerling_case == 1 else 2.0
    rcs = stats.gamma(shape, scale=1.0 / shape)
    snr = 10.0 ** (snr_db / 10.0)
    threshold = -np.log(pulse_pfa)
    total = 0.0
    knee = float(np.clip(rcs.cdf(threshold / max(snr, 1e-300)), 1e-9, 1.0 - 1e-9))
    for lo, hi in ((0.0, knee), (knee, 1.0)):
        u = 0.5 * (hi - lo) * _GL_NODES + 0.5 * (hi + lo)
        conditional = stats.ncx2.sf(2.0 * threshold, 2, 2.0 * snr * rcs.ppf(u))
        total += 0.5 * (hi - lo) * float(np.dot(_GL_WEIGHTS, m_of_n(conditional)))
    return float(np.clip(total, 0.0, 1.0))


def optimum_binary_m(n_pulses: int) -> int:
    """Second threshold near the optimum M = 1.5 sqrt(N) (Skolnik 2001, Sec. 2.6)."""
    return int(np.clip(round(1.5 * np.sqrt(n_pulses)), 1, n_pulses))


def independent_samples(
    n_pulses: int, prf_hz: float, wavelength_m: float, velocity_spread_mps: float
) -> float:
    """
    Equivalent number of independent power samples among ``n_pulses`` echoes of
    clutter with a Gaussian velocity spectrum of standard deviation sigma_v.

    The Doppler spectrum has sigma_f = 2 sigma_v / lambda, so the field
    correlation after a lag tau is exp(-2 pi^2 sigma_f^2 tau^2) and, for a
    Gaussian process, the correlation of the detected power is its square. The
    mean of n samples with correlation r_k has the variance of

        n_e = n / (1 + 2 sum_{k=1}^{n-1} (1 - k/n) r_k)

    independent ones.
    """
    if n_pulses < 1 or prf_hz <= 0.0 or wavelength_m <= 0.0 or velocity_spread_mps < 0.0:
        raise ValueError("invalid dwell or spectrum parameters")
    if n_pulses == 1:
        return 1.0
    sigma_f = 2.0 * velocity_spread_mps / wavelength_m
    lags = np.arange(1, n_pulses)
    power_correlation = np.exp(-4.0 * np.pi**2 * sigma_f**2 * (lags / prf_hz) ** 2)
    return float(
        n_pulses / (1.0 + 2.0 * np.sum((1.0 - lags / n_pulses) * power_correlation))
    )
