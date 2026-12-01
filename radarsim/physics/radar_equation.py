"""
Radar Equation Calculations with Numba JIT Optimization

Core radar equation calculations for signal power, SNR, and detection range.
All functions are optimized with Numba for high-performance computing.

References:
    - Skolnik, "Radar Handbook", 3rd Ed., McGraw-Hill, 2008, Chapter 2
    - IEEE Std 686-2008, "IEEE Standard Radar Definitions"
"""

from dataclasses import dataclass
from typing import Optional

import numba
import numpy as np

from .constants import (
    SPEED_OF_LIGHT,
    STANDARD_TEMPERATURE,
)


@dataclass
class RadarParameters:
    """
    Radar system parameters - IEEE Std 686-2008 compliant

    All units are SI unless otherwise specified.

    Attributes:
        frequency: Operating frequency [Hz]
        power_transmitted: Peak transmitted power [W]
        antenna_gain_tx: Transmit antenna gain [dB]
        antenna_gain_rx: Receive antenna gain [dB] (None = same as tx)
        wavelength: Auto-calculated from frequency [m]
        system_losses_tx: Transmit system losses [dB]
        system_losses_rx: Receive system losses [dB]
        noise_figure: Receiver noise figure [dB]
        temperature: Antenna noise temperature Ta [K]
        pulse_width: Pulse width [s]
        prf: Pulse Repetition Frequency [Hz]
        beamwidth_az: Azimuth 3dB beamwidth [rad]
        beamwidth_el: Elevation 3dB beamwidth [rad]
    """

    frequency: float  # Hz
    power_transmitted: float  # W
    antenna_gain_tx: float  # dB
    antenna_gain_rx: Optional[float] = None  # dB
    wavelength: float = 0.0  # m
    system_losses_tx: float = 2.0  # dB
    system_losses_rx: float = 2.0  # dB
    noise_figure: float = 4.0  # dB
    temperature: float = STANDARD_TEMPERATURE  # K
    pulse_width: float = 1e-6  # s
    prf: float = 1000.0  # Hz
    noise_bandwidth: Optional[float] = None  # Hz
    beamwidth_az: float = 0.03  # rad (~1.7°)
    beamwidth_el: float = 0.03  # rad

    def __post_init__(self) -> None:
        """Calculate derived parameters after initialization."""
        if self.frequency <= 0.0:
            raise ValueError("frequency must be greater than zero")
        if self.power_transmitted <= 0.0:
            raise ValueError("power_transmitted must be greater than zero")
        if self.pulse_width <= 0.0:
            raise ValueError("pulse_width must be greater than zero")
        if self.noise_bandwidth is not None and self.noise_bandwidth <= 0.0:
            raise ValueError("noise_bandwidth must be greater than zero")
        if self.wavelength == 0.0:
            self.wavelength = SPEED_OF_LIGHT / self.frequency
        if self.antenna_gain_rx is None:
            self.antenna_gain_rx = self.antenna_gain_tx


# =============================================================================
# NUMBA JIT-COMPILED FUNCTIONS
# =============================================================================


@numba.jit(nopython=True, cache=True)
def _calculate_received_power_jit(
    power_tx: float,
    gain_tx_linear: float,
    gain_rx_linear: float,
    wavelength: float,
    rcs: float,
    range_m: float,
    loss_tx_linear: float,
    loss_rx_linear: float,
    atm_loss_linear: float = 1.0,
) -> float:
    """
    JIT-compiled radar equation (Eq. 2.1, Skolnik 3rd Ed.)

    Pr = (Pt * Gt * Gr * λ² * σ) / ((4π)³ * R⁴ * Lt * Lr * La)

    Args:
        power_tx: Transmitted power [W]
        gain_tx_linear: Transmit gain [linear]
        gain_rx_linear: Receive gain [linear]
        wavelength: Radar wavelength [m]
        rcs: Radar cross section [m²]
        range_m: Target range [m]
        loss_tx_linear: Transmit losses [linear]
        loss_rx_linear: Receive losses [linear]
        atm_loss_linear: Atmospheric loss [linear]

    Returns:
        Received power [W]
    """
    if range_m < 1.0:
        range_m = 1.0

    # (4π)³ ≈ 1984.4
    four_pi_cubed = 1984.401710639287

    numerator = power_tx * gain_tx_linear * gain_rx_linear * (wavelength**2) * rcs
    denominator = (
        four_pi_cubed * (range_m**4) * loss_tx_linear * loss_rx_linear * atm_loss_linear
    )

    return numerator / denominator


@numba.jit(nopython=True, cache=True)
def _calculate_snr_jit(received_power: float, noise_power: float) -> float:
    """
    JIT-compiled SNR calculation

    SNR = Pr / Pn

    Args:
        received_power: Received signal power [W]
        noise_power: Noise power [W]

    Returns:
        SNR [dB]
    """
    if noise_power <= 0 or received_power <= 0:
        return -100.0

    snr_linear = received_power / noise_power
    return 10.0 * np.log10(snr_linear)


@numba.jit(nopython=True, cache=True)
def _calculate_noise_power_jit(
    temperature: float, bandwidth: float, noise_figure_linear: float
) -> float:
    """
    Thermal noise power referred to the receiver input, Pn = k * Ts * B.

    The system noise temperature is the antenna temperature plus the receiver's
    own contribution, Ts = Ta + T0 (F - 1), with T0 = 290 K by the definition of
    the noise figure F (Blake 1980, Sec. 4.1; Skolnik 2008, Sec. 2.5). For
    Ta = T0 this is the familiar k T0 B F.

    Args:
        temperature: Antenna noise temperature Ta [K]
        bandwidth: Noise bandwidth [Hz]
        noise_figure_linear: Noise figure [linear]

    Returns:
        Noise power [W]
    """
    k = 1.380649e-23  # Boltzmann constant
    system_temperature = temperature + 290.0 * (noise_figure_linear - 1.0)
    return k * system_temperature * bandwidth


@numba.jit(nopython=True, cache=True)
def _calculate_doppler_shift_jit(radial_velocity: float, wavelength: float) -> float:
    """
    JIT-compiled Doppler shift calculation (monostatic radar)

    fd = -2 * Vr / λ

    Args:
        radial_velocity: Radial velocity [m/s] (positive = receding)
        wavelength: Radar wavelength [m]

    Returns:
        Doppler shift [Hz] (negative for a receding target)

    Reference: Skolnik, Chapter 3; Richards (2005), Eq. 2.42
    """
    return -2.0 * radial_velocity / wavelength


@numba.jit(nopython=True, cache=True)
def _calculate_radial_velocity_jit(
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    radar_pos: np.ndarray,
    radar_vel: np.ndarray,
) -> float:
    """
    JIT-compiled radial velocity calculation

    Vr = (Vt - Vr) · R̂

    Positive value = target receding
    Negative value = target approaching

    Args:
        target_pos: Target position [x, y, z] [m]
        target_vel: Target velocity [vx, vy, vz] [m/s]
        radar_pos: Radar position [x, y, z] [m]
        radar_vel: Radar velocity [vx, vy, vz] [m/s]

    Returns:
        Radial velocity [m/s]
    """
    range_vector = target_pos - radar_pos
    range_magnitude = np.sqrt(np.sum(range_vector**2))

    if range_magnitude < 1e-6:
        return 0.0

    range_unit = range_vector / range_magnitude
    relative_velocity = target_vel - radar_vel

    return np.dot(relative_velocity, range_unit)


@numba.jit(nopython=True, cache=True)
def _calculate_slant_range_jit(target_pos: np.ndarray, radar_pos: np.ndarray) -> float:
    """
    JIT-compiled 3D slant range calculation

    R = |Pt - Pr|

    Args:
        target_pos: Target position [x, y, z] [m]
        radar_pos: Radar position [x, y, z] [m]

    Returns:
        Slant range [m]
    """
    diff = target_pos - radar_pos
    return np.sqrt(np.sum(diff**2))


@numba.jit(nopython=True, cache=True)
def _calculate_detection_range_jit(
    power_tx: float,
    gain_tx_linear: float,
    gain_rx_linear: float,
    wavelength: float,
    rcs: float,
    min_snr_linear: float,
    noise_power: float,
    loss_tx_linear: float,
    loss_rx_linear: float,
) -> float:
    """
    JIT-compiled maximum detection range (Eq. 2.1 rearranged)

    Rmax = [(Pt * Gt * Gr * λ² * σ) / ((4π)³ * Lt * Lr * Pr_min)]^(1/4)

    Args:
        All radar parameters in linear units

    Returns:
        Maximum detection range [m]
    """
    four_pi_cubed = 1984.401710639287

    pr_min = noise_power * min_snr_linear

    numerator = power_tx * gain_tx_linear * gain_rx_linear * (wavelength**2) * rcs
    denominator = four_pi_cubed * loss_tx_linear * loss_rx_linear * pr_min

    return (numerator / denominator) ** 0.25


# =============================================================================
# HIGH-LEVEL API FUNCTIONS
# =============================================================================


def system_noise_temperature(antenna_temperature_k: float, noise_figure_db: float) -> float:
    """Ts = Ta + T0 (F - 1) [K] (Blake 1980, Sec. 4.1)."""
    return antenna_temperature_k + STANDARD_TEMPERATURE * (10.0 ** (noise_figure_db / 10.0) - 1.0)


def noise_power_watts(
    antenna_temperature_k: float, bandwidth_hz: float, noise_figure_db: float
) -> float:
    """Receiver noise power k Ts B [W]."""
    return _calculate_noise_power_jit(
        antenna_temperature_k, bandwidth_hz, 10.0 ** (noise_figure_db / 10.0)
    )


def calculate_received_power(
    radar: RadarParameters, rcs: float, range_m: float, atmospheric_loss_db: float = 0.0
) -> float:
    """
    Calculate received power using radar equation.

    Pr = (Pt * Gt * Gr * λ² * σ) / ((4π)³ * R⁴ * Lt * Lr * La)

    Args:
        radar: Radar system parameters
        rcs: Target radar cross section [m²]
        range_m: Target range [m]
        atmospheric_loss_db: Atmospheric loss [dB]

    Returns:
        Received power [W]

    Reference: Skolnik, "Radar Handbook", 3rd Ed., Eq. 2.1
    """
    assert radar.antenna_gain_rx is not None  # filled in by __post_init__
    gain_tx_linear = 10 ** (radar.antenna_gain_tx / 10)
    gain_rx_linear = 10 ** (radar.antenna_gain_rx / 10)
    loss_tx_linear = 10 ** (radar.system_losses_tx / 10)
    loss_rx_linear = 10 ** (radar.system_losses_rx / 10)
    atm_loss_linear = 10 ** (atmospheric_loss_db / 10)

    return _calculate_received_power_jit(
        radar.power_transmitted,
        gain_tx_linear,
        gain_rx_linear,
        radar.wavelength,
        rcs,
        range_m,
        loss_tx_linear,
        loss_rx_linear,
        atm_loss_linear,
    )


def calculate_snr(
    radar: RadarParameters, rcs: float, range_m: float, atmospheric_loss_db: float = 0.0
) -> float:
    """
    Calculate Signal-to-Noise Ratio.

    SNR = Pr / (k * Ts * B), Ts = Ta + T0 (F - 1)

    Args:
        radar: Radar system parameters
        rcs: Target radar cross section [m²]
        range_m: Target range [m]
        atmospheric_loss_db: Atmospheric loss [dB]

    Returns:
        SNR [dB]

    Reference: Skolnik, "Radar Handbook", 3rd Ed., Eq. 2.6
    """
    received_power = calculate_received_power(radar, rcs, range_m, atmospheric_loss_db)

    noise_figure_linear = 10 ** (radar.noise_figure / 10)
    bandwidth = radar.noise_bandwidth or 1.0 / radar.pulse_width

    noise_power = _calculate_noise_power_jit(
        radar.temperature, bandwidth, noise_figure_linear
    )

    return _calculate_snr_jit(received_power, noise_power)


def calculate_detection_range(
    radar: RadarParameters, rcs: float, min_snr_db: float = 13.0
) -> float:
    """
    Calculate maximum detection range.

    Rmax = [(Pt * Gt * Gr * λ² * σ) / ((4π)³ * Lt * Lr * Pr_min)]^(1/4)

    Args:
        radar: Radar system parameters
        rcs: Target radar cross section [m²]
        min_snr_db: Minimum required SNR [dB] (default 13 dB ≈ Pd=0.9, Pfa=1e-6)

    Returns:
        Maximum detection range [m]

    Reference: Skolnik, "Radar Handbook", 3rd Ed., Eq. 2.1
    """
    assert radar.antenna_gain_rx is not None  # filled in by __post_init__
    gain_tx_linear = 10 ** (radar.antenna_gain_tx / 10)
    gain_rx_linear = 10 ** (radar.antenna_gain_rx / 10)
    loss_tx_linear = 10 ** (radar.system_losses_tx / 10)
    loss_rx_linear = 10 ** (radar.system_losses_rx / 10)
    noise_figure_linear = 10 ** (radar.noise_figure / 10)
    min_snr_linear = 10 ** (min_snr_db / 10)

    bandwidth = radar.noise_bandwidth or 1.0 / radar.pulse_width
    noise_power = _calculate_noise_power_jit(
        radar.temperature, bandwidth, noise_figure_linear
    )

    return _calculate_detection_range_jit(
        radar.power_transmitted,
        gain_tx_linear,
        gain_rx_linear,
        radar.wavelength,
        rcs,
        min_snr_linear,
        noise_power,
        loss_tx_linear,
        loss_rx_linear,
    )


def calculate_doppler_shift(
    radar: RadarParameters,
    target_pos: np.ndarray,
    target_vel: np.ndarray,
    radar_pos: np.ndarray = None,
    radar_vel: np.ndarray = None,
) -> float:
    """
    Calculate Doppler shift for a target.

    fd = -2 * Vr / λ

    Args:
        radar: Radar system parameters
        target_pos: Target position [x, y, z] [m]
        target_vel: Target velocity [vx, vy, vz] [m/s]
        radar_pos: Radar position [x, y, z] [m] (default: origin)
        radar_vel: Radar velocity [vx, vy, vz] [m/s] (default: stationary)

    Returns:
        Doppler shift [Hz] (negative = target receding, positive = approaching)

    Reference: Skolnik, "Radar Handbook", 3rd Ed., Chapter 3
    """
    if radar_pos is None:
        radar_pos = np.zeros(3)
    if radar_vel is None:
        radar_vel = np.zeros(3)

    # Ensure 3D arrays
    target_pos = np.asarray(target_pos, dtype=np.float64)
    target_vel = np.asarray(target_vel, dtype=np.float64)
    radar_pos = np.asarray(radar_pos, dtype=np.float64)
    radar_vel = np.asarray(radar_vel, dtype=np.float64)

    radial_velocity = _calculate_radial_velocity_jit(
        target_pos, target_vel, radar_pos, radar_vel
    )

    return _calculate_doppler_shift_jit(radial_velocity, radar.wavelength)
