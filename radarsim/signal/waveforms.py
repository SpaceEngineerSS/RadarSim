"""
Radar Waveform Generation

Implements common radar waveforms including LFM chirp, Barker codes,
and simple pulses with matched filter processing.

References:
    - Richards, "Fundamentals of Radar Signal Processing", 2nd Ed., Chapter 4
    - Levanon & Mozeson, "Radar Signals", Wiley, 2004
    - Skolnik, "Radar Handbook", 3rd Ed., Chapter 8
"""

from enum import Enum

import numba
import numpy as np

from radarsim.physics.constants import SPEED_OF_LIGHT


class WaveformType(Enum):
    """Radar waveform types."""

    SIMPLE_PULSE = "simple_pulse"
    LFM_CHIRP = "lfm_chirp"
    BARKER = "barker"
    FRANK = "frank"


# Barker codes (optimal PSK codes with low sidelobes)
# Reference: Barker, 1953
BARKER_CODES = {
    2: np.array([1, -1]),
    3: np.array([1, 1, -1]),
    4: np.array([1, 1, -1, 1]),
    5: np.array([1, 1, 1, -1, 1]),
    7: np.array([1, 1, 1, -1, -1, 1, -1]),
    11: np.array([1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1]),
    13: np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]),
}


# Intrapulse modulations a radar can be given (``Radar.modulation``).
MODULATIONS = ("lfm", "barker", "frank")


def code_length(modulation: str, time_bandwidth: float) -> int:
    """
    Number of chips of the phase code that fills a pulse.

    A phase-coded pulse of N chips has a bandwidth of about one over the chip
    width, so its time-bandwidth product is N. A Barker code exists for
    N = 2, 3, 4, 5, 7, 11 and 13 only; a Frank code has N = M^2 chips.
    Raises ValueError when no code of the family has this length.
    """
    count = int(round(time_bandwidth))
    if count < 1 or abs(time_bandwidth - count) > 0.02 * count:
        raise ValueError(
            f"a {modulation} code needs a whole number of chips; "
            f"pulse width x bandwidth is {time_bandwidth:.2f}"
        )
    if modulation == "barker":
        if count not in BARKER_CODES:
            raise ValueError(
                "Barker codes have 2, 3, 4, 5, 7, 11 or 13 chips; "
                f"pulse width x bandwidth is {count}"
            )
    elif modulation == "frank":
        root = int(round(np.sqrt(count)))
        if root < 2 or root * root != count:
            raise ValueError(
                "Frank codes have 4, 9, 16, 25, ... chips; "
                f"pulse width x bandwidth is {count}"
            )
    else:
        raise ValueError(f"'{modulation}' is not a phase code")
    return count


def phase_code(modulation: str, length: int) -> np.ndarray:
    """Unit-modulus chips of a Barker or Frank code of ``length`` chips."""
    length = code_length(modulation, float(length))
    if modulation == "barker":
        return BARKER_CODES[length].astype(np.complex128)
    root = int(round(np.sqrt(length)))
    row, column = np.divmod(np.arange(length), root)
    return np.exp(2j * np.pi * row * column / root)


def pulse_samples(
    modulation: str, bandwidth_hz: float, pulse_width_s: float, sample_rate_hz: float
) -> np.ndarray:
    """Complex baseband samples of one transmitted pulse, unit amplitude."""
    count = max(1, int(round(pulse_width_s * sample_rate_hz)))
    if modulation == "lfm":
        time = (np.arange(count, dtype=float) - (count - 1.0) / 2.0) / sample_rate_hz
        return np.exp(1j * np.pi * (bandwidth_hz / pulse_width_s) * time**2)
    chips = phase_code(modulation, code_length(modulation, bandwidth_hz * pulse_width_s))
    return chips[np.minimum(np.arange(count) * len(chips) // count, len(chips) - 1)]


def doppler_mismatch(doppler_hz, pulse_width_s: float):
    """
    Matched-filter output at the true delay for an echo shifted by ``doppler_hz``,
    relative to an unshifted echo.

    For any constant-amplitude pulse of length tau the zero-delay cut of the
    ambiguity function is |sinc(fd tau)| (Levanon & Mozeson 2004). A phase
    code has no other peak to fall back on, so this is its loss; an LFM pulse
    keeps its peak and moves it in range instead.
    """
    return np.abs(np.sinc(np.asarray(doppler_hz, dtype=float) * pulse_width_s))


@numba.jit(nopython=True, cache=True)
def _generate_lfm_jit(
    n_samples: int, bandwidth: float, sample_rate: float, up_chirp: bool = True
) -> np.ndarray:
    """
    JIT-compiled LFM waveform generation.

    s(t) = exp(j * π * k * t²) where k = B/T (chirp rate)

    Args:
        n_samples: Number of samples
        bandwidth: Chirp bandwidth [Hz]
        sample_rate: Sample rate [Hz]
        up_chirp: True for up-chirp, False for down-chirp

    Returns:
        Complex LFM waveform

    Reference: Richards, Eq. 4.1
    """
    t = np.arange(n_samples) / sample_rate - (n_samples / sample_rate) / 2
    pulse_width = n_samples / sample_rate

    # Chirp rate
    k = bandwidth / pulse_width
    if not up_chirp:
        k = -k

    # LFM signal: s(t) = exp(j * π * k * t²)
    phase = np.pi * k * t * t
    waveform = np.cos(phase) + 1j * np.sin(phase)

    return waveform


@numba.jit(nopython=True, cache=True)
def _matched_filter_jit(signal: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    JIT-compiled matched filter (correlation).

    MF output = signal ⊛ reference*

    Args:
        signal: Input signal (complex)
        reference: Reference waveform (complex)

    Returns:
        Matched filter output (complex)
    """
    n_sig = len(signal)
    n_ref = len(reference)
    n_out = n_sig + n_ref - 1

    output = np.zeros(n_out, dtype=np.complex128)
    ref_conj = np.conj(reference[::-1])  # Time-reversed conjugate

    for i in range(n_out):
        for j in range(n_ref):
            sig_idx = i - j
            if 0 <= sig_idx < n_sig:
                output[i] += signal[sig_idx] * ref_conj[j]

    return output


class RadarWaveforms:
    """
    Radar Waveform Generation and Processing

    Generates common radar waveforms and provides matched filter
    and pulse compression capability.

    References:
        - Richards, "Fundamentals of Radar Signal Processing"
        - Levanon & Mozeson, "Radar Signals"
    """

    @staticmethod
    def simple_pulse(
        pulse_width: float, sample_rate: float, carrier_freq: float = 0.0
    ) -> np.ndarray:
        """
        Generate simple rectangular pulse.

        Args:
            pulse_width: Pulse duration [s]
            sample_rate: Sample rate [Hz]
            carrier_freq: Carrier frequency [Hz] (0 for baseband)

        Returns:
            Complex pulse waveform
        """
        n_samples = int(pulse_width * sample_rate)
        t = np.arange(n_samples) / sample_rate

        if carrier_freq > 0:
            waveform = np.exp(1j * 2 * np.pi * carrier_freq * t)
        else:
            waveform = np.ones(n_samples, dtype=complex)

        return waveform

    @staticmethod
    def lfm_chirp(
        bandwidth: float, pulse_width: float, sample_rate: float, up_chirp: bool = True
    ) -> np.ndarray:
        """
        Generate Linear Frequency Modulated (LFM) chirp.

        s(t) = exp(j * π * k * t²) where k = B/T

        Time-Bandwidth Product (TBP) = B × T determines
        pulse compression ratio and SNR improvement.

        Args:
            bandwidth: Chirp bandwidth [Hz]
            pulse_width: Pulse duration [s]
            sample_rate: Sample rate [Hz]
            up_chirp: True for up-chirp, False for down-chirp

        Returns:
            Complex LFM waveform

        Reference: Richards, Eq. 4.1
        """
        n_samples = int(pulse_width * sample_rate)
        return _generate_lfm_jit(n_samples, bandwidth, sample_rate, up_chirp)

    @staticmethod
    def barker_code(length: int, chip_width: float, sample_rate: float) -> np.ndarray:
        """
        Generate Barker phase-coded waveform.

        Barker codes have optimal autocorrelation properties
        with sidelobe level = 1/N where N is code length.

        Args:
            length: Code length (2, 3, 4, 5, 7, 11, or 13)
            chip_width: Duration of each chip [s]
            sample_rate: Sample rate [Hz]

        Returns:
            Complex Barker-coded waveform

        Reference: Barker, "Group Synchronizing of Binary Digital Systems"
        """
        if length not in BARKER_CODES:
            raise ValueError(
                f"Barker code length must be one of {list(BARKER_CODES.keys())}"
            )

        code = BARKER_CODES[length]
        samples_per_chip = int(chip_width * sample_rate)

        # Repeat each code element for chip duration
        waveform = np.repeat(code.astype(complex), samples_per_chip)

        return waveform

    @staticmethod
    def polyphase_frank(
        n_phases: int, chip_width: float, sample_rate: float
    ) -> np.ndarray:
        """
        Generate Frank polyphase code.

        Frank codes approximate LFM behavior with discrete phases.
        Code length = N² for N phases.

        Args:
            n_phases: Number of phases (typically 4, 8, 16)
            chip_width: Chip duration [s]
            sample_rate: Sample rate [Hz]

        Returns:
            Complex Frank-coded waveform

        Reference: Frank, "Polyphase Codes with Good Correlation Properties"
        """
        n = n_phases
        code_length = n * n
        samples_per_chip = int(chip_width * sample_rate)

        # Generate Frank code phases
        phases = np.zeros(code_length)
        for i in range(n):
            for j in range(n):
                idx = i * n + j
                phases[idx] = 2 * np.pi * i * j / n

        code = np.exp(1j * phases)

        # Repeat for chip duration
        waveform = np.repeat(code, samples_per_chip)

        return waveform

    @staticmethod
    def matched_filter(signal: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        Apply matched filter to received signal.

        MF maximizes output SNR for known waveform in AWGN.
        Output SNR = 2E/N0 where E is signal energy.

        Args:
            signal: Received signal (complex)
            reference: Transmitted waveform (complex)

        Returns:
            Matched filter output (complex)

        Reference: Richards, Eq. 5.12
        """
        # Use FFT-based convolution for efficiency
        n = len(signal) + len(reference) - 1
        n_fft = 2 ** int(np.ceil(np.log2(n)))

        # FFT of signal and conjugate-reversed reference
        sig_fft = np.fft.fft(signal, n_fft)
        ref_fft = np.fft.fft(np.conj(reference[::-1]), n_fft)

        # Matched filter in frequency domain
        mf_fft = sig_fft * ref_fft

        # Inverse FFT
        mf_output = np.fft.ifft(mf_fft)[:n]

        return mf_output

    @staticmethod
    def pulse_compression_gain(bandwidth: float, pulse_width: float) -> float:
        """
        Calculate pulse compression gain (time-bandwidth product).

        PCR = B × T (linear)
        PCR_dB = 10 × log10(B × T)

        Args:
            bandwidth: Signal bandwidth [Hz]
            pulse_width: Pulse duration [s]

        Returns:
            Pulse compression gain [dB]

        Reference: Richards, Eq. 4.6
        """
        tbp = bandwidth * pulse_width
        return 10 * np.log10(tbp)

    @staticmethod
    def range_resolution(bandwidth: float) -> float:
        """
        Calculate range resolution.

        ΔR = c / (2B)

        Args:
            bandwidth: Signal bandwidth [Hz]

        Returns:
            Range resolution [m]

        Reference: Richards, Eq. 4.7
        """
        return SPEED_OF_LIGHT / (2 * bandwidth)

    @staticmethod
    def velocity_resolution(
        wavelength: float, coherent_integration_time: float
    ) -> float:
        """
        Calculate velocity resolution.

        ΔV = λ / (2 × T_coh)

        Args:
            wavelength: Radar wavelength [m]
            coherent_integration_time: Coherent integration time [s]

        Returns:
            Velocity resolution [m/s]

        Reference: Richards, Eq. 4.52
        """
        return wavelength / (2 * coherent_integration_time)
