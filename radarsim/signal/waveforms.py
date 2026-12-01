"""
Pulse waveforms: the linear FM pulse, Barker and Frank phase codes, and the
matched filter.

References:
    Barker, R. H., "Group Synchronizing of Binary Digital Systems", in
        Communication Theory, Butterworths, 1953
    Frank, R. L., "Polyphase Codes with Good Nonperiodic Correlation
        Properties", IEEE Trans. Information Theory, Vol. 9, 1963
    Levanon, N. & Mozeson, E., "Radar Signals", Wiley, 2004
"""

import numpy as np

# Binary codes whose autocorrelation sidelobes do not exceed one chip (Barker 1953).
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


def matched_filter(signal: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Correlate ``signal`` with ``reference``: y[n] = sum_k s[k] conj(r[k - n]).

    The output has len(signal) + len(reference) - 1 samples; an echo that
    starts at sample d of ``signal`` peaks at index d + len(reference) - 1.
    """
    signal = np.asarray(signal, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    size = len(signal) + len(reference) - 1
    padded = 1 << (size - 1).bit_length()
    spectrum = np.fft.fft(signal, padded) * np.fft.fft(np.conj(reference[::-1]), padded)
    return np.fft.ifft(spectrum)[:size]
