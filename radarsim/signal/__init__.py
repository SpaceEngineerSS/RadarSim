"""Signal processing: waveforms and the matched filter, CFAR, pulse-Doppler, imaging."""

from .cfar import CFARDetector, CFARType
from .waveforms import BARKER_CODES, MODULATIONS, matched_filter, phase_code, pulse_samples

__all__ = [
    "BARKER_CODES",
    "MODULATIONS",
    "matched_filter",
    "phase_code",
    "pulse_samples",
    "CFARDetector",
    "CFARType",
]
