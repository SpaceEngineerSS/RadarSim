"""
RadarSim: physics-based radar simulation.

Subpackages:
    physics     radar equation, the dwell, propagation, clutter, RCS, jamming, terrain
    signal      waveforms, CFAR, pulse-Doppler processing, antenna patterns, SAR/ISAR
    tracking    plots, Kalman, extended and IMM filters, track manager, monopulse
    simulation  engine, frames, events, analysis, imaging, radar network
    io          scenario files, export, recordings (``recording`` extra), reports
    ui          desktop interface (``gui`` extra)
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("radarsim")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "5.0.0"

__all__ = ["__version__"]
