# Developed by Mehmet Gümüş (@SpaceEngineerSS) - RadarSim v2.x
"""
Tracking Module

Multi-target tracking system for radar simulation.

Components:
    - LinearKalmanFilter: Constant Velocity Kalman Filter (Cartesian)
    - ExtendedKalmanFilter: EKF with polar [r, θ] measurement model
    - TrackManager: Multi-target track management with data association
    - Track: Individual target track container
    - TrackStatus: Track lifecycle states

Example:
    >>> from radarsim.tracking import TrackManager
    >>> manager = TrackManager(gate_distance=500)
    >>> manager = TrackManager(filter_type="imm")
    >>> tracks = manager.update([Plot.from_polar(10e3, 0.5, 30.0, 0.002)], dt=0.1)

Reference:
    - Bar-Shalom, Y. "Estimation with Applications to Tracking", 2001
"""

from .ekf import ExtendedKalmanFilter
from .imm import IMMFilter, IMMState
from .kalman import KalmanState, LinearKalmanFilter
from .measurement import Plot, converted_measurement
from .tracker import Track, TrackManager, TrackStatus

__all__ = [
    "LinearKalmanFilter",
    "ExtendedKalmanFilter",
    "IMMFilter",
    "IMMState",
    "KalmanState",
    "Plot",
    "converted_measurement",
    "TrackManager",
    "Track",
    "TrackStatus",
]
