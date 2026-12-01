"""
Extended Kalman update on the radar's own measurement.

A radar measures range and azimuth, not x and y. Converting a plot to
Cartesian coordinates first makes its error banana-shaped at long range, where
the cross-range error R sigma_az is far larger than the range error; the
extended filter keeps the measurement where its errors are Gaussian and
independent and linearises the measurement function about the predicted state:

    h(x) = [ sqrt(dx^2 + dy^2),  atan2(dx, dy) ]      dx, dy from the radar

with azimuth clockwise from North as everywhere else in the simulator.
Prediction is that of the constant-velocity filter in ``kalman``; only the
update differs.

Reference:
    Bar-Shalom, Y., Li, X. R. & Kirubarajan, T., "Estimation with Applications
        to Tracking and Navigation", Wiley, 2001
"""

from typing import Tuple

import numpy as np

from radarsim.physics.geometry import wrap_to_pi

from .kalman import KalmanState

# A track on top of the radar has no azimuth; ranges are kept above this [m].
MIN_RANGE_M = 1.0


def polar_measurement(state_x: np.ndarray, sensor_xy: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Ground range [m] and azimuth [rad] of the state as a radar at ``sensor_xy`` sees it."""
    dx, dy = state_x[0] - sensor_xy[0], state_x[1] - sensor_xy[1]
    return np.array([max(float(np.hypot(dx, dy)), MIN_RANGE_M), float(np.arctan2(dx, dy))])


def polar_jacobian(state_x: np.ndarray, sensor_xy: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Derivative of ``polar_measurement`` with respect to [x, y, vx, vy]."""
    dx, dy = state_x[0] - sensor_xy[0], state_x[1] - sensor_xy[1]
    r = max(float(np.hypot(dx, dy)), MIN_RANGE_M)
    return np.array(
        [
            [dx / r, dy / r, 0.0, 0.0],
            [dy / r**2, -dx / r**2, 0.0, 0.0],
        ]
    )


class ExtendedKalmanFilter:
    """The update step; it keeps nothing, so one instance serves every track."""

    def update(
        self,
        state: KalmanState,
        ground_range_m: float,
        azimuth_rad: float,
        range_sigma_m: float,
        azimuth_sigma_rad: float,
        sensor_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> KalmanState:
        """Update with the ground range and azimuth a radar at ``sensor_xy`` measured."""
        residual = np.array([ground_range_m, azimuth_rad]) - polar_measurement(state.x, sensor_xy)
        residual[1] = wrap_to_pi(residual[1])
        H = polar_jacobian(state.x, sensor_xy)
        R = np.diag([range_sigma_m**2, azimuth_sigma_rad**2])
        S = H @ state.P @ H.T + R
        K = state.P @ H.T @ np.linalg.inv(S)
        # Joseph form: stays symmetric and positive for any gain.
        joseph = np.eye(4) - K @ H
        P = joseph @ state.P @ joseph.T + K @ R @ K.T
        return KalmanState(x=state.x + K @ residual, P=0.5 * (P + P.T))
