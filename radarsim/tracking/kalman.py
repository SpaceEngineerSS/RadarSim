# Developed by Mehmet Gümüş (@SpaceEngineerSS) - RadarSim v2.x
"""
Linear Kalman Filter for Radar Target Tracking

Implements a Constant Velocity (CV) motion model for Track-While-Scan (TWS)
radar systems. Uses standard Kalman filter equations for prediction and update.

State Vector: [x, y, vx, vy]^T
    - x, y: Position in Cartesian coordinates (meters)
    - vx, vy: Velocity components (m/s)

Reference:
    - Bar-Shalom, Y. "Estimation with Applications to Tracking and Navigation", 2001
    - Blackman, S. "Design and Analysis of Modern Tracking Systems", 1999
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class KalmanState:
    """
    State container for Kalman Filter.

    Attributes:
        x: State vector [x, y, vx, vy]
        P: State covariance matrix (4x4)
    """

    x: np.ndarray  # State vector
    P: np.ndarray  # Covariance matrix


class LinearKalmanFilter:
    """
    Linear Kalman Filter for 2D target tracking.

    Uses Constant Velocity (CV) motion model:
        x_{k+1} = x_k + vx * dt
        y_{k+1} = y_k + vy * dt
        vx_{k+1} = vx_k (constant)
        vy_{k+1} = vy_k (constant)

    Measurement model:
        z = [x, y] (position only from radar)

    Example:
        >>> kf = LinearKalmanFilter(process_noise=1.0, measurement_noise=50.0)
        >>> initial_state = kf.initialize([1000, 2000], [100, 50])
        >>> predicted = kf.predict(initial_state, dt=1.0)
        >>> updated = kf.update(predicted, [1005, 2055])
    """

    def __init__(
        self, process_noise: float = 1.0, measurement_noise: float = 50.0
    ) -> None:
        """
        Initialize Kalman Filter.

        Args:
            process_noise: Process noise standard deviation (m/s^2)
                          Higher = more responsive to maneuvers
            measurement_noise: Measurement noise standard deviation (meters)
                              Higher = smoother tracks, slower response
        """
        if process_noise < 0.0:
            raise ValueError("process_noise cannot be negative")
        if measurement_noise <= 0.0:
            raise ValueError("measurement_noise must be positive")
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        # Measurement matrix H: We only observe position [x, y]
        # z = H * x  where x = [x, y, vx, vy]
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)

        # Measurement noise covariance R
        self.R = np.eye(2) * (measurement_noise**2)

    def initialize(
        self,
        position: Tuple[float, float],
        velocity: Optional[Tuple[float, float]] = None,
        position_uncertainty: float = 100.0,
        velocity_uncertainty: float = 50.0,
    ) -> KalmanState:
        """
        Initialize a new track state.

        Args:
            position: Initial position (x, y) in meters
            velocity: Initial velocity (vx, vy) in m/s, defaults to (0, 0)
            position_uncertainty: Initial position uncertainty (meters)
            velocity_uncertainty: Initial velocity uncertainty (m/s)

        Returns:
            KalmanState with initialized state and covariance
        """
        if velocity is None:
            velocity = (0.0, 0.0)
        if position_uncertainty <= 0.0 or velocity_uncertainty <= 0.0:
            raise ValueError("initial uncertainties must be positive")

        # State vector [x, y, vx, vy]
        x = np.array(
            [position[0], position[1], velocity[0], velocity[1]], dtype=np.float64
        )

        # Initial covariance (diagonal)
        P = np.diag(
            [
                position_uncertainty**2,
                position_uncertainty**2,
                velocity_uncertainty**2,
                velocity_uncertainty**2,
            ]
        )

        return KalmanState(x=x, P=P)

    def _get_transition_matrix(self, dt: float) -> np.ndarray:
        """
        Get state transition matrix F for time step dt.

        Constant velocity model:
        | 1  0  dt  0 |
        | 0  1  0  dt |
        | 0  0  1   0 |
        | 0  0  0   1 |
        """
        return np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64
        )

    def _get_process_noise(self, dt: float) -> np.ndarray:
        """
        Continuous white-noise acceleration (CWNA) process noise.

        Q = q * | dt^3/3   0        dt^2/2   0      |
                | 0        dt^3/3   0        dt^2/2 |
                | dt^2/2   0        dt       0      |
                | 0        dt^2/2   0        dt     |

        with power spectral density q = sigma_a^2 * 1 s. Unlike the discrete
        model, the covariance added over an interval does not depend on how
        many steps it is split into, so tracking quality is independent of
        the simulation step size.

        Reference: Bar-Shalom, Li & Kirubarajan (2001), Eq. 6.2.2-12
        """
        q = self.process_noise**2  # [m^2/s^3] for a 1 s correlation
        dt2, dt3 = dt * dt, dt * dt * dt
        return np.array(
            [
                [dt3 / 3, 0, dt2 / 2, 0],
                [0, dt3 / 3, 0, dt2 / 2],
                [dt2 / 2, 0, dt, 0],
                [0, dt2 / 2, 0, dt],
            ],
            dtype=np.float64,
        ) * q

    def predict(self, state: KalmanState, dt: float) -> KalmanState:
        """
        Predict state to next time step.

        Prediction equations:
            x_pred = F * x
            P_pred = F * P * F^T + Q

        Args:
            state: Current state
            dt: Time step (seconds)

        Returns:
            Predicted state
        """
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        F = self._get_transition_matrix(dt)
        Q = self._get_process_noise(dt)

        # State prediction
        x_pred = F @ state.x

        # Covariance prediction
        P_pred = F @ state.P @ F.T + Q

        return KalmanState(x=x_pred, P=P_pred)

    def update(
        self,
        state: KalmanState,
        measurement: Tuple[float, float],
        measurement_covariance: Optional[np.ndarray] = None,
    ) -> KalmanState:
        """
        Update state with measurement.

        ``measurement_covariance`` is the 2 x 2 covariance of this measurement;
        without it the filter's own isotropic R is used.

        Update equations:
            y = z - H * x          (innovation)
            S = H * P * H^T + R    (innovation covariance)
            K = P * H^T * S^-1     (Kalman gain)
            x_new = x + K * y
            P_new = (I - K * H) * P

        Args:
            state: Predicted state
            measurement: Position measurement (x, y) in meters

        Returns:
            Updated state
        """
        z = np.array(measurement, dtype=np.float64)
        R = self.R if measurement_covariance is None else np.asarray(measurement_covariance)

        # Innovation (measurement residual)
        y = z - self.H @ state.x

        # Innovation covariance
        S = self.H @ state.P @ self.H.T + R

        # Kalman gain
        K = np.linalg.solve(S, self.H @ state.P).T

        # State update
        x_new = state.x + K @ y

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(4) - K @ self.H
        P_new = I_KH @ state.P @ I_KH.T + K @ R @ K.T

        return KalmanState(x=x_new, P=0.5 * (P_new + P_new.T))

    def get_position(self, state: KalmanState) -> Tuple[float, float]:
        """Extract position from state."""
        return (state.x[0], state.x[1])

    def get_velocity(self, state: KalmanState) -> Tuple[float, float]:
        """Extract velocity from state."""
        return (state.x[2], state.x[3])

    def get_speed(self, state: KalmanState) -> float:
        """Calculate speed from state."""
        return np.sqrt(state.x[2] ** 2 + state.x[3] ** 2)

    def get_heading(self, state: KalmanState) -> float:
        """Heading angle in radians, clockwise from North (ENU frame)."""
        return float(np.arctan2(state.x[2], state.x[3]))
