"""
Interacting multiple model filter: constant velocity and coordinated turn.

A single constant-velocity filter must choose its process noise for the worst
manoeuvre and then carries that uncertainty on every straight leg. The IMM runs
a quiet constant-velocity model beside a turn model that estimates the turn
rate, and weights them by how well each explains the plots.

State of both models: [x, y, vx, vy, omega], omega the turn rate about the
vertical, positive from East towards North. The constant-velocity model keeps
omega at zero.

References:
    Blom, H.A.P. & Bar-Shalom, Y., "The Interacting Multiple Model Algorithm
        for Systems with Markovian Switching Coefficients", IEEE Trans.
        Automatic Control, Vol. 33, No. 8, 1988
    Bar-Shalom, Y., Li, X.R. & Kirubarajan, T., "Estimation with Applications
        to Tracking and Navigation", 2001, Secs. 11.6-11.7
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

CV, CT = 0, 1
POSITION = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])


@dataclass
class IMMState:
    """Model-conditioned estimates, their probabilities and the combined estimate."""

    states: np.ndarray  # (2, 5)
    covariances: np.ndarray  # (2, 5, 5)
    probabilities: np.ndarray  # (2,)

    def _combined(self) -> Tuple[np.ndarray, np.ndarray]:
        mean = self.probabilities @ self.states
        covariance = np.zeros((5, 5))
        for weight, state, model_covariance in zip(self.probabilities, self.states, self.covariances):
            spread = (state - mean)[:, None]
            covariance += weight * (model_covariance + spread @ spread.T)
        return mean, covariance

    @property
    def x(self) -> np.ndarray:
        """Combined [x, y, vx, vy]."""
        return self._combined()[0][:4]

    @property
    def P(self) -> np.ndarray:
        """Covariance of the combined [x, y, vx, vy]."""
        return self._combined()[1][:4, :4]

    @property
    def turn_rate_rad_s(self) -> float:
        return float(self._combined()[0][4])

    @property
    def turn_probability(self) -> float:
        return float(self.probabilities[CT])


def coordinated_turn(state: np.ndarray, dt: float) -> np.ndarray:
    """Advance [x, y, vx, vy, omega] along a circular arc of constant speed."""
    x, y, vx, vy, omega = state
    angle = omega * dt
    if abs(angle) < 1e-9:
        return np.array([x + vx * dt, y + vy * dt, vx, vy, omega])
    sine, cosine = np.sin(angle), np.cos(angle)
    return np.array(
        [
            x + (sine * vx - (1.0 - cosine) * vy) / omega,
            y + ((1.0 - cosine) * vx + sine * vy) / omega,
            cosine * vx - sine * vy,
            sine * vx + cosine * vy,
            omega,
        ]
    )


def coordinated_turn_jacobian(state: np.ndarray, dt: float) -> np.ndarray:
    """d(coordinated_turn)/d(state). The omega column is taken by central difference."""
    _, _, _, _, omega = state
    angle = omega * dt
    jacobian = np.eye(5)
    if abs(angle) < 1e-9:
        jacobian[0, 2] = jacobian[1, 3] = dt
    else:
        sine, cosine = np.sin(angle), np.cos(angle)
        jacobian[0, 2], jacobian[0, 3] = sine / omega, -(1.0 - cosine) / omega
        jacobian[1, 2], jacobian[1, 3] = (1.0 - cosine) / omega, sine / omega
        jacobian[2, 2], jacobian[2, 3] = cosine, -sine
        jacobian[3, 2], jacobian[3, 3] = sine, cosine
    step = 1e-6
    ahead, behind = state.copy(), state.copy()
    ahead[4] += step
    behind[4] -= step
    jacobian[:4, 4] = (coordinated_turn(ahead, dt) - coordinated_turn(behind, dt))[:4] / (2.0 * step)
    return jacobian


class IMMFilter:
    """
    Two-model IMM on position plots.

    Args:
        cv_process_noise: Acceleration noise of the constant-velocity model [m/s^2]
        ct_process_noise: Acceleration noise of the turn model [m/s^2]
        turn_rate_noise: Random walk of the turn rate [rad/s per sqrt(s)]
        turn_rate_prior: 1-sigma turn rate assumed when a turn may have begun [rad/s]
        cv_sojourn_s, ct_sojourn_s: Mean time spent in each mode. The mode
            switches as a continuous-time Markov chain, so the result does not
            depend on how the time between plots is split into steps
    """

    def __init__(
        self,
        cv_process_noise: float = 1.0,
        ct_process_noise: float = 5.0,
        turn_rate_noise: float = np.radians(1.0),
        turn_rate_prior: float = np.radians(6.0),
        cv_sojourn_s: float = 120.0,
        ct_sojourn_s: float = 30.0,
    ) -> None:
        if min(cv_process_noise, ct_process_noise, turn_rate_noise, turn_rate_prior) < 0.0:
            raise ValueError("noise parameters cannot be negative")
        if cv_sojourn_s <= 0.0 or ct_sojourn_s <= 0.0:
            raise ValueError("sojourn times must be positive")
        self.cv_process_noise = cv_process_noise
        self.ct_process_noise = ct_process_noise
        self.turn_rate_noise = turn_rate_noise
        self.turn_rate_prior = turn_rate_prior
        self.cv_sojourn_s = cv_sojourn_s
        self.ct_sojourn_s = ct_sojourn_s

    # ------------------------------------------------------------ set-up

    def initialize(self, mean: np.ndarray, covariance: np.ndarray) -> IMMState:
        """Start both models from a four-state estimate [x, y, vx, vy]."""
        state = np.append(np.asarray(mean, dtype=float), 0.0)
        full = np.zeros((5, 5))
        full[:4, :4] = covariance
        full[4, 4] = self.turn_rate_prior**2
        stationary = self.ct_sojourn_s / (self.cv_sojourn_s + self.ct_sojourn_s)
        return IMMState(
            states=np.array([state, state]),
            covariances=np.array([full, full]),
            probabilities=np.array([1.0 - stationary, stationary]),
        )

    def transition_matrix(self, dt: float) -> np.ndarray:
        """Mode transition probabilities over ``dt`` (rows: from, columns: to)."""
        leave_cv, leave_ct = 1.0 / self.cv_sojourn_s, 1.0 / self.ct_sojourn_s
        total = leave_cv + leave_ct
        moved = 1.0 - np.exp(-total * dt)
        to_ct, to_cv = leave_cv / total * moved, leave_ct / total * moved
        return np.array([[1.0 - to_ct, to_ct], [to_cv, 1.0 - to_cv]])

    def _process_noise(self, dt: float, acceleration_noise: float, turn_noise: float) -> np.ndarray:
        q = acceleration_noise**2
        noise = np.zeros((5, 5))
        for position, velocity in ((0, 2), (1, 3)):
            noise[position, position] = q * dt**3 / 3.0
            noise[position, velocity] = noise[velocity, position] = q * dt**2 / 2.0
            noise[velocity, velocity] = q * dt
        noise[4, 4] = turn_noise**2 * dt
        return noise

    # ------------------------------------------------------------- cycle

    def predict(self, state: IMMState, dt: float) -> IMMState:
        """Mix the model estimates for the mode changes over ``dt`` and predict each."""
        transition = self.transition_matrix(dt)
        predicted_probabilities = state.probabilities @ transition
        states = np.empty((2, 5))
        covariances = np.empty((2, 5, 5))
        for target in (CV, CT):
            weights = transition[:, target] * state.probabilities / max(predicted_probabilities[target], 1e-300)
            mixed = weights @ state.states
            mixed_covariance = np.zeros((5, 5))
            for weight, model_state, model_covariance in zip(weights, state.states, state.covariances):
                spread = (model_state - mixed)[:, None]
                mixed_covariance += weight * (model_covariance + spread @ spread.T)
            if target == CV:
                mixed[4] = 0.0
                jacobian = np.eye(5)
                jacobian[0, 2] = jacobian[1, 3] = dt
                jacobian[4, 4] = 0.0
                states[CV] = np.array(
                    [mixed[0] + mixed[2] * dt, mixed[1] + mixed[3] * dt, mixed[2], mixed[3], 0.0]
                )
                covariances[CV] = jacobian @ mixed_covariance @ jacobian.T + self._process_noise(
                    dt, self.cv_process_noise, 0.0
                )
                # The straight-line model holds no opinion on the turn rate; it
                # keeps the prior so that mixing into the turn model starts wide.
                covariances[CV][4, :] = covariances[CV][:, 4] = 0.0
                covariances[CV][4, 4] = self.turn_rate_prior**2
            else:
                jacobian = coordinated_turn_jacobian(mixed, dt)
                states[CT] = coordinated_turn(mixed, dt)
                covariances[CT] = jacobian @ mixed_covariance @ jacobian.T + self._process_noise(
                    dt, self.ct_process_noise, self.turn_rate_noise
                )
        return IMMState(states, covariances, predicted_probabilities)

    def innovation(
        self, state: IMMState, position: np.ndarray, measurement_covariance: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Innovation and its covariance for the combined estimate."""
        return np.asarray(position, dtype=float) - state.x[:2], state.P[:2, :2] + measurement_covariance

    def update(
        self, state: IMMState, position: np.ndarray, measurement_covariance: np.ndarray
    ) -> IMMState:
        """Update both models with a position plot and reweight them by its likelihood."""
        z = np.asarray(position, dtype=float)
        states = np.empty((2, 5))
        covariances = np.empty((2, 5, 5))
        likelihoods = np.empty(2)
        for model in (CV, CT):
            prior, prior_covariance = state.states[model], state.covariances[model]
            residual = z - prior[:2]
            innovation_covariance = prior_covariance[:2, :2] + measurement_covariance
            gain = np.linalg.solve(innovation_covariance, POSITION @ prior_covariance).T
            states[model] = prior + gain @ residual
            joseph = np.eye(5) - gain @ POSITION
            updated = joseph @ prior_covariance @ joseph.T + gain @ measurement_covariance @ gain.T
            covariances[model] = 0.5 * (updated + updated.T)
            likelihoods[model] = np.exp(
                -0.5 * residual @ np.linalg.solve(innovation_covariance, residual)
            ) / (2.0 * np.pi * np.sqrt(np.linalg.det(innovation_covariance)))
        states[CV][4] = 0.0
        covariances[CV][4, :] = covariances[CV][:, 4] = 0.0
        covariances[CV][4, 4] = self.turn_rate_prior**2
        weighted = likelihoods * state.probabilities
        total = weighted.sum()
        probabilities = weighted / total if total > 0.0 else state.probabilities.copy()
        return IMMState(states, covariances, probabilities)
