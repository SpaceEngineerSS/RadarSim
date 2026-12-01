"""
Radar plots as the tracker sees them.

A radar measures range and angle; the tracker works in Cartesian coordinates.
``converted_measurement`` makes the change without bias and with the covariance
that goes with it, so that a plot at long range is known to be accurate along
the line of sight and much less so across it.

Reference:
    Mo, L., Song, X., Zhou, Y., Sun, Z.K. & Bar-Shalom, Y., "Unbiased Converted
        Measurements for Tracking", IEEE Trans. Aerospace and Electronic
        Systems, Vol. 34, No. 3, 1998
    Bar-Shalom, Y., Li, X.R. & Kirubarajan, T., "Estimation with Applications
        to Tracking and Navigation", 2001, Sec. 10.4
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


def converted_measurement(
    ground_range_m: float,
    azimuth_rad: float,
    range_sigma_m: float,
    azimuth_sigma_rad: float,
    sensor_xy: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float, np.ndarray]:
    """
    Unbiased conversion of (ground range, azimuth) to East/North.

    Azimuth is clockwise from North: East = rho sin(az), North = rho cos(az).
    With Gaussian errors, E[sin(az_m)] = lambda sin(az) and likewise for the
    cosine, lambda = exp(-sigma_az^2 / 2): the plain conversion falls short of
    the target, so the position is divided by lambda. The filter needs the
    covariance of the error given what was measured, not given the truth it
    does not know (Mo et al.), with lambda' = exp(-2 sigma_az^2):

        R_EE = (lambda^-2 - 2) rho^2 sin^2 + (rho^2 + sigma_r^2)(1 - lambda' cos 2az) / 2
        R_NN = (lambda^-2 - 2) rho^2 cos^2 + (rho^2 + sigma_r^2)(1 + lambda' cos 2az) / 2
        R_EN = (lambda^-2 - 2) rho^2 sin cos + (rho^2 + sigma_r^2) lambda' sin 2az / 2

    in the measured range and azimuth. For small angle errors this is the
    familiar ellipse of sigma_r along the line of sight and rho sigma_az across
    it. With 3 deg of angle error at 80 km the errors, normalised by this
    covariance, average 2.00 as they should; the covariance of the error about
    the true position, put at the measured one, gives 3.7 and the linearised
    ellipse 22.

    Returns:
        East [m], North [m] and the 2 x 2 covariance [m^2].
    """
    if ground_range_m < 0.0 or range_sigma_m < 0.0 or azimuth_sigma_rad < 0.0:
        raise ValueError("range and the measurement sigmas cannot be negative")
    shrink = np.exp(-0.5 * azimuth_sigma_rad**2)
    shrink_double = np.exp(-2.0 * azimuth_sigma_rad**2)
    sine, cosine = np.sin(azimuth_rad), np.cos(azimuth_rad)
    rho2 = ground_range_m**2
    a = (shrink**-2 - 2.0) * rho2
    b = 0.5 * (rho2 + range_sigma_m**2)
    cos_2az = cosine**2 - sine**2
    cross = (a + 2.0 * b * shrink_double) * sine * cosine
    covariance = np.array(
        [
            [a * sine**2 + b * (1.0 - shrink_double * cos_2az), cross],
            [cross, a * cosine**2 + b * (1.0 + shrink_double * cos_2az)],
        ]
    )
    east = sensor_xy[0] + ground_range_m * sine / shrink
    north = sensor_xy[1] + ground_range_m * cosine / shrink
    return float(east), float(north), covariance


@dataclass(frozen=True)
class Plot:
    """
    One detection handed to the tracker.

    ``x``, ``y`` and ``covariance`` are the Cartesian measurement every filter
    can use. The polar originals, when present, let the extended Kalman filter
    work on the measurement the radar actually made. ``altitude_m`` is present
    when the radar measures elevation.
    """

    x: float
    y: float
    covariance: np.ndarray = field(repr=False)
    ground_range_m: Optional[float] = None
    azimuth_rad: Optional[float] = None
    range_sigma_m: Optional[float] = None
    azimuth_sigma_rad: Optional[float] = None
    sensor_xy: Tuple[float, float] = (0.0, 0.0)
    altitude_m: Optional[float] = None
    altitude_sigma_m: Optional[float] = None
    source_id: Optional[int] = None  # what produced the plot; never used for tracking

    @property
    def position(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def has_polar(self) -> bool:
        return self.ground_range_m is not None and self.azimuth_rad is not None

    @classmethod
    def from_polar(
        cls,
        ground_range_m: float,
        azimuth_rad: float,
        range_sigma_m: float,
        azimuth_sigma_rad: float,
        sensor_xy: Tuple[float, float] = (0.0, 0.0),
        altitude_m: Optional[float] = None,
        altitude_sigma_m: Optional[float] = None,
        source_id: Optional[int] = None,
    ) -> "Plot":
        x, y, covariance = converted_measurement(
            ground_range_m, azimuth_rad, range_sigma_m, azimuth_sigma_rad, sensor_xy
        )
        return cls(
            x=x,
            y=y,
            covariance=covariance,
            ground_range_m=float(ground_range_m),
            azimuth_rad=float(azimuth_rad),
            range_sigma_m=float(range_sigma_m),
            azimuth_sigma_rad=float(azimuth_sigma_rad),
            sensor_xy=(float(sensor_xy[0]), float(sensor_xy[1])),
            altitude_m=altitude_m,
            altitude_sigma_m=altitude_sigma_m,
            source_id=source_id,
        )

    @classmethod
    def from_position(
        cls, position: Tuple[float, float], sigma_m: float, source_id: Optional[int] = None
    ) -> "Plot":
        """A plot known equally well in every direction."""
        return cls(
            x=float(position[0]),
            y=float(position[1]),
            covariance=np.eye(2) * sigma_m**2,
            source_id=source_id,
        )
