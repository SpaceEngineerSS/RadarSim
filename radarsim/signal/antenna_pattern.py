"""
One-way power patterns of the antenna, normalised to the beam axis.

Three shapes, each scaled so that the gain is one half at half the 3 dB
beamwidth:

    gaussian  exp(-4 ln2 (theta / theta_3)^2), with a floor at the sidelobe
              level. The main lobe of most apertures down to about -10 dB.
    uniform   sinc^2 of a uniformly illuminated line aperture; first sidelobe
              at -13.26 dB.
    taylor    Taylor n-bar line source: the first n-bar - 1 sidelobes sit at the
              design level and the rest fall off like those of the uniform
              aperture.

References:
    Taylor, T.T., "Design of Line-Source Antennas for Narrow Beamwidth and Low
        Side Lobes", IRE Trans. Antennas and Propagation, Vol. AP-3, 1955
    Balanis, C.A., "Antenna Theory", 4th Ed., 2016, Ch. 7
    Skolnik, M.I., "Introduction to Radar Systems", 3rd Ed., 2001, Ch. 9
"""

import functools
from typing import Tuple, Union

import numpy as np
from scipy import optimize

PATTERN_KINDS = ("gaussian", "uniform", "taylor")

ArrayLike = Union[float, np.ndarray]


def taylor_zeros(sidelobe_level_db: float, nbar: int) -> Tuple[np.ndarray, float]:
    """
    Zeros u_1 .. u_(nbar-1) of the Taylor n-bar pattern and the dilation sigma.

        A = arccosh(R) / pi,  R = 10^(|SLL| / 20)
        sigma = nbar / sqrt(A^2 + (nbar - 1/2)^2)
        u_n = sigma sqrt(A^2 + (n - 1/2)^2)

    with u = (L / lambda) sin(theta) (Taylor 1955).
    """
    if sidelobe_level_db >= 0.0:
        raise ValueError("sidelobe_level_db must be negative")
    if nbar < 2:
        raise ValueError("nbar must be at least 2")
    ratio = 10.0 ** (-sidelobe_level_db / 20.0)
    a = np.arccosh(ratio) / np.pi
    sigma = nbar / np.sqrt(a**2 + (nbar - 0.5) ** 2)
    n = np.arange(1, nbar)
    return sigma * np.sqrt(a**2 + (n - 0.5) ** 2), float(sigma)


def taylor_voltage(u: ArrayLike, sidelobe_level_db: float, nbar: int) -> np.ndarray:
    """
    Field pattern of the Taylor n-bar line source at u = (L / lambda) sin(theta):

        F(u) = sinc(u) prod_{n=1}^{nbar-1} (1 - u^2 / u_n^2) / (1 - u^2 / n^2)

    The removable singularities at integer u are filled with their limits.
    """
    u = np.atleast_1d(np.asarray(u, dtype=float))
    zeros, _ = taylor_zeros(sidelobe_level_db, nbar)
    n = np.arange(1, nbar)
    result = np.empty_like(u)
    integer = np.isclose(np.abs(u), np.rint(np.abs(u))) & (np.abs(u) >= 0.5) & (np.abs(u) < nbar - 0.5)
    regular = ~integer
    ur = u[regular]
    result[regular] = np.sinc(ur) * np.prod(
        (1.0 - ur[:, None] ** 2 / zeros[None, :] ** 2) / (1.0 - ur[:, None] ** 2 / n[None, :] ** 2),
        axis=1,
    )
    for index in np.nonzero(integer)[0]:
        m = int(round(abs(u[index])))
        others = n[n != m]
        # sinc(u) / (1 - u^2/m^2) -> (-1)^(m+1) / 2 as u -> m.
        result[index] = (
            (-1.0) ** (m + 1)
            / 2.0
            * np.prod(1.0 - m**2 / zeros**2)
            / np.prod(1.0 - m**2 / others.astype(float) ** 2)
        )
    return result


@functools.lru_cache(maxsize=64)
def _half_power_u(kind: str, sidelobe_level_db: float, nbar: int) -> float:
    """u at which the power pattern is one half."""
    if kind == "uniform":
        return float(optimize.brentq(lambda u: np.sinc(u) ** 2 - 0.5, 0.1, 0.9))
    return float(
        optimize.brentq(
            lambda u: taylor_voltage(u, sidelobe_level_db, nbar)[0] ** 2 - 0.5, 0.05, 1.5
        )
    )


class AntennaPattern:
    """
    One-way power pattern in one plane.

    Args:
        beamwidth_deg: 3 dB beamwidth [deg]
        sll_db: Sidelobe level [dB], negative. The floor of the Gaussian shape
            and the design level of the Taylor distribution
        kind: "gaussian", "uniform" or "taylor"
        nbar: Number of near-in sidelobes held at the design level (Taylor)
    """

    def __init__(
        self, beamwidth_deg: float = 2.0, sll_db: float = -30.0, kind: str = "gaussian", nbar: int = 4
    ):
        if beamwidth_deg <= 0.0:
            raise ValueError("beamwidth_deg must be positive")
        if sll_db >= 0.0:
            raise ValueError("sll_db must be negative")
        if kind not in PATTERN_KINDS:
            raise ValueError(f"kind must be one of {PATTERN_KINDS}")
        self.beamwidth_deg = float(beamwidth_deg)
        self.beamwidth_rad = float(np.radians(beamwidth_deg))
        self.sll_db = float(sll_db)
        self.kind = kind
        self.nbar = int(nbar)
        self.k_gaussian = 4.0 * np.log(2.0) / self.beamwidth_rad**2

    def _u(self, theta_rad: ArrayLike, kind: str) -> np.ndarray:
        """Aperture variable u = (L / lambda) sin(theta) for the stated beamwidth."""
        half_power = _half_power_u(kind, self.sll_db, self.nbar)
        theta = np.clip(np.abs(np.asarray(theta_rad, dtype=float)), 0.0, np.pi / 2.0)
        return half_power * np.sin(theta) / np.sin(self.beamwidth_rad / 2.0)

    def gaussian_pattern(self, theta_rad: ArrayLike) -> ArrayLike:
        """exp(-4 ln2 (theta / theta_3)^2), without a sidelobe floor."""
        return _scalar(np.exp(-self.k_gaussian * np.asarray(theta_rad, dtype=float) ** 2), theta_rad)

    def sinc_pattern(self, theta_rad: ArrayLike) -> ArrayLike:
        """sinc^2 pattern of the uniformly illuminated aperture."""
        return _scalar(np.sinc(self._u(theta_rad, "uniform")) ** 2, theta_rad)

    def taylor_pattern(self, theta_rad: ArrayLike) -> ArrayLike:
        """Power pattern of the Taylor n-bar line source."""
        u = self._u(theta_rad, "taylor")
        return _scalar(taylor_voltage(u, self.sll_db, self.nbar).reshape(np.shape(u)) ** 2, theta_rad)

    def gain(self, theta_rad: ArrayLike) -> ArrayLike:
        """One-way power gain at ``theta_rad`` off the axis for this pattern's kind."""
        if self.kind == "uniform":
            return self.sinc_pattern(theta_rad)
        if self.kind == "taylor":
            return self.taylor_pattern(theta_rad)
        floor = 10.0 ** (self.sll_db / 10.0)
        return _scalar(
            np.maximum(np.exp(-self.k_gaussian * np.asarray(theta_rad, dtype=float) ** 2), floor),
            theta_rad,
        )

    def two_way_gain_db(self, theta_az_rad: float, theta_el_rad: float) -> float:
        """Two-way gain of a circular beam at the combined off-axis angle [dB]."""
        one_way = max(float(self.gain(float(np.hypot(theta_az_rad, theta_el_rad)))), 1e-15)
        return float(20.0 * np.log10(one_way))


def _scalar(value: np.ndarray, like: ArrayLike) -> ArrayLike:
    return float(value) if np.isscalar(like) else value
