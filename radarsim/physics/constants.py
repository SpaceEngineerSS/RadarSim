"""
Physical constants, SI units. Every module takes them from here.

c, k and h are exact by the 2019 definition of the SI; the reference
atmosphere is that of ITU-R P.676 and the Earth radius the mean radius.
"""

from typing import Final

# Fundamental constants (exact in the SI since 2019)

SPEED_OF_LIGHT: Final[float] = 299_792_458.0
"""Speed of light in vacuum [m/s] - Exact SI definition"""

BOLTZMANN_CONSTANT: Final[float] = 1.380649e-23
"""Boltzmann constant [J/K] - Exact SI definition (2019 redefinition)"""

PLANCK_CONSTANT: Final[float] = 6.62607015e-34
"""Planck constant [J·s] - Exact SI definition"""

# Reference atmosphere

STANDARD_TEMPERATURE: Final[float] = 290.0
"""Standard reference temperature [K] - IEEE noise figure reference"""

STANDARD_PRESSURE: Final[float] = 1013.25
"""Standard sea-level atmospheric pressure [hPa]"""

STANDARD_WATER_VAPOR_DENSITY: Final[float] = 7.5
"""Standard water vapor density [g/m³] - ITU-R P.676"""

# Earth parameters

EARTH_RADIUS: Final[float] = 6_371_000.0
"""Mean Earth radius [m] - WGS84 mean radius"""

EARTH_RADIUS_EFFECTIVE: Final[float] = EARTH_RADIUS * (4.0 / 3.0)
"""Effective Earth radius for 4/3 Earth model [m] - Standard radar refraction"""
