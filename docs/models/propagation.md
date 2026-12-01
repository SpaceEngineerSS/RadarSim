# Propagation and terrain

Code: `radarsim/physics/propagation.py`, `atmospheric.py`, `rain.py`, `terrain.py`.

Geometry uses the effective Earth radius \(a = k R_E\) with \(k = 4/3\), the
standard atmosphere's refraction folded into a straight ray over a larger Earth.

## Horizon

A radar at height \(h_r\) sees a target at height \(h_t\) out to the ground range

\[
d = \sqrt{2 a h_r} + \sqrt{2 a h_t},
\]

4.12 km times \(\sqrt{h_r} + \sqrt{h_t}\) with the heights in metres. Beyond it
the target is below the horizon: no echo, no jamming from it, and the event log
says when it comes up. This holds with or without terrain
(`simulation.earth_curvature: false` gives the flat Earth of 4.x).

## Gaseous absorption

The specific attenuation of oxygen and water vapour follows the line-by-line method
of ITU-R P.676-13 Annex 1, valid from 1 to 1000 GHz; the test suite reproduces the
ITU validation workbook to 12 significant digits. The Recommendation is written in
terms of the dry-air pressure \(p\); scenarios give the barometric pressure, and
the engine passes \(p = P - e\) with the water-vapour pressure
\(e = \rho T / 216.7\).

A radar beam climbs out of the dense air. The loss is therefore integrated along
the ray,

\[
L = 2\int_0^R \gamma\big(h(s)\big)\,ds,
\qquad h(s) = \sqrt{(a+h_0)^2 + s^2 + 2 s (a+h_0)\sin\varepsilon} - a,
\]

with temperature, pressure and vapour density at height \(h\) scaled from the
scenario's surface values by the profiles of the ITU-R P.835 mean annual global
reference atmosphere (6.5 K/km to 11 km, isothermal to 20 km, vapour scale height
2 km). A short horizontal path gives \(2\gamma R\); a path to a target at 10 km
altitude loses a fraction of that. Below 1 GHz absorption is negligible and is set
to zero.

## Rain

Specific attenuation \(\gamma_R = k R^{\alpha}\) uses the ITU-R P.838-3
coefficients for the radar's frequency and polarisation tilt. Rain fills the layer
below the rain height \(h_R = h_0 + 0.36\) km (ITU-R P.839-4, \(h_0 = 3\) km by
default), so the attenuated length is the part of the slant path below \(h_R\). A
target above the rain layer sees less attenuation and no rain clutter in its own
cell.

Rain also returns power: the volume reflectivity from the Marshall–Palmer relation
\(Z = 200 R^{1.6}\), \(\eta = \pi^5 |K|^2 Z / \lambda^4\), times a resolution cell
of \((\pi/4) R^2 \theta_{az}\theta_{el}\,c\tau_c/2\). The expression assumes drops
much smaller than the wavelength. Above 12 GHz the larger drops leave that regime
and it overestimates the echo; the event log notes this once per run.

## Multipath

Over a smooth surface the echo reaches the target directly and by reflection, and
the two interfere. With `simulation.multipath.enabled: true` the echo is scaled by
the fourth power of the pattern-propagation factor (Blake 1986)

\[
F = \left|\, 1 + \frac{f_r}{f_d}\, \rho\, D\, e^{-j 2\pi\delta/\lambda} \right| ,
\]

where

- the reflection point and the path difference \(\delta\) are solved on the
  spherical Earth, so the model holds down to the horizon;
- \(\rho\) is the Fresnel reflection coefficient of the surface for the radar's
  polarisation (sea water with its conductivity, or the ground's permittivity from
  `environment.ground_surface`) times the roughness factor of Ament,
  \(\exp[-2(2\pi\sigma_h\sin\psi/\lambda)^2]\). The rms height \(\sigma_h\) is a
  quarter of the significant wave height of the sea state, the ground's
  `rms_height_m`, or `multipath.rms_height_m`;
- \(D\) is the divergence factor of the curved surface (Kerr 1951);
- \(f_r/f_d\) is the antenna's field pattern toward the reflection point relative
  to that toward the target, so a narrow beam tilted up reflects less.

Over a perfect flat reflector the maxima lie at
\(\sin\theta_n = (2n-1)\lambda/(4h)\) and \(F^4\) swings between 16 (+12 dB) and
zero. A sea-skimming target sits in the first null: this is why low flyers are
found late, apart from the horizon.

Multipath is off by default. It changes detection ranges at low elevation by tens
of percent in both directions, and it is right only where the surface is flat over
the first Fresnel zone, which the sea is and rolling terrain is not.

## Terrain and line of sight

Terrain height is fractal noise of a few octaves (scale, octaves, persistence and
lacunarity are scenario keys) plus Gaussian peaks placed by hand. The same function
feeds the RHI profile, the 3-D view and the line-of-sight test.

Line of sight marches along the straight ray from radar to target in steps of at
most 250 m. Heights in a scenario are altitudes above the curved surface, so at
ground distance \(d_1\) from the radar and \(d_2\) from the target the ray must
clear

\[
h_{terrain}(x, y) + \frac{d_1 d_2}{2 a} ,
\]

the terrain plus the Earth bulge. A masked target returns nothing and cannot be
detected; the event log records when it becomes masked and when it reappears.

## Limits

- Standard refraction only: no ducting, no sub-refraction, no range-dependent
  atmosphere.
- No diffraction: a target behind a ridge or below the horizon is simply not seen.
  At VHF and UHF real radars see somewhat beyond both.
- Multipath is two rays over a smooth sphere. Terrain does not reflect, and there is
  no multipath on the jammer's path or in the angle measurement, where it matters
  most to a tracking radar.
- `environment` holds the values at the surface, also for an airborne radar. The
  air aloft is the reference atmosphere scaled from them, not a measured profile.
