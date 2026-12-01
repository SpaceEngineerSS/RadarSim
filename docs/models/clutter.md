# Clutter and MTI

Code: `radarsim/physics/clutter.py`, `dwell.py`, `radarsim/simulation/engine.py`.

Clutter is on with `simulation.enable_clutter: true`.

## Surface reflectivity

| Surface | Model | Domain |
|---|---|---|
| land (`rural`, `urban`, `forest`, …) | constant γ: \(\sigma^0 = \gamma \sin\psi\) | any grazing angle |
| bare soil (`ground_surface.model: oh1992`) | Oh, Sarabandi & Ulaby (1992) | 1–10 GHz, 10–70° incidence, \(0.1 \le ks \le 6\) |
| sea | NRL model of Gregers-Hansen & Mital (2012), HH and VV | 0.5–35 GHz, sea state 0–6, 0.1–60° grazing |

The γ of a terrain name is a nominal value (−5 dB urban, −12 dB suburban, −15 dB
forest, −20 dB rural, −8 dB mountain, −30 dB desert), not a site calibration:
give `ground_surface.gamma_db` from measured clutter when the number matters.

Outside the incidence range of the Oh model, which is where a ground radar looking
at a distant target is, the engine uses constant γ instead of extrapolating. Outside
the frequency range of the sea model there is no sea reflectivity to use: the look
goes ahead without it and the event log says so. Polarisation tilt mixes the HH and
VV values. Clutter sectors in a scenario change the surface class and add an offset
for regions of azimuth and range; the first sector that contains a cell wins.

The grazing angle is that of the spherical Earth,
\(\sin\psi = h/R + h^2/(2aR) - R/(2a)\), and beyond the horizon of the antenna
there is no surface clutter.

## Clutter in the target's cell

At low grazing angles the surface that shares the target's range cell is a strip
as wide as the beam and as deep as the compressed pulse,

\[
A_c = R\,\theta_{az} \cdot \frac{c\tau_c}{2}\sec\psi ,
\]

and at steep angles the beam's elliptical footprint when that is the smaller of
the two. The patch lies at depression angle \(-\psi\). An antenna with stacked
beams has a beam on the target at elevation \(\varepsilon_t\), which sees the patch
through the two-way elevation pattern

\[
g(\Delta) = \max\!\big\{e^{-4\ln 2\,\Delta^2/\theta_{el}^2},\;10^{SLL/10}\big\}^2,
\qquad \Delta = \varepsilon_t + \psi ,
\]

and a pencil or cosecant-squared beam sees it through its own fixed pattern. The
clutter cross-section is \(\sigma_c = \sigma^0 A_c\, g\). A low flyer competes with
the full main-beam clutter; an aircraft several beamwidths up sees it only through
the sidelobes.

With a range-ambiguous PRF the echo is folded to its apparent range and competes
with the clutter there, which is much closer and much stronger. That is why a
medium-PRF radar is clutter-limited at ranges where a low-PRF radar is not.

How the clutter term enters the SINR, and why it is weighted by the integration
gain it does not get, is on the [detection page](detection.md#integration).

## MTI

A canceller of \(n\) delays (`simulation.mti.order`, 1 or 2) subtracts successive
pulses. Its power response, normalised so that white noise passes with unit gain,
is

\[
H(v) = \frac{\left[2\sin\!\left(\pi\,\dfrac{2v/\lambda}{f_p}\right)\right]^{2n}}{\binom{2n}{n}} .
\]

It is zero for an echo that does not move and again at the blind speeds
\(v_k = k\,\lambda f_p/2\): 50 m/s at S band and 1 kHz. Between them a target
gains up to 3 dB (one delay) or 4.3 dB (two). The velocity that counts is the
target's radial velocity over the ground, also for a moving radar: the mean Doppler
of the clutter is taken to be removed. `radar.prf_stagger` lists the repetition
intervals of a staggered PRF relative to their mean; the response is then averaged
over the intervals, which fills the nulls.

Against clutter with a Gaussian spectrum of width \(\sigma_f = 2\sigma_v/\lambda\)
the improvement factor is

\[
I_1 = 2\left(\frac{f_p}{2\pi\sigma_f}\right)^2, \qquad
I_2 = 2\left(\frac{f_p}{2\pi\sigma_f}\right)^4, \qquad
\frac1I = \frac1{I_n} + \frac1{I_s},
\]

limited by the stability of the system, \(I_s\) = 50 dB. The velocity spread
\(\sigma_v\) defaults to 0.25 m/s over land and 1 m/s over sea (Nathanson) and can
be set per scenario. A moving radar widens the spectrum: scatterers across the beam
have different radial velocities, which adds
\(0.30\,v\,\theta_{az}\,|\sin\alpha|\) in quadrature, with \(\alpha\) the angle
between the beam and the velocity.

| \(f_p\) | λ | \(\sigma_v\) | one delay | two delays |
|---|---|---|---|---|
| 1 kHz | 10 cm | 0.25 m/s | 33 dB | 50 dB |
| 1 kHz | 10 cm | 1 m/s | 21 dB | 39 dB |
| 2 kHz | 3 cm | 1 m/s | 17 dB | 30 dB |

Rain moves with the wind, so the canceller is taken to pass rain clutter with unit
gain.

## Clutter false alarms

The mean clutter power says nothing about how often clutter crosses a threshold.
Land clutter seen at low angles and sea clutter in a small cell are spiky: most
cells hold little, a few hold a great deal. With `simulation.clutter_alarms: true`
the engine computes for the range cells along the beam the probability that clutter
plus noise crosses a threshold set for the design \(P_{fa}\) in Gaussian
interference of the same mean power, and draws plots from it.

The clutter echo is taken to keep its value over the dwell. For clutter of
intensity \(p\) times its mean and clutter-to-noise ratio \(c\), the sum of \(N\)
square-law pulses is non-central χ² with \(2N\) degrees of freedom and
non-centrality \(2Ncp\); the crossing probability is its survival function averaged
over \(p\). The intensity is

- Weibull over land, with the shape of the amplitude from
  `environment.clutter.weibull_shape` (2 is Rayleigh; measured land clutter at low
  angles lies well below);
- K-distributed over sea: a gamma-distributed texture with shape \(\nu\) under
  exponential speckle. \(\nu\) comes from `clutter.k_shape` or from the empirical
  fit of Ward, Tough & Watts, \(\log_{10}\nu = \tfrac23\log_{10}\psi^\circ +
  \tfrac58\log_{10}A_c - k\), with \(A_c\) the cross-range width of the cell in
  metres and \(k\) = 1.39 (VV) or 2.09 (HH).

For one pulse and a threshold designed for \(10^{-6}\):

| Clutter | C/N = 0 dB | 10 dB | 20 dB |
|---|---|---|---|
| Rayleigh (Weibull 2) | 10⁻⁶ | 10⁻⁶ | 10⁻⁶ |
| Weibull 1 | 1·10⁻³ | 4·10⁻³ | 5·10⁻³ |
| K, ν = 10 | 5·10⁻⁶ | 3·10⁻⁵ | 3·10⁻⁵ |
| K, ν = 1 | 3·10⁻⁴ | 2·10⁻³ | 2·10⁻³ |

Off (the default), the threshold is taken to hold its design rate in clutter. The
samplers `ground_clutter_weibull` and `sea_clutter_k_distribution` draw clutter
cross-sections with these statistics for work outside the engine.

## Limits

- The detection decision treats clutter as Gaussian with its mean power; the tails
  enter through the false alarms only, not through the Pd of a target in spiky
  clutter.
- One patch per target cell. Clutter folded in from other range trips is not added
  to it.
- No clutter map and no adaptive canceller; the MTI is a fixed canceller, and
  Doppler filtering exists in the range–Doppler view only.
- The K-shape fit was made at I band with 4.2 m range resolution and grazing
  angles of 0.1° to 10°; elsewhere give `k_shape`.
