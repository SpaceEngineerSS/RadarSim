# Validation

The test suite has more than 800 tests and runs on every push, on Linux for
every supported Python version and on Windows and macOS. A model is not
compared with its own earlier output but with something that does not share its
code: a closed form, a published value, a hand calculation, or a simulation at
the level of single pulses.

```bash
pip install -e ".[gui,dev]"
pytest                              # several minutes
pytest -m "not slow"                # the quick part
```

Coverage of the core package (everything but the interface) is measured in CI
and may not fall below 85 %.

## What is checked against what

| Area | Reference used by the tests |
|---|---|
| Radar equation | two cases worked by hand: received power 4.529·10⁻¹² W, SNR 17.26 dB to 0.01 dB |
| Noise | \(kT_sB\) with \(T_s = T_a + T_0(F-1)\), hand-computed for a cold antenna |
| Pd, steady target | the tail of the Rice density, integrated numerically |
| Pd, Swerling 1–4, one pulse | the closed forms, and the average of the steady-target Pd over the RCS density |
| Pd, N pulses | incomplete gamma function (Swerling 2); numerical quadrature over the RCS density (1 and 3); pulse-level Monte Carlo of a square-law detector, 200 000 looks |
| Required SNR | Pd 0.9 at Pfa 10⁻⁶ for the five cases, against the textbook values |
| Albersheim | inverse of the exact Pd within its stated accuracy |
| Binary integration | pulse-level Monte Carlo; design false-alarm rate of the first threshold |
| CFAR multipliers (CA, GO, SO, OS) | false-alarm rate measured on exponential noise |
| CFAR loss | exact CA expression; ordering SO > OS > GO > CA |
| Hits per dwell, beam-shape loss | hand calculation; Blake's 1.6 dB; numerical mean of the two-way pattern |
| Range ambiguity, eclipsing | \(c/2f_p\), folded range, received fraction of the pulse |
| MTI | nulls and peaks of the canceller, unit noise gain, staggered PRF filling the first blind speed |
| Phase codes | tabulated Barker chips, 1/13 sidelobes, zero periodic sidelobes of the Frank code, Doppler loss as the zero-delay cut of the ambiguity function |
| Antenna patterns | half power at half the beamwidth; −13.3 dB first sidelobe of the uniform aperture; Taylor sidelobes at the design level |
| ITU-R P.676-13 | the ITU validation workbook, 12 significant digits |
| Slant-path absorption | independent integration, and the zenith values of P.676 |
| ITU-R P.838-3 | published coefficients |
| Horizon | 4.12 (√h₁ + √h₂) km |
| Multipath | flat-Earth image solution at short range, law of reflection on the sphere, lobe and null angles over a perfect reflector, phase reversal at horizontal polarisation and the pseudo-Brewster minimum at vertical |
| Sea clutter | reference values of the NRL model |
| Clutter false alarms | Rayleigh clutter leaves the design rate unchanged; K and Weibull tails against sampling |
| RCS | Mie series against the Rayleigh law, the first resonance and the optical limit |
| Jamming | scaling of J/S with range and bandwidth; \(S/J\) at the burn-through range |
| Receiver limiter | closed form for complex Gaussian input |
| Converted measurements | unbiased, and errors normalised by the covariance average 2, over 200 000 draws |
| Filters | NEES inside its χ² bounds on a straight course for the Kalman, extended and IMM filters |
| IMM | a coordinated turn closes a circle; mode switching independent of step size; holds a turn that a quiet Kalman filter loses |
| Association | M-of-N confirmation; PDA against nearest neighbour in clutter |
| OSPA | the metric's axioms, by property-based testing |
| Covariance intersection | consistent for any correlation between its inputs |
| Triangulation | exact for exact bearings; covariance against sampling; ghosts with two radars and two jammers |
| SAR, ISAR | widths of the point response against \(c/2B\), \(L/2\) and \(\lambda/2\Delta\theta\); position of the peak; displacement of a moving point |
| Kinematics | constant velocity, constant acceleration, exact coordinated turn, waypoint routes |
| Geometry | round trips of the coordinate conversions, by property-based testing |
| Determinism | the same seed gives the same run, from Python, the command line and after a reset |
| Scenarios | every built-in scenario has no unknown keys, survives export and reload, and does what its description says |
| Interface | every scenario loads with its values intact, every scope renders, settings reach the engine, editing with undo, recording and replay; the Turkish catalogue is complete |
| Documentation | the Python examples run and quoted console output is what the program prints |

`tests/test_known_defects.py` and `tests/test_v5_fixes.py` keep one test for
each defect fixed in 4.0 and 5.0, so that none comes back unnoticed.

## What is not validated

The tests show that the equations are implemented as written and that the
statistics come out as the theory says. They do not show that a given radar
behaves this way: nothing here has been compared with measurements of real
equipment. The land clutter reflectivities are nominal values per terrain
class, the K-distribution shape is an empirical fit made at one band, and the
target layouts of the imaging window are drawings. The
[limitations page](limitations.md) lists what is left out.

## Figures

The probability of detection for the five Swerling cases at \(P_{fa} = 10^{-6}\),
one pulse:

![Pd against SNR](assets/figures/pd_vs_snr.png)

The coverage curve of the `basic_tracking` radar for a 1 m² target, with the
share of 400 independent looks per range that detected and their 95 % Wilson
intervals:

![Coverage and Monte Carlo](assets/figures/coverage.png)

A range–Doppler map from the coherent processor: three targets, LFM pulse
compression, a Hamming-windowed 64-point Doppler transform. Closing targets
appear at negative radial velocity.

![Range-Doppler map](assets/figures/range_doppler.png)

The figures and the screenshots of this documentation are made by

```bash
python tools/make_figures.py          # docs/assets/figures
python tools/capture_screenshots.py   # docs/assets/screens
python tools/capture_demo.py          # the animation of the README
```
