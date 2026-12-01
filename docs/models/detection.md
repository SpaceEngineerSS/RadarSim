# Detection

Code: `radarsim/simulation/engine.py` (`SimulationEngine.evaluate_look`),
`radarsim/physics/radar_equation.py`, `dwell.py`, `metrics.py`.

## When a target is looked at

A rotating antenna illuminates a target only while its beam passes over it. The
engine records, for every step, the azimuth interval the beam centre swept and gives
a target one detection opportunity, a *look*, in the step in which the beam crosses
its azimuth. A circular scan looks at each target once per revolution, a sector
raster twice per cycle, and a staring antenna on every dwell while the target is in
the main lobe.

One look stands for the whole dwell: all the pulses the radar integrates while the
beam is on the target. Everything below is evaluated once per look, and
`DetectionResult` keeps every term, so a look can be audited
(`radarsim --headless … --out looks.csv`).

## The dwell

**Pulses.** A beam of width \(\theta_{az}\) turning at \(\omega\) puts

\[
n = \frac{\theta_{az}\, f_p}{\omega}
\]

pulses on a point (1.5° at 12 rpm and 1 kHz: 20). `pulses_integrated` is what the
processor is set to use; the engine never integrates more than the beam delivers.

**Beam-shape loss.** The integrated pulses straddle the beam axis and are weighted
by the two-way pattern. For a Gaussian beam the mean two-way gain over a fraction
\(x\) of the beamwidth is \(\sqrt{\pi/(8\ln 2)}\;\mathrm{erf}(x\sqrt{2\ln 2})/x\):
1.67 dB when the whole beamwidth is used, Blake's 1.6 dB, and 0.48 dB for the
central half. A staring beam has no such loss; its target keeps whatever off-axis
angle it has.

**Elevation.** `antenna.elevation_pattern` selects how the antenna covers
elevation:

| Pattern | Meaning |
|---|---|
| `stacked` (default) | a beam is always on the target's elevation, between `elevation_min_deg` and `elevation_max_deg`; nothing outside |
| `pencil` | one Gaussian beam at `elevation_boresight_deg`; a target off it loses the two-way pattern |
| `csc2` | flat for half a beamwidth above the axis, then \(\csc^2\) shaping so that a target at constant height returns a constant echo; does not measure elevation |

**Range ambiguity and eclipsing.** An echo from beyond \(R_u = c/(2 f_p)\) arrives
after the next pulse has left. The receiver assigns it the range \(R \bmod R_u\);
the plot, the clutter it competes with and the track are all at that folded range,
and the event log says so once per target. A radar with `resolve_range_ambiguity`
(several PRFs in the dwell, as medium- and high-PRF radars do) reports the true
range up to `instrumented_range_km`.

While the transmitter is on, the receiver is off. An echo that returns during a
transmitted pulse is cut short, and with matched filtering the SNR falls with the
square of the fraction received. The same expression gives the minimum range
\(c\tau/2\).

## SNR of one pulse

The thermal SNR at the receiver input follows from the monostatic radar equation
with the system noise temperature (Blake 1980):

\[
\mathrm{SNR}_{in} = \frac{P_t G^2 \lambda^2 \bar\sigma}{(4\pi)^3 R^4 \, k T_s B \, L_s L_a}\; F_e,
\qquad T_s = T_a + T_0 (F - 1).
\]

\(\bar\sigma\) is the mean RCS for the aspect and frequency of the look
([below](#radar-cross-section)), \(L_s\) the system losses, \(L_a\) the two-way
absorption by gases and rain ([Propagation](propagation.md)), \(T_a\) the antenna
temperature (`receiver.antenna_temperature_k`, 290 K by default, which makes
\(T_s = T_0 F\)). The factor \(F_e\) collects what scales the echo alone:

\[
F_e = g_{el}^2 \; g_{az,2} \; \epsilon^2 \; m^2 \; F^4
\]

the two-way elevation pattern, the two-way azimuth gain with its beam-shape loss,
the eclipsed fraction \(\epsilon\), the Doppler mismatch \(m\) of a phase code, and
the multipath propagation factor when it is on.

The matched filter adds the time-bandwidth gain \(G_c = \max(1, \tau B)\) to the
echo. Thermal noise and noise jamming are white over the receiver band and gain
nothing from compression. Clutter is an echo of the same waveform: it compresses
like the target, and its cell is the compressed one, \(\tau_c = \min(\tau, 1/B)\).
With an MTI canceller of response \(H\) (unit gain for noise,
[Clutter](clutter.md#mti)), the terms combine as inverse ratios at the output of
the filter:

\[
\frac{1}{\mathrm{SINR}} =
\frac{1}{G_c H\,\mathrm{SNR}_{in}}
+ \frac{J/S}{G_c H}
+ \sum_{\text{clutter}} \frac{w\,\sigma_c}{\bar\sigma F_e\, I\, H}
\]

with \(J/S\) the jamming-to-signal ratio at the receiver input
([Electronic attack](electronic-attack.md)), \(\sigma_c\) the clutter cross-section
in the target's cell, \(I\) the canceller's improvement factor and \(w\) the weight
explained under [integration](#integration). The receiver's hard limiter is applied
to the input powers, ahead of compression and cancellation, and any clipping loss
is subtracted at the end.

### Pulse modulation

`radar.modulation` is `lfm` (default), `barker` or `frank`. A phase code must fit
the pulse: its number of chips is \(\tau B\), one of 2, 3, 4, 5, 7, 11, 13 for a
Barker code and a square number for a Frank code; the loader refuses anything else.
The compression gain is the same \(\tau B\). The difference is Doppler: an LFM pulse
tolerates a Doppler shift (its peak moves in range), a phase code is matched at zero
Doppler only and loses

\[
m = \left|\frac{\sin(\pi f_d \tau)}{\pi f_d \tau}\right|
\]

in voltage, the zero-delay cut of the ambiguity function of any constant-amplitude
pulse (Levanon & Mozeson 2004). On a Mach 2 target at X band (45 kHz of Doppler)
a 13 µs Barker pulse loses 5.7 dB and a 100 µs Frank code 23 dB: long phase codes
are for slow targets.

## Integration

The detector integrates the \(n\) pulses of the dwell without phase. Two schemes
are available (`simulation.integration.mode`):

- `noncoherent`: the squared pulses are summed ahead of one threshold.
- `binary`: each pulse is compared with a first threshold and a detection is
  declared when at least \(M\) of the \(N\) cross it. \(M\) defaults to
  \(1.5\sqrt N\); `integration.m` sets it. It costs 1 to 2 dB against the sum and
  is what many older radars did.

Pd is computed for \(n\) independent noise samples. Clutter does not decorrelate
that fast: with a velocity spread \(\sigma_v\) the power correlation after a lag
\(t\) is \(\exp(-4\pi^2\sigma_f^2 t^2)\), \(\sigma_f = 2\sigma_v/\lambda\), and the
\(n\) pulses hold only

\[
n_e = \frac{n}{1 + 2\sum_{k=1}^{n-1}(1-k/n)\, r_k}
\]

independent clutter samples. Integration improves signal-to-noise by \(I_i(n)\)
(from Albersheim's equation; 4.8 dB for 4 pulses, 9.0 dB for 16) but
signal-to-clutter only by \(I_i(n_e)\), so each clutter term enters with the weight
\(w = I_i(n)/I_i(n_e)\): one for clutter that is fresh on every pulse, \(I_i(n)\) for
clutter frozen over the dwell.

## Probability of detection

The Swerling fluctuation is not sampled. The SNR uses the mean RCS and Pd is the
average over the fluctuation, which is what Swerling's cases describe. The
threshold of the square-law detector integrating \(N\) pulses follows from the
false-alarm probability, \(P_{fa} = Q(N, T)\) with \(Q\) the regularised upper
incomplete gamma function, and

| Case | Pd |
|---|---|
| 0 | non-central χ² survival, \(\Pr\{\chi'^2_{2N}(2N\,\mathrm{SNR}) > 2T\}\) |
| 1 | the closed form for one exponential RCS value over the dwell (DiFranco & Rubin 1968) |
| 2 | \(Q\!\left(N,\, T/(1+\mathrm{SNR})\right)\): the sum of \(N\) independent exponential pulses is gamma distributed |
| 3, 4 | \(\sum_j \mathrm{NB}(j;\,k,\,k/(k+N\,\mathrm{SNR}))\; Q(N+j,\,T)\) with \(k = 2\) (case 3) or \(2N\) (case 4) |

The last line uses two facts: a non-central χ² is a Poisson mixture of central
ones, and a Poisson count whose mean is gamma distributed is negative binomial.
Every term is positive, so small probabilities come out to rounding accuracy. When
the series would need more than a few thousand terms (\(N\,\mathrm{SNR}\) large, Pd
near one) a Gauss–Legendre rule over the RCS distribution is used instead; its
absolute error is below \(10^{-5}\).

The test suite checks all of this against expressions worked out apart from the
code: the Rice integral for case 0, \(P_{fa}^{1/(1+\mathrm{SNR})}\) for cases 1 and 2
on one pulse, \((1 + 2\,\mathrm{SNR}\,T/(2+\mathrm{SNR})^2)\,e^{-2T/(2+\mathrm{SNR})}\)
for cases 3 and 4 on one pulse, quadrature over the RCS density for several
pulses, and a pulse-level Monte Carlo of the detector.

![Pd against SNR](../assets/figures/pd_vs_snr.png)

## CFAR loss

A threshold estimated from reference cells needs more signal than one set for a
known noise level. A cell-averaging detector behind \(N\)-pulse integration
estimates the noise from \(M N\) samples; its threshold multiplier, Pd and loss are
computed for that case. For GO, SO and OS (rank \(3M/4\)) the exact single-pulse
excess over CA at the same number of samples is added (Gandhi & Kassam 1988;
Rohling 1983). The loss is evaluated at Pd = 0.5 and subtracted from the SINR of
every look.

![CFAR loss](../assets/figures/cfar_loss.png)

| Reference cells | Pulses | CA | GO | SO | OS |
|---|---|---|---|---|---|
| 16 | 1 | 2.00 dB | 2.21 dB | 3.76 dB | 2.90 dB |
| 32 | 1 | 0.97 dB | 1.12 dB | 1.67 dB | 1.44 dB |
| 16 | 8 | 0.49 dB | 0.55 dB | 0.61 dB | 0.62 dB |
| 32 | 8 | 0.25 dB | 0.28 dB | 0.30 dB | 0.31 dB |

(Pfa = 10⁻⁶.)

## False alarms

Noise alone crosses the threshold with probability \(P_{fa}\) in every cell. While
the beam sweeps an angle \(\Delta\) it examines \(\Delta/\theta_{az}\) beam positions
of \((R_{max} - c\tau/2)/\Delta R\) range cells each; the number of false plots in a
step is Poisson with mean \(P_{fa}\) times that count, and they fall uniformly over
the cells. They are drawn from a random stream of their own, so switching them off
(`simulation.false_alarms: false`) leaves every other draw of the run as it was.
False plots go to the tracker like any other ([Tracking](tracking.md)).

A threshold set for noise is crossed far more often by spiky clutter. With
`simulation.clutter_alarms: true` the engine computes, for each range cell along
the beam, the crossing probability of noise plus Weibull (land) or K-distributed
(sea) clutter behind \(N\)-pulse integration and draws plots from it
([Clutter](clutter.md#clutter-false-alarms)). Off, the threshold is taken to hold
its design rate in clutter, as an ideal CFAR would.

## Measurements

A detected look yields a range and angles. Their accuracy is that of a
matched-filter estimate on top of the instrument's own error
(`range_noise_std_m`, `angle_noise_std_rad`):

\[
\sigma_R = \sqrt{\sigma_{R,0}^2 + \frac{(c\tau_c/2)^2}{2\,\mathrm{SNR}_i}},
\qquad
\sigma_\theta = \sqrt{\sigma_{\theta,0}^2 + \frac{\theta_3^2}{k^2\, 2\,\mathrm{SNR}_i}},
\quad k = 1.6,
\]

with \(\mathrm{SNR}_i\) the SNR after integration (Barton 2005). The plot carries
these values to the tracker. With monopulse on, the angles come from the
sum-and-difference estimator instead ([Tracking](tracking.md#monopulse)).

## Radar cross-section

A target has one mean RCS from every side unless the scenario says otherwise:

- `rcs_aspect`: the preset `aircraft` or a list of `{aspect_deg, relative_db}`
  points from 0° (nose-on) to 180° (tail-on), interpolated in dB over the angle
  between the target's heading and the line of sight; `rcs_m2` is then the nose-on
  value. The preset carries the broad features of measured aircraft patterns, a
  broadside flash some 10 dB above nose-on and a tail a few dB above it; it is not
  the pattern of any aircraft.
- `rcs_table`: `{frequency_hz, rcs_m2}` points, interpolated in dB over
  log-frequency and held at the end values outside the table. This is how a
  low-observable target is given a larger RCS at VHF than at X band.
- `sphere_radius_m`: the conducting sphere, evaluated from the Mie series. It
  covers the Rayleigh region, the resonance peak near \(2\pi a/\lambda = 1\) and
  the optical limit \(\pi a^2\).

## Coverage

**Coverage** in the analysis drawer evaluates this chain for a probe target over
range, and **Monte Carlo** repeats independent looks at a set of ranges and plots
the detection rate with its 95 % Wilson interval against the curve.

![Coverage curve](../assets/figures/coverage.png)

## Limits

- One echo per object: targets that a real radar could not resolve in range or
  angle are still looked at one by one.
- The integration loss of a fluctuating target is in Pd; the weight \(w\) of the
  clutter uses Albersheim's steady-target improvement factor.
- Eclipsing is evaluated for one PRF; a radar that resolves ambiguity with several
  PRFs would see the eclipsed ranges move from dwell to dwell.
- Coherent integration is available in the range–Doppler view only
  ([the interface](../interface.md#scopes)); the detection decision integrates
  non-coherently.
