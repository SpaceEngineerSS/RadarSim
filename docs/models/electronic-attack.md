# Electronic attack

Code: `radarsim/physics/ecm.py`, `radarsim/simulation/engine.py`.

A target with `has_ecm: true` carries a jammer and uses the technique its
`ecm_type` names: `noise_barrage`, `noise_spot` or `drfm`. The **Jammers on**
switch turns all of them on or off, and **Technique** in the settings panel
forces one technique on every jammer so that they can be compared.

## Noise jamming

A noise jammer of effective radiated power \(P_j G_j\) at range \(R_j\) puts

\[
J = \frac{P_j G_j\; G_r(\theta_j)\,\lambda^2}{(4\pi)^2 R_j^2\, L_j}\,
\min\!\left(1, \frac{B_r}{B_j}\right)
\]

into the receiver: a one-way link, of which only the part of the jammer's
spectrum inside the receiver band counts (Schleher 1999). \(L_j\) holds the
one-way gas and rain loss on the jammer's path and half the radar's system
loss. \(G_r(\theta_j)\) is the gain of the radar antenna toward the jammer with
the beam where it is at that look: the azimuth pattern times a Gaussian
elevation cut, never below the sidelobe level.

The powers of all jammers in line of sight are added for every look, so

- a target is screened by its own jammer through the main lobe
  (self-screening);
- it is screened by a jammer elsewhere through the sidelobes (stand-off and
  escort jamming), 30 to 40 dB down for the usual antenna;
- a jammer behind terrain or below the horizon does nothing.

Jamming is noise to the matched filter and to the canceller. It enters the SINR
like thermal noise: the echo gains the compression gain and the canceller's
response over it, and integration reduces it ([Detection](detection.md#snr-of-one-pulse)).

`noise_spot` and `noise_barrage` are the same model with different bandwidths:
what separates them is `ecm_bandwidth_hz`, 100 MHz unless given. A jammer of
1 kW ERP over 100 MHz against a 1 MHz receiver has 10 W in band; the same
jammer over 2 MHz has 500 W. With frequency agility on, a noise jammer cannot
follow the radar from pulse to pulse and has to cover the agile band, taken as
10 % of the carrier: its bandwidth becomes at least that.

### Burn-through

For the self-screening case the jamming-to-signal ratio is

\[
\frac{J}{S} = \frac{P_j G_j\, 4\pi R^2\, B_r}{P_t G_t\, \sigma\, B_j}\cdot\frac{L_s}{L_j},
\]

which falls as \(R^2\) when the target closes. The range at which \(S/J\)
reaches the SNR that detection needs is the burn-through range,

\[
R_{bt} = \sqrt{\frac{P_t G_t\, \sigma\, B_j}{4\pi\, P_j G_j\, \mathrm{SNR}_{req}\, B_r}} .
\]

`ECMSimulator.calculate_burn_through_range` gives it, and a test checks that
`calculate_jsr` returns \(-\mathrm{SNR}_{req}\) there. The engine does not use
the closed form; it evaluates every look with the powers above. The event log
says when jamming costs a target more than 10 dB, and when a target that was
jammed is detected again.

### Strobes

A radar that cannot see through noise can still tell where it comes from. When
the beam sweeps a jammer whose noise stands 6 dB or more above the receiver's
own, the engine records a strobe: the bearing, read with the error

\[
\sigma_\theta = \max\!\left\{\frac{\theta_{az}}{1.6\sqrt{2\,J/N}},\; \frac{\theta_{az}}{20}\right\}.
\]

The floor is there because the strobe of a strong jammer is as wide as the main
lobe and its edges are set by the pattern, not by noise. One radar gets a
bearing and no range. Two radars of a network intersect their bearings; see
[Radar networks](network.md).

## Repeater deception (DRFM)

A digital RF memory stores the radar's pulse and sends it back later, so the
false echo is a copy of the true one and gets the same processing gain. The
jammer goes through three states:

| State | Lasts | False echo |
|---|---|---|
| capture | `capture_dwell_s` (2 s) | on the target, stronger than the skin echo |
| pull | until `max_pull_m` or `max_doppler_pull_hz` is reached | walks off |
| release | one step | switched off |

In range gate pull-off (`mode: rgpo`) the delay grows, and the echo moves out
along the line of sight at `pull_rate_mps`, to at most `max_pull_m` behind the
target. A repeater cannot answer before the pulse arrives, so the false echo is
never in front. In velocity gate pull-off (`mode: vgpo`) the echo stays on the
target in range and its Doppler shift grows by `vgpo_rate_hz_per_s` to
`max_doppler_pull_hz`; a pull of \(\Delta f\) looks like a radial velocity of
\(-\Delta f\,\lambda/2\).

The false echo has the cross-section of the target times `gain_over_skin_db`
(10 dB) and goes through the same look as a real echo: radar equation, beam,
clutter, jamming, threshold. When it is detected it makes a plot, and the
tracker gets that plot along with the target's own. During capture the two
coincide and the track sits on the stronger one. During the pull the track
follows whichever plot the association prefers; if it follows the false echo it
is left with nothing at release, coasts and is dropped, which is what the
technique is for. The scenario `ecm_environment` has one such jammer.

The pull runs once each time the jammers are switched on. The range–Doppler
view shows the false echo as a second peak at its apparent range and velocity.

## Chaff and decoys

Chaff clouds and decoys are objects of the scenario (`ecm.chaff_clouds`,
`ecm.decoys`), released at `deploy_time_s` at a given position or, with
`deployed_by`, from where the named target is at that time.

A chaff cloud has a cross-section that blooms as the dipoles separate and
decays as the cloud disperses,

\[
\sigma(t) = \sigma_{max}\,\big(1 - e^{-t/\tau_b}\big)\,e^{-t/\tau_d},
\]

with \(\tau_b\) = 1 s and \(\tau_d\) = 120 s unless given, fluctuates from pulse
to pulse (Swerling 2), and sinks at 1 m/s. Left in the air it has no radial
velocity to speak of, so a canceller removes most of it. A decoy keeps the
velocity of its carrier, or flies the one it is given, with its own
cross-section.

Both are detected and tracked like aircraft. The radar has no means of telling
them apart by detection alone, and the simulator gives it none.

## Limits

- Noise jamming is white Gaussian noise across the receiver band. No swept,
  pulsed or cover-pulse jamming, and no jammer look-through.
- The jammer's antenna is not modelled: `ecm_power_watts` is its ERP toward the
  radar, whatever the aspect.
- Frequency agility is the widening of the jammer's band only. The radar's
  echo, clutter decorrelation and blind speeds do not change with it.
- The repeater has no power budget: its echo is the skin echo times a fixed
  gain at every range, and its own receive sensitivity does not limit it. It
  answers the main lobe only; no sidelobe repeater and no multiple false
  targets.
- No sidelobe canceller or blanker on the radar side. The counter-measures
  available are frequency agility, a narrower receiver and more power.
- Chaff is a point echo. The extent of a corridor and its masking of targets
  behind it are not modelled.
