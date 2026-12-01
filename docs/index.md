# RadarSim

RadarSim is a radar simulator I wrote to study how a surveillance or
fire-control radar behaves: at what range a target is first seen, why a track
is lost in a hard turn, how much a jammer hides, what the horizon and sea
clutter leave of a sea-skimming missile, where the jammer is that two radars
see only as a strobe. It computes each dwell of the beam on a target, shows the
result the way a radar display would, and lets you change the radar while it
runs.

## The film

<video controls preload="metadata" poster="assets/poster.png" style="width: 100%; border-radius: 4px;">
  <source src="assets/radarsim.mp4" type="video/mp4">
  <track kind="captions" src="assets/radarsim.en.vtt" srclang="en" label="English" default>
</video>

Seventy-eight seconds. Every echo, track and number in it comes from a run of
the simulator with a fixed seed: the first detection is the worked example of
[A detection range by hand](tutorial.md), the rest are built-in scenarios.

![The PPI with two fighters, a decoy and a chaff cloud](assets/screens/ppi.png)

## What it models

- **Detection** from the radar equation with noise temperature and pulse
  compression; the hits and the beam-shape loss that the scan gives; elevation
  coverage, range ambiguity and eclipsing; Swerling 0–4 statistics for
  non-coherent or binary integration; CFAR loss; and false alarms at the rate
  the threshold implies. A target is looked at only when the beam passes over
  it, so detections and tracks arrive at the real revisit rate.
- **Propagation**: the radar horizon on a 4/3 Earth, ITU-R P.676 gaseous
  absorption integrated along the slant path, ITU-R P.838 rain, two-ray
  multipath over a spherical surface, and line of sight over terrain.
- **Clutter**: land, sea and rain clutter entering through the elevation
  pattern, a one- or two-delay canceller with its real response and blind
  speeds, and false alarms from spiky clutter.
- **Electronic attack**: noise jamming through main lobe and sidelobes,
  burn-through, repeater range and velocity gate pull-off whose false echoes
  are detected and tracked, chaff and decoys.
- **Tracking**: unbiased converted measurements, Kalman, extended and IMM
  filters, nearest-neighbour or PDA association, M-of-N confirmation, height,
  and the OSPA distance to measure the result.
- **Networks**: several radars on one scene, track fusion by covariance
  intersection, jammers located by crossing strobes.
- **Signal level**: a coherent pulse-Doppler chain for the range–Doppler view,
  the A-scope's range profile, SAR and ISAR imaging.

Every model names its source and its range of validity, and the test suite
checks each against a closed form, a published value or a pulse-level
simulation ([Validation](validation.md)). What is left out is on
[one page](limitations.md).

## Where to start

| If you want to | Go to |
|---|---|
| install it and open a scenario | [Getting started](getting-started.md) |
| follow one detection range from pencil and paper to the program | [A detection range by hand](tutorial.md) |
| learn the window, the scopes and the keys | [The interface](interface.md) |
| see what each built-in scenario shows | [Built-in scenarios](scenarios.md) |
| write your own scenario | [Writing scenarios](scenario-format.md) |
| run batches without the interface or use the library | [Command line and Python](headless.md), [Python reference](api.md) |
| check an equation | [Models](models/detection.md) |
| know whether it is the right tool for your question | [What RadarSim does not do](limitations.md) |

## Licence and citation

RadarSim is released under the MIT licence. If you use it in published work,
see [Citing RadarSim](citing.md).

These pages are also typeset as one PDF,
[the manual](https://github.com/SpaceEngineerSS/RadarSim/releases/latest/download/RadarSim-5.0-Manual.pdf),
attached to each release.
