# What RadarSim does not do

Every model page ends with its own limits. This page collects the ones that
decide whether the program is the right tool for a question.

## What kind of simulator it is

RadarSim works at the level of the **dwell**. For each pass of the beam over a
target it computes a signal-to-interference ratio from the radar equation and
the losses, turns it into a probability of detection, and draws. Pulses, phases
and samples exist in three places only: the range–Doppler view, the A-scope's
range profile and the imaging window. The detection decision does not come from
them.

It follows that the program answers questions of the kind *at what range,
how often, with what accuracy, and what changes when I change this* quickly and
with known statistics. It does not answer questions about waveforms, receiver
chains or signal-processing algorithms as such. For those a sample-level
simulator is needed.

## Not a model of any real system

The radars, targets and jammers of the built-in scenarios have parameters
typical of a class. None reproduces a fielded system, and no data on real
systems went into them. The cross-sections of low-observable targets in
particular are illustrative; real values are not public.

Nothing has been compared with measurements of real equipment. The validation
shows that the equations are implemented as published.

## Left out, by area

**The radar**

- One beam, mechanically scanned or staring. No phased-array scheduling, no
  dwell management, no track-while-search with dedicated track beams.
- One echo per object. Targets that the radar could not resolve in range or
  angle are still detected one by one, so resolution limits raid counting less
  than it should.
- No sidelobe blanker or canceller, no pulse-to-pulse frequency diversity in
  the detection statistics, no sensitivity time control.
- Losses that are not modelled one by one (plumbing, filter mismatch, straddle
  between range cells) belong in `system_losses_db`.

**Propagation** ([more](models/propagation.md#limits))

- Standard refraction. No ducting, no range-dependent atmosphere.
- No diffraction: what is behind a ridge or below the horizon is not seen.
- Multipath is two rays over a smooth sphere, off by default.

**Clutter** ([more](models/clutter.md#limits))

- The detection decision treats clutter as Gaussian with its mean power. Spiky
  clutter enters through false alarms only.
- No clutter map, no adaptive processing. Range-ambiguous clutter from other
  trips is not added to a cell.
- Land clutter reflectivity is one nominal number per terrain class.

**Electronic attack** ([more](models/electronic-attack.md#limits))

- Noise jamming and one kind of repeater. No swept, pulsed or cover-pulse
  jamming, no cross-eye, no towed decoys with their own geometry.
- The jammer's antenna and receiver are not modelled.

**Targets**

- Point targets with a mean cross-section, optionally by aspect and by
  frequency, and Swerling fluctuation. No glint, no jet-engine or rotor
  modulation, no scintillation spectrum.
- Motion is constant velocity, constant acceleration, a constant turn or a
  route. Targets do not react to the radar.

**Tracking** ([more](models/tracking.md#limits))

- Plan position with height beside it. Range rate is not used.
- Nearest-neighbour or PDA association: no joint PDA, no multiple hypotheses.
- No classification and no recognition of decoys, chaff or false tracks.

**Networks** ([more](models/network.md#limits))

- Tracks are fused, plots are not. Perfect site registration. A link with a
  delay and nothing else.

**Imaging** ([more](models/imaging.md#limits))

- Point scatterers on a dark background, broadside stripmap, no autofocus.

## Numbers

- Time advances in fixed steps of `1/update_rate_hz`. A look happens in the
  step during which the beam passes the target, so times are quantised to the
  step.
- The engine is fast enough for interactive use with tens of targets
  (`benchmarks/engine_benchmark.py` gives the cost per step on your machine).
  With many more the cost grows, the tracker's share of it fastest.
- A seed reproduces a run on the same version of RadarSim and of NumPy. Across
  versions the random streams may differ.
