# Radar networks

Code: `radarsim/simulation/network_manager.py`, `radarsim/simulation/engine.py`.

A scenario with a `radars:` list instead of one `radar:` runs every radar
against the same targets. Each radar is a complete engine: its own antenna,
receiver, random stream, detections and tracker. The first of the list leads;
the others take its clock, its targets and the jammer switch. Nothing else is
shared, and the radars do not interfere with each other.

After every step each radar sends its established tracks and its bearings on
noise jammers to a fusion centre over a link that delivers them
`network.link_delay_ms` later (100 ms unless given).

## Fusing tracks

**To a common time.** A track that arrives is as old as the link delay plus
the time since the radar last saw the target. It is predicted to the fusion
time at constant velocity, and its covariance grows with an acceleration noise
of 5 m/s².

**Which tracks are the same aircraft.** For a track of radar A and one of
radar B the distance is

\[
d^2 = (\mathbf p_A - \mathbf p_B)^{\mathsf T}\,(P_A + P_B)^{-1}\,(\mathbf p_A - \mathbf p_B)
\]

in plan position. Pairs inside the 99.73 % χ² gate, and no more than 1 km
apart, are assigned so that the sum of \(d^2\) is smallest. With more than two
radars the tracks of each further radar are assigned to the groups formed so
far.

**One estimate per aircraft.** Two radars that tracked the same aircraft
through the same manoeuvre share an error: both filters lagged the same turn.
Their cross-covariance is not known at the fusion centre, and combining the
tracks as if they were independent would claim an accuracy that is not there.
Covariance intersection (Julier & Uhlmann 1997) does not need it:

\[
P^{-1} = \omega P_A^{-1} + (1 - \omega) P_B^{-1}, \qquad
P^{-1}\hat{\mathbf x} = \omega P_A^{-1}\hat{\mathbf x}_A + (1 - \omega) P_B^{-1}\hat{\mathbf x}_B ,
\]

with \(\omega \in [0, 1]\) chosen for the smallest trace of \(P\). For any
correlation between the two errors \(P\) is not smaller than the true error
covariance. What it gains comes from geometry: each radar is good along its own
line of sight and poor across it, and two radars that see the target from
different directions each supply the other's weak axis. Radars that look the
same way gain nothing, and the fused track is the better of the two.

A fused track keeps its number as long as any of the tracks that made it is
still part of it. A track only one radar holds goes into the picture as it is.

## Locating a jammer

A radar swept by a noise jammer gets a strobe: a bearing with the accuracy
given on the [electronic attack page](electronic-attack.md#strobes), and no
range. Bearings older than one and a half scans of the slowest radar (2 s at least) are
dropped.

A bearing \(\theta_i\) from a radar at \((x_i, y_i)\) is the line

\[
\cos\theta_i\,x - \sin\theta_i\,y = \cos\theta_i\,x_i - \sin\theta_i\,y_i ,
\]

and the lines of two radars cross at the jammer. With more lines the point is
the least-squares solution (Poisel 2012). Its covariance follows from the
bearing errors: an error \(\sigma_i\) moves line \(i\) sideways by
\(r_i\sigma_i\) at the jammer's range \(r_i\), so with \(\mathbf n_i\) the unit
normal of the line

\[
P = \left(\sum_i \frac{\mathbf n_i \mathbf n_i^{\mathsf T}}{(r_i \sigma_i)^2}\right)^{-1} .
\]

Two lines that cross at right angles from the same range give a circle of
radius \(r\sigma\). Lines that are nearly parallel leave the position unknown
along them: in `radar_network` the 60 km baseline seen from 110 km subtends
about 30°, and the fix is several times worse in range than across. The display
draws the ellipse, and the event log gives its size when a jammer is first
located.

### Several jammers

Two radars and two jammers give four crossings, two of which are ghosts, and
bearings alone cannot tell which (Blackman 1986). The sorting is:

1. every pair of bearings from two radars that cross in front of both is a
   candidate;
2. a candidate that a third radar also sees, along one of its bearings to
   within three standard deviations, is a jammer. Its bearings are fitted
   together and taken out of play;
3. of what is left, a crossing whose two bearings take part in no other
   crossing is a fix. Where a bearing takes part in several, all of them are
   shown, marked ambiguous, and none is reported as located.

Two radars therefore locate one jammer, or several in different directions
whose bearings do not cross twice. For more, a third site is needed.

## On the display

The header shows a choice of radar when the scenario has several; the displays,
the track table and the settings then belong to that radar. The PPI draws the
other sites and their strobes, the fused tracks in their own colour, the
jammer fixes with their ellipses. The settings panel changes the
viewed radar only.

## Limits

- The radars do not exchange plots, only tracks, and a radar's own tracker is
  not helped by what the others see.
- Fused tracks are computed afresh each cycle from the tracks delivered. The
  fusion centre keeps no filter of its own, so a fused track does not coast
  when a radar drops its track.
- The link has a delay and nothing else: no loss, no capacity, no update
  cycle.
- Site positions and North alignment are exact. In the field, registration
  errors between sites are often larger than the track errors.
- Location uses bearings only. No time difference of arrival, and a repeater
  jammer gives no strobe.
- One radar's strobe is drawn on its PPI as a line; the tracker does not use it.
