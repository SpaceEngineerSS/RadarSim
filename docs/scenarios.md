# Built-in scenarios

Each scenario is a YAML or JSON file under `radarsim/scenarios/`, written to
show one effect. Open one from **File → Built-in scenarios**, or run it without
the interface:

```
radarsim --list
radarsim --headless naval_battlegroup --seed 3
```

The numbers below are from runs with `--seed 3` over the scenario's own
duration; another seed moves them by a scan or so. The test suite holds each
scenario to what is said here (`tests/test_scenarios.py`). None of the radars
or targets is a model of a real system: the parameters are typical of a class.

![Detection timelines of three scenarios](assets/figures/detection_timeline.png)

## basic_tracking

An X-band surveillance radar (10 GHz, 200 kW, 12 rpm) and three targets at
about 40 km: a 15 m² aircraft, a 5 m² fighter (Swerling 3) and a 0.5 m² cruise
missile at 100 m (Swerling 2). All three are detected on every scan and their
tracks are confirmed on the third. A fourth, tentative track now and then is a
noise plot waiting to be dropped. The place to learn the displays and the life
of a track.

## close_air_combat

A fighter radar (10 GHz, 20 kW, 10 kHz PRF) flies North at 8 km and rasters
±60° about North at 120°/s. Bandit 1 breaks right at 9°/s, about 4.7 g, and
carries a repeater; Bandit 2 drifts out of the sector to the West behind a
spot-noise jammer and is never detected. Bandit 1 is seen on 95 % of the looks
and held through the turn, because the scenario sets the tracker's process
noise to 40 m/s². At the default of 10 m/s² the Kalman filter loses the track
and starts a new one about twenty times in the 90 s. With `tracker.filter: imm`
at 10 m/s² that happens once or twice, or not at all. The PRF is range-ambiguous
beyond 15 km, which the radar is taken to resolve.

## drone_swarm_saturation

Thirty drones of 0.01 m² in three ranks of ten close on a C-band radar at
15 m/s. Each is detected on about nine looks in ten at 23 dB; the difficulty is
the tracker's. The drones of a rank are 150 m apart, about the cross-range
error of a plot at 15 km, so plots go to a neighbour's track, and at the end of
the run there are 34 tracks for 30 drones, 27 of them confirmed. The
**Tracking accuracy** tab puts a number on it.

## ecm_environment

A 2 kW X-band radar over a sea of state 2, a bomber with a 500 W barrage jammer
and a fighter with a repeater. The bomber's own noise hides it for the whole
run. The fighter is detected on half of the looks, from 62 s on, and its
repeater puts a false echo on it that walks away in range.

## escort_jamming

An S-band search radar (500 kW, 13:1 pulse compression, 16-cell CA-CFAR)
against two fighters coming in from the West. Bravo, without a jammer, is
tracked from the first scan. Alpha carries a 200 W barrage jammer, which costs
its own echo about 45 dB: it is first seen at 48 s, when it has closed far
enough to burn through, and on fewer than half of the looks after that. Alpha
releases a decoy at 30 s and a chaff cloud at 60 s. Both are detected within a
scan of their release and tracked like aircraft.

## ground_clutter_filtering

An L-band radar (1.3 GHz, 500 kW, 100:1 pulse compression) over land with
urban, rural and forest clutter sectors. Two low flyers at 50 and 150 m compete
with clutter that enters through the elevation beam; an aircraft at 8 km does
not. With the single-delay canceller and the 24-cell GO-CFAR on, all three are
detected on every scan. Switch **MTI canceller** off in the settings panel to
watch the clutter loss rise and the low flyers go.

## hypersonic_interception

A Ka-band seeker (35 GHz, 1 kW) at 20 km altitude stares East at a glide
vehicle that closes at about 3 km/s from 50 km. It is first detected at 13 s.
The Doppler shift of 650 kHz is six and a half times the 100 kHz PRF, so the
velocity is ambiguous and the echo shows folded in the range–Doppler view. In
range the PRF is ambiguous beyond 1.5 km; the seeker is taken to resolve that
and still loses the echoes that return while the transmitter is on.

## mountain_ambush

A ground radar, a ridge of 2.5 to 3 km to the North-East (fractal relief plus
three peaks) and a low flyer that runs West behind it at 1500 m. The flyer is
masked until it clears the northern end of the ridge at 141 s, which the event
log records, and is detected on that scan or one of the next two (at 161 s
with seed 3). An aircraft at 8 km to the East is in view throughout, and at
20 dB is detected on about seven looks in ten.

## naval_battlegroup

An S-band radar on a 35 m mast over a sea of state 4, a carrier and four
sea-skimming missiles of 0.1 to 0.15 m² that fly 5 to 8 m above the water. The
missiles come over the horizon between 30 and 35 km, which is why none is seen
before 12 s whatever the radar's power, and then have to be found in sea
clutter, which pulse compression (100:1) and the canceller reduce. The two
0.15 m² missiles are detected on three looks in four or better; the two of
0.1 m² on fewer than half. The carrier at 8 m/s sits deep in the canceller's
notch and is seen all the same, 50 dB above a missile.

Set `simulation.multipath.enabled: true` to add the interference with the
reflection from the sea. For targets this low it is the larger effect.

## radar_network

Two S-band search radars 60 km apart, two aircraft and a stand-off jammer at
110 km. Each site tracks both aircraft; the fusion centre pairs the tracks and
shows two. The jammer hides itself from both sites and gives each a strobe.
The strobes cross, and the jammer is located to ±0.4 km: better across the line
of sight than along it, as the ellipse on the display shows. See
[Radar networks](models/network.md).

## stealth_deep_penetration

A UHF early-warning radar (450 MHz, 400 kW, 200 µs pulse compressed 400:1) and
a bomber of 0.01 m² that starts 250 km out at 15 km altitude. It is first
detected at 208 s and on four of the thirty scans of the five-minute run, too
few for a confirmed track. The target carries an `rcs_table` with a larger
cross-section toward VHF and a smaller one at microwave frequencies; change the
radar's frequency in the settings panel to compare. The values of the table are
illustrative. None are public.
