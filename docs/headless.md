# Command line and Python

## Command line

```text
radarsim [scenario] [--headless] [--duration S] [--seed N] [--out FILE] [--record FILE.h5] [--list] [--version]
```

- `radarsim` opens the desktop application; `radarsim escort_jamming` opens it
  with that scenario. A scenario is the name of a built-in one or the path of a
  file.
- `--list` prints the built-in scenarios.
- `--headless` runs the scenario without the interface and prints one line per
  object: looks, detections, the share of looks that detected, the time of the
  first detection and the median SNR, followed by the number of tracks.
- `--duration` overrides the scenario's own duration.
- `--seed` fixes the random stream. The same seed gives the same run.
- `--out looks.csv` (or `.json`) writes every look with all its terms.
- `--record run.h5` writes a recording that the interface plays back.

Both files are described under [Output files](formats.md).

```text
$ radarsim --headless escort_jamming --duration 120 --seed 3
Escort Jamming  (120 s simulated in 1.00 s)
object                      looks   det     Pd  first det [s]  median SNR [dB]
Fighter Alpha                  12     3   0.25           47.7             -1.7
Fighter Bravo                  12    12   1.00            7.4             37.5
Chaff 1                         6     6   1.00           67.7             11.8
Decoy                           9     8   0.89           37.7             27.1
tracks: 5 (1 confirmed)
```

A scenario with several radars prints one table per radar and then the fused
picture:

```text
$ radarsim --headless radar_network --seed 3
...
network: 2 fused tracks (2 held by more than one radar), link delay 200 ms
jammer J5 at (110.0, -5.8) km +/- 0.4 km  [North site, South site]
```

Warnings about the scenario file (unknown keys) go to standard error. The exit
code is 0 after a completed run.

## Python

The simulation library does not need Qt: `pip install radarsim` is enough for
everything on this page.

Load a scenario and run it:

```python
from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario

engine = ScenarioLoader(resolve_scenario("naval_battlegroup")).create_simulation_engine()
engine.seed = 7
log = engine.run(60.0)

for result in log.detection_history[:5]:
    print(f"{result.time:6.1f} s  target {result.target_id}  "
          f"SNR {result.snr_db:5.1f} dB  clutter loss {result.surface_clutter_loss_db:4.1f} dB")

for event in engine.event_log:
    print(event.time, event.kind.value, event.message)

for track in engine.tracks:
    print(track.id, track.status.value, track.position, track.quality)
```

`engine.step()` advances one time step and returns the looks of that step, for
a loop of your own.

Build a scene in code:

```python
import numpy as np
from radarsim.simulation.engine import SimulationEngine
from radarsim.simulation.objects import Radar, Target, MotionModel
from radarsim.physics.rcs import SwerlingModel

radar = Radar("S-band", position=np.array([0, 0, 20.0]), frequency_hz=3e9,
              power_watts=200e3, antenna_gain_db=35, beamwidth_deg=1.5, scan_rate_rpm=12)
target = Target(1, position=np.array([0, 60e3, 4000.0]), velocity=np.array([0, -250.0, 0]),
                rcs_m2=2.0, swerling_model=SwerlingModel.SWERLING_1,
                motion_model=MotionModel.CONSTANT_VELOCITY, affiliation="hostile")
engine = SimulationEngine(radar, [target], dt=0.05, seed=1, enable_clutter=True)
engine.run(30.0)
print([(t.id, t.status.value) for t in engine.tracks])
```

Detection range and a check of the statistics, with the same look that a run
uses:

```python
import numpy as np
from radarsim.simulation.analysis import probe_engine, coverage_curve, monte_carlo_pd

probe = probe_engine(engine)            # the radar and the environment, no targets
curve = coverage_curve(probe, rcs_m2=1.0, swerling=1, altitude_m=3000, max_range_m=150e3)
print(curve.range_pd50_m, curve.range_pd90_m)

check = monte_carlo_pd(probe, np.linspace(40e3, 120e3, 5), looks_per_point=200, seed=1)
print(check.pd_empirical, check.pd_theory)
```

How well a scenario is tracked, over repeated runs with different seeds:

```python
from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario
from radarsim.simulation.analysis import tracking_accuracy_runs

engine = ScenarioLoader(resolve_scenario("basic_tracking")).create_simulation_engine()
accuracy = tracking_accuracy_runs(engine, runs=5, duration_s=60.0, seed=1)
print(accuracy.time_s[-1], accuracy.mean_ospa_m[-1], accuracy.mean_tracks[-1])
```

The physics can be used on its own. The functions take SI units and return
them:

```python
from radarsim.physics.metrics import calculate_pd_swerling
from radarsim.physics.propagation import horizon_range_m

print(calculate_pd_swerling(snr_db=13.0, pfa=1e-6, n_pulses=1, swerling_case=1))
print((horizon_range_m(35.0) + horizon_range_m(5.0)) / 1000.0)   # km: mast at 35 m, target at 5 m
```

`examples/api_tour.py` has more of these. `examples/single_target_study.py` and
`examples/monte_carlo_sweep.py` run parameter studies of one target against a
parametric radar on all cores, with `radarsim.simulation.headless_runner`.
