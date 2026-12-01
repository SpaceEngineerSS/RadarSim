# Writing scenarios

A scenario is a YAML or JSON file with up to seven sections. Only a radar is
required; anything left out takes the default in the tables below. A key the
loader does not know is not dropped silently: it is reported as a warning, with
a suggestion when it looks like a typo (`rain_rate_mmhr` → `rain_rate_mm_hr`).

Coordinates are East-North-Up in metres with the origin anywhere you like
(usually the radar). Azimuths are degrees clockwise from North.
See [Conventions](conventions.md).

A minimal file:

```yaml
scenario:
  name: "Two aircraft"
radar:
  frequency_hz: 3.0e9
  power_watts: 200000
  antenna: {gain_db: 35, beamwidth_az_deg: 1.5, scan_rate_rpm: 12}
targets:
  - name: "Inbound"
    affiliation: hostile
    rcs_m2: 5
    initial_position: {x_m: 20000, y_m: 60000, z_m: 4000}
    velocity: {vx_mps: -100, vy_mps: -250, vz_mps: 0}
```

The fastest way to start a new one is the [scenario editor](interface.md#scenario-editor),
which writes this format.

## scenario

| Key | Default | Meaning |
|---|---|---|
| `name` | `Unnamed Scenario` | shown in the header |
| `description` | | one or two sentences |
| `duration_seconds` | 180 | used by the command-line runner |
| `update_rate_hz` | 30 | engine steps per simulated second |
| `seed` | none | random seed; `simulation.seed` takes precedence |

## radar

| Key | Default | Meaning |
|---|---|---|
| `name` | `Radar` | |
| `type` | | free text, informational |
| `frequency_hz` | 10e9 | carrier |
| `power_watts` | 100e3 | peak power |
| `prf_hz` | 1000 | pulse repetition frequency |
| `prf_stagger` | | repetition intervals relative to their mean, e.g. `[0.9, 1.1]`; fills the blind speeds of the canceller |
| `pulse_width_s` | 1e-6 | transmitted pulse length |
| `modulation` | `lfm` | `lfm`, `barker` or `frank`: how the pulse is compressed, and what a Doppler shift costs |
| `resolve_range_ambiguity` | false | true: echoes from beyond \(c/2f_p\) are reported at their true range |
| `instrumented_range_km` | \(c/2f_p\) | range out to which the radar processes echoes |
| `system_losses_db` | 4 | two-way losses |
| `position` | origin | `{x_m, y_m, z_m}` |
| `height_above_terrain_m` | | if set (and terrain exists), the antenna is placed this high above the ground at `position` |
| `velocity` | 0 | `{vx_mps, vy_mps, vz_mps}` for airborne or ship radars |

`radar.antenna`

| Key | Default | Meaning |
|---|---|---|
| `gain_db` | 30 | |
| `beamwidth_az_deg`, `beamwidth_el_deg` | 2, 3 | 3 dB beamwidths |
| `sidelobe_db` | −30 | one-way sidelobe level: clutter and jamming outside the main lobe enter at this level |
| `pattern` | `gaussian` | azimuth cut: `gaussian`, `uniform` or `taylor` (weighted for `sidelobe_db`) |
| `elevation_pattern` | `stacked` | `stacked` (a beam on every elevation within the limits below), `pencil` (one beam) or `csc2` (cosecant-squared, no height) |
| `elevation_boresight_deg` | 0 | axis of a pencil or cosecant-squared beam |
| `elevation_min_deg`, `elevation_max_deg` | −90, 90 | coverage of stacked beams |
| `polarization_tilt_deg` | 0 | 0 = horizontal, 90 = vertical |
| `scan_type` | `circular` | `circular`, `sector` or `stare` |
| `scan_rate_rpm` / `scan_rate_deg_s` | 6 rpm | rotation rate (circular); with the beamwidth and the PRF it sets the hits per dwell |
| `sector_az_min_deg`, `sector_az_max_deg` | −60, 60 | sector limits |
| `scan_speed_deg_s` | rpm × 6 | sector raster speed |
| `stare_azimuth_deg` | 0 | pointing in stare mode |

`radar.receiver`

| Key | Default | Meaning |
|---|---|---|
| `noise_figure_db` | 4 | |
| `bandwidth_hz` | 1/pulse width | noise bandwidth; τ·B > 1 means pulse compression |
| `antenna_temperature_k` | 290 | \(T_a\) in \(T_s = T_a + T_0(F - 1)\). Files for 4.x call it `system_temperature_k`, which is still read |
| `full_scale_dbm` | −20 | hard-limiter level |
| `dynamic_range_db` | | alternative to `full_scale_dbm`: full scale = noise floor + dynamic range |

## radars and network

Several radars watching the same scene are given as a list `radars:` in place
of `radar:`, each entry with the keys above. All of them run; the displays show
the first until another is chosen. See [Radar networks](models/network.md).

```yaml
radars:
  - name: "North site"
    position: {x_m: 0, y_m: 30000, z_m: 40}
    # ...
  - name: "South site"
    position: {x_m: 0, y_m: -30000, z_m: 40}
    # ...
network:
  link_delay_ms: 200      # default 100
```

The names must differ.

## targets

A list; each entry:

| Key | Default | Meaning |
|---|---|---|
| `name` | `Target_n` | |
| `type` | `aircraft` | free text (`fighter`, `missile`, `ship`, …) |
| `affiliation` | `unknown` | `friend`, `hostile`, `neutral`, `unknown` (display only) |
| `rcs_m2` | 1 | mean RCS |
| `rcs_aspect` | | `aircraft`, or a list of `{aspect_deg, relative_db}` from nose (0) to tail (180): the RCS then depends on the direction the radar looks from |
| `rcs_table` | | list of `{frequency_hz, rcs_m2}`: the RCS at the radar's frequency is interpolated from it |
| `sphere_radius_m` | | a conducting sphere of this radius; its RCS comes from the Mie series |
| `swerling_model` | 1 | 0–4 |
| `initial_position` | origin | `{x_m, y_m, z_m}`, z = altitude |
| `velocity` | 0 | `{vx_mps, vy_mps, vz_mps}` |
| `acceleration` | 0 | `{ax_mps2, ay_mps2, az_mps2}`: constant acceleration |
| `turn_rate_deg_s` | 0 | constant-rate turn, positive = right |
| `waypoints` | | list of `{x_m, y_m, z_m}` flown in turn at the initial ground speed, then straight on |
| `load_factor_g` | 3 | how hard the object turns between waypoints |
| `deploy_time_s` | 0 | appears at this time |
| `has_ecm` | false | carries a jammer |
| `ecm_type` | `noise_barrage` | `noise_barrage`, `noise_spot`, `drfm` |
| `ecm_power_watts` | 1000 | jammer ERP |
| `ecm_bandwidth_hz` | 100e6 | noise bandwidth |
| `drfm` | | `{mode: rgpo|vgpo, gain_over_skin_db, capture_dwell_s, pull_rate_mps, max_pull_m, vgpo_rate_hz_per_s, max_doppler_pull_hz, inherent_delay_s}` |

## ecm

Expendables released during the run. With `deployed_by` they start at that target's
position at `deploy_time_s`; otherwise give a position.

```yaml
ecm:
  decoys:
    - name: "Decoy"
      deployed_by: "Fighter Alpha"
      deploy_time_s: 30
      velocity: {vx_mps: 300, vy_mps: 30, vz_mps: -5}
      rcs_m2: 5
  chaff_clouds:
    - name: "Chaff 1"
      deployed_by: "Fighter Alpha"
      deploy_time_s: 60
      rcs_m2: 50          # fully bloomed
      bloom_time_s: 1     # rise time constant
      decay_time_s: 120   # dispersal time constant
```

A decoy without its own `velocity` keeps the carrier's velocity; chaff without one
falls at 1 m/s.

## environment

| Key | Default | Meaning |
|---|---|---|
| `temperature_c` | 15 | at the surface, also for an airborne radar |
| `pressure_hpa` | 1013.25 | barometric (total) pressure at the surface |
| `water_vapor_gpm3` | 7.5 | at the surface |
| `rain_rate_mm_hr` | 0 | |
| `rain_height_m` | 3360 | top of the rain layer (ITU-R P.839) |
| `terrain_type` | `rural` | surface class for clutter: `urban`, `suburban`, `rural`, `forest`, `desert`, `mountain`, `sea` |
| `sea_state` | 0 | Douglas 0–6 |
| `ground_surface` | | `{model: gamma|oh1992, gamma_db, relative_permittivity_real, relative_permittivity_loss, rms_height_m}` |
| `clutter.velocity_spread_mps` | land 0.25, sea 1.0 | clutter spectrum width for the MTI improvement factor |
| `clutter.weibull_shape` | 2 | shape of the land clutter amplitude for clutter false alarms; 2 is Rayleigh |
| `clutter.k_shape` | from grazing angle and cell size | shape of the sea clutter texture for clutter false alarms |
| `clutter.sectors` | | list of `{name, azimuth_start_deg, azimuth_end_deg, range_start_km, range_end_km, terrain_type, sigma0_adjustment_db}`; the first sector containing a cell wins |
| `terrain` | | `{preset: flat|mountainous|ambush}` or a custom relief `{seed, scale_m, max_height_m, octaves, persistence, lacunarity, peaks: [{x_m, y_m, height_m}]}` |

When terrain is given, heights in the file are above mean sea level.

## simulation

| Key | Default | Meaning |
|---|---|---|
| `enable_atmospheric_loss` | true | |
| `enable_clutter` | false | surface and rain clutter |
| `earth_curvature` | true | radar horizon and Earth bulge; false gives the flat Earth of 4.x |
| `multipath` | off | `{enabled, rms_height_m}`: interference with the surface reflection |
| `pfa` | 1e-6 | false-alarm probability per cell |
| `false_alarms` | true | noise plots at the rate `pfa` implies |
| `clutter_alarms` | false | false plots from spiky clutter |
| `pulses_integrated` | 1 | pulses integrated per dwell; see [the dwell](models/detection.md#the-dwell) for how the scan enters |
| `integration` | noncoherent | `{mode: noncoherent|binary, m}`; binary declares a detection on `m` of the hits |
| `range_noise_std_m` | 50 | instrument error in range, added to the thermal error |
| `angle_noise_std_rad` | 0.001 | instrument error in angle, added to the thermal error |
| `scan_gated_detection` | true | look only when the beam passes; false = every step |
| `cfar` | off | `{type: CA|GO|SO|OS, reference_cells: 16, guard_cells: 2}` |
| `mti` | off | `{enabled, order: 1}`; `order` is the number of delay lines, 1 or 2 |
| `monopulse` | off | `{enabled}` |
| `eccm` | | `{frequency_agility}` |
| `tracker` | | `{filter: kalman|ekf|imm, association: gnn|pda, process_noise_mps2: 10, confirm_hits: 3, confirm_window, max_misses: 3}` |
| `seed` | none | random seed for a reproducible run |

Without a seed every run differs. With one, the same scenario gives the same
run on the same version, from the command line, the interface and Python alike.

## Files written for 4.x

They load. What changes without touching the file is listed under
*Migrating from 4.x* in the [changelog](changelog.md): the horizon, range
ambiguity, the hits per dwell and noise plots are now part of every run. Three
keys of 4.x are read and no longer do what they did:

- `simulation.mti.threshold_mps` is ignored. The canceller's response replaces
  the fixed notch.
- `receiver.system_temperature_k` is taken as the antenna temperature.
- `radar.scan_rate_rpm` outside `antenna` is still accepted.
