# Python reference

The parts of the library a script is most likely to call, with their own
docstrings. [Command line and Python](headless.md) shows them in use.
Quantities are in SI units and angles in radians unless a name says otherwise
(`_deg`, `_db`, `_km`). Anything whose name starts with an underscore is not
meant to be called from outside and may change without notice.

## Scenarios

::: radarsim.io.scenario_loader
    options:
      members:
        - ScenarioLoader
        - resolve_scenario
        - builtin_scenarios

## The engine

::: radarsim.simulation.engine.SimulationEngine
    options:
      members:
        - seed
        - step
        - run
        - reset
        - evaluate_look
        - add_target
        - remove_target
        - add_peer
        - set_ecm_mode
        - set_pulse_doppler_mode
        - configuration_problems
        - effective_pulses
        - dwell_time_s

::: radarsim.simulation.engine.DetectionResult
    options:
      members: false

## Objects

::: radarsim.simulation.objects.Radar
    options:
      members: false

::: radarsim.simulation.objects.Target
    options:
      members: false

## Analysis

::: radarsim.simulation.analysis
    options:
      members:
        - probe_engine
        - coverage_curve
        - monte_carlo_pd
        - wilson_interval
        - ospa_distance
        - tracking_accuracy
        - tracking_accuracy_runs

## Detection

::: radarsim.physics.radar_equation
    options:
      members:
        - system_noise_temperature
        - noise_power_watts
        - calculate_received_power
        - calculate_snr
        - calculate_detection_range
        - calculate_doppler_shift

::: radarsim.physics.metrics
    options:
      members:
        - calculate_pd_swerling
        - albersheim_snr
        - cfar_loss_db

::: radarsim.physics.dwell
    options:
      members:
        - hits_per_scan
        - beam_shape_loss_db
        - unambiguous_range_m
        - apparent_range_m
        - eclipsing_factor
        - mti_response
        - first_blind_speed_mps
        - binary_integration_pd

## Propagation

::: radarsim.physics.propagation
    options:
      members:
        - horizon_range_m
        - beyond_horizon
        - grazing_angle_rad
        - propagation_factor
        - lobe_elevations_rad
        - slant_path_gas_attenuation_db

## Tracking

::: radarsim.tracking.measurement
    options:
      members:
        - converted_measurement
        - Plot

::: radarsim.tracking.tracker.TrackManager
    options:
      members:
        - update
        - get_confirmed_tracks
        - clear

## Radar networks

::: radarsim.simulation.network_manager.NetworkManager
    options:
      members:
        - register_node
        - submit_tracks
        - submit_strobes
        - fuse
        - triangulate_jammers

## Recordings and reports

::: radarsim.io.recording
    options:
      members:
        - RecordingWriter
        - Recording
        - recording_version
        - RecordingUnavailable

::: radarsim.io.report
    options:
      members:
        - build_report
        - write_report
