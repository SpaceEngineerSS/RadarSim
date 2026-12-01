"""
Regression tests for the defects fixed at the start of the 5.0 work.

One test per defect: the Swerling-1 overflow, seeding through ``engine.seed``,
models left outside their validity range, detections lost between frames,
burn-through repeats, jammer false targets and replay of late targets.
"""

import numpy as np
import pytest

from radarsim.physics.metrics import calculate_pd_swerling
from radarsim.physics.rcs import SwerlingModel
from radarsim.simulation.engine import SimulationEngine
from radarsim.simulation.events import EventKind
from radarsim.simulation.frame import build_frame
from radarsim.simulation.objects import Radar, Target


def _radar(**kwargs) -> Radar:
    defaults = dict(
        radar_id="test",
        position=np.array([0.0, 0.0, 10.0]),
        frequency_hz=3e9,
        power_watts=500e3,
        antenna_gain_db=40.0,
        beamwidth_deg=1.5,
    )
    defaults.update(kwargs)
    return Radar(**defaults)


def _target(target_id=1, position=(0.0, 30_000.0, 3_000.0), velocity=(0.0, -200.0, 0.0), **kwargs):
    defaults = dict(rcs_m2=5.0, swerling_model=SwerlingModel.SWERLING_1)
    defaults.update(kwargs)
    return Target(target_id, np.array(position, float), np.array(velocity, float), **defaults)


# ------------------------------------------------------------------------ Pd


@pytest.mark.parametrize("case", [0, 1, 2, 3, 4])
def test_pd_is_finite_and_bounded_over_the_whole_snr_and_pulse_range(case):
    for n_pulses in (1, 2, 8, 40, 64, 128, 256):
        for snr_db in (-120.0, -100.0, -60.0, -20.0, 0.0, 13.0, 40.0, 60.0):
            pd = calculate_pd_swerling(snr_db, 1e-6, case, n_pulses)
            assert np.isfinite(pd) and 0.0 <= pd <= 1.0, (case, n_pulses, snr_db)


def test_pd_tends_to_the_false_alarm_rate_without_signal():
    for case in range(5):
        for n_pulses in (1, 16, 128):
            assert calculate_pd_swerling(-90.0, 1e-4, case, n_pulses) == pytest.approx(1e-4, rel=1e-3)


def test_swerling1_log_form_matches_the_direct_formula_where_it_is_stable():
    from scipy import special

    for n_pulses, snr_db in ((4, 5.0), (16, 0.0), (32, -3.0)):
        snr = 10 ** (snr_db / 10)
        threshold = special.gammainccinv(n_pulses, 1e-6)
        a, n = 1.0 + 1.0 / (n_pulses * snr), n_pulses - 1
        direct = special.gammaincc(n, threshold) + a**n * special.gammainc(
            n, threshold / a
        ) * np.exp(-threshold / (1.0 + n_pulses * snr))
        assert calculate_pd_swerling(snr_db, 1e-6, 1, n_pulses) == pytest.approx(direct, rel=1e-9)


def test_masked_target_with_many_pulses_does_not_stop_the_engine():
    from radarsim.physics.terrain import create_ambush_terrain

    radar = _radar(scan_rate_rpm=0.0)
    engine = SimulationEngine(
        radar, [_target(position=(0.0, 60_000.0, 200.0))], dt=0.1, seed=1,
        terrain=create_ambush_terrain(), pulses_integrated=64, scan_gated_detection=False,
    )
    for _ in range(5):
        engine.step()


# ---------------------------------------------------------------------- seed


def _detection_pattern(engine, steps=400):
    return [bool(r.is_detected) for _ in range(steps) for r in engine.step()]


def test_assigning_seed_restarts_the_random_stream():
    def run(seed):
        engine = SimulationEngine(
            _radar(scan_rate_rpm=0.0), [_target(position=(0.0, 150_000.0, 3_000.0), rcs_m2=0.5)],
            dt=0.1, scan_gated_detection=False,
        )
        engine.seed = seed
        return _detection_pattern(engine)

    first, second, other = run(7), run(7), run(8)
    assert first == second
    assert first != other
    assert 0 < sum(first) < len(first)  # the comparison is not trivially all or nothing


# ------------------------------------------------------------ validity range


def test_sea_clutter_outside_the_nrl_band_is_rejected_at_construction():
    with pytest.raises(ValueError, match="0.5 to 35 GHz"):
        SimulationEngine(_radar(frequency_hz=0.3e9), [_target()], enable_clutter=True, terrain_type="sea")


def test_retuning_out_of_the_sea_clutter_band_is_reported_not_raised():
    engine = SimulationEngine(
        _radar(scan_rate_rpm=0.0), [_target(position=(0.0, 8_000.0, 300.0))], dt=0.1, seed=1,
        enable_clutter=True, terrain_type="sea", scan_gated_detection=False,
    )
    engine.radar.frequency_hz = 0.3e9
    assert engine.configuration_problems()
    results = engine.step()
    assert results[0].surface_clutter_model == "sea_out_of_band"
    assert results[0].surface_clutter_loss_db == 0.0
    assert [e.kind for e in engine.events].count(EventKind.MODEL_LIMIT) == 1
    engine.step()
    assert EventKind.MODEL_LIMIT not in [e.kind for e in engine.events]


@pytest.mark.parametrize(
    "frequency_hz, rms_height_m", [(15e9, 0.01), (3e9, 0.0005), (9e9, 0.05)]
)
def test_oh1992_outside_its_domain_falls_back_to_constant_gamma(frequency_hz, rms_height_m):
    radar = _radar(frequency_hz=frequency_hz, position=np.array([0.0, 0.0, 3_000.0]), scan_rate_rpm=0.0)
    engine = SimulationEngine(
        radar, [_target(position=(0.0, 6_000.0, 3_000.0))], dt=0.1, seed=1,
        enable_clutter=True, ground_model="oh1992", ground_rms_height_m=rms_height_m,
        scan_gated_detection=False,
    )
    assert engine.step()[0].surface_clutter_model == "constant_gamma"


def test_oh1992_is_used_inside_its_domain():
    radar = _radar(frequency_hz=5e9, position=np.array([0.0, 0.0, 3_000.0]), scan_rate_rpm=0.0)
    engine = SimulationEngine(
        radar, [_target(position=(0.0, 6_000.0, 3_000.0))], dt=0.1, seed=1,
        enable_clutter=True, ground_model="oh1992", scan_gated_detection=False,
    )
    assert engine.step()[0].surface_clutter_model == "oh1992_bare_soil"


# ------------------------------------------------- detections between frames


def test_every_detection_made_between_two_frames_reaches_the_frame():
    radar = _radar(scan_rate_rpm=60.0)  # one look per second
    engine = SimulationEngine(radar, [_target(rcs_m2=50.0, swerling_model=SwerlingModel.SWERLING_0)], dt=0.05, seed=3)
    build_frame(engine, engine.dt)
    looks_before = engine.log.total_opportunities
    for _ in range(100):  # 5 s, as a 10x display would run between frames
        engine.step()
    made = engine.log.total_detections
    assert engine.log.total_opportunities - looks_before >= 4
    frame = build_frame(engine, engine.dt)
    assert len(frame.plots) == made
    assert frame.targets[0].looked_at and frame.targets[0].detected
    assert frame.targets[0].measured_position is not None
    # The lists are handed over once.
    again = build_frame(engine, engine.dt)
    assert again.plots == () and not again.targets[0].looked_at


def test_frame_carries_the_fields_the_editor_shows():
    engine = SimulationEngine(
        _radar(), [_target(swerling_model=SwerlingModel.SWERLING_3, turn_rate_rad_s=0.05)], dt=0.1, seed=1
    )
    target = build_frame(engine, engine.dt).targets[0]
    assert target.swerling_case == 3
    assert target.turn_rate == pytest.approx(0.05)


# ----------------------------------------------------------------------- ECM


def _jammed_engine(ecm_type, **target_kwargs):
    target = _target(
        position=(0.0, 40_000.0, 5_000.0), has_jammer=True, jammer_power_watts=50.0,
        ecm_type=ecm_type, **target_kwargs,
    )
    engine = SimulationEngine(_radar(scan_rate_rpm=6.0), [target], dt=0.1, seed=2)
    engine.set_ecm_mode(True)
    return engine


def test_drfm_ghost_is_present_whether_or_not_the_beam_is_on_the_jammer():
    engine = _jammed_engine("drfm")
    present = 0
    for _ in range(100):  # one full 10 s revolution
        engine.step()
        present += bool(engine.false_targets)
    assert present >= 95


def test_burn_through_is_reported_once_per_jamming_episode():
    target = _target(
        position=(0.0, 8_000.0, 2_000.0), rcs_m2=20.0, swerling_model=SwerlingModel.SWERLING_1,
        has_jammer=True, jammer_power_watts=2.0, ecm_type="noise_barrage",
    )
    engine = SimulationEngine(_radar(scan_rate_rpm=0.0), [target], dt=0.1, seed=4, scan_gated_detection=False)
    engine.set_ecm_mode(True)
    kinds = []
    jammed_looks = detections = 0
    for _ in range(300):
        for result in engine.step():
            jammed_looks += result.jammer_loss_db > 10.0
            detections += bool(result.is_detected and result.jammer_loss_db > 10.0)
        kinds.extend(e.kind for e in engine.events)
    assert jammed_looks == 300 and detections > 5  # many detections while jammed
    assert kinds.count(EventKind.BURN_THROUGH) == 1


def test_reset_keeps_the_jammers_switched_on():
    engine = _jammed_engine("noise_barrage")
    engine.run(2.0)
    engine.reset()
    assert engine.ecm_active and engine.current_time == 0.0


# -------------------------------------------------------------------- replay


def test_replay_places_a_late_target_by_its_own_time_column(tmp_path):
    from radarsim.io.replay_loader import ReplayLoader
    from radarsim.simulation.recorder import FlightRecorder

    recorder = FlightRecorder(output_dir=str(tmp_path))
    recorder.start_recording({"radar_frequency_hz": 3e9})
    for step in range(11):
        t = float(step)
        targets = [{"id": 1, "name": "early", "position": [1000.0 * t, 0.0, 0.0], "velocity": [1000.0, 0.0, 0.0]}]
        if t >= 6.0:
            targets.append(
                {"id": 2, "name": "late", "position": [0.0, 500.0 * (t - 6.0), 0.0], "velocity": [0.0, 500.0, 0.0]}
            )
        recorder.record_state({"time": t, "targets": targets})
    replay = ReplayLoader(recorder.stop_recording())
    try:
        early = {t.name: t for t in replay.get_state_at_time(3.0).targets}
        assert set(early) == {"early"}
        late = {t.name: t for t in replay.get_state_at_time(8.5).targets}
        assert late["early"].position[0] == pytest.approx(8500.0)
        assert late["late"].position[1] == pytest.approx(1250.0)
    finally:
        replay.close()


# ------------------------------------------------------------------- terrain


def test_terrain_height_does_not_depend_on_the_order_of_queries():
    from radarsim.physics.terrain import create_ambush_terrain

    first, second = create_ambush_terrain(), create_ambush_terrain()
    a = first.get_elevation(40.0, 60.0)
    first.get_elevation(10.0, 10.0)
    second.get_elevation(10.0, 10.0)
    assert second.get_elevation(40.0, 60.0) == a
