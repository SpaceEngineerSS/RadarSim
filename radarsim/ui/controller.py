"""
Simulation controller: the single object the interface talks to.

It owns the engine and its thread, exposes typed operations (load, play,
change a radar parameter, record, replay ...) and publishes ``FrameState``
objects. Widgets never touch the engine.
"""

import logging
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Union

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from radarsim.io.exporter import export_scenario_to_yaml, scenario_dict
from radarsim.io.recording import (
    Recording,
    RecordingWriter,
    default_recording_path,
    recording_version,
)
from radarsim.io.replay_loader import ReplayLoader
from radarsim.io.scenario_loader import ScenarioLoader
from radarsim.physics.geometry import polar_from_enu
from radarsim.simulation.frame import (
    C_LIGHT,
    FrameState,
    PlotFrame,
    RadarFrame,
    TargetFrame,
    build_frame,
)

from .i18n import tr
from .thread_manager import SimulationThread

logger = logging.getLogger(__name__)

STOP_TIMEOUT_MS = 5000


class _SceneChange(QUndoCommand):
    """An edit of the scene, kept as the scene before it and after it."""

    def __init__(self, controller: "SimulationController", before, after, text: str):
        super().__init__(text)
        self._controller = controller
        self._before, self._after = before, after
        self._applied = True  # the edit was made before the command was pushed

    def redo(self) -> None:
        if self._applied:
            self._applied = False
            return
        self._controller._restore_scene(self._after)

    def undo(self) -> None:
        self._controller._restore_scene(self._before)


class SimulationController(QObject):
    frame = Signal(object)  # FrameState
    scenario_loaded = Signal(object)  # ScenarioConfig
    mode_changed = Signal(str)  # "live", "paused", "replay"
    notice = Signal(str, str)  # text, kind ("info", "ok", "warning", "error")
    recording_changed = Signal(bool)
    replay_position = Signal(float, float)  # time, duration
    replay_jumped = Signal()  # the replay moved to another time: displays start afresh
    settings_changed = Signal()  # the engine refused or altered a setting: re-read it
    dirty_changed = Signal(bool)  # the scene differs from the file it came from

    def __init__(self, output_dir: Path, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.output_dir = Path(output_dir)
        self.engine = None
        self.config = None
        self.scenario_path: Optional[str] = None
        self.thread: Optional[SimulationThread] = None
        self.latest: Optional[FrameState] = None
        self._paused = False
        self._speed = 1.0
        self._recorder: Optional[RecordingWriter] = None
        self._replay: Optional[Union[Recording, ReplayLoader]] = None
        self._replay_shown: Optional[float] = None  # replay time of the frame last sent
        self._replay_time = 0.0
        self._resume_after_replay = False
        self._dirty = False
        self.undo_stack = QUndoStack(self)
        self.undo_stack.setUndoLimit(100)
        self._change_start = None  # scene at the start of a drag
        self._include_rd_map = True
        self._include_range_profile = False
        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(33)
        self._replay_timer.timeout.connect(self._advance_replay)

    # ---------------------------------------------------------------- scenario

    def load_scenario(self, path: str) -> bool:
        """Build the new engine first; on failure the current run continues."""
        try:
            loader = ScenarioLoader(path)
            self._install(loader, path)
        except Exception as exc:
            logger.exception("Scenario load failed")
            self.notice.emit(tr("Could not load {name}: {error}").format(name=Path(path).name, error=exc), "error")
            return False
        for warning in loader.warnings:
            self.notice.emit(warning, "warning")
        return True

    def restart(self) -> None:
        """Rewind to t = 0 keeping the scene and settings as they are now."""
        self.submit(lambda engine: engine.reset())
        self.refresh()

    def refresh(self) -> None:
        """Publish the engine's present state at once (used while paused)."""
        if self.engine is None or self._replay is not None:
            return
        profile = self._include_range_profile
        self._on_frame(
            self.call(lambda engine: build_frame(engine, engine.dt, include_range_profile=profile))
        )

    @property
    def dirty(self) -> bool:
        return self._dirty

    def _set_dirty(self, dirty: bool) -> None:
        if dirty != self._dirty:
            self._dirty = dirty
            self.dirty_changed.emit(dirty)

    def new_scenario(self) -> None:
        """Empty scene around a default S-band surveillance radar."""
        data = {
            "scenario": {"name": "New scenario", "description": "", "duration_seconds": 300},
            "radar": {
                "name": "Surveillance radar",
                "frequency_hz": 3.0e9,
                "power_watts": 200e3,
                "prf_hz": 1000,
                "pulse_width_s": 1e-6,
                "antenna": {"gain_db": 35, "beamwidth_az_deg": 1.5, "beamwidth_el_deg": 3.0, "scan_rate_rpm": 12},
                "position": {"x_m": 0, "y_m": 0, "z_m": 20},
            },
            "targets": [],
        }
        self._install(ScenarioLoader.from_dict(data), None)

    def _install(self, loader: ScenarioLoader, path: Optional[str]) -> None:
        engine = loader.create_simulation_engine()
        self.close_replay(restart=False)
        self.stop_recording()
        self._stop_thread()
        self.engine, self.config, self.scenario_path = engine, loader.get_config(), path
        self.latest = None
        self.undo_stack.clear()
        self._change_start = None
        self._set_dirty(False)
        self.scenario_loaded.emit(self.config)
        self._start_thread()

    # ------------------------------------------------------------------ editor

    def begin_editing(self) -> None:
        """Pause and rewind so edits change the scenario's initial state."""
        self.pause()
        self.submit(lambda engine: engine.reset())

    # Every edit is one entry of the undo stack: the scene before and after it.

    def _restore_scene(self, snapshot) -> None:
        self.call(lambda engine: engine.restore_scene(snapshot))
        self._set_dirty(True)
        self.refresh()

    def begin_change(self) -> None:
        """Start of an edit made in many small steps (a drag): one undo entry."""
        if self._change_start is None and self.engine is not None:
            self._change_start = self.call(lambda engine: engine.scene_snapshot())

    def end_change(self, text: str) -> None:
        before, self._change_start = self._change_start, None
        if before is None:
            return
        after = self.call(lambda engine: engine.scene_snapshot())
        self.undo_stack.push(_SceneChange(self, before, after, text))
        self._set_dirty(True)

    def _edit(self, text: str, apply: Callable):
        """Apply ``apply(engine)`` as one undoable edit; inside a drag it joins the drag."""
        single = self._change_start is None
        if single:
            self.begin_change()
        result = self.call(apply)
        if single:
            self.end_change(text)
        self._set_dirty(True)
        self.refresh()
        return result

    def undo(self) -> None:
        self.undo_stack.undo()

    def redo(self) -> None:
        self.undo_stack.redo()

    def add_object(self, x_m: float, y_m: float) -> int:
        def apply(engine):
            from radarsim.physics.rcs import SwerlingModel
            from radarsim.simulation.objects import MotionModel, Target

            target_id = max((t.target_id for t in engine.targets), default=0) + 1
            radar = engine.radar.position
            heading = np.arctan2(radar[0] - x_m, radar[1] - y_m)  # toward the radar
            target = Target(
                target_id,
                position=np.array([x_m, y_m, 3000.0]),
                velocity=250.0 * np.array([np.sin(heading), np.cos(heading), 0.0]),
                rcs_m2=2.0,
                swerling_model=SwerlingModel.SWERLING_1,
                motion_model=MotionModel.CONSTANT_VELOCITY,
                name=f"Object {target_id}",
                target_type="aircraft",
                affiliation="hostile",
            )
            engine.add_target(target)
            return target_id

        return self._edit(tr("Place object"), apply)

    def edit_object(self, target_id: int, fields: dict) -> None:
        """
        Change an object at t = 0. Fields (SI units): name, affiliation, rcs_m2,
        swerling, altitude_m, speed_mps, heading_deg, turn_rate_deg_s,
        position (x, y), velocity (vx, vy), waypoints (list of (x, y, z)),
        load_factor_g.
        """

        def apply(engine):
            import copy as _copy

            from radarsim.physics.rcs import SwerlingModel
            from radarsim.simulation.objects import MotionModel

            target = next((t for t in engine.targets if t.target_id == target_id), None)
            if target is None:
                return
            state = target.state
            if "name" in fields and fields["name"].strip():
                target.name = fields["name"].strip()
            if "affiliation" in fields:
                target.affiliation = fields["affiliation"]
            if "rcs_m2" in fields:
                target.rcs_mean = fields["rcs_m2"]
            if "swerling" in fields:
                target.swerling_model = SwerlingModel(fields["swerling"])
            if "altitude_m" in fields:
                state.position[2] = fields["altitude_m"]
            if "position" in fields:
                state.position[0], state.position[1] = fields["position"]
            if "velocity" in fields:
                state.velocity[0], state.velocity[1] = fields["velocity"]
            speed = float(np.hypot(state.velocity[0], state.velocity[1]))
            heading = float(np.arctan2(state.velocity[0], state.velocity[1]))
            speed = fields.get("speed_mps", speed)
            heading = np.radians(fields["heading_deg"]) if "heading_deg" in fields else heading
            state.velocity = np.array([speed * np.sin(heading), speed * np.cos(heading), state.velocity[2]])
            if "turn_rate_deg_s" in fields:
                target.turn_rate_rad_s = np.radians(fields["turn_rate_deg_s"])
                if target.turn_rate_rad_s != 0.0:
                    target.set_waypoints(())  # a fixed turn and a route exclude each other
            if "load_factor_g" in fields:
                target.load_factor_g = max(float(fields["load_factor_g"]), 1.01)
            if "waypoints" in fields:
                target.set_waypoints(fields["waypoints"])
                if target.waypoints:
                    target.turn_rate_rad_s = 0.0
            if target.waypoints and speed > 0.0:
                target.motion_model = MotionModel.ROUTE
            elif target.turn_rate_rad_s != 0.0:
                target.motion_model = MotionModel.COORDINATED_TURN
            elif speed > 0.0:
                target.motion_model = MotionModel.CONSTANT_VELOCITY
            else:
                target.motion_model = MotionModel.STATIC
            engine._initial_target_states[target_id] = _copy.deepcopy(state)

        self._edit(tr("Edit object"), apply)

    def add_waypoint(self, target_id: int, x_m: float, y_m: float) -> None:
        """Append a waypoint at the object's present height."""
        target = self.latest.target(target_id) if self.latest is not None else None
        if target is None:
            return
        points = [tuple(p) for p in target.waypoints] + [(x_m, y_m, target.altitude)]
        self.edit_object(target_id, {"waypoints": points})

    def remove_object(self, target_id: int) -> None:
        self._edit(tr("Delete object"), lambda engine: engine.remove_target(target_id))

    def export_report(self, path: str) -> bool:
        from radarsim.io.report import build_report, write_report

        name = self.config.name if self.config else ""
        try:
            report = self.call(lambda engine: build_report(engine, name))
            write_report(report, path)
        except Exception as exc:
            self.notice.emit(tr("Could not write the report: {error}").format(error=exc), "error")
            return False
        self.notice.emit(tr("Report saved to {name}").format(name=Path(path).name), "ok")
        return True

    @property
    def terrain(self):
        return self.engine.terrain if self.engine is not None else None

    def export_scenario(self, path: str, name: str) -> bool:
        duration = self.config.duration_s if self.config else None
        try:
            ok = self.call(
                lambda engine: export_scenario_to_yaml(engine, path, name, duration_s=duration)
            )
        except Exception as exc:
            self.notice.emit(tr("Could not save the scenario: {error}").format(error=exc), "error")
            return False
        self.notice.emit(
            tr("Scenario saved to {name}").format(name=Path(path).name)
            if ok
            else tr("Could not save the scenario: {error}").format(error=Path(path).name),
            "ok" if ok else "error",
        )
        if ok:
            self.scenario_path = path
            self._set_dirty(False)
        return bool(ok)

    # ----------------------------------------------------------------- running

    def _start_thread(self) -> None:
        self.thread = SimulationThread(self.engine, parent=self)
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.paused_changed.connect(self._on_paused)
        self.thread.error.connect(lambda message: self.notice.emit(message, "error"))
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.set_speed(self._speed)
        self.thread.set_include_rd_map(self._include_rd_map)
        self.thread.set_include_range_profile(self._include_range_profile)
        if self._paused:
            self.thread.pause()
        self.thread.start()
        self.mode_changed.emit("paused" if self._paused else "live")
        if self._paused:
            self.submit(lambda engine: None)  # publish the initial picture

    def _stop_thread(self) -> None:
        thread, self.thread = self.thread, None
        if thread is None:
            return
        thread.frame_ready.disconnect(self._on_frame)
        thread.paused_changed.disconnect(self._on_paused)
        thread.stop()
        if not thread.wait(STOP_TIMEOUT_MS):
            logger.warning("Simulation thread did not stop in time")

    def shutdown(self) -> None:
        self.stop_recording()
        self.close_replay(restart=False)
        self._stop_thread()

    def _on_frame(self, frame: FrameState) -> None:
        self.latest = frame
        if self._recorder is not None:
            self._write_recording(frame)
        self.frame.emit(frame)

    def _on_paused(self, paused: bool) -> None:
        self._paused = paused
        self.mode_changed.emit("paused" if paused else "live")

    def play(self) -> None:
        if self._replay is not None:
            self._replay_timer.start()
            self.mode_changed.emit("replay")
            return
        self._paused = False
        if self.thread:
            self.thread.resume()

    def pause(self) -> None:
        if self._replay is not None:
            self._replay_timer.stop()
            self.mode_changed.emit("replay")
            return
        self._paused = True
        if self.thread:
            self.thread.pause()

    def toggle(self) -> None:
        if self._replay is not None:
            self.pause() if self._replay_timer.isActive() else self.play()
        elif self._paused:
            self.play()
        else:
            self.pause()

    def step(self) -> None:
        if self.thread and self._paused:
            self.thread.step_once()

    def set_speed(self, factor: float) -> None:
        self._speed = factor
        if self.thread:
            self.thread.set_speed(factor)

    @property
    def paused(self) -> bool:
        return self._paused if self._replay is None else not self._replay_timer.isActive()

    @property
    def speed(self) -> float:
        return self._speed

    def submit(self, command: Callable) -> None:
        if self.thread is not None:
            self.thread.submit(command)
        elif self.engine is not None:
            command(self.engine)

    def call(self, command: Callable):
        if self.thread is not None:
            return self.thread.call_sync(command)
        return command(self.engine)

    def set_radar(self, **values) -> None:
        """Set radar attributes by name (SI units)."""

        names = {"beamwidth_az_rad": "beamwidth_rad"}

        def apply(engine):
            engine = engine.viewed_engine  # the radar on display
            radar = engine.radar
            before = {key: getattr(radar, names.get(key, key)) for key in values}
            for key, value in values.items():
                setattr(radar, names.get(key, key), value)
            self._undo_if_invalid(
                engine, lambda: [setattr(radar, names.get(k, k), v) for k, v in before.items()]
            )

        self.submit(apply)

    def set_engine(self, **values) -> None:
        """Set engine attributes by name (clutter_enabled, mti_enabled, ...)."""

        def apply(leader):
            # Weather, ground and processing are set for every radar of a network.
            for engine in leader.network_engines:
                before = {key: getattr(engine, key) for key in values}
                for key, value in values.items():
                    setattr(engine, key, value)
                self._undo_if_invalid(
                    engine, lambda e=engine, b=before: [setattr(e, k, v) for k, v in b.items()]
                )

        self.submit(apply)

    def select_radar(self, index: int) -> None:
        """Show the network through another of its radars."""

        def apply(engine):
            engine.view_index = int(index)

        self.submit(apply)
        self.settings_changed.emit()

    def _undo_if_invalid(self, engine, undo: Callable) -> None:
        """Runs on the simulation thread right after a setting was applied."""
        problems = engine.configuration_problems()
        if problems:
            undo()
            self.notice.emit(problems[0], "warning")
            self.settings_changed.emit()

    def set_tracker(self, filter_type: Optional[str] = None, association: Optional[str] = None) -> None:
        """Change the track filter or the association rule; the tracks start afresh."""

        def apply(leader):
            for engine in leader.network_engines:
                manager = engine.track_manager
                if filter_type is not None:
                    manager.filter_type = filter_type
                if association is not None:
                    manager.association = association
                manager.clear()

        self.submit(apply)

    def set_cfar(self, cfar_type: Optional[str], reference_cells: int = 16) -> None:
        from radarsim.simulation.engine import CFARConfig

        config = CFARConfig(cfar_type, reference_cells) if cfar_type else None
        self.set_engine(cfar=config)

    def set_ecm(self, active: bool, technique: str = "per_target") -> None:
        self.submit(lambda engine: engine.set_ecm_mode(active, technique))

    def set_pulse_doppler(self, enabled: bool, mti_order: int = 0) -> None:
        self.submit(
            lambda engine: engine.viewed_engine.set_pulse_doppler_mode(enabled, 64, None, mti_order)
        )
        self.settings_changed.emit()

    def set_include_rd_map(self, include: bool) -> None:
        self._include_rd_map = include
        if self.thread:
            self.thread.set_include_rd_map(include)

    def set_include_range_profile(self, include: bool) -> None:
        """Ask for the A-scope's range profile with every frame (only while it is shown)."""
        self._include_range_profile = include
        if self.thread:
            self.thread.set_include_range_profile(include)
            if include:
                self.refresh()

    # --------------------------------------------------------------- recording

    def start_recording(self) -> None:
        """Record every frame from now on to a new file in the output directory."""
        if self._recorder is not None or self.engine is None:
            return
        name = self.config.name if self.config else ""
        try:
            description, seed, dt = self.call(
                lambda engine: (scenario_dict(engine, name), engine.seed, engine.dt)
            )
            recorder = RecordingWriter(
                str(default_recording_path(str(self.output_dir), name)), description, seed=seed, dt=dt
            )
        except Exception as exc:
            logger.exception("Recording could not start")
            self.notice.emit(tr("Could not start recording: {error}").format(error=exc), "error")
            self.recording_changed.emit(False)
            return
        self._recorder = recorder
        self.recording_changed.emit(True)
        self.notice.emit(tr("Recording started"), "info")

    def _write_recording(self, frame: FrameState) -> None:
        assert self._recorder is not None
        try:
            self._recorder.write(frame)
        except Exception as exc:  # a full disk must not stop the simulation
            logger.exception("Recording failed")
            recorder, self._recorder = self._recorder, None
            try:
                recorder.close()
            except Exception:
                logger.exception("Recording could not be closed")
            self.notice.emit(tr("Recording stopped: {error}").format(error=exc), "error")
            self.recording_changed.emit(False)

    def stop_recording(self) -> Optional[str]:
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return None
        path: Optional[str] = None
        try:
            frames = recorder.frames_written
            path = recorder.close()
            if frames == 0:
                Path(path).unlink(missing_ok=True)  # nothing was recorded
                path = None
        except Exception as exc:
            logger.exception("Recording could not be written")
            self.notice.emit(tr("Could not save the recording: {error}").format(error=exc), "error")
            path = None
        self.recording_changed.emit(False)
        if path:
            self.notice.emit(tr("Recording saved: {name}").format(name=Path(path).name), "ok")
        return path

    @property
    def recording(self) -> bool:
        return self._recorder is not None

    # ------------------------------------------------------------------ replay

    def open_replay(self, path: str) -> bool:
        try:
            # Format 2 holds the frames themselves; format 1 (RadarSim 4) only
            # the ground truth, from which a simpler picture is rebuilt.
            replay: Union[Recording, ReplayLoader] = (
                Recording(path) if recording_version(path) >= 2 else ReplayLoader(path)
            )
        except Exception as exc:
            self.notice.emit(tr("Could not open the recording: {error}").format(error=exc), "error")
            return False
        self.stop_recording()
        if self._replay is not None:
            self._replay_timer.stop()
            self._replay.close()
        else:
            self._resume_after_replay = not self._paused
        if self.thread:
            self.thread.pause()
        self._replay = replay
        self._replay_time = 0.0
        self._replay_shown = None
        self.mode_changed.emit("replay")
        self._emit_replay_frame()
        self._replay_timer.start()
        return True

    def close_replay(self, restart: bool = True) -> None:
        if self._replay is None:
            return
        self._replay_timer.stop()
        self._replay.close()
        self._replay = None
        if restart and self.thread and self._resume_after_replay:
            self._paused = False
            self.thread.resume()
        self.mode_changed.emit("paused" if self._paused else "live")
        if restart:
            self.refresh()

    @property
    def replaying(self) -> bool:
        return self._replay is not None

    def _recorded_frame(self, recording: Recording) -> FrameState:
        """
        The recorded frame for the replay time. Playing on, it carries the plots
        and events made since the frame before; after a jump the displays are
        told to start afresh and get the plots of the last seconds and every
        event so far.
        """
        index = recording.index_at(self._replay_time)
        now = float(recording.times[index])
        last = self._replay_shown
        if last is not None and last <= now <= last + 2.0:
            frame = recording.frame(index, plots_since=last, events_since=last)
        else:
            self.replay_jumped.emit()
            frame = recording.frame(index, plots_since=now - REPLAY_PLOT_WINDOW_S, events_since=-np.inf)
        self._replay_shown = now
        return frame

    def seek(self, time_s: float) -> None:
        if self._replay is not None:
            self._replay_time = min(max(time_s, 0.0), self._replay.duration)
            self._emit_replay_frame()

    def _advance_replay(self) -> None:
        self._replay_time += self._replay_timer.interval() / 1000.0 * self._speed
        if self._replay_time >= self._replay.duration:
            self._replay_time = self._replay.duration
            self._replay_timer.stop()
        self._emit_replay_frame()

    def _emit_replay_frame(self) -> None:
        assert self._replay is not None
        try:
            if isinstance(self._replay, Recording):
                frame = self._recorded_frame(self._replay)
            else:
                state = self._replay.get_state_at_time(self._replay_time)
                frame = _frame_from_replay(state, self._replay, self.latest)
        except Exception as exc:
            logger.exception("Replay failed")
            self.notice.emit(tr("The recording could not be played: {error}").format(error=exc), "error")
            self.close_replay()
            return
        self.latest = frame
        self.frame.emit(frame)
        self.replay_position.emit(self._replay_time, self._replay.duration)


REPLAY_PLOT_WINDOW_S = 15.0  # plots shown again after a jump: one slow scan


def _stable_id(target_id) -> int:
    """Integer id for a recorded target; the same in every run, unlike ``hash``."""
    text = str(target_id)
    return int(text) if text.isdigit() else zlib.crc32(text.encode("utf-8")) % 100_000


def _frame_from_replay(state, replay: ReplayLoader, template: Optional[FrameState]) -> FrameState:
    radar_position = tuple(float(v) for v in replay._radar_position)
    if template is not None:
        radar = replace(
            template.radar,
            position=radar_position,
            antenna_azimuth=float(state.beam_azimuth_rad),
            swept_legs=(),
        )
    else:
        radar = RadarFrame(
            name="Replay",
            position=radar_position,
            antenna_azimuth=float(state.beam_azimuth_rad),
            swept_legs=(),
            scan_type="circular",
            sector=(-1.0, 1.0),
            beamwidth_az=np.radians(2.0),
            beamwidth_el=np.radians(3.0),
            scan_rate_rpm=6.0,
            frequency_hz=float(state.frequency_hz),
            power_watts=float(state.power_watts),
            prf_hz=1000.0,
            pulse_width_s=1e-6,
            bandwidth_hz=1e6,
            unambiguous_range_m=C_LIGHT / 2000.0,
            range_resolution_m=150.0,
        )
    targets: List[TargetFrame] = []
    for t in state.targets:
        position = np.asarray(t.position, dtype=float)
        rng, az, el = polar_from_enu(position - np.asarray(radar_position))
        targets.append(
            TargetFrame(
                target_id=_stable_id(t.target_id),
                name=t.name,
                target_type=t.target_type,
                affiliation=getattr(t, "affiliation", "unknown"),
                position=tuple(float(v) for v in position),
                velocity=tuple(float(v) for v in t.velocity),
                speed=float(t.speed_mps),
                heading=float(np.arctan2(t.velocity[0], t.velocity[1])),
                altitude=float(position[2]),
                range_m=rng,
                azimuth=az,
                elevation=el,
                radial_velocity=0.0,
                rcs_m2=float(t.rcs_m2),
                snr_db=float(t.snr_db),
                pd=0.0,
                looked_at=bool(t.is_detected),
                detected=bool(t.is_detected),
                last_look_detected=bool(t.is_detected),
                last_look_time=float(state.time) if t.is_detected else float("nan"),
                measured_position=tuple(float(v) for v in position) if t.is_detected else None,
                swerling_case=1,
                turn_rate=0.0,
                masked=False,
                jammer_active=bool(t.has_jammer),
                ecm_type="",
                jammer_loss_db=0.0,
                clutter_loss_db=0.0,
            )
        )
    return FrameState(
        time=float(state.time),
        dt=0.033,
        radar=radar,
        targets=tuple(targets),
        tracks=(),
        false_targets=(),
        events=(),
        plots=tuple(
            PlotFrame(float(state.time), t.target_id, t.position, t.range_m, t.azimuth, t.snr_db)
            for t in targets
            if t.detected
        ),
    )
