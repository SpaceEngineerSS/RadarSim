"""Simulation thread: command queue, pause/step, fixed-step timing, errors."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from radarsim.io.scenario_loader import ScenarioLoader  # noqa: E402
from radarsim.simulation.frame import FrameState  # noqa: E402
from radarsim.ui.thread_manager import (  # noqa: E402
    MAX_CATCH_UP_S,
    SimulationThread,
    SimulationWorker,
    steps_due,
)


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def _wait(app, condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def running(application):
    engine = ScenarioLoader("radarsim/scenarios/basic_tracking.json").create_simulation_engine()
    thread = SimulationThread(engine)
    frames = []
    thread.frame_ready.connect(frames.append)
    thread.start()
    assert _wait(application, lambda: frames)
    yield thread, frames
    thread.stop()
    assert thread.wait(5000)


def test_frames_are_immutable_snapshots(running):
    _thread, frames = running
    assert isinstance(frames[-1], FrameState)
    with pytest.raises(Exception):
        frames[-1].time = 0.0


def test_submit_runs_between_steps(application, running):
    thread, _ = running
    thread.submit(lambda engine: setattr(engine.radar, "power_watts", 123e3))
    assert _wait(application, lambda: thread.engine.radar.power_watts == 123e3)


def test_call_sync_returns_and_reraises(running):
    thread, _ = running
    assert thread.call_sync(lambda engine: len(engine.targets)) == 3

    def boom(_engine):
        raise RuntimeError("bad command")

    with pytest.raises(RuntimeError, match="bad command"):
        thread.call_sync(boom)


class _Loop:
    """A worker whose loop runs on this thread against a clock the test advances."""

    def __init__(self, tick_s=0.004):
        engine = ScenarioLoader("radarsim/scenarios/basic_tracking.json").create_simulation_engine()
        self.worker = SimulationWorker(engine)
        self.engine = engine
        self.now = 100.0
        self.tick_s = tick_s
        self.left = 0
        self.frames = []
        self.worker.frame_ready.connect(self.frames.append)
        self.worker.clock = lambda: self.now
        self.worker.sleep = self._sleep

    def _sleep(self, _seconds):
        self.now += self.tick_s
        self.left -= 1
        if self.left <= 0:
            self.worker.stop()

    def run(self, passes):
        self.left = passes
        self.worker._stop_requested = False
        self.worker.run()


def test_steps_owed_for_elapsed_time():
    assert steps_due(0.0, 0.05, 0.02, 1.0) == (2, pytest.approx(0.01))
    assert steps_due(0.01, 0.01, 0.02, 1.0) == (1, pytest.approx(0.0))
    assert steps_due(0.0, 0.004, 0.02, 1.0) == (0, pytest.approx(0.004))
    # Four times the speed owes four times the steps.
    assert steps_due(0.0, 0.05, 0.02, 4.0)[0] == 10
    # A stall is not caught up beyond the budget.
    assert steps_due(0.0, 30.0, 0.02, 1.0)[0] == round(MAX_CATCH_UP_S / 0.02)


@pytest.mark.parametrize("speed", [1.0, 4.0])
def test_simulated_time_follows_the_clock_in_fixed_steps(application, speed):
    loop = _Loop()
    loop.worker.set_speed(speed)
    loop.run(passes=500)  # 2 s on the loop's clock
    dt = loop.engine.dt
    wall = 500 * loop.tick_s
    # Less than one step and one pass of the loop behind the clock.
    assert loop.engine.current_time == pytest.approx(wall * speed, abs=dt + loop.tick_s * speed + 1e-9)
    steps = loop.engine.current_time / dt
    assert steps == pytest.approx(round(steps), abs=1e-6)
    assert loop.frames and loop.frames[-1].time <= loop.engine.current_time


def test_pause_freezes_and_step_advances_one_step(application):
    loop = _Loop()
    loop.run(passes=50)
    frozen = loop.engine.current_time
    assert frozen > 0.0
    loop.worker.pause()
    loop.run(passes=200)
    assert loop.engine.current_time == frozen
    loop.worker.step_once()
    loop.run(passes=5)
    assert loop.engine.current_time == pytest.approx(frozen + loop.engine.dt)
    assert loop.frames[-1].time == pytest.approx(loop.engine.current_time)


def test_resuming_does_not_make_up_for_the_pause(application):
    loop = _Loop()
    loop.worker.pause()
    loop.run(passes=500)
    loop.worker.resume()
    loop.run(passes=10)
    assert loop.engine.current_time <= 10 * loop.tick_s + loop.engine.dt


def test_a_stop_before_the_loop_has_begun_is_not_lost(application):
    engine = ScenarioLoader("radarsim/scenarios/basic_tracking.json").create_simulation_engine()
    for _ in range(20):
        thread = SimulationThread(engine)
        thread.start()
        thread.stop()
        assert thread.wait(5000)


def test_step_error_pauses_and_reports(application, running):
    thread, _ = running
    errors = []
    thread.error.connect(errors.append)
    thread.submit(lambda engine: engine.targets.append(None))
    assert _wait(application, lambda: errors)
    assert thread.is_paused
    thread.call_sync(lambda engine: engine.targets.pop())


def test_commands_apply_immediately_when_not_running(application):
    engine = ScenarioLoader("radarsim/scenarios/basic_tracking.json").create_simulation_engine()
    thread = SimulationThread(engine)
    thread.submit(lambda e: setattr(e.radar, "prf_hz", 2500.0))
    assert engine.radar.prf_hz == 2500.0
