"""Headless command-line scenario runner."""

import csv
import io
from pathlib import Path

import pytest

from radarsim.__main__ import main
from radarsim.cli import run_headless

SCENARIOS = Path(__file__).parents[1] / "radarsim" / "scenarios"


def test_headless_run_prints_summary_and_writes_csv(tmp_path):
    out = tmp_path / "looks.csv"
    stream = io.StringIO()
    code = run_headless(
        str(SCENARIOS / "basic_tracking.json"), duration_s=30, seed=1,
        out_path=str(out), stream=stream,
    )
    text = stream.getvalue()
    assert code == 0
    assert "Target 1" in text and "confirmed" in text
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert rows and {"target_id", "snr_db", "is_detected"} <= set(rows[0])


def test_main_dispatches_headless_without_qt(capsys):
    assert main(["--headless", str(SCENARIOS / "basic_tracking.json"), "--duration", "5"]) == 0
    assert "Basic Tracking" in capsys.readouterr().out


def test_version_flag_prints_package_version(capsys):
    import pytest

    from radarsim import __version__
    from radarsim.__main__ import main

    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_headless_run_records_for_replay(tmp_path):
    pytest.importorskip("h5py")
    from radarsim.io.recording import Recording

    path = tmp_path / "run.h5"
    stream = io.StringIO()
    code = run_headless(
        str(SCENARIOS / "basic_tracking.json"), duration_s=20.0, seed=3, stream=stream, record_path=str(path)
    )
    assert code == 0 and "recorded" in stream.getvalue()
    recording = Recording(str(path))
    assert recording.seed == 3
    assert recording.frame_count == round(20.0 / recording.dt)
    assert abs(recording.duration + recording.dt - 20.0) < 1e-6
    assert len(recording.plots) > 0 and len(recording.tracks) > 0


def test_main_takes_the_record_option(tmp_path, capsys):
    pytest.importorskip("h5py")
    path = tmp_path / "main.h5"
    assert main(["--headless", "basic_tracking", "--duration", "3", "--record", str(path)]) == 0
    assert path.exists() and "recorded" in capsys.readouterr().out


def test_headless_run_writes_the_looks_as_json(tmp_path):
    import json

    out = tmp_path / "looks.json"
    stream = io.StringIO()
    assert run_headless("basic_tracking", duration_s=20, seed=1, out_path=str(out), stream=stream) == 0
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert rows and {"target_id", "snr_db", "is_detected"} <= set(rows[0])
    assert f"wrote {len(rows)} looks" in stream.getvalue()


def test_same_seed_prints_the_same_table():
    """Apart from the first line, which holds the time the run took."""
    def table(seed):
        stream = io.StringIO()
        run_headless("basic_tracking", duration_s=30, seed=seed, stream=stream)
        return stream.getvalue().split("\n", 1)[1]  # the first line holds the wall-clock time

    assert table(5) == table(5)


def test_network_run_prints_every_radar_and_the_fused_picture():
    from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario

    engine = ScenarioLoader(resolve_scenario("radar_network")).create_simulation_engine()
    stream = io.StringIO()
    assert run_headless("radar_network", duration_s=60, seed=2, stream=stream) == 0
    text = stream.getvalue()
    for member in engine.network_engines:
        assert f"\n{member.radar.radar_id}\n" in text
    assert "network: " in text and "fused tracks" in text
    assert "jammer J" in text or "bearings cross" in text


def test_list_prints_every_built_in_scenario(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    names = sorted(p.stem for p in SCENARIOS.iterdir() if p.suffix in (".json", ".yaml"))
    assert [line.split()[0] for line in out.strip().splitlines()] == names


def test_unknown_scenario_and_headless_without_one_are_usage_errors(capsys):
    import pytest

    with pytest.raises(SystemExit) as exit_info:
        main(["no_such_scenario"])
    assert exit_info.value.code == 2
    assert "no_such_scenario" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exit_info:
        main(["--headless"])
    assert exit_info.value.code == 2
    assert "needs a scenario" in capsys.readouterr().err
