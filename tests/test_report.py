"""Run reports: what they count, and the JSON and CSV files written from them."""

import csv
import json

import pytest

from radarsim.io.report import build_report, write_report
from radarsim.io.scenario_loader import ScenarioLoader, resolve_scenario


def run(name, seconds, seed=3):
    engine = ScenarioLoader(resolve_scenario(name)).create_simulation_engine()
    engine.seed = seed
    for _ in range(int(round(seconds / engine.dt))):
        engine.step()
    return engine


@pytest.fixture(scope="module")
def engine():
    return run("basic_tracking", 60.0)


@pytest.fixture(scope="module")
def report(engine):
    return build_report(engine, "Basic tracking")


def test_report_counts_the_looks_of_the_log(engine, report):
    assert report["scenario"] == "Basic tracking"
    assert report["seed"] == 3
    assert report["simulated_time_s"] == pytest.approx(engine.current_time)
    assert [row["id"] for row in report["objects"]] == [t.target_id for t in engine.targets]
    history = engine.log.detection_history
    assert sum(row["looks"] for row in report["objects"]) == len(history)
    assert sum(row["detections"] for row in report["objects"]) == sum(r.is_detected for r in history)


def test_report_rows_agree_with_the_log_of_each_object(engine, report):
    for row in report["objects"]:
        looks = [r for r in engine.log.detection_history if r.target_id == row["id"]]
        hits = [r for r in looks if r.is_detected]
        assert row["looks"] == len(looks) > 0
        assert row["pd_empirical"] == pytest.approx(len(hits) / len(looks))
        if hits:
            assert row["first_detection_s"] == hits[0].time == min(r.time for r in hits)
            assert row["first_detection_range_km"] == pytest.approx(hits[0].true_range_m / 1000)
        else:
            assert row["first_detection_s"] is None and row["first_detection_range_km"] is None
        snrs = sorted(r.snr_db for r in looks)
        assert snrs[0] <= row["median_snr_db"] <= snrs[-1]


def test_report_holds_the_tracks_and_events_of_the_run(engine, report):
    assert [t["id"] for t in report["tracks"]] == [int(t.id) for t in engine.tracks]
    assert len(report["tracks"]) > 0
    assert len(report["events"]) == len(engine.event_log) > 0
    assert {"time", "kind", "message", "target_id", "track_id"} <= set(report["events"][0])
    assert "network" not in report


def test_an_object_never_looked_at_has_no_statistics():
    engine = ScenarioLoader(resolve_scenario("basic_tracking")).create_simulation_engine()
    report = build_report(engine)
    assert all(row["looks"] == 0 and row["pd_empirical"] is None for row in report["objects"])
    assert all(row["median_snr_db"] is None for row in report["objects"])
    assert report["tracks"] == [] and report["events"] == []


def test_json_report_reads_back_unchanged(report, tmp_path):
    path = tmp_path / "run.json"
    write_report(report, str(path))
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(report))


def test_csv_report_has_a_table_of_objects_and_a_table_of_events(report, tmp_path):
    path = tmp_path / "run.CSV"
    write_report(report, str(path))
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "# Basic tracking"
    assert rows[1] == list(report["objects"][0].keys())
    objects = rows[2 : 2 + len(report["objects"])]
    assert [row[1] for row in objects] == [row["name"] for row in report["objects"]]
    assert [int(row[4]) for row in objects] == [row["looks"] for row in report["objects"]]
    blank = 2 + len(report["objects"])
    assert rows[blank] == []
    assert rows[blank + 1] == ["time_s", "event", "message", "target_id", "track_id"]
    events = rows[blank + 2 :]
    assert len(events) == len(report["events"])
    assert events[0][1] == report["events"][0]["kind"]


def test_network_report_lists_radars_fused_tracks_and_jammer_fixes():
    engine = run("radar_network", 60.0)
    network = build_report(engine, "Radar network")["network"]
    assert len(network["radars"]) == len(engine.network_engines) >= 2
    assert len({radar["name"] for radar in network["radars"]}) == len(network["radars"])
    for radar, member in zip(network["radars"], engine.network_engines):
        assert radar["looks"] == member.log.total_opportunities >= radar["detections"] >= 0
    assert network["link_delay_ms"] >= 0.0
    assert len(network["fused_tracks"]) == len(engine.fused_tracks) > 0
    names = {radar["name"] for radar in network["radars"]}
    for track in network["fused_tracks"]:
        assert set(track["radars"]) <= names
    assert len(network["jammer_fixes"]) == len(engine.jammer_fixes)
    for fix in network["jammer_fixes"]:
        assert fix["sigma_m"] > 0.0 and len(fix["radars"]) >= 2
