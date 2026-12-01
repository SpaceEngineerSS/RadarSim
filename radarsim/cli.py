"""
Command-line scenario runner (no GUI).

    radarsim --headless escort_jamming --duration 120 --seed 7
    radarsim --headless my_scenario.yaml --out looks.csv

Prints one line per object (looks, detections, empirical Pd, first detection,
median SNR) and the final track picture. ``--out`` writes every detection
opportunity as CSV (or JSON when the file name ends in .json).
"""

import csv
import json
import sys
import time
from typing import Dict, List, Optional, TextIO

import numpy as np

from radarsim.io.scenario_loader import ScenarioLoader, builtin_scenarios, resolve_scenario
from radarsim.simulation.engine import DetectionResult


def _print_radar_table(engine, stream: TextIO) -> None:
    """Looks, detections and tracks of one radar."""
    looks_by_target: Dict[int, List[DetectionResult]] = {}
    for result in engine.log.detection_history:
        looks_by_target.setdefault(result.target_id, []).append(result)
    print(
        f"{'object':<26}{'looks':>7}{'det':>6}{'Pd':>7}{'first det [s]':>15}{'median SNR [dB]':>17}",
        file=stream,
    )
    for target in engine.targets:
        looks = looks_by_target.get(target.target_id, [])
        detections = [r for r in looks if r.is_detected]
        pd = len(detections) / len(looks) if looks else 0.0
        first = f"{detections[0].time:.1f}" if detections else "-"
        snr = f"{np.median([r.snr_db for r in looks]):.1f}" if looks else "-"
        print(
            f"{target.name[:25]:<26}{len(looks):>7}{len(detections):>6}{pd:>7.2f}{first:>15}{snr:>17}",
            file=stream,
        )
    confirmed = [t for t in engine.tracks if t.status.value == "confirmed"]
    print(f"tracks: {len(engine.tracks)} ({len(confirmed)} confirmed)", file=stream)


def run_headless(
    scenario_path: str,
    duration_s: Optional[float] = None,
    seed: Optional[int] = None,
    out_path: Optional[str] = None,
    stream: Optional[TextIO] = None,
    record_path: Optional[str] = None,
) -> int:
    """
    Run a scenario without the GUI; returns a process exit code.

    ``out_path`` takes the looks as a table (.csv or .json); ``record_path``
    takes a recording of every step (.h5) that the desktop interface can replay.
    """
    if stream is None:
        stream = sys.stdout
    loader = ScenarioLoader(resolve_scenario(scenario_path))
    for warning in loader.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    config = loader.get_config()
    assert config is not None  # the loader parsed the file in its constructor
    engine = loader.create_simulation_engine()
    if seed is not None:
        engine.seed = seed
    duration = config.duration_s if duration_s is None else duration_s

    started = time.perf_counter()
    if record_path:
        from radarsim.io.exporter import scenario_dict
        from radarsim.io.recording import RecordingWriter
        from radarsim.simulation.frame import build_frame

        description = scenario_dict(engine, config.name, config.description, duration)
        with RecordingWriter(record_path, description, seed=engine.seed, dt=engine.dt) as recorder:
            for _ in range(int(round(duration / engine.dt))):
                engine.step()
                recorder.write(build_frame(engine, engine.dt, include_rd_map=False))
        log = engine.log
    else:
        log = engine.run(duration)
    elapsed = time.perf_counter() - started

    print(f"{config.name}  ({duration:g} s simulated in {elapsed:.2f} s)", file=stream)
    for member in engine.network_engines:
        if engine.peers:
            print(f"\n{member.radar.radar_id}", file=stream)
        _print_radar_table(member, stream)

    if engine.peers and engine.network is not None:
        shared = [t for t in engine.fused_tracks if len(set(t.source_nodes)) > 1]
        print(
            f"\nnetwork: {len(engine.fused_tracks)} fused tracks ({len(shared)} held by more than "
            f"one radar), link delay {engine.network.latency.delay_s * 1000.0:g} ms",
            file=stream,
        )
        for fix in engine.jammer_fixes:
            where = f"({fix.position[0] / 1000.0:.1f}, {fix.position[1] / 1000.0:.1f}) km"
            if fix.ambiguous:
                print(f"bearings cross at {where}: jammer or ghost", file=stream)
            else:
                print(
                    f"jammer J{fix.fix_id} at {where} +/- {fix.sigma_m / 1000.0:.1f} km"
                    f"  [{', '.join(sorted(set(fix.node_ids)))}]",
                    file=stream,
                )

    if out_path:
        rows = [r.to_dict() for r in log.detection_history]
        if out_path.lower().endswith(".json"):
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1, default=float)
        elif rows:
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        print(f"wrote {len(rows)} looks to {out_path}", file=stream)
    if record_path:
        print(f"recorded {int(round(duration / engine.dt))} frames to {record_path}", file=stream)
    return 0


def add_headless_arguments(parser) -> None:
    parser.add_argument(
        "--headless", action="store_true", help="run the scenario without the GUI"
    )
    parser.add_argument("--duration", type=float, default=None, help="simulated time [s]")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument("--out", default=None, help="write looks to a .csv or .json file")
    parser.add_argument(
        "--record", default=None, metavar="FILE.h5", help="record the run for replay in the interface"
    )
    parser.add_argument(
        "--list", action="store_true", help="list the built-in scenarios and exit"
    )


def list_scenarios(stream: Optional[TextIO] = None) -> int:
    stream = stream or sys.stdout
    for path in builtin_scenarios():
        name = ScenarioLoader(str(path)).get_scenario_name()
        print(f"{path.stem:<30}{name}", file=stream)
    return 0


__all__: List[str] = ["run_headless", "add_headless_arguments", "list_scenarios"]
