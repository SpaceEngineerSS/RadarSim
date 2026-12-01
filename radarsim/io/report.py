"""
Run reports.

``build_report`` summarises a run (per-object looks, detections, first
detection, median SNR, the final track picture and the event log);
``write_report`` saves it as JSON, or as CSV (one summary table followed by the
event table) when the file name ends in ``.csv``.
"""

import csv
import json
from typing import Any, Dict

import numpy as np


def build_report(engine, scenario_name: str = "") -> Dict[str, Any]:
    """
    Summary of what ``engine`` has simulated so far, as a mapping ready for JSON:
    looks, detections and first detection per object, the tracks as they are
    now, the event log and, with several radars, the fused picture.
    """
    looks: Dict[int, list] = {}
    for result in engine.log.detection_history:
        looks.setdefault(result.target_id, []).append(result)
    objects = []
    for target in engine.targets:
        history = looks.get(target.target_id, [])
        detections = [r for r in history if r.is_detected]
        objects.append(
            {
                "id": target.target_id,
                "name": target.name,
                "type": target.target_type,
                "affiliation": target.affiliation,
                "looks": len(history),
                "detections": len(detections),
                "pd_empirical": len(detections) / len(history) if history else None,
                "first_detection_s": detections[0].time if detections else None,
                "first_detection_range_km": detections[0].true_range_m / 1000 if detections else None,
                "median_snr_db": float(np.median([r.snr_db for r in history])) if history else None,
            }
        )
    report = {
        "scenario": scenario_name,
        "simulated_time_s": float(engine.current_time),
        "seed": engine.seed,
        "objects": objects,
        "tracks": [
            {"id": int(t.id), "status": t.status.value, "hits": int(t.hits), "x_m": float(t.position[0]), "y_m": float(t.position[1])}
            for t in engine.tracks
        ],
        "events": [event.to_dict() for event in engine.event_log],
    }
    if engine.peers:
        report["network"] = network_report(engine)
    return report


def network_report(engine) -> Dict[str, Any]:
    """The fused picture of a radar network; ``objects`` above are the first radar's."""
    return {
        "radars": [
            {
                "name": str(member.radar.radar_id),
                "x_m": float(member.radar.position[0]),
                "y_m": float(member.radar.position[1]),
                "looks": int(member.log.total_opportunities),
                "detections": int(member.log.total_detections),
                "established_tracks": len(member.track_manager.get_confirmed_tracks())
                if member.track_manager is not None
                else 0,
            }
            for member in engine.network_engines
        ],
        "link_delay_ms": float(engine.network.latency.delay_s * 1000.0),
        "fused_tracks": [
            {
                "id": int(track.fused_id),
                "x_m": float(track.state[0]),
                "y_m": float(track.state[1]),
                "vx_mps": float(track.state[2]),
                "vy_mps": float(track.state[3]),
                "radars": list(track.source_nodes),
            }
            for track in engine.fused_tracks
        ],
        "jammer_fixes": [
            {
                "id": int(fix.fix_id),
                "x_m": float(fix.position[0]),
                "y_m": float(fix.position[1]),
                "sigma_m": float(fix.sigma_m),
                "ambiguous": bool(fix.ambiguous),
                "radars": list(fix.node_ids),
            }
            for fix in engine.jammer_fixes
        ],
    }


def write_report(report: Dict[str, Any], path: str) -> None:
    """Write a report as JSON, or as two CSV tables when ``path`` ends in ``.csv``."""
    if not path.lower().endswith(".csv"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([f"# {report['scenario']}", f"t = {report['simulated_time_s']:.1f} s"])
        if report["objects"]:
            fields = list(report["objects"][0].keys())
            writer.writerow(fields)
            for row in report["objects"]:
                writer.writerow([row[k] for k in fields])
        writer.writerow([])
        writer.writerow(["time_s", "event", "message", "target_id", "track_id"])
        for event in report["events"]:
            writer.writerow([f"{event['time']:.2f}", event["kind"], event["message"], event["target_id"], event["track_id"]])
