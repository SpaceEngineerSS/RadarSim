"""
Writes a format-1 recording, as RadarSim 4 did, for the tests of its reader.

Layout: ``/config`` attributes, ``/targets/<id>`` with ``positions`` and
``velocities`` (N x 4: time, x, y, z) and a JSON ``metadata`` attribute,
``/measurements`` columns (one row per target and frame) and ``/timestamps``.
"""

import json
from typing import Any, Dict, List

import h5py
import numpy as np


def write_v1_recording(path: str, config: Dict[str, Any], states: List[Dict[str, Any]]) -> str:
    tracks: Dict[Any, Dict[str, Any]] = {}
    measurements: List[Dict[str, Any]] = []
    for state in states:
        time = state["time"]
        for target in state["targets"]:
            target_id = target.get("id", target.get("target_id"))
            track = tracks.setdefault(
                target_id,
                {
                    "positions": [],
                    "velocities": [],
                    "metadata": {
                        "name": target.get("name", f"Target {target_id}"),
                        "affiliation": target.get("affiliation", "unknown"),
                        "type": target.get("type", "unknown"),
                        "rcs_m2": target.get("rcs_m2", 1.0),
                        "has_jammer": target.get("has_jammer", False),
                    },
                },
            )
            track["positions"].append([time, *target.get("position", [0, 0, 0])])
            track["velocities"].append([time, *target.get("velocity", [0, 0, 0])])
            measurements.append(
                {
                    "time": time,
                    "target_id": target_id,
                    "range_m": target.get("range_km", 0) * 1000,
                    "azimuth_rad": target.get("azimuth_rad", 0),
                    "snr_db": target.get("snr_db", 0),
                    "detected": target.get("is_detected", False),
                }
            )
    with h5py.File(path, "w") as handle:
        group = handle.create_group("config")
        for key, value in config.items():
            group.attrs[key] = value if isinstance(value, (int, float, str, bool)) else json.dumps(value)
        targets = handle.create_group("targets")
        for target_id, track in tracks.items():
            node = targets.create_group(str(target_id))
            node.create_dataset("positions", data=np.array(track["positions"], dtype=np.float64))
            node.create_dataset("velocities", data=np.array(track["velocities"], dtype=np.float64))
            node.attrs["metadata"] = json.dumps(track["metadata"])
        if measurements:
            node = handle.create_group("measurements")
            node.create_dataset("time", data=np.array([m["time"] for m in measurements]))
            node.create_dataset(
                "target_id",
                data=np.array([str(m["target_id"]) for m in measurements], dtype=object),
                dtype=h5py.string_dtype(),
            )
            for column in ("range_m", "azimuth_rad", "snr_db", "detected"):
                node.create_dataset(column, data=np.array([m[column] for m in measurements]))
        handle.create_dataset("timestamps", data=np.array([state["time"] for state in states]))
        handle.attrs["version"] = "1.0"
        handle.attrs["software"] = "RadarSim"
    return path
