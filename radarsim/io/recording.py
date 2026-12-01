"""
Recordings, format 2: what the displays were shown, frame by frame.

A recording holds the scenario it was made from (the canonical mapping, so the
run can be repeated), the seed, and for every frame the targets, the plots the
radar made, its tracks, the jammers' false targets, the events, and in a
network the other radars, fused tracks and jammer fixes. Replaying it puts the
same frames back on the same displays. The range-Doppler map is not recorded.

The file is HDF5. Each kind of record is one table (a compound dataset that
grows); a frame says where its rows are:

    /                attributes: format_version, radarsim_version, created,
                     scenario_name, seed, dt
    /scenario        the scenario mapping, JSON
    /frames          one row per frame: time, radar position, antenna azimuth,
                     running counts, and for each table below the first row
                     and the number of rows that belong to the frame
    /targets         truth and last look of every target
    /tracks          the radar's tracks
    /false_targets   echoes made by deception jammers
    /plots           detections, each with its time (not tied to a frame)
    /events          events with their time; the text is in /event_text and
                     its values, as JSON, in /event_params
    /radar_states    radar parameters and settings, JSON, written when they change
    /target_info     name, type, affiliation of a target, JSON, when they change
    /network/...     others, other_tracks, strobes, fused, fixes

Rows are buffered and written every ``flush_every`` frames, so a long run
does not pile up in memory and a crash loses at most that many frames.

Format 1 files (4.x: ground truth and one SNR per target) are read by
``radarsim.io.replay_loader``; ``recording_version`` tells the two apart.
"""

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from radarsim.simulation.events import EventKind, SimEvent
from radarsim.simulation.frame import (
    FalseTargetFrame,
    FrameState,
    FusedTrackFrame,
    JammerFixFrame,
    NetworkFrame,
    NetworkRadarFrame,
    PlotFrame,
    RadarFrame,
    TargetFrame,
    TrackFrame,
)

FORMAT_VERSION = 2
TRACK_STATUS = ("tentative", "confirmed", "coasting", "deleted")
HISTORY_POINTS = 30
MAX_SOURCES = 16  # radars of a network, as bits of a mask

_TARGET = np.dtype(
    [
        ("frame", "i8"), ("target_id", "i8"),
        ("position", "f8", 3), ("velocity", "f8", 3),
        ("heading", "f8"), ("altitude", "f8"),
        ("range_m", "f8"), ("azimuth", "f8"), ("elevation", "f8"), ("radial_velocity", "f8"),
        ("rcs_m2", "f8"), ("snr_db", "f8"), ("pd", "f8"),
        ("looked_at", "?"), ("detected", "?"), ("last_look_detected", "?"),
        ("last_look_time", "f8"), ("measured", "f8", 3),
        ("turn_rate", "f8"), ("masked", "?"), ("jammer_active", "?"),
        ("jammer_loss_db", "f8"), ("clutter_loss_db", "f8"),
    ]
)
_TRACK = np.dtype(
    [
        ("frame", "i8"), ("track_id", "i8"), ("status", "i1"),
        ("position", "f8", 2), ("velocity", "f8", 2),
        ("hits", "i4"), ("misses", "i4"), ("covariance", "f8", 3),  # xx, xy, yy
        ("quality", "f8"), ("altitude", "f8"), ("altitude_sigma", "f8"),
        ("vertical_speed", "f8"), ("turn_probability", "f8"),
    ]
)
_FALSE = np.dtype(
    [("frame", "i8"), ("false_id", "i8"), ("ecm_type", "S16"), ("position", "f8", 3), ("velocity", "f8", 3)]
)
_PLOT = np.dtype(
    [
        ("time", "f8"), ("target_id", "i8"), ("position", "f8", 3),
        ("range_m", "f8"), ("azimuth", "f8"), ("snr_db", "f8"),
    ]
)
_EVENT = np.dtype([("time", "f8"), ("kind", "S24"), ("target_id", "i8"), ("track_id", "i8")])
_OTHER = np.dtype(
    [
        ("frame", "i8"), ("index", "i2"), ("position", "f8", 3),
        ("antenna_azimuth", "f8"), ("scan_rate_rpm", "f8"), ("range_m", "f8"),
    ]
)
_OTHER_TRACK = np.dtype([("frame", "i8"), ("index", "i2"), ("position", "f8", 2)])
_STROBE = np.dtype([("frame", "i8"), ("index", "i2"), ("bearing", "f8")])
_FUSED = np.dtype(
    [
        ("frame", "i8"), ("fused_id", "i8"), ("position", "f8", 2), ("velocity", "f8", 2),
        ("covariance", "f8", 3), ("sources", "u4"),
    ]
)
_FIX = np.dtype(
    [
        ("frame", "i8"), ("fix_id", "i8"), ("position", "f8", 2), ("covariance", "f8", 3),
        ("sigma_m", "f8"), ("ambiguous", "?"), ("sources", "u4"),
    ]
)
_PER_FRAME = {
    "targets": _TARGET,
    "tracks": _TRACK,
    "false_targets": _FALSE,
    "network/others": _OTHER,
    "network/other_tracks": _OTHER_TRACK,
    "network/strobes": _STROBE,
    "network/fused": _FUSED,
    "network/fixes": _FIX,
}
_FRAME = np.dtype(
    [
        ("time", "f8"), ("dt", "f8"), ("radar_position", "f8", 3), ("antenna_azimuth", "f8"),
        ("swept_legs", "f8", 4),  # up to two (start, sweep) pairs, nan where unused
        ("looks", "i8"), ("detections", "i8"), ("viewed", "i2"), ("radar_state", "i4"),
        ("plots_end", "i8"), ("events_end", "i8"),
    ]
    + [(f"{name.replace('/', '_')}_{part}", "i8") for name in _PER_FRAME for part in ("start", "count")]
)
_NAN = float("nan")


class RecordingUnavailable(RuntimeError):
    """h5py is not installed."""


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # optional dependency
        raise RecordingUnavailable(
            "Recordings need the h5py package: pip install 'radarsim[recording]'"
        ) from exc
    return h5py


def recording_version(path: str) -> int:
    """Format of the recording at ``path``: 2, or 1 for a file written by RadarSim 4."""
    with _h5py().File(path, "r") as handle:
        return int(handle.attrs.get("format_version", 1))


def default_recording_path(directory: str, scenario_name: str = "") -> Path:
    """``<directory>/<scenario>_<UTC time>.h5``, the scenario name reduced to file-name characters."""
    stem = "".join(ch if ch.isalnum() else "_" for ch in scenario_name).strip("_").lower() or "recording"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path(directory) / f"{stem}_{stamp}.h5"


def _v2(values) -> Tuple[float, float]:
    return (float(values[0]), float(values[1]))


def _v3(values) -> Tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _triple(matrix) -> Tuple[float, float, float]:
    return (float(matrix[0][0]), float(matrix[0][1]), float(matrix[1][1]))


def _matrix(triple) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xx, xy, yy = (float(v) for v in triple)
    return ((xx, xy), (xy, yy))


def _mask(names: Sequence[str], sources: Sequence[str]) -> int:
    mask = 0
    for source in sources:
        if source in names and names.index(source) < MAX_SOURCES:
            mask |= 1 << names.index(source)
    return mask


def _unmask(names: Sequence[str], mask: int) -> Tuple[str, ...]:
    return tuple(name for index, name in enumerate(names) if mask & (1 << index))


def _optional(value: Optional[float]) -> float:
    return _NAN if value is None else float(value)


def _or_none(value: float) -> Optional[float]:
    return None if np.isnan(value) else float(value)


class RecordingWriter:
    """
    Writes frames to a recording as they are made.

        writer = RecordingWriter(path, scenario_dict(engine), seed=engine.seed, dt=engine.dt)
        writer.write(build_frame(engine, engine.dt))   # after every step, or every display frame
        writer.close()
    """

    def __init__(
        self,
        path: str,
        scenario: Dict[str, Any],
        seed: Optional[int] = None,
        dt: float = 0.0,
        flush_every: int = 64,
    ):
        from radarsim import __version__

        h5py = _h5py()
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.path, "w")
        self._file.attrs["format_version"] = FORMAT_VERSION
        self._file.attrs["radarsim_version"] = __version__
        self._file.attrs["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._file.attrs["scenario_name"] = str((scenario.get("scenario") or {}).get("name", ""))
        self._file.attrs["seed"] = -1 if seed is None else int(seed)
        self._file.attrs["dt"] = float(dt)
        text = h5py.string_dtype(encoding="utf-8")
        self._file.create_dataset("scenario", data=json.dumps(scenario, default=float), dtype=text)
        self._tables: Dict[str, Any] = {}
        self._buffers: Dict[str, List[Any]] = {}
        for name, dtype in {
            "frames": _FRAME, "plots": _PLOT, "events": _EVENT, **_PER_FRAME
        }.items():
            self._tables[name] = self._file.create_dataset(
                name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=True,
                compression="gzip", compression_opts=3, shuffle=True,
            )
            self._buffers[name] = []
        for name in ("event_text", "event_params", "radar_states", "target_info"):
            self._tables[name] = self._file.create_dataset(
                name, shape=(0,), maxshape=(None,), dtype=text, chunks=True
            )
            self._buffers[name] = []
        self._counts = {name: 0 for name in self._buffers}
        self._flush_every = max(1, int(flush_every))
        self._radar_state: Optional[str] = None
        self._radar_state_index = -1
        self._target_info: Dict[int, str] = {}
        self.frames_written = 0

    # ----------------------------------------------------------------- rows

    def _add(self, table: str, rows: Sequence[Any]) -> Tuple[int, int]:
        start = self._counts[table]
        self._buffers[table].extend(rows)
        self._counts[table] += len(rows)
        return start, len(rows)

    def write(self, frame: FrameState) -> None:
        """Append one frame."""
        if self._file is None:
            raise ValueError("the recording is closed")
        index = self.frames_written
        radar = frame.radar
        network = frame.network
        # What changes rarely is written once and referred to by its row.
        fixed = dataclasses.replace(radar, position=(0.0, 0.0, 0.0), antenna_azimuth=0.0, swept_legs=())
        description: Dict[str, Any] = {"radar": dataclasses.asdict(fixed), "settings": frame.settings}
        names: List[str] = []
        if network is not None:
            names = list(network.names)
            description["network_names"] = names
            description["link_delay_ms"] = network.link_delay_ms
        state = json.dumps(description, default=float, sort_keys=True)
        if state != self._radar_state:
            self._radar_state = state
            self._radar_state_index = self._add("radar_states", [state])[0]

        targets = []
        for t in frame.targets:
            info = {"id": t.target_id, "name": t.name, "type": t.target_type, "affiliation": t.affiliation,
                    "swerling": t.swerling_case, "ecm_type": t.ecm_type}
            key = json.dumps(info, sort_keys=True)
            if self._target_info.get(t.target_id) != key:
                self._target_info[t.target_id] = key
                self._add("target_info", [json.dumps({**info, "since_frame": index})])
            measured = t.measured_position if t.measured_position is not None else (_NAN, _NAN, _NAN)
            targets.append(
                (index, t.target_id, t.position, t.velocity, t.heading, t.altitude, t.range_m, t.azimuth,
                 t.elevation, t.radial_velocity, t.rcs_m2, t.snr_db, t.pd, t.looked_at, t.detected,
                 t.last_look_detected, t.last_look_time, measured, t.turn_rate, t.masked, t.jammer_active,
                 t.jammer_loss_db, t.clutter_loss_db)
            )
        tracks = [
            (index, t.track_id, TRACK_STATUS.index(t.status) if t.status in TRACK_STATUS else 0,
             t.position, t.velocity, t.hits, t.misses, _triple(t.covariance), t.quality,
             _optional(t.altitude), _optional(t.altitude_sigma), t.vertical_speed,
             _optional(t.turn_probability))
            for t in frame.tracks
        ]
        false_targets = [
            (index, f.false_id, f.ecm_type.encode("ascii", "replace")[:16], f.position, f.velocity)
            for f in frame.false_targets
        ]
        rows: Dict[str, List[Any]] = {"targets": targets, "tracks": tracks, "false_targets": false_targets}
        for name in _PER_FRAME:
            rows.setdefault(name, [])
        viewed = 0
        if network is not None:
            viewed = network.viewed
            for other in network.others:
                rows["network/others"].append(
                    (index, other.index, other.position, other.antenna_azimuth, other.scan_rate_rpm, other.range_m)
                )
                rows["network/other_tracks"] += [(index, other.index, p) for p in other.tracks]
                rows["network/strobes"] += [(index, other.index, b) for b in other.strobes]
            rows["network/fused"] = [
                (index, f.fused_id, f.position, f.velocity, _triple(f.covariance), _mask(names, f.sources))
                for f in network.fused_tracks
            ]
            rows["network/fixes"] = [
                (index, f.fix_id, f.position, _triple(f.covariance),
                 f.sigma_m if np.isfinite(f.sigma_m) else _NAN, f.ambiguous, _mask(names, f.sources))
                for f in network.jammer_fixes
            ]

        self._add(
            "plots", [(p.time, p.target_id, p.position, p.range_m, p.azimuth, p.snr_db) for p in frame.plots]
        )
        for event in frame.events:
            self._add(
                "events",
                [(event.time, event.kind.value.encode("ascii")[:24],
                  -1 if event.target_id is None else event.target_id,
                  -1 if event.track_id is None else event.track_id)],
            )
            self._add("event_text", [event.message])
            self._add("event_params", [json.dumps(event.params)])

        legs = [_NAN] * 4
        for leg_index, (start, sweep) in enumerate(radar.swept_legs[:2]):
            legs[2 * leg_index], legs[2 * leg_index + 1] = float(start), float(sweep)
        spans: List[int] = []
        for name in _PER_FRAME:
            spans.extend(self._add(name, rows[name]))
        self._add(
            "frames",
            [(frame.time, frame.dt, radar.position, radar.antenna_azimuth, tuple(legs), frame.looks,
              frame.detections, viewed, self._radar_state_index, self._counts["plots"],
              self._counts["events"], *spans)],
        )
        self.frames_written += 1
        if self.frames_written % self._flush_every == 0:
            self.flush()

    def flush(self) -> None:
        """Write the buffered rows to the file."""
        if self._file is None:
            return
        for name, buffer in self._buffers.items():
            if not buffer:
                continue
            table = self._tables[name]
            start = table.shape[0]
            table.resize((start + len(buffer),))
            if table.dtype.names is None:
                table[start:] = buffer
            else:
                table[start:] = np.array(buffer, dtype=table.dtype)
            buffer.clear()
        self._file.flush()

    def close(self) -> str:
        """Write what is buffered and close the file; returns its path."""
        if self._file is not None:
            self.flush()
            self._file.close()
            self._file = None
        return self.path

    def __enter__(self) -> "RecordingWriter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class Recording:
    """
    A format-2 recording, read into memory.

    ``frame_at(time)`` gives the frame shown at that time. The tables are also
    there for analysis as numpy structured arrays: ``frames``, ``targets``,
    ``tracks``, ``plots``, ``events``, ``false_targets``.
    """

    def __init__(self, path: str):
        self.path = str(path)
        with _h5py().File(self.path, "r") as handle:
            version = int(handle.attrs.get("format_version", 1))
            if version != FORMAT_VERSION:
                raise ValueError(
                    f"{Path(self.path).name} is a format {version} recording; this reader takes format "
                    f"{FORMAT_VERSION} (format 1 is read by radarsim.io.replay_loader)"
                )
            self.radarsim_version = str(handle.attrs.get("radarsim_version", ""))
            self.created = str(handle.attrs.get("created", ""))
            self.scenario_name = str(handle.attrs.get("scenario_name", ""))
            seed = int(handle.attrs.get("seed", -1))
            self.seed: Optional[int] = None if seed < 0 else seed
            self.dt = float(handle.attrs.get("dt", 0.0))
            self.scenario: Dict[str, Any] = json.loads(_text(handle["scenario"][()]))
            self.frames = handle["frames"][:]
            self.plots = handle["plots"][:]
            self.events = handle["events"][:]
            self.event_text = [_text(value) for value in handle["event_text"][:]]
            self.event_params: List[Dict[str, Any]] = (
                [json.loads(_text(value)) for value in handle["event_params"][:]]
                if "event_params" in handle
                else [{} for _ in self.event_text]
            )
            self._tables = {name: handle[name][:] for name in _PER_FRAME}
            self._radar_states = [json.loads(_text(value)) for value in handle["radar_states"][:]]
            infos = [json.loads(_text(value)) for value in handle["target_info"][:]]
        if len(self.frames) == 0:
            raise ValueError(f"{Path(self.path).name} holds no frames")
        self.targets = self._tables["targets"]
        self.tracks = self._tables["tracks"]
        self.false_targets = self._tables["false_targets"]
        self.times = np.asarray(self.frames["time"], dtype=float)
        self._info: Dict[int, List[Dict[str, Any]]] = {}
        for info in infos:
            self._info.setdefault(int(info["id"]), []).append(info)
        # Rows of each track at which it was looked at: its history points.
        self._history: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if len(self.tracks):
            order = np.argsort(self.tracks["track_id"], kind="stable")
            ids = self.tracks["track_id"][order]
            for track_id, first, count in zip(*np.unique(ids, return_index=True, return_counts=True)):
                rows = self.tracks[order[first : first + count]]
                looks = rows["hits"].astype(np.int64) + rows["misses"]
                changed = np.concatenate([[True], np.diff(looks) != 0])
                self._history[int(track_id)] = (rows["frame"][changed], rows["position"][changed])

    # ------------------------------------------------------------- overview

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def start_time(self) -> float:
        return float(self.times[0])

    @property
    def duration(self) -> float:
        """Simulated time from the first frame to the last [s]."""
        return float(self.times[-1] - self.times[0])

    def close(self) -> None:
        """Nothing is kept open; present so that readers of both formats close alike."""

    def index_at(self, time_s: float) -> int:
        """Index of the frame on display ``time_s`` after the first frame."""
        index = int(np.searchsorted(self.times, self.start_time + time_s, side="right")) - 1
        return min(max(index, 0), len(self.frames) - 1)

    # --------------------------------------------------------------- frames

    def _rows(self, table: str, row: np.void) -> np.ndarray:
        key = table.replace("/", "_")
        start, count = int(row[f"{key}_start"]), int(row[f"{key}_count"])
        return self._tables[table][start : start + count]

    def _target_info(self, target_id: int, index: int) -> Dict[str, Any]:
        known = self._info.get(target_id, [])
        chosen: Dict[str, Any] = {}
        for info in known:
            if info["since_frame"] <= index:
                chosen = info
        return chosen or (known[0] if known else {})

    def frame(self, index: int, plots_since: Optional[float] = None, events_since: Optional[float] = None) -> FrameState:
        """
        The frame ``index``. Its ``plots`` and ``events`` are those of the frame
        itself, or, with ``plots_since`` / ``events_since`` (recording times),
        all made after that time up to this frame: what a display needs after a
        jump.
        """
        if not 0 <= index < len(self.frames):
            raise IndexError("frame index out of range")
        row = self.frames[index]
        state = self._radar_states[int(row["radar_state"])]
        legs = [float(v) for v in row["swept_legs"]]
        radar = RadarFrame(
            **{
                **state["radar"],
                "position": _v3(row["radar_position"]),
                "antenna_azimuth": float(row["antenna_azimuth"]),
                "swept_legs": tuple(
                    (legs[i], legs[i + 1]) for i in (0, 2) if not np.isnan(legs[i])
                ),
                "sector": tuple(state["radar"]["sector"]),
            }
        )
        targets = []
        for t in self._rows("targets", row):
            info = self._target_info(int(t["target_id"]), index)
            measured = None if np.isnan(t["measured"][0]) else _v3(t["measured"])
            targets.append(
                TargetFrame(
                    target_id=int(t["target_id"]),
                    name=str(info.get("name", f"Target {int(t['target_id'])}")),
                    target_type=str(info.get("type", "aircraft")),
                    affiliation=str(info.get("affiliation", "unknown")),
                    position=_v3(t["position"]),
                    velocity=_v3(t["velocity"]),
                    speed=float(np.linalg.norm(t["velocity"])),
                    heading=float(t["heading"]),
                    altitude=float(t["altitude"]),
                    range_m=float(t["range_m"]),
                    azimuth=float(t["azimuth"]),
                    elevation=float(t["elevation"]),
                    radial_velocity=float(t["radial_velocity"]),
                    rcs_m2=float(t["rcs_m2"]),
                    snr_db=float(t["snr_db"]),
                    pd=float(t["pd"]),
                    looked_at=bool(t["looked_at"]),
                    detected=bool(t["detected"]),
                    last_look_detected=bool(t["last_look_detected"]),
                    last_look_time=float(t["last_look_time"]),
                    measured_position=measured,
                    swerling_case=int(info.get("swerling", 1)),
                    turn_rate=float(t["turn_rate"]),
                    masked=bool(t["masked"]),
                    jammer_active=bool(t["jammer_active"]),
                    ecm_type=str(info.get("ecm_type", "")),
                    jammer_loss_db=float(t["jammer_loss_db"]),
                    clutter_loss_db=float(t["clutter_loss_db"]),
                )
            )
        tracks = []
        for t in self._rows("tracks", row):
            frames, positions = self._history.get(int(t["track_id"]), (np.empty(0), np.empty((0, 2))))
            upto = int(np.searchsorted(frames, index, side="right"))
            history = positions[max(0, upto - HISTORY_POINTS) : upto]
            tracks.append(
                TrackFrame(
                    track_id=int(t["track_id"]),
                    status=TRACK_STATUS[int(t["status"])],
                    position=_v2(t["position"]),
                    velocity=_v2(t["velocity"]),
                    heading=float(np.arctan2(t["velocity"][0], t["velocity"][1])),
                    speed=float(np.hypot(*t["velocity"])),
                    hits=int(t["hits"]),
                    misses=int(t["misses"]),
                    covariance=_matrix(t["covariance"]),
                    history=tuple((float(x), float(y)) for x, y in history),
                    quality=float(t["quality"]),
                    altitude=_or_none(float(t["altitude"])),
                    altitude_sigma=_or_none(float(t["altitude_sigma"])),
                    vertical_speed=float(t["vertical_speed"]),
                    turn_probability=_or_none(float(t["turn_probability"])),
                )
            )
        false_targets = tuple(
            FalseTargetFrame(
                false_id=int(f["false_id"]),
                ecm_type=f["ecm_type"].decode("ascii"),
                position=_v3(f["position"]),
                velocity=_v3(f["velocity"]),
            )
            for f in self._rows("false_targets", row)
        )

        plots_end = int(row["plots_end"])
        if plots_since is None:
            plots_start = int(self.frames[index - 1]["plots_end"]) if index else 0
        else:
            plots_start = int(np.searchsorted(self.plots["time"][:plots_end], plots_since, side="right"))
        plots = tuple(
            PlotFrame(
                time=float(p["time"]), target_id=int(p["target_id"]),
                position=_v3(p["position"]), range_m=float(p["range_m"]),
                azimuth=float(p["azimuth"]), snr_db=float(p["snr_db"]),
            )
            for p in self.plots[plots_start:plots_end]
        )
        events_end = int(row["events_end"])
        if events_since is None:
            events_start = int(self.frames[index - 1]["events_end"]) if index else 0
        else:
            events_start = int(np.searchsorted(self.events["time"][:events_end], events_since, side="right"))
        events = tuple(
            SimEvent(
                time=float(e["time"]),
                kind=EventKind(e["kind"].decode("ascii")),
                message=self.event_text[events_start + offset],
                params=self.event_params[events_start + offset],
                target_id=None if e["target_id"] < 0 else int(e["target_id"]),
                track_id=None if e["track_id"] < 0 else int(e["track_id"]),
            )
            for offset, e in enumerate(self.events[events_start:events_end])
        )
        return FrameState(
            time=float(row["time"]),
            dt=float(row["dt"]),
            radar=radar,
            targets=tuple(targets),
            tracks=tuple(tracks),
            false_targets=false_targets,
            events=events,
            plots=plots,
            rd_map=None,
            looks=int(row["looks"]),
            detections=int(row["detections"]),
            settings=dict(state.get("settings", {})),
            network=self._network(row, state),
        )

    def _network(self, row: np.void, state: Dict[str, Any]) -> Optional[NetworkFrame]:
        names = state.get("network_names")
        if not names:
            return None
        other_tracks, strobes = self._rows("network/other_tracks", row), self._rows("network/strobes", row)
        others = tuple(
            NetworkRadarFrame(
                index=int(o["index"]),
                name=names[int(o["index"])],
                position=_v3(o["position"]),
                antenna_azimuth=float(o["antenna_azimuth"]),
                scan_rate_rpm=float(o["scan_rate_rpm"]),
                range_m=float(o["range_m"]),
                tracks=tuple(
                    (float(t["position"][0]), float(t["position"][1]))
                    for t in other_tracks[other_tracks["index"] == o["index"]]
                ),
                strobes=tuple(float(s["bearing"]) for s in strobes[strobes["index"] == o["index"]]),
            )
            for o in self._rows("network/others", row)
        )
        return NetworkFrame(
            viewed=int(row["viewed"]),
            names=tuple(names),
            others=others,
            fused_tracks=tuple(
                FusedTrackFrame(
                    fused_id=int(f["fused_id"]),
                    position=_v2(f["position"]),
                    velocity=_v2(f["velocity"]),
                    covariance=_matrix(f["covariance"]),
                    sources=_unmask(names, int(f["sources"])),
                )
                for f in self._rows("network/fused", row)
            ),
            jammer_fixes=tuple(
                JammerFixFrame(
                    fix_id=int(f["fix_id"]),
                    position=_v2(f["position"]),
                    covariance=_matrix(f["covariance"]),
                    sigma_m=float("inf") if np.isnan(f["sigma_m"]) else float(f["sigma_m"]),
                    ambiguous=bool(f["ambiguous"]),
                    sources=_unmask(names, int(f["sources"])),
                )
                for f in self._rows("network/fixes", row)
            ),
            link_delay_ms=float(state.get("link_delay_ms", 0.0)),
        )

    def frame_at(self, time_s: float, plots_window_s: Optional[float] = None, all_events: bool = False) -> FrameState:
        """
        The frame on display ``time_s`` after the start of the recording. With
        ``plots_window_s`` it carries every plot of that many seconds before
        it, and with ``all_events`` every event up to it.
        """
        index = self.index_at(time_s)
        now = float(self.times[index])
        return self.frame(
            index,
            plots_since=None if plots_window_s is None else now - plots_window_s,
            events_since=-np.inf if all_events else None,
        )


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)
