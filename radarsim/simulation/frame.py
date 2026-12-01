"""
Frame contract between the simulation and any display.

``build_frame`` snapshots a ``SimulationEngine`` into plain, immutable data
(floats, tuples, small numpy arrays that are never written again), so the
worker thread can hand it to the GUI without sharing mutable engine state.
Recordings and replays use the same structure.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from radarsim.physics.geometry import enu_from_polar

from .events import SimEvent

Vec3 = Tuple[float, float, float]
Vec2 = Tuple[float, float]


@dataclass(frozen=True)
class RadarFrame:
    name: str
    position: Vec3
    antenna_azimuth: float  # rad, clockwise from North
    swept_legs: Tuple[Tuple[float, float], ...]  # (start, signed sweep) rad
    scan_type: str
    sector: Vec2  # (min, max) rad, sector scan only
    beamwidth_az: float  # rad
    beamwidth_el: float  # rad
    scan_rate_rpm: float
    frequency_hz: float
    power_watts: float
    prf_hz: float
    pulse_width_s: float
    bandwidth_hz: float
    unambiguous_range_m: float
    range_resolution_m: float


@dataclass(frozen=True)
class TargetFrame:
    target_id: int
    name: str
    target_type: str
    affiliation: str
    position: Vec3
    velocity: Vec3
    speed: float
    heading: float  # rad, clockwise from North
    altitude: float
    range_m: float
    azimuth: float
    elevation: float
    radial_velocity: float
    rcs_m2: float
    snr_db: float  # last look
    pd: float  # last look
    looked_at: bool  # beam swept the target since the previous frame
    detected: bool  # that look detected it
    last_look_detected: bool  # outcome of the most recent look
    last_look_time: float  # simulation time of that look (nan before the first)
    measured_position: Optional[Vec3]  # ENU plot of that detection
    swerling_case: int
    turn_rate: float  # rad/s, positive clockwise seen from above
    masked: bool
    jammer_active: bool
    ecm_type: str
    jammer_loss_db: float
    clutter_loss_db: float
    waypoints: Tuple[Vec3, ...] = ()  # route still to be flown
    load_factor_g: float = 3.0  # of the turns between waypoints


@dataclass(frozen=True)
class PlotFrame:
    """One detection as the radar measured it."""

    time: float
    target_id: int  # truth association, for analysis only
    position: Vec3  # measured, ENU
    range_m: float
    azimuth: float
    snr_db: float


@dataclass(frozen=True)
class TrackFrame:
    track_id: int
    status: str
    position: Vec2
    velocity: Vec2
    heading: float
    speed: float
    hits: int
    misses: int
    covariance: Tuple[Tuple[float, float], Tuple[float, float]]
    history: Tuple[Vec2, ...]
    quality: float = 0.0
    altitude: Optional[float] = None
    altitude_sigma: Optional[float] = None
    vertical_speed: float = 0.0
    turn_probability: Optional[float] = None


@dataclass(frozen=True)
class FalseTargetFrame:
    false_id: int
    ecm_type: str
    position: Vec3
    velocity: Vec3


@dataclass(frozen=True)
class RangeDopplerFrame:
    data_db: np.ndarray  # (doppler, range)
    range_axis_m: np.ndarray
    velocity_axis_mps: np.ndarray
    blind_speeds_mps: Tuple[float, ...]


@dataclass(frozen=True)
class RangeProfileFrame:
    """Single-pulse video along the beam (see ``simulation.ascope``)."""

    range_m: np.ndarray
    power_db: np.ndarray  # above the mean thermal noise
    threshold_db: np.ndarray  # nan where a CFAR window does not fit
    noise_level_db: float  # noise plus jamming
    azimuth: float
    cfar: str  # "" for a fixed threshold


@dataclass(frozen=True)
class NetworkRadarFrame:
    """Another radar of the network, as the one on display sees it on the map."""

    index: int  # position in ``engine.network_engines``
    name: str
    position: Vec3
    antenna_azimuth: float
    scan_rate_rpm: float
    range_m: float  # instrumented range
    tracks: Tuple[Vec2, ...]  # its established tracks
    strobes: Tuple[float, ...]  # bearings on jammers it currently reports [rad]


@dataclass(frozen=True)
class FusedTrackFrame:
    fused_id: int
    position: Vec2
    velocity: Vec2
    covariance: Tuple[Tuple[float, float], Tuple[float, float]]
    sources: Tuple[str, ...]


@dataclass(frozen=True)
class JammerFixFrame:
    fix_id: int
    position: Vec2
    covariance: Tuple[Tuple[float, float], Tuple[float, float]]
    sigma_m: float
    ambiguous: bool
    sources: Tuple[str, ...]


@dataclass(frozen=True)
class NetworkFrame:
    viewed: int  # index of the radar on display
    names: Tuple[str, ...]  # every radar, in order
    others: Tuple[NetworkRadarFrame, ...]
    fused_tracks: Tuple[FusedTrackFrame, ...]
    jammer_fixes: Tuple[JammerFixFrame, ...]
    link_delay_ms: float


@dataclass(frozen=True)
class FrameState:
    time: float
    dt: float
    radar: RadarFrame
    targets: Tuple[TargetFrame, ...]
    tracks: Tuple[TrackFrame, ...]
    false_targets: Tuple[FalseTargetFrame, ...]
    events: Tuple[SimEvent, ...]
    plots: Tuple[PlotFrame, ...] = ()  # every detection since the previous frame
    rd_map: Optional[RangeDopplerFrame] = None
    range_profile: Optional[RangeProfileFrame] = None
    looks: int = 0
    detections: int = 0
    settings: dict = field(default_factory=dict)
    network: Optional[NetworkFrame] = None

    def target(self, target_id: int) -> Optional[TargetFrame]:
        return next((t for t in self.targets if t.target_id == target_id), None)


C_LIGHT = 299_792_458.0


def _vec(values) -> tuple:
    return tuple(float(v) for v in values)


def _measured_position(radar_position, look) -> Vec3:
    offset = enu_from_polar(
        look.measured_range_m, look.measured_azimuth_rad, look.measured_elevation_rad
    )
    return _vec(radar_position + offset)


def build_frame(
    engine, dt: float, include_rd_map: bool = True, include_range_profile: bool = False
) -> FrameState:
    """
    Snapshot ``engine`` after a step (call from the thread that owns it).

    Several steps may run between two frames; the looks and detections made
    in all of them are reported, and the engine's pending lists are emptied.

    In a network the frame shows the radar chosen by ``engine.view_index``; the
    other radars, the fused tracks and the jammer fixes are in ``network``.
    """
    leader = engine
    if leader.peers:
        members = leader.network_engines
        engine = leader.viewed_engine
        for member in members:
            if member is not engine:  # nobody reads what the others collected
                member.pending_looks.clear()
                member.pending_plots.clear()
    radar = engine.radar
    radar_frame = RadarFrame(
        name=str(radar.radar_id),
        position=_vec(radar.position),
        antenna_azimuth=float(radar.antenna_azimuth),
        swept_legs=tuple((float(a), float(b)) for a, b in radar.swept_legs),
        scan_type=radar.scan_type.value,
        sector=(float(radar.sector_az_min_rad), float(radar.sector_az_max_rad)),
        beamwidth_az=float(radar.beamwidth_rad),
        beamwidth_el=float(radar.beamwidth_el_rad),
        scan_rate_rpm=float(radar.scan_rate_rpm),
        frequency_hz=float(radar.frequency_hz),
        power_watts=float(radar.power_watts),
        prf_hz=float(radar.prf_hz),
        pulse_width_s=float(radar.pulse_width_s),
        bandwidth_hz=float(radar.receiver_bandwidth_hz),
        unambiguous_range_m=C_LIGHT / (2.0 * radar.prf_hz),
        range_resolution_m=C_LIGHT * engine.compressed_pulse_width_s / 2.0,
    )

    pending_looks = dict(engine.pending_looks)
    plots = tuple(
        PlotFrame(
            time=float(look.time),
            target_id=int(look.target_id),
            position=_measured_position(radar.position, look),
            range_m=float(look.measured_range_m),
            azimuth=float(look.measured_azimuth_rad),
            snr_db=float(look.snr_db),
        )
        for look in engine.pending_plots
    )
    engine.pending_looks.clear()
    engine.pending_plots.clear()

    targets = []
    for target in engine.active_targets:
        geom = radar.calculate_target_geometry(target.position, target.velocity)
        look = engine._last_looks.get(target.target_id)
        recent = pending_looks.get(target.target_id)
        looked = recent is not None
        detected = recent is not None and bool(recent.is_detected)
        measured = _measured_position(radar.position, recent) if recent is not None and detected else None
        targets.append(
            TargetFrame(
                target_id=target.target_id,
                name=target.name,
                target_type=target.target_type,
                affiliation=target.affiliation,
                position=_vec(target.position),
                velocity=_vec(target.velocity),
                speed=float(target.speed),
                heading=float(target.state.heading),
                altitude=float(target.state.altitude),
                range_m=float(geom["range_m"]),
                azimuth=float(geom["azimuth_rad"]),
                elevation=float(geom["elevation_rad"]),
                radial_velocity=float(geom["radial_velocity_mps"]),
                rcs_m2=float(target.rcs_mean),
                snr_db=float(look.snr_db) if look is not None else float("nan"),
                pd=float(look.pd) if look is not None else 0.0,
                looked_at=looked,
                detected=detected,
                last_look_detected=bool(look.is_detected) if look is not None else False,
                last_look_time=float(look.time) if look is not None and look.illuminated else float("nan"),
                measured_position=measured,
                swerling_case=int(target.swerling_model.value),
                turn_rate=float(target.turn_rate_rad_s),
                masked=bool(look.terrain_masked) if look is not None else False,
                jammer_active=bool(target.has_jammer and target.jammer_active and engine.ecm_active),
                ecm_type=engine.effective_ecm_type(target) if target.has_jammer else "",
                jammer_loss_db=float(look.jammer_loss_db) if look is not None else 0.0,
                clutter_loss_db=float(look.surface_clutter_loss_db) if look is not None else 0.0,
                waypoints=tuple(_vec(point) for point in target.waypoints[target.waypoint_index :]),
                load_factor_g=float(target.load_factor_g),
            )
        )

    tracks = []
    for track in engine.tracks:
        covariance = np.asarray(track.state.P)[:2, :2]
        tracks.append(
            TrackFrame(
                track_id=int(track.id),
                status=track.status.value,
                position=_vec(track.position),
                velocity=_vec(track.velocity),
                heading=float(track.heading_rad),
                speed=float(track.speed_mps),
                hits=int(track.hits),
                misses=int(track.misses),
                covariance=(_vec(covariance[0]), _vec(covariance[1])),
                history=tuple(_vec(p) for p in track.history[-30:]),
                quality=float(getattr(track, "quality", 0.0)),
                altitude=getattr(track, "altitude_m", None),
                altitude_sigma=getattr(track, "altitude_sigma_m", None),
                vertical_speed=float(getattr(track, "vertical_speed_mps", 0.0)),
                turn_probability=getattr(track, "turn_probability", None),
            )
        )

    false_targets = tuple(
        FalseTargetFrame(
            false_id=int(ft.false_id),
            ecm_type=ft.ecm_type,
            position=_vec(ft.position),
            velocity=_vec(ft.velocity),
        )
        for ft in engine.false_targets
    )

    rd_frame = None
    rdm = engine._rd_map
    if include_rd_map and engine.pulse_doppler_enabled and rdm is not None:
        rd_frame = RangeDopplerFrame(
            data_db=np.array(rdm.data_db, copy=True),
            range_axis_m=np.array(rdm.range_axis_m, copy=True),
            velocity_axis_mps=np.array(rdm.velocity_axis_mps, copy=True),
            blind_speeds_mps=tuple(float(v) for v in rdm.blind_speeds_mps),
        )

    profile_frame = None
    if include_range_profile:
        from .ascope import range_profile

        profile = range_profile(engine)
        with np.errstate(divide="ignore"):
            profile_frame = RangeProfileFrame(
                range_m=profile.range_m,
                power_db=10.0 * np.log10(np.maximum(profile.power, 1e-6)),
                threshold_db=10.0 * np.log10(profile.threshold),
                noise_level_db=float(10.0 * np.log10(profile.noise_level)),
                azimuth=profile.azimuth_rad,
                cfar=profile.cfar,
            )

    return FrameState(
        time=float(engine.current_time),
        dt=float(dt),
        radar=radar_frame,
        targets=tuple(targets),
        tracks=tuple(tracks),
        false_targets=false_targets,
        events=tuple(leader.events),
        plots=plots,
        rd_map=rd_frame,
        range_profile=profile_frame,
        looks=int(engine.log.total_opportunities),
        detections=int(engine.log.total_detections),
        settings={
            "clutter": bool(engine.clutter_enabled),
            "mti": bool(engine.mti_enabled),
            "monopulse": bool(engine.monopulse_enabled),
            "frequency_agility": bool(engine.frequency_agility_enabled),
            "pulse_doppler": bool(engine.pulse_doppler_enabled),
            "ecm": bool(engine.ecm_active),
            "cfar": engine.cfar.cfar_type if engine.cfar is not None else "",
            "cfar_loss_db": float(engine.cfar_loss_db),
            "pfa": float(engine.probability_false_alarm),
        },
        network=_network_frame(leader, engine) if leader.peers else None,
    )


def _covariance_2x2(matrix) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    block = np.asarray(matrix, dtype=float)[:2, :2]
    block = np.where(np.isfinite(block), block, 0.0)
    return (_vec(block[0]), _vec(block[1]))


def _network_frame(leader, viewed) -> NetworkFrame:
    members = leader.network_engines
    now = leader.current_time
    held = leader.network.nodes if leader.network is not None else {}
    others = []
    for index, member in enumerate(members):
        if member is viewed:
            continue
        radar = member.radar
        node = held.get(radar.radar_id)
        strobes = () if node is None else tuple(
            float(strobe.bearing_rad)
            for strobe in node.strobes
            if 0.0 <= now - strobe.timestamp <= leader.network.max_strobe_age_s
        )
        others.append(
            NetworkRadarFrame(
                index=index,
                name=str(radar.radar_id),
                position=_vec(radar.position),
                antenna_azimuth=float(radar.antenna_azimuth),
                scan_rate_rpm=float(radar.scan_rate_rpm),
                range_m=float(radar.instrumented_range_m),
                tracks=tuple(
                    _vec(track.position) for track in member.track_manager.get_confirmed_tracks()
                )
                if member.track_manager is not None
                else (),
                strobes=strobes,
            )
        )
    return NetworkFrame(
        viewed=members.index(viewed),
        names=tuple(str(member.radar.radar_id) for member in members),
        others=tuple(others),
        fused_tracks=tuple(
            FusedTrackFrame(
                fused_id=int(track.fused_id),
                position=_vec(track.state[:2]),
                velocity=_vec(track.state[2:4]),
                covariance=_covariance_2x2(track.covariance),
                sources=tuple(track.source_nodes),
            )
            for track in leader.fused_tracks
        ),
        jammer_fixes=tuple(
            JammerFixFrame(
                fix_id=int(fix.fix_id),
                position=_vec(fix.position),
                covariance=_covariance_2x2(fix.covariance),
                sigma_m=float(fix.sigma_m) if np.isfinite(fix.sigma_m) else float("inf"),
                ambiguous=bool(fix.ambiguous),
                sources=tuple(fix.node_ids),
            )
            for fix in leader.jammer_fixes
        ),
        link_delay_ms=float(leader.network.latency.delay_s * 1000.0) if leader.network else 0.0,
    )
