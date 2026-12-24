# SPDX-License-Identifier: AGPL-3.0-only
"""Plane and QuadPlane settings whose effect is measured in the flight (findings of the param_audit check).

Each rule rests on what the firmware does at that value and speaks as a warning only when the log shows it doing so.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .util import make_finding

CHECK_ID = "param_audit"
MANUAL, ACRO, AUTOTUNE = 0, 4, 8
# Design choice: a transition or a landing approach has the lift motors on below Q_ASSIST_SPEED for at most 10 s in 226 forum
# plane logs; 25 s and more is assistance that does not end.
ASSIST_RUN_S = 20.0
# Design choice: at AIRSPEED_MIN and above the wing should carry the plane alone. Two QuadPlanes were helped there for over 100 s,
# one for 6 s, the others for less than half a second.
ASSIST_ABOVE_MIN_S = 3.0
# Design choice: slower than this share of AIRSPEED_MIN it is a hover or the start of a transition, not slow flight.
ASSIST_MIN_SHARE = 0.5
# Design choice: 3 to 5 m/s below a minimum airspeed this low leaves no assistance speed worth the name (114819_0 has 5 m/s).
ASSIST_VMIN_REAL = 8.0
# Design choice: over the landing point (OVERSHOOT_NEAR_M) at this speed and then OVERSHOOT_M past it. The nearest other
# landing of 226 forum plane logs passed at 8.5 m/s and went 10 m past.
OVERSHOOT_NEAR_M, OVERSHOOT_SPEED, OVERSHOOT_M = 10.0, 8.0, 15.0
# QPOS.State (QuadPlane::position_control_state): the plane brakes from AIRBRAKE to POSITION2.
QPOS_AIRBRAKE, QPOS_POSITION2 = 2, 4
QPOS_GAP_S = 5.0
# Design choice: it began to brake where Q_TRANS_DECEL puts that, within this share. A landing mode switched on close to the point, or
# an approach without the brake phase, starts elsewhere. From 4.3 the firmware brakes 2 s of flight earlier (poscontrol_init_approach).
BRAKE_POINT_TOL = 0.2
BRAKE_LEAD_S, BRAKE_LEAD_FROM = 2.0, (4, 3)
# Design choice: no plane log has a roll limit between the 0.35 deg of a unit mistake and 15 deg.
ROLL_LIMIT_TINY, ROLL_LIMIT_HELD_S = 10.0, 10.0
# ArduPlane never limits the bank below this for its load factor (Plane::update_load_factor, Attitude.cpp).
STALL_BANK_MIN = 25.0
# It reckons from AIRSPEED_STALL, when that is set, from 4.7 on (the same function; 4.6.3 uses AIRSPEED_MIN alone).
STALL_SPEED_FROM = (4, 7)
# Design choice: how close the demand must lie to the computed limit, and how far that must be under the set roll limit.
STALL_BANK_TOL, STALL_BANK_CLEAR = 1.0, 3.0
# Design choice: five of 226 plane logs stay at this limit for 20 s or more, the next one for 14 s.
STALL_BANK_HELD_S = 20.0
# Design choice: the plane has to fly this share of the bank it is asked for, or the limit is not what keeps it from turning (56689_0
# banked 0.6 deg on a demand of 25).
BANK_FOLLOWED = 0.8
# Design choice: an airspeed under half the minimum is no speed a plane turns at (79903_1: 2.6 m/s, the sensor was not connected).
AIRSPEED_REAL_SHARE = 0.5
# Design choice: a plane joins a circle or turns home at its roll limit for up to 16 s; longer in one of these modes is a circle it
# cannot hold.
CIRCLE_LIMIT_S = 20.0
RTL, LOITER, GUIDED = 11, 12, 15
GRAVITY = 9.81
# Q_TILT_TYPE of tilting motors that also yaw the craft (Tiltrotor::TILT_TYPE_VECTORED_YAW).
TILT_VECTORED_YAW = 2
# The motors give up their own yaw torque for it from 4.1 on (disable_yaw_torque in the QuadPlane setup; not in 4.0.9).
TILT_YAW_ONLY_FROM = (4, 1)
# Design choice: the yaw controller asks for nearly all it has (RATE.YOut) for this share of the hover.
YAW_FULL, YAW_FULL_SHARE = 0.95, 0.05
# ATRP.Axis and the AUTOTUNE_AXES bit of the yaw axis.
AUTOTUNE_YAW_AXIS, AUTOTUNE_YAW_BIT = 2, 4
AUTOTUNE_MIN_S = 10.0
# CIRCLE, AUTO, RTL, LOITER, TAKEOFF, AVOID_ADSB, GUIDED: the autopilot steers, and the sticks add to it (Plane::stabilize_stick_mixing_fbw,
# Attitude.cpp, and Plane::read_radio, radio.cpp, 3.7.1 to 4.6.3).
STEERS_ITSELF = {1, 10, 11, 12, 13, 14, 15}
FENCE_BREACHED = 10  # ModeReason::FENCE_BREACHED: no stick acts while the fence brings the plane back (Plane::fence_stickmixing)
STICK_MIXING_OFF = {0, 3}  # NONE, VTOL_YAW
# Design choice: ten seconds in the air (faster than AUTO_MIN_SPEED, so not taxiing) show how the sticks are left.
AUTO_MIN_S, AUTO_MIN_SPEED = 10.0, 5.0
# Design choice: the stick stood above the middle for this share of the automatic flight and asked for this share of the headroom.
# Nine of 239 forum planes do that, none of them a fault-free flight; four fault-free ones push the stick up for a part of it.
NUDGE_SHARE, NUDGE_MIN = 0.9, 0.2
# Plane::throttle_watt_limiter (servos.cpp, 4.0 to 4.6.3) takes the throttle back while the battery gives more than BATT_WATT_MAX, down to
# 25%. Design choice: slower than AIRSPEED_MIN with the battery within POWER_NEAR of that limit and the throttle this far below THR_MAX, as
# long as the full-throttle rule asks for (SLOW_FULL_THROTTLE_S). Three forum planes set the limit; the other two pass it for 1 to 2 s.
POWER_NEAR, POWER_CUT_PCT, POWER_HELD_S = 0.9, 10.0, 10.0
# CIRCLE, FBWB, CRUISE, RTL, LOITER, TAKEOFF, AVOID_ADSB, THERMAL: the autopilot sets the throttle for an airspeed (does_auto_throttle, mode.h),
# so below the minimum it asks for more. A QuadPlane can hover in AUTO and GUIDED too, where a low throttle is meant.
HOLDS_AIRSPEED, MAY_HOVER = {1, 6, 7, 11, 12, 13, 14, 24}, {10, 15}
AUTO, TAKEOFF = 10, 13
# THR_SLEWRATE (in AUTO and TAKEOFF also TKOFF_THR_SLEW and LAND_THR_SLEW) is the most the throttle may change in percent a second; 0 switches it off and
# -1 makes it 255% a second (Plane::throttle_slew_limit, servos.cpp). Before 3.9.6 it reached function 70 alone, not the two motors of
# 73 and 74 (servos.cpp 3.9.0 and 3.9.7; release notes: "fixed throttle slew on dual-motor planes"). Design choice: over at least
# SLEW_SPAN_S a motor output rose SLEW_OVER_PCT points more than the highest of these limits allows. Of 933 forum logs 37840_0 (labelled
# so) does it; a limit of -1 leaves out 35048_2, from the same release, and 89643_0.
THROTTLE_FUNCTIONS, SLEW_FIXED = {70, 73, 74}, (3, 9, 6)
SLEW_SPAN_S, SLEW_GAP_S, SLEW_OVER_PCT = 0.3, 0.6, 25.0
NO_SLEW_LIMIT = 1e6
# Modes in which the stick is the throttle: MANUAL, TRAINING, STABILIZE, ACRO, FBWA, AUTOTUNE. Design choice: ENTRY_THROTTLE_PCT or more in
# the second before the switch, closed from ENTRY_FROM_S to ENTRY_TO_S after it, and the airspeed ENTRY_FAST times the cruise airspeed or
# more. Of 933 forum logs 64456_0 (labelled so) does it. A pilot who takes the plane back within ENTRY_LEFT_S makes it a warning.
STICK_THROTTLE = {0, 2, 3, 4, 5, 8}
# FBWB and CRUISE take the airspeed from the throttle stick, between the airspeed limits (Plane::calc_airspeed_errors, navigation.cpp).
STICK_AIRSPEED = {6, 7}
ENTRY_THROTTLE_PCT, ENTRY_FROM_S, ENTRY_TO_S, ENTRY_FAST, ENTRY_LEFT_S = 30.0, 0.3, 2.5, 1.15, 10.0
# QHOVER and QLOITER: the throttle stick below its middle asks for a descent at up to Q_PILOT_SPD_DN. In 4.7
# QuadPlane::get_pilot_velocity_z_max_dn_m returns that speed (now in m/s) as a whole number, so 0.7 m/s becomes 0
# (quadplane.cpp, branch ArduPilot-4.7; a float again in master). Design choice: the stick in its lowest STICK_LOW for STICK_LOW_S in all
# while the height target (QTUN.DAlt) went down by less than STICK_SINK_MS. gh35736_0 (labelled so) has 236 s of it.
Q_STICK_CLIMB, Q_SPEED_WHOLE = {18, 19}, (4, 7)
STICK_LOW, STICK_LOW_S, STICK_SINK_MS = 0.25, 5.0, 0.05


def plane_settings(log: FlightLog) -> list[Finding]:
    """Every rule of this module for one plane log."""
    return [
        *_assist_speed_too_high(log),
        *_transition_decel_too_high(log),
        *_roll_limit_tiny(log),
        *_circle_tighter_than_bank(log),
        *_stall_prevention_holds_bank(log),
        *_no_tilt_yaw(log),
        *_yaw_autotune_idle(log),
        *_throttle_nudged(log),
        *_power_limit_holds_throttle(log),
        *_slew_limit_passed(log),
        *_throttle_closed_on_entry(log),
        *_stick_cannot_descend(log),
    ]


def stick_channel(log: FlightLog, map_param: str, default: int) -> tuple[int, float, float, float]:
    """(channel, RCn_MIN, RCn_MAX, RCn_DZ) of a plane's stick."""
    n = int(log.params.get(map_param, default))
    low, high = log.params.get(f"RC{n}_MIN", 1100.0), log.params.get(f"RC{n}_MAX", 1900.0)
    return n, low, high, log.params.get(f"RC{n}_DZ", 30.0)


def sticks_act(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """Where a plane flies on its wing in a mode that steers itself and the firmware still takes the sticks."""
    from .attitude import _held, vtol_motors_on

    # No stick acts without a valid radio signal: THR_FS_VALUE marks a lost one.
    n, low, high, dz = stick_channel(log, "RCMAP_THROTTLE", 3)
    throttle = _held(log, "RCIN", f"C{n}", times)
    link = (throttle >= low - dz) & (throttle <= high + dz)
    if log.params.get("THR_FAILSAFE", 1):
        link &= throttle >= log.params.get("THR_FS_VALUE", 950.0)
    changes = sorted((float(r["timestamp"]), log.mode_reason(r)) for r in log.get("MODE") if "timestamp" in r)
    fenced = np.zeros(times.shape, dtype=bool)
    for k, (start, reason) in enumerate(changes):
        if reason == FENCE_BREACHED:
            fenced |= (times >= start) & (times < (changes[k + 1][0] if k + 1 < len(changes) else np.inf))
    ground = _held(log, "GPS", "Spd", times, min(log.instances("GPS"), default=None))
    return (
        _flying(log, times)
        & log.mode_mask(times, STEERS_ITSELF)
        & ~vtol_motors_on(log, times)
        & ~(ground < AUTO_MIN_SPEED)
        & link
        & ~fenced
    )


def since(log: FlightLog, release: tuple[int, int]) -> bool:
    """Whether the log's firmware is known to be ``release`` or later."""
    version = re.search(r"(\d+)\.(\d+)\.", log.meta.firmware_version or "")
    return version is not None and (int(version[1]), int(version[2])) >= release


def _airspeed(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """The autopilot's own airspeed (CTUN.As, Aspd in old logs) at ``times``: the one its limits and assistance use."""
    from .attitude import _held

    return _held(log, "CTUN", "As" if "As" in log.fields("CTUN") else "Aspd", times)


def _runs(times: np.ndarray, on: np.ndarray, gap_s: float) -> list[np.ndarray]:
    """Index runs of ``on``, the longest first; a break of up to ``gap_s`` does not end a run."""
    i = np.flatnonzero(on)
    if not i.size:
        return []
    parts = np.split(i, np.flatnonzero(np.diff(times[i]) > gap_s) + 1)
    return sorted(parts, key=lambda g: times[g[0]] - times[g[-1]])


def _flying(log: FlightLog, times: np.ndarray) -> np.ndarray:
    mask = log.flying_mask(times)
    return np.ones(times.shape, dtype=bool) if mask is None else mask


def _assist_speed_too_high(log: FlightLog) -> list[Finding]:
    """QuadPlane: Q_ASSIST_SPEED lies above the speed flown, so the lift motors never stop helping."""
    from .attitude import PLANE_Q_MODES, _held, vtol_motors_on
    from .config import Q_FRAME_TAILSITTER

    p = log.params
    assist = p.get("Q_ASSIST_SPEED", 0.0)
    name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin = p.get(name, 0.0)
    tailsitter = p.get("Q_TAILSIT_ENABLE", 0) > 0 or p.get("Q_FRAME_CLASS") == Q_FRAME_TAILSITTER
    if not p.get("Q_ENABLE") or assist <= 0 or vmin <= 0 or tailsitter:
        return []
    if vmin <= ASSIST_VMIN_REAL:
        advice = (
            f"{name} of {vmin:.0f} m/s is hardly the slowest speed this wing flies at: find that first, set {name} 20-30% above the "
            "stall speed, then Q_ASSIST_SPEED about 3 m/s below it (never 0, which the arming check refuses)."
        )
    elif assist <= vmin - 3:
        advice = (
            f"Q_ASSIST_SPEED already lies {vmin - assist:.0f} m/s below {name}, so look for why the plane flew this slowly: too little "
            "thrust, too much weight or drag, or an airspeed that reads low."
        )
    else:
        advice = (
            f"Set Q_ASSIST_SPEED about 3 m/s below {name} (5 m/s without an airspeed sensor) and still above the stall speed. "
            f"If {name} itself is wrong for this wing, correct that first. If the values are right, find out why the plane flew this "
            "slowly."
        )
    t = log.times("CTUN")
    v = _airspeed(log, t)
    ground = _held(log, "GPS", "Spd", t, min(log.instances("GPS"), default=None))
    moving = ~(ground < ASSIST_MIN_SHARE * vmin)  # a hover in wind has airspeed too
    helped = (
        _flying(log, t)
        & ~log.mode_mask(t, PLANE_Q_MODES | {MANUAL, ACRO})
        & vtol_motors_on(log, t)
        & moving
        & (v > ASSIST_MIN_SHARE * vmin)
        & (v < assist)
    )
    step = np.minimum(np.diff(t, append=t[-1:]), 1.0)
    runs = _runs(t, helped, 2.0)
    longest = float(t[runs[0][-1]] - t[runs[0][0]]) if runs else 0.0
    above_min = float(step[helped & (v >= vmin)].sum())
    if longest >= ASSIST_RUN_S or above_min >= ASSIST_ABOVE_MIN_S:
        run = runs[0]
        speed = float(np.median(v[run]))
        return [
            make_finding(
                CHECK_ID,
                Severity.WARN,
                "Q_ASSIST_SPEED above the speed flown: the lift motors kept helping",
                f"In the fixed-wing modes the lift motors ran below Q_ASSIST_SPEED ({assist:.0f} m/s) for {step[helped].sum():.0f} s, "
                f"at most {longest:.0f} s at a stretch, at a median airspeed of {speed:.1f} m/s (QTUN, CTUN). Under that speed a "
                "QuadPlane switches the lift motors on to hold it up, and a transition does not end while they help. The plane then "
                "flies on both sets of motors, uses far more battery and does not become a clean fixed wing. "
                f"{name} is {vmin:.0f} m/s, and {above_min:.0f} s of the assistance came at or above it.",
                recommendation=advice,
                time_start_s=float(t[run[0]]),
                time_end_s=float(t[run[-1]]),
                message_types=["QTUN", "CTUN", "PARM"],
                samples={
                    "Q_ASSIST_SPEED": assist,
                    name: vmin,
                    "longest_assist_s": round(longest, 1),
                    "assist_above_min_s": round(above_min, 1),
                    "median_airspeed": round(speed, 1),
                },
            )
        ]
    if assist <= vmin:
        return []
    return [
        make_finding(
            CHECK_ID,
            Severity.INFO,
            f"Q_ASSIST_SPEED above {name}",
            f"Q_ASSIST_SPEED ({assist:.0f} m/s) lies above {name} ({vmin:.0f} m/s). Between the two the autopilot may fly on the "
            "wing and still has the lift motors help, and a transition does not end before the plane is faster than "
            "Q_ASSIST_SPEED. This log does not show the lift motors helping there for long.",
            recommendation=advice,
            message_types=["PARM"],
            samples={"Q_ASSIST_SPEED": assist, name: vmin},
        )
    ]


def _transition_decel_too_high(log: FlightLog) -> list[Finding]:
    """QuadPlane: it reached the VTOL landing point still fast because it brakes less than Q_TRANS_DECEL assumes."""
    from .attitude import _held

    decel = log.params.get("Q_TRANS_DECEL", 0.0)
    t, (state, dist) = log.series_many("QPOS", ["State", "Dist"])
    if decel <= 0 or not t.size:
        return []
    receiver = min(log.instances("GPS"), default=None)
    v = _held(log, "GPS", "Spd", t, receiver)
    fix = _held(log, "GPS", "Status", t, receiver)
    seen = np.flatnonzero(~(fix < 3))  # without a 3D fix the distance and the speed are guesses
    lead = BRAKE_LEAD_S if since(log, BRAKE_LEAD_FROM) else 0.0
    for run in np.split(seen, np.flatnonzero(np.diff(t[seen]) > QPOS_GAP_S) + 1):
        s, d, speed = state[run], dist[run], v[run]
        braking = np.flatnonzero((s >= QPOS_AIRBRAKE) & (s <= QPOS_POSITION2))
        if not braking.size:
            continue
        start = braking[0]
        due = speed[start] ** 2 / (2.0 * decel) + lead * speed[start]
        if not abs(d[start] - due) <= BRAKE_POINT_TOL * due:
            continue
        near = np.flatnonzero((d <= OVERSHOOT_NEAR_M) & (speed >= OVERSHOOT_SPEED))
        near = near[near > start]
        if not near.size:
            continue
        over = near[0]
        past = float(d[over:].max() - d[over:].min())
        way = float(d[start] - d[over])
        if past < OVERSHOOT_M or way <= 0:
            continue
        reached = float((speed[start] ** 2 - speed[over] ** 2) / (2.0 * way))
        if not reached < decel:
            continue
        return [
            make_finding(
                CHECK_ID,
                Severity.WARN,
                "Overshot the VTOL landing point: Q_TRANS_DECEL too high",
                f"The QuadPlane began to brake {d[start]:.0f} m from its landing point at {speed[start]:.0f} m/s and was still at "
                f"{speed[over]:.0f} m/s {d[over]:.0f} m from it, then went {past:.0f} m past (QPOS.Dist, GPS.Spd). ArduPlane starts "
                f"braking at speed^2 / (2 x Q_TRANS_DECEL){' plus 2 s of flight' if lead else ''} from the point, and Q_TRANS_DECEL is {decel:.1f} m/s/s, but this plane "
                f"slowed down at only {max(reached, 0.0):.1f} m/s/s, so it started too late.",
                recommendation="Lower Q_TRANS_DECEL to what the plane reaches"
                + (f" (about {reached:.1f} m/s/s here, less with a tailwind)" if reached >= 0.2 else "")
                + ", so that it starts to brake further out.",
                time_start_s=float(t[run[start]]),
                time_end_s=float(t[run[-1]]),
                message_types=["QPOS", "GPS", "PARM"],
                samples={
                    "Q_TRANS_DECEL": round(decel, 2),
                    "measured_decel": round(reached, 2),
                    "speed_at_point": round(float(speed[over]), 1),
                    "overshoot_m": round(past, 1),
                },
            )
        ]
    return []


def _roll_limit(log: FlightLog) -> tuple[str, float]:
    """(parameter name, limit in deg); LIM_ROLL_CD held centidegrees until ROLL_LIMIT_DEG replaced it in 4.5."""
    name = log.param_name("ROLL_LIMIT_DEG", "LIM_ROLL_CD")
    value = log.params.get(name, 0.0)
    return name, value / 100.0 if name == "LIM_ROLL_CD" else value


def _roll_demand(log: FlightLog) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, size of the roll demand, where the wing carries the plane in a mode with a roll demand)."""
    from .attitude import PLANE_NO_TARGET_MODES, PLANE_Q_MODES, vtol_motors_on

    t, demand = log.series("ATT", "DesRoll")
    wing = (
        _flying(log, t)
        & ~log.mode_mask(t, PLANE_NO_TARGET_MODES | PLANE_Q_MODES | {ACRO})
        & ~vtol_motors_on(log, t)
    )
    return t, np.abs(demand), wing


def _followed(log: FlightLog, runs: list[np.ndarray]) -> list[np.ndarray]:
    """Those ``runs`` over ATT in which the plane flew the bank it was asked for (BANK_FOLLOWED)."""
    _, (demand, roll) = log.series_many("ATT", ["DesRoll", "Roll"])
    return [
        r
        for r in runs
        if np.median(roll[r] * np.sign(demand[r])) >= BANK_FOLLOWED * np.median(np.abs(demand[r]))
    ]


def _roll_limit_tiny(log: FlightLog) -> list[Finding]:
    """Plane: a roll limit so small that it cannot turn, as when degrees are entered for LIM_ROLL_CD."""
    name, limit = _roll_limit(log)
    if not 0 < limit < ROLL_LIMIT_TINY:
        return []
    t, demand, wing = _roll_demand(log)
    step = np.minimum(np.diff(t, append=t[-1:]), 1.0)
    held = wing & (demand >= 0.9 * limit)
    seconds = float(step[held].sum())
    if seconds < ROLL_LIMIT_HELD_S:
        return []
    value = log.params[name]
    unit = (
        f" {name} is in centidegrees: {value:.0f} deg is {value * 100:.0f}." if name == "LIM_ROLL_CD" else ""
    )
    first = float(t[np.flatnonzero(held)[0]])
    return [
        make_finding(
            CHECK_ID,
            Severity.CRITICAL,
            f"Roll limit of {limit:.2g} deg: the plane cannot turn",
            f"{name} = {value:.0f} limits the bank to {limit:.2g} deg in every mode that holds a bank. The roll demand stood at "
            f"that limit for {seconds:.0f} of {step[wing].sum():.0f} s (ATT.DesRoll), so the plane was asked to turn and could not.",
            recommendation=f"Set the roll limit to a normal bank angle, 45 deg by default.{unit}",
            time_start_s=first,
            message_types=["ATT", "PARM"],
            samples={name: value, "roll_limit_deg": round(limit, 2), "at_limit_s": round(seconds, 1)},
        )
    ]


def _stall_prevention_holds_bank(log: FlightLog) -> list[Finding]:
    """Plane: STALL_PREVENTION, not the roll limit, held the bank in a long turn."""
    p = log.params
    name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin = p.get(name, 0.0)
    if since(log, STALL_SPEED_FROM) and p.get("AIRSPEED_STALL", 0.0) > 0:
        name, vmin = "AIRSPEED_STALL", p["AIRSPEED_STALL"]
    if not p.get("STALL_PREVENTION") or vmin <= 0:
        return []
    limit_name, roll_limit = _roll_limit(log)
    t, demand, wing = _roll_demand(log)
    v = _airspeed(log, t)
    # Plane::update_load_factor: the bank whose load factor stalls the wing at this speed, 25 deg at the least.
    with np.errstate(divide="ignore", invalid="ignore"):
        bank = np.degrees(np.arccos(np.clip((vmin / v) ** 2, 0.0, 1.0)))
    bank = np.where(v <= vmin, STALL_BANK_MIN, np.maximum(bank, STALL_BANK_MIN))
    held = wing & (np.abs(demand - bank) < STALL_BANK_TOL) & (bank < roll_limit - STALL_BANK_CLEAR)
    runs = _followed(log, _runs(t, held, 1.0))
    if not runs:
        return []
    run = runs[0]
    longest = float(t[run[-1]] - t[run[0]])
    if longest < STALL_BANK_HELD_S:
        return []
    total = float(np.minimum(np.diff(t, append=t[-1:]), 1.0)[held].sum())
    speed, angle = float(np.median(v[run])), float(np.median(bank[run]))
    unreal = speed < AIRSPEED_REAL_SHARE * vmin
    doubt = (
        " No plane flies that far below its minimum: the airspeed itself is wrong, so look at the sensor first."
        if unreal
        else ""
    )
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            "Stall prevention limited the bank: the plane turns wide",
            f"STALL_PREVENTION held the roll demand at about {angle:.0f} deg for {longest:.0f} s at a stretch and {total:.0f} s in all, "
            f"although {limit_name} allows {roll_limit:.0f} deg (ATT.DesRoll). It limits the bank to what the wing can carry at "
            f"the present speed, reckoned from {name} ({vmin:.0f} m/s): 25 deg at or below it, more only with speed to spare. "
            f"The plane flew that turn at {speed:.1f} m/s (CTUN), so its turns came out wider than asked for.{doubt}",
            recommendation=f"Repair or calibrate the airspeed sensor before anything else, and leave {name} as it is until then."
            if unreal
            else f"Fly faster (AIRSPEED_CRUISE, TRIM_ARSPD_CM before 4.5), or lower {name} if it lies well above the "
            "real stall speed; keep it about 20-30% above that. Check that the airspeed is right. Turn STALL_PREVENTION off only "
            "when the airspeed cannot be trusted: it guards against a stall in a turn.",
            time_start_s=float(t[run[0]]),
            time_end_s=float(t[run[-1]]),
            message_types=["ATT", "CTUN", "PARM"],
            samples={
                name: vmin,
                "bank_limit_deg": round(angle, 1),
                "longest_held_s": round(longest, 1),
                "held_s": round(total, 1),
                "median_airspeed": round(speed, 1),
            },
        )
    ]


def _circle_tighter_than_bank(log: FlightLog) -> list[Finding]:
    """Plane: the loiter radius is smaller than the roll limit allows at the speed flown."""
    from .attitude import _held

    name, limit = _roll_limit(log)
    if limit < ROLL_LIMIT_TINY:  # a finding of its own
        return []
    t, demand, wing = _roll_demand(log)
    circling = log.mode_mask(t, {RTL, LOITER, GUIDED})
    runs = _followed(log, _runs(t, wing & circling & (demand >= limit - 0.3), 1.0))
    if not runs or t[runs[0][-1]] - t[runs[0][0]] < CIRCLE_LIMIT_S:
        return []
    run = runs[0]
    rtl = bool(log.mode_mask(t[run[:1]], {RTL})[0]) and log.params.get("RTL_RADIUS", 0.0) != 0
    radius_name = "RTL_RADIUS" if rtl else "WP_LOITER_RAD"
    radius = abs(log.params.get(radius_name, 0.0))
    # Over a full circle the ground speed averages out the wind.
    speed = float(np.nanmedian(_held(log, "GPS", "Spd", t[run], min(log.instances("GPS"), default=None))))
    tightest = speed**2 / (GRAVITY * float(np.tan(np.radians(limit))))
    if not 0 < radius < tightest:
        return []
    seconds = float(t[run[-1]] - t[run[0]])
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            f"{radius_name} tighter than the roll limit allows",
            f"The roll demand stood at the limit of {limit:.0f} deg ({name}) for {seconds:.0f} s while the plane circled at "
            f"{speed:.0f} m/s (ATT.DesRoll, GPS.Spd). At that speed and bank the tightest circle is about {tightest:.0f} m in radius, and "
            f"{radius_name} is {radius:.0f} m, so the plane flew a wider circle than it was told to.",
            recommendation=f"Set {radius_name} to at least {np.ceil(tightest * 1.3 / 5) * 5:.0f} m, with some bank to spare for wind, or raise "
            f"{name} if the airframe can bank further without stalling, or fly slower.",
            time_start_s=float(t[run[0]]),
            time_end_s=float(t[run[-1]]),
            message_types=["ATT", "GPS", "PARM"],
            samples={
                radius_name: radius,
                "roll_limit_deg": round(limit, 1),
                "tightest_radius_m": round(tightest, 1),
                "at_limit_s": round(seconds, 1),
            },
        )
    ]


def _no_tilt_yaw(log: FlightLog) -> list[Finding]:
    """Tilt-rotor QuadPlane set to yaw by tilting its motors, with no angle to tilt them by."""
    from .attitude import PLANE_Q_MODES

    p = log.params
    tilts = p.get("Q_ENABLE") and p.get("Q_TILT_ENABLE", 1) and p.get("Q_TILT_MASK")
    if not tilts or p.get("Q_TILT_TYPE") != TILT_VECTORED_YAW or p.get("Q_TILT_YAW_ANGLE") != 0:
        return []
    if not since(log, TILT_YAW_ONLY_FROM):
        return []
    t, out = log.series("RATE", "YOut")
    hover = _flying(log, t) & log.mode_mask(t, PLANE_Q_MODES)
    full = float(np.mean(np.abs(out[hover]) >= YAW_FULL)) if hover.any() else 0.0
    measured = full >= YAW_FULL_SHARE
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN if measured else Severity.INFO,
            "Tilt-rotor without yaw control in the hover: Q_TILT_YAW_ANGLE is 0",
            "Q_TILT_TYPE 2 yaws the QuadPlane by tilting its motors apart, and the firmware then takes yaw away from the motor speeds. "
            "Q_TILT_YAW_ANGLE is how far they may tilt for it, and it is 0, so nothing turns the craft in the hover."
            + (
                f" The yaw controller asked for all it had {full:.0%} of the hover (RATE.YOut)."
                if measured
                else ""
            ),
            recommendation="Measure how far the motors can tilt back past vertical and set Q_TILT_YAW_ANGLE to that angle, or set "
            "Q_TILT_TYPE to what the tilt mechanism is. Check the yaw direction with the propellers off.",
            message_types=["PARM", "RATE"] if measured else ["PARM"],
            samples={"Q_TILT_TYPE": 2.0, "Q_TILT_YAW_ANGLE": 0.0, "yaw_output_full_share": round(full, 2)},
        )
    ]


def _yaw_autotune_idle(log: FlightLog) -> list[Finding]:
    """Plane: AUTOTUNE tuned roll and pitch but never yaw, because ACRO_YAW_RATE is 0."""
    p = log.params
    if p.get("YAW_RATE_ENABLE") != 1 or p.get("ACRO_YAW_RATE") != 0:
        return []
    t, axis = log.series("ATRP", "Axis")
    if not int(p.get("AUTOTUNE_AXES", 7)) & AUTOTUNE_YAW_BIT or AUTOTUNE_YAW_AXIS in axis:
        return []
    t = t[log.mode_mask(t, {AUTOTUNE})]
    if not t.size or t[-1] - t[0] < AUTOTUNE_MIN_S:
        return []
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            "Yaw autotune never started: ACRO_YAW_RATE is 0",
            f"The plane flew AUTOTUNE between {t[0]:.0f} and {t[-1]:.0f} s with the yaw rate controller on (YAW_RATE_ENABLE 1) and yaw "
            "among AUTOTUNE_AXES, and the log has autotune records for the other axes but none for yaw (ATRP). ArduPlane tunes "
            "yaw only when ACRO_YAW_RATE is above 0, the rate the rudder stick then asks for.",
            recommendation="Set ACRO_YAW_RATE to the yaw rate the plane can reach, 90 deg/s for a typical one, and fly AUTOTUNE "
            "again with full rudder inputs.",
            time_start_s=float(t[0]),
            time_end_s=float(t[-1]),
            message_types=["ATRP", "PARM"],
            samples={"ACRO_YAW_RATE": 0.0, "YAW_RATE_ENABLE": 1.0},
        )
    ]


def _throttle_nudged(log: FlightLog) -> list[Finding]:
    """Plane: the throttle stick stood above the middle all through the automatic flight and made it faster."""
    p = log.params
    n, low, high, dz = stick_channel(log, "RCMAP_THROTTLE", 3)
    t, pwm = log.series("RCIN", f"C{n}")
    if not p.get("THROTTLE_NUDGE") or not t.size or high - low <= dz:
        return []
    on = sticks_act(log, t)
    step = np.minimum(np.diff(t, append=t[-1:]), 1.0)
    if float(step[on].sum()) < AUTO_MIN_S:
        return []
    if p.get(f"RC{n}_REVERSED", 0) or p.get(f"RC{n}_REV", 1) == -1:
        pwm = low + high - pwm
    # RC_Channel::pwm_to_range_dz, then Plane::read_radio: (control_in - 50) x 0.02 of the headroom.
    nudge = np.clip(2.0 * (pwm - low - dz) / (high - low - dz) - 1.0, 0.0, 1.0)[on]
    if float(np.mean(nudge >= NUDGE_MIN)) < NUDGE_SHARE:
        return []
    typical = float(np.median(nudge))
    cruise_name = log.param_name("AIRSPEED_CRUISE", "TRIM_ARSPD_CM")
    max_name = log.param_name("AIRSPEED_MAX", "ARSPD_FBW_MAX")
    cruise = p.get(cruise_name, 0.0) / (100.0 if cruise_name == "TRIM_ARSPD_CM" else 1.0)
    sensed = p.get("ARSPD_USE") == 1 and p.get("ARSPD_TYPE", 1) > 0
    if sensed:
        extra = max((p.get(max_name, 0.0) - cruise) * typical, 0.0)
        effect = f"about {extra:.1f} m/s on top of {cruise_name} ({cruise:.0f} m/s)"
    else:
        extra = max((p.get("THR_MAX", 100.0) - p.get("TRIM_THROTTLE", 45.0)) * typical, 0.0)
        effect = (
            f"about {extra:.0f} points of throttle on top of TRIM_THROTTLE, as no airspeed sensor is in use"
        )
    return [
        make_finding(
            CHECK_ID,
            Severity.INFO,
            "Throttle stick above the middle sped up the whole automatic flight (THROTTLE_NUDGE)",
            f"In the modes that steer themselves the throttle stick stood at {50 + typical * 50:.0f}% (RCIN), and with THROTTLE_NUDGE on, "
            f"every step above 50% makes the plane fly faster than set: here {effect}. "
            "When the radio link drops, the addition drops with it.",
            recommendation="Leave the throttle stick at or below the middle in the automatic modes, or set THROTTLE_NUDGE to 0, and set the "
            f"speed you want with {cruise_name} and TRIM_THROTTLE. Ignore this if the higher speed was meant.",
            time_start_s=float(t[on][0]),
            time_end_s=float(t[on][-1]),
            message_types=["RCIN", "MODE", "PARM"],
            samples={
                "nudge": round(typical, 2),
                "added_airspeed_ms" if sensed else "added_throttle_points": round(extra, 1),
                "automatic_s": round(float(step[on].sum()), 1),
            },
        )
    ]


def _power_limit_holds_throttle(log: FlightLog) -> list[Finding]:
    """Plane: BATTn_WATT_MAX kept the forward throttle down while the plane was slower than its minimum."""
    from .attitude import _held

    p = log.params
    vmin_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin, thr_max = p.get(vmin_name, 0.0), p.get("THR_MAX", 100.0)
    t = log.times("CTUN")
    field = "ThO" if "ThO" in log.fields("CTUN") else "ThrOut"
    asks = log.mode_mask(t, HOLDS_AIRSPEED | (set() if p.get("Q_ENABLE") else MAY_HOVER))
    for n in log.instances("BAT") or [0]:
        name = f"BATT{n + 1 if n else ''}_WATT_MAX"
        limit = p.get(name, 0.0)
        if limit <= 0 or not t.size:
            continue
        throttle = _held(log, "CTUN", field, t)
        instance = n if log.instances("BAT") else None
        power = _held(log, "BAT", "Volt", t, instance) * _held(log, "BAT", "Curr", t, instance)
        held = (
            _flying(log, t)
            & asks
            & (_airspeed(log, t) < vmin)
            & (power >= POWER_NEAR * limit)
            & (throttle > 0)
            & (throttle <= thr_max - POWER_CUT_PCT)
        )
        runs = _runs(t, held, 1.0)
        if not runs or t[runs[0][-1]] - t[runs[0][0]] < POWER_HELD_S:
            continue
        run = runs[0]
        seconds, speed = float(t[run[-1]] - t[run[0]]), float(np.median(_airspeed(log, t)[run]))
        cut, drawn = float(np.median(throttle[run])), float(np.median(power[run]))
        return [
            make_finding(
                CHECK_ID,
                Severity.WARN,
                f"Battery power limit held the forward throttle at {cut:.0f}%: {name}",
                f"For {seconds:.0f} s the plane flew at {speed:.1f} m/s, below {vmin_name} ({vmin:.0f} m/s), in a mode that sets the "
                f"throttle itself, and the forward throttle still stood at {cut:.0f}% although THR_MAX is {thr_max:.0f}% (CTUN). The battery gave {drawn:.0f} W (BAT) and {name} is "
                f"{limit:.0f} W: above that limit ArduPlane takes the forward throttle back, down to 25%. On a QuadPlane the lift motors' "
                "power counts too, so a transition may leave nothing for the forward motor and never end.",
                recommendation=f"Raise {name} above what lift and forward motors draw together, if battery, wiring and ESCs carry it, or set it "
                "to 0 to switch the limit off.",
                time_start_s=float(t[run[0]]),
                time_end_s=float(t[run[-1]]),
                message_types=["CTUN", "BAT", "PARM"],
                samples={
                    name: limit,
                    "battery_w": round(drawn),
                    "throttle_pct": round(cut, 1),
                    "held_s": round(seconds, 1),
                    "median_airspeed": round(speed, 1),
                },
            )
        ]
    return []


def _slew_limit_passed(log: FlightLog) -> list[Finding]:
    """Plane: a motor output rose far faster than the slew limits allow, in a mode that sets the throttle itself."""
    p, worst = log.params, None
    if p.get("Q_ENABLE"):
        return []  # a tailsitter hovers on these outputs, where they must answer at once
    fields = log.fields("RCOU")
    for name, function in p.items():
        m = re.fullmatch(r"SERVO(\d+)_FUNCTION", name)
        if m is None or function not in THROTTLE_FUNCTIONS or f"C{m[1]}" not in fields:
            continue
        t, pwm = log.series("RCOU", f"C{m[1]}")
        low, high = p.get(f"SERVO{m[1]}_MIN", 1100.0), p.get(f"SERVO{m[1]}_MAX", 1900.0)
        if t.size < 3 or high <= low:
            continue
        output = 100.0 * (pwm - low) / (high - low)
        if p.get(f"SERVO{m[1]}_REVERSED"):
            output = 100.0 - output
        armed = log.armed_mask(t)
        on = log.mode_mask(t, HOLDS_AIRSPEED | MAY_HOVER) & (True if armed is None else armed)
        limit = np.full(t.size, _slew_limit(p, ("THR_SLEWRATE",)))
        limit[log.mode_mask(t, {AUTO, TAKEOFF})] = _slew_limit(
            p, ("THR_SLEWRATE", "TKOFF_THR_SLEW", "LAND_THR_SLEW")
        )
        # 1 ms of grace: at 10 Hz three records are 0.29999 s apart.
        back = np.maximum(np.searchsorted(t, t - SLEW_SPAN_S + 1e-3, side="right") - 1, 0)
        span = t - t[back]
        over = output - output[back] - limit * span
        # The output is written between two records: a rise may have begun just after the one before.
        over -= limit * float(np.median(np.diff(t)))
        over[~(on & on[back] & (span >= SLEW_SPAN_S - 1e-3) & (span <= SLEW_GAP_S))] = -np.inf
        i = int(np.argmax(over))
        if over[i] >= SLEW_OVER_PCT and (worst is None or over[i] > worst[0]):
            worst = (
                over[i],
                int(m[1]),
                int(function),
                t[back[i]],
                t[i],
                output[back[i]],
                output[i],
                limit[i],
            )
    if worst is None:
        return []
    _, n, function, t0, t1, before, after, limit_pct = worst
    version = re.search(r"(\d+)\.(\d+)\.(\d+)", log.meta.firmware_version or "")
    twin_bug = function != 70 and version is not None and tuple(map(int, version.groups())) < SLEW_FIXED
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            f"Throttle rose from {max(before, 0.0):.0f} to {after:.0f}% in {t1 - t0:.1f} s, past its slew limit",
            f"At t={t1:.1f}s motor output {n} (RCOU.C{n}) went from {max(before, 0.0):.0f} to {after:.0f}% in {t1 - t0:.1f} s in a mode that sets the "
            f"throttle itself. The slew limits (THR_SLEWRATE, and in AUTO and TAKEOFF TKOFF_THR_SLEW) allow {limit_pct:.0f}% a second at most here, so "
            "the firmware did not apply them to this output. Full power at once on a light or slow plane twists it with the motor torque "
            "and pulls the current up in one step."
            + (
                f" The motor is one of two (SERVO{n}_FUNCTION {function}), and before ArduPlane 3.9.6 the limit reached a single throttle "
                "output only."
                if twin_bug
                else ""
            ),
            recommendation=(
                "Update to ArduPlane 3.9.6 or later, where the limit covers both motors, and check it on the ground without propellers."
                if twin_bug
                else "Check on the ground, without propellers, that the throttle output ramps up at the rate set."
            ),
            time_start_s=float(t0),
            time_end_s=float(t1),
            message_types=["RCOU", "MODE", "PARM"],
            samples={
                "throttle_from_pct": round(max(before, 0.0)),
                "throttle_to_pct": round(after),
                "slew_limit_pct_s": round(limit_pct),
            },
        )
    ]


def _slew_limit(p: dict[str, float], names: tuple[str, ...]) -> float:
    """The highest of these slew limits (percent a second); NO_SLEW_LIMIT when one of them is off."""
    set_to = [p.get("THR_SLEWRATE", 100.0)] + [p[k] for k in names[1:] if p.get(k)]
    return NO_SLEW_LIMIT if min(set_to) <= 0 else max(set_to)


def _throttle_closed_on_entry(log: FlightLog) -> list[Finding]:
    """Plane: flown much faster than the cruise airspeed by hand, the throttle closed as the autopilot took it over."""
    from .. import ardupilot_meta as meta

    cruise_name = log.param_name("AIRSPEED_CRUISE", "TRIM_ARSPD_CM")
    cruise = log.params.get(cruise_name, 0.0) / (100.0 if cruise_name == "TRIM_ARSPD_CM" else 1.0)
    t = log.times("CTUN")
    if cruise <= 0 or t.size < 3:
        return []
    throttle = log.series("CTUN", "ThO" if "ThO" in log.fields("CTUN") else "ThrOut")[1]
    speed, flying = _airspeed(log, t), _flying(log, t)
    floor = max(log.params.get("THR_MIN", 0.0), 0.0) + 1.0
    takes_over = (HOLDS_AIRSPEED - STICK_AIRSPEED) | (set() if log.params.get("Q_ENABLE") else MAY_HOVER)
    # Without an airspeed TECS sets the throttle by the pitch alone.
    if log.params.get("ARSPD_USE") != 1 and not log.params.get("TECS_SYNAIRSPEED"):
        return []
    armed = log.armed_mask(t)
    modes = [
        (float(r["timestamp"]), r.get("ModeNum", r.get("Mode"))) for r in log.get("MODE") if "timestamp" in r
    ]
    ends = [at for at, _ in modes[2:]] + [float("inf")]
    for (_, old), (at, new), end in zip(modes, modes[1:], ends, strict=False):
        before, after = (t >= at - 1.0) & (t < at) & flying, (t >= at + ENTRY_FROM_S) & (t <= at + ENTRY_TO_S)
        if old not in STICK_THROTTLE or new not in takes_over or throttle.size != t.size:
            continue
        if not before.any() or not after.any() or end < at + ENTRY_TO_S:
            continue
        if armed is not None and not armed[before | after].all():
            continue  # a disarmed motor stands still whatever TECS asks (91619_0)
        held, flown = float(np.median(throttle[before])), float(np.median(speed[before]))
        if held < ENTRY_THROTTLE_PCT or throttle[after].max() > floor or not flown >= ENTRY_FAST * cruise:
            continue
        left = end - at <= ENTRY_LEFT_S
        name = meta.mode_name(int(new), "plane")
        return [
            make_finding(
                CHECK_ID,
                Severity.WARN if left else Severity.INFO,
                f"Throttle closed on the switch to {name}: flown at {flown:.0f} m/s, {cruise_name} asks for {cruise:.0f}",
                f"At t={at:.1f}s the plane flew at {flown:.1f} m/s (CTUN) on {held:.0f}% throttle when it was switched to {name}, and the throttle went to "
                f"{throttle[after].max():.0f}%. In that mode the autopilot flies the cruise airspeed, {cruise_name} = {cruise:.1f} m/s. A plane "
                f"{flown - cruise:.0f} m/s faster has energy to lose, so it closes the throttle until the speed is down: the motor did not fail."
                + (f" The mode was left again after {end - at:.1f} s." if left else ""),
                recommendation=f"Set {cruise_name} to the airspeed this plane is meant to cruise at (with AIRSPEED_MIN and AIRSPEED_MAX, "
                "ARSPD_FBW_MIN and _MAX before 4.5, around it), after making sure that the airspeed reading is right, or slow down before the switch.",
                time_start_s=at,
                time_end_s=at + ENTRY_TO_S,
                message_types=["MODE", "CTUN", "PARM"],
                samples={
                    "airspeed_ms": round(flown, 1),
                    "cruise_ms": round(cruise, 1),
                    "throttle_before_pct": round(held),
                },
            )
        ]
    return []


def _stick_cannot_descend(log: FlightLog) -> list[Finding]:
    """QuadPlane on 4.7: Q_PILOT_SPD_DN under 1 m/s is cut to 0, so the throttle stick cannot bring it down in QHOVER or QLOITER."""
    p = log.params
    down = p.get("Q_PILOT_SPD_DN") or p.get("Q_PILOT_SPD_UP", 0.0)
    name = "Q_PILOT_SPD_DN" if p.get("Q_PILOT_SPD_DN") else "Q_PILOT_SPD_UP"
    if not 0 < down < 1 or not since(log, Q_SPEED_WHOLE):
        return []
    n, low, high, _ = stick_channel(log, "RCMAP_THROTTLE", 3)
    t, target = log.series("QTUN", "DAlt")
    tr, pwm = log.series("RCIN", f"C{n}")
    if t.size < 3 or tr.size < 3 or high <= low:
        return []
    stick = (np.interp(t, tr, pwm) - low) / (high - low)
    if p.get(f"RC{n}_REVERSED"):
        stick = 1.0 - stick
    asked = _flying(log, t) & log.mode_mask(t, Q_STICK_CLIMB) & (stick <= STICK_LOW)
    both = asked[1:] & asked[:-1] & (np.diff(t) <= 1.0)
    seconds, sunk = float(np.diff(t)[both].sum()), -float(np.diff(target)[both].sum())
    if seconds < STICK_LOW_S or sunk >= STICK_SINK_MS * seconds:
        return []
    first = float(t[np.flatnonzero(asked)[0]])
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            f"Throttle stick down did not descend: {name} {down:.2g} m/s counts as 0",
            f"For {seconds:.0f} s in QHOVER or QLOITER, first at t={first:.1f}s, the throttle stick stood in its lowest quarter (RCIN), and the height target "
            f"changed by {-sunk:+.1f} m in all (QTUN.DAlt). ArduPlane 4.7 takes the pilot's descent speed as a whole number of metres "
            f"a second: {name} = {down:.2g} becomes 0, and the stick can ask for a climb but not for a descent.",
            recommendation="Set Q_PILOT_SPD_DN to 1 or more, in whole metres a second, until a release corrects this. To come down now, switch to "
            "QLAND or QRTL, which use their own speeds; do not disarm in the air.",
            time_start_s=first,
            time_end_s=float(t[np.flatnonzero(asked)[-1]]),
            message_types=["QTUN", "RCIN", "PARM"],
            samples={
                name: round(down, 2),
                "stick_low_s": round(seconds, 1),
                "target_change_m": round(-sunk, 1),
            },
        )
    ]
