# SPDX-License-Identifier: AGPL-3.0-only
"""Incident timeline: what went wrong first, and what followed the crash.

A crash log is full of consequences: after an impact the vibration spikes, the
attitude error explodes and the GPS drops out, and a severity-sorted report puts
those at the top. Forum helpers answer one question first: *what went wrong
first, and is the rest just the crash?* This module answers it deterministically
by ordering events in time. It never claims causation; it only says what came
first and what came after.

* **Impact**: the earliest of an ERR CRASH_CHECK onset (Subsys 12), the firmware's
  "Crash: Disarming" message, or the log ending while still armed; on a plane also a hard
  touchdown after the flare, an abrupt stop from flying speed, or a log that ends mid-dive.
* **Onset**: while armed and before the impact, the start of the first WARN/CRITICAL finding in
  the order given (the report's ranking) that is an event; without one the earliest firmware
  verdict message, failsafe-driven mode change (MODE.Rsn) or ERR onset. With an impact, only the
  armed period that ends in it counts: an anomaly from an earlier flight (before a disarm) is
  listed, not the onset.
* Findings that start at or after the impact are flagged ``after_impact``.

Sources: ArduCopter/crash_check.cpp, libraries/AP_Vehicle/ModeReason.h,
libraries/AP_Logger/AP_Logger.h (LogErrorSubsystem CRASH_CHECK = 12), Copter-4.6.3.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .ardupilot_meta import (
    ERR_EKF_PRIMARY,
    ERR_FLIGHT_MODE,
    MODE_REASONS,
    err_code_name,
    err_subsystem_name,
    ev_name,
    mode_name,
)
from .checks.attitude import (
    LATE_LOOP_TITLE,
    NO_LIFT_FLOWN_M,
    NOISE_TITLE,
    PLANE_NO_TARGET_MODES,
    PLANE_Q_MODES,
    SLOW_RATE_TITLE,
    SLUGGISH_TITLE,
    TAILSITTER_FRAME_CLASS,
    flew_on_level,
    height_over_takeoff,
)
from .checks.events import FELL_ACC, SET_DOWN_ACC, _felt
from .checks.firmware import (
    EKF_VARIANCE_TITLE,
    ERR_EKF_CHECK,
    FAILSAFE_REASONS,
    RESTART_TITLE,
    ekf_settled_on_ground,
    level_at_the_crash_check,
    verdict_for,
)
from .checks.gps import FIX_3D
from .checks.power import VCC_LOW_TITLE, VCC_UNSTABLE_TITLE
from .checks.thrust_loss import ERR_THRUST_LOSS_CHECK, THRUST_LOSS_MSG, held_motors
from .checks.util import flown_after, wrap_180
from .flight_log import FLEW_M, FlightLog, kept
from .model import Finding, IncidentTimeline, Severity, TimelineEvent

# Design choice: of the 17 forum planes whose log records no arming and stops 1.5 m or more above the take-off, those at 2-8 m
# include normal landings on other ground (142805_0, 73403_0); the eight at 17 m and above stopped in the air or in a crash.
CUT_ALOFT_M = 10.0
ERR_CRASH_CHECK = 12  # LogErrorSubsystem::CRASH_CHECK
# LogErrorCode::CRASH_CHECK_CRASH. ECode 2 (CRASH_CHECK_LOSS_OF_CONTROL) is written by
# Copter's parachute_check() while still airborne, so it is an anomaly, not the impact.
# Source: Copter-4.6.3 libraries/AP_Logger/AP_Logger.h, ArduCopter/crash_check.cpp.
ERR_CRASH_CODE_CRASH = 1
# EV ids worth showing as context on the timeline (AP_Logger.h LogEvent).
_CONTEXT_EVENTS = {10, 11, 15, 17, 18, 28, 54}
# Design choice: findings starting this close after the impact time are still
# "after impact" (the impact sample and its own aftermath share a timestamp).
IMPACT_SLACK_S = 0.0
# A plane has no crash check of its own. Design choice: it hit the ground when, armed, its GPS
# ground speed (first receiver) fell from at least STOP_FROM_MS to at most STOP_TO_MS within
# STOP_WINDOW_S, the first IMU's vertical acceleration moved at least STOP_JOLT_MS2 away from 1 g
# in that window (from 1 s before), and in the STOP_SINK_LOOKBACK_S before that jolt GPS VZ showed
# a descent of at least STOP_SINK_MS. Measured on the 13 benchmark and 4 forum Plane logs: it marks
# 3 of the 8 labelled crashes and one forum crash (sinking 5.1-13.2 m/s, jolts 71-92 m/s^2) and
# nothing else; a MANUAL glide-in with the throttle cut (2.4 m/s, 43 m/s^2, disarmed 4 s later)
# is the one stop the sink gate leaves out. Hard touchdowns after a flare are landing.py's.
STOP_FROM_MS = 8.0
STOP_TO_MS = 1.0
STOP_WINDOW_S = 2.5
STOP_JOLT_MS2 = 40.0
# Design choice: a jolt that size is a hit, not vibration, when the 2 s before it stayed under half of it.
HIT_CALM_S = 2.0
# Copter's THROW mode confirms a throw within 0.5 s of the first free fall (ModeThrow::throw_detected, ArduCopter 3.6 mode_throw.cpp). Design
# choice: the push of the hand before that takes no longer.
THROW_MODE, THROW_SEEN_S = 18, 1.0
LAUNCH_S = 0.5  # design choice: a plane that the firmware called flying (STAT.isFlying) this long before is not being launched
STOP_SINK_MS = 4.0
STOP_SINK_LOOKBACK_S = 3.0
# Without that sink the stop is a hit when the speed fell faster than a slide can take it: friction on the belly brakes at about 1 g at most,
# and a 5 Hz GPS reads the healthy landings up to 11.5 m/s^2. Design choice, on 221 forum planes: over it lie 99973_0 (into a hillside,
# 23) and gh25290_1 (a QuadPlane that flew flat into the ground at 9.7 m/s, 16), and nothing else that sank slower than STOP_SINK_MS.
STOP_DECEL_MS2 = 1.4 * 9.80665
EV_NOT_LANDED = 28
# Design choice: motors at less than half of the flight's median output do not carry the craft, and one hit in its last minute
# may hang in a tree.
IDLE_SHARE, HIT_BEFORE_END_S = 0.5, 60.0
# Design choice: a plane log that stops while the plane is still flying and sinking stopped within
# a fraction of a second of the impact (before or after it), so the end of the recording is the
# impact: in its last END_DIVE_WINDOW_S the first GPS receiver, holding a 3D fix, read a ground
# speed of STOP_FROM_MS or more and a descent of STOP_SINK_MS or more. Measured on the same Plane logs: 4 of the 5 labelled
# crashes the stop rule misses end so (18.9-39.5 m/s, sinking 6.5-67.2 m/s); every other log ends
# at rest (0.9 m/s at most), so no log that ends in normal flight was there to test against.
END_DIVE_WINDOW_S = 1.0
# A hard hit (hard_hits) is the impact when the flight was over HIT_DOWN_S later at most and one of these holds: the craft lay
# at FELL_OVER_DEG or more in the seconds after it, roll and pitch were UPSET_DEG or more off their targets in the 2 s before
# it (the 30 deg of Copter's crash check), or the first GPS receiver read a descent of STOP_SINK_MS or more there. Copter's
# own crash check says so only after 2 s of motionless lying (CRASH_CHECK_TRIGGER_SEC, crash_check.cpp).
HIT_DOWN_S, UPSET_DEG = 15.0, 30.0
# ... or a copter that had followed its targets lay past CAPSIZED_DEG within THROWN_S of it: it flew into something and was thrown
# over (32040_0: from 5 deg off to 102 deg in 0.3 s, then it thrashed about for 5 s). Design choice.
CAPSIZED_DEG, THROWN_S = 80.0, 1.0
HIT_LABEL = "hard hit that ended the flight"
# A fall that ends in stillness: a GPS sink of STOP_SINK_MS or more, FALL_REST_S or less before the craft lies as still as
# REST_* for LIE_S, with a jolt of FALL_JOLT_MS2 in between, which is the impact. A landing touches down far slower; a
# copter that brakes a fast descent into a calm hover, or a glider in smooth air, has no such jolt.
FALL_REST_S, LIE_S, FALL_JOLT_MS2 = 3.0, 3.0, STOP_JOLT_MS2 / 2
FALL_LABEL = "fell and then lay still"
END_HIT_S = 1.5  # design choice, as consequences.HIT_LOSS_S
DISARM_FALL_LABEL = "fell to the ground after a disarm in the air"
# Design choice, as consequences.FALL_S: a loss of attitude over for this long was flown out of. Of the labelled forum logs whose onset
# was a bare one of these, ten had it over by then and none names it as the cause (87408_0: 21 s and a climb to 45 m later).
FLOWN_OUT_S = 10.0
# Design choice: the first strong jolt this long before a crash check is the hit it saw. Of 46 forum logs with one, 27 have a jolt of
# FALL_JOLT_MS2 or more in that time, 2.0 to 7.3 s before it (median 2.8 s).
CRASH_CHECK_LAG_S = 8.0
# Design choice: a descent of STOP_SINK_MS that is under half of it this soon after stopped at the ground (forum log 145916_0: from
# 6.4 m/s to a bounce within 1.2 s).
DESCENT_STOP_S = 1.5
# Design choice: a crash sets the landed flag too, at the very end of a recording (11283_0, 146624_0: 0.1 s before it).
LANDED_CUT_S = 0.5
# An onset this long before the impact was flown on from: the anomaly nearest to the impact is named beside it.
FLOWN_ON_S = 30.0
# Falling at the end of the log, whatever the ground speed: no ArduPilot mode sinks a copter this fast by default.
END_FALL_SINK_MS = 8.0
END_ARMED_LABEL = "log ended while armed"
END_DIVE_LABEL = "log ended in a dive or a fall"
# A log that ends armed is the impact only when the last armed stretch shows flight: Copter's
# NOT_LANDED event, or a barometric altitude range or GPS ground speed of at least these. Design
# choice: forum log 145787_1 (armed on the bench for 4 s, never took off) reads 0.2 m and 0.1 m/s;
# the 11 other logs that end armed, on the benchmark and 4 forum pools, read 2.1 m or more.
LEFT_GROUND_ALT_M = 1.0
# A log that stops within END_FALL_AFTER_DISARM_S of a disarm while the first GPS receiver, holding
# a 3D fix, reads a descent of STOP_SINK_MS or more in its last END_DIVE_WINDOW_S fell after the
# disarm, and the end of the log is the impact. Design choice: forum log 144992 (a quadplane
# disarmed at 20 m by a stick-mapped switch) ends 3.2 s after the disarm sinking 15.7 m/s; of the
# other logs that end disarmed on the benchmark and 4 forum pools, the one that still reads a
# descent (145382_0, 7.4 m/s from a GPS on the ground) ends 14 s after its disarm.
END_FALL_AFTER_DISARM_S = 5.0
END_FALL_LABEL = "log ended falling after a disarm"
LEFT_GROUND_SPEED_MS = 1.0
# Design choice: after an impact it took off again when it was in the air for FLOWN_ON_S within which it rose or sank by
# AGAIN_M. Plane's isFlying also turns on for a wreck that is carried away (126449_1, 2 m) or lies still (102276_0).
# One that was armed anew needs no such time (87611_0 climbed 16 m in 19 s): of 37 armings after an impact on the forum logs
# with a barometer, 30 moved it by 2.7 m at most from arming to disarming and the other seven by 7.7 m or more.
AGAIN_M = 5.0
GRAVITY = 9.80665
SAME_RECORD_S = (
    0.05  # design choice: the message and the ERR record of one event are written within milliseconds
)
# A log that ends armed after the vehicle lay still for REST_END_S or more did not stop at the
# impact. Still: the first IMU's rotation under REST_GYRO_RADS and its acceleration within
# REST_ACC_MS2 of 1 g, and the first GPS under LEFT_GROUND_SPEED_MS. The impact is the largest
# jolt of STOP_JOLT_MS2 or more in the REST_JOLT_LOOKBACK_S before the stillness; without one the
# vehicle landed and the log has no impact. Design choice: of the 12 logs that end armed on the
# benchmark and 4 forum pools, three end still for 6.8-79 s: forum 142142_0 (a VTOL that lost
# motor power, 93 m/s^2 then 65 s still) and two landings (21 and 22 m/s^2); the rest move until
# the last 0.2 s.
REST_END_S = 5.0
REST_GYRO_RADS = 0.2
REST_ACC_MS2 = 2.0
REST_JOLT_LOOKBACK_S = 3.0
# A log that ends armed but long after the land detector (STAT.isFlying, EV LAND_COMPLETE) had the vehicle down was
# unplugged, not cut in flight, unless its touchdown jolted by STOP_JOLT_MS2 or more. isFlying lags the touchdown by up
# to 3 s, so the jolt is looked for LANDED_JOLT_S either side. Design choice: of the 47 forum logs that end armed, four
# end 78 s or more after flight: two landings (18 and 21 m/s^2, 101680_0 and 143955_0) and two hard ones (97 and 102).
LANDED_JOLT_S = 6.0
# Design choice: a vehicle that rests at more than this lean fell over, it did not land.
FELL_OVER_DEG = 40.0
REST_LABEL = "jolt before the vehicle lay still, armed, to the end of the log"
# A recording that stops while the vehicle still flies as told did not stop because of a crash: the autopilot stopped.
# Design choice: over its last second roll and pitch stayed within UNDER_CONTROL_DEG of their targets (half of the 30 deg
# Copter's crash check asks for), and no sink of STOP_SINK_MS nor, over 3 s, a jolt of STOP_JOLT_MS2 was seen.
UNDER_CONTROL_DEG, UNDER_CONTROL_S = 15.0, 1.0
# ... nor did it shake or tumble: roll and pitch turned within this of the rate the controller asked for. Design choice: 16
# forum logs that stopped under control stay at 70 deg/s or less; 45544_0, a helicopter that shook itself apart, has 430.
UNDER_CONTROL_RATE_DPS = 100.0


def _num(v: object) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _in_armed(t: float, armed: list[tuple[float, float]], never_armed: bool = False) -> bool:
    """Whether ``t`` falls in an armed interval. Unknown arming counts as armed; a log that
    records arming and never armed (a .tlog of the vehicle on the bench) has no armed time."""
    if never_armed:
        return False
    return not armed or any(a <= t <= b for a, b in armed)


# Checks whose findings describe the whole log (a statistic, a parameter, a boot-time
# message), not a moment in the flight. They are reported as conditions, never as onset.
_CONDITION_CHECKS = {"compass", "calibration", "config", "param_audit", "sensors", "prearm"}
# Statistics of a whole flight reported by a check that otherwise reports events.
_CONDITION_TITLES = (
    NOISE_TITLE,
    SLUGGISH_TITLE,
    SLOW_RATE_TITLE,
    LATE_LOOP_TITLE,
    VCC_UNSTABLE_TITLE,
    # A supply that runs low is a state. When the autopilot loses it, the log stops, and that finding has its own title. Of the
    # forum logs that opened with this warning one in seven is about the supply.
    VCC_LOW_TITLE,
    "Overpowered: hovers at",
    "Underpowered: hovers at",
    "Little thrust headroom: hovers at",
)
# Warnings that report how a fault showed, or how the vehicle was set up, and not a fault: the EKF disagreeing with a
# velocity, an ERR code, a heading that slipped, a check or a monitor that was off, spare power, a recording with gaps.
# (check, start of the title).
# Design choice, measured on the 307 labelled forum logs with a named cause: 174 of them carry such a warning and in none
# was it the cause; behind the other warnings five more logs open with the cause and none loses it.
SYMPTOMS: tuple[tuple[str, str], ...] = (
    ("ekf", "EKF velocity variance"),
    ("events", "Error: "),
    ("events", "Mode refused: "),
    ("attitude", "Heading not held"),
    ("attitude", "Sustained attitude tracking error (yaw)"),
    ("circling", ""),
    ("motors", "Overpowered"),
    ("config", "Arming safety checks disabled"),
    ("power", "Battery monitor reads"),
    ("timing", "Logging gap"),
    ("timing", "Scheduler"),
    ("health", "Crash dump"),  # it tells of an earlier boot
    ("events", "Flight "),  # the mode timeline and the event summary: notes on what happened, not faults
    ("firmware", "Firmware reported"),
    (
        "firmware",
        "VTOL motors assisted",
    ),  # the answer to a sink or a lean: onset of three labelled logs, cause of none
)
# What the firmware itself reported, and not what it measured: these wait among the critical findings too. Of the 551 labelled
# forum logs 127 carry an ERR code and 53 such a report; where one fits the label (65365_4), a measured finding says the same.
REPORTS: tuple[tuple[str, str], ...] = (
    ("events", "Error: "),
    ("events", "Mode refused: "),
    ("firmware", "Firmware reported"),
)

# Design choice: a finding present from the start of the flight (window opening
# within the first CONDITION_START_SHARE of armed time) and covering at least
# CONDITION_SHARE of it is a flight-long condition, not an event.
CONDITION_SHARE = 0.5
CONDITION_START_SHARE = 0.05


# A warning that roll or pitch missed its target, and no word on why. Of the 646 labelled forum logs with a named cause 109 carry
# one as a warning and in none was it the cause. As a critical finding it is the moment the craft was lost, and stays one.
_BARE_TRACKING = re.compile(
    r"(Sustained attitude tracking error|Attitude tracking failure) \((roll|pitch|roll and pitch)\)"
)


def is_symptom(f: Finding, kinds: tuple[tuple[str, str], ...] = SYMPTOMS) -> bool:
    # A supply or a link that a hard hit knocked out (consequences.downgrade_losses_after_hit).
    if "hit_s" in f.evidence.samples:
        return True
    # One that names its explanation keeps its place in time: it brings that finding forward with it.
    if f.explained_by:
        return False
    if kinds is SYMPTOMS and f.severity == Severity.WARN and _BARE_TRACKING.fullmatch(f.title):
        return True
    return any(f.check_id == check and f.title.startswith(title) for check, title in kinds)


def _flown_out(f: Finding, impact_s: float | None) -> bool:
    """A bare loss of attitude that was over FLOWN_OUT_S or more before the impact: the vehicle had itself back."""
    end = f.evidence.time_end_s
    return (
        impact_s is not None
        and end is not None
        and impact_s - end >= FLOWN_OUT_S
        and f.check_id == "attitude"
        and bool(_BARE_TRACKING.fullmatch(f.title))
    )


def leading_finding(findings: list[Finding], timeline: IncidentTimeline) -> Finding | None:
    """The best-ranked finding when the onset is not its event: a setting or a statistic has no moment to lead with.

    With an impact it is one of the flight that ended there. What the arming checks said before or after a flight did not start
    its trouble: an after-flight one led ten forum logs, five of them labelled, none with that cause.
    """
    for f in findings:
        if f.severity == Severity.INFO or f.after_impact or f.check_id == "prearm" or is_symptom(f):
            continue
        if _flown_out(f, timeline.impact_s):
            continue
        t, flight, impact_s = f.evidence.time_start_s, timeline._impact_flight, timeline.impact_s
        if t is not None and flight is not None and impact_s is not None:
            end = f.evidence.time_end_s if f.evidence.time_end_s is not None else t
            # A recording that stopped after the impact is what the wreck left.
            if end < flight[0] or t > (impact_s if f.check_id == "integrity" else flight[1]):
                continue
        return None if f.title == timeline.onset_basis else f
    return None


def closest_to_impact(findings: list[Finding], timeline: IncidentTimeline) -> Finding | None:
    """The best-ranked event that began in the last FLOWN_ON_S before the impact, when the onset is further back than that.

    Not a symptom, nor what the onset's own finding explains: those tell nothing the onset does not.
    """
    impact, onset = timeline.impact_s, timeline.onset_s
    if impact is None or onset is None or impact - onset < FLOWN_ON_S:
        return None
    for f in findings:
        t = f.evidence.time_start_s
        if (
            t is None
            or not impact - FLOWN_ON_S <= t < impact
            or f.after_impact
            or f.severity == Severity.INFO
        ):
            continue
        if f.check_id in ("integrity", "prearm") or is_symptom(f) or timeline.onset_basis in f.explained_by:
            continue
        return f
    return None


def seen_again_until(f: Finding, timeline: IncidentTimeline) -> float | None:
    """When a finding that began in an earlier flight was last seen in the one that crashed, else None."""
    t0, flight = f.evidence.time_start_s, timeline._impact_flight
    if t0 is None or flight is None or t0 >= flight[0]:
        return None
    seen = [t for t in (*f._repeats_s, f.evidence.time_end_s) if t is not None and t >= flight[0]]
    return min(max(seen), flight[1]) if seen else None


def split_conditions(
    findings: list[Finding], timeline: IncidentTimeline, armed: list[tuple[float, float]]
) -> tuple[list[str], list[str], list[str]]:
    """The conditions but the leading finding and the onset, as (settings and statistics, what lasted from the start, moments).

    A moment is what a check of settings and sensors measured after the start of the flight; it comes with its time.
    """
    first = leading_finding(findings, timeline)
    told = {first.title} if first else set()
    if timeline.onset_basis and (v := verdict_for(timeline.onset_basis)):
        told.add(v.title)
    settings, lasting, moments = [], [], []
    total = sum(b - a for a, b in armed)
    begun = armed[0][0] + CONDITION_START_SHARE * total if armed else float("inf")
    by_title = {f.title: f for f in reversed(findings)}
    for title in timeline.conditions:
        f = by_title.get(title)
        if title in told or (f and f.after_impact):  # what came after the impact is counted with it
            continue
        t, end = (f.evidence.time_start_s, f.evidence.time_end_s) if f else (None, None)
        if f is None or t is None or f.check_id == "prearm":
            settings.append(title)
        elif t > begun:
            moments.append(f"{title} @ {t:.0f}s")
        elif f.check_id not in _CONDITION_CHECKS and end is not None and end - t >= CONDITION_SHARE * total:
            lasting.append(title)
        else:
            settings.append(title)
    return settings, lasting, moments


def is_setting(f: Finding, armed: list[tuple[float, float]]) -> bool:
    """Whether ``f`` tells of a setting, a statistic or the start of the flight, and of no moment in it."""
    t, start = f.evidence.time_start_s, armed[0][0] if armed else 0.0
    return t is None or (
        t <= start + CONDITION_START_SHARE * sum(b - a for a, b in armed)
        and _is_condition(f, armed, sum(b - a for a, b in armed))
    )


def _is_condition(f: Finding, armed: list[tuple[float, float]], total: float) -> bool:
    if f.check_id in _CONDITION_CHECKS or f.title.startswith(_CONDITION_TITLES):
        return True
    t0, t1 = f.evidence.time_start_s, f.evidence.time_end_s
    # Separate events, however far apart, are no lasting condition.
    if total <= 0 or t0 is None or t1 is None or f._repeats_s:
        return False
    first = armed[0][0] if armed else 0.0
    return t0 <= first + CONDITION_START_SHARE * total and (t1 - t0) >= CONDITION_SHARE * total


def log_ended_armed(log: FlightLog, armed: list[tuple[float, float]] | None = None) -> bool:
    """True when the last armed interval has no disarm: the recording stops mid-flight."""
    armed = log.armed_intervals() if armed is None else armed
    if not armed:
        return False
    # A log recorded only while armed (LOG_DISARMED=0) with no arm/disarm record at
    # all says nothing about how it ended.
    if not log.has("EV") and not log.has("ARM"):
        return False
    if log.meta.duration_s is not None and armed[-1][1] < log.meta.duration_s:
        return False  # the disarm left its trace (or its record) before the end
    start = armed[-1][0]
    # Copter's land detector had it on the ground: the pilot cut the power there (28273_0).
    land = [r for r in log.get("EV") if r.get("Id") in (17, 18, 28) and _num(r.get("timestamp")) is not None]
    if land and land[-1]["Id"] == 18 and float(land[-1]["timestamp"]) <= armed[-1][1] - LANDED_CUT_S:
        return False
    disarms = [_num(r.get("timestamp")) for r in log.get("EV") if r.get("Id") == 11]
    disarms += [_num(r.get("timestamp")) for r in log.get("ARM") if r.get("ArmState") == 0]
    # 4.x writes each arm twice (EV ARMED and ARM), so count the larger of the two.
    arms = max(
        sum(1 for r in log.get("EV") if r.get("Id") == 10),
        sum(1 for r in log.get("ARM") if r.get("ArmState") == 1),
    )
    # Re-armed with no disarm in between: this log's disarm records did not reach the file
    # (a Copter 3.2 log re-armed four times with none), so a missing last one proves nothing.
    if arms >= 2 and not disarms:
        return False
    return not any(t is not None and t >= start for t in disarms)


def recording_cut(log: FlightLog, end: float) -> bool:
    """The armed stretch that ended at ``end`` ended with the recording: no record says that it was disarmed there."""
    if log.meta.duration_s is None or end < log.meta.duration_s - 0.5:
        return False
    late = [
        r
        for m in ("EV", "ARM", "MSG")
        for r in log.get(m)
        if "timestamp" in r and float(r["timestamp"]) >= end - 0.5
    ]
    return not any(
        r.get("Id") == 11 or r.get("ArmState") == 0 or r.get("Message") == "Throttle disarmed" for r in late
    )


def stopped_armed(log: FlightLog) -> bool:
    """The recording stops with no disarm on record. A log made only while armed that records no arming either (LOG_DISARMED 0)
    ends like that on every flight, so there the craft has to be CUT_ALOFT_M or more above where it armed."""
    armed = log.armed_intervals()
    if not armed or not recording_cut(log, armed[-1][1]):
        return False
    return log.has("EV") or log.has("ARM") or (log.height_at_end(*armed[-1]) or 0.0) >= CUT_ALOFT_M


def _touchdown_before_end(log: FlightLog) -> tuple[float, float, bool] | None:
    """(time of the largest jolt, its size, whether the craft stood upright after) of the landing REST_END_S or more before
    a recording stopped armed; None when it had not landed by then."""
    end, armed = log.meta.duration_s, log.armed_intervals()
    imu = log.instances("IMU")
    t, (x, y, z) = log.series_many("IMU", ["AccX", "AccY", "AccZ"], imu[0] if imu else None)
    flying = log.flying_mask(t)
    if end is None or not armed or not t.size or flying is None or not log.flight_state_logged:
        return None
    flying &= t >= armed[-1][0]
    if not flying.any() or end - t[flying][-1] < REST_END_S:
        return None
    landed = float(t[flying][-1])
    touch = np.flatnonzero(np.abs(t - landed) <= LANDED_JOLT_S)
    jolt = np.abs(np.sqrt(x**2 + y**2 + z**2) - GRAVITY)[touch]
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    lean = np.hypot(roll, pitch)[ta >= landed + 1.0]
    upright = lean.size == 0 or float(np.median(lean)) < FELL_OVER_DEG
    return float(t[touch[np.argmax(jolt)]]), float(jolt.max()), upright


def stood_at_end(log: FlightLog) -> float | None:
    """When a copter that stood on the ground as its recording stopped armed had closed its throttle, else None.

    The land detector's first stage said so (EV LAND_COMPLETE_MAYBE; a landing takes it another second), the throttle stayed closed,
    and the accelerometer felt the full weight for longer than a fall of FLEW_M takes. Without any accelerometer record both
    stages of the land detector have to have spoken, with the craft level and no crash check (9489_0).
    """
    armed = log.armed_intervals()
    if log.meta.vehicle_kind != "copter" or not armed or not recording_cut(log, armed[-1][1]):
        return None
    start = armed[-1][0]
    said = [r["Id"] for r in log.get("EV") if r.get("Id") in (17, 18, EV_NOT_LANDED)]
    tm, out = log.series("CTUN", "ThO")
    ti, ta = log.times("IMU"), log.times("ATT")
    if not ti.size and said[-2:] == [17, 18]:
        landed = next(float(r["timestamp"]) for r in reversed(log.get("EV")) if r.get("Id") == 17)
        tilt = np.hypot(*log.series_many("ATT", ["Roll", "Pitch"])[1])[ta >= landed]
        crashed = any(r.get("Subsys") == ERR_CRASH_CHECK for r in log.get("ERR"))
        return landed if tilt.size and tilt.max() < FELL_OVER_DEG and not crashed else None
    if not said or said[-1] == EV_NOT_LANDED or not (tm[out > 0] >= start).any() or not ti.size:
        return None
    closed = float(tm[out > 0][-1])
    felt = _felt(log, closed + math.sqrt(2 * FLEW_M / GRAVITY), float(ti[-1]))
    lean = np.hypot(*log.series_many("ATT", ["Roll", "Pitch"])[1])[ta >= closed]
    if not felt.size or felt.min() < FELL_ACC or felt.max() > SET_DOWN_ACC or (lean >= FELL_OVER_DEG).any():
        return None
    return None if any(h >= start for h in hard_hits(log)) else closed


def ended_after_landing(log: FlightLog) -> bool:
    """The recording stopped armed, but the vehicle had landed by then, without a jolt like an impact."""
    down = _touchdown_before_end(log)
    return (down is not None and down[2] and down[1] < STOP_JOLT_MS2) or stood_at_end(log) is not None


def stopped_under_control(log: FlightLog, shaking: bool = False) -> bool:
    """The recording stopped armed, in recorded flight, with the attitude on target and nothing that looks like an impact.

    ``shaking`` asks for the same stop with roll or pitch turning past UNDER_CONTROL_RATE_DPS off the asked rate instead,
    to both sides.
    """
    end, armed = log.meta.duration_s, log.armed_intervals()
    if end is None or log.is_telemetry or log.meta.vehicle_kind not in ("copter", "heli", "plane"):
        return False
    if log.meta.end_unread:
        return False  # the file goes on: this is where the reading stopped, not the recording
    # Without any arming record (LOG_DISARMED 0) the armed time is the whole log; the last second below says how it ended.
    unrecorded = bool(armed) and not log.has("EV") and not log.has("ARM")
    if not (unrecorded or log_ended_armed(log, armed)) or ended_after_landing(log):
        return False
    t, cols = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    last = t > end - UNDER_CONTROL_S
    if not last.any() or not all(np.isfinite(c[last]).all() for c in cols):
        return False
    des_roll, roll, des_pitch, pitch = (c[last] for c in cols)
    off = max(np.abs((roll - des_roll + 180.0) % 360.0 - 180.0).max(), np.abs(pitch - des_pitch).max())
    tr, (want_roll, roll_rate, want_pitch, pitch_rate) = log.series_many("RATE", ["RDes", "R", "PDes", "P"])
    turned = np.array([roll_rate - want_roll, pitch_rate - want_pitch])[:, tr > end - UNDER_CONTROL_S]
    one_way, other_way = ((side > UNDER_CONTROL_RATE_DPS).any(axis=1) for side in (turned, -turned))
    if not (one_way & other_way).any() if shaking else (one_way | other_way).any():
        return False
    flying = log.flying_mask(t)
    took_off = log.series("STAT", "isFlying")[1].size > 0 or any(
        r.get("Id") == EV_NOT_LANDED and float(r.get("timestamp", 0.0)) >= armed[-1][0] for r in log.get("EV")
    )
    if off > UNDER_CONTROL_DEG or flying is None or not flying[t < end][-1:].any() or not took_off:
        return False
    if log.meta.vehicle_kind == "copter":
        tm, out = log.series("CTUN", "ThO")
        up = log.flying_mask(tm)
        carried = out[up] if up is not None else out
        if carried.size and tm[-1] > end - UNDER_CONTROL_S:
            now = float(np.median(out[tm > end - UNDER_CONTROL_S]))
            if now < IDLE_SHARE * float(np.median(carried)):
                return False  # the motors idle: it stands somewhere
    left = max((float(r["timestamp"]) for r in log.get("EV") if r.get("Id") == EV_NOT_LANDED), default=0.0)
    if any(h > max(end - HIT_BEFORE_END_S, left) for h in hard_hits(log)):
        return False
    baro = log.instances("BARO")
    tb, alt = log.series("BARO", "Alt", baro[0] if baro else None)
    start, tail = alt[(tb >= armed[-1][0]) & (tb < armed[-1][0] + 1.0)], tb > end - 2.0
    if not start.size or tail.sum() < 2 or float(np.median(alt[tail]) - np.median(start)) < LEFT_GROUND_ALT_M:
        return False
    if float(np.polyfit(tb[tail] - end, alt[tail], 1)[0]) <= -STOP_SINK_MS:
        return False
    gps = log.instances("GPS")
    tg, (vz, fix) = log.series_many("GPS", ["VZ", "Status"], gps[0] if gps else None)
    if (vz[(tg > end - UNDER_CONTROL_S) & (fix >= FIX_3D)] >= STOP_SINK_MS).any():
        return False
    jolt_t, jolt, _ = _jolts(log)
    return jolt_t.size > 0 and not (jolt[jolt_t > end - STOP_SINK_LOOKBACK_S] >= STOP_JOLT_MS2).any()


def build_timeline(log: FlightLog, findings: list[Finding]) -> IncidentTimeline:
    """The events of ``log`` in time; ``findings`` in the report's order, whose first event is the onset."""
    armed = log.armed_intervals()
    never_armed = log.never_armed
    events: list[TimelineEvent] = []
    anomalies: list[tuple[float, str, str]] = []  # (time, source, label)
    impacts: list[tuple[float, str]] = []
    held = held_motors(log)
    messages: set[tuple[float, str]] = (
        set()
    )  # (time, finding title) of the messages that have an event of their own

    for rec in log.get("MSG"):
        text, t = rec.get("Message"), _num(rec.get("timestamp"))
        if not isinstance(text, str) or t is None:
            continue
        v = verdict_for(text)
        if v is None:
            continue
        label = text.strip()
        events.append(TimelineEvent(time_s=t, source="firmware", label=label, severity=v.severity, phase=""))
        messages.add((t, v.title))
        if label.startswith("Crash: Disarming"):
            if level_at_the_crash_check(log, [t]) is None:  # else it stood on the ground: no crash
                impacts.append(_crash_check_hit(log, t, f'firmware "{label}"'))
        elif (
            _in_armed(t, armed, never_armed)
            and not (THRUST_LOSS_MSG.match(label) and held(t))
            and not (v.title == EKF_VARIANCE_TITLE and ekf_settled_on_ground(log, t))
        ):
            anomalies.append((t, "firmware", label))

    for rec in log.get("ERR"):
        sub, code, t = _num(rec.get("Subsys")), _num(rec.get("ECode")), _num(rec.get("timestamp"))
        if sub is None or t is None or code is None:
            continue
        if int(sub) == ERR_EKF_PRIMARY:
            # Its ECode is the new primary core (a lane switch, core 0 included), not an
            # error onset: context on the timeline, never the onset.
            label = f"EKF primary core changed to {int(code)}"
            events.append(TimelineEvent(time_s=t, source="err", label=label, phase=""))
            continue
        if code == 0:
            if int(sub) != ERR_FLIGHT_MODE:  # there it is a refused mode 0
                label = f"ERR {err_subsystem_name(int(sub))} cleared"
                events.append(TimelineEvent(time_s=t, source="err", label=label, phase=""))
            continue
        said = err_code_name(int(sub), int(code))
        label = f"ERR {err_subsystem_name(int(sub))} (ECode {int(code)}{f': {said}' if said else ''})"
        events.append(TimelineEvent(time_s=t, source="err", label=label, severity=Severity.WARN, phase=""))
        if int(sub) == ERR_CRASH_CHECK and int(code) == ERR_CRASH_CODE_CRASH:
            if level_at_the_crash_check(log, [t]) is None:
                impacts.append(_crash_check_hit(log, t, label))
        elif (
            _in_armed(t, armed, never_armed)
            and not (int(sub) == ERR_THRUST_LOSS_CHECK and held(t))
            and not (int(sub) == ERR_EKF_CHECK and ekf_settled_on_ground(log, t))
        ):
            anomalies.append((t, "err", label))

    for rec in log.get("MODE"):
        t = _num(rec.get("timestamp"))
        if t is None:
            continue
        num = rec.get("ModeNum", rec.get("Mode"))
        if isinstance(num, str):
            name = mode_name(num)
        elif isinstance(num, (int, float)):
            name = mode_name(int(num), log.meta.vehicle_kind)
        else:
            name = "?"
        rsn = log.mode_reason(rec)
        reason = FAILSAFE_REASONS.get(rsn or 0)
        who = MODE_REASONS.get(rsn or 0)
        label = f"Mode -> {name}" + (f" (by {who})" if who else "")
        events.append(
            TimelineEvent(
                time_s=t, source="mode", label=label, severity=Severity.WARN if reason else None, phase=""
            )
        )
        if reason and _in_armed(t, armed, never_armed):
            anomalies.append((t, "mode", label))

    for rec in log.get("EV"):
        eid, t = _num(rec.get("Id")), _num(rec.get("timestamp"))
        if eid is not None and t is not None and int(eid) in _CONTEXT_EVENTS:
            events.append(TimelineEvent(time_s=t, source="event", label=ev_name(int(eid)), phase=""))

    ended_armed = log_ended_armed(log, armed)
    # A telemetry log that stops while armed is the radio link or the ground station
    # stopping, so it is not taken as the impact (a caveat says so below).
    telemetry_cut = ended_armed and log.is_telemetry
    on_ground = ended_armed and not telemetry_cut and not _left_ground(log, armed[-1][0])
    rest = _final_rest(log) if ended_armed and not telemetry_cut and not on_ground else None
    if rest is not None:
        if rest[1] is not None:
            impacts.append((rest[1], REST_LABEL))
    elif (
        ended_armed
        and not telemetry_cut
        and not on_ground
        and not log.meta.end_unread
        and log.meta.duration_s is not None
        and not ended_after_landing(log)
    ):
        down = _touchdown_before_end(log)
        if down is not None and down[1] >= STOP_JOLT_MS2:
            # It was down long before the recording stopped: the impact is the jolt it came down with.
            impacts.append((down[0], HIT_LABEL))
        else:
            falling = _ended_in_dive(log, armed, never_armed) is not None
            end = float(log.meta.duration_s)
            # The hard hit that knocked out a supply or a link in the last moments is what stopped it (90510_0: 0.3 s before the end).
            knocked = [f.evidence.samples["hit_s"] for f in findings if "hit_s" in f.evidence.samples]
            struck = next((float(h) for h in knocked if 0 <= end - h <= END_HIT_S), None)
            impacts.append(
                (end, END_DIVE_LABEL if falling else END_ARMED_LABEL)
                if falling or struck is None
                else (struck, HIT_LABEL)
            )
    elif (dive := _ended_in_dive(log, armed, never_armed)) is not None:
        impacts.append((dive, END_DIVE_LABEL))
    elif (fall := _ended_falling_after_disarm(log)) is not None:
        impacts.append((fall, END_FALL_LABEL))

    for f in findings:
        # A hard touchdown at the end of the log's last automatic landing (checks/landing.py).
        touchdown = f.evidence.samples.get("final_touchdown_s") if f.check_id == "landing" else None
        # Not a landing it went around from; without a flight record a plane that stands armed looks the same.
        if touchdown is not None and not (log.flight_state_logged and flew_on_level(log, float(touchdown))):
            impacts.append((float(touchdown), "hard touchdown after the flare"))
    impacts += _falls_after_disarm(log)
    stop = _plane_abrupt_stop(log, armed)
    if stop is not None:
        impacts.append((stop, "abrupt stop from flying speed"))
    impacts += [(h, HIT_LABEL) for h in hard_hits(log) if _ended_the_flight(log, h)]
    impacts += [(h, FALL_LABEL) for h in _falls_to_rest(log)]
    # A recording that stops armed says less than a hit or a crash check before it. Not less than one of an earlier flight, when
    # the last flight had lost a motor or the attitude shortly before (103707_1: a tip-over at takeoff, then the crash).
    ended_lost = armed and any(
        f.check_id in ("thrust_loss", "attitude", "esc")
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
        and f.evidence.time_start_s >= max(armed[-1][0], armed[-1][1] - FLOWN_ON_S)
        for f in findings
    )
    if any(what != END_ARMED_LABEL and (not ended_lost or t >= armed[-1][0]) for t, what in impacts):
        impacts = [i for i in impacts if i[1] != END_ARMED_LABEL]
    # The first impact of the last flight that had one: what a log is sent in for is at its end.
    crashed = max((a for a, _ in armed if a <= max(t for t, _ in impacts)), default=0.0) if impacts else 0.0
    impact = min((i for i in impacts if i[0] >= crashed), default=None)
    impact_s = impact[0] if impact else None

    upset = (
        impact is not None and impact[1].startswith((HIT_LABEL, FALL_LABEL)) and _upset_before(log, impact[0])
    )
    again = flew_again(log, impact_s) if impact_s is not None else None
    # A later flight begins where it was armed for it, not only where it left the ground.
    later = again
    if again is not None and impact_s is not None:
        later = max((a for a, _ in armed if impact_s < a <= again), default=again)
    armed_total = sum(b - a for a, b in armed) if armed else (log.meta.duration_s or 0.0)
    conditions: list[str] = []
    for f in findings:
        t = f.evidence.time_start_s
        if t is None:
            continue
        # A loss of control that shows only just after the hit it led to is no consequence of it.
        led_to_it = (
            upset
            and f.check_id == "attitude"
            and f.severity != Severity.INFO  # a brief spike is no loss of control (55598_0)
            and impact_s is not None
            and t <= impact_s + HIT_CALM_S
        )
        if (
            impact_s is not None
            and t >= impact_s - IMPACT_SLACK_S
            and (later is None or t < later)
            and f.check_id != "integrity"
            and not led_to_it
        ):
            f.after_impact = True
        if f.severity == Severity.INFO:
            continue
        if f.check_id != "integrity" and _is_condition(f, armed, armed_total):
            conditions.append(f.title)
            continue
        for at, label in ((t, f.title), *((r, f.title) for r in f._repeats_s), *f._twins):
            if any(label == title and abs(at - told_s) <= SAME_RECORD_S for told_s, title in messages):
                continue
            # The ERR record that the finding was read from is listed as itself.
            record = label.replace("Error: ", "ERR ", 1).removesuffix(")")
            same = [
                e
                for e in events
                if e.source == "err"
                and abs((e.time_s or 0.0) - at) <= SAME_RECORD_S
                and e.label.startswith((record + ")", record + ":"))
            ]
            for e in same:
                e.severity = f.severity
            if not same:
                events.append(
                    TimelineEvent(
                        time_s=at, source=f"finding:{f.check_id}", label=label, severity=f.severity, phase=""
                    )
                )
        if (
            not f.after_impact
            and _in_armed(t, armed, never_armed)
            and f.check_id != "integrity"
            and (f.check_id != "firmware" or f.title == RESTART_TITLE)  # the others are messages, taken above
        ):
            anomalies.append((t, f.check_id, f.title))

    pre = [a for a in anomalies if impact_s is None or a[0] < impact_s]
    # Design choice (docs/SOURCES.md): a disarm ends a flight, so an anomaly from an
    # earlier armed period is not the onset of a crash in a later one.
    crash_flight = max((a for a, _ in armed if a <= impact_s), default=None) if impact_s is not None else None
    earlier: list[tuple[float, str, str]] = []
    if crash_flight is not None:
        earlier = sorted(a for a in pre if a[0] < crash_flight)
        pre = [a for a in pre if a[0] >= crash_flight]
    # The earliest anomaly is rarely the one that matters: on 539 labelled forum logs it named the cause on 161, the first
    # event in the report's order on 257.
    # A symptom starts nothing: it led 87 of the 657 forum logs that had an onset, 59 of them labelled, and named the cause
    # on one. A firmware finding stands in ``pre`` as the message it was read from.
    shown = [f for f in findings if f.severity != Severity.INFO]
    symptoms = [f for f in shown if is_symptom(f)]
    passed = [f for f in shown if _flown_out(f, impact_s)]
    symptom_at = {f.evidence.time_start_s for f in symptoms + passed}
    # Each record of an ERR that repeats; the label may tell more than the title behind the number.
    symptom_err = tuple(
        f.title.replace("Error: ", "ERR ", 1).removesuffix(")") + end
        for end in "):"
        for f in symptoms
        if f.title.startswith("Error: ")
    )
    told = {(t, "firmware") for t, source, _ in pre if source in ("firmware", "mode", "err")}
    began = [
        (f.evidence.time_start_s, f.check_id, f.title)
        for f in shown
        if f not in symptoms
        and f not in passed
        and f.evidence.time_start_s is not None
        and not f.after_impact
    ]
    onset = next(
        (a for a in began if a in pre or a[:2] in told),
        min(
            (a for a in pre if a[0] not in symptom_at and not (symptom_err and a[2].startswith(symptom_err))),
            default=None,
        ),
    )
    if onset is None:  # nothing but symptoms: the attitude it lost for a while is the largest of them
        lost = {
            (f.evidence.time_start_s, f.title)
            for f in symptoms
            if f.title.startswith("Attitude tracking failure")
        }
        onset = min((a for a in pre if (a[0], a[2]) in lost), default=None)
    if onset is None:  # the firmware's own critical report is all there is (11562_0: its battery failsafe)
        reported = {f.evidence.time_start_s for f in symptoms if f.severity == Severity.CRITICAL}
        onset = min((a for a in pre if a[0] in reported), default=None)
    onset_s = onset[0] if onset else None

    impact_label = impact[1] if impact else None
    for e in events:
        t = e.time_s
        if t is None:
            e.phase = "unknown"
        elif impact_s is not None and t == impact_s and impact_label is not None and e.label in impact_label:
            e.phase = "impact"
        elif impact_s is not None and t >= impact_s:
            e.phase = "after_impact"
        elif onset_s is None:
            e.phase = "no_onset"
        elif t < onset_s:
            e.phase = "before_onset"
        elif t == onset_s:
            e.phase = "onset"
        else:
            e.phase = "after_onset"
    if impact_label in (
        "log ended while armed",
        END_DIVE_LABEL,
        END_FALL_LABEL,
        REST_LABEL,
        HIT_LABEL,
        FALL_LABEL,
        DISARM_FALL_LABEL,
    ):
        events.append(TimelineEvent(time_s=impact_s, source="log", label=impact_label, phase="impact"))
    order = {
        "no_onset": 0,
        "before_onset": 0,
        "onset": 1,
        "after_onset": 2,
        "impact": 3,
        "after_impact": 4,
        "unknown": 5,
    }
    events.sort(key=lambda e: (e.time_s if e.time_s is not None else float("inf"), order[e.phase]))

    caveats = [
        "Order in time is not proof of cause: an event listed first preceded the others, nothing more."
    ]
    if never_armed:
        caveats.append("The vehicle never armed in this log, so nothing in it happened in flight.")
    elif not armed:
        caveats.append(
            "Arming could not be determined from this log, so the whole log was treated as flight."
        )
    if earlier:
        caveats.append(
            f"{len(earlier)} anomaly event(s) from an earlier flight, before a disarm, are listed but not "
            f"taken as the onset of this crash; the first was {earlier[0][2]} @ {earlier[0][0]:.0f}s."
        )
    sooner = sorted(a for a in pre if onset is not None and a[0] < onset[0])
    if sooner:
        caveats.append(
            f"{len(sooner)} anomaly event(s) of this flight began before the onset and rank behind it, the first "
            f"{sooner[0][2]} @ {sooner[0][0]:.0f}s."
        )
    dated = [
        f
        for f in shown
        if (t := f.evidence.time_start_s) is not None and impact_s is not None and crashed <= t <= impact_s
    ]
    if onset is None and impact_s is not None and all(f in symptoms or f in passed for f in dated):
        over = max(((f.evidence.time_end_s or 0.0, f.title) for f in passed if f in dated), default=None)
        caveats.append(
            "No finding that dates from this flight before the impact stands out as its start, so there is no onset"
            + (
                f" ({over[1]} was over at {over[0]:.0f}s and the vehicle flew on for {impact_s - over[0]:.0f} s)"
                if over
                else ""
            )
            + "; a setting or a statistic may still be the cause."
        )
    if onset is not None and impact_s is None and not any(f.severity == Severity.CRITICAL for f in findings):
        from .flights import flights  # late: flights imports from here

        if not any(x.ended_badly for x in flights(log, None, None)):
            caveats.append(
                "No flight in this log ended badly and no finding is critical: the onset is the best-ranked event of the log, not the "
                "start of a crash."
            )
    if onset is not None and impact_s is not None and impact_s - onset[0] >= FLOWN_ON_S:
        last = max(pre)
        caveats.append(
            f"The vehicle flew on for {impact_s - onset[0]:.0f} s after the onset, so it need not have led to the impact"
            + (
                f"; the last anomaly before the impact was {last[2]} @ {last[0]:.0f}s."
                if last[0] != onset[0]
                else "."
            )
        )
    if again is not None:
        caveats.append(
            f"The vehicle took off again at about {again:.0f} s, after the impact; what the findings say of that later flight "
            "is not a consequence of the impact."
        )
    if impact is not None and impact[1] == END_ARMED_LABEL:
        caveats.append("The impact time is the end of the recording; the real event may be slightly earlier.")
    if impact is not None and impact[1] == END_FALL_LABEL:
        caveats.append(
            "The vehicle disarmed and the recording stopped seconds later while it was still descending "
            "fast, so the impact time is the end of the recording."
        )
    if impact is not None and impact[1] == END_DIVE_LABEL:
        caveats.append(
            "The recording stopped while the vehicle was still descending fast, so the impact time is the end "
            "of the recording; the real one is at or after it."
        )
    if rest is not None:
        caveats.append(
            f"The vehicle lay still from {rest[0]:.1f} s until the recording stopped while armed, so the end "
            "of the log is not the impact; "
            + (
                "the impact is the jolt just before it came to rest."
                if rest[1] is not None
                else "no jolt came before it, so it landed and the log shows no impact."
                if impact_s is None
                else f"no jolt came before it, so the last flight landed; the impact at {impact_s:.1f} s is an earlier one."
            )
        )
    if on_ground:
        caveats.append(
            "The recording stopped while the vehicle was armed, but in its last armed stretch it never left "
            "the ground (no altitude change or ground speed), so the end of the log is not taken as an impact."
        )
    if telemetry_cut:
        caveats.append(
            "The telemetry stopped while the vehicle was armed; that is the radio link or the ground "
            "station stopping, so it is not taken as the impact. The onboard .bin log shows what happened next."
        )

    timeline = IncidentTimeline(
        path=log.path,
        conditions=list(dict.fromkeys(conditions)),
        onset_s=onset_s,
        onset_basis=onset[2] if onset else None,
        impact_s=impact_s,
        impact_basis=impact[1] if impact else None,
        log_ended_armed=ended_armed or stopped_armed(log),
        first_anomaly_check_id=onset[1] if onset else None,
        events=events,
        caveats=caveats,
    )
    if impact_s is not None and crash_flight is not None:
        end = next((b for a, b in armed if a == crash_flight), impact_s)
        timeline._impact_flight = (crash_flight, end if again is None else min(end, again))
    return timeline


def _ended_in_dive(log: FlightLog, armed: list[tuple[float, float]], never_armed: bool) -> float | None:
    """The end of the log when the recording stopped while the armed vehicle was diving or falling."""
    end = log.meta.duration_s
    if log.is_telemetry or log.meta.end_unread or end is None or not log.has("GPS"):
        return None
    gps = log.instances("GPS")
    t, (spd, vz, fix) = log.series_many("GPS", ["Spd", "VZ", "Status"], gps[0] if gps else None)
    last = (t >= end - END_DIVE_WINDOW_S) & (fix >= FIX_3D)
    # The armed check is on the log's end: the last GPS stamp can fall a little after it.
    if not last.any() or not _in_armed(float(end), armed, never_armed):
        return None
    fast = log.meta.vehicle_kind == "plane" and float(np.max(spd[last])) >= STOP_FROM_MS
    return float(end) if float(np.max(vz[last])) >= (STOP_SINK_MS if fast else END_FALL_SINK_MS) else None


def _jolts(log: FlightLog) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, how far the acceleration is from 1 g, forward acceleration) of the first IMU still alive."""
    t, (x, y, z) = np.empty(0), (np.empty(0),) * 3
    for i in log.instances("IMU") or [0]:
        ti, acc = log.series_many("IMU", ["AccX", "AccY", "AccZ"], i)
        moved = np.flatnonzero(np.any(np.diff(acc, axis=1) != 0, axis=0)) if ti.size > 1 else np.empty(0, int)
        # Up to its last change, and after the last change of the units before it.
        live = np.arange(ti.size) <= (moved[-1] + 1 if moved.size else -1)
        live &= ti > (t[-1] if t.size else -np.inf)
        t = np.append(t, ti[live])
        x, y, z = (np.append(old, new[live]) for old, new in zip((x, y, z), acc, strict=True))
    return t, np.abs(np.sqrt(x**2 + y**2 + z**2) - GRAVITY), x


@kept
def hard_hits(log: FlightLog) -> list[float]:
    """When the armed vehicle was hit hard: a jolt of STOP_JOLT_MS2 out of a calm HIT_CALM_S."""
    t, jolt, x = _jolts(log)
    armed = log.armed_mask(t)
    if t.size < 2 or armed is None:
        return []
    shaken = np.flatnonzero(jolt >= STOP_JOLT_MS2 / 2)
    if log.meta.vehicle_kind == "copter":
        # Copter calls itself flying once it has seen the throw it waited for: the jolt before that is the hand (22556_0).
        seen = [r["timestamp"] for r in log.get("EV") if r.get("Id") == EV_NOT_LANDED]
        for at in np.array(seen)[log.mode_mask(np.array(seen), {THROW_MODE})] if seen else ():
            shaken = shaken[(t[shaken] < at - THROW_SEEN_S) | (t[shaken] > at)]
    if not shaken.size:
        return []
    calm = np.diff(t[shaken], prepend=t[0]) > HIT_CALM_S
    # The jolt builds up over a few samples: from the first shaken one, look 0.1 s ahead for its peak.
    hits = []
    for i in shaken[calm]:
        at = i + int(np.argmax(jolt[i : np.searchsorted(t, t[i] + 0.1, side="right")]))
        # A catapult or a throw pushes a plane that does not fly yet forward.
        flying = log.flying_mask(np.array([t[i] - LAUNCH_S]))
        launched = (
            log.meta.vehicle_kind == "plane"
            and x[at] > jolt[at] / 2
            and not (log.has("STAT") and flying is not None and flying[0])
        )
        if armed[i] and jolt[at] >= STOP_JOLT_MS2 and not launched:
            hits.append(float(t[i]))
    return hits


def _climbed_away(log: FlightLog, hit: float) -> bool:
    """Whether the vehicle rose CUT_ALOFT_M after the hit, or was disarmed NO_LIFT_FLOWN_M above both the hit and its takeoff point.

    Forum log 69639_0 bounced at 0.6 m, climbed to 12 m within four seconds and was disarmed there. 25640_0 touched down hard,
    climbed 22 m and fell from there eight seconds later.
    """
    end = next((b for a, b in log.armed_intervals() if a <= hit <= b), None)
    if end is None or end <= hit + 1.0:
        return False
    # A jolt at 7 m, 5 m of climb and the fall eight seconds later (53229_0). A plane that hits a tree falls out of it.
    if log.meta.vehicle_kind == "copter" and (log.climb(hit, end) or 0.0) >= NO_LIFT_FLOWN_M:
        if any(hit + 1.0 < fell <= end for fell in _falls_to_rest(log)):
            return True
    over = height_over_takeoff(log, np.arange(hit, end, 0.1))
    if over is None:
        return False
    # Not a failing barometer (143577_0): a craft that climbs away stays above the height of the hit.
    high = (
        float(np.sort(over)[-10]) - over[0] >= CUT_ALOFT_M
    )  # for a second, not one jump of a sensor (28155_0)
    if high and np.min(over[: np.argmax(over) + 1]) > over[0] - 1.0:
        return True
    return bool(np.min(over) > over[0] - 1.0 and np.min(over[-5:]) >= max(over[0], 0.0) + NO_LIFT_FLOWN_M)


def _ended_the_flight(log: FlightLog, hit: float) -> bool:
    """Whether the hard hit at ``hit`` was a crash: the craft came out of control or fast into it, or lay on its side after."""
    if flown_after(log, hit) > HIT_DOWN_S or _climbed_away(log, hit):
        return False
    gps = log.instances("GPS")
    t, (vz, fix) = log.series_many("GPS", ["VZ", "Status"], gps[0] if gps else None)
    if (vz[(t >= hit - 1.0) & (t <= hit + 0.3) & (fix >= FIX_3D)] >= STOP_SINK_MS).any():
        return True
    if log.params.get("Q_TAILSIT_ENABLE") or log.params.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS:
        return False  # it stands on its tail: its lean and error say nothing
    t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    after = (t >= hit + 1.0) & (t < hit + 6.0)
    lay = after.any() and float(np.median(np.hypot(roll, pitch)[after])) >= FELL_OVER_DEG
    return _upset_before(log, hit) or bool(lay) or _thrown_over(log, hit)


def _thrown_over(log: FlightLog, hit: float) -> bool:
    """Whether a copter that was following its targets lay past CAPSIZED_DEG within THROWN_S of ``hit``."""
    if log.meta.vehicle_kind != "copter":
        return False
    t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    after = (t >= hit) & (t <= hit + THROWN_S)
    return bool((np.maximum(np.abs(roll), np.abs(pitch))[after] >= CAPSIZED_DEG).any())


def _upset_before(log: FlightLog, hit: float) -> bool:
    """Whether roll or pitch was UPSET_DEG off its target in the HIT_CALM_S before ``hit``."""
    t, (want_roll, roll, want_pitch, pitch) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    before = (t >= hit - HIT_CALM_S) & (t < hit)
    off, tilt = np.abs(wrap_180(roll - want_roll)), np.abs(pitch - want_pitch)
    if log.meta.vehicle_kind == "plane":
        # Flying on its wings it need not reach the asked pitch in a flare or a stall, and some modes ask for no attitude.
        tilt = np.where(log.mode_mask(t, PLANE_Q_MODES), tilt, 0.0)
        before &= ~log.mode_mask(t, PLANE_NO_TARGET_MODES)
    return bool((np.maximum(off, tilt)[before] >= UPSET_DEG).any())


def _falls_to_rest(log: FlightLog) -> list[float]:
    """When a fast descent of the armed vehicle ended in stillness: its largest jolt before lying still."""
    gps, imu = log.instances("GPS"), log.instances("IMU")
    tg, (vz, fix) = log.series_many("GPS", ["VZ", "Status"], gps[0] if gps else None)
    t, axes = log.series_many(
        "IMU", ["GyrX", "GyrY", "GyrZ", "AccX", "AccY", "AccZ"], imu[0] if imu else None
    )
    armed = log.armed_mask(tg)
    if armed is None or t.size < 2:
        return []
    sinking = tg[(vz >= STOP_SINK_MS) & (fix >= FIX_3D) & armed]
    jolt = np.abs(np.linalg.norm(axes[3:], axis=0) - GRAVITY)
    moving = t[(np.linalg.norm(axes[:3], axis=0) >= REST_GYRO_RADS) | (jolt >= REST_ACC_MS2)]
    # The last movement before each stillness; the end of the log bounds the last one.
    still = moving[np.diff(moving, append=t[-1]) >= LIE_S]
    out = []
    for at in still:
        fell = sinking[(sinking <= at) & (sinking >= at - FALL_REST_S)]
        near = np.flatnonzero((t >= at - FALL_REST_S) & (t <= at))
        if fell.size and (hit := near[np.argmax(jolt[near])]).size and jolt[hit] >= FALL_JOLT_MS2:
            out.append(float(t[hit]))
    return out


def _falls_after_disarm(log: FlightLog) -> list[tuple[float, str]]:
    """The hit that ended each flight disarmed in the air (``flights``): the first strong jolt of the fall."""
    if len(log.armed_intervals()) == 0 or not any(r.get("Id") == 11 for r in log.get("EV")):
        return []
    from .flights import DROP_S, IN_THE_AIR, flights  # late: flights imports from here

    t, jolt, _ = _jolts(log)
    out = []
    for x in flights(log, None, None):
        if not x.ended.startswith(IN_THE_AIR):
            continue
        near = np.flatnonzero((t > x.disarmed_s) & (t <= x.disarmed_s + DROP_S))
        most = float(np.max(jolt[near], initial=0.0))
        if most >= STOP_JOLT_MS2:
            out.append((float(t[near[jolt[near] >= most / 2][0]]), DISARM_FALL_LABEL))
    return out


def _plane_abrupt_stop(log: FlightLog, armed: list[tuple[float, float]]) -> float | None:
    """When an armed plane hit the ground: the largest jolt of a stop from flying speed, else None."""
    if log.meta.vehicle_kind != "plane" or not log.has("GPS") or not log.has("IMU"):
        return None
    # One receiver only: a second one still at 0 m/s would look like a stop at any moment.
    gps = log.instances("GPS")
    t, v = log.series("GPS", "Spd", gps[0] if gps else None)
    tz, vz = log.series("GPS", "VZ", gps[0] if gps else None)  # positive down
    tf, fix = log.series("GPS", "Status", gps[0] if gps else None)
    imu = log.instances("IMU")
    ti, az = log.series("IMU", "AccZ", imu[0] if imu else None)
    if t.size < 2 or ti.size < 2 or tz.size < 2:
        return None
    for i in np.flatnonzero(v >= STOP_FROM_MS):
        t0 = float(t[i])
        if not _in_armed(t0, armed):
            continue
        win = (t > t0) & (t <= t0 + STOP_WINDOW_S)
        if not np.any(v[win] <= STOP_TO_MS):
            continue
        near = (ti >= t0 - 1.0) & (ti <= t0 + STOP_WINDOW_S) & np.isfinite(az)
        if not near.any():
            continue
        jolt = np.abs(az[near] + GRAVITY)
        if float(np.max(jolt)) < STOP_JOLT_MS2:
            continue
        hit = float(ti[near][int(np.argmax(jolt))])  # the impact is the jolt itself
        if (v[(t > hit + STOP_WINDOW_S) & (t <= hit + HIT_DOWN_S)] >= STOP_FROM_MS).any():
            continue  # a pull-out: it flew on (forum log 108827_0)
        before = (tz >= hit - STOP_SINK_LOOKBACK_S) & (tz < hit) & np.isfinite(vz)
        if before.any() and float(np.max(vz[before])) >= STOP_SINK_MS:
            return hit
        slow = np.flatnonzero(win & (v <= STOP_TO_MS))[0]
        fast = np.flatnonzero((v >= STOP_FROM_MS) & (t < t[slow]))[-1]
        if tf.size and np.interp(t[slow], tf, fix) < 3:
            continue  # a receiver that lost its fix reads 0 m/s too
        if (v[fast] - v[slow]) / (t[slow] - t[fast]) >= STOP_DECEL_MS2:
            return hit
    return None


def _left_ground(log: FlightLog, start_s: float) -> bool:
    """Whether the vehicle shows flight after ``start_s``: NOT_LANDED, altitude change or ground speed."""
    if any(r.get("Id") == 28 and (_num(r.get("timestamp")) or -1.0) >= start_s for r in log.get("EV")):
        return True
    t, alt = log.series("BARO", "Alt")
    alt = alt[t >= start_s]
    if alt.size and float(np.nanmax(alt) - np.nanmin(alt)) >= LEFT_GROUND_ALT_M:
        return True
    t, spd = log.series("GPS", "Spd")
    spd = spd[t >= start_s]
    if spd.size and float(np.nanmax(spd)) >= LEFT_GROUND_SPEED_MS:
        return True
    # Neither sensor logged: no evidence either way, so keep the end of the log as the impact.
    return not alt.size and not spd.size


@kept
def _flight_ending_hits(log: FlightLog) -> list[float]:
    """Every hard hit or fall that ended a flight, in order, whatever came later."""
    return sorted([h for h in hard_hits(log) if _ended_the_flight(log, h)] + _falls_to_rest(log))


def lying_after_hits(log: FlightLog) -> list[tuple[float, float]]:
    """(hit, end) of the time the vehicle lay where a hit had ended its flight: to its disarm, or until it flew again."""
    out = []
    for hit in _flight_ending_hits(log):
        end = next((b for a, b in log.armed_intervals() if a <= hit <= b), hit)
        again = flew_again(log, hit)
        out.append((hit, end if again is None else min(end, again)))
    return out


def _crash_check_hit(log: FlightLog, t: float, label: str) -> tuple[float, str]:
    """The hit the crash check of ``t`` answered: it waits until the craft has been out of control or still for a while."""
    at, jolt, _ = _jolts(log)
    near = np.flatnonzero((at >= t - CRASH_CHECK_LAG_S) & (at <= t))
    # The first that is half as large as the largest: motors that still turn shake a craft that lies on its back (89417_0).
    strong = near[jolt[near] >= max(FALL_JOLT_MS2, float(np.max(jolt[near], initial=0.0)) / 2)]
    if strong.size:
        return float(at[strong[0]]), f"{HIT_LABEL}, then {label} at {t:.1f} s"
    # No jolt that strong (soft ground, a slow or filtered IMU record): the fast descent that stopped.
    gps = log.instances("GPS")
    tg, (sink, fix) = log.series_many("GPS", ["VZ", "Status"], gps[0] if gps else None)
    near = np.flatnonzero((tg >= t - CRASH_CHECK_LAG_S) & (tg <= t) & (fix >= FIX_3D))
    fast = near[sink[near] >= STOP_SINK_MS]
    slow = near[(near > fast[-1]) & (sink[near] < STOP_SINK_MS / 2)] if fast.size else fast
    if slow.size and tg[slow[0]] - tg[fast[-1]] <= DESCENT_STOP_S:
        return float(tg[slow[0]]), f"fast descent that stopped, then {label} at {t:.1f} s"
    return t, label


def flew_again(log: FlightLog, impact_s: float) -> float | None:
    """When the vehicle left the ground again after ``impact_s`` with AGAIN_M of height to show for it.

    In the armed stretch of the impact it also has to stay up for FLOWN_ON_S.
    """
    t = np.arange(impact_s, log.meta.duration_s or impact_s, 1.0)
    flying = log.flying_mask(t) if t.size else None
    if flying is None or flying.all():
        return None
    baro = log.instances("BARO")
    tb, alt = log.series("BARO", "Alt", baro[0] if baro else None)
    edges = np.flatnonzero(np.diff(flying.astype(int), prepend=1, append=0))
    for up in edges[flying[np.minimum(edges, t.size - 1)] & (edges < t.size)]:
        down = edges[edges > up][0]
        inside = alt[(tb >= t[up]) & (tb < t[up] + (down - up))]
        rearmed = any(impact_s < a <= t[up] for a, _ in log.armed_intervals())
        if (rearmed or down - up >= FLOWN_ON_S) and inside.size and np.ptp(inside) >= AGAIN_M:
            return float(t[up])
    return None


def _ended_falling_after_disarm(log: FlightLog) -> float | None:
    """The end of the log when it stopped shortly after a disarm, still descending fast."""
    end = log.meta.duration_s
    if log.is_telemetry or log.meta.end_unread or end is None or not log.has("GPS"):
        return None
    disarms = [d for r in log.get("EV") if r.get("Id") == 11 and (d := _num(r.get("timestamp"))) is not None]
    if not disarms or not 0 <= end - max(disarms) <= END_FALL_AFTER_DISARM_S:
        return None
    gps = log.instances("GPS")
    t, (vz, fix) = log.series_many("GPS", ["VZ", "Status"], gps[0] if gps else None)
    last = (t >= end - END_DIVE_WINDOW_S) & (fix >= FIX_3D)
    if last.any() and float(np.max(vz[last])) >= STOP_SINK_MS:
        return float(end)
    return None


def _final_rest(log: FlightLog) -> tuple[float, float | None] | None:
    """(start of the stillness, impact jolt or None) when the log ended still for REST_END_S, else None."""
    end = log.meta.duration_s
    imu = log.instances("IMU")
    t, (gx, gy, gz, ax, ay, az) = log.series_many(
        "IMU", ["GyrX", "GyrY", "GyrZ", "AccX", "AccY", "AccZ"], imu[0] if imu else None
    )
    if end is None or t.size < 2:
        return None
    acc_dev = np.abs(np.sqrt(ax**2 + ay**2 + az**2) - GRAVITY)
    moving = t[(np.sqrt(gx**2 + gy**2 + gz**2) >= REST_GYRO_RADS) | (acc_dev >= REST_ACC_MS2)]
    gps = log.instances("GPS")
    tg, spd = log.series("GPS", "Spd", gps[0] if gps else None)
    moving = np.concatenate([moving, tg[spd >= LEFT_GROUND_SPEED_MS]])
    still_from = float(moving.max()) if moving.size else float(t[0])
    if end - still_from < REST_END_S:
        return None
    near = (t >= still_from - REST_JOLT_LOOKBACK_S) & (t <= still_from)
    if near.any() and float(np.max(acc_dev[near])) >= STOP_JOLT_MS2:
        return still_from, float(t[near][int(np.argmax(acc_dev[near]))])
    return still_from, None
