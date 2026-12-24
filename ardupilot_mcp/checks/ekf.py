# SPDX-License-Identifier: AGPL-3.0-only
"""EKF / estimator health check.

ArduPilot's EKF logs normalised innovation/variance "test ratios" — one per
sensor — in the ``XKF4`` message (EKF3) or ``NKF4`` (the older EKF2). A ratio
near 0 is healthy; the filter consults a sensor more cautiously as the ratio
climbs and, above 1.0, actively *rejects* that sensor's data (the innovation is
too large relative to the modelled uncertainty). Sustained high ratios mean the
estimator distrusted a sensor — a precursor to position/altitude drift, toppling
or an EKF failsafe.

Fields (the dimensionless squared-innovation test ratios from XKF4/NKF4):
  SV  velocity     SP  position     SH  height     SM  magnetometer
(SVT is intentionally not used — it is not a normalised test ratio; see SENSOR_FIELDS.)

For each present field we take the ratio in flight (armed and not landed: the
estimator on the bench or after a crash is not navigating anything):
  > 1.0 for 1 s or more -> CRITICAL (sensor was being rejected, as long as the
                                     firmware's own EKF failsafe waits)
  > 1.0 briefly, > 0.8  -> WARN     (variance high, approaching or touching rejection)
The firmware's EKF check never acts on the compass alone (ekf_over_threshold). A compass (SM) ratio
that stays under 1.0 is therefore INFO: the EKF used every reading. A compass rejection is a WARN
unless velocity or position are bad with it for long enough to trip that check.
We prefer XKF4 and fall back to NKF4; if neither is present the check is a no-op.

Cores: EKF3 runs one core ("lane") per IMU and logs them all under XKF4, told
apart by the ``C`` instance field; ``XKF4.PI`` is the primary core index — the one
actually flying the vehicle (Copter-4.6.3 libraries/AP_NavEKF3/LogStructure.h).
Ratios are judged per core, at full severity only while that core was primary. A
standby core straining is reported as INFO, and the primary core changing
mid-log (a lane switch) is reported as INFO with its time.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import vtol_motors_on
from .base import Check, register_check
from .compass import HEADING_TITLE
from .power import lean_error_before
from .util import (
    flown_after,
    intervals_above,
    longest_run_above,
    make_finding,
    no_compass_why,
    runs_above,
    wrap_180,
)
from .vibration import CRIT_MS2, lane_imu, vibration_triggers

# Variance test ratios are normalised: 1.0 is the rejection boundary, so a peak
# above it means the EKF actually distrusted/rejected that sensor's data.
CRIT_RATIO = 1.0
# Below the rejection line but high enough to warn — the filter is straining.
WARN_RATIO = 0.8
# Copter's EKF failsafe acts only once its (filtered) variances have stayed over the
# threshold for 10 checks at 10 Hz, 1 s (EKF_CHECK_ITERATIONS_MAX, ArduCopter/ekf_check.cpp).
# A rejection is critical when it lasts that long; a shorter one is a warning.
CRIT_MIN_DURATION_S = 1.0
# Design choice: of 92 forum logs whose velocity ratio passed 1.0 for less than a second and stayed under 2, and of 53 whose
# velocity or height ratio stayed between 0.8 and 1.0, none has a label that blames the EKF or the GPS for it.
BRIEF_SV_RATIO = 2.0
# Design choice: the compass ratio passed 1.0 for less than a second at a time, under this peak and for less than this long in
# all, in 87 of the 224 forum logs with a compass warning. Two of the 87 are labelled with the compass, and in both the reading of
# another check shows it (90510_0, 115598_0). The filter gives a compass up only after 10 s (magFailTimeLimit_ms).
BRIEF_SM_RATIO, BRIEF_SM_TOTAL_S = 3.0, 3.0

# A core's horizontal velocity (its least over the last seconds before arming) while the first GPS stands still. Design choice:
# of 933 forum logs two reach it, gh29384_0 (30 m/s, labelled so) and 26675_0 (154 m/s, no label); the next has 2.3 m/s.
# A log that records only while armed (LOG_DISARMED 0) shows the same seconds right after arming: of 995 logs 73859_0 (57 m/s,
# labelled so), 26675_0 and 11434_0 (8.6 m/s, a standby core) reach it there; the next has 2.6 m/s.
RUNAWAY_TITLE = "EKF velocity ran away on the ground before takeoff"
RUNAWAY_MS, RUNAWAY_STANDING_MS, RUNAWAY_WINDOW_S = 5.0, 1.0, 3.0

# A plane flies on DCM, without the EKF's position, until a core has its yaw. Without a usable compass that comes from the motion the
# GPS sees after takeoff ("EKF3 IMU%u yaw aligned using GPS" / "... to GPS velocity", AP_NavEKF3_MagFusion.cpp, Copter-4.6.3), as a
# rule within seconds. Time counts from the first flight faster than YAW_MOTION_MS over the ground, because the ground course gives no
# yaw below that (GPS_VEL_YAW_ALIGN_MIN_SPD for Plane, same file): 114629_1 counted as flying for 4 s while it stood still and
# aligned within a second of moving off. Design choice: over a minute is late. Of the forum plane logs whose first alignment is one of
# these 91518_0 (182 s, labelled so) passes it.
# A compass alignment that comes first in flight follows a reset of the EKF (131237_0) and is no late start. Up to 4.0 the message
# names no MAG.
YAW_ALIGNED_RE = re.compile(r"EKF[23] IMU\d+ (?:MAG\d+ )?(?:\S+ |ext nav )?yaw (?:align|external)")
YAW_FROM_GPS_RE = re.compile(r"yaw aligned (?:using GPS|to GPS velocity)")
YAW_LATE_S, YAW_MOTION_MS = 60.0, 5.0
YAW_LATE_TITLE = "EKF yaw aligned only"
# The estimator behind "yaw aligned using GPS" (EKF-GSF) starts only once the filtered speed accuracy is under this (gpsSpdAccPass gates
# EKFGSF_run_filterbank, calcGpsGoodForFlight and detectFlight, AP_NavEKF3_VehicleStatus.cpp, Copter-4.2.3 and 4.6.3). "To GPS velocity"
# takes the ground course and has no such limit.
GPS_ALIGN_SACC = 1.0
YAW_FROM_GSF = "yaw aligned using GPS"
SS_HORIZ_POS_ABS = 1 << 4  # XKF4.SS, NKF4.SS: nav_filter_status.flags.horiz_pos_abs (AP_Nav_Common.h)

# EV ids (AP_Logger LogEvent): MOTORS_INTERLOCK_ENABLED as the motors start, NOT_LANDED at takeoff.
EV_MOTORS_ON, EV_NOT_LANDED = 57, 28
# Design choices on the 62 forum copters with a measurable spin-up: the time the motors idled before the
# throttle rose over SPIN_IDLE_THROTTLE must be SPIN_MIN_S or more; the vertical acceleration of every IMU
# shifts SPIN_SHIFT_MSS or more, and the EKF's vertical speed on the ground moves SPIN_CLIMB_MS or more the
# matching way. The four flights whose height ran away (145352_0, 145616_0/1/2) shift 0.09-0.19 and move
# 0.20-0.48 m/s; the other flights without a vertical-velocity source shift 0.01 at most.
SPIN_IDLE_THROTTLE = 0.02
SPIN_MIN_S = 1.6
SPIN_SHIFT_MSS = 0.08
SPIN_CLIMB_MS = 0.15

# External navigation (motion capture, visual odometry) as the horizontal position source: EK3_SRCn_POSXY 6.
SRC_EXTERNAL_NAV = 6
# Past this angle the external position's axes are nearer to another quarter turn than to north, and position
# corrections push sideways or backwards. VISO_ORIENT and a motion-capture frame are set in quarter turns.
EXTNAV_TURN_DEG = 45.0
# Design choices: the acceleration in the external position and the one the IMU measured, turned to north
# and east with ATT, are compared as averages over EXTNAV_SPAN_S for EXTNAV_MIN_S of flight or more, and
# must match this well once turned. Three forum logs do: 113798_0 at -83 deg (0.91; labelled as a frame 90
# deg off), 146149_0 at 1 deg (0.96) and 146546_0 at -5 deg (0.83).
EXTNAV_SPAN_S = 1.0
EXTNAV_MIN_S = 10.0
EXTNAV_MIN_CORR = 0.8
EXTNAV_TITLE = "External navigation position is turned against the heading"

# EKF3 message preferred; EKF2 (NKF4) is the legacy fallback. Same field layout.
PREFERRED_MSG = "XKF4"
FALLBACK_MSG = "NKF4"

# What to check when the EKF rejects a sensor. Vibration and a lost attitude spoil the EKF's own estimate, so that a good GPS or
# barometer is rejected: those findings come before the sensor.
OTHERS_FIRST = "Look at the vibration, GPS, compass and thrust findings of this report first: each of them can cause this. If they show nothing, check "
SENSOR_ADVICE = {
    "velocity": OTHERS_FIRST
    + "the GPS: satellites, reported accuracy, jumps, and electronics near the receiver.",
    "position": OTHERS_FIRST
    + "the GPS: satellites, reported accuracy, jumps, and electronics near the receiver.",
    "height": OTHERS_FIRST
    + "the height source, normally the barometer: keep airflow off it with open-cell foam.",
    "magnetometer": "Check the compass: calibrate it again, check its orientation, and move it away from the battery, power wiring and "
    "motors. If it still disagrees, use another compass.",
}

# Variance field -> readable sensor name, in a stable order.
# Only SV/SP/SH/SM are the normalised "squared innovation test ratios" (1.0 =
# rejection boundary) per the XKF4 log definition. SVT is deliberately EXCLUDED:
# in XKF4 (EKF3) it is the airspeed *variance* (not a normalised test ratio), and
# in NKF4 (EKF2) the same column is a tilt-error convergence metric entirely — so
# applying the >1.0 rejection threshold to it would be wrong.
# https://raw.githubusercontent.com/ArduPilot/ardupilot/Copter-4.5.7/libraries/AP_NavEKF3/LogStructure.h
SENSOR_FIELDS: tuple[tuple[str, str], ...] = (
    ("SV", "velocity"),
    ("SP", "position"),
    ("SH", "height"),
    ("SM", "magnetometer"),
)


# NavEKF3_core::errorScore is the larger of half the velocity plus position test ratio and the height test ratio; XKF4
# logs their square roots (AP_NavEKF3_Outputs.cpp). Design choice: three switches or more in flight, each within 10 s of a
# height ratio of 0.2 or more in both cores and twice the GPS part, come from the height source. On the 331 forum logs
# 102980_0 (4 of 4, the barometer in a sealed body) and both flights of 145480 (propeller wash) do.
LANE_SWITCHES, LANE_WINDOW_S, LANE_HEIGHT_MIN, LANE_HEIGHT_RATIO = 3, 10.0, 0.2, 2.0
LANE_LEAN_DEG = 30.0  # off target in the 5 s before: Copter's CRASH_CHECK_ANGLE_DEVIATION_DEG
LANE_BARO_TITLE = "EKF lane switches driven by the barometer height"
# Design choice: the attitude (ATT) turned by this much from one record to the next at a lane switch, more than three times what
# the gyros measured. Seven forum logs reach it, by 34 to 176 deg. Critical when the attitude is off target by as much again
# half a second to two seconds later, or a hard hit or the end of the log follows within 5 s (five of the seven); the other two flew on.
LANE_JUMP_DEG, LANE_JUMP_OVER_GYRO, LANE_JUMP_NEAR_S = 30.0, 3.0, 0.35
LANE_JUMP_AFTER_S, LANE_JUMP_END_S = (0.5, 2.0), 5.0
LANE_JUMP_TITLE = "The attitude estimate jumped at an EKF lane switch"
AFFINITY_BARO = 2  # EK3_AFFINITY bit 1, EnableBaroAffinity
SRC_BARO = 1  # AP_NavEKF_Source::SourceZ::BARO

# Every core gets the same barometer, so one whose height leaves it while another core stays with it went its own way. Its
# height ratio (SH) need not show that: it divides by the core's own uncertainty, which grows along. So the innovation
# (IPD, m) is held against the bare gate, xK_HGT_I_GATE / 100 standard deviations of xK_ALT_M_NSE, and the other core counts
# as agreeing while its innovation averages (rms) under one of them (AP_NavEKF3_PosVelFusion.cpp and AP_NavEKF3.cpp,
# Copter-4.6.3; EKF2 does the same). Design choice: for HEIGHT_AWAY_S without a break, the other core agreeing from that long
# before the start: one just reset to a barometer that had jumped (82966_0) proves nothing. On 783 forum logs six do
# (62726_0, 73859_0, 83360_0, 17916_0, 57303_1, 113381_0), the same six for 2 to 5 s; the one run of a flight labelled as
# faultless (101115_2) is under 1 s.
HEIGHT_AWAY_S = 2.0
# The estimated height while the vehicle waits disarmed for its first flight. Design choice: it moved GROUND_HEIGHT_M or more there and the
# barometer less than a quarter of that. Of 857 forum logs one does (119838_0, 870 m); the next moves 8.4 m.
GROUND_HEIGHT_M = 20.0
RANGE_OFFSET_M = 0.1  # design choice; the EKF's sum is that of AP_NavEKF3_PosVelFusion.cpp (selectHeightForFusion), Copter-4.4.4
GROUND_HEIGHT_TITLE = "EKF height ran away on the ground before takeoff"
# In flight the barometer and the GPS altitude are two witnesses. Design choices: the EKF's height, all three counted from the arming, is
# LEFT_BOTH_M or more off both, on the same side, for LEFT_BOTH_S, and the two are within half of that of each other; a warning from
# LEFT_BOTH_WARN_M on. Of 887 forum logs 24 pass, most of them labelled with vibration or the EKF.
LEFT_BOTH_M, LEFT_BOTH_S, LEFT_BOTH_WARN_M = 2.5, 5.0, 10.0
LEFT_BOTH_TITLE = "EKF height left both the barometer and the GPS altitude"
# A plane or copter that takes off on a wrong compass is turned to the GPS track by the EKF (NavEKF3_core::realignYawGPS). Design choice:
# TURNED_DEG between two records, within TURNED_NEAR_S of the message.
YAW_TO_GPS_RE = re.compile(r"IMU\d+ yaw aligned (?:to GPS velocity|using GPS)")
TURNED_DEG, TURNED_NEAR_S = 45.0, 1.0
# A wing carries a plane only forwards, so over the ground it moves within 90 deg of its nose unless the wind is faster than it flies.
# Design choices: from BACKWARDS_MS over the ground on, for BACKWARDS_S without a break, on a plane that flies without a compass. Of the 33
# such forum logs three do (74035_0, 73868_0 and 98076_0, all labelled with the EKF); the next stays there for 0.8 s.
BACKWARDS_DEG, BACKWARDS_MS, BACKWARDS_S = 90.0, 8.0, 2.0
HEIGHT_NOISE_M, HEIGHT_GATE = 3.0, 500.0  # the largest defaults, for a log without the parameters
IPD_FULL_M = 327.0  # IPD is logged as centimetres in 16 bits (format c, AP_NavEKF3/LogStructure.h) and wraps past 327.67 m
# Design choice: a barometer step this large in this time, near the peak of the height test, three times what the EKF's climb
# rate makes of it or more (at twice, 11778_1 was among them, whose EKF climbed on vibration). Of the 67 forum logs with a rejected
# height 17 have one, among them all four whose label names air on the barometer and none whose label names vibration.
# The firmware lets the barometer be off by 4 m in the ground effect (EK3_GND_EFF_DZ, AP_NavEKF3.cpp, Copter-4.6.3).
BARO_STEP_M, BARO_STEP_S, BARO_STEP_NEAR_S, BARO_STEP_OVER = 5.0, 0.5, 2.0, 3.0
HEIGHT_AWAY_TITLE = "EKF height diverged from the height sensor"


def _lane_errors(log: FlightLog, old: int, new: int, t: float) -> tuple[float, float]:
    """(height part in both cores, GPS part in either) of the EKF3 error score before a lane switch at ``t``."""
    height, other = [], []
    for core in (old, new):
        times, cols = log.series_many(PREFERRED_MSG, ["SV", "SP", "SH"], core)
        near = (times > t - LANE_WINDOW_S) & (times <= t)
        if not near.any():
            return 0.0, 0.0
        sv, sp, sh = (c[near] for c in cols)
        height.append(float(np.max(sh**2)))
        other.append(float(np.max(0.5 * (sv**2 + sp**2))))
    return min(height), max(other)


# EKF3 turns its heading to the compass when the compass left the gyro's on the way up (AP_NavEKF3_MagFusion.cpp,
# NavEKF3_core::controlMagYawReset). Design choice: a velocity or position rejection up to 10 s later follows from it.
YAW_REALIGNED_RE = re.compile(r"EKF[23] IMU(\d+) .*ground mag anomaly, yaw re-aligned")
YAW_REALIGNED_S = 10.0
# Design choice: a heading that moves this far from one ATT record to the next was reset, not flown.
YAW_STEP_DEG = 20.0


FIX_3D = 3
# EKF3 calls the receiver's own speed accuracy bad above this (calcGpsGoodToAlign, m/s).
SPEED_ACC_BAD = 1.0
# The receiver's own data went wrong around a velocity or position rejection: with a 3D fix its position moved this
# much further than its own velocity accounts for, or it rated its speed accuracy SPEED_ACC_BAD or worse. The gate is
# 5 standard deviations (EK3_POS_I_GATE 500) of EK3_POSNE_M_NSE 0.5 m, so a step past 2.5 m is outside it
# (AP_NavEKF3.cpp, 4.6.3). Design choice: 3 m, from GPS_WRONG_BEFORE_S before the moment to GPS_WRONG_AFTER_S after it.
GPS_STEP_M = 3.0
GPS_WRONG_BEFORE_S, GPS_WRONG_AFTER_S = 3.0, 1.0
GPS_STEP_MAX_GAP_S = 1.0  # a longer gap between two positions is a missing fix, not a step
METRES_PER_DEG = 1.1132e5


def gps_position_step(log: FlightLog, inst: int | None, start: float, end: float) -> float | None:
    """How far (m) a receiver's position moved at most beyond what its own velocity accounts for, with a 3D fix; None
    without two positions to compare."""
    t, (status, lat, lng, speed, course) = log.series_many(
        "GPS", ["Status", "Lat", "Lng", "Spd", "GCrs"], inst
    )
    fixed = (t >= start) & (t <= end) & (status >= FIX_3D)
    pair, dt = fixed[1:] & fixed[:-1], np.diff(t)
    k = np.flatnonzero(pair & (dt > 0) & (dt < GPS_STEP_MAX_GAP_S))
    if k.size == 0:
        return None
    north, east = speed * np.cos(np.radians(course)), speed * np.sin(np.radians(course))
    step = np.hypot(
        np.diff(lat)[k] * METRES_PER_DEG - (north[k] + north[k + 1]) / 2 * dt[k],
        np.diff(lng)[k] * METRES_PER_DEG * np.cos(np.radians(lat[k])) - (east[k] + east[k + 1]) / 2 * dt[k],
    )
    return float(np.nanmax(step)) if np.isfinite(step).any() else 0.0


def _note_wrong_gps(log: FlightLog, f: Finding) -> None:
    """Record what a receiver's own data show as the rejection is at its worst, or else begins, if they show it wrong."""
    receivers: list[int | None] = [*log.instances("GPS")] or [None]
    accuracy = log.instances("GPA")
    t_set, source_set = log.series("XKFS", "SS", min(log.instances("XKFS"), default=None))
    for at in (f.evidence.samples.get("peak_at_s"), f.evidence.time_start_s):
        if at is None:
            continue
        before = int(np.searchsorted(t_set, at, "right")) - 1
        active = int(source_set[before]) if before >= 0 and np.isfinite(source_set[before]) else 0
        if log.params.get(f"EK3_SRC{active + 1}_POSXY", 3) != 3:
            continue  # the EKF does not take its position from the GPS then
        for inst in receivers:
            t, used = log.series("GPS", "U", inst)
            near = (t >= at - GPS_WRONG_BEFORE_S) & (t <= at + GPS_WRONG_AFTER_S)
            if near.any() and not used[near].any():
                continue  # another receiver flew the vehicle
            moved = gps_position_step(log, inst, at - GPS_WRONG_BEFORE_S, at + GPS_WRONG_AFTER_S)
            if moved is None:
                continue
            ta, acc = log.series("GPA", "SAcc", inst if inst in accuracy else None)
            acc = acc[(ta >= at - GPS_WRONG_BEFORE_S) & (ta <= at + GPS_WRONG_AFTER_S)]
            worst = float(np.nanmax(acc)) if np.isfinite(acc).any() else 0.0
            if moved < GPS_STEP_M and worst < SPEED_ACC_BAD:
                continue
            f.evidence.samples["gps_doubtful_at_s"] = round(at, 1)
            if moved >= GPS_STEP_M:
                f.evidence.samples["gps_position_step_m"] = round(moved, 1)
            if worst >= SPEED_ACC_BAD:
                f.evidence.samples["gps_speed_accuracy_mps"] = round(worst, 1)
            if len(receivers) > 1 and inst is not None:
                f.evidence.samples["gps_receiver"] = inst + 1
            return


def _yaw_realigned_text(log: FlightLog, turned: float, onset: float) -> str:
    """What the EKF did to its heading ``turned`` seconds before ``onset``, and what that does to the other sensors."""
    text = (
        f" {turned:.1f} s before, the EKF had turned its heading to a compass that no longer agreed with the gyro "
        '("ground mag anomaly, yaw re-aligned").'
    )
    t, yaw = log.series("ATT", "Yaw")
    step = np.abs(wrap_180(np.diff(yaw)))
    # The re-alignment and the reset that completes it (EV 62) come within a second or two of each other.
    step[(t[1:] < onset - turned - 1.0) | (t[1:] > onset)] = 0.0
    if step.size and np.nanmax(step) >= YAW_STEP_DEG:
        k = int(np.nanargmax(step)) + 1
        text += (
            f" The heading jumped by {step[k - 1]:.0f} deg at t={t[k]:.1f} s, from one record to the next."
        )
    return (
        text
        + " With a wrong heading the predicted velocity points the wrong way and the GPS seems to be at fault."
    )


def _yaw_realigned_before(log: FlightLog, core: int, onset: float) -> float | None:
    """Seconds from the core's last "ground mag anomaly, yaw re-aligned" to ``onset``, None past YAW_REALIGNED_S."""
    since = [
        onset - float(rec["timestamp"])
        for rec in log.get("MSG")
        if "timestamp" in rec
        and (m := YAW_REALIGNED_RE.search(str(rec.get("Message"))))
        and int(m.group(1)) == lane_imu(log, core)
        and 0.0 <= onset - float(rec["timestamp"]) <= YAW_REALIGNED_S
    ]
    return min(since, default=None)


@register_check
class EKFCheck(Check):
    id = "ekf"
    title = "EKF / estimator health"
    category = "estimator"
    # Multi-source: runs always and guards each message type inside run().
    requires: set[str] = set()
    description = (
        "EKF innovation/variance test ratios (XKF4/NKF4) per sensor; an external navigation position "
        "turned against the heading."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        # Prefer EKF3 (XKF4); fall back to EKF2 (NKF4); otherwise nothing to do.
        if log.has(PREFERRED_MSG):
            mtype = PREFERRED_MSG
        elif log.has(FALLBACK_MSG):
            mtype = FALLBACK_MSG
        else:
            return []

        cores = log.instances(mtype)
        findings: list[Finding] = []
        shaken = vibration_triggers(log) if mtype == PREFERRED_MSG else []
        for core in cores:
            # High-rate table: stay in numpy (record-aligned, NaN where a field is missing).
            times, cols = log.aligned(mtype, ["PI", *(f for f, _ in SENSOR_FIELDS)], core)
            pi = cols["PI"]
            # Samples where this core was flying the vehicle. Without PI (EKF2, old
            # logs, single core) every sample counts, as before.
            primary = (
                (pi == core) if (len(cores) > 1 and np.isfinite(pi).any()) else np.ones(times.size, bool)
            )
            flying = log.flying_mask(times)
            if flying is not None:
                times, primary = times[flying], primary[flying]
                cols = {k: v[flying] for k, v in cols.items()}
            for field, sensor in SENSOR_FIELDS:
                vals = cols[field]
                f = self._field_finding(mtype, field, sensor, times, vals, primary, ekf_check_acted(log))
                if f is None:
                    continue
                onset = f.evidence.time_start_s or 0.0
                high = times[(cols["SM"] > WARN_RATIO) & (times <= onset)]
                if field != "SM" and high.size:
                    f.evidence.samples["compass_high_s_before"] = round(onset - float(high[-1]), 1)
                if field in ("SV", "SP") and (turned := _yaw_realigned_before(log, core, onset)) is not None:
                    f.evidence.samples["yaw_realigned_s_before"] = round(turned, 1)
                if field in ("SV", "SP") and f.severity != Severity.INFO:
                    _note_wrong_gps(log, f)
                if field == "SH" and f.severity != Severity.INFO:
                    _note_baro_step(log, f, core)
                if field == "SM" and f.severity == Severity.CRITICAL:
                    _compass_alone(log, f, times, cols, primary)
                if f.severity == Severity.CRITICAL:
                    _flown_on(log, f, times, cols, primary, field)
                if field == "SV" and f.severity == Severity.CRITICAL:
                    findings.extend(_source_switch(log, f, core, times[primary], vals[primary]))
                if len(cores) > 1:
                    f.title += f" (core {core})"
                    f.evidence.samples["ekf_core"] = core
                if field != "SM" and f.severity == Severity.CRITICAL:
                    _note_vibration_trigger(log, f, core, shaken)
                realigned = f.evidence.samples.get("yaw_realigned_s_before")
                if realigned is not None and f.severity != Severity.INFO:
                    f.explanation += _yaw_realigned_text(log, realigned, onset)
                findings.append(f)
        findings.extend(self._lane_switch(log, mtype))
        findings.extend(self._lane_jump(log, mtype))
        findings.extend(_height_away(log, mtype))
        findings.extend(_velocity_away_on_ground(log))
        findings.extend(_height_away_on_ground(log, mtype))
        findings.extend(_height_left_both(log, mtype))
        findings.extend(_heading_turned(log))
        findings.extend(_yaw_late(log, mtype))
        findings.extend(_heading_lost_without_compass(log))
        findings.extend(self._spin_up_height_drift(log, mtype))
        findings.extend(self._external_nav_turned(log))
        return findings

    def _field_finding(
        self,
        mtype: str,
        field: str,
        sensor: str,
        times: np.ndarray,
        vals: np.ndarray,
        primary: np.ndarray,
        acted: list[float],
    ) -> Finding | None:
        ok = np.isfinite(vals) & np.isfinite(times)
        p_ok = ok & primary
        p_max = float(np.max(vals[p_ok])) if np.any(p_ok) else None
        all_max = float(np.max(vals[ok])) if np.any(ok) else None
        if all_max is None or all_max <= WARN_RATIO:
            return None
        standby_only = p_max is None or p_max <= WARN_RATIO
        sel = ok if standby_only else p_ok
        vmax: float = all_max if (standby_only or p_max is None) else p_max
        t_sel, v_sel = times[sel], vals[sel]

        if standby_only:
            sev = Severity.INFO
            threshold = WARN_RATIO
            msg = (
                f"A standby EKF core's {sensor} test ratio peaked at {vmax:.2f} in {mtype}.{field}, but only "
                "while it was NOT the primary core flying the vehicle, so it did not affect navigation."
            )
            rec = None
        elif vmax > CRIT_RATIO and longest_run_above(t_sel, v_sel, CRIT_RATIO) < CRIT_MIN_DURATION_S:
            # A velocity ratio that stayed this low for so short is the wake of a manoeuvre: BRIEF_SV_RATIO.
            rejected = np.minimum(np.diff(t_sel, append=t_sel[-1]), 1.0)[v_sel > CRIT_RATIO].sum()
            brief = (field == "SV" and vmax < BRIEF_SV_RATIO) or (
                field == "SM" and vmax < BRIEF_SM_RATIO and rejected < BRIEF_SM_TOTAL_S
            )
            sev = Severity.INFO if brief and not acted else Severity.WARN
            threshold = CRIT_RATIO
            msg = (
                f"EKF {sensor} variance peaked at {vmax:.2f} in {mtype}.{field}, above the "
                f"{CRIT_RATIO:.1f} rejection boundary for at most {longest_run_above(t_sel, v_sel, CRIT_RATIO):.1f} s. "
                + (
                    f"But the firmware's EKF check acted at {', '.join(f'{t:.1f}' for t in acted[:3])} s (ERR), so the EKF as a "
                    "whole did lose trust."
                    if acted
                    else f"The firmware's EKF failsafe acts only after {CRIT_MIN_DURATION_S:.0f} s, so this was a brief "
                    f"rejection of {sensor} data, not a lasting loss of trust."
                )
            )
            rec = (
                f"Check what the {sensor} sensor was doing at that moment (a manoeuvre, a glitch, an impact)."
            )
        elif vmax > CRIT_RATIO:
            sev = Severity.CRITICAL
            threshold = CRIT_RATIO
            msg = (
                f"EKF {sensor} variance peaked at {vmax:.2f} (>{CRIT_RATIO:.1f}) in {mtype}.{field} and stayed "
                f"above it for {longest_run_above(t_sel, v_sel, CRIT_RATIO):.1f} s "
                f"— the estimator was rejecting {sensor} data. A test ratio above {CRIT_RATIO:.1f} "
                f"means the {sensor} innovation exceeded the filter's modelled uncertainty, so that "
                "sensor was distrusted; sustained rejection leads to position/altitude drift or an EKF failsafe."
            )
            rec = SENSOR_ADVICE[sensor]
        else:
            # Design choice: one sample over the line in a whole flight is no strain.
            sev = Severity.WARN if np.count_nonzero(v_sel > WARN_RATIO) > 1 else Severity.INFO
            threshold = WARN_RATIO
            msg = (
                f"EKF {sensor} variance high (>{WARN_RATIO:.1f}): peaked at {vmax:.2f} in {mtype}.{field}. "
                f"The test ratio approached the {CRIT_RATIO:.1f} rejection boundary, so the estimator was "
                f"straining to trust {sensor} data even though it did not fully reject it."
            )
            rec = f"Keep an eye on {sensor} estimator health; check the relevant sensor if this recurs."
            if field == "SM" or (field in ("SV", "SH") and not acted):
                # magHealth holds while the ratio is under 1 (NavEKF3_core::fuseEulerYaw, FuseMagnetometer).
                sev = Severity.INFO
                msg = (
                    f"EKF {sensor} variance peaked at {vmax:.2f} in {mtype}.{field}, under the {CRIT_RATIO:.1f} rejection "
                    "boundary: the estimator used every reading."
                )
                rec = None

        # Window when the ratio was above the (warn) line for timing evidence.
        ivs = intervals_above(t_sel, v_sel, WARN_RATIO)
        return make_finding(
            self.id,
            sev,
            f"EKF {sensor} variance ({field})",
            msg,
            recommendation=rec,
            time_start_s=ivs[0].start_s if ivs else None,
            time_end_s=ivs[-1].end_s if ivs else None,
            message_types=[mtype],
            samples={
                f"max_{field}": round(vmax, 3),
                "threshold": threshold,
                "peak_at_s": round(float(t_sel[np.argmax(v_sel)]), 1),
            },
        )

    def _lane_switch(self, log: FlightLog, mtype: str) -> list[Finding]:
        times, pi = log.series(mtype, "PI")
        if pi.size < 2:
            return []
        changes = np.flatnonzero(np.diff(pi) != 0) + 1
        if changes.size == 0:
            return []
        t = float(times[changes[0]])
        flying = log.flying_mask(times)
        airborne = [
            int(i)
            for i in changes
            if mtype == PREFERRED_MSG
            and (flying is None or flying[i])
            and lean_error_before(log, float(times[i])) < LANE_LEAN_DEG  # a fall upsets every sensor
        ]
        errors = [_lane_errors(log, int(pi[i - 1]), int(pi[i]), float(times[i])) for i in airborne]
        height = [h for h, other in errors if h >= max(LANE_HEIGHT_MIN, LANE_HEIGHT_RATIO * other)]
        # EK3_ALT_SOURCE (before 4.1): 0 is the barometer.
        source = log.params.get("EK3_SRC1_POSZ", log.params.get("EK3_ALT_SOURCE", 0.0) + SRC_BARO)
        by_baro = len(height) == len(errors) >= LANE_SWITCHES and source == SRC_BARO
        if by_baro:
            switched = times[airborne]
            ts, source_set = log.series("XKFS", "SS", min(log.instances("XKFS"), default=None))
            tv, shake = log.series("VIBE", "VibeZ", min(log.instances("VIBE"), default=None))
            shaken = [
                shake[(tv > s - LANE_WINDOW_S) & (tv <= s)].max(initial=0.0) > CRIT_MS2 for s in switched
            ]
            # Not with a barometer for each core, on another source set, or while vibration upsets the vertical speed.
            by_baro = not (
                int(log.params.get("EK3_AFFINITY", 0)) & AFFINITY_BARO
                or (ts.size and np.interp(switched, ts, source_set).any())
                or any(shaken)
            )
        return [
            make_finding(
                self.id,
                Severity.WARN if by_baro else Severity.INFO,
                LANE_BARO_TITLE if by_baro else "EKF primary core changed (lane switch)",
                f"The primary EKF core changed {changes.size} time(s); first at t={t:.1f}s "
                f"(core {int(pi[changes[0] - 1])} -> {int(pi[changes[0]])}). The EKF switches lanes when the "
                "active core's sensors look worse than another's"
                + (
                    f". Each of the {len(height)} switches in flight came while the height error was what counted: in the 10 s "
                    f"before, its part of the core's error score (XKF4.SH squared) reached {min(height):.2f}-{max(height):.2f}, in "
                    f"the old core and the new one alike, and the GPS part at most {max(o for _, o in errors):.2f}. All cores "
                    "share the height source, the barometer, so its reading and not one IMU sets off the switches."
                    if by_baro
                    else " — look at what that IMU/sensor was doing then."
                ),
                recommendation="Check that the autopilot's case lets the static pressure in without letting the airflow or the "
                "propellers blow on the barometer: vent a sealed body, cover the sensor with open-cell foam. Compare BARO.Alt with "
                "GPS.Alt between hover and forward flight."
                if by_baro
                else None,
                time_start_s=float(times[airborne[0]]) if by_baro else t,
                time_end_s=float(times[changes[-1]]),
                message_types=[mtype],
                samples={"lane_switches": int(changes.size)}
                | ({"height_error_score": round(max(height), 2)} if by_baro else {}),
            )
        ]

    def _lane_jump(self, log: FlightLog, mtype: str) -> list[Finding]:
        """The new primary core held another attitude than the old one, so the estimate turned while the craft did not."""
        from ..timeline import hard_hits  # late: the timeline reads the checks

        if log.is_tailsitter:
            return []  # ATT changes its frame by 90 deg at every transition
        times, pi = log.series(mtype, "PI")
        t, (roll, pitch, des_r, des_p) = log.series_many("ATT", ["Roll", "Pitch", "DesRoll", "DesPitch"])
        tg, (gx, gy) = log.series_many("IMU", ["GyrX", "GyrY"], min(log.instances("IMU"), default=None))
        r, p = np.radians(roll), np.radians(pitch)
        down = np.array([-np.sin(p), np.cos(p) * np.sin(r), np.cos(p) * np.cos(r)])
        for i in np.flatnonzero(np.diff(pi) != 0) + 1 if pi.size > 1 else ():
            s = float(times[i])
            near = np.flatnonzero(np.abs(t - s) < LANE_JUMP_NEAR_S)
            if near.size < 2 or not log.was_armed_at(s):
                continue
            turned = np.degrees(
                np.arccos(np.clip((down[:, near[:-1]] * down[:, near[1:]]).sum(axis=0), -1, 1))
            )
            k = int(near[int(np.argmax(turned))])
            jump, start, end = float(turned.max()), float(t[k]), float(t[k + 1])
            spin = np.hypot(gx, gy)[(tg >= start - 0.1) & (tg <= end + 0.1)]
            if not spin.size or jump < LANE_JUMP_DEG or lean_error_before(log, start) >= LANE_LEAN_DEG:
                continue
            measured = float(np.degrees(spin.max())) * (end - start)
            if jump <= LANE_JUMP_OVER_GYRO * measured:
                continue
            after = (t > end + LANE_JUMP_AFTER_S[0]) & (t <= end + LANE_JUMP_AFTER_S[1])
            off = np.hypot(wrap_180(roll - des_r), pitch - des_p)[after]
            lost = (
                bool((off >= LANE_JUMP_DEG).any())
                or (log.meta.duration_s or 0.0) - end < LANE_JUMP_END_S
                or any(start <= h <= end + LANE_JUMP_END_S for h in hard_hits(log))
            )
            return [
                make_finding(
                    self.id,
                    Severity.CRITICAL if lost else Severity.WARN,
                    LANE_JUMP_TITLE,
                    f"At t={s:.1f}s the primary EKF core changed from {int(pi[i - 1])} to {int(pi[i])}, and within {end - start:.2f} s the attitude "
                    f"moved by {jump:.0f} deg (roll {roll[k]:.0f} to {roll[k + 1]:.0f}, pitch {pitch[k]:.0f} to {pitch[k + 1]:.0f}), while the gyros saw at "
                    f"most {measured:.0f} deg of rotation. The craft did not turn: the two cores disagreed on where down is, and one of them was "
                    "wrong. The autopilot steers the new estimate back to the demand, so if the new core is the wrong one the craft leans by "
                    "as much as the estimate is off." + ("" if lost else " This one flew on under control."),
                    recommendation="Find which core was wrong and what upset it: compare the cores' roll and pitch before the switch (XKF1, or "
                    "NKF1 and NKF6), and look at each IMU's vibration, clipping and gyros.",
                    time_start_s=start,
                    time_end_s=max(end, s),
                    message_types=[mtype, "ATT", "IMU"],
                    samples={"attitude_jump_deg": round(jump, 1), "gyro_turn_deg": round(measured, 1)},
                )
            ]
        return []

    def _external_nav_turned(self, log: FlightLog) -> list[Finding]:
        """The external position's north and east do not match the heading: a frame or calibration turned."""
        t_set, source_set = log.series("XKFS", "SS", 0)
        flown = log.flying_mask(t_set)
        used = set(source_set if flown is None else source_set[flown]) or {0}
        external = all(log.params.get(f"EK3_SRC{int(n) + 1}_POSXY") == SRC_EXTERNAL_NAV for n in used)
        if not external or not log.has_all("VISP", "ATT", "IMU"):
            return []
        t, (north, east) = log.series_many("VISP", ["PX", "PY"])
        good = np.isfinite(north) & np.isfinite(east)
        t, pos = t[good], north[good] + 1j * east[good]
        imus = log.instances("IMU")
        ti, (ax, ay, az) = log.series_many("IMU", ["AccX", "AccY", "AccZ"], imus[0] if imus else None)
        ta, (roll, pitch, yaw) = log.series_many("ATT", ["Roll", "Pitch", "Yaw"])
        if min(t.size, ti.size, ta.size) < 2:
            return []
        yaw = np.unwrap(np.radians(yaw))
        r, p, y = (
            np.interp(ti, ta, np.radians(roll)),
            np.interp(ti, ta, np.radians(pitch)),
            np.interp(ti, ta, yaw),
        )
        forward = np.cos(p) * ax + np.sin(p) * (np.sin(r) * ay + np.cos(r) * az)
        measured = (forward + 1j * (np.cos(r) * ay - np.sin(r) * az)) * np.exp(1j * y)
        w = 20  # grid samples in EXTNAV_SPAN_S
        dt = EXTNAV_SPAN_S / w
        grid = np.arange(max(t[0], ti[0]), min(t[-1], ti[-1]), dt)
        if grid.size <= 4 * w:
            return []
        at = np.interp(grid, t, pos)
        # A second difference over w samples is exactly the triangular average of the acceleration.
        moved = (at[2 * w :] - 2 * at[w:-w] + at[: -2 * w]) / EXTNAV_SPAN_S**2
        box = np.ones(w) / w
        felt = np.convolve(np.interp(grid, ti, measured), np.convolve(box, box), "same")[w:-w]
        grid = grid[w:-w]
        j = np.clip(np.searchsorted(t, grid), 1, t.size - 1)
        use = t[j] - t[j - 1] < EXTNAV_SPAN_S / 2
        flying = log.flying_mask(grid)
        if flying is not None:
            use &= flying
        if use.sum() * dt < EXTNAV_MIN_S:
            return []
        grid, moved, felt = grid[use], moved[use] - moved[use].mean(), felt[use] - felt[use].mean()
        size = float(np.linalg.norm(moved) * np.linalg.norm(felt))
        match = complex(np.vdot(felt, moved)) / size if size > 0 else 0j
        turn = float(np.degrees(np.angle(match)))
        if abs(match) < EXTNAV_MIN_CORR or abs(turn) <= EXTNAV_TURN_DEG:
            return []
        return [
            make_finding(
                self.id,
                Severity.CRITICAL,
                EXTNAV_TITLE,
                f"The external navigation position (VISP) moves {abs(turn):.0f} deg {'clockwise' if turn > 0 else 'anticlockwise'} "
                "from the direction the accelerometers and the heading (ATT) say the craft accelerates, through the "
                f"flight (match {abs(match):.2f} of 1 once turned). Its north and east are not those of the heading, so a "
                "correction for a position error pushes the craft sideways or away, and the EKF rejects the "
                "position whenever the two part too far.",
                recommendation=(
                    "Align the external frame with the heading: check the axes of the motion-capture calibration and of "
                    "the rigid body, the frame conversion in the bridge, and VISO_ORIENT. Then carry the craft north and "
                    "east by hand and check that VISP.PX and VISP.PY grow in turn before you fly in Loiter or land."
                ),
                time_start_s=float(grid[0]),
                time_end_s=float(grid[-1]),
                message_types=["VISP", "IMU", "ATT", "PARM"],
                samples={"turned_deg": round(turn), "match": round(abs(match), 2)},
            )
        ]

    def _spin_up_height_drift(self, log: FlightLog, mtype: str) -> list[Finding]:
        """Copter: the accelerometer's vertical reading shifts as the motors spin up, and no vertical velocity corrects it.

        EKF3 integrates the vertical acceleration into its vertical velocity (UpdateStrapdownEquationsNED);
        with EK3_SRCn_VELZ=0 only the slow height fusion pulls an accelerometer error back out.
        """
        if log.meta.vehicle_kind != "copter" or mtype != PREFERRED_MSG or not log.has_all("IMU", "ATT", "EV"):
            return []
        _, pi = log.series(mtype, "PI")
        core = int(pi[0]) if pi.size else 0
        t_vel, vd = log.series("XKF1", "VD", core)
        t_thr, throttle = log.series("CTUN", "ThO")
        t_set, source_set = log.series("XKFS", "SS", core)
        t_att, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
        if t_vel.size < 2 or t_att.size < 2:
            return []
        events = [(float(r["timestamp"]), r.get("Id")) for r in log.get("EV")]
        for armed, disarmed in log.armed_intervals():
            spin = next((t for t, i in events if i == EV_MOTORS_ON and armed - 0.5 <= t <= disarmed), None)
            lift = next(
                (t for t, i in events if i == EV_NOT_LANDED and spin is not None and spin < t <= disarmed),
                None,
            )
            if spin is None or lift is None:
                continue
            raised = t_thr[(t_thr > spin) & (t_thr <= lift) & (throttle > SPIN_IDLE_THROTTLE)]
            lift = min(lift, float(raised[0])) if raised.size else lift
            n = int(source_set[max(int(np.searchsorted(t_set, lift)) - 1, 0)]) + 1 if t_set.size else 1
            if lift - spin < SPIN_MIN_S or log.params.get(f"EK3_SRC{n}_VELZ") != 0:
                continue
            shifts = []
            for inst in log.instances("IMU"):
                t, (ax, ay, az) = log.series_many("IMU", ["AccX", "AccY", "AccZ"], inst)
                r, p = np.radians(np.interp(t, t_att, roll)), np.radians(np.interp(t, t_att, pitch))
                down = -np.sin(p) * ax + np.cos(p) * (np.sin(r) * ay + np.cos(r) * az)
                off = (t > max(armed, spin) - 5.0) & (t < spin - 0.1)
                on = (t > spin + 0.6) & (t < lift - 0.1)
                if min(off.sum(), on.sum()) >= 20:
                    shifts.append(float(down[on].mean() - down[off].mean()))
            climb = -float(np.interp(lift, t_vel, vd) - np.interp(spin, t_vel, vd))
            if not shifts:
                continue
            shift = min(shifts, key=abs)
            if abs(shift) < SPIN_SHIFT_MSS or abs(climb) < SPIN_CLIMB_MS or np.sign(climb) == np.sign(shift):
                continue
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    "EKF height drifts once the motors spin (accelerometer shift)",
                    f"As the motors spun up at t={spin:.1f}s the vertical accelerometer reading shifted by {shift:+.2f} "
                    f"m/s^2 on every IMU, and by takeoff at t={lift:.1f}s the EKF believed the craft, still on the "
                    f"ground, was moving {'up' if climb > 0 else 'down'} at {abs(climb):.2f} m/s. The EKF builds its "
                    f"vertical speed from the accelerometers and EK3_SRC{n}_VELZ is 0, so no vertical-velocity sensor "
                    "corrects it: the height estimate runs away from the real height after takeoff, and the "
                    "altitude controller follows it.",
                    recommendation="Reduce the vibration reaching the flight controller (soft mount, balanced propellers), "
                    f"since vibration is what shifts an accelerometer's average. Give the EKF a vertical velocity where one "
                    f"is available (EK3_SRC{n}_VELZ=3 with a good GPS outdoors), and compare the EKF height with the "
                    "barometer or rangefinder in a low hover before flying on.",
                    time_start_s=spin,
                    time_end_s=lift,
                    message_types=["IMU", "ATT", "XKF1", "EV", "PARM"],
                    samples={"accel_shift_ms2": round(shift, 3), "ekf_climb_on_ground_ms": round(climb, 2)},
                )
            ]
        return []


def _note_vibration_trigger(
    log: FlightLog, f: Finding, core: int, shaken: list[tuple[float, float, int]]
) -> None:
    """Record the first vibration trigger on this lane's IMU in a flight the rejection was in (consequences.py)."""
    t0, t1 = f.evidence.time_start_s, f.evidence.time_end_s
    for t, end, imu in shaken:
        if imu == lane_imu(log, core) and t0 is not None and t1 is not None and t0 <= end and t <= t1:
            f.evidence.samples.update({"vibration_trigger_s": round(t, 1), "imu": imu})
            return


# Copter's and Plane's EKF check count the compass only alongside velocity or position: the
# failsafe needs position over FS_EKF_THRESH with one other, or two counts (compass +
# velocity, or velocity over twice the threshold); compass alone never trips it
# (ekf_over_threshold, ArduCopter/ekf_check.cpp, ArduPlane/ekf_check.cpp, Copter-4.6.3).
FS_EKF_THRESH_DEFAULT = 0.8


# ERR subsystems of the EKF check: EKFCHECK (16) and FAILSAFE_EKFINAV (17), AP_Logger.h.
EKF_CHECK_SUBSYS = (16, 17)
EKF_CHECK_LAG_S = (
    3.0  # design choice: the firmware filters the ratios before it counts, so its verdict trails them
)


def _firmware_check(log: FlightLog, times: np.ndarray, cols: dict, primary: np.ndarray) -> float | None:
    """When the firmware's EKF check would first have acted (10 bad passes at 10 Hz, ekf_check.cpp), from the logged ratios."""
    thresh = float(log.params.get("FS_EKF_THRESH", FS_EKF_THRESH_DEFAULT) or FS_EKF_THRESH_DEFAULT)
    sm, sv, sp = (np.nan_to_num(cols[k][primary]) for k in ("SM", "SV", "SP"))
    n = (sm >= thresh).astype(int) + (sv >= thresh) + (sv >= 2.0 * thresh)
    over = ((sp >= thresh) & (n >= 1)) | (n >= 2)
    count = 0.0
    for t, bad, dt in zip(times[primary][1:], over[1:], np.diff(times[primary]), strict=True):
        count = max(count + (min(dt, 1.0) if bad else -dt), 0.0)
        if count >= CRIT_MIN_DURATION_S:
            return float(t)
    return None


def _velocity_away_on_ground(log: FlightLog) -> list[Finding]:
    """An EKF core that flies off at speed while the vehicle stands still, waiting to be armed."""
    if log.meta.vehicle_kind == "rover":
        return []
    mtype = (
        "NKF1"
        if log.has("NKF1") and (log.params.get("AHRS_EKF_TYPE") == 2 or not log.has("XKF1"))
        else "XKF1"
    )
    gps = min(log.instances("GPS"), default=None)
    tg, (speed, fix) = log.series_many("GPS", ["Spd", "Status"], gps)
    found: list[Finding] = []
    for armed_at, disarmed_at in log.armed_intervals():
        until = armed_at
        standing = (tg > until - RUNAWAY_WINDOW_S) & (tg <= until)
        if standing.sum() < 2:  # not recorded before arming: the first seconds after it, still on the ground
            until = armed_at + RUNAWAY_WINDOW_S
            standing = (tg > armed_at) & (tg <= until)
        if standing.sum() < 2 or fix[standing].min() < 3 or speed[standing].max() > RUNAWAY_STANDING_MS:
            continue
        away: dict[int, float] = {}
        for core in log.instances(mtype):
            t, (north, east) = log.series_many(mtype, ["VN", "VE"], core)
            window = (t > until - RUNAWAY_WINDOW_S) & (t <= until)
            if window.sum() >= 2 and (v := float(np.hypot(north, east)[window].min())) >= RUNAWAY_MS:
                away[core] = v
        if not away:
            continue
        ratios = PREFERRED_MSG if mtype == "XKF1" else FALLBACK_MSG
        tp, pi = log.series(ratios, "PI", min(log.instances(ratios), default=None))
        before = pi[(tp <= until) & np.isfinite(pi)]
        # Without the primary core's number the one in use is known to be away only when every core is.
        steered = int(before[-1]) in away if before.size else len(away) == len(log.instances(mtype))
        t = np.arange(armed_at, disarmed_at, 0.1)
        flying = log.flying_mask(t)
        flew = flying is not None and bool(flying.any())
        # Else the EKF may have switched to it: the first moment in flight on such a core, still that far off the GPS.
        on_it = np.zeros(tp.shape, bool)
        for core in away:
            t, (north, east) = log.series_many(mtype, ["VN", "VE"], core)
            off = np.interp(tp, t, np.hypot(north, east)) - np.interp(tp, tg, speed)
            on_it |= (pi == core) & (off >= RUNAWAY_MS)
        on_it &= (tp > until) & (tp <= disarmed_at)
        in_air = log.flying_mask(tp)
        on_it = on_it & in_air if in_air is not None else np.zeros(tp.shape, bool)
        taken = None if steered or not on_it.any() else float(tp[on_it][0])
        cores = ", ".join(f"core {c} at {v:.0f} m/s" for c, v in away.items())
        found.append(
            make_finding(
                "ekf",
                Severity.CRITICAL if (steered or taken is not None) and flew else Severity.WARN,
                RUNAWAY_TITLE,
                f"In the {RUNAWAY_WINDOW_S:.0f} s {'before' if until == armed_at else 'after'} arming at t={armed_at:.0f}s the vehicle stood still (GPS under "
                f"{RUNAWAY_STANDING_MS:.0f} m/s with a 3D fix), but the EKF had it moving: {cores} ({mtype}.VN, VE). "
                + (
                    "The core that was to fly it was among them. "
                    if steered
                    else f"The EKF switched to it, and the vehicle flew on it at t={taken:.1f}s. "
                    if taken is not None
                    else "The core in use is not known to be among them. "
                )
                + "A velocity that is not there makes every mode that holds a position lean against it as soon as the vehicle "
                "leaves the ground, and a switch to such a core throws the estimate. The EKF's own test ratios need not "
                "show it, and the vehicle could be armed.",
                recommendation="Do not fly on this estimate: reboot, let the EKF settle with the vehicle still, and compare the "
                "speed on the ground station with zero before arming. If it runs away again, look for a GPS with a wrong "
                "velocity or delay, and at each IMU's accelerometer calibration and temperature, and report the log to ArduPilot.",
                time_start_s=armed_at,
                message_types=[mtype, "GPS", ratios],
                samples={"max_velocity_ms": round(max(away.values()), 1), "cores_away": float(len(away))},
            )
        )
    # Once: a filter that has run off stays so for every arming. The one that was flown counts first.
    return sorted(found, key=lambda f: -f.severity.rank)[:1]


def _ekf_height(log: FlightLog, mtype: str, at: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Height (m, up) of the core the vehicle flew on at each moment, each core counted from its own value at ``at``.

    Two cores can lie apart by a constant; at a lane switch the firmware moves its height target by that (NavEKF3::updateLaneSwitchPosDownResetData).
    """
    states = "XKF1" if mtype == PREFERRED_MSG else "NKF1"
    cores = log.instances(states)
    t, first = log.series(states, "PD", min(cores, default=None))
    if not t.size:
        return t, first
    down = first - np.interp(at, t, first)
    tp, pi = log.series(mtype, "PI", min(log.instances(mtype), default=None))
    tp, pi = tp[np.isfinite(pi)], pi[np.isfinite(pi)]
    if len(cores) < 2 or not pi.size:
        return t, -down
    in_use = pi[np.clip(np.searchsorted(tp, t, side="right") - 1, 0, None)]
    for core in cores:
        tc, other = log.series(states, "PD", core)
        if tc.size:
            down = np.where(in_use == core, np.interp(t, tc, other - np.interp(at, tc, other)), down)
    return t, -down


def _height_away_on_ground(log: FlightLog, mtype: str) -> list[Finding]:
    """The EKF's height leaves the ground while the vehicle stands there disarmed."""
    arms = log.armed_intervals()
    t, height = _ekf_height(log, mtype)
    tb, baro = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    wait, waitb = (t < arms[0][0] - 0.5, tb < arms[0][0] - 0.5) if arms else (t < 0, tb < 0)
    if wait.sum() < 10 or waitb.sum() < 10:
        return []
    moved, seen = float(np.ptp(height[wait])), float(np.ptp(baro[waitb]))
    if moved < GROUND_HEIGHT_M or seen > moved / 4:
        return []
    text = (
        f"Before the vehicle armed at t={arms[0][0]:.0f}s it stood on the ground, but the EKF's height moved by {moved:.0f} m while the barometer "
        f"moved by {seen:.1f} m."
    )
    advice = (
        "Do not take off on this height: compare it with zero on the ground station before arming, and find what feeds the EKF a "
        "wrong height."
    )
    samples = {"ekf_height_moved_m": round(moved, 1), "baro_moved_m": round(seen, 1)}
    offset = log.params.get("RNGFND1_POS_Z", 0.0)
    clearance = log.param_name("RNGFND1_GNDCLR", "RNGFND1_GNDCLEAR")  # metres from 4.7 on, centimetres before
    in_cm = clearance in log.params and clearance == "RNGFND1_GNDCLEAR"
    clear = max(log.params.get(clearance, 0.1) / (100.0 if in_cm else 1.0), 0.05)
    tr, reads = log.series("RFND", "Dist", min(log.instances("RFND"), default=None))
    if log.params.get("EK3_SRC1_POSZ") == 2 and offset and (tr < arms[0][0]).any():
        read = float(np.median(reads[tr < arms[0][0]]))
        off = max(read, clear) + offset - clear  # the sum is never taken below the clearance
        if off >= RANGE_OFFSET_M:
            text += (
                f" The rangefinder is its height source (EK3_SRC1_POSZ 2). It read {read:.2f} m on the ground, and RNGFND1_POS_Z {offset:g} m is added "
                f"to that, but each time the EKF resets its height on the ground it expects {clear:.2f} m ({clearance}): every reset lifts the height by "
                f"the {off:.2f} m between them."
                + (
                    " Without a heading source (EK3_SRC1_YAW 0) it drops its position and resets its height again and again while it stands there disarmed."
                    if log.params.get("EK3_SRC1_YAW") == 0
                    else ""
                )
            )
            advice = (
                "Set RNGFND1_POS_Z to the real height of the sensor below the flight controller, in metres, and "
                f"{clearance} to what the sensor reads on the ground plus that height, in {'centimetres' if in_cm else 'metres'}. Then watch the height on the ground station stay at zero before arming."
            )
            if log.params.get("EK3_SRC1_YAW") == 0:
                advice += " Give the EKF a heading source (EK3_SRC1_YAW), or the resets go on."
            samples["rangefinder_offset_m"] = round(off, 2)
    return [
        make_finding(
            "ekf",
            Severity.WARN,
            GROUND_HEIGHT_TITLE,
            text,
            recommendation=advice,
            time_start_s=float(t[wait][0]),
            time_end_s=float(t[wait][-1]),
            message_types=["XKF1" if mtype == PREFERRED_MSG else "NKF1", "BARO"]
            + (["RFND"] if "rangefinder_offset_m" in samples else []),
            samples=samples,
        )
    ]


def _height_left_both(log: FlightLog, mtype: str) -> list[Finding]:
    """The EKF's height in flight stands apart from the barometer and the GPS altitude, which agree with each other."""
    ekf3 = mtype == PREFERRED_MSG
    if (ekf3 and log.params.get("EK3_SRC1_POSZ") == 2) or log.params.get(
        f"EK{3 if ekf3 else 2}_ALT_SOURCE"
    ) == 1:
        return []  # a rangefinder's height follows the terrain
    t, _ = _ekf_height(log, mtype)
    tb, baro = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    tg, (alt, fix) = log.series_many("GPS", ["Alt", "Status"], min(log.instances("GPS"), default=None))
    flying = log.flying_mask(t)
    if flying is None or min(t.size, tb.size, tg.size) < 10:
        return []
    b, g = np.interp(t, tb, baro), np.interp(t, tg, alt)
    fixed = np.interp(t, tg, (fix >= 3).astype(float)) >= 1.0
    worst: tuple[float, float, float, float, float] | None = None
    for a, z in log.armed_intervals():
        k = int(np.searchsorted(t, a))
        if k >= t.size or not fixed[k]:
            continue
        height = _ekf_height(log, mtype, float(t[k]))[1]
        off_b, off_g = height - (b - b[k]), height - (g - g[k])
        off = np.where(np.sign(off_b) == np.sign(off_g), np.minimum(np.abs(off_b), np.abs(off_g)), 0.0)
        off = np.where(np.abs(off_b - off_g) <= off / 2, off, 0.0)
        off = np.where(flying & fixed & (t >= a) & (t <= z), off, 0.0)
        for run in intervals_above(t, off, LEFT_BOTH_M, min_duration_s=LEFT_BOTH_S):
            if lean_error_before(log, run.start_s) >= LANE_LEAN_DEG:
                continue  # a fall upsets every sensor
            if worst is None or run.peak > worst[2]:
                k_top = int(np.argmax(np.where((t >= run.start_s) & (t <= run.end_s), off, 0.0)))
                worst = run.start_s, run.end_s, run.peak, float(off_b[k_top]), float(off_g[k_top])
    if worst is None:
        return []
    start, end, peak, by_baro, by_gps = worst
    return [
        make_finding(
            "ekf",
            Severity.WARN if peak >= LEFT_BOTH_WARN_M else Severity.INFO,
            LEFT_BOTH_TITLE,
            f"For {end - start:.0f} s from t={start:.1f}s the height the vehicle flies on was away from both other heights, up to {abs(by_baro):.1f} m "
            f"{'above' if by_baro > 0 else 'below'} the barometer and {abs(by_gps):.1f} m {'above' if by_gps > 0 else 'below'} the GPS altitude (all counted "
            f"from the arming), while those two agreed. A mode that holds the height then lets the craft {'sink' if by_baro > 0 else 'climb'} by as much.",
            recommendation="Look at the vibration, the clipping and the calibration of the accelerometers first: the EKF carries its height with them "
            "between the readings of the height sensor. Then check which height source it is set to.",
            time_start_s=start,
            time_end_s=end,
            message_types=["XKF1" if mtype == PREFERRED_MSG else "NKF1", "BARO", "GPS"],
            samples={"off_barometer_m": round(by_baro, 1), "off_gps_m": round(by_gps, 1)},
        )
    ]


def _heading_turned(log: FlightLog) -> list[Finding]:
    """The EKF threw the compass heading away in flight and turned to the direction the GPS sees the vehicle move."""
    p = log.params
    if log.param("COMPASS_ENABLE") == 0 or (
        "COMPASS_USE" in p and not any(p.get(k) for k in ("COMPASS_USE", "COMPASS_USE2", "COMPASS_USE3"))
    ):
        return []  # without a compass this is how the heading is found
    if p.get("EK3_SRC1_YAW", 1) not in (1, 3) or p.get("EK3_MAG_CAL") == 5:
        return []  # the heading came from a GPS pair, the GPS track or an external sensor
    t, (yaw, pitch) = log.series_many("ATT", ["Yaw", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 2:
        return []
    step = np.append(0.0, wrap_180(np.diff(yaw)))
    step[~flying | (np.abs(pitch) > 60.0)] = 0.0
    for rec in log.get("MSG"):
        if "timestamp" not in rec or not YAW_TO_GPS_RE.search(str(rec.get("Message"))):
            continue
        near = np.where(np.abs(t - float(rec["timestamp"])) <= TURNED_NEAR_S, np.abs(step), 0.0)
        k = int(np.argmax(near))
        if near[k] < TURNED_DEG:
            continue
        return [
            make_finding(
                "ekf",
                Severity.INFO,
                f"EKF turned its heading by {near[k]:.0f} deg in flight",
                f'At t={t[k]:.1f}s the EKF gave up the heading it had from the compass and took the one the GPS track shows ("{rec["Message"]}"): the '
                f"heading went from {yaw[k - 1]:.0f} to {yaw[k]:.0f} deg between two records. One of the two was wrong by that much, most often the "
                "compass: then the vehicle flew with a wrong heading up to this moment.",
                recommendation="Find out why the compass was that far off before the next flight: its orientation, its calibration, and "
                "magnets, steel or power wires near it.",
                time_start_s=float(t[k]),
                message_types=["MSG", "ATT"],
                samples={"heading_step_deg": round(float(near[k]))},
            )
        ]
    return []


def _heading_lost_without_compass(log: FlightLog) -> list[Finding]:
    """A plane without a compass whose heading said that it flew backwards."""
    why = no_compass_why(log)
    measured = (
        log.params.get("EK3_SRC1_YAW") in (2, 3, 6) or log.params.get("EK3_MAG_CAL") == 5
    )  # by a GPS pair or outside
    if log.meta.vehicle_kind != "plane" or why is None or measured:
        return []
    t, (speed, course, fix) = log.series_many(
        "GPS", ["Spd", "GCrs", "Status"], min(log.instances("GPS"), default=None)
    )
    ta, yaw = log.series("ATT", "Yaw")
    flying = log.flying_mask(t)
    if flying is None or t.size < 2 or not ta.size:
        return []
    heading = yaw[np.clip(np.searchsorted(ta, t), 0, ta.size - 1)]
    fast = flying & (fix >= FIX_3D) & (speed > BACKWARDS_MS) & ~vtol_motors_on(log, t)
    off = np.where(fast, np.abs(wrap_180(heading - course)), 0.0)
    runs = [(a, held) for a, held in runs_above(t, off, BACKWARDS_DEG) if held >= BACKWARDS_S]
    if not runs:
        return []
    first, last = runs[0][0], sum(runs[-1])
    worst_at, longest = max(runs, key=lambda r: r[1])
    typical = float(np.median(off[off > BACKWARDS_DEG]))
    turned = any(
        YAW_TO_GPS_RE.search(str(r.get("Message")))
        and abs(float(r.get("timestamp", -9.0)) - first) <= TURNED_NEAR_S
        for r in log.get("MSG")
    )
    return [
        make_finding(
            "ekf",
            Severity.WARN,
            f"{HEADING_TITLE} {typical:.0f} deg wrong in flight: no compass",
            f"The plane moved over the ground at more than {BACKWARDS_MS:.0f} m/s, more than {BACKWARDS_DEG:.0f} deg away from where its heading "
            f"(ATT.Yaw) pointed, {len(runs)} time(s) for {BACKWARDS_S:.0f} s or more between t={first:.0f}s and t={last:.0f}s, the longest for "
            f"{longest:.0f} s from t={worst_at:.0f}s. A plane does not fly backwards, so the heading was wrong and the GPS course right. It flies "
            f"without a compass: {why}. Then the EKF carries the heading on with the gyros and corrects it only from the motion the GPS sees. "
            + (
                "Right then the EKF had set its heading anew from that motion (MSG 'yaw aligned'), and it came out wrong"
                if turned
                else "On a long straight leg that motion says little about the heading, so it drifts"
            )
            + "; the EKF then rejects the GPS, and RTL and Auto steer the wrong way.",
            recommendation="Fit and calibrate a compass, and update the firmware. Until then fly turns between long straight legs, and take over in "
            "FBWA or Manual when the plane steers away from its course: these need no heading.",
            time_start_s=first,
            time_end_s=last,
            message_types=["ATT", "GPS"],
            samples={
                "heading_error_deg": round(typical),
                "off_from_s": round(first, 1),
                "off_to_s": round(last, 1),
                "longest_s": round(longest, 1),
            },
        )
    ]


def _yaw_late(log: FlightLog, mtype: str) -> list[Finding]:
    """Plane: the EKF had no yaw, and so no position, for the first minutes of the flight."""
    if log.meta.vehicle_kind != "plane":
        return []
    t = np.arange(0.0, log.meta.duration_s or 0.0, 0.2)
    flying = log.flying_mask(t)
    said = [
        (float(r["timestamp"]), m)
        for r in log.get("MSG")
        if "timestamp" in r and YAW_ALIGNED_RE.search(m := str(r.get("Message")))
    ]
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    if flying is None or not tg.size or not said or not YAW_FROM_GPS_RE.search(min(said)[1]):
        return []
    moving = t[flying & (np.interp(t, tg, speed) > YAW_MOTION_MS)]
    if not moving.size:
        return []
    off, (aligned, how) = float(moving[0]), min(said)
    ts, status = log.series(mtype, "SS", min(log.instances(mtype), default=None))
    waiting = (ts > off) & (ts < aligned) & np.isfinite(status)
    if (
        aligned - off <= YAW_LATE_S
        or not waiting.any()
        or (status[waiting].astype(int) & SS_HORIZ_POS_ABS).any()
    ):
        return []
    p = log.params
    no_compass = no_compass_why(log)
    switch = log.param_name("COMPASS_ENABLE")
    ta, sacc = log.series("GPA", "SAcc", min(log.instances("GPA"), default=None))
    rated = sacc[(ta > off) & (ta < aligned)]
    poor = float(np.median(rated)) if rated.size and YAW_FROM_GSF in how else 0.0
    return [
        make_finding(
            "ekf",
            Severity.WARN,
            f"{YAW_LATE_TITLE} {aligned - off:.0f} s into the flight",
            f"The plane first flew faster than {YAW_MOTION_MS:.0f} m/s over the ground at t={off:.0f}s, and the first EKF core reported "
            f"a yaw alignment at t={aligned:.0f}s. Until then the EKF gave no "
            f"position ({mtype}.SS), so the plane flew on DCM, whose attitude and position are much coarser."
            + (
                " No compass is in use, so the yaw had to come from the motion the GPS sees."
                if no_compass
                else ""
            )
            + (
                f" The GPS rated its own speed good to only {poor:.1f} m/s in that time (median of GPA.SAcc); the estimator that "
                f"finds the yaw from the motion starts only under {GPS_ALIGN_SACC:.0f} m/s."
                if poor > GPS_ALIGN_SACC
                else ""
            ),
            recommendation=(
                f"Fit and calibrate a compass ({switch} 1, COMPASS_USE 1), or fly without one on purpose with EK3_SRC1_YAW 8 (GSF). "
                if no_compass and "EK3_SRC1_YAW" in p
                else f"Fit and calibrate a compass ({switch} 1, COMPASS_USE 1). "
                if no_compass
                else "Check the compass and its calibration. "
            )
            + (
                "Give the GPS a clear view of the sky away from the video transmitter and wait until its accuracy is within a metre per second. "
                if poor > GPS_ALIGN_SACC
                else ""
            )
            + "After takeoff stay close and fly a turn or two until the ground station shows that the EKF uses the GPS; only then go far or "
            "switch to a mode that navigates.",
            time_start_s=off,
            time_end_s=aligned,
            message_types=["MSG", mtype],
            samples={"yaw_delay_s": round(aligned - off, 0)}
            | ({"median_sacc_ms": round(poor, 2)} if poor else {}),
        )
    ]


def _note_baro_step(log: FlightLog, f: Finding, core: int) -> None:
    """Say so when the barometer stepped by itself as the rejection of its height was at its worst."""
    jumped = _baro_step(log, f.evidence.samples["peak_at_s"], core)
    if jumped is None:
        return
    at, moved, climbed = jumped
    f.explanation += (
        f" The barometer altitude (BARO.Alt) moved {moved:+.0f} m within {BARO_STEP_S:g} s from t={at:.1f}s, where the EKF's climb rate "
        f"makes that {climbed:+.0f} m: the pressure at the barometer changed, not the height."
    )
    f.recommendation = (
        "Look at the barometer: the air that hits it as the craft turns or speeds up, light, or a loose or failing sensor. Cover it with "
        "open-cell foam and close the body around it. " + (f.recommendation or "")
    )
    f.evidence.samples["barometer_step_m"] = round(moved, 1)


def _baro_step(log: FlightLog, t: float, core: int | None) -> tuple[float, float, float] | None:
    """(when, how far the barometer moved, how far the EKF climbed) for a barometer step around ``t`` that no flight explains."""
    first = min(log.instances("BARO"), default=None)
    tb, alt = log.series("BARO", "Alt", first)
    for name in ("XKF1", "NKF1"):
        if log.has(name):
            break
    else:
        return None
    tv, down = log.series(name, "VD", core)
    source = log.param("EK3_SRC1_POSZ")
    if tb.size < 3 or tv.size < 3 or (source is not None and source != 1):
        return None
    climbed = np.concatenate(([0.0], np.cumsum(-(down[1:] + down[:-1]) / 2 * np.diff(tv))))
    best: tuple[float, float, float] | None = None
    for a in np.flatnonzero(np.abs(tb - t) <= BARO_STEP_NEAR_S):
        before, b = alt[max(a - 1, 0) : a + 1], int(np.searchsorted(tb, tb[a] + BARO_STEP_S + 1e-3)) - 1
        after = alt[b : b + 2]
        if b <= a or np.ptp(before) > BARO_STEP_M / 2 or np.ptp(after) > BARO_STEP_M / 2:
            continue  # one wild sample is no step
        moved = float(np.median(after) - np.median(before))
        rose = float(np.diff(np.interp([tb[a], tb[b]], tv, climbed))[0])
        if abs(moved) >= max(BARO_STEP_M, BARO_STEP_OVER * abs(rose)):
            if best is None or abs(moved - rose) > abs(best[1] - best[2]):
                best = float(tb[a]), moved, rose
    return best


def _height_away(log: FlightLog, mtype: str) -> list[Finding]:
    """Cores whose height left the barometer's in flight while another core stayed with it."""
    if int(log.params.get("EK3_AFFINITY", 0)) & AFFINITY_BARO:
        return []  # each core has its own barometer, which can be what differs
    innovations, prefix = ("XKF3", "EK3") if mtype == PREFERRED_MSG else ("NKF3", "EK2")
    source = log.params.get("EK3_SRC1_POSZ") if prefix == "EK3" else None
    if source is None:  # before 4.1, and EKF2: 0 is the barometer
        source = log.params.get(f"{prefix}_ALT_SOURCE", 0.0) + SRC_BARO
    if source != SRC_BARO or log.series("XKFS", "SS", min(log.instances("XKFS"), default=None))[1].any():
        return []  # xK_ALT_M_NSE is the noise of the barometer
    series = {c: log.series(innovations, "IPD", c) for c in log.instances(innovations)}
    noise = log.params.get(f"{prefix}_ALT_M_NSE", HEIGHT_NOISE_M)
    limit = noise * log.params.get(f"{prefix}_HGT_I_GATE", HEIGHT_GATE) / 100.0
    tp, pi = log.series(mtype, "PI", min(log.instances(mtype), default=None))
    findings = []
    for core, (t, away) in series.items():
        others = [np.interp(t, *s) for c, s in series.items() if c != core and s[0].size]
        flying = log.flying_mask(t)
        airborne = np.ones(t.size, bool) if flying is None else flying
        runs = [
            r
            for r in intervals_above(t, np.where(airborne, np.abs(away), 0.0), limit, HEIGHT_AWAY_S)
            if any(np.sqrt(np.mean(o[np.abs(t - r.start_s) <= HEIGHT_AWAY_S] ** 2)) < noise for o in others)
            and lean_error_before(log, r.start_s) < LANE_LEAN_DEG  # a fall upsets every sensor
        ]
        if not runs:
            continue
        flown = tp.size and any(
            longest_run_above(tp[in_run], (pi[in_run] == core).astype(float), 0.5) >= HEIGHT_AWAY_S
            for in_run in ((tp >= r.start_s) & (tp <= r.end_s) for r in runs)
        )
        worst = max(runs, key=lambda r: r.peak)
        low = away[(t >= worst.start_s) & (t <= worst.end_s)][0] > 0  # IPD: predicted less measured, down
        imu = lane_imu(log, core)
        findings.append(
            make_finding(
                "ekf",
                Severity.WARN if flown else Severity.INFO,
                f"{HEIGHT_AWAY_TITLE} (core {core})",
                f"The height of EKF core {core} was {'at least ' if worst.peak > IPD_FULL_M else ''}{worst.peak:.0f} m "
                f"{'below' if low else 'above'} what the barometer measured at the worst ({innovations}.IPD), and outside the filter's gate of {limit:.0f} m for "
                f"{max(r.duration_s for r in runs):.0f} s without a break. Another core still agreed with the same measurement as it "
                f"began (within {noise:.0f} m), so this core went its own way: it integrates the accelerometer of IMU{imu}. "
                + (
                    "The autopilot flew on this core: in a mode that holds the height the craft "
                    + ("climbs" if low else "sinks")
                    + " to make up for it while it believes it holds."
                    if flown
                    else "It was a standby core then: the autopilot flew on another core's height."
                ),
                recommendation=f"Look at the vibration, clipping and calibration of IMU{imu} first. Before the next flight compare the "
                f"cores on the ground: {innovations}.IPD of each has to stay near zero. If this one drifts away again with a quiet "
                "IMU, update the firmware; if it still does, the IMU is suspect.",
                time_start_s=runs[0].start_s,
                time_end_s=runs[-1].end_s,
                message_types=[innovations, mtype],
                samples={
                    "ekf_core": core,
                    "imu": imu,
                    "height_error_m": round(worst.peak, 1),
                    "gate_m": round(limit, 1),
                },
            )
        )
    return findings


def ekf_check_acted(log: FlightLog) -> list[float]:
    """When the firmware's EKF check or EKF failsafe reported a fault while the vehicle was armed."""
    acted = [
        float(r["timestamp"])
        for r in log.get("ERR")
        if r.get("Subsys") in EKF_CHECK_SUBSYS and r.get("ECode") and "timestamp" in r
    ]
    return [t for t in acted if any(a <= t <= b for a, b in log.armed_intervals())]


def _flown_on(
    log: FlightLog, f: Finding, times: np.ndarray, cols: dict, primary: np.ndarray, field: str
) -> None:
    """Record how long the vehicle stayed in the air after the last lasting rejection, unless the firmware's EKF
    check acted (consequences.py decides what that means)."""
    if not all(np.isfinite(cols[k]).any() for k in ("SM", "SV", "SP")):
        return  # the firmware's verdict cannot be worked out
    # longest_run_above counts up to the next sample (10 Hz), an interval ends at its last one.
    shortest = CRIT_MIN_DURATION_S - 0.1
    runs = intervals_above(times[primary], cols[field][primary], CRIT_RATIO, min_duration_s=shortest)
    if not runs or _firmware_check(log, times, cols, primary) is not None:
        return
    acted = ekf_check_acted(log)
    left = []
    for run in runs:
        if any(run.start_s <= t <= run.end_s + EKF_CHECK_LAG_S for t in acted):
            return
        left.append(flown_after(log, run.end_s))
    f.evidence.samples.update(
        {
            "rejected_from_s": round(runs[0].start_s, 1),
            "rejected_until_s": round(runs[-1].end_s, 1),
            "flown_on_s": round(min(left), 1),
        }
    )


def _had_gps_fix(log: FlightLog) -> bool | None:
    """Whether a receiver gave the EKF a position in flight; None without GPS records."""
    best = []
    receivers: list[int | None] = [*log.instances("GPS")]
    for inst in receivers or [None]:
        t, status = log.series("GPS", "Status", inst)
        flying = log.flying_mask(t)
        best += [float(x) for x in (status if flying is None else status[flying])]
    return max(best) >= FIX_3D if best else None


def _compass_alone(log: FlightLog, f: Finding, times: np.ndarray, cols: dict, primary: np.ndarray) -> None:
    """CRITICAL -> WARN when the firmware's own EKF check would not have acted on the rejection."""
    thresh = float(log.params.get("FS_EKF_THRESH", FS_EKF_THRESH_DEFAULT) or FS_EKF_THRESH_DEFAULT)
    if not (np.isfinite(cols["SV"]).any() and np.isfinite(cols["SP"]).any()):
        return
    sm, sv, sp = (np.nan_to_num(cols[k][primary]) for k in ("SM", "SV", "SP"))
    over = (sm >= thresh) & ((sv >= thresh) | (sp >= thresh))  # the compass counts as one of the two
    held = longest_run_above(times[primary], over.astype(float), 0.5)
    # ekf_check.cpp counts up on a bad pass and down on a good one, at 10 Hz, and acts at 10.
    count = 0.0
    for bad, dt in zip(over[1:], np.diff(times[primary]), strict=True):
        count = max(count + (min(dt, 1.0) if bad else -dt), 0.0)
        if count >= CRIT_MIN_DURATION_S:
            return
    f.severity = Severity.WARN
    # Plane before 4.1 has neither the parameter nor an EKF check (no ArduPlane/ekf_check.cpp).
    checked = "FS_EKF_THRESH" in log.params or log.meta.vehicle_kind != "plane"
    limit = f"{'FS_EKF_THRESH ' if checked else ''}{thresh:.2f}"
    stayed = (
        f"passed {limit} with it for only {held:.1f} s" if over.any() else f"never passed {limit} with it"
    )
    from .limits import _on_optical_flow  # late: limits reads the parameter catalogue

    fixed = _had_gps_fix(log)
    went_on = (
        "the EKF went on without it (it navigates by optical flow here)"
        if _on_optical_flow(log, f.evidence.time_start_s or 0.0)
        else "navigation carried on from GPS and the IMU"
        if fixed
        else "the EKF went on without it" + (" (no GPS fix either)" if fixed is False else "")
    )
    f.explanation += (
        f" Velocity and position {stayed}, "
        + (
            "and the firmware's EKF check never acts on the compass alone nor in under "
            f"{CRIT_MIN_DURATION_S:.0f} s, "
            if checked
            else ""
        )
        + (
            f"but it did act at {acted[0]:.1f} s (ERR): see what else was rejected then."
            if (acted := ekf_check_acted(log))
            else f"so {went_on}: a compass problem to fix, not an estimator failure."
        )
    )


# Changing the EKF source set resets the position to the new source but not the velocity
# (posxy_source_reset -> ResetPositionNE, NavEKF3_core::SelectVelPosFusion, Copter-4.6.3), so a velocity
# rejection that starts right there measures how far the two sources disagreed. Design choice: "right there" is
# within 1 s; the three rejections of forum log 144361 start 0.1 to 0.3 s after the switch.
SOURCE_SWITCH_S = 1.0
SOURCE_SWITCH_TITLE = "EKF source switch between velocities that disagree"


def _source_switch(
    log: FlightLog, f: Finding, core: int | None, t: np.ndarray, sv: np.ndarray
) -> list[Finding]:
    """The source-set changes behind a velocity CRITICAL, when every lasting rejection starts at one."""
    t_set, source_set = log.series("XKFS", "SS", core)
    at = np.flatnonzero(np.diff(source_set)) + 1
    runs = intervals_above(t, sv, CRIT_RATIO, min_duration_s=CRIT_MIN_DURATION_S)
    behind = [at[(t_set[at] <= r.start_s) & (t_set[at] >= r.start_s - SOURCE_SWITCH_S)] for r in runs]
    if not behind or any(b.size == 0 for b in behind):
        return []
    first = behind[0][-1]
    when = float(t_set[first])
    old, new = int(source_set[first - 1]) + 1, int(source_set[first]) + 1
    f.explained_by.append(SOURCE_SWITCH_TITLE)
    f.explanation += (
        f" Every rejection of {CRIT_MIN_DURATION_S:.0f} s or more began within {SOURCE_SWITCH_S:.0f} s of a change of "
        "EKF source set (see that finding): it is the jump from one velocity source to the other."
    )
    return [
        make_finding(
            EKFCheck.id,
            Severity.WARN,
            SOURCE_SWITCH_TITLE,
            f"At t={when:.1f}s the EKF went from source set {old} to {new} (XKFS.SS) and at once began to reject the "
            f"new velocity: set {old} (EK3_SRC{old}_VELXY={log.params.get(f'EK3_SRC{old}_VELXY', 0):.0f}) and set {new} "
            f"(EK3_SRC{new}_VELXY={log.params.get(f'EK3_SRC{new}_VELXY', 0):.0f}) disagreed about how fast the craft was "
            "moving. A switch resets the position to the new source but not the velocity, so until the EKF gives in, "
            "the position controller flies on the old one.",
            recommendation="Find out which source was wrong before you switch in flight again: compare XKF1.VN and VE "
            "with GPS.Spd and the external navigation's own velocity (VISV) just before the switch.",
            time_start_s=when,
            time_end_s=float(t_set[behind[-1][-1]]),
            message_types=["XKFS", "XKF4", "PARM"],
            samples={"source_set_from": old, "source_set_to": new, "switches": len(runs)},
        )
    ]
