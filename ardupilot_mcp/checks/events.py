# SPDX-License-Identifier: AGPL-3.0-only
"""Errors, failsafes & mode/event timeline check.

Reconstructs the safety-relevant event narrative of a flight from three
DataFlash message families:

* ``ERR``  — subsystem errors and failsafes (fields ``Subsys``, ``ECode``). A
  non-zero ``ECode`` is an error *onset*; ``ECode == 0`` is that error
  *clearing*. Each onset becomes one finding, CRITICAL when the subsystem is in
  :data:`CRITICAL_ERR_SUBSYSTEMS` (battery/GPS/EKF/crash failsafes, etc.),
  otherwise WARN.
* ``MODE`` — flight-mode changes (fields ``Mode`` name / ``ModeNum``).
  Summarised as a single INFO timeline with consecutive duplicates collapsed.
* ``EV``   — discrete events (field ``Id``). Summarised as a single INFO note
  counting the key lifecycle events (ARMED / AUTO_ARMED / DISARMED / LAND).

This check always runs (``requires`` is empty) and guards each message type
individually, so it contributes whatever subset of the timeline is present and
returns ``[]`` when the log carries none of ERR/MODE/EV.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from ..ardupilot_meta import (
    ARM_METHOD_AUXSWITCH,
    ARM_METHOD_CRASH,
    ARM_METHOD_MAVLINK,
    ARM_METHODS,
    ARM_METHODS_COMMANDED,
    ARM_METHODS_GROUND_OR_CRASH,
    AUX_POSITIONS,
    AUX_SWITCH_PWM_HIGH,
    AUX_SWITCH_PWM_LOW,
    AUXF_SOURCE_MISSION,
    AUXF_SOURCES,
    CMD_ARM_DISARM,
    CMD_MOTOR_TEST,
    COPTER_MODES,
    CRITICAL_ERR_SUBSYSTEMS,
    DISARMING_AUX,
    ERR_EKF_PRIMARY,
    ERR_FLIGHT_MODE,
    FLIGHT_AUX_FUNCTIONS,
    FLIGHT_MAV_COMMANDS,
    FORCE_DISARM,
    MODE_REASON_AUX,
    MODE_REASON_GCS,
    MODE_REASON_PILOT,
    MODE_REASONS,
    PLANE_MODES,
    RC_OPTIONS_ALLOW_SWITCH_REV,
    RC_PWM_INVALID_HIGH,
    RC_PWM_INVALID_LOW_BEFORE_4_3,
    ROVER_MODES,
    err_code_name,
    err_subsystem_name,
    ev_name,
    mav_command_name,
    mode_name,
    stick_arm_switch,
)
from ..flight_log import FLEW_M, FlightLog
from ..model import Finding, Severity
from .attitude import COPTER_AUTOTUNE, GRAVITY_MSS, never_left
from .base import Check, register_check
from .calibration import _STICKS, STICK_DZ_DEFAULT
from .firmware import (
    LEVEL_CRASH_ADVICE,
    LEVEL_CRASH_TXT,
    ekf_settled_on_ground,
    level_at_the_crash_check,
    low_battery_failsafe,
    settled_note,
    vtol_climbed,
)
from .gps import _seconds, gps_glitch_note, gps_switched_off, why_no_position
from .position_setup import no_position_setup
from .rcin import (
    arm_switch_glitch,
    continued_auto,
    failsafe_took_no_action,
    idled_by_the_stick,
    radio_failsafe_on_ground,
    radio_failsafe_recovered,
    radio_kept_disarmed,
)
from .thrust_loss import H_RSC_RUNUP_DEFAULT_S
from .util import make_finding, wrap_180
from .vibration import trigger_note

# LogErrorSubsystem::FAILSAFE_VIBE (AP_Logger.h): the vibration compensation switching on.
ERR_FAILSAFE_VIBE = 29
ERR_FAILSAFE_RADIO = 5
ERR_GPS_GLITCH = (11, 2)  # (Subsys, ECode), AP_Logger.h
ERR_EKF = (16, 17)  # EKFCHECK, FAILSAFE_EKFINAV
ERR_CPU = 19
# Design choice: a refusal this shortly before an arming by force is what the force option overrode. In the six forum logs that have one
# the last came 1.3 to 3.7 s before.
REFUSED_BEFORE_S = 5.0
ERR_FAILSAFE_BATT = 6
ERR_FAILSAFE_FENCE = 9
ERR_THRUST_LOSS = 25
ERR_CRASH_CHECK = 12
EV_DISARMED = 11
EV_PARACHUTE_RELEASED = 51
CRASH_LEAN_DEG = 30.0  # PARACHUTE_CHECK_ANGLE_DEVIATION_DEG (ArduCopter/crash_check.cpp)
ARM_METHOD_RUDDER = 0  # AP_Arming::Method::RUDDER
ARM_METHOD_UNKNOWN = 100  # AP_Arming::Method::UNKNOWN (AP_Arming.h)

# EV names that mark the key lifecycle of a flight (decoded via ev_name).
# Verified against ArduPilot's LogEvent enum (AP_Logger.h, Copter-4.5.7): there is
# no TAKEOFF event id, so it is intentionally not listed here.
KEY_EVENT_NAMES = {
    "ARMED",
    "DISARMED",
    "AUTO_ARMED",
    "LAND_COMPLETE",
    "LAND_COMPLETE_MAYBE",
}


# The flight state is read this long before the disarm record, since landing and the
# disarm can be written in the same instant (design choice).
INFLIGHT_LOOKBACK_S = 0.3
# A land event (EV LAND_COMPLETE_MAYBE / LAND_COMPLETE) this long before a disarm puts the
# disarm on the ground (design choice; the land detector settles within about a second).
LAND_EVENT_WINDOW_S = 5.0
# Design choice: a vehicle whose barometric height moved by less than STOOD_ALT_M from STOOD_BEFORE_S before its motors
# stopped to STOOD_AFTER_S after, under DISARM_MIN_HEIGHT_M, stood on the ground, whatever the land detector says; a fall covers 4 m in the first second.
STOOD_BEFORE_S, STOOD_AFTER_S, STOOD_ALT_M = 3.0, 3.0, 0.7
# An accelerometer reads 9.8 m/s/s on the ground and next to nothing in a fall, so a vehicle whose motors stopped in the air reads
# little for a moment, from half a metre up for 0.3 s. Design choice: FELL_ACC as the mean over FELL_MEAN_S within FELL_WITHIN_S.
# Of 138 disarms in 108 of 783 forum logs that the land detector had not cleared, the 9 that dropped a hovering vehicle read 0.3
# to 2.7. Not every fall shows there: three planes on their wings read 4.7 to 9.0 and 75604_0, 6 m up, 10.1. So
# the barometer (STOOD_DROP_M) and the GPS speed (STOOD_SPEED_MS) must not say that it moved either.
FELL_ACC, FELL_MEAN_S, FELL_WITHIN_S, FELL_MIN_SAMPLES = 7.0, 0.12, 1.0, 10
STOOD_DROP_M, STOOD_SPEED_MS = 2.0, 2.0
# Design choice: a copter that carries its full weight again and keeps still from the moment a fall of FLEW_M would have ended until
# SET_DOWN_S after its motors stopped was set down, whatever the propeller wash does to the barometer meanwhile. Of 79 disarms
# in 1200 forum logs that the land detector had not cleared, 27 did; none of the falls did (75604_0 swings between 5 and 14 m/s/s).
SET_DOWN_S, SET_DOWN_ACC = 2.0, 2 * GRAVITY_MSS - FELL_ACC
# Design choice: a helicopter whose sink stays under this over every second after its interlock went off autorotated.
GLIDE_MS = 12.0
# Design choice: a commanded disarm brought the vehicle down when it was this high above the place it armed at,
# its lean error had stayed under ArduCopter's 15 deg "controlled" limit (THRUST_LOSS_CHECK_ANGLE_DEVIATION_CD)
# for CONTROLLED_S, and it then fell DISARM_FALL_M (or the log ends before DISARM_FALL_S is over).
DISARM_MIN_HEIGHT_M, CONTROLLED_LEAN_DEG, CONTROLLED_S = 10.0, 15.0, 2.0
DISARM_FALL_M, DISARM_FALL_S = 5.0, 3.0
# Design choice: a copter was no longer under control when it had sunk 3 m/s over the last second (past the 1.5 and
# 2.5 m/s defaults of WPNAV_SPEED_DN and PILOT_SPEED_UP) or turned half a circle more than asked within CONTROLLED_S.
SINK_MS, SINK_WINDOW_S, SPUN_DEG = 3.0, 1.0, 180.0
# GCS_MAVLINK::handle_command_component_arm_disarm: MAV_CMD_COMPONENT_ARM_DISARM (400) with P1 0 disarms; P2 21196 forces it
# past the test that the vehicle has landed. MAVC is written with the command's result (Res 0: done).
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/GCS_MAVLink/GCS_Common.cpp
RESULT_ACCEPTED = 0
# MAV_CMD_NAV_TAKEOFF, and the MAV_RESULTs denied and failed. Mode::do_user_takeoff (ArduCopter/takeoff.cpp, 4.0.7 to 4.6.3) names the
# reasons a refusal has; MAVC exists since 4.0.
CMD_TAKEOFF, REFUSED_RESULTS = 22, (2, 4)
# Design choice: a forced disarm needs less height to have dropped a controlled vehicle. The firmware refuses the same command
# without the force until the vehicle has landed, so whoever sent it knew that it had not.
FORCED_MIN_HEIGHT_M = 5.0
# A plane rolls hard on purpose, so its limit is the angle Copter calls a loss of control (30 deg, ArduCopter/crash_check.cpp).
PLANE_LEAN_DEG = 30.0
# Plane sets its barometric height back to zero as it disarms (Plane::update_home, ArduPlane/commands.cpp), so a height that is
# gone within REZERO_S at a speed nothing falls with is that, and the fall itself cannot be read from it.
REZERO_S = 0.5
# Design choice: whoever commands a mode again within CONTEST_S of the pilot leaving it, CONTEST_S or less after commanding it
# the first time, is working against the pilot. Of 783 forum logs, 146 with a mode commanded from outside,
# this happened in 43291_0 alone, twice: the pilot left LAND after 0.1 and 3.3 s, and it came back after 2.0 and 1.7 s. The next
# nearest is 69983_0 (5.6 and 4.4 s), then 111627_2, a normal flight (20 and 7.1 s).
CONTEST_S = 5.0
COMMAND_LINES, COMMAND_TIMES = 12, 3  # design choice: how much of a long list the finding quotes
MODE_NAMES = {
    m.replace("_", "") for modes in (COPTER_MODES, PLANE_MODES, ROVER_MODES) for m in modes.values()
}
MODE_ANSWER_S = 1.0  # Design choice: a mode switch is answered at once; the RCIN log runs at 10 Hz.
SWITCH_DEBOUNCE_S = 0.2  # RC_Channel.cpp SWITCH_DEBOUNCE_TIME_MS
OUTSIDE_REASONS = (MODE_REASON_GCS, 32, 52)  # ground station, script, DDS
CONTEST_TITLE = "against the pilot's switch"
# Copter::mode_change_failed and Copter::set_mode (ArduCopter/mode.cpp): "Mode change to %s failed: %s" since 4.1, "Mode change
# failed: %s requires position" and "Mode change failed: throttle too high" in 4.0, "Flight mode change failed" before; Plane:
# "Mode change to %s denied, %s" (ArduPlane/system.cpp).
_REFUSED = re.compile(
    r"Mode change to .+? (?:failed:|denied,) (?P<a>.+)|Mode change failed: (?:\S+ (?=requires))?(?P<b>.+)|(?P<c>Flight mode change failed)"
)
REFUSED_TITLE = "Mode refused: "
REFUSED_WHY = {
    "requires position": "it needs a position estimate (GPS)",
    "need alt estimate": "it needs a height estimate",
    "throttle too high": "the throttle stick was too high",
    "runup not complete": "the rotor was not up to speed",
}
# Messages of their own, written with the refusal (ArduCopter/mode.cpp, mode_auto.cpp).
REFUSED_BESIDE = {
    "No such mode": "this firmware build does not have it",
    "Missing Takeoff Cmd": "the mission does not start with a takeoff",
}
GPS_OFF_WHY = "it needs a position estimate and the pilot had switched the GPS off"
# Up to Copter 3.6 the message gives no reason, but these modes have only one: init() returns false without a position
# (LOITER, RTL, GUIDED, CIRCLE, DRIFT, POSHOLD, BRAKE). A helicopter's rotor speed is a second one.
# https://github.com/ArduPilot/ardupilot/tree/Copter-3.6.12/ArduCopter
POSITION_ONLY_MODES = {4, 5, 6, 7, 11, 16, 17}
MODE_AUTO_COPTER = 3
AUTOTUNE_INITIALISED, AUTOTUNE_OFF, AUTOTUNE_SUCCESS, AUTOTUNE_SAVED = (
    30,
    31,
    33,
    37,
)  # LogEvent (AP_Logger.h)
MOTOR_TEST_TITLE = "Motor test from the ground station"
# Design choices: an output turns its motor in a test when it is TEST_RISE_US over its least value of the TEST_BEFORE_S before; a test
# shorter than TEST_LEAST_S is watched that long; and at most TEST_LINES are listed.
TEST_RISE_US, TEST_BEFORE_S, TEST_LEAST_S, TEST_LINES = 30.0, 2.0, 1.0, 8
DISARMED_TITLE, MOTOR_STOP_TITLE = "Disarmed in flight", "Motors stopped in flight (emergency stop switch)"
# With the "last value held" or preset outputs of a receiver, a lost link can move a switch channel by itself.
LINK_DROP_TEST = (
    "with the propellers off, switch the transmitter off and on again and watch what the receiver outputs on that channel: "
    "it must not move to the position that stops the motors."
)
# A plane sets its barometer to zero at the disarm, and a glider with a dead motor does not fall.
UNSEEN_FALL = "the log does not show how it came down"
INTERLOCK_TITLE = "Motor interlock switched off in flight"
# Design choices: a stick this far up for this long asks for thrust; a channel that moves less than this never moved.
HELD_OFF_STICK, HELD_OFF_S, STILL_CHANNEL_US = 0.1, 1.0, 10.0
INTERLOCK_AUX = {32: "Motor Interlock"}  # RC_Channel::AUX_FUNC::MOTOR_INTERLOCK
# A failing barometer can put a craft on the ground high in the air. Design choice: a GPS with a fix has to show half of the height
# too. On the 14 forum logs with such a disarm and a fix it shows 71% (49961_0) or more.
GPS_CONFIRMS = 0.5
# Records written by the disarm itself share its timestamp to within a scheduler tick.
SAME_INSTANT_S = 0.05
# AC_AutoTune starts a twitch once the copter was within 5 deg of its targets and under 10 deg/s in roll and pitch and
# 7.5 deg/s in yaw (AUTOTUNE_LEVEL_*) for 0.5 s (AUTOTUNE_REQUIRED_LEVEL_TIME_MS; 0.25 s in 4.6), and never while a stick
# is outside its dead zone. Design choice: a minute with fewer than one twitch (ATUN) in 8 s is waiting; the
# copters of the forum logs whose tune ran took 1.4 to 5.5 s for each.
TUNE_LEVEL_DEG, TUNE_LEVEL_DPS, TUNE_LEVEL_YAW_DPS, TUNE_LEVEL_S = 5.0, 10.0, 7.5, 0.5
# Design choice: one lithium cell is damaged below about 2.5 V, so no pack that runs motors reads less than this.
NO_PACK_V = 2.0
TUNE_WFL = re.compile(r"AutoTune: (?:WFL|Leveling) \(((?:Angle|Rate)\([RPY]\))")
TUNE_WFL_NAMES = {
    f"{what}({a[0].upper()})": f"{a} {what.lower()}"
    for what in ("Angle", "Rate")
    for a in ("roll", "pitch", "yaw")
}
TUNE_WAIT_S, TUNE_TWITCH_S = 60.0, 8.0
# Design choice: 20 s tell enough when a stick was off its centre throughout and not one twitch came.
TUNE_STICK_S, TUNE_STICK_SHARE = 20.0, 0.9
# Design choice: an angle P that AutoTune cut to half within one run of twitches; it takes 5% off for each that
# passes its target angle (updating_angle_p_down).
TUNE_ANGLE_P_CUT = 0.5
# Design choice: twitches to one side that reach a tenth of the target angle more than those to the other were pushed.
TUNE_ONE_SIDED = 0.1


def _lean_limit(log: FlightLog) -> float:
    return PLANE_LEAN_DEG if log.meta.vehicle_kind == "plane" else CONTROLLED_LEAN_DEG


def _dropped_from_control(
    log: FlightLog, t: float, idled: bool = False, forced: bool = False
) -> tuple[float, float] | None:
    """(height above the arming point, end of the fall) when a disarm at ``t`` dropped a controlled vehicle."""
    tb, alt = log.series("BARO", "Alt", 0 if log.instances("BARO") else None)
    ta, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    before = (ta > t - CONTROLLED_S) & (ta <= t)
    armed = [a for a, _ in log.armed_intervals() if a < t]
    if tb.size < 2 or not before.any() or not armed or log.climb(armed[-1], t) is None:
        return None
    lean_err = np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp)[before]
    now = float(np.interp(t, tb, alt))
    rezeroed = False
    if log.meta.vehicle_kind == "plane" and (tb <= t).any():
        last = float(alt[tb <= t][-1])
        rezeroed = last - float(np.interp(t + REZERO_S, tb, alt)) >= DISARM_MIN_HEIGHT_M
        now = last if rezeroed else now
    height = now - float(np.interp(armed[-1], tb, alt))
    least = FORCED_MIN_HEIGHT_M if forced else DISARM_MIN_HEIGHT_M
    if not (height >= least and np.nanmax(lean_err) < _lean_limit(log)):
        return None
    tg, (level, fix) = log.series_many("GPS", ["Alt", "Status"], min(log.instances("GPS"), default=None))
    tg, level = tg[fix >= 3], level[fix >= 3]
    if tg.size and tg[0] <= armed[-1] and tg[-1] >= t - CONTROLLED_S:
        climbed = float(np.interp(t, tg, level) - np.interp(armed[-1], tg, level))
        if climbed < GPS_CONFIRMS * height:
            return None  # the barometer alone says it was up there
    if rezeroed:
        return height, t
    if log.meta.vehicle_kind != "plane":
        # Falling level or spinning flat is a loss of control too: the stop then ended a fall, not a flight.
        sank = float(np.interp(t - SINK_WINDOW_S, tb, alt)) - now
        ty, yaws = log.series_many("ATT", ["Yaw", "DesYaw"])
        turned = np.unwrap(np.array(yaws)[:, (ty > t - CONTROLLED_S) & (ty <= t)], period=360.0, axis=1)
        spun = np.ptp(turned[0]) - np.ptp(turned[1]) if turned.shape[1] else 0.0
        falling = sank >= SINK_MS * SINK_WINDOW_S and not idled  # the pilot let it fall
        if falling or spun >= SPUN_DEG:
            return None
    after = alt[(tb >= t) & (tb <= t + DISARM_FALL_S)]  # it may still rise a little first
    fell = after.size > 0 and float(after.max() - after[-1]) >= DISARM_FALL_M
    if not fell and not forced and tb[-1] >= t + DISARM_FALL_S:
        return None
    end = t
    for i in np.flatnonzero((tb > t) & (alt < now) & (np.gradient(alt, tb) < -1.0)):
        if tb[i] - end > DISARM_FALL_S:
            break
        end = float(tb[i])
    return height, end


def _glided(log: FlightLog, start: float, end: float) -> bool:
    """Whether a helicopter came down between ``start`` and ``end`` on its rotor: never fast, and without a hard hit."""
    from ..timeline import hard_hits  # late: the timeline reads the checks

    tb, alt = log.series("BARO", "Alt", 0 if log.instances("BARO") else None)
    at = np.arange(start, end, 0.1)
    fastest = float(np.max(np.interp(at, tb, alt) - np.interp(at + 1.0, tb, alt), initial=0.0))
    return fastest < GLIDE_MS and not any(start < h <= end + 2.0 for h in hard_hits(log))


def forced_over(log: FlightLog) -> list[tuple[float, list[str]]]:
    """(time, what the arming checks refused with in the REFUSED_BEFORE_S before) of each arming with the force option."""
    said = [
        (float(r["timestamp"]), str(r.get("Message", "")).split("Arm: ", 1)[1])
        for r in log.get("MSG")
        if str(r.get("Message", "")).startswith(("Arm: ", "PreArm: ")) and _is_finite(r.get("timestamp"))
    ]
    out: list[tuple[float, list[str]]] = []
    last = -math.inf
    for rec in log.get("ARM"):
        if not _is_finite(rec.get("timestamp")):
            continue
        t = float(rec["timestamp"])
        if rec.get("ArmState") == 1 and rec.get("Forced") == 1:
            since = max(last, t - REFUSED_BEFORE_S)
            out.append((t, list(dict.fromkeys(text for u, text in said if since <= u <= t))))
        last = t
    return out


@register_check
class EventsCheck(Check):
    id = "events"
    title = "Errors & events"
    category = "events"
    requires: set[str] = set()  # always runs; each message type is guarded inside run()
    description = "Errors, failsafes and the flight mode/event timeline from ERR/MODE/EV."

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._err_findings(log))
        findings.extend(self._mode_finding(log))
        findings.extend(self._contested_mode(log))
        findings.extend(self._flight_commands(log))
        findings.extend(_motor_tests(log))
        findings.extend(self._takeoff_refused(log))
        findings.extend(self._forced_arming(log))
        findings.extend(self._invalid_mission(log))
        findings.extend(self._autotune_not_saved(log))
        findings.extend(self._autotune_waited(log))
        findings.extend(self._autotune_angle_p(log))
        findings.extend(self._event_finding(log))
        findings.extend(self._inflight_disarms(log))
        findings.extend(self._inflight_motor_stops(log))
        findings.extend(self._inflight_interlock(log))
        findings.extend(self._motors_held_off(log))
        return findings

    # -- EV: armed, throttle up, and a switch that keeps the motors off -------

    def _motors_held_off(self, log: FlightLog) -> list[Finding]:
        """A copter armed, its throttle raised, and the motor interlock or the emergency stop kept the motors off."""
        from ..flights import held_off  # late: flights reads the checks
        from .limits import _stick

        if log.meta.vehicle_kind != "copter":
            return []  # a helicopter is armed with its interlock off on purpose
        tries = []
        for start, end in log.armed_intervals():
            t = log.times("RCIN")
            t = t[(t >= start) & (t <= end)]
            stick = _stick(log, t, "RCMAP_THROTTLE", 3) if t.size > 1 else None
            held = held_off(log, start, end)
            if held and stick and _seconds(t, stick[0] >= HELD_OFF_STICK) >= HELD_OFF_S:
                tries.append((start, end, float(stick[0].max()), held))
        if not tries:
            return []
        switch, function, name = tries[-1][3]
        where = f"It is on {name} ({function})" if name else ""
        ch = re.search(r"\d+", name)
        _, pwm = log.series("RCIN", f"C{ch.group()}") if ch else (None, np.array([]))
        if pwm.size and float(np.ptp(pwm)) <= STILL_CHANNEL_US:
            where += (
                f", and channel {ch.group() if ch else ''} stood at {float(np.median(pwm)):.0f} us through the whole log: either nobody moved "
                "that switch or the transmitter sends nothing on that channel"
            )
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"The {switch} kept the motors off while the throttle was raised",
                f"Armed at t={', '.join(f'{a:.1f}' for a, *_ in tries)}s, with the throttle stick up to {max(x[2] for x in tries):.0%}, but the "
                f"firmware never let the motors run (no EV MOTORS_INTERLOCK_ENABLED): the {switch} stood in the way. "
                + (where + ". " if where else "")
                + "Then the copter does not answer the throttle and can disarm itself after a few seconds (DISARM_DELAY).",
                recommendation=f"Arm first, then move the switch of the {switch} to its on position. If a copter only needs a switch that stops the motors, "
                "use the emergency stop (function 31) in place of the interlock."
                if function == 32
                else f"Release the {switch}, and check on the radio calibration page that its channel moves.",
                time_start_s=tries[0][0],
                time_end_s=tries[-1][1],
                message_types=["EV", "RCIN"],
                samples={"attempts": len(tries), "throttle_stick_max": round(max(x[2] for x in tries), 2)},
            )
        ]

    # -- ARM: a disarm while still flying -------------------------------------

    def _inflight_motor_stops(self, log: FlightLog) -> list[Finding]:
        """The emergency-stop switch used in flight: the vehicle stays armed, so no disarm records it."""
        out: list[Finding] = []
        disarms = [t for t, _ in inflight_disarms(log)]
        for t, _ in log.motor_stops():
            if not _airborne_at(log, t) or any(abs(t - d) <= SAME_INSTANT_S for d in disarms):
                continue
            dropped = _dropped_from_control(log, t)
            why = (
                "This is often the pilot's reaction to a loss of control; if nothing had gone wrong before it, check "
                "the switch."
                if dropped is None
                else f"It was {dropped[0]:.0f} m above the place it armed at and holding its attitude to within "
                f"{_lean_limit(log):.0f} deg, so {'the stop itself brought it down' if dropped[1] > t else UNSEEN_FALL}. If it was deliberate, look at "
                "what led to it; if not, check which switch has the emergency stop (RCx_OPTION 31 or 165) and what the "
                "receiver outputs on that channel when the link drops."
            )
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO if dropped is None else Severity.CRITICAL,
                    MOTOR_STOP_TITLE,
                    f"The motor emergency stop came on at t={t:.1f}s (EV MOTORS_EMERGENCY_STOPPED) while the vehicle was "
                    f"still flying, so the motors stopped in the air. {why}",
                    time_start_s=t,
                    time_end_s=t if dropped is None else dropped[1],
                    message_types=["EV"] + ([] if dropped is None else ["BARO", "ATT"]),
                    samples={} if dropped is None else {"height_m": round(dropped[0], 1)},
                )
            )
        return out

    def _inflight_interlock(self, log: FlightLog) -> list[Finding]:
        """The motor interlock switched off in the air: a helicopter's rotor (or a copter's motors) loses its drive."""
        stops = [(a, b) for a, b in log.interlock_stops() if _airborne_at(log, a)]
        if not stops:
            return []
        heli = log.meta.vehicle_kind == "heli"
        drops = [
            (t, d)
            for t, _ in stops
            if (d := _dropped_from_control(log, t)) is not None
            and not (heli and _glided(log, t, d[1]))  # an autorotation came down in one piece
        ]
        on_stick = stick_arm_switch(log.params, INTERLOCK_AUX)
        msg = (
            f"The motor interlock went off at t={', '.join(f'{a:.1f}' for a, _ in stops)}s (EV "
            "MOTORS_INTERLOCK_DISABLED) while the vehicle was armed and flying, so the "
            + ("rotor lost its drive" if heli else "motors stopped")
            + " in the air."
        )
        if heli:
            ramp = float(log.params.get("H_RSC_RUNUP_TIME", H_RSC_RUNUP_DEFAULT_S))
            msg += (
                f" Switching it back on does not bring the rotor back at once: the firmware ramps the throttle up "
                f"and allows {ramp:.0f} s for it (H_RSC_RUNUP_TIME)."
            )
        rec: str | None = None
        if on_stick is not None:
            ch, stick, func = on_stick
            msg += (
                f" The interlock is on the {stick} stick: RC{ch}_OPTION is {int(log.params[f'RC{ch}_OPTION'])} "
                f"({func}), so flying the vehicle switched it off."
            )
            rec = "Move the motor interlock to a switch of its own, on a channel that no stick uses."
        elif drops:
            msg += (
                f" It was {drops[0][1][0]:.0f} m above the place it armed at and under control, so this brought it down. "
                "If it was deliberate (an autorotation), look at what led to it."
            )
            rec = "If it was not deliberate, check the switch, and " + LINK_DROP_TEST
        else:
            msg += " It can be a deliberate autorotation or the answer to a loss of control; if not, check the switch."
        return [
            make_finding(
                self.id,
                Severity.CRITICAL if on_stick is not None or drops else Severity.INFO,
                INTERLOCK_TITLE,
                msg,
                recommendation=rec,
                time_start_s=stops[0][0],
                time_end_s=drops[0][1][1] if drops else stops[-1][1],
                message_types=["EV"] + (["BARO", "ATT"] if drops else []),
                samples={"interlock_off_times": float(len(stops))},
            )
        ]

    def _inflight_disarms(self, log: FlightLog) -> list[Finding]:
        """A disarm the land detector had not cleared: the motors stopped in the air.

        ``ARM.Method`` says who did it (AP_Arming::Method). A commanded one (switch, rudder,
        GCS, script) is reported as INFO: it is most often the pilot's emergency stop after
        control was already lost. One the autopilot made (a failsafe or termination) is a
        WARN, since stopping the motors in flight brings the vehicle down. Crash and normal
        landing disarms are not reported here. A commanded one that dropped a vehicle flying under
        control well above the ground is CRITICAL: nothing else brought it down. A switch disarm made by a flight stick
        (RCx_OPTION on a stick channel) is CRITICAL: flying the vehicle turned it off. So is
        one a mission item made (AUXF.source MISSION): nobody chose to stop the motors then.
        """
        out: list[Finding] = []
        for t, method in inflight_disarms(log):
            name = ARM_METHODS.get(method, f"method {method}")
            mission = method == ARM_METHOD_AUXSWITCH and _mission_disarmed(log, t)
            if mission:
                name = "mission item"
            on_stick = (
                stick_arm_switch(log.params) if method == ARM_METHOD_AUXSWITCH and not mission else None
            )
            commanded = (
                method in ARM_METHODS_COMMANDED | {ARM_METHOD_UNKNOWN} and on_stick is None and not mission
            )
            glitch = (
                arm_switch_glitch(log, t)
                if method == ARM_METHOD_AUXSWITCH and commanded and not mission
                else None
            )
            idled = method == ARM_METHOD_RUDDER and idled_by_the_stick(log, t - CONTROLLED_S, t)
            command = _mavlink_disarm(log, t) if method == ARM_METHOD_MAVLINK else None
            forced = command is not None and command.get("P2") == FORCE_DISARM
            dropped = _dropped_from_control(log, t, idled, forced)
            where = ""
            by = f"by {name} (ARM.Method {method})"
            rec: str | None = None
            chute = not log.has("ARM") and any(
                r.get("Id") == EV_PARACHUTE_RELEASED and abs(float(r["timestamp"]) - t) <= 1.0
                for r in log.get("EV")
            )
            if chute:
                name, by = "parachute", "as it released the parachute (EV 51, EV 11)"
            elif command is not None and not log.has("ARM"):
                by = f"by {name} (MAVC.Cmd {CMD_ARM_DISARM})"
            elif not log.has("ARM"):
                by = "(EV 11; this firmware does not log who did it)"
            msg = (
                f"The vehicle was disarmed {by} at t={t:.1f}s while it was still "
                "flying (the land detector had not reported a landing), so the motors stopped in the air."
            )
            if forced:
                name += ", forced"
                msg += (
                    " A ground station or a companion computer sent it with the force code (MAVC.P2 21196), which skips the test that "
                    "the vehicle has landed"
                    + (
                        "; without it the firmware refuses to disarm in flight."
                        if log.meta.vehicle_kind in ("copter", "heli")
                        else "."
                    )
                )
            if on_stick is not None:
                ch, stick, func = on_stick
                msg += (
                    f" The arm/disarm switch is the {stick} stick: RC{ch}_OPTION is {func}, so moving that stick "
                    "disarmed the vehicle."
                )
                rec = f"Set RC{ch}_OPTION to 0 and give the arm/disarm function to a switch of its own, on a channel that no stick uses."
            elif mission:
                msg += (
                    " The command came from the mission: a DO_AUX_FUNCTION item that disarms (AUXF.source MISSION) "
                    "ran as soon as the item before it was done, and it does not wait for a landing."
                )
                rec = "Remove that item from the mission: the vehicle disarms itself after LAND or RTL has landed."
            elif chute and dropped is not None:
                msg += (
                    f" It was {dropped[0]:.0f} m above the place it armed at and holding its attitude to within "
                    f"{_lean_limit(log):.0f} deg, so no loss of attitude control had called for the parachute."
                )
                rec = (
                    "Find out what released it: the parachute switch (RCx_OPTION), a mission item, the ground station, or the "
                    "sink-rate check (CHUTE_CRT_SINK). For the switch, " + LINK_DROP_TEST
                )
            elif glitch is not None:
                ch, leapt, old, new, others = glitch
                msg += (
                    f" No hand did that: the switch is on RC{ch} (RC{ch}_OPTION {log.params[f'RC{ch}_OPTION']:.0f}), and at t={leapt:.1f}s that "
                    f"channel leapt from {old:.0f} to {new:.0f} us in one record together with {others} others. The firmware took the leap and "
                    "the return for the switch being moved, and disarmed."
                )
                rec = (
                    "Do not fly before the RC input is clean (receiver, its signal wire and supply). Until then set "
                    f"RC{ch}_OPTION to 0, so that a glitch on this channel cannot disarm the vehicle."
                )
            elif commanded and dropped is not None:
                msg += (
                    f" It was {dropped[0]:.0f} m above the place it armed at and holding its attitude to within "
                    f"{_lean_limit(log):.0f} deg, so "
                    + ("" if idled or dropped[1] <= t else "the disarm itself brought it down: ")
                    + "no loss of attitude control had come first. "
                    + ("" if dropped[1] > t else f"After it {UNSEEN_FALL}. ")
                    + "If it was a deliberate emergency stop, look at what led to it."
                )
                if idled:
                    mode = "Stabilize" if log.mode_mask(np.array([t]), {0})[0] else "Acro"
                    where = f" in {mode} with the throttle down"
                    # Copter::arm_motors_check, https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/ArduCopter/motors.cpp
                    msg += (
                        f" The throttle stick was at its lowest. In {mode} the motors only idle then, so it may "
                        "have been coming down before the disarm, which took away the chance to catch it with the throttle. Holding the yaw "
                        "stick full left for 2 s disarms the copter in the air too in this mode; the modes that hold the height refuse that until "
                        "it has landed. Raising the throttle afterwards does not start the motors again."
                    )
                rec = "If it was not deliberate, " + (
                    "check the arm/disarm switch (RCx_OPTION), and " + LINK_DROP_TEST
                    if method == ARM_METHOD_AUXSWITCH
                    else "set ARMING_RUDDER to 1 (arming only), so that the yaw stick cannot disarm the vehicle."
                    if method == ARM_METHOD_RUDDER
                    else "find out which ground station or companion computer sent it, and why: MAVC.SS and SC give the sender's system "
                    "and component id where the firmware logs them."
                    if command is not None
                    else "find out what gave the command: the arm/disarm switch (RCx_OPTION), rudder disarm (ARMING_RUDDER), the "
                    "ground station or a script."
                )
            else:
                msg += (
                    " A commanded disarm in flight is often the pilot's emergency stop after control was lost; if "
                    "nothing had gone wrong before it, check the arm/disarm switch (RCx_OPTION) and rudder-disarm "
                    "(ARMING_RUDDER) settings."
                    if commanded
                    else " The autopilot itself stopped the motors, which brings the vehicle down; check the "
                    "failsafe that chose this action."
                )
            out.append(
                make_finding(
                    self.id,
                    # A flight stick that also disarms is no deliberate stop: it brought the vehicle down.
                    Severity.INFO
                    if commanded and dropped is None and glitch is None
                    else Severity.CRITICAL
                    if on_stick or mission or commanded
                    else Severity.WARN,
                    f"{DISARMED_TITLE} ({name}){where}",
                    msg,
                    recommendation=rec,
                    time_start_s=t,
                    time_end_s=t if dropped is None else dropped[1],
                    message_types=["ARM" if log.has("ARM") else "EV"]
                    + ([] if glitch is None else ["RCIN"])
                    + ([] if command is None else ["MAVC"])
                    + ([] if dropped is None else ["BARO", "ATT"]),
                    samples={"arm_method": float(method)}
                    | ({} if dropped is None else {"height_m": round(dropped[0], 1)}),
                )
            )
        return out

    # -- ERR: one finding per error onset (ECode != 0) -----------------------

    def _err_findings(self, log: FlightLog) -> list[Finding]:
        from .thrust_loss import held_motors, slowing_descent  # late, as in _inflight_interlock

        out: list[Finding] = []
        if not log.has("ERR"):
            return out
        held = held_motors(log)
        for rec in log.get("ERR"):
            if not (_is_finite(rec.get("Subsys")) and _is_finite(rec.get("ECode"))):
                continue
            subsys = int(rec["Subsys"])
            ecode = int(rec["ECode"])
            if subsys == ERR_EKF_PRIMARY:
                out.append(self._lane_switch(rec, ecode))
                continue
            if subsys == ERR_FLIGHT_MODE:  # its ECode is the mode, and mode 0 is STABILIZE / MANUAL
                out.append(self._mode_refused(log, rec, ecode))
                continue
            if ecode == 0:
                continue  # clears a previously raised error -- not a finding
            name = err_subsystem_name(subsys)
            critical = subsys in CRITICAL_ERR_SUBSYSTEMS
            sev = Severity.CRITICAL if critical else Severity.WARN
            ts = float(rec["timestamp"]) if "timestamp" in rec else None
            # On the ground and disarmed (the transmitter switched off after landing, a sensor
            # on the bench) a failsafe acts on nothing: kept as a note, not a fault. Only when
            # the log records arming, so an unknown state still counts as flight.
            disarmed = (
                ts is not None
                and bool(log.armed_intervals() or log.arming_complete)
                and not log.was_armed_at(ts)
            )
            motors_stopped = ts is not None and held(ts)
            crash_check = ts is not None and (subsys, ecode) == (ERR_CRASH_CHECK, 1)
            level = level_at_the_crash_check(log, [ts]) if crash_check and ts is not None else None
            no_pack = _no_pack_volts(log) if subsys == ERR_FAILSAFE_BATT and not disarmed else None
            settled = ekf_settled_on_ground(log, ts) if subsys in ERR_EKF and ts is not None else None
            if disarmed or settled or (subsys == ERR_THRUST_LOSS and motors_stopped):
                sev = Severity.INFO
            elif level is not None:
                sev = Severity.WARN  # it stood on the ground, as the "Crash: Disarming" message is judged
            elif (
                subsys == ERR_FAILSAFE_RADIO
                and ecode != 0
                and ts is not None
                and (continued_auto(log, ts, ts) or failsafe_took_no_action(log, ts))
            ):
                # Copter went on with the mission (FS_OPTIONS continue in AUTO) or the landing: the rcin check judges the loss.
                sev = Severity.WARN
            elif (
                subsys == ERR_FAILSAFE_RADIO
                and ecode != 0
                and ts is not None
                and (radio_failsafe_recovered(log, ts) or radio_failsafe_on_ground(log, ts))
            ):
                # The link came back and the vehicle flew on for minutes, or it stood on the ground: not what ended a flight.
                sev = Severity.WARN
            elif no_pack is not None:
                sev = Severity.WARN
            elif subsys == ERR_FAILSAFE_BATT and ts is not None and low_battery_failsafe(log, [ts]):
                # The ECode does not say which level fired; the battery's status line does.
                sev = Severity.WARN
            elif subsys == ERR_FAILSAFE_FENCE and ts is not None and fence_breach_landed(log, ts):
                # The fence did its job: the vehicle came back inside and landed.
                sev = Severity.WARN
            elif (
                subsys == ERR_THRUST_LOSS
                and ts is not None
                and (vtol_climbed(log, ts) or slowing_descent(log, ts) is not None)
            ):
                sev = Severity.WARN
            elif subsys in (*ERR_EKF, ERR_CPU) and ts is not None and log.flight_state_logged:
                flying = log.flying_mask(np.array([ts]))
                # The land detector calls it flying as soon as the throttle is up.
                if (flying is not None and not flying[0]) or never_left(log, ts):
                    sev = Severity.WARN  # armed and still on the ground: nothing flew yet
            kind = "failsafe/critical fault" if critical else "subsystem error"
            out.append(
                make_finding(
                    self.id,
                    sev,
                    f"Error: {name} (ECode {ecode})",
                    f"ERR logged a {kind} on subsystem {name} (Subsys {subsys}) with "
                    f"ECode {ecode}"
                    + (f" ({said})" if (said := err_code_name(subsys, ecode)) else "")
                    + (f" at {ts:.1f}s." if ts is not None else ".")
                    + (trigger_note(log, ts) if subsys == ERR_FAILSAFE_VIBE else "")
                    + (glitch := gps_glitch_note(log, ts) if (subsys, ecode) == ERR_GPS_GLITCH else "")
                    + (
                        " The vehicle was disarmed at the time, so it acted on nothing in flight."
                        + (radio_kept_disarmed(log, ts) if subsys == ERR_FAILSAFE_RADIO else "")
                        if disarmed
                        else ""
                    )
                    + (
                        LEVEL_CRASH_TXT.format(*level)
                        if level is not None
                        else f" But the battery monitor never read more than {no_pack:.2f} V, which no pack that runs motors gives. So it does "
                        "not measure the pack, and this failsafe says nothing about how full the pack was."
                        if no_pack is not None
                        else settled_note(log, ts or 0.0, settled)
                        if settled
                        else " This is a safety-critical failsafe/fault that directly affects flight safety."
                        if critical and not disarmed
                        else ""
                        if critical
                        else " Review the surrounding telemetry to understand the cause."
                    ),
                    recommendation=(
                        LEVEL_CRASH_ADVICE
                        if level is not None
                        else "Work backwards from the crash time: what failed first (see the incident timeline)."
                        if crash_check
                        else "Check the power module's wiring and the battery monitor settings, then compare the reading with a multimeter."
                        if no_pack is not None
                        else "Investigate the root cause before flying again; a critical failsafe "
                        "indicates the vehicle hit a hard safety limit."
                        if critical
                        else "Compare the heading, compass, vibration and GPS findings to see which of them the EKF had wrong."
                        if glitch
                        else "Check the relevant subsystem (sensor/radio) for the cause of this error."
                    ),
                    time_start_s=ts,
                    message_types=["ERR"],
                    samples={"Subsys": subsys, "ECode": ecode},
                )
            )
        return out

    def _mode_refused(self, log: FlightLog, rec: dict, ecode: int) -> Finding:
        """A mode somebody asked for and the firmware refused, with the reason it gave."""
        ts = float(rec["timestamp"]) if "timestamp" in rec else None
        mode = mode_name(ecode, log.meta.vehicle_kind)
        why = _refusal(log, ts, ecode) if ts is not None else None
        position = why == REFUSED_WHY["requires position"]
        switched_off = position and ts is not None and bool(gps_switched_off(log, np.array([ts]))[0])
        setup = no_position_setup(log) if position and not switched_off else None
        if switched_off:
            why = GPS_OFF_WHY
        elif setup is not None:
            why = setup.reason
        # Which of the things a position needs was missing at that moment.
        lacked = (
            why_no_position(log, ts, relative=True)
            if position and not switched_off and ts is not None
            else None
        )
        # A failsafe has a second choice: "SmartRTL Unavailable, Using Land Mode".
        instead = next(
            (
                m
                for t, m, _ in _mode_changes(log)
                if t is not None and ts is not None and 0 <= t - ts <= SAME_INSTANT_S
            ),
            None,
        )
        return make_finding(
            self.id,
            Severity.WARN,
            f"{REFUSED_TITLE}{mode}"
            + (f", {why}" if why else "")
            + (f": {lacked[0]}" if lacked and not setup else ""),
            f"The vehicle could not switch to {mode}"
            + (f" at t={ts:.1f}s" if ts is not None else "")
            + f": the firmware refused the change (ERR FLIGHT_MODE, ECode {ecode}) and the vehicle "
            + (f"went to {instead} instead" if instead else "stayed in the mode it was in")
            + (f", because {why}." if why else ". The log does not say why.")
            + (f" {lacked[1]}" if lacked else ""),
            recommendation="Turn the GPS Disable switch (RCx_OPTION 65) off before asking for that mode; the switch is meant for tests."
            if switched_off
            else setup.recommendation
            if setup
            else (
                f"{lacked[2]} "
                if lacked
                else "Look at the GPS and EKF findings for why there was no position. "
            )
            + "Have a mode without GPS (AltHold, Stabilize) on the switch too."
            if position
            else "Correct what it lacked before relying on that mode; the mode switch does not try again by itself.",
            time_start_s=ts,
            message_types=["ERR"] + (["MSG"] if why else []) + (["PARM"] if setup else []),
            samples={"Subsys": ERR_FLIGHT_MODE, "ECode": ecode},
        )

    def _lane_switch(self, rec: dict, core: int) -> Finding:
        ts = float(rec["timestamp"]) if "timestamp" in rec else None
        return make_finding(
            self.id,
            Severity.INFO,
            f"EKF primary core changed to {core}",
            "ERR EKF_PRIMARY records which EKF core became primary"
            + (f" at {ts:.1f}s" if ts is not None else "")
            + ": its ECode is the new core number, not an error. A switch follows the healthier "
            "core; repeated switches are worth reading next to the EKF findings.",
            time_start_s=ts,
            message_types=["ERR"],
            samples={"Subsys": ERR_EKF_PRIMARY, "core": core},
        )

    # -- MODE: one INFO finding summarising the mode timeline -----------------

    def _mode_finding(self, log: FlightLog) -> list[Finding]:
        if not log.has("MODE"):
            return []
        names: list[str] = []
        modes: list[str] = []
        changes = _mode_changes(log)
        for _, label, reason in changes:
            # Dedupe consecutive duplicates.
            if not modes or modes[-1] != label:
                modes.append(label)
                who = MODE_REASONS.get(reason or 0)
                noted = who is not None and reason != MODE_REASON_PILOT
                names.append(f"{label} ({who})" if noted else label)
        if not names:
            return []
        times = [t for t, _, _ in changes if t is not None]
        timeline = " -> ".join(names)
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Flight mode timeline",
                f"Flight modes: {timeline} "
                f"({len(names)} distinct consecutive mode(s) across {log.count('MODE')} MODE record(s))."
                + (
                    " In brackets: who or what chose the mode (MODE.Rsn), where it was not the pilot's mode switch."
                    if any(n.endswith(")") for n in names)
                    else ""
                ),
                time_start_s=times[0] if times else None,
                time_end_s=times[-1] if times else None,
                message_types=["MODE"],
                samples={"mode_changes": len(names), "mode_records": log.count("MODE")},
            )
        ]

    def _contested_mode(self, log: FlightLog) -> list[Finding]:
        """A ground station, companion computer or script that commands a mode again as soon as the pilot has left it."""
        given: tuple[float, str, int] | None = None  # the outside command the pilot may answer
        left: float | None = None  # when the pilot left that mode
        fights: list[tuple[float, float, str, int]] = []
        for t, label, reason in _mode_changes(log):
            if t is None:
                continue
            if reason in OUTSIDE_REASONS:
                if given and left is not None and given[1:] == (label, reason) and t - left <= CONTEST_S:
                    fights.append((given[0], t, label, reason))
                given, left = (t, label, reason), None
            elif reason not in (MODE_REASON_PILOT, MODE_REASON_AUX):
                given = None
            elif given and left is None and label != given[1] and t - given[0] <= CONTEST_S:
                left = t
        if fights:
            flying = log.flying_mask(np.array([again for _, again, _, _ in fights]))
            fights = [f for f, up in zip(fights, flying, strict=True) if up] if flying is not None else []
        if not fights:
            return []
        first, _, label, reason = fights[0]
        who = MODE_REASONS[reason]
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"{who[0].upper()}{who[1:]} kept commanding {label} {CONTEST_TITLE}",
                f"The {who} switched the vehicle to {label} at t={first:.1f}s (MODE.Rsn {reason}). The pilot switched back, and "
                f"within {CONTEST_S:.0f} s the {who} commanded {label} again, {len(fights)} time(s) in flight. So the mode did not "
                "change by itself and no failsafe chose it.",
                recommendation="Find what sends the mode command: the ground station (a joystick or a script in it too), the companion "
                "computer or the telemetry radio's own switches. Fly without it once to be sure. Copter and Plane 4.5 and later can refuse "
                "chosen modes from it (FLTMODE_GCSBLOCK).",
                time_start_s=first,
                time_end_s=fights[-1][1],
                message_types=["MODE"],
                samples={"mode_reason": float(reason), "times": float(len(fights))},
            )
        ]

    def _takeoff_refused(self, log: FlightLog) -> list[Finding]:
        """Copter: a take-off command that the armed vehicle turned down, with none accepted after it."""
        if log.meta.vehicle_kind != "copter":
            return []
        asked = [r for r in log.get("MAVC") if r.get("Cmd") == CMD_TAKEOFF and _is_finite(r.get("timestamp"))]
        armed = log.armed_mask(np.array([float(r["timestamp"]) for r in asked])) if asked else None
        if armed is None:
            return []
        asked = [r for r, on in zip(asked, armed, strict=True) if on]
        refused = [r for r in asked if r.get("Res") in REFUSED_RESULTS]
        if not refused or asked[-1].get("Res") == RESULT_ACCEPTED:
            return []
        at, height = float(refused[0]["timestamp"]), float(refused[0].get("Z", math.nan))
        # The height above home; without a position there is no home, and the firmware takes the height above its start (inertia.cpp).
        source, field = ("POS", "RelHomeAlt") if log.has("POS") else ("CTUN", "Alt")
        times, alt = log.series(source, field)
        before = np.flatnonzero(times <= at)
        own = float(alt[before[-1]]) if before.size else math.nan
        # Mode::do_user_takeoff turns down a height that is not above the vehicle's own one.
        above = own >= height
        return [
            make_finding(
                self.id,
                Severity.WARN if above else Severity.INFO,
                "Take-off command refused while armed",
                f"A MAVLink take-off command came {'at' if len(refused) == 1 else 'first at'} t={at:.1f}s with the motors armed, and the "
                "firmware turned it down. "
                + (
                    f"It asked for {height:.1f} m while the vehicle's own height estimate stood at {own:.1f} m ({source}.{field}), and the "
                    "firmware refuses a take-off to a height that is not above the present one."
                    if above
                    else "It does so when the mode has no take-off by command, the vehicle does not count as landed, the height asked "
                    "for is not above the present one, or the motor interlock is off."
                ),
                recommendation=(
                    "Find out why the height estimate is wrong on the ground before the next attempt."
                    if above
                    else "Send the take-off in GUIDED, with a height above the one the vehicle shows on the ground, and look at the "
                    "answer (COMMAND_ACK) before the next command."
                ),
                time_start_s=at,
                message_types=["MAVC", source] if above else ["MAVC"],
                samples={"refused": float(len(refused))}
                | ({"asked_m": round(height, 1), "own_height_m": round(own, 1)} if above else {}),
            )
        ]

    def _flight_commands(self, log: FlightLog) -> list[Finding]:
        """Every auxiliary switch and executed MAVLink command that changed the flight, with who gave it."""
        given = [
            (t, f"{FLIGHT_AUX_FUNCTIONS[f]} {AUX_POSITIONS[pos]}", AUXF_SOURCES[source])
            for t, f, pos, source in _switch_moves(log)
        ]
        for r in log.get("MAVC"):
            cmd = r.get("Cmd")
            if (
                cmd not in FLIGHT_MAV_COMMANDS
                or r.get("Res") != RESULT_ACCEPTED
                or not _is_finite(r.get("timestamp"))
            ):
                continue
            given.append(
                (float(r["timestamp"]), mav_command_name(r, log.meta.vehicle_kind), "MAVLink command")
            )
        given.sort()
        flying = log.flying_mask(np.array([t for t, _, _ in given])) if given else None
        if flying is None or not flying.any():
            return []
        given = [g for g, up in zip(given, flying, strict=True) if up]
        times: dict[tuple[str, str], list[float]] = {}
        for t, what, who in given:
            times.setdefault((what, who), []).append(t)
        lines = [
            f"{what} by {who} at t={', '.join(f'{t:.1f}' for t in at[:COMMAND_TIMES])}"
            + (f" and {len(at) - COMMAND_TIMES} more" if len(at) > COMMAND_TIMES else "")
            for (what, who), at in times.items()
        ]
        more = len(lines) - COMMAND_LINES
        switched = any(who != "MAVLink command" for _, _, who in given)
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Flight commands given in the air",
                "Besides the mode switch, these were asked for in flight (seconds): "
                + "; ".join(lines[:COMMAND_LINES])
                + (f"; and {more} other kind(s)" if more > 0 else "")
                + "."
                + (
                    " HIGH is the position that turns most functions on. A switch nobody meant to move shows here too."
                    if switched
                    else ""
                ),
                time_start_s=given[0][0],
                time_end_s=given[-1][0],
                message_types=[
                    m
                    for m, used in (
                        (
                            "AUXF" if log.has("AUXF") else "RCIN",
                            switched,
                        ),
                        ("MAVC", any(who == "MAVLink command" for _, _, who in given)),
                    )
                    if used
                ],
                samples={"commands": float(len(given))},
            )
        ]

    def _forced_arming(self, log: FlightLog) -> list[Finding]:
        forced = [
            r
            for r in log.get("ARM")
            if r.get("ArmState") == 1 and r.get("Forced") == 1 and _is_finite(r.get("timestamp"))
        ]
        if not forced:
            return []
        t, method = float(forced[0]["timestamp"]), forced[0].get("Method")
        at, refused = next(((a, r) for a, r in reversed(forced_over(log)) if r), (t, []))
        who = ARM_METHODS.get(int(method), "unknown") if isinstance(method, (int, float)) else "unknown"
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Armed by force: the arming checks were skipped",
                f"The vehicle was armed {len(forced)} time(s) with the force option, first at t={t:.1f}s by {who} (ARM.Forced 1). The "
                "firmware then skips all but a few mandatory checks, so a fault the others would have caught can fly along."
                + (
                    f" {'Just before the one' if len(forced) > 1 else 'Just before, '} at t={at:.1f}s, they had refused with: {'; '.join(refused[:3])}."
                    if refused
                    else ""
                ),
                recommendation="Arm without the force option and correct what the PreArm message names.",
                time_start_s=t,
                time_end_s=float(forced[-1]["timestamp"]),
                message_types=["ARM"],
                samples={"forced_armings": float(len(forced))},
            )
        ]

    def _invalid_mission(self, log: FlightLog) -> list[Finding]:
        """AUTO flown on mission items the firmware does not know."""
        changes = _mode_changes(log)
        items = [(float(r["timestamp"]), r) for r in log.get("CMD") if _is_finite(r.get("timestamp"))]
        for k, (t, label, _) in enumerate(changes):
            if label != "AUTO" or t is None or not log.was_armed_at(t):
                continue
            end = next((u for u, other, _ in changes[k + 1 :] if u is not None and other != label), math.inf)
            skipped = [
                str(r.get("Message", ""))
                for r in log.get("MSG")
                if str(r.get("Message", "")).startswith("Skipping invalid cmd")
                and t - SAME_INSTANT_S <= float(r.get("timestamp", -1.0)) <= end + 1.0
            ]
            # The mission as last loaded before the switch; item 0 is the home position.
            starts = [u for u, r in items if u <= t and r.get("CNum") == 0]
            loaded = {
                int(r["CNum"]): r.get("CId")
                for u, r in items
                if starts and starts[-1] <= u <= t and _is_finite(r.get("CNum")) and int(r["CNum"]) >= 1
            }
            empty = bool(loaded) and not any(loaded.values())
            if not skipped and not empty:
                continue
            flying = log.flying_mask(np.array([t]))
            up = flying is not None and bool(flying[0])
            total = log.params.get("MIS_TOTAL")
            return [
                make_finding(
                    self.id,
                    Severity.WARN if empty and up else Severity.INFO,
                    "AUTO switched on with an empty mission" if empty else "Mission items skipped as invalid",
                    f"The mode went to AUTO at t={t:.1f}s"
                    + (
                        f" with a mission of {len(loaded)} items that are all blank (CMD.CId 0): there was nothing to fly"
                        if empty
                        else ""
                    )
                    + (
                        f"{'. The' if empty else ', and the'} firmware skipped {len(skipped)} item(s) it does not know "
                        f"(MSG '{skipped[0]}')."
                        if skipped
                        else "."
                    )
                    + (
                        f" MIS_TOTAL is {int(total)}: a count copied from another vehicle's parameters, without its mission, looks like this."
                        if empty and total
                        else ""
                    ),
                    recommendation="Set MIS_TOTAL to 0 or write the mission to the vehicle again, then read it back and compare it "
                    "before switching to AUTO. Leave MIS_TOTAL out when you copy parameters."
                    if empty
                    else "Read the mission back from the vehicle and remove or replace the items this firmware does not support.",
                    time_start_s=t,
                    time_end_s=end if math.isfinite(end) else t,
                    message_types=["MODE"] + (["CMD"] if loaded else []) + (["MSG"] if skipped else []),
                    samples={
                        "blank_items": float(len(loaded) if empty else 0),
                        "skipped": float(len(skipped)),
                    },
                )
            ]
        return []

    def _autotune_not_saved(self, log: FlightLog) -> list[Finding]:
        """AutoTune left before the disarm: its gains are written at the disarm, and only from inside the mode."""
        ev = [(float(r["timestamp"]), r.get("Id")) for r in log.get("EV") if _is_finite(r.get("timestamp"))]
        for a, b in log.armed_intervals():
            here = [(t, i) for t, i in ev if a <= t <= b + SAME_INSTANT_S]
            started = [t for t, i in here if i == AUTOTUNE_INITIALISED]
            off = [
                t
                for t, i in here
                if i == AUTOTUNE_OFF and started and t > started[0] and t < b - SAME_INSTANT_S
            ]
            if not off or any(i == AUTOTUNE_SAVED and t >= started[0] for t, i in ev if t <= b + 1.0):
                continue
            done = any(i == AUTOTUNE_SUCCESS for _, i in here)
            return [
                make_finding(
                    self.id,
                    Severity.WARN if done else Severity.INFO,
                    "AutoTune gains not saved",
                    f"AutoTune started at t={started[0]:.1f}s and was left at t={off[-1]:.1f}s, before the disarm at t={b:.1f}s. "
                    + ("It had finished (EV 33), but" if done else "It had not reported success, and")
                    + " the log has no record of gains saved after that (EV 37): the vehicle flies on the gains it had before. The firmware "
                    "writes the new gains at the disarm, and only for a vehicle still in AutoTune or testing them on the AutoTune switch.",
                    recommendation="To keep a finished tune, land and disarm without leaving AutoTune.",
                    time_start_s=started[0],
                    time_end_s=off[-1],
                    message_types=["EV"],
                    samples={"finished": float(done)},
                )
            ]
        return []

    def _autotune_waited(self, log: FlightLog) -> list[Finding]:
        """Copter: AutoTune flew for a minute or more and hardly gave a twitch, with what it waited for."""
        t, (roll, pitch, yaw) = log.series_many("RATE", ["R", "P", "Y"])
        ta, (des_r, r, des_p, p, des_y, y) = log.series_many(
            "ATT", ["DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"]
        )
        flying = log.flying_mask(t)
        if log.meta.vehicle_kind != "copter" or flying is None or t.size < 2 or not ta.size:
            return []
        on = flying & log.mode_mask(t, {COPTER_AUTOTUNE})
        spent = float(np.minimum(np.diff(t), 1.0)[on[1:]].sum())
        twitches = int(log.mode_mask(log.times("ATUN"), {COPTER_AUTOTUNE}).sum())
        if spent < (TUNE_WAIT_S if twitches else TUNE_STICK_S) or twitches * TUNE_TWITCH_S > spent:
            return []
        off = np.interp(
            t,
            ta,
            np.max([np.abs(wrap_180(r - des_r)), np.abs(p - des_p), np.abs(wrap_180(y - des_y))], axis=0),
        )
        still = (off <= TUNE_LEVEL_DEG) & (np.maximum(np.abs(roll), np.abs(pitch)) <= TUNE_LEVEL_DPS)
        still &= np.abs(yaw) <= TUNE_LEVEL_YAW_DPS
        away: dict[str, tuple[float, str]] = {}
        narrow = []
        held = np.zeros(t.size, dtype=bool)
        for axis, rcmap, default_ch in _STICKS:
            ch = int(log.params.get(rcmap, default_ch))
            trim, dz = (
                log.params.get(f"RC{ch}_TRIM", 1500.0),
                log.params.get(f"RC{ch}_DZ", STICK_DZ_DEFAULT[axis]),
            )
            tr, v = log.series("RCIN", f"C{ch}")
            if dz < STICK_DZ_DEFAULT[axis]:
                narrow.append(f"RC{ch}_DZ {dz:.0f}")
            if tr.size:
                lay = np.interp(t, tr, v)
                out = np.abs(lay - trim) > dz
                held |= out
                away[axis] = (
                    float(out[on].mean()),
                    f"the {axis} stick, at {np.median(lay[on]):.0f} us (RC{ch}_TRIM {trim:.0f}, RC{ch}_DZ {dz:.0f})",
                )
        from .limits import _stick

        gas = _stick(log, t, "RCMAP_THROTTLE", 3)
        if gas is not None:
            dead = min(float(log.params.get("THR_DZ", 100.0)) / 1000.0, 0.4)  # per mille of the travel
            out = np.abs(gas[0] - 0.5) > dead
            held |= out
            away["throttle"] = (
                float(out[on].mean()),
                f"the throttle stick, at {np.median(gas[0][on]):.0%} of its travel (THR_DZ gives {0.5 - dead:.0%} to {0.5 + dead:.0%})",
            )
        axis, (stick, name) = max(away.items(), key=lambda a: a[1][0], default=("", (0.0, "")))
        if spent < TUNE_WAIT_S and stick < TUNE_STICK_SHARE:
            return []
        said = any("failing to level" in str(r.get("Message", "")).lower() for r in log.get("MSG"))
        # The firmware names every 2 s what it waits for (AC_AutoTune::send_step_string): "WFL (Rate(Y)) (19.2 > 15.0)" up to Copter 4.0,
        # "Leveling (Rate(Y) 19.2 > 15.0)" after it.
        named = Counter(m[1] for r in log.get("MSG") if (m := TUNE_WFL.search(str(r.get("Message", "")))))
        ready = np.flatnonzero(np.diff(np.concatenate(([0], (on & still & ~held).astype(int), [0]))))
        waits = sum(t[b - 1] - t[a] >= TUNE_LEVEL_S for a, b in zip(ready[::2], ready[1::2], strict=True))
        if stick >= 0.5:
            why = f"A stick held it back: {name}, was outside its dead zone {stick:.0%} of that time, which counts as the pilot flying."
            advice = (
                "Put the throttle stick in the middle before the switch to AutoTune and leave it there: above the middle the copter climbs "
                "all the while, below it sinks. If it was in the middle, calibrate the radio again."
                if axis == "throttle"
                else "Centre the sticks and their trims (RC calibration), or widen that dead zone, so that a released stick reads as centred."
            )
        elif waits <= twitches or said:
            why = (
                f"The copter did not come to rest: it moved too fast or was too far off its target in {1 - still[on].mean():.0%} of the "
                "records" + (', and the firmware said so ("failing to level").' if said else ".")
            )
            advice = (
                "AutoTune needs a copter that already hovers calmly. Find what shakes it first: an oscillation from the gains it "
                "started with, vibration, a loose frame or wind."
            )
        else:
            why = (
                f"The log shows it calm for {TUNE_LEVEL_S:.1f} s or more {waits} times with the sticks in their dead zones. So a shake too "
                "fast for the record held it back, or a stick that jitters out of its dead zone, which counts as the pilot flying."
                + (f" The dead zone is narrow: {', '.join(narrow)}, and the default is 20." if narrow else "")
            )
            advice = (
                ("Set RCn_DZ of the roll, pitch and yaw channels to 20 or more. " if narrow else "")
                + "Release the sticks while it tunes, with the throttle stick in the middle, and check the gyro for a fast oscillation."
            )
        if named:
            top, n = named.most_common(1)[0]
            why += f" The firmware said {named.total()} times that it waited for a level copter, {n} times because of its {TUNE_WFL_NAMES[top]}."
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"AutoTune waited {f'for the {axis} stick to be centred' if stick >= 0.5 else 'instead of tuning'}: {twitches} test{'' if twitches == 1 else 's'} in {spent:.0f} s",
                f"AutoTune gave {twitches or 'no'} test twitch{'' if twitches == 1 else 'es'} in {spent:.0f} s of flight (ATUN); a tune that runs gives "
                f"one every few seconds. It starts one only after the copter has kept still ({TUNE_LEVEL_DEG:.0f} deg from its target and "
                f"{TUNE_LEVEL_DPS:.0f} deg/s at most) with the sticks released. {why}",
                recommendation=advice,
                time_start_s=float(t[on][0]),
                time_end_s=float(t[on][-1]),
                message_types=["ATUN", "RATE", "ATT", "RCIN"],
                samples={
                    "tests": float(twitches),
                    "autotune_s": round(spent, 1),
                    "stick_share": round(stick, 2),
                },
            )
        ]

    def _autotune_angle_p(self, log: FlightLog) -> list[Finding]:
        """AutoTune kept lowering an angle P: the twitches passed their target angle again and again."""
        t, (axis, step, target, peak, gain) = log.series_many(
            "ATUN", ["Axis", "TuneStep", "Targ", "Max", "SP"]
        )
        out = []
        starts = np.flatnonzero(np.diff(axis) + 10 * np.diff(step)) + 1
        for run in np.split(np.arange(t.size), starts):
            # The twitches go to one side and to the other in turn.
            sides = [
                np.median(peak[k] / target[k]) for k in (run[::2], run[1::2]) if k.size and target[k].all()
            ]
            low = float(gain[run].min(initial=np.inf))
            if (
                len(sides) < 2
                or gain[run[0]] <= 0
                or low > TUNE_ANGLE_P_CUT * gain[run[0]]
                or axis[run[0]] > 1
            ):
                continue
            name, code = (("roll", "RLL"), ("pitch", "PIT"))[int(axis[run[0]])]
            uneven = min(sides) < 1.0 <= max(sides) and max(sides) - min(sides) >= TUNE_ONE_SIDED
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    f"AutoTune cut the {name} angle P from {gain[run[0]]:.1f} to {low:.1f}",
                    f"In {run.size} twitches AutoTune lowered ATC_ANG_{code}_P from {gain[run[0]]:.2f} to {low:.2f} (ATUN.SP). It takes 5% off each "
                    "time a twitch passes its target angle. An angle P that low makes the copter slow to follow the sticks. "
                    + (
                        f"The twitches to one side reached {max(sides):.0%} of the target and those to the other {min(sides):.0%}: something "
                        "pushed the copter to one side, so the measurement and not the copter asked for the cut. Wind does that, a weight "
                        "off the middle, or the lean that holds the position when AutoTune is started from Loiter or PosHold."
                        if uneven
                        else "Wind, a flexing frame or rate gains that still overshoot do that."
                    ),
                    recommendation="Do not keep that angle P. Repeat the tune in calm air, started from AltHold, one axis at a time "
                    "(AUTOTUNE_AXES), with the weight in the middle.",
                    time_start_s=float(t[run[0]]),
                    time_end_s=float(t[run[-1]]),
                    message_types=["ATUN"],
                    samples={"angle_p_start": round(float(gain[run[0]]), 2), "angle_p_low": round(low, 2)},
                )
            )
        return out

    # -- EV: one INFO finding counting key lifecycle events -------------------

    def _event_finding(self, log: FlightLog) -> list[Finding]:
        if not log.has("EV"):
            return []
        key_counts: dict[str, int] = {}
        total = 0
        first_ts: float | None = None
        last_ts: float | None = None
        for rec in log.get("EV"):
            if "Id" not in rec or not _is_number(rec["Id"]):
                continue
            total += 1
            ts = float(rec["timestamp"]) if "timestamp" in rec else None
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            name = ev_name(int(rec["Id"]))
            if name in KEY_EVENT_NAMES:
                key_counts[name] = key_counts.get(name, 0) + 1
        if total == 0:
            return []
        if key_counts:
            parts = ", ".join(f"{k}x{v}" for k, v in sorted(key_counts.items()))
            detail = f"Key lifecycle events: {parts}."
        else:
            detail = "No key lifecycle events (ARMED/DISARMED/LAND) recorded."
        samples: dict[str, float] = {"ev_count": total}
        for k, v in key_counts.items():
            samples[f"ev_{k}"] = v
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Flight events summary",
                f"EV logged {total} event(s). {detail}",
                time_start_s=first_ts,
                time_end_s=last_ts,
                message_types=["EV"],
                samples=samples,
            )
        ]


def _motor_tests(log: FlightLog) -> list[Finding]:
    """The motor tests a ground station ran: which output turned, how far, how long and what the battery gave."""
    from ..snapshot import motor_places, output_channels  # late: snapshot imports from the checks

    asked = [
        (float(r["timestamp"]), float(r["P4"]))
        for r in log.get("MAVC")
        if r.get("Cmd") == CMD_MOTOR_TEST
        and r.get("Res") == RESULT_ACCEPTED
        and _is_finite(r.get("timestamp"))
        and _is_finite(r.get("P4"))
        and r.get("P3")
    ]
    motors = {
        c: m for m, c in output_channels(log).items() if m.startswith("motor") and c in log.fields("RCOU")
    }
    if not asked or not motors:
        return []
    places = motor_places(log)
    t, pwm = log.series_many("RCOU", list(motors))
    tb, amps = log.series("BAT", "Curr", min(log.instances("BAT"), default=None))
    ran = []
    for (at, seconds), after in zip(asked, [a for a, _ in asked[1:]] + [np.inf], strict=True):
        during = (t > at) & (t < min(at + max(seconds, TEST_LEAST_S) + 0.5, after))
        before = (t <= at) & (t > at - TEST_BEFORE_S)
        if not during.any() or not before.any():
            continue
        for (channel, motor), out in zip(motors.items(), pwm, strict=True):
            turning = during & (out > np.min(out[before]) + TEST_RISE_US)
            if not turning.any():
                continue
            start, end = float(t[turning][0]), float(t[turning][-1])
            drawn = amps[(tb >= start) & (tb <= end)]
            place = f"{places[motor]}, " if places.get(motor) else ""
            ran.append(
                (
                    start,
                    end,
                    f"{motor} ({place}{channel}) at up to {np.max(out[turning]):.0f} us for {end - start:.1f} s from t={start:.1f}s"
                    + (f", {np.max(drawn):.1f} A at most" if drawn.size and np.max(drawn) > 0 else ""),
                )
            )
    if not ran:
        return []
    more = len(ran) - TEST_LINES
    return [
        make_finding(
            EventsCheck.id,
            Severity.INFO,
            MOTOR_TEST_TITLE,
            "A ground station turned motors one by one (MAVC, command 209): "
            + "; ".join(line for _, _, line in ran[:TEST_LINES])
            + (f"; and {more} more" if more > 0 else "")
            + ". The output and the current of the whole craft come from the log; whether the motor turned evenly shows only by eye and "
            "ear, or in ESC telemetry.",
            recommendation="Compare the motors at the same output: one that draws far less or more than the others, stutters or starts late "
            "points at its ESC, wiring, bearings or propeller.",
            time_start_s=ran[0][0],
            time_end_s=ran[-1][1],
            message_types=["MAVC", "RCOU"] + (["BAT"] if amps.size else []),
            samples={"tests": len(ran)},
        )
    ]


def _mode_changes(log: FlightLog) -> list[tuple[float | None, str, int | None]]:
    """(time s, mode name, ModeReason) of every MODE record."""
    meta = log.meta
    return [
        (
            float(r["timestamp"]) if _is_finite(r.get("timestamp")) else None,
            label,
            log.mode_reason(r),
        )
        for r in log.get("MODE")
        if (label := _mode_label(r, meta.vehicle_kind)) is not None
    ]


def _mode_label(rec: dict, kind: str | None = None) -> str | None:
    """Decode a MODE record to a human-readable mode name.

    Prefer the numeric ``ModeNum`` decoded via the meta table; fall back to a
    string ``Mode`` field, then to the raw ``Mode`` number.
    """
    if "ModeNum" in rec and _is_number(rec["ModeNum"]):
        return mode_name(int(rec["ModeNum"]), kind)
    if "Mode" in rec:
        val = rec["Mode"]
        if isinstance(val, str) and val:
            return val
        if _is_number(val):
            return mode_name(int(val), kind)
    return None


def _switch_moves(log: FlightLog) -> list[tuple[float, int, int, int]]:
    """(time s, function, position 0-2, source) of every auxiliary switch move that changes how the vehicle flies.

    From AUXF where the firmware writes it (4.1 and later), else from the channels RCn_OPTION or CHn_OPT names.
    """
    if log.has("AUXF"):
        return [
            (float(r["timestamp"]), int(r["function"]), int(r["pos"]), int(r["source"]))
            for r in log.get("AUXF")
            if r.get("function") in FLIGHT_AUX_FUNCTIONS
            and r.get("pos") in (0, 1, 2)
            and r.get("source") in AUXF_SOURCES
            and r.get("result")
            and _is_finite(r.get("timestamp"))
        ]
    out: list[tuple[float, int, int, int]] = []
    for ch in range(5, 17):
        function = int(log.params.get(f"RC{ch}_OPTION", log.params.get(f"CH{ch}_OPT", 0)) or 0)
        t, pwm = (
            log.series("RCIN", f"C{ch}") if function in FLIGHT_AUX_FUNCTIONS else (np.array([]), np.array([]))
        )
        seen = (pwm > RC_PWM_INVALID_LOW_BEFORE_4_3) & (pwm < RC_PWM_INVALID_HIGH)
        # Copter reads no switch while the throttle channel says the link is lost (read_aux_switches, switches.cpp 3.5.7).
        if log.meta.vehicle_kind in ("copter", "heli") and log.params.get("FS_THR_ENABLE"):
            tt, throttle = log.series("RCIN", f"C{int(log.params.get('RCMAP_THROTTLE', 3))}")
            if tt.size:
                seen &= np.interp(t, tt, throttle) >= log.params.get("FS_THR_VALUE", 975.0)
        t, pwm = t[seen], pwm[seen]
        at = np.where(pwm < AUX_SWITCH_PWM_LOW, 0, np.where(pwm > AUX_SWITCH_PWM_HIGH, 2, 1))
        if (
            log.params.get(f"RC{ch}_REVERSED")
            and int(log.params.get("RC_OPTIONS", 0)) & RC_OPTIONS_ALLOW_SWITCH_REV
        ):
            at = 2 - at
        starts = np.flatnonzero(np.r_[True, np.diff(at) != 0]) if t.size else np.array([], dtype=int)
        ends = np.r_[t[starts[1:]], t[-1:]]
        now: int | None = None
        for i, end in zip(starts, ends, strict=True):
            if end - t[i] < SWITCH_DEBOUNCE_S or at[i] == now:
                continue
            if now is not None:
                out.append((float(t[i]), function, int(at[i]), 1))
            now = int(at[i])
        # A build may use an option number for something else (58366_0, a sprayer fork): when no HIGH of a mode switch
        # brought the mode or a refusal, the channel does not work as its option says.
        name = FLIGHT_AUX_FUNCTIONS.get(function, "").upper().replace(" ", "").replace("_", "")
        highs = [m[0] for m in out if m[1] == function and m[2] == 2]
        if highs and name in MODE_NAMES and not any(_mode_answered(log, name, high) for high in highs):
            out = [m for m in out if m[1] != function]
    return out


def _mode_answered(log: FlightLog, name: str, t: float) -> bool:
    """The vehicle was in mode ``name``, took it or was refused a mode within MODE_ANSWER_S of ``t``."""
    if any(
        r.get("Subsys") == ERR_FLIGHT_MODE and abs(float(r.get("timestamp", math.inf)) - t) <= MODE_ANSWER_S
        for r in log.get("ERR")
    ):
        return True
    changes = [(ts, mode.replace("_", "")) for ts, mode, _ in _mode_changes(log) if ts is not None]
    before = [mode for ts, mode in changes if ts <= t - MODE_ANSWER_S][-1:]
    return name in before + [mode for ts, mode in changes if abs(ts - t) <= MODE_ANSWER_S]


def _no_pack_volts(log: FlightLog) -> float | None:
    """The highest voltage of the log when every battery monitor in it read less than a pack can have, else None."""
    volts = [log.series(src, "Volt", i)[1] for src in ("BAT", "CURR") for i in (None, *log.instances(src))]
    top = max((float(v.max()) for v in volts if v.size), default=math.inf)
    return top if top < NO_PACK_V else None


def _refusal(log: FlightLog, t: float, mode: int) -> str | None:
    """Why the firmware refused ``mode`` at ``t``, from its messages or from the one reason that mode has."""
    near = [
        str(r.get("Message", ""))
        for r in log.get("MSG")
        if abs(float(r.get("timestamp", math.inf)) - t) <= SAME_INSTANT_S
    ]
    for text, why in REFUSED_BESIDE.items():
        if any(text in m for m in near):
            return why
    said = [m for text in near if (m := _REFUSED.match(text))]
    text = (said[0]["a"] or said[0]["b"] or "").strip() if said else ""
    if text and not text.startswith(
        "init"
    ):  # "init failed", "initialisation failed" (cut short in the log): no reason
        return REFUSED_WHY.get(text, text)
    kind = log.meta.vehicle_kind
    version = re.search(r"V(\d+)\.", log.meta.firmware_version or "")
    old = version is not None and int(version[1]) < 4
    if kind != "copter" or version is None or not (said or old):  # Copter 3.2 writes no message at all
        return None
    if old and mode in POSITION_ONLY_MODES:
        return REFUSED_WHY["requires position"]
    if mode == MODE_AUTO_COPTER:
        # ModeAuto::init: more than one stored command (the first is home), on the ground one that starts with a takeoff, and up to
        # 3.6 a position as well.
        stored = log.params.get("MIS_TOTAL")
        empty = (
            f" (MIS_TOTAL {stored:g} at the start of the log)" if stored is not None and stored <= 1 else ""
        )
        if old or empty:
            return (
                ("it needs a position estimate (GPS) and " if old else "it needs ")
                + "a stored mission"
                + empty
            )
        return "no mission is loaded, or on the ground one that does not start with a takeoff"
    return None


def position_refused(log: FlightLog) -> bool:
    """Whether the firmware refused a mode for want of a position."""
    return any(
        r.get("Subsys") == ERR_FLIGHT_MODE
        and "timestamp" in r
        and _refusal(log, float(r["timestamp"]), int(r.get("ECode", -1))) == REFUSED_WHY["requires position"]
        for r in log.get("ERR")
    )


def refused_mode_at(log: FlightLog, text: str, t: float) -> bool:
    """``text`` is the message of a refused mode change that an ERR record at ``t`` reports too."""
    return _REFUSED.match(text) is not None and any(
        r.get("Subsys") == ERR_FLIGHT_MODE and abs(float(r.get("timestamp", math.inf)) - t) <= SAME_INSTANT_S
        for r in log.get("ERR")
    )


def fence_breach_landed(log: FlightLog, ts: float) -> bool:
    """The fence breach at ``ts`` cleared (ECode 0) and that flight ended with a disarm on the ground."""
    cleared = any(
        r.get("Subsys") == ERR_FAILSAFE_FENCE and r.get("ECode") == 0 and float(r.get("timestamp", ts)) > ts
        for r in log.get("ERR")
    )
    ends = [
        (float(r["timestamp"]), int(r["Method"]))
        for r in log.get("ARM")
        if r.get("ArmState") == 0
        and _is_finite(r.get("Method"))
        and _is_finite(r.get("timestamp"))
        and float(r["timestamp"]) > ts
    ]
    if not cleared or not ends or not log.flight_state_logged:
        return False
    end, method = min(ends)
    return method != ARM_METHOD_CRASH and end not in {t for t, _ in inflight_disarms(log)}


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_finite(v: object) -> bool:
    return _is_number(v) and math.isfinite(float(v))  # type: ignore[arg-type]


def _mission_disarmed(log: FlightLog, t: float) -> bool:
    """Whether a mission's DO_AUX_FUNCTION item made the disarm at ``t`` (AUXF, Copter/Plane 4.1+)."""
    return any(
        r.get("source") == AUXF_SOURCE_MISSION
        and r.get("function") in DISARMING_AUX
        and abs(float(r.get("timestamp", np.inf)) - t) <= SAME_INSTANT_S
        for r in log.get("AUXF")
    )


def _mavlink_disarm(log: FlightLog, t: float) -> dict | None:
    """The MAVLink command that disarmed the vehicle at ``t``, if the log holds it (MAVC, Copter/Plane 4.0+)."""
    return next(
        (
            r
            for r in log.get("MAVC")
            if r.get("Cmd") == CMD_ARM_DISARM
            and r.get("P1") == 0
            and r.get("Res") == RESULT_ACCEPTED
            and abs(float(r.get("timestamp", math.inf)) - t) <= SAME_INSTANT_S
        ),
        None,
    )


def _airborne_at(log: FlightLog, t: float) -> bool:
    """The land detector had the vehicle flying just before ``t``, and it was not settling on the ground."""
    from ..timeline import lying_after_hits  # late: the timeline reads the checks

    if not log.flight_state_logged:
        return False  # without a land detector record, a landing looks like flight
    flying = log.flying_mask(np.array([t - INFLIGHT_LOOKBACK_S]))
    if flying is None or not bool(flying[0]):
        return False
    if any(hit < t <= end + SAME_INSTANT_S for hit, end in lying_after_hits(log)):
        return False  # the impact had ended the flight
    # Copter writes LAND_COMPLETE_MAYBE (17) as it settles on the ground, so a disarm
    # right after touchdown (the pilot's switch) still reads "flying" a moment before; a
    # land event in the seconds before it means it was on the ground. Every disarm,
    # one in the air included, also writes 17 and 18 at its own instant, because
    # disarming sets the land state (ArduCopter/land_detector.cpp); those are not counted.
    land_events = [
        float(r["timestamp"])
        for r in log.get("EV")
        if r.get("Id") in (17, 18) and _is_number(r.get("timestamp"))
    ]
    if any(t - LAND_EVENT_WINDOW_S <= lt < t - SAME_INSTANT_S for lt in land_events):
        return False
    # A vehicle whose motors stop in the air falls. One near its arming height that kept it stood on the ground.
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    near = (tb >= t - STOOD_BEFORE_S) & (tb <= t + STOOD_AFTER_S)
    armed = [a for a, _ in log.armed_intervals() if a < t]
    if set_down(log, t) or (armed and _stood_through(log, t, tb, alt, armed[-1])):
        return False
    if not armed or not near.any() or tb[near][-1] < t + STOOD_AFTER_S - 1.0:
        return True
    height = float(np.max(alt[near])) - float(np.interp(armed[-1], tb, alt))
    return not (np.ptp(alt[near]) < STOOD_ALT_M and height < DISARM_MIN_HEIGHT_M)


def _felt(log: FlightLog, start: float, end: float) -> np.ndarray:
    """What the first accelerometer read, over FELL_MEAN_S around each of its records from ``start`` to ``end``; empty with too few."""
    ti, axes = log.series_many("IMU", ["AccX", "AccY", "AccZ"], min(log.instances("IMU"), default=None))
    at = ti[(ti >= start) & (ti <= end)]
    if at.size < FELL_MIN_SAMPLES or ti[-1] < end:
        return np.empty(0)
    force = np.sqrt(sum(a**2 for a in axes))
    return np.array([np.mean(force[np.abs(ti - x) <= FELL_MEAN_S / 2]) for x in at])


def set_down(log: FlightLog, t: float) -> bool:
    """A copter whose motors stopped at ``t`` stood on the ground, or dropped on it from less than FLEW_M (SET_DOWN_S)."""
    if log.meta.vehicle_kind not in ("copter", "heli"):
        return False
    felt = _felt(log, t + math.sqrt(2 * FLEW_M / GRAVITY_MSS), t + SET_DOWN_S)
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    around = speed[np.abs(tg - t) <= 1.0]
    return bool(
        felt.size
        and felt.min() >= FELL_ACC
        and felt.max() <= SET_DOWN_ACC
        and (not around.size or np.median(around) < STOOD_SPEED_MS)
    )


def _stood_through(log: FlightLog, t: float, tb: np.ndarray, alt: np.ndarray, armed: float) -> bool:
    """The accelerometer felt the full weight of the vehicle as its motors stopped at ``t``: something else carried it."""
    felt = _felt(log, t, t + FELL_WITHIN_S)
    fell_to = alt[(tb >= t) & (tb <= t + STOOD_AFTER_S)]
    if not felt.size or not fell_to.size:
        return False
    height = float(np.interp(t, tb, alt))
    if felt.min() < FELL_ACC or height - float(np.interp(armed, tb, alt)) >= DISARM_MIN_HEIGHT_M:
        return False
    # Plane sets its barometric height to zero as it disarms, so a drop says nothing there.
    if log.meta.vehicle_kind != "plane" and height - float(np.min(fell_to)) >= STOOD_DROP_M:
        return False
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    around = speed[np.abs(tg - t) <= 1.0]
    # A wing goes on carrying a plane without its motor, so there only the speed tells.
    return bool(np.median(around) < STOOD_SPEED_MS) if around.size else log.meta.vehicle_kind != "plane"


def inflight_disarms(log: FlightLog) -> list[tuple[float, int]]:
    """(time s, ARM.Method) of every disarm the land detector had not cleared (crash disarms excluded).

    Firmware without the ARM message (Copter up to 4.0) says only when it disarmed, not who did it: such a disarm counts
    when a MAVLink command made it (MAVC), or when it dropped a vehicle flying under control.
    """
    from .power import lean_error_before

    if not log.has("ARM"):
        crashed = [float(r["timestamp"]) for r in log.get("ERR") if r.get("Subsys") == ERR_CRASH_CHECK]
        # Copter disarms as it releases the parachute (ArduCopter/crash_check.cpp, parachute_release).
        crashed += [
            t
            for r in log.get("EV")
            if r.get("Id") == EV_PARACHUTE_RELEASED
            and lean_error_before(log, t := float(r["timestamp"]))
            > CRASH_LEAN_DEG  # else it opened in good flight
        ]
        ends = [float(r["timestamp"]) for r in log.get("EV") if r.get("Id") == EV_DISARMED]
        by_command = [t for t in ends if _mavlink_disarm(log, t) and _airborne_at(log, t)]
        return [(t, ARM_METHOD_MAVLINK) for t in by_command] + [
            (t, ARM_METHOD_UNKNOWN)
            for t in ends
            if t not in by_command
            and _airborne_at(log, t)
            and _dropped_from_control(log, t) is not None
            and all(abs(t - c) > 1.0 for c in crashed)
        ]
    out: list[tuple[float, int]] = []
    for rec in log.get("ARM"):
        state, m_raw, ts = rec.get("ArmState"), rec.get("Method"), rec.get("timestamp")
        if (
            not (isinstance(m_raw, (int, float)) and isinstance(ts, (int, float)) and _is_number(state))
            or state != 0
        ):
            continue
        method, t = int(m_raw), float(ts)
        if method in ARM_METHODS_GROUND_OR_CRASH:
            continue
        if _airborne_at(log, t):
            out.append((t, method))
    return out
