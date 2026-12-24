# SPDX-License-Identifier: AGPL-3.0-only
"""Startup & pre-arm message check.

ArduPilot writes human-readable status lines into the ``MSG`` message (field
``Message``) and, on some firmware/GCS combinations, ``STATUSTEXT`` (field
``Text``). Most of these are routine boot chatter (firmware/board banners, frame
detection, sensor initialisation, GPS auto-detect) that says nothing about the
health of the vehicle. A handful, however, are the firmware *itself* reporting a
configuration or health problem: pre-arm refusals, "not calibrated",
inconsistent sensors, mag anomalies, glitches, resets and failsafes.

This check surfaces the *notable* lines and filters out the routine ones, so the
diagnosis quotes exactly what the autopilot said about its own state. It is a
pure text classifier — no thresholds on numeric telemetry — so it always runs
(``requires`` is empty) and simply returns ``[]`` when nothing notable was said.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import height_over_takeoff
from .base import Check, register_check
from .events import EV_PARACHUTE_RELEASED, refused_mode_at
from .firmware import verdict_for
from .gps import why_no_position
from .health import health_owns
from .util import NO_COMPASS_WIRING, make_finding, no_compass_found, wrap_180

# Substrings (case-insensitive) that mark a line as worth surfacing. Order does
# not matter for detection; severity is decided separately below.
NOTABLE_TOKENS: tuple[str, ...] = (
    "arm:",  # also covers the firmware's "PreArm:" tag
    "not calibrated",
    "inconsistent",
    "unhealthy",
    "ground mag anomaly",
    "error",
    "bad ",
    "failed",
    "failsafe",
    " reset",
    "glitch",
    "denied",
    "takeoff blocked",
    # The firmware lost a part of itself, whenever it says so: AP_NavEKF2/3, AC_PolyFence_loader, AP_MotorsUGV, AP_Logger, AP_Scripting,
    # AP_Generator_IE_FuelCell, AP_ExternalAHRS_InertialLabs, ArduSub/failsafe.cpp (Copter-4.0, 4.3, 4.5 and master).
    "not enough memory",
    "insufficent memory",  # spelled so in lua_scripts.cpp
    "fence corrupt",
    "unable to setup motor",
    "unable to setup yaw",
    "stuck thread",
    "io thread died",
    "no io thread heartbeat",
    "logging stopped",
    "exceeded time limit",
    "not healthy",
    "s failure",  # "ILAB: Gyros failure"
    "r failure",  # "ILAB: GNSS receiver failure", not "Airspeed sensor 1 failure", which the sensors check counts
    " critical!",  # "Internal pressure critical!"
)

# What the firmware says at MAV_SEVERITY_WARNING or above when it gives up, ends or takes over something in the air (Copter-4.6.3
# sources: ArduCopter/events.cpp, mode_auto.cpp, mode_rtl.cpp; ArduPlane/parachute.cpp, is_flying.cpp, takeoff.cpp, tailsitter.cpp;
# AP_SmartRTL, AC_PrecLand, AP_AdvancedFailsafe, AP_Mission, AP_ICEngine, AP_MotorsHeli_RSC, AP_Quicktune). Read only in flight.
# Those of them that end the flight or take its thrust or its landing gear away are a warning.
IN_FLIGHT_WARN_TOKENS: tuple[str, ...] = (
    "terminating due to",
    "crash detected",
    "parachute: released",
    "governor fault",
    "engine stop",
    "max crank attempts",
    "gear was not deployed",
    "deepstall: invalid data",
    "is powering off",
)
IN_FLIGHT_TOKENS: tuple[str, ...] = (
    *IN_FLIGHT_WARN_TOKENS,
    # The attitude or the position estimate changed its source: AP_AHRS.cpp, AP_NavEKF2/3_Control.cpp. A note only: of the labelled
    # logs with DCM in the air as many have another cause as have one in the GPS or the EKF, and those carry its own finding.
    "ahrs: dcm active",
    "stopped aiding",
    "no terrain data",
    "target not received",
    "failing to level",
    "smartrtl deactivated",
    "smartrtl unavailable",
    "trying rtl mode",
    "trying land mode",
    "parachute:",
    "precland: target lost",
    "not allowed in this mode",
    "not available in",
    "quicktune aborted",
    "hard landing detected",
    "unable to start",
    "unable to restart landing",
    "missing takeoff cmd",
    "takeoff waypoint required",
    "timeout auto",
    "done, timeout",
    "terrain data missing",
    "avoid: performing action",
    "mission changed, restarted",
)

# A line of the firmware's own failure, whenever it comes (the end of NOTABLE_TOKENS).
FAILURE_TOKENS = NOTABLE_TOKENS[NOTABLE_TOKENS.index("not enough memory") :]

# Of the notable lines, these signals make it a WARN (a real config/health
# problem the firmware refused to ignore). Everything else notable is INFO
# (anomaly auto-corrected, re-alignment, reset, informational failsafe).
WARN_TOKENS: tuple[str, ...] = (
    "error",
    "failed",
    "bad ",
    "denied",
    "not calibrated",
    "takeoff blocked",
    *FAILURE_TOKENS,
)

# Substrings (case-insensitive) that mark a line as ROUTINE boot chatter to be
# ignored even if it happened to brush a notable token.
ROUTINE_TOKENS: tuple[str, ...] = (
    "initialis",
    "initializ",
    "alignment complete",
    " ready",
    "detected as",
    "rcout",
    "rcin",
    "frame:",
    "param space",
    "u-blox",
    "gps 1:",
    "gps 2:",
)

# Refusals that report what the operator set on the ground: the safety button, the stop and disarm switches, the
# transmitter or ground station switched off, the motor interlock, a compass calibration, a mode or a mission the vehicle cannot arm
# with, and a pack the flight has used up. Of the 37 forum logs with one of the last five 13 are healthy flights. AP_Arming runs its checks only while
# disarmed, so one that first comes after the last flight tells how the vehicle was put away and nothing about that flight.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_Arming/AP_Arming.cpp
_PUT_AWAY = re.compile(
    r"arm: *(hardware safety switch|motors? emergency stopped|disarm switch on|(radio|gcs) failsafe on|"
    r"throttle below failsafe|.*mode not armable|motor interlock enabled|compass calibrat|in landing sequence|auto (missing|not in)|"
    r"(prearm: *)?battery (failsafe|\d+ (below minimum|low voltage|low capacity|voltage )))",
    re.IGNORECASE,
)

# Maximum number of findings emitted, and again for the IN_FLIGHT_TOKENS lines that come after them; if more distinct
# notable lines exist we note the overflow on the last finding.
MAX_FINDINGS = 6

TOOK_OFF_M = 1.5  # design choice, as flight_log.FLEW_M

# A refusal repeats every PREARM_DISPLAY_PERIOD (30 s) while it holds, and an arm attempt sends every one at once.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_Arming/AP_Arming.cpp (AP_Arming::update, ::arm)
PREARM_PERIOD_S = 30.0
STICK_CHANNEL = {"ROLL": 1, "PITCH": 2, "THROTTLE": 3, "YAW": 4}  # the RCMAP_* defaults
ROUND_S = 1.0  # design choice: the refusals this close before the last one are of the same round
# Design choice: a battery refusal while the monitor reads less than an emptied lithium cell (2.5 V) is about a pack that is not plugged
# in or not measured (forum log 84469_0: 0.66 V), not about a low one.
NO_PACK_V = 2.5
GONE_AFTER_S = (
    PREARM_PERIOD_S + 5.0
)  # design choice: a round that did not come this long after the last one had nothing to say
NAMED_IN_TITLE, TOLD_BLOCKERS, TOLD_EARLIER = 3, 5, 4  # design choices
BLOCKED_TITLE, BLOCKED_AGAIN_TITLE, BLOCKED_THEN_TITLE = (
    "Would not arm: ",
    "Would not arm again: ",
    "Never armed, last refused for: ",
)
BLOCKED_TITLES = (BLOCKED_TITLE, BLOCKED_AGAIN_TITLE, BLOCKED_THEN_TITLE)
# What a refusal asks for, first match wins: (text, order, what it means, what to do). The order puts a part that failed or was never
# calibrated (0) before a setting (1), the position that often follows from it (2), an attitude or heading
# estimate that needs all of these (3) and what the operator holds in the hand (4).
# From the check_failed calls of Copter-4.6.3, 4.3.8 and 3.6.12: AP_Arming.cpp, ArduCopter/AP_Arming.cpp, ArduPlane/AP_Arming.cpp,
# AP_AHRS.cpp (attitudes_consistent), AP_Compass.cpp (configured), AP_MotorsMulticopter.cpp (arming_checks).
_SENSOR, _SETTING, _POSITION, _ESTIMATE, _OPERATOR = range(5)
_NEEDS_POSITION = "the flight mode or the fence needs a position"
_MEANING: tuple[tuple[str, int, str, str], ...] = (
    (r"accel.* calibration needed|accels? not calibrated", _SENSOR, "an accelerometer has no calibration, or a calibrated IMU was not found at this start", "run the accelerometer calibration; if it was done before, look first for an IMU that no longer answers"),
    (r"calibrated requires reboot|requires reboot|reboot$", _SENSOR, "a new calibration or setting counts only after a restart", "restart the autopilot"),
    (r"compass.*(calibration running|calibrating)", _OPERATOR, "a compass calibration was running", "finish or cancel the compass calibration"),
    (r"compass.* not calibrated", _SENSOR, "a compass in use has no calibration", "calibrate the compass, or switch off the ones not in use (COMPASS_USEx)"),
    (r"compass.* not (healthy|found)", _SENSOR, "a compass in use sends no data", "check the wiring to the compass (often in the GPS module), or switch it off if there is none"),
    (r"compass offsets too high|check mag field", _SENSOR, "the magnetic field is not the Earth's: metal or a magnet close by, or a wrong calibration", "move the vehicle away from metal and concrete, then calibrate the compass again"),
    (r"compasses inconsistent", _SENSOR, "the compasses point in different directions", "check the orientation of the external one (COMPASS_ORIENT), calibrate again, or use only the best one"),
    (r"(accels?|gyros?) inconsistent", _SENSOR, "the IMUs do not agree; they must for 10 s", "keep the vehicle still for 10 s after power-up; if it stays, calibrate the accelerometers or look for a failing IMU"),
    (r"(accels?|gyros?) not (healthy|calibrated)", _SENSOR, "an IMU failed its start or its data stopped", "restart with the vehicle still; if it stays, the sensor is failing"),
    (r"(roll/pitch|yaw) inconsistent", _ESTIMATE, "the attitude estimates differ by more than 10 deg in roll or pitch, or 20 deg in yaw", "keep the vehicle still and wait; if it stays, calibrate the compass and the accelerometers"),
    (r"battery.*failsafe critical >=? ?low", _SETTING, "the critical level of the battery failsafe is not below the low one", "set BATTx_CRT_VOLT and BATTx_CRT_MAH below BATTx_LOW_VOLT and BATTx_LOW_MAH"),
    (r"battery.*(below minimum|low voltage|low capacity|failsafe)", _OPERATOR, "the pack is below the level set for arming, or its failsafe is on", "charge the pack; if it is full, correct the voltage calibration or BATTx_ARM_VOLT and BATTx_LOW_VOLT"),
    (r"battery \d+ unhealthy", _SENSOR, "the battery monitor sends no data", "check its wiring and BATTx_MONITOR"),
    (r"^baro.* not healthy", _SENSOR, "a barometer sends no data", "restart; if it stays, the barometer is failing"),
    (r"rangefinder.* no data", _SENSOR, "a rangefinder is set up but sends nothing", "check its wiring and RNGFNDx_TYPE, or set the type to 0 if there is none"),
    (r"missing takeoff waypoint", _OPERATOR, "the mission does not start with a takeoff", "put a takeoff first, or arm in another mode"),
    (r"airspeed.* not healthy", _SENSOR, "the airspeed sensor sends no data", "check its wiring and ARSPD_TYPE"),
    (r"check fs_thr_value", _SETTING, "RC3_MIN must be more than 10 above FS_THR_VALUE, and FS_THR_VALUE at least 910", "calibrate the radio, then set FS_THR_VALUE below RC3_MIN"),
    (r"motors: check frame class|invalid multicopter frame", _SETTING, "FRAME_CLASS and FRAME_TYPE name no airframe", "set FRAME_CLASS and FRAME_TYPE, then restart"),
    (r"motors: no servox_function", _SETTING, "a motor of this frame has no output", "give each motor an output (SERVOx_FUNCTION 33 and up)"),
    (r"interlock/e-stop conflict", _SETTING, "a motor interlock and an emergency stop switch are both set up", "keep one of the two (RCx_OPTION)"),
    (r"outside fence|vehicle breaching", _POSITION, "the EKF places the vehicle outside its own fence", "check the position and the fence, or switch the fence off (FENCE_ENABLE)"),
    (r"fence (enabled|requires)", _POSITION, _NEEDS_POSITION, "wait for a GPS position, or switch the fence off (FENCE_ENABLE)"),
    (r"yaw not available", _POSITION, "the pair of receivers gave no heading for 15 s", "give both antennas a clear sky, then check the second receiver, the link between the two and their GPS_TYPEs"),
    (r"primary but type 0", _SETTING, "GPS_PRIMARY names a receiver that is switched off", "set GPS_PRIMARY to the receiver that is fitted, or set the GPS_TYPE of the named one"),
    (r"gps_auto_switch", _SETTING, "GPS_AUTO_SWITCH 2 blends two receivers, which this firmware build cannot do", "set GPS_AUTO_SWITCH to 1"),
    (r"gps [2-9]: bad fix", _POSITION, "that receiver has no 3D fix, and each one that is set up must have it", "check its wiring and antenna under a clear sky, or set its GPS_TYPE to 0 if it is not fitted"),
    (r"ahrs: .*gps (speed|horiz|vert|drift|hdop|numsats)", _POSITION, "the EKF's own checks of the GPS still fail", "keep the vehicle still under a clear sky until they pass"),
    (r"high gps hdop", _POSITION, "HDOP is above GPS_HDOP_GOOD", "wait for more satellites under a clear sky"),
    (r"gps.* (still configuring|failing configuration)", _POSITION, "the receiver has not taken the autopilot's settings", "wait a minute; if it stays, check the transmit wire to the GPS"),
    (r"gps and ahrs differ|gps positions differ|gps glitching", _POSITION, "the GPS position jumps or two positions do not agree", "wait under a clear sky; look for something that jams the GPS"),
    (r"gps \d.*not healthy", _POSITION, "its data come late, in gaps or not at all", "check the wiring, the baud rate and the update rate of the GPS"),
    (r"need alt estimate", _SENSOR, "the EKF has no height", "look at the barometer and the EKF findings"),
    (r"ekf (compass|position|velocity|height) variance", _ESTIMATE, "the EKF does not agree with that sensor (FS_EKF_THRESH)", "keep still and wait; look at the EKF findings if it stays"),
    (r"(position estimate|requires position|bad (gps )?(fix|position)|(3d|gps) fix|waiting for home|numsats|not healthy: gps|^gps)", _POSITION, _NEEDS_POSITION, "wait for a GPS position, or arm in a mode without GPS (Copter: Stabilize, AltHold)"),
    (r"(throttle|collective) below failsafe|radio failsafe|rc not found|waiting for rc", _OPERATOR, "the autopilot gets no valid signal of the transmitter", "switch the transmitter on and check the receiver"),
    (r"radio (min too high|max too low)", _SETTING, "the end points of that channel are not those of a calibrated radio", "calibrate the radio (RCx_MIN, RCx_MAX)"),
    (r"too high$|not neutral|non-zero throttle", _OPERATOR, "a stick was not at rest", "let go of the named stick; if it was at rest, calibrate the radio (RCx_TRIM, RCx_MIN)"),
    (r"safety switch", _OPERATOR, "the safety switch was not pressed", "press the safety switch until its light stays on, or set BRD_SAFETY_DEFLT 0 if there is none"),
    (r"emergency stop", _OPERATOR, "the emergency stop switch was on", "switch the emergency stop off"),
    (r"disarm switch", _OPERATOR, "the disarm switch was on", "switch the disarm switch off"),
    (r"interlock enabled", _OPERATOR, "the motor interlock must be off to arm", "switch the motor interlock off, arm, then switch it on"),
    (r"mode not armable|mode does not allow arming", _OPERATOR, "this flight mode does not allow arming", "choose another mode (Copter: Stabilize, AltHold or Loiter)"),
    (r"gcs failsafe", _OPERATOR, "the link to the ground station was lost", "connect the ground station again, or switch FS_GCS_ENABLE off"),
    (r"in landing sequence", _OPERATOR, "the mission still stands in its landing", "set the mission back to its start"),
    (r"ekf attitude is bad", _ESTIMATE, "the EKF has no valid attitude, mostly because the gyro bias is not learned yet", "keep the vehicle still and wait; restart if it stays"),
    (r"(ekf\d? still initiali|ahrs not healthy)", _ESTIMATE, "the attitude estimate had not started", "keep the vehicle still and wait; restart if it stays"),
    (r"dronecan: node .*unhealthy", _SENSOR, "a device on the CAN bus reports a fault of its own", "look the node up in the DroneCAN tool of the ground station: its status text names the fault"),
    (r"proximity sensor", _SENSOR, "the proximity sensor sends no data", "check its wiring and PRX1_TYPE, or set the type to 0 if there is none"),
    (r"mode requires mission", _OPERATOR, "this flight mode flies a mission and none is loaded", "load a mission, or arm in another mode"),
    (r"leaning", _OPERATOR, "the vehicle leaned more than ANGLE_MAX", "put the vehicle level"),
    (r"logging (failed|not started)|no sd card", _SENSOR, "the autopilot could not write its log", "check or format the SD card"),
)  # fmt: skip


def _meaning(body: str) -> tuple[int, str, str]:
    for pattern, order, means, do in _MEANING:
        if re.search(pattern, body, re.IGNORECASE):
            return order, means, do
    return _SETTING, "", ""


# Matches an 8-hex-digit token (board id / silicon serial words).
_HEX8 = re.compile(r"\b[0-9a-fA-F]{8}\b")


def _is_routine(low: str) -> bool:
    """True if a (lowercased) line is routine boot chatter to ignore."""
    if is_arming_failure(low):
        # "PreArm: Compass calibrated requires reboot", "Arm: GPS not ready": the
        # routine tokens below would otherwise swallow a refusal to arm.
        return False
    # "RCInput: Failed to initialise RC function", "Failed to initialize DSP engine": not the "initialised" of a normal boot.
    # A line that starts with SRC= was relayed from another MAVLink system (gh20710_0).
    if "failed to initiali" in low and not low.startswith("src="):
        return False
    for tok in ROUTINE_TOKENS:
        if tok in low:
            return True
    # "calibrated" alone (e.g. "Compass calibrated") is routine, but
    # "not calibrated" is a real problem -> only routine WITHOUT "not ".
    if "calibrated" in low and "not " not in low:
        return True
    # "EKF ... IMU ... initial ..." boot lines (e.g. "initial yaw alignment").
    if "ekf" in low and "imu" in low and "initial" in low:
        return True
    # Board-id / silicon-serial lines: two or more 8-hex-digit tokens, or a
    # line that is mostly hex.
    if len(_HEX8.findall(low)) >= 2:
        return True
    return False


def _in_flight(log: FlightLog, text: str, ts: float | None) -> bool:
    # Plane::crash_detection_update asks for "armed and no longer flying" itself, so at that line the flying state is always off.
    if ts is not None and text.strip().lower().startswith(("crash detected", "hard landing detected")):
        return log.was_armed_at(ts)
    # Without a take-off record every armed moment would count as flight (forum log 65562_0 never took off).
    airborne = log.flying_mask(np.array([ts])) if ts is not None and log.flight_state_logged else None
    return airborne is not None and bool(airborne[0]) and not is_arming_failure(text.strip().lower())


def _gives_up(low: str) -> bool:
    # Plane also says "No Crash Detected!".
    return any(tok in low for tok in IN_FLIGHT_TOKENS) and not low.startswith("no ")


# What AC_AutoTune_Multi was measuring when it gave up (twitching_abort_rate, updating_rate_d_down,
# updating_angle_p_down; Copter-4.6.3).
_AUTOTUNE_FAILURES = {
    "twitch size": "the craft reached the lean limit of the test before its turn rate had peaked and settled, even with the smallest "
    "twitch. It overshoots or answers too slowly: the starting rate gains, the filters or the frame are too far off",
    "rate d gain": "the bounce after a twitch stayed too large down to the smallest D allowed (AUTOTUNE_MIN_D). Gyro noise, a "
    "flexing frame or late ESCs do that",
    "rate p gain": "the craft still passed the target rate, or bounced back too far, at the smallest P allowed. It is very strong "
    "for its weight or bounces for another reason",
    "angle p gain": "the craft still passed the target angle at the smallest angle P allowed. Wind, a flexing frame or rate gains "
    "that overshoot do that",
    "failed to level": "the craft did not hold still between the twitches for long enough. Find what shakes it first",
}


def _autotune_failure(text: str) -> str:
    """What an AutoTune failure line means, and what the firmware does then."""
    low = text.lower()
    if not low.startswith("autotune:") or "failed" not in low:
        return ""
    why = next((w for k, w in _AUTOTUNE_FAILURES.items() if k in low), None)
    return (
        "AutoTune gave up"
        + (f": {why}" if why else "")
        + ". It put the gains from before the tune back, and nothing was saved. "
        + (
            "Set the initial parameters for the propeller and battery, tune the rate gains by hand until quick stick inputs "
            "settle at once, and then run AutoTune again. "
            if why  # these lines are a multicopter's
            else ""
        )
    )


def _is_notable(low: str) -> bool:
    return any(tok in low for tok in NOTABLE_TOKENS)


# Arming-check failures are sent as "PreArm: <reason>" while the checks run before
# arming and "Arm: <reason>" when an arm attempt is refused, both at MAV_SEVERITY_CRITICAL
# (AP_Arming::check_failed, libraries/AP_Arming/AP_Arming.cpp). Only the prefix, not the
# word anywhere in a line, marks one.
ARMING_FAILURE_PREFIXES = ("prearm:", "arm:")
# An ARM record this close to an arm edge is that arm's record.
ARM_RECORD_SLACK_S = 1.0


def is_arming_failure(low: str) -> bool:
    return low.lstrip().startswith(ARMING_FAILURE_PREFIXES)


def _severity(low: str, in_flight: bool) -> Severity:
    if is_arming_failure(low) or (in_flight and any(tok in low for tok in IN_FLIGHT_WARN_TOKENS)):
        return Severity.WARN
    return Severity.WARN if any(tok in low for tok in WARN_TOKENS) else Severity.INFO


@register_check
class StartupMessagesCheck(Check):
    id = "prearm"
    title = "Startup & pre-arm messages"
    category = "config"
    requires: set[str] = set()  # always runs; reads MSG/STATUSTEXT text directly
    description = "Notable startup / pre-arm status lines the firmware logged in MSG/STATUSTEXT."

    def run(self, log: FlightLog) -> list[Finding]:
        notable, repeats = self._collect_notable(log)
        blocked, told = _blocked(log, {text for text, _, _ in notable})
        # "SRC=1/1:PreArm: ..." is the same line, sent on through another link.
        notable = [x for x in notable if re.sub(r"^SRC=\d+/\d+: ?", "", x[0]) not in told]
        if not notable:
            return blocked

        total = len(notable)
        armed = log.armed_intervals()
        over = armed[-1][1] if armed else 0.0  # the end of the last flight, or of the last time it was armed
        if armed and log.flight_state_logged:
            seconds = np.arange(armed[0][0], over, 1.0)
            flying = log.flying_mask(seconds)
            if flying is not None and flying.any():
                over = float(seconds[flying][-1])
        # A long list of startup lines must not push out what the firmware gave up in the air.
        up = [_in_flight(log, text, ts) for text, ts, _ in notable]
        gave_up = [i for i, (text, _, _) in enumerate(notable) if up[i] and _gives_up(text.lower())]
        others = [i for i in range(total) if i not in gave_up]
        kept = {*others[:MAX_FINDINGS], *gave_up[:MAX_FINDINGS]}
        capped = [(*notable[i], up[i]) for i in sorted(kept)]
        findings: list[Finding] = []
        arms = _arm_times(log)
        for idx, (text, ts, sev, in_flight) in enumerate(capped):
            again = repeats.get(text, [])
            label = self._label(_yaw_resets(text, again) or text)
            cleared = _cleared_by(text, ts, arms, log)
            if _blocks_takeoff(text) and _took_off_after(log, ts):
                sev = Severity.INFO
            put_away = (
                cleared is None
                and ts is not None
                and bool(arms)
                and max(arms) < ts
                and bool(_PUT_AWAY.search(text))
            )
            if cleared is not None or put_away:
                sev = Severity.INFO
            kind = "warning" if sev is Severity.WARN else "note"
            landed = not in_flight and ts is not None and bool(armed) and ts > over
            explanation = (
                f'The firmware logged: "{text}". '
                + _again_text(log, text, ts, again)
                + (
                    "Copter holds the motors at idle until every ESC reports TKOFF_RPM_MIN or more"
                    + (", and TKOFF_RPM_MAX at most" if log.params.get("TKOFF_RPM_MAX") else "")
                    + ", and it never left the ground after this. Compare ESC.RPM of each motor with that; no ESC record at all means no "
                    "telemetry. TKOFF_RPM_MIN 0 switches the check off."
                    if sev is Severity.WARN and _blocks_takeoff(text)
                    else f"{_autotune_failure(text)}It came in flight: look at what the vehicle did then."
                    if sev is Severity.WARN and in_flight
                    else "This is a pre-arm / configuration / health message the autopilot "
                    "emitted itself; review it before flying."
                    if sev is Severity.WARN
                    else f"The vehicle armed {f'at {cleared:.1f} s' if ts is not None and cleared > ts else 'after it'}"
                    ", and the firmware arms only once every check it runs "
                    "passes, so the condition had cleared; "
                    + (
                        f"but the same check refused again at {back:.1f} s, after that flight: do not rule it out for that flight."
                        if (back := _refused_again(log, text, cleared)) is not None
                        else "no flight followed."
                        if landed
                        else "it says nothing about the flight that followed."
                    )
                    if cleared is not None
                    else "It first came after the last flight in this log and reports a switch, a link, a mode or the used pack as the vehicle "
                    "stood on the ground. If that switch or failsafe ended the flight, look at the finding about it."
                    if put_away
                    else "It came in flight: look at what the vehicle did then."
                    if in_flight
                    else "This is a status note the autopilot emitted; usually informational "
                    "(an anomaly it auto-corrected, a reset, or an info-level event)."
                )
            )
            samples: dict[str, float] = {"notable_messages": total}
            is_last = idx == len(capped) - 1
            if is_last and total > len(capped):
                explanation += (
                    f" ({total} notable startup/pre-arm message(s) found; showing the first {len(capped)}.)"
                )
                samples["shown"] = len(capped)
            findings.append(
                make_finding(
                    self.id,
                    sev,
                    f"{'In-flight' if in_flight else 'After-flight' if landed else 'Startup'} {kind}: {label}",
                    explanation,
                    time_start_s=ts,
                    message_types=["MSG"],
                    samples=samples,
                )
            )
        return blocked + findings

    def _collect_notable(
        self, log: FlightLog
    ) -> tuple[list[tuple[str, float | None, Severity]], dict[str, list[tuple[float, str]]]]:
        """(distinct notable lines, earliest timestamp, in first-seen order; what came again with another number, by line)."""
        # Map normalised text -> (original text, earliest timestamp, severity).
        seen: dict[str, list] = {}
        order: list[str] = []
        again: dict[str, list[tuple[float, str]]] = {}
        same: dict[tuple[str, bool], str] = {}
        ev_parachute = any(r.get("Id") == EV_PARACHUTE_RELEASED for r in log.get("EV"))
        for text, ts in self._iter_text(log):
            stripped = text.strip()
            if not stripped:
                continue
            low = stripped.lower()
            if not _is_notable(low) and not (_gives_up(low) and _in_flight(log, stripped, ts)):
                continue
            if verdict_for(stripped) is not None:
                continue  # reported by the firmware-verdicts check
            if ts is not None and refused_mode_at(log, stripped, ts):
                continue  # reported by the events check, with the mode and the reason
            if health_owns(stripped):
                continue  # internal errors and watchdog lines: the health check decodes them
            if is_arming_failure(low) and not low.split(":", 1)[1].strip():
                continue  # a bare "PreArm:" (the reason went out in a separate line)
            if _is_routine(low):
                continue
            key = stripped
            if key not in seen and ts is not None and _EKF_NOTE.match(stripped):
                # The same note of another EKF core, or with another angle, is one line with the first.
                key = same.setdefault((_NUMBER.sub("#", stripped), _in_flight(log, stripped, ts)), stripped)
                if key in seen:
                    again.setdefault(key, []).append((ts, stripped))
                    continue
            if key not in seen:
                in_flight = _gives_up(low) and _in_flight(log, stripped, ts)
                sev = _severity(low, in_flight)
                if low == "parachute: released" and ev_parachute:
                    sev = Severity.INFO  # Copter disarms with it, and the events check says so
                seen[key] = [stripped, ts, sev]
                order.append(key)
            else:
                # Keep the earliest timestamp for a repeated line.
                prev_ts = seen[key][1]
                if ts is not None and (prev_ts is None or ts < prev_ts):
                    seen[key][1] = ts
                elif ts is not None and _EKF_NOTE.match(stripped):
                    again.setdefault(key, []).append((ts, stripped))
        return [tuple(seen[k]) for k in order], again

    @staticmethod
    def _iter_text(log: FlightLog):
        """Yield (text, timestamp) from MSG (Message) and STATUSTEXT (Text)."""
        for rec in log.get("MSG"):
            val = rec.get("Message")
            if isinstance(val, str):
                ts = float(rec["timestamp"]) if "timestamp" in rec else None
                yield val, ts
        for rec in log.get("STATUSTEXT"):
            val = rec.get("Text")
            if isinstance(val, str):
                ts = float(rec["timestamp"]) if "timestamp" in rec else None
                yield val, ts

    @staticmethod
    def _label(text: str) -> str:
        """Short label for the finding title (the message, trimmed)."""
        clean = text.strip().replace("\r", " ").replace("\n", " ")
        clean = " ".join(clean.split())
        return clean if len(clean) <= 80 else clean[:77] + "..."


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# Status notes the EKF code repeats for each core or each reset ("EKF3 IMU1 MAG0 ground mag anomaly, yaw re-aligned").
_EKF_NOTE = re.compile(r"EKF\d? (?:IMU\d+ .*(?:re-aligned|reset)|yaw reset)", re.I)
# QuadPlane::check_yaw_reset (ArduPlane/quadplane.cpp, ArduPlane-4.1.0; later versions write an EV instead): the EKF's own figure, in degrees.
_YAW_RESET = re.compile(r"EKF yaw reset (-?\d+(?:\.\d+)?)$")
# Design choice: past this the message is not the turn the vehicle's heading made (79479_0: 141 against 11).
YAW_RESET_OFF_DEG, YAW_RESET_WITHIN_S = 20.0, 0.5


def _yaw_resets(text: str, again: list[tuple[float, str]]) -> str | None:
    """ "EKF yaw reset, 36 times, up to 7.1 deg", or None for any other note or a single reset."""
    turns = [abs(float(m[1])) for x in (text, *(a for _, a in again)) if (m := _YAW_RESET.match(x))]
    return f"EKF yaw reset, {len(turns)} times, up to {max(turns):.1f} deg" if len(turns) > 1 else None


def _again_text(log: FlightLog, text: str, ts: float | None, again: list[tuple[float, str]]) -> str:
    """What the notes joined to ``text`` add to it, and for a lone yaw reset how far the heading did move."""
    if again and _YAW_RESET.match(text):
        t, top = max([(ts or 0.0, text), *again], key=lambda x: abs(float(x[1].rsplit(" ", 1)[1])))
        return (
            f"{len(again)} more came until t={again[-1][0]:.1f} s, the largest at t={t:.1f} s ({top.rsplit(' ', 1)[1]} deg): the heading "
            "estimate was reset each time, by a switch to another EKF core or to a new alignment. "
        )
    if again:
        return f"The same came {len(again)} more time(s) until t={again[-1][0]:.1f} s, from this or another EKF core. "
    m = _YAW_RESET.match(text)
    if m is None or ts is None:
        return ""
    when, yaw = log.series("ATT", "Yaw")
    near = yaw[np.abs(when - ts) <= YAW_RESET_WITHIN_S]
    moved = float(np.abs(wrap_180(near - near[0])).max()) if near.size else None
    if moved is None or abs(float(m[1])) - moved <= YAW_RESET_OFF_DEG:
        return ""
    return f"That is the angle the EKF gave; the heading in the log (ATT.Yaw) moved by only {moved:.0f} deg at that moment. "


def _refused_again(log: FlightLog, text: str, armed_at: float) -> float | None:
    """When two sources that disagreed before the flight from ``armed_at`` ("DCM Roll/Pitch inconsistent 24 deg") did after it."""
    if "inconsistent" not in text:
        return None

    def reason(line: str) -> str:
        return _NUMBER.sub("#", line.split(":", 1)[-1]).strip().lower()

    over = next(
        (b for a, b in log.armed_intervals() if a <= armed_at + ARM_RECORD_SLACK_S and b > armed_at), None
    )
    if over is None:
        return None
    return next(
        (
            ts
            for line, ts in StartupMessagesCheck._iter_text(log)
            if ts is not None
            and ts > over
            and is_arming_failure(line.strip().lower())
            # The log cuts a line at 64 characters, "Arm:" leaves less of it than "PreArm:".
            and (reason(line).startswith(reason(text)) or reason(text).startswith(reason(line)))
        ),
        None,
    )


def _tail(log: FlightLog, t: float) -> int:
    """How many seconds of this log after ``t`` hold a record of the attitude."""
    times = log.times("ATT")
    return int(np.unique(np.floor(times[times > t])).size)


def _checks_repeat(log: FlightLog) -> bool:
    """Whether the arming checks speak on their own: Copter always, the others from 4.3 on (AP_Arming::update)."""
    version = re.search(r"(\d+)\.(\d+)\.", log.meta.firmware_version or "")
    return (
        log.meta.vehicle_kind in ("copter", "heli")
        or version is None
        or (int(version[1]), int(version[2])) >= (4, 3)
    )


def _blocked(log: FlightLog, notable: set[str]) -> tuple[list[Finding], set[str]]:
    """(one finding on what still kept the vehicle from arming at its last refusal, the lines it speaks for).

    Only refusals after the last disarm: one before an arm had cleared. After a flight only those that are new and that no switch explains.
    """
    arms = _arm_times(log)
    if not arms and log._said_armed(-np.inf, np.inf) is not None:
        return [], set()  # it armed, at a time the log does not tell
    # One inside an armed stretch came after a disarm the log missed; run() tells it as a line of its own.
    since = log.armed_intervals()[-1][1] if arms else -np.inf
    lines = [
        (ts, text.strip())
        for text, ts in StartupMessagesCheck._iter_text(log)
        if ts is not None and text.strip()
    ]
    before = {text for ts, text in lines if ts <= since}
    lines = [(ts, text) for ts, text in lines if ts > since and is_arming_failure(text.lower())]
    lines.sort(key=lambda x: x[0])  # the firmware's own order within a round
    if arms:
        lines = [(ts, text) for ts, text in lines if text not in before and not _PUT_AWAY.search(text)]
    # (time, "PreArm" or "Arm", reason); a line without a reason sent it separately.
    said = [
        (ts, tag, " ".join(body.split()))
        for ts, text in lines
        for tag, _, body in (text.partition(":"),)
        if body.strip()
    ]
    if not said:
        return [], set()
    last = said[-1][0]
    seen: dict[
        str, tuple[float, float, str]
    ] = {}  # by the text without its numbers: first, last, newest wording
    for ts, _, body in said:
        key = re.sub(r"\d+(\.\d+)?", "#", body)
        seen[key] = (seen.get(key, (ts,))[0], ts, body)
    now = sorted((x for x in seen.values() if x[1] >= last - ROUND_S), key=lambda x: _meaning(x[2])[0])
    earlier = [x for x in seen.values() if x[1] < last - ROUND_S]
    if all(health_owns(f"PreArm: {b}") for _, _, b in now):
        # Internal errors and crash dumps: the health check decodes them. What was gone by then does not lead before it.
        return [], notable & {text for ts, text in lines if ts < last - ROUND_S}
    tail = _tail(log, last)
    # An "Arm:" refusal comes only with an attempt, so silence after it tells nothing.
    by_attempt = ("Arm",) if _checks_repeat(log) else ("Arm", "PreArm")
    gone = tail >= GONE_AFTER_S and any(tag not in by_attempt and ts >= last - ROUND_S for ts, tag, _ in said)
    attempts = sorted({round(ts) for ts, tag, _ in said if tag in by_attempt})
    # Said in one round only, before the next was due, while the craft had just come down: nothing shows that it lasted.
    once = (
        bool(arms)
        and not attempts
        and not gone
        and said[0][0] >= last - ROUND_S
        and last - since < PREARM_PERIOD_S
    )

    root = why_no_position(log, last) if any(_meaning(b)[1] == _NEEDS_POSITION for _, _, b in now) else None
    names, parts, todo = [], [], []
    for _, _, body in now:
        _, means, do = _meaning(body)
        # Copter leaves the GPS out of its checks in a mode that needs none, Plane does not.
        do = (
            do
            if log.meta.vehicle_kind in ("copter", "heli")
            else do.split(", or arm in a mode without GPS")[0]
        )
        do = do.replace("BRD_SAFETY_DEFLT", log.param_name("BRD_SAFETY_DEFLT", "BRD_SAFETYENABLE"))
        if (unread := _no_pack_read(log, body, last)) is not None:
            means, do = unread
        if re.match(r"compass.* not (healthy|found)", body, re.IGNORECASE) and no_compass_found(log):
            means = "no compass was found when the autopilot started: every COMPASS_DEV_ID is 0 and this log holds no compass data"
            do = NO_COMPASS_WIRING
        if (
            re.match(r"gps \d.*not healthy", body, re.IGNORECASE)
            and (off := _primary_gps_off(log)) is not None
        ):
            means, do = off
        if (end := re.match(r"(roll|pitch|throttle|yaw) radio (min|max)", body, re.IGNORECASE)) is not None:
            stick, which = end[1].upper(), end[2].upper()
            key = f"RC{log.params.get(f'RCMAP_{stick}', STICK_CHANNEL[stick]):.0f}_{which}"
            if key in log.params:
                bound = "at most 1300" if which == "MIN" else "at least 1700"
                means = f"{key} is {log.params[key]:g}, and the firmware wants {bound}"
        if root and means == _NEEDS_POSITION:
            names.append(f"{body} ({root[0]})")
            parts.append(f'"{body}": {root[1]}')
            do = root[2]
        else:
            names.append(body)
            parts.append(f'"{body}"' + (f": {means}." if means else "."))
        if do and do not in todo:
            todo.append(do)
    more = len(names) - NAMED_IN_TITLE
    title = (
        BLOCKED_THEN_TITLE if gone and not arms else BLOCKED_AGAIN_TITLE if arms else BLOCKED_TITLE
    ) + "; ".join(names[:NAMED_IN_TITLE])
    title += f" (+{more} more)" if more > 0 else ""
    text = (
        (
            f"{last - since:.0f} s after the disarm the arming checks, which run on their own while it is disarmed, named this once "
            f"(t={last:.1f}s). They repeat what still stands every {PREARM_PERIOD_S:.0f} s and the log ends before that, so nothing "
            "shows that it lasted. "
            if once
            else f"After its last flight in this log the firmware refused to arm at t={last:.1f}s"
            if arms
            else ""
        )
        or f"This log records no arming. The firmware refused it, the last time at t={last:.1f}s"
    ) + (
        ""
        if once
        else f" ({len(attempts)} attempt(s) to arm were refused). "
        if attempts
        else "; no line tells of an attempt to arm, as the checks also run on their own while it is disarmed. "
    )
    text += (
        f"The checks were silent for the {tail} s of records that followed, so nothing more was in the way then. It last named: "
        if gone
        else ""
        if once
        else "What still stood in the way then: "
    )
    text += " ".join(parts[:TOLD_BLOCKERS])
    if len(parts) > TOLD_BLOCKERS:
        text += f" And {len(parts) - TOLD_BLOCKERS} more."
    if earlier:
        text += " Said earlier and no longer in the last round: " + "; ".join(
            f'"{b}" (last at {t:.0f} s)' for _, t, b in earlier[-TOLD_EARLIER:]
        )
        text += "."
    text += " A check that fails can hide the next one, so another message may follow once this is corrected."
    steps = " ".join(f"{d[0].upper()}{d[1:].rstrip('.')}." for d in todo[:TOLD_BLOCKERS])
    finding = make_finding(
        StartupMessagesCheck.id,
        Severity.INFO if gone or once else Severity.WARN,
        title,
        text,
        recommendation=steps or "Look the message up on the pre-arm page and correct what it names.",
        time_start_s=min(x[0] for x in now),
        time_end_s=last,
        message_types=["MSG"],
        samples={
            "refused_attempts": len(attempts),
            "still_blocking": len(now),
            "cleared_before": len(earlier),
        },
    )
    finding.related += [
        f"prearm: {b}, t={a:.1f}s" + (f" to {t:.1f}s" if t > a else "") for a, t, b in sorted(seen.values())
    ]
    return [finding], notable & {text for _, text in lines}


def _primary_gps_off(log: FlightLog) -> tuple[str, str] | None:
    """(meaning, what to do) when GPS_PRIMARY names a receiver that is switched off, else None.

    AP_GPS::is_healthy then returns false for every receiver, however good its data (Copter-4.3.8 to 4.6.3).
    """
    primary = log.params.get("GPS_PRIMARY")
    if primary not in (0, 1):
        return None
    n = int(primary) + 1
    key = log.param_name(f"GPS{n}_TYPE", "GPS_TYPE" if n == 1 else "GPS_TYPE2")
    if log.params.get(key) != 0:
        return None
    return (
        f"GPS_PRIMARY is {primary:g}, which names receiver {n}, and {key} is 0, so there is no such receiver. The firmware then calls every "
        "receiver unhealthy, however good its data",
        f"set GPS_PRIMARY to {2 - n}, the receiver that is fitted, or set {key} if there is a second one",
    )


def _no_pack_read(log: FlightLog, body: str, t: float) -> tuple[str, str] | None:
    """(meaning, what to do) of a battery refusal while the monitor read less than any pack holds, else None."""
    named = re.match(r"battery (\d+)\b.*(below minimum|low voltage|failsafe)", body, re.IGNORECASE)
    if named is None:
        return None
    src, inst = "BAT" if log.has("BAT") else "CURR", int(named[1]) - 1
    tb, volts = log.series(src, "Volt", inst if inst in log.instances(src) else None)
    read = volts[(tb > t - ROUND_S) & (tb <= t + 1.0)]
    if not read.size or (inst and inst not in log.instances(src)) or float(np.median(read)) >= NO_PACK_V:
        return None
    b = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
    return (
        f"the monitor reads {float(np.median(read)):.2f} V, which is no pack: it is not plugged in or its voltage is not measured",
        f"plug the battery in; if it was, check the wire from the power module and {b}MONITOR, {b}VOLT_PIN and {b}VOLT_MULT. On "
        "USB alone this message is normal",
    )


def _blocks_takeoff(text: str) -> bool:
    return text.strip().lower().startswith("takeoff blocked")


def _took_off_after(log: FlightLog, ts: float | None) -> bool:
    """Whether the vehicle rose TOOK_OFF_M after ``ts``; True without a barometer to tell."""
    t = log.times("ATT")
    height = height_over_takeoff(log, t) if t.size else None
    return height is None or bool((height[t > (ts or 0.0)] >= TOOK_OFF_M).any())


def _arm_times(log: FlightLog) -> list[float]:
    """When the vehicle armed, from the armed intervals."""
    return [a for a, _ in log.armed_intervals()]


def _cleared_by(text: str, ts: float | None, arms: list[float], log: FlightLog) -> float | None:
    """The arming time that cleared an arming refusal logged before it, else None.

    The firmware sends a "PreArm:"/"Arm:" refusal only for a check it runs, and arms only once
    every check it runs passes (AP_Arming::arm), so a refusal followed by an arm had cleared,
    whatever ARMING_CHECK leaves out. A forced arm (ARM.Forced 1, the GCS skipping the checks)
    clears nothing.
    """
    if ts is None or not is_arming_failure(text.strip().lower()):
        return None
    # >=: a log opening on the refusal starts its armed span there (FlightLog._opening_arm_time).
    later = [a for a in arms if a >= ts]
    if not later:
        return None
    forced = [
        r.get("Forced")
        for r in log.get("ARM")
        if r.get("ArmState") == 1 and abs(float(r.get("timestamp", -1e9)) - later[0]) <= ARM_RECORD_SLACK_S
    ]
    return None if 1 in forced else later[0]
