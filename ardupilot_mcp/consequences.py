# SPDX-License-Identifier: AGPL-3.0-only
"""Estimator rejections that began while the aircraft was already out of control.

A tumbling aircraft makes the EKF's innovations jump: the IMU sees rates and accelerations
far outside normal flight and the GPS velocity no longer matches the prediction, so the
velocity, position and compass test ratios cross 1.0. An EKF rejection that begins inside
an attitude-tracking failure (or within ``SLACK_S`` of its end) began after the loss of
control, so it cannot have caused it. It stays in the report as a WARN that says so,
instead of a CRITICAL that reads as a second, independent fault.

The same holds after motors stop driving: the aircraft drops, and the fall moves it in a way
the EKF's prediction did not expect. A thrust-loss CRITICAL counts for its first seconds only: the
craft may fly on for minutes with a weak motor (one forum log, 233 s).

Design choice; the loss of control is the attitude check's CRITICAL (for Copter, the
firmware's own loss-of-control line of 30 deg held for 1 s) or the esc check's CRITICAL for
motors that lost power while still commanded, or an attitude WARN whose roll, pitch or lean
error passed the firmware's 30 deg loss-of-control angle without holding it for 1 s (a growing
oscillation crosses zero every swing).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from .checks.attitude import (
    GUST_TXT,
    LEAN_CRIT_DEG,
    LEVEL_AGAIN_S,
    NO_LIFT_FLOWN_M,
    NOISE_TITLE,
    OSC_AT_LOSS,
    SLUGGISH_TITLE,
    STALL_TITLE,
    TONE_MIN_SAMPLES,
    TONE_TITLE,
    TONE_WIN_S,
    TURNED_TXT,
    flew_on_level,
    height_over_takeoff,
)
from .checks.calibration import (
    BACKWARDS_TITLE,
    BOARD_WRONG_TITLE,
    COLLECTIVE_REVERSED_TITLE,
    NOSE_FALLS_TITLE,
    NOSE_RISES_TITLE,
    ROLLS_AGAINST_TITLE,
    RUDDER_REVERSED_TITLE,
    SURFACE_TITLES,
    TRIM_AT_END_TITLE,
    UNANSWERED_TITLE,
)
from .checks.compass import HEADING_TITLE, INTERFERENCE_TITLE
from .checks.config import RC_RETURN_DISARM_TITLE, STICK_ARM_TITLE
from .checks.ekf import (
    CRIT_RATIO,
    EXTNAV_TITLE,
    LANE_BARO_TITLE,
    LANE_JUMP_TITLE,
    LEFT_BOTH_TITLE,
    RUNAWAY_TITLE,
)
from .checks.esc import FORWARD_POWER_LOSS_TITLE, POWER_LOSS_TITLE
from .checks.events import DISARMED_TITLE, ERR_CRASH_CHECK, INTERLOCK_TITLE, MOTOR_STOP_TITLE
from .checks.firmware import BATTERY_FAILSAFE_TITLE, GPS_GLITCH_TITLE
from .checks.gps import (
    ALT_RUNAWAY_TITLE,
    LATE_EKF_FOLLOW_S,
    MODE_REASON_EKF_FAILSAFE,
    NOT_BACK_NOTE,
    SILENT_FROM_TXT,
    STOPPED_TITLE,
    VZ_LAG_TITLE,
)
from .checks.health import FROZEN_TITLE
from .checks.integrity import CUT_UNDER_CONTROL_TITLE
from .checks.motors import (
    NO_HEADROOM_TITLE,
    NO_LIFT_TITLE,
    SPIN_IN_FLIGHT_TITLE,
    UNDERPOWERED_TITLE,
    VANE_TITLE,
    ZERO_CLIMB_TITLE,
)
from .checks.param_audit import (
    COLLECTIVE_RANGE_TITLE,
    DEAD_INTEGRATOR_TITLE,
    HEIGHT_SOURCE_TITLE,
    LOW_ANGLE_GAIN_TITLE,
    LOW_MAH_TITLE,
    UNTUNED_TITLE,
    WEAK_PITCH_TITLE,
    WEAK_ROLL_TITLE,
)
from .checks.power import (
    CELL_EMPTY_V,
    DROP_TILT_DEG,
    FEED_CUT_TITLE,
    LEVEL_NEVER_READ_TITLE,
    LOW_VOLTAGE_TITLE,
    OVERLOAD_TITLE,
    PER_CELL_CRIT_V,
)
from .checks.rcin import (
    DROP_TITLE,
    FLEW_ON_S,
    IDLE_IN_AIR_TITLE,
    JUMP_TITLE,
    PLANE_FAILSAFE_TITLE,
    PROTOCOL_TITLE,
    THROTTLE_CUT_TITLE,
    ZERO_TITLE,
    short_radio_loss_landed,
)
from .checks.sensors import (
    AIRSPEED_DEAD_TITLE,
    AIRSPEED_JUMP_TITLE,
    BARO_JUMP_TITLE,
    GYRO_TITLE,
    airspeed_jumps_in,
)
from .checks.thrust_loss import (
    CRASH_CHECK_ANGLE_DEVIATION_DEG,
    DROPPED_CORNER_TITLE,
    THRUST_LOSS_CHECK_MINIMUM_THROTTLE,
    THRUST_LOSS_CHECK_TRIGGER_SEC,
    corner_geometry,
)
from .checks.util import flown_after, wrap_180
from .checks.vibration import COLLECTIVE_SWING_TITLE, SECONDARY_NOTE, primary_imu
from .flight_log import FlightLog
from .model import Finding, Severity
from .timeline import HIT_CALM_S

# Design choice: the EKF answers a barometer jump within this long.
BARO_JUMP_ACTS_S = 1.0
# Design choice: an airspeed that jumped AIRSPEED_JUMPS_N times in the AIRSPEED_JUMPS_S before a plane lost its attitude was in every
# surface command of that time (forum log gh7188_0; the other forum log with such a sensor, 32941_0, kept its attitude).
AIRSPEED_JUMPS_S, AIRSPEED_JUMPS_N = 10.0, 3
# Design choice: an EKF rejection up to this long after a loss of control ends still
# belongs to it (the test ratios are filtered and lag the motion).
SLACK_S = 2.0
# Design choice: an attitude loss is the thrust loss's consequence only when it starts within
# this long of the thrust loss beginning. On the real logs the linked ones start 1.0-2.1 s after
# it; the next one starts 18.9 s after, while thrust boost was still logged, a separate event.
THRUST_LOSS_ATTITUDE_S = 5.0
# Design choice: ... or as it ends, when it had run for no longer than this: 10 to 20 s on the three forum logs that did so
# (83521_0, 72610_0, 137629_0). A longer one is several boosts in one finding (144361_0, six over 333 s).
THRUST_LOSS_HELD_S = 60.0
# The controller saturates a dead motor in answer to the lean it causes, so the attitude error can
# pass its limit one 10 Hz sample earlier; the jolt of the failure shakes the IMU before either.
THRUST_LOSS_LEAD_S, THRUST_LOSS_SHAKE_S = 0.1, 0.5
# Design choice: a craft falls toward a motor when the lean is within 45 deg of its direction (0.92 and 0.87 on 129381_0 and
# 61014_1).
TOWARD_CORNER = 0.7
# VIBE is what is left of the accelerometer above a 5 Hz filter: AP_INERTIAL_SENSOR_ACCEL_VIBE_FLOOR_FILT_HZ,
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_InertialSensor/AP_InertialSensor.h
VIBE_FLOOR_HZ = 5.0
# Design choice: the swing explains the vibration when it runs through this much of it (0.96 or more on the three forum logs
# labelled with the oscillation, 0.63 or less on the five labelled with something else or not at all).
SWING_COVERS = 0.9
# Design choice: no IMU sits further than this from the axis the body swings about; those three need 0.3 to 0.5 m.
SWING_ARM_M = 1.0
# Design choice (docs/SOURCES.md): this much of the sideways acceleration has to go with the turn rate.
SWING_IS_SHAKE = 0.8
# Design choice: a navigation fault that ended this long before the loss of control, or had been
# running this long before it, was flown through.
SURVIVED_GAP_S, SURVIVED_RUN_S = 10.0, 60.0
# Design choice: a quad has at most two motors on one side, so three numbers in the thrust-loss messages are not one
# weak motor, nor one side.
MOTORS_NAMED_MIN = 3
# Design choice: a pack cut off this soon after a motor's thrust was lost went as the craft came down. Three forum logs have the two
# within 3.1 s (103707_1, 129529_0, 134401_0), each with a jolt or a hard hit at the cut.
FEED_CUT_FALL_S = 10.0
SAME_RECORD_S = 0.1  # BAT and POWR are written at 10 Hz
# The firmware reports a lost RC link RC_FS_TIMEOUT (1 s) after the last good frame.
RC_REPORT_S = 1.0
# The motors findings in which the craft is already turning over or spinning.
TUMBLE_TITLES = ("Tipped over at takeoff", "Yaw spin against the controller")
# Design choice: a released stick that demands this lean or more on the axis that was lost explains the loss.
TRIM_LEAN_DEG = 10.0
# The findings that say a pack was low, the clearest first.
LOW_PACK_TITLES = ("critical voltage", BATTERY_FAILSAFE_TITLE, "FAILSAFE_BATT", "low-voltage threshold")
# A loss of attitude that names no cause, and the firmware's word on it.
BARE_LOSS = re.compile(r"Attitude tracking failure \((roll|pitch|roll and pitch)\)")
CORNER_SUFFIX = re.compile(r" as motor (\d+) lost thrust$")
CRASH_REPORT_TITLE = "Firmware detected a crash and disarmed"
# The findings that report the RC link loss itself (rcin, firmware and events checks).
RADIO_MODE_TITLE = "Mode changed by radio failsafe"
RC_LOSS_TITLES = {
    "RC signal loss",
    "Firmware triggered a radio failsafe",
    "Radio failsafe: no action taken",
    "Error: FAILSAFE_RADIO (ECode 1)",
    RADIO_MODE_TITLE,
}
# The findings that report satellites or a fix lost in flight, of one receiver or several.
# Design choice: the antenna no longer faces the sky at a lean of SKY_LEAN_DEG or more in the SKY_LEAN_S before the loss. On the
# benchmark logs it was 76 to 157 deg in a fall and 13 deg or less where the label names the GPS.
SKY_LEAN_DEG, SKY_LEAN_S = 60.0, 3.0
GPS_LOSS_TITLE = re.compile(r"GPS\d* lost 3D fix during the flight|Low GPS\d* satellite count, min \d+")
# CRITICAL findings that take the attitude control with them while they run (and SLACK_S after):
# (check, title part, what the attitude finding says about it).
RUNNING_FAULTS = (
    (
        "power",
        FEED_CUT_TITLE,
        "the battery feed was cut (see that finding): without power no motor holds the attitude.",
    ),
    (
        "power",
        "critical voltage",
        "the battery fell below its critical voltage and while it was still there: a collapsing battery cannot "
        "turn the motors fast enough to hold the attitude, so fix the power first.",
    ),
    (
        "rcin",
        "RC signal loss",
        "every RC channel dropped together and was flown as real stick input (see the RC finding), which "
        "commands full deflection with the throttle down.",
    ),
    (
        "motors",
        "Yaw spin against the controller",
        "the yaw began to spin against the controller (see that finding): the spin uses up the motors' "
        "authority, so fix what turned it first.",
    ),
    (
        "motors",
        "Tipped over at takeoff",
        "the copter began to tip over against the controller (see that finding): the correction turned it over "
        "instead of holding it, so check the motor order and directions first.",
    ),
    (
        "vibration",
        COLLECTIVE_SWING_TITLE,
        "the collective began to swing from end to end (see that finding): a rotor whose pitch runs up and down like that "
        "leaves neither height nor attitude to hold.",
    ),
    (
        "health",
        FROZEN_TITLE,
        "the motor outputs froze (see that finding): the controller asked for a correction that never reached them.",
    ),
    (
        "esc",
        "Motors lost power while still commanded",
        "the motors lost power while still commanded (see that finding): without them nothing holds the attitude.",
    ),
    (
        "esc",
        FORWARD_POWER_LOSS_TITLE,
        "the forward motor lost power (see that finding): without thrust the plane can only trade height for speed, "
        "and it gets too slow to be held.",
    ),
    (
        "attitude",
        "Attitude tracking failure",
        "the attitude was lost on another axis (see that finding): the same loss of control, not a second fault.",
    ),
)
TRANSITION_FAILED_TITLE = "QuadPlane transition to forward flight failed"
# Findings that begin while another is under way (or up to SLACK_S after it) and follow from it:
# ((check, title part), (cause's check, title part), what the finding says about it). Severity stays.
RUNNING_CAUSES = (
    (
        ("power", "board voltage (Vcc) low"),
        ("power", FEED_CUT_TITLE),
        "after the battery feed was cut (see that finding): the board ran on until the capacitors behind the break were empty.",
    ),
    (
        ("attitude", "The craft went over"),
        ("motors", "Tipped over at takeoff"),
        "into the tip-over at takeoff (see that finding): the same fall, not a second one.",
    ),
    (
        ("thrust_loss", "Thrust loss on motor"),
        ("motors", "Tipped over at takeoff"),
        "into the tip-over at takeoff (see that finding), before which no correction had been seen to work. A motor that gives no "
        "thrust and motors in the wrong order look the same then: check the order and the directions first, then this motor.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("ekf", LANE_JUMP_TITLE),
        "after the attitude estimate had jumped at an EKF lane switch (see that finding): the controller answered a turn that "
        "never happened.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("motors", VANE_TITLE),
        "after a control flap had reached the end of its travel (see that finding): nothing was left to turn the craft back.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("sensors", GYRO_TITLE),
        "after a gyro failed (see that finding): the attitude estimate turned with it and the controller answered a turn "
        "that never happened.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("rcin", IDLE_IN_AIR_TITLE),
        "after the motors had gone to idle in the air (see that finding): nothing was left to hold the attitude.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("rcin", DROP_TITLE),
        "after a switch to Stabilize or Acro with the stick down (see that finding): the motors were at idle, where "
        "they hold the attitude only weakly.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("rcin", PROTOCOL_TITLE),
        "after the RC receiver's signal was read as another protocol (see that finding): the stick values the autopilot flew were "
        "no longer the pilot's.",
    ),
    (
        ("integrity", "in the air and under control"),
        ("power", "Sudden voltage drop"),
        "after the pack voltage collapsed (see that finding), which took the autopilot's supply with it.",
    ),
    # The rate loops pass the shaking on to the motors, and the mixer serves roll and pitch before yaw: it caps
    # yaw at the room they leave, at least MOT_YAW_HEADROOM (AP_MotorsMatrix::output_armed_stabilizing, yaw_allowed).
    (
        ("motors", "Yaw spin against the controller"),
        ("vibration", "vibration"),
        "into critical vibration: the rate controllers pass the shaking on to the motors, and the mixer gives roll "
        "and pitch the thrust range first, so little is left to hold the yaw. Fix the vibration first, then check "
        "the motor directions if the copter still spins.",
    ),
    (
        ("firmware", "Firmware reported EKF variance"),
        ("gps", "lost 3D fix"),
        "into the loss of the GPS fix: without a position the EKF failsafe is the expected answer, so fix the GPS.",
    ),
    (
        ("thrust_loss", "Thrust loss"),
        ("esc", "Motors lost power"),
        "after the motors lost their power (see that finding): the same failure, seen from the lift that went.",
    ),
    # The output patterns and Copter::thrust_loss_check see a motor at maximum without its thrust, not why.
    (
        ("thrust_loss", "Thrust loss"),
        ("power", "critical voltage"),
        "after the battery fell below its critical voltage: a collapsing battery cannot turn any motor at full speed, "
        "and the one driven hardest runs out first. Fix the power before looking at that motor.",
    ),
    (
        ("thrust_loss", "Thrust loss"),
        ("power", FEED_CUT_TITLE),
        "after the battery feed was cut (see that finding): no motor turns without it, so do not look at that motor first.",
    ),
    # The IO processor drives the outputs and decodes the RC receiver (AP_IOMCU).
    (
        ("esc", "Motors lost power"),
        ("health", FROZEN_TITLE),
        "after the motor outputs froze: with the IO processor down, the ESCs lose their signal and stop.",
    ),
    (
        ("rcin", "RC signal loss"),
        ("health", FROZEN_TITLE),
        "after the motor outputs froze: the same IO processor reads the RC receiver.",
    ),
    # SLT_Transition::update leaves TRANSITION_AIRSPEED_WAIT only above AIRSPEED_MIN (ArduPlane/quadplane.cpp).
    (
        ("firmware", TRANSITION_FAILED_TITLE),
        ("param_audit", "at full throttle"),
        "after the plane had reached full forward throttle and was still too slow: the transition ends only above "
        "that airspeed, so the forward thrust is what failed (see that finding).",
    ),
    # With the throttle at zero the mixer still raises the average output to make room for roll and pitch, as far as
    # throttle_avg_max allows (AP_MotorsMatrix::output_armed_stabilizing, throttle_thrust_best_rpy): MOT_THST_HOVER times a share of up
    # to ATC_THR_MIX_MAX, in a manual mode ATC_THR_MIX_MAN and that only with air mode on (AC_AttitudeControl_Multi::get_throttle_avg_max).
    (
        ("motors", ZERO_CLIMB_TITLE),
        ("attitude", "Rate controller output oscillates"),
        "into an oscillation of the rate controller's output (see that finding), which adds lift: the mixer raises the average "
        "motor output to make room for those corrections even with the throttle closed. Quiet the oscillation, and check "
        "MOT_THST_HOVER, which sets how far the mixer may raise it, and MOT_SPIN_MIN, below which no motor goes.",
    ),
    # AC_FENCE_TYPE_ALT_MAX is 1 (AC_Fence.h).
    (
        ("events", "FAILSAFE_FENCE (ECode 1)"),
        ("motors", ZERO_CLIMB_TITLE),
        "after a climb that a closed throttle did not stop (see that finding): it carried the copter through the "
        "fence's ceiling.",
    ),
    (
        ("events", "in flight"),
        ("motors", ZERO_CLIMB_TITLE),
        "after the start of a climb that a closed throttle did not stop (see that finding): stopping the motors was the "
        "only way left to bring it down.",
    ),
    (
        ("motors", ZERO_CLIMB_TITLE),
        ("attitude", "Uncommanded roll"),
        "into a roll oscillation (see that finding), which adds lift: the mixer raises the average motor output to make room for "
        "those corrections even with the throttle closed. Quiet the oscillation first.",
    ),
    (
        ("motors", ZERO_CLIMB_TITLE),
        ("attitude", "Uncommanded pitch"),
        "into a pitch oscillation (see that finding), which adds lift: the mixer raises the average motor output to make room for "
        "those corrections even with the throttle closed. Quiet the oscillation first.",
    ),
    # A controller that takes down for up drives its motors to the end of their range against the lean it reads.
    (
        ("motors", ZERO_CLIMB_TITLE),
        ("calibration", BOARD_WRONG_TITLE),
        "after arming with a wrong board orientation (see that finding): the controller read an attitude the craft did not have, and "
        "its corrections kept the motors up. Set the orientation first.",
    ),
    (
        ("motors", "Yaw spin against the controller"),
        ("calibration", BOARD_WRONG_TITLE),
        "after arming with a wrong board orientation (see that finding): turned over, the gyro reads the yaw the other way round, "
        "so every correction adds to the spin. Set the orientation before looking at a motor.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("ekf", RUNAWAY_TITLE),
        "after the vehicle was armed with an EKF velocity that had run away (see that finding): a mode that holds a position leans "
        "against that velocity while the vehicle still stands on the ground, and tips it over.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("param_audit", "Attitude lost at zero throttle"),
        "after the throttle had been closed in Stabilize (see that finding): at the bottom of the stick the motors only idle, and "
        "nothing holds the attitude.",
    ),
    (
        ("attitude", "Attitude tracking failure"),
        ("param_audit", "past its slew limit"),
        "after the throttle had jumped to its maximum in one step (see that finding): full thrust and motor torque at hardly any "
        "airspeed, where the surfaces cannot hold the plane.",
    ),
    # The EKF carries its height with the accelerometers between the readings of the height sensor.
    (
        ("ekf", LEFT_BOTH_TITLE),
        ("vibration", ""),
        "into critical vibration (see that finding): accelerometers that are shaken or clip pull the height along. Fix the "
        "vibration first.",
    ),
    # The lane with the shaken accelerometers had tilted its horizon; the switch to another shows by how much.
    (
        ("ekf", LANE_JUMP_TITLE),
        ("vibration", "Elevated Vibe"),
        "into critical vibration (see that finding): a lane that integrates shaken accelerometers loses the horizon, and the switch "
        "to another lane shows by how much. Fix the vibration first.",
    ),
    (
        ("integrity", CUT_UNDER_CONTROL_TITLE),
        ("vibration", "Elevated Vibe"),
        "into critical vibration that had not stopped (see that finding): shaking like that works loose the parts, the plugs and "
        "the card. Fix the vibration first, then look at the supply.",
    ),
    (
        ("integrity", CUT_UNDER_CONTROL_TITLE),
        ("rcin", ZERO_TITLE),
        "after the mode had begun to fly the sticks at zero, and it still did (see that finding): the craft followed that demand "
        "away at speed, so it may have hit something. Rule that out before looking for a power loss.",
    ),
    # Altitude-holding modes fly the EKF height, not the barometer (AC_PosControl).
    (
        ("events", "in flight"),
        ("ekf", "height variance (SH)"),
        "after the EKF began to reject the barometer, and it still did. If the mode was one that holds altitude, it "
        "flew the EKF's height and not the real one, and the stop may have been the pilot's answer to a craft that "
        "no longer followed the throttle stick. Look at the height estimate first.",
    ),
)
# Causes that stay from the moment they are found. Design choice: the runaway velocity acts at the lift-off that follows, 9 s after
# the arming on gh29384_0; a vehicle that has flown for this long has its velocity back.
OPEN_ENDED_S = {BOARD_WRONG_TITLE: float("inf"), RUNAWAY_TITLE: 30.0}
# Design choice: an oscillation is found in windows of a few seconds, so it may be dated this much after what it did.
OSC_WINDOW_LEAD_S = 0.5
# What a hard hit knocks out: a plug, an antenna, a receiver. Design choice: 1.5 s, since Copter waits RC_FS_TIMEOUT (1 s
# by default) before it reports the link lost.
HIT_LOSS_S = 1.5
# These findings start at the last good sample, so the hit may come up to one sample (GPS: 5 Hz) after that.
HIT_SAMPLE_S = 0.2
HIT_LOSSES = (
    ("power", "Sudden voltage drop"),
    ("power", "Battery reached critical voltage"),
    ("gps", "GPS lost 3D fix"),
    ("gps", "Low GPS satellite count"),
    ("rcin", "RC signal loss"),
)
# Checks whose CRITICAL is a loss of control: attitude lost, or motors that stopped driving
# (the esc check's other CRITICAL, a plane's forward motor, leaves the plane gliding under control).
LOSS_OF_CONTROL_CHECKS = {
    "attitude": "the loss of attitude control",
    "esc": "the loss of motor power",
    "events": "the disarm in flight",
}


# Design choice: a loss of control goes on after its finding ends until the vehicle flies on its targets again, but for
# no more than this. In the forum logs what followed in the same fall came 2.3 to 6.8 s after the finding's end.
FALL_S = 10.0
# Design choice: a tumbling vehicle does not stay within 15 deg of its targets for this long.
FALL_OVER_S = 2.0


def _leaned(log: FlightLog, start: float, end: float) -> bool:
    """Whether the vehicle was more than the crash check's angle off its roll or pitch target in that time."""
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    off = np.maximum(np.abs(wrap_180(r - dr)), np.abs(p - dp))[(t >= start) & (t <= end)]
    return not off.size or float(off.max()) > CRASH_CHECK_ANGLE_DEVIATION_DEG


def _until_level(log: FlightLog | None, end: float) -> float:
    """When the vehicle was back on its attitude targets after ``end``, or FALL_S later (or the disarm) if it was not."""
    if log is None:
        return end
    last = min(next((b for a, b in log.armed_intervals() if a <= end <= b), end), end + FALL_S)
    while end < last and not flew_on_level(log, end, FALL_OVER_S):
        end = min(end + 1.0, last)
    return end


def _loss_of_control(
    findings: list[Finding], log: FlightLog | None = None
) -> list[tuple[float, float, str, Finding]]:
    """(start, end, what, finding) for every loss-of-control finding."""
    out = [
        (
            f.evidence.time_start_s,
            _until_level(log, f.evidence.time_end_s or f.evidence.time_start_s),
            LOSS_OF_CONTROL_CHECKS[f.check_id],
            f,
        )
        for f in findings
        if f.check_id in LOSS_OF_CONTROL_CHECKS
        and f.severity == Severity.CRITICAL
        and (
            f.check_id != "events" or f.title.startswith((DISARMED_TITLE, MOTOR_STOP_TITLE, INTERLOCK_TITLE))
        )
        and f.title != FORWARD_POWER_LOSS_TITLE
        and f.evidence.time_start_s is not None
    ]
    # An attitude warning whose roll/pitch error went past the firmware's loss-of-control
    # angle was out of control too, even when an oscillation kept it from holding 1 s.
    out += [
        (
            f.evidence.time_start_s,
            f.evidence.time_end_s or f.evidence.time_start_s,
            "the attitude excursion",
            f,
        )
        for f in findings
        if f.check_id == "attitude"
        and f.severity == Severity.WARN
        and f.evidence.time_start_s is not None
        and _peak_tilt_error(f) >= LEAN_CRIT_DEG
    ]
    return out


def downgrade_rejections_after_loss_of_control(
    findings: list[Finding], log: FlightLog | None = None
) -> list[Finding]:
    """EKF CRITICALs that began during a loss-of-control CRITICAL, or as a motor lost its thrust, become WARNs that say so."""
    windows = [(a, b, what) for a, b, what, _ in _loss_of_control(findings, log)]
    # A craft may fly on for minutes with a weak motor, so only the first seconds count, as for the attitude.
    windows += [
        (a, min(b, a + THRUST_LOSS_ATTITUDE_S - SLACK_S), "a motor lost its thrust")
        for f in findings
        if f.check_id == "thrust_loss"
        and f.severity == Severity.CRITICAL
        and (a := f.evidence.time_start_s) is not None
        and (b := f.evidence.time_end_s) is not None
    ]
    if not windows:
        return findings
    for f in findings:
        t = f.evidence.time_start_s
        estimator = f.check_id == "ekf" or f.title == "Firmware reported EKF variance"
        if not estimator or f.severity != Severity.CRITICAL or t is None:
            continue
        hit = [(a, what) for a, b, what in windows if a < t <= b + SLACK_S]
        if not hit:
            continue
        onset, what = min(hit)
        f.severity = Severity.WARN
        f.explanation += (
            f" It began {t - onset:.1f} s after {what} at t={onset:.1f}s, so it cannot have "
            "caused it: an aircraft out of control makes the estimator's innovations jump."
        )
        f.evidence.samples["after_loss_of_control_s"] = round(t - onset, 1)
    return findings


def downgrade_rc_loss_after_loss_of_control(
    findings: list[Finding], log: FlightLog | None = None
) -> list[Finding]:
    """An RC loss reported well inside a loss of control, or a motor's thrust loss, did not start it: a WARN."""
    windows = [
        (a, b, what) for a, b, what, f in _loss_of_control(findings, log) if f.severity == Severity.CRITICAL
    ]
    windows += [
        (
            f.evidence.time_start_s,
            min(
                f.evidence.time_end_s,
                f.evidence.samples.get("message_s", f.evidence.time_start_s) + THRUST_LOSS_ATTITUDE_S,
            ),
            "the thrust loss",
        )
        for f in findings
        if f.check_id == "thrust_loss"
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
        and f.evidence.time_end_s is not None
    ]
    for f in findings:
        t = f.evidence.time_start_s
        if f.title not in RC_LOSS_TITLES or f.severity != Severity.CRITICAL or t is None or f.explained_by:
            continue
        if any(f.title in other.explained_by for other in findings):
            continue
        if (
            f.evidence.samples.get("occurrences", 1.0) > 1.0
            or f.evidence.samples.get("loss_windows", 1.0) > 1.0
        ):
            continue  # the link was lost at other times too
        hit = [
            (a, what)
            for a, b, what in windows
            if a + RC_REPORT_S < t <= b + SLACK_S
            and not (t > b and log is not None and flew_on_level(log, b))
        ]
        if hit:
            onset, what = min(hit)
            f.severity = Severity.WARN
            f.explanation += (
                f" It came {t - onset:.1f} s after {what} began at t={onset:.1f}s, so it did not start it: a tumbling "
                "or crashed vehicle loses its link."
            )
            f.evidence.samples["after_loss_of_control_s"] = round(t - onset, 1)
    return findings


def downgrade_gps_loss_after_loss_of_control(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """A GPS fix or satellite count first lost during a loss of control, by a craft on its side, did not start it: a WARN."""
    windows = [
        (a, b, what) for a, b, what, f in _loss_of_control(findings, log) if f.severity == Severity.CRITICAL
    ]
    for f in findings:
        # The firmware's glitch message may have joined it; the loss itself counts.
        t = f.evidence.samples.get("lost_from_s", f.evidence.time_start_s)
        if f.check_id != "gps" or f.severity != Severity.CRITICAL or t is None or f.explained_by:
            continue
        if not GPS_LOSS_TITLE.fullmatch(f.title) or f.evidence.samples.get("loss_windows", 1.0) > 1.0:
            continue
        if any(f.title in other.explained_by for other in findings):
            continue
        hit = [(a, what) for a, b, what in windows if a < t <= b + SLACK_S]
        ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
        tilt = np.degrees(np.arccos(np.cos(np.radians(roll)) * np.cos(np.radians(pitch))))
        lean = float(tilt[(ta >= t - SKY_LEAN_S) & (ta <= t)].max(initial=0.0))
        if hit and lean >= SKY_LEAN_DEG:
            onset, what = min(hit)
            f.severity = Severity.WARN
            f.explanation += (
                f" It came {t - onset:.1f} s after {what} began at t={onset:.1f}s, so it did not start it: the vehicle had "
                f"leaned {lean:.0f} deg by then, and its antenna no longer faced the sky."
            )
            f.evidence.samples["after_loss_of_control_s"] = round(t - onset, 1)
    return findings


def downgrade_voltage_drop_after_loss_of_control(findings: list[Finding]) -> list[Finding]:
    """A sudden voltage drop during a loss of control, with no current reading to clear the load, is a WARN.

    The mixer throws the motors to full output to win the attitude back, which sags any pack. So is one on a vehicle
    that had already tipped over, with or without a current reading, when a CRITICAL finding says what tipped it.
    """
    upsets = [
        (u.evidence.time_start_s, u)
        for u in findings
        if u.check_id in ("attitude", "motors", "thrust_loss", "esc", "health")
        and u.severity == Severity.CRITICAL
        and u.evidence.time_start_s is not None
    ]
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id == "power" and f.severity == Severity.CRITICAL and t is not None:
            first = max(((a, u) for a, u in upsets if a < t), key=lambda h: h[0], default=None)
            if first and f.evidence.samples.get("lean_error_before_deg", 0.0) > DROP_TILT_DEG:
                f.severity = Severity.WARN
                f.explanation += (
                    f" It came {t - first[0]:.1f} s after the control was lost ({first[1].title.lower()}, t={first[0]:.1f}s), "
                    f"when the vehicle was already more than {DROP_TILT_DEG:.0f} degrees off its target, so it did not "
                    "start the upset."
                )
                continue
            if (
                f.title == FEED_CUT_TITLE
                and first
                and first[1].check_id == "thrust_loss"
                and t - first[0] <= FEED_CUT_FALL_S
            ):
                f.severity = Severity.WARN
                f.explanation += (
                    f" It came {t - first[0]:.1f} s after a motor had lost its thrust ({first[1].title.lower()}, "
                    f"t={first[0]:.1f}s) and the copter was coming down, so the supply went with the crash and did not start it."
                )
                continue
        if (
            f.check_id != "power"
            or f.severity != Severity.CRITICAL
            or t is None
            or f.evidence.samples.get("load_compensated") != 0.0
        ):
            continue
        hit = [(a, what) for a, b, what, _ in _loss_of_control(findings) if a < t <= b + SLACK_S]
        if hit:
            onset, what = min(hit)
            f.severity = Severity.WARN
            f.explanation += (
                f" It came {t - onset:.1f} s after {what} at t={onset:.1f}s, while the motors were being driven hard to "
                "recover, and the log has no current reading to tell sag under that load from a failing pack."
            )
    return findings


def downgrade_losses_after_hit(findings: list[Finding], hits: list[float]) -> list[Finding]:
    """A supply, GPS or RC link that was lost within HIT_LOSS_S after a hard hit was knocked out by it: a WARN, never the onset."""
    drops = [f.evidence.time_start_s for f in findings if f.check_id == "power" and "voltage drop" in f.title]
    for f in findings:
        t = f.evidence.time_start_s
        key = next((k for c, k in HIT_LOSSES if c == f.check_id and k in f.title), None)
        if key is None or f.severity == Severity.INFO or t is None:
            continue
        if f.evidence.samples.get("loss_windows", 1.0) > 1.0:
            continue  # it was lost at other times too
        hit = next((h for h in hits if t - HIT_LOSS_S <= h <= t + HIT_SAMPLE_S), None)
        if hit is None:
            continue
        if key.endswith("critical voltage") and not any(
            d is not None and hit - HIT_SAMPLE_S <= d <= hit + HIT_LOSS_S for d in drops
        ):
            continue  # it sank there: the pack was running empty
        f.severity = Severity.WARN
        f.explanation += (
            f" It came with a hard hit: the accelerometer jolted at t={hit:.1f}s after a calm flight (IMU), so the hit is what "
            "disturbed it and it did not start the crash. Look at what happened before that moment."
        )
        f.evidence.samples["hit_s"] = round(hit, 2)
    return findings


def downgrade_transition_flown_home(
    findings: list[Finding], armed: list[tuple[float, float]], hits: list[float]
) -> list[Finding]:
    """A failed QuadPlane transition after which the aircraft landed softly, disarmed and was armed again is a WARN."""
    for f in findings:
        t = f.evidence.time_start_s
        if f.title != TRANSITION_FAILED_TITLE or f.severity != Severity.CRITICAL or t is None:
            continue
        if f.evidence.samples.get("occurrences", 1.0) > 1.0:
            continue
        end = next((b for a, b in armed if a <= t <= b), None)
        if end is None or not any(a > end for a, _ in armed) or any(t < h <= end for h in hits):
            continue
        # Any other critical finding up to that disarm, a crash message or a lost attitude, means it did not just land.
        if any(
            g is not f
            and g.severity == Severity.CRITICAL
            and (g.evidence.time_start_s is None or t <= g.evidence.time_start_s <= end + SLACK_S)
            for g in findings
        ):
            continue
        f.severity = Severity.WARN
        f.explanation += (
            f" The firmware's answer worked: the aircraft came down on its VTOL motors, was disarmed at {end:.0f}s without a "
            "critical finding, and was armed again later in this log. The transition still has to be fixed."
        )
        f.evidence.samples["disarmed_s"] = round(end, 1)
    return findings


def link_position_rejections_to_late_gps(findings: list[Finding]) -> list[Finding]:
    """EKF position rejections the GPS update-rate finding traced to its late frames name it."""
    for gps in findings:
        if gps.check_id != "gps" or not gps.evidence.samples.get("ekf_rejections_linked"):
            continue
        g0, g1 = gps.evidence.time_start_s, gps.evidence.time_end_s
        if g0 is None or g1 is None:
            continue
        for f in findings:
            t = f.evidence.time_start_s
            if f.check_id != "ekf" or "position variance (SP)" not in f.title or t is None:
                continue
            if g0 - LATE_EKF_FOLLOW_S <= t <= g1 + LATE_EKF_FOLLOW_S and gps.title not in f.explained_by:
                f.explained_by.append(gps.title)
                f.explanation += (
                    f" It began while the GPS was delivering late frames ({gps.title.lower()}), and the EKF's "
                    "position rejections followed those frames, so the receiver is the cause to fix first."
                )
    return findings


def link_velocity_rejections_to_late_vz(findings: list[Finding]) -> list[Finding]:
    """EKF velocity rejections while the receiver in use reports its vertical velocity late name it."""
    late = [
        f for f in findings if VZ_LAG_TITLE in f.title and f.evidence.samples.get("in_use_share", 1.0) > 0.5
    ]
    for f in findings:
        if late and f.check_id == "ekf" and "velocity variance (SV)" in f.title:
            f.explained_by.append(late[0].title)
            f.explanation += (
                " The receiver in use reports its vertical velocity late (see that finding), which differs from the "
                "EKF's own whenever the climb rate changes."
            )
    return findings


def link_rejections_to_gps_height(findings: list[Finding]) -> list[Finding]:
    """EKF CRITICALs that begin while the GPS the EKF takes its height from gives a wrong one name it and that setting."""
    # the title is the same for a rangefinder as the source
    setting = next(
        (f for f in findings if f.title == HEIGHT_SOURCE_TITLE and "makes GPS" in f.explanation), None
    )
    for gps in findings:
        if ALT_RUNAWAY_TITLE not in gps.title or gps.severity != Severity.CRITICAL:
            continue
        g0, g1 = gps.evidence.time_start_s, gps.evidence.time_end_s
        for f in findings:
            t = f.evidence.time_start_s
            if (
                f.check_id != "ekf"
                or f.severity != Severity.CRITICAL
                or None in (t, g0, g1)
                or "(SM)" in f.title
            ):
                continue
            if g0 <= t <= g1 and gps.title not in f.explained_by:  # type: ignore[operator]
                f.explained_by.append(gps.title)
                if setting is not None:
                    f.explained_by.append(setting.title)
                    if setting.severity == Severity.INFO:
                        setting.severity = Severity.WARN
                        setting.explanation += (
                            " In this flight the GPS altitude was wrong, and the EKF followed it."
                        )
                f.explanation += (
                    " It began while the GPS, the EKF's height source, was giving a wrong solution (see the GPS "
                    "altitude finding): the EKF was rejecting that receiver, so fix the GPS or the height source first."
                )
    return findings


def link_compass_rejection_to_interference(findings: list[Finding]) -> list[Finding]:
    """An EKF compass rejection, or a rejection after the EKF took its heading from that compass on the way up, names
    motor interference on a compass in use, past CompassMot's limit.

    In CompassMot's grey zone the interference is information, until the EKF rejects that compass (CRITICAL).
    """
    rejected = any(
        f.check_id == "ekf" and "(SM)" in f.title and f.severity == Severity.CRITICAL for f in findings
    )
    for cause in findings:
        if not cause.title.startswith(INTERFERENCE_TITLE) or cause.evidence.samples.get("ekf_unused"):
            continue
        if cause.severity == Severity.INFO:
            if not rejected:
                continue
            cause.severity = Severity.WARN
            cause.explanation += " In this flight the EKF rejected the compass, so here it is too much."
        for f in findings:
            if f.check_id == "ekf" and "(SM)" in f.title and f.severity != Severity.INFO:
                f.explained_by.append(cause.title)
                if "motor current moves this vehicle's compass" in f.explanation:
                    continue  # a second compass
                f.explanation += (
                    f" The motor current moves this vehicle's compass by {cause.evidence.samples['interference_pct']:.0f}% "
                    "of its field (see that finding), which is what the EKF then rejects."
                )
            turned = f.evidence.samples.get("yaw_realigned_s_before")
            if f.check_id == "ekf" and turned is not None and f.severity != Severity.INFO:
                f.explained_by.append(cause.title)
                f.explanation += (
                    f" The motor current moves that compass by {cause.evidence.samples['interference_pct']:.0f}% of its field "
                    "(see that finding)."
                )
    return findings


# Design choice: two checks that read one moment from different messages (10 Hz) can be a sample apart.
SAME_SAMPLE_S = 0.1
VIBE_COMPENSATION_TITLE = "Firmware switched on vibration compensation"


def link_rejections_to_vibration(findings: list[Finding]) -> list[Finding]:
    """An EKF velocity, position or height CRITICAL that begins during critical vibration names it.

    The EKF integrates the accelerometers: shaken past their range or aliased, they report motion
    that did not happen, and the GPS and barometer then disagree with the prediction.
    """
    for shake in findings:
        s0, s1 = shake.evidence.time_start_s, shake.evidence.time_end_s
        if shake.check_id != "vibration" or shake.severity != Severity.CRITICAL or s0 is None or s1 is None:
            continue
        for f in findings:
            t = f.evidence.time_start_s
            if f.check_id != "ekf" or f.severity != Severity.CRITICAL or t is None or "(SM)" in f.title:
                continue
            if s0 - SAME_SAMPLE_S <= t <= s1 and shake.title not in f.explained_by:
                f.explained_by.append(shake.title)
                f.explanation += (
                    f" It began {max(t - s0, 0.0):.1f} s into critical vibration ({shake.title.lower()}): the EKF integrates the "
                    "accelerometers, so shaken ones make its prediction disagree with the GPS and the barometer. "
                    "Fix the vibration first."
                )
    return findings


def link_rejections_to_vibration_trigger(findings: list[Finding]) -> list[Finding]:
    """EKF CRITICALs on a lane the firmware's vibration test caught shaking name the vibration, now CRITICAL.

    ``vibration_trigger_s`` (ekf check) is set only when the vibration came first and the vehicle flew on, so
    neither a crash nor a loss of control reads as the cause.
    """
    for f in findings:
        t = f.evidence.samples.get("vibration_trigger_s")
        shakes = [
            v
            for v in findings
            if v.check_id == "vibration" and v.evidence.samples.get("imu") == f.evidence.samples.get("imu")
        ]
        if f.check_id != "ekf" or f.severity != Severity.CRITICAL or t is None or not shakes:
            continue
        # The firmware's test is vertical, so among equals the vertical axis is named.
        cause = max(shakes, key=lambda v: (v.severity.rank, "VibeZ" in v.title))
        if cause.severity != Severity.CRITICAL:
            cause.severity = Severity.CRITICAL
            cause.explanation = cause.explanation.replace(SECONDARY_NOTE, "") + (
                f" The EKF lane flying the vehicle used this IMU. At t={t:.1f}s, with the vibration already high, its "
                "height and climb rate had run away from the sensors that correct them for over 1 s, the test on which the "
                "firmware switches on vibration compensation, so this vibration did corrupt the navigation."
            )
        if cause.title not in f.explained_by:
            f.explained_by.append(cause.title)
            f.explanation += (
                f" In this flight the firmware switched on vibration compensation (t={t:.1f}s) with high vibration already "
                f"measured on this lane's IMU ({cause.title.lower()}): the EKF integrates the accelerometers, so shaken "
                "ones make its prediction disagree with the GPS and the barometer. Fix the vibration first."
            )
    return findings


def link_rejections_to_shifted_accelerometer(findings: list[Finding]) -> list[Finding]:
    """EKF height and velocity rejections on a core whose accelerometer average is off by more than its bias limit name it,
    and so does the firmware's vibration compensation."""
    shift = next((f for f in findings if is_shifted_accelerometer(f)), None)
    if shift is None:
        return findings
    core = shift.evidence.samples["ekf_core"]
    for f in findings:
        rejected = (
            f.check_id == "ekf"
            and ("(SV)" in f.title or "(SH)" in f.title)
            and f.severity != Severity.INFO
            and f.evidence.samples.get("ekf_core", core) == core
        )
        if rejected or (f.check_id == "firmware" and f.title == VIBE_COMPENSATION_TITLE):
            f.explained_by.append(shift.title)
            f.explanation += (
                f" The accelerometer this EKF core flies on is wrong by more than the EKF can correct ({shift.title.lower()}), "
                "so its height and climb rate run away from the barometer and the GPS. Cure that first."
            )
    return findings


def is_shifted_accelerometer(f: Finding) -> bool:
    """The finding on an accelerometer that averages wrong or fails in flight, for an IMU an EKF core runs on."""
    s = f.evidence.samples
    return "ekf_core" in s and ("mean_vertical_ms2" in s or "difference_ms2" in s)


def link_rejections_to_turned_external_nav(findings: list[Finding]) -> list[Finding]:
    """Position and velocity rejections on an external position turned against the heading name it."""
    if any(f.title == EXTNAV_TITLE for f in findings):
        for f in findings:
            if f.check_id == "ekf" and f.title.startswith(("EKF position variance", "EKF velocity variance")):
                f.explained_by.append(EXTNAV_TITLE)
                f.explanation += (
                    " The external navigation position is turned against the heading, so it cannot agree with the "
                    "accelerometers: fix that first."
                )
    return findings


def link_lane_jump_to_yaw_source(findings: list[Finding]) -> list[Finding]:
    """Without a compass or another yaw source the cores find their heading in flight, each on its own (138886_0)."""
    source = next((f.title for f in findings if f.title.startswith("No EKF yaw source")), None)
    for f in findings:
        if source is not None and f.title == LANE_JUMP_TITLE:
            f.explained_by.append(source)
            f.explanation += (
                " No yaw source is set for flying without a compass (see that finding): the heading is then unknown at takeoff and is "
                "reset in flight."
            )
    return findings


def link_faults_to_stopped_unit(findings: list[Finding]) -> list[Finding]:
    """What a GPS and compass that stopped together caused names them, unless they stopped in a loss of control.

    Then the fall, the impact or the power loss stopped them, and the finding becomes a WARN that says so.
    """
    windows = [(a, b, what) for a, b, what, _ in _loss_of_control(findings)]
    for cause in findings:
        a, b = cause.evidence.time_start_s, cause.evidence.time_end_s
        if cause.check_id != "gps" or not cause.title.endswith(STOPPED_TITLE) or a is None or b is None:
            continue
        hit = [(w0, what) for w0, w1, what in windows if w0 < a <= w1 + SLACK_S]
        if hit:
            onset, what = min(hit)
            cause.severity = Severity.WARN
            cause.explanation += (
                f" They stopped {a - onset:.1f} s after {what} at t={onset:.1f}s, so this did not cause it."
            )
            continue
        for f in findings:
            t = f.evidence.time_start_s
            if f is cause or t is None:
                continue
            start = next((x for x in (a, *cause._repeats_s) if x <= t <= x + b - a + SLACK_S), None)
            if start is None:
                # Shorter dropouts came before, but the outage this finding is about is that one.
                if f.check_id == "gps" and SILENT_FROM_TXT.format(a) in f.explanation:
                    f.explained_by.append(cause.title)
                    f.explanation += f' That silence is the one told in "{cause.title}".'
                continue
            if (
                f.check_id == "ekf"
                or f.title == "Firmware reported EKF variance"
                or f.title.startswith(("Error: COMPASS", "Error: GPS", "Error: EKF"))
                or (f.check_id == "gps" and f.severity != Severity.INFO)
            ):
                f.explained_by.append(cause.title)
                f.explanation += f" {cause.title.replace(' stopped', ' had stopped')} at t={start:.1f}s; this followed from it."
                if f.check_id == "gps":
                    f.explanation += (
                        " The receiver was silent, so the outage is longer than its few records show."
                    )
    return findings


# The receiver's last message is up to one frame old and POWR is written at 10 Hz. Design choice: the overcurrent shows at most this
# long after that message; on the forum logs with both it is 0.1 to 0.8 s.
OVERLOAD_SEEN_S = 1.0


def join_overload_to_gps_loss(findings: list[Finding]) -> list[Finding]:
    """A GPS that went silent as the supply of the peripheral ports went into overcurrent: one event, told by the GPS finding."""
    over = next((f for f in findings if f.title == OVERLOAD_TITLE), None)
    if over is None or over.evidence.time_start_s is None:
        return findings
    seen = over.evidence.time_start_s
    lost = [
        f
        for f in findings
        if f.check_id == "gps"
        and (f.title.endswith(STOPPED_TITLE) or "lost 3D fix" in f.title)
        and f.evidence.time_start_s is not None
        and 0 <= seen - f.evidence.time_start_s <= OVERLOAD_SEEN_S
    ]
    if not lost:
        return findings
    host = min(lost, key=lambda f: not f.title.endswith(STOPPED_TITLE))
    host.explanation += f" {over.explanation}"
    host.recommendation = " ".join(filter(None, (host.recommendation, over.recommendation)))
    host.related.append(f"power: {over.title} at t={seen:.1f}s")
    host.evidence.message_types.append("POWR")
    return [f for f in findings if f is not over]


# Design choice: the compass variance was last high at most this long before the rejection. In 140808_0 it had been calm
# for 29 s when the satellites went; in 144128_0, a compass fault, it was high at that moment.
COMPASS_RECENT_S = 10.0


def link_rejections_to_earlier_compass(findings: list[Finding]) -> list[Finding]:
    """An EKF velocity/position rejection inside an earlier compass rejection (same core) names it.

    The EKF predicts velocity by rotating the IMU's velocity increments through its attitude,
    yaw included; a yaw pulled off by bad magnetometer data makes that prediction disagree with
    the GPS, so the compass rejection that was already running is the cause to look at first.
    """
    mags = [
        f
        for f in findings
        if f.check_id == "ekf"
        and "magnetometer variance (SM)" in f.title
        and f.evidence.samples.get("max_SM", np.inf) > CRIT_RATIO  # under it nothing was rejected
    ]
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "ekf" or not ("(SV)" in f.title or "(SP)" in f.title) or t is None:
            continue
        for m in mags:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            same_core = m.evidence.samples.get("ekf_core") == f.evidence.samples.get("ekf_core")
            if (
                same_core
                and m0 is not None
                and m1 is not None
                and m0 < t <= m1
                and f.evidence.samples.get("compass_high_s_before", 0.0) <= COMPASS_RECENT_S
                and m.title not in f.explained_by
            ):
                f.explained_by.append(m.title)
                f.explanation += (
                    f" The compass rejection on the same core began {t - m0:.1f} s earlier and was still "
                    "running: a yaw estimate pulled off by bad magnetometer data makes the predicted velocity "
                    "disagree with the GPS, so check the compass first."
                )
    return findings


def link_recording_end_to_loss_of_control(findings: list[Finding]) -> list[Finding]:
    """A recording that ended armed at the end of a loss of control names it: the crash cut it."""
    windows = _loss_of_control(findings)
    for f in findings:
        end = f.evidence.samples.get("log_end_s")
        if f.check_id != "integrity" or f.title != "Recording ended while armed" or end is None:
            continue
        hit = [(a, what, g) for a, b, what, g in windows if b >= float(end) - SLACK_S]
        if not hit:
            continue
        a, what, g = min(hit, key=lambda h: h[0])
        if g.title not in f.explained_by:
            f.explained_by.append(g.title)
            f.explanation += (
                f" It stopped at the end of {what} that began at t={a:.1f}s, so the crash it led to is what "
                "cut the recording, not a power loss in the air."
            )
    return findings


def link_shaking_stop_to_oscillation(findings: list[Finding]) -> list[Finding]:
    """A recording that stopped in the air while the craft shook names the oscillation measured before it."""
    osc = next(
        (
            f
            for f in findings
            if f.check_id == "attitude"
            and f.title in (TONE_TITLE.format(a) for a in ("roll", "pitch", "roll and pitch"))
        ),
        None,
    )
    for f in findings:
        if osc is None or f.check_id != "integrity" or not f.title.endswith("in the air and shaking"):
            continue
        f.explained_by.append(osc.title)
        f.explanation += (
            f" An oscillation was already measured from t={osc.evidence.time_start_s or 0.0:.0f}s on (see that finding), so "
            "start there."
        )
    return findings


def _swing_share(log: FlightLog, gyro: str, across: str, start: float, end: float) -> float:
    """How much of the acceleration ``across`` belongs to the turn rate ``gyro`` of the same records (0 to 1, median of the windows).

    One record holds both, so a swing too fast for the logging folds down to the same frequency in both.
    """
    t, (turn, push) = log.series_many("IMU", [gyro, across], primary_imu(log, log.instances("IMU")))
    shares = []
    for at in np.arange(start, end - TONE_WIN_S, TONE_WIN_S):
        win = slice(*np.searchsorted(t, [at, at + TONE_WIN_S]))
        x, y = turn[win] - np.mean(turn[win]), push[win] - np.mean(push[win])
        if x.size < TONE_MIN_SAMPLES or not x.any() or not y.any():
            continue
        # The same swing a quarter of a period later: the push of a turn is in step with its acceleration, not with its rate.
        spectrum = np.fft.fft(x)
        spectrum[(x.size + 1) // 2 :] = 0.0
        both = np.column_stack([x, np.imag(np.fft.ifft(2.0 * spectrum))])
        rest = y - both @ np.linalg.lstsq(both, y, rcond=None)[0]
        shares.append(1.0 - float(np.var(rest) / np.var(y)))
    return float(np.median(shares)) if shares else 0.0


def link_vibration_to_oscillation(findings: list[Finding], log: FlightLog | None = None) -> list[Finding]:
    """A vibration WARN that lasted no longer than the body swung at VIBE_FLOOR_HZ or faster names the oscillation.

    A critical one only when the accelerometer shows that same swing (SWING_IS_SHAKE).

    A roll moves an IMU off the axis sideways and up and down, a pitch forward and up and down, never along the axis, and
    by its distance from it: a swing that needs more than SWING_ARM_M for the reading is too weak to have made it.
    """
    for axis, across in (("roll", "Y"), ("pitch", "X")):
        swing = next((f for f in findings if f.title == TONE_TITLE.format(axis)), None)
        if swing is None or swing.evidence.samples.get(f"{axis}_osc_hz", 0.0) < VIBE_FLOOR_HZ:
            continue
        hz = swing.evidence.samples[f"{axis}_osc_hz"]
        s0, s1 = swing.evidence.time_start_s, swing.evidence.time_end_s
        for f in findings:
            v0, v1 = f.evidence.time_start_s, f.evidence.time_end_s
            if f.check_id != "vibration" or f.explained_by or f.severity == Severity.INFO:
                continue
            if s0 is None or s1 is None or v0 is None or v1 is None or v1 <= v0:
                continue
            if f.severity == Severity.CRITICAL:
                gyro = "GyrX" if axis == "roll" else "GyrY"
                same = _swing_share(log, gyro, f"Acc{across}", max(s0, v0), min(s1, v1)) if log else 0.0
                if same >= SWING_IS_SHAKE and f.title.startswith(
                    (f"Elevated Vibe{across}", "Accelerometer clipping")
                ):
                    f.explained_by.append(swing.title)
                    f.explanation += (
                        f" The accelerometer shows the {axis} oscillation itself: {same:.0%} of the push it felt along {across} went with the {axis} rate of "
                        f"the same records (IMU.Acc{across}, IMU.{gyro}). At {hz:.0f} Hz that is far slower than any motor turns, so stop the oscillation "
                        "first, then measure the vibration again."
                    )
                continue
            if not f.title.startswith((f"Elevated Vibe{across}", "Elevated VibeZ")):
                continue
            share = (min(s1, v1) - max(s0, v0)) / (v1 - v0)
            peak = max((v for k, v in f.evidence.samples.items() if k.startswith("max_Vibe")), default=0.0)
            swung = np.radians(swing.evidence.samples.get(f"{axis}_rate_rms_dps", 0.0)) * 2 * np.pi * hz
            if share < SWING_COVERS or peak > SWING_ARM_M * swung:
                continue
            f.explained_by.append(swing.title)
            f.explanation += (
                f" For {share:.0%} of the time it lasted the body swung in {axis} at {hz:.0f} Hz (see that finding). VIBE leaves out what is "
                f"slower than {VIBE_FLOOR_HZ:.0f} Hz, so a swing this fast is part of the reading: stop the oscillation first, "
                "then measure the vibration again."
            )
    return findings


def link_attitude_loss_to_plane_failsafe(findings: list[Finding]) -> list[Finding]:
    """A plane lost while its radio failsafe was still on: nobody could take over, and it was flying where the failsafe sent it."""
    off = next((f for f in findings if f.check_id == "rcin" and f.title == PLANE_FAILSAFE_TITLE), None)
    if off is None or off.evidence.samples["returned"]:
        return findings
    m0, m1 = off.evidence.time_start_s or 0.0, off.evidence.time_end_s or 0.0
    for f in findings:
        t = f.evidence.time_start_s
        if (
            f.check_id == "attitude"
            and f.severity == Severity.CRITICAL
            and t is not None
            and m0 < t <= m1 + SLACK_S
        ):
            f.explained_by.append(off.title)
            f.explanation += (
                f" The plane had been in its radio failsafe for {t - m0:.0f} s by then (see that finding): it flew on where the "
                "failsafe had sent it and no pilot could take over, so start with the lost link."
            )
    return findings


def link_attitude_loss_to_airspeed_jumps(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """A plane that lost its attitude while the airspeed it flew on jumped again and again names the sensor."""
    jumps = next(
        (f for f in findings if f.title == AIRSPEED_JUMP_TITLE and f.severity == Severity.WARN), None
    )
    if jumps is None:
        return findings
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or t is None or f.explained_by:
            continue
        n = airspeed_jumps_in(log, t - AIRSPEED_JUMPS_S, t)
        if n >= AIRSPEED_JUMPS_N:
            f.explained_by.append(jumps.title)
            f.explanation += (
                f" In the {AIRSPEED_JUMPS_S:.0f} s before it the airspeed sensor's reading had jumped {n} times (see that finding). The "
                "autopilot scales every surface command by that reading and flies its speed by it, so check the sensor first."
            )
    return findings


def link_attitude_loss_to_spent_pack(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """An unexplained attitude CRITICAL of a copter that already sank at full throttle on a low pack names the pack.

    The firmware's thrust-loss check takes the same for lost thrust: THRUST_LOSS_CHECK_MINIMUM_THROTTLE and a descent for a second.
    """
    t, (out, climb) = log.series_many("CTUN", ["ThO", "CRt"])
    if log.meta.vehicle_kind != "copter" or not t.size:
        return findings
    for f in findings:
        lost = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or f.explained_by or lost is None:
            continue
        held = t[(t < lost) & ~((out >= THRUST_LOSS_CHECK_MINIMUM_THROTTLE) & (climb < 0))]
        sank = lost - float(held[-1] if held.size else t[0])
        low = [
            m
            for title in LOW_PACK_TITLES
            for m in findings
            if title in m.title
            and m.severity != Severity.INFO
            and m.evidence.time_start_s is not None
            and m.evidence.time_start_s < lost
            and _one_flight(log, m.evidence.time_start_s, lost)
        ]
        if not low or sank < THRUST_LOSS_CHECK_TRIGGER_SEC:
            continue
        f.explained_by.append(low[0].title)
        f.explanation += (
            f" The copter had been sinking at full throttle for {sank:.1f} s by then (CTUN.ThO, CTUN.CRt), at "
            f"{-float(climb[t < lost][-1]):.1f} m/s, on a low battery (see that finding): the thrust ran out before the attitude did."
        )
    return findings


def _one_flight(log: FlightLog, a: float, b: float) -> bool:
    """Whether no disarm lies between the two moments."""
    first, last = min(a, b), max(a, b)
    return not any(first < end < last for _, end in log.armed_intervals())


def link_attitude_loss_to_yaw_imbalance(
    findings: list[Finding], log: FlightLog | None = None
) -> list[Finding]:
    """An attitude CRITICAL during a yaw imbalance that was already running names it.

    A constant yaw correction is a mechanical fault (twisted mounts, mismatched motors) that was
    there before the attitude was lost, and it had already used up part of the yaw headroom.
    A motor that lost its thrust within THRUST_LOSS_HELD_S before the attitude went is the nearer cause.
    """
    failed = [
        f.evidence.time_start_s
        for f in findings
        if f.check_id == "thrust_loss"
        and f.severity == Severity.CRITICAL
        and f.title.startswith("Thrust loss on motor")
    ]
    imbalances = [
        f
        for f in findings
        if f.check_id == "motors"
        and f.title.startswith("Yaw imbalance")
        and "vtol_only" not in f.evidence.samples
    ]  # a QuadPlane's was measured in its hover and says nothing about a loss on the wing
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or t is None:
            continue
        for m in imbalances:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            if m0 is None or m1 is None or not m0 < t <= m1 + SLACK_S or m.title in f.explained_by:
                continue
            if any(
                s is not None
                and t - THRUST_LOSS_HELD_S <= s <= t + SLACK_S
                and (log is None or _one_flight(log, s, t))
                for s in failed
            ):
                continue
            f.explained_by.append(m.title)
            f.explanation += (
                f" A constant yaw correction had been running for {t - m0:.1f} s when the attitude was lost "
                "(see the yaw imbalance finding): an earlier mechanical fault that had already used up part "
                "of the yaw headroom, so fix it first."
            )
    return findings


def _fell_toward(log: FlightLog, motor: int, start: float, end: float) -> bool:
    """Whether the largest lean error from ``start`` to ``end`` points to that motor's corner."""
    geo = corner_geometry(log)
    if geo is None or not 1 <= motor <= len(geo) or not log.has("ATT"):
        return False
    t, a = log.aligned("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    now = (t >= start) & (t <= end)
    roll, pitch = wrap_180(a["Roll"] - a["DesRoll"])[now], (a["Pitch"] - a["DesPitch"])[now]
    if not roll.size:
        return False
    k = int(np.argmax(np.hypot(roll, pitch)))
    x, y = geo[motor - 1]
    size = float(np.hypot(x, y) * np.hypot(roll[k], pitch[k]))
    # The factors are positive where more thrust turns the craft to positive roll or pitch, so it falls to the other sign.
    return size > 0 and -(roll[k] * x + pitch[k] * y) / size >= TOWARD_CORNER


def link_attitude_loss_to_thrust_loss(findings: list[Finding], log: FlightLog | None = None) -> list[Finding]:
    """An attitude or yaw loss that starts during a thrust loss already under way names it.

    So does a lean toward the one motor the thrust loss names, when it began up to the end of that lean: Copter's check
    counts its second only while the attitude error is under 30 deg, so it can start no earlier.
    """
    losses = [
        f
        for f in findings
        if f.check_id == "thrust_loss"
        and (f.severity == Severity.CRITICAL or f.title.startswith(DROPPED_CORNER_TITLE))
    ]
    for f in findings:
        t = f.evidence.time_start_s
        lost = f.check_id == "attitude" or f.title == SPIN_IN_FLIGHT_TITLE
        if not lost or f.severity != Severity.CRITICAL or t is None:
            continue
        for m in losses:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            if m0 is None or m1 is None or m.title in f.explained_by:
                continue
            # The motor that stood alone at its maximum in the spin is the one the thrust loss names: one failure, although
            # the thrust-loss rules may need seconds more to see it (98067_0: 11 s).
            pinned = f.evidence.samples.get("pinned_motor")
            same_motor = (
                pinned is not None
                and pinned == m.evidence.samples.get("motor")
                and m.title.startswith("Thrust loss on motor")
            )
            # A craft can hover on for a while with a weak motor, but it spins the whole time.
            last = (
                m1 + SLACK_S
                if f.check_id == "motors"
                else min(m1 + SLACK_S, m.evidence.samples.get("message_s", m0) + THRUST_LOSS_ATTITUDE_S)
            )
            # Held level against the weak motor to the end, and lost as that ended (83521_0, 72610_0): one failure.
            held_to_the_end = abs(t - m1) <= SLACK_S and 0 < t - m0 <= THRUST_LOSS_HELD_S
            during = m0 - THRUST_LOSS_LEAD_S <= t <= last or held_to_the_end
            motor, t1 = m.evidence.samples.get("motor"), f.evidence.time_end_s
            if (
                not during
                and not same_motor
                and log is not None
                and f.check_id == "attitude"
                and motor is not None
                and t1 is not None
                and m.severity == Severity.CRITICAL
                and m.title.startswith("Thrust loss on motor")
                and 0 < t - m0 <= THRUST_LOSS_HELD_S
                and _one_flight(log, m0, t)
                and _fell_toward(log, int(motor), t, t1)
            ):
                f.explained_by.append(m.title)
                f.explanation += (
                    f" It fell toward motor {motor:.0f}, which had lost its thrust {t - m0:.1f} s before (see that finding): "
                    + (
                        "the craft was held against the weak motor until then. "
                        if t - m1 <= THRUST_LOSS_LEAD_S
                        else ""
                    )
                    + "Check that motor first."
                )
                continue
            if (
                not during
                and not same_motor
                and log is not None
                and f.check_id == "attitude"
                and motor is not None
                and t1 is not None
                and "messages" in m.evidence.samples  # the firmware reported it
                and m.title == f"Thrust loss on motor {motor:.0f}"
                and t < m0 <= min(t1 + THRUST_LOSS_LEAD_S, t + THRUST_LOSS_ATTITUDE_S)
                and _fell_toward(log, int(motor), t, t1)
            ):
                f.explained_by.append(m.title)
                f.explanation += (
                    f" It leaned toward motor {motor:.0f}, the motor of the thrust loss that began {m0 - t:.1f} s later (see that "
                    "finding). The firmware's thrust-loss check waits until the attitude error is under 30 deg and then for "
                    "another second, so it reports a motor that failed this suddenly late: check that motor first."
                )
                continue
            if not during and not same_motor:
                continue
            f.explained_by.append(m.title)
            corner = CORNER_SUFFIX.search(f.title)
            if corner and "motor" in m.title and corner[1] not in re.findall(r"\d+", m.title):
                # The thrust loss names another motor (29778_0: motor 6 for 16 s, then the fall toward motor 5): one report, one motor.
                old, f.title = f.title, f.title[: corner.start()]
                for g in findings:
                    g.explained_by = [f.title if e == old else e for e in g.explained_by]
            if m.title.startswith(DROPPED_CORNER_TITLE):
                f.explanation += " It fell toward the motor of that finding, which went to its maximum: check that motor first."
                continue
            if not during:
                f.explanation += (
                    f" It is the motor of the thrust loss that began {abs(t - m0):.1f} s {'before' if m0 < t else 'after'} "
                    "this (see that finding): one failing motor, so start there."
                )
                continue
            what = "the heading" if f.check_id == "motors" else "the attitude"
            when = f"had begun {t - m0:.1f} s before" if t - m0 >= 0.05 else "began at the same moment"
            f.explanation += (
                f" The thrust loss {when} (see the thrust-loss finding): {what} was lost because "
                + (
                    "that motor stopped producing its share of thrust."
                    if m.title.startswith("Thrust loss on motor")
                    else "the motors had nothing left to hold it with."
                )
            )
    return findings


def downgrade_vibration_from_loss(findings: list[Finding], log: FlightLog | None = None) -> list[Finding]:
    """A vibration CRITICAL that starts with a motor's thrust loss, or after control was lost, is its effect: a WARN
    naming it."""
    losses = [f for f in findings if f.check_id == "thrust_loss" and f.severity == Severity.CRITICAL]
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "vibration" or f.severity != Severity.CRITICAL or t is None:
            continue
        for m in losses:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            if m0 is None or m1 is None:
                continue
            # The loss lasts as long as thrust boost is logged; vibration that begins later has its own cause.
            if (
                not m0 - THRUST_LOSS_SHAKE_S
                <= t
                <= min(m1 + SLACK_S, m.evidence.samples.get("message_s", m0) + THRUST_LOSS_ATTITUDE_S)
            ):
                continue
            f.severity = Severity.WARN
            f.explained_by.append(m.title)
            f.explanation += (
                f" It began with the thrust loss at t={m0:.1f}s and not before: a failing motor or prop, and the "
                "tumble after it, shake the airframe. Fix the motor first."
            )
            break
        if f.severity != Severity.CRITICAL:
            continue
        # Vibration that was not there before a loss of control is the tumble's.
        for lost in findings:
            t0, t1 = lost.evidence.time_start_s, lost.evidence.time_end_s
            tumble = lost.check_id == "attitude" or (
                lost.check_id == "motors" and any(w in lost.title for w in TUMBLE_TITLES)
            )
            if not tumble or lost.severity != Severity.CRITICAL or t0 is None or t1 is None:
                continue
            last = f.evidence.time_end_s or t
            if log is not None and last > t1 + LEVEL_AGAIN_S and flew_on_level(log, t1):
                continue  # it flew on level and went on shaking: no tumble
            if log is not None and lost.check_id == "motors" and not _leaned(log, t0, t1 + SLACK_S):
                continue  # it spun upright, which overloads nothing
            if t0 < t <= t1 + SLACK_S:
                f.severity = Severity.WARN
                f.explained_by.append(lost.title)
                what = "The first clip came" if f.title.startswith("Accelerometer clipping") else "It began"
                f.explanation += (
                    f" {what} {t - t0:.1f} s after control was lost at t={t0:.1f}s, so the vibration "
                    "did not cause the loss: a tumbling airframe overloads its accelerometers."
                )
                break
    return findings


def link_attitude_loss_to_running_fault(
    findings: list[Finding], log: FlightLog | None = None
) -> list[Finding]:
    """An attitude CRITICAL that starts while one of RUNNING_FAULTS is under way names it.

    A loss on a second axis names the first one: one loss of control, not two faults.
    """
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or t is None:
            continue
        for m in findings:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            why = next((w for c, title, w in RUNNING_FAULTS if c == m.check_id and title in m.title), None)
            if why is None or m is f or m.severity != Severity.CRITICAL or m0 is None or m1 is None:
                continue
            if m.check_id == "power" and _battery_held(m):
                continue
            if m.title.startswith(FEED_CUT_TITLE) and any(
                r.title == ROLLS_AGAINST_TITLE and (r.evidence.time_start_s or 0.0) < m0 for r in findings
            ):
                continue  # the pack came off in the crash
            if m.check_id == "rcin" and "RCI2" not in m.evidence.message_types:
                continue  # only values the receiver sent as good input were flown as sticks
            last = m.evidence.samples.get("last_start_s")
            if last is not None and t > last:  # it came back in a later flight
                m0, m1 = last, m.evidence.samples["last_end_s"]
            if m.check_id in ("attitude", "esc") and m0 < t:
                m1 = _until_level(log, m1)  # the same fall
            if m0 < t <= m1 + SLACK_S and m.title not in f.explained_by:
                f.explained_by.append(m.title)
                f.explanation += f" It began {t - m0:.1f} s after {why}"
        if f.title == STALL_TITLE and FORWARD_POWER_LOSS_TITLE in f.explained_by:
            f.severity = Severity.WARN  # how the motor failure ended, not a second fault
    stall = next((f for f in findings if f.title == STALL_TITLE), None)
    if stall is None:
        return findings
    # A stalled wing drops against its ailerons too, and the stall finding measured the speed.
    s0, s1 = stall.evidence.time_start_s or 0.0, stall.evidence.time_end_s or float("inf")
    findings = [
        f
        for f in findings
        if f.title not in (ROLLS_AGAINST_TITLE, UNANSWERED_TITLE)
        or not s0 - STALL_DROP_S <= (f.evidence.time_start_s or 0.0) <= s1 + SLACK_S
    ]
    for f in findings:
        t, end = f.evidence.time_start_s, stall.evidence.time_end_s
        if (
            f is stall
            or f.check_id != "attitude"
            or f.severity != Severity.CRITICAL
            or t is None
            or end is None
        ):
            continue
        if (stall.evidence.time_start_s or 0.0) < t <= end + SLACK_S:
            f.explained_by.insert(0, stall.title)
            f.explanation += " The plane was too slow to fly when control was lost (see the stall finding)."
    return findings


# Design choice: the wing may drop this long before the stall finding's first sample.
STALL_DROP_S = 2.0
# Design choice: vibration explains a yaw spin only when it ran for this long before; a propeller or a motor that breaks
# starts both within a fraction of a second.
SHAKEN_LEAD_S = 1.0
# Design choice: a pack takes the motors' thrust away when it falls this far under its critical voltage (3.0 V per cell for
# a level of 3.3). The packs of the forum logs that did are at 0.02 to 0.71 of it.
BATTERY_COLLAPSED = 0.9
THROTTLE_CUT_LEAN_DEG = (
    10.0  # design choice: off target by more than this before the cut, control was going already
)


def _battery_held(f: Finding, by_cells: bool = False) -> bool:
    """Whether a pack stayed near its critical level (or the low one it is judged by): too much voltage left to stop a motor.

    ``by_cells``: a level set higher than PER_CELL_CRIT_V per cell says nothing about the pack, so that is the level then.
    """
    low = f.evidence.samples.get("min_volt")
    crit = f.evidence.samples.get("crit_volt", f.evidence.samples.get("low_volt"))
    cell = f.evidence.samples.get("min_cell_volt")
    if cell is not None and cell <= CELL_EMPTY_V:
        return False  # whatever the level is set to
    if by_cells and low and crit and cell:
        crit = min(crit, PER_CELL_CRIT_V * low / cell)
    return low is not None and crit is not None and low > BATTERY_COLLAPSED * crit


# Design choice: a pack that in the second before a thrust loss held this share or less of what it had held 5 to 15 s before gave
# way under the load. Of the 100 forum logs with a thrust loss the packs of 57299_0 (0.39), 88767_0, 140954_0, 87079_0 and
# 120347_0 (0.83) did, each blamed on the battery; the next are 61382_0 at 0.85 with a pack past its level and 145916_0 at 0.87.
PACK_GAVE_WAY = 0.84


def link_thrust_loss_to_falling_pack(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """A thrust loss as the pack's voltage gives way names a battery finding under way, now CRITICAL."""
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "thrust_loss" or f.severity != Severity.CRITICAL or t is None:
            continue
        for c in findings:
            c0, c1 = c.evidence.time_start_s, c.evidence.time_end_s
            if (
                c.check_id != "power"
                or not c.title.startswith(("Battery below", "Battery reached"))
                or c0 is None
                or c1 is None
                or not c0 < t <= c1 + SLACK_S
                or c.title in f.explained_by
            ):
                continue
            src = "BAT" if log.has("BAT") else "CURR"
            tb, volts = log.series(src, "Volt", 0 if 0 in log.instances(src) else None)
            before, now = volts[(tb >= t - 15) & (tb < t - 5)], volts[(tb >= t - 1) & (tb <= t)]
            if before.size < 3 or now.size < 3 or np.median(now) > PACK_GAVE_WAY * np.median(before):
                continue
            c.severity = Severity.CRITICAL
            f.explained_by.append(c.title)
            f.explanation += (
                f" In the second before it the pack gave {np.median(now):.1f} V, after {np.median(before):.1f} V a few seconds "
                "earlier: a pack that gives way takes thrust from every motor, and the one driven hardest runs out first. Fix "
                "the power before looking at that motor."
            )
    return findings


def name_the_motor_that_kept_it_down(findings: list[Finding]) -> list[Finding]:
    """No lift-off with one motor alone at its maximum, and that motor showed the thrust-loss pattern as well: look at it first."""
    for f in findings:
        if f.title != NO_LIFT_TITLE:
            continue
        for m in findings:
            motor, t = m.evidence.samples.get("motor"), m.evidence.time_start_s
            if m.check_id != "thrust_loss" or motor is None or t is None:
                continue
            if f"1 stood at the maximum (motor{motor:.0f})" in f.explanation:
                f.explanation += (
                    f" Motor {motor:.0f} also showed the thrust-loss pattern at t={t:.1f}s (see that finding). It ran at its maximum both times "
                    "and the craft did not go up, so it is the first suspect."
                )
                f.recommendation = (
                    f"Check motor {motor:.0f} first: its propeller, its three phase wires, connectors and solder joints, and its ESC. "
                    f"{f.recommendation or ''}"
                )
                break
    return findings


def link_to_running_cause(findings: list[Finding]) -> list[Finding]:
    """A CRITICAL that begins while one of its RUNNING_CAUSES is under way names it."""
    for (check, title), (cause_check, cause_title), why in RUNNING_CAUSES:
        for f in findings:
            t = f.evidence.time_start_s
            effect = (
                f.severity == Severity.CRITICAL
                or "tumbled_at_s" in f.evidence.samples
                or f.title == LEFT_BOTH_TITLE
            )
            if f.check_id != check or title not in f.title or not effect or t is None:
                continue
            for c in findings:
                c0, c1 = c.evidence.time_start_s, c.evidence.time_end_s
                if c0 is not None and c1 is None and cause_title in OPEN_ENDED_S:
                    c1 = c0 + OPEN_ENDED_S[cause_title]
                if c.check_id != cause_check or cause_title not in c.title or c0 is None or c1 is None:
                    continue
                if c.severity != Severity.CRITICAL and cause_check not in ("param_audit", "attitude"):
                    continue
                if cause_check == "power" and _battery_held(c):
                    continue
                lead = {"vibration": SHAKEN_LEAD_S, "attitude": -OSC_WINDOW_LEAD_S}.get(cause_check, 0.0)
                if check == cause_check == "power":
                    lead = -SAME_RECORD_S  # the board and the pack are logged in the same round
                if c0 + lead < t <= c1 + SLACK_S and c.title not in f.explained_by:
                    f.explained_by.append(c.title)
                    f.explanation += f" It came {max(t - c0, 0.0):.1f} s {why}"
                    if (
                        check == "thrust_loss"
                        and cause_check in ("power", "motors")
                        and "messages" not in f.evidence.samples
                    ):
                        f.severity = (
                            Severity.WARN
                        )  # read from the outputs alone, which cannot tell the two apart
                    break
    return findings


def link_attitude_to_interlock(findings: list[Finding]) -> list[Finding]:
    """Attitude findings that begin while the interlock keeps the drive off name it, and it is then more than a note (90624_0)."""
    attitude = [f for f in findings if f.check_id == "attitude" and f.severity != Severity.INFO]
    for stop in (f for f in findings if f.check_id == "events" and f.title == INTERLOCK_TITLE):
        t0, t1 = stop.evidence.time_start_s or 0.0, stop.evidence.time_end_s or 0.0
        spans = [(f, f.evidence.time_start_s, f.evidence.time_end_s) for f in attitude]
        if any(a is not None and a <= t0 <= (b or a) + SLACK_S for _, a, b in spans):
            continue  # switched off because control was going already
        for f, a, _ in spans:
            if a is None or not t0 < a <= t1 or stop.title in f.explained_by:
                continue
            f.explained_by.append(stop.title)
            f.explanation += (
                f" It began {a - t0:.1f} s after the motor interlock had gone off (see that finding): without drive "
                "there is ever less to hold the attitude with."
            )
            if stop.severity == Severity.INFO:
                stop.severity = Severity.WARN
    return findings


# Faults measured at one moment of the flight, and the axis they are on.
MOMENTARY_FAULTS = {
    ROLLS_AGAINST_TITLE: "(roll)",
    UNANSWERED_TITLE: "(roll)",
    NOSE_FALLS_TITLE: "(pitch)",
    NOSE_RISES_TITLE: "(pitch)",
}


def _attitude_losses(findings: list[Finding]) -> list[Finding]:
    """The attitude CRITICALs with a start time, earliest first."""
    losses = [
        f
        for f in findings
        if f.check_id == "attitude"
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
    ]
    return sorted(losses, key=lambda f: f.evidence.time_start_s or 0.0)


def _loss_it_explains(title: str, fault: Finding, losses: list[Finding]) -> Finding | None:
    """The first loss; for a MOMENTARY_FAULTS finding the first one on its axis that was under way with it, else one on the
    other axis that began during it (a plane whose nose ran away rolls over next)."""
    c0, c1 = fault.evidence.time_start_s, fault.evidence.time_end_s
    if title not in MOMENTARY_FAULTS or c0 is None:
        return losses[0] if losses else None
    other = None
    for f in losses:
        t0 = f.evidence.time_start_s or 0.0
        t1 = f.evidence.time_end_s or t0
        if t0 > (c1 or c0) + SLACK_S or t1 + SLACK_S < c0:
            continue
        if MOMENTARY_FAULTS[title] in f.title:
            return f
        if other is None and t0 >= c0:
            other = f
    return other


def link_attitude_loss_to_missing_tune(findings: list[Finding]) -> list[Finding]:
    """The first attitude CRITICAL that nothing else explains names a tune that was never made for this airframe.

    Runs after every other link: these settings are no fault that shows a moment, only a missing step.
    """
    losses = _attitude_losses(findings)
    if not losses or losses[0].explained_by:
        return findings
    first = losses[0]
    axis = "_RLL_" if "(roll)" in first.title else "_PIT_" if "(pitch)" in first.title else None
    lost = {"_RLL_": "roll", "_PIT_": "pitch"}.get(axis or "")
    for f in findings:
        if f.title.startswith(UNTUNED_TITLE):
            text = "on firmware-default tuning (see the parameter finding), a starting point that may not hold this airframe"
        elif f.title.startswith(LOW_ANGLE_GAIN_TITLE):
            text = (
                "with an angle gain under the range ArduPilot documents (see the parameter finding)"
                + ("" if axis is None or axis in f.title else ", on the other axis than the one it lost")
                + ": its roll and pitch tune may not hold this airframe"
            )
        elif (
            lost
            and f.severity == Severity.WARN
            and f.title.startswith(
                (f"Unusually low {lost} rate gain", f"{lost.capitalize()} rate gain is zero")
            )
        ):
            text = f"with a {lost} rate gain far under the default (see the parameter finding), too weak to follow its target"
        elif lost and f.title == SLUGGISH_TITLE:
            text = "with roll and pitch that already followed their targets late (see that finding)"
        elif lost and f.title.startswith(f"Constant {lost} offset in flight"):
            text = f"with no integrator on the {lost} axis (see the offset finding), so nothing took a steady error up"
        else:
            continue
        first.explained_by.append(f.title)
        first.explanation += f" This vehicle flew {text}, so correct that before looking further."
        break
    return findings


def airspeed_sensor_before_its_limits(findings: list[Finding]) -> list[Finding]:
    """With a sensor that reads too low, advice to lower the minimum airspeed would take away the margin to the stall."""
    low = next(
        (f.title for f in findings if re.fullmatch(r"Airspeed sensor \d+ reads about \d+% too low", f.title)),
        None,
    )
    for f in findings if low else ():
        if f.title.startswith("Stall prevention limited the bank") or re.fullmatch(
            r"(AIRSPEED_MIN|ARSPD_FBW_MIN) above the speed flown", f.title
        ):
            f.recommendation = (
                f"{low} (see that finding), so the plane flew faster than this shows. Calibrate the sensor first and leave the "
                "minimum airspeed as it is; then look at this again."
            )
    dead = any(f.title == AIRSPEED_DEAD_TITLE and f.severity == Severity.CRITICAL for f in findings)
    for f in findings if dead else ():
        if f.title.startswith("Stall prevention limited the bank") or re.fullmatch(
            r"Flew below (AIRSPEED_MIN|ARSPD_FBW_MIN) at full throttle", f.title
        ):
            f.explained_by.append(AIRSPEED_DEAD_TITLE)
            f.explanation += (
                " That airspeed is the wrong reading of the sensor (see that finding), not the plane's speed."
            )
            f.recommendation = "Cure the airspeed sensor first, then look at this again."
    return findings


# Design choice: a flight this long shows that the craft holds its attitude with the settings it has.
PROVEN_FLIGHT_S = 20.0


def _flew_well_before(log: FlightLog, t: float) -> bool:
    """Whether an earlier flight of the same log, with the same settings, was in the air for PROVEN_FLIGHT_S."""
    for start, end in log.armed_intervals():
        if end >= t:
            return False
        over = height_over_takeoff(log, np.arange(start, end, 1.0))
        if over is not None and np.count_nonzero(over > NO_LIFT_FLOWN_M) >= PROVEN_FLIGHT_S:
            return True
    return False


def link_attitude_loss_to_control_setup(
    findings: list[Finding], log: FlightLog | None = None
) -> list[Finding]:
    """The first attitude CRITICAL names a control path set up wrong: a dead integrator, a
    reversed surface, no cyclic, an elevator or ailerons hardly used. A fault measured at one moment is named by the first loss on its own
    axis that was under way then."""
    texts = {
        DEAD_INTEGRATOR_TITLE: "with a rate integrator switched off (see the parameter finding): it could not trim out "
        "a steady disturbance",
        COLLECTIVE_RANGE_TITLE: "with a collective range that leaves no cyclic travel (see the parameter finding)",
        COLLECTIVE_REVERSED_TITLE: "with a collective that works backwards (see that finding): the height controller "
        "pushed it the wrong way",
        RUDDER_REVERSED_TITLE: "with a rudder that works backwards (see that finding): every rudder command turned the "
        "nose the wrong way",
        SURFACE_TITLES[
            "roll"
        ]: "with ailerons that work backwards (see that finding): every correction rolled it further",
        SURFACE_TITLES[
            "pitch"
        ]: "with an elevator that works backwards (see that finding): every correction pitched it further",
        ROLLS_AGAINST_TITLE: "with a roll that ran away against its ailerons (see that finding)",
        NOSE_FALLS_TITLE: "with a nose that fell against up elevator (see that finding)",
        NOSE_RISES_TITLE: "with a nose that rose against full down elevator (see that finding)",
        TRIM_AT_END_TITLE: "with a stick centre set at the end of its travel (see that finding): the released stick itself "
        "demanded the lean it could not reach",
        WEAK_PITCH_TITLE: "with a pitch loop too weak to use its elevator (see the parameter finding)",
        WEAK_ROLL_TITLE: "with a roll control that had been too weak before (see the parameter finding)",
        # Last: every other one says more about why.
        UNANSWERED_TITLE: "with a roll that did not answer the ailerons (see that finding)",
    }
    losses = _attitude_losses(findings)
    wrong = next(
        (
            (f, text, loss)
            for title, text in texts.items()
            for f in findings
            if f.title.startswith(title) and (loss := _loss_it_explains(title, f, losses)) is not None
        ),
        None,
    )
    if wrong is None:
        return findings
    first = wrong[2]
    failed = {
        f.title
        for f in findings
        if f.severity == Severity.CRITICAL and f.check_id in ("thrust_loss", "esc", "motors", "power")
    }
    if failed & set(first.explained_by):
        return findings  # a motor or its supply failed: no setting would have held it
    axis = "YAW" if "(yaw)" in first.title else "RLL" if "(roll)" in first.title else "PIT"
    if wrong[0].title.startswith(DEAD_INTEGRATOR_TITLE) and f"_{axis}_IMAX" not in wrong[0].title:
        return findings
    if wrong[0].title.startswith(DEAD_INTEGRATOR_TITLE) and log is not None:
        if _flew_well_before(log, first.evidence.time_start_s or 0.0):
            return findings  # the same setting had carried it through a flight (98276_0: five)
    if wrong[0].title.startswith(WEAK_ROLL_TITLE) and axis != "RLL":
        return findings
    demand = wrong[0].evidence.samples.get(f"{first.title.partition('(')[2].rstrip(')')}_demand_deg", 0.0)
    if wrong[0].title.startswith(TRIM_AT_END_TITLE) and abs(demand) < TRIM_LEAN_DEG:
        return findings  # the released stick asked for no lean on that axis
    # In front of the speed note's finding: the set-up fault is the more specific explanation.
    first.explained_by.insert(0, wrong[0].title)
    first.explanation += f" This vehicle flew {wrong[1]}, so correct that before looking further."
    return findings


# Design choice: over STEADY_S until STEADY_LEAD_S before the attitude finding begins (its own run-up), the axis stood STEADY_LAG_DEG or
# more off its target on average, with half of that or less as its spread: a lasting error, which an integrator is there to remove.
STEADY_S, STEADY_LEAD_S, STEADY_LAG_DEG = 5.0, 1.0, 3.0
_AXIS_FIELDS = {
    "roll": ("RLL", "DesRoll", "Roll"),
    "pitch": ("PIT", "DesPitch", "Pitch"),
    "yaw": ("YAW", "DesYaw", "Yaw"),
}


def note_steady_error_without_integrator(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """An attitude finding on an axis whose integrator is off says how far the axis already hung off its target before."""
    dead = next((f for f in findings if f.title.startswith(DEAD_INTEGRATOR_TITLE)), None)
    if dead is None:
        return findings
    for f in findings:
        t0 = f.evidence.time_start_s
        named = re.match(
            r"(?:Attitude tracking failure|Sustained attitude tracking error) \((.*?)\)", f.title
        )
        if named is None or t0 is None or dead.title in f.explained_by:
            continue
        for axis, (key, want, got) in _AXIS_FIELDS.items():
            if axis not in named[1] or f"_{key}_IMAX" not in dead.title:
                continue
            t, (des, act) = log.series_many("ATT", [want, got])
            before = (t >= t0 - STEADY_LEAD_S - STEADY_S) & (t < t0 - STEADY_LEAD_S)
            flying = log.flying_mask(t)
            if flying is None or not before.any() or not flying[before].all():
                continue
            off = (act[before] - des[before] + 180.0) % 360.0 - 180.0
            if abs(off.mean()) >= STEADY_LAG_DEG and off.std() <= abs(off.mean()) / 2:
                f.explanation += (
                    f" For {STEADY_S:.0f} s before that the {axis} already hung {abs(off.mean()):.0f} deg off its target: this axis flies "
                    "without a rate integrator (see that finding), so nothing takes out a lasting error there."
                )
    return findings


# Design choice: a failure at most this long before the switch had the copter falling already.
DROP_AFTER_FAILURE_S = 10.0


def downgrade_manual_throttle_drop_after_failure(findings: list[Finding]) -> list[Finding]:
    """A copter switched to Stabilize with the stick down while it was already failing did not fall through the switch.

    One whose height estimate vibration had upset did fall through it, but names what made the pilot take over.
    """
    for f in findings:
        t = f.evidence.time_start_s
        if not f.title.startswith((DROP_TITLE, "Motors at idle in the air")) or t is None:
            continue
        earlier = [
            (m.evidence.time_start_s, m.title)
            for m in findings
            if m.check_id in ("attitude", "thrust_loss", "esc", "motors", "power", "sensors")
            and m.severity == Severity.CRITICAL
            and m.evidence.time_start_s is not None
            and t - DROP_AFTER_FAILURE_S <= m.evidence.time_start_s < t
            and t <= (m.evidence.time_end_s or m.evidence.time_start_s) + SLACK_S  # else it had recovered
            and not (m.check_id == "power" and _battery_held(m))
        ]
        if earlier:
            t0, title = min(earlier)
            f.severity = Severity.WARN
            f.explained_by.append(title)
            f.explanation += (
                f" The copter was in trouble {t - t0:.1f} s before that (see '{title}'), so this did not start "
                "the fall."
            )
            continue
        upset = [
            (m.evidence.time_start_s, m.title)
            for m in findings
            if (m.check_id == "vibration" or (m.check_id == "ekf" and "height variance" in m.title))
            and m.severity == Severity.CRITICAL
            and m.evidence.time_start_s is not None
            and m.evidence.time_start_s < t <= (m.evidence.time_end_s or m.evidence.time_start_s) + SLACK_S
        ]
        if upset:
            title = min(upset)[1]
            f.explained_by.append(title)
            f.explanation += (
                f" The height estimate the mode before it flew on was already upset (see '{title}'): fix that first, it is "
                "what a pilot takes over for."
            )
    return findings


def link_attitude_loss_to_steep_launch(findings: list[Finding]) -> list[Finding]:
    """Attitude CRITICALs from a too steep or too slow launch until the aircraft next left the ground name it.

    One that starts after the aircraft came down is a wreck lying armed: a WARN.
    """
    for m in (f for f in findings if f.check_id == "launch"):
        m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
        until = m.evidence.samples.get("on_ground_until_s")
        how = "slow" if "slowly" in m.title else "steep"
        for f in findings:
            t = f.evidence.time_start_s
            if f.check_id != "attitude" or f.severity != Severity.CRITICAL or t is None:
                continue
            if m0 is None or m1 is None or until is None or not m0 <= t <= float(until):
                continue
            if m.severity != Severity.CRITICAL and t <= m1:
                f.explanation += f" It began {t - m0:.1f} s after a launch that may have been too {how} (see that finding)."
                continue
            f.explained_by.append(m.title)
            if t > m1:
                f.severity = Severity.WARN
                f.explanation += (
                    f" The aircraft had already come down at t={m1:.1f}s after a launch that was too {how} and lay "
                    "there still armed, so this is not a loss of control in flight."
                )
            else:
                f.explanation += (
                    f" It began {t - m0:.1f} s after a launch too {how} to fly (see that finding): the wing "
                    "stalled, and a stalled wing cannot follow the autopilot."
                )
    return findings


def link_thrust_loss_to_underpowered(findings: list[Finding]) -> list[Finding]:
    """A thrust-loss finding on a copter that hovers above the usual throttle range names it.

    Copter's thrust-loss check fires when the throttle is near its maximum while the copter still
    descends; a copter that needs most of its throttle to hover reaches that in ordinary flight.
    A thrust loss found from a loss of attitude toward one motor (``peak_err_deg``) or from a yaw spin
    (``peak_yaw_rate_dps``) is a failed motor, not weight, and is left alone.
    """
    under = [
        f
        for f in findings
        if f.check_id == "motors" and f.title.startswith((UNDERPOWERED_TITLE, NO_HEADROOM_TITLE))
    ]
    if not under:
        return findings
    for f in findings:
        if (
            f.check_id != "thrust_loss"
            or f.evidence.samples.keys() & {"peak_err_deg", "peak_yaw_rate_dps"}
            or under[0].title in f.explained_by
        ):
            continue
        t = f.evidence.time_start_s
        pack = next(
            (
                p
                for p in findings
                if p.check_id == "power"
                and p.severity == Severity.CRITICAL
                and t is not None
                and p.evidence.time_start_s is not None
                and p.evidence.time_start_s <= t + SLACK_S
                and t <= (p.evidence.time_end_s or p.evidence.time_start_s) + SLACK_S
            ),
            None,
        )
        if pack is not None:
            if pack.title in f.explained_by:
                continue
            f.explained_by.append(pack.title)
            f.explanation += " The battery voltage had collapsed at that moment (see that finding), which takes the thrust away."
            continue
        f.explained_by.append(under[0].title)
        f.explanation += (
            " A lift motor was at its maximum in the hover already (see that finding), so it had nothing left to give: start there."
            if under[0].title.startswith(NO_HEADROOM_TITLE)
            else " The copter hovers near the top of its throttle range (see the underpowered finding), so "
            "running out of thrust is expected from its weight before any motor fault; fix that first."
        )
    return findings


def link_attitude_loss_to_oscillation(findings: list[Finding]) -> list[Finding]:
    """The first attitude CRITICAL names an oscillation that had run through the flight and still ran as it began.

    Not when anything else critical (a motor, the supply, the EKF, vibration) had started by then or already explains the
    loss: a failed motor on an oscillating craft is still a failed motor.
    """
    losses = [
        f
        for f in findings
        if f.check_id == "attitude"
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
        and not f.evidence.samples.get(OSC_AT_LOSS)
    ]
    swings = [f for f in findings if f.evidence.samples.get(OSC_AT_LOSS)]
    if not losses or not swings:
        return findings
    first = min(losses, key=lambda f: f.evidence.time_start_s or 0.0)
    t = first.evidence.time_start_s or 0.0
    other = any(
        f.severity == Severity.CRITICAL
        and f.check_id not in ("attitude", "firmware", "events")
        and (f.evidence.time_start_s is None or f.evidence.time_start_s <= t)
        for f in findings
    )
    if first.explained_by or other or "lost thrust" in first.title or "toward motor" in first.title:
        return findings
    first.explained_by = [f.title for f in swings]
    first.explanation += (
        " The craft had been swinging wider and wider on its lift motors (see that finding), and here it went over."
        if swings[0].title.startswith("Growing")
        else " The controller's output had been oscillating through the flight and still was when the attitude went (see that "
        "finding), and no motor, supply or sensor fault came first: an oscillating loop has no margin left to catch an "
        "upset, so quiet it before looking for anything else."
    )
    first.recommendation = f"Quiet the oscillation first (see that finding). {first.recommendation}"
    return findings


def link_thrust_loss_to_oscillation(findings: list[Finding]) -> list[Finding]:
    """A thrust-loss message that named MOTORS_NAMED_MIN motors or more in an oscillating copter names the oscillation.

    The firmware names the motor with the highest output at that moment (AP_MotorsMatrix::check_for_failed_motor), so
    one failed motor keeps its number, and outputs that swing give a new one each time. A motor that did not stop the
    tilt while a swing on the lift motors was growing is that swing too: every one of its peaks looks like that (100269_0).
    """
    swing = next((f for f in findings if f.check_id == "attitude" and "oscillat" in f.title), None)
    s0 = swing.evidence.time_start_s if swing else None
    for f in findings:
        t = f.evidence.time_start_s
        opposed = f.evidence.samples.get("opposite_motors_named")
        if swing is None or s0 is None or t is None or f.check_id != "thrust_loss" or f.explained_by:
            continue
        s1 = swing.evidence.time_end_s or s0
        if swing.title.startswith("Growing") and f.title.startswith("Thrust loss on motor") and s0 < t <= s1:
            f.explained_by.append(swing.title)
            f.severity = Severity.WARN
            f.explanation = f.explanation.replace(
                "was not producing its thrust:", "was not producing its thrust in time:"
            )
            f.explanation += (
                " The craft was already swinging wider and wider (see that finding), and at each peak the correction comes "
                "too late in the same way: stop the oscillation before looking for a motor that failed, and check how fast its ESC follows."
            )
            continue
        many = f.evidence.samples.get("motors_named", 0) >= MOTORS_NAMED_MIN
        if not (many or opposed) or not s0 <= t <= s1 + SLACK_S:
            continue
        f.explained_by.append(swing.title)
        if f.title.startswith("Thrust loss on motor"):
            f.severity = Severity.WARN  # the text says that no motor failed
        f.explanation += (
            (
                f" It named {f.evidence.samples['motors_named']:.0f} different motors, so this is not one motor that failed. "
                if many
                else " It named two motors that sit opposite each other, in turn. When one motor fails, the mixer lowers the one "
                "opposite it, so that one is never the highest: this is not one motor that failed. "
            )
            + "The outputs were already oscillating (see that finding), and peaks that reach the maximum take away the "
            "thrust the craft needs: fix the oscillation before looking for a motor."
        )
    return findings


def link_power_loss_to_tumble(findings: list[Finding]) -> list[Finding]:
    """A loss of motor power that came after the craft had tipped over names the loss that tipped it."""
    for f in findings:
        tumbled = f.evidence.samples.get("tumbled_at_s")
        if f.check_id != "esc" or tumbled is None:
            continue
        for m in sorted(findings, key=lambda m: m.check_id != "thrust_loss"):  # the motor before the attitude
            t = m.evidence.time_start_s
            lost = m.check_id in ("thrust_loss", "attitude") and m.severity == Severity.CRITICAL
            if lost and t is not None and tumbled - SLACK_S <= t <= (f.evidence.time_start_s or 0.0):
                f.explained_by.append(m.title)
                break
    return findings


def note_oscillation_on_power_loss(findings: list[Finding]) -> list[Finding]:
    """Motors that lost power after an oscillating output: say that it had been heating the ESCs.

    Only a note: the ESC may have failed on its own, so the power loss stays the first thing to look at.
    """
    noise = next((f for f in findings if f.title.startswith(NOISE_TITLE)), None)
    for f in findings:
        if noise is not None and f.check_id == "esc" and f.title == POWER_LOSS_TITLE:
            f.explanation += (
                " The rate controller's output had oscillated through the flight (see that finding), which overheats "
                "ESCs: quiet it before flying with new ones."
            )
    return findings


def link_disarm_to_battery_failsafe(findings: list[Finding]) -> list[Finding]:
    """An in-flight disarm soon after a battery failsafe took the vehicle over names it, and the setting behind it."""
    failsafe = next(
        (f for f in findings if f.check_id == "firmware" and f.title == BATTERY_FAILSAFE_TITLE),
        # A pack that really was low has taken the failsafe in (dedupe.py).
        next((f for f in findings if any(BATTERY_FAILSAFE_TITLE in r for r in f.related)), None),
    )
    start = failsafe.evidence.time_start_s if failsafe is not None else None
    if failsafe is None or start is None:
        return findings
    early = [f.title for f in findings if f.check_id == "param_audit" and f.title == LOW_MAH_TITLE]
    failsafe.explained_by.extend(early)
    for f in findings:
        t = f.evidence.time_start_s
        if (
            f.check_id == "events"
            and f.severity == Severity.CRITICAL
            and f.title.startswith(DISARMED_TITLE)
            and t is not None
            and start < t <= start + TAKEN_OVER_S
        ):
            f.explained_by.extend([*early, failsafe.title])
            f.explanation += (
                f" The battery failsafe had changed the flight {t - start:.0f} s before: the vehicle was no longer doing "
                "what the pilot asked, so find out first why the failsafe fired."
            )
    return findings


def link_attitude_loss_to_throttle_cut(findings: list[Finding]) -> list[Finding]:
    """An attitude CRITICAL that begins after the throttle input was cut off, and while it still is, names the cut."""
    cut = next((f for f in findings if f.check_id == "rcin" and f.title == THROTTLE_CUT_TITLE), None)
    # A pilot closes the throttle on a craft that is already going down.
    t0, t1 = (cut.evidence.time_start_s, cut.evidence.time_end_s) if cut is not None else (None, None)
    if (
        cut is None
        or t0 is None
        or cut.evidence.samples.get("lean_error_before_deg", 0.0) > THROTTLE_CUT_LEAN_DEG
    ):
        return findings
    if any(
        m.check_id in ("thrust_loss", "esc", "motors")
        and m.severity == Severity.CRITICAL
        and m.evidence.time_start_s is not None
        and m.evidence.time_start_s <= t0
        for m in findings
    ):
        return findings
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or None in (t, t0, t1):
            continue
        if t0 < t <= t1:  # type: ignore[operator]
            f.explained_by.append(cut.title)
            f.explanation += (
                f" The throttle input had been cut off {t - t0:.1f} s before and stayed at the bottom: "  # type: ignore[operator]
                "the copter was sent down, with little thrust left to hold its attitude."
            )
    return findings


def link_disarm_to_stick_switch(findings: list[Finding]) -> list[Finding]:
    """A flight stick that disarmed the vehicle in the air: the switch on its channel is the cause, and CRITICAL."""
    setup = next((f for f in findings if f.check_id == "config" and f.title == STICK_ARM_TITLE), None)
    for f in findings:
        if setup is None or f.severity != Severity.CRITICAL or f.title != f"{DISARMED_TITLE} (RC switch)":
            continue
        t = f.evidence.time_start_s
        if t is None or STICK_ARM_TITLE in f.explained_by:
            continue
        if setup.severity != Severity.CRITICAL:
            setup.severity = Severity.CRITICAL
            setup.explanation += f" In this flight it did: the vehicle was disarmed in the air at t={t:.1f}s."
            setup.evidence.time_start_s = setup.evidence.time_end_s = t
        f.explained_by.append(STICK_ARM_TITLE)
    return findings


def link_disarm_to_rc_glitches(findings: list[Finding]) -> list[Finding]:
    """The disarm that a leap of the arm switch's channel made names the finding on the RC glitches."""
    glitches = next((f for f in findings if f.check_id == "rcin" and f.title == JUMP_TITLE), None)
    for f in findings:
        if glitches and f.title.startswith(DISARMED_TITLE) and "RCIN" in f.evidence.message_types:
            f.explained_by.append(glitches.title)
    return findings


# Design choice: a disarm in flight this soon after a battery failsafe belongs to the flight it changed (120807_0: 11 s).
TAKEN_OVER_S = 30.0

# Design choice: the velocity the EKF rejects goes bad up to this long before the receiver reports the lost fix
# (140808_0: 1.0 s).
GPS_LEAD_S = 2.0


def link_velocity_rejections_to_gps_loss(findings: list[Finding]) -> list[Finding]:
    """EKF velocity/position CRITICALs that begin, or are at their worst, as the GPS fix is lost, in controlled flight,
    name the loss."""
    upsets = [a for a, _, _, _ in _loss_of_control(findings)]
    for gps in findings:
        lost = gps.evidence.samples.get("lost_from_s", gps.evidence.time_start_s)
        if (
            gps.check_id != "gps"
            or "lost 3D fix" not in gps.title
            or gps.severity != Severity.CRITICAL
            or lost is None
        ):
            continue
        if any(a <= lost for a in upsets):
            continue  # an antenna that no longer sees the sky loses the fix too
        for f in findings:
            t = f.evidence.time_start_s
            if (
                f.check_id != "ekf"
                or f.severity != Severity.CRITICAL
                or t is None
                or gps.title in f.explained_by
            ):
                continue
            if "(SV)" not in f.title and "(SP)" not in f.title:
                continue
            worst = f.evidence.samples.get("peak_at_s", t)
            begins, peaks = (lost - GPS_LEAD_S <= x <= (gps.evidence.time_end_s or lost) for x in (t, worst))
            if begins or peaks:
                f.explained_by.append(gps.title)
                name = gps.title.split(" ")[0]  # "GPS" alone, or "GPS1" of several
                if (told := " lost its fix at t=") in f.explanation:  # by the other receiver
                    f.explanation += f" {name}{told}{lost:.1f}s as well."
                    continue
                f.explanation += (
                    f" {'The receiver' if name == 'GPS' else name}{told}{lost:.1f}s, "
                    + (
                        "around the same moment"
                        if begins
                        else f"the fix came and went until t={gps.evidence.time_end_s or lost:.1f}s, and the rejection was worst "
                        f"in that time (t={worst:.1f}s), though it first came at t={t:.1f}s"
                    )
                    + ": the velocities and positions it gives as it loses the satellites are wrong, so look at the GPS first."
                )
    return findings


def link_rejections_to_wrong_gps(findings: list[Finding]) -> list[Finding]:
    """EKF velocity/position rejections nothing else explains, that begin or are at their worst while the receiver's own
    data are wrong and its altitude runs away or its fix is lost, name that GPS finding."""
    upsets = [(a, b) for a, b, _, _ in _loss_of_control(findings)]
    for f in findings:
        seen = f.evidence.samples
        t = seen.get("gps_doubtful_at_s")
        # An antenna that no longer sees the sky goes wrong too.
        if f.check_id != "ekf" or t is None or f.explained_by or any(a <= t <= b for a, b in upsets):
            continue
        receiver = f"GPS{seen['gps_receiver']:.0f} " if "gps_receiver" in seen else "GPS "
        causes = [
            g.title
            for g in findings
            if g.check_id == "gps"
            and g.title.startswith(receiver)
            and (
                (ALT_RUNAWAY_TITLE in g.title and g.severity != Severity.INFO)
                or ("lost 3D fix" in g.title and g.severity == Severity.CRITICAL)
            )
            and g.evidence.time_start_s is not None
            and g.evidence.time_start_s - GPS_LEAD_S
            <= t
            <= (g.evidence.time_end_s or g.evidence.time_start_s)
        ]
        if not causes:
            continue
        f.explained_by.extend(causes)
        wrong = []
        if "gps_position_step_m" in seen:
            wrong.append(
                f"its position stepped {seen['gps_position_step_m']:.0f} m further than its own speed allows"
            )
        if "gps_speed_accuracy_mps" in seen:
            wrong.append(
                f"it rated its own speed accuracy at {seen['gps_speed_accuracy_mps']:.1f} m/s (GPA.SAcc)"
            )
        f.explanation += (
            f" Around t={t:.1f}s the {receiver.strip()} itself was wrong: {' and '.join(wrong)}. The EKF was rejecting bad GPS "
            "data, so look at the receiver, its antenna and what disturbs it first (see the GPS finding)."
        )
    return findings


GLITCH_LAG_S = (
    2.0  # design choice: the EKF rejects for 1 s before the firmware calls it a glitch (calcGpsGoodForFlight)
)


def link_rejections_to_wrong_heading(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """EKF rejections, and the GPS glitch the firmware makes of them, that nothing else explains name a wrong heading flown then."""
    heading = next((f for f in findings if f.title.startswith(HEADING_TITLE)), None)
    if heading is None:
        return findings
    seen = heading.evidence.samples
    backwards = next((f for f in findings if BACKWARDS_TITLE in f.title), None)
    if backwards is not None:
        heading.explained_by.append(backwards.title)
        heading.explanation += " The compass has negative scale factors, which turn the heading round (see that finding): set them right first."
    upsets = [(a, b) for a, b, _, _ in _loss_of_control(findings)]
    for f in findings:
        t, end = f.evidence.time_start_s, f.evidence.time_end_s
        if (
            f.title in ("Error: GPS (ECode 2)", GPS_GLITCH_TITLE)
            and f.severity != Severity.INFO
            and not f.explained_by
            and t is not None
            and seen["off_from_s"] <= t <= seen["off_to_s"] + GLITCH_LAG_S
            and not any(a <= t <= b for a, b in upsets)
        ):
            f.explained_by.append(heading.title)
            f.explanation += (
                f" The craft flew on a heading about {abs(seen['heading_error_deg']):.0f} deg wrong then (see that finding), so the EKF expected "
                "it to move another way than the GPS showed. That is no fault of the GPS."
            )
            continue
        if (
            f.check_id != "ekf"
            or not any(ratio in f.title for ratio in ("(SM)", "(SV)", "(SP)"))
            or f.severity == Severity.INFO
            or f.explained_by
            or t is None
            or end is None
            or any(a <= t <= b for a, b in upsets)
        ):
            continue
        if _rejected_in(log, f, max(t, seen["off_from_s"]), min(end, seen["off_to_s"])):
            f.explained_by.append(heading.title)
            f.explanation += (
                f" In this stretch the craft flew on a heading about {abs(seen['heading_error_deg']):.0f} deg wrong (see that finding): "
                "it moves another way than the EKF predicts, so look at the source of the heading first."
            )
    return findings


def _rejected_in(log: FlightLog, f: Finding, start: float, end: float) -> bool:
    """Whether the test ratio an EKF finding is about passed 1 between two times."""
    message = next((m for m in f.evidence.message_types if m in ("XKF4", "NKF4")), None)
    ratio = re.search(r"\((S[MVP])\)", f.title)
    if message is None or ratio is None:
        return False
    core = f.evidence.samples.get("ekf_core")
    t, v = log.series(message, ratio[1], int(core) if core is not None else None)
    return bool((v[(t >= start) & (t <= end)] > 1.0).any())


def link_height_rejections_to_barometer(findings: list[Finding]) -> list[Finding]:
    """EKF height rejections during lane switches that the barometer height set off name that finding."""
    baro = next((f for f in findings if f.check_id == "ekf" and f.title == LANE_BARO_TITLE), None)
    if baro is None or baro.evidence.time_start_s is None or baro.evidence.time_end_s is None:
        return findings
    for f in findings:
        t, end = f.evidence.time_start_s, f.evidence.time_end_s
        if (
            f.check_id != "ekf"
            or "(SH)" not in f.title
            or f.severity == Severity.INFO
            or t is None
            or end is None
        ):
            continue
        if t <= baro.evidence.time_end_s and end >= baro.evidence.time_start_s:
            f.explained_by.append(baro.title)
            f.explanation += (
                " The lane switches of this flight came from the same height error, in all cores at once: they share the "
                "barometer, so look at its reading first (see that finding)."
            )
    return findings


def link_to_barometer_jump(findings: list[Finding]) -> list[Finding]:
    """Lane switches and height rejections that begin with a barometer jump the flight answered name it."""
    jump = next((f for f in findings if f.check_id == "sensors" and f.title == BARO_JUMP_TITLE), None)
    if (
        jump is None
        or jump.severity == Severity.INFO
        or jump.evidence.time_start_s is None
        or jump.evidence.time_end_s is None
    ):
        return findings
    for f in findings:
        t = f.evidence.time_start_s
        if (
            f.check_id == "ekf"
            and ("(SH)" in f.title or "lane switch" in f.title)
            and t is not None
            and jump.evidence.time_start_s <= t <= jump.evidence.time_end_s + BARO_JUMP_ACTS_S
        ):
            f.explained_by.append(jump.title)
            f.explanation += " The barometer height jumped at that moment (see that finding), so the EKF was given a false height."
    return findings


def link_disarm_to_rc_return(findings: list[Finding]) -> list[Finding]:
    """The in-flight disarm the events check reports names the switch-on-RC-return finding for it."""
    for cause in (f for f in findings if f.check_id == "config" and f.title == RC_RETURN_DISARM_TITLE):
        t = cause.evidence.time_end_s
        for f in findings:
            if (
                f.check_id == "events"
                and f.title.startswith((DISARMED_TITLE, MOTOR_STOP_TITLE, INTERLOCK_TITLE))
                and t is not None
                and f.evidence.time_start_s == t
                and cause.title not in f.explained_by
            ):
                f.explained_by.append(cause.title)
                f.explanation += (
                    " This disarm came from the arm/disarm switch as the RC link returned (see that finding)."
                )
    return findings


def downgrade_rc_loss_before_return_disarm(findings: list[Finding]) -> list[Finding]:
    """RC-loss CRITICALs that ended before the link's return disarmed the vehicle become WARNs.

    The failsafe caught the loss: the vehicle was still flying (the config finding requires it)
    when the radio failsafe cleared, and the arm/disarm switch then stopped the motors.
    """
    for cause in (f for f in findings if f.check_id == "config" and f.title == RC_RETURN_DISARM_TITLE):
        clear, disarm = cause.evidence.time_start_s, cause.evidence.time_end_s
        if clear is None or disarm is None:
            continue
        for f in findings:
            if f.severity != Severity.CRITICAL or f.title not in RC_LOSS_TITLES:
                continue
            start, end = f.evidence.time_start_s, f.evidence.time_end_s
            if start is None or max(start, end or start) > disarm:
                continue
            f.severity = Severity.WARN
            f.explained_by.append(cause.title)
            f.explanation += (
                f" The vehicle was still flying when the radio failsafe cleared at t={clear:.1f}s, so the loss "
                "itself did not bring it down; the arm/disarm switch did as the link returned (see that finding)."
            )
    return findings


def spikes_of_the_crash(findings: list[Finding], impact_s: float | None) -> list[Finding]:
    """A brief attitude error in the last moments before the impact, or after it, is no passing gust."""
    for f in findings:
        t = f.evidence.time_start_s
        read_as = GUST_TXT if GUST_TXT in f.explanation else TURNED_TXT
        if impact_s is None or t is None or read_as not in f.explanation:
            continue
        if f.after_impact:
            when = f"It came {t - impact_s:.1f} s after the impact at t={impact_s:.1f}s: the wreck moving, not the flight."
        elif 0.0 < impact_s - t <= HIT_CALM_S:
            when = f"It came {impact_s - t:.1f} s before the impact at t={impact_s:.1f}s: read it as part of the crash, not as a gust."
        else:
            continue
        f.explanation = f.explanation.replace(read_as, when)
        f.recommendation = "Look at what happened in the seconds before the impact."
    return findings


def downgrade_after_impact(
    findings: list[Finding], armed: list[tuple[float, float]], impact_s: float | None
) -> list[Finding]:
    """What only began once the vehicle had hit the ground, and before it was armed again, is a WARN: a wreck's readings."""
    if impact_s is None:
        return findings
    until = min((a for a, _ in armed if a > impact_s), default=float("inf"))
    for f in findings:
        t = f.evidence.time_start_s
        # Vibration that was normal but for one stretch is as late as that stretch, whenever its first peak came.
        t = f.evidence.samples.get("critical_from_s", t)
        late = f.after_impact or ("critical_from_s" in f.evidence.samples and t is not None and t > impact_s)
        if not late or f.severity != Severity.CRITICAL or t is None or t >= until:
            continue
        if "crash" in f.title.lower():
            continue  # the record of the impact itself
        f.severity = Severity.WARN
        f.explanation += (
            f" It began {t - impact_s:.1f} s after the impact at t={impact_s:.1f}s, so it is what the crash left behind and not "
            "a fault in flight."
        )
    return findings


# Design choice: a pack still under its critical level this close to the end of a recording that stopped armed may be what
# stopped it.
EMPTY_AT_END_S = 30.0


def downgrade_critical_battery_flown_out(
    findings: list[Finding],
    armed: list[tuple[float, float]],
    impact_s: float | None,
    log: FlightLog | None = None,
    hits: Sequence[float] = (),
) -> list[Finding]:
    """A pack that only just reached its critical level, or the low one that set off the failsafe, in a flight that lost no thrust, control or supply, is a WARN.

    The level asks for a landing at once; the pack still held the vehicle up until it was down.
    """
    for f in findings:
        if f.check_id == "power" and f.title.startswith(LEVEL_NEVER_READ_TITLE):
            f.severity = (
                Severity.WARN
            )  # the failsafe it is merged with fired on a level that says nothing about the pack
    if log is not None and (log.is_telemetry or not log.has_all("ATT", "RCOU")):
        return findings  # it cannot tell what the pack did to the flight, or how the flight ended
    lost = [
        g.evidence.time_start_s
        for g in findings
        if g.evidence.time_start_s is not None
        and (
            g.check_id == "thrust_loss"
            or (g.check_id in ("attitude", "esc", "motors", "integrity") and g.severity == Severity.CRITICAL)
        )
    ]
    lost += [*hits, *([impact_s] if impact_s is not None else [])]
    stopped = [
        g.evidence.time_start_s
        for g in findings
        if g.check_id == "integrity" and g.severity == Severity.WARN and g.evidence.time_start_s is not None
    ]
    packs = [
        f
        for f in findings
        if f.check_id == "power" and ("critical voltage" in f.title or f.title == LOW_VOLTAGE_TITLE)
    ]
    for f in findings:
        t, end = f.evidence.time_start_s, f.evidence.time_end_s
        failsafe = f.check_id == "firmware" and f.title == BATTERY_FAILSAFE_TITLE
        if f.severity != Severity.CRITICAL or t is None or end is None or not (failsafe or f in packs):
            continue
        if not packs or not all(_battery_held(p, by_cells=True) for p in ([f] if f in packs else packs)):
            continue
        took_off = max((a for a, _ in armed if a <= t), default=0.0)
        if any(x >= took_off for x in lost) or any(0.0 <= x - end <= EMPTY_AT_END_S for x in stopped):
            continue
        f.severity = Severity.WARN
        f.explanation += (
            " Nothing gave way in that flight: no motor lost its thrust, the attitude held and no impact followed, so the "
            "pack carried the vehicle to the end of the flight"
        )
        if f in packs and not _battery_held(f):
            f.explanation += (
                f". It still held {f.evidence.samples['min_cell_volt']:.2f} V per cell: the configured level is above "
                f"{PER_CELL_CRIT_V:.1f} V per cell for this pack, so check the level and the cell count it was set for."
            )
        else:
            f.explanation += "." if f.title == LOW_VOLTAGE_TITLE else " with no margin left."
    return findings


# Design choice: a vehicle that stayed in the air this long after the last lasting rejection had flown through it.
FLOWN_THROUGH_S = 30.0


def downgrade_rejections_flown_through(
    findings: list[Finding], hits: Sequence[float] = (), kind: str | None = None
) -> list[Finding]:
    """An EKF rejection that was over long before the flight ended, that the firmware's own EKF check never acted on,
    and with nothing critical lost until then, is a WARN.

    Not on a rover, a boat or a sub: no check here tells whether one of those lost control.
    """
    if kind in ("rover", "sub"):
        return findings
    # A plane's EKF check runs in the VTOL position modes only (ArduPlane/ekf_check.cpp).
    quiet = "The firmware's EKF check never tripped on it and " if kind in ("copter", "heli") else ""
    lost = [
        g.evidence.time_start_s
        for g in findings
        if g.evidence.time_start_s is not None
        and g.severity == Severity.CRITICAL
        and (
            g.check_id in ("attitude", "esc", "thrust_loss", "motors", "gps")
            or g.title.startswith(DISARMED_TITLE)
        )
    ]
    for f in findings:
        s = f.evidence.samples
        if (
            f.check_id != "ekf"
            or f.severity != Severity.CRITICAL
            or s.get("flown_on_s", 0.0) < FLOWN_THROUGH_S
        ):
            continue
        start, end = s["rejected_from_s"], s["rejected_until_s"]
        if any(start - SLACK_S <= x <= end + FLOWN_THROUGH_S for x in [*lost, *hits]):
            continue
        f.severity = Severity.WARN
        f.explanation += (
            f" The last lasting rejection ended at t={end:.1f}s, and after each one the vehicle stayed in the air for "
            f"{s['flown_on_s']:.0f} s or more. {quiet}{'no' if quiet else 'No'} control was lost in the {FLOWN_THROUGH_S:.0f} s after it, so it was "
            "flown through: a sensor to look at, not what ended the flight."
        )
    return findings


OVER_NOTE = "It was over by"
# What acts on a flight only while it lasts: an EKF rejection and the firmware's word on it, a fence breach, a pack at its
# critical level, a climb with the throttle closed. A dead sensor, motor or GPS stays a fault however the flight ended, and a
# radio or GPS loss is judged by its own check.
_PASSING = (
    ("ekf", " variance ("),
    ("firmware", "EKF variance"),
    ("events", "FAILSAFE_FENCE"),
    ("power", "critical voltage"),
    ("motors", ZERO_CLIMB_TITLE),
)


def downgrade_flown_out(
    findings: list[Finding], log: FlightLog, impact_s: float | None, hits: Sequence[float] = ()
) -> list[Finding]:
    """A passing fault that was over FLEW_ON_S before its flight ended, with nothing lost from its start to the end, is a WARN.

    A recording that stops in the air under control ends the flight too, except for a pack: that may be what stopped it.
    """
    if (
        log.is_telemetry
        or not log.flight_state_logged
        or log.meta.vehicle_kind not in ("copter", "heli", "plane")
    ):
        return findings  # it cannot tell how the flight ended, or no check tells whether control was lost
    lost = [
        g
        for g in findings
        if g.severity == Severity.CRITICAL
        and (
            g.check_id in ("attitude", "esc", "thrust_loss", "motors")
            or g.title.startswith((DISARMED_TITLE, MOTOR_STOP_TITLE, INTERLOCK_TITLE, IDLE_IN_AIR_TITLE))
        )
    ]
    crashes = [
        float(r["timestamp"])
        for r in log.get("ERR")
        if r.get("Subsys") == ERR_CRASH_CHECK and r.get("ECode") and "timestamp" in r
    ]
    cut = any(f.title == CUT_UNDER_CONTROL_TITLE for f in findings)
    stopped = cut and impact_s is not None and impact_s >= (log.meta.duration_s or 0.0)
    over_at: list[tuple[Finding, float, float]] = []
    lasting: set[str] = (
        set()
    )  # the same fault came more than once and one of them was not flown through: all stay as they are
    for f in findings:
        t0 = f.evidence.time_start_s
        if f.severity != Severity.CRITICAL or t0 is None:
            continue
        # A radio failsafe that was over in a moment, in a flight that still ended with a landing and a disarm.
        back = short_radio_loss_landed(log, t0) if f.title in RC_LOSS_TITLES else None
        if back is None and not any(f.check_id == check and part in f.title for check, part in _PASSING):
            continue
        if f.check_id == "power" and (stopped or not _battery_held(f)):
            lasting.add(f.title)
            continue
        end = max(f.evidence.time_end_s or t0, back or 0.0)
        on = flown_after(log, end)
        over = next((b for a, b in log.armed_intervals() if a <= end <= b), end) + SLACK_S
        after = [g.evidence.time_start_s for g in lost if g is not f and g.evidence.time_start_s is not None]
        after += crashes + ([impact_s] if impact_s is not None and not stopped else [])
        if (
            (on < FLEW_ON_S and back is None)
            or any(t0 - SLACK_S <= x <= over for x in after)
            # A jolt it flew on from for as long was no crash either.
            or any(t0 - SLACK_S <= h <= end + FLEW_ON_S and flown_after(log, h) < FLEW_ON_S for h in hits)
        ):
            lasting.add(f.title)
        else:
            over_at.append((f, end, on))
    for f, end, on in over_at:
        if f.title in lasting:
            continue
        f.severity = Severity.WARN
        f.explanation += (
            f" {OVER_NOTE if f.evidence.time_end_s else 'It came at'} {end:.1f}s and the vehicle flew on for {on:.0f} s. From "
            "its start to the end of that flight no attitude, motor or thrust was lost and no crash followed, so it did not bring "
            "the vehicle down. What set it off is still there: find it before the next flight."
        )
    return findings


# Design choice: the six forum logs that lost control in the mode the EKF failsafe chose did so 9 to 53 s after it.
BLIND_FLIGHT_S = 60.0


def link_loss_to_blind_flight(findings: list[Finding], log: FlightLog) -> list[Finding]:
    """The first loss of control in the mode the EKF failsafe chose names the navigation fault that set it off.

    Copter's failsafe_ekf_event leaves for LAND or ALT_HOLD, and nothing holds the horizontal position there. Drifting
    into something costs the attitude or a motor's thrust; ESCs that lost their power did not lose it to the wind.
    """
    if log.meta.vehicle_kind not in ("copter", "heli"):
        return findings
    modes = sorted((float(r["timestamp"]), log.mode_reason(r)) for r in log.get("MODE") if "timestamp" in r)
    losses = [
        f
        for f in findings
        if f.check_id in ("attitude", "thrust_loss", "esc")
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
    ]
    if not losses:
        return findings
    first = min(losses, key=lambda f: f.evidence.time_start_s or 0.0)
    t = first.evidence.time_start_s or 0.0
    since, reason = next(((a, r) for a, r in reversed(modes) if a <= t), (0.0, None))
    # A loss right at the failsafe was already under way when the EKF gave up.
    if reason != MODE_REASON_EKF_FAILSAFE or not SLACK_S <= t - since <= BLIND_FLIGHT_S or first.explained_by:
        return findings
    armed = log.armed_intervals()
    if first.check_id == "esc" or (armed and not any(a <= since and t <= b for a, b in armed)):
        return findings
    faults = [
        f
        for f in findings
        if (f.check_id in ("gps", "ekf") or f.title == "Firmware reported EKF variance")
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
        and f.evidence.time_start_s - SLACK_S
        <= since
        <= (f.evidence.time_end_s or f.evidence.time_start_s) + SLACK_S
    ]
    if not faults:
        return findings
    cause = min(faults, key=lambda f: (f.check_id != "gps", f.evidence.time_start_s or 0.0))
    first.explained_by.append(cause.title)
    first.explanation += (
        f" It came {t - since:.0f} s after the EKF failsafe had taken the copter out of its position-holding mode at "
        f"t={since:.0f}s (see '{cause.title}'). Without a position the copter may have drifted with the wind into something, "
        "so look at the navigation fault first."
    )
    return findings


RECOVERED_NOTE = "The vehicle was back on its demand by"


def _peak_tilt_error(f: Finding) -> float:
    """The largest roll, pitch or lean tracking error an attitude finding recorded (deg)."""
    peaks = [
        float(v)
        for k, v in f.evidence.samples.items()
        if k.startswith("peak_err_deg_") and not k.endswith("_yaw") and isinstance(v, (int, float))
    ]
    return max(peaks, default=0.0)


def flown_through_warnings(findings: list[Finding], log: FlightLog, impact_s: float | None) -> set[str]:
    """Titles of the GPS and supply warnings that the vehicle flew on after for SURVIVED_GAP_S or more.

    A weak fix or a sagging pack acts only while it lasts, so such a warning is listed behind the others. An EKF or
    compass rejection that stops may leave its cause in place, so those keep their order.
    """
    flown: set[str] = set()
    for f in findings:
        end = f.evidence.time_end_s
        if f.check_id not in ("gps", "power") or f.severity != Severity.WARN or f.after_impact or end is None:
            continue
        on = flown_after(log, end, impact_s)
        if on >= SURVIVED_GAP_S and not f.explained_by and NOT_BACK_NOTE not in f.explanation:
            flown.add(f.title)
            if OVER_NOTE not in f.explanation:
                f.explanation += f" {OVER_NOTE} {end:.1f}s and the vehicle flew on for {on:.0f} s."
    return flown


def survived_faults_last(findings: list[Finding]) -> list[Finding]:
    """Move navigation CRITICALs the vehicle had already flown through behind the loss of control.

    Runs on the sorted list. A GPS, compass or EKF fault that was over well before the attitude,
    a motor or its thrust was lost, or a heading fault that had been running for a minute of controlled flight,
    is a real fault but not what brought the vehicle down. Nor is vibration that a motor outlived by a minute. The loss's own explanations stay first.
    """
    losses = [
        f
        for f in findings
        if (
            f.check_id in ("attitude", "esc", "thrust_loss")
            or f.title.startswith((DISARMED_TITLE, MOTOR_STOP_TITLE, INTERLOCK_TITLE))
        )
        and f.severity == Severity.CRITICAL
        and not f.after_impact
        and f.evidence.time_start_s is not None
    ]
    if not losses:
        return findings
    loss = min(losses, key=lambda f: f.evidence.time_start_s or 0.0)
    t = loss.evidence.time_start_s or 0.0
    named = {title for f in losses for title in f.explained_by}
    # A stall is a matter of airspeed. The heading can reach it only through the EKF's wind estimate, when that
    # stands in for a sensor and the autopilot sets the throttle by it.
    stalled = loss.title == STALL_TITLE and (
        "ARSP" in loss.evidence.message_types or bool(loss.evidence.samples.get("pilot_set_throttle"))
    )
    survived = []
    for f in findings:
        t0, t1 = f.evidence.time_start_s, f.evidence.time_end_s
        navigation = f.check_id in ("gps", "compass", "ekf") or f.title.startswith("No EKF yaw source")
        # A motor that fails long after the radio failsafe changed the mode did not fail for want of a link (29778_0).
        radio = f.title == RADIO_MODE_TITLE and loss.check_id in ("esc", "thrust_loss")
        shaking = f.check_id == "vibration" and loss.check_id in ("esc", "thrust_loss")
        if not (navigation or shaking or radio) or f.severity != Severity.CRITICAL or f.title in named:
            continue
        if t0 is None or t1 is None or f.after_impact:
            continue
        # A flyaway runs until the collision, or until the pilot stops the motors because of it, so a position or
        # velocity fault counts only once it is over; so does any fault before a disarm.
        heading = f.check_id == "compass" or "(SM)" in f.title or f.title.startswith("No EKF yaw source")
        # Vibration reaches the attitude through the estimate and drives all motors alike. One motor pinned while the
        # craft still followed its demand (peak_err_deg) is that motor, so a shorter controlled flight is enough.
        pinned = shaking and "peak_err_deg" in loss.evidence.samples
        run = SURVIVED_GAP_S if pinned else SURVIVED_RUN_S
        # A receiver that keeps losing its fix does not take the thrust of one motor (101332_0).
        satellites = f.check_id == "gps" and loss.check_id in ("esc", "thrust_loss")
        outlasted = (heading or shaking or satellites) and t0 <= t - run and loss.check_id != "events"
        if t1 <= t - SURVIVED_GAP_S or outlasted or (radio and t0 <= t - SURVIVED_GAP_S):
            survived.append(f)
            f.explanation += (
                f" The vehicle flew on under control until {t:.1f}s, {t - t0:.0f} s after this began, "
                + (
                    f"so look at the failure then first ({loss.title}). Shaking this long can have worn the motor, the "
                    "propeller or the wiring that failed."
                    if shaking
                    else f"so it is a separate fault to fix and not the first suspect for the loss of control ({loss.title})."
                )
            )
        elif stalled and (f.check_id == "compass" or "magnetometer" in f.title):
            survived.append(f)
            f.explanation += (
                " A compass fault turns the heading and does not slow the plane, so it is a separate fault to fix and "
                "not the first suspect for the stall."
            )
    rest = [f for f in findings if f not in survived]
    at = max(rest.index(f) for f in losses) + 1
    return rest[:at] + survived + rest[at:]


def earlier_flight_last(findings: list[Finding], flight_start_s: float | None) -> list[Finding]:
    """Move a bare loss of attitude, and the crash report on it, of an earlier flight behind the CRITICALs of the flight that crashed.

    Runs on the sorted list. That loss says no why, and the vehicle was armed again after it (103707_1: a tip-over at takeoff five
    minutes before a motor gave out). An earlier finding that names a fault stays in its place.
    """
    if flight_start_s is None:
        return findings

    def earlier(f: Finding) -> bool:
        t = f.evidence.time_end_s if f.evidence.time_end_s is not None else f.evidence.time_start_s
        bare = BARE_LOSS.fullmatch(f.title) or f.title == CRASH_REPORT_TITLE
        return bool(bare) and f.severity == Severity.CRITICAL and t is not None and t < flight_start_s

    named = [
        i
        for i, f in enumerate(findings)
        if f.severity == Severity.CRITICAL
        and not f.after_impact
        and f.check_id in ("thrust_loss", "esc")
        and (f.evidence.time_start_s or 0.0) >= flight_start_s
    ]
    if not named:
        return findings
    at = max(named) + 1
    moved = [f for f in findings[:at] if earlier(f)]
    return [f for f in findings[:at] if f not in moved] + moved + findings[at:]


def recovered_loss_first(findings: list[Finding]) -> list[Finding]:
    """Move sensor and estimator warnings behind an attitude loss the vehicle recovered from, or that ended the log.

    Runs on the sorted list. The loss is a warning only because there was height left, so it stays the first
    thing to look at; a navigation or vibration warning that it does not name was flown through. So was a setting, when
    the recording ended in the loss.
    """
    ended = {title for f in findings if f.check_id == "integrity" for title in f.explained_by}
    losses = [
        f
        for f in findings
        if f.check_id == "attitude"
        and f.severity == Severity.WARN
        and not f.after_impact
        and (RECOVERED_NOTE in f.explanation or f.title in ended)
    ]
    if not losses:
        return findings
    named = {title for f in losses for title in f.explained_by}
    first = findings.index(losses[0])
    passed = ["gps", "compass", "ekf", "vibration"] + ["param_audit"] * (losses[0].title in ended)
    behind = [
        f
        for f in findings[:first]
        if f.check_id in passed and f.severity == Severity.WARN and f.title not in named
    ]
    rest = [f for f in findings if f not in behind]
    at = max(rest.index(f) for f in losses) + 1
    return rest[:at] + behind + rest[at:]


# Design choice: a fault of the launch or of a setting this close before a loss of attitude is the first suspect for it.
FAULT_BEFORE_LOSS_S = 6.0


def fault_of_the_moment_first(findings: list[Finding]) -> list[Finding]:
    """Move a launch or setting warning that began just before a bare loss of attitude in front of it.

    Runs on the sorted list. The loss names no reason, and those two checks tell what went wrong at that moment (37840_0: the
    throttle jumped to full at the launch; 68125_0: launched too slowly to fly; 60455_0: AutoTune without
    the initial setup).
    """
    out = list(findings)
    bare = [
        f
        for f in findings
        if BARE_LOSS.fullmatch(f.title.removesuffix(" during AutoTune")) and not f.explained_by
    ]
    for loss in bare:
        t = loss.evidence.time_start_s
        for f in findings:
            at = f.evidence.time_start_s
            if (
                t is None
                or at is None
                or f.check_id not in ("launch", "param_audit")
                or f.severity == Severity.INFO
            ):
                continue
            if t - FAULT_BEFORE_LOSS_S <= at <= t and out.index(f) > out.index(loss):
                out.remove(f)
                out.insert(out.index(loss), f)
    return out


def downgrade_recovered_attitude_loss(findings: list[Finding], recovered_s: float | None) -> list[Finding]:
    """A loss of attitude the vehicle recovered from, in a flight that ended without an impact, is a warning."""
    if recovered_s is None:
        return findings
    for f in findings:
        if f.check_id == "attitude" and f.severity == Severity.CRITICAL:
            f.severity = Severity.WARN
            # ``recovered_s`` ends the log's last excursion, which need not be this one (142096_0: 599 s against 725 s).
            back = min(recovered_s, f.evidence.time_end_s or recovered_s)
            f.explanation += (
                f" {RECOVERED_NOTE} {back:.1f} s, flew on and came down level, so this did "
                "not bring it down; it can the next time, with less height to recover in."
            )
    return findings


def downgrade_loss_flown_on_after(
    findings: list[Finding], flown: tuple[float, float] | None
) -> list[Finding]:
    """A plane's losses of attitude up to ``flown`` (the end of the last one, seconds flown after it) are warnings.

    The flight may have ended badly, so what began after that keeps its severity.
    """
    if flown is None:
        return findings
    end, seconds = flown
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id == "attitude" and f.severity == Severity.CRITICAL and t is not None and t <= end:
            f.severity = Severity.WARN
            back = min(end, f.evidence.time_end_s or end)
            f.explanation += (
                f" {RECOVERED_NOTE} {back:.1f} s and flew on for another {seconds + end - back:.0f} s, so this did not bring it "
                "down; it can the next time, with less height to recover in."
            )
    return findings


def explanations_first(findings: list[Finding]) -> list[Finding]:
    """Move each finding another one names in ``explained_by`` to just before it.

    Runs on the sorted list. Only titles present in the report move; a finding is moved once,
    in front of the first finding that names it.
    """
    out = list(findings)
    for f in findings:
        for title in f.explained_by:
            causes = [c for c in out if c.title == title and c is not f]
            if not causes:
                continue
            cause = causes[0]
            if out.index(cause) > out.index(f):
                out.remove(cause)
                out.insert(out.index(f), cause)
    return out
