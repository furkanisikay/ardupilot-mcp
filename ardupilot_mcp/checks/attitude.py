# SPDX-License-Identifier: AGPL-3.0-only
"""Attitude tracking check (the crown-jewel check).

Reads the ``ATT`` message, which logs both the *demanded* attitude
(DesRoll/DesPitch/DesYaw) and the *achieved* attitude (Roll/Pitch/Yaw) in
degrees. For each axis the tracking error is ``actual - desired``. Yaw is
circular, so its error is wrapped into [-180, 180].

A large, *sustained* gap between demand and achievement means the autopilot
asked for an attitude the airframe never reached: loss of control, a mechanical
failure (broken/slipping motor, control surface), wrong tuning, or an
underpowered/overweight craft. A brief spike is far less alarming (a gust or a
single aggressive stick input) than a multi-second divergence.

Copter and heli are judged the way the firmware judges them. Their crash and parachute
checks look at the thrust-vector ("lean") error, the angle between the demanded and the
achieved thrust direction, and call 30 deg of it held for 1 s a loss of control; heading
is not part of it (ArduCopter/crash_check.cpp, AC_AttitudeControl get_att_error_angle_deg).
So roll and pitch are judged together as that lean error, named after the axis that
carried most of it, and a yaw divergence is at most a warning: the motor mixer fits yaw
into whatever room roll and pitch leave (AP_MotorsMatrix output_armed_stabilizing), so
heading is the first thing a saturated or failing motor gives up.

Enrichment: if ``RCOU`` motor outputs were saturated (any of C1..C4 averaging
above ~1950 us) during the worst divergence window, the craft was likely simply
underpowered for the demand, and we say so. On a plane, an aileron output (``AETR.Ail``)
held near neutral while roll was off target is named, with the speed scaler (``AETR.SS``)
when it sat at its floor at a ground speed above AIRSPEED_MIN. This is deterministic and
additive.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np

from ..ardupilot_meta import AUX_SWITCH_PWM_HIGH, AUX_SWITCH_PWM_LOW, mode_name
from ..flight_log import FIX_3D, FLEW_M, NEVER_FLEW_MS, FlightLog, kept
from ..model import Finding, Severity
from .base import Check, register_check
from .util import Interval, intervals_above, make_finding, safe_max, vertical_gains, wrap_180

# A divergence held this long is "sustained" rather than a transient spike.
SUSTAINED_S = 1.0
# Sustained error above this is a loss-of-tracking emergency.
CRIT_DEG = 25.0
# Sustained error in this band is concerning but not (yet) critical.
WARN_DEG = 15.0
# A brief error above this still warrants a warning even if it self-corrects.
BRIEF_WARN_DEG = 30.0
# Design choice: a tracking error past a quarter turn is an aircraft on its side or beyond, not a gust.
GUST_MAX_DEG = 90.0
# An error that ends within a sample with the target within TARGET_ON_CRAFT_DEG of a craft that leans past LEAN_CRIT_DEG was not
# corrected: AC_AttitudeControl::relax_attitude_controllers puts the target onto the craft. Design choice: a motor is named when it
# ran highest and the opposite one lowest while the error grew from WENT_OVER_FROM_DEG past 30 deg, and the craft fell within 45 deg
# of it. Five forum copters end so. It names four motors: the one of the label in 17584_2 and 58505_0, and in 41956_0 that of the
# thrust loss found by itself.
TARGET_ON_CRAFT_DEG, WENT_OVER_FROM_DEG, WENT_OVER_COS = 5.0, 10.0, 0.7
WENT_OVER_TITLE = "The craft went over"
COPTER_STUNT_MODES = {1, 14}  # ACRO and FLIP (ArduCopter/mode.h)
# Checks whose findings are settings: parameters, calibration, what is wired or reversed.
SETTING_CHECKS = {"param_audit", "calibration", "config"}
AIRFRAME_ADVICE = (
    "Inspect the airframe for mechanical failure (motor/ESC/prop, control linkage) and "
    "review whether the craft is overweight or under-powered for the demanded maneuvers."
)
# RCOU PWM (us) at or above which a motor output is treated as saturated/maxed-out,
# the same level as the motors check.
MOTOR_SATURATION_US = 1950.0
# Design choice: the saturation window extends this far either side of the worst
# divergence, so a brief one still holds RCOU samples (RCOU logs at ~10 Hz and up).
SATURATION_PAD_S = 0.5

# Copter's own loss-of-control rule: a thrust-vector error over 30 deg ("30 degrees off from
# target indicates a loss of control") held for 1 s (PARACHUTE_CHECK_ANGLE_DEVIATION_DEG,
# PARACHUTE_CHECK_TRIGGER_SEC; the crash check uses the same 30 deg). ArduCopter/crash_check.cpp.
LEAN_CRIT_DEG = 30.0
LEAN_CRIT_S = 1.0
# Design choice: critical excursions this close together are one loss of control, dated from the first.
EPISODE_GAP_S = 5.0
FIRST_AXIS_OVER, FIRST_AXIS_CLEAR = (
    1.1,
    1.5,
)  # design choice: under the first a tie, from the second on one axis alone
# Design choice: a QuadPlane that yaws with servos (tilting motors, a tricopter's tail), was asked for a turn of VTOL_YAW_DPS or more and
# turned the other way by as much has a yaw output that works against it (143955_0: +66 asked, -43 turned, 340 deg round). The next of
# these turned back at 26 deg/s, in a flight a developer called uneventful (145690_12). A frame that yaws by motor torque has the motors
# check's yaw spin. A heading behind for VTOL_YAW_NOTE_S is a note.
VTOL_YAW_NOTE_S = 5.0
VTOL_YAW_DPS = 30.0
VTOL_YAW_AWAY_TITLE = "Heading not held: the craft turned against the asked yaw"
GUST_TXT = "A short excursion like this is usually a gust or aggressive input rather than a failure, but it is worth a glance."
# A target that moved less than STICK_LEVEL_DEG from a second before the excursion to its end did not cause it.
STILL_TXT = "The target moved by only {:.0f} deg meanwhile, so no stick and no mode asked for it. "
TURNED_TXT = "Something turned the craft: a gust, a hit, the ground at take-off or landing, or a motor that gave too little or too much."
FIRST_AXIS_S = 0.3  # design choice: a multirotor that lost a motor turns through the other axis as well within half a second
# Design choice: excursions past the lean limit SWING_GAP_S or less apart are one swinging loss of control, dated from the
# first. In AutoTune (Copter mode 15) the AUTOTUNE_LOOK_S after it are searched for a swing to both sides of the target
# (145446_0: 129 and 72 deg of roll 5 s into AutoTune).
SWING_GAP_S, AUTOTUNE_LOOK_S, COPTER_AUTOTUNE = 1.0, 3.0, 15
# Above this lean error the attitude controller scales its yaw correction down, and above twice
# it stops correcting heading (AC_ATTITUDE_THRUST_ERROR_ANGLE, AC_AttitudeControl.h/.cpp).
THRUST_ERROR_YAW_LIMIT_DEG = 30.0
# The heading target never leads the actual heading by more than this (less with a high yaw rate
# P; see docs/SOURCES.md for why the constant is used): past it the controller
# drags the target along (AC_ATTITUDE_YAW_MAX_ERROR_ANGLE_RAD, thrust_heading_rotation_angles).
# Logged errors reach 45-48 deg at the cap (Euler angles of a leaning target), so from 44 deg on
# the real heading was further off than the log shows.
YAW_ERROR_CAP_DEG = 45.0
# Before 4.5 the cap was AC_ATTITUDE_ACCEL_Y_CONTROLLER_MAX_RADSS / ATC_ANG_YAW_P, i.e. 120 deg / P
# (Q_A_ANG_YAW_P on a QuadPlane, which flies the same controller; Plane-4.4.4).
YAW_CAP_BEFORE_4_5_DEG = 120.0
# A tailsitter's ATT record turns by 90 deg with the VTOL view (Tailsitter_Transition::show_vtol_view, Plane-4.6.3), so on entering a
# VTOL mode the pitch reads up to 90 deg off its target until the craft stands on its tail. Tailsitter::transition_vtol_complete gives
# the turn up to Q_TAILSIT_ANG_VT (45 deg) 1.5 times what Q_TAILSIT_RAT_VT (50 deg/s) needs; the VTOL controller flies the rest.
# Design choice: this long at most.
STAND_UP_S = 4.0
# The mixer grants yaw at least MOT_YAW_HEADROOM thousandths of its range (AP_MotorsMatrix::output_armed_stabilizing, "yaw_allowed =
# MAX(yaw_allowed, _yaw_headroom/1000)", Copter-3.6.12 and 4.6.3). Default of the gain: AC_ATC_MULTI_RATE_YAW_P,
# AC_AttitudeControl_Multi.h (Copter-4.6.3). Design choice: under half of it the gain is low.
RATE_YAW_P_DEFAULT, YAW_P_LOW = 0.18, 0.5
# MAV_CMD_DO_SET_ROI. Design choice: within 2 m, the size of a usual position hold, the bearing to the point says nothing.
CMD_SET_ROI, ROI_NEAR_M, M_PER_DEG, COPTER_AUTO = 201, 2.0, 111319.5, 3


def rate_defaults(log: FlightLog) -> dict[str, float]:
    """The roll and pitch rate P, I and D a multicopter's firmware starts with, as that firmware counts them."""
    old = "RATE_RLL_P" in log.params  # up to Copter 3.3
    gains = RATE_DEFAULTS_3_3 if old else {"P": RATE_P_DEFAULT, "I": RATE_I_DEFAULT, "D": RATE_D_DEFAULT}
    frame = (
        log.frame()[0] if old else log.params.get("FRAME_CLASS")
    )  # 3.4, without FRAME_CLASS, makes no exception
    return gains | RATE_DEFAULTS_Y6 if frame == FRAME_Y6 else gains


def yaw_error_cap(log: FlightLog) -> float:
    """The largest lead (deg) the firmware lets the heading target keep over the actual heading."""
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    p = float(log.params.get(log.param_name("ATC_ANG_YAW_P", "Q_A_ANG_YAW_P"), 0) or 0)
    if m and (int(m[1]), int(m[2])) < (4, 5) and p > 0:
        return YAW_CAP_BEFORE_4_5_DEG / p
    return YAW_ERROR_CAP_DEG


# With an external gyro (H_TAIL_TYPE 1) ACRO passes the rudder stick straight to the tail (mode_acro_heli.cpp,
# supports_yaw_passthrough), so ATT.DesYaw is no target there. Design choice: a helicopter's heading that ran off for less than
# HELI_YAW_WARN_S with the tail under HELI_TAIL_FULL of its range lagged a turn and is a note. Of the 22 forum helicopters with a
# lost heading that leaves 13; the nine others are not labelled with the tail, four of them are healthy flights.
HELI_EXTERNAL_GYRO, HELI_ACRO = 1, 1
HELI_YAW_WARN_S, HELI_TAIL_FULL = 3.0, 0.95


# Vehicles judged by that rule (Copter's crash_check runs for multirotors and helis alike).
LEAN_KINDS = {"copter", "heli"}
# Design choice: the airspeed note uses the last CTUN sample at most this old at the onset.
SPEED_NOTE_MAX_AGE_S = 1.0

# ArduPlane modes in which ATT.DesRoll/DesPitch (nav_roll_cd/nav_pitch_cd) is not the
# attitude the pilot or autopilot asked for: MANUAL writes the current attitude, STABILIZE
# writes 0 while the pilot banks with stick mixing, TRAINING writes 0 inside its limits, and
# ACRO writes a locked error or the current attitude (ArduPlane/mode_manual.cpp,
# mode_stabilize.cpp, mode_training.cpp, mode_acro.cpp, Plane-4.6). Mode numbers: PLANE_MODES.
PLANE_NO_TARGET_MODES = {0, 2, 3, 4}  # MANUAL, STABILIZE, TRAINING, ACRO
# Plane's roll and pitch controllers follow their demand with a first-order time constant
# (RLL2SRV_TCONST / PTCH2SRV_TCONST, "time constant in seconds from demanded to achieved" angle,
# default 0.5 s; AP_RollController.cpp, AP_PitchController.cpp), so a demand that jumps
# (a turn reversal in AUTO, a waypoint change) is followed by an error that closes over a few
# time constants. Design choice: a Plane divergence that starts within STEP_LOOKBACK_S of the
# demand moving more than CRIT_DEG, and is over within STEP_LAG_MAX_S, is that lag. Validation:
# in completed flights of the forum landing logs all five such criticals were turn reversals in
# AUTO (demand steps of 26-59 deg, 1.0-1.4 s); in the crash pools it changes no labelled loss.
STEP_LOOKBACK_S = 1.0
STEP_LAG_MAX_S = 1.5
# A demand that keeps moving after the divergence starts (a 90 deg turn reversal in RTL) is the
# same lag seen later. Design choice: a Plane divergence is also that lag when the demand moved
# more than CRIT_DEG from STEP_LOOKBACK_S before it to its end, the aircraft was rotating toward
# the demand in at least TOWARD_MIN_FRACTION of the samples where it rotated faster than
# MOVING_RATE_DEG_S, and it was over within the time the controller itself needs. That time
# follows the firmware: the demanded rate is the angle error over the time constant, capped at
# RLL2SRV_RMAX (PTCH2SRV_RMAX_UP / _DN), so a step of S deg is rate-limited until the error is
# down to RMAX x TCONST and then closes like a first-order lag; LAG_TCONSTS time constants
# (98% closed) plus (S - RMAX x TCONST) / RMAX. A loss of control rotates away from the demand.
# Validation on the 100 Plane attitude criticals in the 215 real logs: in the crash logs no
# fixed-wing critical rotated toward the demand more than 79% of the time, so none of them
# changes; every critical it turns into a warning is in a flight that ended normally (turn
# reversals in FBWA, AUTO, RTL and TAKEOFF, AUTOTUNE's full-deflection roll steps). The windy
# FBWA upset in forum 99954 rotated toward the demand 51% of the time, with the aileron and
# elevator at their limits, and stays critical.
TOWARD_MIN_FRACTION = 0.90
MOVING_RATE_DEG_S = 5.0
LAG_TCONSTS = 4.0
TCONST_DEFAULT_S = 0.5  # RLL2SRV_TCONST / PTCH2SRV_TCONST default
# RLL2SRV_RMAX, PTCH2SRV_RMAX_UP and _DN default to 0, which disables the rate limit.
# Bank no plane mode with an attitude target can ask for: ROLL_LIMIT_DEG and Q_ANGLE_MAX end at 90 and 80 deg
# (Parameters.cpp, quadplane.cpp). Design choices: held ROLLED_OVER_S; dated from the last moment within
# ROLLED_OVER_LEAD_S before it that roll and pitch were both inside LEAN_CRIT_DEG.
ROLLED_OVER_DEG = 90.0
ROLLED_OVER_S = 0.2
ROLLED_OVER_LEAD_S = 3.0
PLANE_ACRO_MODES = {23}  # QACRO: the pilot commands rates, so rolling over is allowed
INVERTED_COMMANDS = {210, 42702}  # MAV_CMD_DO_INVERTED_FLIGHT, MAV_CMD_NAV_SCRIPT_TIME (aerobatics)
ALLOW_SWITCH_REV = 1 << 7  # RC_OPTIONS: RCn_REVERSED turns switches round too (RC_Channel.h)
# Design choice: a plane this close to its takeoff height as the roll began tipped over on the ground (130573_0).
ALOFT_M, ALOFT_MS, ALOFT_FALL_S = 2.0, 5.0, 4.0
PLANE_AUTO = 10
INVERTED_OPTION = 43  # RC_Channel.h AUX_FUNC INVERTED: upside down on purpose
# ArduPlane VTOL modes run the multicopter attitude controller, not the fixed-wing one.
PLANE_AUTOTUNE = 8
PLANE_Q_MODES = {17, 18, 19, 20, 21, 22, 23, 25}  # QSTABILIZE..QACRO, LOITER_ALT_QLAND
# Plane's roll and pitch rate controllers command the surface as the sum of their P, I, D, FF
# and DFF terms, in degrees of deflection (AP_RollController / AP_PitchController
# _get_rate_out), and log each term in PIDR / PIDP. When the integrator points the surface
# against the demanded rotation and is larger than the other terms together, the surface stays
# on the wrong side however the demand moves. Design choice: that is reported when it held for
# INTEGRATOR_HELD_FRACTION of the first INTEGRATOR_WINDOW_S of a Plane critical (counting
# samples whose demanded rate is above MOVING_RATE_DEG_S). Validation on the 100 Plane attitude
# criticals in the 215 real logs: it holds in three, all crashes (forum 128317's dive that did
# not pull out, and the benchmark's 117787_0 and 137589_1), and in no flight that ended normally.
INTEGRATOR_WINDOW_S = 1.5
INTEGRATOR_HELD_FRACTION = 0.75
# AETR.Ail is the aileron output in centidegrees, constrained to +-4500 before the flaperon
# and elevon mixers (ArduPlane/servos.cpp flaperon_update, Plane-4.7.0). Design choice: an
# aileron within AILERON_FLAT_FRACTION of full travel for SURFACES_FLAT_MIN_S, while roll is
# more than WARN_DEG off target in a mode where the fixed-wing controller tracks it, is a
# roll surface that is not correcting. Validation on all 29 plane logs of the benchmark and
# pools: the longest such run on a working aircraft was 0.3 s; on forum 146120 (a tilt-rotor
# whose flaperons stayed at trim in FBWA until it rolled in) 7.5 s.
AILERON_FULL_SCALE = 4500.0
AILERON_FLAT_FRACTION = 0.05
SURFACES_FLAT_MIN_S = 3.0
# Plane::calc_speed_scaler (ArduPlane/Attitude.cpp, same in Plane-4.6.3 and 4.7.0) drops the
# speed scaler towards 0.001 at zero airspeed in VTOL modes and VTOL-assisted flight when the
# airspeed estimate is below AIRSPEED_MIN / 2, which holds the surfaces near neutral. A logged
# AETR.SS at or below SPEED_SCALER_FLOOR is that floor. Design choice: it is named only when
# the GPS ground speed was above AIRSPEED_MIN, where a near-zero airspeed estimate is wrong;
# at hover speed the floor is the firmware working as designed, and nothing is said.
SPEED_SCALER_FLOOR = 0.01
# A copter lean finding that starts as roll or pitch rate swinging back and forth while the attitude
# target stays put was not a demand the aircraft failed to follow: the controller was overcorrecting
# (too much gain or too little filtering for the airframe, or a flexible frame feeding back into the
# loop), and each swing grew until tracking was lost. A swing through zero also resets the lean error,
# which is why such a divergence can miss the 30 deg / 1 s rule. Design choice: RATE is averaged into
# OSC_BIN_S blocks (10 Hz, the slowest RATE logging in the benchmark) so a fast log's sensor noise is
# not read as swings; a swing is a stretch of one sign at least OSC_MIN_BLOCKS blocks long peaking
# above OSC_RATE_DPS; OSC_MIN_SWINGS consecutive swings (two full cycles) running into the finding,
# within OSC_LOOKBACK_S, with the attitude target moving less than WARN_DEG over them, make the note.
# Benchmark, the seven Copter logs with a lean finding: the 50 kg copter of 145571_0 (6 swings of
# 58-228 deg/s with the roll target within 2.7 deg) and 141734_0, labelled with large oscillations
# (11 pitch swings, target within 12.2 deg); the others had at most 3 swings with the target that
# still, or a pilot moving the target 39-48 deg (128873_2). Held at 20 and 50 deg/s as well. Not judged
# without a lean finding: a normal flight (145480_1) swung 4 times at 40-103 deg/s and recovered.
OSC_BIN_S = 0.1
OSC_MIN_BLOCKS = 2
OSC_RATE_DPS = 30.0
OSC_MIN_SWINGS = 4
# A position or velocity loop around the attitude loop moves the target with the swing. Then the swing is the
# controller's when the attitude covers OSC_OVERSHOOT times what the target does over OSC_MIN_SWINGS_MOVING swings
# (four cycles). Design choice: 98528_0 has 12 swings of 114 deg against 52 deg of target; the next most are 5.
OSC_OVERSHOOT, OSC_MIN_SWINGS_MOVING = 1.5, 8
# Rate P gain of the multirotor roll and pitch loops by default (AC_ATC_MULTI_RATE_RP_P), and the angle P gain.
RATE_P_DEFAULT, ANGLE_P_DEFAULT = 0.135, 4.5
RATE_I_DEFAULT, RATE_D_DEFAULT = 0.135, 0.0036  # AC_AttitudeControl_Multi.h, Copter 4.0 to 4.6
RATE_I_DEFAULT_OLD = 0.09  # the same file, Copter 3.4 to 3.6
#: ArduCopter/config.h, Copter 3.3: RATE_RLL_P, _I and _D (and the pitch ones) as that firmware counts them.
RATE_DEFAULTS_3_3 = {"P": 0.15, "I": 0.1, "D": 0.004}
#: A Y6 starts lower on P and higher on D (3.3: ArduCopter/config.h; from 3.5 on: Copter::allocate_motors, ArduCopter/system.cpp).
RATE_DEFAULTS_Y6, FRAME_Y6 = {"P": 0.1, "D": 0.006}, 5
OSC_LOOKBACK_S = 10.0
# Design choice: a yaw stick past 90% of its half travel, with the craft turning that way at a rate no wind or drift gives. A pilot who
# holds full stick against a spin turns the other way.
YAW_STICK_END, YAW_TURN_DPS = 0.45, 45.0
# Design choice: a QuadPlane whose attitude stays within STANDING_MAX_DEG for STANDING_MIN_S or more against a demand over
# WARN_DEG away, and that does not move over the ground, stands on it until it turns: nothing in the air holds that still (140119_0,
# which never lifted off, has a 25 deg pitch demand at a quarter of the lift throttle). So does a copter or helicopter that has
# kept the lean and the height it was armed with ever since, whatever its throttle does (25518_0, 80211_0).
STANDING_MIN_S, STANDING_MAX_DEG, STANDING_MAX_MS, STANDING_MAX_M = 1.0, 2.0, 1.0, 1.0
# A copter that stands on the ground with a tilt demand is not reported landed: the land detector waits while the demand is over
# 15 deg or the error over 30 deg (LAND_CHECK_LARGE_ANGLE_CD, LAND_CHECK_ANGLE_ERROR_DEG). The rest of its test is used here:
# throttle near its minimum and acceleration within LAND_DETECTOR_ACCEL_MAX of gravity for LAND_DETECTOR_TRIGGER_SEC (1 s). A
# craft that lies over 15 deg off level has crashed (CRASH_CHECK_ANGLE_MIN_DEG), unless it was armed like that.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/ArduCopter/land_detector.cpp (config.h, crash_check.cpp)
RESTING_ACCEL_MSS, RESTING_LEAN_DEG = 1.0, 15.0
# Design choice: under half the least hover throttle the firmware uses (AP_MOTORS_THST_HOVER_MIN 0.125, AP_MotorsMulticopter.h) the
# propellers carry no craft, so one that does not fall stands on something.
RESTING_THROTTLE = 0.0625
# Stabilize with the throttle stick down: Copter 3.x relaxes its attitude controller, later ones set the motors to ground idle
# (ModeStabilize::run). Design choice: closed for this long, the time a tumble at 100 deg/s takes to the 30 deg of a lost attitude.
CLOSED_BEFORE_S = 0.3
# In the air the accelerometer feels thrust and drag alone, so a copter that swings from side to side reads little across its body.
# One held in a hand or on a strap reads gravity by its lean: the slope of the one over the other is 1. Design choice: within HELD_SLOPE,
# a correlation of HELD_LIKE over a lean that varies by HELD_LEAN_DEG and never passes HELD_MAX_DEG, and never more throttle than the
# least hover throttle the firmware uses, AP_MOTORS_THST_HOVER_MIN (50653_2: 2% and 2 A).
HELD_SLOPE, HELD_LIKE, HELD_LEAN_DEG, HELD_MAX_DEG, HELD_THROTTLE = 0.15, 0.9, 3.0, 90.0, 0.125
# Design choice: averaged over this long, a craft that stands reads its weight whatever its motors shake; one that hops does not.
LOST_WEIGHT_S = 0.3
# Design choice: a craft that tips over with more than this has had its throttle raised, which is a takeoff that went wrong.
NO_THROTTLE = 0.01
# A copter that stays on the ground at full throttle: CTUN.ThO at FULL_THROTTLE or more for NO_LIFT_S, roll and pitch within
# NO_LIFT_DEG, the barometer within NO_LIFT_M and the GPS standing, in a log that never got NO_LIFT_FLOWN_M high (the propellers'
# wash moves the barometer of 123689_0 by 3 m on the ground). Design choice: in the air no copter holds its attitude that still
# at full throttle: 5 of about 900 forum logs, four of them posted because the copter would not lift off (123689_0, 133986_0,
# 134598_0, 25282_0); the fifth logs no motor outputs (44767_0).
FULL_THROTTLE, NO_LIFT_S, NO_LIFT_DEG, NO_LIFT_M, NO_LIFT_MS, NO_LIFT_FLOWN_M = 0.9, 2.5, 2.0, 2.0, 1.5, 4.0
# AP_L1_Control::update_loiter, inside the circle: the outward demand (crosstrack error x gain) is limited to MAX(.., 0) while
# the plane moves outwards and around the centre against the loiter direction, so it switches between nothing and the roll
# limit as that direction changes sign. Design choice: a jump from under BLIP_LEVEL_DEG to BLIP_DEG or more and back within
# BLIP_S, BLIP_MIN times to the same side. Of the 28 forum plane logs with automatic navigation only 143791_0 has it (3).
PLANE_CIRCLE_MODES = {11, 12, 15}  # RTL, LOITER, GUIDED: all fly update_loiter
BLIP_LEVEL_DEG, BLIP_DEG, BLIP_S, BLIP_MIN = 5.0, 20.0, 0.5, 2
# QuadPlane oscillation on the lift motors: OSC_MIN_SWINGS or more attitude errors past WARN_DEG to alternating sides, at most
# LIFT_SWING_GAP_S apart, from under LEAN_CRIT_DEG to over it and at least SWING_GROWTH times the first. Design choice: 140099_0 is
# the only forum QuadPlane that does it (16 to 55 deg); 136161_0 swings 25-30 deg and settles, and 114913_0, 144100_0 and
# 30619_0 alternate only after the attitude was lost.
LIFT_SWING_GAP_S, SWING_GROWTH = 2.0, 1.5
# A fast one throws the craft over before the angle has swung four times. Then the turn rate shows it, along roll, pitch or a line between
# them: RATE_SWINGS swings of OSC_RATE_DPS or more to alternating sides, each SWING_GROWTH times the one before, run into the loss.
# Design choice: of the forum QuadPlanes that lost their attitude in a VTOL mode 138573_0 and 140099_0 do, both labelled with fixed-wing ESCs
# on the lift motors; a failed motor leaves one swing the other way at most in the 36 other forum logs with a falling corner.
RATE_SWINGS = 3
LIFT_LAG_USUAL_S = 0.1
# The time by which the angular acceleration follows the rate controller's output is the motors' and ESCs' response. Design
# choice: slow at RESPONSE_SLOW_S. In large swings of the other forum QuadPlanes it is 0.02-0.22 s, on 140099_0 (fixed-wing ESCs) 0.3 s.
RESPONSE_SLOW_S, RESPONSE_MAX_LAG_S, RESPONSE_MIN_MATCH = 0.25, 0.6, 0.6
RESPONSE_STEP_S, RESPONSE_MAX_DT_S = 0.02, 0.05
# Roll and pitch output that jumps from one sample to the next all flight long: gains or filtering that let noise or
# an oscillation through to the motors, which heats them and the ESCs. The jump is the rms difference between samples
# NOISE_STEP_S apart (the slowest RATE logging seen; undersampling moves an oscillation's frequency, not its size)
# over sqrt(2), taken per NOISE_WINDOW_S and then as the median over at least NOISE_MIN_S of flight. Design choice:
# NOISE_WARN of full output. 89 forum copters: the four flights without a fault have 0.013 or less, half of all have
# less than 0.013; 11 pass 0.06, six of them labelled with a tuning oscillation as the cause or a part of it.
NOISE_STEP_S = 0.1
NOISE_WINDOW_S = 5.0
NOISE_MIN_S = 20.0
NOISE_WARN = 0.06
# Thrust follows the output, so on a copter that hovers on little throttle a small jump shakes the motors as much as a large
# one does elsewhere (THROTTLE_NOISE_G, for the throttle). Design choice: NOISE_HOVER_SHARE of the median CTUN.ThO in flight
# will do as well, from NOISE_FLOOR on. Of 214 forum copters judged it adds eight to the 42 over NOISE_WARN: six are
# labelled with an oscillation as the cause or a part of it (130915_0, 96277_0, 133017_0, 113149_0, 29577_0, 101181_0), two
# are not (56965_0, 119838_0). From 0.2 to 0.3 of the hover throttle six of eight labels name something else.
NOISE_HOVER_SHARE, NOISE_FLOOR = 0.3, 0.02
# QuadPlane: the same jump in the logged D term, at least NOISE_D_LEAD times the P term's, is a D gain set too high for the
# noise. The logged output shows less of it (81822_0: 0.05). Design choice: of the forum QuadPlanes the
# two tailsitters with Q_A_RAT_PIT_D 0.04 (81822_0, 80746_0) have 0.09 and 0.06, 7.5 and 8 times P; the next with 0.06 has 2.2 times P (136161_0).
NOISE_D_LEAD = 4.0
# A copter leaned hard at speed that runs out of throttle and sinks. Leaning by A takes 1 / cos A of the hover thrust, and at
# speed the air pushes on the tilted craft as well. Design choice: throttle at its limit in an altitude-holding mode with
# HARD_LEAN_DEG of lean or more, following its target, HARD_LEAN_UNDER_M below its height target and sinking by as much again; a
# warning from HARD_LEAN_FALL_M on. The forum logs with it are 60077_0, 43244_0, 55480_0, 13799_0, 53229_0 and
# 115598_0 (69 m down at full lean). Throttle still at its limit, under the target, for HARD_LEAN_LEVEL_S with the craft level again means
# too little thrust, not the lean: 29795_0 (4.9 s, a weak battery) and 31031_0 (2.2 s); the others have 0.8 s at most.
HARD_LEAN_THROTTLE, HARD_LEAN_DEG, HARD_LEAN_UNDER_M = 0.98, 20.0, 1.0
HARD_LEAN_S, HARD_LEAN_GAP_S, HARD_LEAN_FALL_M, HARD_LEAN_LEVEL_S = 0.3, 3.0, 10.0, 1.0
HARD_LEAN_TITLE = "Throttle at its limit in a hard lean: the copter sank"
# The same jump in a part of the flight only, which the median hides (104386_0: at speed). Design choice: NOISE_SPELL_SHARE of
# the hover throttle in NOISE_SPELLS windows or more, while the target turned at most TONE_TARGET_SHARE as much as the
# craft. Of 780 forum copters 45 have it and all but 104386_0 were reported as oscillating already; the count is 33 at
# the whole of the hover throttle.
NOISE_SPELL_SHARE, NOISE_SPELLS = 0.5, 3
TWITCH_GAP_S = 0.3  # design choice: this close to an ATDE record AutoTune is twitching, or the craft still swings from it
NOISE_TITLE = "Rate controller output oscillates"
# A rate loop that oscillates by itself: in TONE_WIN_S of flight one frequency carries TONE_SHARE of the body rate's
# variance (with TONE_BAND of its frequency, at least TONE_BAND_MIN_HZ, either side), the attitude target holds less than
# TONE_TARGET_SHARE of that motion and so does the rate target, and the controller's own output swings along by TONE_OUTPUT
# of its range, so the loop drives it and not a gust or the frame alone. Below TONE_MIN_HZ the angle and position loops act.
# Size, share and the ratio of the P, I and D terms survive the 10 Hz RATE logging of most logs; the frequency does not
# (anything over 5 Hz folds down), so it is given from TONE_TRUE_HZ of logging on. Design choices: TONE_RATE_DPS rms over
# TONE_MIN_WINDOWS windows in a row, or one window of TONE_BURST_DPS (134167_1, 150 deg/s for 5 s). A craft that has
# already lost its attitude is not judged. Eight of 331 forum logs have it without NOISE_WARN; none is a flight without a fault.
# TONE_OUTPUT is low because strong copters and swashplates need little: at 0.01 instead of 0.02 three more of 452 have it in
# roll, all labelled with their tune (95759_1, cured by less P and D, 45544_0 and 98400_1, a weak label); 17026_0, which had it
# in yaw, gets it in roll too (its label: the vertical gain). Yaw keeps 0.02: at 0.01 two more
# have it, both labelled with something else (135787_0, 80581_0).
# A flight that ends in a hop holds too few whole windows. There (less than TONE_HOP_S of flight) the windows slide by TONE_STEP_S
# and TONE_HOP_WINDOWS in a row (10 s) are enough, but the output has to swing by TONE_HOP_OUTPUT. Design choice: of the forum
# logs with so little flight four have it: 95644_1 (0.30 of the output), 94084_0 and 142783_0, labelled as gains too high, and
# 97340_1 (0.43).
TONE_HOP_S, TONE_STEP_S, TONE_HOP_WINDOWS, TONE_HOP_OUTPUT = 30.0, 1.0, 6, 0.1
TONE_WIN_S, TONE_MIN_WINDOWS, TONE_MIN_SAMPLES = 5.0, 3, 25
TONE_SHARE, TONE_BAND, TONE_BAND_MIN_HZ, TONE_MIN_HZ, TONE_TRUE_HZ = 0.6, 0.15, 0.5, 1.0, 50.0
TONE_RATE_DPS, TONE_BURST_DPS, TONE_TARGET_SHARE, TONE_OUTPUT, TONE_OUTPUT_YAW = 5.0, 60.0, 0.5, 0.01, 0.02
# Around a slow swing the angle loop cannot hold still: a rate swing of size R at f Hz is an angle swing of R / (2 pi f), of which
# the angle P gain makes a rate target of ANG_YAW_P x R / (2 pi f) (AC_AttitudeControl::update_ang_vel_target_from_att_error).
# At 1 Hz and the default 4.5 that is 0.7 R, over TONE_TARGET_SHARE, though nobody asked for the swing: the attitude target stands
# still. So yaw gets a second look that allows a rate target of ECHO_MARGIN times that. Design choice: from ECHO_YAW_HZ on, for
# ECHO_YAW_WINDOWS in a row, with ECHO_YAW_OUTPUT of the output. Of 933 forum logs three QuadPlanes have it: 144005_0 and 145143_0,
# labelled with their yaw tune, and 123223_0, labelled with its ailerons (42% of the yaw output). With less output or fewer windows,
# and in roll and pitch, labels that name something else lead.
ECHO_MARGIN, ECHO_YAW_HZ, ECHO_YAW_DPS, ECHO_YAW_WINDOWS, ECHO_YAW_OUTPUT = 1.25, 0.5, 3.0, 5, 0.05
# Copter, heli and a QuadPlane on its lift motors:
# a hard shake lasts seconds and starts anywhere, so it misses the 5 s windows of a grid, and at 10 Hz of RATE
# logging one near 10 Hz folds down to a standstill. Where the rate loop's own windows show nothing, the gyro (IMU, or RATE where
# that is the faster one) is searched in windows of BURST_WIN_S that slide by TONE_STEP_S. One will do: a single frequency of
# BURST_MIN_HZ or more, faster than a pilot moves the stick, with BURST_SHARE of the motion at TONE_BURST_DPS, while the rate
# target moves less than TONE_TARGET_SHARE of that and the attitude is held. Design choice: of 524 forum logs 12 have it, 11 labelled
# with an oscillation as the cause or a part of it and 99997_0 (a weak label: the rotor's balance). At 40 deg/s it is 12 of 16.
BURST_WIN_S, BURST_MIN_HZ, BURST_SHARE = 3.0, 4.0, 0.8
ROTOR_TRUE_HZ = 200.0
FOLD_MATCH = 0.2  # design choice: how closely the angle's swing has to confirm a frequency read at another logging pace
# One term leads when it is this much larger than each of the others.
TONE_TERM_LEAD = 1.3
TONE_GAP_S = 0.2  # a gap in the record that hides no more than a part of one swing
# An oscillation slower than TONE_SLOW Hz for each 1/s of angle P is the angle loop outrunning the rate loop, unless the D
# term leads: there a lower rate P makes it grow (see docs/SOURCES.md for the simulation behind it).
TONE_SLOW, ANGLE_STEP_DEG = 1.2, 0.02
TONE_TITLE = "Uncommanded {} oscillation"
# A shake of a few seconds, too short for TONE_MIN_WINDOWS and too weak for a burst, counts when roll and pitch both do it at one
# frequency in the same TONE_WIN_S: a pilot, a gust or a path does not make that. Read from ATT, so it needs no RATE. What is
# slower than TONE_MIN_HZ / 2 (turns, braking) is left out. Design choice: PAIR_HZ or more and PAIR_RATE_DPS rms on both axes, with
# TONE_SHARE of the motion, the targets under PAIR_TARGET_SHARE of it, in PAIR_WINDOWS windows sliding by TONE_STEP_S. Of 995 forum
# logs 11 copters and helicopters have it, nine with a label: eight name an oscillation as the cause or a part of it, one a tilted
# motor. Five of them have an oscillation finding already; the other six are 129104_0, 143910_0, 144691_1 and 54349_0, whose
# labels name one, and two without a label. With one window, or from 1.2 Hz on, other labels join (18 logs with 11, 12 with 9).
PAIR_HZ, PAIR_RATE_DPS, PAIR_TARGET_SHARE, PAIR_WINDOWS = 1.5, 8.0, 0.2, 2
PAIR_TITLE = TONE_TITLE.format("roll and pitch")
# A helicopter's rate outputs drive the swashplate and the tail, so NOISE_* does not judge them; the body rate itself tells. Design
# choice: over HELI_JUMP_S of flight the rate jumps (_jump_level) by HELI_JUMP_DPS rms from one NOISE_STEP_S to the next, and by
# HELI_JUMP_TARGET times what its target does.
HELI_JUMP_DPS, HELI_JUMP_TARGET, HELI_JUMP_S = 35.0, 3.0, 10.0
# A plane whose roll or pitch swings around a target that stands still for most of the flight. The rate target swings along then,
# because the angle loop makes it from the error (error / PTCH2SRV_TCONST), so the attitude target is the one to compare with.
# Design choice: windows of TONE_WIN_S sliding by SWAY_STEP_S on the wing, SWAY_WINDOWS or more, over half of them with a swing of
# SWAY_MIN_HZ or faster and SWAY_DEG rms (2 deg from peak to peak) that holds SWAY_SHARE of the motion faster than SWAY_FLOOR_HZ.
SWAY_STEP_S, SWAY_WINDOWS, SWAY_PART = 2.5, 8, 0.5
SWAY_MIN_HZ, SWAY_DEG, SWAY_SHARE, SWAY_FLOOR_HZ = 0.75, 0.7, 0.7, 0.4
# A wing damps and gusts excite its own slow pitch and roll, and turns break a run, so the fixed-wing controller is judged on
# windows anywhere in the flight, WING_WINDOWS of them, at WING_MIN_HZ or faster with WING_OUTPUT of full deflection (2.3 deg
# rms: a surface seen to flutter). Design choices: 73403_0 (its owner's twitching surfaces) has 26 in pitch and 23 in roll,
# 73868_0 5 and 6, 82892_0 5 in roll; the next forum plane has 2. Under WING_WARN_DPS rms it is a note: of the 13 labelled planes
# only the two at 71.6 and 25.6 deg/s name an oscillation, the eight at 7.9 to 22.4 (three healthy flights) name something else.
WING_WINDOWS, WING_MIN_HZ, WING_SHARE, WING_OUTPUT = 5, 2.0, 0.5, 0.05
WING_WARN_DPS = 25.0
# A lean target that swings this fast in a mode that holds a position comes from the velocity loop: pilots and paths move it
# slowly (the angle target passes ATC_INPUT_TC and the acceleration limits), and the attitude loop only follows. Design choice:
# in LEAN_TARGET_WINDOWS windows in a row one frequency of LEAN_TARGET_MIN_HZ or more holds TONE_SHARE of the target's motion, at
# LEAN_TARGET_DEG rms. 126920_0 has a share of 0.95 at 7 Hz; no other forum copter passes 0.2.
LEAN_TARGET_MIN_HZ, LEAN_TARGET_DEG, LEAN_TARGET_WINDOWS = 2.5, 0.5, 2
POSITION_MODES = {3, 4, 5, 6, 7, 16, 17, 21}  # AUTO, GUIDED, LOITER, RTL, CIRCLE, POSHOLD, BRAKE, SMART_RTL
HOLD_MODES = {5, 16, 17}  # LOITER, POSHOLD, BRAKE: with the stick at rest no path asks for a lean
# Design choice (docs/SOURCES.md): GROW_SWINGS crossings of the lean target in a row, each from GROW_MIN_DEG up and none smaller than the
# one before, the last GROW_END_DEG or more and GROW_BY times the first; a crossing takes GROW_HALF_S at most, the stick stays within
# GROW_STICK of its middle, and the craft within WARN_DEG of the target. One that does not follow has lost its attitude, and then the
# target only answers the fall.
GROW_SWINGS, GROW_MIN_DEG, GROW_END_DEG, GROW_BY, GROW_HALF_S, GROW_STICK = 3, 5.0, 20.0, 2.0, 1.25, 0.3
VELOCITY_TITLE = "Velocity loop oscillates: it shakes the lean target"
# A heading that swings to both sides of a target that stands still: YAW_SWINGS peaks (five cycles: kept up, not dying out) of more than YAW_SWING_DEG
# or so, at most YAW_SWING_GAP_S apart, with the target within YAW_TARGET_DEG. Not in AutoTune, which throws the yaw on purpose,
# and not past GUST_MAX_DEG, a spin. Design choice: 122473_4 has 27 of 17 deg; of 331
# forum logs no other one fires, two have 8.
YAW_SWINGS, YAW_SWING_DEG, YAW_SWING_MIN_DEG, YAW_SWING_GAP_S, YAW_TARGET_DEG = 10, 10.0, 5.0, 2.5, 10.0
YAW_FULL_OUTPUT = 0.95
FW_FULL_DEFLECTION = (
    45.0  # deg: the fixed-wing rate controllers' output range (AP_RollController::get_rate_out)
)
# An oscillation explains the loss of attitude on its axis that follows when it still ran in the last OSC_BEFORE_S before it,
# up to OSC_GAP_S.
OSC_BEFORE_S, OSC_GAP_S = 10.0, 1.0
OSC_AT_LOSS = "oscillating_at_loss"
PLANE_QAUTOTUNE, COPTER_SYSTEMID = 22, 25
OSC_HIT_S = 1.0  # a hard hit this shortly before the loss is its cause
# Design choice: ... and what turned the craft, not a motor, when it was this close to its target in the second before. Of seven forum
# logs with both, 32040_0 and 141658_1 were within 2.5 deg; the five others were 17 deg off or more, already falling (118894_0).
HIT_LEVEL_DEG = 8.0
LEVEL_AGAIN_S = 10.0
# The same measure and limits on the throttle output (CTUN.ThO) in Copter's modes with altitude control: AltHold, Auto,
# Guided, Loiter, RTL, Circle, Land, PosHold, Brake, SmartRTL, Auto RTL. Of 125 forum copters with NOISE_MIN_S of them,
# 113149_0 has 0.096 (its owner cured it with lower PSC_ACCZ_P and I), the next 0.045 and every other one 0.022 or less.
# Thrust follows the throttle, so an output that jumps by a share of the hover throttle jolts the craft by that share of 1 g:
# on a strong copter a small jump is a hard one. Design choice: THROTTLE_NOISE_G. Of the same copters four pass it (0.41 to
# 1.29, all labelled with a tuning oscillation), the next has 0.12.
THROTTLE_NOISE_G = 0.25
# A pilot who feels it leaves the mode within seconds: from THROTTLE_SHORT_S of such modes on, half of the single jumps (their
# median, scaled to an rms) at THROTTLE_SHORT_G will do. Design choice: 133017_0 has 1.1 over two spells of 3 s; of 331
# forum logs no other one fires.
THROTTLE_SHORT_S, THROTTLE_SHORT_G = 4.0, 0.5
# A smaller swing counts when it is one steady tone, which noise and pilots do not make: in TONE_MIN_WINDOWS windows of
# TONE_WIN_S in a row one frequency of THROTTLE_TONE_HZ or more, faster than the altitude and climb rate loops ask for,
# holds TONE_SHARE of the output's motion and jolts the craft by THROTTLE_TONE_G. Design choice: eight forum copters have it,
# six labelled with a tuning oscillation (85103_0 and 140342_0 only by this rule) and two with something else
# (140808_0, 141307_0), both on the default vertical gains at a hover throttle of 0.16 and 0.11. No other copter has three
# windows in a row, down to 0.03 g.
THROTTLE_TONE_HZ, THROTTLE_TONE_G = 2.0, 0.05
# Design choice: a median below this is a craft that stands or falls, not one that hovers.
THROTTLE_CARRYING = 0.02
THROTTLE_NOISE_TITLE = "Throttle output oscillates while holding altitude"
# Above terrain the height target is the height less what the rangefinder reads, plus the distance to hold
# (Copter::SurfaceTracking::update_surface_offset, Copter-4.5.4; ModeGuided::do_user_takeoff_start, Copter-4.2.3). Over one spot
# the distance moves with the craft and the target stays, unless the reading comes late: then the target runs after the craft, and
# both swing. Design choice: over HEIGHT_SWING_S with the throttle stick still (or none in the loop) and the GPS speed under
# HEIGHT_SWING_MS, height, target and GPS altitude move by HEIGHT_SWING_M (standard deviation, the GPS half of it), the target goes
# from side to side at least HEIGHT_SWINGS times, and the distance follows the height (correlation HEIGHT_SWING_CORR). Of the 204
# forum logs with a rangefinder two pass, 93876_0 and 100101_0, both labelled with a height that swings; at three times five more
# would, none of them labelled with its height.
HEIGHT_SWING_S, HEIGHT_SWING_STEP_S, HEIGHT_SWING_MS, HEIGHT_SWING_M = 15.0, 2.5, 1.5, 0.2
HEIGHT_SWINGS, HEIGHT_SWING_CORR, HEIGHT_STICK_US = 4, 0.8, 25.0
HEIGHT_NO_STICK_MODES = {3, 4, 6}  # AUTO, GUIDED, RTL
HEIGHT_SWING_TITLE = "Height swings slowly in the hover together with its target and the rangefinder"
# The same loop on a helicopter drives the collective, and it swings for seconds and not all flight long. Design choice: in
# BOUNCE_WINDOWS windows of BURST_WIN_S in a row (sliding by TONE_STEP_S) CTUN.ThO swings at THROTTLE_TONE_HZ or more and jumps by
# BOUNCE_G of the hover collective (rms), in a mode that holds the height. Of 25 forum helicopters flown in such a mode four
# have it: 15605_0 and 17026_0, labelled with too much vertical gain, and two with a faulty rotor head, 53539_0 (blade tracking) and
# 145101_0 (a failed bearing, which COLLECTIVE_SWING_TITLE reports). At 0.08 and at 0.12 of the hover collective it is the same four.
BOUNCE_WINDOWS, BOUNCE_G = 3, 0.1
BOUNCE_TITLE = "Collective swings while holding height: vertical gain or rotor head"
# PSC_ACCZ_P of a helicopter by default (heli_defaults_table in ArduCopter/Parameters.cpp, Copter-4.5.7); a tenth of it as
# PSC_D_ACC_P from 4.7 on (AC_PosControl.cpp). Up to 3.4 the multirotor's 0.5 was the default (ACCEL_Z_P, config.h).
HELI_ACCZ_P = 0.28
ALTITUDE_MODES = {2, 3, 4, 5, 6, 7, 9, 16, 17, 21, 27}
# A corner that lost its thrust: the mixer drives that motor (group) to full output, or the opposite one to its
# minimum, CORNER_LEAD or more apart, and the body still rotates toward that corner, against the rate the
# controller asks for. Either end of the range will do: a light or slowly answering craft runs out of downward
# range first (128352_0, 125755_0).
# Copter's own thrust-loss check never sees it, because it stops judging once the attitude error passes 30 deg,
# which a sudden loss reaches in under a second. Design choices: the pattern counts from CORNER_LOOKBACK_S before
# the lean error first passes LEAN_CRIT_DEG to CORNER_AFTER_S past it and lasts CORNER_MIN_S. In the benchmark and
# forum pools it lasts 0.4 s or more on nine flights with a failed motor, on two that an oscillation or a power cut
# explains, on 142533_0, 2 s after its take-off, and on 88482_0, which hit something: there the correction
# slowed the turn to a third before it grew again, while a dead motor's never fell under 0.78 of its peak
# (CORNER_SLOWED). Every other flight has 0.3 s or less. Full output is
# within 0.03 of MOT_SPIN_MAX, the minimum within 0.03 of MOT_SPIN_MIN, demand and rotation are both at least CORNER_RATE_DPS, and the vehicle must have
# been flying for CORNER_FLYING_S before. A turn at 60 deg/s and 3 s of flight left out 99897_0 and 89417_0, each labelled with that motor.
CORNER_LOOKBACK_S = 2.0
CORNER_AFTER_S = 0.5
CORNER_MIN_S = 0.35
CORNER_RATE_DPS = 45.0
CORNER_FLYING_S = 1.5
CORNER_FULL_MARGIN = 0.03
CORNER_LEAD = 0.5
CORNER_SLOWED = 0.5
# A helicopter that follows its lean targets late. The rate feed-forward (ATC_RAT_xxx_FF) is what should turn the rotor
# at the rate the moving target asks for; the angle loop alone closes an error with the time constant 1 / ATC_ANG_xxx_P,
# 0.22 s at the default of 4.5. Design choice, set after seeing the logs: LAG_WARN_S on both roll and pitch, the shift that
# correlates ATT's target and attitude best before the first loss of attitude. Of 12 forum helicopters three have it:
# 138486_0 (0.25 and 0.25 s) and 135104_0 (0.20, 0.15), both labelled with an untuned rate loop, and 17026_0 (0.20, 0.25),
# whose label names the vertical gain alone. 134167_1 (0.20, 0.20; its label: too much roll D) flew 37 s, too short to judge.
# The other eight have 0.10 s or less.
LAG_WARN_S, LAG_HEALTHY_S, LAG_STEP_S, LAG_SCAN_S = 0.15, 0.10, 0.05, 1.0
LAG_MIN_CORR, LAG_MIN_SD_DEG, LAG_MIN_S, LAG_GAP_S = 0.6, 2.0, 60.0, 0.5
SLUGGISH_TITLE = "Sluggish roll and pitch: the helicopter follows its targets late"
# A multicopter whose turn rate follows its target late has a rate loop too weak for the airframe. The angle loop around it
# acts within 1 / ATC_ANG_xxx_P, 0.22 s at the default of 4.5; a rate loop as slow as that cannot damp it. Design choice:
# RATE_LAG_WARN_S on both roll and pitch, over LAG_MIN_S of flight before the first loss of attitude, with both rate P gains under
# the firmware's default (of the four craft as late with more gain one is labelled with its tune, 145571_0; 51962_1 was too heavy,
# 133248_0 weighs over 400 kg and flies well, 140808_0 lost its GPS). Of 56 forum multicopters with gains under the default that can be
# judged, half are at 0.10 s or less and five have it: 98528_0, 107280_2, 113718_0 and 69999_0, all labelled with rate gains too
# low, and 125755_0 (heavy, on 0.085; its label is a motor lost after 45 min). At 0.20 s 102980_0 and 110081_0 join, with other
# labels. The logging rate does not matter: thinned to 10 Hz, 68 axes logged at 50 Hz or more move
# by 0.02 s at most in nine of ten.
RATE_LAG_WARN_S, RATE_LAG_STEP_S, RATE_LAG_MIN_CORR = 0.22, 0.02, 0.5
SLOW_RATE_TITLE = "Roll and pitch rate gains too low: the copter follows its targets late"
# With the gains at the default or above, the delay alone has to show it: an angle loop of gain ATC_ANG_xxx_P (1/s) around a
# turn rate that comes a time T late swings by itself from gain * T = pi / 2 on, the stability limit of an integrator with a dead
# time. Half of LAG_MIN_S is enough then. Of 633 forum copters that can be judged two have it on both axes with such gains, both
# labelled with their tune (40664_0: 1.8 and 1.8; 90552_1: 2.3 and 2.7).
LATE_LOOP_GAIN, LATE_LOOP_MIN_S = math.pi / 2, 30.0
LATE_LOOP_TITLE = (
    "Roll and pitch turn rates come too late for the angle gain: the copter swings around its targets"
)
# AC_ATC_HELI_RATE_RP_*, the same from Copter 4.3 to 4.7. PARM.Default is no help: up to 4.6 it logs these as 0.
HELI_RATE_DEFAULTS = {"FF": 0.15, "D": 0.001, "P": 0.024}
# A copter whose lean target swings because its horizontal velocity loop does, while the attitude
# follows that target. AC_PosControl builds the acceleration target as the velocity PID output plus
# the path's feed-forward acceleration (update_xy_controller in Copter-4.6.3, NE_update_controller in
# 4.7.1: _accel_target = _pid_vel(_vel_target, vel) + _accel_desired + _accel_offset) and turns it into
# the roll/pitch target; PSCN/PSCE log it as TAN/TAE and the feed-forward as DAN/DAE
# (AC_PosControl::write_log, at 10 Hz from Copter::ten_hz_logging_loop, only while the NE controller
# runs). So TA - DA is what the velocity loop adds to the lean target. Design choices: it is resampled
# to VEL_FS_HZ, cut into VEL_WIN_S windows every VEL_STEP_S inside one flight mode, and each window
# loses its VEL_HP_S running mean (the steady drag and wind lean the loop must hold). A window "swings"
# when that remainder is at least VEL_SWING_MSS RMS (about 4.1 deg of lean) and the ATT roll/pitch
# error RMS is at most VEL_TRACK_RATIO of that swing in degrees. A flight is flagged when at least
# VEL_MIN_WINDOWS windows, and VEL_MIN_FRACTION of all, swing. Fitted on one positive, forum 145382
# (an expert named the velocity loop): 27 of 36 windows, median 0.88 m/s^2 with 1.8 deg of attitude
# error. Of the other 24 copter logs with a 30 s PSCN window in the benchmark and forum pools none
# passes; each threshold alone keeps that split from 0.6-0.8 m/s^2, 0.45-0.7, 1-27 windows and
# 0.05-0.75. The closest: 144361 (GPS switched off, 0.97 m/s^2 but 5 deg of attitude error) and
# 145555 (an unstable airframe, 5 of 14 windows).
VEL_FS_HZ = 10.0
VEL_WIN_S = 30.0
VEL_STEP_S = 10.0
VEL_HP_S = 10.0
VEL_SWING_MSS = 0.7
VEL_TRACK_RATIO = 0.55
VEL_MIN_WINDOWS = 4  # 7 and 27 on the two logs it names; 2 on the next (133132_0, 88482_0)
VEL_MIN_FRACTION = 0.5
# Design choices: a PSCN gap longer than this means the NE controller stopped; a window starts this
# long after a mode change, past the hand-over transient.
VEL_GAP_S = 0.5
VEL_SETTLE_S = 2.0
GRAVITY_MSS = 9.80665
# A plane that stalled: it lost its attitude while flying slower than its bank needs. ArduPlane takes AIRSPEED_MIN
# ("20% higher than level flight stall speed") for the level stall speed when AIRSPEED_STALL is 0, and multiplies it
# by the load factor 1/sqrt(cos(bank)) in a turn (Plane::update_load_factor, Attitude.cpp; AP_TECS). The speed is the
# median of the last STALL_WINDOW_S before the error passed its limit, so the fall itself does not count, and only the
# first loss is judged. Design choices: STALL_MIN_HEIGHT_M above the arming point leaves out the flare and the
# landing, and the flight before must have spent STALL_PRIOR_S above AIRSPEED_MIN and more time above it than below,
# or AIRSPEED_MIN does not describe this plane (forum 107732_0 flew 70% of its time below it) or it is a launch or a
# hover. In the 51 forum plane logs, 30 of them with an attitude CRITICAL, that leaves 57706_0 and 82892_0, both
# labelled stalls, and 99302_0, which slowed down without its motor. The angle of attack (pitch less the flight-path
# angle) is not used: it reads the same 20-40 deg when the attitude estimate is wrong (98076_0, 33501_0).
STALL_WINDOW_S = 1.0
STALL_MIN_HEIGHT_M = 5.0
STALL_PRIOR_S = 10.0
STALL_GRID_S = 0.2
STALL_MAX_BANK_DEG = 85.0  # update_load_factor's own limit
# MANUAL, STABILIZE, TRAINING, ACRO, FBWA, AUTOTUNE: the throttle follows the stick, TECS does not run.
PLANE_PILOT_THROTTLE_MODES = {0, 2, 3, 4, 5, 8}
# QTUN is logged while the VTOL motors may run; a sample older than this says nothing about now.
QTUN_MAX_AGE_S = 2.0
# Design choices for what the pilot's stick did. Shares are of the travel from trim to end. A stick counts as pushed far when it reached
# STICK_FAR within STICK_BEFORE_S before the loss, from STICK_NEAR or less in the second before, and the craft moved STICK_FOLLOWED_DEG its way.
AIRFRAME_CHECKS = {"motors", "thrust_loss", "esc"}  # their findings name a part of the airframe
AIRFRAME_ADVICE_BY_KIND = {
    "heli": "Inspect the swashplate, its servos and linkages and the blades, and check that the rotor held its speed.",
    "plane": "Inspect the control surfaces, their servos and linkages, and check the airspeed and the centre of gravity.",
}
# A plane's error can come from its demand. Design choices: a jump is over CRIT_DEG between two records DEMAND_JUMP_DT_S apart or
# less, with the craft on its target just before; swings are DEMAND_SWINGS turns of the demand by DEMAND_SWING_DEG within
# DEMAND_SWING_S, which the craft repeats (correlation DEMAND_LAG_MATCH) up to DEMAND_LAG_S later.
DEMAND_JUMP_DT_S, DEMAND_SWING_S, DEMAND_SWING_DEG, DEMAND_SWINGS = 0.25, 8.0, 20.0, 3
DEMAND_LAG_S, DEMAND_LAG_MATCH = 1.5, 0.85
# Design choice: the outputs of the first second tell what was left to give; later the craft tumbles and they say nothing.
ROOM_S, ROOM_SLACK = 1.0, 0.02
# Design choice: only an output at its end for half of that second had nothing left as the loss began (57348_0: 8%, reached at its end).
ROOM_GONE_SHARE = 0.5
# Design choice: a plane's surface that reaches its end this soon after the loss began, toward the target, had nothing left either.
ROOM_LATE_S = 5.0

NOT_ACHIEVED = (
    " The aircraft could not achieve the commanded attitude — consistent with "
    "loss of control, a mechanical failure, or an underpowered/overweight craft."
)
NOT_ACHIEVED_SHORT = (
    " The aircraft could not achieve the commanded attitude."  # where the outputs tell more than that list
)
STICK_FAR, STICK_NEAR, STICK_BEFORE_S, STICK_FOLLOWED_DEG = 0.6, 0.4, 5.0, 10.0
# The craft was within STICK_LEVEL_DEG of level then, and not leaning half that much against the stick: in 69170_0, 114913_0 and
# 121573_0 a motor had failed and the stick was the pilot's correction.
STICK_LEVEL_DEG = 10.0
STICK_DEAD_US = 800.0  # design choice, after RC_MIN_LIMIT_PWM, under which RC_Channel reads no switch
STICK_END = 0.85  # at its end
DIVE_STICK_S, DIVE_PITCH_DEG = 1.0, 10.0
DIVE_TITLE = "Flew into the ground with the pitch stick fully nose down"
# A loss under SLOW_SHARE of the slowest airspeed is flown too slow; under SLOW_DEAD_SHARE of it the reading itself is in doubt (64456_0: 0).
SLOW_SHARE, SLOW_DEAD_SHARE = 0.9, 1 / 3
STALL_TITLE = "Stalled: too slow to stay in the air"
# AIRSPEED_MIN is often left at its default, below the speed the wing really stalls at. Design choice: the plane also
# stalled when its speed with the load of the bank taken out (V * sqrt(cos bank)) was below the slowest
# STALL_SLOW_PERCENTILE % of the wing-borne flight before and under STALL_SLOW_SHARE of its median, and the roll then
# broke STALL_DROP_DEG or more away from the side it was told to (a wing drop) within STALL_DROP_S. Of the 16 plane
# losses that began in wing-borne flight, this adds 103274_1, a labelled stall (0.65 of the median); 107732_0 (0.69)
# matches too but stays out, as it flew below its AIRSPEED_MIN most of the time (its rudder worked backwards).
STALL_SLOW_PERCENTILE = 5.0
STALL_SLOW_SHARE = 0.8
STALL_DROP_DEG = 60.0
STALL_DROP_S = 3.0
# A QuadPlane's lift motors hold its attitude until the transition ends; then the wing and the control surfaces must.
# Design choice: the motors had run for LIFT_ENDED_RUN_S and stopped at most LIFT_ENDED_S before the error began. Of the 54
# QuadPlane logs, seven are lost or upset within 0.7 s of that moment and none between 0.7 and 3.5 s.
LIFT_ENDED_RUN_S = 1.0
LIFT_ENDED_S = 1.0
# A loss of attitude the vehicle got out of. Design choice: the last critical excursion ended STALL_MIN_HEIGHT_M or
# more up, the vehicle then flew on for RECOVERED_FLIGHT_S, and in the last RECOVERED_LEVEL_S before it landed it
# leaned RECOVERED_LEAN_DEG at most. Of the 74 forum logs with an attitude CRITICAL four do (108252_0, 128317_0,
# 142285_0, 145765_0); none is a labelled crash, and the crashes without an impact on record end leaning 40 deg or more.
# Design choice: a plane that sank faster than this over its last 2 s did not land, it fell.
RECOVERED_SINK_MS = 5.0
RECOVERED_FLIGHT_S = 10.0
RECOVERED_LEVEL_S = 3.0
RECOVERED_LEAN_DEG = 30.0
# A plane that flew on this long after its last loss did not come down from it, however the flight ended. Design choice: five forum
# logs do that recovered_at leaves out (89891_0, 99973_0, 16438_0, 146571_0, 132168_1: 69 s and more); none of the four with a label
# is labelled with a crash from that loss.
RECOVERED_LONG_S = 60.0

# (desired field, actual field, axis label, is-yaw-circular).
_AXES = (
    ("DesRoll", "Roll", "roll", False),
    ("DesPitch", "Pitch", "pitch", False),
    ("DesYaw", "Yaw", "yaw", True),
)


@register_check
class AttitudeTrackingCheck(Check):
    id = "attitude"
    title = "Attitude tracking"
    category = "attitude"
    requires = {"ATT"}
    # Vehicles that actively command roll/pitch attitude. A rover does NOT — its
    # roll/pitch just follow the terrain while DesRoll/DesPitch stay ~0, so the
    # "error" is meaningless and would false-positive on rough ground.
    vehicles = {"copter", "heli", "plane"}
    description = "Compares demanded vs achieved roll/pitch/yaw from ATT to catch loss of control."

    def run(self, log: FlightLog) -> list[Finding]:
        if log.meta.vehicle_kind in LEAN_KINDS:
            return self._multirotor_findings(log)
        findings: list[Finding] = []
        for des_field, act_field, axis, is_yaw in _AXES:
            # ArduPlane logs DesYaw as a constant 0 placeholder ("Plane does not have
            # the concept of navyaw", ArduPlane/Log.cpp), so its yaw "error" is just
            # the heading.
            if is_yaw and log.meta.vehicle_kind == "plane":
                continue
            finding = self._axis_finding(log, des_field, act_field, axis, is_yaw)
            if finding is not None:
                findings.append(finding)
        if log.meta.vehicle_kind == "plane":
            stall = _stall_finding(log, findings)
            swing = _vtol_swing_finding(log, self.id)
            blips = _circle_entry_finding(log, self.id)
            heading = self._vtol_heading_finding(log)
            for f in findings if stall is None else []:
                if f.severity == Severity.CRITICAL:
                    _slow_note(log, f)
            findings.extend(f for f in (stall, swing, blips, heading, _dive_finding(log)) if f is not None)
            findings.extend(_oscillation_findings(log, self.id, findings))
            if all(f.severity != Severity.CRITICAL for f in findings):
                rolled = _rolled_over_finding(log)
                if rolled is not None:
                    findings.append(rolled)
        return findings

    def _last_loss(self, log: FlightLog, *, lags: bool = True) -> tuple[float, float, float] | None:
        """(when the last critical excursion ended, the height there, when that flight ended); None without one.

        ``lags`` False leaves out a Plane controller's lag behind a step in the demand.
        """
        if log.meta.vehicle_kind in LEAN_KINDS:
            lean = self._lean_heading_error(log)
            if lean is None:
                return None
            times, errs = lean[0], [("", lean[1])]
        else:
            axes = {ax: self._axis_error(log, d, a, is_yaw=False) for d, a, ax, is_yaw in _AXES if not is_yaw}
            if any(e is None for e in axes.values()):
                return None
            times = log.series("ATT", "Roll")[0]
            errs = [(ax, e[1]) for ax, e in axes.items() if e is not None]
            if lags:
                errs = [("", np.maximum(errs[0][1], errs[1][1]))]
        losses = []
        for axis, err in errs:
            demand = None
            if axis:
                td, (dv, av) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
                demand = td, dv, av
            losses += [
                iv
                for iv in intervals_above(times, err, WARN_DEG, min_duration_s=SUSTAINED_S)
                if iv.peak > CRIT_DEG and (demand is None or _demand_step(log, demand, iv, axis) is None)
            ]
        flying = log.flying_mask(times)
        if not losses or flying is None or not log.has("BARO") or not flying.any():
            return None
        end = max(iv.end_s for iv in losses)
        # That flight's own landing: a later flight in the log says nothing about how this one ended.
        over = next((b for a, b in log.armed_intervals() if a <= end <= b), float(times[-1]))
        flying &= times <= over
        if not flying.any():
            return None
        landed = float(times[flying][-1])
        height = _held(log, "BARO", "Alt", np.array([end]), min(log.instances("BARO"), default=None))[0]
        return end, float(height), landed

    def flew_on_for(self, log: FlightLog, impact_s: float | None) -> tuple[float, float] | None:
        """Plane: (when the last critical excursion ended, seconds flown after it) when it flew on for long, however that ended.

        Not when the pilot ended it by taking over in a mode without an attitude target (137589_0).
        """
        loss = self._last_loss(log, lags=False) if log.meta.vehicle_kind == "plane" else None
        if loss is None or log.mode_mask(np.array([loss[0] + 0.5]), PLANE_NO_TARGET_MODES)[0]:
            return None
        end, height, landed = loss
        flown = min(landed, landed if impact_s is None else impact_s) - end
        return (end, flown) if height >= STALL_MIN_HEIGHT_M and flown >= RECOVERED_LONG_S else None

    def recovered_at(self, log: FlightLog) -> float | None:
        """When the last critical excursion ended, if the vehicle then flew on and came down level; else None."""
        loss = self._last_loss(log)
        if loss is None:
            return None
        end, height, landed = loss
        times = log.series("ATT", "Roll")[0]
        flying = log.flying_mask(times)
        assert flying is not None  # _last_loss needs it
        flying &= times <= landed
        roll, pitch = (_held(log, "ATT", f, times) for f in ("Roll", "Pitch"))
        last = flying & (times > landed - RECOVERED_LEVEL_S)
        level = np.nanmax(np.hypot(roll, pitch)[last]) <= RECOVERED_LEAN_DEG
        down = _held(
            log, "BARO", "Alt", np.array([landed - 2.0, landed]), min(log.instances("BARO"), default=None)
        )
        hard = float(down[0] - down[1]) > 2.0 * RECOVERED_SINK_MS
        flew_on = height >= STALL_MIN_HEIGHT_M and landed - end >= RECOVERED_FLIGHT_S
        return end if flew_on and level and not hard else None

    def _multirotor_findings(self, log: FlightLog) -> list[Finding]:
        """Copter/heli: one lean (thrust-vector) finding and one heading finding."""
        errors = self._lean_heading_error(log)
        if errors is None:
            return []
        times, lean_err, heading_err, axis_errs = errors
        findings = [
            self._judge(log, "lean", times, lean_err, rule="lean", axis_errs=axis_errs),
            self._judge(log, "yaw", times, heading_err, rule="heading"),
            _velocity_loop_finding(log, self.id) or _position_swing_finding(log, self.id),
            _height_swing_finding(log, self.id),
        ]
        found = [f for f in findings if f is not None]
        starts = [f.evidence.time_start_s for f in found if f.severity == Severity.CRITICAL]
        sank = _hard_lean_finding(log, self.id, min((s for s in starts if s is not None), default=None))
        found += [sank] if sank is not None else []
        return found + _oscillation_findings(log, self.id, found)

    def _vtol_heading_finding(self, log: FlightLog) -> Finding | None:
        """QuadPlane: the controller asked for a turn and the heading stayed behind, or went the other way.

        Only a VTOL mode logs a heading target (ATT.DesYaw is a placeholder on the wing, ArduPlane/Log.cpp).
        """
        from .motors import yaws_by_torque  # late: motors imports from here

        errors = self._lean_heading_error(log) if log.params.get("Q_ENABLE") else None
        if errors is None:
            return None
        times, heading_err = errors[0], errors[2]
        by_servo = not yaws_by_torque(log)
        heading_err = np.where(log.mode_mask(times, PLANE_Q_MODES), heading_err, 0.0)
        tr, (want, got) = log.series_many("RATE", ["YDes", "Y"])
        found = []
        for iv in intervals_above(times, heading_err, WARN_DEG, min_duration_s=SUSTAINED_S):
            during = (tr >= iv.start_s) & (tr <= iv.end_s) & np.isfinite(want) & np.isfinite(got)
            # An error past the cap is no target of the controller, and a small asked rate no turn it failed to make.
            if not CRIT_DEG < iv.peak <= yaw_error_cap(log) + 5.0 or not during.any():
                continue
            asked, turned = float(np.mean(want[during])), float(np.mean(got[during]))
            against = -turned * float(np.sign(asked))
            away = by_servo and against >= VTOL_YAW_DPS
            if abs(asked) >= VTOL_YAW_DPS and (
                away or (against > -VTOL_YAW_DPS and iv.duration_s >= VTOL_YAW_NOTE_S)
            ):
                found.append((away, iv, asked, turned, against))
        if not found:
            return None
        away, iv, asked, turned, against = max(found, key=lambda x: (x[0], x[1].duration_s))
        side = "right" if asked > 0 else "left"
        did = (
            f"turned {abs(turned):.0f} deg/s the other way"
            if against >= 5.0
            else f"turned {abs(turned):.0f} deg/s that way"
            if against <= -5.0
            else "hardly turned"
        )
        return make_finding(
            self.id,
            Severity.WARN if away else Severity.INFO,
            VTOL_YAW_AWAY_TITLE if away else "Heading not held on the lift motors (yaw)",
            f"In a VTOL mode the heading was up to {iv.peak:.0f} deg off its target for {iv.duration_s:.1f} s from t={iv.start_s:.1f}s. "
            f"The controller asked for {abs(asked):.0f} deg/s to the {side} on average and the craft {did} (RATE.YDes, RATE.Y): "
            + (
                "the yaw output pushes the wrong way, or something turned the craft harder than that output could hold."
                if away
                else "the yaw output was too weak for it, against the wind or the craft's own torque."
            ),
            recommendation=(
                "With the propellers off, check that the tilt or tail servos move the way that turns the craft where it is asked to go "
                "(SERVOn_REVERSED), over their whole range. Then look for lift motors mounted at a slant."
                if away
                else "Look at the lift motors over that time: one spin direction at its maximum means slanted motors or too little thrust."
            ),
            time_start_s=iv.start_s,
            time_end_s=iv.end_s,
            message_types=["ATT", "RATE"],
            samples={
                "peak_error_deg": round(iv.peak, 1),
                "asked_dps": round(asked, 1),
                "turned_dps": round(turned, 1),
            },
        )

    def _axis_finding(
        self,
        log: FlightLog,
        des_field: str,
        act_field: str,
        axis: str,
        is_yaw: bool,
    ) -> Finding | None:
        err = self._axis_error(log, des_field, act_field, is_yaw=is_yaw)
        if err is None:
            return None
        demand = None
        if log.meta.vehicle_kind == "plane" and not is_yaw:
            td, (dv, av) = log.series_many("ATT", [des_field, act_field])
            demand = (td, dv, av)
        return self._judge(log, axis, *err, rule="axis", demand=demand)

    def _axis_error(
        self, log: FlightLog, des_field: str, act_field: str, *, is_yaw: bool
    ) -> tuple[np.ndarray, np.ndarray] | None:
        # Both fields from the same ATT records, so demand and actual stay paired.
        times, (des_v, act_v) = log.series_many("ATT", [des_field, act_field])
        if times.size == 0:
            return None
        return times, self._in_flight(log, times, np.abs(wrap_180(act_v - des_v)))

    def _lean_heading_error(
        self, log: FlightLog
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]] | None:
        """Thrust-direction and heading error per ATT record, as AC_AttitudeControl splits them.

        The lean error is the angle between the demanded and the achieved thrust direction
        (the body z axes in the earth frame). The heading error is what remains once the
        achieved frame is turned the shortest way onto the demanded thrust direction: the
        angle between the two x axes about it (thrust_heading_rotation_angles). Both stay
        exact near 90 deg of pitch, where Euler roll and yaw differences stop meaning anything.
        The heading is not judged while the lean error is over AC_ATTITUDE_THRUST_ERROR_ANGLE,
        where the firmware scales its yaw correction down (and drops it above twice that).
        """
        fields = ["DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"]
        times, (dr, r, dp, p, dy, y) = log.series_many("ATT", fields)
        if times.size == 0:
            return None
        x_d, z_d = _body_axes(dr, dp, dy)
        x_a, z_a = _body_axes(r, p, y)
        cos_t = np.clip(np.sum(z_a * z_d, axis=0), -1.0, 1.0)
        lean = np.degrees(np.arccos(cos_t))
        # Rodrigues: turn x_a about k = z_a x z_d by the lean angle.
        k = np.cross(z_a, z_d, axis=0)
        sin_t = np.linalg.norm(k, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            k_hat = np.where(sin_t > 1e-9, k / sin_t, 0.0)
        x_rot = (
            x_a * cos_t
            + np.cross(k_hat, x_a, axis=0) * sin_t
            + k_hat * np.sum(k_hat * x_a, axis=0) * (1.0 - cos_t)
        )
        heading = np.degrees(
            np.abs(
                np.arctan2(np.sum(np.cross(x_rot, x_d, axis=0) * z_d, axis=0), np.sum(x_rot * x_d, axis=0))
            )
        )
        heading = np.where(lean > THRUST_ERROR_YAW_LIMIT_DEG, 0.0, heading)
        if log.meta.vehicle_kind == "heli" and log.params.get("H_TAIL_TYPE") == HELI_EXTERNAL_GYRO:
            heading = np.where(log.mode_mask(times, {HELI_ACRO}), 0.0, heading)
        axis_errs = {
            "roll": self._in_flight(log, times, np.abs(wrap_180(r - dr))),
            "pitch": self._in_flight(log, times, np.abs(p - dp)),
        }
        lean = self._in_flight(log, times, lean)
        heading = self._in_flight(log, times, heading)
        resting = standing_mask(log, times)
        # Never moved, and still at the height it was armed at: whatever the throttle does, it stands there.
        as_armed = unmoved_since_arming(log, times, r, p) & _at_takeoff_height(log, times)
        # For the heading it must not have turned either: one that spins on its skids does move.
        unturned = as_armed & (np.abs(wrap_180(y - _held_since_arming(log, times, y))) <= STANDING_MAX_DEG)
        for off in (np.where(as_armed, lean, 0.0), np.where(unturned, heading, 0.0)):
            for iv in intervals_above(times, off, WARN_DEG, STANDING_MIN_S):
                resting |= (times >= iv.start_s) & (times <= iv.end_s)
        if resting.any():
            lean, heading = np.where(resting, 0.0, lean), np.where(resting, 0.0, heading)
            axis_errs = {axis: np.where(resting, 0.0, err) for axis, err in axis_errs.items()}
        return times, lean, heading, axis_errs

    def _in_flight(self, log: FlightLog, times: np.ndarray, abs_err: np.ndarray) -> np.ndarray:
        # Judge flight only: on the ground (before take-off, after landing, a crashed
        # airframe lying on its side, disarmed) the targets are relaxed or frozen.
        # Zero the error there instead of dropping samples, so no interval spans a gap.
        flying = log.flying_mask(times)
        if flying is not None:
            abs_err = np.where(flying, abs_err, 0.0)
        for stop, clear in log.motor_stops():
            # Nothing drives the attitude then (the events check reports the stop). A loss that led to it counts.
            idle = np.flatnonzero((times > stop) & (times <= clear))
            settled = np.flatnonzero(abs_err[idle] <= WARN_DEG)
            if settled.size:
                abs_err = abs_err.copy()
                abs_err[idle[settled[0] :]] = 0.0
        if log.meta.vehicle_kind == "plane":
            # No attitude target in these modes, so there is nothing to track.
            abs_err = np.where(log.mode_mask(times, PLANE_NO_TARGET_MODES), 0.0, abs_err)
            if log.params.get("Q_ENABLE"):
                if log.is_tailsitter:
                    abs_err = np.where(_standing_up(log, times), 0.0, abs_err)
                abs_err = self._without_standing(log, times, abs_err)
            else:
                abs_err = self._without_taxiing(log, times, abs_err)
        return abs_err

    def _without_taxiing(self, log: FlightLog, times: np.ndarray, abs_err: np.ndarray) -> np.ndarray:
        """Plane: STAT.isFlying is also set while it rolls out or settles onto its wheels, too slow to answer the sticks.

        Below its minimum airspeed, within STALL_MIN_HEIGHT_M of where it armed and still upright, nothing was lost.
        """
        slowest = log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN")
        tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
        # A headwind takes nothing from the air over the surfaces. Only a sensor tells: the EKF's wind is the one higher up, and
        # it put the flare of 120562_0 at 12 m/s.
        air, _, types = _plane_speed(log, tg)
        if types == ["ARSP"]:
            speed = np.fmax(speed, air)
        tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
        t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
        if not slowest or not tg.size or not tb.size:
            return abs_err
        armed = [a for a, _ in log.armed_intervals()]
        for iv in intervals_above(times, abs_err, WARN_DEG, SUSTAINED_S):
            arm = max((a for a in armed if a <= iv.start_s), default=None)
            moving = speed[(tg >= iv.start_s) & (tg <= iv.end_s)]
            during = (t >= iv.start_s) & (t <= iv.end_s)
            if arm is None or not moving.size or moving.max() >= slowest:
                continue
            level = np.abs(np.concatenate((roll[during], pitch[during]))).max(initial=0.0) < WARN_DEG
            height = np.abs(np.interp([iv.start_s, iv.end_s], tb, alt) - np.interp(arm, tb, alt)).max()
            if level and height < STALL_MIN_HEIGHT_M:
                abs_err = np.where((times >= iv.start_s) & (times <= iv.end_s), 0.0, abs_err)
        return abs_err

    def _without_standing(self, log: FlightLog, times: np.ndarray, abs_err: np.ndarray) -> np.ndarray:
        """QuadPlane: STAT.isFlying is set by lift throttle alone, so it also covers a lift-off that never happened."""
        t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
        tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
        if not tg.size or not t.size:
            return abs_err
        vtol = log.mode_mask(times, PLANE_Q_MODES)
        tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
        armed = [a for a, _ in log.armed_intervals()]
        # A tailsitter's VTOL attitude is logged from a view turned 90 deg in pitch (ArduPlane/quadplane.cpp, ahrs_view), so one
        # that lies on its belly is 90 deg off its target until its motors have stood it up.
        tailsitter = log.is_tailsitter
        for iv in intervals_above(times, np.where(vtol, abs_err, 0.0), WARN_DEG, STANDING_MIN_S):
            during = (t >= iv.start_s) & (t <= iv.end_s)
            moving = speed[(tg >= iv.start_s) & (tg <= iv.end_s)]
            if not during.any() or not moving.size or moving.max() >= STANDING_MAX_MS:
                continue
            arm = max((a for a in armed if a <= iv.start_s), default=None)
            if (
                arm is not None
                and tb.size
                and np.ptp(np.interp([arm, iv.start_s], tb, alt)) >= STALL_MIN_HEIGHT_M
            ):
                continue  # it hovers
            turned = (
                np.hypot(roll[during] - roll[during][0], pitch[during] - pitch[during][0]) > STANDING_MAX_DEG
            )
            until = float(t[during][int(np.argmax(turned))]) if turned.any() else iv.end_s
            if (
                tailsitter
                and arm is not None
                and tb.size
                and np.interp(iv.end_s, tb, alt) - np.interp(arm, tb, alt) < STALL_MIN_HEIGHT_M
                and all(
                    np.ptp(np.interp([arm, iv.start_s], t, a)) <= STANDING_MAX_DEG
                    # With the nose straight up or down the roll angle means nothing.
                    for a in ((pitch,) if abs(np.interp(arm, t, pitch)) > 80.0 else (roll, pitch))
                )
            ):
                until = iv.end_s  # it lay as it was armed and stood up at its takeoff height
            if until - iv.start_s >= STANDING_MIN_S:
                abs_err = np.where((times >= iv.start_s) & (times <= until), 0.0, abs_err)
        return abs_err

    def _judge(
        self,
        log: FlightLog,
        axis: str,
        times: np.ndarray,
        abs_err: np.ndarray,
        *,
        rule: str,
        axis_errs: dict[str, np.ndarray] | None = None,
        demand: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> Finding | None:
        """Severity and text for one error series.

        rule "axis": a sustained error over CRIT_DEG is critical (Plane, unknown vehicles).
        rule "lean": Copter's own loss-of-control rule, LEAN_CRIT_DEG held for LEAN_CRIT_S.
        rule "heading": a multirotor's heading, at most a warning.
        """
        from .motors import _tip_over_finding  # late: motors imports from here

        peak_err = safe_max(abs_err) or 0.0
        if peak_err <= WARN_DEG:
            return None

        # Sustained excursions above the WARN floor; their durations/peaks drive
        # the severity decision.
        sustained = intervals_above(times, abs_err, WARN_DEG, min_duration_s=SUSTAINED_S)
        if rule == "lean":
            # Counted like the firmware's check: each sample above holds for one period.
            dt = float(np.median(np.diff(times))) if times.size > 1 else 0.0
            over = intervals_above(times, abs_err, LEAN_CRIT_DEG)
            sustained_crit = [iv for iv in over if round(iv.duration_s + dt, 6) >= LEAN_CRIT_S]
            crit_deg, crit_s = LEAN_CRIT_DEG, LEAN_CRIT_S
        else:
            sustained_crit = [iv for iv in sustained if iv.peak > CRIT_DEG]
            crit_deg, crit_s = CRIT_DEG, SUSTAINED_S
        lagged: list[tuple[Interval, tuple[float, float | None]]] = []
        if demand is not None:
            for iv in sustained_crit:
                lag = _demand_step(log, demand, iv, axis)
                if lag is not None:
                    lagged.append((iv, lag))
            sustained_crit = [iv for iv in sustained_crit if all(iv is not lg for lg, _ in lagged)]

        worst: Interval | None
        if sustained_crit and rule == "heading":
            worst = max(sustained_crit, key=lambda iv: (iv.peak, iv.duration_s))
            sev = Severity.WARN
            title = "Heading not held (yaw)"
            cap = yaw_error_cap(log)
            heli = log.meta.vehicle_kind == "heli"
            tr, yout = log.series("RATE", "YOut")
            tail = safe_max(np.abs(yout[(tr >= worst.start_s) & (tr <= worst.end_s)])) if heli else None
            asked = None if heli else _turned_by_stick(log, worst)
            weak = None if heli or asked else _yaw_loop_short(log, worst)
            if asked or (tail is not None and tail < HELI_TAIL_FULL and worst.duration_s < HELI_YAW_WARN_S):
                sev = Severity.INFO
            msg = (
                f"Yaw failed to track the demand for {worst.duration_s:.1f} s, error up to "
                f"{worst.peak:.0f} deg"
                + (
                    f", the most the firmware lets its heading target lead the actual heading ({cap:.0f} "
                    "deg): past it the target is dragged along, so the heading ran further off than this"
                    if worst.peak >= cap - 1.0
                    else ""
                )
                + (
                    "."
                    + (
                        f" The yaw controller asked for up to {tail:.0%} of the tail."
                        if tail is not None
                        else ""
                    )
                    + (
                        " The tail was at its limit: it had no more thrust to give against the torque of the main rotor. "
                        if tail is not None and tail >= HELI_TAIL_FULL
                        else " The tail had room left, so the heading lagged behind a turn or a change of the main rotor's torque. "
                    )
                    + "The firmware's crash check does not count heading."
                    if heli
                    else f". The pilot held the yaw stick at its end and the craft turned that way at {asked:.0f} deg/s, so the "
                    "target only ran ahead of a turn that was asked for."
                    if asked
                    else weak
                    if weak
                    else ". A multirotor gives heading the lowest priority: the motor "
                    "mixer fits yaw into whatever room roll and pitch leave, so heading is the first "
                    "thing given up when the motors saturate or one of them fails, and the firmware's "
                    "crash check does not count it. On its own this is not a loss of control."
                )
            )
            roi_m = _over_the_roi(log, worst.start_s)
            if roi_m is not None:
                msg += (
                    f" In this mission the nose follows a region of interest (DO_SET_ROI), and the craft was {roi_m:.1f} m from the point below or above "
                    "it. There a few decimetres of movement turn the bearing round, so the heading target itself jumped."
                )
            rec = (
                "Move the region of interest or the waypoints so that the path does not pass over it, or end it with an empty DO_SET_ROI first."
                if roi_m is not None
                else "Check the tail first: its linkage, servo or motor, blade pitch range and direction, and that the rotor held its speed. "
                "If it is in order, tune the yaw rate loop, the feed-forward (ATC_RAT_YAW_FF) before P and I."
                if heli
                else "Nothing to do if the turn was meant; otherwise look at the yaw stick and its channel."
                if asked
                else f"Tune the yaw rate loop: raise {log.param_name('ATC_RAT_YAW_P')} and {log.param_name('ATC_RAT_YAW_I')} step by step, or run AutoTune for yaw."
                if weak
                else "Look at the motor outputs over the same window: one motor pinned high or low while "
                "the heading drifts points at a failing motor or ESC, a damaged prop or a twisted arm; "
                "all of them high points at an underpowered or overweight craft."
            )
        elif sustained_crit:
            worst = max(sustained_crit, key=lambda iv: (iv.peak, iv.duration_s))
            sev = Severity.CRITICAL
            if rule == "lean" and axis_errs is not None:
                axis = _dominant_axis(times, axis_errs, worst)
                what = (
                    f"The thrust direction was {worst.peak:.0f} deg off the demand, mostly in {axis}, "
                    f"for {worst.duration_s:.1f} s (over {crit_deg:.0f} deg for {crit_s:.0f} s is the "
                    "firmware's own loss-of-control line)."
                )
            else:
                what = (
                    f"{axis.capitalize()} failed to track the demand for {worst.duration_s:.1f} s, "
                    f"error up to {worst.peak:.0f} deg (sustained >{crit_deg:.0f} deg)."
                )
            title = f"Attitude tracking failure ({axis})"
            moved = _demand_moved_note(demand, worst) if demand is not None else None
            by_kind = log.meta.vehicle_kind in AIRFRAME_ADVICE_BY_KIND
            msg = f"{what}{moved or (NOT_ACHIEVED_SHORT if by_kind else NOT_ACHIEVED)}"
            rec = AIRFRAME_ADVICE_BY_KIND.get(log.meta.vehicle_kind or "", AIRFRAME_ADVICE)
            if moved:
                rec = (
                    "Find out first what moved the demand: the pilot's stick, the navigation or the height controller (ATT, MODE, RCIN). "
                    + rec
                )
        elif lagged:
            worst, (step, toward) = max(lagged, key=lambda x: (x[0].peak, x[0].duration_s))
            sev = Severity.INFO
            title = f"Attitude lagged a step in the demand ({axis})"
            when = (
                f"right after the demand itself moved {step:.0f} deg within {STEP_LOOKBACK_S:.0f} s, and the error "
                "then closed."
                if toward is None
                else f"while the demand itself moved {step:.0f} deg, and the aircraft kept rotating toward it "
                f"({toward * 100:.0f}% of the time it was rotating), so the error closed."
            )
            msg = (
                f"{axis.capitalize()} fell up to {worst.peak:.0f} deg behind the demand for {worst.duration_s:.1f} s, "
                f"{when} Plane's attitude controller follows a demand with a time constant "
                f"({'RLL2SRV_TCONST' if axis == 'roll' else 'PTCH2SRV_TCONST'}), so a sudden change such as a turn "
                "reversal is followed by a lag like this; it is not a loss of control."
            )
            rec = (
                "Nothing to do unless the lag is larger than the airframe should show: then check the time constant "
                "and the rate limit for this axis, and the tune."
            )
        elif sustained:
            # Sustained above WARN_DEG, short of the critical rule.
            worst = max(sustained, key=lambda iv: (iv.peak, iv.duration_s))
            if axis_errs is not None:
                axis = _dominant_axis(times, axis_errs, worst)
            sev = Severity.WARN
            title = f"Sustained attitude tracking error ({axis})"
            msg = (
                f"{axis.capitalize()} tracking error stayed above {WARN_DEG:.0f} deg for "
                f"{worst.duration_s:.1f} s, peaking at {worst.peak:.0f} deg. The craft lagged the "
                "demand noticeably — worth checking tuning and control authority."
            )
            rec = "Review PID tuning and control authority; confirm no partial mechanical loss."
        elif peak_err > BRIEF_WARN_DEG:
            # Large but brief (no interval held >= SUSTAINED_S): a transient.
            brief = intervals_above(times, abs_err, BRIEF_WARN_DEG)
            worst = max(brief, key=lambda iv: iv.peak) if brief else None
            if axis_errs is not None and worst is not None:
                axis = _dominant_axis(times, axis_errs, worst)
            fell = _went_over_note(log, worst) if rule == "lean" and worst is not None else None
            sev = Severity.CRITICAL if fell else Severity.INFO
            title = f"{WENT_OVER_TITLE + fell[2] if fell else 'Brief attitude tracking spike'} ({axis})"
            dur = worst.duration_s if worst else 0.0
            msg = (
                f"{axis.capitalize()} tracking error briefly spiked to {peak_err:.0f} deg "
                f"(>{BRIEF_WARN_DEG:.0f} deg) for under {SUSTAINED_S:.1f} s ({dur:.2f} s). "
            )
            stunt = (
                worst is not None
                and log.meta.vehicle_kind in ("copter", "heli")
                and bool(log.mode_mask(np.array([worst.start_s]), COPTER_STUNT_MODES)[0])
            )
            if fell:
                msg += fell[0]
                rec = fell[1]
            elif stunt:
                msg += (
                    "It came in ACRO or FLIP, where the craft is asked to turn at a rate and may go right over: near the "
                    "vertical and upside down the roll and pitch angles jump, and their error with them, without any loss of control."
                )
                rec = "Nothing to do if that flip or steep turn was flown on purpose."
            elif peak_err > GUST_MAX_DEG:
                msg += (
                    "An error this large is no gust: the aircraft was rolling over, as in a tumble or a crash, "
                    "or the attitude estimate jumped."
                )
                rec = "Look at what happened just before this moment; the spike itself is not the cause."
            elif worst is not None and (still := _still_target(log, axis, worst)) is not None:
                msg += STILL_TXT.format(still) + TURNED_TXT
                rec = "Look at the motor outputs of that moment, and at what the craft could have touched."
            else:
                msg += GUST_TXT
                rec = "Likely a transient (gust/aggressive input); review if it recurs across flights."
        else:
            # Peak is 25-30 deg but only briefly, and nothing sustained: not
            # severe enough to flag.
            return None

        # Worst-interval window for the evidence timestamps.
        t0 = worst.start_s if worst is not None else None
        if sev == Severity.CRITICAL and t0 is not None:
            spells = [(iv.start_s, iv.end_s) for iv in sustained_crit]
            if rule == "lean":
                spells = lost_spells(times, abs_err)
            for begun_s, ended_s in reversed([s for s in spells if s[0] < t0]):
                if t0 - ended_s > EPISODE_GAP_S:
                    break
                t0 = begun_s
            if rule == "lean":
                # A craft that swings through its target restarts the 1 s clock at every pass, and a crash may cut the first
                # swing short, so that only the wreck holds it: the loss is dated from its first swing (55598_0, 19550_0).
                first = t0
                for iv in reversed([iv for iv in intervals_above(times, abs_err, crit_deg) if iv.end_s < t0]):
                    if first - iv.end_s > SWING_GAP_S:
                        break
                    first = iv.start_s
                t0 = first
            if axis_errs is not None:
                begun = (times >= t0) & (times <= t0 + FIRST_AXIS_S)
                first_axis = _dominant_axis(times, axis_errs, Interval(t0, t0 + FIRST_AXIS_S, 0.0))
                # What went first points at the cause, what went furthest is the tumble.
                lead = float(np.max(axis_errs[first_axis][begun]))
                lead /= max(float(np.max(axis_errs[axis][begun])), 1.0)
                if first_axis != axis and lead >= FIRST_AXIS_OVER:
                    title = f"Attitude tracking failure ({first_axis})"
                    msg += f" It began in {first_axis}: that axis was furthest off its target in the first {FIRST_AXIS_S:g} s"
                    msg += "." if lead >= FIRST_AXIS_CLEAR else f", and {axis} was close behind."
            if closed := _throttle_closed_before(log, t0):
                msg += (
                    f" The throttle had been closed for {closed:.1f} s by then (CTUN.ThO), and in STABILIZE the motors then only "
                    "idle, so little was left to steer the copter with."
                )
            if worst is not None and t0 < worst.start_s:
                msg += f" It first left its target at {t0:.1f} s; the figures are from the worst excursion, at {worst.start_s:.1f} s."
        t1 = worst.end_s if worst is not None else None
        worst_dur = round(worst.duration_s, 2) if worst is not None else 0.0

        # Enrichment: if motors were maxed out while it diverged, the craft was likely underpowered.
        motors_saturated = self._motors_saturated(log, t0, t1)
        if sev == Severity.CRITICAL and motors_saturated:
            msg += (
                " Motor outputs (RCOU) were saturated near maximum while the attitude diverged, "
                "so the craft was likely underpowered/overweight for the demand."
            )

        types = ["ATT", "RCOU"] if motors_saturated else ["ATT"]
        explained_by: list[str] = []
        key = "lean" if rule == "lean" else axis
        samples: dict[str, float] = {
            f"peak_err_deg_{key}": round(peak_err, 1),
            f"worst_duration_s_{key}": worst_dur,
        }
        pushed = None
        for ax in (axis, *({"roll", "pitch"} - {axis})) if rule == "lean" else (axis,):
            pushed = pushed or (_far_stick_note(log, ax, t0) if sev == Severity.CRITICAL else None)
        if pushed is not None:
            msg += pushed[0]
            samples.update(pushed[1])
            types.append("RCIN")
        if sev == Severity.CRITICAL and log.meta.vehicle_kind == "plane":
            note = _plane_speed_note(log, t0)
            if note is not None:
                msg += note[0]
                samples.update(note[1])
                explained_by.append(note[2])
            held = _plane_integrator_note(log, axis, t0, t1)
            if held is not None:
                msg += held[0]
                samples.update(held[1])
                types.append("PIDR" if axis == "roll" else "PIDP")
            ended = _lift_ended_note(log, t0)
            if ended is not None:
                msg += ended[0]
                samples.update(ended[1])
                rec = ended[2] + rec
                title += " as the transition to forward flight ended"
                types += [m for m in ended[3] if m not in types]
            flat = _plane_surfaces_note(log, axis, t0, t1)
            if flat is not None:
                msg += flat[0]
                samples.update(flat[1])
                rec += flat[2]
                types += [m for m in flat[3] if m not in types]
            elif (room := _surface_room_note(log, axis, t0, t1)) is not None:
                msg += room
                types.append("AETR")
        if axis_errs is not None and worst is not None:
            win = (times >= worst.start_s) & (times <= worst.end_s)
            for name, e in axis_errs.items():
                if win.any():
                    samples[f"peak_err_deg_{name}"] = round(float(np.max(e[win])), 1)
        if motors_saturated:
            samples["motors_saturated"] = 1.0
        if rule == "lean" and sev in (Severity.WARN, Severity.CRITICAL):
            osc = oscillation_note(log, t0)
            if osc is not None:
                msg += osc[0]
                samples.update(osc[1])
                title += f" after a {osc[2]} oscillation"
                rec = osc[3] + rec
                types.append("RATE")
            corner = corner_note(log, t0) if t0 is None or not thrown_by_hit(log, t0) else None
            if corner is not None and _tip_over_finding(log) is not None:
                corner = None  # with the motors in the wrong order the corner of the driven motor falls too (70128_0)
            if corner is not None:
                msg += corner[0]
                samples.update(corner[1])
                title += f" as motor {corner[2]} lost thrust"
                rec = (
                    f"Inspect motor {corner[2]} before flying again: its propeller and adapter, the motor bearings "
                    "and mount, the ESC and its solder joints and signal wire. " + rec
                )
                types += [m for m in ("RCOU", "RATE") if m not in types]

            if sev == Severity.CRITICAL and corner is None and not motors_saturated:
                room = _motor_room_note(log, t0)
                if room is not None:
                    msg = msg.replace(NOT_ACHIEVED, NOT_ACHIEVED_SHORT) + room
                    types += [m for m in ("RCOU",) if m not in types]

            tune = _autotune_note(log, t0) if sev == Severity.CRITICAL else None
            if tune is not None:
                msg += tune[0]
                samples.update(tune[1])
                rec = tune[2] + rec
                title += " during AutoTune"
                types.append("MODE")

        finding = make_finding(
            self.id,
            sev,
            title,
            msg,
            recommendation=rec,
            time_start_s=t0,
            time_end_s=t1,
            message_types=types,
            samples=samples,
        )
        finding.explained_by = explained_by
        return finding

    def _motors_saturated(self, log: FlightLog, t0: float | None, t1: float | None) -> bool:
        """True if any motor's RCOU channel averaged above saturation in [t0, t1]."""
        from .motors import MotorsCheck

        if t0 is None or t1 is None or not log.has("RCOU") or log.meta.vehicle_kind in ("heli", "plane"):
            return False  # a helicopter's and a plane's first outputs are servos
        for chan in MotorsCheck._motor_channels(log)[0]:
            times, vals = log.series("RCOU", chan)
            vals = vals[(times >= t0 - SATURATION_PAD_S) & (times <= t1 + SATURATION_PAD_S)]
            if vals.size and float(np.mean(vals)) >= MOTOR_SATURATION_US:
                return True
        return False


def _still_target(log: FlightLog, axis: str, spike: Interval) -> float | None:
    """How far the target of ``axis`` moved around a brief excursion, if that was too little to explain it."""
    t, des = log.series("ATT", f"Des{axis.capitalize()}")
    around = des[(t >= spike.start_s - 1.0) & (t <= spike.end_s)]
    if axis == "yaw" or not around.size:
        return None
    moved = float(np.ptp(around))
    return moved if moved < STICK_LEVEL_DEG else None


def _standing_up(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """``times`` at which a tailsitter turns from the wing onto its tail after a switch to a VTOL mode.

    shortcut: only switches of the mode count; an AUTO mission's own transition needs the view the ATT record is in.
    """
    t, (pitch, want) = log.series_many("ATT", ["Pitch", "DesPitch"])
    vtol = log.mode_mask(t, PLANE_Q_MODES)
    out = np.zeros(times.shape, dtype=bool)
    for k in np.flatnonzero(vtol[1:] & ~vtol[:-1]) + 1:
        level = t[(t > t[k]) & (np.abs(pitch - want) <= WARN_DEG)]
        end = min(float(level[0]) if level.size else math.inf, float(t[k]) + STAND_UP_S)
        out |= (times >= t[k - 1]) & (times <= end)
    return out


def _yaw_loop_short(log: FlightLog, lost: Interval) -> str | None:
    """Why the heading ran off when the yaw controller never asked for more than the mixer always lets yaw have."""
    t, out = log.series("RATE", "YOut")
    asked = safe_max(np.abs(out[(t >= lost.start_s) & (t <= lost.end_s)]))
    room = log.params.get("MOT_YAW_HEADROOM", 0.0) / 1000.0
    p = log.param("ATC_RAT_YAW_P")
    if asked is None or p is None or asked >= room or p >= YAW_P_LOW * RATE_YAW_P_DEFAULT:
        return None
    name = log.param_name("ATC_RAT_YAW_P")
    return (
        f". All that time the yaw controller asked for no more than {asked:.0%} of its full output (RATE.YOut), less than the "
        f"{room:.0%} the motor mixer always leaves for yaw (MOT_YAW_HEADROOM). So it was not the motors that ran out of room: the yaw "
        f"rate loop asked for too little. {name} is {log.params[name]:.3g}; Copter's default is {RATE_YAW_P_DEFAULT:g}."
    )


def _over_the_roi(log: FlightLog, at: float) -> float | None:
    """Copter in AUTO: the distance to the mission's region of interest when the craft is over it (ROI_NEAR_M), else None.

    AutoYaw::roi_yaw takes the bearing to the point at any distance.
    """
    if log.meta.vehicle_kind != "copter" or not log.mode_mask(np.array([at]), {COPTER_AUTO})[0]:
        return None
    # The list of the mission is logged at the start too, before the arming.
    tc, (item, roi_lat, roi_lng) = log.series_many("CMD", ["CId", "Lat", "Lng"])
    given = np.flatnonzero((item == CMD_SET_ROI) & (tc <= at) & log.armed_mask(tc))
    t, (lat, lng) = log.series_many("GPS", ["Lat", "Lng"], min(log.instances("GPS"), default=None))
    if not given.size or not roi_lat[given[-1]] or not t.size:
        return None
    lat0, lng0 = float(roi_lat[given[-1]]), float(roi_lng[given[-1]])
    north = float(np.interp(at, t, lat)) - lat0
    east = (float(np.interp(at, t, lng)) - lng0) * math.cos(math.radians(lat0))
    away = M_PER_DEG * math.hypot(north, east)
    return away if away <= ROI_NEAR_M else None


def lost_spells(times: np.ndarray, lean_err: np.ndarray) -> list[tuple[float, float]]:
    """(first and last moment over LEAN_CRIT_DEG) of each loss of control as the firmware counts it.

    Copter::parachute_check counts up while the error is over 30 deg, up to a second, and down while it is not. A craft that swings
    through its target has lost control as well, from its first swing on.
    """
    dt = float(np.median(np.diff(times))) if times.size > 1 else 0.0
    out: list[tuple[float, float]] = []
    count, start, last = 0.0, 0.0, -np.inf
    for iv in intervals_above(times, lean_err, LEAN_CRIT_DEG):
        count = max(count - (iv.start_s - last - dt), 0.0)
        start = start if count > 0 else iv.start_s
        last = iv.end_s
        count = min(count + iv.duration_s + dt, LEAN_CRIT_S)
        if round(count, 6) >= LEAN_CRIT_S:
            out = [s for s in out if s[0] != start] + [(start, last)]
    return out


def _throttle_closed_before(log: FlightLog, lost: float) -> float | None:
    """For how long a copter in STABILIZE had flown with its throttle closed as it lost its attitude at ``lost``; None if not CLOSED_BEFORE_S."""
    t, out = log.series("CTUN", "ThO")
    if log.meta.vehicle_kind != "copter" or not log.mode_mask(np.array([lost]), {0})[0]:
        return None
    driven = t[(t <= lost) & (out > 0)]
    if not driven.size or not ((t > driven[-1]) & (t <= lost)).any() or lost - driven[-1] < CLOSED_BEFORE_S:
        return None
    return lost - float(driven[-1])


def _demand_moved_note(demand: tuple[np.ndarray, np.ndarray, np.ndarray], worst: Interval) -> str | None:
    """What a plane's demand did at the worst error, where that and not the craft opened it: a jump, or swings it followed late."""
    t, want, got = demand
    ok = np.isfinite(want) & np.isfinite(got)
    t, want, got = t[ok], want[ok], got[ok]
    jump = np.abs(np.diff(want))
    jump[
        (np.diff(t) > DEMAND_JUMP_DT_S) | (t[1:] < worst.start_s - DEMAND_JUMP_DT_S) | (t[1:] > worst.end_s)
    ] = 0.0
    jumps = np.flatnonzero(jump > CRIT_DEG) + 1
    if jumps.size:
        k = int(jumps[0])
        before = abs(want[k - 1] - got[k - 1])
        if before <= CRIT_DEG:
            return (
                f" The demand itself jumped from {want[k - 1]:.0f} to {want[k]:.0f} deg from one record to the next at t={t[k]:.1f}s"
                f" ({jumps.size} such jump{'s' if jumps.size > 1 else ''} in this stretch), and the craft was {before:.0f} deg off it just "
                "before: the largest error opened with the jump, not with a movement of the craft."
            )
    near = (t >= worst.end_s - DEMAND_SWING_S) & (t <= worst.end_s)
    t, want, got = t[near], want[near], got[near]
    if t.size < 20:
        return None
    turns = [float(want[0])]  # the demand's turning points, each DEMAND_SWING_DEG or more from the one before
    side = 0.0
    for v in want:
        if side and (v - turns[-1]) * side > 0:
            turns[-1] = float(v)
        elif abs(v - turns[-1]) >= DEMAND_SWING_DEG:
            side = float(np.sign(v - turns[-1]))
            turns.append(float(v))
    if len(turns) < DEMAND_SWINGS + 1:
        return None
    grid = np.arange(t[0], t[-1], 0.05)
    if grid.size < 2 * DEMAND_LAG_S / 0.05:
        return None  # too short to tell a delay
    a, b = np.interp(grid, t, want), np.interp(grid, t, got)
    if min(np.ptp(a), np.ptp(b)) < DEMAND_SWING_DEG:
        return None
    fits = [float(np.corrcoef(a[: a.size - k], b[k:])[0, 1]) for k in range(1, int(DEMAND_LAG_S / 0.05))]
    best = int(np.argmax(fits))
    if fits[best] < DEMAND_LAG_MATCH:
        return None
    return (
        f" The demand itself swung in the {DEMAND_SWING_S:.0f} s up to then, {len(turns) - 1} times by {DEMAND_SWING_DEG:.0f} deg or more (between "
        f"{want.min():.0f} and {want.max():.0f} deg), and the craft followed it {(best + 1) * 0.05:.1f} s late: the error is that delay, not a craft that did "
        "not respond. What makes the demand swing is the question."
    )


def _motor_room_note(log: FlightLog, t0: float | None) -> str | None:
    """Whether a copter's motor outputs had room left in the first second of a loss of control: too little power, or not."""
    from .motors import output_channels
    from .thrust_loss import SPIN_MAX_DEFAULT, SPIN_MIN_DEFAULT, motor_channel, on_motor_range, pwm_range

    if t0 is None or log.meta.vehicle_kind != "copter" or not log.has("RCOU"):
        return None
    pmin, pmax = pwm_range(log)
    low = pmin + (float(log.params.get("MOT_SPIN_MIN", SPIN_MIN_DEFAULT)) + ROOM_SLACK) * (pmax - pmin)
    high = pmin + (float(log.params.get("MOT_SPIN_MAX", SPIN_MAX_DEFAULT)) - ROOM_SLACK) * (pmax - pmin)
    out = {}
    for name in output_channels(log):
        if not re.fullmatch(r"motor\d+", name):  # "motor1_c9" is a second output of motor 1
            continue
        ch = motor_channel(log, int(name[5:]))
        t, pwm = log.series("RCOU", ch) if ch in log.fields("RCOU") else (np.empty(0), np.empty(0))
        during = on_motor_range(log, ch, pwm[(t >= t0) & (t <= t0 + ROOM_S) & (pwm > 0)])
        if during.size < 3:
            return None
        out[name] = during
    if not out:
        return None
    full = {name: float(np.mean(v >= high)) for name, v in out.items()}
    top = max(full, key=lambda name: full[name])
    if full[top] > 0:
        return (
            f" In the first {ROOM_S:.0f} s {top} was at its maximum in {full[top]:.0%} of the records (RCOU)"
            + (": the mixer had no more to give there." if full[top] >= ROOM_GONE_SHARE else ".")
        )
    if any((v <= low).any() for v in out.values()):
        return f" In the first {ROOM_S:.0f} s no motor reached its maximum, but one was down at its minimum (RCOU)."
    return (
        f" In the first {ROOM_S:.0f} s every motor output stayed between its limits ({min(v.min() for v in out.values()):.0f} to "
        f"{max(v.max() for v in out.values()):.0f} us, RCOU): the motors were not asked for all they have, so the gains, the mechanics or the "
        "attitude estimate come before a lack of power."
    )


def _surface_room_note(log: FlightLog, axis: str, t0: float | None, t1: float | None) -> str | None:
    """The same for a plane on its wing: was the aileron or elevator output at its end when the axis left its target?"""
    name, field = {"roll": ("aileron", "Ail"), "pitch": ("elevator", "Elev")}.get(axis, ("", ""))
    if t0 is None or not field or field not in log.fields("AETR"):
        return None
    t, out = log.series("AETR", field)
    during = (t >= t0) & (t <= t0 + ROOM_S)
    ta, (want, got) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
    back = np.sign(np.interp(t, ta, want) - np.interp(t, ta, got)) if ta.size else np.zeros(t.size)
    # both outputs count positive for a positive roll or pitch: at its end toward the target
    later = (
        (t > t0 + ROOM_S)
        & (t <= min(t1 or t0, t0 + ROOM_LATE_S))
        & (out * back >= (1.0 - ROOM_SLACK) * AILERON_FULL_SCALE)
    )
    ran_out = float(t[later][0]) if later.any() else None
    t, used = t[during], np.abs(out[during]) / AILERON_FULL_SCALE
    if (
        used.size < 3
        or vtol_motors_on(log, t).any()
        or log.mode_mask(t, PLANE_NO_TARGET_MODES | PLANE_Q_MODES).any()
    ):
        return None
    end = float(np.mean(used >= 1.0 - ROOM_SLACK))
    if end > 0:
        return (
            f" In the first {ROOM_S:.0f} s the {name} output was at its end in {end:.0%} of the records (AETR.{field})"
            + (
                ": it had no more to give, so look at the airspeed and at the surface's travel."
                if end >= ROOM_GONE_SHARE
                else "."
            )
        )
    first = f" In the first {ROOM_S:.0f} s the {name} output used at most {float(np.max(used)):.0%} of its travel (AETR.{field})"
    if ran_out is not None:
        # 92798_0: 58% in the first second, at its end 1.5 s later while the bank grew on to 80 deg.
        return (
            f"{first}, but at {ran_out:.1f} s it was at its end and the {axis} was still off its target: full {name} did not bring it back. Look at "
            f"the airspeed (a stalled wing does not answer), at the {name} linkage and servo, and at the surface's travel."
        )
    return f"{first}: there was control left to ask for, so look at the gains and the linkage."


def _autotune_note(log: FlightLog, t0: float | None) -> tuple[str, dict[str, float], str] | None:
    """(text, samples, advice) when Copter's AutoTune was twitching the craft as the attitude went."""
    if t0 is None or not log.mode_mask(np.array([t0]), {COPTER_AUTOTUNE})[0]:
        return None
    t, (des_r, roll, des_p, pitch) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    win = (t >= t0 - SWING_GAP_S) & (t <= t0 + AUTOTUNE_LOOK_S)
    errs = {"roll": wrap_180(roll - des_r)[win], "pitch": (pitch - des_p)[win]}
    text = (
        " AutoTune was running: it throws the craft from side to side on purpose and changes the rate gains between "
        "throws, so the gains in use then, not a flight demand, are the first suspect."
    )
    tu, (tried_p, tried_d) = log.series_many("ATUN", ["RP", "RD"])
    last = int(np.searchsorted(tu, t0 + SWING_GAP_S, side="right")) - 1
    if last >= 0 and tu[last] >= t0 - 5 * AUTOTUNE_LOOK_S and np.isfinite(tried_p[last]):
        text += f" The last it tried by then were P {tried_p[last]:.4g} and D {tried_d[last]:.4g} (ATUN, t={tu[last]:.1f}s)."
    both = {a: (float(e.min()), float(e.max())) for a, e in errs.items() if e.size}
    axis = max(both, key=lambda a: min(-both[a][0], both[a][1]), default=None)
    samples = {"in_autotune": 1.0}
    if axis is not None and min(-both[axis][0], both[axis][1]) >= WARN_DEG:
        low, high = both[axis]
        text += (
            f" The {axis} then swung {-low:.0f} deg to one side of its target and {high:.0f} deg to the other: an "
            "oscillation the rate loop did not damp."
        )
        samples |= {"swing_low_deg": round(low, 1), "swing_high_deg": round(high, 1)}
    advice = (
        "Do not restart AutoTune from these gains: it needs a craft that already hovers steadily. Set the initial "
        "parameters for the propeller and battery, tune the rate gains by hand until quick stick inputs settle at once, "
        "then run AutoTune in calm air, high, one axis at a time (AUTOTUNE_AXES). "
    )
    return text, samples, advice


def _swings(log: FlightLog, field: str, t0: float) -> list[tuple[float, float, float]]:
    """(start s, end s, peak deg/s) of the consecutive RATE swings that run into ``t0``, oldest first.

    Only the qualifying swings at the end of the window are returned; any swing that is too
    small, too short or followed by a gap ends the run.
    """
    t, rate = log.series("RATE", field)
    win = (t >= t0 - OSC_LOOKBACK_S) & (t <= t0)
    t, rate = t[win], rate[win]
    if t.size < 2:
        return []
    flying = log.flying_mask(t)
    if flying is not None:
        rate = np.where(flying, rate, 0.0)  # ground time ends a run
    step = float(np.median(np.diff(t)))
    if step < OSC_BIN_S / 2:
        start = t.min()  # not t[0]: a record may be a moment older than the one before it
        k = ((t - start) // OSC_BIN_S).astype(int)
        count = np.bincount(k)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.bincount(k, rate) / count  # an empty block (a gap) is NaN
        t = start + (np.arange(count.size) + 0.5) * OSC_BIN_S
        step = OSC_BIN_S
    sign = np.nan_to_num(np.sign(rate))
    bounds = np.flatnonzero(np.diff(sign)) + 1
    runs: list[tuple[float, float, float]] = []
    for idx in np.split(np.arange(t.size), bounds):
        seg = rate[idx]
        ok = sign[idx[0]] != 0 and idx.size >= OSC_MIN_BLOCKS and float(np.max(np.abs(seg))) >= OSC_RATE_DPS
        if ok and runs and t[idx[0]] - runs[-1][1] > 1.5 * step:
            runs = []
        runs = [*runs, (float(t[idx[0]]), float(t[idx[-1]]), float(np.max(np.abs(seg))))] if ok else []
    return runs


def _circle_entry_finding(log: FlightLog, check_id: str) -> Finding | None:
    """Plane: short roll demands away from level and back while the L1 controller flies out to its loiter circle."""
    t, (des,) = log.series_many("ATT", ["DesRoll"])
    tn, (cross,) = log.series_many("NTUN", ["XT"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 3 or not tn.size:
        return None
    inside = flying & log.mode_mask(t, PLANE_CIRCLE_MODES) & (np.interp(t, tn, cross) < 0)
    level = np.abs(des) < BLIP_LEVEL_DEG
    blips: list[tuple[float, float]] = []
    left = np.flatnonzero(
        level[:-1] & (np.abs(des[1:]) >= BLIP_DEG) & (np.diff(t) < BLIP_S) & inside[:-1] & inside[1:]
    )
    for i in left.tolist():
        back = (t > t[i + 1]) & (t <= t[i] + BLIP_S) & level
        if back.any():
            blips.append((float(t[i]), float(des[i + 1])))
    if len(blips) < BLIP_MIN or len({np.sign(d) for _, d in blips}) > 1:
        return None
    side = "left" if blips[0][1] < 0 else "right"
    peak = max(abs(d) for _, d in blips)
    return make_finding(
        check_id,
        Severity.WARN,
        f"Roll demand jumped hard {side} and back {len(blips)} times inside the loiter circle",
        f"In Loiter, Guided or RTL the roll demand went from level to {peak:.0f} deg {side} and back within half a second, "
        f"{len(blips)} times (ATT.DesRoll), each time inside the circle the plane was flying out to (NTUN.XT negative). It is "
        "the navigation (L1) controller of the firmware, not the pilot, the wind or the tuning: inside the circle it asks "
        "for a turn outwards, and drops that demand to zero while the plane flies around the centre the wrong way. Flying "
        "straight outwards it changes between the two. The larger the circle, the harder the jump.",
        recommendation="The plane is not damaged and needs no tuning for this. Enter Loiter from outside the circle or with a "
        "smaller WP_LOITER_RAD, and look for a firmware release that changes AP_L1_Control's loiter entry.",
        time_start_s=blips[0][0],
        time_end_s=blips[-1][0],
        message_types=["ATT", "NTUN"],
        samples={"jumps": float(len(blips)), "peak_demand_deg": round(peak, 1)},
    )


def _error_swings(t: np.ndarray, err: np.ndarray) -> list[tuple[float, float, float]]:
    """Longest run of (start s, end s, peak deg) in which ``err`` passes WARN_DEG on alternating sides."""
    best: list[tuple[float, float, float]] = []
    run: list[tuple[float, float, float]] = []
    side = 0.0
    for i in np.flatnonzero(np.abs(err) > WARN_DEG):
        at, peak, sign = float(t[i]), float(abs(err[i])), float(np.sign(err[i]))
        if run and at - run[-1][1] > LIFT_SWING_GAP_S:
            run = []
        if run and sign == side:
            run = [*run[:-1], (run[-1][0], at, max(run[-1][2], peak))]
        else:
            run = [*run, (at, at, peak)]
        side = sign
        if len(run) >= len(best):
            best = run
    return best


def _response_lag_s(log: FlightLog, code: str, t0: float, t1: float) -> float | None:
    """How long after the rate controller's output the aircraft's angular acceleration follows it, if it clearly does."""
    t, (rate, out) = log.series_many("RATE", [code, f"{code}Out"])
    during = (t >= t0) & (t <= t1)
    if np.count_nonzero(during) < (t1 - t0) / RESPONSE_MAX_DT_S:
        return None
    grid = np.arange(t0, t1, RESPONSE_STEP_S)
    accel = np.gradient(np.interp(grid, t[during], rate[during]), RESPONSE_STEP_S)
    u = np.interp(grid, t[during], out[during])
    u = u - u.mean()
    steps = min(int(RESPONSE_MAX_LAG_S / RESPONSE_STEP_S), grid.size // 2)
    if steps < 1 or not u.any() or not accel.any():
        return None
    match = [
        float(
            np.sum(u[: u.size - k] * accel[k:])
            / np.sqrt(np.sum(u[: u.size - k] ** 2) * np.sum(accel[k:] ** 2) + 1e-9)
        )
        for k in range(steps)
    ]
    k = int(np.argmax(match))
    return k * RESPONSE_STEP_S if match[k] >= RESPONSE_MIN_MATCH else None


# Design choice: a target that went across by half as far as the craft or more asked for the swing (0.68 on 8805_0, 0.37 on 138573_0).
SWING_ASKED = 0.5


def _growing_rate_swings(log: FlightLog, lost: float) -> tuple[str, list[tuple[float, float]]] | None:
    """(axis, [(s, peak deg/s)]) of the turn rate that swung wider and wider into the loss of attitude (RATE_SWINGS)."""
    t, (r, p) = log.series_many("RATE", ["R", "P"])
    near = (t >= lost - LIFT_SWING_GAP_S) & (t <= lost + CORNER_AFTER_S)
    t, r, p = t[near], r[near], p[near]
    if t.size < 2:
        return None
    best: tuple[str, list[tuple[float, float]]] | None = None
    half = math.sqrt(0.5)
    for axis, turn in (
        ("roll", r),
        ("pitch", p),
        ("diagonal", half * (r + p)),
        ("diagonal", half * (r - p)),
    ):
        run: list[tuple[float, float]] = []
        side = 0.0
        for i in np.split(np.arange(t.size), np.flatnonzero(np.diff(np.sign(turn))) + 1):
            top = i[int(np.argmax(np.abs(turn[i])))]
            peak = float(abs(turn[top]))
            if peak < OSC_RATE_DPS:
                continue
            if run and (np.sign(turn[top]) == side or peak < SWING_GROWTH * run[-1][1]):
                run = []
            side = float(np.sign(turn[top]))
            run.append((float(t[top]), peak))
        if len(run) >= RATE_SWINGS and (best is None or run[-1][1] > best[1][-1][1]):
            best = axis, run
    if best is not None:
        # A stick thrown from one end to the other swings the craft too: then the target went across with it (forum log 8805_0).
        t, angles = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
        span = (t >= best[1][0][0] - LIFT_SWING_GAP_S) & (t <= best[1][-1][0])
        if span.any():
            asked_r, went_r, asked_p, went_p = (float(np.ptp(a[span])) for a in angles)
            if max(asked_r, asked_p) >= SWING_ASKED * max(went_r, went_p):
                return None
    return best


def _fast_swing_finding(
    log: FlightLog, check_id: str, axis: str, swings: list[tuple[float, float]]
) -> Finding:
    start, end = swings[0][0], swings[-1][0]
    lags = [_response_lag_s(log, code, start, end) for code in "RP"]
    lag = max((v for v in lags if v is not None), default=None)
    return make_finding(
        check_id,
        Severity.CRITICAL,
        f"Growing {axis} oscillation on the lift motors",
        f"In a VTOL mode the craft swung {'about a line between roll and pitch' if axis == 'diagonal' else f'in {axis}'} to alternating "
        f"sides and faster each time: {', '.join(f'{peak:.0f}' for _, peak in swings)} deg/s at t="
        f"{', '.join(f'{t:.1f}' for t, _ in swings)} s (RATE), until it was thrown over. Each correction of the lift motors came too late or too "
        "strong and drove the next swing."
        + (
            f" The craft turned {lag:.2f} s after the controller asked for it; lift motors usually need 0.1 s or less."
            if lag is not None and lag > LIFT_LAG_USUAL_S
            else ""
        )
        + " ESCs or motors that change speed too slowly, gains too high for this airframe, or a flexing motor arm cause it. A motor that "
        "fails usually throws the craft to one side without such swings first, but RATE alone does not rule it out.",
        recommendation="Check the lift ESCs before the gains: ESCs made for fixed wings ramp slowly, so look for a soft start or a slew limit, or fit "
        "multirotor ESCs, and check the arms for flex. Halve Q_A_RAT_RLL_P/I/D, Q_A_RAT_PIT_P/I/D and both Q_A_ANG P gains for the next low hover "
        "and tune up from there.",
        time_start_s=start,
        time_end_s=end,
        message_types=["RATE", "ATT"],
        samples={
            OSC_AT_LOSS: 1.0,
            "swings": float(len(swings)),
            "first_dps": round(swings[0][1], 1),
            "peak_dps": round(swings[-1][1], 1),
            **({"response_lag_s": round(lag, 2)} if lag is not None else {}),
        },
    )


def _vtol_swing_finding(log: FlightLog, check_id: str) -> Finding | None:
    """QuadPlane: roll or pitch swung wider and wider around its target in a VTOL mode until it was lost."""
    if not log.params.get("Q_ENABLE"):
        return None
    t, (des_r, roll, des_p, pitch) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or not t.size:
        return None
    hover = flying & log.mode_mask(t, PLANE_Q_MODES)
    errors = {
        "roll": np.where(hover, wrap_180(roll - des_r), 0.0),
        "pitch": np.where(hover, pitch - des_p, 0.0),
    }
    lost = min(
        (
            float(t[np.abs(e) > LEAN_CRIT_DEG][0])
            for e in errors.values()
            if (np.abs(e) > LEAN_CRIT_DEG).any()
        ),
        default=None,
    )
    found: list[tuple[str, list[tuple[float, float, float]]]] = []
    for axis, err in errors.items():
        swings = _error_swings(t, err)
        # A tumble after the attitude was lost (a motor failure, an impact) alternates too, but does not grow from a small swing.
        if (
            len(swings) >= OSC_MIN_SWINGS
            and max(p for _, _, p in swings) >= max(LEAN_CRIT_DEG, SWING_GROWTH * swings[0][2])
            and swings[0][2] < LEAN_CRIT_DEG
            and lost is not None
            and lost > swings[0][0]
        ):
            found.append((axis, swings))
    if not found:
        fast = _growing_rate_swings(log, lost) if lost is not None and log.has("RATE") else None
        return None if fast is None else _fast_swing_finding(log, check_id, *fast)
    axis, swings = min(found, key=lambda f: f[1][0][0])
    start, end = swings[0][0], swings[-1][1]
    peak = max(p for _, _, p in swings)
    lag = _response_lag_s(log, axis[0].upper(), start, end)
    slow = lag is not None and lag >= RESPONSE_SLOW_S
    title = f"Growing {axis} oscillation on the lift motors" + (
        f": slow motors or ESCs ({lag:.1f} s late)" if slow else ""
    )
    explanation = (
        f"In a VTOL mode the {axis} angle swung past its target {len(swings)} times to alternating sides in "
        f"{end - start:.1f} s, from {swings[0][2]:.0f} deg to {peak:.0f} deg off (ATT). The controller on the lift "
        "motors fed the swing instead of stopping it. "
    )
    samples = {"swings": float(len(swings)), "first_deg": round(swings[0][2], 1), "peak_deg": round(peak, 1)}
    if lag is not None:
        samples["response_lag_s"] = round(lag, 2)
    code = "RLL" if axis == "roll" else "PIT"
    gains = f"Q_A_RAT_{code}_P/I/D and Q_A_ANG_{code}_P"
    if slow:
        explanation += (
            f"The aircraft turned {lag:.2f} s after the controller asked for it (RATE.{axis[0].upper()}Out against the "
            "change of the turn rate); lift motors usually need 0.1 s or less. A correction that late pushes the next "
            "swing further: the motors or their ESCs change speed too slowly for large corrections."
        )
        advice = (
            "Fit multirotor ESCs that change speed quickly in both directions on the lift motors: ESCs made for fixed wings "
            f"ramp slowly. Check for a soft start or a slew limit in their settings and for props too heavy for the motors. Until then lower {gains}."
        )
    else:
        explanation += "Gains too high for this airframe, slow ESCs or a flexing motor arm cause it."
        advice = f"Halve {gains} for the next hover and tune up from there. Check the motor arms for flex and the lift ESCs' response."
    return make_finding(
        check_id,
        Severity.CRITICAL,
        title,
        explanation,
        recommendation=advice,
        time_start_s=start,
        time_end_s=end,
        message_types=["ATT", "RATE"],
        samples=samples,
    )


def _oscillation_findings(log: FlightLog, check_id: str, losses: list[Finding]) -> list[Finding]:
    """The oscillation findings of a flight, each marked when it still ran as the first loss of attitude began."""
    noise, throttle = _output_noise_finding(log, check_id), _throttle_noise_finding(log, check_id)
    starts = [
        (f.evidence.time_start_s, f.title)
        for f in losses
        if f.severity == Severity.CRITICAL and f.evidence.time_start_s is not None
    ]
    lost, lost_title = min(starts, default=(None, ""))
    out = [f for f in (noise, throttle) if f is not None]
    if lost is not None and not _other_cause_open(log, lost):
        for f, signals, limit in (
            (noise, (("roll", "RATE", "ROut"), ("pitch", "RATE", "POut")), NOISE_WARN),
            (
                throttle,
                (("", "CTUN", "ThO"),),
                min(NOISE_WARN, THROTTLE_NOISE_G * throttle.evidence.samples["hover_throttle"])
                if throttle
                else 0.0,
            ),
        ):
            if f is None:
                continue
            for axis, message, field in signals:
                t, v = log.series(message, field)
                last = (t >= lost - OSC_BEFORE_S) & (t < lost - NOISE_STEP_S)
                if log.meta.vehicle_kind == "plane":
                    last &= vtol_motors_on(log, t)
                if axis not in lost_title or not last.any() or t[last][-1] < lost - OSC_GAP_S:
                    continue  # another axis, or lift motors that had stopped (107364_0: it dived on its wing 3 s later)
                level = _jump_level(t[last], v[last], OSC_BEFORE_S / 2)
                if level is not None and level >= limit:
                    f.evidence.samples[OSC_AT_LOSS] = 1.0
    quiet = [a for a in ("roll", "pitch", "yaw") if noise is None or a not in noise.title]
    tones = [_tone_finding(log, check_id, a, lost) for a in quiet]
    if tones[-1] is None:
        tones[-1] = _yaw_swing_finding(log, check_id, lost)
    tones = [f or _heli_jump_finding(log, check_id, a, lost) for f, a in zip(tones, quiet, strict=True)]
    if noise is None and tones[0] is None and tones[1] is None:
        tones.append(
            _noise_spells_finding(log, check_id, lost)
            or _pair_finding(log, check_id, lost)
            or _wing_sway_finding(log, check_id, lost)
        )
    more = (
        *tones,
        _lean_target_finding(log, check_id, lost),
        _sluggish_finding(log, check_id, lost),
        _slow_rate_finding(log, check_id, lost),
        _collective_bounce_finding(log, check_id, lost),
    )
    return out + [f for f in more if f is not None]


def _hit_just_before(log: FlightLog, lost: float) -> bool:
    """Whether a hard hit came within OSC_HIT_S before ``lost``."""
    from ..timeline import hard_hits  # late: the timeline and the thrust-loss check read this module

    return any(lost - OSC_HIT_S <= h <= lost for h in hard_hits(log))


def followed_until(log: FlightLog, hit: float) -> bool:
    """Whether the craft was within HIT_LEVEL_DEG of its target up to ``hit``: then the hit turned it, not a motor."""
    t, (roll, des_roll, pitch, des_pitch) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    near = (t >= hit - OSC_HIT_S) & (t < hit)
    off = np.hypot(wrap_180(roll - des_roll), pitch - des_pitch)[near]
    return bool(off.size) and bool(np.nanmax(off) < HIT_LEVEL_DEG)


def thrown_by_hit(log: FlightLog, lost: float) -> bool:
    """Whether a hard hit within OSC_HIT_S before ``lost`` struck a craft that was following its target."""
    from ..timeline import hard_hits  # late, as above

    return any(lost - OSC_HIT_S <= h <= lost and followed_until(log, h) for h in hard_hits(log))


def _other_cause_open(log: FlightLog, lost: float) -> bool:
    """Whether a hit came just before ``lost``, or the log cannot show a failed motor: then no oscillation is to blame."""
    from .thrust_loss import corner_geometry

    unseen = log.meta.vehicle_kind != "heli" and (not log.has("RCOU") or corner_geometry(log) is None)
    return unseen or _hit_just_before(log, lost)


def flew_on_level(log: FlightLog, end: float, hold_s: float = LEVEL_AGAIN_S) -> bool:
    """Whether the vehicle flew on its attitude targets for ``hold_s`` from a second after ``end``."""
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    after = (t > end + 1.0) & (t <= end + 1.0 + hold_s)
    flying = log.flying_mask(t)
    if not after.any() or t[-1] < end + 1.0 + hold_s or flying is None or not flying[after].all():
        return False
    return float(np.maximum(np.abs(wrap_180(r - dr)), np.abs(p - dp))[after].max()) < WARN_DEG


def _yaw_swing_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Copter, heli and QuadPlane hover: the heading swings to and fro around a heading target that stands still."""
    t, (des, yaw) = log.series_many("ATT", ["DesYaw", "Yaw"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 2:
        return None
    flying = flying & ~standing_mask(log, t)
    plane = log.meta.vehicle_kind == "plane"
    flying = flying & ~log.mode_mask(t, {PLANE_QAUTOTUNE if plane else COPTER_AUTOTUNE})
    if plane:
        flying = flying & vtol_motors_on(log, t)
    if lost is not None:
        flying = flying & (t < lost)
    err = np.where(flying, wrap_180(yaw - des), 0.0)
    des = np.degrees(np.unwrap(np.radians(des)))
    out = np.flatnonzero(np.abs(err) > YAW_SWING_MIN_DEG)
    if not out.size:
        return None
    new = (np.diff(np.sign(err[out])) != 0) | (np.diff(t[out]) > YAW_SWING_GAP_S)
    run: list[int] = []
    best: list[int] = []
    for part in np.split(out, np.flatnonzero(new) + 1):
        k = int(part[np.argmax(np.abs(err[part]))])
        if run and (err[k] * err[run[-1]] > 0 or t[k] - t[run[-1]] > YAW_SWING_GAP_S):
            run = []
        run = [*run, k]
        while len(run) > 1 and np.ptp(des[run[0] : k + 1]) > YAW_TARGET_DEG:
            run = run[1:]
        if len(run) > len(best):
            best = run
    if len(best) < YAW_SWINGS:
        return None
    size, (t0, t1) = float(np.median(np.abs(err[best]))), (float(t[best[0]]), float(t[best[-1]]))
    if size < YAW_SWING_DEG or float(np.max(np.abs(err[best]))) > GUST_MAX_DEG:
        return None
    period = 2.0 * (t1 - t0) / (len(best) - 1)
    tr, output = log.series("RATE", "YOut")
    output = output[(tr >= t0) & (tr <= t1)]
    full = output.size > 0 and output.min() <= -YAW_FULL_OUTPUT and output.max() >= YAW_FULL_OUTPUT
    pre = "Q_A_" if plane else "ATC_"
    shown = [
        f"{n} ({log.params[n]:g})" if n in log.params else n
        for n in (
            log.param_name(f"{pre}ACC_Y_MAX", f"{pre}ACCEL_Y_MAX"),
            log.param_name(f"{pre}RAT_YAW_P"),
            log.param_name(f"{pre}ANG_YAW_P"),
        )
    ]
    return make_finding(
        check_id,
        Severity.WARN,
        TONE_TITLE.format("yaw"),
        f"The heading swung {len(best)} times to one side and the other of its target, about {size:.0f} deg each way every "
        f"{period:.1f} s, while the target itself stood still (ATT). The yaw loop overshoots each time it comes back. "
        + (
            "Its output ran to full in both directions (RATE.YOut), so it asks for more turning than the vehicle's yaw "
            "control can give: the yaw gains and the yaw acceleration limit are too high for it."
            if full
            else (
                "Its output never ran to full on both sides (RATE.YOut), so there was yaw control left: the angle gain is too high for how "
                "slowly the rate loop answers."
            )
            if output.size
            else "The yaw output was not logged (RATE.YOut), so whether the vehicle had yaw control left is not known; the angle gain is "
            "the first to lower."
        ),
        recommendation=(
            f"Lower {shown[0]} and {shown[1]} until the heading settles after a turn without swinging back."
            if full
            else f"Lower {shown[2]} until the heading settles without swinging back, then tune {shown[1]}."
        ),
        time_start_s=t0,
        time_end_s=t1,
        message_types=["ATT", "RATE"],
        samples={
            "yaw_swings": float(len(best)),
            "yaw_swing_deg": round(size, 1),
            "yaw_swing_period_s": round(period, 2),
        },
    )


def _lean_target_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Copter: the horizontal velocity loop shakes the lean target faster than any pilot or path moves it."""
    if log.meta.vehicle_kind != "copter":
        return None
    for axis in ("roll", "pitch"):
        t, (des,) = log.series_many("ATT", [f"Des{axis.capitalize()}"])
        flying = log.flying_mask(t)
        if flying is None or t.size < TONE_MIN_SAMPLES:
            return None
        flying = flying & log.mode_mask(t, POSITION_MODES)
        if lost is not None:
            flying = flying & (t < lost)
        run: list[tuple[float, float, float]] = []
        best: list[tuple[float, float, float]] = []
        for start in np.arange(t[0], t[-1] - TONE_WIN_S, TONE_WIN_S / 2):
            win = slice(*np.searchsorted(t, [start, start + TONE_WIN_S]))
            tone = _tone(t[win], des[win]) if flying[win].all() else None
            hit = tone is not None and tone[0] >= LEAN_TARGET_MIN_HZ and tone[1] >= LEAN_TARGET_DEG
            run = [*run, (float(start), tone[0], tone[1])] if tone and hit and tone[2] >= TONE_SHARE else []
            best = max(best, run, key=len)
        if len(best) < LEAN_TARGET_WINDOWS:
            continue
        start, hz, size = max(best, key=lambda r: r[2])
        terms = {pid: _term_sizes(log, pid, start, hz) for pid in ("PIDN", "PIDE")}
        pid = max(terms, key=lambda k: sum(terms[k].values()))
        lead = _lead_term(terms[pid])
        prefix = "PSC_NE_VEL_" if "PSC_NE_VEL_P" in log.params else "PSC_VELXY_"
        shown = {
            k: f"{prefix}{k}" + (f" ({log.params[prefix + k]:.3g})" if prefix + k in log.params else "")
            for k in "PID"
        }
        return make_finding(
            check_id,
            Severity.WARN,
            VELOCITY_TITLE,
            f"In a mode that holds the position the {axis} target itself swung at {hz:.1f} Hz, {size:.1f} deg rms (ATT.Des"
            f"{axis.capitalize()}), and the craft followed. Neither a pilot nor a path moves the lean target that fast: the "
            "horizontal velocity controller does, so the attitude tune is not what oscillates."
            + (f" Most of it is that controller's {lead} term ({pid}.{lead})." if lead else "")
            + _flow_note(log, [b[0] for b in best]),
            recommendation=(
                f"Halve {shown[lead]}" if lead else f"Halve {shown['D']} first, then {shown['P']}"
            )
            + " until Loiter is quiet, and leave the attitude gains alone. If it stays, check the GPS and vibration levels: noise "
            "in the velocity estimate reaches the motors the same way.",
            time_start_s=best[0][0],
            time_end_s=best[-1][0] + TONE_WIN_S,
            message_types=["ATT", *([pid] if terms[pid] else [])],
            samples={
                "lean_target_rms_deg": round(size, 2),
                "lean_target_hz": round(hz, 2),
                **{f"velocity_{k.lower()}_term_rms": round(v, 3) for k, v in terms[pid].items()},
            },
        )
    return None


def _flow_note(log: FlightLog, times: list[float]) -> str:
    """What to add when the EKF took its speed from optical flow at most of ``times``."""
    from .limits import _on_optical_flow

    if 2 * sum(_on_optical_flow(log, at) for at in times) <= len(times):
        return ""
    return (
        " The EKF took its speed from optical flow at that time. A flow sensor with the wrong scale, or one too high over the ground, turns "
        "every lean into a false speed, and that drives the same swing. Calibrate it first (FLOW_FXSCALER, FLOW_FYSCALER), or fly on GPS "
        "and compare."
    )


def _position_swing_finding(log: FlightLog, check_id: str) -> Finding | None:
    """Copter: the lean a position mode asks for goes to one side and the other, further each time (GROW_*)."""
    if log.meta.vehicle_kind != "copter":
        return None
    best: tuple[str, float, list[tuple[float, float]]] | None = None
    for axis in ("roll", "pitch"):
        t, (des, act) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
        flying = log.flying_mask(t)
        if flying is None or t.size < 2:
            return None
        held = flying & (np.abs(act - des) <= WARN_DEG) & log.mode_mask(t, HOLD_MODES)
        ts, stick, _ = _stick(log, axis)
        pushed = np.abs(np.interp(t, ts, stick)) if ts.size else np.zeros(t.size)
        run: list[
            tuple[float, float]
        ] = []  # (s, how far the target went across from the last side to this one)
        last, begun, first = None, 0.0, 0.0
        sides = np.flatnonzero((np.diff(des >= 0) != 0) | (np.diff(t) > VEL_GAP_S)) + 1
        for i in np.split(np.arange(t.size), sides):
            top = i[int(np.argmax(np.abs(des[i])))]
            span = float(t[i[-1]] - begun)
            begun = float(t[i[-1]])
            if not held[i].all() or span > GROW_HALF_S or np.max(pushed[i]) > GROW_STICK or last is None:
                run, last = [], top if held[i].all() else None
                continue
            across = float(abs(des[top] - des[last]))
            if across < GROW_MIN_DEG or (run and across < run[-1][1]):
                run = []
            if across >= GROW_MIN_DEG:
                first = first if run else float(t[last])
                run.append((float(t[top]), across))
            last = top
            if len(run) >= GROW_SWINGS and across >= max(GROW_END_DEG, GROW_BY * run[0][1]):
                if best is None or across > best[2][-1][1]:
                    best = axis, first, list(run)
    if best is None:
        return None
    axis, t0, run = best
    t1 = run[-1][0]
    t, (des, act) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
    during = (t >= t0) & (t <= t1 + GROW_HALF_S)
    over = float(np.ptp(act[during]) / max(np.ptp(des[during]), 1.0))
    hz = len(run) / (2.0 * (t1 - t0))
    names = [log.param_name(*(pre + g for pre in ("PSC_NE_VEL_", "PSC_VELXY_", "VEL_XY_"))) for g in "PID"]
    shown = ", ".join(f"{n} ({log.params[n]:.3g})" for n in names if n in log.params)
    from .limits import source_set

    used = source_set(log, t0)
    tg, (fix,) = log.series_many("GPS", ["Status"])
    lately = fix[(tg >= t0 - 5.0) & (tg <= t1)]
    # Forum log 145616_1: the third source set, all zero, with no satellite fix.
    blind = (
        log.params.get("AHRS_EKF_TYPE", 3) == 3
        and log.params.get(f"EK3_SRC{used}_VELXY") == 0
        and not (lately.size and lately.max() >= FIX_3D)
    )
    mode = next(m for m in HOLD_MODES if log.mode_mask(np.array([t0]), {m})[0])
    return make_finding(
        check_id,
        Severity.WARN,
        f"Position hold swings up in {axis}: each correction larger than the last",
        f"From t={t0:.1f}s on, in {mode_name(mode, 'copter')}, the {axis} target went to one side and the other at about {hz:.1f} Hz, "
        f"further each time: {', '.join(f'{a:.0f}' for _, a in run)} deg across (ATT.Des{axis.capitalize()}), with the stick "
        "near its middle. The position controller itself asked for that, so it was overcorrecting: by the time the craft had "
        "leaned, its speed had already changed, and the next correction came out larger. "
        f"The craft leaned {over:.0%} of what was asked, from side to side."
        + (
            f" The EKF had no sensor to take the horizontal speed from: EK3_SRC{used}_VELXY is 0 and the GPS had no 3D fix. So the speed "
            "it steered by was carried on from the accelerometers alone, and is the first suspect."
            if blind
            else _flow_note(log, [t0])
        ),
        recommendation="If it happens again, leave the position mode at once: in Stabilize or AltHold this loop does not run. "
        + (
            f"Set EK3_SRC{used}_VELXY to a sensor that this craft has (3 GPS, 5 optical flow, 6 external navigation), or choose a source set that "
            "has one, before you use such a mode again. "
            if blind
            else ""
            if 0.85 <= over <= 1.15
            else "Tune roll and pitch first (rate gains, angle P and their filters), because a craft that answers late or overshoots makes this loop unstable. "
        )
        + (
            f"{'Then halve' if blind or not 0.85 <= over <= 1.15 else 'Halve'} the horizontal velocity gains, {shown}, and try again in Loiter."
            if shown
            else ""
        ),
        time_start_s=t0,
        time_end_s=t1,
        message_types=["ATT", "MODE", *(["RCIN"] if log.has("RCIN") else [])],
        samples={
            "first_swing_deg": round(run[0][1], 1),
            "last_swing_deg": round(run[-1][1], 1),
            "swing_hz": round(hz, 2),
            "lean_of_target": round(over, 2),
        },
    )


def _term_sizes(
    log: FlightLog, pid: str, start: float, hz: float, win_s: float = TONE_WIN_S
) -> dict[str, float]:
    """Rms at ``hz`` of a PID message's P, I and D terms in the window from ``start``."""
    sizes: dict[str, float] = {}
    for term in ("P", "I", "D"):
        t, v = log.series(pid, term)
        part = slice(*np.searchsorted(t, [start, start + win_s]))
        t, v = t[part], v[part]
        # A PID message logged more slowly than the oscillation shows it at a lower frequency, at the same size.
        folded = t.size > 1 and float(np.median(np.diff(t))) * hz > 0.4
        tone = _tone(t, v, None if folded else hz)
        if tone is not None:
            sizes[term] = tone[1]
    return sizes if any(sizes.values()) else {}


def _lead_term(sizes: dict[str, float]) -> str | None:
    """The term TONE_TERM_LEAD times larger than each of the others, if all three are logged."""
    rank = sorted(sizes, key=lambda k: -sizes[k])
    return rank[0] if len(rank) == 3 and sizes[rank[0]] > TONE_TERM_LEAD * sizes[rank[1]] else None


def _tone(
    t: np.ndarray, v: np.ndarray, hz: float | None = None, floor: float = 0.0
) -> tuple[float, float, float] | None:
    """(frequency, rms of that oscillation, its share of the variance) of the strongest one, or of the one at ``hz``.

    What is slower than ``floor`` Hz (turns, climbs) does not count.
    """
    if t.size < TONE_MIN_SAMPLES or not np.isfinite(v).all():
        return None
    step = float(np.median(np.diff(t)))
    if step <= 0 or float(np.max(np.diff(t))) > max(10 * step, TONE_GAP_S):
        return None
    grid = np.arange(t[0], t[-1], step)
    x = np.interp(grid, t, v)
    x = x - np.polyval(np.polyfit(grid - grid[0], x, 1), grid - grid[0])
    window = np.hanning(x.size)
    power = np.abs(np.fft.rfft(x * window)) ** 2 * 2.0 / (float(np.sum(window**2)) * x.size)
    freq = np.fft.rfftfreq(x.size, step)
    power = np.where(freq >= floor, power, 0.0)
    total = float(power.sum())
    if hz is None:
        if total <= 0:
            return None
        hz = float(freq[np.argmax(np.where(freq >= TONE_MIN_HZ / 2, power, 0.0))])
    near = np.abs(freq - hz) <= max(TONE_BAND_MIN_HZ, TONE_BAND * hz)
    part = float(power[near].sum())
    return hz, math.sqrt(part), part / total if total > 0 else 0.0


def _tone_finding(log: FlightLog, check_id: str, axis: str, lost: float | None) -> Finding | None:
    """One axis whose rate loop oscillates by itself (TONE_*), in the multicopter or the fixed-wing controller."""
    letter, name = axis[0].upper(), {"roll": "RLL", "pitch": "PIT", "yaw": "YAW"}[axis]
    plane = log.meta.vehicle_kind == "plane"
    rates = ("RATE", f"{letter}Des", letter, "PIQ" if plane else "PID", "Q_A_RAT_" if plane else "ATC_RAT_")
    sources = [(*rates, False, False), (*rates, True, False)]
    if axis == "yaw":
        sources.append((*rates, False, True))
    elif plane:
        sources.append((f"PID{letter}", "Tar", "Act", "PID", "", False, False))
    angle_p = log.param(f"{rates[4].replace('RAT_', 'ANG_')}{name}_P") or ANGLE_P_DEFAULT
    ta, (des, act) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
    if ta.size < 2:
        return None
    if axis == "yaw":
        des = np.degrees(np.unwrap(np.radians(des)))
    error = np.abs(wrap_180(act - des))
    swept = log.times("SIDD")  # system identification shakes the craft on purpose
    for message, want, got, pid, gains, hop, echo in sources:
        wing = message != "RATE"
        terms = ("P", "I", "D", "FF")
        if wing:
            t, (target, rate, *parts) = log.series_many(message, [want, got, *terms])
            out = (
                np.sum(np.nan_to_num(np.array(parts)), axis=0) / FW_FULL_DEFLECTION if parts else np.array([])
            )
        else:
            t, (target, rate, out) = log.series_many(message, [want, got, f"{letter}Out"])
        flying = log.flying_mask(t)
        if t.size < TONE_MIN_SAMPLES or flying is None:
            continue
        if plane:
            lift = vtol_motors_on(log, t)
            flying = flying & (~lift & ~log.mode_mask(t, PLANE_NO_TARGET_MODES) if wing else lift)
        else:
            flying = flying & ~log.mode_mask(t, {COPTER_SYSTEMID})
        flying = flying & ~_twitched(log, t)
        if lost is not None:
            flying = flying & (t < lost)
        slowest, least, effort = (
            (WING_MIN_HZ, WING_SHARE, WING_OUTPUT)
            if wing
            else (ECHO_YAW_HZ, TONE_SHARE, ECHO_YAW_OUTPUT)
            if echo
            else (TONE_MIN_HZ, TONE_SHARE, TONE_OUTPUT_YAW if axis == "yaw" else TONE_OUTPUT)
        )
        fast = ECHO_YAW_DPS if echo else TONE_RATE_DPS
        run: list[tuple[float, float, float, float, float]] = []
        best: list[tuple[float, float, float, float, float]] = []
        if hop and float(np.minimum(np.diff(t), TONE_STEP_S)[flying[1:]].sum()) >= TONE_HOP_S:
            continue
        for start in np.arange(t[0], t[-1] - TONE_WIN_S, TONE_STEP_S if hop else TONE_WIN_S):
            win = slice(*np.searchsorted(t, [start, start + TONE_WIN_S]))
            free = flying[win].all() and not ((swept >= start) & (swept < start + TONE_WIN_S)).any()
            tone = _tone(t[win], rate[win], floor=slowest if wing else 0.0) if free else None
            hit = tone is not None and tone[0] >= slowest and tone[1] >= fast and tone[2] >= least
            if tone is not None and hit:
                hz, size, share = tone
                held = slice(*np.searchsorted(ta, [start, start + TONE_WIN_S]))
                asked, moved, drive = (
                    _tone(t[win], target[win], hz),
                    _tone(ta[held], des[held], hz),
                    _tone(t[win], out[win], hz),
                )
                own = ECHO_MARGIN * angle_p / (2 * math.pi * hz) if echo else 0.0
                hit = (
                    asked is not None
                    and moved is not None
                    and drive is not None
                    and asked[1] <= max(TONE_TARGET_SHARE, own) * size
                    and (wing or moved[1] * 2 * math.pi * hz <= TONE_TARGET_SHARE * size)
                    and drive[1] >= (TONE_HOP_OUTPUT if hop else effort)
                    and (wing or float(np.max(error[held])) < LEAN_CRIT_DEG)
                )
                if hit and drive is not None:
                    run = [*run, (float(start), hz, size, share, drive[1])]
            if not hit and not wing:
                run = []
            if run and _tone_rank(run) > _tone_rank(best):
                best = run
        enough = WING_WINDOWS if wing else TONE_HOP_WINDOWS if hop else ECHO_YAW_WINDOWS if echo else 0
        if not _tone_rank(best)[0] or len(best) < enough:
            continue
        peak = max(best, key=lambda r: r[2])
        prefix = {"roll": "RLL_RATE_", "pitch": "PTCH_RATE_"}[axis] if wing else f"{gains}{name}_"
        old = {"roll": "RLL2SRV_", "pitch": "PTCH2SRV_"}.get(axis, "")
        if wing and f"{prefix}P" not in log.params and f"{old}P" in log.params:
            prefix = old  # up to Plane 4.0
        return _tone_report(log, check_id, axis, best, peak, f"{pid}{letter}", prefix, t, echo=echo)
    return _burst_finding(log, check_id, axis, lost)


def _burst_finding(log: FlightLog, check_id: str, axis: str, lost: float | None) -> Finding | None:
    """A roll or pitch rate that shook hard at one frequency for seconds (BURST_*), read from the fastest record.

    Copter, heli, and a QuadPlane while its lift motors run.
    """
    from .vibration import primary_imu  # late: that check reads this module

    plane = log.meta.vehicle_kind == "plane"
    if log.meta.vehicle_kind not in ("copter", "heli", "plane") or axis == "yaw":
        return None
    letter, name = axis[0].upper(), {"roll": "RLL", "pitch": "PIT"}[axis]
    tr, (target, logged_rate, out) = log.series_many("RATE", [f"{letter}Des", letter, f"{letter}Out"])
    ta, (des, act) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
    t, rate = log.series(
        "IMU", {"roll": "GyrX", "pitch": "GyrY"}[axis], primary_imu(log, log.instances("IMU"))
    )
    if min(tr.size, ta.size, t.size) < TONE_MIN_SAMPLES or np.median(np.diff(tr)) <= 0:
        return None
    rate, source = np.degrees(rate), "IMU"
    # A tailsitter's RATE is in the axes of the hover, its IMU in those of the airframe (quadplane.cpp, ArduPlane-4.5.7).
    tailsitter = log.is_tailsitter
    if (plane and tailsitter) or np.median(np.diff(tr)) <= np.median(np.diff(t)):
        t, rate, source = tr, logged_rate, "RATE"
    flying = log.flying_mask(t)
    if flying is None:
        return None
    if plane:  # in a VTOL mode with the throttle stick down too: the lift motors still level it
        judged = vtol_motors_on(log, t) | log.mode_mask(t, PLANE_Q_MODES)
    else:
        judged = ~log.mode_mask(t, {COPTER_SYSTEMID})
    flying = flying & judged & (t < (np.inf if lost is None else lost))
    swept = log.times("SIDD")
    error = np.abs(act - des)
    drawn_hz = 0.5 / float(
        np.median(np.diff(tr))
    )  # a faster swing of the output can fold down to nothing in RATE
    run: list[tuple[float, float, float, float, float]] = []
    if not flying.any():
        return None
    for start in np.arange(t[0], t[flying][-1] - BURST_WIN_S, TONE_STEP_S):
        win, held, control = (slice(*np.searchsorted(x, [start, start + BURST_WIN_S])) for x in (t, ta, tr))
        free = (
            win.stop > win.start
            and flying[win].all()
            and not ((swept >= start) & (swept < start + BURST_WIN_S)).any()
        )
        # The whole motion bounds that of one frequency: skip the calm windows before the transform.
        shook = free and float(np.std(rate[win])) >= TONE_BURST_DPS
        tone = _tone(t[win], rate[win], floor=TONE_MIN_HZ) if shook else None
        if (
            tone is not None
            and tone[0] >= BURST_MIN_HZ
            and tone[1] >= TONE_BURST_DPS
            and tone[2] >= BURST_SHARE
            and tr[control].size > 1
            and float(np.std(target[control])) <= TONE_TARGET_SHARE * tone[1]
            and (float(np.std(out[control])) >= TONE_OUTPUT or tone[0] >= drawn_hz)
            and float(np.max(error[held], initial=0.0)) < LEAN_CRIT_DEG
        ):
            run.append((float(start), *tone, float(np.std(out[control]))))
    if not run:
        return None
    peak = max(run, key=lambda r: r[2])
    pid, gains = ("PIQ", "Q_A_RAT_") if plane else ("PID", "ATC_RAT_")
    return _tone_report(
        log, check_id, axis, run, peak, f"{pid}{letter}", f"{gains}{name}_", t, BURST_WIN_S, source
    )


def _pair_windows(log: FlightLog, lost: float | None) -> list[tuple[float, float, float, float, float]]:
    """(start, roll Hz, pitch Hz, roll and pitch rate in deg/s rms) where both swing at one frequency nobody asked for (PAIR_*)."""
    t, (des_roll, roll, des_pitch, pitch) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or t.size < TONE_MIN_SAMPLES:
        return []
    flying = flying & ~_twitched(log, t) & ~log.mode_mask(t, COPTER_STUNT_MODES | {COPTER_SYSTEMID})
    if lost is not None:
        flying &= t < lost
    out = []
    for start in np.arange(t[0], t[-1] - TONE_WIN_S, TONE_STEP_S):
        win = slice(*np.searchsorted(t, [start, start + TONE_WIN_S]))
        if not flying[win].all():
            continue
        found = []
        for target, angle in ((des_roll[win], roll[win]), (des_pitch[win], pitch[win])):
            tone = _tone(t[win], angle, floor=TONE_MIN_HZ / 2)
            if tone is None or tone[0] < PAIR_HZ or tone[2] < TONE_SHARE:
                break
            hz, size, _ = tone
            asked, rate = _tone(t[win], target, hz), 2 * math.pi * hz * size
            if asked is None or asked[1] > PAIR_TARGET_SHARE * size or rate < PAIR_RATE_DPS:
                break
            if float(np.max(np.abs(angle - target))) >= LEAN_CRIT_DEG:
                break
            found.append((hz, rate))
        if len(found) == 2 and abs(found[0][0] - found[1][0]) <= TONE_BAND_MIN_HZ:
            out.append((float(start), found[0][0], found[1][0], found[0][1], found[1][1]))
    return out


def _pair_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Copter, heli: roll and pitch swing together at one frequency for some seconds, while their targets do not (PAIR_*)."""
    if log.meta.vehicle_kind not in LEAN_KINDS:
        return None
    windows = _pair_windows(log, lost)
    if len(windows) < PAIR_WINDOWS:
        return None
    start, roll_hz, _, roll, pitch = max(windows, key=lambda w: min(w[3:]))
    heli = log.meta.vehicle_kind == "heli"
    names = [log.param_name(f"ATC_RAT_{a}_{g}") for a in ("RLL", "PIT") for g in "PID"]
    gains = ", ".join(f"{n} {log.params[n]:.3g}" for n in names if n in log.params)
    logged = 1.0 / float(np.median(np.diff(log.times("ATT"))))
    return make_finding(
        check_id,
        Severity.WARN,
        PAIR_TITLE,
        f"From t={start:.0f}s to t={start + TONE_WIN_S:.0f}s, at its worst, roll and pitch both swung back and forth about {roll_hz:.1f} times a "
        f"second{' or faster' if logged < TONE_TRUE_HZ else ''} (ATT, logged {logged:.0f} times a second), {roll:.0f} and {pitch:.0f} deg/s rms, while neither target asked for it. A pilot or "
        "a gust moves the two axes differently; one frequency on both is the attitude control swinging by itself, or a loose or "
        "flexing part that feeds back into it."
        + (" A rotor out of balance or track can look like this too." if heli else "")
        + (f" The rate gains are {gains}." if gains else ""),
        recommendation="Before the next flight check for a loose battery, "
        + ("mount or linkage, and the blade tracking and balance" if heli else "arm, mount or propeller")
        + ". If all is in order, lower the P, I and D rate gains of roll and pitch by a quarter and fly a short hover. If the swing gets worse, the rate loop is too slow for the "
        f"angle loop around it: put them back and lower {log.param_name('ATC_ANG_RLL_P')} and {log.param_name('ATC_ANG_PIT_P')} instead.",
        time_start_s=start,
        time_end_s=start + TONE_WIN_S,
        message_types=["ATT"],
        samples={
            "osc_hz": round(roll_hz, 2),
            "roll_rate_rms_dps": round(roll, 1),
            "pitch_rate_rms_dps": round(pitch, 1),
        },
    )


def _wing_sway_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Plane: roll or pitch swings around an attitude target that stands still, for most of the flight on the wing (SWAY_*)."""
    if log.meta.vehicle_kind != "plane":
        return None
    t, (des_roll, roll, des_pitch, pitch) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or t.size < TONE_MIN_SAMPLES:
        return None
    flying = flying & ~vtol_motors_on(log, t)
    flying &= ~log.mode_mask(t, PLANE_NO_TARGET_MODES | PLANE_Q_MODES | {PLANE_AUTOTUNE})
    if lost is not None:
        flying &= t < lost
    wins = [
        slice(*np.searchsorted(t, [start, start + TONE_WIN_S]))
        for start in np.arange(t[0], t[-1] - TONE_WIN_S, SWAY_STEP_S)
    ]
    wins = [w for w in wins if w.stop - w.start >= TONE_MIN_SAMPLES and flying[w].all()]
    if len(wins) < SWAY_WINDOWS:
        return None
    best: tuple[float, str, list[tuple[float, float, float, float]]] = (SWAY_PART, "", [])
    for axis, target, angle in (("roll", des_roll, roll), ("pitch", des_pitch, pitch)):
        found = []
        for win in wins:
            tone = _tone(t[win], angle[win], floor=SWAY_FLOOR_HZ)
            if tone is None or tone[0] < SWAY_MIN_HZ or tone[1] < SWAY_DEG or tone[2] < SWAY_SHARE:
                continue
            asked = _tone(t[win], target[win], tone[0])
            if asked is not None and asked[1] <= TONE_TARGET_SHARE * tone[1]:
                found.append((float(t[win][0]), tone[0], tone[1], asked[1]))
        if len(found) > best[0] * len(wins):
            best = (len(found) / len(wins), axis, found)
    part, axis, found = best
    if not found:
        return None
    hz, size, asked_deg = (float(np.median([f[i] for f in found])) for i in (1, 2, 3))
    new, old = {"roll": ("RLL", "RLL2SRV_"), "pitch": ("PTCH", "PTCH2SRV_")}[axis]
    prefix = f"{new}_RATE_" if f"{new}_RATE_P" in log.params else old
    gains = [f"{prefix}{g}" for g in ("P", "I", "D", "FF") if f"{prefix}{g}" in log.params]
    tconst = f"{old}TCONST"
    listed = ", ".join(f"{n} {log.params[n]:.3g}" for n in [*gains, tconst] if n in log.params)
    return make_finding(
        check_id,
        Severity.WARN,
        TONE_TITLE.format(axis),
        f"In {part:.0%} of the flight on the wing the {axis} angle swung back and forth about {hz:.1f} times a second around a target "
        f"that stood nearly still: {size:.1f} deg rms against {asked_deg:.1f} deg in the target (ATT, medians), up to "
        f"{max(f[2] for f in found):.1f} deg. Gusts come and go; a swing that lasts most of a flight is the {axis} loop swinging by "
        "itself, or play in the surface or its linkage." + (f" The gains are {listed}." if listed else ""),
        recommendation="Before the next flight check the control surfaces, horns and linkages for play. Then raise "
        f"{tconst}, which makes the angle loop ask for less rate, and if the swing stays halve "
        f"{prefix}P, {prefix}I and {prefix}D. Compare {axis} and its target in ATT after each step.",
        time_start_s=found[0][0],
        time_end_s=found[-1][0] + TONE_WIN_S,
        message_types=["ATT"],
        samples={
            f"{axis}_osc_hz": round(hz, 2),
            f"{axis}_osc_deg_rms": round(size, 2),
            f"{axis}_target_deg_rms": round(asked_deg, 2),
            f"{axis}_osc_flight_share": round(part, 2),
        },
    )


def _heli_jump_finding(log: FlightLog, check_id: str, axis: str, lost: float | None) -> Finding | None:
    """Helicopter: a body rate that jumps to and fro through the whole flight, far more than its target (HELI_JUMP_*)."""
    if log.meta.vehicle_kind != "heli":
        return None
    letter = axis[0].upper()
    t, (target, rate) = log.series_many("RATE", [f"{letter}Des", letter])
    flying = log.flying_mask(t)
    if flying is None:
        return None
    flying = flying & ~_twitched(log, t) & ~log.mode_mask(t, COPTER_STUNT_MODES | {COPTER_SYSTEMID})
    if lost is not None:
        flying &= t < lost
    t = t[flying]
    jump, asked = _jump_level(t, rate[flying], HELI_JUMP_S), _jump_level(t, target[flying], HELI_JUMP_S)
    if jump is None or asked is None or jump < max(HELI_JUMP_DPS, HELI_JUMP_TARGET * asked):
        return None
    prefix = {"roll": "ATC_RAT_RLL_", "pitch": "ATC_RAT_PIT_", "yaw": "ATC_RAT_YAW_"}[axis]
    prefix = log.param_name(f"{prefix}P").removesuffix("P")  # RATE_ up to Copter 3.3
    gains = [f"{prefix}{g}" for g in "PID" if f"{prefix}{g}" in log.params]
    part = (
        "the tail blades, their bearings and pitch slider, and the tail servo and its linkage"
        if axis == "yaw"
        else "the blade tracking and balance, the head dampers, and the swashplate servos and links"
    )
    return make_finding(
        check_id,
        Severity.WARN,
        TONE_TITLE.format(axis),
        f"Through most of the flight the {axis} rate jumped by {jump:.0f} deg/s (rms) from one {NOISE_STEP_S:g} s to the next, while its "
        f"target jumped by {asked:.0f} deg/s (RATE.{letter}, RATE.{letter}Des). A body this heavy does not turn to and fro that fast "
        "by itself: the rate loop shakes it because its gains are too high, or a worn, loose or unbalanced part does."
        + (f" The gains are {', '.join(f'{n} {log.params[n]:.3g}' for n in gains)}." if gains else ""),
        recommendation=f"Halve {prefix}P, {prefix}I and {prefix}D and hover briefly; repeat until the shaking stops. If lower gains do not change "
        f"it, look at {part}.",
        time_start_s=float(t[0]),
        time_end_s=float(t[-1]),
        message_types=["RATE"],
        samples={f"{axis}_rate_jump_dps": round(jump, 1), f"{axis}_target_jump_dps": round(asked, 1)},
    )


def _tone_rank(run: list[tuple[float, float, float, float, float]]) -> tuple[bool, int, float]:
    """(enough to report, windows, size) of a run of oscillating windows, to compare two of them."""
    enough = len(run) >= TONE_MIN_WINDOWS or any(r[2] >= TONE_BURST_DPS for r in run)
    return enough, len(run), sum(r[2] for r in run)


def _tone_report(
    log: FlightLog,
    check_id: str,
    axis: str,
    run: list[tuple[float, float, float, float, float]],
    peak: tuple[float, float, float, float, float],
    pid: str,
    prefix: str,
    t: np.ndarray,
    win_s: float = TONE_WIN_S,
    source: str = "RATE",
    echo: bool = False,
) -> Finding:
    """The finding for a run of windows (start, Hz, rate rms, share, output rms) with an oscillating rate loop."""
    start, hz, size, share, drive = peak
    sizes = _term_sizes(log, pid, start, hz, win_s)
    wing = "RATE_" in prefix or "2SRV_" in prefix
    lead = _lead_term(sizes)
    if "2SRV_" in prefix and lead == "P":
        lead = None  # there the P term is the feed-forward on the demanded rate
    logged = 1.0 / float(np.median(np.diff(t)))
    # A surface servo does not follow anything that could fold down.
    real = hz if wing or logged >= TONE_TRUE_HZ else _unfolded_hz(log, axis, start, hz, size, logged, win_s)
    pace = (
        f"at about {hz:.1f} Hz"
        if real == hz
        else f"at {hz:.1f} Hz or faster (logged {logged:.0f} times a second, which hides anything over {logged / 2:.0f} Hz)"
        if real is None
        else f"at about {real:.0f} Hz (from how far the angle moved at that rate; logged only {logged:.0f} times a second)"
    )
    # A rotor shakes at up to about 100 Hz, which folds down in a slower record; the angle's swing tells it (_unfolded_hz).
    true_hz = real if logged >= ROTOR_TRUE_HZ or logged < TONE_TRUE_HZ else None
    angle = log.param_name(prefix.replace("RAT_", "ANG_") + "P")
    angle_p = float(log.params.get(angle, ANGLE_P_DEFAULT))
    slow = not wing and lead != "D" and real is not None and real < TONE_SLOW * angle_p
    shown = {
        k: n + (f" ({log.params[n]:.3g})" if n in log.params else "")
        for k in "PID"
        for n in [log.param_name(prefix + k)]
    }
    seconds = win_s + sum(min(b[0] - a[0], win_s) for a, b in itertools.pairwise(run))
    text = (
        f"For about {seconds:.0f} s the {axis} rate swung back and forth {pace}, {size:.0f} deg/s rms at its worst, while "
        + (
            "the rate target did not ask for it"
            if wing
            else "the attitude target stood still and the rate target moved no more than the angle loop makes of such a swing"
            if echo
            else "neither the attitude target nor the rate target asked for it"
        )
        + f"; that one frequency made up {share:.0%} of the {'fast ' if wing else ''}motion. "
        + (
            f"The {axis} rate controller swung along with {drive:.0%} of its full output, so the loop keeps the oscillation going: "
            if drive >= TONE_OUTPUT
            else f"RATE is logged too slowly to show what the {axis} rate controller did meanwhile; most often such a loop shakes by itself: "
        )
        + (
            "it is a slow one, in which the angle loop asks for more than the rate loop can follow in time. A lower rate P "
            "mostly makes that worse."
            if slow
            else "its gains are too high for this airframe, or a loose or flexing part feeds back into it."
        )
    )
    if lead is not None and not slow:
        text += (
            f" Most of that output is the {lead} term ({pid}.{lead}: {sizes[lead]:.2g} rms, all three "
            f"{', '.join(f'{k} {v:.2g}' for k, v in sizes.items())}), so "
            f"{shown[lead]} is the first gain to lower."
        )
    if log.meta.vehicle_kind == "heli":
        text += (
            " A rotor out of balance or track shakes the helicopter too, but at the rotor's own speed (rpm / 60, in Hz) or that "
            "times the number of blades: "
            + (
                f"at this frequency it could be the rotor only at {60 * true_hz:.0f} rpm or less."
                if true_hz is not None
                else "this log was recorded too slowly to tell the two apart by their frequency."
            )
        )
    return make_finding(
        check_id,
        Severity.INFO if wing and size < WING_WARN_DPS else Severity.WARN,
        TONE_TITLE.format(axis),
        text,
        recommendation=(
            f"Halve {angle} ({angle_p:.3g}) and {shown['I']} and fly again, and leave {shown['P']} as it is; "
            + (
                ""
                if sizes
                else f"if that does not help, halve {shown['P']} and {shown['D']} instead (without {pid} in the log it is not known which term leads); "
            )
            if slow
            else f"Halve {shown[lead]} and fly again; "
            if lead is not None and wing
            else f"Halve {shown[lead]} first; if it still oscillates, halve {' and '.join(shown[k] for k in 'PID' if k != lead)} too; "
            if lead is not None
            else f"Halve {shown['P']}, {shown['I']} and {shown['D']}; "
        )
        + "repeat until it stops. "
        + (
            "Log the fast attitude (LOG_BITMASK bit 0) to read the true frequency, and check the blade tracking and balance "
            "if it is the rotor's. "
            if log.meta.vehicle_kind == "heli" and true_hz is None
            else ""
        )
        + (
            "Before the next flight check the control surfaces, horns and linkages for play: a loose surface flutters at any gain."
            if wing
            else "Before the next flight check for a loose battery, arm, mount or linkage. Once it hovers quietly, set up the harmonic "
            "notch filter: both let you keep more gain."
        ),
        time_start_s=run[0][0],
        time_end_s=run[-1][0] + win_s,
        message_types=[pid] if wing else [*dict.fromkeys([source, "RATE", "ATT"]), *([pid] if sizes else [])],
        samples={
            f"{axis}_rate_rms_dps": round(size, 1),
            f"{axis}_osc_hz": round(real or hz, 2),
            f"{axis}_osc_output": round(drive, 3),
            f"{axis}_osc_share": round(share, 2),
            **{f"{axis}_{k.lower()}_term_rms": round(v, 4) for k, v in sizes.items()},
        },
    )


def _unfolded_hz(
    log: FlightLog,
    axis: str,
    start: float,
    hz: float,
    size: float,
    logged: float,
    win_s: float = TONE_WIN_S,
) -> float | None:
    """The true frequency of an oscillation logged too slowly, from its rate and its angle; None when ATT cannot say.

    Folding changes the frequency and not the sizes, and an angle that swings with an rms of A turns at 2 pi f A.
    """
    t, angle = log.series("ATT", axis.capitalize())
    part = slice(*np.searchsorted(t, [start, start + win_s]))
    t, angle = t[part], np.degrees(np.unwrap(np.radians(angle[part])))
    if t.size < 2:
        return None
    pace = 1.0 / float(np.median(np.diff(t)))
    same = abs(logged / pace - 1.0) <= 0.1
    # Logged at another pace, it folds to another frequency: where that is known only if the one seen is the true one.
    at = hz if same else abs(hz - round(hz / pace) * pace)
    swing = _tone(t, angle, at) if at >= min(TONE_MIN_HZ, hz) else None
    if swing is None or swing[1] <= ANGLE_STEP_DEG:
        return None
    true = size / (2 * math.pi * swing[1])
    if not same:
        return hz if abs(true / hz - 1.0) <= FOLD_MATCH else None
    return max(hz, true)


def _jump_level(t: np.ndarray, out: np.ndarray, min_s: float = NOISE_MIN_S) -> float | None:
    """Rms jump of an output from one NOISE_STEP_S to the next, median over its windows (NOISE_*); None if too short."""
    if t.size < 2 or t[-1] <= t[0]:
        return None
    t, out = _every_step(t, out)
    close = np.diff(t) < 3 * NOISE_STEP_S
    jumps, window = np.diff(out)[close] ** 2 / 2, ((t[1:] - t[0]) // NOISE_WINDOW_S)[close]
    full = [w for w in np.unique(window) if np.sum(window == w) >= NOISE_WINDOW_S / NOISE_STEP_S / 2]
    if len(full) * NOISE_WINDOW_S < min_s:
        return None
    return float(np.median([np.sqrt(np.mean(jumps[window == w])) for w in full]))


def _every_step(t: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One sample for each NOISE_STEP_S."""
    keep = np.unique(np.searchsorted(t, np.arange(t[0], t[-1], NOISE_STEP_S)))
    keep = keep[keep < t.size]  # arange can round past its end
    return t[keep], out[keep]


def _short_jump_level(t: np.ndarray, out: np.ndarray) -> float | None:
    """The same jump over a few seconds: from the median jump, so that one step or a take-off does not count."""
    if t.size < 2 or t[-1] <= t[0]:
        return None
    t, out = _every_step(t, out)
    jumps = np.abs(np.diff(out))[np.diff(t) < 3 * NOISE_STEP_S]
    if jumps.size * NOISE_STEP_S < THROTTLE_SHORT_S:
        return None
    return float(np.median(jumps)) / (
        0.6745 * math.sqrt(2.0)
    )  # 0.6745: the median of a normal distribution's size


def _throttle_noise_finding(log: FlightLog, check_id: str) -> Finding | None:
    """Copter: a throttle output that oscillates while the autopilot holds the altitude."""
    if log.meta.vehicle_kind != "copter":
        return None
    t, out = log.series("CTUN", "ThO")
    flying = log.flying_mask(t)
    if flying is None:
        return None
    held = flying & log.mode_mask(t, ALTITUDE_MODES)
    if not held.any():
        return None
    hover, prm = float(np.median(out[held])), log.params
    level = _jump_level(t[held], out[held])
    limit = min(NOISE_WARN, THROTTLE_NOISE_G * hover)
    if level is None:
        level, limit = _short_jump_level(t[held], out[held]), THROTTLE_SHORT_G * hover
    if hover < THROTTLE_CARRYING:
        return None
    start, end, tone = float(t[held][0]), float(t[held][-1]), None
    if level is None or level < limit:
        run = _throttle_tone(t, out, held)
        if not run:
            return None
        tone, level = max(run, key=lambda w: w[2])[1], max(w[2] for w in run)
        logged = 1.0 / float(np.median(np.diff(t)))
        pace = f"at about {tone:.1f} Hz"
        if logged < TONE_TRUE_HZ:
            pace = f"at {tone:.1f} Hz or faster (logged {logged:.0f} times a second, which hides anything over {logged / 2:.0f} Hz)"
        start, end = run[0][0], run[-1][0] + TONE_WIN_S
    *names, unit = vertical_gains(log)
    gain = hover * unit
    shown = " and ".join(f"{n} {prm[n]:g}" if n in prm else n for n in names)
    return make_finding(
        check_id,
        Severity.WARN,
        THROTTLE_NOISE_TITLE,
        (
            f"While the autopilot held the altitude, the throttle output jumped by {level:.0%} of full output (rms) between one "
            f"moment and the next, around a median of {hover:.0%} (CTUN.ThO): jolts of about {min(1.0, level / hover):.1f} g."
            if tone is None
            else f"While the autopilot held the altitude, the throttle output swung steadily {pace} for "
            f"{end - start:.0f} s, by {level:.1%} of full output (rms) at its worst around a median of {hover:.0%} (CTUN.ThO): "
            f"jolts of about {level / hover:.2f} g. A pilot or a gust does not make one steady tone; a control loop does."
        )
        + " All motors follow it together, so the copter "
        "pumps up and down and the motors and ESCs run hot. The vertical acceleration loop is overcorrecting: "
        f"its gains ({shown}) are too high for this thrust-to-weight ratio, or vibration reaches it through the accelerometers.",
        recommendation="Fly in Stabilize until this is fixed. "
        + (
            f"Halve {names[0]} and {names[1]} until it stops; they are already at or below what ArduPilot's initial tuning "
            "flight sets from the hover throttle. "
            if prm.get(names[0], np.inf) <= gain
            else f"ArduPilot's initial tuning flight sets {names[0]} from the hover throttle and {names[1]} to twice that: here "
            f"{gain:.2g} and {2 * gain:.2g}. "
        )
        + "Check the vibration levels too.",
        time_start_s=start,
        time_end_s=end,
        message_types=["CTUN", "MODE"],
        samples={
            "throttle_output_rms": round(level, 3),
            "hover_throttle": round(hover, 3),
            **({"throttle_osc_hz": round(tone, 2)} if tone is not None else {}),
        },
    )


def _hard_lean_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Copter: out of throttle in a hard lean and sinking (HARD_LEAN_*)."""
    if log.meta.vehicle_kind != "copter":
        return None
    t, (out, height, target) = log.series_many("CTUN", ["ThO", "Alt", "DAlt"])
    ta, (roll, des_roll, pitch, des_pitch) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    flying = log.flying_mask(t)
    if flying is None or t.size < TONE_MIN_SAMPLES or ta.size < 2 or np.nanmax(out) > 1.0:
        return None
    lean, aim = (np.interp(t, ta, np.hypot(r, p)) for r, p in ((roll, pitch), (des_roll, des_pitch)))
    off = np.interp(t, ta, np.hypot(wrap_180(roll - des_roll), pitch - des_pitch))
    full = flying & log.mode_mask(t, ALTITUDE_MODES) & (out >= HARD_LEAN_THROTTLE)
    full &= target - height >= HARD_LEAN_UNDER_M
    top = full & (lean >= HARD_LEAN_DEG) & (off < HIT_LEVEL_DEG)
    if lost is not None:
        top &= t < lost - 1.0
    at = np.flatnonzero(top)
    spells = []
    for run in np.split(at, np.flatnonzero(np.diff(t[at]) > HARD_LEAN_GAP_S) + 1) if at.size else []:
        first, last = run[0], run[-1]
        near = (t >= t[first] - 1.0) & (t <= t[last] + 1.0)
        fell = float(height[near][0] - np.nanmin(height[near]))
        around = (t >= t[first] - 1.0) & (t <= t[last] + HARD_LEAN_GAP_S)
        if np.sum(full & around & (lean < HARD_LEAN_DEG)) * float(np.median(np.diff(t))) > HARD_LEAN_LEVEL_S:
            continue
        if t[last] - t[first] >= HARD_LEAN_S and fell >= HARD_LEAN_UNDER_M:
            spells.append((fell, first, last, near))
    if not spells:
        return None
    fell, first, last, near = max(spells, key=lambda s: s[0])
    hover = _hover_output(log)
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    fast = safe_max(speed[(tg >= t[first] - 1.0) & (tg <= t[last] + 1.0)])
    return make_finding(
        check_id,
        Severity.WARN if fell >= HARD_LEAN_FALL_M else Severity.INFO,
        HARD_LEAN_TITLE,
        f"From t={t[first]:.1f}s to t={t[last]:.1f}s the throttle output reached {float(np.nanmax(out[near])):.0%} (CTUN.ThO) and the copter still went down by "
        f"{fell:.1f} m, up to {float(np.nanmax((target - height)[near])):.1f} m under its height target (CTUN.Alt, DAlt). It leaned up to "
        f"{float(np.nanmax(lean[near])):.0f} deg then"
        + (f" at up to {fast:.0f} m/s" if fast else "")
        + f", and its lean target went between {float(np.nanmin(aim[near])):.0f} and {float(np.nanmax(aim[near])):.0f} deg."
        + (f" In the hover it needs {hover:.0%}." if hover else "")
        + " A leaned copter lifts with a part of its thrust only, and at speed the air pushes down on the tilted frame: the motors had "
        "nothing left to hold the height with.",
        recommendation="Fly slower or lean less: lower the speed limit of the mode (LOIT_SPEED in Loiter, WPNAV_SPEED in AUTO) or the lean limit "
        "(ANGLE_MAX) until the throttle stays clear of its limit in the fastest leg. If nobody asked for that lean, find out "
        "what did: a wrong position or heading estimate makes the copter chase its target at full lean.",
        time_start_s=float(t[first]),
        time_end_s=float(t[last]),
        message_types=["CTUN", "ATT"],
        samples={"height_lost_m": round(fell, 1), "lean_deg": round(float(np.nanmax(lean[near])), 1)},
    )


def _height_swing_finding(log: FlightLog, check_id: str) -> Finding | None:
    """Copter: height, height target and rangefinder distance swing together over one spot (HEIGHT_SWING_*)."""
    from .sensors import RFND_GOOD, _rangefinder_readings  # late: that check reads this module

    if log.meta.vehicle_kind != "copter" or not log.has("RFND"):
        return None
    t, (height, target) = log.series_many("CTUN", ["Alt", "DAlt"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 2:
        return None
    held = flying & log.mode_mask(t, ALTITUDE_MODES) & np.isfinite(height) & np.isfinite(target)
    alone = log.mode_mask(t, HEIGHT_NO_STICK_MODES)
    ts, stick = log.series("RCIN", f"C{int(log.params.get('RCMAP_THROTTLE', 3))}")
    tg, (speed, level, fix) = log.series_many(
        "GPS", ["Spd", "Alt", "Status"], min(log.instances("GPS"), default=None)
    )
    tg, speed, level = tg[fix >= 3], speed[fix >= 3], level[fix >= 3]

    def swing(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(v - np.polyval(np.polyfit(x - x[0], v, 1), x - x[0]))

    for _, tr, dist, status in _rangefinder_readings(log):
        hits = []
        for start in np.arange(t[0], t[-1] - HEIGHT_SWING_S, HEIGHT_SWING_STEP_S):
            win = slice(*np.searchsorted(t, [start, start + HEIGHT_SWING_S]))
            seen = (tr >= start) & (tr <= start + HEIGHT_SWING_S)
            x = t[win]
            if x.size < TONE_MIN_SAMPLES or not held[win].all() or np.count_nonzero(seen) < 2:
                continue
            if (status[seen] != RFND_GOOD).any():
                continue
            moved = stick[(ts >= start) & (ts <= start + HEIGHT_SWING_S)]
            if not alone[win].all() and (not moved.size or np.ptp(moved) > HEIGHT_STICK_US):
                continue
            if tg.size > 1 and np.interp(x, tg, speed).max() > HEIGHT_SWING_MS:
                continue
            up, aim, read = swing(x, height[win]), swing(x, target[win]), swing(x, np.interp(x, tr, dist))
            if min(up.std(), aim.std()) < HEIGHT_SWING_M or read.std() < HEIGHT_SWING_M / 2:
                continue
            if tg.size > 1 and swing(x, np.interp(x, tg, level)).std() < HEIGHT_SWING_M / 2:
                continue
            wide = np.abs(aim) > aim.std() / 2
            turns = np.flatnonzero(np.diff(np.sign(aim[wide])))
            if turns.size < HEIGHT_SWINGS or np.corrcoef(up, read)[0, 1] < HEIGHT_SWING_CORR:
                continue
            when = x[wide][turns]
            period = 2 * float(when[-1] - when[0]) / (turns.size - 1)
            hits.append((float(start), float(np.ptp(up)), float(np.ptp(aim)), period))
        if not hits:
            continue
        _, up_m, aim_m, period = max(hits, key=lambda h: h[1])
        return make_finding(
            check_id,
            Severity.WARN,
            HEIGHT_SWING_TITLE,
            f"Over one spot the copter went up and down by up to {up_m:.1f} m about every {period:.0f} s "
            f"(CTUN.Alt), and its height target swung with it by {aim_m:.1f} m (CTUN.DAlt). The rangefinder read the same swing, so the "
            "ground below did not move. Where the firmware holds a distance to the ground, it makes the target from the height and "
            "the rangefinder's distance: a reading that arrives late makes the target run after the copter and keeps the swing going. "
            "Vertical gains that are too high swing the copter too, and in Guided so does a companion computer that moves the target.",
            recommendation="Fly the same hover without the rangefinder in the loop: "
            f"{log.param_name('WP_RFND_USE', 'WPNAV_RFND_USE')} 0 for Auto and Guided, SURFTRAK_MODE 0 for AltHold, Loiter and "
            "PosHold (4.2 or later). If the swing is gone, look for the delay (the sensor's own averaging, its update rate, "
            f"RNGFND_FILT) before you use it again. If it stays, lower {log.param_name('PSC_D_POS_P', 'PSC_POSZ_P')}, the gain from "
            "height error to climb rate.",
            time_start_s=hits[0][0],
            time_end_s=hits[-1][0] + HEIGHT_SWING_S,
            message_types=["CTUN", "RFND"],
            samples={
                "height_swing_m": round(up_m, 2),
                "target_swing_m": round(aim_m, 2),
                "period_s": round(period, 1),
            },
        )
    return None


def _collective_bounce_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Helicopter: the height controller swings the collective up and down (BOUNCE_*)."""
    from .vibration import _collective_swing_finding  # late: that check reads this module

    if log.meta.vehicle_kind != "heli":
        return None
    t, out = log.series("CTUN", "ThO")
    flying = log.flying_mask(t)
    if flying is None:
        return None
    held = flying & log.mode_mask(t, ALTITUDE_MODES) & (t < (np.inf if lost is None else lost))
    hover = float(np.median(out[held])) if held.any() else 0.0
    if hover < THROTTLE_CARRYING:
        return None
    run: list[tuple[float, float, float]] = []
    best = run
    for start in np.arange(t[0], t[held][-1] - BURST_WIN_S, TONE_STEP_S):
        win = slice(*np.searchsorted(t, [start, start + BURST_WIN_S]))
        tone = _tone(t[win], out[win]) if held[win].all() else None
        jolt = float(np.std(np.diff(out[win]))) / math.sqrt(2.0) / hover if tone is not None else 0.0
        hit = tone is not None and tone[0] >= THROTTLE_TONE_HZ and jolt >= BOUNCE_G
        run = [*run, (float(start), tone[0], jolt)] if tone is not None and hit else []
        if len(run) > len(best):
            best = run
    if len(best) < BOUNCE_WINDOWS or _collective_swing_finding(log) is not None:
        return None
    start, end = best[0][0], best[-1][0] + BURST_WIN_S
    during = out[(t >= start) & (t <= end)]
    _, hz, jolt = max(best, key=lambda w: w[2])
    name = log.param_name("PSC_D_ACC_P", "PSC_ACCZ_P", "ACCEL_Z_P")
    since = " from 3.6 on" if name == "ACCEL_Z_P" else ""
    default = HELI_ACCZ_P * (0.1 if name.startswith("PSC_D_") else 1.0)
    gain = log.params.get(name)
    high = gain is not None and gain > default * 1.01
    return make_finding(
        check_id,
        Severity.WARN,
        BOUNCE_TITLE,
        f"From t={start:.0f}s to t={end:.0f}s, in a mode that holds the height, the collective ran up and down between "
        f"{during.min():.2f} and {during.max():.2f} of its travel (CTUN.ThO), {hz:.1f} times a second or faster, around a hover "
        f"collective of {hover:.2f}: jolts of about {jolt:.1f} g. No pilot or gust does that. The vertical acceleration loop "
        "answers what the accelerometer measures, so either its gain is too high or the rotor head shakes the helicopter up "
        "and down."
        + (
            f" {name} is {gain:.3g}, above the {default:.3g} ArduPilot sets for helicopters{since}."
            if high
            else f" {name} is {gain:.3g}, no more than the {default:.3g} ArduPilot sets for helicopters{since}, so look at the rotor head first."
            if gain is not None
            else ""
        ),
        recommendation=(
            f"Set {name} to {default:.3g} or less, and halve it with {name[:-1]}I if the collective still swings. "
            if high
            else ""
        )
        + "Check blade tracking and balance, the head's bearings and dampers, and the collective linkage for play"
        + (
            ", before you fly a mode that holds the height again."
            if high
            else f"; then halve {name} and {name[:-1]}I."
        ),
        time_start_s=start,
        time_end_s=end,
        message_types=["CTUN", "MODE"],
        samples={
            "collective_low": round(float(during.min()), 2),
            "collective_high": round(float(during.max()), 2),
            "collective_jolt_g": round(jolt, 2),
        },
    )


def _throttle_tone(t: np.ndarray, out: np.ndarray, held: np.ndarray) -> list[tuple[float, float, float]]:
    """The longest run of windows (start, Hz, rms) in which the throttle output swings at one frequency (THROTTLE_TONE_*)."""
    run: list[tuple[float, float, float]] = []
    best = run
    for start in np.arange(t[0], t[-1] - TONE_WIN_S, TONE_WIN_S):
        win = slice(*np.searchsorted(t, [start, start + TONE_WIN_S]))
        tone = _tone(t[win], out[win]) if held[win].all() else None
        hit = tone is not None and tone[0] >= THROTTLE_TONE_HZ and tone[2] >= TONE_SHARE
        if tone is not None and hit and tone[1] >= THROTTLE_TONE_G * float(np.median(out[win])):
            run = [*run, (float(start), tone[0], tone[1])]
        else:
            run = []
        if len(run) > len(best):
            best = run
    return best if len(best) >= TONE_MIN_WINDOWS else []


def _output_noise_finding(log: FlightLog, check_id: str) -> Finding | None:
    """A roll or pitch controller output that oscillates through the whole flight (a QuadPlane: on its lift motors)."""
    if log.meta.vehicle_kind == "heli":
        return None  # a helicopter's rate outputs drive the swashplate, not the motors
    plane = log.meta.vehicle_kind == "plane"
    gains, pid = ("Q_A_RAT_", "PIQ") if plane else ("ATC_RAT_", "PID")
    gains = log.param_name(f"{gains}RLL_P").removesuffix("RLL_P")  # RATE_ up to Copter 3.3
    levels: dict[str, float] = {}
    d_led: dict[str, tuple[float, float]] = {}
    span: tuple[float, float] | None = None
    for axis, field in (("roll", "ROut"), ("pitch", "POut")):
        out = _flight_jump(log, "RATE", field)
        if out is None:
            return None
        levels[axis], span = out[0], out[1:]
        d, p = (_flight_jump(log, pid + field[0], term) for term in ("D", "P"))
        if d is not None and p is not None and d[0] >= max(NOISE_WARN, NOISE_D_LEAD * p[0]):
            d_led[axis] = d[0], p[0]
    hover = _hover_output(log) if log.meta.vehicle_kind == "copter" else None
    limit = min(NOISE_WARN, max(NOISE_FLOOR, NOISE_HOVER_SHARE * hover)) if hover is not None else NOISE_WARN
    loud = [axis for axis, level in levels.items() if level >= limit or (plane and axis in d_led)]
    d_led = {axis: v for axis, v in d_led.items() if axis in loud}
    if not loud or span is None:
        return None
    quietest = min(levels[axis] for axis in loud)
    defaults = log.param_defaults(gains)
    rates = [f"{gains}{axis}_{term}" for axis in ("RLL", "PIT") for term in "PID"]
    untuned = all(r in defaults for r in rates) and log.changed_params(gains).keys().isdisjoint(rates)
    d_names = {axis: f"{gains}{'RLL' if axis == 'roll' else 'PIT'}_D" for axis in d_led}
    d_text = "".join(
        f" On {axis} the D term makes the noise: it jumps by {d * 100:.0f}% and the P term by {p * 100:.0f}% "
        f"({pid}{axis[0].upper()}.D and .P), so {d_names[axis]}"
        + (f" ({log.params[d_names[axis]]:.4g})" if d_names[axis] in log.params else "")
        + " is too high."
        for axis, (d, p) in d_led.items()
    )
    return make_finding(
        check_id,
        Severity.WARN,
        f"{NOISE_TITLE} ({' and '.join(loud)})",
        f"Through most of the {'time on the lift motors' if plane else 'flight'} the rate controller's "
        + " and ".join(
            f"{axis} output jumped by {level * 100:.0f}% of full output" for axis, level in levels.items()
        )
        + " (rms) between one moment and the next (RATE.ROut, RATE.POut). A well-tuned "
        + ("craft" if plane else "copter")
        + " stays near 1%. "
        + (
            f"This copter hovers on {hover:.0%} throttle, so the {'smaller' if len(loud) > 1 else 'larger'} jump is {quietest / hover:.0%} of the output that carries it. "
            if hover is not None and quietest < NOISE_WARN
            else ""
        )
        + "The "
        + ("motors, and a tailsitter's elevons," if plane else "motors")
        + " follow every jump, so they and their ESCs run hot and wear, and less output is left to fly with. "
        "Rate gains too high for the frame, motor noise the notch filter does not remove, or a flexing frame cause it."
        + (
            f" The roll and pitch rate gains are still the firmware defaults ({gains}RLL_P {log.params[rates[0]]:.3g}): a starting "
            "point, not a tune for this airframe."
            if untuned
            else ""
        )
        + d_text,
        recommendation=(
            (
                f"Halve {' and '.join(d_names.values())} first. If the output still oscillates in a short hover, halve "
                if d_names
                else "Halve "
            )
            + f"{gains}RLL_P/I/D and {gains}PIT_P/I/D{'' if d_names else ' first, hover briefly,'} and repeat until the output is "
            "quiet. Then "
            + (
                "check that the harmonic notch filter removes the motor noise"
                if log.params.get("INS_HNTCH_ENABLE")
                else "set up the harmonic notch filter from the log of that hover"
            )
            + ", and tune up again. Feel the motors after each short flight: they must not be hot."
        ),
        time_start_s=span[0],
        time_end_s=span[1],
        message_types=["RATE", *(f"{pid}{axis[0].upper()}" for axis in d_led)],
        samples={
            **{f"{axis}_output_rms": round(level, 3) for axis, level in levels.items()},
            **{f"{axis}_d_term_rms": round(d, 3) for axis, (d, _) in d_led.items()},
        },
    )


def _noise_spells_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """A copter's roll or pitch output that oscillates in parts of the flight only (NOISE_SPELL_*)."""
    hover = _hover_output(log) if log.meta.vehicle_kind == "copter" else None
    if hover is None:
        return None
    found: list[tuple[int, str, float, float, float, float, float]] = []
    for axis, letter in (("roll", "R"), ("pitch", "P")):
        t, (target, rate, out) = log.series_many("RATE", [f"{letter}Des", letter, f"{letter}Out"])
        flying = log.flying_mask(t)
        if flying is None or t.size < TONE_MIN_SAMPLES:
            continue
        flying = flying & ~_twitched(log, t) & (t < (np.inf if lost is None else lost - 1.0))
        spells = []
        for start in np.arange(t[0], t[-1] - NOISE_WINDOW_S, NOISE_WINDOW_S):
            win = slice(*np.searchsorted(t, [start, start + NOISE_WINDOW_S]))
            if win.stop <= win.start or not flying[win].all():
                continue
            jump = _jump_level(t[win], out[win], NOISE_WINDOW_S)
            turned, asked = float(np.std(rate[win])), float(np.std(target[win]))
            if (
                jump is not None
                and jump >= NOISE_SPELL_SHARE * hover
                and turned >= 2 * TONE_RATE_DPS
                and asked <= TONE_TARGET_SHARE * turned
            ):
                spells.append((float(start), jump, turned, asked))
        if len(spells) >= NOISE_SPELLS:
            _, jump, turned, asked = max(spells, key=lambda s: s[1])
            found.append(
                (len(spells), axis, jump, turned, asked, spells[0][0], spells[-1][0] + NOISE_WINDOW_S)
            )
    if not found:
        return None
    count, axis, jump, turned, asked, first, last = max(found)
    gains = log.param_name(f"ATC_RAT_{'RLL' if axis == 'roll' else 'PIT'}_P").removesuffix("P")
    return make_finding(
        check_id,
        Severity.WARN,
        f"{NOISE_TITLE} in parts of the flight ({axis})",
        f"For {count * NOISE_WINDOW_S:.0f} s in all between t={first:.0f}s and t={last:.0f}s the {axis} shook without being asked to: it turned at "
        f"{turned:.0f} deg/s rms where its target moved by {asked:.0f} (RATE), and the {axis} output of the rate controller jumped by {jump:.0%} of "
        f"full output from one 0.1 s to the next. The copter hovers on {hover:.0%}, so the motors swing by a large part of what carries it. "
        "The rest of the flight is calm, so the gains fit the hover and are too high for what the copter did then: hard stick inputs, "
        "speed, or more throttle.",
        recommendation=f"Lower {gains}P, I and D by a quarter and fly the same part again; repeat until the shaking is gone. Stronger motors or "
        "larger propellers than the tune was made for need lower gains too.",
        time_start_s=first,
        time_end_s=last,
        message_types=["RATE", "CTUN"],
        samples={
            f"{axis}_output_rms": round(jump, 3),
            f"{axis}_rate_rms": round(turned, 1),
            "hover_throttle": round(hover, 3),
        },
    )


def _tracking_lag(
    log: FlightLog,
    fields: tuple[str, str, str],
    before: float,
    step: float = LAG_STEP_S,
    min_corr: float = LAG_MIN_CORR,
    min_s: float = LAG_MIN_S,
) -> tuple[float, float, float] | None:
    """(lag s, start, end) at which a signal matches its target best in flight before a time, None if it cannot be told.

    ``fields``: (message, target, actual)."""
    t, (want, got) = log.series_many(fields[0], list(fields[1:]))
    flying = log.flying_mask(t)
    if flying is None or (flying := flying & (t < before)).sum() < 2:
        return None
    t, want, got = t[flying], want[flying], got[flying]
    grid = np.arange(t[0], t[-1], step)
    ok = np.diff(t)[np.searchsorted(t[:-1], grid, side="right") - 1] <= LAG_GAP_S
    if ok.sum() * step < min_s:
        return None
    x, y = np.interp(grid, t, want), np.interp(grid, t, got)
    if x[ok].std() < LAG_MIN_SD_DEG or y[ok].std() == 0:
        return None
    corr = []
    for k in range(round(LAG_SCAN_S / step) + 1):
        both = ok[: grid.size - k] & ok[k:]
        corr.append(float(np.corrcoef(x[: grid.size - k][both], y[k:][both])[0, 1]))
    best = int(np.argmax(corr))
    return (best * step, float(t[0]), float(t[-1])) if corr[best] >= min_corr else None


def _slow_rate_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    """Multicopter: the turn rate comes as late as the angle loop acts, on rate gains below the firmware's default.

    With higher gains only a delay the angle loop cannot be stable with (LATE_LOOP_GAIN)."""
    gains = [log.params.get(log.param_name(f"ATC_RAT_{a}_P")) for a in ("RLL", "PIT")]
    if log.meta.vehicle_kind != "copter" or any(not g for g in gains):
        return None
    # A parameter is a float32: the default 0.135 reads 0.1350000054.
    default = rate_defaults(log)["P"]
    low = all(round(g or 0.0, 6) < default for g in gains)
    before = lost if lost is not None else np.inf
    roll, pitch = (
        _tracking_lag(
            log,
            ("RATE", f"{a}Des", a),
            before,
            RATE_LAG_STEP_S,
            RATE_LAG_MIN_CORR,
            LAG_MIN_S if low else LATE_LOOP_MIN_S,
        )
        for a in "RP"
    )
    if roll is None or pitch is None:
        return None
    acts = [1.0 / (log.param(f"ATC_ANG_{a}_P") or ANGLE_P_DEFAULT) for a in ("RLL", "PIT")]
    if any(
        lag[0] < max(RATE_LAG_WARN_S, act) - RATE_LAG_STEP_S / 2
        for lag, act in zip((roll, pitch), acts, strict=True)
    ):
        return None
    names, angles = ([log.param_name(f"ATC_{k}_{a}_P") for a in ("RLL", "PIT")] for k in ("RAT", "ANG"))
    if not low:
        products = [lag[0] / act for lag, act in zip((roll, pitch), acts, strict=True)]
        if min(products) < LATE_LOOP_GAIN:
            return None
        return make_finding(
            check_id,
            Severity.WARN,
            LATE_LOOP_TITLE,
            f"In flight the roll rate follows its target {roll[0]:.2f} s late and the pitch rate {pitch[0]:.2f} s (RATE.RDes and R, PDes "
            f"and P). The angle loop around them ({angles[0]} {1 / acts[0]:.3g}, {angles[1]} {1 / acts[1]:.3g}) corrects an error within "
            f"{min(acts):.2f} s. Its gain times the delay is {products[0]:.1f} in roll and {products[1]:.1f} in pitch, and above "
            f"{LATE_LOOP_GAIN:.1f} such a loop swings by itself: each correction arrives when the copter is already on its way back. "
            f"{names[0]} is {log.params[names[0]]:.3g} and {names[1]} {log.params[names[1]]:.3g}, not both under the firmware's default.",
            recommendation=f"Lower {angles[0]} and {angles[1]} below {1 / max(roll[0], pitch[0]):.1f} for the next low hover, and stay out "
            "of Loiter, RTL and AUTO until it hovers steadily. Then find what is slow: a gyro or rate filter set too low, large "
            "propellers on slow motors or ESCs, weight far from the middle, or a rate D of nearly zero.",
            time_start_s=roll[1],
            time_end_s=roll[2],
            message_types=["RATE", "PARM"],
            samples={"roll_rate_lag_s": round(roll[0], 2), "pitch_rate_lag_s": round(pitch[0], 2)},
        )
    old = names[0].startswith("RATE_")  # up to Copter 3.3
    filters = (
        "RATE_xxx_FILT_HZ is"
        if old
        else "ATC_RAT_xxx_FILT is"
        if "ATC_RAT_RLL_FILT" in log.params
        else "ATC_RAT_xxx_FLTD and _FLTT are"
    )
    return make_finding(
        check_id,
        Severity.WARN,
        SLOW_RATE_TITLE,
        f"In flight the roll rate follows its target {roll[0]:.2f} s late and the pitch rate {pitch[0]:.2f} s (RATE.RDes and R, PDes "
        f"and P). The angle loop around them acts within about {max(acts):.2f} s (1 / {angles[0].replace('RLL', 'xxx')}), and the rate loop has to be "
        "clearly faster than that to damp it. One this slow lets the copter overshoot and swing, and it falls behind its target in "
        f"wind and when it brakes. Both rate gains are under the firmware's default of {default:g}: "
        f"{names[0]} {log.params[names[0]]:.3g}, {names[1]} {log.params[names[1]]:.3g}.",
        recommendation=f"Check first that INS_GYRO_FILTER and {filters} not below the values ArduPilot's tuning "
        f"set-up gives for the propeller size: a lower filter delays the controller. Then raise {names[0]} and {names[1]}, with "
        "I and D in proportion, in small steps in a low hover while the outputs stay quiet, or run AutoTune once it hovers "
        "steadily. If the delay stays, the motors and propellers are too slow for the airframe: lower "
        f"{angles[0]} and {angles[1]} instead.",
        time_start_s=roll[1],
        time_end_s=roll[2],
        message_types=["RATE", "PARM"],
        samples={"roll_rate_lag_s": round(roll[0], 2), "pitch_rate_lag_s": round(pitch[0], 2)},
    )


def _sluggish_finding(log: FlightLog, check_id: str, lost: float | None) -> Finding | None:
    if log.meta.vehicle_kind != "heli" or log.params.get("ATC_RATE_FF_ENAB") == 0:
        return None  # without the feed-forward of the target's own rate the angle loop lags by design
    before = lost if lost is not None else np.inf
    roll, pitch = (_tracking_lag(log, ("ATT", f"Des{axis}", axis), before) for axis in ("Roll", "Pitch"))
    if roll is None or pitch is None or min(roll[0], pitch[0]) < LAG_WARN_S - LAG_STEP_S / 2:
        return None
    ff = [log.param_name(f"ATC_RAT_{a}_FF", f"ATC_RAT_{a}_VFF") for a in ("RLL", "PIT")]  # VFF in 3.4.6
    names = [*ff, *(f"ATC_RAT_{a}_{g}" for g in ("D", "P") for a in ("RLL", "PIT"))]
    known = HELI_RATE_DEFAULTS if ff[0] == "ATC_RAT_RLL_FF" else {}
    gains = [
        f"{n} {v:.3g}{' (the firmware default)' if math.isclose(v, known.get(n[12:], -1.0), rel_tol=1e-5) else ''}"
        for n in names
        if (v := log.params.get(n)) is not None
    ]
    angle_p = log.params.get("ATC_ANG_RLL_P")
    return make_finding(
        check_id,
        Severity.WARN,
        SLUGGISH_TITLE,
        f"In flight the roll follows its target {roll[0]:.2f} s late and the pitch {pitch[0]:.2f} s (ATT.DesRoll and Roll, DesPitch "
        f"and Pitch); helicopters that track well stay at {LAG_HEALTHY_S:.2f} s or less."
        + (
            f" For comparison, the angle loop without any feed-forward would need about {1 / angle_p:.2f} s (1 / ATC_ANG_RLL_P)."
            if angle_p
            else ""
        )
        + (f" The gains are {', '.join(gains)}." if gains else ""),
        recommendation=f"Tune the rate loop in the order of ArduPilot's helicopter guide. First {ff[0]} and {ff[1]}: make "
        "sharp stick inputs in a Stabilize hover, compare RATE.RDes with RATE.R and RATE.PDes with RATE.P, and raise the gain "
        "while the actual rate is the smaller one. Then ATC_RAT_xxx_D and _P, and set ATC_RAT_xxx_I to the FF value. Before that, "
        "check the swashplate linkage for slop and slow servos. Heli AutoTune can do the same.",
        time_start_s=roll[1],
        time_end_s=roll[2],
        message_types=["ATT", "PARM"],
        samples={"roll_lag_s": round(roll[0], 2), "pitch_lag_s": round(pitch[0], 2)},
    )


def _hover_output(log: FlightLog) -> float | None:
    """Copter: the median throttle output in flight, a share of full output; None when it is not logged as one."""
    t, out = log.series("CTUN", "ThO")
    flying = log.flying_mask(t)
    out = out[flying & (out > THROTTLE_CARRYING)] if flying is not None else out[:0]
    hover = float(np.median(out)) if out.size else None
    return hover if hover is not None and hover <= 1.0 else None


def _twitched(log: FlightLog, t: np.ndarray) -> np.ndarray:
    """Where AutoTune shook the craft on purpose: it logs ATDE (ATDH on a helicopter) all through a twitch, not while it levels."""
    out = np.zeros(t.size, dtype=bool)
    for name in ("ATDE", "ATDH"):
        twitch = log.times(name)
        if twitch.size:
            out |= np.searchsorted(twitch, t - TWITCH_GAP_S) < np.searchsorted(
                twitch, t + TWITCH_GAP_S, side="right"
            )
    return out


def _flight_jump(log: FlightLog, message: str, field: str) -> tuple[float, float, float] | None:
    """(_jump_level, start, end) of a rate-controller signal in flight."""
    t, out = log.series(message, field)
    flying = log.flying_mask(t)
    plane = log.meta.vehicle_kind == "plane"
    if flying is not None:
        flying = flying & ~_twitched(log, t)
    if flying is not None and plane:
        flying = flying & vtol_motors_on(log, t)
    if flying is None or int(flying.sum()) < 2:
        return None
    level = _jump_level(t[flying], out[flying])
    return None if level is None else (level, float(t[flying][0]), float(t[flying][-1]))


def oscillation_note(log: FlightLog, t0: float | None) -> tuple[str, dict[str, float], str, str] | None:
    """(text, samples, axis, advice) of the roll or pitch oscillation that ran into a lean finding at ``t0``."""
    if t0 is None or not log.has_all("RATE", "ATT"):
        return None
    best: tuple[str, list[tuple[float, float, float]], float] | None = None
    for axis, field, target in (("roll", "R", "DesRoll"), ("pitch", "P", "DesPitch")):
        swings = _swings(log, field, t0)
        if len(swings) < OSC_MIN_SWINGS:
            continue
        ta, (des, act) = log.series_many("ATT", [target, target[3:]])
        during = (ta >= swings[0][0]) & (ta <= t0)
        moved = float(np.ptp(des[during])) if during.any() else np.inf
        swung = float(np.ptp(act[during])) if during.any() else 0.0
        overshot = len(swings) >= OSC_MIN_SWINGS_MOVING and swung >= OSC_OVERSHOOT * moved
        if (moved < WARN_DEG or overshot) and (best is None or len(swings) > len(best[1])):
            best = (axis, swings, moved)
    if best is None:
        return None
    axis, swings, moved = best
    peaks = [p for _, _, p in swings]
    span = t0 - swings[0][0]
    hz = len(swings) / 2.0 / span if span > 0 else 0.0
    text = (
        f" It began as an uncommanded {axis} oscillation: {len(swings)} {axis}-rate swings in alternating "
        f"directions over {span:.1f} s (about {hz:.1f} Hz), from {peaks[0]:.0f} to {peaks[-1]:.0f} deg/s, "
        f"while the {axis} target moved only {moved:.1f} deg (RATE, ATT). "
    )
    code = "RLL" if axis == "roll" else "PIT"
    rate, angle = log.param_name(f"ATC_RAT_{code}_P"), log.param_name(f"ATC_ANG_{code}_P")
    rate_p, default = log.params.get(rate), rate_defaults(log)["P"]
    angle_p = log.params.get(angle, ANGLE_P_DEFAULT)
    if hz <= angle_p / (2 * math.pi) and rate_p is not None and round(rate_p, 6) < default:
        # The angle loop crosses over at ATC_ANG_P rad/s: a swing that slow is that loop's, undamped by the rate loop.
        text += (
            f"A swing this slow is the angle loop's own ({angle} {angle_p:g} makes it act at about "
            f"{angle_p / (2 * math.pi):.1f} Hz), which the rate loop inside it did not damp: {rate} is {rate_p:g}, "
            f"under the firmware's default of {default:g}. The rate gains look too low for the angle gain, not "
            "too high."
        )
        advice = (
            f"Retune before flying again: low roll and pitch rate gains with a normal angle gain swing like this. Lower "
            f"{log.param_name('ATC_ANG_RLL_P')} and {log.param_name('ATC_ANG_PIT_P')} for the next hover, raise {rate} in small steps in a low hover "
            "(or run AutoTune once it hovers steadily), and leave Loiter, RTL and AUTO until it does. "
        )
    else:
        text += (
            "Swings the target does not ask for that end in a loss of tracking are the controller overcorrecting: rate "
            "gains, filters or acceleration limits too aggressive for this airframe, or a flexible frame feeding back "
            "into the loop."
        )
        stock = _stock_rate_gains(log)
        if stock:
            text += (
                f" Here the roll and pitch rate gains are the firmware's defaults ({stock}): "
                "nobody raised them, so look for a mechanical cause as well (a twisted or loose motor mount, a flexing arm, "
                "propellers that do not match)."
            )
        advice = (
            "Inspect the motor mounts, arms and propellers as well: the gains are the firmware's defaults, which can still be too high "
            "for a large or light frame. "
            if stock
            else ""
        ) + (
            "Retune before flying again: set the gyro filter and acceleration limits for the propeller size "
            "(ArduPilot's tuning set-up), halve the roll and pitch rate P, I and D until it hovers without "
            "oscillating (initial tuning flight), and check the frame for flex. "
        )
    samples = {
        "osc_swings": float(len(swings)),
        "osc_first_dps": round(peaks[0], 1),
        "osc_last_dps": round(peaks[-1], 1),
        "osc_hz": round(hz, 2),
        "osc_target_moved_deg": round(moved, 1),
    }
    return text, samples, axis, advice


def _stock_rate_gains(log: FlightLog) -> str:
    """The roll and pitch rate gains, if all six are the defaults of the copter's firmware (a parameter is a float32)."""
    names = [[log.param_name(f"ATC_RAT_{axis}_{term}") for axis in ("RLL", "PIT")] for term in "PID"]
    now = rate_defaults(log)
    for want in (now, now if "RATE_RLL_P" in log.params else now | {"I": RATE_I_DEFAULT_OLD}):
        if all(
            math.isclose(log.params.get(n, -1.0), value, rel_tol=1e-5)
            for pair, value in zip(names, want.values(), strict=True)
            for n in pair
        ):
            return ", ".join(f"{term} {value:g}" for term, value in want.items())
    return ""


def corner_note(log: FlightLog, t0: float | None) -> tuple[str, dict[str, float], str] | None:
    """One motor at full output, or its opposite at minimum, while the body rotated toward it, before a lean."""
    from .thrust_loss import (
        SPIN_MAX_DEFAULT,
        SPIN_MIN_DEFAULT,
        SPIN_MIN_MARGIN,
        _hold,
        corner_geometry,
        motor_channel,
        motor_prefix,
        not_that_motor,
        on_motor_range,
        opposite_side,
        pwm_range,
        same_side,
        same_side_txt,
    )

    geo = corner_geometry(log)
    if t0 is None or geo is None or not log.has_all("RATE", "RCOU", "ATT"):
        return None
    chans = [motor_channel(log, k + 1) for k in range(len(geo))]
    if not set(chans) <= set(log.fields("RCOU")):
        return None
    ta, aa = log.aligned("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    err = np.hypot(wrap_180(aa["Roll"] - aa["DesRoll"]), aa["Pitch"] - aa["DesPitch"])
    past = np.flatnonzero((ta >= t0 - 3.0) & (ta <= t0 + 1.0) & (err > LEAN_CRIT_DEG))
    onset = float(ta[past[0]]) if past.size else t0
    t, cols = log.aligned("RCOU", chans)
    win = (t >= onset - CORNER_LOOKBACK_S) & (t <= onset + CORNER_AFTER_S)
    if win.sum() < 2:
        return None
    t, cols = t[win], {c: v[win] for c, v in cols.items()}
    pmin, pmax = pwm_range(log)
    out = np.vstack([(on_motor_range(log, c, cols[c]) - pmin) / (pmax - pmin) for c in chans])
    spin_max = float(log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT))
    spin_min = float(log.params.get(motor_prefix(log) + "SPIN_MIN", SPIN_MIN_DEFAULT))
    tr, rr = log.aligned("RATE", ["R", "RDes", "P", "PDes"])
    r, rd, p, pd = (_hold(tr, rr[k], t) for k in ("R", "RDes", "P", "PDes"))
    flying = log.flying_mask(t)
    step = float(np.median(np.diff(t)))
    hits: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(len(geo)):
        group = same_side(geo, k)
        opp = opposite_side(geo, k)
        if group[0] != k or not opp:
            continue
        d = np.array(geo[k], dtype=float) / float(np.hypot(*geo[k]))
        demand, turn = rd * d[0] + pd * d[1], r * d[0] + p * d[1]
        high, low = out[group].max(axis=0), out[opp].max(axis=0)
        with np.errstate(invalid="ignore"):
            mask = (
                ((high >= spin_max - CORNER_FULL_MARGIN) | (low <= spin_min + SPIN_MIN_MARGIN))
                & (high - low >= CORNER_LEAD)
                & (demand >= CORNER_RATE_DPS)
                & (turn <= -CORNER_RATE_DPS)
            )
        if flying is not None:
            mask &= flying
        if mask.sum() * step < CORNER_MIN_S:
            continue
        at = np.flatnonzero(mask)
        speeds = -turn[at[0] : at[-1] + 1]
        # A correction that had the turn down to half its speed worked: a hit or a gust turned the craft, not that motor.
        if (speeds >= CORNER_SLOWED * np.maximum.accumulate(speeds)).all():
            hits.append((k, mask, demand, turn))
    if len(hits) != 1:
        return None  # none, or the pattern moves between corners (an oscillation, a tumble)
    k, mask, demand, turn = hits[0]
    first = float(t[mask][0])
    tf = log.times("ATT")
    before = log.flying_mask(tf[(tf >= first - CORNER_FLYING_S) & (tf < first)])
    if before is None or before.size == 0 or tf[0] > first - CORNER_FLYING_S or not bool(before.all()):
        return None
    if not_that_motor(log, first, chans[k]):
        return None
    name = same_side_txt(geo, k)
    opp_txt = "/".join(str(j + 1) for j in opposite_side(geo, k))
    held = float(mask.sum() * step)
    peak = float(np.max(out[same_side(geo, k)][:, mask]))
    text = (
        f" It began at motor {name}'s corner: from {first:.1f} s motor {name} ({chans[k]}) was driven up to "
        f"{peak * 100:.0f}% output and motor {opp_txt} far below it, a strong correction, yet for {held:.1f} s the body kept turning "
        f"toward motor {name} at up to {float(-turn[mask].min()):.0f} deg/s against a demand of "
        f"{float(demand[mask].max()):.0f} deg/s the other way (RCOU, RATE). A corner that falls while its motor is driven that hard was "
        "not producing its thrust: a failed motor, ESC or propeller, or a loose or twisted motor mount. Copter's own "
        "thrust-loss check stops judging past 30 deg of attitude error, so it does not report a loss this sudden."
    )
    if peak < spin_max - CORNER_FULL_MARGIN:
        text += (
            f" Motor {name} was not at full output yet: a motor {opp_txt} that kept pushing at its minimum command, such as a "
            "stuck ESC, turns the craft the same way, so check both."
        )
    samples = {
        "corner_motor": float(k + 1),
        "corner_start_s": round(first, 2),
        "corner_held_s": round(held, 2),
        "corner_turn_dps": round(float(-turn[mask].min()), 0),
        "corner_demand_dps": round(float(demand[mask].max()), 0),
    }
    return text, samples, name


def _went_over_note(log: FlightLog, spike: Interval) -> tuple[str, str, str] | None:
    """(text, advice, end of the title) when an attitude error ended because the target jumped to the leaning craft, and not because it came back."""
    from .thrust_loss import frame_geometry, motor_channel, on_motor_range, opposite_side

    t, (roll, des_roll, pitch, des_pitch) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    err = np.vstack([wrap_180(roll - des_roll), pitch - des_pitch])
    first, last = np.searchsorted(t, spike.start_s), np.searchsorted(t, spike.end_s, side="right")
    if last >= t.size or t[last] - spike.end_s > SWING_GAP_S:
        return None
    lean = float(np.hypot(wrap_180(roll[last : last + 1])[0], pitch[last]))
    if np.hypot(*err[:, last]) > TARGET_ON_CRAFT_DEG or lean <= LEAN_CRIT_DEG:
        return None
    text = (
        f"The craft did not come back: it leaned {lean:.0f} deg when the target jumped to its own attitude, as the firmware sets it once "
        "the motors are shut down (ATT). So it went over, and the error only looks short."
    )
    advice, toward_motor = "Look at the motor outputs in the second before this moment.", ""
    geo = frame_geometry(log)
    chans = [motor_channel(log, k + 1) for k in range(len(geo))] if geo else []
    if geo and set(chans) <= set(log.fields("RCOU")):
        to, pwm = log.series_many("RCOU", chans)
        level = np.flatnonzero(np.hypot(*err[:, :first]) <= WENT_OVER_FROM_DEG)
        during = (to >= (t[level[-1]] if level.size else t[0])) & (to <= t[first + 1])
        if during.any():
            out = [float(np.mean(on_motor_range(log, c, v)[during])) for c, v in zip(chans, pwm, strict=True)]
            high, low = int(np.argmax(out)), int(np.argmin(out))
            # A motor's corner goes down when the error is opposite to its roll and pitch factors.
            toward = -float(
                np.dot(geo[high], err[:, first]) / (np.hypot(*geo[high]) * np.hypot(*err[:, first]))
            )
            if low in opposite_side(geo, high) and toward >= WENT_OVER_COS:
                toward_motor = f" toward motor {high + 1}"
                text += (
                    f" It fell toward motor {high + 1}, which was driven hardest of all as it began to lean, with motor "
                    f"{low + 1} opposite it lowest (RCOU): the controller pushed against the fall and that corner went down all the same."
                )
                advice = (
                    f"Check motor {high + 1} first: its propeller, its three phase wires, connectors and solder joints, and its ESC. "
                    "Something that held that corner down, such as a leg caught on the ground, looks the same."
                )
    return text, advice, toward_motor


def _body_axes(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Body x and z axes in the earth frame for ZYX Euler angles in degrees (3 x n each)."""
    r, p, y = np.radians(roll), np.radians(pitch), np.radians(yaw)
    x = np.stack([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
    z = np.stack(
        [
            np.cos(r) * np.sin(p) * np.cos(y) + np.sin(r) * np.sin(y),
            np.cos(r) * np.sin(p) * np.sin(y) - np.sin(r) * np.cos(y),
            np.cos(r) * np.cos(p),
        ]
    )
    return x, z


def _stick(log: FlightLog, axis: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(times, deflection -1 to 1 with right and nose up positive, field) of a stick; no times without its channel.

    Trim to end point counts as full travel, as RC_Channel::norm_input does.
    """
    n = int(log.params.get(f"RCMAP_{axis.upper()}", {"roll": 1, "pitch": 2, "yaw": 4}[axis]))
    t, us = log.series("RCIN", f"C{n}")
    low, trim, high = (
        log.params.get(f"RC{n}_{k}", d) for k, d in (("MIN", 1100.0), ("TRIM", 1500.0), ("MAX", 1900.0))
    )
    if not t.size or not low < trim < high:
        return np.array([]), np.array([]), ""
    s = np.clip(np.where(us >= trim, (us - trim) / (high - trim), (us - trim) / (trim - low)), -1.0, 1.0)
    s[us < STICK_DEAD_US] = 0.0
    if log.params.get(f"RC{n}_REVERSED") or log.params.get(f"RC{n}_REV") == -1:
        s = -s
    return t, s, f"RCIN.C{n}"


def _far_stick_note(log: FlightLog, axis: str, t0: float | None) -> tuple[str, dict[str, float]] | None:
    """A stick that went far out shortly before the loss, with the craft going the way it asked."""
    from ..timeline import hard_hits  # late: the timeline reads the checks

    if axis not in ("roll", "pitch") or t0 is None or not _stick_steers(log, t0):
        return None
    t, s, field = _stick(log, axis)
    i = int(np.searchsorted(t, t0, side="right")) - 1
    if i < 1 or abs(s[i]) < STICK_FAR:
        return None
    side = float(np.sign(s[i]))
    j = i
    while j > 0 and s[j - 1] * side >= STICK_FAR:
        j -= 1
    just = (t >= t[j] - 1.0) & (t < t[j])
    if t0 - t[j] > STICK_BEFORE_S or not just.any() or np.min(np.abs(s[just])) > STICK_NEAR:
        return None
    ta, (asked, act) = log.series_many("ATT", [f"Des{axis.capitalize()}", axis.capitalize()])
    lean = float(np.interp(t[j], ta, act))
    if abs(lean) > STICK_LEVEL_DEG or side * lean < -STICK_LEVEL_DEG / 2:
        return None  # it already leaned: that stick is a correction, not the start
    if any(t[j] <= hit <= t0 for hit in hard_hits(log)):
        return None  # the ground moved it as well (99712_0)
    went = side * (np.interp(t0, ta, act) - np.interp(t[j], ta, act))
    plane = log.meta.vehicle_kind == "plane"
    wanted = side * (np.interp(t0, ta, asked) - np.interp(t[j], ta, asked))
    if went < STICK_FOLLOWED_DEG or (not plane and wanted < STICK_FOLLOWED_DEG):
        return None
    way = {("roll", 1.0): "right", ("roll", -1.0): "left", ("pitch", 1.0): "nose up"}.get(
        (axis, side), "nose down"
    )
    text = (
        f" Just before, the {axis} stick had moved: from {t[j]:.1f} s on it stood at {np.max(np.abs(s[j : i + 1])):.0%} of its travel, {way} "
        f"({field}), and the craft went that way, from {np.interp(t[j], ta, act):.0f} to {np.interp(t0, ta, act):.0f} deg at {t0:.1f} s. "
        "So look first at whether that input was meant."
    )
    from .plane_settings import STEERS_ITSELF

    if plane and log.mode_mask(np.array([t0]), STEERS_ITSELF)[0]:
        text += " The mode steered itself; STICK_MIXING adds the stick to what it asks for."
    return text, {"stick_share": round(float(s[i]), 2), "stick_far_s": round(t0 - float(t[j]), 1)}


def _stick_steers(log: FlightLog, at: float) -> bool:
    """Whether the stick had a say at ``at``: a plane in AUTO or RTL follows it only through STICK_MIXING."""
    from .plane_settings import STEERS_ITSELF, STICK_MIXING_OFF, sticks_act

    now = np.array([at])
    if log.meta.vehicle_kind != "plane" or not log.mode_mask(now, STEERS_ITSELF)[0]:
        return True
    return bool(sticks_act(log, now)[0]) and log.params.get("STICK_MIXING", 1.0) not in STICK_MIXING_OFF


def _slow_note(log: FlightLog, f: Finding) -> None:
    """A plane's loss of control flown under its slowest speed, on a flight too slow all along for the stall finding."""
    name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin, t0 = log.params.get(name), f.evidence.time_start_s
    if not vmin or t0 is None:
        return
    grid = np.arange(max(t0 % STALL_GRID_S, float(log.times("ATT")[0])), t0 + 1e-6, STALL_GRID_S)
    speed, source, types = _plane_speed(log, grid)
    flying = log.flying_mask(grid)
    if flying is None:
        return
    wing = flying & ~log.mode_mask(grid, PLANE_Q_MODES) & ~vtol_motors_on(log, grid)
    at = grid > t0 - STALL_WINDOW_S
    before = speed[wing & ~at & np.isfinite(speed)]
    if not wing[at].all() or before.size * STALL_GRID_S < STALL_PRIOR_S or np.median(before) > vmin:
        return
    v = float(np.nanmedian(speed[at])) if np.isfinite(speed[at]).any() else 0.0
    if not SLOW_DEAD_SHARE * vmin < v < SLOW_SHARE * vmin:
        return
    f.explanation += (
        f" It began at {v:.1f} m/s, below {name} ({vmin:.0f} m/s): that slow the wing can stall and the surfaces have little grip, so "
        f"a plane in order can break away like this too. The speed is {source}."
    )
    f.recommendation = f"{f.recommendation or ''} Keep the speed above {name} as well, and check that this value and the speed reading are right."
    f.evidence.samples["airspeed_mps"] = round(v, 1)
    f.evidence.message_types += [m for m in types if m not in f.evidence.message_types]


def _dive_finding(log: FlightLog) -> Finding | None:
    """A plane that hit the ground with the pitch stick held fully nose down, the nose following it."""
    from ..timeline import hard_hits  # late: the timeline reads the checks

    t, s, field = _stick(log, "pitch")
    ta, pitch = log.series("ATT", "Pitch")
    for hit in hard_hits(log)[-1:] if t.size and ta.size else []:
        i = int(np.searchsorted(t, hit - 0.1, side="right")) - 1
        j = i
        while j > 0 and s[j - 1] <= -STICK_END:
            j -= 1
        if (
            i < 1
            or s[i] > -STICK_END
            or t[i] - t[j] < DIVE_STICK_S
            or log.mode_mask(t[j : i + 1], PLANE_Q_MODES).any()
            or not _stick_steers(log, float(t[j]))
        ):
            continue
        began, ended = (float(np.interp(x, ta, pitch)) for x in (t[j], hit - 0.1))
        if ended > -DIVE_PITCH_DEG or began - ended < STICK_FOLLOWED_DEG:
            continue
        return make_finding(
            "attitude",
            Severity.WARN,
            DIVE_TITLE,
            f"From {t[j]:.1f} s until the hit at {hit:.1f} s the pitch stick stood at its nose-down end ({field}), and the plane followed: "
            f"its nose went from {began:.0f} to {ended:.0f} deg. The dive was asked for on the stick; the log does not show whether the pilot "
            "meant it, or why.",
            recommendation="Ask the pilot what the stick was meant to do, and check its direction: in FBWA stick back must raise the nose.",
            time_start_s=float(t[j]),
            time_end_s=hit,
            message_types=["RCIN", "ATT"],
            samples={"pitch_deg": round(ended, 1), "stick_down_s": round(hit - float(t[j]), 1)},
        )
    return None


def _plane_speed_note(log: FlightLog, t0: float | None) -> tuple[str, dict[str, float], str] | None:
    """The airspeed a plane's loss of control began at, when the flight ran above AIRSPEED_MAX.

    Only for a flight that spent much of its time above AIRSPEED_MAX (the param_audit finding),
    so a dive after the loss of control does not count; the note states what was measured and
    leaves the cause to the reader.
    """
    # Imported here so this module does not register param_audit ahead of the checks list order.
    from .param_audit import flew_above_airspeed_max, speed_scaler

    envelope = flew_above_airspeed_max(log)
    if envelope is None or t0 is None:
        return None
    max_name, vmax, frac, times, aspd = envelope
    k = int(np.searchsorted(times, t0, side="right")) - 1
    if k < 0 or times[k] < t0 - SPEED_NOTE_MAX_AGE_S or aspd[k] <= vmax:
        return None
    speed = float(aspd[k])
    text = (
        f" It began at {speed:.0f} m/s, above {max_name} ({vmax:.0f} m/s), where this flight spent "
        f"{frac * 100:.0f}% of its time"
    )
    samples = {"airspeed_at_onset": round(speed, 1)}
    scaling = log.params.get("SCALING_SPEED")
    if scaling and scaling > 0:
        scaler = float(speed_scaler(log, np.array([speed]))[0])
        text += f": with SCALING_SPEED {scaling:.0f} m/s the surfaces had {scaler:.2f}x the deflection they were tuned at"
        samples["speed_scaler_at_onset"] = round(scaler, 2)
    cited = f"Flew far above {max_name}"  # the param_audit finding's title
    return text + f" (see '{cited}').", samples, cited


def _demand_step(
    log: FlightLog, demand: tuple[np.ndarray, np.ndarray, np.ndarray], iv: Interval, axis: str
) -> tuple[float, float | None] | None:
    """(demand move in deg, share of rotation toward it) when a Plane divergence is the controller's lag.

    The share is None when the move came before the divergence started (the step rule).
    """
    if log.mode_mask(np.array([iv.start_s]), PLANE_Q_MODES)[0]:
        return None
    td, dv, av = demand
    before = (td >= iv.start_s - STEP_LOOKBACK_S) & (td <= iv.start_s) & np.isfinite(dv)
    if iv.duration_s < STEP_LAG_MAX_S and before.any():
        step = float(np.ptp(dv[before]))
        if step > CRIT_DEG:
            return step, None
    around = (td >= iv.start_s - STEP_LOOKBACK_S) & (td <= iv.end_s) & np.isfinite(dv)
    inside = (td >= iv.start_s) & (td <= iv.end_s) & np.isfinite(dv) & np.isfinite(av)
    if not around.any() or np.count_nonzero(inside) < 4:
        return None
    step = float(np.ptp(dv[around]))
    if step <= CRIT_DEG:
        return None
    if iv.duration_s >= _lag_time_s(log, axis, step, float(np.median(dv[inside] - av[inside]))):
        return None
    rate = np.gradient(av[inside], td[inside])
    moving = np.abs(rate) > MOVING_RATE_DEG_S
    if np.count_nonzero(moving) < 3:
        return None
    toward = float(np.mean(np.sign(rate[moving]) == np.sign((dv[inside] - av[inside])[moving])))
    return (step, toward) if toward >= TOWARD_MIN_FRACTION else None


def _plane_integrator_note(
    log: FlightLog, axis: str, t0: float | None, t1: float | None
) -> tuple[str, dict[str, float]] | None:
    """Text and samples when the rate integrator held the surface against the demand."""
    pid = {"roll": "PIDR", "pitch": "PIDP"}.get(axis)
    if pid is None or t0 is None or t1 is None or not log.has(pid):
        return None
    terms = ["Tar", "P", "I", "D", "FF"]
    has_dff = "DFF" in log.fields(pid)  # Plane 4.5+
    times, values = log.series_many(pid, terms + (["DFF"] if has_dff else []))
    win = (times >= t0) & (times <= min(t1, t0 + INTEGRATOR_WINDOW_S))
    tar, p, i, d, ff = (v[win] for v in values[:5])
    rest = p + d + ff + (values[5][win] if has_dff else 0.0)
    demanded = np.isfinite(tar) & np.isfinite(i) & np.isfinite(rest) & (np.abs(tar) > MOVING_RATE_DEG_S)
    if np.count_nonzero(demanded) < 3:
        return None
    sign = np.sign(tar[demanded])
    against, toward = -i[demanded] * sign, rest[demanded] * sign
    held = (against > 0) & (against >= toward)
    frac = float(np.mean(held))
    if frac < INTEGRATOR_HELD_FRACTION:
        return None
    surface, pre = ("aileron", "RLL") if axis == "roll" else ("elevator", "PTCH")
    i_deg, rest_deg = float(np.median(against)), float(np.median(toward))
    text = (
        f" For {frac * 100:.0f}% of its first {INTEGRATOR_WINDOW_S:.1f} s the {axis} rate controller's integrator "
        f"held the {surface} against the demanded rotation ({pid}.I, median {i_deg:.0f} deg of {surface}), more than "
        f"the P, D and FF terms pushed toward it (median {rest_deg:.0f} deg), so the {surface} did not move the way "
        f"the demand asked. Look at the tune of this axis ({pre}_RATE_FF, {pre}_RATE_P, {pre}_RATE_I and {pre}_RATE_IMAX) and at the trim."
    )
    return text, {
        "integrator_against_deg": round(i_deg, 1),
        "other_terms_toward_deg": round(rest_deg, 1),
        "integrator_held_fraction": round(frac, 2),
    }


def _plane_surfaces_note(
    log: FlightLog, axis: str, t0: float | None, t1: float | None
) -> tuple[str, dict[str, float], str, list[str]] | None:
    """Text, samples, advice and message types when a plane's aileron stayed flat while roll was off target."""
    if axis != "roll" or t0 is None or t1 is None or "Ail" not in log.fields("AETR"):
        return None
    times, (des, act) = log.series_many("ATT", ["DesRoll", "Roll"])
    win = (times >= t0) & (times <= t1)
    times, err = times[win], np.abs(wrap_180(act[win] - des[win]))
    flat = (
        (err > WARN_DEG)
        & (np.abs(_held(log, "AETR", "Ail", times)) < AILERON_FLAT_FRACTION * AILERON_FULL_SCALE)
        & ~log.mode_mask(times, PLANE_NO_TARGET_MODES | PLANE_Q_MODES)
    )
    flying = log.flying_mask(times)
    if flying is not None:
        flat &= flying
    runs = intervals_above(times, flat.astype(float), 0.5, min_duration_s=SURFACES_FLAT_MIN_S)
    if not runs:
        return None
    run = max(runs, key=lambda iv: iv.duration_s)
    text = (
        f" The aileron output (AETR.Ail) stayed within {AILERON_FLAT_FRACTION * 100:.0f}% of full travel for "
        f"{run.duration_s:.1f} s while roll was more than {WARN_DEG:.0f} deg off its target: the roll surfaces "
        "were not correcting."
    )
    samples = {"roll_surfaces_flat_s": round(run.duration_s, 1)}
    rec = " Check on the ground that the ailerons follow the roll stick in FBWA."
    types = ["AETR"]
    inside = times[(times >= run.start_s) & (times <= run.end_s)]
    gps = log.instances("GPS")
    scaler = _median(_held(log, "AETR", "SS", inside))
    aspd = _median(_held(log, "CTUN", "As", inside))
    gspd = _median(_held(log, "GPS", "Spd", inside, gps[0] if gps else None))
    min_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")  # renamed in Plane 4.5
    vmin = log.params.get(min_name)
    if scaler is None:
        return None
    if scaler > SPEED_SCALER_FLOOR:
        return text, samples, rec, types
    if aspd is None or gspd is None or vmin is None or gspd <= vmin:
        return None  # the floor at hover speed is the firmware holding the surfaces by design
    text += (
        f" The speed scaler (AETR.SS) sat at its floor ({scaler:.3f}), which the firmware applies in VTOL "
        f"modes and VTOL-assisted flight when the airspeed estimate is below half {min_name}: the estimate "
        f"(CTUN.As) was {aspd:.1f} m/s while the GPS ground speed was {gspd:.1f} m/s."
    )
    samples.update(
        speed_scaler=round(scaler, 4), airspeed_est_mps=round(aspd, 1), gps_speed_mps=round(gspd, 1)
    )
    rec = (
        " An airspeed estimate far below the ground speed held the surfaces: fit an airspeed sensor or find "
        "why the synthetic estimate stayed low, then confirm the surfaces move in a VTOL-assisted transition."
    )
    return text, samples, rec, types + ["CTUN", "GPS"]


def _lift_ended_note(log: FlightLog, t0: float | None) -> tuple[str, dict[str, float], str, list[str]] | None:
    """A QuadPlane whose attitude went as the lift motors stopped at the end of a transition."""
    if t0 is None or not log.params.get("Q_ENABLE"):
        return None
    t = np.arange(t0 - LIFT_ENDED_RUN_S - LIFT_ENDED_S, t0 + STALL_GRID_S, STALL_GRID_S / 2)
    on = vtol_motors_on(log, t) & ~log.mode_mask(t, {0})  # in MANUAL they are off by the pilot's choice
    ends = np.flatnonzero(on[:-1] & ~on[1:])
    if not ends.size or log.mode_mask(t[ends[-1:] + 1], PLANE_Q_MODES)[0]:
        return None
    end = float(t[ends[-1]])
    # They stop at the end of a landing too, or while the plane still waits for its airspeed (Trn 0, Plane 4.5+).
    if "Trn" in log.fields("QTUN") and not (_held(log, "QTUN", "Trn", np.array([end]))[0] >= 1):
        return None
    if end < t0 - LIFT_ENDED_S or not on[(t > end - LIFT_ENDED_RUN_S) & (t <= end)].all():
        return None
    times, (roll, pitch, want_roll, want_pitch) = log.series_many(
        "ATT", ["Roll", "Pitch", "DesRoll", "DesPitch"]
    )
    held = (times > end - LIFT_ENDED_RUN_S) & (times <= end)
    error = np.maximum(np.abs(wrap_180(roll - want_roll)), np.abs(pitch - want_pitch))[held]
    if not error.size or error.max() > CRIT_DEG:
        return None  # it was out of control already
    speed, source, types = _plane_speed(log, np.array([end]))
    name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    if speed[0] < log.params.get(name, 0.0) / 2:
        return None  # no transition ends that slow
    text = (
        f" It began as the lift motors stopped (QTUN, t={end:.1f}s): up to then they had held the attitude, from then on "
        "only the wing and the control surfaces did, and they could not. Either the plane was still too slow for its "
        "wing, or a surface works backwards, is loose or is trimmed wrong, or the centre of gravity is off; in a hover "
        "none of these shows."
    )
    samples = {"lift_motors_stopped_s": round(end, 1)}
    if np.isfinite(speed[0]):
        text += f" It flew at {speed[0]:.1f} m/s ({name} {log.params.get(name, 0.0):.0f} m/s); the speed is {source}."
        samples["speed_at_lift_end_mps"] = round(float(speed[0]), 1)
    rec = (
        f"Check in FBWA on the ground that every surface moves against a tilt of the aircraft, balance it, and set {name} "
        "20% above the measured stall speed: once the plane reaches it, the lift motors fade out over Q_TRANSITION_MS "
        f"({log.params.get('Q_TRANSITION_MS', 5000.0) / 1000:.0f} s) and stop. "
    )
    if log.params.get("Q_TILT_MASK"):
        rec += (
            f"Until then the tilting motors lean at most Q_TILT_MAX ({log.params.get('Q_TILT_MAX', 45.0):.0f} deg); if the "
            "plane gains speed slowly there, raise it. "
        )
    return text, samples, rec, ["QTUN", *types]


def _held(
    log: FlightLog, mtype: str, field: str, times: np.ndarray, instance: int | None = None
) -> np.ndarray:
    """``field`` as last logged at or before each of ``times`` (NaN before its first sample)."""
    src_t, src_v = log.series(mtype, field, instance)
    if src_t.size == 0:
        return np.full(times.shape, np.nan)
    idx = np.searchsorted(src_t, times, side="right") - 1
    return np.where(idx >= 0, src_v[np.maximum(idx, 0)], np.nan)


def _median(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def _lag_time_s(log: FlightLog, axis: str, step: float, gap: float) -> float:
    """How long Plane's attitude controller takes to close a step of ``step`` deg.

    The demanded rate is the angle error over the time constant, capped at the rate limit
    (AP_RollController / AP_PitchController); ``gap`` (demand minus actual) picks the pitch
    direction.
    """
    p = log.params
    if axis == "roll":
        tconst, rmax = p.get("RLL2SRV_TCONST", TCONST_DEFAULT_S), p.get("RLL2SRV_RMAX", 0.0)
    else:
        tconst = p.get("PTCH2SRV_TCONST", TCONST_DEFAULT_S)
        rmax = p.get("PTCH2SRV_RMAX_UP" if gap > 0 else "PTCH2SRV_RMAX_DN", 0.0)
    limited = max(0.0, step - rmax * tconst) / rmax if rmax > 0 else 0.0
    return LAG_TCONSTS * tconst + limited


def _dominant_axis(times: np.ndarray, axis_errs: dict[str, np.ndarray], iv: Interval) -> str:
    """The axis (roll or pitch) with the larger error inside the interval."""
    win = (times >= iv.start_s) & (times <= iv.end_s)
    if not win.any():
        return "roll"
    return max(axis_errs, key=lambda k: float(np.max(axis_errs[k][win])))


def _velocity_loop_finding(log: FlightLog, check_id: str) -> Finding | None:
    """Copter: the horizontal velocity loop swinging the lean target the attitude follows (VEL_*)."""
    if log.meta.vehicle_kind != "copter" or not log.has_all("PSCN", "PSCE"):
        return None
    t, (dan, tan, tvn, vn) = log.series_many("PSCN", ["DAN", "TAN", "TVN", "VN"])
    te, (dae, tae, tve, ve) = log.series_many("PSCE", ["DAE", "TAE", "TVE", "VE"])
    ta, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    if t.size < 2 or te.size < 2 or ta.size < 2:
        return None
    loop = np.vstack([tan - dan, np.interp(t, te, tae - dae)])  # what the velocity PID adds (m/s^2)
    vel_err = np.vstack([tvn - vn, np.interp(t, te, tve - ve)])
    flying = log.flying_mask(t)
    ok = flying if flying is not None else np.ones(t.size, dtype=bool)
    mode = np.full(t.size, -1)
    for rec in log.get("MODE"):
        num = rec.get("ModeNum", rec.get("Mode"))
        if isinstance(num, (int, float)) and np.isfinite(num):
            mode[log.mode_mask(t, {int(num)})] = int(num)
    new_run = np.r_[True, (np.diff(t) > VEL_GAP_S) | (np.diff(mode) != 0) | (ok[1:] != ok[:-1])]
    starts = np.flatnonzero(new_run)
    n_hp = int(VEL_HP_S * VEL_FS_HZ)

    def swing_rms(v: np.ndarray, grid: np.ndarray, run: slice) -> float:
        """RMS over N and E of ``v`` on ``grid`` minus its VEL_HP_S running mean."""
        x = np.vstack([np.interp(grid, t[run], row[run]) for row in v])
        pad = n_hp // 2
        padded = np.pad(x, ((0, 0), (pad, n_hp - 1 - pad)), mode="edge")
        kernel = np.ones(n_hp) / n_hp
        hp = x - np.array([np.convolve(row, kernel, mode="valid") for row in padded])
        return float(np.sqrt(np.mean(np.sum(hp**2, axis=0))))

    windows: list[tuple[float, int, float, float, float]] = []  # start, mode, swing, att err, vel err
    for s, e in zip(starts, np.r_[starts[1:], t.size], strict=True):
        if not ok[s]:
            continue
        w0 = float(t[s]) + VEL_SETTLE_S
        while w0 + VEL_WIN_S <= t[e - 1]:
            grid = np.arange(w0, w0 + VEL_WIN_S, 1.0 / VEL_FS_HZ)
            swing, verr = swing_rms(loop, grid, slice(s, e)), swing_rms(vel_err, grid, slice(s, e))
            w = (ta >= w0) & (ta < w0 + VEL_WIN_S)
            att = float(np.sqrt(np.mean((r[w] - dr[w]) ** 2 + (p[w] - dp[w]) ** 2))) if w.any() else np.inf
            windows.append((w0, int(mode[s]), swing, att, verr))
            w0 += VEL_STEP_S
    hits = [
        w
        for w in windows
        if w[2] >= VEL_SWING_MSS and w[3] <= VEL_TRACK_RATIO * np.degrees(np.arctan(w[2] / GRAVITY_MSS))
    ]
    if len(hits) < VEL_MIN_WINDOWS or len(hits) < VEL_MIN_FRACTION * len(windows):
        return None
    modes = [w[1] for w in hits]
    top = max(sorted(set(modes)), key=modes.count)
    where = mode_name(top, "copter") if top >= 0 else "an unlogged mode"
    swing = float(np.median([w[2] for w in hits]))
    lean = float(np.degrees(np.arctan(swing / GRAVITY_MSS)))
    att = float(np.median([w[3] for w in hits]))
    verr = float(np.median([w[4] for w in hits]))
    prm = log.params
    names = (
        ("PSC_NE_VEL_P", "PSC_NE_VEL_I", "PSC_NE_VEL_D", "WP_ACC", "WP_JERK")
        if "PSC_NE_VEL_P" in prm
        else ("PSC_VELXY_P", "PSC_VELXY_I", "PSC_VELXY_D", "WPNAV_ACCEL", "WPNAV_JERK")
    )
    shown = [f"{n} {prm[n]:g}" if n in prm else n for n in names]
    return make_finding(
        check_id,
        Severity.WARN,
        f"Velocity loop swinging the lean target ({where})",
        f"In {len(hits)} of {len(windows)} {VEL_WIN_S:.0f}-s windows of position-controlled flight "
        f"(mostly {where}) the horizontal velocity controller moved the acceleration target by "
        f"{swing:.2f} m/s^2 RMS beyond what the path asked for (PSCN/PSCE TA minus DA, steady part "
        f"removed), about {lean:.1f} deg of lean, and the attitude followed that target within "
        f"{att:.1f} deg RMS (ATT roll/pitch). The roll/pitch target was swinging because the velocity "
        f"loop was (velocity error {verr:.2f} m/s RMS); the attitude controller tracked it. "
        f"Threshold: {VEL_SWING_MSS} m/s^2 in at least {VEL_MIN_WINDOWS} windows and "
        f"{VEL_MIN_FRACTION:.0%} of them." + _flow_note(log, [h[0] for h in hits]),
        recommendation=(
            "Leave the attitude tune alone and soften the horizontal velocity loop: lower "
            f"{', '.join(shown[:3])} in small steps, and for missions lower {shown[3]} and {shown[4]} "
            "so the path asks for gentler speed changes. Check the result in PSCN/PSCE (TV vs V)."
        ),
        time_start_s=hits[0][0],
        time_end_s=hits[-1][0] + VEL_WIN_S,
        message_types=["PSCN", "PSCE", "ATT"],
        samples={
            "velocity_loop_accel_rms_mss": round(swing, 2),
            "velocity_loop_lean_rms_deg": round(lean, 1),
            "attitude_err_rms_deg": round(att, 1),
            "velocity_err_rms_ms": round(verr, 2),
            "windows_swinging": float(len(hits)),
            "windows_total": float(len(windows)),
        },
    )


def _stall_finding(log: FlightLog, losses: list[Finding]) -> Finding | None:
    """Plane: the first attitude CRITICAL began below the slowest speed its bank allows."""
    min_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")  # renamed in Plane 4.5, as the limits below
    vmin = log.params.get(min_name)
    first = min(
        (f for f in losses if f.severity == Severity.CRITICAL and f.evidence.time_start_s is not None),
        key=lambda f: f.evidence.time_start_s or 0.0,
        default=None,
    )
    if first is None or not vmin or not log.has("BARO"):
        return None
    t0 = float(first.evidence.time_start_s or 0.0)
    grid = np.arange(max(t0 % STALL_GRID_S, float(log.times("ATT")[0])), t0 + 1e-6, STALL_GRID_S)
    speed, source, mtype = _plane_speed(log, grid)
    flying = log.flying_mask(grid)
    wing = ~log.mode_mask(grid, PLANE_Q_MODES)
    if flying is not None:
        wing &= flying
    wing &= ~vtol_motors_on(log, grid)
    at = grid > t0 - STALL_WINDOW_S
    earlier = wing & ~at & np.isfinite(speed)
    before = speed[earlier]
    if not wing[at].all() or not np.isfinite(speed[at]).any():
        return None
    if np.sum(before > vmin) * STALL_GRID_S < STALL_PRIOR_S or np.median(before) <= vmin:
        return None
    height = np.nanmedian(_held(log, "BARO", "Alt", grid[at], min(log.instances("BARO"), default=None)))
    v = float(np.nanmedian(speed[at]))
    bank = float(np.nanmedian(np.abs(_held(log, "ATT", "Roll", grid[at]))))
    load = 1.0 / float(np.sqrt(np.cos(np.radians(min(bank, STALL_MAX_BANK_DEG)))))
    stall_speed = log.params.get("AIRSPEED_STALL", 0.0)  # AP_TECS raises AIRSPEED_MIN the same way
    slowest = max(vmin, stall_speed * load) if stall_speed > 0 else vmin * load
    limit = (
        f"AIRSPEED_STALL {stall_speed:.0f}"
        if slowest > vmin and stall_speed > 0
        else f"{min_name} {vmin:.0f}"
    )
    level = speed * np.sqrt(np.cos(np.radians(np.minimum(np.abs(_held(log, "ATT", "Roll", grid)), 85.0))))
    # The slowing down itself is no yardstick, so its STALL_PRIOR_S are left out.
    level_v, level_before = float(np.nanmedian(level[at])), level[earlier & (grid <= t0 - STALL_PRIOR_S)]
    unusual = (
        level_before.size * STALL_GRID_S >= STALL_PRIOR_S
        and level_v < np.percentile(level_before, STALL_SLOW_PERCENTILE)
        and level_v < STALL_SLOW_SHARE * np.median(level_before)
        and _wing_drop_deg(log, t0) >= STALL_DROP_DEG
    )
    if not (height > STALL_MIN_HEIGHT_M and (v < slowest or unusual)):
        return None
    below = (
        f"The slowest ArduPlane takes as safe at that bank is {slowest:.1f} m/s ({limit} m/s, raised for the load of the turn)"
        if v < slowest
        else f"In level flight that load equals {level_v:.1f} m/s, slower than {100 - STALL_SLOW_PERCENTILE:.0f}% of the "
        f"flight before, and the roll then broke away from the side it was told to, as when one wing stalls. {limit} m/s "
        "did not protect the plane, so it is set below the speed this wing stalls at"
    )
    pitch = float(np.nanmedian(_held(log, "ATT", "Pitch", grid[at])))
    return make_finding(
        "attitude",
        Severity.CRITICAL,
        STALL_TITLE,
        f"In the last second before control was lost at {t0:.1f} s the plane flew at {v:.1f} m/s, banked {bank:.0f} deg "
        f"with its nose at {pitch:+.0f} deg, {height:.0f} m up. {below}; earlier it had flown at "
        f"{np.median(before):.0f} m/s. Slower than that the wing can stall: it drops to one side, the nose follows, and the ailerons "
        f"and elevator cannot stop it until the plane is fast again. The speed is {source}.",
        recommendation="Keep the speed up, above all in turns: more throttle or less bank and climb "
        f"({log.param_name('ROLL_LIMIT_DEG', 'LIM_ROLL_CD')}, {log.param_name('PTCH_LIM_MAX_DEG', 'LIM_PITCH_MAX')}; "
        "STALL_PREVENTION limits the bank only as far as the airspeed it reads is right). In FBWA and "
        "AUTOTUNE the pilot's throttle sets the speed; FBWB, CRUISE and AUTO manage it. Fit and enable an airspeed sensor, "
        "tune with height to spare, and on a QuadPlane set Q_ASSIST_SPEED so the VTOL motors catch a stall."
        + (
            f" {min_name} should be 20% above the level stall speed: this flight stalled at "
            f"about {level_v:.0f} m/s, which gives {1.2 * level_v:.0f} m/s; measure it at height."
            if v >= slowest
            else ""
        ),
        time_start_s=t0 - STALL_WINDOW_S,
        time_end_s=first.evidence.time_end_s,
        message_types=["ATT", "BARO", *mtype],
        samples={
            "airspeed_mps": round(v, 1),
            "slowest_for_bank_mps": round(slowest, 1),
            "bank_deg": round(bank, 1),
            "earlier_airspeed_mps": round(float(np.median(before)), 1),
            "pilot_set_throttle": float(log.mode_mask(np.array([t0]), PLANE_PILOT_THROTTLE_MODES)[0]),
        },
    )


def _wing_drop_deg(log: FlightLog, t0: float) -> float:
    """How far the roll broke away from the demanded side in the STALL_DROP_S after ``t0``."""
    times, (des, act) = log.series_many("ATT", ["DesRoll", "Roll"])
    now = (times > t0 - STALL_WINDOW_S) & (times <= t0)
    after = (times > t0) & (times <= t0 + STALL_DROP_S)
    if not now.any() or not after.any():
        return 0.0
    side = float(np.sign(np.median(des[now])))
    return float(np.max(side * (des[after] - act[after])))


def _held_since_arming(log: FlightLog, times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """At each of ``times`` the value at the arming before it (the first one before any)."""
    armed = np.array([a for a, _ in log.armed_intervals()] or [times[0]])
    return values[np.searchsorted(times, armed).clip(max=times.size - 1)][
        (np.searchsorted(armed, times, side="right") - 1).clip(min=0)
    ]


def _turned_by_stick(log: FlightLog, iv: Interval) -> float | None:
    """How fast (deg/s) a copter turned the way its yaw stick pointed, held at its end through ``iv``; None when it was not."""
    from .limits import _stick  # late: limits imports from here

    t, yaw = log.series("ATT", "Yaw")
    during = (t >= iv.start_s) & (t <= iv.end_s)
    stick = _stick(log, t[during], "RCMAP_YAW", 4) if during.sum() > 1 else None
    if stick is None:
        return None
    side = float(np.median(stick[0])) - 0.5
    turned = float(np.ptp(t[during])) and float(
        np.sum(wrap_180(np.diff(yaw[during]))) / np.ptp(t[during]) * np.sign(side)
    )
    return turned if abs(side) >= YAW_STICK_END and turned >= YAW_TURN_DPS else None


def unmoved_since_arming(
    log: FlightLog, times: np.ndarray, roll: np.ndarray, pitch: np.ndarray
) -> np.ndarray:
    """Where the craft still has the lean it was armed with, and never had another since."""
    as_armed = np.zeros(times.shape, dtype=bool)
    for armed, _ in log.armed_intervals():
        tilt = [np.abs(a - np.interp(armed, times, a)) for a in (roll, pitch)]
        moved = (times >= armed) & (np.hypot(*tilt) > STANDING_MAX_DEG)
        as_armed |= (times >= armed) & (np.cumsum(moved) == 0)
    return as_armed


def _at_takeoff_height(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """Where the barometer has the craft within STANDING_MAX_M of the height it armed at; nowhere without one."""
    height = height_over_takeoff(log, times)
    if height is None:  # Copter up to 3.2 may log the barometer in CTUN only, zeroed as it arms
        tb, alt = log.series("CTUN", "BarAlt")
        height = np.interp(times, tb, alt) if tb.size else np.full(times.shape, np.inf)
    return np.abs(height) < STANDING_MAX_M


def never_left(log: FlightLog, t: float) -> bool:
    """Whether a copter or helicopter had not moved nor climbed from its arming to ``t``."""
    times, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    k = int(np.searchsorted(times, t, side="right")) - 1
    return (
        log.meta.vehicle_kind in LEAN_KINDS
        and k >= 0
        and bool(unmoved_since_arming(log, times, roll, pitch)[k])
        and bool(_at_takeoff_height(log, times)[k])
    )


def height_over_takeoff(log: FlightLog, t: np.ndarray) -> np.ndarray | None:
    """Height over the takeoff point at each ``t`` by the first barometer that moves, or None without one."""
    for i in log.instances("BARO") or [0]:
        tb, alt = log.series("BARO", "Alt", i)
        if tb.size and np.ptp(alt) > 0:
            arms = np.array([a for a, _ in log.armed_intervals()] or [float(t[0])])
            armed_at = arms[np.maximum(np.searchsorted(arms, t, side="right") - 1, 0)]
            return np.interp(t, tb, alt) - np.interp(armed_at, tb, alt)
    return None


@kept
def no_lift_spans(log: FlightLog) -> list[Interval]:
    """Where a copter that never left the ground stood there at full throttle (see NO_LIFT_S)."""
    tc, throttle = log.series("CTUN", "ThO")
    t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if log.meta.vehicle_kind != "copter" or not tc.size or not t.size:
        return []
    height = height_over_takeoff(log, t)
    if height is not None and intervals_above(t, height, NO_LIFT_FLOWN_M, 1.0):
        return []
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    if height is None and not tg.size:
        return []  # nothing tells whether it moved
    spans = []
    for iv in intervals_above(tc, throttle, FULL_THROTTLE, NO_LIFT_S):
        w = (t >= iv.start_s + 0.5) & (t <= iv.end_s)
        moving = speed[(tg >= iv.start_s) & (tg <= iv.end_s)]
        if (
            w.sum() >= 5
            and max(np.ptp(roll[w]), np.ptp(pitch[w])) <= NO_LIFT_DEG
            and (height is None or np.ptp(height[w]) <= NO_LIFT_M)
            and (not moving.size or moving.max() <= NO_LIFT_MS)
        ):
            spans.append(iv)
    return spans


SPUN_DEG = 40.0  # design choice (docs/SOURCES.md)


@kept
def grounded_stretches(log: FlightLog) -> list[tuple[float, float]]:
    """The armed stretches of an aircraft that never left the ground: no height, no speed, and either no flight in the vehicle's own
    records or neither its lean nor the load on its accelerometer moved while they had it flying."""
    if log.meta.vehicle_kind not in ("copter", "heli", "plane"):
        return []
    stood = no_lift_spans(log)  # the propellers' wash alone moves the barometer by metres
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    ty, yaw = log.series("ATT", "Yaw")
    ti, axes = log.series_many("IMU", ["AccX", "AccY", "AccZ"], next(iter(log.instances("IMU")), None))
    felt = np.sqrt(sum(a**2 for a in axes)) if ti.size else ti
    tg, (speed, fix) = log.series_many("GPS", ["Spd", "Status"], next(iter(log.instances("GPS")), None))
    tc, throttle = log.series("CTUN", "ThO") if log.meta.vehicle_kind == "copter" else (ta[:0], ta[:0])
    out = []
    for start, end in log.armed_intervals():
        tried = [iv.end_s for iv in stood if start <= iv.start_s <= end]
        if tried and not _lifted_off(log, max(tried), end, ta, roll, pitch):
            out.append((start, end))
            continue
        if carried(log, start, end):
            out.append((start, end))
            continue
        top = log.climb(start, end)
        fast = speed[(tg >= start) & (tg <= end) & (fix >= FIX_3D)].max(initial=0.0) >= NEVER_FLEW_MS
        driven = throttle[(tc >= start) & (tc <= end)]
        if fast:
            # A GPS that wanders under a roof reads 6 m/s from a copter that stands with its motors idling (77069_0).
            if driven.size and driven.max() <= 0 and _moved(ta, roll, pitch, start, end) is False:
                out.append((start, end))
            continue
        recorded = log.recorded_flight(np.arange(start, end, 0.2))
        never = log.flight_state_logged and (recorded is None or not recorded.any())
        if (top or 0.0) >= FLEW_M:
            # The heights drift on the ground too (108398_1: 1.9 m in 28 s, no flight on record and the lean within 1 deg). A copter
            # without the thrust to fly whose barometer stays down did not leave it either, whatever its events say (74340_0).
            baro = [h for _, h in log.heights(start, end)[1:2]]
            weak = driven.size and driven.max() < HELD_THROTTLE and baro and baro[0].max() < FLEW_M
            if (never or weak) and _moved(ta, roll, pitch, start, end) is False:
                out.append((start, end))
            continue
        if never:
            out.append((start, end))
            continue
        during = log.recorded_flight(ta)
        if during is None or top is None:
            continue
        during &= (ta >= start) & (ta <= end)
        if during.sum() < 5:
            continue
        lean = np.hypot(*(a[during] - np.median(a[during]) for a in (roll, pitch)))
        # A copter that spins on its skids does move; a plane's heading jumps when it aligns.
        turned = yaw[(ty >= start) & (ty <= end)] if log.meta.vehicle_kind != "plane" else yaw[:0]
        if turned.size and float(np.percentile(np.abs(wrap_180(turned - np.median(turned))), 98)) > SPUN_DEG:
            continue
        near = (ti >= start) & (ti <= end)
        if float(np.percentile(lean, 98)) <= STANDING_MAX_DEG and not _lost_weight(ti[near], felt[near]):
            out.append((start, end))
    return out


def carried(log: FlightLog, start: float, end: float) -> bool:
    """A copter that was carried or strapped down while its records had it flying (HELD_SLOPE)."""
    tc, throttle = log.series("CTUN", "ThO")
    throttle = throttle[(tc >= start) & (tc <= end)]
    ti, (ax, ay) = log.series_many("IMU", ["AccX", "AccY"], next(iter(log.instances("IMU")), None))
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    during = log.recorded_flight(ta)
    if log.meta.vehicle_kind != "copter" or not throttle.size or during is None or not ti.size:
        return False
    at = ta[during & (ta >= start) & (ta <= end) & (ta <= ti[-1])]
    if at.size < 20 or throttle.max() > HELD_THROTTLE:
        return False
    lean = np.radians([a[np.isin(ta, at)] for a in (pitch, roll)])
    if np.abs(lean).max() > math.radians(HELD_MAX_DEG):
        return False  # it turned over (105866_0)
    gravity = GRAVITY_MSS * np.array([np.sin(lean[0]), -np.sin(lean[1]) * np.cos(lean[0])])
    felt = np.array([[a[np.abs(ti - t) <= 0.1].mean() for t in at] for a in (ax, ay)])
    gravity, felt = (np.ravel(x - x.mean(axis=1, keepdims=True)) for x in (gravity, felt))
    swing, like = float(gravity @ gravity), float(gravity @ felt)
    return (
        math.sqrt(swing / at.size) >= GRAVITY_MSS * math.sin(math.radians(HELD_LEAN_DEG))
        and abs(like / swing - 1.0) <= HELD_SLOPE
        and like >= HELD_LIKE * math.sqrt(swing * float(felt @ felt))
    )


def _lifted_off(
    log: FlightLog, tried: float, end: float, ta: np.ndarray, roll: np.ndarray, pitch: np.ndarray
) -> bool:
    """Whether a craft that stood at full power did fly after it: height and a moving lean, as wash moves the barometer alone."""
    return (log.climb(tried, end) or 0.0) >= FLEW_M and bool(_moved(ta, roll, pitch, tried, end))


def _moved(ta: np.ndarray, roll: np.ndarray, pitch: np.ndarray, start: float, end: float) -> bool | None:
    """Whether the lean left STANDING_MAX_DEG around its median between ``start`` and ``end``; None with too few samples."""
    at = (ta >= start) & (ta <= end)
    if at.sum() < 5:
        return None
    lean = np.hypot(*(a[at] - np.median(a[at]) for a in (roll, pitch)))
    return float(np.percentile(lean, 98)) > STANDING_MAX_DEG


def _lost_weight(t: np.ndarray, felt: np.ndarray) -> bool:
    """Whether the accelerometer read RESTING_ACCEL_MSS less than usual for LOST_WEIGHT_S: something let go of the craft."""
    if t.size < 20:
        return False
    n = max(1, round(LOST_WEIGHT_S / max(float(np.median(np.diff(t))), 1e-3)))
    if n >= t.size:
        return False
    return bool(np.median(felt) - np.convolve(felt, np.ones(n) / n, "valid").min() >= RESTING_ACCEL_MSS)


def standing_mask(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """Copter: which of ``times`` it stood on the ground with idle motors or without lifting off, whatever the land detector says."""
    standing = np.zeros(times.shape, dtype=bool)
    for start, end in _standing_spans(log):
        standing |= (times >= start) & (times <= end)
    return standing


@kept
def _standing_spans(log: FlightLog) -> list[tuple[float, float]]:
    tc, throttle = log.series("CTUN", "ThO")
    t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if log.meta.vehicle_kind != "copter" or not t.size or not tc.size:
        return []
    over = height_over_takeoff(log, t)
    flew = over is not None and bool((over > NO_LIFT_FLOWN_M).any())
    if flew and not (throttle > RESTING_THROTTLE).any():
        return []  # the throttle is not recorded (10077_0 has 0 through three flights)
    idle = np.interp(t, tc, throttle) <= RESTING_THROTTLE
    upright = np.cos(np.radians(roll)) * np.cos(np.radians(pitch)) >= math.cos(math.radians(RESTING_LEAN_DEG))
    upright |= unmoved_since_arming(log, t, roll, pitch)  # it lies as it was armed
    ti, acc = log.series_many("IMU", ["AccX", "AccY", "AccZ"], min(log.instances("IMU"), default=None))
    tb, height = log.series("BARO", "Alt", next(iter(log.instances("BARO")), None))
    armed_now = log.armed_mask(t)
    stood: list[tuple[float, float]] = []
    for run in np.split(np.arange(t.size), np.flatnonzero(np.diff(idle)) + 1):
        if not idle[run[0]] or t[run[-1]] - t[run[0]] < STANDING_MIN_S:
            continue
        if armed_now is not None and not armed_now[run].any():
            continue
        first = next(
            (
                float(t[i])
                for i in _still_starts(t[run], roll[run], pitch[run], upright[run]) + run[0]
                if _carried_by_the_ground(float(t[i]), ti, acc, tb, height)
            ),
            None,
        )
        if first is not None:
            # From there it does not fly without throttle, whatever turns it over; tipping with some is a takeoff (69283_1).
            tips = run[(t[run] > first) & ~upright[run] & (np.interp(t[run], tc, throttle) > NO_THROTTLE)]
            stood.append((first, float(t[tips[0] - 1] if tips.size else t[run[-1]])))
    spans = sorted(stood + [(iv.start_s, iv.end_s) for iv in no_lift_spans(log)])
    for (_, down), (up, _) in list(itertools.pairwise(spans)):
        gap = (t >= down) & (t <= up)
        moved = max(np.ptp(roll[gap]), np.ptp(pitch[gap])) > NO_LIFT_DEG if gap.any() else True
        if not moved and over is not None and np.ptp(over[gap]) <= NO_LIFT_M:
            spans.append((down, up))  # it never left the ground in between
    return spans


def _still_starts(t: np.ndarray, roll: np.ndarray, pitch: np.ndarray, upright: np.ndarray) -> np.ndarray:
    """Indices from which roll and pitch keep within STANDING_MAX_DEG, upright, for STANDING_MIN_S."""
    end = np.searchsorted(t, t + STANDING_MIN_S)
    out = []
    i = 0
    while i < t.size and end[i] < t.size:
        w = slice(i, end[i] + 1)
        off = np.flatnonzero(
            (np.hypot(roll[w] - roll[i], pitch[w] - pitch[i]) > STANDING_MAX_DEG) | ~upright[w]
        )
        if not off.size:
            out.append(i)
            i = int(end[i])
        else:
            i += max(int(off[0]) // 2, 1)
    return np.array(out, dtype=int)


def _carried_by_the_ground(
    start: float, ti: np.ndarray, acc: list[np.ndarray], tb: np.ndarray, height: np.ndarray
) -> bool:
    """Whether the craft felt its own weight for STANDING_MIN_S from ``start`` without sinking."""
    ends = np.array([start, start + STANDING_MIN_S])
    # Falling at a steady speed feels like standing: the land detector asks for under 1 m/s too.
    if tb.size and abs(np.diff(np.interp(ends, tb, height))[0]) > STANDING_MAX_MS * STANDING_MIN_S:
        return False
    during = (ti >= ends[0]) & (ti <= ends[1])
    return (
        not during.any()
        or abs(math.sqrt(sum(float(a[during].mean()) ** 2 for a in acc)) - GRAVITY_MSS) <= RESTING_ACCEL_MSS
    )


# Design choice: a 10 Hz record this close to the hit still shows the flight (136727_0: a motor 0.5 s at its maximum, to the hit).
HIT_RECORD_S = 0.1


def airborne_mask(log: FlightLog, times: np.ndarray) -> np.ndarray | None:
    """``flying_mask`` without what its records miss: a copter that stands with idle motors, and any craft lying where it crashed."""
    from ..timeline import lying_after_hits  # late: the timeline reads the checks

    flying = log.flying_mask(times)
    if flying is None:
        return None
    flying = flying & ~standing_mask(log, times)
    for hit, end in lying_after_hits(log):
        flying &= (times <= hit + HIT_RECORD_S) | (times > end)
    return flying


def _aloft(log: FlightLog, at: float) -> bool:
    """Whether a plane was off the ground at ``at``: ALOFT_M away from its takeoff height, without a barometer as fast as
    ALOFT_MS, without either yes."""
    height = height_over_takeoff(log, at + np.linspace(0.0, ALOFT_FALL_S, 9))
    if height is not None:
        # At its takeoff height over lower ground it falls past it.
        return abs(float(height[0])) >= ALOFT_M or float(height[0] - height.min()) >= ALOFT_M
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    return not tg.size or float(np.interp(at, tg, speed)) >= ALOFT_MS


def _rolled_over_finding(log: FlightLog) -> Finding | None:
    """Plane: banked past any angle its flight mode can ask for, when no axis was critical against its demand."""
    if log.is_tailsitter:
        return None  # nose-up hover: Euler roll means nothing near 90 deg of pitch
    t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or not t.size:
        return None
    if log.params.get("TRIK_ENABLE"):
        return None  # the aerobatics script rolls it over in LOITER, CIRCLE, CRUISE and FBW too
    on_purpose = log.mode_mask(t, PLANE_NO_TARGET_MODES | PLANE_ACRO_MODES)
    if any(r.get("CId") in INVERTED_COMMANDS for r in log.get("CMD")):
        on_purpose |= log.mode_mask(t, {PLANE_AUTO})
    switches = [n for n in range(1, 17) if log.params.get(f"RC{n}_OPTION") == INVERTED_OPTION]
    switches += [int(log.params.get("INVERTEDFLT_CH", 0))]  # before 4.0
    for n in filter(None, switches):
        tr, pwm = log.series("RCIN", f"C{n}")
        if not tr.size:
            return None
        now = np.interp(t, tr, pwm)
        backwards = (
            log.params.get(f"RC{n}_REVERSED") and int(log.params.get("RC_OPTIONS", 0)) & ALLOW_SWITCH_REV
        )
        on_purpose |= now <= AUX_SWITCH_PWM_LOW if backwards else now >= AUX_SWITCH_PWM_HIGH
    level = np.maximum(np.abs(roll), np.abs(pitch)) <= LEAN_CRIT_DEG
    runs = []
    for iv in intervals_above(
        t, (flying & (np.abs(roll) > ROLLED_OVER_DEG)).astype(float), 0.5, min_duration_s=ROLLED_OVER_S
    ):
        k = int(np.searchsorted(t, iv.start_s))
        before = t[level & (t >= iv.start_s - ROLLED_OVER_LEAD_S) & (t < iv.start_s)]
        began = float(before[-1]) if before.size else iv.start_s
        # Turned over on purpose, it takes a second to turn back after the switch.
        if not on_purpose[k] and _aloft(log, began):
            runs.append((iv, began))
    if not runs:
        return None
    iv, t0 = runs[0]
    around = (t >= t0) & (t <= iv.end_s)
    peak = float(np.max(np.abs(roll[around])))
    nose = float(pitch[around][np.argmax(np.abs(pitch[around]))])
    return make_finding(
        "attitude",
        Severity.CRITICAL,
        "Rolled over in flight",
        f"At {iv.start_s:.1f} s the aircraft went past 90 deg of bank, to {peak:.0f} deg, and stayed there for "
        f"{iv.duration_s:.1f} s; its nose reached {nose:+.0f} deg around it. No bank limit of the mode it flew in allows that "
        f"({log.param_name('ROLL_LIMIT_DEG', 'LIM_ROLL_CD')}, {log.param_name('Q_ANGLE_MAX', 'Q_A_ANGLE_MAX')}), so nobody asked for it: control was lost, even if the aircraft recovered. The "
        "error against the demand does not show it, because a pilot's switch to another mode there takes the actual "
        "attitude as the new demand.",
        recommendation="Look at the seconds before it: speed (a stall), the elevator and aileron outputs (AETR; a surface "
        "at its stop that does not bring the nose back points at a tail-heavy balance, a weak or a reversed surface), and on a "
        "QuadPlane whether the VTOL motors still ran (QTUN.ThO) before the wing carried it.",
        time_start_s=t0,
        time_end_s=iv.end_s,
        message_types=["ATT", "MODE"],
        samples={
            "peak_bank_deg": round(peak),
            "peak_pitch_deg": round(nose),
            "past_90_s": round(iv.duration_s, 1),
        },
    )


def vtol_motors_on(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """Where a QuadPlane's VTOL motors carry it or help the wing (a VTOL phase of AUTO, a transition, Q_ASSIST)."""
    field = "ThO" if "ThO" in log.fields("QTUN") else "ThrOut"  # ThrOut before 4.0
    qtun, throttle = log.series("QTUN", field)
    if not qtun.size:
        return np.zeros(times.shape, dtype=bool)
    i = np.searchsorted(qtun, times, side="right") - 1
    on: np.ndarray = (i >= 0) & (times - qtun[i] <= QTUN_MAX_AGE_S) & (throttle[i] > 0)
    return on


def _plane_speed(
    log: FlightLog, times: np.ndarray, *, use_sensor: bool = True
) -> tuple[np.ndarray, str, list[str]]:
    """(airspeed at ``times``, what it is, message types): the sensor when it is in use, else GPS less wind.

    CTUN.As is not used: without a sensor it is an estimate that one forum log holds at 0 in flight (146120_0).
    """
    sensor = log.params.get("ARSPD_TYPE", 0) > 0 and log.params.get("ARSPD_USE", 0) == 1
    if use_sensor and sensor and log.has("ARSP"):
        measured = _held(log, "ARSP", "Airspeed", times, min(log.instances("ARSP"), default=None))
        if np.isfinite(measured).any():
            return measured, "the airspeed sensor's (ARSP.Airspeed)", ["ARSP"]
    gps = min(log.instances("GPS"), default=None)
    ground = _held(log, "GPS", "Spd", times, gps)
    course = np.radians(_held(log, "GPS", "GCrs", times, gps))
    wind = next((m for m in ("XKF2", "NKF2") if log.has(m)), None)
    if wind is None:
        return ground, "the GPS ground speed (no airspeed sensor in use and no wind estimate logged)", ["GPS"]
    core = min(log.instances(wind), default=None)
    north, east = (np.nan_to_num(_held(log, wind, f, times, core)) for f in ("VWN", "VWE"))
    if not north.any() and not east.any():  # not learned yet, which is not the same as calm
        return ground, "the GPS ground speed (no airspeed sensor in use and no wind estimate yet)", ["GPS"]
    air = np.hypot(ground * np.cos(course) - north, ground * np.sin(course) - east)
    return (
        air,
        f"the GPS ground speed less the EKF's wind estimate ({wind}.VWN, VWE): no airspeed sensor was in use",
        [
            "GPS",
            wind,
        ],
    )


def advise_on_named_setting(findings: list[Finding]) -> list[Finding]:
    """An attitude loss that another finding explains advises on that one, not on a hunt through the airframe."""
    settings = {f.title for f in findings if f.check_id in SETTING_CHECKS}
    failures = {
        f.title for f in findings if f.severity == Severity.CRITICAL and f.check_id not in SETTING_CHECKS
    }
    airframe = {f.title for f in findings if f.check_id in AIRFRAME_CHECKS}
    for f in findings:
        # The other axis is the same loss under a title that merging the two changes.
        causes = [t for t in f.explained_by if not t.startswith("Attitude tracking failure")]
        if f.check_id != "attitude" or not causes:
            continue
        named = [t for t in f.explained_by if t in settings]
        advice = (
            f"Correct the setting first: see the finding '{named[0]}' and its advice."
            if named and not failures & set(f.explained_by)
            else f"Start with what led to it: see the finding '{causes[0]}' and its advice."
        )
        # A motor that failed is what the general advice looks for; that of a plane or a helicopter names no motor.
        kept = () if airframe & set(causes) else (AIRFRAME_ADVICE,)
        for general in (*kept, *AIRFRAME_ADVICE_BY_KIND.values()):
            f.recommendation = (f.recommendation or "").replace(general, advice)
    return findings
