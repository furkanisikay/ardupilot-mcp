# SPDX-License-Identifier: AGPL-3.0-only
"""Parameter audit check.

Deterministic, high-confidence checks for *misconfigured* parameters — values
that are self-contradictory, disabled-when-they-shouldn't-be, or implausible.
This complements (does not replace) the per-version parameter metadata: the
report links the firmware's ``apm.pdef.xml`` so the LLM can audit the long tail
of parameters against their documented defaults and ranges; this check nails the
small set of well-known, vehicle-independent misconfigurations that cause crashes.

Grounded in the real-log corpus (e.g. an oscillation crash that ran
``ATC_ACCEL_P_MAX=0`` with a rate P of 0.027), and deliberately conservative:
``MOT_PWM_MIN/MAX=0`` means "use RC limits" (not an error) and ``BATT_CRT_VOLT=0``
means "disabled" (not a contradiction), so those are not flagged.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import COPTER_AUTOTUNE, NOISE_WARN, TONE_TRUE_HZ, _jump_level, vtol_motors_on
from .base import Check, register_check
from .limits import (
    attitude_lost_at_zero_throttle,
    climb_stopped_at_ceiling,
    far_outside_range,
    fence_ignored,
    half_a_servo_pair,
    precision_landing_given_up,
    slow_after_mission_landing,
    slow_input_shaping,
    wide_mission_corners,
)
from .motors import OVERPOWERED_HOVER, THST_HOVER_MIN, measured_hover
from .plane_settings import plane_settings, since
from .position_setup import position_setup
from .setup_steps import setup_steps
from .util import (
    COMPASS_USES,
    NO_COMPASS_WIRING,
    Interval,
    intervals_above,
    make_finding,
    no_compass_found,
    no_compass_why,
    wrap_180,
)

# Multicopter rate-controller P gain reference (AC_ATC_MULTI_RATE_RP_P 0.135,
# AC_AttitudeControl_Multi.h). Not used for a helicopter: its default is 0.024 and its
# rate loop flies mainly on feed-forward (AC_ATC_HELI_RATE_RP_P 0.024, _FF 0.15,
# AC_AttitudeControl_Heli.h), so a low or zero P is normal there.
RATE_P_DEFAULT = 0.135
RATE_P_LOW = 0.04  # well below default -> unusually low
# Design choice: a tenth of the default or less is a warning whatever the hover says. Of 815 forum logs two flights have it
# (146624_0, and 48434_0, which wobbled on the ground with P 0.01 and I and D 0.0001).
RATE_P_NEXT_TO_NOTHING = 0.1 * RATE_P_DEFAULT
# A strong copter needs little gain: the same output turns it harder, the lower it hovers. Design choice: from this median
# throttle in flight on, a gain under RATE_P_LOW is a warning. Of 14 forum copters below RATE_P_LOW the five that hover at
# 0.11 or less are strong ones; of the nine at 0.155 and more four are labelled with their tune (69913_0, 113718_0, 132485_0,
# 90253_0), one with vibration (129577_0) and four have no label.
RATE_P_LOW_HOVER = 0.15
# The lowest value of the documented range (AC_AttitudeControl.cpp, @Range 3 to 12 of ANG_RLL_P and ANG_PIT_P). The
# highest one is not checked: AUTOTUNE leaves small copters above it, 27 of 278 forum logs.
ANGLE_P_MIN = 3.0
# Design choice: BATT_LOW_MAH is the charge LEFT when the failsafe fires; at half the pack or more it was meant as the
# charge used. 120807_0 (1000 of 1300 mAh) is the only one of 278 forum logs from 0.4 up.
LOW_MAH_SHARE = 0.5
HEIGHT_SOURCE_TITLE = "EKF height source is not the barometer"
HEIGHT_OFF_M, HEIGHT_OFF_S = 2.0, 5.0  # design choice
HEIGHT_SOURCE_BLIND_TITLE = "The rangefinder is the EKF's height source and reads far too low"
# Design choice: RANGE_CHECK_M off the ground by the barometer, and half of that by the GPS, for RANGE_CHECK_S, in RANGE_LOW_SHARE of
# which every rangefinder that looks down reads less than RANGE_LOW of that height and calls it good. Of the 11 forum logs that fly on
# EK3_SRC1_POSZ 2 one does (137641_0: 0.05 m at 4.3 m). 119838_0 reads 0.9 m at a barometric 5.7 m indoors, without a GPS to tell
# which of the two is wrong; the next highest share is 0.3% (96600_0).
RANGE_CHECK_M, RANGE_CHECK_S, RANGE_LOW, RANGE_LOW_SHARE = 3.0, 5.0, 0.25, 0.9
RANGE_CLIMB_M, RANGE_MIN_M = 2.0, 0.2  # RNGFND1_MIN_CM defaults to 20
LOW_MAH_TITLE = "Low-battery failsafe fires with most of the pack left"
RATE_P_HIGH = 0.5  # above the usual valid range -> unusually high
RATE_P_FAR = 10.0  # times the default: a slip of the decimal point, as limits.FAR_FACTOR
# Design choice: ESCs take 1000 to 2000 us (esc-calibration, setting-up-for-tuning: "check ESC manual for fixed range or 1000us"). Of
# 1268 forum logs only 70128_0 (1520) is over 1200.
PWM_MIN_HIGH = 1300.0
_MULTIROTOR = {"copter", "heli", None}
# Design choice: a pack is outside MOT_BAT_VOLT_MAX/_MIN only when it is 2% beyond it (the
# 5th / 95th voltage percentile while armed), so sensor calibration error is not a finding.
VOLT_COMP_MARGIN = 0.02
# MOT_THST_EXPO default (AP_MOTORS_THST_EXPO_DEFAULT, AP_MotorsMulticopter.h).
THST_EXPO_DEFAULT = 0.65
# Design choice: a plane above AIRSPEED_MAX for this share of its flight flies outside its
# configured speed range. On the benchmark planes the share was 0.33-0.86 where the thread
# found the airspeed parameters wrong and at most 0.04 elsewhere.
AIRSPEED_OVER_MAX_FRACTION = 0.20
# Gusts and the height controller take any plane a few percent over. Design choice: the median speed while over is at least this
# many times AIRSPEED_MAX. Of 23 forum planes over it for a fifth of the flight five stay at 1.03 to 1.08, none labelled with its
# airspeed parameters; the lowest that is has 1.104 (142491_1).
AIRSPEED_FAR_OVER = 1.1
# Without a sensor the airspeed is an estimate. Design choice: one of more than twice the GPS speed at the same time is wrong
# unless the plane flies into a strong wind. That wind is a tailwind on the opposite course, so there the estimate has to stay
# under the GPS speed by half as much (AIRSPEED_WIND_BACK), or it is wrong. Of the 30 forum logs over the maximum one has it
# (91518_0, 41 against 14 m/s, and 4 less than the GPS speed on the way back); the others without a sensor in use have 0.73 or more.
AIRSPEED_GUESS_WRONG = 0.5
AIRSPEED_WIND_BACK = 0.5
AIRSPEED_GUESS_TITLE = "The airspeed estimate runs far above the speed flown"
# At twice SCALING_SPEED the speed scaler is at 0.5, the firmware's own lower limit unless AIRSPEED_MAX is above SCALING_SPEED
# (Plane::calc_speed_scaler, Plane-4.6.2). Median airspeed at or above AIRSPEED_MIN over SCALING_SPEED in 376 forum
# logs: 2.4 to 3.3 on the three planes whose thread blames it, at most 1.98 on the others.
SCALING_SPEED_FAR = 2.0
# Design choice: a plane whose airspeed sensor read below AIRSPEED_MIN while the throttle output
# (CTUN.ThO) sat at THR_MAX, in flight, for this long without a break could not reach the slowest
# speed it was set to fly. Benchmark and 4 forum pools (29 plane logs): forum 143696 (an expert
# found it under-powered or too heavy, flying near the stall) holds it for 45.6 s; every other log
# for 2.3 s at most, during the launch. Synthetic airspeed (no sensor in use) is not judged.
# Not the speeding-up of a transition that the lift motors carry (QTUN) and that came to the speed within SPEED_REACHED_S of
# that stretch (72976_0, 79479_0); one that never got there stays (140907_0).
SLOW_FULL_THROTTLE_S, SPEED_REACHED_S = 10.0, 3.0
# The parameters ArduPilot's tuning guide has set before the first tuning flight (Mission
# Planner's initial parameter setup, https://ardupilot.org/copter/docs/tuning-process-instructions.html):
# rate PIDs, gyro filter, thrust curve, battery voltage range, acceleration limits, harmonic notch.
# PARM.Default (4.1 and later) holds the firmware default of each. Design choice: a copter with at
# least UNTUNED_MIN_PRESENT of them logged and none changed was never set up. Benchmark and 4 forum
# pools (53 copter logs): 3 logs have none changed (forum 146609 and 144361, where experts said the
# parameters were at defaults, and benchmark 144427); every other log has changed 4 or more.
INITIAL_TUNE_PARAMS = (
    "ATC_RAT_RLL_P", "ATC_RAT_RLL_I", "ATC_RAT_RLL_D",
    "ATC_RAT_PIT_P", "ATC_RAT_PIT_I", "ATC_RAT_PIT_D",
    "ATC_RAT_YAW_P", "ATC_RAT_YAW_I", "ATC_RAT_YAW_D",
    "INS_GYRO_FILTER", "MOT_THST_EXPO", "MOT_BAT_VOLT_MAX", "MOT_BAT_VOLT_MIN",
    "ATC_ACCEL_R_MAX", "ATC_ACCEL_P_MAX", "ATC_ACCEL_Y_MAX", "INS_HNTCH_ENABLE",
    "ATC_ACC_R_MAX", "ATC_ACC_P_MAX", "ATC_ACC_Y_MAX",  # their names since Copter 4.7
)  # fmt: skip
UNTUNED_MIN_PRESENT = 12
# Logs before 4.3 hold no defaults, so the values the source gives stand in for the settings that depend on propeller and battery
# alone. No propeller has these together: the guide pairs a 20 Hz gyro filter with 20 inch and 1100 deg/s/s with 10 inch.
SETUP_DEFAULTS = {
    "INS_GYRO_FILTER": 20.0, "MOT_BAT_VOLT_MAX": 0.0,
    "ATC_ACCEL_R_MAX": 110000.0, "ATC_ACCEL_P_MAX": 110000.0, "ATC_ACCEL_Y_MAX": 27000.0,
}  # fmt: skip
# PTUN.Param (the TUNE number) of the knob functions that write a rate P gain: 4 both, 49 roll, 46 pitch (ArduCopter/defines.h, 3.6.12
# to 4.6.3). Before 4.0 TUNE_LOW and TUNE_HIGH 0 write a 0 (Copter::tuning, 3.6.12); from 4.0 on both 0 switch the knob off.
TUNE_RATE_P = {"roll": (4, 49), "pitch": (4, 46)}
# INS_HNTCH_MODE 1: the notch follows the throttle (HarmonicNotchDynamicMode::UpdateThrottle).
NOTCH_MODE_THROTTLE = 1
NOTCH_MODE_ESC = 3
# INS_HNTCH_OPTS bit 1, a notch on every motor (HarmonicNotchFilterParams::Options::DynamicHarmonic). The bandwidth "should not
# be half the frequency" then but start at a quarter, "else oscillation and a poorer tune will result" (ArduPilot wiki,
# Throttle Based and ESC Telemetry Based Harmonic Notch Setup). Only half of FREQ and more is reported.
NOTCH_OPT_PER_MOTOR = 1 << 1
# Design choice: with this much flight the output's jump (NOISE_WARN) backs the wide notches. Of the twelve forum copters that have them
# 104971_2 does (0.17 over 8 s, labelled with these notches); the next has 0.02.
NOTCH_FLOWN_S = 5.0
# In throttle mode the option does nothing before 4.6 (AP_Vehicle::update_throttle_notch; its release notes: "Harmonic notch
# supports per-motor throttle-based harmonic notch").
NOTCH_THROTTLE_PER_MOTOR = (4, 6)
# Design choice: a throttle notch's REF at this many times MOT_THST_HOVER or more does not follow the
# motors through ordinary flight. On the real copter logs with a throttle notch REF is 0.7-1.4 times
# the hover throttle, except forum 139585_0 (1.0 against 0.31), whose helper named the reference.
NOTCH_REF_HOVER_RATIO = 2.0
# Design choice: MOT_THST_HOVER at this many times the measured hover throttle or more doubles the thrust the
# middle of the stick gives in Stabilize. Of 132 forum copters with a level hover in the log and the value above its
# floor, five are at 2.7-4.2 and every other one at 1.65 or less.
HOVER_SET_RATIO = 2.0
# Firmware default of PSC_ACCZ_IMAX, in tenths of a percent of throttle (POSCONTROL_ACC_Z_IMAX, AC_PosControl.cpp).
ACCZ_IMAX = 800.0
# MOT_SPIN_MIN: the parameter documentation calls 0.15 the default and 0.25 "High"; above 0.3 the firmware refuses to
# arm (AP_MotorsMulticopter.cpp). Design choice: reported only when a motor sat on that floor for this share of the
# flight, a second at least, while the others carried the craft and it was not tumbling, so that the lost room is seen and not assumed. All
# motors on the floor is a closed throttle (a landing). Of four forum logs at 0.25 or more, 83840_0 has 0.15 (21 s),
# 140907_0 0.04, 142278_0 0.02 and 135358_0 0.4 s in a tip-over. From SPIN_MIN_RAISED, a third over the default, it takes SPIN_FLOOR_LONG
# of the flight: 134455_0 (0.24, labelled too high) has 0.30, and of the other logs only 73859_0, 72938_0 and 142218_0 reach it.
SPIN_MIN_HIGH = 0.25
SPIN_MIN_RAISED, SPIN_FLOOR_LONG = 0.2, 0.2
SPIN_FLOOR_SHARE, SPIN_FLOOR_S, SPIN_FLOOR_US, SPIN_FLOOR_LEAN_DEG = 0.05, 1.0, 2.0, 30.0
# With the floor at any value, a craft that needs little thrust runs out of room below: at a low throttle the mixer can slow no
# motor any further, so a roll or pitch demand has only half of its effect. Design choice: the lean error grows from under
# FLOOR_CALM_DEG to FLOOR_LOST_DEG or more while a motor is on the floor, no motor is above FLOOR_OTHERS_MAX and the rate
# controller asks for FLOOR_DEMAND of its full output, and is gone again FLOOR_BACK_S later (a failed part does not heal);
# FLOOR_LOST_TIMES times in a log. Of 256 forum copters 141307_0 and 83840_0 (both labelled MOT_SPIN_MIN too high) and
# 130062_0 (overpowered) do this three times or more.
FLOOR_CALM_DEG, FLOOR_LOST_DEG, FLOOR_OTHERS_MAX, FLOOR_DEMAND = 10.0, 30.0, 0.6, 0.3
FLOOR_LEAD_S, FLOOR_PEAK_S, FLOOR_BACK_S, FLOOR_LOST_TIMES = 1.5, 0.6, 3.0, 3
# Lower than this a copter that tips against the ground is another fault (105866_0, motors in the wrong order), and a helicopter may
# be standing.
FLOOR_ALOFT_M = 2.0
# EK3_SRC1_POSZ values (EKF sources wiki: 1 Baro, 2 RangeFinder, 3 GPS, 4 Beacon, 6 ExternalNav).
HEIGHT_SRC_BARO, HEIGHT_SRC_RANGEFINDER = 1, 2
HEIGHT_SRC_GPS = 3  # None = unknown kind, still evaluate
# EK3_SRC1_YAW values (SourceYaw, libraries/AP_NavEKF/AP_NavEKF_Source.h): 0 None, 1 Compass, 2 GPS, 3 GPS with compass fallback,
# 6 ExternalNav, 8 GSF. Those that work without a compass:
YAW_SOURCE_NAMES = {
    0: "None",
    1: "Compass",
    2: "GPS",
    3: "GPS with compass fallback",
    6: "ExternalNav",
    8: "GSF",
}
COMPASSLESS_YAW_SOURCES = {2, 3, 6, 8}
NO_COMPASS_TITLE = "The autopilot found no compass, and the EKF takes its heading from one"
# AP_Logger LogEvent EKF_YAW_RESET. Design choice: when that reset happened in flight on a compass-less
# copter with no yaw source, the risk the finding names (the heading jumps once the EKF finds it) was
# observed, so it is critical and placed at the reset. Benchmark 138886_0: 166 deg jump at 267.7 s,
# then a 49 deg roll against a 20 deg target.
# The reset itself moves nothing: the attitude controller shifts its target with the heading
# (AC_AttitudeControl::inertial_frame_reset, Copter-4.3.6). So it is a warning when the lean error then stayed
# under ArduCopter's 15 deg "controlled" limit (THRUST_LOSS_CHECK_ANGLE_DEVIATION_CD) in a mode where the pilot
# leans the copter (Stabilize, Acro, AltHold). Modes that fly to a position steer by the wrong heading before
# the jump, with no lean error to show for it, and stay critical.
EKF_YAW_RESET_EV = 62
YAW_JUMP_WINDOW_S = 1.0
YAW_RESET_LEAN_DEG, YAW_RESET_SETTLE_S = 15.0, 2.0
PILOT_LEAN_MODES = {0, 1, 2}

DEAD_INTEGRATOR_TITLE = "Rate integrator switched off"
UNTUNED_TITLE = "Initial tuning parameters never set"
LOW_ANGLE_GAIN_TITLE = "Angle gain below its documented range"
# AHRS_ORIENTATION value that makes the firmware use AHRS_CUSTOM_ROLL/PIT/YAW (AP_AHRS.cpp, Copter-3.6.8).
ORIENTATION_CUSTOM = 100
# From 4.2 on: AHRS_ORIENTATION 101 and 102 (ROTATION_CUSTOM_1 and _2) take the angles of CUST_ROT1_* and CUST_ROT2_*,
# which a compass can use too (AP_CustomRotations.cpp; AP_AHRS::init converts an old 100 to 101).
CUSTOM_ROTATIONS = (
    (ORIENTATION_CUSTOM, "AHRS_CUSTOM_", ("ROLL", "PIT", "YAW")),
    (101, "CUST_ROT1_", ("ROLL", "PITCH", "YAW")),
    (102, "CUST_ROT2_", ("ROLL", "PITCH", "YAW")),
)
COMPASS_ORIENT = ("COMPASS_ORIENT", "COMPASS_ORIENT2", "COMPASS_ORIENT3")
FLYBAR_TITLE = "Rate P and D gains too high for a flybar head"
COLLECTIVE_RANGE_TITLE = "Collective range leaves the swashplate no cyclic travel"
WEAK_PITCH_TITLE = "Pitch control too weak: elevator barely used"
WEAK_ROLL_TITLE = "Roll control too weak: slow to turn with aileron travel to spare"
# AP_MotorsHeli scales the collective from H_COL_MIN..H_COL_MAX onto the servos' 1000-2000 us, adds the
# cyclic on top and holds the sum inside that travel. H_SW_TYPE (H_SWASH_TYPE up to 3.6) 1 (H1) drives the collective on its own servo.
SWASH_PWM_MIN, SWASH_PWM_MAX = 1000.0, 2000.0
H_SW_TYPE_H1 = 1
# From Copter 4.2 a helicopter needs its blade angles at H_COL_MIN and H_COL_MAX. The firmware turns H_COL_LAND_MIN into a share of
# the collective's travel with them (AP_MotorsHeli_Single::calculate_scalars), lets no mode that holds the height go below
# it in a hover or a landing (Copter::should_use_landing_swash) and takes a craft that stays on it for landed
# (land_detector.cpp). Left at their -90 and 90 deg the default -2 deg is 49% of the travel, where many helicopters hover. The
# firmware refuses to arm with those two values, but only while the parameter arming check is on. Documented ranges: -20 to 0 and
# 5 to 20 deg (@Range, AP_MotorsHeli.cpp). https://ardupilot.org/copter/docs/traditional-helicopter-swashplate-setup.html
COL_ANG_LOWEST, COL_ANG_HIGHEST = -30.0, 30.0
COL_ANG_DEFAULTS = (-90.0, 90.0)
COLLECTIVE_ANGLE_TITLE = "Collective pitch angles never measured"
# Design choice: a land event this far above the take-off point is no landing (baro height at a landing drifts by less).
LAND_ALOFT_M = 10.0
# ... and one after which it goes on down by this much within this time (a roof is a landing place too).
LAND_FALL_M, LAND_FALL_S = 3.0, 10.0
HAND_MODES = {0, 1}  # STABILIZE and ACRO: the collective follows the stick
AUTOROTATE = 26  # Copter mode: it lowers the collective on purpose
EV_DISARMED, EV_LAND_COMPLETE, EV_NOT_LANDED = 11, 18, 28  # LogEvent, AP_Logger.h
LANDED_ALOFT_TITLE = "Landing detected in the air"
COLLECTIVE_FLOOR_TITLE = "Lowest collective in flight set above the hover collective"
# The same floor had other names before 4.2: H_COL_MID in 4.0 and 4.1, H_LAND_COL_MIN (a tenth of a percent of the travel) up to
# 3.6 (AP_MotorsHeli_Single::move_actuators, calculate_scalars). It holds until the helicopter has moved at 2.5 m/s for 2 s
# (HELI_DYNAMIC_FLIGHT_SPEED_MIN, heli.cpp; 5 m/s in 3.5). Design choice: the median collective of at least FLOOR_HAND_S flown by
# hand, upright and at under FLOOR_LEVEL_MS up or down (no descent, autorotation or inverted flight), is below it, or the height controller asked for less for FLOOR_HELD_S while the helicopter, slower than that and
# FLOOR_ALOFT_M up, sank at under FLOOR_SINK_MS. Over the forum helicopters: 31 s and 57 s in 75270_0 and 68137_0,
# 3 s or less in every other one whose blade angles are entered.
DYNAMIC_FLIGHT_MS = 2.5
FLOOR_SINK_MS, FLOOR_HAND_S, FLOOR_HELD_S = 0.5, 5.0, 10.0
FLOOR_LEVEL_MS, FLOOR_UPRIGHT_DEG = 0.5, 45.0
# A rotor whose speed is held loses at most 1% from low to high collective in flight in 13 of 14 forum helicopters with a
# governor at work, the ESC's or ArduPilot's (H_RSC_MODE 2 and 4, AP_MotorsHeli_RSC.cpp), and 4% in the other. Design choice:
# ROTOR_SAG of the speed lost between the lowest and the highest tenth of the collective it flew on for ROTOR_BIN_S each, after the
# run-up (13%, 21% and 27% in 111928_0, 129104_0 and 132302_0).
# In mode 4 the firmware calls a rotor H_RSC_GOV_RANGE (100 rpm) below H_RSC_GOV_RPM an underspeed fault. Only that is a warning:
# the two forum helicopters whose speed sags without a governor had another main fault.
ROTOR_SPEED_TITLE = "Rotor speed not held in flight"
ROTOR_SAG, ROTOR_BIN_S = 0.10, 5.0
EV_RUNUP_COMPLETE, EV_BELOW_CRITICAL, EV_INTERLOCK_OFF = 58, 59, 56  # LogEvent, AP_Logger.h
RSC_MODES = {
    1: "the transmitter channel",
    2: "a fixed setpoint",
    3: "the throttle curve",
    4: "the governor",
}
# AC_AutoTune_Heli::test_run gives up once the next test frequency leaves AUTOTUNE_FRQ_MIN..AUTOTUNE_FRQ_MAX (10 and 70 rad/s).
AUTOTUNE_RANGE_MSG = "AutoTune: Exceeded frequency range"
AUTOTUNE_RANGE_TITLE = "Helicopter AutoTune ran out of its frequency range"
# AC_PosControl limits the horizontal acceleration to what ANGLE_MAX (or a smaller PSC_ANGLE_MAX) gives, so the speed ends where
# the drag equals it. Design choice: in AUTO, GUIDED or RTL the lean target stays at LEAN_AT_LIMIT of the limit for
# LEAN_LIMIT_S on end, the craft itself leans LEAN_FOLLOWED of it, and it flies the way it is asked to at LEAN_ALONG_MS or more but
# LEAN_SHORT_MS or more slower than asked (one that hangs in a tree or flies the other way has another fault). Among 141 forum flights in these modes
# the longest such run is 30 to 36 s in 146624_0 and 146624_1 and 7 s in 132302_0, 4 s or less in the others.
LEAN_LIMIT_TITLE = "Lean angle limit holds the speed down"
LEAN_AT_LIMIT, LEAN_LIMIT_S, LEAN_SHORT_MS = 0.97, 5.0, 1.0
LEAN_FOLLOWED, LEAN_ALONG_MS = 0.7, 1.0
ROUTE_MODES = {3, 4, 6}  # AUTO, GUIDED, RTL
# A plane whose first loss of control is in pitch while the autopilot hardly used the elevator. The
# elevator command (AETR.Elev, centidegrees, constrained to +-4500 in AP_PitchController::_get_rate_out)
# follows the error in every loss, so a full elevator proves nothing (a stall, a broken linkage and a
# reversed servo all fill it); an elevator that stays small while the nose is far off target and not
# coming back is a loop too weak to use the authority it had. Design choice: median travel toward the
# target below ELEVATOR_USED_MAX over the loss, at AIRSPEED_MIN or faster, the nose turning toward the
# target at less than ELEVATOR_RESPONSE_MAX of the rate the controller asked for. In all 47 plane logs
# of the benchmark and forum pools ten lose pitch first: -0.07 to 0.17 on 117787_0, 117787_1, 142491_0,
# 102244_0 and 128317_1 (whose pilot reported an elevator that did not pull the plane out of a dive);
# 0.40 on 106039_0, which was turning as asked; 0.99 or more on three; the tenth was in a VTOL mode.
# Pitch is judged over a loss only: in ordinary flight the nose follows the flight path, not the demanded rate alone.
ELEVATOR_FULL_SCALE = 4500.0
ELEVATOR_USED_MAX = 0.25
ELEVATOR_RESPONSE_MAX = 0.5
# Roll before any loss of it: the controller asks for the angle error over RLL2SRV_TCONST (AP_RollController::get_servo_out),
# limited to RLL2SRV_RMAX when that is set. Design choice: over ROLL_WEAK_S in which it asked for ROLL_ASKED_DPS or more, at
# AIRSPEED_MIN or faster and up to an error of ROLL_LOST_DEG, the wing turned at under ELEVATOR_RESPONSE_MAX of that rate (best
# fit over lags up to ROLL_LAG_S) on under AILERON_USED_MAX of the aileron (median). The median of 62 forum planes is 0.85; the
# next above the limit is 0.58 (120353_0). A flight that ends in a stall is left out: a stalled wing does not answer either.
ROLL_ASKED_DPS, ROLL_ASKED_MAX_DPS = 15.0, 60.0
ROLL_LAG_S, ROLL_STEP_S, ROLL_GAP_S = 0.5, 0.1, 0.3
ROLL_LOST_DEG = 45.0
ROLL_WEAK_S = 3.0
AILERON_USED_MAX = 0.5
# What held it back is named from the log. AUTOTUNE lowers P and D when the slew limiter trips (Actions
# LOWER_PD and IDLE_LOWER_PD, AP_AutoTune.cpp) and logs the gains it flies in ATRP, at 25 Hz while it
# runs. Design choice: it is named when the pitch P is down to half or less of what the session began
# with (one full step is about half; 102244_0 had two and flew on 0.27 of it).
AUTOTUNE_CUT_MAX = 0.5
AUTOTUNE_LOG_GAP_S = 1.0
# SRV_Channel functions: elevon left/right and V-tail left/right are driven by
# (pitch +- roll or yaw) x MIXING_GAIN (Plane::channel_function_mixer, ArduPlane/servos.cpp).
MIXED_ELEVATOR_FUNCTIONS = {77, 78, 79, 80}


def _p(params: dict[str, float], name: str) -> float | None:
    v = params.get(name)
    return float(v) if v is not None and np.isfinite(v) else None


def _tilt_deg(roll: float, pitch: float) -> float:
    """Angle between the vertical and the z axis of something rolled and pitched by these degrees."""
    return float(np.degrees(np.arccos(np.cos(np.radians(roll)) * np.cos(np.radians(pitch)))))


def _throttle_notch_reference(log: FlightLog) -> list[Finding]:
    """A throttle-tracking harmonic notch whose reference throttle is far above the hover throttle.

    AP_Vehicle::update_throttle_notch sets the notch to FREQ * sqrt(throttle / REF), and the
    filter never goes below FREQ * FM_RAT; the REF documentation asks for the hover throttle.
    With REF at twice the hover throttle or more (1, its default, is the usual case), the notch
    sits at its lowest frequency through hover and ordinary flight instead of following the motors.
    """
    p = log.params
    hover = _p(p, "MOT_THST_HOVER")
    # MOT_THST_HOVER is stale when learning is off: the throttle actually flown must agree.
    times, tho = log.series("CTUN", "ThO")
    flying = log.flying_mask(times)
    if flying is not None:
        tho = tho[flying]
    tho = tho[np.isfinite(tho)]
    flown = float(np.median(tho)) if tho.size else None
    out: list[Finding] = []
    for pre in ("INS_HNTCH_", "INS_HNTC2_"):
        ref = _p(p, pre + "REF")
        if not _p(p, pre + "ENABLE") or _p(p, pre + "MODE") != NOTCH_MODE_THROTTLE or not ref or not hover:
            continue
        if ref < NOTCH_REF_HOVER_RATIO * hover or (flown is not None and ref < NOTCH_REF_HOVER_RATIO * flown):
            continue
        freq = _p(p, pre + "FREQ")
        least = (freq or 0.0) * p.get(pre + "FM_RAT", 1.0)
        here = f", {least:.0f} Hz here" if least > 0 else ""
        out.append(
            make_finding(
                "param_audit",
                Severity.WARN,
                f"Throttle notch does not track: {pre}REF is {ref:.2f}",
                f"{pre}MODE is 1 (throttle), so the notch frequency is {pre}FREQ x sqrt(throttle / {pre}REF), held "
                f"at its minimum ({pre}FREQ x {pre}FM_RAT{here}) below that; without the TreatLowAsMin option the filter fades "
                f"the notch out there instead. {pre}REF should be the hover throttle; it is {ref:.2f} against a hover "
                f"throttle of {hover:.2f} (MOT_THST_HOVER), so at hover and in ordinary flight the notch sits at or "
                "below its minimum frequency instead of following the motor noise.",
                recommendation=f"Set {pre}REF to the hover throttle ({hover:.2f}) and {pre}FREQ to the noise frequency "
                "measured at hover (see recommend_tuning).",
                message_types=["PARM"],
                samples={"reference": round(ref, 3), "hover_throttle": round(hover, 3)},
            )
        )
    return out


def _output_swung(log: FlightLog) -> tuple[str, float, float] | None:
    """(axis, rms jump, logging rate) of a copter's roll or pitch output over NOISE_WARN, from NOTCH_FLOWN_S of flight on."""
    if log.meta.vehicle_kind != "copter":
        return None  # a QuadPlane's outputs also cover the wing
    found = []
    for axis, field in (("roll", "ROut"), ("pitch", "POut")):
        t, out = log.series("RATE", field)
        flying = log.flying_mask(t)
        if flying is not None and flying.any():
            jump = _jump_level(t[flying], out[flying], NOTCH_FLOWN_S)
            if jump is not None and jump >= NOISE_WARN:
                found.append((axis, jump, 1.0 / float(np.median(np.diff(t)))))
    return max(found, key=lambda f: f[1], default=None)


def _wide_motor_notches(log: FlightLog) -> list[Finding]:
    """A harmonic notch on every motor with the bandwidth meant for a single one."""
    p = log.params
    escs = sum(bool(np.any(log.series("ESC", "RPM", i)[1] > 0)) for i in log.instances("ESC"))
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    throttle_per_motor = m is not None and (int(m[1]), int(m[2])) >= NOTCH_THROTTLE_PER_MOTOR
    out: list[Finding] = []
    swung = _output_swung(log)
    for pre in ("INS_HNTCH_", "INS_HNTC2_"):
        freq, width, mode = _p(p, pre + "FREQ"), _p(p, pre + "BW"), _p(p, pre + "MODE")
        per_motor = int(_p(p, pre + "OPTS") or 0) & NOTCH_OPT_PER_MOTOR
        follows = (mode == NOTCH_MODE_THROTTLE and throttle_per_motor) or (
            mode == NOTCH_MODE_ESC and escs > 1
        )
        if (
            not _p(p, pre + "ENABLE")
            or not _p(p, pre + "REF")
            or not per_motor
            or not follows
            or not freq
            or not width
        ):
            continue
        if width < freq // 2:  # half of an odd FREQ is entered as a whole number
            continue
        out.append(
            make_finding(
                "param_audit",
                Severity.INFO if swung is None else Severity.WARN,
                f"Notch on every motor too wide: {pre}BW is {width:.0f} at {pre}FREQ {freq:.0f}",
                f"{pre}OPTS puts a notch on each motor, and {pre}BW is half of {pre}FREQ or more, the width for a single notch. Every "
                "notch delays the gyro signal, a wide one more, so together they take away the margin the rate controller needs: "
                "the craft can wobble or oscillate on gains that were fine before."
                + (
                    f" In this flight the {swung[0]} output of the rate controller did jump, by {swung[1]:.0%} of its range (rms) from one 0.1 s "
                    "to the next. That fits, but gains that are too high look the same"
                    + (
                        f", and RATE at {swung[2]:.0f} Hz is too slow to tell the frequency."
                        if swung[2] < TONE_TRUE_HZ
                        else "."
                    )
                    if swung
                    else ""
                ),
                recommendation=f"Set {pre}BW to a quarter of {pre}FREQ ({freq / 4:.0f}) and check the noise and the delay again with a "
                "post-filter log in the ArduPilot Filter Tool.",
                message_types=["PARM"] if swung is None else ["PARM", "RATE"],
                samples={"bandwidth_hz": width, "frequency_hz": freq}
                | ({"output_jump": round(swung[1], 3)} if swung else {}),
            )
        )
    return out


def _hover_throttle_too_high(log: FlightLog) -> list[Finding]:
    """MOT_THST_HOVER far above the throttle the copter hovers on.

    Mode::get_pilot_desired_throttle gives it at mid stick. AC_PosControl::update_z_controller adds the vertical
    acceleration PID to it; at a mode change set_accel_throttle_I_from_pilot_throttle hands the flown throttle to the
    integrator, so no jump follows unless the difference is over the integrator's limit.
    """
    hover, param = measured_hover(log), _p(log.params, "MOT_THST_HOVER")
    # At OVERPOWERED_HOVER or less the motors check reports the copter itself: no setting reaches that low.
    if hover is None or param is None or hover[0] <= OVERPOWERED_HOVER or param < HOVER_SET_RATIO * hover[0]:
        return []
    level, start, end = hover
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"Hover throttle set too high: MOT_THST_HOVER is {param:.2f}, it hovers at {level:.2f}",
            f"The copter hovers at {level:.0%} throttle (median CTUN.ThO in level flight), but MOT_THST_HOVER says "
            f"{param:.0%}. In Stabilize the middle of the throttle stick gives that value, "
            f"{param / level:.1f} times the thrust it needs, so the copter climbs hard there. AltHold, Loiter, Auto, RTL and "
            "Land add their corrections to it, and "
            + (
                "the first correction they may make is smaller than the difference, so the copter shoots up until the "
                "integrator has caught up. "
                if param - level > (_p(log.params, "PSC_ACCZ_IMAX") or ACCZ_IMAX) / 1000.0
                else "their integrator has to hold the difference. A mode change in flight hands it the throttle flown, so the "
                "change itself need not show a jump. "
            )
            + "The firmware corrects the value only in a level hover in one of these modes, so it stays wrong after "
            "flights in Stabilize or short ones.",
            recommendation=f"Set MOT_THST_HOVER to {max(level, THST_HOVER_MIN):.3g} and keep MOT_HOVER_LEARN at 2, then hover in AltHold for "
            "half a minute and land; the learned value is saved on disarm.",
            time_start_s=start,
            time_end_s=end,
            message_types=["PARM", "CTUN", "BARO"],
            samples={"hover_param": round(param, 3), "hover_throttle": round(level, 3)},
        )
    ]


def _hover_throttle_below_floor(log: FlightLog) -> list[Finding]:
    """MOT_THST_HOVER set below the least hover throttle the firmware uses: the copter is stronger than it can be told."""
    param, hover = _p(log.params, "MOT_THST_HOVER"), measured_hover(log)
    # The motors check reports the copter that was seen to hover that low.
    if not param or param >= THST_HOVER_MIN - 0.001 or (hover is not None and hover[0] <= OVERPOWERED_HOVER):
        return []
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"Hover throttle set below the firmware's minimum: MOT_THST_HOVER is {param:.3g}",
            f"MOT_THST_HOVER is {param:.3g}, but the firmware uses no less than {THST_HOVER_MIN:.3g} whatever is set "
            "(AP_MotorsMulticopter::get_throttle_hover), and hover learning never stores less. A copter that really hovers "
            "there gets too much thrust the moment AltHold, Loiter, Auto, RTL or Land takes over and climbs away until the "
            "integrator has caught up"
            + (f"; in this log it hovers at {hover[0]:.0%}." if hover is not None else ".")
            + " The motors never turn slower than MOT_SPIN_MIN in flight"
            + (f" ({log.params['MOT_SPIN_MIN']:.2f} here)" if "MOT_SPIN_MIN" in log.params else "")
            + ", so on a very light copter that alone may be enough to lift it.",
            recommendation="Find the lowest output at which all motors turn reliably with the motor test and set MOT_SPIN_ARM "
            "just below and MOT_SPIN_MIN just above it. Measure the hover throttle in a short Stabilize hover. If it is "
            f"still under {THST_HOVER_MIN:.3g}, add weight or fit smaller props or a battery with fewer cells before using AltHold.",
            message_types=["PARM"],
            samples={"hover_param": round(param, 3), "firmware_minimum": THST_HOVER_MIN},
        )
    ]


def _spin_min_too_high(log: FlightLog) -> list[Finding]:
    """Motors that sat on MOT_SPIN_MIN in flight: a value ArduPilot calls high, or attitude lost there again and again."""
    from .attitude import height_over_takeoff
    from .esc import _motor_setup
    from .thrust_loss import on_motor_range

    if not log.has("RCOU") or (setup := _motor_setup(log)) is None:
        return []
    channels, pmin, pmax, spin_min = setup
    channels = [c for c in channels if c in log.fields("RCOU")]
    t, outs = log.series_many("RCOU", channels)
    flying = log.flying_mask(t)
    if t.size < 2 or not outs or flying is None:
        return []
    floor = pmin + spin_min * (pmax - pmin)
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if not ta.size:
        return []
    upright = np.interp(t, ta, np.maximum(np.abs(roll), np.abs(pitch))) <= SPIN_FLOOR_LEAN_DEG
    pwm = np.array([on_motor_range(log, c, v) for c, v in zip(channels, outs, strict=True)])
    # Below the floor a motor is spooling or stopped, not limited by it.
    on_floor = np.abs(pwm - floor) <= SPIN_FLOOR_US
    height = height_over_takeoff(
        log, t
    )  # standing at idle before the firmware sees the landing is not flight
    up = np.ones(t.size, dtype=bool) if height is None else np.abs(height) > 1.0
    held = flying & up & upright & on_floor.any(axis=0) & (np.median(pwm, axis=0) > floor + SPIN_FLOOR_US)
    total = float(np.count_nonzero(held) * np.median(np.diff(t)))
    share = float(np.count_nonzero(held)) / max(int(np.count_nonzero(flying)), 1)
    high = total >= SPIN_FLOOR_S and (
        (spin_min >= SPIN_MIN_HIGH - 0.005 and share >= SPIN_FLOOR_SHARE)
        or (spin_min >= SPIN_MIN_RAISED - 0.005 and share >= SPIN_FLOOR_LONG)
    )
    name = "Q_M_SPIN_MIN" if log.meta.vehicle_kind == "plane" else "MOT_SPIN_MIN"
    lost = _lost_on_the_floor(log, t, (pwm - pmin) / (pmax - pmin), spin_min, flying)
    if not high and lost:
        return [
            make_finding(
                "param_audit",
                Severity.WARN,
                f"Attitude lost {len(lost)} times with a motor at its minimum output ({name} {spin_min:.2f})",
                f"At {', '.join(f'{a:.1f}' for a, _ in lost)} s the lean error jumped to {', '.join(f'{e:.0f}' for _, e in lost)} deg "
                f"and came back within {FLOOR_BACK_S:.0f} s. Each time at least one motor was at the floor {name} sets "
                f"({spin_min:.2f} of its range, {floor:.0f} us) and none was above {FLOOR_OTHERS_MAX:.0%}, while the rate controller "
                "asked for a strong correction. At such a low throttle the motors on the light side cannot be slowed any further, "
                "so the correction comes out too weak and the craft swings. It has far more thrust than it needs, or the floor "
                "is higher than its motors need.",
                recommendation=f"Find the lowest output at which every motor turns reliably (motor test, no propellers) and set "
                f"{name.replace('MIN', 'ARM')} just under and {name} just above it. Raising ATC_THR_MIX_MAN lets the mixer add throttle to "
                "keep attitude control. On a very light or strong craft add weight or fit smaller props or a battery with "
                "fewer cells, and tune the rate gains again afterwards.",
                time_start_s=lost[0][0],
                time_end_s=lost[-1][0] + FLOOR_BACK_S,
                message_types=["ATT", "RCOU", "RATE", "PARM"],
                samples={
                    "spin_min": round(spin_min, 3),
                    "times": len(lost),
                    "peak_error_deg": round(max(e for _, e in lost), 1),
                },
            )
        ]
    if not high:
        return []
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"Minimum motor output set high: {name} is {spin_min:.2f}",
            f"No motor may run below {spin_min:.0%} of its output range in flight ({name}; the default is 0.15 and ArduPilot "
            f"calls 0.25 high). In this flight at least one motor was held at that floor ({floor:.0f} us) for {total:.1f} s in "
            "total while the others carried the craft. A motor on its floor cannot be slowed any further, so the roll, pitch or yaw correction that asked for it "
            "comes out weaker than the controller expects, and the craft can swing or fail to descend.",
            recommendation=f"Lower {name} as far as the motors still turn reliably (0.15 is the default; keep it above "
            f"{name.replace('MIN', 'ARM')}), test it without propellers, and tune the rate gains again afterwards.",
            time_start_s=float(t[held][0]),
            time_end_s=float(t[held][-1]),
            message_types=["PARM", "RCOU"],
            samples={"spin_min": round(spin_min, 3), "at_floor_s": round(total, 1)},
        )
    ]


def _lost_on_the_floor(
    log: FlightLog, t: np.ndarray, out: np.ndarray, spin_min: float, flying: np.ndarray
) -> list[tuple[float, float]]:
    """(time, peak lean error) of each recovered loss of attitude at a motor's floor; [] under FLOOR_LOST_TIMES of them."""
    from .attitude import height_over_takeoff

    tr, demand = log.aligned("RATE", ["ROut", "POut"])
    ta, angles = log.aligned("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    if log.meta.vehicle_kind != "copter" or not tr.size or not ta.size:
        return []
    asked = np.interp(t, tr, np.maximum(np.abs(demand["ROut"]), np.abs(demand["POut"])))
    error = np.maximum(
        np.abs(wrap_180(angles["Roll"] - angles["DesRoll"])), np.abs(angles["Pitch"] - angles["DesPitch"])
    )
    height = height_over_takeoff(log, t)
    if height is None:
        return []
    slack = 0.01  # RCOU is a whole microsecond, and a motor under the floor is stopped
    at_floor = np.abs(out.min(axis=0) - spin_min) <= slack
    lost: list[tuple[float, float]] = []
    for at in t[
        flying
        & at_floor
        & (height >= FLOOR_ALOFT_M)
        & (out.max(axis=0) <= FLOOR_OTHERS_MAX)
        & (asked >= FLOOR_DEMAND)
    ].tolist():
        if lost and at - lost[-1][0] <= FLOOR_LEAD_S:
            continue
        before = error[(ta >= at - FLOOR_LEAD_S) & (ta < at)]
        during = error[(ta >= at) & (ta <= at + FLOOR_PEAK_S)]
        after = error[(ta > at + FLOOR_PEAK_S) & (ta <= at + FLOOR_BACK_S)]
        if min(before.size, during.size, after.size) == 0:
            continue
        if before.min() < FLOOR_CALM_DEG and during.max() >= FLOOR_LOST_DEG and after.min() < FLOOR_CALM_DEG:
            lost.append((float(at), float(during.max())))
    return lost if len(lost) >= FLOOR_LOST_TIMES else []


def _angle_gains(p: dict[str, float]) -> list[Finding]:
    """Roll or pitch angle gain below the range ArduPilot documents for it.

    Not Copter 3.3's STB_xxx_P, the same gain: the one forum log with a low one (25518_0) crashed on a weak motor.
    """
    low = {
        k: v
        for k in ("ATC_ANG_RLL_P", "ATC_ANG_PIT_P")
        if (v := _p(p, k)) is not None and v < ANGLE_P_MIN - 0.005
    }
    if not low:
        return []
    named = ", ".join(f"{k}={v:.1f}" for k, v in low.items())
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"{LOW_ANGLE_GAIN_TITLE} ({named})",
            f"{named}: ArduPilot documents {ANGLE_P_MIN:.0f} to 12 for this gain, with a default of 4.5. Below it the "
            "vehicle turns back to the demanded angle so slowly that a disturbance can carry it a long way off.",
            recommendation="Go back to the default (4.5) on both axes, tune the rate gains first, then run AUTOTUNE.",
            message_types=["PARM"],
            samples={k: round(v, 3) for k, v in low.items()},
        )
    ]


def _flybar_gains(p: dict[str, float]) -> list[Finding]:
    """Helicopter with a flybar whose roll or pitch rate loop also has P or D gain.

    "The flybar is a mechanical version of the rate PID loop. So flybar is tuned using only FF in pitch and roll. The rate D
    and P gains are left set to zero for flybar." https://ardupilot.org/copter/docs/traditional-helicopter-manual-tuning.html
    """
    gains = {k: v for a in ("RLL", "PIT") for g in "PD" if (v := p.get(k := f"ATC_RAT_{a}_{g}", 0.0)) > 0}
    if p.get("H_FLYBAR_MODE") != 1 or not gains:
        return []
    given = ", ".join(f"{k} {v:.3g}" for k, v in gains.items())
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            FLYBAR_TITLE,
            f"H_FLYBAR_MODE is 1, and {given}. The flybar already corrects the rotor's turn rate by itself, so ArduPilot's "
            "helicopter guide leaves the roll and pitch rate P and D at zero on such a head and tunes the feed-forward alone. "
            "Two rate loops on one rotor work against each other, and the head can start to swing or shake.",
            recommendation="Set the roll and pitch ATC_RAT_xxx_P and _D to 0 and tune the feed-forward (ATC_RAT_xxx_FF, "
            "before Copter 4.2 _VFF) as the guide describes for flybar heads, starting at 0.22. If the head has no flybar, "
            "set H_FLYBAR_MODE to 0.",
            message_types=["PARM"],
            samples={k.lower(): round(v, 4) for k, v in gains.items()},
        )
    ]


def _rotor_runup(p: dict[str, float]) -> list[Finding]:
    """AP_MotorsHeli::arming_checks ("H_RUNUP_TIME too small"): the run-up must outlast the throttle ramp."""
    runup, ramp = _p(p, "H_RSC_RUNUP_TIME"), _p(p, "H_RSC_RAMP_TIME")
    if runup is None or ramp is None or runup > ramp:
        return []
    return [
        make_finding(
            "param_audit",
            Severity.INFO,
            f"Rotor run-up time too short: H_RSC_RUNUP_TIME is {runup:.0f} s, H_RSC_RAMP_TIME {ramp:.0f} s",
            "The firmware lets the helicopter lift off once H_RSC_RUNUP_TIME has passed. Set no longer than the throttle ramp, it "
            "counts the rotor as up to speed about when the throttle has finished rising. The rotor follows the throttle with a "
            "delay, so it can still be too slow to hold the helicopter. Current firmware refuses to arm like this.",
            recommendation="Time the rotor from interlock on to full speed and set H_RSC_RUNUP_TIME to that, at least one second longer "
            "than H_RSC_RAMP_TIME.",
            message_types=["PARM"],
            samples={"runup_s": runup, "ramp_s": ramp},
        )
    ]


def _landed_aloft(log: FlightLog) -> list[tuple[float, float]]:
    """(time, height) of every land event a flying helicopter logged LAND_ALOFT_M up before it went on down."""
    t, alt = log.series("CTUN", "Alt")
    events = [(float(e["timestamp"]), e.get("Id")) for e in log.get("EV")]
    disarms = [at for at, k in events if k == EV_DISARMED]  # disarming logs a land event of its own
    return [
        (at, float(alt[k - 1]))
        for at, event in events
        if event == EV_LAND_COMPLETE
        and not any(abs(at - d) < 1.0 for d in disarms)
        and (k := int(np.searchsorted(t, at))) > 0
        and alt[k - 1] >= LAND_ALOFT_M
        and alt[k - 1] - np.min(alt[k - 1 : np.searchsorted(t, at + LAND_FALL_S) + 1]) >= LAND_FALL_M
    ]


def _landed_in_the_air(log: FlightLog) -> list[Finding]:
    """Helicopter with believable blade angles that took itself for landed while it was up (LAND_ALOFT_M)."""
    aloft = _landed_aloft(log)
    if not aloft:
        return []
    at, height = aloft[0]
    given = {
        k: log.params[k]
        for k in ("H_COL_LAND_MIN", "H_COL_ANG_MIN", "H_COL_MID", "H_LAND_COL_MIN")
        if k in log.params
    }
    old = next(
        (k for k in ("H_COL_MID", "H_LAND_COL_MIN") if k in given and "H_COL_ANG_MIN" not in given), None
    )
    lower = (
        f"Lower {old}"
        if old
        else "Lower H_COL_LAND_MIN, and H_COL_MIN with H_COL_ANG_MIN if the blades cannot reach that angle,"
    )
    names = ", ".join(f"{k} {v:g}" for k, v in given.items())
    return [
        make_finding(
            "param_audit",
            Severity.CRITICAL,
            f"{LANDED_ALOFT_TITLE}, {height:.0f} m up",
            f"At t={at:.0f}s the autopilot logged that the helicopter had landed (EV LAND_COMPLETE) while it was {height:.0f} m up and "
            "still going down. The firmware takes a helicopter for landed when the collective stays at its lower limit and it "
            "hardly accelerates or sinks. In rising air, or when the lowest blade angle is too high to come down on, "
            f"that happens in flight too{f' ({names})' if names else ''}.",
            recommendation=f"{lower} until the "
            "helicopter comes down well before the collective reaches its limit. Until then watch every descent in RTL, LAND and AUTO "
            "and be ready to take over in Stabilize.",
            time_start_s=at,
            message_types=["EV", "CTUN", "PARM"],
            samples={"landed_at_height_m": round(height, 1), **{k.lower(): v for k, v in given.items()}},
        )
    ]


def _after_landing(log: FlightLog, t: np.ndarray) -> np.ndarray:
    """Where the last land event before ``t`` was LAND_COMPLETE: flying_mask leaves that in when no take-off was logged."""
    down = np.zeros(t.size, bool)
    for e in log.get("EV"):
        if e.get("Id") in (EV_LAND_COMPLETE, EV_NOT_LANDED):
            down[t >= float(e["timestamp"])] = e["Id"] == EV_LAND_COMPLETE
    return down


def _hover_by_hand(log: FlightLog, t: np.ndarray, out: np.ndarray, aloft: np.ndarray) -> float | None:
    """Median collective of a helicopter flown by hand, upright and level, for FLOOR_HAND_S or more."""
    ta, alt = log.series("CTUN", "Alt")
    tt, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    level = aloft & log.mode_mask(t, HAND_MODES) & ~_after_landing(log, t)
    if ta.size:
        level &= np.abs(np.interp(t + 1, ta, alt) - np.interp(t - 1, ta, alt)) < 2 * FLOOR_LEVEL_MS
    if tt.size:
        level &= np.interp(t, tt, np.maximum(np.abs(roll), np.abs(pitch))) < FLOOR_UPRIGHT_DEG
    return float(np.median(out[level])) if level.sum() * np.median(np.diff(t)) >= FLOOR_HAND_S else None


def _collective_floor(log: FlightLog) -> list[Finding]:
    """Helicopter whose lowest collective in a hover (DYNAMIC_FLIGHT_MS) is more than it hovers on."""
    p = log.params
    low, high = p.get("H_COL_ANG_MIN"), p.get("H_COL_ANG_MAX")
    bottom, top = p.get("H_COL_MIN", 0.0), p.get("H_COL_MAX", 0.0)
    if low is not None and high is not None and high > low:
        name, value = "H_COL_LAND_MIN", p.get("H_COL_LAND_MIN", -2.0)
        floor = (value - low) / (high - low)
    elif "H_LAND_COL_MIN" in p:
        name, value = "H_LAND_COL_MIN", p["H_LAND_COL_MIN"]
        floor = value / 1000
    elif "H_COL_MID" in p and top > bottom:
        name, value = "H_COL_MID", p["H_COL_MID"]
        floor = (value - bottom) / (top - bottom)
    else:
        return []
    floor = min(max(floor, 0.0), 1.0)
    t, (out, alt) = log.series_many("CTUN", ["ThO", "Alt"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 2:
        return []
    aloft = flying & (alt > FLOOR_ALOFT_M)
    period = float(np.median(np.diff(t)))
    hover = _hover_by_hand(log, t, out, aloft)
    held = aloft & ~_after_landing(log, t) & ~log.mode_mask(t, HAND_MODES | {AUTOROTATE}) & (out < floor)
    held &= np.interp(t + 1, t, alt) - np.interp(t - 1, t, alt) > -2 * FLOOR_SINK_MS
    gps = log.instances("GPS")
    tg, speed = log.series("GPS", "Spd", min(gps) if gps else None)
    if tg.size:
        held &= np.interp(t, tg, speed) < DYNAMIC_FLIGHT_MS
    held_s = float(held.sum() * period)
    below = hover is not None and hover < floor
    if not below and held_s < FLOOR_HELD_S:
        return []
    return [
        make_finding(
            "param_audit",
            Severity.CRITICAL,
            f"{COLLECTIVE_FLOOR_TITLE}: {name} is {value:g}",
            f"{name} {value:g} is {floor:.0%} of the collective's travel. In a hover or a landing no mode that holds the height goes "
            "below that, and a helicopter that stays on it is taken for landed."
            + (f" Flown by hand this one stayed up on a median of {hover:.0%} (CTUN.ThO)." if below else "")
            + (
                f" For {held_s:.0f} s in such a mode the height controller asked for less than that floor and the helicopter "
                "did not come down."
                if held_s >= FLOOR_HELD_S
                else ""
            )
            + " With that floor it does not come down when the controller asks for it, and it can relax its roll and pitch control as if "
            "landed while it is in the air.",
            recommendation="Set the blades with a pitch gauge. "
            + (
                "H_COL_LAND_MIN belongs a little below zero degrees, well under the hover collective."
                if name == "H_COL_LAND_MIN"
                else "H_COL_MID is the PWM at zero blade pitch, well under the hover collective."
                if name == "H_COL_MID"
                else "H_LAND_COL_MIN belongs well under the hover collective."
            )
            + " Do not fly a mode that holds the height, RTL included, before that.",
            message_types=["PARM", "CTUN", "MODE"],
            samples={
                name.lower(): value,
                "floor_share": round(floor, 2),
                "asked_below_floor_s": round(held_s, 1),
                **({"hover_collective": round(hover, 2)} if hover is not None else {}),
            },
        )
    ]


def _rotor_speed(log: FlightLog) -> list[Finding]:
    """Helicopter whose rotor slows as the collective rises, or never reaches the governor's speed (ROTOR_SAG)."""
    p = log.params
    field = next((f for f in ("rpm1", "RPM") if f in log.fields("RPM")), None)
    if field is None:
        return []
    t, rpm = log.series("RPM", field, next(iter(log.instances("RPM")), None))
    tc, out = log.series("CTUN", "ThO")
    flying = log.flying_mask(t)
    if flying is None or t.size < 2 or not tc.size:
        return []
    events = [
        (float(e["timestamp"]), e["Id"])
        for e in log.get("EV")
        if e.get("Id") in (EV_RUNUP_COMPLETE, EV_BELOW_CRITICAL, EV_INTERLOCK_OFF, EV_DISARMED)
    ]
    ready = np.zeros(t.size, bool)
    for k, (start, event) in enumerate(events):
        if event == EV_RUNUP_COMPLETE:
            end = next((at for at, e in events[k + 1 :] if e != EV_RUNUP_COMPLETE), t[-1])
            ready |= (t >= start) & (t <= end)
    use = flying & ready & (rpm > 0)
    share, period = np.interp(t, tc, out), float(np.median(np.diff(t)))
    bins = []
    for tenth in range(10):
        here = use & (share >= tenth / 10) & (share < tenth / 10 + 0.1 + (tenth == 9))
        if here.sum() * period >= ROTOR_BIN_S:
            bins.append((tenth, float(np.median(rpm[here]))))
    if not bins:
        return []
    (low, fast), (high, slow) = bins[0], bins[-1]
    flight = float(np.median(rpm[use]))
    mode, target = int(p.get("H_RSC_MODE", 0)), p.get("H_RSC_GOV_RPM", 0.0)
    sags = slow <= (1 - ROTOR_SAG) * fast
    short = mode == 4 and flight < target - p.get("H_RSC_GOV_RANGE", 100.0)
    if not sags and not short:
        return []
    source = RSC_MODES.get(mode, "an unknown source")
    return [
        make_finding(
            "param_audit",
            Severity.WARN if short else Severity.INFO,
            f"{ROTOR_SPEED_TITLE}: "
            + (
                f"governor set to {target:.0f} rpm, rotor at {flight:.0f}"
                if short
                else f"it drops from {fast:.0f} to {slow:.0f} rpm as the collective rises"
            ),
            (
                f"The rotor turned at {fast:.0f} rpm on {low * 10}-{low * 10 + 10}% collective and {slow:.0f} rpm on "
                f"{high * 10}-{high * 10 + 10}% (RPM, CTUN.ThO). "
                if sags
                else ""
            )
            + (
                f"H_RSC_GOV_RPM asks for {target:.0f} rpm and the median in flight was {flight:.0f}. The governor takes over only once "
                "the rotor gets there on the throttle curve. "
                if short
                else ""
            )
            + f"The motor or engine is driven by {source} (H_RSC_MODE {mode}). A slower rotor gives less lift and slower roll, "
            "pitch and tail control for the same blade angle, so gains tuned at one speed do not fit at the other.",
            recommendation="Set the throttle curve (H_RSC_THRCRV_0 to _100) so that the rotor holds its speed from low to high "
            "collective, then let the governor (H_RSC_MODE 4, or the ESC's own) hold it. If the speed still falls at full throttle, "
            "the power system is too weak for that blade pitch.",
            message_types=["RPM", "CTUN", "EV", "PARM"],
            samples={
                "rpm_low_collective": round(fast),
                "rpm_high_collective": round(slow),
                "rpm_flight": round(flight),
            },
        )
    ]


def _autotune_range(log: FlightLog) -> list[Finding]:
    """Helicopter AutoTune that failed because its next test frequency was outside the set range (AUTOTUNE_RANGE_MSG)."""
    at = next(
        (m["timestamp"] for m in log.get("MSG") if AUTOTUNE_RANGE_MSG in str(m.get("Message", ""))), None
    )
    if at is None:
        return []
    low, high = log.params.get("AUTOTUNE_FRQ_MIN", 10.0), log.params.get("AUTOTUNE_FRQ_MAX", 70.0)
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"{AUTOTUNE_RANGE_TITLE}: AUTOTUNE_FRQ_MIN is {low:g}, AUTOTUNE_FRQ_MAX {high:g} rad/s",
            f'At t={at:.0f}s the autopilot wrote "{AUTOTUNE_RANGE_MSG}" and went back to the gains from before. It tests the rotor at '
            f"rising frequencies, and the next one it needed was outside {low:g} to {high:g} rad/s. A small, fast rotor answers at "
            "higher frequencies than the default limit covers.",
            recommendation="For a rotor under 1.2 m across ArduPilot's guide advises AUTOTUNE_FRQ_MAX 100. Raise it, then run the same "
            "AutoTune step again.",
            time_start_s=float(at),
            message_types=["MSG", "PARM"],
            samples={"autotune_frq_min": low, "autotune_frq_max": high},
        )
    ]


def _lean_limit(log: FlightLog) -> list[Finding]:
    """Copter or helicopter that cannot reach its route speed because the lean target sits at its limit (LEAN_AT_LIMIT)."""
    p = log.params
    units = {"ANGLE_MAX": 100, "ATC_ANGLE_MAX": 1, "PSC_ANGLE_MAX": 1}  # centidegrees up to 4.6, then degrees
    limits = {k: p[k] / unit for k, unit in units.items() if p.get(k)}
    if not limits:
        return []
    name = min(limits, key=lambda k: limits[k])
    t, (droll, dpitch, roll, pitch) = log.series_many("ATT", ["DesRoll", "DesPitch", "Roll", "Pitch"])
    flying = log.flying_mask(t)
    axes = [log.series_many(m, [f"DV{m[-1]}", f"V{m[-1]}"]) for m in ("PSCN", "PSCE")]
    if flying is None or any(ta.size < 2 for ta, _ in axes):
        return []
    (dvn, vn), (dve, ve) = ([np.interp(t, ta, v) for v in values] for ta, values in axes)
    asked, flown = np.hypot(dvn, dve), np.hypot(vn, ve)
    along = (vn * dvn + ve * dve) / np.maximum(asked, 0.1)
    lean, leaned = (
        np.degrees(np.arccos(np.cos(np.radians(r)) * np.cos(np.radians(p))))
        for r, p in ((droll, dpitch), (roll, pitch))
    )
    held = flying & log.mode_mask(t, ROUTE_MODES) & (lean >= LEAN_AT_LIMIT * limits[name])
    held &= (asked - along >= LEAN_SHORT_MS) & (flown < asked)
    held &= (along >= LEAN_ALONG_MS) & (leaned >= LEAN_FOLLOWED * limits[name])
    runs = intervals_above(t, held.astype(float), 0.5, LEAN_LIMIT_S)
    if not runs:
        return []
    run = max(runs, key=lambda r: r.duration_s)
    here = (t >= run.start_s) & (t <= run.end_s)
    want, got = float(np.median(asked[here])), float(np.median(flown[here]))
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"{LEAN_LIMIT_TITLE}: {name} is {limits[name]:g} deg",
            f"For {run.duration_s:.0f} s on end in AUTO, GUIDED or RTL the lean target stood at the {limits[name]:g} deg limit while the "
            f"position controller asked for {want:.1f} m/s and the craft flew {got:.1f} (PSCN, PSCE, ATT). That lean gives "
            "all the push it gets: the craft gains speed slowly and stops gaining where drag or a headwind equals it.",
            recommendation=f"Raise {name} if the frame and its power margin allow a steeper lean (the default is 30 deg), or set the "
            "route speed to what it can reach.",
            time_start_s=run.start_s,
            time_end_s=run.end_s,
            message_types=["ATT", "PSCN", "PSCE", "MODE", "PARM"],
            samples={"lean_limit_deg": limits[name], "asked_ms": round(want, 1), "flown_ms": round(got, 1)},
        )
    ]


def _collective_angles(log: FlightLog) -> list[Finding]:
    """Helicopter: H_COL_ANG_MIN and H_COL_ANG_MAX are not blade angles, so the lowest collective in flight is wrong (COL_ANG_*)."""
    p = log.params
    low, high = p.get("H_COL_ANG_MIN"), p.get("H_COL_ANG_MAX")
    if low is None or high is None or (low >= COL_ANG_LOWEST and high <= COL_ANG_HIGHEST) or high <= low:
        return []
    land = p.get("H_COL_LAND_MIN", -2.0)
    floor = (min(max(land, low), high) - low) / (high - low)
    t, out = log.series("CTUN", "ThO")
    flying = log.flying_mask(t)
    # A mode that holds the height logs what its controller asks for, not what is left of it at the floor.
    hover = _hover_by_hand(log, t, out, flying) if flying is not None and t.size > 1 else None
    aloft = _landed_aloft(log)
    climbs = hover is not None and hover < floor
    unset = (low, high) == COL_ANG_DEFAULTS
    checks = p.get("ARMING_CHECK")
    return [
        make_finding(
            "param_audit",
            Severity.CRITICAL if aloft or climbs else Severity.WARN,
            f"{COLLECTIVE_ANGLE_TITLE}: H_COL_ANG_MIN is {low:.0f}, H_COL_ANG_MAX {high:.0f}",
            f"H_COL_ANG_MIN {low:.0f} and H_COL_ANG_MAX {high:.0f} deg are {'the values it ships with' if unset else 'no blade angles'}; "
            "a helicopter's collective moves the blades between about -20 and 20 deg. From them the autopilot works out that "
            f"H_COL_LAND_MIN ({land:.0f} deg) is {floor:.0%} of the collective's travel. In a hover or a landing no mode that holds the "
            "height goes below that, and a helicopter that stays on it is taken for landed."
            + (
                f" Flown by hand this one stayed up on a median of {hover:.0%} (CTUN.ThO), less than that floor, so in "
                "such a mode it gets more collective than it hovers on, whatever the controller asks for."
                if climbs
                else ""
            )
            + (
                f" At t={aloft[0][0]:.0f}s, {aloft[0][1]:.0f} m up, the autopilot logged that it had landed (EV LAND_COMPLETE)."
                if aloft
                else ""
            )
            + (
                f" Copter refuses to arm with these two values unless the parameter check is off (ARMING_CHECK is {checks:.0f})."
                if unset and checks is not None
                else ""
            ),
            recommendation="Measure the blade pitch with a pitch gauge at H_COL_MIN and at H_COL_MAX and enter both angles in "
            "H_COL_ANG_MIN and H_COL_ANG_MAX, then check H_COL_ZERO_THRST and H_COL_LAND_MIN. Turn all arming checks on. Do not fly "
            "a mode that holds the height, RTL included, before that.",
            message_types=["PARM", *(["CTUN"] if climbs or aloft else []), *(["EV"] if aloft else [])],
            samples={
                "h_col_ang_min": low,
                "h_col_ang_max": high,
                "land_min_share": round(floor, 2),
                **({"hover_collective": round(hover, 2)} if hover is not None else {}),
                **({"landed_at_height_m": round(aloft[0][1], 1)} if aloft else {}),
            },
        )
    ]


def _setup_skipped(log: FlightLog) -> list[Finding]:
    """Copter: gyro filter, acceleration limits and battery range were never set for this propeller and battery."""
    if any(log.params.get(k) != v for k, v in SETUP_DEFAULTS.items()):
        return []
    tuning = [
        float(r["timestamp"])
        for r in log.get("MODE")
        if r.get("ModeNum", r.get("Mode")) == COPTER_AUTOTUNE and log.was_armed_at(float(r["timestamp"]))
    ]
    return [
        make_finding(
            "param_audit",
            Severity.WARN if tuning else Severity.INFO,
            "AutoTune started without the initial setup (filter, acceleration and battery settings at default)"
            if tuning
            else "Filter, acceleration and battery settings at their defaults",
            "INS_GYRO_FILTER (20 Hz), ATC_ACCEL_R/P_MAX (110000), ATC_ACCEL_Y_MAX (27000) and MOT_BAT_VOLT_MAX (0) are at the firmware's "
            "defaults. The setup before the first flight sets them for the propeller and the battery, and no propeller has these values "
            "together: 20 Hz belongs to about 20 inch, 110000 to about 10 inch. MOT_BAT_VOLT_MAX 0 also leaves out the "
            "compensation for a sagging battery."
            + (
                f" AutoTune began on them at t={tuning[0]:.1f}s. ArduPilot asks for this setup and a first check of the tune before "
                "AutoTune, which may otherwise end in gains that cannot be flown."
                if tuning
                else ""
            ),
            recommendation="Set them for the propeller size and the battery (Mission Planner: Initial Parameter Setup), check the hover for "
            "oscillation, and only then run AutoTune.",
            time_start_s=tuning[0] if tuning else None,
            message_types=["PARM", "MODE"] if tuning else ["PARM"],
            samples={"settings_at_default": float(len(SETUP_DEFAULTS))},
        )
    ]


# Design choice: (deg, s) a turn that an acceleration limit alone stretches to this long is slow for a copter of any size.
SLOW_TURN = {"roll": (10.0, 1.0), "pitch": (10.0, 1.0), "yaw": (90.0, 4.0)}


@register_check
class ParamAuditCheck(Check):
    id = "param_audit"
    title = "Parameter audit"
    category = "config"
    requires = set()
    description = (
        "Flags self-contradictory, disabled or implausible parameter settings, and Plane and QuadPlane settings the flight shows to be "
        "wrong (Q_ASSIST_SPEED, Q_TRANS_DECEL, the roll limit, STALL_PREVENTION, the loiter radius, Q_TILT_YAW_ANGLE, ACRO_YAW_RATE in AUTOTUNE)."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        p = log.params
        multirotor = log.meta.vehicle_kind in _MULTIROTOR
        out: list[Finding] = position_setup(log)
        if multirotor:
            out.extend(self._accel_limits(log))
            if log.meta.vehicle_kind != "heli":
                out.extend(self._rate_gains(log))
        out.extend(self._contradictions(log, multirotor))
        out.extend(_throttle_notch_reference(log) if multirotor else [])
        out.extend(setup_steps(log))
        if log.meta.vehicle_kind in ("copter", "plane"):
            out.extend(_wide_motor_notches(log))
        if log.meta.vehicle_kind in ("copter", None):
            out.extend(self._voltage_compensation(log))
        if log.meta.vehicle_kind == "copter":
            out.extend(self._untuned(log))
            out.extend(_angle_gains(p))
            out.extend(_hover_throttle_too_high(log) or _hover_throttle_below_floor(log))
        if log.meta.vehicle_kind in ("copter", "plane"):
            out.extend(_spin_min_too_high(log))
        if log.meta.vehicle_kind == "plane":
            out.extend(self._airspeed_envelope(log))
            out.extend(self._slow_at_full_throttle(log))
            out.extend(_weak_pitch_control(log))
            out.extend(_weak_roll_control(log))
            out.extend(_flown_below_airspeed_min(log))
            out.extend(plane_settings(log))
        out.extend(self._dead_integrators(log))
        if log.meta.vehicle_kind == "heli":
            out.extend(_rotor_runup(p))
            out.extend(self._collective_range(p))
            out.extend(_flybar_gains(p))
            out.extend(_collective_angles(log) or _landed_in_the_air(log) + _collective_floor(log))
            out.extend(_rotor_speed(log))
            out.extend(_autotune_range(log))
        out.extend(self._height_source(log))
        out.extend(self._unused_custom_mounting(log))
        if log.meta.vehicle_kind in ("copter", "heli"):
            out.extend(self._compassless_yaw_source(p, log))
            out.extend(_lean_limit(log))
            out.extend(slow_input_shaping(log))
            out.extend(climb_stopped_at_ceiling(log))
            out.extend(wide_mission_corners(log))
            out.extend(precision_landing_given_up(log))
        if log.meta.vehicle_kind == "copter":
            out.extend(attitude_lost_at_zero_throttle(log))
            out.extend(slow_after_mission_landing(log))
        if log.meta.vehicle_kind == "plane":
            out.extend(half_a_servo_pair(log))
        out.extend(fence_ignored(log))
        told = [f.title + (f.explanation if f.severity is Severity.CRITICAL else "") for f in out]
        out.extend(far_outside_range(log, " ".join(told)))
        return out

    def _compassless_yaw_source(self, p: dict[str, float], log: FlightLog) -> list[Finding]:
        """Copter with no compass in use and no other EKF3 yaw source selected.

        The EKF sources wiki: GSF (EK3_SRC1_YAW=8) "Plane will automatically use ... in
        compass-less configurations, even if not selected. Copter requires this to be set
        explicitly". The other sources that need no compass are GPS yaw (2, 3) and
        ExternalNav (6).
        """
        if p.get("AHRS_EKF_TYPE", 3) != 3 or p.get("EK3_ENABLE", 1) == 0:
            return []
        why = no_compass_why(log)
        yaw = p.get("EK3_SRC1_YAW")
        if why is None or yaw is None or int(yaw) in COMPASSLESS_YAW_SOURCES:
            return []
        name = YAW_SOURCE_NAMES.get(int(yaw), str(int(yaw)))
        missing = no_compass_found(log) and any(p.get(k) for k in COMPASS_USES)
        msg = (
            f"No compass is in use: {why}. Yet the EKF3 yaw source is EK3_SRC1_YAW={int(yaw)} ({name}). The EKF "
            "sources page says a Copter flying without a compass needs a yaw source set explicitly: GSF "
            "(EK3_SRC1_YAW=8), GPS yaw from a receiver that supplies it (2 or 3) or ExternalNav (6). Without one "
            "the heading is unknown until the estimator finds it in flight, and it can jump when it does."
        )
        samples = {"ek3_src1_yaw": float(yaw)}
        severity, when = Severity.WARN, None
        reset = _inflight_yaw_reset(log)
        if reset is not None:
            when, jump, lean = reset
            severity = Severity.CRITICAL
            msg += f" It did: the EKF reset its yaw in flight at {when:.1f} s (EV EKF_YAW_RESET)"
            msg += f" and the heading jumped {jump:.0f} deg (ATT.Yaw)." if jump is not None else "."
            samples["yaw_reset_s"] = round(when, 1)
            if jump is not None:
                samples["yaw_jump_deg"] = round(jump, 1)
            if lean is not None:
                samples["lean_error_after_reset_deg"] = round(lean, 1)
                if lean < YAW_RESET_LEAN_DEG:
                    severity = Severity.WARN
                    msg += (
                        f" The copter flew through it: the pilot was leaning it by hand and it stayed within {lean:.0f} "
                        f"deg of the commanded roll and pitch for the next {YAW_RESET_SETTLE_S:.0f} s."
                    )
        return [
            make_finding(
                self.id,
                severity,
                NO_COMPASS_TITLE if missing else "No EKF yaw source for compass-less flight",
                msg,
                recommendation=NO_COMPASS_WIRING
                if missing
                else "Set EK3_SRC1_YAW=8 (GSF), or 2 / 3 when the GPS supplies yaw, or fit and enable a compass.",
                time_start_s=when,
                time_end_s=when,
                message_types=["EV", "ATT"] if when is not None else None,
                samples=samples,
            )
        ]

    def _height_source(self, log: FlightLog) -> list[Finding]:
        """EKF primary height source other than the barometer, as the EKF sources wiki and the parameter's own text weigh it."""
        p = log.params
        blind = None
        ekf = int(p.get("AHRS_EKF_TYPE", 3))
        name = "EK3_SRC1_POSZ" if ekf == 3 and "EK3_SRC1_POSZ" in p else f"EK{ekf}_ALT_SOURCE"
        # EKx_ALT_SOURCE, up to 4.0 and in EKF2: 0 baro, 1 rangefinder, 2 GPS
        baro = int(name == "EK3_SRC1_POSZ")
        src = p[name] + 1 - baro if name in p else None
        on_gps = p.get("EK3_SRC1_POSXY") == 3 if baro else p.get(f"EK{ekf}_GPS_TYPE", 3) != 3
        if src == HEIGHT_SRC_RANGEFINDER:
            msg = (
                f"{name}={p[name]:.0f} makes the rangefinder the EKF's primary height source. The EKF sources page "
                "says this should almost never be used: it is only appropriate indoors over a flat floor with no "
                "clutter, and surface tracking and terrain following do not need it."
                + (
                    " This craft takes its position from the GPS, so it does not fly on optical flow, the one case the setting was made "
                    "for: every step of the ground, grass or a gap in the readings moves the height that AltHold, Loiter, PosHold and "
                    "the automatic modes hold, and the craft climbs and sinks after it."
                    if on_gps and log.meta.vehicle_kind in ("copter", "heli")
                    else ""
                )
            )
            blind = _rangefinder_far_too_low(log)
            if blind is not None:
                msg += (
                    f" In this flight it read far too low: for {blind[0]:.0f} s the barometer, with the GPS, had the craft more than "
                    f"{RANGE_CHECK_M:g} m above its takeoff point (median {blind[1]:.1f} m), and nearly all that time the rangefinder read "
                    f"less than a quarter of that (median {blind[2]:.2f} m) and called it good. The height that AltHold, Loiter and the automatic modes "
                    "hold comes from it, so the craft climbs and sinks with an estimate that has little to do with its height."
                )
        elif src == HEIGHT_SRC_GPS:
            msg = (
                f"{name}={p[name]:.0f} makes GPS the EKF's primary height source. The EKF sources page recommends it "
                "only for long flights where air pressure may change, with a high-quality GPS (e.g. a dual-band "
                "UBlox F9P); a GPS glitch then corrupts the height estimate directly. Read any GPS finding in "
                "this log with that in mind."
            )
            apart = _height_off_barometer(log)
            if apart is not None:
                msg += (
                    f" In this flight the estimated height was up to {abs(apart[1]):.1f} m {'above' if apart[1] > 0 else 'below'} the barometer's, both "
                    f"counted from the arming (at t={apart[0]:.0f}s): the modes that hold a height follow the estimate, and a height read off CTUN.Alt "
                    "is off by that much if the barometer is right."
                )
        else:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN if blind else Severity.INFO,
                HEIGHT_SOURCE_BLIND_TITLE if blind else HEIGHT_SOURCE_TITLE,
                msg,
                recommendation=f"Unless the vehicle needs it, use the barometer ({name}={baro}), the default."
                + (
                    " Then find what the rangefinder sees: a leg, a cable or the frame in its view, or a wrong type or scale."
                    if blind
                    else ""
                ),
                message_types=["RFND", "BARO", "GPS"] if blind else None,
                samples={name.lower(): float(p[name])}
                | (
                    {"baro_height_m": round(blind[1], 1), "rangefinder_m": round(blind[2], 2)}
                    if blind
                    else {}
                ),
            )
        ]

    def _airspeed_envelope(self, log: FlightLog) -> list[Finding]:
        """Plane: an airspeed range that contradicts itself, or that the flight ran far above.

        AIRSPEED_MIN/MAX (ARSPD_FBW_MIN/MAX before 4.5) bound the speeds TECS flies, and the
        surfaces are scaled by SCALING_SPEED / airspeed, held between
        min(0.5, SCALING_SPEED / (2 AIRSPEED_MAX)) and max(2, SCALING_SPEED / (0.7 AIRSPEED_MIN))
        (Plane::calc_speed_scaler, ArduPlane/Attitude.cpp). Flying well above AIRSPEED_MAX means
        the parameters do not describe the airframe, and the surfaces got a fraction of the
        deflection they were tuned at.
        """
        p = log.params
        vmax = log.param("AIRSPEED_MAX", "ARSPD_FBW_MAX")
        vmin = log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN")
        max_name = log.param_name("AIRSPEED_MAX", "ARSPD_FBW_MAX")
        min_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
        out: list[Finding] = []
        if vmax and vmin and vmax > 0 and vmin > 0 and vmax <= vmin:
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Airspeed maximum not above the minimum",
                    f"{max_name}={vmax:.1f} m/s is at or below {min_name}={vmin:.1f} m/s, so the speed range the "
                    "autopilot flies (TECS, the speed scaling of the surfaces) is empty or inverted.",
                    recommendation=f"Set {min_name} a margin above the stall speed and {max_name} to the airframe's maximum.",
                    samples={max_name.lower(): round(vmax, 1), min_name.lower(): round(vmin, 1)},
                )
            )
            return out
        envelope = flew_above_airspeed_max(log)
        if envelope is None:
            return out + (_airspeed_guess_finding(log) or _scaling_speed_too_low(log))
        max_name, vmax, frac, times, aspd = envelope
        over = aspd > vmax
        ground = _ground_speed_at(log, times[over]) if _no_airspeed_sensor(p) else None
        if ground is not None and ground > vmax:
            ground = None  # the GPS shows the speed too
        scaling = _p(p, "SCALING_SPEED")
        scaler_txt = ""
        samples: dict[str, float] = {
            max_name.lower(): round(vmax, 1),
            "frac_above_max": round(frac, 2),
            "median_airspeed_above_max": round(float(np.median(aspd[over])), 1),
        }
        if scaling and scaling > 0:
            scaler = float(np.median(speed_scaler(log, aspd[over])))
            scaler_txt = (
                f" The surfaces are scaled by SCALING_SPEED ({scaling:.1f} m/s) / airspeed, so while above "
                f"{max_name} they got a median {scaler:.2f}x of the deflection they were tuned at."
            )
            samples["median_speed_scaler"] = round(scaler, 2)
        return out + [
            make_finding(
                self.id,
                Severity.WARN,
                f"Flew far above {max_name}",
                f"In flight the airspeed estimate (CTUN.As) was above {max_name} ({vmax:.1f} m/s) for "
                f"{frac * 100:.0f}% of the time, at a median {samples['median_airspeed_above_max']:.1f} m/s there. "
                + (
                    "The airspeed parameters do not describe this airframe's real speeds."
                    if ground is None
                    else f"No airspeed sensor is in use, so this is the GPS speed (median {ground:.1f} m/s there) with the EKF's wind estimate "
                    "taken off: either the plane flew above the limit, or the wind estimate was wrong. The log cannot tell which without a "
                    "stretch on the opposite course."
                )
                + scaler_txt,
                recommendation=(
                    f"Set {min_name}, {log.param_name('AIRSPEED_CRUISE', 'TRIM_ARSPD_CM')} and {max_name} to the airframe's measured speeds and "
                    "SCALING_SPEED to the cruise speed, then re-tune (changing SCALING_SPEED scales every PID)."
                ),
                time_start_s=float(times[over][0]),
                message_types=["CTUN"],
                samples=samples,
            )
        ]

    def _untuned(self, log: FlightLog) -> list[Finding]:
        """Copter: every initial-tune parameter still at its firmware default (PARM.Default)."""
        last = {k: d for k, d in log.param_defaults().items() if k in INITIAL_TUNE_PARAMS}
        if len(last) < UNTUNED_MIN_PRESENT or not last.keys().isdisjoint(log.changed_params()):
            return _setup_skipped(log)

        def off(name: str) -> bool:
            return name in last and last[name] == 0

        return [
            make_finding(
                self.id,
                Severity.WARN,
                UNTUNED_TITLE,
                f"All {len(last)} parameters ArduPilot's tuning guide sets before the first flight (rate PIDs, "
                "gyro filter, MOT_THST_EXPO, MOT_BAT_VOLT_MAX/MIN, acceleration limits, harmonic notch) are at "
                "their firmware defaults (PARM.Default). Defaults are a starting point, not a tune for this "
                "airframe"
                + (
                    ": the copter has not been tuned."
                    if log.on_the_ground() == log.armed_intervals()
                    else ": the copter flew untuned."
                )
                + (
                    " MOT_BAT_VOLT_MAX 0 leaves out battery-voltage compensation."
                    if off("MOT_BAT_VOLT_MAX")
                    else ""
                )
                + (
                    " INS_HNTCH_ENABLE 0 leaves out the harmonic notch filter."
                    if off("INS_HNTCH_ENABLE")
                    else ""
                ),
                recommendation=(
                    "Run the initial parameter setup for the prop size and battery (Mission Planner: Initial "
                    "Parameter Setup), then follow the tuning guide before flying missions."
                ),
                samples={"initial_params_at_default": float(len(last))},
            )
        ]

    def _dead_integrators(self, log: FlightLog) -> list[Finding]:
        """A rate controller whose integrator is limited to 0: AC_PID clamps it to +/- IMAX."""
        p = log.params
        prefixes = {"copter": ("ATC_RAT_",), "heli": ("ATC_RAT_",)}.get(log.meta.vehicle_kind or "", ())
        if log.meta.vehicle_kind == "plane" and p.get("Q_ENABLE"):
            prefixes = ("Q_A_RAT_",)
        dead = [
            log.param_name(f"{pre}{axis}_IMAX")
            for pre in prefixes
            for axis in ("RLL", "PIT", "YAW")
            if log.param(f"{pre}{axis}_IMAX") == 0 and (log.param(f"{pre}{axis}_I") or 0) > 0
        ]
        if not dead:
            return []
        names = ", ".join(dead)
        heli = log.meta.vehicle_kind == "heli"
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"{DEAD_INTEGRATOR_TITLE}: {names} is 0",
                f"{names} is 0, so the rate controller's I term on that axis is held at 0 whatever its _I gain says "
                "(the firmware limits the integrator to +/- IMAX). Without it the controller cannot hold a steady "
                "disturbance: an off-centre weight, the thrust of a tilted motor or wind leaves a lasting error "
                "that grows with the disturbance.",
                recommendation="Set it back to the firmware's default for this vehicle ("
                + (
                    (
                        "4500" if heli else "2000 for roll and pitch, 1000 for yaw"
                    )  # ArduCopter/config.h, Copter 3.3
                    if dead[0].startswith("RATE_")
                    else ("0.4" if since(log, (4, 2)) else "1")  # AC_AttitudeControl_Heli.h
                    if heli
                    else "0.5 on multicopters and QuadPlanes"
                )
                + ") and check how it came to be 0 (a parameter file, a slip while editing) before flying.",
                samples={"integrators_off": float(len(dead))},
            )
        ]

    def _unused_custom_mounting(self, log: FlightLog) -> list[Finding]:
        """Custom mounting angles that the firmware ignores because AHRS_ORIENTATION is not Custom."""
        p = log.params
        orient = p.get("AHRS_ORIENTATION")
        _, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
        level = _tilt_deg(float(np.median(roll[:50])), float(np.median(pitch[:50]))) if roll.size else None

        def leftover(prefix: str, axes: tuple[str, ...]) -> bool:
            """The angles would tilt the board, but the log starts level without them: it is not mounted so."""
            tilt = _tilt_deg(p.get(prefix + axes[0], 0.0), p.get(prefix + axes[1], 0.0))
            return tilt > 0 and level is not None and level < tilt / 2

        sets = (
            (value, prefix, {k: p[k] for k in (prefix + a for a in axes) if p.get(k)})
            for value, prefix, axes in CUSTOM_ROTATIONS
            if value not in [p.get(k) for k in COMPASS_ORIENT] and not leftover(prefix, axes)
        )
        value, prefix, angles = next((s for s in sets if s[2]), (0, "", {}))
        if orient is None or orient in [v for v, _, _ in CUSTOM_ROTATIONS] or not angles:
            return []
        given = ", ".join(f"{k} {v:g}" for k, v in angles.items())
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Custom board mounting angle is set but not used",
                f"{given} is set while AHRS_ORIENTATION is {orient:.0f}. The firmware turns the board by the {prefix} angles only "
                f"when AHRS_ORIENTATION is {value} (Custom), so the board is flown as if mounted by "
                "AHRS_ORIENTATION alone. If it is really turned by that angle, the controller corrects on the wrong "
                "axes and the vehicle flips or spins at takeoff.",
                recommendation="If the board is turned, choose the matching AHRS_ORIENTATION (4 is Yaw180), or set "
                f"{value} to use the custom angles, reboot, redo the accelerometer and compass "
                "calibration, and check that the horizon follows the vehicle by hand. If it is not, set the angles to 0.",
                samples={"ahrs_orientation": orient, **{k.lower(): v for k, v in angles.items()}},
            )
        ]

    def _collective_range(self, p: dict[str, float]) -> list[Finding]:
        """Helicopter: a collective range that takes the swashplate servos to the end of their travel."""
        low, high = p.get("H_COL_MIN"), p.get("H_COL_MAX")
        if H_SW_TYPE_H1 in (p.get("H_SW_TYPE"), p.get("H_SWASH_TYPE")) or low is None or high is None:
            return []
        ends = [f"H_COL_MIN is {low:.0f}"] if low <= SWASH_PWM_MIN else []
        ends += [f"H_COL_MAX is {high:.0f}"] if high >= SWASH_PWM_MAX else []
        if not ends:
            return []
        # Past the travel, not just at its end: a whole stretch of the collective has no cyclic.
        past = low < SWASH_PWM_MIN or high > SWASH_PWM_MAX
        return [
            make_finding(
                self.id,
                Severity.CRITICAL if past else Severity.WARN,
                f"{COLLECTIVE_RANGE_TITLE}: {', '.join(ends)}",
                f"H_COL_MIN {low:.0f} to H_COL_MAX {high:.0f} us takes the swashplate servos to the end of their "
                f"{SWASH_PWM_MIN:.0f}-{SWASH_PWM_MAX:.0f} us travel on collective alone. Roll and pitch are added to the "
                "same servos, so near that end they cannot move further and the helicopter loses cyclic control, "
                "typically as the collective comes up at takeoff.",
                recommendation="Set H_COL_MIN and H_COL_MAX to the servo positions that give the wanted blade pitch "
                "(the firmware's defaults are 1250 and 1750), shorten or lengthen the servo arms if the pitch range then "
                "falls short, and check on the bench that full cyclic still moves every servo at both collective ends.",
                samples={"h_col_min": low, "h_col_max": high},
            )
        ]

    def _slow_at_full_throttle(self, log: FlightLog) -> list[Finding]:
        """Plane: below AIRSPEED_MIN on the airspeed sensor with the throttle at THR_MAX."""
        p = log.params
        min_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
        vmin = _p(p, min_name)
        if not vmin or vmin <= 0 or not _p(p, "ARSPD_TYPE") or _p(p, "ARSPD_USE") == 0:
            return []
        times, (aspd, thr) = log.series_many("CTUN", ["As", "ThO"])
        flying = log.flying_mask(times)
        if times.size < 20 or flying is None:
            return []
        thr_max = _p(p, "THR_MAX") or 100.0
        slow = flying & (aspd < vmin) & (thr >= thr_max - 1.0)
        lifted = vtol_motors_on(log, times)

        def got_there(run: Interval) -> bool:
            """A QuadPlane still carried by its lift motors that did reach the speed: a transition, not a lack of power."""
            inside = (times >= run.start_s) & (times <= run.end_s)
            after = (times > run.end_s) & (times <= run.end_s + SPEED_REACHED_S)
            return bool(lifted[inside].mean() > 0.5 and (aspd[after] >= vmin).any())

        runs = intervals_above(times, slow.astype(float), 0.5, min_duration_s=SLOW_FULL_THROTTLE_S)
        runs = [run for run in runs if not got_there(run)]
        if not runs:
            return []
        run = max(runs, key=lambda iv: iv.duration_s)
        inside = (times >= run.start_s) & (times <= run.end_s)
        med = float(np.median(aspd[inside]))
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"Flew below {min_name} at full throttle",
                f"For {run.duration_s:.0f} s without a break the airspeed sensor read below {min_name} "
                f"({vmin:.1f} m/s), at a median {med:.1f} m/s, while the throttle output (CTUN.ThO) sat at "
                f"THR_MAX ({thr_max:.0f}%). With all its power the plane could not reach the slowest speed it "
                "is set to fly: it is under-powered or too heavy for this setup, or flying with that little "
                "margin over the stall, and every turn or pull-up there risks one.",
                recommendation=(
                    f"Check the power system (motor, prop, battery sag) and the weight against the airframe's "
                    f"limits, and the airspeed sensor's calibration; set {min_name} from the measured stall speed "
                    "with a margin, and do not fly the plane this heavy."
                ),
                time_start_s=float(run.start_s),
                time_end_s=float(run.end_s),
                message_types=["CTUN"],
                samples={
                    "slow_full_throttle_s": round(run.duration_s, 1),
                    "median_airspeed_mps": round(med, 1),
                    min_name.lower(): round(vmin, 1),
                },
            )
        ]

    def _voltage_compensation(self, log: FlightLog) -> list[Finding]:
        """MOT_BAT_VOLT_MAX / _MIN that the pack's voltage never enters.

        The firmware clamps the pack's resting voltage into [MOT_BAT_VOLT_MIN,
        MOT_BAT_VOLT_MAX] (MIN raised to 60% of MAX) and scales the thrust gains by
        1 / lift_max from it (lift_max = r (1 - MOT_THST_EXPO) + MOT_THST_EXPO r^2, r = voltage / MAX);
        MAX <= 0, MIN >= MAX or a voltage below 0.25 x MIN disables it
        (Thrust_Linearization::update_lift_max_from_batt_voltage, AP_Motors). A pack that
        stays above MAX all flight gets no compensation; one that stays below MIN gets its
        gains raised by a constant factor all flight.
        """
        vmax, vmin = _p(log.params, "MOT_BAT_VOLT_MAX"), _p(log.params, "MOT_BAT_VOLT_MIN")
        if not vmax or vmax <= 0 or vmin is None or vmin >= vmax:
            return []
        eff_min = max(vmin, 0.6 * vmax)
        src = "BAT" if log.has("BAT") else ("CURR" if log.has("CURR") else None)
        if src is None:
            return []
        insts = log.instances(src)
        idx = int(log.params.get("MOT_BAT_IDX", 0))
        inst = idx if idx in insts else (insts[0] if insts else None)
        field = "VoltR" if "VoltR" in log.fields(src) else "Volt"
        times, volts = log.series(src, field, inst)
        armed = log.armed_mask(times)
        if armed is not None:
            volts = volts[armed]
        volts = volts[np.isfinite(volts) & (volts > 0)]
        if volts.size < 20:
            return []
        lo, hi = float(np.percentile(volts, 5)), float(np.percentile(volts, 95))
        if lo > vmax * (1 + VOLT_COMP_MARGIN):
            title = "Voltage compensation never active (MOT_BAT_VOLT_MAX below the pack)"
            msg = (
                f"While armed the pack's {'resting ' if field == 'VoltR' else ''}voltage stayed above "
                f"{lo:.1f} V ({src}.{field}, 5th percentile), but MOT_BAT_VOLT_MAX is {vmax:.1f} V. The firmware "
                "clamps the voltage to MOT_BAT_VOLT_MAX before scaling thrust, so the compensation did nothing "
                "for the whole flight: the controller's gains did not follow the pack as it discharged."
            )
            rec = "Set MOT_BAT_VOLT_MAX to 4.2 V x cells and MOT_BAT_VOLT_MIN to 3.3 V x cells for this pack."
        elif hi < eff_min * (1 - VOLT_COMP_MARGIN) and lo >= 0.25 * vmin:
            # Below 0.25 x MOT_BAT_VOLT_MIN the firmware turns compensation off instead.
            title = "Voltage compensation pinned at its minimum (MOT_BAT_VOLT_MIN above the pack)"
            # gain = 1 / lift_max, lift_max = r (1 - expo) + expo r^2, r = voltage / MAX
            # (Thrust_Linearization::update_lift_max_from_batt_voltage; MOT_THST_EXPO default 0.65).
            expo = min(1.0, max(-1.0, float(log.params.get("MOT_THST_EXPO", THST_EXPO_DEFAULT))))
            r = eff_min / vmax
            gain = 1.0 / (r * (1 - expo) + expo * r * r)
            msg = (
                f"While armed the pack's {'resting ' if field == 'VoltR' else ''}voltage stayed below "
                f"{hi:.1f} V ({src}.{field}, 95th percentile), but the compensation's floor is {eff_min:.1f} V "
                f"(MOT_BAT_VOLT_MIN, at least 60% of MOT_BAT_VOLT_MAX {vmax:.1f} V). The firmware clamps the "
                f"voltage there, so it raised the thrust gains by about {gain:.2f}x for the whole flight as if "
                "the pack were nearly empty, which makes the controller over-respond."
            )
            rec = "Set MOT_BAT_VOLT_MAX to 4.2 V x cells and MOT_BAT_VOLT_MIN to 3.3 V x cells for this pack."
        else:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN,
                title,
                msg,
                recommendation=rec,
                message_types=[src],
                samples={
                    "mot_bat_volt_max": round(vmax, 2),
                    "mot_bat_volt_min": round(vmin, 2),
                    "pack_volt_p5": round(lo, 2),
                    "pack_volt_p95": round(hi, 2),
                },
            )
        ]

    def _accel_limits(self, log: FlightLog) -> list[Finding]:
        out: list[Finding] = []
        for letter, axis in (("R", "roll"), ("P", "pitch"), ("Y", "yaw")):
            # Copter 4.7 renamed the limits and logs them in deg/s/s, not cdeg/s/s; 0 is "off" in both.
            new = f"ATC_ACC_{letter}_MAX"
            param = log.param_name(new, f"ATC_ACCEL_{letter}_MAX")
            default = 270 if axis == "yaw" else 1100
            shown = f"{default} deg/s/s" if param == new else f"{default * 100} cdeg/s/s"
            v = log.params.get(param)
            if v == 0.0 and "ATC_ACCEL_RP_MAX" in log.params:
                continue  # Copter 3.2 ships with 0 (AC_AttitudeControl.h, ArduCopter-3.2.1) and has one limit for roll and pitch
            if v is not None and v == 0.0:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"{axis.capitalize()} acceleration limit disabled",
                        f"{param}=0 switches the {axis} angular-acceleration limit off, so the rate the controller asks for "
                        "jumps to what the stick or the autopilot wants instead of ramping up"
                        + (
                            ": the motors get steps in yaw, the axis with the least control."
                            if axis == "yaw"
                            else " — a known cause of violent, oscillation-prone response (a real oscillation crash was "
                            "traced to exactly this)."
                        ),
                        recommendation=f"Set {param} to a non-zero limit (the firmware's default is {shown}).",
                        samples={param: 0.0},
                    )
                )
                continue
            limit = (v or 0.0) / (1.0 if param == new else 100.0)
            turn, usual_s = SLOW_TURN[axis]
            # Half the turn is spent speeding up and half slowing down: angle = limit * (time / 2)^2.
            if limit > 0 and (takes := 2 * float(np.sqrt(turn / limit))) >= usual_s:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"{axis.capitalize()} acceleration limit so low that the craft turns sluggishly",
                        f"{param}={v:g} lets the {axis} rate change by only {limit:.0f} deg/s in a second, so a "
                        f"{'turn' if axis == 'yaw' else 'lean'} of {turn:.0f} deg takes at least {takes:.1f} s, whatever the gains and the motors "
                        "can do. The craft answers late and swings past its target.",
                        recommendation=f"Raise {param} for the size of the craft: the parameter list calls "
                        f"{'9000' if axis == 'yaw' else '30000'} cdeg/s/s 'very slow'. A low value that AutoTune wrote comes from a craft that "
                        "shook or could not turn faster; cure that first and tune again.",
                        samples={param: float(v or 0.0), "limit_deg_s2": round(limit, 1)},
                    )
                )
        return out

    def _rate_gains(self, log: FlightLog) -> list[Finding]:
        from .attitude import _hover_output, rate_defaults

        hover = _hover_output(log)
        weak = hover is not None and hover >= RATE_P_LOW_HOVER
        out: list[Finding] = []
        for today, axis in (("ATC_RAT_RLL_P", "roll"), ("ATC_RAT_PIT_P", "pitch")):
            v, param = log.param(today), log.param_name(today)
            if v is None or not np.isfinite(v):
                continue
            # The texts give the value and the default as this firmware counts them.
            shown = log.params[param]
            default = rate_defaults(log)["P"]
            if v == 0.0:
                knob = any(
                    r.get("Param") in TUNE_RATE_P[axis] and r.get("TunVal") == 0.0 for r in log.get("PTUN")
                )
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"{axis.capitalize()} rate gain is zero",
                        f"{param}=0 means there is no {axis} rate-loop P term — the autopilot has no "
                        "control authority on this axis, which makes stable flight impossible."
                        + (
                            f" The tuning knob on the transmitter wrote it: TUNE is {log.params.get('TUNE', 0):.0f}, and the log "
                            "shows the firmware setting this gain to 0 from it (PTUN)."
                            if knob
                            else ""
                        ),
                        recommendation=(
                            "Set TUNE to 0 first, or the knob writes the 0 again. " if knob else ""
                        )
                        + f"Restore a sane rate P gain (copter default ~{default}) and re-tune.",
                        message_types=["PARM", "PTUN"] if knob else None,
                        samples={param: 0.0},
                    )
                )
            elif round(v, 6) < RATE_P_LOW:  # a parameter is a float32: 0.04 reads 0.0399999991
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN if weak or v <= RATE_P_NEXT_TO_NOTHING else Severity.INFO,
                        f"Unusually low {axis} rate gain",
                        f"{param}={shown:.4f} is well below the ~{default} default; very low rate gains give "
                        "sluggish, mushy control and can let the craft oscillate or fail to hold attitude."
                        + (
                            f" Only a copter with far more thrust than it needs flies well on so little, and this one hovers on {hover:.0%} throttle."
                            if weak
                            else ""
                        ),
                        recommendation="Verify tuning (AutoTune or methodic tuning); confirm this low gain was intended. "
                        "If an AutoTune left it, go back to the gains from before and tune by hand first.",
                        samples={param: round(shown, 4), "default": default},
                    )
                )
            elif v > RATE_P_HIGH:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN if v >= RATE_P_FAR * default else Severity.INFO,
                        f"Unusually high {axis} rate gain",
                        f"{param}={shown:.4f} is {shown / default:.0f} times the default of ~{default}; excessive rate gain "
                        "is prone to high-frequency oscillation.",
                        recommendation=f"Go back to the default ({default}) before the next flight and tune up from there; it looks like a "
                        "slip of the decimal point."
                        if v >= RATE_P_FAR * default
                        else "Re-check tuning; an overly high rate P often shows up as oscillation/hot motors.",
                        samples={param: round(shown, 4), "default": default},
                    )
                )
        return out

    def _contradictions(self, log: FlightLog, multirotor: bool) -> list[Finding]:
        p = log.params
        out: list[Finding] = []
        low_mah = log.param_name("BATT_LOW_MAH")
        pack = _p(p, "BATT_CAPACITY") or 0.0
        # Both levels count what is left (AP_BattMonitor::update_failsafes), so the higher one acts first.
        early = sorted(
            ((left, name) for name in (low_mah, "BATT_CRT_MAH") if (left := _p(p, name) or 0.0)),
            reverse=True,
        )
        early = [(left, name) for left, name in early if pack and left >= LOW_MAH_SHARE * pack]
        # Up to Copter 3.5 FS_BATT_ENABLE 0 switched the whole failsafe off.
        if early and p.get("FS_BATT_ENABLE") != 0:
            left, name = early[0]
            kind = "critical" if name == "BATT_CRT_MAH" else "low"
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    LOW_MAH_TITLE,
                    f"{name}={left:.0f} is the charge still in the pack when the {kind}-battery failsafe fires, not the "
                    f"charge used. With BATT_CAPACITY={pack:.0f} mAh it fires after {max(pack - left, 0):.0f} mAh, early in "
                    "the flight, and can take the vehicle away from the pilot with a nearly full battery."
                    + "".join(f" {n}={v:.0f} is too high in the same way." for v, n in early[1:]),
                    recommendation=f"Set {low_mah} to the reserve to land with, about 20% of BATT_CAPACITY"
                    + (", and BATT_CRT_MAH below it." if name == "BATT_CRT_MAH" or early[1:] else "."),
                    message_types=["PARM"],
                    samples={"BATT_CAPACITY": pack} | {n: v for v, n in early},
                )
            )
        crt, low = _p(p, "BATT_CRT_VOLT"), _p(p, "BATT_LOW_VOLT")
        if crt and low and crt > 0 and low > 0 and crt >= low:
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Battery critical voltage not below low voltage",
                    f"BATT_CRT_VOLT={crt:.2f} V is at or above BATT_LOW_VOLT={low:.2f} V. The critical failsafe "
                    "is meant to fire after the low-battery warning; set this way the staged response is defeated "
                    "(critical triggers at the same time as, or before, low).",
                    recommendation="Set BATT_CRT_VOLT below BATT_LOW_VOLT (e.g. ~0.2-0.3 V/cell lower).",
                    samples={"batt_crt_volt": round(crt, 2), "batt_low_volt": round(low, 2)},
                )
            )
        if (
            _p(p, "BATT_FS_LOW_ACT")
            and _p(p, "BATT_MONITOR")
            and _p(p, "BATT_LOW_VOLT") == 0.0
            and _p(p, "BATT_LOW_MAH") == 0.0
        ):
            # AP_BattMonitor_Backend::check_failsafe_types looks at a level only when it is above 0.
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO,
                    "Low-battery failsafe can never fire: it has no level",
                    f"BATT_FS_LOW_ACT is {p['BATT_FS_LOW_ACT']:.0f}, but BATT_LOW_VOLT and BATT_LOW_MAH are both 0, which switches "
                    "both limits off. The action is chosen, yet nothing ever starts it.",
                    recommendation="Set BATT_LOW_VOLT for this pack, BATT_LOW_MAH to the reserve to land with, or both.",
                    message_types=["PARM"],
                    samples={"BATT_FS_LOW_ACT": p["BATT_FS_LOW_ACT"]},
                )
            )
        if multirotor:
            arm, mn = _p(p, "MOT_SPIN_ARM"), _p(p, "MOT_SPIN_MIN")
            if arm and mn and arm > 0 and mn > 0 and arm > mn:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        "Motor spin-arm above spin-min",
                        f"MOT_SPIN_ARM={arm:.3f} is greater than MOT_SPIN_MIN={mn:.3f} — motors idle faster when "
                        "armed than the minimum flight throttle, which is backwards and hurts low-throttle control.",
                        recommendation="Set MOT_SPIN_ARM at or below MOT_SPIN_MIN.",
                        samples={"mot_spin_arm": round(arm, 3), "mot_spin_min": round(mn, 3)},
                    )
                )
            pmin, pmax = _p(p, "MOT_PWM_MIN"), _p(p, "MOT_PWM_MAX")
            if pmin and pmax and pmin > 0 and pmax > 0 and pmin >= pmax:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        "Motor PWM range inverted",
                        f"MOT_PWM_MIN={pmin:.0f} >= MOT_PWM_MAX={pmax:.0f}: the motor output range is empty/inverted.",
                        recommendation="Set MOT_PWM_MIN below MOT_PWM_MAX (typically 1000 and 2000).",
                        samples={"mot_pwm_min": round(pmin, 0), "mot_pwm_max": round(pmax, 0)},
                    )
                )
            elif pmin and pmin >= PWM_MIN_HIGH:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"Lowest motor output set far too high: MOT_PWM_MIN is {pmin:.0f}",
                        f"No motor output goes below MOT_PWM_MIN, {pmin:.0f} us here, not even with the throttle closed and before "
                        "arming. An ESC that takes the usual 1000 to 2000 us reads that as "
                        f"{min(max((pmin - 1000) / 10, 0), 100):.0f}% throttle. The motors then either refuse to start or run fast at "
                        "once, and only the small rest of the range is left to hold the attitude.",
                        recommendation="Take the propellers off. Set MOT_PWM_MIN to 1000 and MOT_PWM_MAX to 2000, or to the fixed range in the "
                        "ESC manual, and calibrate the ESCs. Then set MOT_SPIN_ARM and MOT_SPIN_MIN with the motor test.",
                        samples={"mot_pwm_min": round(pmin, 0)},
                    )
                )
            expo = _p(p, "MOT_THST_EXPO")
            if expo is not None and expo < 0:
                out.append(
                    make_finding(
                        self.id,
                        Severity.INFO,
                        f"Thrust curve bent the wrong way: MOT_THST_EXPO is {expo:.2f}",
                        f"MOT_THST_EXPO tells the firmware how the thrust grows with the output: 0 is a straight line, 1 a square. A propeller's "
                        f"thrust grows faster the faster it turns, so the value is above 0. With {expo:.2f} the firmware takes the "
                        "opposite curve. It then gives too much output for a hard climb and reacts more weakly in the hover, so height and "
                        "attitude are held differently at each throttle.",
                        recommendation="Set MOT_THST_EXPO for the propeller: 0.55 for 5 inch, 0.65 for 10 inch, 0.75 for 20 inch and more. If you measured "
                        "the curve on a thrust stand, check that thrust is taken over the output between MOT_SPIN_MIN and MOT_SPIN_MAX.",
                        samples={"mot_thst_expo": round(expo, 2)},
                    )
                )
        # From mode 2 on (RPM, ESC telemetry, FFT) the frequency is only the lower limit of a measured one.
        if (
            _p(p, "INS_HNTCH_ENABLE")
            and (_p(p, "INS_HNTCH_FREQ") or 0.0) <= 0.0
            and (_p(p, "INS_HNTCH_MODE") or 0.0) < 2
        ):
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Harmonic notch enabled but unconfigured",
                    "INS_HNTCH_ENABLE=1 but INS_HNTCH_FREQ=0 — the harmonic notch filter is switched on but has no "
                    "centre frequency, so it does nothing to attenuate motor noise.",
                    recommendation="Set the notch centre frequency (see recommend_tuning / the harmonic-notch docs).",
                    samples={"ins_hntch_freq": 0.0},
                )
            )
        if _p(p, "FENCE_ENABLE"):
            # AC_Fence compares with >=, so a limit of 0 is breached on the ground (Copter 4.0 to 4.6). FENCE_TYPE: 1 altitude, 2 circle.
            kinds = int(_p(p, "FENCE_TYPE") or 0)
            if _p(p, "FENCE_TYPE") == 0.0:
                out.append(
                    make_finding(
                        self.id,
                        Severity.INFO,
                        "Geofence switched on without a limit: FENCE_TYPE is 0",
                        "FENCE_ENABLE is 1, but FENCE_TYPE 0 selects no kind of fence, so nothing holds the vehicle back. The arming "
                        'checks of current firmware refuse this ("Fences enabled, but none selected").',
                        recommendation="Select the limits in FENCE_TYPE (1 height, 2 circle, 4 polygon, added up), or set FENCE_ENABLE to 0.",
                        message_types=["PARM"],
                        samples={"fence_type": 0.0},
                    )
                )
            zero = [
                name
                for name, bit in (("FENCE_ALT_MAX", 1), ("FENCE_RADIUS", 2))
                if kinds & bit and _p(p, name) == 0.0
            ]
            if zero:
                told, one = " and ".join(zero), len(zero) == 1
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        "Geofence limit of 0 m",
                        f"FENCE_ENABLE is 1, FENCE_TYPE ({kinds}) switches the limit on, and {told} {'is' if one else 'are'} 0. "
                        "That is a limit at 0 m, not no limit: the fence counts as breached from the start.",
                        recommendation=f"Set {told} to the real limit, or clear {'its bit' if one else 'their bits'} in FENCE_TYPE.",
                        samples={"fence_type": kinds},
                    )
                )
        return out


# AP_RollController keeps the old integrator while the airspeed is at or below AIRSPEED_MIN, AP_PitchController at half of it (4.0.5 to 4.6.3).
# Design choice: BELOW_MIN_SHARE of at least BELOW_MIN_S on the wing at or below it, with a median of at least BELOW_MIN_REAL of it (an
# estimate near 0 is no speed). Of 130 forum planes 56689_0 (named as the fault) and 107732_0 have it, at 0.68 and 0.71; the
# next has 0.52.
BELOW_MIN_S, BELOW_MIN_SHARE, BELOW_MIN_REAL = 60.0, 0.6, 0.5


def _inflight_airspeed(log: FlightLog) -> tuple[np.ndarray, np.ndarray]:
    """Times and values of the airspeed estimate (CTUN.As) in flight."""
    times, aspd = log.series("CTUN", "As")
    flying = log.flying_mask(times)
    ok = np.isfinite(aspd) if flying is None else np.isfinite(aspd) & flying
    return times[ok], aspd[ok]


def _flown_below_airspeed_min(log: FlightLog) -> list[Finding]:
    """Plane: AIRSPEED_MIN lies above the speed the plane flies at, so its roll integrator stands still."""
    name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin = _p(log.params, name)
    times, aspd = _inflight_airspeed(log)
    if not vmin or vmin <= 0 or times.size < 2:
        return []
    wing = ~vtol_motors_on(log, times)
    times, aspd = times[wing], aspd[wing]
    if times.size < 2:
        return []
    seconds = float(np.minimum(np.diff(times), 1.0).sum())
    speed, share = float(np.median(aspd)), float(np.mean(aspd <= vmin))
    if seconds < BELOW_MIN_S or share < BELOW_MIN_SHARE or speed < BELOW_MIN_REAL * vmin:
        return []
    return [
        make_finding(
            ParamAuditCheck.id,
            Severity.WARN,
            f"{name} above the speed flown",
            f"The plane flew {share:.0%} of {seconds:.0f} s on the wing at or below {name} ({vmin:.0f} m/s), at a median airspeed of "
            f"{speed:.1f} m/s (CTUN.As). At or below that speed ArduPlane locks the integrator of the roll rate "
            "controller, at half of it that of the pitch one too. Whatever only it can trim out then stays: a twisted wing or a lopsided load keeps the plane from "
            "reaching its bank, and it turns too wide or not at all. The parameter sets the slowest speed the autopilot may fly, "
            "not the one it does fly.",
            recommendation=f"Find the real stall speed and set {name} about 20-30% above it, and {log.param_name('AIRSPEED_CRUISE', 'TRIM_ARSPD_CM')} "
            "well above that. If it is right as it stands, fly faster, and check that the airspeed itself is right "
            "against the GPS speed over a full circle.",
            time_start_s=float(times[0]),
            message_types=["CTUN"],
            samples={"median_airspeed": round(speed, 1), "share_below_min": round(share, 2)},
        )
    ]


def _rangefinder_far_too_low(log: FlightLog) -> tuple[float, float, float] | None:
    """(seconds high enough, median barometric height, median distance) when no rangefinder that looks down sees the ground."""
    from .attitude import height_over_takeoff
    from .sensors import RFND_GOOD, _rangefinder_readings

    found = None
    tg, (level, fix) = log.series_many("GPS", ["Alt", "Status"], min(log.instances("GPS"), default=None))
    tg, level = tg[fix >= 3], level[fix >= 3]
    if tg.size < 2:
        return None  # indoors the barometer alone can be the one that is wrong (119838_0)
    for k, t, dist, status in _rangefinder_readings(log):
        flying, up = log.flying_mask(t), height_over_takeoff(log, t) if t.size else None
        if flying is None or up is None:
            return None
        armed = np.array([a for a, _ in log.armed_intervals()] or [float(t[0])])
        since = armed[np.maximum(np.searchsorted(armed, t, side="right") - 1, 0)]
        climbed = np.interp(t, tg, level) - np.interp(since, tg, level)
        high = flying & (up > RANGE_CHECK_M) & (climbed > RANGE_CHECK_M / 2) & (status == RFND_GOOD)
        seconds = float(np.minimum(np.diff(t, append=t[-1]), 0.5)[high].sum())
        if seconds < RANGE_CHECK_S or float(np.mean(dist[high] < RANGE_LOW * up[high])) < RANGE_LOW_SHARE:
            return None
        # Over a hill or a roof a sensor reads the ground below it, not the height above the takeoff: only one that stays put
        # while the craft climbs and sinks, or that sits at its lower limit, is wrong.
        climbs, moves = (float(np.ptp(np.percentile(x[high], (5, 95)))) for x in (up, dist))
        nearest = log.param(f"RNGFND{k}_MIN")
        nearest = RANGE_MIN_M if nearest is None else nearest
        if np.median(dist[high]) > nearest and (climbs < RANGE_CLIMB_M or moves > RANGE_LOW * climbs):
            return None
        found = seconds, float(np.median(up[high])), float(np.median(dist[high]))
    return found


def _no_airspeed_sensor(p: dict[str, float]) -> bool:
    sensors = (("ARSPD_TYPE", 1), ("ARSPD_USE", 1)), (("ARSPD2_TYPE", 0), ("ARSPD2_USE", 0))
    return not any(all(p.get(name, usual) != 0 for name, usual in s) for s in sensors)


def _ground_speed_at(log: FlightLog, times: np.ndarray) -> float | None:
    tg, (speed, fix) = log.series_many("GPS", ["Spd", "Status"], min(log.instances("GPS"), default=None))
    tg, speed = tg[fix >= 3], speed[fix >= 3]
    return float(np.median(np.interp(times, tg, speed))) if tg.size >= 2 and times.size else None


def _airspeed_guessed_wrong(log: FlightLog) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """(median estimate, median GPS speed, times, estimate) where a plane without an airspeed sensor reads far more than it flies.

    The estimate is then the GPS velocity less the wind the EKF works out (AP_AHRS::airspeed_estimate), and a wrong wind makes it.
    """
    vmax = log.param("AIRSPEED_MAX", "ARSPD_FBW_MAX")
    if not vmax or not _no_airspeed_sensor(log.params):
        return None
    times, aspd = _inflight_airspeed(log)
    tg, (ground, course, fix) = log.series_many(
        "GPS", ["Spd", "GCrs", "Status"], min(log.instances("GPS"), default=None)
    )
    tg, ground, course, over = tg[fix >= 3], ground[fix >= 3], course[fix >= 3], aspd > vmax
    if tg.size < 2 or over.sum() < 20 or float(np.mean(over)) < AIRSPEED_OVER_MAX_FRACTION:
        return None
    # A real headwind of that size is a tailwind on the way back: the estimate must fail to show that on the opposite course.
    ahead = aspd - np.interp(times, tg, ground)
    way = np.exp(1j * np.interp(times, tg, np.unwrap(np.radians(course))))
    back = np.real(way * np.conj(way[over].mean())) < -np.cos(np.pi / 4) * abs(way[over].mean())
    if back.sum() < 20 or np.median(ahead[back]) < -AIRSPEED_WIND_BACK * np.median(ahead[over]):
        return None
    guess, real = float(np.median(aspd[over])), float(np.median(np.interp(times[over], tg, ground)))
    return (guess, real, times[over], aspd[over]) if real < AIRSPEED_GUESS_WRONG * guess else None


def _airspeed_guess_finding(log: FlightLog) -> list[Finding]:
    """Plane: the airspeed the autopilot works with is a wrong guess, not the speed flown."""
    wrong = _airspeed_guessed_wrong(log)
    if wrong is None:
        return []
    guess, real, times, aspd = wrong
    scaler = float(np.median(speed_scaler(log, aspd)))
    told = bool(_p(log.params, "SCALING_SPEED"))
    return [
        make_finding(
            ParamAuditCheck.id,
            Severity.WARN,
            AIRSPEED_GUESS_TITLE,
            f"No airspeed sensor is in use, so the autopilot works its airspeed out from the GPS speed and the EKF's wind estimate. From "
            f"t={times[0]:.0f}s that gave a median {guess:.0f} m/s (CTUN.As) while the GPS showed a median {real:.0f} m/s over the ground: the wind "
            "estimate was wrong, and the plane did not fly that fast."
            + (
                f" The surfaces are scaled by SCALING_SPEED / airspeed, so they got a median {scaler:.2f}x of their deflection, too little for "
                "the real speed, and the plane answered weakly."
                if told
                else ""
            ),
            recommendation="Do not change the airspeed limits for this. Find why the EKF had the wrong wind (a yaw estimate that was wrong or "
            "came late, often without a compass), or fit and calibrate an airspeed sensor.",
            time_start_s=float(times[0]),
            time_end_s=float(times[-1]),
            message_types=["CTUN", "GPS"],
            samples={"median_estimate_ms": round(guess, 1), "median_gps_speed_ms": round(real, 1)}
            | ({"median_speed_scaler": round(scaler, 2)} if told else {}),
        )
    ]


def flew_above_airspeed_max(log: FlightLog) -> tuple[str, float, float, np.ndarray, np.ndarray] | None:
    """A plane that spent AIRSPEED_OVER_MAX_FRACTION of its flight AIRSPEED_FAR_OVER or more above AIRSPEED_MAX.

    Returns (parameter name, AIRSPEED_MAX, share of flight above it, in-flight CTUN times,
    in-flight CTUN.As), or None.
    """
    p = log.params
    max_name = log.param_name("AIRSPEED_MAX", "ARSPD_FBW_MAX")
    vmax = _p(p, max_name)
    if not vmax or vmax <= 0:
        return None
    times, aspd = _inflight_airspeed(log)
    if aspd.size < 20 or _airspeed_guessed_wrong(log) is not None:
        return None
    frac = float(np.mean(aspd > vmax))
    if frac < AIRSPEED_OVER_MAX_FRACTION or np.median(aspd[aspd > vmax]) < AIRSPEED_FAR_OVER * vmax:
        return None
    return max_name, vmax, frac, times, aspd


def speed_scaler(log: FlightLog, aspd: np.ndarray) -> np.ndarray:
    """Plane's surface speed scaler, SCALING_SPEED / airspeed within its limits.

    Plane::calc_speed_scaler (ArduPlane/Attitude.cpp) holds it between
    min(0.5, SCALING_SPEED / (2 AIRSPEED_MAX)) and max(2, SCALING_SPEED / (0.7 AIRSPEED_MIN)).
    """
    p = log.params
    scaling = _p(p, "SCALING_SPEED") or 0.0
    vmax = log.param("AIRSPEED_MAX", "ARSPD_FBW_MAX")
    vmin = log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    lo = min(0.5, scaling / (2.0 * vmax)) if vmax else 0.5
    hi = max(2.0, scaling / (0.7 * max(vmin or 0.0, 1.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(scaling / aspd, lo, hi)


def _scaling_speed_too_low(log: FlightLog) -> list[Finding]:
    """Plane: the usual airspeed is so far above SCALING_SPEED that the surfaces are scaled down to a small part."""
    scaling = _p(log.params, "SCALING_SPEED")
    times, aspd = _inflight_airspeed(log)
    wing = aspd >= (
        log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN") or 0.0
    )  # not a taxi run, a take-off roll or a hover
    times, aspd = times[wing], aspd[wing]
    if not scaling or scaling <= 0 or aspd.size < 20:
        return []
    speed = float(np.median(aspd))
    if speed < SCALING_SPEED_FAR * scaling:
        return []
    scaler = float(np.median(speed_scaler(log, aspd)))
    cruise = log.param_name("AIRSPEED_CRUISE", "TRIM_ARSPD_CM")
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"SCALING_SPEED ({scaling:.0f} m/s) far below the speed flown",
            f"Above the minimum airspeed the plane flew at a median {speed:.0f} m/s (CTUN.As), {speed / scaling:.1f} times SCALING_SPEED = {scaling:.1f} m/s. "
            f"The surfaces are scaled by SCALING_SPEED / airspeed, so they got a median {scaler:.2f}x of the deflection, and the "
            f"rate P and I terms {scaler**2:.2f}x of the effect, they have at SCALING_SPEED. Unless the gains were raised to make "
            "up for it, the plane answers roll and pitch demands weakly, turns late and overshoots its waypoints.",
            recommendation=f"Set SCALING_SPEED to the normal cruise speed ({cruise}), then tune again: it scales every roll, pitch "
            "and yaw gain, so do not raise it on gains that were tuned with the low value.",
            time_start_s=float(times[0]),
            time_end_s=float(times[-1]),
            message_types=["CTUN"],
            samples={
                "scaling_speed": round(scaling, 1),
                "median_airspeed": round(speed, 1),
                "median_speed_scaler": round(scaler, 2),
            },
        )
    ]


def _height_off_barometer(log: FlightLog) -> tuple[float, float] | None:
    """(when, how far) the height a copter flies on was furthest off the barometer in flight; None under HEIGHT_OFF_M for HEIGHT_OFF_S."""
    t, (est, baro) = log.series_many("CTUN", ["Alt", "BAlt"])
    flying = log.flying_mask(t)
    if flying is None or not t.size:
        return None
    off = est - baro
    for a, z in reversed(log.armed_intervals()):
        during = (t >= a) & (t <= z)
        if during.any():
            off[during] -= off[during][0]
    off = np.where(flying, off, 0.0)
    runs = intervals_above(t, np.abs(off), HEIGHT_OFF_M, min_duration_s=HEIGHT_OFF_S)
    if not runs:
        return None
    worst = max(runs, key=lambda iv: iv.peak)
    k = int(np.argmax(np.where((t >= worst.start_s) & (t <= worst.end_s), np.abs(off), 0.0)))
    return float(t[k]), float(off[k])


def _inflight_yaw_reset(log: FlightLog) -> tuple[float, float | None, float | None] | None:
    """(time, heading jump, lean error after it; deg or None) of an EKF yaw reset logged while flying, else None.

    The first one that was not flown through by hand (_lean_error_after_reset), or the first of all.
    """
    if not log.has("EV"):
        return None
    t = log.times("EV")
    ids = np.array([r.get("Id") for r in log.get("EV")], dtype=float)
    resets = t[ids == EKF_YAW_RESET_EV]
    if resets.size == 0:
        return None
    flying = log.flying_mask(resets)
    if flying is not None:
        resets = resets[flying]
    if resets.size == 0:
        return None
    leans = [(float(t0), _lean_error_after_reset(log, float(t0))) for t0 in resets]
    when, lean = next((x for x in leans if x[1] is None or x[1] >= YAW_RESET_LEAN_DEG), leans[0])
    ta, yaw = log.series("ATT", "Yaw")
    before = yaw[(ta >= when - YAW_JUMP_WINDOW_S) & (ta < when)]
    after = yaw[(ta > when) & (ta <= when + YAW_JUMP_WINDOW_S)]
    if before.size == 0 or after.size == 0:
        return when, None, lean
    jump = abs((float(after[0]) - float(before[-1]) + 180.0) % 360.0 - 180.0)
    return when, jump, lean


def _lean_error_after_reset(log: FlightLog, when: float) -> float | None:
    """Worst roll or pitch error (deg) just after a yaw reset in a pilot-leaned mode; None elsewhere or unknown."""
    t, (r, dr, p, dp) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    after = (t >= when) & (t <= when + YAW_RESET_SETTLE_S)
    if not log.mode_mask(np.array([when]), PILOT_LEAN_MODES)[0] or not after.any():
        return None
    roll = (r - dr + 180.0) % 360.0 - 180.0
    return float(max(np.max(np.abs(roll[after])), np.max(np.abs((p - dp)[after]))))


def _weak_pitch_control(log: FlightLog) -> list[Finding]:
    """Plane: pitch was lost first, at flying speed, with most of the elevator travel never asked for."""
    # Imported here: attitude imports this module, and the checks list order follows the imports.
    from .attitude import (
        PLANE_NO_TARGET_MODES,
        PLANE_Q_MODES,
        WARN_DEG,
        AttitudeTrackingCheck,
        _held,
        _plane_integrator_note,
    )

    p = log.params
    vmin = log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    if not vmin or not log.has_all("ATT", "AETR", "CTUN", "PIDP"):
        return []
    losses = [f for f in AttitudeTrackingCheck().run(log) if f.severity == Severity.CRITICAL]
    first = min(losses, key=lambda f: f.evidence.time_start_s or 0.0, default=None)
    if first is None or "(pitch)" not in first.title:
        return []
    t0, t1 = first.evidence.time_start_s, first.evidence.time_end_s
    if t0 is None or t1 is None:
        return []
    times, (des, act) = log.series_many("ATT", ["DesPitch", "Pitch"])
    err = des - act
    lost = (times >= t0) & (times <= t1) & (np.abs(err) > WARN_DEG)
    lost &= ~log.mode_mask(times, PLANE_NO_TARGET_MODES | PLANE_Q_MODES)
    flying = log.flying_mask(times)
    if flying is not None:
        lost &= flying
    times, err = times[lost], err[lost]
    if times.size:
        # The longest stretch with the nose off to one side: the two halves of a swing would average to nothing asked.
        parts = np.split(np.arange(times.size), np.flatnonzero(np.diff(np.sign(err))) + 1)
        longest = max(parts, key=lambda i: float(times[i[-1]] - times[i[0]]))
        times, err, t0 = times[longest], err[longest], float(times[longest[0]])
    toward = np.sign(err)
    used, asked, got, speed, scaler = (
        float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
        for v in (
            toward * _held(log, "AETR", "Elev", times) / ELEVATOR_FULL_SCALE,
            toward * _held(log, "PIDP", "Tar", times),
            toward * _held(log, "PIDP", "Act", times),
            _held(log, "CTUN", "As", times),
            _held(log, "AETR", "SS", times),
        )
    )
    # Written so that a missing (NaN) value never passes.
    if not (used < ELEVATOR_USED_MAX and speed >= vmin and asked > 0 and got < ELEVATOR_RESPONSE_MAX * asked):
        return []

    off = float(np.median(err))  # the median: the impact itself throws the attitude far off
    samples = {
        "elevator_used_toward_target": round(used, 2),
        "pitch_rate_asked_dps": round(asked, 1),
        "pitch_rate_got_dps": round(got, 1),
        "airspeed_mps": round(speed, 1),
    }
    named: list[str] = []
    why: list[str] = []
    fix: list[str] = []
    types = ["ATT", "AETR", "PIDP", "CTUN"]
    cut = _autotune_pitch_cut(log, t0)
    if cut is not None:
        named.append("AUTOTUNE cut its gain")
        why.append(
            f"AUTOTUNE was running and had cut the pitch P gain from {cut[0]:.3f} to {cut[1]:.3f} (ATRP.P; "
            "it saves gains only when it finishes or is switched off, so the parameters may not show it)"
        )
        fix.append(
            "run AUTOTUNE with height to spare, starting from gains that already fly the plane well in FBWA"
        )
        samples.update(autotune_p_start=round(cut[0], 4), autotune_p_at_loss=round(cut[1], 4))
        types.append("ATRP")
    if _plane_integrator_note(log, "pitch", t0, t1) is not None:
        named.append("integrator")
        why.append("the pitch integrator held the elevator the other way (PIDP.I)")
        fix.append("do not let the integrator wind up (PTCH_RATE_I, PTCH_RATE_IMAX, the pitch trim)")
    gain = _p(p, "MIXING_GAIN")
    mixed = any(p.get(f"SERVO{n}_FUNCTION") in MIXED_ELEVATOR_FUNCTIONS for n in range(1, 33))
    if mixed and gain is not None and gain < 1:
        named.append("MIXING_GAIN")
        why.append(
            f"the V-tail or elevon mixer passes only MIXING_GAIN = {gain:.2f} of the elevator command to each servo, so "
            f"the servos moved about {abs(used) * gain * 100:.0f}% of their travel for pitch"
        )
        fix.append("raise MIXING_GAIN if the surfaces have more throw to give")
        samples["mixing_gain"] = round(gain, 2)
    if flew_above_airspeed_max(log) is not None and np.isfinite(scaler):
        named.append("SCALING_SPEED")
        why.append(
            f"the plane flew faster than its airspeed parameters describe, and with SCALING_SPEED = "
            f"{p.get('SCALING_SPEED', 0.0):.0f} m/s the speed scaler was {scaler:.2f} (AETR.SS): the P and I terms are "
            f"scaled by its square, {scaler**2:.2f}"
        )
        fix.append("set SCALING_SPEED and the AIRSPEED parameters to the speeds the plane really flies")
        samples["speed_scaler"] = round(scaler, 2)
    side = "" if used >= 0 else " in the opposite direction"
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            WEAK_PITCH_TITLE + (f" ({', '.join(named)})" if named else ""),
            f"From {t0:.1f} s the nose was {abs(off):.0f} deg {'below' if off > 0 else 'above'} its target at "
            f"{speed:.0f} m/s (medians), but the autopilot moved the elevator only {abs(used) * 100:.0f}% of its travel{side} "
            f"(median AETR.Elev). It asked for {asked:.0f} deg/s toward the target and the plane turned at {got:.0f} deg/s. "
            "Most of the elevator was never used, so the pitch loop was too weak for this plane."
            + "".join(f" {w[0].upper()}{w[1:]}." for w in why),
            recommendation=(
                "Make the pitch loop stronger before flying again: "
                + "; ".join([*fix, "raise PTCH_RATE_FF and PTCH_RATE_P"])
                + ". Also check the centre of gravity and the elevator's direction and linkage: a plane that is badly "
                "out of balance shows the same picture."
            ),
            time_start_s=t0,
            time_end_s=t1,
            message_types=types,
            samples=samples,
        )
    ]


def _weak_roll_control(log: FlightLog) -> list[Finding]:
    """Plane: in flight the wing turned at under half the roll rate asked for while most of the aileron was never used."""
    # Imported here: attitude imports this module, and the checks list order follows the imports.
    from .attitude import (
        AILERON_FULL_SCALE,
        PLANE_NO_TARGET_MODES,
        PLANE_Q_MODES,
        STALL_TITLE,
        TCONST_DEFAULT_S,
        AttitudeTrackingCheck,
        _held,
        vtol_motors_on,
    )

    p = log.params
    vmin = log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    if not vmin or not log.has_all("ATT", "AETR", "CTUN"):
        return []
    times, (des, act) = log.series_many("ATT", ["DesRoll", "Roll"])
    flying = log.flying_mask(times)
    if flying is None or times.size < 2:
        return []
    err = (des - act + 180.0) % 360.0 - 180.0
    good = flying & ~vtol_motors_on(log, times)
    good &= ~log.mode_mask(times, PLANE_NO_TARGET_MODES | PLANE_Q_MODES)
    good &= _held(log, "CTUN", "As", times) >= vmin
    lost = times[good & (np.abs(err) > ROLL_LOST_DEG)]
    if lost.size:
        good &= times <= lost[0]
    grid = np.arange(times[0], times[-1], ROLL_STEP_S)
    i = np.clip(np.searchsorted(times, grid), 1, times.size - 1)
    good = good[i] & good[i - 1] & (np.diff(times)[i - 1] <= ROLL_GAP_S)
    limit = p.get("RLL2SRV_RMAX") or ROLL_ASKED_MAX_DPS
    asked = np.clip(
        np.interp(grid, times, err) / (p.get("RLL2SRV_TCONST") or TCONST_DEFAULT_S), -limit, limit
    )
    if grid.size < 2 or (good & (np.abs(asked) >= ROLL_ASKED_DPS)).sum() * ROLL_STEP_S < ROLL_WEAK_S:
        return []
    rate = np.gradient(np.interp(grid, times, np.degrees(np.unwrap(np.radians(act)))), ROLL_STEP_S)
    share = -np.inf
    for lag in range(round(ROLL_LAG_S / ROLL_STEP_S) + 1):
        n = grid.size - lag
        on = good[:n] & good[lag:] & (np.abs(asked[:n]) >= ROLL_ASKED_DPS)
        if on.sum() * ROLL_STEP_S >= ROLL_WEAK_S:
            share = max(
                share,
                float(np.dot(asked[:n][on], rate[lag:][on]) / np.dot(asked[:n][on], asked[:n][on])),
            )
    on = good & (np.abs(asked) >= ROLL_ASKED_DPS)
    at, toward = grid[on], np.sign(asked[on])
    aileron = toward * _held(log, "AETR", "Ail", at) / AILERON_FULL_SCALE
    used = float(np.nanmedian(aileron)) if np.isfinite(aileron).any() else np.nan
    # Written so that a missing (NaN) value never passes.
    if not (-np.inf < share < ELEVATOR_RESPONSE_MAX and used < AILERON_USED_MAX):
        return []
    if any(f.title == STALL_TITLE for f in AttitudeTrackingCheck().run(log)):
        return []
    speed = float(np.median(_held(log, "CTUN", "As", at)))
    scale = _held(log, "AETR", "SS", at)
    scaler = float(np.nanmedian(scale)) if np.isfinite(scale).any() else np.nan
    samples = {
        "roll_response": round(share, 2),
        "aileron_used_toward_target": round(used, 2),
        "roll_rate_asked_dps": round(float(np.median(np.abs(asked[on]))), 1),
        "asked_for_s": round(on.sum() * ROLL_STEP_S, 1),
        "airspeed_mps": round(speed, 1),
    }
    why = fix = ""
    if flew_above_airspeed_max(log) is not None and np.isfinite(scaler):
        why = (
            f" The plane flew faster than its airspeed parameters describe, and with SCALING_SPEED = "
            f"{p.get('SCALING_SPEED', 0.0):.0f} m/s the speed scaler was {scaler:.2f} (AETR.SS): the P and I terms are "
            f"scaled by its square, {scaler**2:.2f}."
        )
        fix = "set SCALING_SPEED and the AIRSPEED parameters to the speeds the plane really flies; "
        samples["speed_scaler"] = round(scaler, 2)
    gains = "RLL_RATE_FF and RLL_RATE_P" if "RLL_RATE_P" in p else "RLL2SRV_P"
    did = f"turned at only {share * 100:.0f}% of that" if share > 0 else "did not turn that way at all"
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            WEAK_ROLL_TITLE + (" (SCALING_SPEED)" if why else ""),
            f"For {on.sum() * ROLL_STEP_S:.0f} s of flight at about {speed:.0f} m/s, before any loss of roll, the autopilot asked for "
            f"{samples['roll_rate_asked_dps']:.0f} deg/s of roll (median of ATT.DesRoll - Roll over RLL2SRV_TCONST) and the plane "
            f"{did}, while the ailerons stood at {used * 100:.0f}% of their travel toward the target (median AETR.Ail). "
            "The controller had travel to spare, so the roll loop is too weak for this plane or its ailerons do too little."
            + why,
            recommendation=(
                "Before flying again check that the ailerons move the right way and as far as they mechanically can when the "
                f"autopilot commands them (SERVOn_MIN and SERVOn_MAX, linkages, MIXING_GAIN on elevons). Then {fix}raise {gains}, "
                "or fly AUTOTUNE with height to spare."
            ),
            time_start_s=float(at[0]),
            time_end_s=float(at[-1]),
            message_types=["ATT", "AETR", "CTUN"],
            samples=samples,
        )
    ]


def _autotune_pitch_cut(log: FlightLog, t0: float) -> tuple[float, float] | None:
    """(session start, current) pitch P when AUTOTUNE, running at ``t0``, had cut it to AUTOTUNE_CUT_MAX or less."""
    if not {"Axis", "P"} <= set(log.fields("ATRP")):
        return None
    times, (axis, gain) = log.series_many("ATRP", ["Axis", "P"])
    pitch = (axis == 1) & (times <= t0)
    times, gain = times[pitch], gain[pitch]
    if not times.size or t0 - times[-1] > AUTOTUNE_LOG_GAP_S:
        return None
    gain = gain[int(np.max(np.flatnonzero(np.diff(times) > AUTOTUNE_LOG_GAP_S), initial=-1)) + 1 :]
    if gain[-1] > AUTOTUNE_CUT_MAX * gain[0]:
        return None
    return float(gain[0]), float(gain[-1])
