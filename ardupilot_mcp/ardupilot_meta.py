# SPDX-License-Identifier: AGPL-3.0-only
"""Static ArduPilot reference data used by the parser and the events check.

Kept deliberately small and in one place so decoding (mode numbers, ERR
subsystems, EV ids) is consistent everywhere. Sourced from ArduPilot's
``LogStructure``/mode enumerations.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

# ArduCopter flight modes (mode number -> name). Copter is the MVP focus.
COPTER_MODES: dict[int, str] = {
    0: "STABILIZE",
    1: "ACRO",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    5: "LOITER",
    6: "RTL",
    7: "CIRCLE",
    9: "LAND",
    11: "DRIFT",
    13: "SPORT",
    14: "FLIP",
    15: "AUTOTUNE",
    16: "POSHOLD",
    17: "BRAKE",
    18: "THROW",
    19: "AVOID_ADSB",
    20: "GUIDED_NOGPS",
    21: "SMART_RTL",
    22: "FLOWHOLD",
    23: "FOLLOW",
    24: "ZIGZAG",
    25: "SYSTEMID",
    26: "AUTOROTATE",
    27: "AUTO_RTL",
    28: "TURTLE",
}

# ERR subsystem id -> name.
ERR_SUBSYSTEMS: dict[int, str] = {
    1: "MAIN",
    2: "RADIO",
    3: "COMPASS",
    4: "OPTFLOW",
    5: "FAILSAFE_RADIO",
    6: "FAILSAFE_BATT",
    7: "FAILSAFE_GPS",
    8: "FAILSAFE_GCS",
    9: "FAILSAFE_FENCE",
    10: "FLIGHT_MODE",
    11: "GPS",
    12: "CRASH_CHECK",
    13: "FLIP",
    14: "AUTOTUNE",
    15: "PARACHUTE",
    16: "EKFCHECK",
    17: "FAILSAFE_EKFINAV",
    18: "BARO",
    19: "CPU",
    20: "FAILSAFE_ADSB",
    21: "TERRAIN",
    22: "NAVIGATION",
    23: "FAILSAFE_TERRAIN",
    24: "EKF_PRIMARY",
    25: "THRUST_LOSS_CHECK",
    26: "FAILSAFE_SENSORS",
    27: "FAILSAFE_LEAK",
    28: "PILOT_INPUT",
    29: "FAILSAFE_VIBE",
    30: "INTERNAL_ERROR",
    31: "FAILSAFE_DEADRECKON",
}

# ERR EKF_PRIMARY carries the new primary core as its ECode, not an error code
# (ArduCopter/ekf_check.cpp: LOGGER_WRITE_ERROR(LogErrorSubsystem::EKF_PRIMARY, LogErrorCode(ekf_primary_core))).
ERR_EKF_PRIMARY = 24

# ERR FLIGHT_MODE carries the mode that could not be entered as its ECode
# (ArduCopter/mode.cpp mode_change_failed: LOGGER_WRITE_ERROR(FLIGHT_MODE, mode->mode_number())).
ERR_FLIGHT_MODE = 10

# Subsystems whose non-zero ECode is a hard, safety-relevant failure.
CRITICAL_ERR_SUBSYSTEMS: set[int] = {
    5,  # FAILSAFE_RADIO
    6,  # FAILSAFE_BATT
    7,  # FAILSAFE_GPS
    9,  # FAILSAFE_FENCE
    12,  # CRASH_CHECK
    16,  # EKFCHECK
    17,  # FAILSAFE_EKFINAV
    19,  # CPU (Copter: the main loop stood still for 2 s, the motors go to minimum and are disarmed; ArduCopter/failsafe.cpp)
    25,  # THRUST_LOSS_CHECK
    26,  # FAILSAFE_SENSORS (Sub: depth sensor failed, mode forced to MANUAL)
    27,  # FAILSAFE_LEAK (Sub: water in the hull; ArduSub/failsafe.cpp)
}
# Not INTERNAL_ERROR (30): AP_InternalError::error() only records the error (the pre-arm check then refuses to arm) and
# no failsafe acts on it, so on its own it says nothing about the flight. The health check decodes which error it was.
# Not FAILSAFE_VIBE (29): its only action is to switch the position controller to
# vibration-resistant gains, with no mode change, and it fires on an EKF pattern (vertical
# velocity and position innovations both positive, velocity variance above 1, for 1 s) that a
# fall produces as well as vibration (Copter::check_vibration, ArduCopter/ekf_check.cpp,
# Copter-4.6.3). It is reported as a warning, as its "Vibration compensation ON" text is.

# EV (event) id -> name (useful subset). Values verified against ArduPilot's
# LogEvent enum in AP_Logger.h (Copter-4.5.7):
# https://raw.githubusercontent.com/ArduPilot/ardupilot/Copter-4.5.7/libraries/AP_Logger/AP_Logger.h
# (NB: there is no TAKEOFF event id; AUTOTUNE_* occupy 30-37; FENCE_ENABLE is 41,
#  EKF_ALT_RESET/EKF_YAW_RESET are 60/62.)
EV_IDS: dict[int, str] = {
    10: "ARMED",
    11: "DISARMED",
    15: "AUTO_ARMED",
    17: "LAND_COMPLETE_MAYBE",
    18: "LAND_COMPLETE",
    19: "LOST_GPS",
    21: "FLIP_START",
    22: "FLIP_END",
    25: "SET_HOME",
    26: "SET_SIMPLE_ON",
    27: "SET_SIMPLE_OFF",
    28: "NOT_LANDED",
    29: "SET_SUPERSIMPLE_ON",
    30: "AUTOTUNE_INITIALISED",
    31: "AUTOTUNE_OFF",
    32: "AUTOTUNE_RESTART",
    33: "AUTOTUNE_SUCCESS",
    34: "AUTOTUNE_FAILED",
    35: "AUTOTUNE_REACHED_LIMIT",
    36: "AUTOTUNE_PILOT_TESTING",
    37: "AUTOTUNE_SAVEDGAINS",
    38: "SAVE_TRIM",
    39: "SAVEWP_ADD_WP",
    41: "FENCE_ENABLE",
    42: "FENCE_DISABLE",
    43: "ACRO_TRAINER_OFF",
    44: "ACRO_TRAINER_LEVELING",
    45: "ACRO_TRAINER_LIMITED",
    46: "GRIPPER_GRAB",
    47: "GRIPPER_RELEASE",
    49: "PARACHUTE_DISABLED",
    50: "PARACHUTE_ENABLED",
    51: "PARACHUTE_RELEASED",
    52: "LANDING_GEAR_DEPLOYED",
    53: "LANDING_GEAR_RETRACTED",
    54: "MOTORS_EMERGENCY_STOPPED",
    55: "MOTORS_EMERGENCY_STOP_CLEARED",
    56: "MOTORS_INTERLOCK_DISABLED",
    57: "MOTORS_INTERLOCK_ENABLED",
    58: "ROTOR_RUNUP_COMPLETE",
    59: "ROTOR_SPEED_BELOW_CRITICAL",
    60: "EKF_ALT_RESET",
    61: "LAND_CANCELLED_BY_PILOT",
    62: "EKF_YAW_RESET",
    63: "AVOIDANCE_ADSB_ENABLE",
    64: "AVOIDANCE_ADSB_DISABLE",
    65: "AVOIDANCE_PROXIMITY_ENABLE",
    66: "AVOIDANCE_PROXIMITY_DISABLE",
    67: "GPS_PRIMARY_CHANGED",
    71: "ZIGZAG_STORE_A",
    72: "ZIGZAG_STORE_B",
    73: "LAND_REPO_ACTIVE",
    74: "STANDBY_ENABLE",
    75: "STANDBY_DISABLE",
    76: "FENCE_ALT_MAX_ENABLE",  # 76-79, 82, 83 and the names of 80 and 81: Copter-4.6.3 AP_Logger.h
    77: "FENCE_ALT_MAX_DISABLE",
    78: "FENCE_CIRCLE_ENABLE",
    79: "FENCE_CIRCLE_DISABLE",
    80: "FENCE_ALT_MIN_ENABLE",  # FENCE_FLOOR_ENABLE before
    81: "FENCE_ALT_MIN_DISABLE",
    82: "FENCE_POLYGON_ENABLE",
    83: "FENCE_POLYGON_DISABLE",
    85: "EK3_SOURCES_SET_TO_PRIMARY",
    86: "EK3_SOURCES_SET_TO_SECONDARY",
    87: "EK3_SOURCES_SET_TO_TERTIARY",
    90: "AIRSPEED_PRIMARY_CHANGED",
    163: "SURFACED",
    164: "NOT_SURFACED",
    165: "BOTTOMED",
    166: "NOT_BOTTOMED",
    167: "EKF_MAG_OFFSETS_SAVED",
}

# Firmware-string prefix -> canonical vehicle name. Covers the modern form
# ("ArduCopter V4.5.7") and the legacy form older logs use ("APM:Copter V3.4.3").
_VEHICLE_PREFIX_MAP = {
    "ArduCopter": "ArduCopter",
    "APM:Copter": "ArduCopter",
    "ArduHeli": "ArduCopter",  # Copter 3.6 built for a traditional helicopter (45544_0: "ArduHeli V3.6.7"); FRAME_CLASS tells the kind
    "ArduPlane": "ArduPlane",
    "APM:Plane": "ArduPlane",
    "ArduRover": "Rover",
    "APM:Rover": "Rover",
    "Rover": "Rover",
    "ArduSub": "ArduSub",
    "APM:Sub": "ArduSub",
    "Blimp": "Blimp",
    "AntennaTracker": "AntennaTracker",
    "APM:Tracker": "AntennaTracker",
}


# Mode numbers are per-vehicle: the same number means different modes on Copter,
# Plane, Rover and Sub (e.g. 0 = STABILIZE on Copter but MANUAL on Plane).
# Source: the `enum class Number` in ArduPlane/mode.h, Rover/mode.h and
# ArduSub/mode.h at Copter-4.6.3 (same release train as the Copter table above).
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/ArduPlane/mode.h
PLANE_MODES: dict[int, str] = {
    0: "MANUAL",
    1: "CIRCLE",
    2: "STABILIZE",
    3: "TRAINING",
    4: "ACRO",
    5: "FBWA",
    6: "FBWB",
    7: "CRUISE",
    8: "AUTOTUNE",
    10: "AUTO",
    11: "RTL",
    12: "LOITER",
    13: "TAKEOFF",
    14: "AVOID_ADSB",
    15: "GUIDED",
    16: "INITIALISING",
    17: "QSTABILIZE",
    18: "QHOVER",
    19: "QLOITER",
    20: "QLAND",
    21: "QRTL",
    22: "QAUTOTUNE",
    23: "QACRO",
    24: "THERMAL",
    25: "LOITER_ALT_QLAND",
    26: "AUTOLAND",  # 26 and 27: ArduPlane/mode.h, master
    27: "GLIDE",
}

# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/Rover/mode.h
ROVER_MODES: dict[int, str] = {
    0: "MANUAL",
    1: "ACRO",
    3: "STEERING",
    4: "HOLD",
    5: "LOITER",
    6: "FOLLOW",
    7: "SIMPLE",
    8: "DOCK",
    9: "CIRCLE",
    10: "AUTO",
    11: "RTL",
    12: "SMART_RTL",
    15: "GUIDED",
    16: "INITIALISING",
}

# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/ArduSub/mode.h
SUB_MODES: dict[int, str] = {
    0: "STABILIZE",
    1: "ACRO",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    7: "CIRCLE",
    9: "SURFACE",
    16: "POSHOLD",
    19: "MANUAL",
    20: "MOTOR_DETECT",
    21: "SURFTRAK",  # ArduSub/mode.h (Copter-4.6.3 tree)
}

_MODES_BY_KIND: dict[str, dict[int, str]] = {
    "copter": COPTER_MODES,
    "heli": COPTER_MODES,
    "plane": PLANE_MODES,
    "rover": ROVER_MODES,
    "sub": SUB_MODES,
}


# ARM.Method: how the vehicle was armed or disarmed (AP_Arming::Method, Copter-4.6.3
# libraries/AP_Arming/AP_Arming.h). Methods 5 and up are written by disarms only.
ARM_METHODS: dict[int, str] = {
    0: "rudder stick",
    1: "MAVLink command",
    2: "RC switch",
    3: "motor test",
    4: "script",
    5: "termination",
    6: "CPU failsafe",
    7: "battery failsafe",
    8: "Solo pause when landed",
    9: "advanced failsafe",
    10: "ADS-B collision action",
    11: "parachute release",
    12: "crash",
    13: "landed",
    14: "mission exit",
    15: "fence breach",
    16: "radio failsafe",
    17: "disarm delay",
    18: "GCS failsafe",
    19: "terrain failsafe",
    20: "failsafe action terminate",
    21: "terrain failsafe",
    22: "motor detect done",
    23: "bad flow of control",
    24: "EKF failsafe",
    25: "GCS failsafe surface failed",
    26: "GCS failsafe hold failed",
    27: "takeoff timeout",
    28: "auto landed",
    29: "pilot input failsafe",
    30: "toy mode land throttle",
    31: "toy mode land force",
    32: "landing",
    33: "dead-reckoning failsafe",
    34: "black box",
    35: "DDS",
    36: "automatic arming at boot",
    37: "turtle mode",
    38: "toy mode",
    100: "unknown",
}
# Disarms a person or a script commanded (their own choice, often an emergency stop).
ARM_METHODS_COMMANDED = {0, 1, 2, 4, 35}
# Disarms that are normal on the ground (after landing) or are the crash check itself,
# which the firmware check already reports.
ARM_METHODS_GROUND_OR_CRASH = {8, 12, 13, 17, 22, 28, 30, 31, 32}
ARM_METHOD_MAVLINK = 1
ARM_METHOD_AUXSWITCH = 2
ARM_METHOD_CRASH = 12

# RCx_OPTION aux functions that arm and disarm (libraries/RC_Channel/RC_Channel.h, Copter-4.6.3):
# 153 ARMDISARM, 154 ARMDISARM_AIRMODE, 165 ARM_EMERGENCY_STOP.
ARM_DISARM_AUX = {153: "ArmDisarm", 154: "ArmDisarm with AirMode", 165: "Arm / Emergency Stop"}
# The aux functions that disarm (ARM.Method AUXSWITCH) and the switch position that does it
# (RC_Channel.cpp do_aux_function_armdisarm, AUX_FUNC::DISARM): 81 DISARM high, 153/154 low.
# 165 low only sets the motor emergency stop; it never disarms.
DISARMING_AUX = {81: ("Disarm", "high"), 153: ("ArmDisarm", "low"), 154: ("ArmDisarm with AirMode", "low")}
AUXF_SOURCE_MISSION = 4  # RC_Channel::AuxFuncTriggerSource: a DO_AUX_FUNCTION mission item
AUXF_SOURCES = {1: "RC switch", 2: "button", 3: "MAVLink", 4: "mission item", 5: "script"}
AUX_POSITIONS = ("LOW", "MIDDLE", "HIGH")  # RC_Channel::AuxSwitchPos
# RC_Channel::AUX_FUNC (RC_Channel.h, Copter-4.6.3): the functions of an auxiliary switch that change how the vehicle flies. Left
# out: the ones that disarm or stop the motors (reported on their own), camera, mount, relay, gripper, flaps and lights.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/RC_Channel/RC_Channel.h
FLIGHT_AUX_FUNCTIONS: dict[int, str] = {
    2: "Flip",
    3: "Simple mode",
    4: "RTL",
    5: "save trim",
    10: "rangefinder",
    11: "fence",
    13: "Super Simple mode",
    14: "acro trainer",
    16: "AUTO",
    17: "AutoTune",
    18: "LAND",
    21: "parachute enable",
    22: "parachute release",
    23: "parachute (3 positions)",
    24: "mission reset",
    25: "rate feed-forward",
    26: "acceleration limits",
    33: "BRAKE",
    37: "THROW",
    38: "ADS-B avoidance",
    39: "precision loiter",
    40: "proximity avoidance",
    42: "Smart RTL",
    43: "inverted flight",
    46: "RC override",
    51: "MANUAL",
    52: "ACRO",
    53: "STEERING",
    54: "HOLD",
    55: "GUIDED",
    56: "LOITER",
    57: "FOLLOW",
    58: "clear waypoints",
    59: "SIMPLE",
    60: "ZIGZAG",
    64: "reverse throttle",
    65: "GPS disable",
    68: "STABILIZE",
    69: "POSHOLD",
    70: "ALT_HOLD",
    71: "FLOWHOLD",
    72: "CIRCLE",
    73: "DRIFT",
    75: "surface tracking",
    76: "standby",
    77: "TAKEOFF",
    82: "Q assist",
    83: "ZigZag auto",
    84: "AirMode",
    86: "terrain following disable",
    88: "soaring",
    89: "landing flare",
    90: "EKF source set",
    92: "FBWA",
    98: "TRAINING",
    99: "AUTO RTL",
    100: "IMU 1 disable",
    101: "IMU 2 disable",
    103: "EKF lane switch",
    104: "EKF yaw reset",
    105: "GPS yaw disable",
    106: "airspeed sensor disable",
    107: "fixed-wing autotune",
    108: "QRTL",
    109: "custom controller",
    110: "IMU 3 disable",
    112: "AHRS type",
    150: "CRUISE",
    151: "TURTLE",
    155: "trim to current sticks",
    157: "emergency landing",
    159: "force flying",
    160: "weathervaning",
    170: "QSTABILIZE",
    173: "landing abort",
    176: "VTOL forward throttle",
    178: "pause",
    179: "engine start/stop",
    180: "AutoTune test gains",
    181: "QuickTune",
    184: "SYSTEMID",
}
# MAV_CMD numbers GCS_Common.cpp and the vehicles' GCS_Mavlink.cpp (Copter-4.6.3) carry out that change how the vehicle flies
# (MAVC.Cmd). 400 (arm, disarm) is reported on its own and 218 (auxiliary function) in AUXF.
# https://mavlink.io/en/messages/common.html#mav_commands, https://mavlink.io/en/messages/ardupilotmega.html (42000 and up)
FLIGHT_MAV_COMMANDS: dict[int, str] = {
    17: "loiter",
    20: "RTL",
    21: "LAND",
    22: "takeoff",
    32: "follow",
    84: "VTOL takeoff",
    85: "VTOL landing",
    115: "yaw",
    176: "mode",
    178: "speed",
    179: "home position",
    183: "servo output",
    184: "repeat servo",
    185: "flight termination",
    186: "altitude",
    188: "start of the return path",
    189: "start of the landing sequence",
    191: "go-around",
    192: "reposition",
    193: "pause or continue",
    195: "region of interest",
    197: "region of interest off",
    201: "region of interest",
    207: "fence",
    208: "parachute",
    209: "motor test",
    212: "AutoTune",
    223: "engine",
    224: "mission item",
    300: "mission start",
    601: "jump in the mission",
    3000: "VTOL transition",
    42001: "Solo fly button",
    42002: "Solo fly button held",
    42003: "Solo pause button",
    42007: "EKF source set",
    43000: "guided speed",
    43001: "guided altitude",
    43002: "guided heading",
    43003: "position estimate",
    43005: "height above ground",
}
# RC_Channel.h: an aux switch reads low under 1200 us and high over 1800 us.
AUX_SWITCH_PWM_LOW, AUX_SWITCH_PWM_HIGH = 1200.0, 1800.0
# RC_Channel.h RC_MIN_LIMIT_PWM / RC_MAX_LIMIT_PWM: read_3pos_switch ignores a pulse at or past these.
RC_PWM_INVALID_LOW, RC_PWM_INVALID_HIGH = 800.0, 2200.0
RC_PWM_INVALID_LOW_BEFORE_4_3 = 900.0  # RC_MIN_LIMIT_PWM up to 4.2 (4.0 hard-coded in <= 900)
# RC_Channels::Option::ALLOW_SWITCH_REV: only with this RC_OPTIONS bit does RCn_REVERSED flip a switch.
RC_OPTIONS_ALLOW_SWITCH_REV = 1 << 7
# The stick channels (RCMAP_*; default 1-4) and what they fly.
_STICK_MAPS = (
    ("RCMAP_ROLL", 1, "roll"),
    ("RCMAP_PITCH", 2, "pitch"),
    ("RCMAP_THROTTLE", 3, "throttle"),
    ("RCMAP_YAW", 4, "yaw"),
)


def stick_arm_switch(
    params: dict[str, float], functions: dict[int, str] = ARM_DISARM_AUX
) -> tuple[int, str, str] | None:
    """(channel, stick, function) when one of the aux ``functions`` (arm/disarm) sits on a stick channel."""
    for name, default, stick in _STICK_MAPS:
        ch = int(params.get(name, default) or default)
        option = params.get(f"RC{ch}_OPTION")
        if option is not None and int(option) in functions:
            return ch, stick, functions[int(option)]
    return None


def mode_name(mode_num: int | str, vehicle_kind: str | None = None) -> str:
    """Decode a MODE number for the vehicle that logged it.

    Unknown kinds fall back to the Copter table (historical behaviour). Old logs
    that already carry the mode as a string are passed through unchanged.
    """
    if isinstance(mode_num, str):
        return mode_num.strip().upper() or "UNKNOWN"
    table = _MODES_BY_KIND.get(vehicle_kind or "", COPTER_MODES)
    return table.get(int(mode_num), f"MODE_{int(mode_num)}")


# MAV_CMD_COMPONENT_ARM_DISARM, the P2 values that force it (GCS.h: 21196 both ways, 2989 arming only), and MAV_CMD_DO_SET_MODE, whose P2 is the mode.
CMD_ARM_DISARM, FORCE_DISARM, FORCE_ARM, CMD_SET_MODE = 400, 21196, 2989, 176
CMD_MOTOR_TEST = (
    209  # MAV_CMD_DO_MOTOR_TEST: P1 place in the test order, P2 throttle type, P3 throttle, P4 seconds
)
# MAV_RESULT, https://mavlink.io/en/messages/common.html#MAV_RESULT
MAV_RESULTS = {
    0: "done",
    1: "refused for now",
    2: "denied",
    3: "not supported",
    4: "failed",
    5: "in progress",
}


def mav_command_name(rec: Mapping, vehicle_kind: str | None = None) -> str:
    """What a MAVC record of :data:`FLIGHT_MAV_COMMANDS` or an arming command asked for."""
    cmd, p1, p2 = int(rec["Cmd"]), rec.get("P1"), rec.get("P2")
    if cmd == CMD_ARM_DISARM:
        return (
            "arm" + (", forced" if p2 in (FORCE_DISARM, FORCE_ARM) else "")
            if p1
            else ("disarm" + (", forced" if p2 == FORCE_DISARM else ""))
        )
    name = FLIGHT_MAV_COMMANDS[cmd]
    if cmd == CMD_SET_MODE and isinstance(p2, (int, float)) and math.isfinite(p2):
        return f"{name} {mode_name(int(p2), vehicle_kind)}"
    return name


# MODE.Rsn: who or what changed the mode. ModeReason, libraries/AP_Vehicle/ModeReason.h:
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_Vehicle/ModeReason.h
MODE_REASONS: dict[int, str] = {
    1: "pilot",
    2: "ground station or companion computer",
    3: "radio failsafe",
    4: "battery failsafe",
    5: "GCS failsafe",
    6: "EKF failsafe",
    7: "GPS glitch",
    8: "mission end",
    9: "throttle raised in LAND",
    10: "fence breach",
    11: "terrain failsafe",
    12: "end of BRAKE",
    13: "end of FLIP",
    14: "ADS-B avoidance",
    15: "end of ADS-B avoidance",
    16: "end of THROW",
    17: "terminate",
    18: "toy mode",
    19: "crash failsafe",
    20: "soaring: motor running",
    21: "soaring: thermal found",
    22: "soaring: thermal lost",
    23: "failed VTOL transition",
    24: "failed VTOL takeoff",
    25: "failsafe",
    26: "startup",
    27: "surfaced",
    28: "bad depth failsafe",
    29: "leak failsafe",
    30: "servo test",
    31: "startup",
    32: "script",
    33: "mode unavailable",
    34: "autorotation",
    35: "end of autorotation",
    36: "soaring: too high",
    37: "soaring: too low",
    38: "soaring: drifted too far",
    39: "RTL arrived, VTOL landing",
    40: "RTL arrived, fixed-wing autoland",
    41: "mission item",
    42: "FrSky telemetry command",
    43: "fence return over",
    44: "QRTL instead of RTL",
    45: "end of AUTO RTL",
    46: "loiter altitude reached, QLAND",
    47: "already in VTOL flight",
    48: "radio failsafe over",
    49: "QLAND instead of RTL",
    50: "dead-reckoning failsafe",
    51: "takeoff failsafe",
    52: "DDS command",
    53: "auxiliary switch",
    54: "fixed-wing autoland",
    55: "fence enabled again",
}
MODE_REASON_PILOT, MODE_REASON_GCS, MODE_REASON_AUX = 1, 2, 53
# Plane numbered them differently until 4.0.4 took the shared list over. mode_reason_t, ArduPlane/defines.h:
# https://github.com/ArduPilot/ardupilot/blob/ArduPlane-4.0.0/ArduPlane/defines.h
_OLD_PLANE_REASONS = {9: 10, 10: 14, 11: 15, 12: 20, 13: 21, 14: 21, 15: 22, 16: 23, 17: 33, 18: 24}
# Rover until 4.0 and Sub until 4.1 had lists of their own too:
# https://github.com/ArduPilot/ardupilot/blob/Rover-3.5.2/APMrover2/defines.h
# https://github.com/ArduPilot/ardupilot/blob/ArduSub-4.0.3/ArduSub/defines.h
_OLD_ROVER_REASONS = {0: 26, 3: 25, 4: 8, 5: 19, 6: 41, 7: 10, 8: 6}
_OLD_SUB_REASONS = {12: 27, 13: 29, 14: 28}
_OLD_REASONS = {
    "plane": ((4, 0, 4), _OLD_PLANE_REASONS),
    "rover": ((4, 0, 0), _OLD_ROVER_REASONS),
    "sub": ((4, 1, 0), _OLD_SUB_REASONS),
}


def mode_reason(rsn: object, vehicle_kind: str | None, firmware_version: str | None) -> int | None:
    """MODE.Rsn as a :data:`MODE_REASONS` number, whatever list the firmware numbered it by."""
    if not isinstance(rsn, (int, float)) or isinstance(rsn, bool) or not math.isfinite(rsn):
        return None
    v = re.search(r"V(\d+)\.(\d+)(?:\.(\d+))?", firmware_version or "")
    shared_since, old = _OLD_REASONS.get(vehicle_kind or "", ((0, 0, 0), {}))
    if v and tuple(int(x or 0) for x in v.groups()) < shared_since:
        return old.get(int(rsn), int(rsn))
    return int(rsn)


def err_subsystem_name(subsys: int) -> str:
    return ERR_SUBSYSTEMS.get(int(subsys), f"SUBSYS_{int(subsys)}")


# What a non-zero ERR ECode means, by subsystem. LogErrorCode, AP_Logger.h (Copter-4.6.3).
_ERR_CODES: dict[tuple[int, int], str] = {
    (1, 1): "INS delay",  # MAIN: INS_DELAY, Copter-3.6 ArduCopter/defines.h
    (2, 2): "late frame from the receiver",
    (3, 1): "failed to initialise",
    (3, 2): "no reading",  # FAILED_TO_READ, until Copter 3.6
    (3, 4): "unhealthy",
    (11, 2): "glitch",
    (12, 1): "crash",
    (12, 2): "loss of control",
    (13, 2): "abandoned",
    (15, 2): "too low to deploy",
    (15, 3): "landed, not deployed",
    (16, 2): "bad variance",
    (18, 2): "glitch",
    (18, 3): "bad depth",
    (18, 4): "unhealthy",
    (19, 1): "main loop stopped",
    (21, 2): "terrain data missing",
    (22, 2): "destination refused",
    (22, 3): "RTL restarted",
    (22, 4): "circle not started",
    (22, 5): "destination outside the fence",
    (22, 6): "RTL needs a rangefinder it does not have",
}
# ERR FAILSAFE_FENCE carries the breached fences as bits (AC_FENCE_TYPE_*, AC_Fence.h, Copter-4.7.1; 4.6.3 is the same).
ERR_FAILSAFE_FENCE = 9
_FENCE_BITS = {1: "maximum altitude", 2: "circle", 4: "polygon", 8: "minimum altitude"}


def err_code_name(subsys: int, ecode: int) -> str | None:
    """What a non-zero ERR ECode of ``subsys`` says, or None when the number is all there is."""
    if subsys == ERR_FAILSAFE_FENCE:
        return (
            " and ".join(name for bit, name in _FENCE_BITS.items() if ecode & bit) + " breached"
            if ecode & 15
            else None
        )
    return _ERR_CODES.get((subsys, ecode))


def ev_name(ev_id: int) -> str:
    return EV_IDS.get(int(ev_id), f"EV_{int(ev_id)}")


def vehicle_from_message(text: str) -> str | None:
    for pref, canonical in _VEHICLE_PREFIX_MAP.items():
        if text.startswith(pref):
            return canonical
    return None


# FRAME_CLASS values that mean a traditional helicopter (single/dual/quad heli).
# Verified against the Copter FRAME_CLASS param values: 6=Heli, 11=Heli_Dual,
# 13=Heli_Quad (14 is Deca, a MULTIROTOR — not a heli).
# https://autotest.ardupilot.org/Parameters/versioned/Copter/stable-4.5.7/apm.pdef.xml
HELI_FRAME_CLASS = 6
HELI_FRAME_CLASSES = {HELI_FRAME_CLASS, 11, 13}

# Copter FRAME_CLASS -> (name, lift-motor count). None count = not a simple multirotor.
FRAME_CLASSES: dict[int, tuple[str, int | None]] = {
    1: ("Quad", 4),
    2: ("Hexa", 6),
    3: ("Octo", 8),
    4: ("OctoQuad", 8),
    5: ("Y6", 6),
    6: ("Heli", None),
    7: ("Tri", 3),
    8: ("Single", 1),
    9: ("Coax", 2),
    10: ("BiCopter", 2),
    11: ("Heli_Dual", None),
    12: ("DodecaHexa", 12),
    13: ("HeliQuad", None),
    14: ("Deca", 10),
}

# Copter FRAME_TYPE -> name (geometry).
FRAME_TYPES: dict[int, str] = {
    0: "Plus",
    1: "X",
    2: "V",
    3: "H",
    4: "V-Tail",
    5: "A-Tail",
    10: "Y6B",
    11: "Y6F",
    12: "BetaFlightX",
    13: "DJIX",
    14: "ClockwiseX",
    15: "I",
    18: "BetaFlightXReversed",
    19: "Y4",
}


#: Rover's FRAME_CLASS (Rover/Parameters.cpp): the kind of vehicle.
ROVER_FRAME_CLASSES = {1: "Rover", 2: "Boat", 3: "BalanceBot"}


def frame_class_name(frame_class: float | int | None) -> str | None:
    if frame_class is None:
        return None
    entry = FRAME_CLASSES.get(int(frame_class))
    return entry[0] if entry else f"FrameClass{int(frame_class)}"


def motor_count_for_frame(frame_class: float | int | None) -> int | None:
    if frame_class is None:
        return None
    entry = FRAME_CLASSES.get(int(frame_class))
    return entry[1] if entry else None


def frame_type_name(frame_type: float | int | None) -> str | None:
    if frame_type is None:
        return None
    return FRAME_TYPES.get(int(frame_type), f"FrameType{int(frame_type)}")


# A pack's peak voltage in a log (at arming, resting) per cell: a LiPo charged to 4.2 V
# (LiHV 4.35) and not yet below 3.5 V. Every cell count that puts the peak in this band
# is a candidate.
CELL_V_MIN = 3.5
CELL_V_MAX = 4.4
# MOT_BAT_VOLT_MAX / _MIN are set to 4.2 V and 3.3 V per cell for standard LiPos ("Setting
# up for tuning", ArduPilot Copter wiki); 4.35 V per cell covers a LiHV pack's MAX.
_HINT_PER_CELL = (("MOT_BAT_VOLT_MAX", (4.2, 4.35)), ("MOT_BAT_VOLT_MIN", (3.3,)))
# Design choice: with no hint, the candidate nearest 4.1 V per cell, a pack charged a little
# while before arming. On the 48 benchmark logs it agrees with MOT_BAT_VOLT_MAX wherever that
# parameter is consistent with the measured voltage.
CELL_V_TYPICAL = 4.1


def estimate_cells(max_voltage: float | None, params: dict[str, float] | None = None) -> int | None:
    """Estimate the series-cell count from the pack's peak voltage.

    Several cell counts can fit one voltage (47.6 V is 11S at 4.33 V or 12S at 3.97 V), so a
    parameter that states the pack (MOT_BAT_VOLT_MAX / _MIN) decides when it is consistent
    with the voltage; otherwise the candidate nearest CELL_V_TYPICAL per cell. Returns None
    when the voltage is implausible (no real monitor / odd scale) or fits no cell count.
    """
    if max_voltage is None or max_voltage < 4.0 or max_voltage > 70.0:
        return None
    candidates = [n for n in range(1, 17) if CELL_V_MIN <= max_voltage / n <= CELL_V_MAX]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    for name, per_cell in _HINT_PER_CELL:
        v = (params or {}).get(name)
        if not v or v <= 0:
            continue
        for pc in per_cell:
            n = round(float(v) / pc)
            if n in candidates and abs(float(v) / n - pc) <= 0.05:
                return n
    return min(candidates, key=lambda n: abs(max_voltage / n - CELL_V_TYPICAL))


def least_cell_voltage(volt: float, peak: float | None, params: dict[str, float]) -> float | None:
    """``volt`` per cell on the most cells that fit the pack's peak voltage, None when none fits.

    The true count can only be lower, so a pack that looks healthy here is healthy. A MOT_BAT_VOLT_MAX
    above that count's full charge says the pack was not full at its peak, and leaves the count unknown.
    """
    if peak is None or peak < 4.0 or peak > 70.0:
        return None
    cells = int(peak / CELL_V_MIN)
    full = params.get("MOT_BAT_VOLT_MAX", params.get("Q_M_BAT_VOLT_MAX", 0.0)) or 0.0
    return volt / cells if full <= cells * CELL_V_MAX else None


def frame_class(params: Mapping[str, float]) -> float | None:
    """FRAME_CLASS; older helicopter firmware (seen in 3.4.6) has none, but only it has the H_ (AP_MotorsHeli) parameters."""
    return params.get("FRAME_CLASS", HELI_FRAME_CLASS if "H_COL_MIN" in params else None)


def vehicle_kind(vehicle_type: str | None, frame_class: float | int | None = None) -> str:
    """Coarse vehicle category that drives which checks apply.

    Returns one of: ``copter`` (multirotor), ``heli`` (traditional helicopter,
    a Copter firmware with a heli FRAME_CLASS), ``plane`` (incl. QuadPlane/VTOL,
    which run ArduPlane), ``rover``, ``sub``, ``tracker``, or ``unknown``.
    """
    vt = (vehicle_type or "").lower()
    if "plane" in vt:
        return "plane"
    if "rover" in vt:
        return "rover"
    if "sub" in vt:
        return "sub"
    if "tracker" in vt:
        return "tracker"
    if "copter" in vt:
        try:
            if frame_class is not None and int(frame_class) in HELI_FRAME_CLASSES:
                return "heli"
        except (TypeError, ValueError):
            pass
        return "copter"
    return "unknown"


#: Parameters renamed since Copter 3.3: name the checks use -> {earlier name: factor to today's unit}, newest first. Only
#: names whose factor the firmware's own conversion gives: Copter::convert_pid_parameters (3.3 to 3.4) and the conversion
#: tables of ArduCopter/Parameters.cpp and ArduPlane/Parameters.cpp (Copter-3.5.7, 3.6.12, 4.0.7),
#: RangeFinder::convert_params (4.0) and AP_RangeFinder_Params::convert_min_max_params (4.7). Left out on purpose:
#: MOT_SPIN_ARMED (a pulse width the firmware never converted), THR_MID (Copter 3.3 learns its hover throttle elsewhere)
#: settings whose numbers mean something else now (EKx_ALT_SOURCE, EKx_GPS_TYPE, ARMING_CHECK), and FS_BATT_VOLTAGE, the
#: only level of the old failsafe: in place of the level the power check works out from the cells it hid empty packs.
RENAMED_PARAMS: dict[str, dict[str, float]] = {
    **{f"ATC_RAT_{a}_{g}": {f"RATE_{a}_{g}": 0.9} for a in ("RLL", "PIT", "YAW") for g in "PID"},
    **{f"ATC_RAT_{a}_IMAX": {f"RATE_{a}_IMAX": 1 / 4500} for a in ("RLL", "PIT", "YAW")},
    **{f"ATC_ANG_{a}_P": {f"STB_{a}_P": 1.0} for a in ("RLL", "PIT", "YAW")},
    "BATT_LOW_MAH": {"FS_BATT_MAH": 1.0},
    "COMPASS_ENABLE": {"MAG_ENABLE": 1.0},
    **{
        f"RNGFND{k}_{end}": {f"RNGFND{k}_{end}_CM": 0.01} | ({f"RNGFND_{end}_CM": 0.01} if k == 1 else {})
        for k in range(1, 10)
        for end in ("MIN", "MAX")
    },
}
#: Name in our texts -> what an older firmware, or a QuadPlane, calls the same setting. Only for the wording of a finding: the unit or the
#: meaning may differ enough that a check must not read one for the other.
NAMES_IN_ADVICE: dict[str, str] = {
    "AIRSPEED_MIN": "ARSPD_FBW_MIN",
    "AIRSPEED_MAX": "ARSPD_FBW_MAX",
    "ATC_RAT_YAW_FF": "ATC_RAT_YAW_VFF",
    "BATT_LOW_VOLT": "FS_BATT_VOLTAGE",
    "EK3_CHECK_SCALE": "EK2_CHECK_SCALE",
    "EK3_IMU_MASK": "EK2_IMU_MASK",
    "MOT_BAT_VOLT_MAX": "Q_M_BAT_VOLT_MAX",
    "MOT_BAT_VOLT_MIN": "Q_M_BAT_VOLT_MIN",
    # Plane 4.1 turned the old D into today's P and most of the old P into the feed-forward (AP_RollController::convert_pid); today's D is new.
    "PTCH_RATE_FF": "PTCH2SRV_P",
    "PTCH_RATE_I": "PTCH2SRV_I",
    "PTCH_RATE_IMAX": "PTCH2SRV_IMAX",
    "PTCH_RATE_P": "PTCH2SRV_D",
    "RLL_RATE_FF": "RLL2SRV_P",
    "RLL_RATE_I": "RLL2SRV_I",
    "RLL_RATE_IMAX": "RLL2SRV_IMAX",
    "RLL_RATE_P": "RLL2SRV_D",
    "RNGFND1_TYPE": "RNGFND_TYPE",
}


def names_in_log(text: str, params: Mapping[str, float]) -> str:
    """``text`` with the settings this log's firmware knows under an older name called by that name."""
    for name, old in NAMES_IN_ADVICE.items():
        if name not in params and old in params and old not in text:
            text = re.sub(rf"\b{name}\b", old, text)
    return text


#: The rate gains of a frame that is no X, V or H (Copter's FRAME 1, 2 and 3), and a helicopter's, went up instead of down.
OLD_RATE_GAIN_OTHER_FRAME = 1.27
