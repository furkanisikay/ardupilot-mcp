# SPDX-License-Identifier: AGPL-3.0-only
"""Thrust loss on one motor, judged with the frame's own motor geometry.

When a motor, ESC or propeller stops producing its share of thrust, the attitude
controller drives that motor to its maximum output and the vehicle still sinks. Copter
detects this on board (``Copter::thrust_loss_check``) and logs three traces of it:
the message "Potential Thrust Loss (n)", an ERR with Subsys THRUST_LOSS_CHECK, and
bit 0 (thrust boost) of ``MOTB.FailFlags``. Any of those is the firmware's own
verdict and is reported CRITICAL.

Independently of the firmware, the log can show the same signature in the motor
outputs. It is reported WARN, and only when every condition the firmware itself
requires holds for at least ``THRUST_LOSS_CHECK_TRIGGER_SEC``:

* one motor (or one coaxial group) is at its maximum output while every other motor
  still has headroom;
* the motor geometrically opposite it, from the frame's roll/pitch factors
  (AP_MotorsMatrix), is the lowest of the rest: the controller is pulling the far side
  down to hold attitude against the weak side;
* throttle is at least ``THRUST_LOSS_CHECK_MINIMUM_THROTTLE`` (input or output),
  the vehicle is descending, the requested lean is within
  ``THRUST_LOSS_CHECK_ANGLE_DEVIATION_DEG`` and the attitude error is under
  ``CRASH_CHECK_ANGLE_DEVIATION_DEG`` (the vehicle is still under control);
* the vehicle is flying (land detector / armed), so spool-up and a crashed airframe
  are not judged.

The firmware's check judges only a level, controlled copter sinking at high throttle, so a
motor that quits on a copter with power to spare, or one that tips it over at once, brings it
down before the check can fire. When neither the firmware nor the gated signature saw it, the
same motor pattern (without the throttle, descent and attitude gates) is reported CRITICAL when
the attitude was still under control as that motor first reached maximum and the lean error then
passed ``CRASH_CHECK_ANGLE_DEVIATION_DEG`` tilting toward that motor's side, or away from it as
the motor gripped again, naming the first motor that showed it. A motor that stops on a copter
that stays level shows as a yaw spin against the controller at full throttle instead. A QuadPlane is judged by this last test alone, while it hovers.

Sources (Copter-4.6.3): ArduCopter/crash_check.cpp (thrust_loss_check and its
constants), libraries/AP_Motors/AP_MotorsMatrix.cpp (frame geometry,
check_for_failed_motor), libraries/AP_Motors/AP_MotorsMulticopter.cpp (MOTB
FailFlags = thrust_boost | thrust_balanced << 1; output = PWM_MIN + (PWM_MAX -
PWM_MIN) * actuator), libraries/AP_Logger/AP_Logger.h (LogErrorSubsystem
THRUST_LOSS_CHECK = 25), libraries/SRV_Channel/SRV_Channel.h (Motor1-8 = 33-40,
Motor9-12 = 82-85).
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from ..motor_geometry import FRAME_DEFAULT, FRAME_GEOMETRY, FRAME_YAW, FRAME_YAW_DEFAULT
from .attitude import airborne_mask
from .base import Check, register_check
from .firmware import VERDICTS
from .motors import HOVER_UNDERPOWERED, hover_thrust, yaws_by_torque
from .util import intervals_above, make_finding, wrap_180

# ArduCopter/crash_check.cpp
SPIN_ARM_DEFAULT = 0.10  # AP_MOTORS_SPIN_ARM_DEFAULT (AP_MotorsMulticopter.h)
THRUST_LOSS_CHECK_TRIGGER_SEC = 1.0
THRUST_LOSS_CHECK_ANGLE_DEVIATION_DEG = 15.0  # THRUST_LOSS_CHECK_ANGLE_DEVIATION_CD 1500
THRUST_LOSS_CHECK_MINIMUM_THROTTLE = 0.9
THRUST_LOSS_CHECK_LOW_THROTTLE = 0.25  # "prevent checks triggering ... low commanded throttle"
CRASH_CHECK_ANGLE_DEVIATION_DEG = 30.0
ERR_THRUST_LOSS_CHECK = 25  # LogErrorSubsystem::THRUST_LOSS_CHECK
MOTB_THRUST_BOOST = 0x1  # FailFlags bit 0
# The firmware-verdicts entry this check reports (one pattern, so its dedupe and this match agree).
THRUST_LOSS_MSG = next(v.pattern for v in VERDICTS if v.reported_by == "thrust_loss")

# AP_MotorsMulticopter.cpp parameter defaults.
PWM_MIN_DEFAULT, PWM_MAX_DEFAULT = 1000.0, 2000.0
SPIN_MIN_DEFAULT, SPIN_MAX_DEFAULT = 0.15, 0.95
# MOT_PWM_TYPE 8 (PWMRange) and 9 (PWMAngle): AP_Motors::rc_set_freq and rc_write in AP_Motors_Class.cpp, with
# AP_MotorsMulticopter::update_throttle_range. SERVOn_MIN/MAX default to 1100/1900 (SRV_Channel.cpp).
PWM_TYPES_SERVO_RANGE = (8, 9)
SERVO_MIN_DEFAULT, SERVO_MAX_DEFAULT = 1100.0, 1900.0

# Design choice: a motor is "at maximum" within this much (0..1 actuator) of MOT_SPIN_MAX,
# and the other motors "have headroom" when all of them are at least HEADROOM below it.
SATURATED_MARGIN = 0.03
HEADROOM = 0.08
# Design choice: motors whose roll/pitch direction is within this cosine of the most
# opposite one share its side (coaxial pairs); a side counts as opposite only when its
# direction points at least this far away (cosine <= OPPOSITE_MAX_COS).
SAME_SIDE_COS = 0.05
OPPOSITE_MAX_COS = -0.7
# AP_MotorsTri.cpp (output_armed_stabilizing): motor 1 right, 2 left, 4 rear; output 7 turns the rear motor for yaw.
# FRAME_TYPE 6 (PLUSREV, set_frame_class_and_type) has the single motor in front. FRAME_CLASS 7: AP_Motors_Class.h.
TRI_CLASS, TRI_REVERSED_TYPE = 7, 6
TRI_GEOMETRY = ((-0.5, 0.5), (0.5, 0.5), (0.0, 0.0), (0.0, -0.5))
# Design choice: a craft whose attitude error stayed under LEAN_CRIT_DEG for this long had recovered from the loss before (an
# AutoTune twitch, a gust), and the next one is a new loss. In 58812_0 the same fall passes it again after 4 s.
RECOVERED_S = 5.0
FALLEN_MIN_HEIGHT_M = (
    1.5  # after the first loss, only one that starts above this is a fall and no wreck rolling over
)
# Design choice: a motor-pattern episode outside the firmware's gates counts as a thrust loss
# when the lean error passes CRASH_CHECK_ANGLE_DEVIATION_DEG from its start to this long after it.
# Its motor's run at maximum starts at the first saturated sample with no gap longer than this
# before the episode, and the attitude must have been under that error throughout CONTROL_BEFORE_S
# before the run started (the motor failed first, not a tumble that pinned it).
LOST_AFTER_S = 1.0
# The firmware's conditions in the outputs, without its message: once they held this long the craft came down with that motor.
# Design choice, three times the second the firmware's check takes. Two forum logs have it: 1.3 s on an underpowered copter that flew
# on for 140 s (29795_0), and 16 s in the fall of 29778_0, on a firmware that has no such check yet.
PATTERN_LASTS_S = 3.0
# Any value from 1 to 5 s judges all 1036 logs alike; at 0.5 s a tumble that passes level for a moment counted as control (15871_0).
CONTROL_BEFORE_S = 2.0
# Design choice: a motor that grips again after such an episode throws the craft the other way. That counts too
# when the opposite motor had been within SPIN_MIN_MARGIN of its minimum, so no correction was left to make.
SPIN_MIN_MARGIN = 0.03
# Design choice: a yaw spin with the throttle output at maximum. The craft stays level while it turns at
# SPIN_DPS or more against a yaw output past SPIN_OUT for SPIN_S, and the throttle output passes the firmware's
# minimum for the thrust-loss check. Three forum copters under control until then did so, all with a dead motor.
SPIN_DPS, SPIN_OUT, SPIN_S = 60.0, 0.4, 0.5
# The firmware names the motor with the highest output, whatever drove it there. When one motor of a quad fails, the mixer
# lowers the one opposite it; both of them above the other two is a yaw torque, since opposite motors turn the same way.
# Design choice: at every detection the second of the pair is within PAIR_SLACK (output range) of the first, and the craft
# sinks by PAIR_SINK_MS at most, so its thrust still carries nearly all of its weight. Of the forum quads whose firmware
# named a motor and that hover below HOVER_UNDERPOWERED 120157_0, 144337_0 and 51962_1 do, each labelled too heavy for its motors. The nearest failed
# motors, 137629_0 and 80581_0, lead their opposite by 0.29 and 0.44.
PAIR_SLACK, PAIR_SINK_MS = 0.2, 1.5
# A craft that sinks faster than that, still level, with one motor at its maximum and its opposite the lowest, is short of that
# motor's thrust. Design choice: PAIR_SINK_MS over SINK_SAMPLES or more barometer samples. Of 654 forum logs eight do it, all
# labelled with a failed motor or ESC (seven of them also pass a stricter rule); the next one, 115598_0 (its compass), sinks at 1.1 m/s.
SINK_SAMPLES = 3
# The mixer lowers the motor opposite a failed one. Design choice: a named motor that ran this much (output range) above the one
# opposite it is no plain lack of headroom, however heavy the craft: at most 0.32 on the five heavy forum copters, 0.45 or more
# where the motor had failed (98067_0).
HEAVY_LEAD = 0.4
# H_RSC_RUNUP_TIME's default (AP_MotorsHeli_RSC.h, AP_MOTORS_HELI_RSC_RUNUP_TIME).
H_RSC_RUNUP_DEFAULT_S = 10.0
# AP_MotorsMatrix::check_for_failed_motor calls the thrust balanced while the highest output is at most BALANCED times
# the mean. Design choice: with that, a sink that shrank by SLOWING_MS in the second before the detection shows more
# thrust than weight: 104106_0 went from 8.0 to 2.3 m/s; at the other detections it shrank by 1.2 m/s at most.
# ROOM_LEFT: 1 / BALANCED, the mean output above which no motor can stand out by that ratio. STANDS_RPM: design choice.
BALANCED, SLOWING_MS, ROOM_LEFT, STANDS_RPM = 1.25, 2.0, 0.8, 0.25
# Design choice: a fall out of a calm hover straight at one motor (CALM_COS), whose output had risen by CALM_RISE to
# CALM_FULL while the rate controller pushed the other way (CALM_OUT), when CALM_FROM_S to CALM_TO_S before the tilt
# error passed CALM_TILT_DEG it was under CALM_ERR_DEG and the rate output moved by CALM_SWING at most. It is for the
# falls too fast for the corner pattern at 10 Hz logging (42527_0). Of the forum logs that pass each is labelled with a
# failed motor or ESC; two of them were less calm before (40649_0, 68351_2: up to 2.6 deg and 0.16). Another, 140808_0, hit a tree: its motor stopped the turn (CORNER_SLOWED) before the
# craft was over CALM_OVER_DEG. It must have flown for attitude.CORNER_FLYING_S; 89417_0 stood on the ground in the calm window.
CALM_COS, CALM_FULL, CALM_RISE, CALM_OUT = 0.85, 0.9, 0.25, 0.35
CALM_TILT_DEG, CALM_ERR_DEG, CALM_SWING, CALM_OVER_DEG = 25.0, 4.0, 0.3, 60.0
CALM_FROM_S, CALM_TO_S, CALM_AFTER_S = 4.0, 1.2, 0.5
# A correction that never took hold: one motor at maximum and its opposite UNANSWERED_LEAD of the output range lower
# turn a healthy craft at once, whatever tilted it. Design choice: when that holds for UNANSWERED_S (the motor at
# maximum in UNANSWERED_FULL of the samples) and the craft, whose tilt error had been under
# CRASH_CHECK_ANGLE_DEVIATION_DEG for CONTROL_BEFORE_S, ends further over toward that motor, UNANSWERED_TILT_DEG or more,
# without ever having turned back at UNANSWERED_BACK_DPS, that corner gave no thrust.
UNANSWERED_S, UNANSWERED_LEAD, UNANSWERED_FULL = 0.5, 0.3, 0.8
UNANSWERED_TILT_DEG, UNANSWERED_BACK_DPS = 10.0, 50.0
# Design choice: it had flown for UNANSWERED_FLOWN_S by then, and nobody had asked for UNANSWERED_ASKED_DEG more lean toward that motor.
UNANSWERED_FLOWN_S, UNANSWERED_ASKED_DEG = 3.0, 30.0
# The rates of the first UNANSWERED_LAG_S belong to what came before the correction.
UNANSWERED_LAG_S = 0.1
# A corner that drops and comes back: a motor or ESC that cuts out for a moment (a broken wire in its sleeve, a desync) lets
# its side fall until it pulls again. Design choice: a craft that held its target (tilt error under DROP_CALM_DEG) went more
# than CRASH_CHECK_ANGLE_DEVIATION_DEG past it, straight at one motor (DROP_COS), and not because the target moved away
# (DROP_ASKED_DEG at most); that motor went to its maximum and rose DROP_LEAD more than any other, and the craft was back on
# its target within DROP_BACK_S. Of the forum copters three do: 105190_1 at the motor its label names, 100508_0 on a label
# without a number and 132566_0 at motor 2 where the forum suspected motor 1. The next is 72610_0, 22 deg in a windy descent.
# A hard gust can do the same once, so this is WARN.
DROP_CALM_DEG, DROP_ASKED_DEG, DROP_COS, DROP_LEAD, DROP_BACK_S = 5.0, 3.0, 0.85, 0.1, 3.0
DROPPED_CORNER_TITLE = "The corner of motor"
# A motor that weakens need not reach its maximum. Design choice: a copter FALL_M up that had held its target (tilt error under
# FALL_CALM_DEG from 3 to FALL_SUDDEN_S before) goes FALL_DEG off it toward one motor (FALL_COS) while that motor runs highest, its
# opposite stands at MOT_SPIN_MIN and it leads that one by FALL_LEAD of the range, for FALL_S. Of the 13 labelled forum copters that do, 11
# lost that motor's thrust and 2 had heated it by oscillation; 87022_0 (motor 1 burnt out) matches no other pattern here.
FALL_M, FALL_CALM_DEG, FALL_SUDDEN_S, FALL_DEG, FALL_COS, FALL_LEAD, FALL_S = (
    2.0,
    8.0,
    0.8,
    20.0,
    0.7,
    0.3,
    0.4,
)
# Lower than FALL_M, or with the opposite motor not down to idle, the same fall counts from this height on when the motor leads the
# opposite one by FALL_WIDE_LEAD of the range, as a warning. Design choice: three of about 980 forum logs pass that no other pattern here
# finds: 50593_1 and 55598_0 (thrust lost to an ESC and to its signal wires) and 98276_0 (a mode mix-up). The same three pass at a
# lead of 0.55 and from 0.5 m on; from the ground on, three craft that tipped over for another reason join (146609_0, 33507_0, 65365_4).
FALL_LOW_M, FALL_WIDE_LEAD = 0.8, 0.45
TUMBLING_MODES = (14, 18)  # Copter FLIP and THROW
DROP_START_DEG, DROP_BEFORE_S = 10.0, (1.2, 0.4)
# What clears the motor of a falling corner (not_that_motor). Design choices: a craft that came down by LANDING_DROP_M
# in LANDING_S (Copter's LAND_SPEED makes 2.5 m of it) to under CORNER_HEIGHT_M is landing: 42527_0, 134912_0 and
# 138968_0 lost a motor that low, in a hover. One within LEVEL_ERR_DEG of its demand from LEVEL_FROM_S to LEVEL_TO_S later has recovered.
CORNER_HEIGHT_M, LANDING_S, LANDING_DROP_M = 1.0, 5.0, 1.5
CARRIED_SHARE = (
    1.3  # of the median output of the other motors: a craft with six or more flies on with one dead
)
LEVEL_FROM_S, LEVEL_TO_S, LEVEL_ERR_DEG = 5.0, 10.0, 15.0
# With six or more motors a craft can stay level on a dead one, and then nothing reaches the maximum: the motor opposite
# stops at its minimum, and the dead one is driven far above the others for nothing. Design choice: CARRIED_FULL of the
# range, CARRIED_LEAD above the median of the motors beside the axis, in averages over CARRIED_S that add up to CARRIED_S more.
# Of 933 forum logs seven pass: in the six with a labelled cause it is that motor. Next below: healthy or
# merely unbalanced hexacopters at 0.52-0.68 and leads of 0.15-0.19, and 53734_3, whose averages add up to 1 s.
CARRIED_FULL, CARRIED_LEAD, CARRIED_S = 0.75, 0.2, 3.0
# A craft that meanwhile turns at SPIN_DPS against a yaw output past SPIN_OUT has lost that motor's torque as well, so less is
# enough. Design choice: SPUN_FULL and SPUN_LEAD over SPUN_S, for one motor only. Of 995 forum logs four pass (32965_0, 69170_0,
# 77581_0, 78702_0), and each is labelled with that motor. In 118122_0, which spins from the takeoff on, three motors in turn do.
SPUN_FULL, SPUN_LEAD, SPUN_S = 0.6, 0.12, 1.0
# QuadPlane: air forces grow with the square of the speed, so at half the slowest flying speed they are a
# quarter of the weight at most; faster than that the wing and tail can tip it over as well as a motor.
HOVER_SPEED_SHARE = 0.5
# Design choice: from 3 s to 0.5 s before, no faster than 1.5 m/s over the ground and leaning 5 deg or less.
STANDING_S, STANDING_MS, STANDING_LEAN_DEG = (3.0, 0.5), 1.5, 5.0
# Design choice: an output-signature episode corroborates the firmware's detection when it
# overlaps the detection time within this slack (the firmware fires after 1 s of the pattern).
DETECTION_SLACK_S = 2.0

# SERVOn_FUNCTION exists for up to 32 outputs (SRV_Channel.h: NUM_SERVO_CHANNELS <= 32).
# A motor on an output RCOU does not log (C15 and up) cannot be judged.
SERVO_OUTPUTS = 32
_MOTOR_FUNCTION = {k: 32 + k for k in range(1, 9)} | {k: 73 + k for k in range(9, 13)}

EQUAL_SHARE = (
    0.03  # design choice: outputs this close, of the motors' range, are equal; the message picks one of them
)


def _hold(src_t: np.ndarray, src_v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Sample-and-hold ``src_v`` at ``t`` (NaN before the first sample)."""
    if src_t.size == 0:
        return np.full(t.shape, np.nan)
    i = np.searchsorted(src_t, t, side="right") - 1
    out = src_v[np.clip(i, 0, None)].astype(float)
    out[i < 0] = np.nan
    return out


def _hovering(log: FlightLog, t: float) -> bool:
    """A QuadPlane slow enough at ``t`` that its motors, not its wing, hold it up and level.

    An airspeed sensor can read far too high (63807_0: 20 m/s, climbing straight up). A craft that stands over the ground
    and level has no such wind against it.
    """
    times, speed = log.series("CTUN", "As")
    if not times.size:  # Plane 3.8 and older log it in ARSP only
        times, speed = log.series("ARSP", "Airspeed")
    vmin = log.param("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    if times.size and vmin and float(np.interp(t, times, speed)) <= HOVER_SPEED_SHARE * vmin:
        return True
    tg, over_ground = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    calm = (tg >= t - STANDING_S[0]) & (tg <= t - STANDING_S[1])
    level = (ta >= t - STANDING_S[0]) & (ta <= t - STANDING_S[1])
    return bool(
        calm.sum() >= 3
        and level.any()
        and over_ground[calm].max() <= STANDING_MS
        and float(np.median(np.hypot(roll, pitch)[level])) <= STANDING_LEAN_DEG
    )


def _onset(detected: float | None, sig: dict | None) -> float | None:
    """When the thrust loss began: the firmware fires only after THRUST_LOSS_CHECK_TRIGGER_SEC of
    the pattern, so it started at least that long before the detection (or when the corroborating
    output pattern began, if earlier)."""
    if detected is None:
        return sig["start"] if sig else None
    start = detected - THRUST_LOSS_CHECK_TRIGGER_SEC
    return min(start, sig["start"]) if sig else start


def _frame(log: FlightLog) -> tuple[float | None, float | None]:
    """(FRAME_CLASS, FRAME_TYPE), of the VTOL motors on a QuadPlane.

    Q_FRAME_CLASS counted from 0:Quad before Plane 3.8 (quadplane.cpp, ArduPlane-3.7.1); 3.8 numbers it like Copter and
    flies 0 as a quad.
    """
    if log.meta.vehicle_kind != "plane":
        return log.frame()
    fc, ft = log.params.get("Q_FRAME_CLASS"), log.params.get("Q_FRAME_TYPE")
    version = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    if fc is not None and (fc == 0 or (version and (int(version[1]), int(version[2])) < (3, 8))):
        fc += 1
    return fc, ft


def frame_geometry(log: FlightLog) -> tuple[tuple[float, float], ...] | None:
    """Per-motor (roll, pitch) factors for this frame, or None if the frame is not a known matrix."""
    fc, ft = _frame(log)
    if fc is None:
        return None
    geo = FRAME_GEOMETRY.get((int(fc), int(ft if ft is not None else 1)))
    return geo if geo is not None else FRAME_DEFAULT.get(int(fc))


def frame_yaw(log: FlightLog) -> tuple[float, ...] | None:
    """Per-motor yaw factors for this frame (above 0: turns counter-clockwise), or None if it is not a known matrix."""
    fc, ft = _frame(log)
    if fc is None:
        return None
    return FRAME_YAW.get((int(fc), int(ft if ft is not None else 1)), FRAME_YAW_DEFAULT.get(int(fc)))


def corner_geometry(log: FlightLog) -> tuple[tuple[float, float], ...] | None:
    """``frame_geometry``, with the tricopter: for the rules that read only a motor and the ones opposite it.

    Its missing motor 3 is a row without a direction, which has no opposite; a rule that compares a motor with all the
    others would read that output as a motor.
    """
    geo = frame_geometry(log)
    if geo is not None:
        return geo
    fc, ft = _frame(log)
    if fc is None or int(fc) != TRI_CLASS:
        return None
    if ft is not None and int(ft) == TRI_REVERSED_TYPE:
        return tuple((roll, -pitch + 0.0) for roll, pitch in TRI_GEOMETRY)
    return TRI_GEOMETRY


def opposite_side(geo: tuple[tuple[float, float], ...], motor: int) -> list[int]:
    """0-based motors on the far side from ``motor`` (several for coaxial frames; [] if none)."""
    v = np.array(geo[motor], dtype=float)
    vn = np.linalg.norm(v)
    if vn == 0:
        return []
    if len(geo) == len(TRI_GEOMETRY) and any(not any(w) for w in geo):
        # On a tricopter no motor stands across: both others answer a corner, the front ones for roll, the rear one for pitch.
        return [j for j, w in enumerate(geo) if any(w) and j != motor]
    cos = []
    for j, w in enumerate(geo):
        wn = np.linalg.norm(w)
        cos.append(float(np.dot(v, w) / (vn * wn)) if wn > 0 and j != motor else np.inf)
    best = min(cos)
    if best > OPPOSITE_MAX_COS:
        return []
    return [j for j, c in enumerate(cos) if c <= best + SAME_SIDE_COS]


def same_side(geo: tuple[tuple[float, float], ...], motor: int) -> list[int]:
    """0-based motors at the same position as ``motor`` (itself plus any coaxial partner)."""
    v = np.array(geo[motor], dtype=float)
    return [j for j, w in enumerate(geo) if np.allclose(w, v, atol=1e-3)]


def motor_prefix(log: FlightLog) -> str:
    """Prefix of the AP_MotorsMulticopter parameters: Q_M_ on a QuadPlane, MOT_ on Copter."""
    return "Q_M_" if log.meta.vehicle_kind == "plane" else "MOT_"


def same_side_txt(geo: tuple[tuple[float, float], ...], motor: int) -> str:
    """The 1-based motors at the position of 0-based ``motor``: "3", or "1/6" on a coaxial frame, whose outputs cannot
    tell which of the two gave no thrust."""
    return "/".join(str(j + 1) for j in same_side(geo, motor))


def pwm_range(log: FlightLog, channel: str | None = None) -> tuple[float, float]:
    """PWM the motors output at actuator 0 and 1. ``channel``: the output asked about, motor 1's by default.

    Copter 4.6 refuses to arm unless 1 <= MOT_PWM_MIN < MOT_PWM_MAX ("Check MOT_PWM_MIN and
    MOT_PWM_MAX"), so an armed flight with 0 here comes from older firmware, where 0 meant
    "use the throttle channel's RC3_MIN/RC3_MAX". A QuadPlane up to Plane 4.1 has its own Q_THR_MIN_PWM and Q_THR_MAX_PWM
    for that (quadplane.cpp, set_throttle_range).
    """
    mot = motor_prefix(log)
    if int(log.params.get(mot + "PWM_TYPE", 0) or 0) in PWM_TYPES_SERVO_RANGE:
        # The firmware forces MOT_PWM_MIN/MAX to 1000/2000 and maps those onto each output's own SERVOn_MIN/MAX.
        # shortcut: type 9 is taken as linear, right for a SERVOn_TRIM in the middle; read the trim if a log needs it.
        n = (channel or motor_channel(log, 1))[1:]
        smin, smax = (
            float(log.params.get(f"SERVO{n}_{k}", v))
            for k, v in (("MIN", SERVO_MIN_DEFAULT), ("MAX", SERVO_MAX_DEFAULT))
        )
        if 1 <= smin < smax:
            return smin, smax
    # Copter 3.3 and older has no MOT_PWM_MIN at all and takes the throttle channel's range too.
    old = "FRAME" in log.params and "FRAME_CLASS" not in log.params
    pmin = float(log.params.get(mot + "PWM_MIN", 0.0 if old else PWM_MIN_DEFAULT))
    pmax = float(log.params.get(mot + "PWM_MAX", PWM_MAX_DEFAULT))
    if 1 <= pmin < pmax:
        return pmin, pmax
    names = ("Q_THR_MIN_PWM", "Q_THR_MAX_PWM") if mot == "Q_M_" else ("RC3_MIN", "RC3_MAX")
    rmin, rmax = (log.params.get(name) for name in names)
    if rmin is not None and rmax is not None and 1 <= float(rmin) < float(rmax):
        return float(rmin), float(rmax)
    return PWM_MIN_DEFAULT, PWM_MAX_DEFAULT


def on_motor_range(log: FlightLog, channel: str, pwm: np.ndarray) -> np.ndarray:
    """``pwm`` of a motor output as it would read on motor 1's range (pwm_range), so that motors compare.

    They differ only with MOT_PWM_TYPE 8 and 9, where each output has its own SERVOn_MIN/MAX.
    """
    (low, high), (own_low, own_high) = pwm_range(log), pwm_range(log, channel)
    if (own_low, own_high) == (low, high):
        return pwm
    return low + (pwm - own_low) * (high - low) / (own_high - own_low)


def undriven_spans(log: FlightLog) -> list[tuple[float, float]]:
    """When a switch held the motors: the emergency stop, or the interlock and a helicopter's run-up after it."""
    heli = log.meta.vehicle_kind == "heli"
    runup = float(log.params.get("H_RSC_RUNUP_TIME", H_RSC_RUNUP_DEFAULT_S)) if heli else 0.0
    return log.motor_stops() + [(a, b + runup) for a, b in log.interlock_stops()]


def held_motors(log: FlightLog) -> Callable[[float], bool]:
    """Whether the motors were held at a time: by a switch (undriven_spans), or with every output at idle or below for the
    second before it. The firmware's check goes by the throttle that is asked for, so it also fires on a copter that stands
    with the stick up while the motors wait for the interlock after an arm (65833_0): no motor can lose thrust then."""
    spans = undriven_spans(log)
    n = len(frame_geometry(log) or [])
    chans = [motor_channel(log, k + 1) for k in range(n)]
    logged = [c for c in chans if c in log.fields("RCOU")] if n else []
    t, cols = log.aligned("RCOU", logged) if logged else (np.empty(0), {})
    low, high = pwm_range(log)
    idle = low + float(log.params.get(motor_prefix(log) + "SPIN_MIN", SPIN_MIN_DEFAULT)) * (high - low)
    top = np.max([on_motor_range(log, c, cols[c]) for c in logged], axis=0) if logged else np.empty(0)

    def held(ts: float) -> bool:
        if any(a <= ts < b for a, b in spans):
            return True
        last = (t >= ts - THRUST_LOSS_CHECK_TRIGGER_SEC) & (t <= ts)
        return len(logged) == n > 0 and bool(last.any()) and bool(np.nanmax(top[last]) <= idle)

    return held


def slowing_descent(log: FlightLog, ts: float) -> tuple[float, float, float, bool] | None:
    """(sink before, sink then, thrust balance, all near full output) when the thrust at a detection at ``ts`` was even and beat the weight.

    The firmware's check asks only whether the craft sinks, not whether the sink grows.
    """
    n = len(frame_geometry(log) or [])
    tc, climb = log.series("CTUN", "CRt")
    if not n or tc.size < 2 or not tc[0] <= ts - 1.0 or not log.has("RCOU"):
        return None
    was, now = (-float(np.interp(x, tc, climb)) for x in (ts - 1.0, ts))
    pmin, pmax = pwm_range(log)
    out = []
    for motor in range(1, n + 1):
        t, pwm = log.series("RCOU", motor_channel(log, motor))
        last = pwm[(t >= ts - 1.0) & (t <= ts)]
        if not last.size:
            return None
        last = on_motor_range(log, motor_channel(log, motor), last)
        out.append(float(np.mean(last - pmin)) / (pmax - pmin))
    balance = max(out) / max(float(np.mean(out)), 1e-6)
    if was - now < SLOWING_MS or balance > BALANCED or _one_motor_stands(log, ts):
        return None
    return was, now, balance, float(np.mean(out)) > ROOM_LEFT


def _one_motor_stands(log: FlightLog, ts: float) -> bool:
    """Whether the ESC telemetry of the second before ``ts`` shows a motor that gives no thrust: its speed or its current
    under STANDS_RPM of the median (stopped, or spinning without its propeller)."""
    for field in ("RPM", "Curr"):
        levels = []
        for inst in log.instances("ESC"):
            t, v = log.series("ESC", field, inst)
            last = v[(t >= ts - 1.0) & (t <= ts)]
            if last.size:
                # An output with no motor, or no current sensor, reads 0 all along.
                levels.append((float(np.median(last)), float(np.max(v[t < ts], initial=0.0))))
        line = STANDS_RPM * float(np.median([now for now, _ in levels])) if len(levels) > 2 else 0.0
        if any(now < line < peak for now, peak in levels):
            return True
    return False


def spin_pairs_at_limit(log: FlightLog, times: list[float]) -> list[tuple[int, int]] | None:
    """The 1-based pairs of motors that led at ``times``, when a quad's two highest motors were opposite at each of them."""
    geo = frame_geometry(log)
    if geo is None or len(geo) != 4 or not times or not yaws_by_torque(log):
        return None
    chans = [motor_channel(log, k + 1) for k in range(4)]
    tc, climb = log.series("CTUN", "CRt")
    if tc.size == 0 or not set(chans) <= set(log.fields("RCOU")):
        return None
    t, pwm = log.series_many("RCOU", chans)
    low, high = pwm_range(log)
    level = np.array(
        [(on_motor_range(log, c, p) - low) / (high - low) for c, p in zip(chans, pwm, strict=True)]
    )
    pairs: list[tuple[int, int]] = []
    for ts in times:
        last, sink = (t >= ts - 1.0) & (t <= ts), (tc >= ts - 1.0) & (tc <= ts)
        if not last.any() or not sink.any() or -float(climb[sink].mean()) > PAIR_SINK_MS:
            return None
        out = level[:, last].mean(axis=1)
        first, second = (int(k) for k in np.argsort(-out)[:2])
        if opposite_side(geo, first) != [second] or out[first] - out[second] > PAIR_SLACK:
            return None
        pairs.append((min(first, second) + 1, max(first, second) + 1))
    return list(dict.fromkeys(pairs))


def _as_high_as(log: FlightLog, times: list[float], motor: int) -> list[int]:
    """The other 1-based motors that ran as high as ``motor``, within EQUAL_SHARE, or higher in the second before every one of ``times``."""
    geo = frame_geometry(log)
    if geo is None or not times or motor > len(geo):
        return []
    chans = [motor_channel(log, k + 1) for k in range(len(geo))]
    if not set(chans) <= set(log.fields("RCOU")):
        return []
    t, pwm = log.series_many("RCOU", chans)
    low, high = pwm_range(log)
    out = np.array([on_motor_range(log, c, p) for c, p in zip(chans, pwm, strict=True)]) / (high - low)
    near = set(range(len(geo))) - {motor - 1}
    for ts in times:
        last = (t >= ts - 1.0) & (t <= ts)
        if not last.any():
            return []
        level = out[:, last].mean(axis=1)
        near = {k for k in near if level[k] >= level[motor - 1] - EQUAL_SHARE}
    return sorted(k + 1 for k in near)


def _opposite_idles(log: FlightLog, times: list[float], motors: list[int], lead: float) -> bool:
    """Whether one of ``motors`` ran ``lead`` (output range) above one opposite it in the second before one of ``times``."""
    geo = frame_geometry(log)
    if geo is None:
        return False
    chans = [motor_channel(log, k + 1) for k in range(len(geo))]
    if not set(chans) <= set(log.fields("RCOU")):
        return False
    t, pwm = log.series_many("RCOU", chans)
    low, high = pwm_range(log)
    for ts in times:
        last = (t >= ts - 1.0) & (t <= ts)
        if not last.any():
            continue
        out = [
            float(on_motor_range(log, c, p[last]).mean()) / (high - low)
            for c, p in zip(chans, pwm, strict=True)
        ]
        top = max((m for m in motors if m <= len(geo)), key=lambda m: out[m - 1], default=None)
        if top is not None and any(out[top - 1] - out[k] > lead for k in opposite_side(geo, top - 1)):
            return True
    return False


def configured_channel(log: FlightLog, motor: int) -> str | None:
    """RCOU channel SERVOn_FUNCTION (RCn_FUNCTION before Plane 3.8 and Copter 3.5) assigns to 1-based ``motor``, or None."""
    fn = _MOTOR_FUNCTION.get(motor)
    for n in range(1, SERVO_OUTPUTS + 1):
        if fn is not None and log.param(f"SERVO{n}_FUNCTION", f"RC{n}_FUNCTION") == fn:
            return f"C{n}"
    return None


def highest_motor(log: FlightLog) -> tuple[np.ndarray, np.ndarray, float]:
    """(times, output of the motor that is driven hardest, the output of ground idle) of a multicopter, empty when not known."""
    from .motors import MotorsCheck

    motors, configured = MotorsCheck._motor_channels(log)
    if (
        log.meta.vehicle_kind != "copter"
        or not configured
        or not motors
        or not set(motors) <= set(log.fields("RCOU"))
    ):
        return np.empty(0), np.empty(0), 0.0
    t, pwm = log.series_many("RCOU", motors)
    low, high = pwm_range(log)
    highest = (
        np.max([on_motor_range(log, c, p) for c, p in zip(motors, pwm, strict=True)], axis=0) if t.size else t
    )
    # A MOT_SPIN_ARM over MOT_SPIN_MIN, the least a flying motor gets, is a typing error (50724_0 has 1.0).
    spin = min(
        log.params.get("MOT_SPIN_ARM", SPIN_ARM_DEFAULT), log.params.get("MOT_SPIN_MIN", SPIN_MIN_DEFAULT)
    )
    return t, highest, low + spin * (high - low) + 2.0


def motor_channel(log: FlightLog, motor: int) -> str:
    """RCOU channel driving 1-based ``motor`` (SERVOn_FUNCTION; channel n by default)."""
    return configured_channel(log, motor) or f"C{motor}"


def not_that_motor(log: FlightLog, start: float, channel: str) -> bool:
    """Whether what came at and after ``start`` clears the motor on ``channel`` that a falling corner points at.

    The craft was touching down then (a leg that catches tips it the same way), or it flew on level afterwards without
    driving that motor to its maximum, as only a craft with all its motors does.
    """
    from .attitude import height_over_takeoff
    from .motors import MotorsCheck

    # Barometers read in decimetres, so half a second on either end of the descent.
    height = height_over_takeoff(log, np.r_[start - LANDING_S, start] + np.linspace(-0.5, 0.0, 6)[:, None])
    if height is not None:
        above, now = (float(np.median(h)) for h in height.T)
        after = height_over_takeoff(log, start + np.linspace(0.5, LANDING_S, 6))
        fell_on = (
            after is not None and now - float(after.min()) >= LANDING_DROP_M
        )  # the ground is lower down there
        if abs(now) < CORNER_HEIGHT_M and above - now >= LANDING_DROP_M and not fell_on:
            return True
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    a, b = start + LEVEL_FROM_S, start + LEVEL_TO_S
    later = (t >= a) & (t <= b)
    flying = airborne_mask(log, t)
    if not later.any() or t[-1] < b or flying is None or not flying[later].all():
        return False
    level_height = height_over_takeoff(log, t[later])
    if level_height is not None and np.abs(level_height).min() < CORNER_HEIGHT_M:
        return False
    to, pwm = log.series("RCOU", channel)
    pwm = pwm[(to >= a) & (to <= b)]
    # Six and more motors hold a craft level without one of them, which the mixer then drives harder than the rest.
    outputs = [c for c in MotorsCheck._motor_channels(log)[0] if c in log.fields("RCOU")]
    if len(outputs) >= 6 and pwm.size:

        def lead(since: float, until: float) -> float:
            shares = {}
            for c in {*outputs, channel}:
                tc, v = log.series("RCOU", c)
                lo, hi = pwm_range(log, c)
                shares[c] = float(np.median((v[(tc >= since) & (tc <= until)] - lo) / (hi - lo)))
            return shares[channel] / float(np.median([v for c, v in shares.items() if c != channel]))

        # A load off the centre has it work harder all the time.
        if lead(a, b) > CARRIED_SHARE * max(1.0, lead(start - LANDING_S, start - 0.5)):
            return False
    low, high = pwm_range(log, channel)
    spin_max = float(log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT))
    return (
        pwm.size > 0
        and float(np.hypot(wrap_180(r - dr), p - dp)[later].max()) < LEVEL_ERR_DEG
        and float(np.median(pwm)) < low + (spin_max - SATURATED_MARGIN) * (high - low)
    )


def _calm_fall_note(log: FlightLog, lost_at: float) -> tuple[str, dict[str, float], str] | None:
    """A craft hovering calmly that falls straight at one motor while that motor is driven to full output.

    ``lost_at``: when the attitude was lost; an earlier lean that the craft recovered from is another event.
    """
    from .attitude import CORNER_FLYING_S, CORNER_SLOWED

    geo = corner_geometry(log)
    if geo is None or not log.has_all("RATE", "RCOU", "ATT"):
        return None
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    flying = airborne_mask(log, t)
    err = np.vstack([(r - dr + 180.0) % 360.0 - 180.0, p - dp])
    size = np.hypot(*err)
    tipped = np.flatnonzero((size > CALM_TILT_DEG) & (True if flying is None else flying))
    tipped = tipped[t[tipped] >= lost_at - CALM_AFTER_S]
    if flying is None or not tipped.size:
        return None
    t0 = float(t[tipped[0]])
    before = (t >= t0 - CORNER_FLYING_S) & (t < t0)
    calm = (t > t0 - CALM_FROM_S) & (t < t0 - CALM_TO_S)
    if (
        t[0] > t0 - CORNER_FLYING_S
        or not calm.any()
        or not flying[before].all()
        or float(np.max(size[calm])) > CALM_ERR_DEG
    ):
        return None
    fall = err[:, tipped[0]] / size[tipped[0]]
    away = [-float(np.dot(fall, g)) / max(float(np.hypot(*g)), 1e-6) for g in geo]
    motor = int(np.argmax(away))
    ch = motor_channel(log, motor + 1)
    if away[motor] < CALM_COS or ch not in log.fields("RCOU"):
        return None
    pmin, pmax = pwm_range(log)
    tc, pwm = log.series("RCOU", ch)
    act = (on_motor_range(log, ch, pwm) - pmin) / (pmax - pmin)
    near = (tc > t0 - 0.6) & (tc < t0 + 0.4)
    usual = act[(tc > t0 - CALM_FROM_S) & (tc < t0 - CALM_TO_S)]
    tr, (rr, ro, pr, po) = log.series_many("RATE", ["R", "ROut", "P", "POut"])
    quiet = (tr > t0 - CALM_FROM_S) & (tr < t0 - CALM_TO_S)
    during = np.abs(tr - t0) < 0.3
    if not near.any() or not usual.size or not quiet.any() or not during.any():
        return None
    full, was = float(np.max(act[near])), float(np.median(usual))
    push = -float((ro * fall[0] + po * fall[1])[during].min())
    if (
        full < CALM_FULL
        or full - was < CALM_RISE
        or push < CALM_OUT
        or max(np.ptp(ro[quiet]), np.ptp(po[quiet])) > CALM_SWING
    ):
        return None
    over = t[tipped][size[tipped] >= CALM_OVER_DEG]
    end = min(t0 + CALM_AFTER_S, float(over[0]) if over.size else np.inf)
    turn = (rr * fall[0] + pr * fall[1])[(tr >= t0 - 0.3) & (tr <= end)]
    if turn.size and (turn < CORNER_SLOWED * np.maximum.accumulate(turn)).any():
        return None  # the correction worked: something else had turned the craft
    start = float(tc[near][np.argmax(act[near] >= was + CALM_RISE / 2)])
    if not_that_motor(log, start, ch):
        return None
    name = same_side_txt(geo, motor)
    # 89417_0 fell as it left the ground: what was calm before was the stand, not a hover.
    ground = t[(t < t0) & ~flying]
    lifted = float(t[t > ground[-1]][0]) if ground.size else float(t[0])
    hovered = lifted <= t0 - CALM_FROM_S
    since = "out of a calm hover" if hovered else f"{t0 - lifted:.1f} s after takeoff, level until then"
    text = (
        f" It began at motor {name}'s corner: {since} (tilt error under {CALM_ERR_DEG:.0f} deg) the craft "
        f"fell toward motor {name} from {start:.1f} s, passing {CALM_TILT_DEG:.0f} deg at {t0:.1f} s, while motor "
        f"{motor + 1} ({ch}) went from {was * 100:.0f}% to {full * 100:.0f}% output and the rate controller asked for "
        f"{min(push, 1.0) * 100:.0f}% of full correction the other way (RCOU, RATE). A corner that falls while its motor is "
        "driven that hard was not producing its thrust: a failed motor, ESC, signal or propeller."
        + ("" if hovered else " A leg that catches the ground at that corner would look the same.")
    )
    samples = {
        "corner_motor": float(motor + 1),
        "corner_start_s": round(start, 2),
        "corner_held_s": round(max(t0 - start, 0.0), 2),
        "fall_direction_cos": round(away[motor], 2),
        "output_before": round(was, 2),
        "output_peak": round(full, 2),
    }
    return text, samples, name


def _unanswered_note(log: FlightLog, lost_at: float) -> tuple[str, dict[str, float], str] | None:
    """The first motor driven to its maximum, far above its opposite, without turning the craft back.

    ``lost_at``: when the attitude was lost; the correction starts within CORNER_LOOKBACK_S before it.
    """
    from .attitude import CORNER_AFTER_S, CORNER_LOOKBACK_S

    geo = corner_geometry(log)
    if geo is None or not log.has_all("RATE", "RCOU", "ATT"):
        return None
    chans = [motor_channel(log, k + 1) for k in range(len(geo))]
    if not set(chans) <= set(log.fields("RCOU")):
        return None
    t, outputs = log.series_many("RCOU", chans)
    near = (t >= lost_at - CORNER_LOOKBACK_S) & (t <= lost_at + CORNER_AFTER_S + UNANSWERED_S)
    t = t[near]
    if t.size < 3:
        return None
    pmin, pmax = pwm_range(log)
    pwm = np.vstack([on_motor_range(log, c, v[near]) for c, v in zip(chans, outputs, strict=True)])
    out = (pwm - pmin) / (pmax - pmin)
    spin_max = float(log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT))
    ta, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    err = np.vstack([wrap_180(r - dr), p - dp])
    size = np.hypot(*err)
    tr, rates = log.series_many("RATE", ["R", "P"])
    flying = airborne_mask(log, ta)
    if flying is None:
        return None
    found = []
    for k in range(len(geo)):
        group, opp = same_side(geo, k), opposite_side(geo, k)
        if group[0] != k or not opp:
            continue
        # A motor's factors point where its thrust turns the craft, so it falls the other way.
        side = -np.array(geo[k], dtype=float) / float(np.hypot(*geo[k]))
        tilt, turn = side @ err, side @ np.asarray(rates)
        asked = side @ np.vstack([dr, dp])
        high, low = out[group].max(axis=0), out[opp].mean(axis=0)
        full = high >= spin_max - SATURATED_MARGIN
        for a in t[full & ~np.r_[False, full[:-1]]]:
            b = a + UNANSWERED_S
            held = (t >= a) & (t <= b)
            flown = (ta >= a - UNANSWERED_FLOWN_S) & (ta < a)
            before = (ta >= a - CONTROL_BEFORE_S) & (ta < a)
            during = (tr >= a + UNANSWERED_LAG_S) & (tr <= b)
            if (
                a > lost_at + CORNER_AFTER_S
                or min(t[-1], ta[-1]) < b
                or held.sum() < 3
                or not before.any()
                or not during.any()
                or full[held].mean() < UNANSWERED_FULL
                or ta[0] > a - UNANSWERED_FLOWN_S
                or not flying[flown].all()
                or size[before].max() >= CRASH_CHECK_ANGLE_DEVIATION_DEG
                # A stick thrown over to that side turned it there, and a heavy craft swings past the new angle.
                or np.interp(a, ta, asked) - asked[flown].min() >= UNANSWERED_ASKED_DEG
            ):
                continue
            lead = float((high - low)[held].mean())
            was, now = float(np.interp(a, ta, tilt)), float(np.interp(b, ta, tilt))
            if (
                lead >= UNANSWERED_LEAD
                and now >= max(UNANSWERED_TILT_DEG, was)
                and turn[during].min() >= -UNANSWERED_BACK_DPS
                and not not_that_motor(log, float(a), chans[k])
            ):
                found.append((float(a), k, lead, was, now, float(low[held].mean())))
                break
    if not found:
        return None
    a, k, lead, was, now, low_mean = min(found)
    opp_txt = "/".join(str(j + 1) for j in opposite_side(geo, k))
    name = same_side_txt(geo, k)
    text = (
        f" It began at motor {name}'s corner: from {a:.1f} s motor {name} ({chans[k]}) ran at its maximum output and motor "
        f"{opp_txt} at {low_mean * 100:.0f}%, a correction that turns a healthy craft back at once, yet in the next "
        f"{UNANSWERED_S:.1f} s the tilt error toward motor {name} went from {max(was, 0.0):.0f} to {now:.0f} deg (RCOU, ATT, "
        "RATE). That corner was not producing its thrust: a failed motor, ESC, signal or propeller. Something that "
        "holds the craft at that corner, such as a branch, a line or the ground, would look the same."
    )
    samples = {
        "corner_motor": float(k + 1),
        "corner_start_s": round(a, 2),
        "corner_held_s": UNANSWERED_S,
        "output_lead": round(lead, 2),
        "tilt_before_deg": round(was, 1),
        "tilt_after_deg": round(now, 1),
    }
    return text, samples, name


@register_check
class ThrustLossCheck(Check):
    id = "thrust_loss"
    title = "Thrust loss on a motor"
    category = "motors"
    requires: set[str] = set()  # MSG / ERR / MOTB / RCOU are each optional evidence
    # Heli too: Copter runs thrust_loss_check on every frame, and the firmware-verdicts check
    # leaves this message to this check. The output signature needs a matrix frame, so on a
    # heli only the firmware's own detection is reported.
    # Plane: only a QuadPlane's motor that fails and tips it over; the firmware-verdicts check
    # reports Plane's own "Potential VTOL Thrust Loss".
    vehicles = {"copter", "heli", "plane"}
    description = (
        "Firmware thrust-loss detection (message, ERR, MOTB thrust boost) and the same signature in the "
        "motor outputs: one motor at maximum, its geometric opposite lowest, sinking at high throttle, or "
        "the same outputs on a controlled vehicle that then tips toward that motor outside the firmware's gates. Also a corner that drops with its motor at maximum and comes back."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        plane = log.meta.vehicle_kind == "plane"
        if plane and not log.params.get("Q_ENABLE"):
            return []
        if plane and log.params.get("Q_TILT_MASK"):
            # Tilted motors drive the aircraft forward: maximum output alone says nothing there.
            return self._fallen_corner_findings(log)
        firmware = None if plane else self._firmware_evidence(log)
        episodes = [] if plane else self._signature_episodes(log)
        if firmware is not None:
            # Only an episode around the detection corroborates it; one elsewhere in the
            # flight (e.g. later, while thrust boost was already on) is a different event.
            t0 = firmware["start"]
            near = [
                e
                for e in episodes
                if t0 is not None
                and e["start"] <= t0 + DETECTION_SLACK_S
                and e["end"] >= t0 - DETECTION_SLACK_S
            ]
            sig = max(near, key=lambda e: e["duration"]) if near else None
            # The firmware waits for a level, sinking craft at full throttle. The named motor may have been pinned at
            # its maximum long before that, while the craft spun or leaned: that is when its thrust went.
            pinned = [
                e["run_start"]
                for e in (self._signature_episodes(log, firmware_gate=False) if t0 is not None else [])
                if set(e["group"]) & set(firmware["motors"])
                and len(firmware["motors"]) == 1
                and e["start"] <= t0 <= e["end"] + DETECTION_SLACK_S
            ]
            # Six or more motors: it flew on with that motor dead, below the maximum the firmware waits for (77581_0, 175 s).
            carried = [
                f.evidence.time_start_s
                for f in (self._carried_motor_findings(log) if t0 is not None and not plane else [])
                if firmware["motors"] == [int(f.evidence.samples["motor"])] and f.evidence.time_start_s <= t0
            ]
            return [self._firmware_finding(log, firmware, sig, min(pinned + carried, default=None))]
        if episodes:
            longest = max(episodes, key=lambda e: e["duration"])
            end = longest["end"]
            for e in episodes:  # in time for each motor; a bounce off its maximum does not end it
                if e["motor"] == longest["motor"] and end < e["start"] <= end + RECOVERED_S:
                    end = e["end"]
            return self._weak_motor_findings(log) or [self._signature_finding({**longest, "end": end})]
        from ..timeline import hard_hits  # late: the timeline reads the checks
        from .attitude import followed_until

        hits = [h for h in hard_hits(log) if followed_until(log, h)] if log.has("IMU") else []

        def hit_first(e: dict) -> bool:
            # Pushed over by what it hit, before that motor had been at its maximum for the second the pattern takes: it then
            # fights the push, and that is no sign of a failed motor (32040_0).
            return any(
                e["run_start"] <= h < e["run_start"] + THRUST_LOSS_CHECK_TRIGGER_SEC and h <= e["past_s"]
                for h in hits
            )

        # Outside the firmware's gates its check cannot fire; the same output pattern on a
        # controlled vehicle that then tips toward that motor is the motor failing.
        lost = [
            e
            for e in self._signature_episodes(log, firmware_gate=False)
            if e["peak_err_deg"] > CRASH_CHECK_ANGLE_DEVIATION_DEG
            and not hit_first(e)
            and e["controlled_before"]
            and (e["toward"] or e["rebound"])
            and not not_that_motor(log, e["run_start"], e["channel"])
        ]
        if plane:
            lost = [e for e in lost if _hovering(log, e["run_start"])]
        if not lost:
            return self._fallen_corner_findings(log) or (
                []
                if plane
                else self._weak_motor_findings(log)
                or self._yaw_spin_findings(log)
                or self._carried_motor_findings(log)
                or self._dropped_corner_findings(log)
                or self._sinking_findings(log)
                or self._weak_motor_findings(log, wide=True)
            )
        found = self._lost_control_finding(min(lost, key=lambda e: e["start"]))
        since = found.evidence.time_start_s or 0.0
        for first in self._fallen_corner_findings(log):
            began, over = first.evidence.time_start_s, first.evidence.time_end_s
            if first.title == found.title and began is not None and over is not None and over < since:
                # The craft caught itself once before that motor turned it over (17775_1).
                found.evidence.time_start_s = began
                found.explanation += (
                    f" It began before that: at t={began:.1f}s the same corner had dropped with its motor driven far above the opposite "
                    "one (RCOU, RATE), and the craft caught itself."
                )
        return [found]

    def _weak_motor_findings(self, log: FlightLog, wide: bool = False) -> list[Finding]:
        """Copter: it fell toward the motor that ran highest, with the opposite one at idle (FALL_M) or far below it (``wide``)."""
        from .attitude import LEVEL_AGAIN_S, height_over_takeoff

        geo = frame_geometry(log)
        t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
        flying = airborne_mask(log, t)
        if geo is None or flying is None or t.size < 10:
            return []
        chans = [motor_channel(log, k + 1) for k in range(len(geo))]
        height = height_over_takeoff(log, t)
        if height is None or not set(chans) <= set(log.fields("RCOU")):
            return []
        flying = flying & ~log.mode_mask(t, {*TUMBLING_MODES}) & (height >= (FALL_LOW_M if wide else FALL_M))
        err = np.vstack([wrap_180(r - dr), p - dp])
        size = np.hypot(*err)
        to, pwm = log.series_many("RCOU", chans)
        if not to.size:
            return []  # the outputs hold no number
        low, high = pwm_range(log)
        out = np.vstack(
            [
                np.interp(t, to, (on_motor_range(log, c, v) - low) / (high - low))
                for c, v in zip(chans, pwm, strict=True)
            ]
        )
        idle = float(log.params.get(motor_prefix(log) + "SPIN_MIN", SPIN_MIN_DEFAULT)) + SATURATED_MARGIN
        arms = np.array(geo, dtype=float)
        arms /= np.maximum(np.hypot(*arms.T), 1e-6)[:, None]
        toward = -(arms @ (err / np.maximum(size, 1e-6)))
        falls = []
        for k, opposite in enumerate(np.argmin(arms @ arms.T, axis=1)):
            falling = (
                flying
                & (size >= FALL_DEG)
                & (toward[k] >= FALL_COS)
                & (wide | (out[opposite] <= idle))
                & (out[k] >= out.max(axis=0) - SATURATED_MARGIN)
                & (out[k] - out[opposite] >= (FALL_WIDE_LEAD if wide else FALL_LEAD))
            )
            for iv in intervals_above(t, falling.astype(float), 0.5, FALL_S):
                calm = (t > iv.start_s - 3.0) & (t < iv.start_s - FALL_SUDDEN_S)
                # A second fall right after one is the same loss.
                level = (t > iv.start_s - LEVEL_AGAIN_S) & (t < iv.start_s - FALL_SUDDEN_S)
                if calm.any() and size[calm].max() < FALL_CALM_DEG and size[level].max() < FALL_DEG:
                    falls.append((iv, k, int(opposite)))
        if not falls:
            return []
        iv, k, opposite = min(falls, key=lambda f: f[0].start_s)
        during = (t >= iv.start_s) & (t <= iv.end_s)
        name, peak, share = same_side_txt(geo, k), float(size[during].max()), float(out[k, during].max())
        lowest = float(out[opposite, during].min())
        return [
            make_finding(
                self.id,
                Severity.WARN if wide else Severity.CRITICAL,
                f"Thrust{'-loss pattern' if wide else ' loss'} on motor {name}",
                f"At t={iv.start_s:.1f}s the copter, which had held its target attitude, fell toward motor {name}, {peak:.0f} deg off that "
                f"target. For {iv.duration_s:.1f} s that motor ran higher than all others, at up to {share:.0%} of its output, and the "
                f"opposite motor {opposite + 1} "
                + (
                    f"was cut to {lowest:.0%} (ATT, RCOU): the mixer was correcting against that fall with a wide margin, and the craft "
                    "kept leaning. The usual reason is a motor that gives less thrust than its output asks for, but close to the "
                    "ground or in a gust a sound motor can look the same for a moment. "
                    if wide
                    else "stood at idle (ATT, RCOU): the strongest correction there is against that fall, and the craft "
                    "kept leaning. So the motor gave less thrust than its output asks for. "
                )
                + "It need not have stopped: a motor that burns "
                "out, an ESC that gets too hot or a damaged propeller weakens first.",
                recommendation=f"Do not fly on. Check motor {name}: turn it by hand, smell and look for burnt windings, compare its and its "
                "ESC's temperature with the others after a short hover, and check its propeller, wires and solder joints.",
                time_start_s=iv.start_s,
                time_end_s=iv.end_s,
                message_types=["ATT", "RCOU"],
                samples={
                    "motor": float(k + 1),
                    "peak_err_deg": round(peak, 1),
                    "output_peak": round(share, 2),
                },
            )
        ]

    def _sinking_findings(self, log: FlightLog) -> list[Finding]:
        """The same outputs while the craft stayed level but came down: below the throttle the firmware's check asks for."""
        baro = log.instances("BARO")
        t, alt = log.series("BARO", "Alt", baro[0] if baro else None)
        for e in self._signature_episodes(log, firmware_gate=False):
            during = (t >= e["start"]) & (t <= e["end"])
            if (
                e["peak_err_deg"] >= CRASH_CHECK_ANGLE_DEVIATION_DEG
                or not e["controlled_before"]
                or during.sum() < SINK_SAMPLES
                or not_that_motor(log, e["run_start"], e["channel"])
            ):
                continue
            sink = -float(np.polyfit(t[during] - e["start"], alt[during], 1)[0])
            if sink >= PAIR_SINK_MS:
                return [self._sinking_finding(e, sink)]
        return []

    def _sinking_finding(self, sig: dict, sink: float) -> Finding:
        return make_finding(
            self.id,
            Severity.WARN,
            f"Thrust-loss pattern on motor {sig['name']}",
            f"For {sig['duration']:.1f} s from t={sig['start']:.1f}s motor {sig['name']} ({sig['channel']}) was at maximum output "
            f"while the other motors had headroom and the opposite motor ({sig['opposite_txt']}) was the lowest, and the vehicle came "
            f"down at {sink:.1f} m/s (BARO.Alt) near level. The mixer cannot give the others more without tipping it over, so a "
            "motor that gives too little thrust takes the whole craft down. The firmware's own thrust-loss check waits for "
            f"{THRUST_LOSS_CHECK_MINIMUM_THROTTLE:.0%} throttle for {THRUST_LOSS_CHECK_TRIGGER_SEC:.0f} s, so it stayed silent here.",
            recommendation=f"Inspect motor {sig['name']}, its ESC (solder joints, signal wire, desync) and propeller before flying "
            "again; confirm the motor order matches the frame type.",
            time_start_s=sig["run_start"],
            time_end_s=sig["end"],
            message_types=["RCOU", "BARO", "ATT"],
            samples={
                "motor": sig["motor"],
                "signature_s": round(sig["duration"], 2),
                "sink_ms": round(sink, 1),
            },
        )

    def _carried_motor_findings(self, log: FlightLog) -> list[Finding]:
        """Six or more motors: level flight with one motor driven far above the rest and its opposite at minimum."""
        if found := self._carried(log, CARRIED_FULL, CARRIED_LEAD, CARRIED_S):
            return found[:1]
        spun = self._carried(log, SPUN_FULL, SPUN_LEAD, SPUN_S, spinning=True)
        return spun if len(spun) == 1 else []

    def _carried(
        self, log: FlightLog, full: float, lead: float, seconds: float, spinning: bool = False
    ) -> list[Finding]:
        geo = frame_geometry(log)
        if geo is None or len(geo) < 6 or not log.has_all("RCOU", "ATT"):
            return []
        chans = [motor_channel(log, k + 1) for k in range(len(geo))]
        if not set(chans) <= set(log.fields("RCOU")):
            return []
        t, pwm = log.series_many("RCOU", chans)
        flying = airborne_mask(log, t)
        if flying is None:
            return []
        low, high = pwm_range(log)
        out = np.vstack(
            [(on_motor_range(log, c, p) - low) / (high - low) for c, p in zip(chans, pwm, strict=True)]
        )
        floor = log.params.get(motor_prefix(log) + "SPIN_MIN", SPIN_MIN_DEFAULT) + SPIN_MIN_MARGIN
        ta, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
        lean_err = np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp)
        level = flying & (_hold(ta, lean_err, t) < CRASH_CHECK_ANGLE_DEVIATION_DEG)
        if spinning:
            if not log.has("RATE") or not yaws_by_torque(log):
                return []
            tr, (yaw, asked) = log.series_many("RATE", ["Y", "YOut"])
            level &= (
                _hold(tr, ((yaw * asked < 0) & (np.abs(yaw) >= SPIN_DPS) & (np.abs(asked) >= SPIN_OUT)), t)
                > 0
            )
        # Averaged: every small correction moves the outputs (77581_0: 90 s in all, no 3 s without a break).
        n = max(1, round(seconds / float(np.median(np.diff(t))))) if t.size > 1 else 1
        if t.size <= n:
            return []
        span = np.ones(n) / n
        out = np.vstack([np.convolve(o, span, "valid") for o in out])
        level = np.convolve(level.astype(float), span, "valid") > 1.0 - 0.5 / n
        since, t = t[: level.size], t[n - 1 :]
        found = []
        for k in range(len(geo)):
            group, opp = same_side(geo, k), opposite_side(geo, k)
            rest = [j for j in range(len(geo)) if j not in group and j not in opp]
            if group[0] != k or not opp or not rest:
                continue
            driven, others = out[group].min(axis=0), np.median(out[rest], axis=0)
            carried = (
                level
                & (out[opp].max(axis=0) <= floor)
                & (driven >= np.maximum(full, out[rest].max(axis=0)))
                & (driven - others >= lead)
            )
            if carried.sum() / n < 1.0:  # for as long again
                continue
            start, end = float(since[carried][0]), float(t[carried][-1])
            inside = carried & (t >= start)
            lost = ta[
                (lean_err > CRASH_CHECK_ANGLE_DEVIATION_DEG) & (ta > start) & (ta <= end + LOST_AFTER_S)
            ]
            name, opp_txt = same_side_txt(geo, k), "/".join(str(j + 1) for j in opp)
            found.append(
                make_finding(
                    self.id,
                    Severity.CRITICAL if lost.size or spinning else Severity.WARN,
                    f"Thrust loss on motor {name}, flown on the other motors",
                    f"From t={start:.1f}s the craft was held level only by driving motor {name} at "
                    f"{float(np.median(driven[inside])) * 100:.0f}% of its range with motor {opp_txt} opposite at its minimum, while the "
                    f"motors beside them ran at {float(np.median(others[inside])) * 100:.0f}% (RCOU, {float(inside.sum() * np.median(np.diff(t))):.0f} s "
                    "in all). That is a full correction toward one side, and it did not turn the craft over: that motor gave little or no "
                    "thrust. "
                    + (
                        "Its torque is missing too: the craft turned against the yaw controller's output meanwhile (RATE). "
                        if spinning
                        else ""
                    )
                    + "A load far out on that side would need the same outputs, but from take-off on. Copter's own thrust-loss "
                    "check waits for a motor at its maximum, so it does not report this."
                    + (f" The attitude was lost at t={float(lost[0]):.1f}s." if lost.size else ""),
                    recommendation=f"Check motor {name}: propeller, shaft, bearings, motor wires, solder joints and its ESC, with the "
                    "propellers off. If it runs well, weigh the craft for a load or a battery that sits toward that motor.",
                    time_start_s=start,
                    time_end_s=end,
                    message_types=["RCOU", "ATT"],
                    samples={
                        "motor": float(k + 1),
                        "output": round(float(np.median(driven[inside])), 2),
                        "others_output": round(float(np.median(others[inside])), 2),
                    },
                )
            )
        return found

    def _fallen_corner_findings(self, log: FlightLog) -> list[Finding]:
        """A loss of attitude began with one corner falling while its motor was at full output.

        The first such loss counts, also after one the craft had recovered from: an AutoTune twitch, a gust or a motor that
        cut out for a moment. Not when an oscillation came first (it can desync an ESC or cook a motor, and is then the
        cause), when the motors turn the craft over at every takeoff (their order is wrong) or when every motor had lost
        its power.
        """
        # These modules import this one.
        from .attitude import (
            LEAN_CRIT_DEG,
            WARN_DEG,
            corner_note,
            height_over_takeoff,
            oscillation_note,
            thrown_by_hit,
        )
        from .esc import EscCheck
        from .motors import _tip_over_finding

        t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
        flying = airborne_mask(log, t)
        lean_err = np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp)
        lost = np.flatnonzero(
            lean_err > LEAN_CRIT_DEG if flying is None else flying & (lean_err > LEAN_CRIT_DEG)
        )
        if not lost.size:
            return []
        starts = [float(a) for a in t[lost][np.diff(t[lost], prepend=-np.inf) > RECOVERED_S]]
        # The first loss after each arming: the craft was set up again, so it is no wreck rolling over.
        firsts = {
            min((a for a in starts if s <= a <= e), default=starts[0]) for s, e in log.armed_intervals()
        }
        corner = None
        for t0 in starts:
            if thrown_by_hit(log, t0):
                continue  # what it hit turned it over (32040_0)
            if log.meta.vehicle_kind == "plane" and not _hovering(log, t0):
                continue
            if t0 not in firsts | {
                starts[0]
            }:  # after the first one the craft may lie on the ground and roll over
                height = height_over_takeoff(log, np.array([t0]))
                if height is not None and height[0] < FALLEN_MIN_HEIGHT_M:
                    continue
            corner = corner_note(log, t0) or _calm_fall_note(log, t0) or _unanswered_note(log, t0)
            if corner is not None and oscillation_note(log, t0) is not None:
                corner = None
            if corner is not None:
                break
        if corner is None or (t0 != starts[0] and _tip_over_finding(log) is not None):
            return []
        cut = EscCheck().power_cut(log)
        cut_first = cut is not None and cut.severity == Severity.CRITICAL  # a WARN came with the tumble
        if cut is not None and cut_first and (cut.evidence.time_start_s or 0.0) <= t0 + LOST_AFTER_S:
            return []
        text, s, name = corner
        level = np.flatnonzero((t < t0) & (lean_err <= WARN_DEG))
        start = min(s["corner_start_s"], float(t[level[-1]]) if level.size else t0)
        until = min((a for a in starts if a > t0), default=np.inf)
        peak = float(lean_err[lost][(t[lost] >= t0) & (t[lost] < until)].max())
        return [
            make_finding(
                self.id,
                Severity.CRITICAL,
                f"Thrust loss on motor {name}",
                "The loss of attitude began at one corner." + text.replace(" It began at", " At", 1),
                recommendation=(
                    f"Inspect motor {name}, its propeller, its three phase wires, connectors and solder joints, and its ESC (signal wire, desync) "
                    "before flying again; confirm the motor order matches the frame type."
                ),
                time_start_s=start,
                time_end_s=s["corner_start_s"] + s["corner_held_s"],
                message_types=["RCOU", "RATE", "ATT"],
                samples={
                    **s,
                    "motor": s["corner_motor"],
                    "peak_err_deg": round(peak, 1),
                },
            )
        ]

    def _dropped_corner_findings(self, log: FlightLog) -> list[Finding]:
        """Copter: a corner fell with its motor at maximum, and the craft caught itself."""
        from .attitude import COPTER_AUTOTUNE, CORNER_FLYING_S, height_over_takeoff, oscillation_note

        geo = frame_geometry(log)
        if geo is None or not log.has_all("RCOU", "ATT"):
            return []
        chans = [motor_channel(log, k + 1) for k in range(len(geo))]
        if not set(chans) <= set(log.fields("RCOU")):
            return []
        t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
        flying = airborne_mask(log, t)
        if flying is None:
            return []
        flying = flying & ~log.mode_mask(t, {COPTER_AUTOTUNE, *TUMBLING_MODES})
        err, asked = np.vstack([wrap_180(r - dr), p - dp]), np.vstack([dr, dp])
        size = np.hypot(*err)
        to, pwm = log.series_many("RCOU", chans)
        low, high = pwm_range(log)
        out = np.vstack(
            [(on_motor_range(log, c, v) - low) / (high - low) for c, v in zip(chans, pwm, strict=True)]
        )
        spin_max = float(log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT))
        drops: list[tuple[int, float, float, float, float, float]] = []
        for i in np.flatnonzero((size[1:] >= DROP_START_DEG) & (size[:-1] < DROP_START_DEG)) + 1:
            t0 = float(t[i])
            calm = (t >= t0 - DROP_BEFORE_S[0]) & (t < t0 - DROP_BEFORE_S[1])
            flown = (t >= t0 - CORNER_FLYING_S) & (t <= t0)
            back = np.flatnonzero((t > t0) & (t <= t0 + DROP_BACK_S) & (size < DROP_CALM_DEG))
            if (
                t[0] > t0 - CORNER_FLYING_S
                or not calm.any()
                or not flying[flown].all()
                or size[calm].max() >= DROP_CALM_DEG
                or not back.size
                or not flying[back[0]]
            ):
                continue
            level = float(t[back[0]])
            peak = float(size[i : back[0]].max())
            fall = err[:, i] / size[i]
            away = [-float(np.dot(fall, g)) / max(float(np.hypot(*g)), 1e-6) for g in geo]
            k = int(np.argmax(away))
            before, during = (
                (to >= t0 - DROP_BEFORE_S[0]) & (to < t0 - DROP_BEFORE_S[1]),
                (to >= t0 - 0.3) & (to <= level),
            )
            height = height_over_takeoff(log, np.array([t0]))
            if (
                peak <= CRASH_CHECK_ANGLE_DEVIATION_DEG
                or away[k] < DROP_COS
                or float(fall @ (np.median(asked[:, calm], axis=1) - asked[:, i])) > DROP_ASKED_DEG
                or not before.any()
                or not during.any()
                or (height is not None and height[0] < CORNER_HEIGHT_M)
                or oscillation_note(log, t0) is not None
            ):
                continue
            was = np.median(out[:, before], axis=1)
            rise = out[:, during].max(axis=1) - was
            rest = [j for j in range(len(geo)) if j not in same_side(geo, k)]
            if (
                out[k, during].max() >= spin_max - SATURATED_MARGIN
                and rise[k] - max(rise[j] for j in rest) >= DROP_LEAD
            ):
                drops.append((k, t0, level, peak, float(was[k]), float(out[k, during].max())))
        if not drops or len({d[0] for d in drops}) != 1:
            return []  # two corners in turn is no one motor
        k, t0, level, peak, was_k, top = max(drops, key=lambda d: d[3])
        name = same_side_txt(geo, k)
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"{DROPPED_CORNER_TITLE} {name} dropped for a moment and came back",
                f"At t={t0:.1f}s the craft, which had held its target attitude, fell toward motor {name}, up to {peak:.0f} deg "
                f"off that target, while that motor went from {was_k * 100:.0f}% to {top * 100:.0f}% output, its maximum and more than "
                f"any other motor rose; {level - t0:.1f} s later it was back on its target (ATT, RCOU)."
                + (f" It happened {len(drops)} times, always at this corner." if len(drops) > 1 else "")
                + " A motor or ESC that cuts out for a moment does this, and the next cut may not end in time. One hard gust or "
                "a hit from below on the far side looks the same.",
                recommendation=f"Before the next flight check motor {name}: pull on its wires and connectors, look for a broken "
                "strand inside the sleeve and a dry solder joint, turn the bearing by hand, and compare its ESC's temperature "
                "with the others after a hover.",
                time_start_s=t0,
                time_end_s=level,
                message_types=["ATT", "RCOU"],
                samples={
                    "motor": float(k + 1),
                    "peak_err_deg": round(peak, 1),
                    "output_before": round(was_k, 2),
                    "output_peak": round(top, 2),
                    "times": float(len(drops)),
                },
            )
        ]

    # -- the firmware's own detection -----------------------------------------

    @staticmethod
    def _firmware_evidence(log: FlightLog) -> dict | None:
        """The detection as the log records it. The check still runs while the motors are held (held_motors), and
        a craft falling at full demand passes it, and so does one that lies where it crashed: what comes then says nothing
        about a motor."""
        from ..timeline import lying_after_hits  # late: the timeline reads the checks

        motors_held, down = held_motors(log), lying_after_hits(log)

        def held(t: float) -> bool:
            return motors_held(t) or any(hit + THRUST_LOSS_CHECK_TRIGGER_SEC < t <= end for hit, end in down)

        def stopped(t: object) -> bool:
            return isinstance(t, (int, float)) and held(float(t))

        times: list[float] = []
        motors: list[int] = []
        texts: list[str] = []
        for rec in log.get("MSG"):
            text = rec.get("Message")
            if not isinstance(text, str):
                continue
            m = THRUST_LOSS_MSG.match(text.strip())
            if m and not stopped(rec.get("timestamp")):
                motors.append(int(m.group(1)))
                texts.append(text.strip())
                if isinstance(rec.get("timestamp"), (int, float)):
                    times.append(float(rec["timestamp"]))
        errs = [
            float(t)
            for r in log.get("ERR")
            if r.get("Subsys") == ERR_THRUST_LOSS_CHECK
            and r.get("ECode")
            and isinstance(t := r.get("timestamp"), (int, float))
            and not stopped(t)
        ]
        t_mb, flags = log.series("MOTB", "FailFlags")
        boost = (flags.astype(int) & MOTB_THRUST_BOOST) > 0
        armed = log.armed_mask(t_mb)
        if armed is not None:
            boost &= armed
        boost[boost] = [not held(float(t)) for t in t_mb[boost]]
        boost_s = float(np.sum(np.diff(t_mb)[boost[:-1]])) if t_mb.size > 1 else 0.0
        if not texts and not errs and not boost.any():
            return None
        all_t = times + errs + ([float(t_mb[boost][0])] if boost.any() else [])
        return {
            "start": min(all_t) if all_t else None,
            "end": float(t_mb[boost][-1]) if boost.any() else (max(all_t) if all_t else None),
            "times": sorted(set(times + errs)),
            "motors": sorted(set(motors)),
            "text": texts[0] if texts else None,
            "messages": len(texts),
            "errors": len(errs),
            "boost_s": boost_s,
        }

    def _firmware_finding(
        self, log: FlightLog, fw: dict, sig: dict | None, pinned: float | None = None
    ) -> Finding:
        heli = log.meta.vehicle_kind == "heli"
        named = [] if heli else fw["motors"]
        slowing = [s for t in fw["times"] if (s := slowing_descent(log, t)) is not None]
        even = bool(slowing) and len(slowing) == len(fw["times"])
        full = even and any(s[3] for s in slowing)  # then even outputs tell nothing about a dead motor
        motor_txt = f" on motor {', '.join(str(m) for m in named)}" if named else ""
        wired = {m: configured_channel(log, m) for m in named}
        outputs = ", ".join(f"motor {m} = output {c}" for m, c in wired.items() if c)
        assumed = ", ".join(f"motor {m} = output C{m}" for m, c in wired.items() if not c)
        # What the outputs say against one failed motor: a craft that hovers near its limit, or a spin direction at it.
        heavy = hover_thrust(log) if named and not even and sig is None else None
        if heavy is not None and (
            heavy[0] < HOVER_UNDERPOWERED or _opposite_idles(log, fw["times"], named, HEAVY_LEAD)
        ):
            heavy = None
        pairs = (
            spin_pairs_at_limit(log, fw["times"])
            if named and not even and sig is None and not heavy
            else None
        )
        parts = []
        if fw["text"]:
            parts.append(
                f'logged "{fw["text"]}"' + (f" ({fw['messages']} times)" if fw["messages"] > 1 else "")
            )
        if fw["errors"]:
            parts.append(f"wrote ERR THRUST_LOSS_CHECK {fw['errors']} time(s)")
        if fw["boost_s"] > 0:
            parts.append(f"ran in thrust-boost mode for {fw['boost_s']:.1f} s (MOTB.FailFlags bit 0)")
        when = f" at t={fw['start']:.1f}s" if fw["start"] is not None else ""
        explanation = (
            f"The autopilot's thrust-loss check fired{when}: it {', '.join(parts)}. It fires when the vehicle "
            f"sinks for {THRUST_LOSS_CHECK_TRIGGER_SEC:.0f} s with the throttle at "
            f"{THRUST_LOSS_CHECK_MINIMUM_THROTTLE:.0%} or more, near level and still under control: "
            + (
                "the rotor gave less lift than asked. The motor number in the message is always 1 on a helicopter and "
                "names nothing; look at the rotor's drive (motor, ESC, engine, belt), the rotor speed and the collective."
                if heli
                else f"the motors have little thrust to spare. The copter needs {heavy[0]:.0%} of its thrust just to hover (all motor "
                "outputs, RCOU), so it runs out in ordinary flight. The message names the motor with the highest output, "
                f"{named[0]} here, and that is no sign that this motor failed."
                if heavy
                else (
                    "motors {} and {} both ran above the other two (RCOU). They sit".format(*pairs[0])
                    if len(pairs) == 1
                    else "at one warning motors {} and {} both ran above the other two, at another motors {} and {} (RCOU). "
                    "The motors of a pair sit".format(*pairs[0], *pairs[1])
                )
                + " opposite each other and turn the same way, so a yaw correction on top of the weight used up their "
                "headroom. When one motor fails, the mixer lowers the one opposite it; here that one was high too. The message "
                "names only the motor with the highest output. The copter is too heavy for "
                + (
                    "a yaw torque of this size, or something (a twisted mount or arm) turns it all the time."
                    if len(pairs) == 1
                    else "the yaw corrections it makes, to either side."
                )
                if pairs
                else "one motor is no longer producing its share of thrust."
                if not even
                else "the check does not ask whether the sink grows. Here it was shrinking, from "
                f"{slowing[0][0]:.1f} to {slowing[0][1]:.1f} m/s within the second before (CTUN.CRt), with the outputs "
                f"even (the highest {slowing[0][2]:.2f} times the mean; the firmware calls up to {BALANCED} balanced). The "
                "motors gave more than the craft's weight"
                + (
                    ". With all of them near full output the outputs cannot show whether one gave no thrust, so check the "
                    "motor the message names and look at what made the craft fall."
                    if full
                    else ", so this is no failed motor: look at what made it fall."
                )
            )
            + (f" Wiring from SERVOn_FUNCTION: {outputs}." if outputs else "")
            + (
                f" No SERVOn_FUNCTION maps it, so the default output is assumed: {assumed}."
                if assumed
                else ""
            )
        )
        equal = _as_high_as(log, fw["times"], named[0]) if named and not (even or heavy or pairs) else []
        if equal:
            explanation += (
                f" Motor{'s' if len(equal) > 1 else ''} {' and '.join(str(m) for m in equal)} ran as high then "
                "as the motor named, or higher (RCOU): the message names a single motor, so check "
                f"{'them' if len(equal) > 1 else 'it'} too, and what loads that side."
            )
        samples: dict[str, float] = {
            "messages": fw["messages"],
            "errors": fw["errors"],
            "thrust_boost_s": round(fw["boost_s"], 2),
        }
        if named:
            samples["motor"] = named[0]
        if heavy:
            samples["hover_throttle"] = round(heavy[0], 2)
        if sig is not None:
            agree = not named or bool(set(sig["group"]) & set(named))
            explanation += (
                f" The motor outputs show the same pattern on motor {sig['name']} ({sig['channel']} at maximum, "
                f"opposite motor {sig['opposite_txt']} lowest)"
                + ("." if agree else f", not on the motor the firmware named ({motor_txt.strip()}).")
            )
            samples["signature_motor"] = sig["motor"]
            samples["signature_s"] = round(sig["duration"], 2)
        if len(named) > 1:
            samples["motors_named"] = len(named)
            geo = frame_geometry(log) or ()
            if any(b - 1 in opposite_side(geo, a - 1) for a in named for b in named if max(a, b) <= len(geo)):
                samples["opposite_motors_named"] = 1.0
        onset = _onset(fw["start"], sig)
        if pinned is not None and onset is not None and pinned < onset:
            explanation += (
                f" That motor had been driven far above the others since t={pinned:.1f}s, before the "
                "firmware's conditions for the message were met."
            )
            onset = pinned
            samples["message_s"] = round(fw["start"], 2)
        return make_finding(
            self.id,
            Severity.WARN if even else Severity.CRITICAL,
            (
                "Thrust-loss warning in a descent at full output"
                if full
                else "Thrust-loss warning in a descent, no failed motor"
            )
            if even
            else f"Thrust loss for lack of headroom: hovers at {heavy[0]:.0%} of its thrust"
            if heavy
            else "Thrust loss for lack of headroom: one spin direction at its limit"
            if pairs
            else f"Thrust loss{motor_txt}",
            explanation,
            recommendation="Find what stopped the rotor's drive or its collective before flying again."
            if heli
            else "Find what made the craft fall, and check the motor the message names, its ESC and its propeller."
            if full
            else "Find what made the craft fall; no motor needs to be replaced for this message."
            if even
            else "Raise the thrust-to-weight ratio: less weight, or more thrust (props, motors, battery cell count). Check "
            "single motors only if the message comes back on a copter that hovers at 60% of its thrust or less."
            if heavy
            else "Raise the thrust-to-weight ratio (less weight or more thrust), and check that all motors stand straight, that "
            "the arms do not twist and that the propellers match."
            if pairs
            else (
                "Inspect that motor, its propeller (cracked, loose, wrong pitch), its three phase wires, connectors and solder joints, "
                "and its ESC, and check the craft is not overweight for its motors. Confirm the motor order matches the frame type."
            ),
            time_start_s=onset,
            time_end_s=fw["end"],
            message_types=["MSG", "ERR", "MOTB"] + (["RCOU", "CTUN", "ATT"] if sig else []),
            samples=samples,
        )

    # -- the signature in the outputs -----------------------------------------

    def _signature_episodes(self, log: FlightLog, firmware_gate: bool = True) -> list[dict]:
        """Every window where one motor shows the thrust-loss output pattern for at least 1 s.

        With ``firmware_gate`` the firmware's own throttle, descent and attitude conditions must
        hold too; without it only the outputs and flight are judged. Each episode carries the
        largest lean error from its start to LOST_AFTER_S after its end, when its motor's run at
        maximum began (``run_start``), whether the attitude was under control just before that
        (``controlled_before``) and whether the lean error first passed the crash angle tilting
        toward that motor's side (``toward``).
        """
        geo = frame_geometry(log)
        if (
            geo is None
            or not log.has("RCOU")
            or not log.has("ATT")
            or (firmware_gate and not log.has("CTUN"))
        ):
            return []
        n = len(geo)
        chans = [motor_channel(log, k + 1) for k in range(n)]
        if not set(chans) <= set(log.fields("RCOU")):
            return []  # a motor's output is not logged: no motor can be judged against the rest
        t, cols = log.aligned("RCOU", chans)
        if t.size < 2:
            return []
        pmin, pmax = pwm_range(log)
        spin_max = float(log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT))
        spin_min = float(log.params.get(motor_prefix(log) + "SPIN_MIN", SPIN_MIN_DEFAULT))
        act = np.vstack(
            [(on_motor_range(log, c, cols[c]) - pmin) / (pmax - pmin) for c in chans]
        )  # motors x samples

        from ..timeline import lying_after_hits  # late: the timeline reads the checks

        wrecked = lying_after_hits(log)
        ta, aa = log.aligned("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
        dr, r, dp, p = (_hold(ta, aa[k], t) for k in ("DesRoll", "Roll", "DesPitch", "Pitch"))
        gate = np.ones(t.shape, dtype=bool)
        if firmware_gate:
            tc, cc = log.aligned("CTUN", ["ThI", "ThO", "CRt"])
            thi, tho, crt = (_hold(tc, cc[k], t) for k in ("ThI", "ThO", "CRt"))
            with np.errstate(invalid="ignore"):
                gate = (
                    (np.fmax(thi, tho) >= THRUST_LOSS_CHECK_MINIMUM_THROTTLE)
                    & (thi >= THRUST_LOSS_CHECK_LOW_THROTTLE)
                    & (crt < 0)
                    & (np.hypot(dr, dp) <= THRUST_LOSS_CHECK_ANGLE_DEVIATION_DEG)
                    & (np.hypot(wrap_180(r - dr), p - dp) < CRASH_CHECK_ANGLE_DEVIATION_DEG)
                )
        roll_err = (r - dr + 180.0) % 360.0 - 180.0
        lean_err = np.hypot(roll_err, p - dp)
        flying = log.flying_mask(t)
        if flying is not None:
            gate &= flying

        episodes: list[dict] = []
        for k in range(n):
            group = same_side(geo, k)
            if group[0] != k:
                continue  # each coaxial group is judged once, from its first motor
            opp = opposite_side(geo, k)
            if not opp:
                continue
            rest = [j for j in range(n) if j not in group]
            others = [j for j in rest if j not in opp]
            with np.errstate(invalid="ignore"):
                sat = act[group].max(axis=0) >= spin_max - SATURATED_MARGIN
                room = act[rest].max(axis=0) <= spin_max - HEADROOM
                opp_mean = act[opp].mean(axis=0)
                lowest = (
                    opp_mean <= np.median(act[others], axis=0) if others else np.ones(t.shape, dtype=bool)
                )
            mask = gate & sat & room & lowest
            for iv in intervals_above(t, mask.astype(float), 0.5, THRUST_LOSS_CHECK_TRIGGER_SEC):
                near = (t >= iv.start_s) & (t <= iv.end_s + LOST_AFTER_S)
                with np.errstate(invalid="ignore"):
                    peak = float(np.nanmax(lean_err[near])) if np.isfinite(lean_err[near]).any() else 0.0
                    run_start = iv.start_s
                    for ts in t[sat & (t <= iv.start_s)][::-1]:
                        if run_start - ts > LOST_AFTER_S:
                            break
                        run_start = float(ts)
                    if any(hit + THRUST_LOSS_CHECK_TRIGGER_SEC < run_start <= end for hit, end in wrecked):
                        continue  # it lies on the ground, where a motor may well sit at its maximum (65966_0)
                    # Every sample before the run, not just one: a tumbling copter passes level each turn.
                    before = (t >= run_start - CONTROL_BEFORE_S) & (t < run_start)
                    controlled = bool(
                        before.any() and (lean_err[before] < CRASH_CHECK_ANGLE_DEVIATION_DEG).all()
                    )
                    past = np.flatnonzero((t >= run_start) & (lean_err > CRASH_CHECK_ANGLE_DEVIATION_DEG))
                # A motor short of thrust lets its side drop: the error points opposite its factors.
                toward = bool(
                    past.size and float(np.dot([roll_err[past[0]], p[past[0]] - dp[past[0]]], geo[k])) < 0
                )
                during = (t >= iv.start_s) & (t <= iv.end_s)
                rebound = bool(
                    past.size
                    and not toward
                    and t[past[0]] > iv.end_s
                    and float(np.median(opp_mean[during])) <= spin_min + SPIN_MIN_MARGIN
                )
                episodes.append(
                    {
                        "motor": k + 1,
                        "group": [j + 1 for j in group],
                        "name": same_side_txt(geo, k),
                        "channel": chans[k],
                        "opposite_txt": "/".join(str(j + 1) for j in opp),
                        "start": iv.start_s,
                        "end": iv.end_s,
                        "duration": iv.duration_s,
                        "peak_err_deg": peak,
                        "run_start": run_start,
                        "controlled_before": controlled,
                        "toward": toward,
                        "past_s": float(t[past[0]]) if past.size else np.inf,
                        "rebound": rebound,
                    }
                )
        return episodes

    def _yaw_spin_findings(self, log: FlightLog) -> list[Finding]:
        """A level copter that spins against its yaw output with the throttle at maximum: a motor stopped.

        The controller keeps the craft level by slowing the motors across from the dead one, so what is
        left turns one way and the craft spins and sinks without ever leaning over.
        """
        if not log.has("RATE") or not log.has("ATT") or not yaws_by_torque(log):
            return []
        t, (yaw, demand, out, thr) = log.series_many("RATE", ["Y", "YDes", "YOut", "AOut"])
        ta, (r, dr, p, dp) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
        flying = airborne_mask(log, t)
        if flying is None or t.size < 2 or ta.size < 2:
            return []
        lean = np.interp(t, ta, np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp))
        level = lean < CRASH_CHECK_ANGLE_DEVIATION_DEG
        spinning = (
            flying
            & level
            & (yaw * out < 0)
            & (np.abs(yaw) >= SPIN_DPS)
            & (np.abs(yaw - demand) >= SPIN_DPS)
            & (np.abs(out) >= SPIN_OUT)
        )
        for iv in intervals_above(t, spinning.astype(float), 0.5, SPIN_S):
            during = (t >= iv.start_s) & (t <= iv.end_s)
            before = (t >= iv.start_s - LOST_AFTER_S) & (t < iv.start_s)
            if thr[during].max() < THRUST_LOSS_CHECK_MINIMUM_THROTTLE or not level[before].all():
                continue
            motor = self._only_motor_at_maximum(log, iv.start_s, iv.end_s)
            peak = float(np.abs(yaw[during]).max())
            which = (
                f"Motor {motor} ({motor_channel(log, motor)}) was the only one driven to maximum, so it is the first suspect."
                if motor
                else "The outputs do not single out one motor."
            )
            return [
                make_finding(
                    self.id,
                    Severity.CRITICAL,
                    f"Thrust loss on motor {motor}: yaw spin at full throttle"
                    if motor
                    else "Thrust loss: yaw spin at full throttle",
                    f"From t={iv.start_s:.1f}s the copter spun at up to {peak:.0f} deg/s against the yaw controller, "
                    f"whose output stood at {float(np.median(np.abs(out[during]))) * 100:.0f}% the other way, while the "
                    f"throttle output rose to {float(thr[during].max()) * 100:.0f}% and the attitude stayed level. A motor "
                    "that stops takes its lift and its yaw torque with it: the controller slows the motors across from it "
                    f"to stay level, and the rest turn the craft and cannot carry it. {which}",
                    recommendation=(
                        "Inspect that motor, its three phase wires and connectors, its ESC and its propeller before flying "
                        "again; spin each motor by hand and in the motor test, and move the wires while it runs."
                    ),
                    time_start_s=iv.start_s,
                    time_end_s=iv.end_s,
                    message_types=["RATE", "ATT", "RCOU"],
                    samples={
                        "motor": motor or 0,
                        "peak_yaw_rate_dps": round(peak),
                        "signature_s": round(iv.duration_s, 2),
                    },
                )
            ]
        return []

    @staticmethod
    def _only_motor_at_maximum(log: FlightLog, start: float, end: float, lead: float = 0.0) -> int | None:
        """The motor alone at its maximum in that time, ``lead`` (output range) or more above the one opposite it."""
        geo = frame_geometry(log)
        if geo is None:
            return None
        chans = [motor_channel(log, k + 1) for k in range(len(geo))]
        if not set(chans) <= set(log.fields("RCOU")):
            return None
        t, cols = log.aligned("RCOU", chans)
        near = (t >= start) & (t <= end)
        pmin, pmax = pwm_range(log)
        top = pmin + (pmax - pmin) * (
            float(log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT)) - SATURATED_MARGIN
        )
        full = [
            k + 1
            for k, c in enumerate(chans)
            if near.any() and float(np.median(on_motor_range(log, c, cols[c][near]))) >= top
        ]
        if len(full) != 1:
            return None
        (motor,) = full
        level = [float(np.median(on_motor_range(log, c, cols[c][near]))) for c in chans]
        ahead = min((level[motor - 1] - level[k] for k in opposite_side(geo, motor - 1)), default=np.inf)
        return motor if ahead >= lead * (pmax - pmin) else None

    def _lost_control_finding(self, sig: dict) -> Finding:
        how = (
            f"tilting toward that motor's side and reached {sig['peak_err_deg']:.0f} deg: the controller asked that "
            "motor for everything it had and its side still dropped."
            if sig["toward"]
            else f"the moment that motor came off its maximum and reached {sig['peak_err_deg']:.0f} deg: the opposite motor "
            "had been at its minimum all along, so no correction was left, and a motor that grips again throws "
            "the craft the other way."
        )
        return make_finding(
            self.id,
            Severity.CRITICAL,
            f"Thrust loss on motor {sig['name']}",
            (
                f"From t={sig['run_start']:.1f}s motor {sig['name']} ({sig['channel']}) was driven to maximum output "
                f"while the vehicle was still under control, and held there for {sig['duration']:.1f} s while the other "
                f"motors had headroom and the opposite motor ({sig['opposite_txt']}) was the lowest. The attitude error "
                f"then passed {CRASH_CHECK_ANGLE_DEVIATION_DEG:.0f} deg {how} The motor, its ESC or its propeller "
                "stopped producing thrust. The firmware's own "
                "thrust-loss check only judges a level, controlled vehicle sinking at high throttle, so it stayed "
                "silent here."
            ),
            recommendation=(
                f"Inspect motor {sig['name']}, its propeller, its three phase wires, connectors and solder joints, and its ESC (signal wire, desync) "
                "before flying again; confirm the motor order matches the frame type."
            ),
            time_start_s=sig["run_start"],
            time_end_s=sig["end"],
            message_types=["RCOU", "ATT"],
            samples={
                "motor": sig["motor"],
                "signature_s": round(sig["duration"], 2),
                "peak_err_deg": round(sig["peak_err_deg"], 1),
            },
        )

    def _signature_finding(self, sig: dict) -> Finding:
        return make_finding(
            self.id,
            Severity.CRITICAL if sig["duration"] >= PATTERN_LASTS_S else Severity.WARN,
            f"Thrust-loss pattern on motor {sig['name']}",
            (
                f"For {sig['duration']:.1f} s from t={sig['start']:.1f}s motor {sig['name']} ({sig['channel']}) was at "
                f"maximum output while the other motors had headroom and the opposite motor "
                f"({sig['opposite_txt']}) was the lowest, and the vehicle sank with the throttle at "
                f"{THRUST_LOSS_CHECK_MINIMUM_THROTTLE:.0%} or more, near level and under control. These are the "
                "firmware's own thrust-loss conditions; the firmware did not log a detection (the check may be "
                "disabled by FLIGHT_OPTIONS, or this firmware predates it)."
            ),
            recommendation=(
                f"Inspect motor {sig['name']}, its propeller, its three phase wires, connectors and solder joints, and its ESC (signal wire, desync); confirm the motor order matches the frame "
                "type and the craft is not overweight."
            ),
            time_start_s=sig["start"],
            time_end_s=sig["end"],
            message_types=["RCOU", "CTUN", "ATT"],
            samples={"motor": sig["motor"], "signature_s": round(sig["duration"], 2)},
        )
