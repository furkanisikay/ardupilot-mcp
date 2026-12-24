# SPDX-License-Identifier: AGPL-3.0-only
"""Motor outputs & balance check.

Reads the ``RCOU`` message: the PWM (microseconds) commanded to each ESC/motor
output channel (C1..C8), nominally ~1000 (idle/min) to ~2000 (full). Two failure
modes are diagnosed deterministically:

- **Imbalance** — if one motor consistently runs much hotter than the others,
  the autopilot is fighting an asymmetry (CG offset, twisted frame, weak/strong
  motor, prop pitch error). We compare the per-motor mean outputs of the active
  motors and flag a large spread.
- **Saturation** — if a motor spends a large fraction of the flight pinned near
  maximum PWM there is little headroom left for control; the craft is likely
  underpowered or overweight and can lose attitude authority.

Which outputs are motors comes from the ``SERVOn_FUNCTION`` parameters (Motor1-8
= 33-40, Motor9-12 = 82-85; Copter-4.6.3 libraries/SRV_Channel/SRV_Channel.h), so
a gimbal or other servo on a spare output is never mistaken for a motor. Logs
without those params fall back to the frame's motor count (FRAME_CLASS), then to
channels that look like spinning motors (mean output above ``ACTIVE_MIN_PWM``).
Only armed time is averaged: disarmed samples sit at the same minimum on every
output and would dilute a real imbalance.
"""

from __future__ import annotations

import re

import numpy as np

from .. import ardupilot_meta as meta
from ..flight_log import FlightLog
from ..model import Finding, Severity
from ..profile import HOVER_UNDERPOWERED
from ..snapshot import output_channels
from .attitude import (
    NO_LIFT_DEG,
    PLANE_Q_MODES,
    RESTING_THROTTLE,
    THROTTLE_CARRYING,
    airborne_mask,
    carried,
    height_over_takeoff,
    lost_spells,
    no_lift_spans,
)
from .base import Check, register_check
from .util import Interval, fraction_at_or_above, intervals_above, make_finding, vertical_gains, wrap_180

# Channels RCOU may carry; we only inspect the ones present and active.
MOTOR_CHANNELS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")
# SERVOn_FUNCTION values that mean "this output drives a motor" (k_motor1..8, k_motor9..12).
MOTOR_FUNCTIONS = set(range(33, 41)) | set(range(82, 86))
# RCOU logs outputs C1..C14; the parser adds C15..C18 from RCO2.
RCOU_MAX_CHANNEL = 18

# A channel is treated as an active motor only when its mean PWM exceeds this.
# Idle/min for a spinning motor sits ~1000; a disarmed or unused output stays at
# ~1000 or below, so 1100 cleanly separates "really driving a motor" from noise.
ACTIVE_MIN_PWM = 1100.0

# Imbalance: spread between the hottest and coolest active motor mean (PWM us).
# Both averages count the flight alone: at idle on the ground the outputs are equal and hide the spread, and a craft that lies where it
# crashed drives them apart (65966_0). Design choice: critical past 400, in the gap of the 1036 forum logs between 395 and 444.
IMBALANCE_WARN_PWM = 150.0
IMBALANCE_CRIT_PWM = 400.0
# Design choice: the averages say something after BALANCE_MIN_S in the air. Shorter flights are takeoffs that flipped (141882_0) or a
# craft tied down (12968_0): one of the ten forum logs under it that would fire has a motor fault.
BALANCE_MIN_S = 6.0

# Saturation: a sample at/above this PWM is "near maximum" on the default 1000-2000 range.
SATURATION_PWM = 1950.0
# The same level as a fraction of the vehicle's own output range (MOT_PWM_MIN..MOT_PWM_MAX):
# a craft limited to 1900 us is saturated at 1855, not at an unreachable 1950.
SATURATION_FRACTION_OF_RANGE = 0.95
# Tri: motors 1, 2 and 4 spin props; the yaw servo is driven through the Motor7 output
# function (AP_MotorsTri.cpp: add_motor_num(AP_MOTORS_MOT_1/2/4), tail servo k_motor7).
FRAME_TRI = 7
TRI_SERVO_FUNCTION = 39  # k_motor7
TRI_MOTOR_CHANNELS = ("C1", "C2", "C4")
# Yaw bias: the yaw rate controller's output (RATE.YOut, -1..1 of full yaw authority) held to one
# side in flight means the motors are fighting a constant yaw torque: twisted or misaligned motor
# mounts, a motor or prop that makes more torque, a badly calibrated ESC. Copter warns itself
# ("Yaw Imbalance") only when the yaw I term passes 75% of its IMAX (Copter::yaw_imbalance_check,
# ArduCopter/crash_check.cpp, Copter-4.6.3). Design choice: flagged here when 90% of the flying
# samples sit beyond YAW_BIAS_OUT on the same side. Benchmark: the two logs labelled with a
# mechanical yaw bias (128873_2, 141734_0) hold 0.24 and 0.22; on the other 31 Copter logs the
# same percentile stays within 0.07 of zero. 144503_0, motor axes out of vertical, passes 0.12 in 98% of its samples.
YAW_BIAS_OUT = 0.12
# A motor that gives too little thrust makes the controller ask for lift, a tilt and a turn at once, and on a frame with more than
# four motors the mixer spreads those over the others: that motor stands above the next by a half of the spread on a hexacopter,
# 0.37 of it on an octocopter and a third on an octaquad (the projection of one motor on the mixer's factors). Design choice:
# under a fifth it is not one motor. shortcut: an octocopter in V or H shape can give less, take the frame's own share if one shows up.
SINGLE_HOT_SHARE = 0.2
YAW_PAIR_TITLE = "Motor output imbalance: one spin direction works harder"
YAW_BIAS_SHARE = 0.90
# A strong one shows although gusts and heading changes swing the output across the middle: a median of YAW_BIAS_STRONG and
# three quarters of the flight beyond YAW_BIAS_OUT. Of 376 forum logs 7 more pass (0.20-0.43): five whose thread names a yaw
# imbalance or a twisted frame, one that lost a motor and a V-tail QuadPlane that reports none. Next below: median 0.19, quartile 0.09.
YAW_BIAS_STRONG, YAW_BIAS_STRONG_SHARE = 0.20, 0.75
# The same output weighs more on a craft that hovers on little throttle: a motor's thrust is the throttle plus or minus half the yaw
# output (yaw factors of +-0.5, AP_MotorsMatrix::normalise_rpy_factors), so a yaw output of 0.4 of the throttle (RATE.AOut) has one
# spin direction carry 1.5 times what the other does. Design choice: that for YAW_BIAS_SHARE of at least YAW_BIAS_MIN_S of flight
# in which the craft neither turns nor is asked to. 933 forum logs: it adds seven; a yaw imbalance is named in four of the
# six that have a label, 59540_0, 87353_2, 116280_0 and 76223_1; 49427_0 lost its GPS and 121991_0 overloaded its CPU.
YAW_BIAS_OF_THROTTLE = 0.4
YAW_CALM_DEMAND_DPS, YAW_CALM_DPS = 10.0, 15.0
YAW_BIAS_MIN_S = 10.0  # QuadPlane: a shorter hover shows no constant correction
# A QuadPlane counts as flying (STAT.isFlying) from before its lift motors carry it, with no yaw output yet. Design choice: only
# samples with half the hover's median throttle or more tell what the hover needs. 146414_0 (twisted mounts) goes from 0.24 to
# 0.41 of its throttle; no other of the forum QuadPlanes passes that did not before.
YAW_HOVER_SHARE = 0.5
# A torque the yaw controller has not learnt yet turns the craft as it leaves the ground, the same way each time, until the I term
# has caught up. Design choice: YAW_TURN_DEG off the heading target for YAW_TURN_S against an output past YAW_BIAS_OUT, from
# YAW_TURN_FROM_S to YAW_TURN_TO_S after the lift motors took the weight, level, in each of at least two flights and never the other way.
YAW_TURN_DEG, YAW_TURN_S, YAW_TURN_LEAN_DEG = 20.0, 1.0, 15.0
YAW_TURN_FROM_S, YAW_TURN_TO_S = 0.5, 10.0
YAW_TURN_THROTTLE = 0.1
# Reversed yaw: with the props or motors turning the other way from what FRAME_TYPE says (a
# props-out build on a props-in frame type, swapped motor directions), the yaw controller's
# torque turns the copter the wrong way, so its correction feeds the error and the copter spins
# up right after leaving the ground. Design choices: over YAW_REV_SMOOTH_S means of RATE, the
# yaw rate and its demand point opposite ways, both beyond YAW_REV_MIN_DPS, with YOut on the
# demand's side, for YAW_REV_MIN_S, starting within YAW_REV_TAKEOFF_S of takeoff, peaking at
# YAW_REV_PEAK_DPS, in every flight of the log. Benchmark and 4 forum pools: 9 copter logs have
# such stretches; only 144952_0 (props-out frame on FRAME_TYPE 1, both flights 1.1 s after
# takeoff) has one within 2 s of takeoff, the next is 5.8 s after it and in one flight of two.
YAW_REV_SMOOTH_S = 0.3
YAW_REV_MIN_DPS = 30.0
YAW_REV_MIN_S = 0.3
YAW_REV_TAKEOFF_S = 2.0
YAW_REV_PEAK_DPS = 90.0
# A slower spin counts too when it lasts: YAW_SPIN_DPS on average for YAW_SPIN_S. QuadPlane 20896_0 (X frame whose
# arms twist) turned at 68 deg/s for 3.1 s after liftoff. In flight the same spin with YOut past YAW_SPIN_OUT, the
# attitude within YAW_SPIN_LEVEL_DEG of its demand and RATE.AOut above YAW_SPIN_THROTTLE (near idle the motors have
# no torque to turn it with) means the yaw torque is gone: 101517_0 (motor mount came loose), 128873_2 (twisted
# mounts) and four logs with a stopped motor, no other forum log. Only frames that yaw by motor torque: a tricopter
# or tiltrotor (145690_12, 143955_0) yaws with servos.
# One motor alone at its maximum during such a spin (pinned_motor) is that motor failing: AP_MotorsMatrix adds the yaw
# output to all motors of a spin direction together. Of 18 forum logs with the spin 11 have one, all labelled with a failed
# motor or ESC; none of the 6 other labelled ones is (mount, arm, vibration, centre of gravity, a tree).
YAW_SPIN_DPS = 60.0
YAW_SPIN_S = 1.0
YAW_SPIN_OUT = 0.4
YAW_SPIN_LEVEL_DEG = 30.0
YAW_SPIN_THROTTLE = 0.15
# With the throttle at zero the yaw correction alone keeps the motors up: 96442_0 spun at 547 deg/s with RATE.AOut at 0.01 and
# the outputs at 0.28 of their range. MOT_SPIN_MIN, the idle of a flying copter, is 0.15; design choice.
YAW_SPIN_OUTPUT = 0.2
# Design choice: a craft that flew on for this long after such a spin had not lost a motor or its mount in it: a warning that
# names none. 54786_0 spun for 1.4 s in QAUTOTUNE and flew on for 305 s; the forum logs with a failed motor did for 35 s at most.
YAW_SPIN_FLEW_ON_S = 60.0
VANE_FRAME_CLASSES = (8, 9)  # single and coax: motors 1 to 4 are the servos of its vanes
# Design choice: a vane within 10 us of SERVOn_MIN or MAX for 0.4 s while roll or pitch is 10 deg off its target (84217_0).
VANE_END_PWM, VANE_END_S, VANE_ERR_DEG = 10.0, 0.4, 10.0
VANE_TITLE = "at its limit while the craft leans away from its target"
YAW_SERVO_FRAME_CLASSES = (6, 7, 8, 10, 11, 13)  # helis, tri, single and tailsitter: AP_Motors_Class.h
SPIN_IN_FLIGHT_TITLE = "Yaw spin against the controller in flight"
# Tip-over at takeoff: with a motor on the wrong output, a prop turning or mounted the wrong way, or the
# board's orientation set wrong, the roll or pitch correction pushes the craft further over. Design choices:
# TIP_ERR_DEG off the demanded roll or pitch, having turned further away at TIP_RATE_DPS against a rate-controller
# output past TIP_OUT of full, which rose by TIP_OUT_RISE over the last TIP_WINDOW_S while rate and output
# mirrored each other (correlation under TIP_CORR), in a log that never spent FLOWN_S above FLOWN_M.
# Forum logs: the six copters wired or oriented wrong that tipped past TIP_ERR_DEG all match, and no
# other copter does: the rest had flown before, and 135358_0, an untuned one, stays under TIP_OUT. Every time the lean passes
# TIP_ERR_DEG is judged: 62779_0 and 144952_0 (both a frame set wrong) had passed it once before the fall.
TIP_ERR_DEG, TIP_RATE_DPS, TIP_OUT, TIP_OUT_RISE, TIP_CORR = 25.0, 30.0, 0.4, 0.3, -0.8
TIP_WINDOW_S, TIP_LAG_S = 1.0, 0.15
FLOWN_M, FLOWN_S, HOVERED_M = 2.0, 2.0, 1.0
# The land detector may read "flying" while a craft struggles on the ground (up to 29 s in the forum logs).
TIP_MAX_AIR_S = 60.0
TIP_OVER_TITLE = "Tipped over at takeoff against the controller"
# Design choice: the fall points at one motor within half the 45 deg between a quad's arms and its axes, and that motor,
# driven hardest of all, led its opposite by a quarter of the output range.
TIP_TOWARD_COS, TIP_TOWARD_LEAD = 0.92, 0.25
TIP_NO_PROP = 1.2  # design choice

# Fraction of the flight a motor may spend saturated before it is a concern.
SATURATION_WARN_FRACTION = 0.20


@register_check
class MotorsCheck(Check):
    id = "motors"
    title = "Motor outputs & balance"
    category = "motors"
    requires = {"RCOU"}
    # Multirotor only: on a heli RCOU C1-C4 are swashplate servos, on a plane
    # they are control surfaces, on a rover throttle/steering — "motor balance"
    # is meaningless there and would be a false positive. A QuadPlane gets only the
    # tip-over and yaw tests, which read RATE.
    vehicles = {"copter", "plane"}
    description = (
        "Per-motor PWM output balance and saturation from RCOU, a constant yaw correction, a yaw loop "
        "reversed at takeoff, a tip-over at takeoff against the full correction, and a hover throttle above the usual range (multirotors; of these a QuadPlane gets the yaw, tip-over, lift-motor and hover-headroom tests)."
    )

    @staticmethod
    def _motor_channels(log: FlightLog) -> tuple[list[str], bool]:
        """(RCOU channel names that drive motors, identified-from-config?)."""
        tri = log.frame()[0] == FRAME_TRI
        motor_functions = MOTOR_FUNCTIONS - {TRI_SERVO_FUNCTION} if tri else MOTOR_FUNCTIONS
        # A motor's first output: a second one with its function repeats it, and may lie beyond the outputs RCOU has.
        by_function: dict[float, str] = {}
        for n in range(1, RCOU_MAX_CHANNEL + 1):
            function = log.param(f"SERVO{n}_FUNCTION", f"RC{n}_FUNCTION")
            if function in motor_functions:
                by_function.setdefault(function, f"C{n}")
        count = meta.motor_count_for_frame(log.frame()[0]) or 0
        # A quad with outputs 5 to 8 still set to motors 5 to 8 (132001_0) logs 0 there. Tri and vane frames number otherwise.
        if count >= 4:
            used = {f: c for f, c in by_function.items() if (f - 32 if f <= 40 else f - 73) <= count}
            by_function = used or by_function
        if by_function:
            return list(by_function.values()), True
        if tri:
            return list(TRI_MOTOR_CHANNELS), True
        if count:
            return [f"C{n}" for n in range(1, count + 1)], True
        return list(MOTOR_CHANNELS), False

    def run(self, log: FlightLog) -> list[Finding]:
        yaw = _yaw_reversed_finding(log) or _yaw_spin_in_flight_finding(log)
        if log.meta.vehicle_kind == "plane":
            tip = _tip_over_finding(log) if log.params.get("Q_ENABLE") else None
            standing = _lift_motor_at_maximum_finding(log)
            lift = (
                tip,
                yaw,
                _yaw_bias_finding(log),
                standing,
                _diagonal_at_maximum_finding(log),
                _quadplane_hover_finding(log)
                or (None if standing else _lift_headroom_finding(log) or _lift_little_headroom_finding(log)),
            )
            return [f for f in lift if f is not None]
        # Collect aligned (times, values) for every motor channel that is logged and active.
        from .thrust_loss import on_motor_range

        channels, configured = self._motor_channels(log)
        active: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        flown_s = np.inf
        for ch in channels:
            times, vals = log.series("RCOU", ch)
            if vals.size == 0:
                continue
            if configured:
                vals = on_motor_range(log, ch, vals)
            flying = airborne_mask(log, times)
            if flying is not None:
                flown_s = float(np.minimum(np.diff(times), 1.0)[flying[:-1]].sum())
                times, vals = times[flying], vals[flying]
            if vals.size == 0:
                continue
            if configured or float(np.mean(vals)) > ACTIVE_MIN_PWM:
                active[ch] = (times, vals)
        # A configured motor that never left minimum is not spinning; ignore it too.
        active = {ch: tv for ch, tv in active.items() if float(np.mean(tv[1])) > ACTIVE_MIN_PWM}
        findings: list[Finding] = []
        # Against the ground no output tilts the craft, so the controller winds them apart: that says nothing of its balance.
        if log.params.get("FRAME_CLASS") in VANE_FRAME_CLASSES:
            vane = _vane_at_limit_finding(log)
            findings.extend([vane] if vane else [])
        elif flown_s >= BALANCE_MIN_S and active and not no_lift_spans(log):
            means = _means_under_control(log, active)
            names = _motor_names(log)
            imbalance = self._imbalance_findings(means, names)
            findings.extend(imbalance)
            harder = _harder_direction(log, means) if imbalance else None
            if harder:
                _name_the_yaw_torque(imbalance[0], [names.get(c, c) for c in harder])
                if (
                    _yaw_bias_finding(log) is None
                ):  # then this one measured what the firmware's message reports
                    flown = next(iter(active.values()))[0]
                    imbalance[0].evidence.time_start_s = float(flown[0])
                    imbalance[0].evidence.time_end_s = float(flown[-1])
            elif imbalance:
                _tell_the_shares(log, imbalance[0], means, names)
            findings.extend(self._saturation_findings(active, self._saturation_pwm(log), names))
        esc_range = _esc_range_finding(log, channels) if configured else None
        for extra in (
            _tip_over_finding(log),
            yaw,
            _yaw_bias_finding(log),
            _diagonal_at_maximum_finding(log),
            # An ESC that sleeps through part of its input gives another thrust than the outputs say.
            None if esc_range else _underpowered_finding(log),
            esc_range,
            _zero_throttle_climb_finding(log) or _overpowered_finding(log),
            None if pack_gives_way(log) else no_lift_finding(log, self.id),
        ):
            if extra is not None:
                findings.append(extra)
        if any(f.title.startswith(TIP_OVER_TITLE) for f in findings):
            for f in findings:
                if f.severity == Severity.CRITICAL and f.title.startswith("Motor output imbalance"):
                    f.severity = Severity.WARN
                    f.explanation += " The copter tipped over at takeoff (see that finding), so this average holds the corrections against the fall as well."
        return findings

    def _imbalance_findings(self, means: dict[str, float], names: dict[str, str]) -> list[Finding]:
        # Need at least two active motors to talk about balance.
        if len(means) < 2:
            return []
        hot_ch = max(means, key=means.__getitem__)
        cold_ch = min(means, key=means.__getitem__)
        spread = means[hot_ch] - means[cold_ch]
        if spread <= IMBALANCE_WARN_PWM:
            return []

        others = [m for ch, m in means.items() if ch != hot_ch]
        others_mean = float(np.mean(others)) if others else means[cold_ch]
        above_others = means[hot_ch] - others_mean
        hot, cold = (names.get(ch, f"output {ch}") for ch in (hot_ch, cold_ch))

        if spread > IMBALANCE_CRIT_PWM:
            sev = Severity.CRITICAL
        else:
            sev = Severity.WARN
        msg = (
            f"motor output imbalance: {hot} averages {above_others:.0f} PWM higher "
            f"than the others (spread {spread:.0f} PWM between {hot} and {cold}, "
            f"threshold {IMBALANCE_WARN_PWM:.0f}) — possible CG/frame/mechanical issue."
        )
        samples: dict[str, float] = {f"mean_{ch}": round(m, 1) for ch, m in sorted(means.items())}
        samples["imbalance_pwm"] = round(spread, 1)
        return [
            make_finding(
                self.id,
                sev,
                "Motor output imbalance",
                msg,
                recommendation=(
                    "Check CG/level, motor mounts, prop pitch and ESC calibration; a single hot "
                    f"motor, here {hot}, means the autopilot is continuously compensating for an asymmetry."
                ),
                message_types=["RCOU"],
                samples=samples,
            )
        ]

    @staticmethod
    def _saturation_pwm(log: FlightLog) -> float:
        """PWM at which a motor is near its maximum, from the vehicle's own output range."""
        from .thrust_loss import pwm_range

        pmin, pmax = pwm_range(log)
        return round(pmin + SATURATION_FRACTION_OF_RANGE * (pmax - pmin), 1)

    def _saturation_findings(
        self, active: dict[str, tuple[np.ndarray, np.ndarray]], sat_pwm: float, names: dict[str, str]
    ) -> list[Finding]:
        out: list[Finding] = []
        for ch in sorted(active):
            times, vals = active[ch]
            frac = fraction_at_or_above(vals, sat_pwm)
            if frac <= SATURATION_WARN_FRACTION:
                continue
            msg = (
                f"{names.get(ch, f'output {ch}')} spent {frac * 100:.0f}% of the flight near maximum "
                f"(>={sat_pwm:.0f} PWM, 95% of its output range; threshold {SATURATION_WARN_FRACTION * 100:.0f}%) "
                "— the craft may be underpowered/overweight."
            )
            out.append(
                make_finding(
                    self.id,
                    # A lost motor, or a climb the EKF ordered, pins one as well (69170_0, 132839_0, 73859_0).
                    Severity.WARN,
                    f"Motor saturation ({names.get(ch, f'output {ch}').split(' (')[0]})",
                    msg,
                    recommendation=(
                        "Reduce takeoff weight or fit higher-thrust motors/props; a motor pinned near "
                        "maximum leaves no headroom for attitude control and risks loss of control."
                    ),
                    time_start_s=float(times[0]) if times.size else None,
                    time_end_s=float(times[-1]) if times.size else None,
                    message_types=["RCOU"],
                    samples={
                        f"mean_{ch}": round(float(np.mean(vals)), 1),
                        f"frac_saturated_{ch}": round(frac, 3),
                        "saturation_pwm": sat_pwm,
                    },
                )
            )
        return out


def _motor_names(log: FlightLog) -> dict[str, str]:
    """{RCOU channel: "motor 6 (output C4)"}, without the output where both have one number."""
    motors = {ch: what[5:] for what, ch in output_channels(log).items() if re.fullmatch(r"motor\d+", what)}
    return {ch: f"motor {n}" + (f" (output {ch})" if ch != f"C{n}" else "") for ch, n in motors.items()}


def _harder_direction(log: FlightLog, means: dict[str, float]) -> list[str] | None:
    """The motors of one spin direction when all of them average above all of the other direction.

    A yaw torque loads the motors of one direction alike. Where they differ among themselves by more than the directions do,
    one motor or one side stands out.
    """
    from .thrust_loss import frame_yaw, motor_channel

    turns = frame_yaw(log)
    if turns is None or not yaws_by_torque(log):
        return None
    out = {ch: means.get(ch) for ch in (motor_channel(log, m + 1) for m in range(len(turns)))}
    if None in out.values() or set(out) != set(means):
        return None
    ccw, cw = ([ch for ch, turn in zip(out, turns, strict=True) if turn * way > 0] for way in (1, -1))
    if len(ccw) + len(cw) != len(turns) or not ccw or not cw:
        return None  # motors without a yaw factor (V-tail, tail-sitter)
    for up, down in ((ccw, cw), (cw, ccw)):
        high, low = [means[c] for c in up], [means[c] for c in down]
        if min(high) - max(low) > max(np.ptp(high), np.ptp(low)):
            return up
    return None


def _name_the_yaw_torque(f: Finding, names: list[str]) -> None:
    f.title = YAW_PAIR_TITLE
    f.explanation = f.explanation.replace(
        "possible CG/frame/mechanical issue.",
        f"all motors that turn one way ({', '.join(names[:-1])} and {names[-1]}) work harder than all that turn the other way. "
        "This is a constant yaw torque the controller has to cancel, and not a matter of balance: a centre of gravity off the "
        "middle loads one side. Twisted motor mounts, or a motor or propeller that makes more torque, do this.",
    )
    f.recommendation = (
        "Check that every motor is mounted straight (a few degrees of twist is enough), the props match, and the ESCs "
        "are calibrated."
    )


def _tell_the_shares(log: FlightLog, f: Finding, means: dict[str, float], names: dict[str, str]) -> None:
    """Two motors about as hard at work: no single motor is hot, so say what the spread is made of and which side carries more."""
    from .thrust_loss import frame_geometry, frame_yaw, motor_channel

    geo, turns = frame_geometry(log), frame_yaw(log)
    if geo is None or turns is None or not yaws_by_torque(log):
        return
    out = [means.get(motor_channel(log, m + 1)) for m in range(len(geo))]
    hot, second, *_ = sorted(means, key=means.__getitem__, reverse=True)
    if None in out or len(means) != len(geo):
        return
    if means[hot] - means[second] >= SINGLE_HOT_SHARE * (means[hot] - min(means.values())):
        return
    sides, torque = np.array(geo), np.array(turns)[:, None]
    parts = np.column_stack([np.ones(len(geo)), sides, torque])
    if np.linalg.matrix_rank(parts) < 4:
        return
    fit = np.linalg.lstsq(parts, np.array(out, dtype=float), rcond=None)[0]
    # The last bits of a fit differ between processors, and 101.5 would print as 101 or 102.
    yaw, across = (round(float(np.ptp(p)), 3) for p in (torque @ fit[3:], sides @ fit[1:3]))
    leftward, forward = fit[1:3] / (np.hypot(*fit[1:3]) or 1.0)
    # Eight directions: a side counts from half way between it and the diagonal (sin 22.5 deg).
    side = " ".join(
        name
        for way, names_ in ((forward, ("front", "rear")), (leftward, ("left", "right")))
        if abs(way) > 0.38
        for name in (names_[0] if way > 0 else names_[1],)
    )
    f.explanation = f.explanation.replace(
        "possible CG/frame/mechanical issue.",
        f"{names.get(second, second)} runs almost as hard, so on average no single motor stands out. {yaw:.0f} PWM lies "
        "between the two spin directions: a yaw torque, as twisted motor mounts make it. "
        f"{across:.0f} PWM lies across the craft, with the {side} side working harder: a centre of gravity off the middle "
        "loads one side.",
    )
    f.recommendation = "Check the level and the centre of gravity, that every motor is mounted straight, that the props match and the ESC calibration."


def _slow_vtol(log: FlightLog, t: np.ndarray) -> np.ndarray:
    """At which of ``t`` a QuadPlane was in a VTOL mode and not moving fast over the ground."""
    vtol = log.mode_mask(t, PLANE_Q_MODES)
    if log.has("GPS"):
        tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
        if tg.size:
            vtol = vtol & (np.interp(t, tg, speed) < QHOVER_MAX_SPEED_MS)
    return vtol


def _yaw_against_throttle(log: FlightLog) -> tuple[float, float, float] | None:
    """(median yaw output, what it stays beyond, throttle) of calm flight in which it is YAW_BIAS_OF_THROTTLE of the throttle."""
    t, (out, rate, demand, throttle) = log.series_many("RATE", ["YOut", "Y", "YDes", "AOut"])
    calm = (np.abs(demand) < YAW_CALM_DEMAND_DPS) & (np.abs(rate) < YAW_CALM_DPS)
    flying = log.flying_mask(t)
    if flying is not None:
        calm &= flying
    if log.meta.vehicle_kind == "plane":
        calm &= _slow_vtol(log, t)
    if np.count_nonzero(calm) < 50 or np.minimum(np.diff(t[calm]), 1.0).sum() < YAW_BIAS_MIN_S:
        return None
    if log.meta.vehicle_kind == "plane":
        calm &= throttle >= YAW_HOVER_SHARE * np.median(throttle[calm])
        if np.count_nonzero(calm) < 50 or np.minimum(np.diff(t[calm]), 1.0).sum() < YAW_BIAS_MIN_S:
            return None
    median, carried = float(np.median(out[calm])), float(np.median(throttle[calm]))
    held = float(np.percentile(np.sign(median) * out[calm], 100 * (1 - YAW_BIAS_SHARE)))
    enough = carried >= THROTTLE_CARRYING and held >= YAW_BIAS_OF_THROTTLE * carried
    return (median, held, carried) if enough else None


def _turns_at_each_takeoff(log: FlightLog) -> Finding | None:
    """The craft leaves the ground turning the same way in every flight, against its yaw controller."""
    if not log.has("ATT"):
        return None
    t, (out, throttle) = log.series_many("RATE", ["YOut", "AOut"])
    ta, (yaw, want, roll, want_roll, pitch, want_pitch) = log.series_many(
        "ATT", ["Yaw", "DesYaw", "Roll", "DesRoll", "Pitch", "DesPitch"]
    )
    flying = log.flying_mask(t)
    if t.size < 50 or ta.size < 2 or flying is None:
        return None
    if log.meta.vehicle_kind == "plane":
        flying = flying & log.mode_mask(t, PLANE_Q_MODES)
    flying = flying & (throttle > YAW_TURN_THROTTLE)
    error = np.interp(t, ta, wrap_180(yaw - want))
    heading = np.interp(t, ta, np.unwrap(yaw, period=360.0))
    lean = np.interp(t, ta, np.hypot(roll - want_roll, pitch - want_pitch))
    fought = flying & (lean < YAW_TURN_LEAN_DEG) & (error * out < 0) & (np.abs(out) > YAW_BIAS_OUT)
    turns: list[tuple[float, float, float, float]] = []
    flights = lagged = 0
    for start, end in log.armed_intervals():
        flight = flying & (t >= start) & (t <= end)
        if np.count_nonzero(flight) < 50:
            continue
        flights += 1
        up = t[flight][0]
        off = intervals_above(
            t, np.where(fought & flight, np.abs(error), 0.0), YAW_TURN_DEG, min_duration_s=YAW_TURN_S
        )
        if not off or not YAW_TURN_FROM_S <= off[0].start_s - up <= YAW_TURN_TO_S:
            return None
        first = flight & (t >= off[0].start_s) & (t <= off[0].end_s)
        if np.median(heading[first] - heading[flight][0]) * np.median(error[first]) <= 0:
            lagged += 1  # the target moved away (the pilot's yaw stick) and the craft stayed behind it
            continue
        for iv in off:
            during = (t >= iv.start_s) & (t <= iv.end_s)
            sign = float(np.sign(np.median(error[during])))
            turns.append((iv.start_s, iv.end_s, sign * iv.peak, float(np.median(out[during]))))
    if flights - lagged < 2 or len({np.sign(turn[2]) for turn in turns}) != 1:
        return None
    furthest = max(turns, key=lambda turn: abs(turn[2]))
    side, back = ("clockwise", "counter-clockwise") if furthest[2] > 0 else ("counter-clockwise", "clockwise")
    held = float(np.median([turn[3] for turn in turns]))
    return make_finding(
        "motors",
        Severity.WARN,
        "Yaw imbalance: constant yaw correction in flight",
        f"In {f'{flights - lagged} of the' if lagged else 'each of the'} {flights} flights the craft turned {side} away from its heading target within {YAW_TURN_TO_S:.0f} s of "
        f"leaving the ground, in this log by up to {abs(furthest[2]):.0f} deg (ATT.Yaw against DesYaw), while the yaw controller pushed {back} "
        f"with {abs(held):.2f} of its full authority (median, RATE.YOut). The same way every time is no gust: a constant yaw "
        "torque turns the craft until the controller has learnt to hold against it. Twisted or misaligned motor mounts, a motor or "
        "prop making more torque than the others, or a badly calibrated ESC do this.",
        recommendation="Check that every motor is mounted straight (a few degrees of twist is enough), the props "
        "match, and the ESCs are calibrated; the motor outputs (RCOU) show which pair runs higher.",
        time_start_s=turns[0][0],
        time_end_s=turns[-1][1],
        message_types=["RATE", "ATT"],
        samples={
            "flights": float(flights - lagged),
            "yaw_off_deg": round(furthest[2], 1),
            "yaw_out_median": round(held, 3),
            **({"vtol_only": 1.0} if log.meta.vehicle_kind == "plane" else {}),
        },
    )


def yaw_output(log: FlightLog) -> tuple[np.ndarray, np.ndarray] | None:
    """RATE.YOut over the flight (QuadPlane: over its hover) of a craft that turns by the torque of its motors."""
    if not log.has("RATE") or not yaws_by_torque(log):
        return None
    plane = log.meta.vehicle_kind == "plane"
    t, out = log.series("RATE", "YOut")
    flying = log.flying_mask(t)
    if flying is not None:
        t, out = t[flying], out[flying]
    if plane:
        hover = _slow_vtol(log, t)
        t, out = t[hover], out[hover]
    if out.size < 50 or (plane and np.minimum(np.diff(t), 1.0).sum() < YAW_BIAS_MIN_S):
        return None
    return t, out


def _yaw_bias_finding(log: FlightLog) -> Finding | None:
    """A yaw controller output held to one side for most of the flight (QuadPlane: of its hover)."""
    if (flown := yaw_output(log)) is None:
        return None
    t, out = flown
    plane = log.meta.vehicle_kind == "plane"
    median = float(np.median(out))
    size = np.sign(median) * out
    where, weight = "slow flight in the VTOL modes" if plane else "flight", ""
    for share in (YAW_BIAS_SHARE, YAW_BIAS_STRONG_SHARE):
        held = float(np.percentile(size, 100 * (1 - share)))
        if held >= YAW_BIAS_OUT and (share == YAW_BIAS_SHARE or abs(median) >= YAW_BIAS_STRONG):
            break
    else:
        weighed = _yaw_against_throttle(log)
        if weighed is None:
            return _turns_at_each_takeoff(log)
        median, held, carried = weighed
        share, lift = YAW_BIAS_SHARE, held / carried / 2.0
        where += " in which the craft neither turned nor was asked to"
        weight = (
            f" It flew on a throttle of only {carried:.2f} (median, RATE.AOut), so one spin direction gave "
            f"{(1 + lift) / (1 - lift):.1f} times the thrust of the other or more."
            if lift < 1
            else f" That is more than twice the throttle it flew on ({carried:.2f}, RATE.AOut)."
        )
    side = "clockwise" if median > 0 else "counter-clockwise"
    return make_finding(
        "motors",
        Severity.WARN,
        "Yaw imbalance: constant yaw correction in flight",
        f"For {share * 100:.0f}% of the {where} the yaw controller's output stayed beyond "
        f"{held:.2f} {side} (median {median:+.2f} of full yaw authority, RATE.YOut): the motors were "
        f"fighting a constant yaw torque instead of only correcting disturbances.{weight} Twisted or misaligned motor "
        "mounts, a motor or prop making more torque than the others, or a badly calibrated ESC do this, and the "
        "yaw headroom left for control shrinks by the same amount."
        + (
            " A steady wind on the fin does it too, if the aircraft was not left to turn its nose into the wind."
            if plane
            else ""
        ),
        recommendation="Check that every motor is mounted straight (a few degrees of twist is enough), the props "
        "match, and the ESCs are calibrated; the motor outputs (RCOU) show which pair runs higher.",
        time_start_s=float(t[0]),
        time_end_s=float(t[-1]),
        message_types=["RATE"],
        samples={
            "yaw_out_median": round(median, 3),
            "yaw_out_held": round(float(np.sign(median)) * held, 3),
            **({"vtol_only": 1.0} if plane else {}),
        },
    )


def _window_mean(t: np.ndarray, x: np.ndarray, width_s: float) -> np.ndarray:
    """Mean of ``x`` over the ``width_s`` window centred on each sample."""
    csum = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.searchsorted(t, t - width_s / 2, side="left")
    hi = np.searchsorted(t, t + width_s / 2, side="right")
    return (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)


def _tipped_toward(log: FlightLog, start: float, at: float) -> tuple[int, str, float] | None:
    """(motor, its channel, its output 0-1) when a tip-over turned straight at a motor that was driven hardest."""
    from .thrust_loss import (
        frame_geometry,
        motor_channel,
        on_motor_range,
        opposite_side,
        pwm_range,
        same_side,
    )

    geo = frame_geometry(log)
    if geo is None:
        return None
    chans = [motor_channel(log, k + 1) for k in range(len(geo))]
    if not log.has("RCOU") or not set(chans) <= set(log.fields("RCOU")):
        return None
    t, (roll, pitch) = log.series_many("RATE", ["R", "P"])
    turning = (t >= start) & (t <= at)
    to, pwm = log.series_many("RCOU", chans)
    driven = (to >= at - TIP_WINDOW_S / 2) & (to <= at)
    if not turning.any() or not driven.any():
        return None
    turn = np.array([roll[turning].mean(), pitch[turning].mean()])
    low, high = pwm_range(log)
    pwm = [on_motor_range(log, c, p[driven]) for c, p in zip(chans, pwm, strict=True)]
    out = np.array([(float(np.max(p)) - low) / (high - low) for p in pwm])
    # A motor's factors point where its thrust turns the body, so the body falls at it along the opposite.
    arms = np.array(geo, dtype=float)
    cos = -(arms @ turn) / (np.linalg.norm(arms, axis=1) * np.linalg.norm(turn) + 1e-9)
    k = int(np.argmax(cos))
    if len(same_side(geo, k)) > 1 or cos[k] < TIP_TOWARD_COS or int(np.argmax(out)) != k:
        return None
    if any(out[k] - out[j] < TIP_TOWARD_LEAD for j in opposite_side(geo, k)):
        return None
    speeds = [
        log.series("ESC", "RPM", int(c[1:]) - 1) for c in chans
    ]  # an ESC is logged under its output's number
    now = [float(np.median(r[w])) if (w := (ts >= start) & (ts <= at)).any() else 0.0 for ts, r in speeds]
    usual = float(np.median(now))
    # Thrust grows with the output and with the square of the speed; faster than that, it turns without its propeller.
    loaded = usual * float(np.sqrt(out[k] / max(float(np.median(out)), 1e-3))) * TIP_NO_PROP
    if min(now) > 0 and usual <= now[k] <= loaded:
        return None  # that motor turned its propeller as fast as the others: something held the craft down
    return k + 1, chans[k], float(out[k])


def _tip_at(
    t: np.ndarray, rates: list[np.ndarray], ta: np.ndarray, off: np.ndarray, k: int
) -> tuple[float, float, int, float, float] | None:
    """(begin, time, axis, rate, correction) when the craft turned over against its rate controller at sample ``k`` of ``ta``."""
    axis = int(np.argmax(np.abs(off[:, k])))
    side, at = float(np.sign(off[axis, k])), float(ta[k])
    # A slow log's last sample within the lag may come after the tumble, with the output already turned round. Without the
    # lag it has to be a plain runaway, fastest at the end and never turning back: at 10 Hz an oscillation looks mirrored too.
    for lag in (TIP_LAG_S, 0.0):
        near = (t >= at - TIP_WINDOW_S) & (t <= at + lag) & (rates[4] > 0.0)
        rate, out = side * rates[2 * axis][near], side * rates[2 * axis + 1][near]
        if (
            rate.size >= 4
            and float(np.max(rate)) >= TIP_RATE_DPS
            and out[-1] <= -TIP_OUT
            and out[-1] - out[0] <= -TIP_OUT_RISE
            and float(np.corrcoef(rate, out)[0, 1]) <= TIP_CORR
            and (lag or (rate[-1] == np.max(rate) and np.min(rate) > -TIP_RATE_DPS / 3))
        ):
            began = t[near][np.flatnonzero(rate < TIP_RATE_DPS / 3)[-1:]]
            return float(began[0]) if began.size else at, at, axis, float(np.max(rate)), float(-out[-1])
    return None


def _fought_before(log: FlightLog, t: np.ndarray, rates: list[np.ndarray], tip_from: float) -> str:
    """What the craft did before it tipped: turns at TIP_RATE_DPS or more against a correction past TIP_OUT, per axis."""
    armed = np.zeros(t.size, dtype=bool)
    for start, end in log.armed_intervals():
        armed |= (t >= start) & (t <= end)
    before = armed & (t < tip_from - TIP_WINDOW_S)
    told, when = [], []
    for k, name in enumerate(("roll", "pitch")):
        rate, out = rates[2 * k], rates[2 * k + 1]
        hit = before & (rate * out < 0) & (np.abs(rate) >= TIP_RATE_DPS) & (np.abs(out) >= TIP_OUT)
        if hit.any():
            told.append(f"{float(np.max(np.abs(rate[hit]))):.0f} deg/s in {name}")
            when += [float(t[hit][0]), float(t[hit][-1])]
    if not told:
        return ""
    span = (
        f"at {min(when):.1f} s"
        if max(when) - min(when) < 0.1
        else f"between {min(when):.1f} and {max(when):.1f} s"
    )
    return f" It had fought its controller before, {span}, at up to {' and '.join(told)} against more than {TIP_OUT:.0%} of correction."


def _means_under_control(
    log: FlightLog, active: dict[str, tuple[np.ndarray, np.ndarray]]
) -> dict[str, float]:
    """Each motor's average output while the attitude was held: in a tumble the controller drives them apart (40664_0)."""
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    spells = lost_spells(t, np.hypot(wrap_180(r - dr), p - dp))
    means = {}
    for ch, (times, vals) in active.items():
        held = np.ones(times.shape, dtype=bool)
        for start, end in spells:
            held &= (times < start) | (times > end)
        if not spells or float(np.minimum(np.diff(times), 1.0)[held[:-1]].sum()) >= BALANCE_MIN_S:
            means[ch] = float(np.mean(vals[held]))
    return means


def _tip_over_finding(log: FlightLog) -> Finding | None:
    """A copter that never flew and tips over while its rate controller pushes the other way."""
    if not log.has("RATE") or not log.has("ATT"):
        return None
    t, rates = log.series_many("RATE", ["R", "ROut", "P", "POut", "AOut"])
    ta, att = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    tips = []
    for start, end in log.armed_intervals():
        if carried(log, start, end):
            continue
        in_air = (tb >= start) & (tb <= end)
        if in_air.sum() > 5:
            height = alt[in_air] - np.median(alt[in_air][:5])
            if float((height > FLOWN_M).mean()) * (end - start) > FLOWN_S:
                return None
        here = (ta >= start) & (ta <= end)
        off = np.vstack([att[0] - att[1], att[2] - att[3]])[:, here]
        over = np.flatnonzero(np.abs(off).max(axis=0) > TIP_ERR_DEG)
        if not over.size:
            continue
        entries = over[np.flatnonzero(np.diff(over, prepend=-2) > 1)]
        for k in entries:
            tip = _tip_at(t, rates, ta[here], off, int(k))
            if tip is not None:
                tips.append(tip)
                break
    if not tips:
        return None
    flying = log.flying_mask(t)
    since = max(start for start, _ in log.armed_intervals() if start <= tips[0][1])
    if flying is not None and tips[0][1] - since > TIP_MAX_AIR_S:
        aloft = flying & (t >= since) & (t <= tips[0][1])
        if float(aloft.sum()) * float(np.median(np.diff(t))) > TIP_MAX_AIR_S:
            return None  # a low hover that long had shown the correction working
    tip_from, tip_at, axis, rate_dps, share = tips[0]
    before = alt[(tb >= since) & (tb <= tip_from)]
    if before.size > 5:
        up = before - np.median(before[:5]) > HOVERED_M
        if float(up.mean()) * (tip_from - since) > FLOWN_S:
            return None  # it hovered right before, so the correction worked (forum log 22488_0)
    q = "Q_" if log.meta.vehicle_kind == "plane" else ""
    name, frame_type = ("roll", "pitch")[axis], log.params.get(q + "FRAME_TYPE")
    frame_note = (
        f" ({q}FRAME_TYPE {frame_type:.0f}, {meta.frame_type_name(frame_type)})"
        if frame_type is not None
        else ""
    )
    toward = _tipped_toward(log, tip_from, tip_at)
    toward_note = (
        f" It fell straight at motor {toward[0]}, which was driven to {toward[2] * 100:.0f}% output ({toward[1]}), more than any "
        "other motor (RCOU): if the motor order is right, that motor gave little or no thrust, so check it, its ESC and its "
        "propeller first."
        if toward
        else ""
    )
    often = f" It did so {len(tips)} times in this log." if len(tips) > 1 else ""
    often += _fought_before(log, t, rates, tip_from)
    return make_finding(
        "motors",
        Severity.CRITICAL,
        TIP_OVER_TITLE + (f", toward motor {toward[0]}" if toward else ""),
        f"Lifting off, the copter tipped over in {name} at {rate_dps:.0f} deg/s while the rate controller called for "
        f"{min(share, 1.0) * 100:.0f}% of full correction the other way (RATE.{name[0].upper()}Out), and the harder it "
        f"pushed the faster the copter turned over.{often} It had not stayed {HOVERED_M:.0f} m up for {FLOWN_S:.0f} s before that, so nothing shows that the correction "
        "ever worked. That is what a motor on the wrong output, a motor or propeller turning the wrong way for the frame "
        f"type{frame_note}, or a wrong AHRS_ORIENTATION does; a motor that does not spin up or a leg caught on the ground "
        "can look the same." + toward_note,
        recommendation=(
            "Take the propellers off. Run the motor test in the ground station and compare each motor's position and "
            f"direction with the motor diagram for {q}FRAME_CLASS/{q}FRAME_TYPE. Tilt the craft by hand and check that the "
            "horizon in the ground station tilts the same way; if not, correct AHRS_ORIENTATION and redo the "
            "accelerometer calibration. Then check that each propeller pushes air down."
        ),
        time_start_s=tip_from,
        time_end_s=tip_at,
        message_types=["RATE", "ATT"],
        samples={
            "tips": len(tips),
            "rate_dps": round(rate_dps),
            "opposing_output": round(share, 2),
            "last_start_s": round(tips[-1][0], 2),
            "last_end_s": round(tips[-1][1], 2),
            **({"toward_motor": float(toward[0])} if toward else {}),
        },
    )


def yaws_by_torque(log: FlightLog) -> bool:
    plane = log.meta.vehicle_kind == "plane"
    if plane and not log.params.get("Q_ENABLE"):
        return False
    frame = int((log.params.get("Q_FRAME_CLASS") if plane else log.frame()[0]) or 0)
    # Of the tilt types 2 (vectored yaw) and 3 (bicopter) yaw with the tilt servos (AP_Tiltrotor); the others only fly forward with them.
    tilts = log.params.get("Q_TILT_ENABLE", log.params.get("Q_TILT_MASK"))
    by_tilt = plane and tilts and log.params.get("Q_TILT_TYPE", 0) in (2, 3)
    return frame not in YAW_SERVO_FRAME_CLASSES and not by_tilt


def _mean_output(log: FlightLog, t: np.ndarray) -> np.ndarray:
    """The motors' mean output at each ``t``, 0 to 1 of their range (0 where no motor outputs are known)."""
    from .thrust_loss import on_motor_range, pwm_range

    channels, configured = MotorsCheck._motor_channels(log)
    tr, pwm = log.series_many("RCOU", channels)
    if not configured or not tr.size:
        return np.zeros(t.shape)
    low, high = pwm_range(log)
    mean = np.mean([on_motor_range(log, c, p) for c, p in zip(channels, pwm, strict=True)], axis=0)
    return np.asarray(np.interp(t, tr, (mean - low) / (high - low)))


def _yaw_spin_in_flight_finding(log: FlightLog) -> Finding | None:
    """A level multirotor turning against a strong yaw output, long after it had held its heading."""
    from .thrust_loss import PAIR_SLACK, ThrustLossCheck, motor_channel

    if not log.has_all("RATE", "ATT") or not yaws_by_torque(log):
        return None
    t, (rate, demand, out, throttle) = log.series_many("RATE", ["Y", "YDes", "YOut", "AOut"])
    ta, (roll, des_roll, pitch, des_pitch) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 10 or ta.size < 2:
        return None
    error = np.interp(t, ta, np.maximum(np.abs(roll - des_roll), np.abs(pitch - des_pitch)))
    rate, demand, out, throttle = (
        _window_mean(t, x, YAW_REV_SMOOTH_S) for x in (rate, demand, out, throttle)
    )
    spinning = (
        flying
        & (rate * out < 0)
        & (rate * demand < 0)
        & (np.abs(rate) >= YAW_REV_MIN_DPS)
        & (np.abs(out) >= YAW_SPIN_OUT)
        & ((throttle >= YAW_SPIN_THROTTLE) | (_mean_output(log, t) >= YAW_SPIN_OUTPUT))
        & (error <= YAW_SPIN_LEVEL_DEG)
    )
    recovered = None
    for iv in intervals_above(t, spinning.astype(float), 0.5, YAW_SPIN_S):
        window = (t >= iv.start_s) & (t <= iv.end_s)
        mean = float(np.mean(np.abs(rate[window])))
        if mean < YAW_SPIN_DPS:
            continue
        disarmed = next((b for a, b in log.armed_intervals() if a <= iv.start_s <= b), float(t[-1]))
        flew_on = float(t[flying & (t <= disarmed)][-1]) - iv.end_s
        back = flew_on >= YAW_SPIN_FLEW_ON_S
        share = min(float(np.mean(np.abs(out[window]))), 1.0)
        motor = (
            None
            if back
            else ThrustLossCheck._only_motor_at_maximum(
                # A yaw correction drives the opposite motor up as well, which can end just short of the maximum.
                log,
                iv.start_s,
                iv.end_s,
                PAIR_SLACK,
            )
        )
        cause = (
            f"It came back and flew on for {flew_on:.0f} s, so no motor had failed for good: an AutoTune twitch, a gust or a "
            "motor that cut out for a moment does this, and so does a yaw output with little headroom."
            if back
            else f"Motor {motor} ({motor_channel(log, motor)}) alone stood at its maximum meanwhile. A yaw correction drives all "
            "motors of one spin direction together, so one that is asked for everything by itself is not giving its share: "
            "that motor, its ESC or its propeller is the first suspect."
            if motor
            else "The motors' torque no longer holds the heading: a motor mount or arm that has turned and now pushes the "
            "craft round, or a motor or propeller that stopped pulling its share."
        )
        found = make_finding(
            "motors",
            Severity.WARN if back else Severity.CRITICAL,
            SPIN_IN_FLIGHT_TITLE,
            f"From t={iv.start_s:.1f}s the craft turned at {mean:.0f} deg/s for {iv.end_s - iv.start_s:.1f} s while the "
            f"yaw controller pushed the other way with {share * 100:.0f}% of full output (RATE.Y, RATE.YOut) and roll and "
            f"pitch still followed their demand. {cause}",
            recommendation=(
                f"Check motor {motor} first: its three phase wires and connectors, its ESC and its propeller. Spin it by hand "
                "and in the motor test, and look whether its mount or arm has turned."
                if motor
                else "Check each motor mount and arm for rotation: every motor shaft must stand square to the frame, and "
                "clamps on round arms need a pin or a screw through the tube. Then spin each motor by hand and in the "
                "motor test, and look for a loose or broken propeller."
            ),
            time_start_s=float(iv.start_s),
            time_end_s=float(iv.end_s),
            message_types=["RATE", "ATT", "RCOU"] if motor else ["RATE", "ATT"],
            samples={
                "mean_yaw_rate_dps": round(mean),
                "opposing_output": round(share, 2),
                **({"pinned_motor": motor} if motor else {}),
            },
        )
        if not back:
            return found
        recovered = recovered or found
    return recovered


def _no_lift_pack(log: FlightLog) -> tuple[float, float, float | None] | None:
    """(highest voltage of the log, lowest during the attempts to lift off, that per cell), None without a voltage."""
    src = "BAT" if log.has("BAT") else "CURR"
    t, volts = log.series(src, "Volt", 0 if 0 in log.instances(src) else None)
    held = [volts[(t >= start) & (t <= iv.end_s)] for start, iv in _run_ups(log)]
    held = [v for v in held if v.size]
    if not held:
        return None
    peak, low = float(volts.max()), float(min(v.min() for v in held))
    return peak, low, meta.least_cell_voltage(low, peak, log.params)


def _run_ups(log: FlightLog) -> list[tuple[float, Interval]]:
    """(when the throttle began to rise, the stretch at full throttle) of each attempt to lift off."""
    t, throttle = log.series("CTUN", "ThO")
    low = t[throttle <= RESTING_THROTTLE]
    return [(float(max(low[low < iv.start_s], default=iv.start_s)), iv) for iv in no_lift_spans(log)]


def _motors_cut_out(log: FlightLog) -> tuple[float, float, float] | None:
    """(peak current, what was left of it, when it fell) of an attempt whose current went while the outputs stayed at maximum."""
    src = "BAT" if log.has("BAT") else "CURR"
    t, amps = log.series(src, "Curr", 0 if 0 in log.instances(src) else None)
    for start, iv in _run_ups(log):
        during = np.flatnonzero((t >= start) & (t <= iv.end_s))
        if not during.size:
            continue
        top = during[np.argmax(amps[during])]
        after = amps[(t > max(float(t[top]), iv.start_s) + 0.5) & (t <= iv.end_s)]
        if after.size and amps[top] >= CUT_OUT_MIN_A and np.max(after) <= CUT_OUT_SHARE * amps[top]:
            return float(amps[top]), float(np.max(after)), float(t[top])
    return None


def _tried_current(log: FlightLog) -> tuple[np.ndarray, np.ndarray]:
    """The current of the attempts to lift off, and that of the time disarmed."""
    src = "BAT" if log.has("BAT") else "CURR"
    t, amps = log.series(src, "Curr", 0 if 0 in log.instances(src) else None)
    runs = _run_ups(log)
    tried = np.concatenate([amps[(t >= start) & (t <= iv.end_s)] for start, iv in runs]) if runs else amps[:0]
    armed = log.armed_mask(t)
    return tried, amps[~armed] if armed is not None else amps[:0]


def _hardly_drawn(log: FlightLog) -> float | None:
    """The peak current of the attempts to lift off, where it is far too small and the sensor follows the motors all the same."""
    tried, rest = _tried_current(log)
    if not tried.size or not rest.size:
        return None
    peak, idle = float(np.max(tried)), float(np.median(rest))
    return peak if abs(idle) <= SENSOR_REST_A and idle + SENSOR_MOVED_A <= peak < NO_LIFT_DRAWN_A else None


def pack_gives_way(log: FlightLog) -> bool:
    """Whether the pack fell under NO_LIFT_CELL_V per cell while the copter tried to lift off, with the motors still running."""
    pack = _no_lift_pack(log)
    low = pack is not None and pack[2] is not None and pack[2] < NO_LIFT_CELL_V
    return low and _motors_cut_out(log) is None


def _no_lift_outputs(log: FlightLog, span: Interval) -> str:
    """How far the motor outputs were open over ``span`` of full throttle: the mixer takes some back for a correction."""
    from .esc import _motor_setup  # late: esc imports from here

    setup = _motor_setup(log)
    held = {}
    names = {ch: what for what, ch in output_channels(log).items()}
    for ch in setup[0] if setup else []:
        t, pwm = log.series("RCOU", ch)
        during = pwm[(t >= span.start_s) & (t <= span.end_s)]
        if during.size:
            held[names.get(ch, ch)] = float(np.median(during))
    if setup is None or not held:
        return "The copter was told to lift off"
    _, low, high, _ = setup
    top = low + (float(log.params.get("MOT_SPIN_MAX", 0.95)) - OUTPUT_TOP_SLACK) * (high - low)
    full = [name for name, pwm in held.items() if pwm >= top]
    if len(full) == len(held):
        return "The outputs were at their maximum"
    least = min(held, key=lambda name: held[name])
    at_top = f"{len(full)} stood at the maximum ({', '.join(full)})" if full else "none stood at the maximum"
    return (
        f"Of the {len(held)} motor outputs {at_top} and {least} at {held[least]:.0f} us: the mixer held power back for a "
        "correction that a craft on the ground cannot follow. The throttle was fully open"
    )


def _plain_pwm_note(log: FlightLog) -> str:
    """A DShot setting on motor outputs that the firmware's own start-up line lists as plain PWM, else nothing.

    With BRD_IO_DSHOT (from 4.5) the IO processor lists only outputs already switched on, so its line may still say PWM at the start.
    """
    kind = DSHOT_TYPES.get(int(log.params.get("MOT_PWM_TYPE", 0)))
    ran = [str(r.get("Message")) for r in log.get("MSG") if str(r.get("Message")).startswith("RCOut:")]
    if (
        kind is None
        or not ran
        or log.params.get("BRD_IO_DSHOT")
        or re.fullmatch(r"RCOut:(?: PWM:[\d-]+)+", ran[-1]) is None
    ):
        return ""
    return (
        f" MOT_PWM_TYPE asks for {kind}, but the firmware said at the start that every output runs as plain PWM ({ran[-1]}): the ESCs got "
        "an analog signal, which they only follow within the range they were calibrated to."
    )


def no_lift_finding(log: FlightLog, check_id: str) -> Finding | None:
    """A copter that stands on the ground at full throttle; ``check_id`` is power's when its pack gives way."""
    spans = no_lift_spans(log)
    if not spans:
        return None
    longest = max(spans, key=lambda iv: iv.duration_s)
    pack, empty, drawn = _no_lift_pack(log), pack_gives_way(log), _hardly_drawn(log)
    text = (
        f"The copter was asked for full throttle for up to {longest.duration_s:.0f} s ({len(spans)} time"
        f"{'s' if len(spans) > 1 else ''} in this log, CTUN.ThO) and stood on the ground all the while: roll and pitch moved by "
        f"less than {NO_LIFT_DEG:.0f} deg and it gained no height. "
    )
    cut = _motors_cut_out(log)
    if cut is not None:
        text += (
            f"The current reached {cut[0]:.0f} A at t={cut[2]:.1f}s"
            + (
                f", which pulled the pack from {pack[0]:.1f} V down to {pack[1]:.1f} V"
                + (f" ({pack[2]:.2f} V per cell)" if pack[2] is not None else "")
                if pack is not None
                else ""
            )
            + f", and then fell to {cut[1]:.0f} A while the outputs stayed at their maximum. Motors that are told to run at full "
            "speed and draw nothing have been switched off: the ESCs cut out, all of them together, which is their low-voltage or "
            "over-current protection."
        )
        advice = (
            "Try a freshly charged pack that is rated for this current, and check its plug and wiring for resistance. Then look up the "
            "low-voltage cut-off (cell count) and the current limit of the ESCs, and raise the throttle slowly on the next try."
        )
    elif pack is not None and empty:
        text += (
            f"The pack fell from {pack[0]:.1f} V at rest to {pack[1]:.1f} V under that load, {pack[2]:.2f} V per cell. A pack that sags "
            "so far cannot give the motors the power to lift the craft, whether it is empty, worn or too small for them."
        )
        advice = (
            "Try a fully charged pack that is rated for the current all motors draw at full throttle, and check its plug and "
            "wiring for resistance. Weigh the craft: the motors should give at least twice its weight."
        )
    else:
        # A current sensor that counted the load knows better than a voltage that stands still.
        no_sag = (
            pack is not None
            and pack[0] - pack[1] <= NO_SAG_SHARE * pack[0]
            and not (_tried_current(log)[0] >= NO_LIFT_DRAWN_A).any()
        )
        if pack is not None and pack[0] > 0:
            text += (
                f"The pack held {pack[1]:.1f} V of {pack[0]:.1f} V meanwhile, so it was not what gave way. "
            )
            if no_sag:
                text += (
                    "That is no sag at all, and motors that turn propellers at full throttle pull any pack down: these took next to no "
                    "power, so weight is not the reason. "
                )
        text += (
            f"{_no_lift_outputs(log, longest)} and the thrust did not come: "
            + ("the ESCs have no supply, " if no_sag else "")
            + "the ESCs do not follow the signal (throttle range not "
            "calibrated, or a start-up or low-RPM protection that limits their power), "
            + (
                "or the propellers are off."
                if no_sag
                else "the propellers are off, on upside down or on motors that turn the other way, or the craft is too heavy for its motors."
            )
            + _plain_pwm_note(log)
        )
        if drawn is not None:
            text += (
                f" The battery gave {drawn:.1f} A at most (BAT.Curr). Motors that turn propellers at full throttle draw several times that, so "
                "unless the current scale is wrong they were not loaded: no propellers fitted, or ESCs that hold the power back."
            )
        advice = (
            "With the propellers off, run the motor test and see that each motor speeds up evenly to full output; calibrate the ESCs "
            "and check their low-RPM and start-up power limits. Then check that each propeller blows down, and weigh the craft: "
            "the motors should give at least twice its weight."
        )
    return make_finding(
        check_id,
        Severity.CRITICAL,
        NO_LIFT_CUT_TITLE if cut else NO_LIFT_PACK_TITLE if empty else NO_LIFT_TITLE,
        text,
        recommendation=advice,
        time_start_s=spans[0].start_s,
        time_end_s=spans[-1].end_s,
        message_types=["CTUN", "ATT"],
        samples=({"current_max_a": round(drawn, 1)} if drawn is not None else {})
        | {"attempts": len(spans), "longest_s": round(longest.duration_s, 1)}
        | ({"min_volt": round(pack[1], 2)} if pack else {})
        | ({"peak_current_a": round(cut[0], 1), "current_after_a": round(cut[1], 1)} if cut else {}),
    )


def _vane_at_limit_finding(log: FlightLog) -> Finding | None:
    """Single and coax copter: a vane has reached the end of its travel and the craft still leans away from its target."""
    if not log.has_all("RCOU", "ATT"):
        return None
    ta, (roll, des_roll, pitch, des_pitch) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    if not ta.size:
        return None  # a telemetry log without the attitude targets
    err = np.maximum(np.abs(wrap_180(roll - des_roll)), np.abs(pitch - des_pitch))
    found = []
    for out in range(1, 17):
        vane = int(log.params.get(f"SERVO{out}_FUNCTION", 0)) - 32  # k_motor1 is 33
        if vane not in (1, 2, 3, 4) or f"C{out}" not in log.fields("RCOU"):
            continue
        t, pwm = log.series("RCOU", f"C{out}")
        armed = log.armed_mask(t)
        for name, default in ((f"SERVO{out}_MIN", 1100.0), (f"SERVO{out}_MAX", 1900.0)):  # SRV_Channel.cpp
            end = log.params.get(name, default)
            at = (np.abs(pwm - end) <= VANE_END_PWM) & (np.interp(t, ta, err) >= VANE_ERR_DEG)
            at &= armed if armed is not None else True
            found += [
                (iv.start_s, iv.end_s, out, name, end)
                for iv in intervals_above(t, at.astype(float), 0.5, VANE_END_S)
            ]
    if not found:
        return None
    start, stop, out, name, end = min(found)
    during = (ta >= start) & (ta <= stop)
    worst = float(err[during].max()) if during.any() else float(np.interp(start, ta, err))
    return make_finding(
        MotorsCheck.id,
        Severity.WARN,
        f"Control flap on output {out} {VANE_TITLE}",
        f"On this frame (single or coax copter) the outputs of motors 1 to 4 move the flaps under the propeller. From t={start:.1f}s "
        f"output {out} stood at its end ({name}, {end:.0f} us) for {stop - start:.1f} s with roll or pitch up to {worst:.0f} deg away from the "
        "target: the flap could give no more, and it was not enough to hold the attitude.",
        recommendation="Give the flaps more authority: more travel, a larger area or more airflow. Bring the center of gravity onto the "
        "thrust line and set each servo's trim so that the flaps stand near the middle of their travel in the hover.",
        time_start_s=start,
        time_end_s=stop,
        message_types=["RCOU", "ATT"],
        samples={"output": out, "worst_error_deg": round(worst, 1)},
    )


def _yaw_reversed_finding(log: FlightLog) -> Finding | None:
    """Every flight spinning up against the yaw demand right after takeoff."""
    if not log.has("RATE") or not yaws_by_torque(log):
        return None
    t, (rate, demand, out) = log.series_many("RATE", ["Y", "YDes", "YOut"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 10:
        return None
    flights = intervals_above(t, flying.astype(float), 0.5)
    rate_s = _window_mean(t, rate, YAW_REV_SMOOTH_S)
    demand_s = _window_mean(t, demand, YAW_REV_SMOOTH_S)
    out_s = _window_mean(t, out, YAW_REV_SMOOTH_S)
    against = (
        flying
        & (rate_s * demand_s < 0)
        & (np.abs(rate_s) >= YAW_REV_MIN_DPS)
        & (np.abs(demand_s) >= YAW_REV_MIN_DPS)
        & (np.sign(out_s) == np.sign(demand_s))
    )
    # STAT.isFlying starts with the lift throttle, seconds before a QuadPlane eased up leaves the ground, so there one
    # flight that spins right after takeoff is enough and the others may do it later (20896_0).
    plane = log.meta.vehicle_kind == "plane"
    # Copter clears its landed flag at a low throttle, seconds before a craft eased up leaves the ground (26288_0, 4 s).
    height = height_over_takeoff(log, t)
    spins = []
    for flight in flights:
        hit = None
        lifted = flight.start_s
        if height is not None:
            aloft = t[(t >= flight.start_s) & (height >= HOVERED_M)]
            lifted = float(aloft[0]) if aloft.size else np.inf
        for iv in intervals_above(t, against.astype(float), 0.5, YAW_REV_MIN_S):
            if flight.start_s <= iv.start_s <= (flight.end_s if plane else lifted + YAW_REV_TAKEOFF_S):
                window = (t >= iv.start_s) & (t <= iv.end_s)
                peak = float(np.max(np.abs(rate[window])))
                lasting = (
                    iv.end_s - iv.start_s >= YAW_SPIN_S and np.mean(np.abs(rate[window])) >= YAW_SPIN_DPS
                )
                if peak >= YAW_REV_PEAK_DPS or lasting:
                    hit = (iv.start_s - (flight.start_s if plane else min(lifted, iv.start_s)), iv, peak)
                    break
        if hit is None:
            return None
        spins.append(hit)
    if not spins or min(s[0] for s in spins) > YAW_REV_TAKEOFF_S:
        return None
    from .thrust_loss import ThrustLossCheck  # late: it imports this module

    if any(
        f.severity == Severity.CRITICAL and (f.evidence.time_start_s or 0.0) <= spins[0][1].end_s
        for f in ThrustLossCheck()._carried_motor_findings(log)
    ):
        return (
            None  # one motor gives nothing: the spin is its missing torque, not a wrong direction (32965_0)
        )
    first = spins[0][1]
    peak = max(s[2] for s in spins)
    after = " and ".join(f"{s[0]:.1f} s" for s in spins)
    q = "Q_" if log.meta.vehicle_kind == "plane" else ""
    frame_type = log.params.get(q + "FRAME_TYPE")
    frame_note = (
        f" ({q}FRAME_TYPE {frame_type:.0f}, {meta.frame_type_name(frame_type)})"
        if frame_type is not None
        else ""
    )
    return make_finding(
        "motors",
        Severity.CRITICAL,
        "Yaw spin against the controller right after takeoff",
        f"{f'In each of the {len(spins)} flights' if len(spins) > 1 else 'In the flight'}, {after} after "
        "leaving the ground, the copter yawed one way while the yaw demand and the yaw "
        f"controller's output (RATE.YDes, RATE.YOut) pointed the other, up to {peak:.0f} deg/s. A yaw "
        "correction that turns the copter the wrong way feeds its own error: the motors or props turn the "
        f"opposite way from what the frame type{frame_note} assumes, for instance a props-out build on a "
        "props-in frame type, or a motor spinning the wrong way. Arms that twist under load do the same: on a frame "
        "that bends, the tilted motors can turn it harder than their torque does.",
        recommendation=(
            "Before flying again, check each motor's spin direction and prop against the motor diagram for "
            f"{q}FRAME_CLASS/{q}FRAME_TYPE. A motor turning the wrong way is fixed by swapping two of its wires or its ESC "
            "direction setting. A props-out build needs every motor to turn as its frame type says: reverse all of them in "
            "the ESCs, or choose a props-out frame type, which also numbers the motors differently, so remap the outputs "
            "(SERVOn_FUNCTION) and repeat the motor test. If every motor is right, brace the arms, or use the H frame type with all "
            "motors reversed, where the twist helps the yaw."
        ),
        time_start_s=float(first.start_s),
        time_end_s=float(first.end_s),
        message_types=["RATE"],
        samples={
            "flights": len(spins),
            "peak_yaw_rate_dps": round(peak),
            "after_takeoff_s": round(spins[0][0], 1),
            "last_start_s": round(float(spins[-1][1].start_s), 2),
            "last_end_s": round(float(spins[-1][1].end_s), 2),
        },
    )


OUTPUT_TOP_SLACK = 0.02  # design choice: an output this close to MOT_SPIN_MAX is at its maximum
# Design choice: a pack that gives this little of its voltage (0.02 V per cell) was not loaded. Of the three forum copters that stood at
# full throttle on a pack that held, 133986_0 lost 0.2%; its ESCs held the power back.
NO_SAG_SHARE = 0.005
DSHOT_TYPES = {
    4: "DShot150",
    5: "DShot300",
    6: "DShot600",
    7: "DShot1200",
}  # MOT_PWM_TYPE, AP_Motors_Class.cpp
NO_LIFT_TITLE = "No lift-off at full throttle"
NO_LIFT_PACK_TITLE = "No lift-off at full throttle: the battery gives way"
NO_LIFT_CUT_TITLE = "No lift-off at full throttle: the motors cut out together"
# Design choice: 25282_0 fell to 2.94 V per cell trying to lift off; the packs of the other logs held 3.5 V or more.
NO_LIFT_CELL_V = 3.3
# Design choice: the motors cut out when the current reached CUT_OUT_MIN_A and then stayed under CUT_OUT_SHARE of its peak for the rest
# of an attempt at full throttle. Of the five forum logs that did not lift off 22273_0 does (124 A, then 0 A); the lowest share of the others
# is a third.
CUT_OUT_MIN_A, CUT_OUT_SHARE = 10.0, 0.1
# The current under which motors at full throttle are not loaded: esc.NO_LIFT_CURRENT_A. Design choice: the sensor is believed when it reads
# SENSOR_REST_A or less with the motors off and SENSOR_MOVED_A more in the attempts. Of the six forum logs with this finding 134598_0 (6.5 A,
# ESCs set up for other motors) and 123689_0 (1.7 A, called too heavy) pass; three read 0 A or have no reading, 139328_0 was held by its ESCs too.
NO_LIFT_DRAWN_A, SENSOR_REST_A, SENSOR_MOVED_A = 10.0, 0.5, 0.5
UNDERPOWERED_TITLE = "Underpowered: hovers at"
NO_HEADROOM_TITLE = "No thrust headroom in the hover"
# The top of ArduPilot's usual hover range (0.2-0.6, "Setting hover throttle"), read from the motor outputs. CTUN.ThO, taken
# before the firmware's own corrections, keeps the wider HOVER_UNDERPOWERED.
HOVER_USUAL_MAX = 0.6
# Under that range a motor that reaches its maximum all the same shows that the thrust does not suffice. Design choice: the
# hover takes half of the thrust or more (thrust to weight below 2) and in LITTLE_HEADROOM_SHARE of the time in flight some
# motor is within LIFT_MAX_SLACK of MOT_SPIN_MAX.
LITTLE_HEADROOM_TITLE = "Little thrust headroom: hovers at"
LITTLE_HEADROOM_HOVER, LITTLE_HEADROOM_SHARE = 0.5, 0.05
# From 0.55 on (thrust to weight 1.8) a motor at its maximum for 0.5% of the flight is enough. Of 995 forum logs six more pass:
# four labelled as short of thrust (141765_0, 47139_1, 50541_0, 77440_0), 9874_0 with a firmware defect and one without a label.
CLOSE_HEADROOM_HOVER, CLOSE_HEADROOM_SHARE = 0.55, 0.005
# The least hover throttle the firmware uses (AP_MotorsMulticopter.h AP_MOTORS_THST_HOVER_MIN), the one every altitude-holding
# mode adds its corrections to.
THST_HOVER_MIN = 0.125
# Design choice: a median hover throttle (at least 1.5 m up, climb rate within 0.5 m/s) a fifth below that floor, over
# HOVER_MIN_SAMPLES samples.
OVERPOWERED_HOVER, HOVER_MIN_SAMPLES = 0.1, 50
# Design choice: CTUN.ThO and the outputs' share of thrust this far apart would read as a contradiction, so the text gives both.
HOVER_TWO_NUMBERS = 1.15
# Design choice: leaning this far (Copter's own limit for a level copter in thrust_loss_check, 15 deg) takes extra thrust.
HOVER_LEAN_DEG = 15.0
# Without thrust a craft at v rises v^2/2g at most, its speed over the ground included (145555_0 traded a dash at 74 deg of
# pitch for height). Design choice: a climb that goes on for ZERO_CLIMB_S at ZERO_CLIMB_MS or more with the throttle output
# under ZERO_THROTTLE, and gains ZERO_CLIMB_M more than that by barometer and EKF, is lifted by the motors' minimum.
ZERO_THROTTLE, ZERO_CLIMB_S, ZERO_CLIMB_MS, ZERO_CLIMB_M = 0.01, 1.0, 0.5, 2.0
# ESCs that sleep through the lower half of their input. A turning motor shakes the airframe: VIBE leaves its level at rest
# as soon as one starts, usually at MOT_SPIN_ARM (0.05-0.15). Design choice: before the first takeoff, with every motor
# commanded for ESC_ASLEEP_S, the vibration is still at rest (within half of its level with the motors off, itself under
# ESC_REST_VIBE) when all outputs have passed ESC_ASLEEP_OUT of their range, and rises within ESC_WAKE_S after. Only an ESC on
# an analog signal learns a range (MOT_PWM_TYPE 0 normal, 1 OneShot, 2 OneShot125). 115162_0 slept up to 0.50, twice; no other
# forum copter on such a signal passes 0.25 before its takeoff.
ESC_ASLEEP_S, ESC_ASLEEP_OUT, ESC_REST_VIBE, ESC_WAKE_S = 1.0, 0.3, 0.1, 0.5
ESC_ANALOG_TYPES = {0, 1, 2}
ZERO_CLIMB_TITLE = (
    "Climbs with the throttle at zero: MOT_SPIN_MIN and the attitude corrections lift the copter"
)
# A QuadPlane hovers when it is in a VTOL mode, off the ground and slow. Design choice: faster than this its wing carries
# part of the weight or its lift motors push it along (137162_0 ran at 0.79 at 13 m/s with a failing battery and 0.37 slow).
# Q_M_THST_HOVER is not used: it is often a leftover (0.50 on 136346_0, which hovers at 0.85; 0.66 on 142017_0, at 0.26).
# Of the 22 forum QuadPlane logs with such a hover 136346_0 (confirmed without margin) reads 0.85 and the next one 0.60.
QHOVER_MIN_HEIGHT_M, QHOVER_MAX_SPEED_MS = 1.5, 4.0
# A lift motor is at its maximum within LIFT_MAX_SLACK of Q_M_SPIN_MAX, the most output the mixer gives. Design choice: one
# motor alone there for LIFT_ALONE_S, the others all under LIFT_OTHERS_MAX, is a standing load and no correction. Of the
# 27 forum QuadPlane logs with such data 140119_0 (centre of gravity over the rear motor) held it 24 s, no other over 2.7 s.
# Critical only when the craft did not gain QHOVER_MIN_HEIGHT_M meanwhile: 140119_0 never left the ground, 89325_0 (6 s) climbed 8 m.
LIFT_MAX_SLACK, LIFT_OTHERS_MAX, LIFT_ALONE_S = 0.02, 0.75, 5.0
# One at its maximum for more than SATURATION_WARN_FRACTION of a steady hover has no headroom, whatever the others do. Of the 54
# forum QuadPlane logs with such a hover three pass (136346_0 0.70, 91975_0 0.49, 102519_3 0.30), each said to lack lift; next are the
# unbalanced 140119_0 at 0.18 and 144992_0 at 0.10. Design choice: an average output over LIFT_TURNING is a running hover.
LIFT_TURNING = 0.2
# Past this lean it has already fallen, and the outputs only fight the ground (145153_0, on its back); design choice.
LIFT_LEAN_DEG = 60.0
# A quad's two motors of one spin direction (a diagonal) at Q_M_SPIN_MAX/MOT_SPIN_MAX less DIAGONAL_SLACK, both others at most
# DIAGONAL_OTHERS_MAX: only a yaw demand does that, and seconds of it is a torque the craft cannot hold. Design choice, from 376
# forum logs: a tailsitter blamed on its airframe holds it for 60 s in 7 runs; the longest anywhere else is 1.7 s.
DIAGONAL_SLACK, DIAGONAL_OTHERS_MAX, DIAGONAL_S = 0.03, 0.80, 5.0
# A craft that does turn at this rate has the diagonal pair at work by design. The rate asked for (RATE.YDes) grows with the
# heading error, so it is high just when the craft cannot turn.
DIAGONAL_YAW_DPS = 20.0


def _hover_mask(log: FlightLog, t: np.ndarray) -> np.ndarray | None:
    """At which of ``t`` a copter is off the ground and neither climbing nor sinking (None without the data for it)."""
    tb, alt = log.series("BARO", "Alt", 0 if 0 in log.instances("BARO") else None)
    tc, climb = log.series("CTUN", "CRt")
    flying, armed = log.flying_mask(t), log.armed_intervals()
    if t.size == 0 or tb.size == 0 or tc.size == 0 or flying is None or not armed:
        return None
    up: np.ndarray = np.interp(t, tb, alt) - np.interp(armed[0][0], tb, alt) > 1.5
    return flying & up & (np.abs(np.interp(t, tc, climb)) < 0.5)


def _thrust_share(out: np.ndarray, spin_min: float, spin_max: float, expo: float) -> np.ndarray:
    """Share of their full thrust the motors give together: the inverse of the firmware's thrust curve (thrust_to_actuator)."""
    x = np.clip((out - spin_min) / (spin_max - spin_min), 0.0, 1.0)
    share: np.ndarray = ((1.0 - expo) * x + expo * x * x).mean(axis=0)
    return share


def hover_thrust(log: FlightLog) -> tuple[float, float, float, float] | None:
    """(share of their full thrust the motors give, first time, last time) in a copter's level hover, from RCOU, and the share
    of its flight with a motor at its maximum.

    The inverse of the firmware's own thrust curve (thrust_to_actuator). CTUN.ThO is taken before the firmware raises it for a
    battery below MOT_BAT_VOLT_MAX and for thin air, so it reads low by as much; the outputs carry both.
    """
    from .thrust_loss import on_motor_range, pwm_range

    params = log.params
    channels, configured = MotorsCheck._motor_channels(log)
    if (
        log.meta.vehicle_kind != "copter"
        or not configured
        or params.get("FRAME_CLASS") in VANE_FRAME_CLASSES
        or not {"MOT_SPIN_MIN", "MOT_SPIN_MAX", "MOT_THST_EXPO"} <= set(params)
        or not set(channels) <= set(log.fields("RCOU"))
    ):
        return None
    t, pwm = log.series_many("RCOU", channels)
    hover = _hover_mask(log, t)
    ta, lean = log.series_many("ATT", ["Roll", "Pitch"])
    if hover is None or ta.size == 0:
        return None
    roll, pitch = (np.interp(t, ta, a) for a in lean)
    lean_deg = np.hypot(roll, pitch)
    hover &= lean_deg < HOVER_LEAN_DEG
    low, high = pwm_range(log)
    out = np.array(
        [(on_motor_range(log, c, p) - low) / (high - low) for c, p in zip(channels, pwm, strict=True)]
    )
    spin_min, spin_max, expo = (params[f"MOT_{k}"] for k in ("SPIN_MIN", "SPIN_MAX", "THST_EXPO"))
    if not spin_min < spin_max:
        return None
    thrust = _thrust_share(out, spin_min, spin_max, expo)
    hover &= thrust > 0.05  # the motors of a craft that touched down idle
    if np.count_nonzero(hover) < HOVER_MIN_SAMPLES:
        return None
    flying = log.flying_mask(t)
    carried = (thrust > 0.05) & (lean_deg < LIFT_LEAN_DEG)
    if flying is not None:
        carried &= flying
    at_max = float(np.mean((out >= spin_max - LIFT_MAX_SLACK).max(axis=0)[carried]))
    return float(np.median(thrust[hover])), float(t[hover][0]), float(t[hover][-1]), at_max


def _underpowered_finding(log: FlightLog) -> Finding | None:
    """A hover above the range ArduPilot calls usual (0.2-0.6 of full thrust), measured: little thrust headroom.

    MOT_THST_HOVER alone says nothing here: a short flight leaves it at its default, and it keeps what an earlier build taught it.
    """
    outputs = hover_thrust(log)
    hover = outputs[:3] if outputs else measured_hover(log)
    if hover is None:
        return None
    level, start, end = hover
    if level < (HOVER_USUAL_MAX if outputs else HOVER_UNDERPOWERED):
        enough = CLOSE_HEADROOM_SHARE if level >= CLOSE_HEADROOM_HOVER else LITTLE_HEADROOM_SHARE
        if outputs is None or level < LITTLE_HEADROOM_HOVER or outputs[3] < enough:
            return None
        return make_finding(
            "motors",
            Severity.WARN,
            f"{LITTLE_HEADROOM_TITLE} {level * 100:.0f}% of its thrust and reaches a motor's maximum",
            f"In level hover the copter needs {level * 100:.0f}% of the thrust its motors can give (median of all motor outputs, "
            "RCOU, through MOT_SPIN_MIN, MOT_SPIN_MAX and MOT_THST_EXPO), a thrust-to-weight ratio of "
            f"{1 / level:.1f}, and for {outputs[3] * 100:.{1 if outputs[3] < 0.05 else 0}f}% of the flight at least one motor was at its maximum. A motor "
            "there has nothing left for a climb, a gust or an attitude correction, so the copter overshoots or sinks.",
            recommendation="Reduce the weight or fit more thrust (props, motors, battery cell count) until it hovers at half of "
            "its thrust or less. When it is always the same motor, check that one and the balance of the craft first.",
            time_start_s=start,
            time_end_s=end,
            message_types=["RCOU", "BARO", "CTUN", "ATT"],
            samples={"hover_throttle": round(level, 2), "at_max_share": round(outputs[3], 3)},
        )
    param = log.params.get("MOT_THST_HOVER")
    asked = measured_hover(log)
    raised = outputs and asked is not None and asked[0] < HOVER_UNDERPOWERED
    return make_finding(
        "motors",
        Severity.WARN,
        f"{UNDERPOWERED_TITLE} {level * 100:.0f}% " + ("of its thrust" if outputs else "throttle"),
        f"In level hover the copter needs {level * 100:.0f}% of the thrust its motors can give ("
        + (
            "median of all motor outputs, RCOU, through MOT_SPIN_MIN, MOT_SPIN_MAX and MOT_THST_EXPO"
            if outputs
            else "median CTUN.ThO"
        )
        + "); ArduPilot gives 0.2-0.6 as the usual range. "
        f"That leaves only {(1 - level) * 100:.0f}% for climbing, wind and attitude corrections, so the motors reach their "
        "maximum in ordinary manoeuvres: the copter is too heavy for them, or a low battery or thin air leaves them too little. That can trip the firmware's thrust-loss check and "
        "leave it short of authority to hold attitude."
        + (
            f" CTUN.ThO reads {asked[0]:.2f}"
            + (f" and MOT_THST_HOVER {param:.2f}" if param is not None and param < HOVER_UNDERPOWERED else "")
            + ": the firmware takes both before it raises the outputs for a battery below MOT_BAT_VOLT_MAX and for thin air."
            if raised and asked
            else f" MOT_THST_HOVER says {param:.2f}, but it is learned slowly and only in flight."
            if param is not None and param < HOVER_UNDERPOWERED
            else ""
        ),
        recommendation="Reduce the weight or fit more thrust (props, motors, battery cell count) until it "
        "hovers at 0.6 or less.",
        time_start_s=start,
        time_end_s=end,
        message_types=["RCOU", "CTUN", "BARO", "ATT"] if outputs else ["CTUN", "BARO"],
        samples={
            "hover_throttle": round(level, 2),
            "threshold": HOVER_USUAL_MAX if outputs else HOVER_UNDERPOWERED,
        },
    )


def _lift_outputs(log: FlightLog) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]] | None:
    """(times, output share per lift motor, slow and level in a VTOL mode?, {channel: motor number}) of a QuadPlane."""
    from .thrust_loss import on_motor_range, pwm_range

    params = log.params
    if not params.get("Q_ENABLE"):
        return None
    low, high = pwm_range(log)
    functions = (
        MOTOR_FUNCTIONS - {TRI_SERVO_FUNCTION}
        if params.get("Q_FRAME_CLASS") == FRAME_TRI
        else MOTOR_FUNCTIONS
    )
    motors = {
        f"C{n}": int(f)
        for n in range(1, RCOU_MAX_CHANNEL + 1)
        if (f := log.param(f"SERVO{n}_FUNCTION", f"RC{n}_FUNCTION")) in functions
        and f"C{n}" in log.fields("RCOU")
    }
    if len(motors) < 3:
        return None
    t, pwm = log.series_many("RCOU", list(motors))
    armed = log.armed_mask(t)
    if armed is None or not t.size:
        return None
    vtol = _slow_vtol(log, t)
    ta, angles = log.series_many("ATT", ["Roll", "Pitch"])
    if ta.size:
        roll, pitch = (np.interp(t, ta, np.radians(a)) for a in angles)
        vtol = vtol & (np.cos(roll) * np.cos(pitch) >= np.cos(np.radians(LIFT_LEAN_DEG)))
    # k_motor1 = 33, k_motor9 = 82
    numbers = {c: f - 32 if f < 82 else f - 73 for c, f in motors.items()}
    level = np.array([on_motor_range(log, c, p) for c, p in zip(motors, pwm, strict=True)])
    return t, (level - low) / (high - low), armed & vtol, numbers


def _lift_headroom_finding(log: FlightLog) -> Finding | None:
    """QuadPlane: a lift motor at its maximum for much of a steady hover."""
    lift = _lift_outputs(log)
    if lift is None or not log.has("QTUN"):
        return None
    t, level, vtol, motors = lift
    tq, climb = log.series("QTUN", "CRt")
    flying = log.flying_mask(t)
    if flying is None or not tq.size:
        return None
    steady = flying & vtol & (np.abs(np.interp(t, tq, climb)) < 0.5) & (level.mean(axis=0) > LIFT_TURNING)
    if np.count_nonzero(steady) < HOVER_MIN_SAMPLES:
        return None
    share = (level[:, steady] >= log.params.get("Q_M_SPIN_MAX", 0.95) - LIFT_MAX_SLACK).mean(axis=1)
    i = int(np.argmax(share))
    if share[i] <= SATURATION_WARN_FRACTION:
        return None
    at_top = np.flatnonzero(share > SATURATION_WARN_FRACTION)
    rest = np.delete(level, at_top, 0)
    others = float(rest[:, steady].mean()) if rest.size else 1.0
    named = [list(motors.items())[k] for k in at_top]
    s, (outputs, numbers) = (
        "s" if len(named) > 1 else "",
        (" and ".join(map(str, x)) for x in zip(*named, strict=True)),
    )
    return make_finding(
        "motors",
        Severity.WARN,
        f"{NO_HEADROOM_TITLE}: lift motor{s} {numbers} at {'their' if s else 'its'} maximum {share[i] * 100:.0f}% of the time",
        f"While the QuadPlane hovered (a VTOL mode, under {QHOVER_MAX_SPEED_MS:.0f} m/s over the ground, not climbing or "
        f"sinking) lift motor{s} {numbers} (output{s} {outputs}) reached the maximum, for up to {share[i] * 100:.0f}% of the time"
        + (f", and the other lift motors averaged {others * 100:.0f}% of their range" if rest.size else "")
        + " (RCOU). A motor at its maximum cannot answer a gust, a yaw command or a climb, so that corner drops or the height is "
        "lost. "
        + (
            "The aircraft is too heavy for its lift motors, or it is out of balance and this side carries more than its share, or "
            "these motors give less than they should."
            if s
            else "The aircraft is too heavy for its lift motors, or it is out of balance and this corner carries more than its "
            "share, or this motor gives less than the others."
        ),
        recommendation=(
            f"Weigh the aircraft on its lift motors and move the balance away from motor{s} {numbers}. If the others also run "
            "above 60%, reduce the weight or fit more lift (props, motors, battery cell count). "
            if rest.size
            else "Reduce the weight or fit more lift (props, motors, battery cell count). "
        )
        + f"Check the propeller{s}, ESC{s} and supply wires of motor{s} {numbers}.",
        time_start_s=float(t[steady][0]),
        time_end_s=float(t[steady][-1]),
        message_types=["RCOU", "QTUN"],
        samples={
            "motor": float(list(motors.values())[i]),
            "frac_at_max": round(float(share[i]), 2),
            "others_level": round(others, 2),
            "threshold": SATURATION_WARN_FRACTION,
        },
    )


def _lift_little_headroom_finding(log: FlightLog) -> Finding | None:
    """QuadPlane without tilting motors: the copter's LITTLE_HEADROOM and CLOSE_HEADROOM limits on its lift motors."""
    lift = _lift_outputs(log)
    names = ("Q_M_SPIN_MIN", "Q_M_SPIN_MAX", "Q_M_THST_EXPO")
    if lift is None or log.params.get("Q_TILT_MASK") or not log.has("QTUN") or not log.has("BARO"):
        return None
    if not set(names) <= set(log.params):
        return None
    spin_min, spin_max, expo = (log.params[k] for k in names)
    if not spin_min < spin_max:
        return None
    t, out, vtol, _ = lift
    tq, climb = log.series("QTUN", "CRt")
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    ta, lean = log.series_many("ATT", ["Roll", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or not (tq.size and tb.size and ta.size):
        return None
    thrust = _thrust_share(out, spin_min, spin_max, expo)
    carried = flying & vtol & (thrust > 0.05)
    hover = (
        carried
        & (np.interp(t, tb, alt) > QHOVER_MIN_HEIGHT_M)
        & (np.abs(np.interp(t, tq, climb)) < 0.5)
        & (np.hypot(np.interp(t, ta, lean[0]), np.interp(t, ta, lean[1])) < HOVER_LEAN_DEG)
    )
    if np.count_nonzero(hover) < HOVER_MIN_SAMPLES:
        return None
    level = float(np.median(thrust[hover]))
    at_max = float(np.mean((out >= spin_max - LIFT_MAX_SLACK).max(axis=0)[carried]))
    enough = CLOSE_HEADROOM_SHARE if level >= CLOSE_HEADROOM_HOVER else LITTLE_HEADROOM_SHARE
    if level < LITTLE_HEADROOM_HOVER or at_max < enough:
        return None
    return make_finding(
        "motors",
        Severity.WARN,
        f"{LITTLE_HEADROOM_TITLE} {level * 100:.0f}% of its lift motors' thrust and reaches a motor's maximum",
        f"In level hover the QuadPlane needs {level * 100:.0f}% of the thrust its lift motors can give (median of their outputs, "
        f"RCOU, through Q_M_SPIN_MIN, Q_M_SPIN_MAX and Q_M_THST_EXPO), a thrust-to-weight ratio of {1 / level:.1f}, and for "
        f"{at_max * 100:.{1 if at_max < 0.05 else 0}f}% of the time in hover at least one lift motor was at its maximum. A motor there has nothing left for "
        "a climb, a gust or a yaw command, so the aircraft sinks or leans when it is asked for one.",
        recommendation="Reduce the weight or fit more lift (props, motors, battery cell count) until it hovers at half of its lift "
        "motors' thrust or less, and yaw and climb gently until then. When it is always the same motor, check that one and the "
        "balance of the aircraft first.",
        time_start_s=float(t[hover][0]),
        time_end_s=float(t[hover][-1]),
        message_types=["RCOU", "QTUN", "BARO", "ATT"],
        samples={"hover_throttle": round(level, 2), "at_max_share": round(at_max, 3)},
    )


def _lift_motor_at_maximum_finding(log: FlightLog) -> Finding | None:
    """QuadPlane: one lift motor held at its maximum in a VTOL mode while the others have plenty left."""
    lift = _lift_outputs(log)
    if lift is None:
        return None
    t, level, vtol, motors = lift
    top = log.params.get("Q_M_SPIN_MAX", 0.95) - LIFT_MAX_SLACK
    worst: tuple[float, float, float, int] | None = None
    for i in range(len(motors)):
        alone = vtol & (level[i] >= top) & (np.delete(level, i, 0).max(axis=0) < LIFT_OTHERS_MAX)
        for run in intervals_above(t, alone.astype(float), 0.5):
            a, b = run.start_s, run.end_s
            if b - a >= LIFT_ALONE_S and (worst is None or b - a > worst[1] - worst[0]):
                others = float(np.delete(level, i, 0)[:, (t >= a) & (t <= b)].mean())
                worst = (a, b, others, i)
    if worst is None:
        return None
    a, b, others, i = worst
    height = height_over_takeoff(log, np.array([a, b]))
    rise = float(height[1] - height[0]) if height is not None else 0.0
    climbed = rise >= QHOVER_MIN_HEIGHT_M
    channel, number = list(motors.items())[i]
    return make_finding(
        "motors",
        Severity.WARN if climbed else Severity.CRITICAL,
        f"Lift motor {number} held at its maximum while the others had power left",
        f"For {b - a:.0f} s in a VTOL mode, not moving fast, motor {number} (output {channel}) ran at its maximum while "
        f"the other lift motors averaged {others * 100:.0f}% of their range. The controller asks that corner for all it "
        "has, so it carries more than its share or gives less thrust than the others. "
        + (
            f"The aircraft still climbed {rise:.0f} m in that time, so this alone did not bring it down, but that corner "
            "had nothing left for a correction."
            if climbed
            else "It has nothing left to lift or to level the aircraft with, which keeps it from taking off or lets it "
            "drop on that side."
        ),
        recommendation=f"Weigh the aircraft on its lift motors: the centre of gravity has to sit where their thrust "
        f"balances, so move weight away from motor {number} (or move the motors). Then check that motor's propeller, "
        "direction, tilt angle and ESC.",
        time_start_s=a,
        time_end_s=b,
        message_types=["RCOU"],
        samples={"at_max_s": round(b - a, 1), "others_level": round(others, 2)},
    )


def _diagonal_at_maximum_finding(log: FlightLog) -> Finding | None:
    """Quad (copter, QuadPlane or tailsitter): both motors of one spin direction at maximum while the others have power left."""
    from .thrust_loss import (
        SPIN_MAX_DEFAULT,
        frame_geometry,
        motor_channel,
        motor_prefix,
        on_motor_range,
        opposite_side,
        pwm_range,
    )

    geo = frame_geometry(log)
    if geo is None or len(geo) != 4 or not yaws_by_torque(log):
        return None
    chans = [motor_channel(log, k + 1) for k in range(4)]
    if not set(chans) <= set(log.fields("RCOU")):
        return None
    t, pwm = log.series_many("RCOU", chans)
    flying = log.flying_mask(t)
    low, high = pwm_range(log)
    level = np.array(
        [(on_motor_range(log, c, p) - low) / (high - low) for c, p in zip(chans, pwm, strict=True)]
    )
    top = log.params.get(motor_prefix(log) + "SPIN_MAX", SPIN_MAX_DEFAULT) - DIAGONAL_SLACK
    found: tuple[list[Interval], list[int], list[int]] | None = None
    for k in range(4):
        pair = sorted({k, *opposite_side(geo, k)})
        rest = [j for j in range(4) if j not in pair]
        if pair[0] != k or len(pair) != 2:
            continue
        held = (level[pair].min(axis=0) >= top) & (level[rest].max(axis=0) <= DIAGONAL_OTHERS_MAX)
        if flying is not None:
            held &= flying
        turns, rate = log.series("RATE", "Y")
        if turns.size:
            held &= np.abs(np.interp(t, turns, rate)) < DIAGONAL_YAW_DPS
        runs = intervals_above(t, held.astype(float), 0.5, DIAGONAL_S)
        if runs and (found is None or runs[0].start_s < found[0][0].start_s):
            found = runs, pair, rest
    if found is None:
        return None
    runs, pair, rest = found
    total = sum(r.duration_s for r in runs)
    inside = np.any([(t >= r.start_s) & (t <= r.end_s) for r in runs], axis=0)
    others = float(level[rest][:, inside].mean())
    names, other_names = (" and ".join(str(j + 1) for j in g) for g in (pair, rest))
    return make_finding(
        "motors",
        Severity.WARN,
        f"Motors {names} (one spin direction) held at maximum output",
        f"For {total:.0f} s in flight, in {len(runs)} stretch(es) of at least {DIAGONAL_S:.0f} s, motors {names} both ran at "
        f"their maximum while motors {other_names} averaged {others * 100:.0f}% of the range (RCOU). The two sit on one diagonal "
        "and turn the same way, so this lifts no side: it is a yaw correction, at its limit. Something turns the craft about its "
        "thrust axis all the time: a twisted motor mount, wing or arm, motors that are not parallel, or a propeller or motor of "
        "the other pair that makes more torque. Meanwhile the craft has no yaw control left in that direction, and roll and "
        "pitch corrections can only come from lowering a motor.",
        recommendation="Check that all four motors point exactly the same way and that wing, fins and arms are straight, then "
        "compare the propellers and motors of the two pairs. Balance it until the four outputs are close in steady flight.",
        time_start_s=runs[0].start_s,
        time_end_s=runs[-1].end_s,
        message_types=["RCOU"],
        samples={
            "at_max_s": round(total, 1),
            "stretches": float(len(runs)),
            "others_level": round(others, 2),
        },
    )


def _quadplane_hover_finding(log: FlightLog) -> Finding | None:
    """QuadPlane: the lift motors have little thrust left in a steady hover."""
    if not log.params.get("Q_ENABLE") or not (log.has("QTUN") and log.has("BARO") and log.has("GPS")):
        return None
    out_field = "ThO" if "ThO" in log.fields("QTUN") else "ThrOut"  # ThrOut before 4.0
    t, (out, climb) = log.series_many("QTUN", [out_field, "CRt"])
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    flying = log.flying_mask(t)
    if not t.size or not tb.size or not tg.size or flying is None:
        return None
    if np.nanmax(out) > 2:
        return None  # 0-1000 in early 3.x
    hover = (
        flying
        & log.mode_mask(t, PLANE_Q_MODES)
        & (np.interp(t, tb, alt) > QHOVER_MIN_HEIGHT_M)
        & (np.interp(t, tg, speed) < QHOVER_MAX_SPEED_MS)
        & (np.abs(climb) < 0.5)
        & (out > 0.02)
    )
    if np.count_nonzero(hover) < HOVER_MIN_SAMPLES:
        return None
    level = float(np.median(out[hover]))
    if level < HOVER_UNDERPOWERED:
        return None
    return make_finding(
        "motors",
        Severity.WARN,
        f"{UNDERPOWERED_TITLE} {level * 100:.0f}% throttle",
        f"The QuadPlane's lift motors ran at {level * 100:.0f}% (median QTUN.{out_field}) while it hovered: a VTOL mode, "
        f"under {QHOVER_MAX_SPEED_MS:.0f} m/s over the ground, not climbing or sinking. ArduPilot gives 20-60% as the usual "
        f"range. That leaves {(1 - level) * 100:.0f}% for climbing, wind and attitude corrections, so a motor reaches its "
        "maximum in ordinary manoeuvres and the attitude or the height is lost with it.",
        recommendation="Reduce the weight or fit more lift (larger or better matched props, motors, battery cell count) until "
        "it hovers at 60% or less, and keep hovers short and out of the wind until then.",
        time_start_s=float(t[hover][0]),
        time_end_s=float(t[hover][-1]),
        message_types=["QTUN", "BARO", "GPS"],
        samples={"hover_throttle": round(level, 2), "threshold": HOVER_UNDERPOWERED},
    )


def _esc_range_finding(log: FlightLog, channels: list[str]) -> Finding | None:
    """Copter: the motors stood still until far into their output range, so the ESCs never learned it."""
    from .thrust_loss import on_motor_range, pwm_range

    if log.meta.vehicle_kind != "copter" or log.params.get("MOT_PWM_TYPE", 0) not in ESC_ANALOG_TYPES:
        return None
    if not set(channels) <= set(log.fields("RCOU")):
        return None
    inst = min(log.instances("VIBE"), default=None)
    t, vibe = log.series_many("VIBE", ["VibeX", "VibeY", "VibeZ"], inst)
    to, pwm = log.series_many("RCOU", channels)
    if t.size < 10 or to.size < 10:
        return None
    low, high = pwm_range(log)
    pwm = [on_motor_range(log, c, p) for c, p in zip(channels, pwm, strict=True)]
    lowest = (np.min(pwm, axis=0) - low) / (high - low)
    out = np.interp(t, to, lowest)
    shake = np.max(vibe, axis=0)
    off = shake[out <= 0.005]
    if off.size < 5 or not 0 < (rest := float(np.median(off))) < ESC_REST_VIBE:
        return None
    asleep_at: list[tuple[float, float, float]] = []
    for start, end in log.armed_intervals():
        driven = np.flatnonzero((t >= start) & (t <= end) & (out > 0.02))
        moving = driven[shake[driven] > 1.5 * rest + 0.01]
        if not moving.size:
            continue
        quiet = driven[driven < moving[0]]
        # Two samples past the limit, so one late vibration sample does not count.
        if quiet.size < 2 or t[quiet[-1]] - t[quiet[0]] < ESC_ASLEEP_S or out[quiet[-2]] < ESC_ASLEEP_OUT:
            continue
        after = (t > t[quiet[-1]]) & (t <= t[quiet[-1]] + ESC_WAKE_S)
        if shake[after].size and shake[after].max() > 10 * rest:
            asleep_at.append((float(t[quiet[0]]), float(t[quiet[-1]]), float(out[quiet[-1]])))
    if not asleep_at:
        return None
    first, last, share = asleep_at[0]
    often = f" It did so at {len(asleep_at)} takeoffs in this log." if len(asleep_at) > 1 else ""
    return make_finding(
        "motors",
        Severity.WARN,
        f"Motors stand still up to {share * 100:.0f}% output: ESC range not calibrated",
        f"From t={first:.1f}s the autopilot drove every motor, and by t={last:.1f}s the lowest output had reached "
        f"{low + share * (high - low):.0f} us, {share * 100:.0f}% of the range ({low:.0f}-{high:.0f} us). Until then the "
        f"vibration stayed at its level with the motors off (VIBE {rest:.2f} m/s/s), so not one of them turned; then they "
        f"all started at once.{often} The ESCs were never taught this output range. The copter jumps off the ground when "
        "they start, and in flight the controller has only the upper part of the range to work with.",
        recommendation="Take the propellers off and run the ESC calibration (ESC_CALIBRATION, or the all-at-once method). Then "
        "find the output at which the motors start with the motor test and set MOT_SPIN_ARM 0.02 above it and MOT_SPIN_MIN at least 0.03 above that.",
        time_start_s=first,
        time_end_s=last,
        message_types=["RCOU", "VIBE"],
        samples={
            "start_output": round(share, 2),
            "start_us": round(low + share * (high - low)),
            "rest_vibe": round(rest, 3),
        },
    )


def _zero_throttle_climb_finding(log: FlightLog) -> Finding | None:
    """Copter: the autopilot had closed the throttle and the copter went on climbing."""
    if log.meta.vehicle_kind != "copter" or not (log.has("CTUN") and log.has("BARO")):
        return None
    t, out = log.series("CTUN", "ThO")
    tb, alt = log.series("BARO", "Alt", 0 if 0 in log.instances("BARO") else None)
    tc, climb = log.series("CTUN", "CRt")
    flying = log.flying_mask(t)
    if not t.size or not tb.size or not tc.size or flying is None:
        return None
    climb = np.interp(t, tc, climb)
    closed = flying & (out < ZERO_THROTTLE) & (climb > ZERO_CLIMB_MS)
    for run in intervals_above(t, closed.astype(float), 0.5, ZERO_CLIMB_S):
        a, b = float(run.start_s), float(run.end_s)
        speed = float(np.interp(a, t, climb))
        th, height = log.series("CTUN", "Alt")
        rises = [np.interp(b, x, h) - np.interp(a, x, h) for x, h in ((tb, alt), (th, height)) if x.size]
        gained = float(min(rises))
        tg, ground_speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
        if tg.size:
            speed = float(np.hypot(speed, np.interp(a, tg, ground_speed)))
        coast = speed**2 / (2 * 9.80665)
        if gained < coast + ZERO_CLIMB_M:
            continue
        still = t[(t < a) & (climb <= 0)]
        began = float(still[-1]) if still.size else a
        spin_min = log.params.get("MOT_SPIN_MIN")
        return make_finding(
            "motors",
            Severity.CRITICAL,
            ZERO_CLIMB_TITLE,
            f"From t={a:.1f}s the throttle output was at zero (CTUN.ThO) for {b - a:.1f} s and the copter still climbed "
            f"{gained:.0f} m, starting at {speed:.1f} m/s. Without thrust it would have risen {coast:.1f} m at most. "
            "The motors never go below MOT_SPIN_MIN in flight"
            + (f" ({spin_min:.2f} here)" if spin_min is not None else "")
            + ", and roll and pitch corrections add to it: at that moment they carried more than this copter "
            "weighs, so a closed throttle did not bring it down.",
            recommendation="Lower MOT_SPIN_MIN as far as the motors still turn reliably, and lower the roll and pitch rate "
            "gains if their output oscillates. If that is not enough, add weight or fit smaller props or a battery with fewer "
            "cells.",
            time_start_s=began,
            time_end_s=b,
            message_types=["CTUN", "BARO"],
            samples={"closed_s": round(b - a, 1), "climbed_m": round(gained, 1), "coast_m": round(coast, 1)},
        )
    return None


def measured_hover(log: FlightLog) -> tuple[float, float, float] | None:
    """(median CTUN.ThO, first time, last time) of a copter's level hover off the ground, None without enough of it."""
    if log.meta.vehicle_kind != "copter":
        return None
    t, out = log.series("CTUN", "ThO")
    hover = _hover_mask(log, t)
    if hover is None:
        return None
    hover &= out > 0.02
    if np.count_nonzero(hover) < HOVER_MIN_SAMPLES:
        return None
    return float(np.median(out[hover])), float(t[hover][0]), float(t[hover][-1])


# The initial setup sets PSC_ACCZ_P to MOT_THST_HOVER and PSC_ACCZ_I to twice that (setting-up-for-tuning). Design choice: named from
# one and a half times on.
VERTICAL_GAIN_OVER = 1.5


def _overpowered_finding(log: FlightLog) -> Finding | None:
    """Copter: it hovers on less throttle than the firmware can take as its hover throttle."""
    hover = measured_hover(log)
    if hover is None or hover[0] > OVERPOWERED_HOVER:
        return None
    level, start, end = hover
    p_name, i_name, unit = vertical_gains(log)
    learned = max(level, THST_HOVER_MIN)  # what MOT_THST_HOVER can be, and the setup copies that
    gain, start_p, start_i = log.params.get(p_name, 0.0), learned * unit, 2 * learned * unit
    vertical = (
        f" {p_name} is {gain:g}, {gain / start_p:.1f} times what the initial setup gives it (MOT_THST_HOVER, {learned:.3g} at this hover throttle)."
        if gain >= VERTICAL_GAIN_OVER * start_p
        else ""
    )
    return make_finding(
        "motors",
        Severity.WARN,
        f"Overpowered: hovers at {level * 100:.0f}% throttle",
        f"The copter hovers at {level * 100:.0f}% throttle (median CTUN.ThO). The firmware takes no hover throttle below "
        f"{THST_HOVER_MIN * 100:.1f}% (MOT_THST_HOVER), so in every altitude-holding mode it starts from too much thrust "
        "and may climb away until its integrator has caught up. With so much thrust per output step the default rate and "
        "vertical gains are also too high, and MOT_SPIN_MIN may leave too little room to descend."
        + (
            f" The motors themselves give {outputs[0] * 100:.0f}% of their full thrust there (RCOU): the firmware raises what CTUN.ThO "
            "asks for by what it takes the battery and the air density to cost."
            if (outputs := hover_thrust(log)) and outputs[0] >= HOVER_TWO_NUMBERS * level
            else ""
        )
        + vertical,
        recommendation="Add weight or fit smaller props or a battery with fewer cells. Otherwise lower MOT_SPIN_MIN as "
        f"far as the motors still turn reliably, and lower {log.param_name('ATC_RAT_RLL_P')} and {log.param_name('ATC_RAT_PIT_P')} with their I and D, "
        f"and {p_name} to about {start_p:.2g} and {i_name} to about {start_i:.2g} (once and twice MOT_THST_HOVER), before the "
        "first AltHold.",
        time_start_s=start,
        time_end_s=end,
        message_types=["CTUN", "BARO"],
        samples={"hover_throttle": round(level, 3), "threshold": OVERPOWERED_HOVER},
    )
