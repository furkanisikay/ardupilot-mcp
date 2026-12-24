# SPDX-License-Identifier: AGPL-3.0-only
"""Configuration safety check.

Inspects ``log.params`` (the parameter snapshot stored in the DataFlash log) for
risky configuration that materially weakens flight safety. This check reads only
parameters, so it always runs (``requires`` is empty) and guards each parameter
individually, contributing whatever subset is present and returning ``[]`` when
none of the watched parameters are configured dangerously.

Watched parameters:

* ``ARMING_CHECK`` — the pre-arm safety bitmask. *Exactly* ``0`` disables every
  pre-arm check, so a bad sensor, failed calibration or missing GPS will not stop
  the operator arming. Any non-zero value (including negative bitmasks such as
  ``-9``) leaves checks enabled and is *not* flagged.
* ``BATT_MONITOR`` — ``0`` means no battery monitor at all (no voltage/current
  sensing, hence no low-battery failsafe).
* ``FS_THR_ENABLE`` — ``0`` disables the RC/throttle failsafe (Copter/Heli only;
  ArduPlane uses ``THR_FAILSAFE`` instead); the vehicle will not act on RC loss.
"""

from __future__ import annotations

import re

import numpy as np

from ..ardupilot_meta import (
    ARM_DISARM_AUX,
    ARM_METHOD_AUXSWITCH,
    AUX_SWITCH_PWM_HIGH,
    AUX_SWITCH_PWM_LOW,
    DISARMING_AUX,
    RC_OPTIONS_ALLOW_SWITCH_REV,
    RC_PWM_INVALID_HIGH,
    RC_PWM_INVALID_LOW,
    RC_PWM_INVALID_LOW_BEFORE_4_3,
    stick_arm_switch,
)
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .events import ERR_FAILSAFE_RADIO, inflight_disarms
from .util import make_finding

# Exact "disabled" sentinels we flag. Any other value (incl. negative bitmasks)
# means the feature is configured/enabled and must NOT be flagged.
ARMING_CHECK_DISABLED = 0.0
# 4.7 replaced ARMING_CHECK by its inverse, ARMING_SKIPCHK: bits 1 to 20 (AP_Arming::Check, AP_Arming.h) are the checks to
# leave out, and an old ARMING_CHECK 0 is converted to -1, all of them (AP_Arming::init, AP_Arming.cpp).
ARMING_SKIPCHK_ALL = (1 << 21) - 2
BATT_MONITOR_NONE = 0.0
FS_THR_DISABLED = 0.0

# FS_THR_ENABLE is a Copter/Heli parameter (Copter firmware); ArduPlane uses a
# separate parameter, THR_FAILSAFE, so we only evaluate FS_THR_ENABLE there.
# https://autotest.ardupilot.org/Parameters/versioned/Copter/stable-4.5.7/apm.pdef.xml
FS_THR_VEHICLES = {"copter", "heli"}

# RCx_OPTION 208 is the flap input (RC_Channel::AUX_FUNC::FLAP). Design choice: a reversed flap
# input shows when the logged flap output (AETR.Flap) is at FLAP_OUT_PCT or more while that input
# sits in the lowest FLAP_LOW_SHARE of its range for FLAP_LOW_MIN_S armed. Benchmark log 141676_0
# (RC7 reversed, full flap at 999 us for 34 s armed) is the one of 5 logs with a flap input that
# shows it; the other 4 do not reverse the input.
FLAP_OPTION = 208
FLAP_OUT_PCT = 90.0
FLAP_LOW_SHARE = 0.1
FLAP_LOW_MIN_S = 2.0

# Design choice: an arm/disarm switch disarm in flight within this long after the radio failsafe
# cleared (ERR FAILSAFE_RADIO, ECode 0) came with the returning link. Real logs: the two such
# crashes disarmed 0.2 s and 4.4 s after the clear; of 24 other switch disarms in flight none
# came within 30 s of one.
RC_RETURN_DISARM_S = 10.0
# Design choice: RCIN is read for the switch position from just before a disarm to this long
# after it (RCIN is logged at its own rate, so the sample that shows the move can trail ARM).
SWITCH_READ_S = 0.5
# AP_Airspeed::update_calibration clamps the ratio that ARSPD_AUTOCAL finds to this range (Airspeed_Calibration.cpp).
ARSPD_RATIO_MIN, ARSPD_RATIO_MAX = 1.0, 4.0
# Where a plane's RTL heads. A rally point replaces home and RTL_ALTITUDE with its own altitude
# (AP_Rally::calc_best_rally_or_home_location); a QuadPlane that returns with Q_RTL_MODE 1-3 or QRTL ends at Q_RTL_ALT
# (ArduPlane/quadplane.cpp, mode_rtl.cpp, mode_qrtl.cpp). RALY.Flags: bit 2 = the altitude frame in bits 3-4 is valid,
# else it is ABOVE_HOME = 1 (AP_Rally.h RallyLocation). LOW_RETURN_M is the default of Q_RTL_ALT_MIN, the
# firmware's own floor for a return on the VTOL motors. Design choice: the finding needs a return in flight that came
# down LOW_RETURN_M or more. In the forum logs 136161_0 (rally point at 0 m) and 142285_0 (Q_RTL_ALT 0) do.
LOW_RETURN_M = 10.0
PLANE_RTL_MODES = {11, 21}  # RTL, QRTL
RALLY_FRAME_ABOVE_HOME = 1
M_PER_DEG = 111319.5
STICK_ARM_TITLE = "Arm/disarm switch on a stick channel"
# The flight-mode channel must carry no RCn_OPTION: AP_Arming::rc_arm_checks refuses it ("Mode channel and RC%d_OPTION
# conflict", from Copter 4.1). RC_Channel::read_6pos_switch (the mode) and read_aux (the option) debounce on one shared
# switch_state, so each sees the other's position as a change and neither may ever settle (RC_Channel.cpp, Copter-4.5.7).
MODE_CHANNEL_PARAMS = ("FLTMODE_CH", "MODE_CH")  # Copter and Plane; Rover
# RC_Channel::read_6pos_switch: the upper ends of the first five of the six mode positions.
MODE_SWITCH_PWM = (1231.0, 1361.0, 1491.0, 1621.0, 1750.0)
MODE_CHANNEL_TITLE = "Flight mode channel shared with another switch function"
# Settings the firmware's own arming checks refuse:
# AP_Arming::rc_arm_checks ("Duplicate Aux Switch Options"), AP_Arming_Copter::parameter_checks ("Check FS_THR_VALUE") and
# AP_Arming_Plane::quadplane_checks ("Q_ASSIST_SPEED is not set", tailsitters excepted), read in Copter-4.6.3.
RC_CHANNELS = 16  # NUM_RC_CHANNELS
UNCHECKED_OPTION = 256  # the scripting functions from here on are refused only since 4.6
INPUT_OPTIONS = range(
    201, 220
)  # roll to transmitter tuning: read through find_channel_for_option, the first channel
# Design choice: a stick channel calibrated over less than this, while the receiver sends at least twice as much. Three of 1061 forum
# logs have one (33064_0 and 145153_0: 1 and 2 us; 108252_0: 135 and 171 us); every other stick range is 400 us or more.
STICK_RANGE_US = 300.0
FS_THR_MARGIN_US = 10  # RCn_MIN of the throttle channel must be more than this above FS_THR_VALUE
FS_THR_LOWEST_US = (
    910  # under it, FS_THR_VALUE is too close to the 900 us a PPM encoder sends for a lost signal
)
# QSTABILIZE, QHOVER, QLOITER, QLAND, QRTL. AP_Arming::is_armed is true with ARMING_REQUIRE 0, but AP_Motors::armed is set only by
# AP_Arming_Plane::change_arm_state, on arming and disarming, and by the motor test; QuadPlane writes QTUN while it is (ArduPlane-3.8.3 to 4.6.3).
QUADPLANE_MODES = {17, 18, 19, 20, 21}
Q_FRAME_TAILSITTER = 10  # AP_Motors::MOTOR_FRAME_TAILSITTER
# AP_SerialManager.h: SerialProtocol_AlexMos 7, SerialProtocol_Gimbal 8. MNTx_TYPE (AP_Mount_Params.cpp, Copter-4.6.3): the drivers
# that look for a port with one of them (AP_Mount_Alexmos.cpp, AP_Mount_Backend_Serial.cpp), and 9, Scripting.
GIMBAL_PROTOCOLS = {7: "AlexMos", 8: "Gimbal"}
MOUNT_SERIAL_TYPES = {3: 7, 5: 8, 8: 8, 11: 8, 12: 8, 13: 8}
MOUNT_SCRIPTING, MOUNT_SCRIPTING_SINCE = 9, (4, 4)  # AP_Mount.h: not in 4.3.7, in 4.4.0
# The parameter tables that ArduPilot's own gimbal scripts add as they start (AP_Scripting/drivers/mount-*.lua, Copter-4.6.3).
MOUNT_SCRIPT_PARAMS = ("VIEP_", "DJIR_")
FULL_PARAM_SET = 400  # design choice: the smallest full set of the forum logs has over 400; a shorter one may have lost some
SCRIPT_OPTIONS = range(300, 308)  # RC_Channel.h: SCRIPTING_1 to SCRIPTING_8
RC_RETURN_DISARM_TITLE = "Arm/disarm switch disarmed the vehicle in flight as the RC link returned"


def _firmware_before(log: FlightLog, release: tuple[int, int]) -> bool:
    """Whether the log's firmware is known to be older than ``release``."""
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    return m is not None and (int(m[1]), int(m[2])) < release


def _pwm_invalid_low(log: FlightLog) -> float:
    """The lowest pulse the firmware still reads as a switch position: 900 us before 4.3."""
    return RC_PWM_INVALID_LOW_BEFORE_4_3 if _firmware_before(log, (4, 3)) else RC_PWM_INVALID_LOW


def _switch_at_disarm(
    log: FlightLog, switches: list[tuple[int, str, str]], t: float
) -> tuple[int, float] | None:
    """(channel, PWM) of the first disarming switch RCIN shows in its disarm position at ``t``."""
    for ch, _, pos in switches:
        ts, pwm = log.series("RCIN", f"C{ch}")
        near = pwm[(ts >= t - SWITCH_READ_S) & (ts <= t + SWITCH_READ_S)]
        near = near[(near > _pwm_invalid_low(log)) & (near < RC_PWM_INVALID_HIGH)]
        if int(log.params.get(f"RC{ch}_REVERSED", 0) or 0) and (
            int(log.params.get("RC_OPTIONS", 0) or 0) & RC_OPTIONS_ALLOW_SWITCH_REV
        ):
            pos = "low" if pos == "high" else "high"
        hit = near[near < AUX_SWITCH_PWM_LOW] if pos == "low" else near[near > AUX_SWITCH_PWM_HIGH]
        if hit.size:
            return ch, float(hit[0])
    return None


def _rally_altitude(log: FlightLog, t: float) -> float | None:
    """Altitude above home of the rally point an RTL at ``t`` flies to; None without one, or when it is not known."""
    if not log.has("RALY") or log.params.get("RALLY_INCL_HOME", 0):
        return None  # home may have been the nearer one
    points: dict[int, dict] = {}
    for r in log.get("RALY"):
        if float(r["timestamp"]) <= t:
            points[int(r["Seq"])] = r
            points = {k: v for k, v in points.items() if k < int(r["Tot"])}
    receiver = min(log.instances("GPS"), default=None)
    tg, (lat, lng) = log.series_many("GPS", ["Lat", "Lng"], receiver)
    i = int(np.searchsorted(tg, t, side="right")) - 1
    if not points or i < 0:
        return None

    def distance(p: dict) -> float:
        east = (p["Lng"] - lng[i]) * np.cos(np.radians(lat[i]))
        return float(np.hypot(p["Lat"] - lat[i], east)) * M_PER_DEG

    near = min(points.values(), key=distance)
    limit = log.params.get("RALLY_LIMIT_KM", 0.0)
    flags = int(near.get("Flags") or 0)
    frame = flags >> 3 & 3 if flags & 4 else RALLY_FRAME_ABOVE_HOME
    if (limit > 0 and distance(near) > limit * 1000.0) or frame != RALLY_FRAME_ABOVE_HOME:
        return None
    return float(near["Alt"])


def _armed_with_checks(log: FlightLog) -> bool:
    """An arming from 4.1 on with the check for this conflict on, not forced (ARM.ArmChecks: bit 0 all of them, up to 4.6; bit 6 RC)."""
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    return bool(m and (int(m[1]), int(m[2])) >= (4, 1)) and any(
        r.get("ArmState") == 1 and r.get("Forced") == 0 and int(r.get("ArmChecks") or 0) & 0b1000001
        for r in log.get("ARM")
    )


@register_check
class ConfigSafetyCheck(Check):
    id = "config"
    title = "Configuration safety"
    category = "config"
    requires: set[str] = set()  # reads params; always runs, guards each param inside run()
    description = (
        "Risky safety configuration in parameters (ARMING_CHECK or ARMING_SKIPCHK, BATT_MONITOR, FS_THR_ENABLE, an arm/disarm "
        "switch on a stick channel, a switch function on the flight mode channel, one function on two switches, a throttle failsafe level at the lowest stick, a QuadPlane without Q_ASSIST_SPEED or with lift motors that ARMING_REQUIRE 0 leaves off, an arm/disarm switch that disarmed in flight as the RC link returned, a reversed flap input, an RTL that comes home low, a gimbal or script switch "
        "that nothing in the firmware drives)."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._arming_check(log))
        findings.extend(self._batt_monitor(log))
        findings.extend(self._fs_thr_enable(log))
        findings.extend(self._stick_arm_switch(log))
        findings.extend(self._shared_mode_channel(log))
        findings.extend(self._duplicate_switches(log))
        findings.extend(self._gimbal(log))
        findings.extend(self._script_switches(log))
        findings.extend(self._throttle_failsafe_level(log))
        findings.extend(self._stick_range(log))
        findings.extend(self._assist_not_set(log))
        findings.extend(self._lift_motors_never_armed(log))
        findings.extend(self._disarm_as_rc_returned(log))
        findings.extend(self._reversed_flap_input(log))
        findings.extend(self._low_return(log))
        findings.extend(self._airspeed_calibration_at_limit(log))
        return findings

    def _airspeed_calibration_at_limit(self, log: FlightLog) -> list[Finding]:
        """Plane: ARSPD_AUTOCAL ran ARSPD_RATIO into the end of the range the firmware allows it."""
        if log.meta.vehicle_kind != "plane":
            return []
        for prefix in ("ARSPD", "ARSPD2"):
            ratio = log.params.get(f"{prefix}_RATIO")
            if (
                ratio is None
                or not log.params.get(f"{prefix}_TYPE")
                or not log.params.get(f"{prefix}_AUTOCAL")
                or ARSPD_RATIO_MIN < ratio < ARSPD_RATIO_MAX
            ):
                continue
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    f"Airspeed sensor calibration at its limit ({prefix}_RATIO {ratio:.0f})",
                    f"{prefix}_AUTOCAL is on and has moved {prefix}_RATIO to {ratio:.1f}. The firmware keeps the calibrated "
                    f"ratio between {ARSPD_RATIO_MIN:.0f} and {ARSPD_RATIO_MAX:.0f} (about 2 is usual), so the calibration "
                    "wanted to go further and did not find a ratio that fits: the pressure reading is wrong for another "
                    "reason. The airspeed is then wrong too, and with it stall protection, and the position while the "
                    "plane navigates without GPS.",
                    recommendation=f"Check the pitot tube, its hoses for leaks or a blockage, its place outside the propeller "
                    f"wash, and {prefix}_TYPE. Then set {prefix}_RATIO to 2, calibrate again in circles, and turn "
                    f"{prefix}_AUTOCAL off after the calibration flight.",
                    message_types=["PARM"],
                    samples={"ratio": round(float(ratio), 2)},
                )
            ]
        return []

    def _low_return(self, log: FlightLog) -> list[Finding]:
        """Plane: an RTL that headed for a rally point, or a Q_RTL_ALT, close to the ground."""
        if log.meta.vehicle_kind != "plane" or not log.has("BARO") or not log.has("MODE"):
            return []
        rtl_alt = log.param_name("RTL_ALTITUDE", "ALT_HOLD_RTL")  # renamed in Plane 4.5
        modes = log.get("MODE")
        tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
        flying = log.flying_mask(tb)
        for i, m in enumerate(modes):
            mode = m.get("ModeNum")
            if mode not in PLANE_RTL_MODES:
                continue
            t0 = float(m["timestamp"])
            t1 = float(modes[i + 1]["timestamp"]) if i + 1 < len(modes) else float(tb[-1])
            during = (tb >= t0) & (tb <= t1) & (flying if flying is not None else True)
            if not during.any() or np.max(alt[during]) - alt[during][-1] < LOW_RETURN_M:
                continue
            rally = _rally_altitude(log, t0)
            if rally is not None:
                height = rally
                title = f"RTL returned to a rally point {height:.0f} m above home"
                why = f"A rally point takes the place of home, with its own altitude instead of {rtl_alt} and Q_RTL_ALT"
                fix = (
                    "Give every rally point a safe altitude above home and send them again, or delete them so RTL uses "
                    "home (RALLY_INCL_HOME 1 lets home count as one)."
                )
            else:
                vtol = log.params.get("Q_ENABLE", 0) and (
                    mode == 21 or log.params.get("Q_RTL_MODE", 0) in (1, 2, 3)
                )
                q_alt = log.params.get("Q_RTL_ALT")
                if not vtol or q_alt is None:
                    continue
                height = q_alt
                title = f"RTL came down to Q_RTL_ALT, {height:.0f} m above home"
                why = (
                    f"On this QuadPlane (Q_RTL_MODE {log.params.get('Q_RTL_MODE', 0):.0f}) the return ends at Q_RTL_ALT, "
                    f"whatever {rtl_alt} says"
                )
                fix = f"Set Q_RTL_ALT (default 15 m) above every obstacle near home, or Q_RTL_MODE to 0 to circle at {rtl_alt}."
            if height >= LOW_RETURN_M:
                continue
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    title,
                    f"The {'QRTL' if mode == 21 else 'RTL'} at {t0:.1f} s brought the plane from "
                    f"{np.max(alt[during]):.0f} m down to {alt[during][-1]:.0f} m (BARO.Alt) before the mode ended. {why}, "
                    f"so it was heading for {height:.0f} m above home.",
                    recommendation=fix,
                    time_start_s=t0,
                    time_end_s=t1,
                    message_types=["MODE", "BARO", *(["RALY"] if rally is not None else ["PARM"])],
                    samples={
                        "return_height_m": round(height, 1),
                        "end_height_m": round(float(alt[during][-1]), 1),
                    },
                )
            ]
        return []

    def _reversed_flap_input(self, log: FlightLog) -> list[Finding]:
        """A reversed RC flap input that put the flaps fully out with its switch at the low end."""
        if not log.has("AETR") or not log.has("RCIN"):
            return []
        out: list[Finding] = []
        tf, flap = log.series("AETR", "Flap")
        for ch in range(1, 17):
            if log.params.get(f"RC{ch}_OPTION") != FLAP_OPTION or log.params.get(f"RC{ch}_REVERSED") != 1:
                continue
            lo, hi = log.params.get(f"RC{ch}_MIN"), log.params.get(f"RC{ch}_MAX")
            ti, pwm = log.series("RCIN", f"C{ch}")
            if lo is None or hi is None or hi <= lo or ti.size < 2 or tf.size < 2:
                continue
            armed = log.armed_mask(tf)
            low = np.interp(tf, ti, pwm) <= lo + FLAP_LOW_SHARE * (hi - lo)
            full = (flap >= FLAP_OUT_PCT) & low & (armed if armed is not None else True)
            dt = np.minimum(np.diff(tf, append=tf[-1]), 1.0)
            held = float(dt[full].sum())
            if held < FLAP_LOW_MIN_S:
                continue
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    f"Flap input RC{ch} is reversed: full flap at the switch's low end",
                    f"RC{ch} is the flap input (RC{ch}_OPTION {FLAP_OPTION}) and RC{ch}_REVERSED is 1. With the "
                    f"switch at the low end of its range the flaps were commanded fully out (AETR.Flap "
                    f"{FLAP_OUT_PCT:.0f}% or more) for {held:.1f} s while armed, so the flap direction was "
                    "turned around on the input. Anything that drops the input to its low end or ignores it "
                    "(an RC failsafe) then moves the flaps the opposite way to what the pilot expects.",
                    recommendation=(
                        f"Set RC{ch}_REVERSED to 0 and reverse the flap servo instead (SERVOn_REVERSED on the "
                        "flap output), then check the flap direction on the bench."
                    ),
                    time_start_s=float(tf[full][0]),
                    time_end_s=float(tf[full][-1]),
                    message_types=["AETR", "RCIN", "PARM"],
                    samples={"channel": ch, "full_flap_low_s": round(held, 1)},
                )
            )
        return out

    def _disarm_as_rc_returned(self, log: FlightLog) -> list[Finding]:
        """The arm/disarm switch disarmed the vehicle in flight just after the RC link came back."""
        switches = [
            (ch, *DISARMING_AUX[int(o)])
            for ch in range(1, 17)
            if (o := log.params.get(f"RC{ch}_OPTION")) is not None and int(o) in DISARMING_AUX
        ]
        if not switches:
            return []
        cleared = sorted(
            float(r["timestamp"])
            for r in log.get("ERR")
            if r.get("Subsys") == ERR_FAILSAFE_RADIO and r.get("ECode") == 0 and "timestamp" in r
        )
        for t, method in inflight_disarms(log):
            back = [c for c in cleared if t - RC_RETURN_DISARM_S <= c <= t]
            if method != ARM_METHOD_AUXSWITCH or not back:
                continue
            moved = _switch_at_disarm(log, switches, t)
            ch = moved[0] if moved else switches[0][0]
            named = ", ".join(f"RC{c}_OPTION {f}" for c, f, _ in switches if not moved or c == ch)
            pwm = f" RCIN shows RC{ch} at {moved[1]:.0f} us at that moment." if moved else ""
            return [
                make_finding(
                    self.id,
                    Severity.CRITICAL,
                    RC_RETURN_DISARM_TITLE,
                    f"The radio failsafe cleared at t={back[-1]:.1f}s and {t - back[-1]:.1f} s later the arm/disarm "
                    f"switch ({named}) disarmed the vehicle while it was still flying (ARM.Method AUXSWITCH), so the "
                    "motors stopped in the air. The failsafe had already ended; what brought the vehicle down was "
                    f"that switch channel reaching its disarm position right after the link came back.{pwm} Once "
                    "the link is back the autopilot acts on whatever the transmitter and receiver send on that "
                    "channel, so their behaviour across a dropout decides it.",
                    recommendation=(
                        f"With the vehicle disarmed and props off, switch the transmitter off and on and watch RC{ch} "
                        "(and every switch channel) as the link drops and returns. Set the receiver's failsafe to "
                        "send no pulses rather than preset channel values, or move the arm/disarm function off a "
                        "channel that can change on reconnection."
                    ),
                    time_start_s=back[-1],
                    time_end_s=t,
                    message_types=["ERR", "ARM", "PARM"] + (["RCIN"] if moved else []),
                    samples={"channel": ch, "after_clear_s": round(t - back[-1], 1)},
                )
            ]
        return []

    def _stick_arm_switch(self, log: FlightLog) -> list[Finding]:
        found = stick_arm_switch(log.params)
        if found is None:
            return []
        ch, stick, func = found
        return [
            make_finding(
                self.id,
                Severity.WARN,
                STICK_ARM_TITLE,
                f"RC{ch}_OPTION is {func}, and RC{ch} is the {stick} stick (RCMAP_{stick.upper()}). A stick "
                "movement past the switch threshold then arms or disarms the vehicle, in flight included.",
                recommendation=(
                    f"Move the arm/disarm function to a spare switch channel and set RC{ch}_OPTION to 0; to arm with "
                    "the sticks, use rudder arming (ARMING_RUDDER) instead."
                ),
                message_types=["PARM"],
                samples={"channel": ch},
            )
        ]

    def _shared_mode_channel(self, log: FlightLog) -> list[Finding]:
        """The channel that selects the flight mode also carries an RCn_OPTION function."""
        name = log.param_name(*MODE_CHANNEL_PARAMS)
        ch = int(log.params.get(name, 0) or 0)
        option = int(log.params.get(f"RC{ch}_OPTION", 0) or 0)
        if ch <= 0 or option == 0:
            return []
        label = {k: f for k, (f, _) in DISARMING_AUX.items()} | ARM_DISARM_AUX
        func = f"{option} ({label[option]})" if option in label else f"{option}"
        twins = [
            f"RC{c}_OPTION"
            for c in range(1, 17)
            if c != ch and int(log.params.get(f"RC{c}_OPTION", 0) or 0) == option
        ]
        t, pwm = log.series("RCIN", f"C{ch}")
        armed = log.armed_mask(t)
        position = np.digitize(pwm if armed is None else pwm[armed], MODE_SWITCH_PWM)
        moves = int(np.count_nonzero(np.diff(position)))
        changes = len({r.get("ModeNum", r.get("Mode")) for r in log.get("MODE")})
        chosen = {log.param(f"FLTMODE{k + 1}", f"MODE{k + 1}") for k in np.unique(position)} - {None}
        stuck = moves > 0 and changes == 1 and len(chosen) > 1  # positions with one mode change nothing
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"{MODE_CHANNEL_TITLE} (RC{ch}_OPTION {func})",
                f"{name} is {ch}, so RC{ch} selects the flight mode, and RC{ch}_OPTION {func} gives the same channel a second "
                "job. The firmware reads both from one switch state, so each function can swallow the other's switch "
                "movements: the flight mode may not change, and a movement meant for the mode can work the other function"
                + (", here arming or disarming the vehicle" if option in label else "")
                + "."
                + (
                    f" In this log RC{ch} moved to another mode position {moves} time(s) while armed and the flight mode never changed."
                    if stuck
                    else ""
                )
                + (f" The same function is also set on {', '.join(twins)}." if twins else ""),
                recommendation=f"Set RC{ch}_OPTION to 0, or move {name} to a channel of its own, and give every function one "
                "switch. "
                + (
                    "The source of 4.1 and later refuses to arm with this conflict, but this log shows an arming with it in place and the "
                    "arming checks on, so do not count on that check."
                    if _armed_with_checks(log)
                    else "Keep the arming checks on: from 4.1 the firmware refuses to arm with this conflict."
                ),
                message_types=["PARM"] + (["RCIN", "MODE"] if stuck else []),
                samples={"channel": ch, "option": option, "mode_switch_moves": moves},
            )
        ]

    def _duplicate_switches(self, log: FlightLog) -> list[Finding]:
        """One RCn_OPTION function on two channels. The mode channel's conflict has its own finding, which names both."""
        mode_channel = int(log.param(*MODE_CHANNEL_PARAMS) or 0)
        channels: dict[int, list[int]] = {}
        for c in range(1, RC_CHANNELS + 1):
            if option := int(log.params.get(f"RC{c}_OPTION", 0) or 0):
                channels.setdefault(option, []).append(c)
        label = {k: f for k, (f, _) in DISARMING_AUX.items()} | ARM_DISARM_AUX
        out = []
        for option, on in channels.items():
            if len(on) < 2 or mode_channel in on or option >= UNCHECKED_OPTION:
                continue
            names = " and ".join(f"RC{c}_OPTION" for c in on)
            func = f"{option} ({label[option]})" if option in label else f"{option}"
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO,
                    f"One switch function on {len(on)} channels ({names} {func})",
                    f"{names} are all {func}. "
                    + (
                        "The firmware reads such an input from one channel only, so the other does nothing. "
                        if option in INPUT_OPTIONS
                        else "The firmware acts on whichever of the channels moved last, so one switch can undo what the "
                        "other was set to. "
                    )
                    + "Its arming checks refuse this (Duplicate Aux Switch Options).",
                    recommendation="Keep the function on one switch and set the other RCn_OPTION to 0.",
                    message_types=["PARM"],
                    samples={"option": option, **{f"channel_{i + 1}": c for i, c in enumerate(on)}},
                )
            )
        return out

    def _gimbal(self, log: FlightLog) -> list[Finding]:
        """A gimbal that is wired up in the settings while no driver runs it."""
        p = log.params
        if len(p) < FULL_PARAM_SET:
            return []
        names = [f"SERIAL{n}_PROTOCOL" for n in range(10)] + [f"NET_P{n}_PROTOCOL" for n in range(1, 5)]
        ports = {k: int(p[k]) for k in names if p.get(k) in GIMBAL_PROTOCOLS}
        mounts = {k: int(v) for k in ("MNT_TYPE", "MNT1_TYPE", "MNT2_TYPE") if (v := p.get(k))}
        port = " and ".join(f"{k} {v} ({GIMBAL_PROTOCOLS[v]})" for k, v in ports.items())
        lost = {k: t for k, t in mounts.items() if MOUNT_SERIAL_TYPES.get(t, 0) not in (0, *ports.values())}
        scripted = [k for k, t in mounts.items() if t == MOUNT_SCRIPTING]
        severity = Severity.INFO
        if ports and not any(k.startswith("MNT") for k in p):
            severity = Severity.WARN
            title = "This firmware is built without gimbal support, but a serial port is set up for a gimbal"
            msg = (
                f"{port} gives a serial port to a gimbal, and the log holds {len(p)} parameters but not one MNT_ or MNTn_ parameter. Every "
                "firmware with the gimbal (mount) driver has them, so this one was built without it (small boards and custom builds leave "
                "it out) and nothing talks to the gimbal."
            )
            fix = "Build the firmware with the mount driver of this gimbal on custom.ardupilot.org, or take the board's full firmware; then set MNT1_TYPE."
        elif scripted and _firmware_before(log, MOUNT_SCRIPTING_SINCE):
            severity = Severity.WARN
            title = f"This firmware cannot leave the gimbal to a script ({scripted[0]} 9 came with 4.4)"
            msg = (
                f"{scripted[0]} is 9 (Scripting), so only a Lua script on the SD card should move the gimbal. The gimbal driver that listens "
                "to scripts is in the firmware from 4.4 on; this one has no such type, so no script can drive the gimbal here."
            )
            fix = (
                "Update to 4.4 or later. Then put ArduPilot's script for this gimbal in APM/scripts on the SD card, its name ending in .lua "
                "(Windows hides a second ending such as .lua.txt), and restart with SCR_ENABLE 1."
            )
        elif scripted and not any(k.startswith(MOUNT_SCRIPT_PARAMS) for k in p):
            severity = Severity.WARN
            title = f"No gimbal script seems to run, but {scripted[0]} leaves the gimbal to one"
            msg = (
                f"{scripted[0]} is 9 (Scripting), so only a Lua script on the SD card moves the gimbal. ArduPilot's gimbal scripts add "
                "their own parameters as they start (VIEP_ for Viewpro, DJIR_ for DJI RS2), and this log holds neither. A script of your own "
                "without parameters would not show here."
                + (" SCR_ENABLE is not 1, so no script runs at all." if p.get("SCR_ENABLE") != 1 else "")
            )
            fix = (
                "Look in the APM/scripts folder of the SD card: the file name must end in .lua (Windows hides a second ending such as "
                ".lua.txt). Restart the autopilot with SCR_ENABLE 1 and read the messages: a script that fails says so."
            )
        elif lost:
            name, kind = next(iter(lost.items()))
            title = f"The gimbal driver has no serial port ({name} {kind})"
            msg = (
                f"{name} {kind} is a gimbal on a serial port, and its driver looks for a port with SERIALn_PROTOCOL "
                f"{MOUNT_SERIAL_TYPES[kind]}. No port in this log has it, so the gimbal gets no commands."
            )
            fix = f"Set SERIALn_PROTOCOL of the port the gimbal is wired to to {MOUNT_SERIAL_TYPES[kind]}, or {name} to 0 without a gimbal."
        elif ports and not mounts and any(k.startswith("MNT") for k in p):
            title = "A serial port is set up for a gimbal, but the gimbal driver is off (MNT1_TYPE 0)"
            msg = f"{port} gives a serial port to a gimbal, and every MNTn_TYPE is 0, so no driver uses it."
            fix = "Set MNT1_TYPE to the type of the gimbal and restart, or free the port if there is none."
        else:
            return []
        return [
            make_finding(
                self.id,
                severity,
                title,
                msg,
                recommendation=fix,
                message_types=["PARM"],
                samples={k.lower(): v for k, v in (ports | mounts).items()},
            )
        ]

    def _script_switches(self, log: FlightLog) -> list[Finding]:
        """Switches that only a script reads, with scripting off."""
        p = log.params
        names = (f"RC{c}_OPTION" for c in range(1, RC_CHANNELS + 1))
        on = [f"{k} {p[k]:.0f}" for k in names if p.get(k) in SCRIPT_OPTIONS]
        if not on or p.get("SCR_ENABLE") == 1 or len(p) < FULL_PARAM_SET:
            return []
        off = (
            "SCR_ENABLE is 0"
            if "SCR_ENABLE" in p
            else "this firmware has no SCR_ENABLE, so it was built without scripting"
        )
        return [
            make_finding(
                self.id,
                Severity.INFO,
                f"A switch is set up for a script, but no script can run ({on[0]})",
                f"{' and '.join(on)}: options 300 to 307 do nothing by themselves, a Lua script has to read them. {off[0].upper()}{off[1:]}, "
                "so moving the switch does nothing.",
                recommendation="Set SCR_ENABLE to 1 and restart if a script needs the switch, otherwise set the option to 0.",
                message_types=["PARM"],
            )
        ]

    def _stick_range(self, log: FlightLog) -> list[Finding]:
        """A stick channel whose calibrated range is far shorter than the travel the receiver sends."""
        found, notes = [], []
        for name, default in (("ROLL", 1), ("PITCH", 2), ("THROTTLE", 3), ("YAW", 4)):
            ch = int(log.params.get(f"RCMAP_{name}", default) or default)
            low, trim, high = (log.params.get(f"RC{ch}_{end}") for end in ("MIN", "TRIM", "MAX"))
            _, pwm = log.series("RCIN", f"C{ch}")
            pwm = pwm[pwm > 0]
            if low is None or high is None or not pwm.size or high - low >= STICK_RANGE_US:
                continue
            if np.ptp(pwm) < 2 * STICK_RANGE_US:
                continue
            found.append(f"{name.lower()} (RC{ch})")
            notes.append(
                f"RC{ch}_MIN is {low:.0f} and RC{ch}_MAX {high:.0f}, while the {name.lower()} channel ran from {pwm.min():.0f} to "
                f"{pwm.max():.0f} us in this log"
                + (
                    f"; RC{ch}_TRIM, {trim:.0f}, lies outside that range."
                    if trim is not None and name != "THROTTLE" and not low <= trim <= high
                    else "."
                )
            )
        if not found:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"Radio calibration is wrong for {' and '.join(found)}",
                f"{' '.join(notes)} The firmware scales the input over the calibrated range, so the demand jumps to full or stays at zero "
                "instead of following the stick.",
                recommendation="Repeat the radio calibration and move every stick to both ends while it runs. Then check in the ground "
                "station that each stick reaches its full demand evenly to both sides.",
                message_types=["PARM", "RCIN"],
            )
        ]

    def _throttle_failsafe_level(self, log: FlightLog) -> list[Finding]:
        """FS_THR_VALUE that the throttle stick reaches at its lowest, or that a lost signal does not reach."""
        p = log.params
        level = p.get("FS_THR_VALUE")
        ch = int(p.get("RCMAP_THROTTLE", 3) or 3)
        lowest = p.get(f"RC{ch}_MIN")
        if p.get(f"RC{ch}_REVERSED"):
            return []  # the lowest stick is then RCn_MAX
        if (
            log.meta.vehicle_kind not in FS_THR_VEHICLES
            or not p.get("FS_THR_ENABLE")
            or level is None
            or lowest is None
        ):
            return []
        if level >= FS_THR_LOWEST_US and lowest > level + FS_THR_MARGIN_US:
            return []
        why = (
            f"The throttle stick at its lowest gives {lowest:.0f} us, "
            + (f"at most {FS_THR_MARGIN_US} us above it" if lowest >= level else "below it")
            + ", so lowering the stick can start the radio failsafe with the link up."
            if level >= FS_THR_LOWEST_US
            else f"Under {FS_THR_LOWEST_US} us it is too close to the pulse a receiver sends for a lost signal, so a lost link can go unseen."
        )
        return [
            make_finding(
                self.id,
                Severity.INFO,
                f"Throttle failsafe level set wrong: FS_THR_VALUE is {level:.0f}",
                f"The radio failsafe starts when the throttle channel falls below FS_THR_VALUE, {level:.0f} us. {why} The firmware "
                "refuses to arm like this (Check FS_THR_VALUE)"
                + (
                    ", so its parameter check was off or the arming was forced."
                    if log.armed_intervals()
                    else "."
                ),
                recommendation="Set the receiver to send no pulses, or a throttle well under the lowest stick, when the link is lost, "
                "repeat the radio calibration, and put FS_THR_VALUE at least 10 us above the lost-link value and more than "
                "10 us under the lowest stick.",
                message_types=["PARM"],
                samples={"FS_THR_VALUE": level, "throttle_min_us": lowest},
            )
        ]

    def _assist_not_set(self, log: FlightLog) -> list[Finding]:
        """A QuadPlane left without lift motor assistance by the default Q_ASSIST_SPEED, 0 (-1 is a choice)."""
        p = log.params
        tailsitter = p.get("Q_TAILSIT_ENABLE", 0) > 0 or p.get("Q_FRAME_CLASS") == Q_FRAME_TAILSITTER
        if not p.get("Q_ENABLE") or p.get("Q_ASSIST_SPEED") != 0 or tailsitter:
            return []
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "QuadPlane assistance not set: Q_ASSIST_SPEED is 0",
                "With Q_ASSIST_SPEED 0, its default, the lift motors do not help in the fixed-wing modes once a transition is "
                "done: not when the plane gets too slow, loses its attitude (Q_ASSIST_ANGLE) or sinks (Q_ASSIST_ALT). "
                "Current firmware refuses to arm until it is set.",
                recommendation="Set Q_ASSIST_SPEED about 3 m/s below AIRSPEED_MIN and above the stall speed, or to -1 when the "
                "assistance is left out on purpose.",
                message_types=["PARM"],
                samples={"Q_ASSIST_SPEED": 0.0},
            )
        ]

    def _lift_motors_never_armed(self, log: FlightLog) -> list[Finding]:
        """A QuadPlane whose lift motors stay off because ARMING_REQUIRE 0 leaves out the arming that switches them on."""
        p = log.params
        if (
            log.meta.vehicle_kind != "plane"
            or not p.get("Q_ENABLE")
            or p.get("ARMING_REQUIRE") != 0
            or log.has("QTUN")
            or any(r.get("ArmState") == 1 for r in log.get("ARM"))
        ):
            return []
        ch = int(p.get("RCMAP_THROTTLE", 3))
        times, stick = log.series("RCIN", f"C{ch}")
        middle = (p.get(f"RC{ch}_MIN", 1000.0) + p.get(f"RC{ch}_MAX", 2000.0)) / 2
        raised = times[(stick > middle) & log.mode_mask(times, QUADPLANE_MODES)]
        if raised.size == 0:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Lift motors never armed: ARMING_REQUIRE is 0",
                "With ARMING_REQUIRE 0 a plane counts as armed from the start, but the lift motors of a QuadPlane are switched on by the "
                f"arming itself, and nobody armed this one. The throttle stick was raised in a Q mode (first at t={float(raised[0]):.1f}s), "
                "and the log holds no record of the lift motor controller (QTUN), which writes one whenever these motors are armed.",
                recommendation="Set ARMING_REQUIRE to 1 and arm before each flight.",
                time_start_s=float(times[0]),  # they were off from the start, not from the first raised stick
                message_types=["PARM", "MODE", "RCIN"],
                samples={"ARMING_REQUIRE": 0.0},
            )
        ]

    def _arming_check(self, log: FlightLog) -> list[Finding]:
        name = log.param_name("ARMING_SKIPCHK", "ARMING_CHECK")
        val = log.params.get(name)
        if val is None:
            return []
        if name == "ARMING_SKIPCHK":
            off, every = int(val) & ARMING_SKIPCHK_ALL == ARMING_SKIPCHK_ALL, "ARMING_SKIPCHK=0 to skip none"
        else:  # only EXACTLY 0 disables all checks; negative values are bitmasks (enabled)
            off, every = val == ARMING_CHECK_DISABLED, "ARMING_CHECK=1 for all checks, or a bitmask"
        if not off:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Arming safety checks disabled",
                f"{name} is set to {val:.0f}, so the autopilot skips every pre-arm check it can skip. A bad "
                "sensor, a failed calibration or a missing GPS fix will not stop the vehicle from "
                f"arming. Operators often set {name}={val:.0f} to force past a real problem, which "
                "hides the underlying fault rather than fixing it.",
                recommendation=(
                    f"Re-enable pre-arm checks ({every}) and "
                    "resolve whatever was failing instead of bypassing the checks."
                ),
                message_types=["PARM"],
                samples={name: val},
            )
        ]

    def _batt_monitor(self, log: FlightLog) -> list[Finding]:
        val = log.params.get("BATT_MONITOR")
        if val is None:
            return []
        if float(val) != BATT_MONITOR_NONE:
            return []
        if any(v for k, v in log.params.items() if re.fullmatch(r"BATT\w_MONITOR", k)):
            return []  # BATT2_MONITOR and the like: 143530_0 measures its pack with the third one
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "No battery monitor configured",
                "BATT_MONITOR is set to 0, so no battery monitor is configured. The autopilot has "
                "no voltage or current sensing and therefore cannot run a low-battery failsafe, so "
                "an over-discharged or failing pack will not be detected in flight.",
                recommendation=(
                    "Configure BATT_MONITOR to match the installed power module/sensor so voltage "
                    "monitoring and the battery failsafe can protect the flight."
                ),
                message_types=["PARM"],
                samples={"BATT_MONITOR": 0},
            )
        ]

    def _fs_thr_enable(self, log: FlightLog) -> list[Finding]:
        # Vehicle-specific: only RC-piloted aircraft. A known kind outside the set
        # is skipped; an unknown/None kind still runs (avoids false negatives).
        kind = log.meta.vehicle_kind
        if kind is not None and kind not in FS_THR_VEHICLES:
            return []
        val = log.params.get("FS_THR_ENABLE")
        if val is None:
            return []
        if float(val) != FS_THR_DISABLED:
            return []
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "RC/throttle failsafe disabled",
                "FS_THR_ENABLE is set to 0, so the RC/throttle failsafe is disabled. If the RC link "
                "is lost the vehicle will not take any failsafe action (RTL/Land/etc.) and may "
                "continue on its last command with no pilot control.",
                recommendation=(
                    "Enable the throttle failsafe (FS_THR_ENABLE) so the vehicle reacts safely to "
                    "loss of the RC link."
                ),
                message_types=["PARM"],
                samples={"FS_THR_ENABLE": 0},
            )
        ]
