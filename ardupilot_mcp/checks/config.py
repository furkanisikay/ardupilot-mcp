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
STICK_ARM_TITLE = "Arm/disarm switch on a stick channel"
RC_RETURN_DISARM_TITLE = "Arm/disarm switch disarmed the vehicle in flight as the RC link returned"


def _pwm_invalid_low(log: FlightLog) -> float:
    """The lowest pulse the firmware still reads as a switch position: 900 us before 4.3."""
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    return RC_PWM_INVALID_LOW_BEFORE_4_3 if m and (int(m[1]), int(m[2])) < (4, 3) else RC_PWM_INVALID_LOW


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


@register_check
class ConfigSafetyCheck(Check):
    id = "config"
    title = "Configuration safety"
    category = "config"
    requires: set[str] = set()  # reads params; always runs, guards each param inside run()
    description = (
        "Risky safety configuration in parameters (ARMING_CHECK, BATT_MONITOR, FS_THR_ENABLE, an arm/disarm "
        "switch on a stick channel or one that disarmed in flight as the RC link returned, a reversed flap input)."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._arming_check(log))
        findings.extend(self._batt_monitor(log))
        findings.extend(self._fs_thr_enable(log))
        findings.extend(self._stick_arm_switch(log))
        findings.extend(self._disarm_as_rc_returned(log))
        findings.extend(self._reversed_flap_input(log))
        return findings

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

    def _arming_check(self, log: FlightLog) -> list[Finding]:
        val = log.params.get("ARMING_CHECK")
        if val is None:
            return []
        # Only EXACTLY 0 disables all checks. Negative values are bitmasks (enabled).
        if float(val) != ARMING_CHECK_DISABLED:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Arming safety checks disabled",
                "ARMING_CHECK is set to 0, so the autopilot performs NO pre-arm checks. A bad "
                "sensor, a failed calibration or a missing GPS fix will not stop the vehicle from "
                "arming. Operators often set ARMING_CHECK=0 to force past a real problem, which "
                "hides the underlying fault rather than fixing it.",
                recommendation=(
                    "Re-enable pre-arm checks (ARMING_CHECK=1 for all checks, or a bitmask) and "
                    "resolve whatever was failing instead of bypassing the checks."
                ),
                message_types=["PARM"],
                samples={"ARMING_CHECK": 0},
            )
        ]

    def _batt_monitor(self, log: FlightLog) -> list[Finding]:
        val = log.params.get("BATT_MONITOR")
        if val is None:
            return []
        if float(val) != BATT_MONITOR_NONE:
            return []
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
