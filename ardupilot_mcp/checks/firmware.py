# SPDX-License-Identifier: AGPL-3.0-only
"""The firmware's own in-flight verdicts.

ArduPilot already runs detectors in flight and writes their conclusions into the
log: Copter's crash check announces a thrust loss on a specific motor, a yaw
imbalance, or a crash disarm; the EKF check announces variance, a failsafe or
vibration compensation; and every mode change records *why* it happened
(``MODE.Rsn``, a ModeReason). These are the most precise signals a log carries,
computed on board at full rate with the firmware's own thresholds, so this check
reports them as they are instead of re-deriving them. The thrust-loss message is
matched here (timeline, prearm dedupe) but reported by the ``thrust_loss`` check,
which adds the motor's output channel and the motor-output evidence.

The findings about bugs of the installed release come from the table in ``known_bugs.py``.

Sources (Copter-4.6.3):
- ArduCopter/crash_check.cpp: "Potential Thrust Loss (%d)" (motor index + 1),
  "Yaw Imbalance %0.0f%%", "Crash: Disarming: ..."
- ArduCopter/ekf_check.cpp: "EKF variance", "EKF Failsafe: changed to %s Mode",
  "Vibration compensation ON"
- ArduCopter/events.cpp: "GPS Glitch or Compass error", "<prefix> started"/"timeout"
  for dead reckoning
- libraries/AP_Vehicle/ModeReason.h: the ModeReason values decoded below
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..ardupilot_meta import MODE_REASONS, least_cell_voltage, mode_name
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .gps import gps_glitch_note
from .known_bugs import known_bug_findings
from .rcin import NO_ACTION_MSG, RECOVERED_TXT, radio_failsafe_on_ground, radio_failsafe_recovered
from .util import intervals_above, make_finding, wrap_180
from .vibration import NOT_VIBRATION, trigger_note

# QuadPlane::thrust_loss_check (ArduPlane/quadplane.cpp, Plane-4.7.0): throttle over 90%.
VTOL_THR_SATURATED = 0.9
# Q_M_THST_HOVER default (AP_MotorsMulticopter.h).
VTOL_HOVER_DEFAULT = 0.35
# SLT_Transition::update (ArduPlane/quadplane.cpp, Plane-4.4.1) prints its airspeed estimate when it starts to assist and when it
# stops. Design choice: 20 starts within 10 s; of 933 logs gh25290_1 has 224, the next 6.
RESTARTS, RESTART_WINDOW_S, RESTART_STEP_MS = 20, 10.0, 3.0
RESTART_TITLE = "VTOL transition starts over again and again: the airspeed estimate jumps between two values"
_TRANSITION = re.compile(r"Transition (started airspeed|airspeed reached) (-?[\d.]+)")
VTOL_CLIMBED_TXT = (
    " The descent then stopped with the VTOL throttle back under 90%, the conditions this test needs to "
    "stay raised, so the motors did carry the vehicle and this did not end the flight."
)


CRASH_TITLE = "Firmware detected a crash and disarmed"
# ArduCopter/crash_check.cpp: the attitude is compared with its target for CRASH_CHECK_TRIGGER_SEC. Newer firmware (Copter-4.6.3)
# skips a craft within CRASH_CHECK_ANGLE_MIN_DEG of level; Copter 3.5 has no such test (20928_0).
CRASH_CHECK_S, LEVEL_CRASH_DEG = 2.0, 15.0
LEVEL_CRASH_TXT = (
    " Here the craft had not tipped over: it stood on the ground within {0:.0f} deg of level while the flight controller asked for a "
    "lean of {1:.0f} deg, and an attitude 30 deg off its target for 2 s with hardly any acceleration is what the crash check fires on. "
    "A copter that stands there while a stick or a mode goes on steering ends so (a trial on the bench or tied down, or a landing the "
    "firmware did not notice), and that is no crash."
)
LEVEL_CRASH_ADVICE = (
    "Do not look for a failed part because of this message. On the bench test in Stabilize, which asks for no lean of its own, and after a "
    "landing disarm at once."
)


@dataclass(frozen=True)
class Verdict:
    pattern: re.Pattern[str]
    severity: Severity
    title: str
    meaning: str
    # Check that reports this verdict instead of this one (it adds evidence the
    # message alone lacks); the message still feeds the timeline and prearm dedupe.
    reported_by: str | None = None
    # Counted only while armed: Copter also announces it on the bench, disarmed, where it
    # changes nothing (a radio failsafe once RC input was seen; ArduCopter/radio.cpp).
    armed_only: bool = False
    # While disarmed, counted only after a disarm in flight (the vehicle still falling): Copter's
    # EKF check also runs on the ground, where EKF3 stops aiding at disarm and about a second later
    # reports the variance it caused (ArduCopter/ekf_check.cpp has no armed test).
    disarmed_only_after_air_disarm: bool = False


BATTERY_FAILSAFE_TITLE = "Firmware triggered a battery failsafe"
ALT_ASSIST_TITLE = "VTOL motors assisted: altitude too low"
# Matched against the start of each MSG line (case-sensitive, as the firmware writes it).
FORCED_ON_BATTERY_TXT = (
    " Afterwards the arming checks refused to arm because of the battery, and the craft was armed by force all the same (last at t={:.1f}s, "
    "{} time(s) in all)."
)
GPS_GLITCH_TITLE = "Firmware reported a GPS glitch or compass error"
EKF_VARIANCE_TITLE = "Firmware reported EKF variance"
SANK_M = 3.0  # design choice: a barometer that sinks by more than it drifts on the ground
AFTER_DISARM_S = 5.0  # design choice: the EKF check speaks up to this long after a disarm that ended a flight
ERR_EKF_CHECK = 16  # LogErrorSubsystem::EKFCHECK (AP_Logger.h)
YAW_IMBALANCE_TITLE = "Firmware reported a yaw imbalance"
# On a helicopter that integrator holds the tail against the main rotor's torque, so the message is about the tail's
# neutral pitch and no motor. RTL waits over home until the heading is within 2 deg of the one it armed with (ArduCopter/
# mode_rtl.cpp, loiterathome_run): design choice, the median error from which the message stays a warning. Of 13
# forum helicopters with it nine are at 2.1 deg or more.
HEADING_HELD_DEG = 2.0
TAILLESS_HELI_CLASSES = (11, 13)  # dual and quad helicopters turn with their rotors: AP_Motors_Class.h
HELI_TAIL_TXT = (
    "the yaw controller's integrator stayed high. On a helicopter it holds the tail against the main rotor's torque: the tail "
    "needs steadily more pitch than its neutral position gives, and the integrator may add no more than ATC_RAT_YAW_IMAX"
)
HELI_HEADING_TXT = " In flight the heading stood {:.1f} deg off its target (median of ATT.DesYaw and Yaw)."
RTL_KEEPS_YAW = (
    0,
    2,
)  # WP_YAW_BEHAVIOR with which RTL holds the heading and does not wait for one (autoyaw.cpp, default_mode)
HELI_RTL_TXT = " RTL starts to come down only within 2 deg of the heading it armed with, if WP_YAW_BEHAVIOR turns the nose."
# Design choice: over home (under RTL_HOME_MS) with a height target that stands still for RTL_HELD_S longer than RTL_LOIT_TIME.
RTL_HELD_S, RTL_HOME_MS, RTL_LOIT_DEFAULT_MS = 10.0, 1.0, 5000.0
HELI_RTL_HELD_TXT = (
    " In this flight that held it up: from t={:.0f}s RTL stood over home at one height for {:.0f} s with the heading {:.1f} deg off "
    "(median), where RTL_LOIT_TIME asks for {:.0f} s."
)
HELI_TAIL_ADVICE = (
    "Lengthen or shorten the tail linkage so that the tail holds the heading in a hover with little help from the integrator{}, then tune ATC_RAT_YAW_FF, _P and _I. If it still runs into its limit, raise "
    "ATC_RAT_YAW_IMAX."
)
VERDICTS: tuple[Verdict, ...] = (
    Verdict(
        re.compile(r"Potential Thrust Loss \((\d+)\)"),
        Severity.CRITICAL,
        "Firmware detected thrust loss",
        "the thrust-loss check saw the vehicle sink for a second with its throttle at the limit, while its "
        "attitude was still under control; the number is the motor the firmware suspects (motor index + 1)",
        reported_by="thrust_loss",
    ),
    Verdict(
        re.compile(r"Crash: Disarming"),
        Severity.CRITICAL,
        CRASH_TITLE,
        "the crash check found the attitude far off its target with almost no acceleration, takes that for a craft that "
        "lies on the ground, and cut the motors",
    ),
    Verdict(
        re.compile(r"EKF Failsafe: changed to"),
        Severity.CRITICAL,
        "EKF failsafe changed the flight mode",
        "the EKF check judged the position estimate unusable and forced a non-GPS mode",
    ),
    # Copter::announce_failsafe (ArduCopter/events.cpp): "<type> Failsafe[ - <action>]". The
    # ERR and mode-change records say the same in an onboard log (and are merged with it);
    # in a telemetry log this line is the only record of the failsafe.
    Verdict(
        # FS_OPTIONS bit 0 (RC_CONTINUE_IF_AUTO): the failsafe took no action and the mission flew on.
        re.compile(r"Radio Failsafe - Continuing Auto"),
        Severity.WARN,
        "Radio failsafe: the mission continued",
        "the autopilot lost valid RC input for longer than the failsafe timeout and, as FS_OPTIONS "
        "asks (continue in AUTO), took no action and flew the mission on",
        armed_only=True,
    ),
    Verdict(
        NO_ACTION_MSG,
        Severity.WARN,
        "Radio failsafe: no action taken",
        "the autopilot lost valid RC input for longer than the failsafe timeout and let the vehicle go on with what the "
        "message names, because it was landing already or FS_OPTIONS asks for it",
        armed_only=True,
    ),
    Verdict(
        re.compile(r"Radio(?: \+ Battery)? Failsafe(?! Cleared)"),
        Severity.CRITICAL,
        "Firmware triggered a radio failsafe",
        "the autopilot lost valid RC input for longer than the failsafe timeout and took the action "
        "the message names after a dash, if it names one (FS_THR_ENABLE)",
        armed_only=True,
    ),
    Verdict(
        re.compile(r"Battery Failsafe"),
        Severity.CRITICAL,
        BATTERY_FAILSAFE_TITLE,
        "a battery stayed below its low or critical threshold for BATT_LOW_TIMER and the autopilot "
        "took the action the message names after a dash; without one it only warned (BATT_FS_LOW_ACT / BATT_FS_CRT_ACT)",
        armed_only=True,
    ),
    Verdict(
        # Plane before 4.7 says "Off" where Copter and Plane 4.7 say "Cleared" (ArduPlane/events.cpp).
        re.compile(r"GCS(?: \+ Battery)? Failsafe(?! Cleared| Off)"),
        Severity.WARN,
        "Firmware triggered a GCS failsafe",
        "the autopilot stopped hearing the ground station's heartbeat for FS_GCS_TIMEOUT and took the "
        "action after the dash (FS_GCS_ENABLE)",
        armed_only=True,
    ),
    Verdict(
        re.compile(r"Yaw Imbalance (\d+)%"),
        Severity.WARN,
        YAW_IMBALANCE_TITLE,
        "the yaw controller's integrator stayed high: motors are working against a constant yaw torque "
        "(twisted motor mount, wrong prop, one motor weaker)",
    ),
    Verdict(
        re.compile(r"Vibration compensation ON"),
        Severity.WARN,
        "Firmware switched on vibration compensation",
        "for over a second the EKF's vertical velocity and position disagreed with the accelerometers "
        "(the pattern high vibration produces, though a fall produces it too), so the firmware switched "
        "the altitude controller to vibration-resistant gains; read it with the measured vibration levels",
    ),
    # QuadPlane (ArduPlane/quadplane.cpp, VTOL_Assist.cpp).
    # Plane 4.7+ runs Copter's thrust-loss test on the VTOL motors (QuadPlane::thrust_loss_check:
    # throttle at 90% or saturated, above 25%, descending, attitude error under 30 deg, for 1 s);
    # the copter `thrust_loss` check does not run on a plane, so this one reports it.
    Verdict(
        re.compile(r"Potential VTOL Thrust Loss \((\d+)\)"),
        Severity.CRITICAL,
        "Firmware detected VTOL thrust loss",
        "the VTOL motors were at full throttle while the aircraft still descended with its attitude under "
        "control, for a second; the number is the motor the firmware suspects (motor index + 1), and the "
        "mixer switched to thrust boost to fly on the others",
    ),
    Verdict(
        re.compile(r"Transition failed, exceeded time limit"),
        Severity.CRITICAL,
        "QuadPlane transition to forward flight failed",
        "the plane did not reach its transition airspeed within Q_TRANS_FAIL seconds, so the firmware "
        "took the Q_TRANS_FAIL_ACT action (0 QLAND, 1 QRTL, -1 only this warning); look at the forward thrust, the airspeed "
        "reading and AIRSPEED_MIN",
    ),
    Verdict(
        re.compile(r"Alt assist"),
        Severity.WARN,
        ALT_ASSIST_TITLE,
        "in fixed-wing flight the plane fell below Q_ASSIST_ALT above the ground, so the VTOL motors "
        "switched on to hold it up",
    ),
    Verdict(
        re.compile(r"Angle assist"),
        Severity.WARN,
        "VTOL motors assisted: attitude error",
        "in fixed-wing flight the roll or pitch error stayed above Q_ASSIST_ANGLE for Q_ASSIST_DELAY, so "
        "the VTOL motors switched on to recover control",
    ),
    Verdict(
        re.compile(r"EKF variance"),
        Severity.WARN,
        EKF_VARIANCE_TITLE,
        "the EKF's innovations exceeded the EKF check thresholds",
        disarmed_only_after_air_disarm=True,
    ),
    Verdict(
        re.compile(r"GPS Glitch or Compass error"),
        Severity.WARN,
        GPS_GLITCH_TITLE,
        "the position estimate jumped against GPS/compass",
        armed_only=True,
    ),
    Verdict(
        re.compile(r"Dead Reckoning (started|timeout)", re.IGNORECASE),
        Severity.WARN,
        "Firmware fell back to dead reckoning",
        "the EKF lost its position source and estimated position without it",
    ),
)

# ModeReason RC_COMMAND (1) and GCS_COMMAND (2), BATTERY_FAILSAFE (4) (ModeReason.h, Copter-4.6.3).
COMMANDED_REASONS = (1, 2)
BATTERY_FAILSAFE_REASON = 4
# Design choice: a commanded mode change within OVERRIDE_WINDOW_S of the battery failsafe's mode
# change, followed by FLEW_ON_S or more armed, overrode it. Benchmark log 140954_0 (RTL by the
# failsafe, Loiter by the pilot 4.7 s later, 599 s more flight to the critical-voltage crash) is
# the one log of three with a battery failsafe that does so; 145352_0's pilot switch came 6 s before
# its disarm.
OVERRIDE_WINDOW_S = 30.0
FLEW_ON_S = 60.0

# ModeReason values that mean "a failsafe or protection changed the mode", not the
# pilot or GCS. libraries/AP_Vehicle/ModeReason.h (Copter-4.6.3).
FAILSAFE_REASONS: dict[int, str] = {
    n: MODE_REASONS[n] for n in (3, 4, 5, 6, 7, 10, 11, 17, 19, 23, 24, 25, 28, 29, 50, 51)
}


def verdict_for(text: str) -> Verdict | None:
    """The firmware verdict a MSG line announces, if any (used to keep checks from double-reporting)."""
    t = text.strip()
    return next((v for v in VERDICTS if v.pattern.match(t)), None)


def ekf_settled_on_ground(log: FlightLog, t: float) -> float | None:
    """When the variance that Copter's EKF check reported at ``t`` had cleared (ERR EKFCHECK 0), if the craft stood until then."""
    clear = min(
        (
            float(r["timestamp"])
            for r in log.get("ERR")
            if (r.get("Subsys"), r.get("ECode")) == (ERR_EKF_CHECK, 0) and float(r.get("timestamp", t)) > t
        ),
        default=None,
    )
    if clear is None or not log.flight_state_logged:
        return None
    flying = log.flying_mask(np.append(np.arange(t, clear, 0.1), clear))
    tb, alt = log.series("BARO", "Alt", 0 if 0 in log.instances("BARO") else None)
    # A copter disarmed in the air is not flying either, and still falls.
    if tb.size and -float(np.diff(np.interp([t, clear], tb, alt))[0]) > SANK_M:
        return None
    return None if flying is None or flying.any() else clear


def settled_note(log: FlightLog, t: float, clear: float) -> str:
    """What to say of a variance at ``t`` that :func:`ekf_settled_on_ground` found cleared at ``clear``."""
    since = next((a for a, b in log.armed_intervals() if a <= t <= b + AFTER_DISARM_S), t)
    before = log.flying_mask(np.arange(since, t, 0.5)) if t > since else None
    if before is not None and before.any():
        return f" It came once the flight was over and cleared at t={clear:.1f}s, so it is no cause of what the flight did."
    return f" It cleared at t={clear:.1f}s while the vehicle still stood on the ground, so it did not touch a flight."


@register_check
class FirmwareVerdictsCheck(Check):
    id = "firmware"
    title = "Firmware's own verdicts"
    category = "events"
    requires: set[str] = set()  # MSG and MODE are guarded inside run()
    description = (
        "In-flight conclusions the autopilot logged itself: crash disarm, EKF "
        "failsafe, yaw imbalance, vibration compensation, failsafe-driven mode changes (MODE.Rsn) and a battery "
        "failsafe the pilot overrode. Also bugs of the installed release that were fixed later, when the setup or the flight fits "
        "them (known_bugs.py)."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        return (
            self._message_verdicts(log)
            + self._failsafe_modes(log)
            + self._battery_failsafe_overridden(log)
            + self._transition_restarts(log)
            + known_bug_findings(log)
        )

    def _transition_restarts(self, log: FlightLog) -> list[Finding]:
        """QuadPlane: the estimate asks for assistance in one loop and calls the transition done in the next."""
        told: dict[str, list[tuple[float, float]]] = {"started airspeed": [], "airspeed reached": []}
        for rec in log.get("MSG"):
            m = _TRANSITION.match(str(rec.get("Message")))
            if m and isinstance(rec.get("timestamp"), (int, float)):
                told[m[1]].append((float(rec["timestamp"]), float(m[2])))
        low, high = (np.array(told[k]).reshape(-1, 2) for k in ("started airspeed", "airspeed reached"))
        times = low[:, 0]
        n = np.searchsorted(times, times + RESTART_WINDOW_S) - np.arange(times.size)
        if not n.size or n.max() < RESTARTS or not high.size:
            return []
        first = int(np.argmax(n >= RESTARTS))
        first += int(np.argmax(np.diff(times[first:]) < 1.0))  # an ordinary start may come seconds before
        start = float(times[first])
        gap = np.flatnonzero(np.diff(times[first:]) > RESTART_WINDOW_S)
        end = float(times[first + gap[0]] if gap.size else times[-1])
        starts = int(((times >= start) & (times <= end)).sum())
        near = [x[(x[:, 0] >= start) & (x[:, 0] <= end + 1.0), 1] for x in (low, high)]
        slow, fast = (float(np.median(x)) if x.size else np.nan for x in near)
        if not fast - slow >= RESTART_STEP_MS:
            return []  # a speed that hovers about the threshold
        tilt = " and the tilt" if log.params.get("Q_TILT_ENABLE") else ""
        return [
            make_finding(
                self.id,
                Severity.WARN,
                RESTART_TITLE,
                f"From t={start:.1f}s to {end:.1f}s the transition from hover to forward flight started {starts} times. The "
                f"firmware prints the airspeed it goes by each time: {slow:.1f} m/s (median) where it called the VTOL motors to help, and "
                f"{fast:.1f} m/s a few hundredths of a second later, where it called the transition done. No aircraft changes its speed that fast: the "
                f"airspeed estimate itself jumped, so the VTOL motors{tilt} were switched back and forth.",
                recommendation="Compare the airspeed estimate (CTUN.As), the synthetic one (CTUN.SAs), the sensor (ARSP) and the EKF wind estimate "
                "(XKF2.VWN, VWE) in this stretch. Without a working airspeed sensor the estimate is the ground speed less that wind, which "
                "is not known yet right after a hover. Fit or repair the airspeed sensor, or test transitions high up and into the wind.",
                time_start_s=start,
                time_end_s=end,
                message_types=["MSG"],
                samples={"starts": starts, "low_ms": slow, "high_ms": fast},
            )
        ]

    def _battery_failsafe_overridden(self, log: FlightLog) -> list[Finding]:
        """The pilot or GCS took the mode back from a battery failsafe and kept flying."""
        modes = [
            (float(ts), rsn, r.get("ModeNum", r.get("Mode")))
            for r in log.get("MODE")
            if isinstance(ts := r.get("timestamp"), (int, float)) and (rsn := log.mode_reason(r)) is not None
        ]
        armed = log.armed_intervals()
        for i, (t_fs, rsn, _) in enumerate(modes):
            if rsn != BATTERY_FAILSAFE_REASON:
                continue
            nxt = next((m for m in modes[i + 1 :] if m[0] - t_fs <= OVERRIDE_WINDOW_S), None)
            if nxt is None or nxt[1] not in COMMANDED_REASONS:
                continue
            t_back = nxt[0]
            end = next((b for a, b in armed if a <= t_back <= b), None)
            if end is None or end - t_back < FLEW_ON_S:
                continue
            num = nxt[2]
            if isinstance(num, str):
                name = mode_name(num)
            elif isinstance(num, (int, float)):
                name = mode_name(int(num), log.meta.vehicle_kind)
            else:
                name = "?"
            who = "pilot" if nxt[1] == 1 else "ground station"
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Battery failsafe overridden: the flight went on",
                    f"The battery failsafe changed the mode at t={t_fs:.1f}s; {t_back - t_fs:.1f} s later the "
                    f"{who} switched to {name} (MODE.Rsn {nxt[1]}) and the vehicle stayed armed for another "
                    f"{end - t_back:.0f} s on a pack the failsafe had judged low.",
                    recommendation="Land when the battery failsafe fires; if it fired too early, set BATT_LOW_VOLT "
                    "and BATT_CRT_VOLT for the pack's cell count instead of overriding it in flight.",
                    time_start_s=t_fs,
                    time_end_s=t_back,
                    message_types=["MODE"],
                    samples={
                        "flew_on_s": round(end - t_back, 1),
                        "override_after_s": round(t_back - t_fs, 1),
                    },
                )
            ]
        return []

    def _message_verdicts(self, log: FlightLog) -> list[Finding]:
        from .events import forced_over, inflight_disarms  # events imports this module

        disarms = sorted(
            float(r["timestamp"])
            for r in log.get("ARM")
            if r.get("ArmState") == 0 and isinstance(r.get("timestamp"), (int, float))
        )
        air = {t for t, _ in inflight_disarms(log)}

        def on_ground_after_disarm(ts: float) -> bool:
            before = [d for d in disarms if d <= ts]
            return bool(before) and not log.was_armed_at(ts) and before[-1] not in air

        hits: dict[Verdict, list[tuple[float | None, str]]] = {}
        for rec in log.get("MSG"):
            text = rec.get("Message")
            if not isinstance(text, str):
                continue
            v = verdict_for(text)
            if v is not None:
                ts = rec.get("timestamp")
                if v.armed_only and isinstance(ts, (int, float)) and not log.was_armed_at(float(ts)):
                    continue
                if (
                    v.disarmed_only_after_air_disarm
                    and isinstance(ts, (int, float))
                    and on_ground_after_disarm(float(ts))
                ):
                    continue
                hits.setdefault(v, []).append(
                    (float(ts) if isinstance(ts, (int, float)) else None, text.strip())
                )
        out: list[Finding] = []
        for v in VERDICTS:  # stable, severity-ordered output
            seen = hits.get(v)
            if not seen or v.reported_by is not None:
                continue
            times = [t for t, _ in seen if t is not None]
            first_text = seen[0][1]
            samples: dict[str, float] = {"occurrences": len(seen)}
            m = v.pattern.match(first_text)
            if m and m.groups() and m.group(1).isdigit():
                # The captured number: a motor for thrust loss, a percentage for yaw imbalance.
                samples["motor" if "Thrust Loss" in v.pattern.pattern else "value_pct"] = int(m.group(1))
            when = f" first at t={min(times):.1f}s" if times else ""
            tail = (
                v.title == YAW_IMBALANCE_TITLE
                and log.meta.vehicle_kind == "heli"
                and log.params.get("FRAME_CLASS") not in TAILLESS_HELI_CLASSES
            )
            off = _heading_off_deg(log) if tail else None
            sev = v.severity
            low_level = v.title == BATTERY_FAILSAFE_TITLE and low_battery_failsafe(log, times)
            if low_level:
                sev = Severity.WARN
            recovered = (
                v.title == "Firmware triggered a radio failsafe"
                and bool(times)
                and all(radio_failsafe_recovered(log, t) for t in times)
            )
            climbed = (
                "VTOL Thrust Loss" in v.pattern.pattern and bool(times) and vtol_climbed(log, max(times))
            )
            stood = (
                v.title == "Firmware triggered a radio failsafe"
                and bool(times)
                and all(radio_failsafe_on_ground(log, t) for t in times)
            )
            if recovered or climbed or stood:
                sev = Severity.WARN
            settled = [ekf_settled_on_ground(log, t) for t in times] if v.title == EKF_VARIANCE_TITLE else []
            if settled and None not in settled:
                sev = Severity.INFO
            planned = v.title == ALT_ASSIST_TITLE and bool(times) and all(_asked_low(log, t) for t in times)
            if planned or (off is not None and off < HEADING_HELD_DEG):
                sev = Severity.INFO
            if off is not None:
                samples["heading_off_deg"] = round(off, 1)
            note = (
                trigger_note(log, min(times) if times else None)
                if v.title.startswith("Firmware switched on vibration")
                else ""
            )
            if v.title == BATTERY_FAILSAFE_TITLE and times:
                over = [
                    t for t, why in forced_over(log) if t > min(times) and any("attery" in w for w in why)
                ]
                if over:
                    note = FORCED_ON_BATTERY_TXT.format(max(over), len(over))
            if settled and None not in settled:
                note = settled_note(log, max(times), max(c for c in settled if c is not None))
            if v.title == GPS_GLITCH_TITLE:
                note = gps_glitch_note(log, min(times) if times else None)
            level = level_at_the_crash_check(log, times) if v.title == CRASH_TITLE else None
            if level is not None:
                sev = Severity.WARN
                samples["lean_deg"], samples["demand_deg"] = (round(x) for x in level)
            meaning = v.meaning.replace("AIRSPEED_MIN", log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN"))
            if (
                log.meta.vehicle_kind == "plane"
            ):  # ArduPlane/Parameters.cpp names them differently from Copter
                meaning = meaning.replace("FS_GCS_TIMEOUT", "FS_LONG_TIMEOUT").replace(
                    "FS_GCS_ENABLE", "FS_GCS_ENABL, FS_LONG_ACTN"
                )
            out.append(
                make_finding(
                    self.id,
                    sev,
                    v.title,
                    f'The autopilot logged "{first_text}"{when}'
                    + (f" ({len(seen)} times)" if len(seen) > 1 else "")
                    + f": {HELI_TAIL_TXT if tail else meaning}. This is the firmware's own on-board conclusion, not an inference."
                    + ("" if off is None else HELI_HEADING_TXT.format(off))
                    + (
                        HELI_RTL_TXT + _rtl_held_text(log)
                        if off is not None
                        and off >= HEADING_HELD_DEG
                        and log.params.get("WP_YAW_BEHAVIOR") not in RTL_KEEPS_YAW
                        else ""
                    )
                    + (LOW_LEVEL_TXT if low_level else "")
                    + (RECOVERED_TXT if recovered else "")
                    + (" It came on the ground, where the firmware answers with a disarm." if stood else "")
                    + (PLANNED_LOW_TXT if planned else "")
                    + (VTOL_CLIMBED_TXT if climbed else "")
                    + (LEVEL_CRASH_TXT.format(*level) if level is not None else "")
                    + note,
                    recommendation=NOT_VIBRATION_ADVICE
                    if NOT_VIBRATION in note
                    else LEVEL_CRASH_ADVICE
                    if level is not None
                    else "Set Q_ASSIST_ALT below the lowest height planned for fixed-wing flight."
                    if planned
                    else HELI_TAIL_ADVICE.format(
                        " (H_YAW_TRIM does it on a motor-driven tail)" if "H_YAW_TRIM" in log.params else ""
                    )
                    if tail
                    else _recommendation(v, log),
                    time_start_s=min(times) if times else None,
                    time_end_s=max(times) if times else None,
                    message_types=["MSG"],
                    samples=samples,
                )
            )
        return out

    def _failsafe_modes(self, log: FlightLog) -> list[Finding]:
        by_reason: dict[int, list[tuple[float | None, str]]] = {}
        for rec in log.get("MODE")[
            1:
        ]:  # the first is the mode the log opens in, with the reason it had from before
            rsn = log.mode_reason(rec)
            if rsn not in FAILSAFE_REASONS:
                continue
            num = rec.get("ModeNum", rec.get("Mode"))
            if isinstance(num, str):
                name = mode_name(num)
            elif isinstance(num, (int, float)):
                name = mode_name(int(num), log.meta.vehicle_kind)
            else:
                name = "?"
            ts = rec.get("timestamp")
            by_reason.setdefault(rsn, []).append((float(ts) if isinstance(ts, (int, float)) else None, name))
        out: list[Finding] = []
        for rsn, events in sorted(by_reason.items()):
            label = FAILSAFE_REASONS[rsn]
            times = [t for t, _ in events if t is not None]
            modes = list(dict.fromkeys(m for _, m in events))
            sev = Severity.CRITICAL if rsn in (6, 19) else Severity.WARN
            standing = bool(times) and not any(log.was_armed_at(t) for t in times)
            if standing:
                sev = Severity.INFO
            blind = next((b for t in times if (b := _blind_rangefinder(log, t))), "") if rsn == 11 else ""
            out.append(
                make_finding(
                    self.id,
                    sev,
                    f"Mode changed by {label}",
                    f"The {label} took control of the flight mode {len(events)} time(s)"
                    + (f", first at t={min(times):.1f}s" if times else "")
                    + f" (to {', '.join(modes)}). MODE.Rsn records that the firmware, not the pilot, "
                    "made this change."
                    + (" The vehicle was disarmed each time." if standing else "")
                    + blind,
                    recommendation="Fly lower, within the range the sensor reached over this ground, or set "
                    f"{log.param_name('WP_RFND_USE', 'WPNAV_RFND_USE')} to 0 so that terrain following takes the terrain "
                    "database."
                    if blind
                    else "Find what triggered the failsafe at that time (link, battery, EKF, fence) before the next flight.",
                    time_start_s=min(times) if times else None,
                    time_end_s=max(times) if times else None,
                    message_types=["MODE"],
                    samples={"mode_reason": rsn, "occurrences": len(events)},
                )
            )
        return out


# FS_TERRAIN_TIMEOUT_MS: Copter's terrain failsafe comes after 5 s without a height above the terrain. With a rangefinder and
# WPNAV_RFND_USE it takes that height from the rangefinder alone and never from the terrain database
# (AC_WPNav::get_terrain_offset). Design choice: BLIND_SHARE of the readings of those 5 s are not good.
FS_TERRAIN_TIMEOUT_S, BLIND_SHARE = 5.0, 0.9


def _blind_rangefinder(log: FlightLog, t: float) -> str:
    """What to say of a terrain failsafe at ``t`` that the rangefinder brought on by not seeing the ground, else ""."""
    from .attitude import height_over_takeoff  # late: attitude imports this module
    from .sensors import RFND_GOOD, _rangefinder_readings

    use = log.param_name("WP_RFND_USE", "WPNAV_RFND_USE")
    if log.meta.vehicle_kind not in ("copter", "heli") or log.params.get(use, 1.0) == 0:
        return ""
    for _, times, dist, status in _rangefinder_readings(log):
        before = (times >= t - FS_TERRAIN_TIMEOUT_S) & (times < t)
        good = (status == RFND_GOOD) & (dist > 0)
        if before.any() and float(np.mean(~good[before])) >= BLIND_SHARE:
            up = height_over_takeoff(log, np.array([t]))
            where = f" at {up[0]:.0f} m over the takeoff point" if up is not None else ""
            return (
                f" In the {FS_TERRAIN_TIMEOUT_S:.0f} s before, the rangefinder had no valid distance (RFND){where}. With {use} on, "
                "Copter follows the terrain by the rangefinder alone and does not fall back on the terrain database, so "
                '"Terrain data missing" means here that the sensor did not see the ground.'
            )
    return ""


# AP_BattMonitor::check_failsafes: "Battery %d is %s %.2fV used %.0f mAh", %s "low" or "critical",
# sent just before the vehicle announces the failsafe and logs ERR FAILSAFE_BATT.
_BATTERY_STATUS = re.compile(r"Battery (\d+) is (low|critical)(?: ([\d.]+)V)?")
BATTERY_STATUS_LOOKBACK_S = 1.0
PLANNED_LOW_TXT = (
    " The altitude the plane was asked for (TECS.hdem) had come down to Q_ASSIST_ALT too, so it was flying its approach and "
    "not sinking out of control: Q_ASSIST_ALT is set above the height this flight was meant to be at."
)
LOW_LEVEL_TXT = (
    " It came from the low-battery level, or from a critical level set too high for a pack that was still healthy "
    "and with no action chosen, so it is not an emergency by itself."
)


def level_at_the_crash_check(log: FlightLog, times: list[float]) -> tuple[float, float] | None:
    """(the craft's lean, the lean asked for) at the crash check of a copter that stood on the ground, within LEVEL_CRASH_DEG of level."""
    from ..timeline import flew_again, hard_hits  # late: the timeline reads the checks
    from .attitude import standing_mask  # late: attitude imports this module

    if log.meta.vehicle_kind != "copter" or not times:
        return None
    armed = max((a for a, _ in log.armed_intervals() if a <= times[0]), default=0.0)
    if any(armed <= hit < times[0] and flew_again(log, hit) is None for hit in hard_hits(log)):
        return None  # a wreck that came to rest nearly level (42859_1)
    t, (roll, want_roll, pitch, want_pitch) = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    last = (t > times[0] - CRASH_CHECK_S) & (t <= times[0])
    if not last.any():
        return None
    stood = any(a <= times[0] <= b + 0.5 for a, b in log.on_the_ground()) or standing_mask(log, t)[last].all()
    if not stood:
        return None
    lean = float(np.max(np.hypot(roll, pitch)[last]))
    asked = float(np.max(np.hypot(want_roll, want_pitch)[last]))
    return (lean, asked) if lean <= LEVEL_CRASH_DEG < asked else None


def _asked_low(log: FlightLog, t: float) -> bool:
    """Whether the demanded altitude was at or under Q_ASSIST_ALT within a second of ``t``."""
    limit = log.params.get("Q_ASSIST_ALT", 0.0)
    tt, asked = log.series("TECS", "hdem")
    near = np.abs(tt - t) <= 1.0
    return limit > 0 and bool(near.any()) and float(np.min(asked[near])) <= limit


def low_battery_failsafe(log: FlightLog, times: list[float]) -> bool:
    """Whether every battery failsafe at ``times`` followed a "Battery N is low" line, none "is critical".

    The low level's failsafe is the planned end of a pack (land or return), not an emergency. With
    no status line, or no time, the level is unknown and the failsafe is not taken as the low one.
    A critical level with no action set, reached by voltage while every cell was still above PER_CELL_LOW_V,
    counts as low: the threshold is set too high, and the failsafe did nothing (do_failsafe_action, NONE).
    """
    status: list[tuple[float, str]] = []
    for r in log.get("MSG"):
        text, ts = r.get("Message"), r.get("timestamp")
        if (
            isinstance(text, str)
            and isinstance(ts, (int, float))
            and (m := _BATTERY_STATUS.match(text.strip()))
        ):
            status.append((float(ts), "low" if _healthy_pack(log, int(m[1]), m[3]) else m[2]))
    if not times:
        return False
    for t in times:
        near = {level for c, level in status if 0.0 <= t - c <= BATTERY_STATUS_LOOKBACK_S}
        if near != {"low"}:
            return False
    return True


def _healthy_pack(log: FlightLog, battery: int, volts: str | None) -> bool:
    """Whether a "Battery N is critical" line had no effect and no cause but a voltage level set too high."""
    from .power import PER_CELL_LOW_V  # here: the checks list order follows the module imports

    prefix = "BATT_" if battery == 1 else f"BATT{battery}_"
    if volts is None or log.params.get(prefix + "FS_CRT_ACT") != 0 or log.params.get(prefix + "CRT_MAH"):
        return False
    _, v = log.series("BAT", "Volt", battery - 1 if log.instances("BAT") else None)
    per_cell = least_cell_voltage(float(volts), float(v.max()) if v.size else None, log.params)
    return per_cell is not None and per_cell > PER_CELL_LOW_V


def vtol_climbed(log: FlightLog, ts: float) -> bool:
    """The descent behind a VTOL thrust-loss message at ``ts`` stopped with throttle to spare.

    QuadPlane::thrust_loss_check counts only while the throttle is at VTOL_THR_SATURATED or more
    and the vehicle descends, so a climb below that throttle is the firmware's own all-clear. Below the
    hover throttle it is not the motors that stopped the descent: a wreck lies armed with a climb rate of 0.
    """
    t, (climb, thr) = log.series_many("QTUN", ["CRt", "ThO"])
    end = next((b for a, b in log.armed_intervals() if a <= ts <= b), float("inf"))
    after = (t > ts) & (t <= end)
    flying = log.flying_mask(t)
    if flying is not None:
        after &= flying
    hover = float(log.params.get("Q_M_THST_HOVER") or VTOL_HOVER_DEFAULT)
    return bool(((climb > 0) & (thr >= hover) & (thr < VTOL_THR_SATURATED))[after].any())


NOT_VIBRATION_ADVICE = (
    "Find why the EKF's height and the accelerometers disagreed before flying again: check the height source, and "
    "return the PSC_* parameters that were changed to their defaults."
)


def _rtl_held_text(log: FlightLog) -> str:
    """The longest wait of RTL over home with the heading off its target (RTL_HELD_S), or nothing."""
    t, (want, got) = log.series_many("ATT", ["DesYaw", "Yaw"])
    tc, target = log.series("CTUN", "DAlt")
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    flying = log.flying_mask(t)
    if flying is None or min(t.size, tc.size, tg.size) < 2:
        return ""
    if log.param("RTL_ALT_FINAL_M", "RTL_ALT_FINAL"):
        return ""  # RTL hovers over home by design
    off = np.abs(wrap_180(want - got))
    height = np.interp(t, tc, target)
    level = np.abs(np.interp(t + 1.0, tc, target) - height) < 0.05
    # 6 is RTL.
    waits = flying & log.mode_mask(t, {6}) & level & (np.interp(t, tg, speed) < RTL_HOME_MS)
    held = max(intervals_above(t, waits.astype(float), 0.5), key=lambda iv: iv.duration_s, default=None)
    asked = log.params.get("RTL_LOIT_TIME", RTL_LOIT_DEFAULT_MS) / 1000.0
    if held is None or held.duration_s < asked + RTL_HELD_S:
        return ""
    error = float(np.median(off[(t >= held.start_s) & (t <= held.end_s)]))
    if error < HEADING_HELD_DEG:
        return ""
    return HELI_RTL_HELD_TXT.format(held.start_s, held.duration_s, error, asked)


def _heading_off_deg(log: FlightLog) -> float | None:
    """The median distance of the heading from its target in flight."""
    t, (want, got) = log.series_many("ATT", ["DesYaw", "Yaw"])
    flying = log.flying_mask(t)
    if flying is None or not flying.any():
        return None
    return float(np.median(np.abs(wrap_180(got[flying] - want[flying]))))


def _recommendation(v: Verdict, log: FlightLog) -> str:
    t = v.title.lower()
    if "crash" in t:
        return "Work backwards from the crash time: what failed first (see the incident timeline)."
    if "thrust loss" in t:
        return (
            "Inspect the motors, ESCs and propellers (the VTOL lift motors on a QuadPlane) and check the power "
            "margin: at that throttle the motors together gave less lift than was asked for."
        )
    if "yaw imbalance" in t:
        return "Check motor mounts are straight and props are on the right motors and the right way up."
    if "vibration" in t:
        return "Reduce vibration (balance props, soft-mount the flight controller) before flying again."
    if "radio" in t:
        return (
            "Check the RC link (receiver power, antenna placement, range, binding) and that the failsafe action "
            "(FS_THR_ENABLE, FS_OPTIONS) is the one you want."
        )
    if "battery" in t:
        return (
            "Check the pack's capacity and health against the flight time, and the battery failsafe levels "
            "(BATT_LOW_VOLT, BATT_CRT_VOLT, BATT_LOW_MAH) for its cell count."
        )
    if "gcs" in t:
        names = (
            "FS_GCS_ENABL, FS_LONG_TIMEOUT, FS_LONG_ACTN"
            if log.meta.vehicle_kind == "plane"
            else "FS_GCS_ENABLE, FS_GCS_TIMEOUT"
        )
        return f"Check the telemetry link and the GCS failsafe settings ({names})."
    if "transition" in t:
        return (
            f"Check why airspeed did not reach {log.param_name('AIRSPEED_MIN', 'ARSPD_FBW_MIN')} within Q_TRANS_FAIL: "
            "forward motor thrust, tilt servos, the airspeed sensor."
        )
    if "assisted" in t:
        return (
            "Find why fixed-wing flight could not hold its attitude or height (tuning, airspeed, centre of "
            "gravity); Q_ASSIST_ANGLE and Q_ASSIST_ALT set when the VTOL motors step in."
        )
    return "Check the sensors behind the estimate (GPS, compass, vibration) around that time."
