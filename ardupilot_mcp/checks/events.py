# SPDX-License-Identifier: AGPL-3.0-only
"""Errors, failsafes & mode/event timeline check.

Reconstructs the safety-relevant event narrative of a flight from three
DataFlash message families:

* ``ERR``  — subsystem errors and failsafes (fields ``Subsys``, ``ECode``). A
  non-zero ``ECode`` is an error *onset*; ``ECode == 0`` is that error
  *clearing*. Each onset becomes one finding, CRITICAL when the subsystem is in
  :data:`CRITICAL_ERR_SUBSYSTEMS` (battery/GPS/EKF/crash failsafes, etc.),
  otherwise WARN.
* ``MODE`` — flight-mode changes (fields ``Mode`` name / ``ModeNum``).
  Summarised as a single INFO timeline with consecutive duplicates collapsed.
* ``EV``   — discrete events (field ``Id``). Summarised as a single INFO note
  counting the key lifecycle events (ARMED / AUTO_ARMED / DISARMED / LAND).

This check always runs (``requires`` is empty) and guards each message type
individually, so it contributes whatever subset of the timeline is present and
returns ``[]`` when the log carries none of ERR/MODE/EV.
"""

from __future__ import annotations

import math

import numpy as np

from ..ardupilot_meta import (
    ARM_METHOD_AUXSWITCH,
    ARM_METHOD_CRASH,
    ARM_METHODS,
    ARM_METHODS_COMMANDED,
    ARM_METHODS_GROUND_OR_CRASH,
    AUXF_SOURCE_MISSION,
    CRITICAL_ERR_SUBSYSTEMS,
    DISARMING_AUX,
    ERR_EKF_PRIMARY,
    ERR_FLIGHT_MODE,
    err_subsystem_name,
    ev_name,
    mode_name,
    stick_arm_switch,
)
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .firmware import low_battery_failsafe, vtol_climbed
from .rcin import continued_auto, idled_by_the_stick, radio_failsafe_on_ground, radio_failsafe_recovered
from .util import make_finding
from .vibration import trigger_note

# LogErrorSubsystem::FAILSAFE_VIBE (AP_Logger.h): the vibration compensation switching on.
ERR_FAILSAFE_VIBE = 29
ERR_FAILSAFE_RADIO = 5
ERR_EKF = (16, 17)  # EKFCHECK, FAILSAFE_EKFINAV
ERR_FAILSAFE_BATT = 6
ERR_FAILSAFE_FENCE = 9
ERR_THRUST_LOSS = 25
ERR_CRASH_CHECK = 12
EV_DISARMED = 11
EV_PARACHUTE_RELEASED = 51
CRASH_LEAN_DEG = 30.0  # PARACHUTE_CHECK_ANGLE_DEVIATION_DEG (ArduCopter/crash_check.cpp)
ARM_METHOD_RUDDER = 0  # AP_Arming::Method::RUDDER
ARM_METHOD_UNKNOWN = 100  # AP_Arming::Method::UNKNOWN (AP_Arming.h)

# EV names that mark the key lifecycle of a flight (decoded via ev_name).
# Verified against ArduPilot's LogEvent enum (AP_Logger.h, Copter-4.5.7): there is
# no TAKEOFF event id, so it is intentionally not listed here.
KEY_EVENT_NAMES = {
    "ARMED",
    "DISARMED",
    "AUTO_ARMED",
    "LAND_COMPLETE",
    "LAND_COMPLETE_MAYBE",
}


# The flight state is read this long before the disarm record, since landing and the
# disarm can be written in the same instant (design choice).
INFLIGHT_LOOKBACK_S = 0.3
# A land event (EV LAND_COMPLETE_MAYBE / LAND_COMPLETE) this long before a disarm puts the
# disarm on the ground (design choice; the land detector settles within about a second).
LAND_EVENT_WINDOW_S = 5.0
# Design choice: a vehicle whose barometric height moved by less than STOOD_ALT_M from STOOD_BEFORE_S before its motors
# stopped to STOOD_AFTER_S after, under DISARM_MIN_HEIGHT_M, stood on the ground, whatever the land detector says; a fall covers 4 m in the first second.
STOOD_BEFORE_S, STOOD_AFTER_S, STOOD_ALT_M = 3.0, 3.0, 0.7
# Design choice: a helicopter whose sink stays under this over every second after its interlock went off autorotated.
GLIDE_MS = 12.0
# Design choice: a commanded disarm brought the vehicle down when it was this high above the place it armed at,
# its lean error had stayed under ArduCopter's 15 deg "controlled" limit (THRUST_LOSS_CHECK_ANGLE_DEVIATION_CD)
# for CONTROLLED_S, and it then fell DISARM_FALL_M (or the log ends before DISARM_FALL_S is over).
DISARM_MIN_HEIGHT_M, CONTROLLED_LEAN_DEG, CONTROLLED_S = 10.0, 15.0, 2.0
DISARM_FALL_M, DISARM_FALL_S = 5.0, 3.0
# Design choice: a copter was no longer under control when it had sunk 3 m/s over the last second (past the 1.5 and
# 2.5 m/s defaults of WPNAV_SPEED_DN and PILOT_SPEED_UP) or turned half a circle more than asked within CONTROLLED_S.
SINK_MS, SINK_WINDOW_S, SPUN_DEG = 3.0, 1.0, 180.0
DISARMED_TITLE, MOTOR_STOP_TITLE = "Disarmed in flight", "Motors stopped in flight (emergency stop switch)"
# With the "last value held" or preset outputs of a receiver, a lost link can move a switch channel by itself.
LINK_DROP_TEST = (
    "with the propellers off, switch the transmitter off and on again and watch what the receiver outputs on that channel: "
    "it must not move to the position that stops the motors."
)
INTERLOCK_TITLE = "Motor interlock switched off in flight"
INTERLOCK_AUX = {32: "Motor Interlock"}  # RC_Channel::AUX_FUNC::MOTOR_INTERLOCK
# Records written by the disarm itself share its timestamp to within a scheduler tick.
SAME_INSTANT_S = 0.05


def _dropped_from_control(log: FlightLog, t: float, idled: bool = False) -> tuple[float, float] | None:
    """(height above the arming point, end of the fall) when a disarm at ``t`` dropped a controlled vehicle."""
    tb, alt = log.series("BARO", "Alt", 0 if log.instances("BARO") else None)
    ta, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    before = (ta > t - CONTROLLED_S) & (ta <= t)
    armed = [a for a, _ in log.armed_intervals() if a < t]
    if tb.size < 2 or not before.any() or not armed:
        return None
    lean_err = np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp)[before]
    now = float(np.interp(t, tb, alt))
    height = now - float(np.interp(armed[-1], tb, alt))
    if not (height >= DISARM_MIN_HEIGHT_M and np.nanmax(lean_err) < CONTROLLED_LEAN_DEG):
        return None
    if log.meta.vehicle_kind != "plane":
        # Falling level or spinning flat is a loss of control too: the stop then ended a fall, not a flight.
        sank = float(np.interp(t - SINK_WINDOW_S, tb, alt)) - now
        ty, yaws = log.series_many("ATT", ["Yaw", "DesYaw"])
        turned = np.unwrap(np.array(yaws)[:, (ty > t - CONTROLLED_S) & (ty <= t)], period=360.0, axis=1)
        spun = np.ptp(turned[0]) - np.ptp(turned[1]) if turned.shape[1] else 0.0
        falling = sank >= SINK_MS * SINK_WINDOW_S and not idled  # the pilot let it fall
        if falling or spun >= SPUN_DEG:
            return None
    after = alt[(tb >= t) & (tb <= t + DISARM_FALL_S)]  # it may still rise a little first
    fell = after.size > 0 and float(after.max() - after[-1]) >= DISARM_FALL_M
    if not fell and tb[-1] >= t + DISARM_FALL_S:
        return None
    end = t
    for i in np.flatnonzero((tb > t) & (alt < now) & (np.gradient(alt, tb) < -1.0)):
        if tb[i] - end > DISARM_FALL_S:
            break
        end = float(tb[i])
    return height, end


def _glided(log: FlightLog, start: float, end: float) -> bool:
    """Whether a helicopter came down between ``start`` and ``end`` on its rotor: never fast, and without a hard hit."""
    from ..timeline import hard_hits  # late: the timeline reads the checks

    tb, alt = log.series("BARO", "Alt", 0 if log.instances("BARO") else None)
    at = np.arange(start, end, 0.1)
    fastest = float(np.max(np.interp(at, tb, alt) - np.interp(at + 1.0, tb, alt), initial=0.0))
    return fastest < GLIDE_MS and not any(start < h <= end + 2.0 for h in hard_hits(log))


@register_check
class EventsCheck(Check):
    id = "events"
    title = "Errors & events"
    category = "events"
    requires: set[str] = set()  # always runs; each message type is guarded inside run()
    description = "Errors, failsafes and the flight mode/event timeline from ERR/MODE/EV."

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._err_findings(log))
        findings.extend(self._mode_finding(log))
        findings.extend(self._event_finding(log))
        findings.extend(self._inflight_disarms(log))
        findings.extend(self._inflight_motor_stops(log))
        findings.extend(self._inflight_interlock(log))
        return findings

    # -- ARM: a disarm while still flying -------------------------------------

    def _inflight_motor_stops(self, log: FlightLog) -> list[Finding]:
        """The emergency-stop switch used in flight: the vehicle stays armed, so no disarm records it."""
        out: list[Finding] = []
        disarms = [t for t, _ in inflight_disarms(log)]
        for t, _ in log.motor_stops():
            if not _airborne_at(log, t) or any(abs(t - d) <= SAME_INSTANT_S for d in disarms):
                continue
            dropped = _dropped_from_control(log, t)
            why = (
                "This is often the pilot's reaction to a loss of control; if nothing had gone wrong before it, check "
                "the switch."
                if dropped is None
                else f"It was {dropped[0]:.0f} m above the place it armed at and holding its attitude to within "
                f"{CONTROLLED_LEAN_DEG:.0f} deg, so the stop itself brought it down. If it was deliberate, look at "
                "what led to it; if not, check which switch has the emergency stop (RCx_OPTION 31 or 165) and what the "
                "receiver outputs on that channel when the link drops."
            )
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO if dropped is None else Severity.CRITICAL,
                    MOTOR_STOP_TITLE,
                    f"The motor emergency stop came on at t={t:.1f}s (EV MOTORS_EMERGENCY_STOPPED) while the vehicle was "
                    f"still flying, so the motors stopped in the air. {why}",
                    time_start_s=t,
                    time_end_s=t if dropped is None else dropped[1],
                    message_types=["EV"] + ([] if dropped is None else ["BARO", "ATT"]),
                    samples={} if dropped is None else {"height_m": round(dropped[0], 1)},
                )
            )
        return out

    def _inflight_interlock(self, log: FlightLog) -> list[Finding]:
        """The motor interlock switched off in the air: a helicopter's rotor (or a copter's motors) loses its drive."""
        from .thrust_loss import H_RSC_RUNUP_DEFAULT_S  # imported late: the import order sets the check order

        stops = [(a, b) for a, b in log.interlock_stops() if _airborne_at(log, a)]
        if not stops:
            return []
        heli = log.meta.vehicle_kind == "heli"
        drops = [
            (t, d)
            for t, _ in stops
            if (d := _dropped_from_control(log, t)) is not None
            and not (heli and _glided(log, t, d[1]))  # an autorotation came down in one piece
        ]
        on_stick = stick_arm_switch(log.params, INTERLOCK_AUX)
        msg = (
            f"The motor interlock went off at t={', '.join(f'{a:.1f}' for a, _ in stops)}s (EV "
            "MOTORS_INTERLOCK_DISABLED) while the vehicle was armed and flying, so the "
            + ("rotor lost its drive" if heli else "motors stopped")
            + " in the air."
        )
        if heli:
            ramp = float(log.params.get("H_RSC_RUNUP_TIME", H_RSC_RUNUP_DEFAULT_S))
            msg += (
                f" Switching it back on does not bring the rotor back at once: the firmware ramps the throttle up "
                f"and allows {ramp:.0f} s for it (H_RSC_RUNUP_TIME)."
            )
        rec: str | None = None
        if on_stick is not None:
            ch, stick, func = on_stick
            msg += (
                f" The interlock is on the {stick} stick: RC{ch}_OPTION is {int(log.params[f'RC{ch}_OPTION'])} "
                f"({func}), so flying the vehicle switched it off."
            )
            rec = "Move the motor interlock to a switch of its own, on a channel that no stick uses."
        elif drops:
            msg += (
                f" It was {drops[0][1][0]:.0f} m above the place it armed at and under control, so this brought it down. "
                "If it was deliberate (an autorotation), look at what led to it."
            )
            rec = "If it was not deliberate, check the switch, and " + LINK_DROP_TEST
        else:
            msg += " It can be a deliberate autorotation or the answer to a loss of control; if not, check the switch."
        return [
            make_finding(
                self.id,
                Severity.CRITICAL if on_stick is not None or drops else Severity.INFO,
                INTERLOCK_TITLE,
                msg,
                recommendation=rec,
                time_start_s=stops[0][0],
                time_end_s=drops[0][1][1] if drops else stops[-1][1],
                message_types=["EV"] + (["BARO", "ATT"] if drops else []),
                samples={"interlock_off_times": float(len(stops))},
            )
        ]

    def _inflight_disarms(self, log: FlightLog) -> list[Finding]:
        """A disarm the land detector had not cleared: the motors stopped in the air.

        ``ARM.Method`` says who did it (AP_Arming::Method). A commanded one (switch, rudder,
        GCS, script) is reported as INFO: it is most often the pilot's emergency stop after
        control was already lost. One the autopilot made (a failsafe or termination) is a
        WARN, since stopping the motors in flight brings the vehicle down. Crash and normal
        landing disarms are not reported here. A commanded one that dropped a vehicle flying under
        control well above the ground is CRITICAL: nothing else brought it down. A switch disarm made by a flight stick
        (RCx_OPTION on a stick channel) is CRITICAL: flying the vehicle turned it off. So is
        one a mission item made (AUXF.source MISSION): nobody chose to stop the motors then.
        """
        out: list[Finding] = []
        for t, method in inflight_disarms(log):
            name = ARM_METHODS.get(method, f"method {method}")
            mission = method == ARM_METHOD_AUXSWITCH and _mission_disarmed(log, t)
            if mission:
                name = "mission item"
            on_stick = (
                stick_arm_switch(log.params) if method == ARM_METHOD_AUXSWITCH and not mission else None
            )
            commanded = (
                method in ARM_METHODS_COMMANDED | {ARM_METHOD_UNKNOWN} and on_stick is None and not mission
            )
            idled = method == ARM_METHOD_RUDDER and idled_by_the_stick(log, t - CONTROLLED_S, t)
            dropped = _dropped_from_control(log, t, idled)
            where = ""
            by = f"by {name} (ARM.Method {method})"
            rec: str | None = None
            chute = not log.has("ARM") and any(
                r.get("Id") == EV_PARACHUTE_RELEASED and abs(float(r["timestamp"]) - t) <= 1.0
                for r in log.get("EV")
            )
            if chute:
                name, by = "parachute", "as it released the parachute (EV 51, EV 11)"
            elif not log.has("ARM"):
                by = "(EV 11; this firmware does not log who did it)"
            msg = (
                f"The vehicle was disarmed {by} at t={t:.1f}s while it was still "
                "flying (the land detector had not reported a landing), so the motors stopped in the air."
            )
            if on_stick is not None:
                ch, stick, func = on_stick
                msg += (
                    f" The arm/disarm switch is the {stick} stick: RC{ch}_OPTION is {func}, so moving that stick "
                    "disarmed the vehicle."
                )
                rec = f"Set RC{ch}_OPTION to 0 and give the arm/disarm function to a switch of its own, on a channel that no stick uses."
            elif mission:
                msg += (
                    " The command came from the mission: a DO_AUX_FUNCTION item that disarms (AUXF.source MISSION) "
                    "ran as soon as the item before it was done, and it does not wait for a landing."
                )
                rec = "Remove that item from the mission: the vehicle disarms itself after LAND or RTL has landed."
            elif chute and dropped is not None:
                msg += (
                    f" It was {dropped[0]:.0f} m above the place it armed at and holding its attitude to within "
                    f"{CONTROLLED_LEAN_DEG:.0f} deg, so no loss of attitude control had called for the parachute."
                )
                rec = (
                    "Find out what released it: the parachute switch (RCx_OPTION), a mission item, the ground station, or the "
                    "sink-rate check (CHUTE_CRT_SINK). For the switch, " + LINK_DROP_TEST
                )
            elif commanded and dropped is not None:
                msg += (
                    f" It was {dropped[0]:.0f} m above the place it armed at and holding its attitude to within "
                    f"{CONTROLLED_LEAN_DEG:.0f} deg, so "
                    + ("" if idled else "the disarm itself brought it down: ")
                    + "no loss of attitude control had come first. If it was a deliberate emergency stop, look at what led to it."
                )
                if idled:
                    mode = "Stabilize" if log.mode_mask(np.array([t]), {0})[0] else "Acro"
                    where = f" in {mode} with the throttle down"
                    # Copter::arm_motors_check, https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/ArduCopter/motors.cpp
                    msg += (
                        f" The throttle stick was at its lowest. In {mode} the motors only idle then, so it may "
                        "have been coming down before the disarm, which took away the chance to catch it with the throttle. Holding the yaw "
                        "stick full left for 2 s disarms the copter in the air too in this mode; the modes that hold the height refuse that until "
                        "it has landed. Raising the throttle afterwards does not start the motors again."
                    )
                rec = "If it was not deliberate, " + (
                    "check the arm/disarm switch (RCx_OPTION), and " + LINK_DROP_TEST
                    if method == ARM_METHOD_AUXSWITCH
                    else "set ARMING_RUDDER to 1 (arming only), so that the yaw stick cannot disarm the vehicle."
                    if method == ARM_METHOD_RUDDER
                    else "find out what gave the command: the arm/disarm switch (RCx_OPTION), rudder disarm (ARMING_RUDDER), the "
                    "ground station or a script."
                )
            else:
                msg += (
                    " A commanded disarm in flight is often the pilot's emergency stop after control was lost; if "
                    "nothing had gone wrong before it, check the arm/disarm switch (RCx_OPTION) and rudder-disarm "
                    "(ARMING_RUDDER) settings."
                    if commanded
                    else " The autopilot itself stopped the motors, which brings the vehicle down; check the "
                    "failsafe that chose this action."
                )
            out.append(
                make_finding(
                    self.id,
                    # A flight stick that also disarms is no deliberate stop: it brought the vehicle down.
                    Severity.INFO
                    if commanded and dropped is None
                    else Severity.CRITICAL
                    if on_stick or mission or commanded
                    else Severity.WARN,
                    f"{DISARMED_TITLE} ({name}){where}",
                    msg,
                    recommendation=rec,
                    time_start_s=t,
                    time_end_s=t if dropped is None else dropped[1],
                    message_types=["ARM" if log.has("ARM") else "EV"]
                    + ([] if dropped is None else ["BARO", "ATT"]),
                    samples={"arm_method": float(method)}
                    | ({} if dropped is None else {"height_m": round(dropped[0], 1)}),
                )
            )
        return out

    # -- ERR: one finding per error onset (ECode != 0) -----------------------

    def _err_findings(self, log: FlightLog) -> list[Finding]:
        from .thrust_loss import slowing_descent, undriven_spans  # late, as in _inflight_interlock

        out: list[Finding] = []
        if not log.has("ERR"):
            return out
        for rec in log.get("ERR"):
            if not (_is_finite(rec.get("Subsys")) and _is_finite(rec.get("ECode"))):
                continue
            subsys = int(rec["Subsys"])
            ecode = int(rec["ECode"])
            if subsys == ERR_EKF_PRIMARY:
                out.append(self._lane_switch(rec, ecode))
                continue
            if ecode == 0 and subsys != ERR_FLIGHT_MODE:
                # ECode 0 clears a previously raised error -- not a finding. FLIGHT_MODE is
                # the exception: its ECode is the mode, and mode 0 is STABILIZE / MANUAL.
                continue
            name = err_subsystem_name(subsys)
            critical = subsys in CRITICAL_ERR_SUBSYSTEMS
            sev = Severity.CRITICAL if critical else Severity.WARN
            ts = float(rec["timestamp"]) if "timestamp" in rec else None
            # On the ground and disarmed (the transmitter switched off after landing, a sensor
            # on the bench) a failsafe acts on nothing: kept as a note, not a fault. Only when
            # the log records arming, so an unknown state still counts as flight.
            disarmed = (
                ts is not None
                and subsys != ERR_FLIGHT_MODE
                and bool(log.armed_intervals() or log.arming_complete)
                and not log.was_armed_at(ts)
            )
            motors_stopped = ts is not None and any(a <= ts < b for a, b in undriven_spans(log))
            if disarmed or (subsys == ERR_THRUST_LOSS and motors_stopped):
                sev = Severity.INFO
            elif (
                subsys == ERR_FAILSAFE_RADIO and ecode != 0 and ts is not None and continued_auto(log, ts, ts)
            ):
                # Copter flew the mission on (FS_OPTIONS continue in AUTO): the rcin check judges the loss.
                sev = Severity.WARN
            elif (
                subsys == ERR_FAILSAFE_RADIO
                and ecode != 0
                and ts is not None
                and (radio_failsafe_recovered(log, ts) or radio_failsafe_on_ground(log, ts))
            ):
                # The link came back and the vehicle flew on for minutes, or it stood on the ground: not what ended a flight.
                sev = Severity.WARN
            elif subsys == ERR_FAILSAFE_BATT and ts is not None and low_battery_failsafe(log, [ts]):
                # The ECode does not say which level fired; the battery's status line does.
                sev = Severity.WARN
            elif subsys == ERR_FAILSAFE_FENCE and ts is not None and fence_breach_landed(log, ts):
                # The fence did its job: the vehicle came back inside and landed.
                sev = Severity.WARN
            elif (
                subsys == ERR_THRUST_LOSS
                and ts is not None
                and (vtol_climbed(log, ts) or slowing_descent(log, ts) is not None)
            ):
                sev = Severity.WARN
            elif subsys in ERR_EKF and ts is not None and log.flight_state_logged:
                flying = log.flying_mask(np.array([ts]))
                if flying is not None and not flying[0]:
                    sev = Severity.WARN  # armed and still on the ground: nothing flew on that estimate yet
            kind = "failsafe/critical fault" if critical else "subsystem error"
            detail = (
                f" The vehicle could not switch to {mode_name(ecode, log.meta.vehicle_kind)}."
                if subsys == ERR_FLIGHT_MODE
                else ""
            )
            out.append(
                make_finding(
                    self.id,
                    sev,
                    f"Error: {name} (ECode {ecode})",
                    f"ERR logged a {kind} on subsystem {name} (Subsys {subsys}) with "
                    f"ECode {ecode}"
                    + (f" at {ts:.1f}s." if ts is not None else ".")
                    + detail
                    + (trigger_note(log, ts) if subsys == ERR_FAILSAFE_VIBE else "")
                    + (
                        " The vehicle was disarmed at the time, so it acted on nothing in flight."
                        if disarmed
                        else ""
                    )
                    + (
                        " This is a safety-critical failsafe/fault that directly affects flight safety."
                        if critical
                        else " Review the surrounding telemetry to understand the cause."
                    ),
                    recommendation=(
                        "Investigate the root cause before flying again; a critical failsafe "
                        "indicates the vehicle hit a hard safety limit."
                        if critical
                        else "Check the relevant subsystem (sensor/radio) for the cause of this error."
                    ),
                    time_start_s=ts,
                    message_types=["ERR"],
                    samples={"Subsys": subsys, "ECode": ecode},
                )
            )
        return out

    def _lane_switch(self, rec: dict, core: int) -> Finding:
        ts = float(rec["timestamp"]) if "timestamp" in rec else None
        return make_finding(
            self.id,
            Severity.INFO,
            f"EKF primary core changed to {core}",
            "ERR EKF_PRIMARY records which EKF core became primary"
            + (f" at {ts:.1f}s" if ts is not None else "")
            + ": its ECode is the new core number, not an error. A switch follows the healthier "
            "core; repeated switches are worth reading next to the EKF findings.",
            time_start_s=ts,
            message_types=["ERR"],
            samples={"Subsys": ERR_EKF_PRIMARY, "core": core},
        )

    # -- MODE: one INFO finding summarising the mode timeline -----------------

    def _mode_finding(self, log: FlightLog) -> list[Finding]:
        if not log.has("MODE"):
            return []
        names: list[str] = []
        first_ts: float | None = None
        last_ts: float | None = None
        for rec in log.get("MODE"):
            label = self._mode_label(rec, log.meta.vehicle_kind)
            if label is None:
                continue
            ts = float(rec["timestamp"]) if "timestamp" in rec else None
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            # Dedupe consecutive duplicates.
            if not names or names[-1] != label:
                names.append(label)
        if not names:
            return []
        timeline = " -> ".join(names)
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Flight mode timeline",
                f"Flight modes: {timeline} "
                f"({len(names)} distinct consecutive mode(s) across {log.count('MODE')} MODE record(s)).",
                time_start_s=first_ts,
                time_end_s=last_ts,
                message_types=["MODE"],
                samples={"mode_changes": len(names), "mode_records": log.count("MODE")},
            )
        ]

    @staticmethod
    def _mode_label(rec: dict, kind: str | None = None) -> str | None:
        """Decode a MODE record to a human-readable mode name.

        Prefer the numeric ``ModeNum`` decoded via the meta table; fall back to a
        string ``Mode`` field, then to the raw ``Mode`` number.
        """
        if "ModeNum" in rec and _is_number(rec["ModeNum"]):
            return mode_name(int(rec["ModeNum"]), kind)
        if "Mode" in rec:
            val = rec["Mode"]
            if isinstance(val, str) and val:
                return val
            if _is_number(val):
                return mode_name(int(val), kind)
        return None

    # -- EV: one INFO finding counting key lifecycle events -------------------

    def _event_finding(self, log: FlightLog) -> list[Finding]:
        if not log.has("EV"):
            return []
        key_counts: dict[str, int] = {}
        total = 0
        first_ts: float | None = None
        last_ts: float | None = None
        for rec in log.get("EV"):
            if "Id" not in rec or not _is_number(rec["Id"]):
                continue
            total += 1
            ts = float(rec["timestamp"]) if "timestamp" in rec else None
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            name = ev_name(int(rec["Id"]))
            if name in KEY_EVENT_NAMES:
                key_counts[name] = key_counts.get(name, 0) + 1
        if total == 0:
            return []
        if key_counts:
            parts = ", ".join(f"{k}x{v}" for k, v in sorted(key_counts.items()))
            detail = f"Key lifecycle events: {parts}."
        else:
            detail = "No key lifecycle events (ARMED/DISARMED/LAND) recorded."
        samples: dict[str, float] = {"ev_count": total}
        for k, v in key_counts.items():
            samples[f"ev_{k}"] = v
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Flight events summary",
                f"EV logged {total} event(s). {detail}",
                time_start_s=first_ts,
                time_end_s=last_ts,
                message_types=["EV"],
                samples=samples,
            )
        ]


def fence_breach_landed(log: FlightLog, ts: float) -> bool:
    """The fence breach at ``ts`` cleared (ECode 0) and that flight ended with a disarm on the ground."""
    cleared = any(
        r.get("Subsys") == ERR_FAILSAFE_FENCE and r.get("ECode") == 0 and float(r.get("timestamp", ts)) > ts
        for r in log.get("ERR")
    )
    ends = [
        (float(r["timestamp"]), int(r["Method"]))
        for r in log.get("ARM")
        if r.get("ArmState") == 0
        and _is_finite(r.get("Method"))
        and _is_finite(r.get("timestamp"))
        and float(r["timestamp"]) > ts
    ]
    if not cleared or not ends or not log.flight_state_logged:
        return False
    end, method = min(ends)
    return method != ARM_METHOD_CRASH and end not in {t for t, _ in inflight_disarms(log)}


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_finite(v: object) -> bool:
    return _is_number(v) and math.isfinite(float(v))  # type: ignore[arg-type]


def _mission_disarmed(log: FlightLog, t: float) -> bool:
    """Whether a mission's DO_AUX_FUNCTION item made the disarm at ``t`` (AUXF, Copter/Plane 4.1+)."""
    return any(
        r.get("source") == AUXF_SOURCE_MISSION
        and r.get("function") in DISARMING_AUX
        and abs(float(r.get("timestamp", np.inf)) - t) <= SAME_INSTANT_S
        for r in log.get("AUXF")
    )


def _airborne_at(log: FlightLog, t: float) -> bool:
    """The land detector had the vehicle flying just before ``t``, and it was not settling on the ground."""
    if not log.flight_state_logged:
        return False  # without a land detector record, a landing looks like flight
    flying = log.flying_mask(np.array([t - INFLIGHT_LOOKBACK_S]))
    if flying is None or not bool(flying[0]):
        return False
    # Copter writes LAND_COMPLETE_MAYBE (17) as it settles on the ground, so a disarm
    # right after touchdown (the pilot's switch) still reads "flying" a moment before; a
    # land event in the seconds before it means it was on the ground. Every disarm,
    # one in the air included, also writes 17 and 18 at its own instant, because
    # disarming sets the land state (ArduCopter/land_detector.cpp); those are not counted.
    land_events = [
        float(r["timestamp"])
        for r in log.get("EV")
        if r.get("Id") in (17, 18) and _is_number(r.get("timestamp"))
    ]
    if any(t - LAND_EVENT_WINDOW_S <= lt < t - SAME_INSTANT_S for lt in land_events):
        return False
    # A vehicle whose motors stop in the air falls. One near its arming height that kept it stood on the ground.
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    near = (tb >= t - STOOD_BEFORE_S) & (tb <= t + STOOD_AFTER_S)
    armed = [a for a, _ in log.armed_intervals() if a < t]
    if not armed or not near.any() or tb[near][-1] < t + STOOD_AFTER_S - 1.0:
        return True
    height = float(np.max(alt[near])) - float(np.interp(armed[-1], tb, alt))
    return not (np.ptp(alt[near]) < STOOD_ALT_M and height < DISARM_MIN_HEIGHT_M)


def inflight_disarms(log: FlightLog) -> list[tuple[float, int]]:
    """(time s, ARM.Method) of every disarm the land detector had not cleared (crash disarms excluded).

    Firmware without the ARM message (Copter up to 4.0) says only when it disarmed, not who did it: such a disarm counts
    when it dropped a vehicle flying under control.
    """
    from .power import lean_error_before

    if not log.has("ARM"):
        crashed = [float(r["timestamp"]) for r in log.get("ERR") if r.get("Subsys") == ERR_CRASH_CHECK]
        # Copter disarms as it releases the parachute (ArduCopter/crash_check.cpp, parachute_release).
        crashed += [
            t
            for r in log.get("EV")
            if r.get("Id") == EV_PARACHUTE_RELEASED
            and lean_error_before(log, t := float(r["timestamp"]))
            > CRASH_LEAN_DEG  # else it opened in good flight
        ]
        ends = [float(r["timestamp"]) for r in log.get("EV") if r.get("Id") == EV_DISARMED]
        return [
            (t, ARM_METHOD_UNKNOWN)
            for t in ends
            if _airborne_at(log, t)
            and _dropped_from_control(log, t) is not None
            and all(abs(t - c) > 1.0 for c in crashed)
        ]
    out: list[tuple[float, int]] = []
    for rec in log.get("ARM"):
        state, m_raw, ts = rec.get("ArmState"), rec.get("Method"), rec.get("timestamp")
        if (
            not (isinstance(m_raw, (int, float)) and isinstance(ts, (int, float)) and _is_number(state))
            or state != 0
        ):
            continue
        method, t = int(m_raw), float(ts)
        if method in ARM_METHODS_GROUND_OR_CRASH:
            continue
        if _airborne_at(log, t):
            out.append((t, method))
    return out
