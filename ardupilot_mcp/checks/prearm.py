# SPDX-License-Identifier: AGPL-3.0-only
"""Startup & pre-arm message check.

ArduPilot writes human-readable status lines into the ``MSG`` message (field
``Message``) and, on some firmware/GCS combinations, ``STATUSTEXT`` (field
``Text``). Most of these are routine boot chatter (firmware/board banners, frame
detection, sensor initialisation, GPS auto-detect) that says nothing about the
health of the vehicle. A handful, however, are the firmware *itself* reporting a
configuration or health problem: pre-arm refusals, "not calibrated",
inconsistent sensors, mag anomalies, glitches, resets and failsafes.

This check surfaces the *notable* lines and filters out the routine ones, so the
diagnosis quotes exactly what the autopilot said about its own state. It is a
pure text classifier — no thresholds on numeric telemetry — so it always runs
(``requires`` is empty) and simply returns ``[]`` when nothing notable was said.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import height_over_takeoff
from .base import Check, register_check
from .events import EV_PARACHUTE_RELEASED, refused_mode_at
from .firmware import verdict_for
from .health import health_owns
from .position_setup import NEED_POSITION, no_position_setup
from .util import make_finding

# Substrings (case-insensitive) that mark a line as worth surfacing. Order does
# not matter for detection; severity is decided separately below.
NOTABLE_TOKENS: tuple[str, ...] = (
    "arm:",  # also covers the firmware's "PreArm:" tag
    "not calibrated",
    "inconsistent",
    "unhealthy",
    "ground mag anomaly",
    "error",
    "bad ",
    "failed",
    "failsafe",
    " reset",
    "glitch",
    "denied",
    "takeoff blocked",
    # The firmware lost a part of itself, whenever it says so: AP_NavEKF2/3, AC_PolyFence_loader, AP_MotorsUGV, AP_Logger, AP_Scripting,
    # AP_Generator_IE_FuelCell, AP_ExternalAHRS_InertialLabs, ArduSub/failsafe.cpp (Copter-4.0, 4.3, 4.5 and master).
    "not enough memory",
    "insufficent memory",  # spelled so in lua_scripts.cpp
    "fence corrupt",
    "unable to setup motor",
    "unable to setup yaw",
    "stuck thread",
    "io thread died",
    "no io thread heartbeat",
    "logging stopped",
    "exceeded time limit",
    "not healthy",
    "s failure",  # "ILAB: Gyros failure"
    "r failure",  # "ILAB: GNSS receiver failure", not "Airspeed sensor 1 failure", which the sensors check counts
    " critical!",  # "Internal pressure critical!"
)

# What the firmware says at MAV_SEVERITY_WARNING or above when it gives up, ends or takes over something in the air (Copter-4.6.3
# sources: ArduCopter/events.cpp, mode_auto.cpp, mode_rtl.cpp; ArduPlane/parachute.cpp, is_flying.cpp, takeoff.cpp, tailsitter.cpp;
# AP_SmartRTL, AC_PrecLand, AP_AdvancedFailsafe, AP_Mission, AP_ICEngine, AP_MotorsHeli_RSC, AP_Quicktune). Read only in flight.
# Those of them that end the flight or take its thrust or its landing gear away are a warning.
IN_FLIGHT_WARN_TOKENS: tuple[str, ...] = (
    "terminating due to",
    "crash detected",
    "parachute: released",
    "governor fault",
    "engine stop",
    "max crank attempts",
    "gear was not deployed",
    "deepstall: invalid data",
    "is powering off",
)
IN_FLIGHT_TOKENS: tuple[str, ...] = (
    *IN_FLIGHT_WARN_TOKENS,
    # The attitude or the position estimate changed its source: AP_AHRS.cpp, AP_NavEKF2/3_Control.cpp. A note only: of the labelled
    # logs with DCM in the air as many have another cause as have one in the GPS or the EKF, and those carry its own finding.
    "ahrs: dcm active",
    "stopped aiding",
    "no terrain data",
    "target not received",
    "failing to level",
    "smartrtl deactivated",
    "smartrtl unavailable",
    "trying rtl mode",
    "trying land mode",
    "parachute:",
    "precland: target lost",
    "not allowed in this mode",
    "not available in",
    "quicktune aborted",
    "hard landing detected",
    "unable to start",
    "unable to restart landing",
    "missing takeoff cmd",
    "takeoff waypoint required",
    "timeout auto",
    "done, timeout",
    "terrain data missing",
    "avoid: performing action",
    "mission changed, restarted",
)

# A line of the firmware's own failure, whenever it comes (the end of NOTABLE_TOKENS).
FAILURE_TOKENS = NOTABLE_TOKENS[NOTABLE_TOKENS.index("not enough memory") :]

# Of the notable lines, these signals make it a WARN (a real config/health
# problem the firmware refused to ignore). Everything else notable is INFO
# (anomaly auto-corrected, re-alignment, reset, informational failsafe).
WARN_TOKENS: tuple[str, ...] = (
    "error",
    "failed",
    "bad ",
    "denied",
    "not calibrated",
    "takeoff blocked",
    *FAILURE_TOKENS,
)

# Substrings (case-insensitive) that mark a line as ROUTINE boot chatter to be
# ignored even if it happened to brush a notable token.
ROUTINE_TOKENS: tuple[str, ...] = (
    "initialis",
    "initializ",
    "alignment complete",
    " ready",
    "detected as",
    "rcout",
    "rcin",
    "frame:",
    "param space",
    "u-blox",
    "gps 1:",
    "gps 2:",
)

# Refusals that report what the operator set on the ground: the safety button, the stop and disarm switches, the
# transmitter or ground station switched off, the motor interlock, a compass calibration, a mode or a mission the vehicle cannot arm
# with, and a pack the flight has used up. Of the 37 forum logs with one of the last five 13 are healthy flights. AP_Arming runs its checks only while
# disarmed, so one that first comes after the last flight tells how the vehicle was put away and nothing about that flight.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_Arming/AP_Arming.cpp
_PUT_AWAY = re.compile(
    r"arm: *(hardware safety switch|motors? emergency stopped|disarm switch on|(radio|gcs) failsafe on|"
    r"throttle below failsafe|.*mode not armable|motor interlock enabled|compass calibrat|in landing sequence|auto (missing|not in)|"
    r"(prearm: *)?battery (failsafe|\d+ (below minimum|low voltage|low capacity|voltage )))",
    re.IGNORECASE,
)

# Maximum number of findings emitted, and again for the IN_FLIGHT_TOKENS lines that come after them; if more distinct
# notable lines exist we note the overflow on the last finding.
MAX_FINDINGS = 6

TOOK_OFF_M = 1.5  # design choice, as flights.FLEW_M

# Matches an 8-hex-digit token (board id / silicon serial words).
_HEX8 = re.compile(r"\b[0-9a-fA-F]{8}\b")


def _is_routine(low: str) -> bool:
    """True if a (lowercased) line is routine boot chatter to ignore."""
    if _is_arming_failure(low):
        # "PreArm: Compass calibrated requires reboot", "Arm: GPS not ready": the
        # routine tokens below would otherwise swallow a refusal to arm.
        return False
    # "RCInput: Failed to initialise RC function", "Failed to initialize DSP engine": not the "initialised" of a normal boot.
    # A line that starts with SRC= was relayed from another MAVLink system (gh20710_0).
    if "failed to initiali" in low and not low.startswith("src="):
        return False
    for tok in ROUTINE_TOKENS:
        if tok in low:
            return True
    # "calibrated" alone (e.g. "Compass calibrated") is routine, but
    # "not calibrated" is a real problem -> only routine WITHOUT "not ".
    if "calibrated" in low and "not " not in low:
        return True
    # "EKF ... IMU ... initial ..." boot lines (e.g. "initial yaw alignment").
    if "ekf" in low and "imu" in low and "initial" in low:
        return True
    # Board-id / silicon-serial lines: two or more 8-hex-digit tokens, or a
    # line that is mostly hex.
    if len(_HEX8.findall(low)) >= 2:
        return True
    return False


def _in_flight(log: FlightLog, text: str, ts: float | None) -> bool:
    # Plane::crash_detection_update asks for "armed and no longer flying" itself, so at that line the flying state is always off.
    if ts is not None and text.strip().lower().startswith(("crash detected", "hard landing detected")):
        return log.was_armed_at(ts)
    # Without a take-off record every armed moment would count as flight (forum log 65562_0 never took off).
    airborne = log.flying_mask(np.array([ts])) if ts is not None and log.flight_state_logged else None
    return airborne is not None and bool(airborne[0]) and not _is_arming_failure(text.strip().lower())


def _gives_up(low: str) -> bool:
    # Plane also says "No Crash Detected!".
    return any(tok in low for tok in IN_FLIGHT_TOKENS) and not low.startswith("no ")


def _is_notable(low: str) -> bool:
    return any(tok in low for tok in NOTABLE_TOKENS)


# Arming-check failures are sent as "PreArm: <reason>" while the checks run before
# arming and "Arm: <reason>" when an arm attempt is refused, both at MAV_SEVERITY_CRITICAL
# (AP_Arming::check_failed, libraries/AP_Arming/AP_Arming.cpp). Only the prefix, not the
# word anywhere in a line, marks one.
ARMING_FAILURE_PREFIXES = ("prearm:", "arm:")
# An ARM record this close to an arm edge is that arm's record.
ARM_RECORD_SLACK_S = 1.0


def _is_arming_failure(low: str) -> bool:
    return low.lstrip().startswith(ARMING_FAILURE_PREFIXES)


def _severity(low: str, in_flight: bool) -> Severity:
    if _is_arming_failure(low) or (in_flight and any(tok in low for tok in IN_FLIGHT_WARN_TOKENS)):
        return Severity.WARN
    return Severity.WARN if any(tok in low for tok in WARN_TOKENS) else Severity.INFO


@register_check
class StartupMessagesCheck(Check):
    id = "prearm"
    title = "Startup & pre-arm messages"
    category = "config"
    requires: set[str] = set()  # always runs; reads MSG/STATUSTEXT text directly
    description = "Notable startup / pre-arm status lines the firmware logged in MSG/STATUSTEXT."

    def run(self, log: FlightLog) -> list[Finding]:
        notable = self._collect_notable(log)
        if not notable:
            return []

        total = len(notable)
        armed = log.armed_intervals()
        # A long list of startup lines must not push out what the firmware gave up in the air.
        up = [_in_flight(log, text, ts) for text, ts, _ in notable]
        gave_up = [i for i, (text, _, _) in enumerate(notable) if up[i] and _gives_up(text.lower())]
        others = [i for i in range(total) if i not in gave_up]
        kept = {*others[:MAX_FINDINGS], *gave_up[:MAX_FINDINGS]}
        capped = [(*notable[i], up[i]) for i in sorted(kept)]
        findings: list[Finding] = []
        arms = _arm_times(log)
        for idx, (text, ts, sev, in_flight) in enumerate(capped):
            label = self._label(text)
            cleared = _cleared_by(text, ts, arms, log)
            if _blocks_takeoff(text) and _took_off_after(log, ts):
                sev = Severity.INFO
            put_away = (
                cleared is None
                and ts is not None
                and bool(arms)
                and max(arms) < ts
                and bool(_PUT_AWAY.search(text))
            )
            if cleared is not None or put_away:
                sev = Severity.INFO
            kind = "warning" if sev is Severity.WARN else "note"
            explanation = f'The firmware logged: "{text}". ' + (
                "Copter holds the motors at idle until every ESC reports an RPM between TKOFF_RPM_MIN and TKOFF_RPM_MAX, and it never "
                "left the ground after this. Compare ESC.RPM of each motor with those limits; no ESC record at all means no "
                "telemetry. TKOFF_RPM_MIN 0 switches the check off."
                if sev is Severity.WARN and _blocks_takeoff(text)
                else "This is a pre-arm / configuration / health message the autopilot "
                "emitted itself; review it before flying."
                if sev is Severity.WARN
                else f"The vehicle armed {f'at {cleared:.1f} s' if ts is not None and cleared > ts else 'after it'}"
                ", and the firmware arms only once every check it runs "
                "passes, so the condition had cleared; it says nothing about the flight that followed."
                if cleared is not None
                else "It first came after the last flight in this log and reports a switch, a link, a mode or the used pack as the vehicle "
                "stood on the ground. If that switch or failsafe ended the flight, look at the finding about it."
                if put_away
                else "It came in flight: look at what the vehicle did then."
                if in_flight
                else "This is a status note the autopilot emitted; usually informational "
                "(an anomaly it auto-corrected, a reset, or an info-level event)."
            )
            landed = not in_flight and ts is not None and bool(armed) and ts > armed[-1][1]
            samples: dict[str, float] = {"notable_messages": total}
            is_last = idx == len(capped) - 1
            if is_last and total > len(capped):
                explanation += (
                    f" ({total} notable startup/pre-arm message(s) found; showing the first {len(capped)}.)"
                )
                samples["shown"] = len(capped)
            findings.append(
                make_finding(
                    self.id,
                    sev,
                    f"{'In-flight' if in_flight else 'After-flight' if landed else 'Startup'} {kind}: {label}",
                    explanation,
                    time_start_s=ts,
                    message_types=["MSG"],
                    samples=samples,
                )
            )
        return findings

    def _collect_notable(self, log: FlightLog) -> list[tuple[str, float | None, Severity]]:
        """Distinct notable lines, earliest timestamp, in first-seen order."""
        # Map normalised text -> (original text, earliest timestamp, severity).
        seen: dict[str, list] = {}
        order: list[str] = []
        ev_parachute = any(r.get("Id") == EV_PARACHUTE_RELEASED for r in log.get("EV"))
        for text, ts in self._iter_text(log):
            stripped = text.strip()
            if not stripped:
                continue
            low = stripped.lower()
            if not _is_notable(low) and not (_gives_up(low) and _in_flight(log, stripped, ts)):
                continue
            if verdict_for(stripped) is not None:
                continue  # reported by the firmware-verdicts check
            if ts is not None and refused_mode_at(log, stripped, ts):
                continue  # reported by the events check, with the mode and the reason
            if NEED_POSITION in low and no_position_setup(log) is not None:
                continue  # the param_audit check names the setting behind it
            if health_owns(stripped):
                continue  # internal errors and watchdog lines: the health check decodes them
            if _is_arming_failure(low) and not low.split(":", 1)[1].strip():
                continue  # a bare "PreArm:" (the reason went out in a separate line)
            if _is_routine(low):
                continue
            key = stripped
            if key not in seen:
                in_flight = _gives_up(low) and _in_flight(log, stripped, ts)
                sev = _severity(low, in_flight)
                if low == "parachute: released" and ev_parachute:
                    sev = Severity.INFO  # Copter disarms with it, and the events check says so
                seen[key] = [stripped, ts, sev]
                order.append(key)
            else:
                # Keep the earliest timestamp for a repeated line.
                prev_ts = seen[key][1]
                if ts is not None and (prev_ts is None or ts < prev_ts):
                    seen[key][1] = ts
        return [tuple(seen[k]) for k in order]

    @staticmethod
    def _iter_text(log: FlightLog):
        """Yield (text, timestamp) from MSG (Message) and STATUSTEXT (Text)."""
        for rec in log.get("MSG"):
            val = rec.get("Message")
            if isinstance(val, str):
                ts = float(rec["timestamp"]) if "timestamp" in rec else None
                yield val, ts
        for rec in log.get("STATUSTEXT"):
            val = rec.get("Text")
            if isinstance(val, str):
                ts = float(rec["timestamp"]) if "timestamp" in rec else None
                yield val, ts

    @staticmethod
    def _label(text: str) -> str:
        """Short label for the finding title (the message, trimmed)."""
        clean = text.strip().replace("\r", " ").replace("\n", " ")
        clean = " ".join(clean.split())
        return clean if len(clean) <= 80 else clean[:77] + "..."


def _blocks_takeoff(text: str) -> bool:
    return text.strip().lower().startswith("takeoff blocked")


def _took_off_after(log: FlightLog, ts: float | None) -> bool:
    """Whether the vehicle rose TOOK_OFF_M after ``ts``; True without a barometer to tell."""
    t = log.times("ATT")
    height = height_over_takeoff(log, t) if t.size else None
    return height is None or bool((height[t > (ts or 0.0)] >= TOOK_OFF_M).any())


def _arm_times(log: FlightLog) -> list[float]:
    """When the vehicle armed, from the armed intervals."""
    return [a for a, _ in log.armed_intervals()]


def _cleared_by(text: str, ts: float | None, arms: list[float], log: FlightLog) -> float | None:
    """The arming time that cleared an arming refusal logged before it, else None.

    The firmware sends a "PreArm:"/"Arm:" refusal only for a check it runs, and arms only once
    every check it runs passes (AP_Arming::arm), so a refusal followed by an arm had cleared,
    whatever ARMING_CHECK leaves out. A forced arm (ARM.Forced 1, the GCS skipping the checks)
    clears nothing.
    """
    if ts is None or not _is_arming_failure(text.strip().lower()):
        return None
    # >=: a log opening on the refusal starts its armed span there (FlightLog._opening_arm_time).
    later = [a for a in arms if a >= ts]
    if not later:
        return None
    forced = [
        r.get("Forced")
        for r in log.get("ARM")
        if r.get("ArmState") == 1 and abs(float(r.get("timestamp", -1e9)) - later[0]) <= ARM_RECORD_SLACK_S
    ]
    return None if 1 in forced else later[0]
