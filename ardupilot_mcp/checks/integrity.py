# SPDX-License-Identifier: AGPL-3.0-only
"""Log integrity check.

This is a meta-check: it does not look at any DataFlash message stream, it
reports on the *trustworthiness of the log file itself* as determined by the
parser. ``log.meta.integrity`` is a :class:`LogIntegrity` enum:

* ``OK``        - the log was parsed cleanly and ends normally; nothing to flag.
* ``TRUNCATED`` - the byte stream ends abruptly (no clean shutdown record). This
  is the classic signature of a crash, brown-out or sudden power loss: the
  autopilot stopped writing mid-flight. Any diagnosis is then based on partial
  data, so downstream checks may be missing the most interesting final seconds.
* ``PARTIAL``   - the file was readable end-to-end, but the parser hit message(s)
  it could not decode, so some records were dropped. Results may be incomplete.

Both abnormal states are reported as WARN: they do not by themselves prove a
fault, but they tell the reader to treat the rest of the report as provisional.
The parser's own ``integrity_detail`` string (when present) is surfaced verbatim
in the evidence ``detail`` so a human can see exactly what the parser observed.
"""

from __future__ import annotations

from ..flight_log import FlightLog
from ..model import Finding, LogIntegrity, Severity
from .base import Check, register_check
from .util import make_finding

# Evidence.samples is dict[str, float], so the integrity state is encoded as a
# numeric flag (the human-readable state name lives in the explanation/detail).
_TRUNCATED_FLAG = 1.0
_PARTIAL_FLAG = 2.0
_UNKNOWN_FLAG = 9.0


@register_check
class IntegrityCheck(Check):
    id = "integrity"
    title = "Log integrity"
    category = "integrity"
    # Meta-check on the parse result itself - no message stream is required, so
    # it always runs (even on an otherwise empty/garbage log).
    requires: set[str] = set()
    # A telemetry log that ends while armed is the radio link or the ground station
    # stopping, not the vehicle losing power.
    sources = frozenset({"dataflash"})
    description = "Reports whether the log parsed cleanly, was truncated/partial, or stopped while armed."

    def run(self, log: FlightLog) -> list[Finding]:
        return self._parse_findings(log) + self._ended_armed(log)

    @staticmethod
    def _ended_armed(log: FlightLog) -> list[Finding]:
        """The recording stops while the vehicle is still armed (no DISARMED event).

        A normal flight ends with a disarm; a log that stops mid-armed is the
        signature of an in-flight power loss, brown-out or crash. Design choice: the
        last armed interval must reach the end of the log (within END_SLACK_S).
        """
        ivs = log.armed_intervals()
        if not ivs or log.meta.duration_s is None:
            return []
        from ..timeline import (
            ended_after_landing,
            log_ended_armed,
            stopped_under_control,
        )  # local: timeline imports the checks package

        controlled = stopped_under_control(log)
        shaking = not controlled and stopped_under_control(log, shaking=True)
        # A log recorded only while armed (LOG_DISARMED=0) with no arm/disarm record at all says nothing about how it
        # ended, unless it stops in the middle of the flight.
        recorded = log.has("EV") or log.has("ARM")
        if not (log_ended_armed(log, ivs) if recorded else controlled or shaking):
            return []
        start = ivs[-1][0]
        landed = ended_after_landing(log)
        return [
            make_finding(
                "integrity",
                Severity.INFO if landed else Severity.CRITICAL if controlled or shaking else Severity.WARN,
                "Recording ended while armed"
                + (
                    ", in the air and under control"
                    if controlled
                    else ", in the air and shaking"
                    if shaking
                    else ""
                ),
                (
                    f"The vehicle armed at t={start:.0f}s and the log stops at t={log.meta.duration_s:.0f}s "
                    "without a disarm. "
                    if recorded
                    else f"The log stops at t={log.meta.duration_s:.0f}s and holds no arming or disarming record. "
                )
                + (
                    "By then it had landed, so the power was most likely unplugged without disarming."
                    if landed
                    else "In its last second the vehicle was off the ground, followed its roll and pitch targets, did not "
                    "fall and was not jolted: this is not the end of a flight. If the file is complete, the autopilot stopped in "
                    "the air. Most often it lost its supply (battery lead, power module or its connector, regulator); a "
                    "firmware reset looks the same in the log, and so does a card that failed or was full."
                    if controlled
                    else "In its last second the vehicle was well above its takeoff height and still near its roll and pitch "
                    "targets, but it turned back and forth far faster than the controller asked for. A craft that shakes like that "
                    "breaks up or loses its supply in the air, so the recording most likely stopped with the crash."
                    if shaking
                    else "The file goes on after this point, but what follows could not be read, so this is where the reading "
                    "stopped and not where the recording did."
                    if log.meta.end_unread
                    else "A flight normally ends with a disarm, so the recording was cut while "
                    "the motors were armed — typical of an in-flight power loss, brown-out or crash."
                ),
                recommendation="Disarm before unplugging the battery."
                if landed
                else (
                    "First compare the file's size with the one on the autopilot: an incomplete download ends like this. Then "
                    "pull on and inspect the battery lead, the power module's solder joints and its cable to the autopilot, "
                    "and add a second supply. If the vehicle flew on, look for a second log written after a restart, and "
                    "check the SD card."
                    if controlled
                    else "Look for the cause of the shaking first: the oscillation and vibration findings, the rate gains and the "
                    "airframe. Then check the battery connector and the power module."
                    if shaking
                    else "Download the log again, or copy it straight from the SD card, and analyse the whole file."
                    if log.meta.end_unread
                    else "Look at the last seconds of the log (power, attitude, motor outputs); check battery "
                    "connector, power module and the SD card."
                ),
                # The event is the end of the recording, not the arming.
                time_start_s=log.meta.duration_s,
                time_end_s=log.meta.duration_s,
                message_types=["EV"] if recorded else ["ATT"],
                samples={"armed_at_s": round(start, 1), "log_end_s": round(log.meta.duration_s, 1)},
            )
        ]

    def _parse_findings(self, log: FlightLog) -> list[Finding]:
        integrity = log.meta.integrity
        detail = log.meta.integrity_detail

        # Clean parse: nothing to report.
        if integrity == LogIntegrity.OK:
            return []

        if integrity == LogIntegrity.TRUNCATED:
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Log is truncated",
                    (
                        "The log ends abruptly without a clean shutdown, so the recording was "
                        "cut short. This commonly follows a crash, brown-out or power loss, and "
                        "it means the diagnosis is based on partial data - the final moments of "
                        "the flight may be missing."
                    ),
                    recommendation=(
                        "Treat the rest of this report as provisional; the most relevant evidence "
                        "may be in the unrecorded final seconds. Check power wiring/battery and the "
                        "SD card for the cause of the abrupt stop."
                    ),
                    message_types=[],
                    samples={"truncated": _TRUNCATED_FLAG},
                    detail=detail,
                )
            ]

        if integrity == LogIntegrity.PARTIAL:
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Log parsed with errors",
                    (
                        "Some messages in the log could not be parsed and were dropped, so the "
                        "data set is incomplete. Findings (and their absence) may be unreliable "
                        "because the affected records were never seen by the checks."
                    ),
                    recommendation=(
                        "Treat the rest of this report as provisional. Re-download the log if "
                        "possible; a corrupted transfer or a firmware/parser mismatch can cause "
                        "undecodable messages."
                    ),
                    message_types=[],
                    samples={"partial": _PARTIAL_FLAG},
                    detail=detail,
                )
            ]

        # Defensive: an unknown integrity state should never silently pass.
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Log integrity unknown",
                (
                    f"The parser reported an unrecognised integrity state ({integrity!r}); "
                    "the log may not be fully trustworthy."
                ),
                message_types=[],
                samples={"unknown": _UNKNOWN_FLAG},
                detail=detail,
            )
        ]
