# SPDX-License-Identifier: AGPL-3.0-only
"""One event, one finding.

A single in-flight event reaches the log several ways. A radio failsafe is an ERR
FAILSAFE_RADIO record, a MODE change with reason "radio failsafe", and the loss of RC
input itself. The events and firmware checks echo the first two, and the RC check
measures the third. Reported separately, the same event fills the top of the report
three times and pushes the next, different problem down.

This pass merges echoes into the finding that measured the event:

* Each finding gets a *topic* (radio, battery, GCS link, GPS, EKF, EKF lane switch, vibration,
  thrust loss, yaw imbalance, crash). For the specific checks the topic follows from the check; for the events and
  firmware checks from the ERR subsystem, ModeReason or verdict the finding carries; for
  in-flight status lines (prearm check) from their text.
* An echo (events/firmware/status line) that starts within ``MERGE_SLACK_S`` of a specific
  finding of the same topic is absorbed into it: the specific finding keeps its evidence,
  takes the higher severity, starts at the echo if the echo came first, and lists the echo
  under ``related``. An INFO finding only takes in INFO echoes.
* Echoes with no specific finding to join collapse into one echo of their topic when they
  fall within ``MERGE_SLACK_S`` of it (one failsafe, logged as ERR + MODE): the firmware's own
  message if there is one, as it names more than the ERR record, else the first.

* Once the findings are linked, a warning that repeats with the same title, the same explanation by
  another finding and the same side of the impact joins its first occurrence (``join_repeats``). So does a
  critical ERR record the firmware wrote again.

* In the ranked list a finding that says the same of another EKF core, IMU or vibration axis joins the first of them
  (``join_twins``). So does the other axis of a plane's attitude loss, when it names the first and no cause of its own.

Nothing is dropped: every absorbed finding is named in ``related`` with its time.
"""

from __future__ import annotations

import math
import re

from .checks.ekf import LANE_BARO_TITLE
from .checks.motors import YAW_PAIR_TITLE
from .checks.prearm import BLOCKED_TITLES
from .model import Finding, Severity

# Design choice: an echo belongs to an event when it starts within this many seconds of
# the event's evidence window. Firmware failsafes act within a second or two of the
# condition they report; 5 s covers that with margin without joining separate events.
MERGE_SLACK_S = 5.0
# The battery failsafe fires only after the voltage has stayed below its threshold for
# BATT_LOW_TIMER seconds (default 10, AP_BattMonitor_Params.cpp), so its ERR and mode change
# trail the measured threshold crossing by that much.
BATT_LOW_TIMER_DEFAULT_S = 10.0

# Checks that measure a topic directly (they own the merged finding).
_SPECIFIC: dict[str, str] = {
    "thrust_loss": "thrust_loss",
    "rcin": "radio",
    "gps": "gps",
    "vibration": "vibration",
    "ekf": "ekf",
}
# power reports battery and board-voltage findings; only the battery ones share a topic
# with the battery failsafe.
_POWER_BATTERY = "battery"
# The ekf check's own lane-switch finding (from XKF4.PI) and the events check's
# ERR EKF_PRIMARY records describe the same switches.
_LANE = "ekf_lane"
_EKF_LANE_TITLE = "EKF primary core changed (lane switch)"

# The motors check measures the yaw torque the firmware's "Yaw Imbalance" message is about.
_YAW_IMBALANCE_TITLES = (YAW_PAIR_TITLE, "Yaw imbalance: constant yaw correction in flight")

# ERR subsystem -> topic (ardupilot_meta.ERR_SUBSYSTEMS, AP_Logger.h LogErrorSubsystem).
_ERR_TOPICS: dict[int, str] = {
    2: "radio",  # RADIO
    5: "radio",  # FAILSAFE_RADIO
    6: "battery",  # FAILSAFE_BATT
    7: "gps",  # FAILSAFE_GPS
    8: "gcs",  # FAILSAFE_GCS
    9: "fence",  # FAILSAFE_FENCE
    11: "gps",  # GPS
    12: "crash",  # CRASH_CHECK
    16: "ekf",  # EKFCHECK
    17: "ekf",  # FAILSAFE_EKFINAV
    23: "terrain",  # FAILSAFE_TERRAIN
    24: _LANE,  # EKF_PRIMARY
    25: "thrust_loss",  # THRUST_LOSS_CHECK
    29: "vibration",  # FAILSAFE_VIBE
    30: "internal_error",  # INTERNAL_ERROR
    31: "ekf",  # DEADRECKON_FAILSAFE
}
# ModeReason -> topic (checks/firmware.FAILSAFE_REASONS, AP_Vehicle/ModeReason.h).
_MODE_REASON_TOPICS: dict[int, str] = {
    3: "radio",
    4: "battery",
    5: "gcs",
    6: "ekf",
    7: "gps",
    10: "fence",
    11: "terrain",
    19: "crash",
    50: "ekf",
}
# Firmware verdict title (checks/firmware.VERDICTS) -> topic. A test keeps these in step
# with VERDICTS, so a reworded title cannot silently turn merging off.
VERDICT_TOPICS: dict[str, str] = {
    "Firmware detected a crash and disarmed": "crash",
    "EKF failsafe changed the flight mode": "ekf",
    "Firmware reported EKF variance": "ekf",
    "Firmware switched on vibration compensation": "vibration",
    "Firmware reported a GPS glitch or compass error": "gps",
    "Firmware fell back to dead reckoning": "ekf",
    "Firmware triggered a radio failsafe": "radio",
    "Radio failsafe: the mission continued": "radio",
    "Radio failsafe: no action taken": "radio",
    "Firmware triggered a battery failsafe": "battery",
    "Firmware triggered a GCS failsafe": "gcs",
    "Firmware detected VTOL thrust loss": "thrust_loss",
    "Firmware reported a yaw imbalance": "yaw_imbalance",
}
# The prearm check also surfaces in-flight status lines; their text is free-form.
_STATUS_TEXT_TOPICS: tuple[tuple[str, str], ...] = (
    ("radio failsafe", "radio"),
    ("battery failsafe", "battery"),
    ("gcs failsafe", "gcs"),
    ("gps glitch", "gps"),
    ("ekf failsafe", "ekf"),
    ("ekf variance", "ekf"),
    ("terrain data missing", "terrain"),
    ("stopped aiding", "ekf"),
    ("dcm active", "ekf"),
    ("vibration compensation", "vibration"),
)
_ECHO_CHECKS = ("events", "firmware", "prearm")


def topic(f: Finding) -> str | None:
    """The event topic a finding reports, or None if it is not merged with others."""
    if f.check_id == "ekf" and f.title in (_EKF_LANE_TITLE, LANE_BARO_TITLE):
        return _LANE
    if f.check_id in _SPECIFIC:
        return _SPECIFIC[f.check_id]
    if f.check_id == "motors":
        return "yaw_imbalance" if f.title in _YAW_IMBALANCE_TITLES else None
    if f.check_id == "power":
        return _POWER_BATTERY if f.title.lower().startswith("battery") else None
    s = f.evidence.samples
    if f.check_id == "health":
        return "internal_error" if "internal_error_mask" in s else None
    if f.check_id == "events":
        sub = s.get("Subsys")
        return _ERR_TOPICS.get(int(sub)) if sub is not None else None
    if f.check_id == "firmware":
        rsn = s.get("mode_reason")
        if rsn is not None:
            return _MODE_REASON_TOPICS.get(int(rsn))
        return VERDICT_TOPICS.get(f.title)
    if f.check_id == "prearm":
        if f.title.startswith(BLOCKED_TITLES):
            return None  # what kept it from arming is an answer of its own
        low = f.title.lower()
        return next((t for key, t in _STATUS_TEXT_TOPICS if key in low), None)
    return None


def _window(f: Finding) -> tuple[float, float] | None:
    t0 = f.evidence.time_start_s
    if t0 is None:
        return None
    t1 = f.evidence.time_end_s
    return t0, (t1 if t1 is not None and t1 >= t0 else t0)


def _near(echo: Finding, host: Finding, lag: float = 0.0) -> float | None:
    """Distance (s) from the echo's start to the host's window, or None if beyond the slack.

    ``lag`` is how long after the measured condition the firmware acts on it (an echo may
    trail the host's window by that much more).
    """
    ew, own = _window(echo), _window(host)
    if ew is None or own is None:
        return None
    near = [d for hw in (own, *host._windows) if (d := _distance(ew[0], hw, lag)) is not None]
    return min(near, default=None)


def _distance(t: float, hw: tuple[float, float], lag: float) -> float | None:
    if hw[0] <= t <= hw[1]:
        return 0.0
    if t < hw[0]:
        d = hw[0] - t
        return d if d <= MERGE_SLACK_S else None
    d = t - hw[1]
    return d if d <= MERGE_SLACK_S + lag else None


# Among echoes of one event, which one carries the merged finding: the firmware's message,
# then the ERR record and mode change, then a status line.
_ECHO_RANK = {"firmware": 2, "events": 1, "prearm": 0}


def _rank(f: Finding) -> int:
    if topic(f) == "fence":  # the ERR record tells which fence, the mode change does not
        return int(f.check_id == "events")
    return _ECHO_RANK.get(f.check_id, 0)


MAX_REPEATS_LISTED = 10  # design choice: the forum report prints every line


def _time_of(at: str) -> float:
    found = re.match(r" at t=(-?[\d.]+)s", at)
    return float(found[1]) if found else -math.inf


def fold_related(related: list[str], capped: bool = False) -> list[str]:
    """The records a finding explains, one that repeats once with its count: 37984_0 has 240 radio failsafes.

    ``capped`` keeps the first MAX_REPEATS_LISTED lines, for a finding that repeats itself. Counted first: what is cut off
    still belongs to the count and the last time.
    """
    times: dict[str, list[str]] = {}
    for text in related:
        what, at, when = text.partition(" at t=")
        times.setdefault(what, []).append(at + when)
    lines = []
    for what, whens in times.items():
        first, last = min(whens, key=_time_of), max(whens, key=_time_of)
        lines.append(
            what + first + (f" ({len(whens)} times{', last' + last if last else ''})" if whens[1:] else "")
        )
    more = len(lines) - MAX_REPEATS_LISTED
    return [*lines[:MAX_REPEATS_LISTED], f"and {more} more"] if capped and more > 0 else lines


def _absorb(host: Finding, echo: Finding) -> None:
    when = f" at t={echo.evidence.time_start_s:.1f}s" if echo.evidence.time_start_s is not None else ""
    host.related.append(f"{echo.check_id}: {echo.title}{when}")
    host.related.extend(echo.related)
    if echo.severity.rank > host.severity.rank:
        host.severity = echo.severity
    for m in echo.evidence.message_types:
        if m not in host.evidence.message_types:
            host.evidence.message_types.append(m)
    # An echo that came first (within the slack) is when the event began: the firmware
    # acted before the measured symptom crossed its threshold. The end is kept: an
    # aggregated echo (a mode change repeated through the flight) would stretch it to the
    # last repeat, and later echoes would chain onto the stretched window.
    t_echo, t_host = echo.evidence.time_start_s, host.evidence.time_start_s
    # For a loss counted through the flight, the firmware's own count covers the short ones between its windows (135872_0).
    if host._windows and (counted := _window(echo)) is not None:
        host._windows.append(counted)
    # Not a "GPS Glitch cleared": that is the end of the event before (88482_0).
    began = "cleared" not in echo.title.lower()
    if began and t_echo is not None and t_host is not None and t_host - MERGE_SLACK_S <= t_echo < t_host:
        host.evidence.time_start_s = t_echo


def merge_duplicates(findings: list[Finding], params: dict[str, float] | None = None) -> list[Finding]:
    """Findings with each event's echoes folded into the finding that measured it (order kept)."""
    params = params or {}
    # Either pack's failsafe may be the one that fired (BATT_ / BATT2_LOW_TIMER).
    timers = [params.get(k) for k in ("BATT_LOW_TIMER", "BATT2_LOW_TIMER")]
    lags = {"battery": max((float(v) for v in timers if v is not None), default=BATT_LOW_TIMER_DEFAULT_S)}
    hosts: dict[str, list[Finding]] = {}
    for f in findings:
        t = topic(f)
        if t is not None and f.check_id not in _ECHO_CHECKS and _window(f) is not None:
            hosts.setdefault(t, []).append(f)

    absorbed: set[int] = set()
    echo_hosts: dict[str, list[Finding]] = {}
    echoes = [f for f in findings if f.check_id in _ECHO_CHECKS and topic(f) is not None]
    echoes.sort(
        key=lambda f: f.evidence.time_start_s if f.evidence.time_start_s is not None else float("inf")
    )
    for e in echoes:
        t = topic(e)
        assert t is not None
        # An INFO finding (a lane switch, a minor clip count) measures no problem, so it only
        # takes in INFO echoes: a failsafe would inherit a title that understates it.
        candidates = [
            h for h in hosts.get(t, []) if h.severity != Severity.INFO or e.severity == Severity.INFO
        ]
        near = [(d, h) for h in candidates if (d := _near(e, h, lags.get(t, 0.0))) is not None]
        if near:
            # The most severe nearby measurement, then the closest one.
            _, host = min(near, key=lambda dh: (-dh[1].severity.rank, dh[0]))
            _absorb(host, e)
            absorbed.add(id(e))
            continue
        prior = [(d, h) for h in echo_hosts.get(t, []) if (d := _near(e, h)) is not None]
        if prior:
            host = min(prior, key=lambda dh: dh[0])[1]
            if _rank(e) > _rank(host):
                # The firmware's own message names more than its ERR record (the suspect motor,
                # the failsafe action), so it carries the merged finding.
                _absorb(e, host)
                absorbed.add(id(host))
                hosts_t = echo_hosts[t]
                hosts_t[hosts_t.index(host)] = e
            else:
                _absorb(host, e)
                absorbed.add(id(e))
            continue
        if _window(e) is not None:
            echo_hosts.setdefault(t, []).append(e)
    return [f for f in findings if id(f) not in absorbed]


_AXES = re.compile(r"(?<=^Elevated )(Vibe[XYZ](?:, | and )?)+(?= vibration)")
_LOST_AXIS = re.compile(r"(?<=^Attitude tracking failure \()(roll|pitch)(?=\)$)")
# The part of a title that tells one core or IMU from another.
_UNIT = re.compile(r" \((?:core |IMU)\d+\)$")


def join_twins(findings: list[Finding]) -> list[Finding]:
    """The ranked findings with those of another EKF core, IMU or axis joined to the first that says the same, when they overlap."""
    kept: list[Finding] = []
    joined: list[tuple[str, Finding]] = []  # each title that is gone, and the finding that has it now
    for f in findings:
        host = next((h for h in kept if _is_twin(f, h)), None)
        if host is None:
            kept.append(f)
            continue
        joined += [(f.title, host), (host.title, host)]
        at = f.evidence.time_start_s
        host.related += [
            f"{f.check_id}: {f.title}{f' at t={at:.1f}s' if at is not None else ''} ({f.explanation.split('. ', 1)[0]})",
            *f.related,
        ]
        host._twins += [(t, f.title) for t in (at, *f._repeats_s) if t is not None]
        if f.severity == host.severity:
            # The line names every axis that shook as hard, and has what only the other one is advised.
            axes = sorted(set(re.findall("Vibe[XYZ]", host.title + f.title)))
            host.title = _AXES.sub(re.sub(", (?=Vibe.$)", " and ", ", ".join(axes)), host.title)
            if _is_second_axis(f, host):
                host.title = _LOST_AXIS.sub("roll and pitch", host.title)
            told = host.recommendation or ""
            more = [s for s in re.split(r"(?<=[.]) ", f.recommendation or "") if s not in told]
            host.recommendation = " ".join([told, *more]).strip() or None
    titles = {f.title for f in kept}
    renamed = {title: host.title for title, host in joined if title not in titles}
    for f in kept:
        f.explained_by = [e for e in dict.fromkeys(renamed.get(e, e) for e in f.explained_by) if e != f.title]
    return kept


def _is_second_axis(f: Finding, host: Finding) -> bool:
    """Whether a plane's attitude loss is the other axis of the loss ``host`` reports, with no cause of its own."""
    return (
        bool(_LOST_AXIS.search(f.title) and _LOST_AXIS.search(host.title))
        and host.title in f.explained_by
        and set(f.explained_by) <= {host.title, *host.explained_by}
        and f.after_impact == host.after_impact
        and f.severity.rank <= host.severity.rank
    )


def _is_twin(f: Finding, host: Finding) -> bool:
    if _is_second_axis(f, host):
        return True
    name = _UNIT.sub("", _AXES.sub("", f.title))
    if name == f.title or name != _UNIT.sub("", _AXES.sub("", host.title)) or f.title == host.title:
        return False
    if (f.check_id, f.after_impact, f.explained_by) != (host.check_id, host.after_impact, host.explained_by):
        return False
    a, b = _window(f), _window(host)
    together = a is None or b is None or (a[0] - b[1] <= MERGE_SLACK_S and b[0] - a[1] <= MERGE_SLACK_S)
    return together and f.severity.rank <= host.severity.rank


def _repeat_size(f: Finding) -> float:
    """How large a repeat is: the angle, distance or difference a startup message names, or the length of a logging gap; else 0.

    Any other number in a message is an instance, a limit or a value that is worse when it is small (a voltage).
    """
    if f.check_id == "prearm":
        return max(
            (
                float(a or b)
                for a, b in re.findall(r"(\d+(?:\.\d+)?) ?(?:deg|m)\b|(?:diff:|too high \()(\d+)", f.title)
            ),
            default=0.0,
        )
    return f.evidence.samples.get("gap_s", 0.0)


def join_repeats(findings: list[Finding]) -> list[Finding]:
    """Findings with each repeated warning (the same ERR record again, another logging gap) joined to its first one.

    Of the critical ones and the notes only the firmware's ERR records: a second measured failure is an event of its own.
    A startup message that says the same with another number (an angle, a count) is the same one.
    """
    seen: dict[tuple, list[Finding]] = {}
    joined: set[int] = set()
    # Checks may list their findings by size, not by time.
    for f in sorted(findings, key=lambda f: f.evidence.time_start_s or 0.0):
        again = f.severity == Severity.WARN or (f.check_id == "events" and "Subsys" in f.evidence.samples)
        title = re.sub(r"\d+(\.\d+)?", "#", f.title) if f.check_id == "prearm" else f.title
        if again and f.evidence.time_start_s is not None:
            seen.setdefault(
                (f.severity, f.check_id, title, f.after_impact, tuple(f.explained_by)), []
            ).append(f)
    for host, *repeats in seen.values():
        if not repeats:
            continue
        joined |= {id(f) for f in repeats}
        host._repeats_s = [f.evidence.time_start_s or 0.0 for f in repeats]
        host.related += [
            line
            for f in repeats
            # Another gap or dip has its own size: its first sentence says it.
            for line in (
                f"{f.check_id}: {f.title} at t={f.evidence.time_start_s:.1f}s"
                + ("" if f.check_id in ("events", "prearm") else f" ({f.explanation.split('. ', 1)[0]})"),
                *f.related,
            )
        ]
        host.evidence.time_end_s = max(_window(f)[1] for f in (host, *repeats))  # type: ignore[index]
        host.explanation += f" The same came again later, the last time at t={host._repeats_s[-1]:.1f}s."
        top = max((host, *repeats), key=_repeat_size)
        if _repeat_size(top) > _repeat_size(host):
            said = top.title if top.check_id == "prearm" else top.explanation.split(". ", 1)[0]
            host.explanation += f" The largest came at t={top.evidence.time_start_s:.1f}s: {said}."
    return [f for f in findings if id(f) not in joined]
