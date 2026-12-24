# SPDX-License-Identifier: AGPL-3.0-only
"""MCP server exposing the ArduPilot log-diagnosis tools.

Every tool is read-only (``read_only_hint=True``): the server parses offline
``.bin`` DataFlash logs and ``.tlog`` telemetry logs and never connects to a vehicle,
arms, or writes anything. That is the whole safety story: it cannot move a drone.

Parsed logs are cached by (absolute path, mtime, ctime, size) so a conversation that calls
several tools on the same log parses it once. The SDK runs these synchronous tools on
worker threads, so the cache is guarded by a lock.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import TypeGuard, TypeVar

import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__
from . import ardupilot_docs as docs
from . import ardupilot_meta as meta
from .checks import get_checks
from .compare import compare_logs as compare_logs_impl
from .flight_log import FlightLog
from .forum_report import build_forum_report
from .model import (
    CheckCatalog,
    CheckInfo,
    CheckStatus,
    DiagnosisReport,
    EventRecord,
    EventTimeline,
    ForumReport,
    IncidentTimeline,
    LogComparison,
    LogIntegrity,
    LogSummary,
    MomentTable,
    ParamResult,
    Severity,
    TimelineEvent,
    TimeseriesResult,
    TuningArea,
    TuningReport,
    VehicleProfile,
)
from .orchestrator import diagnose
from .param_file import parse_param_file
from .param_meta import catalog_for
from .parser import parse_bin
from .profile import build_profile
from .snapshot import moment, output_channels
from .timeline import build_timeline
from .tlog import is_tlog, parse_tlog

# A full ArduPilot config is ~800-1400 params; far fewer suggests an incomplete dump.
_LOW_PARAM_COUNT = 150
# Design choice: documented metadata is attached when a call returns at most this many
# parameters (a full dump of ~1000 would bury the values; a name_glob narrows it).
_DOC_LIMIT = 200
# Design choice: the most numbers (times and values) one query_timeseries answer holds, about 60 KB of JSON: the default
# 1000 points of four fields. Without it max_points=0 on a 270 MB log answered with every sample.
_MAX_VALUES = 5_000
# Design choice: list_events shows this many records that say the same and counts the rest. AutoTune, a flapping failsafe or a
# script logs hundreds, up to 277 KB of JSON in one forum log (56883_0).
_SAME_EVENTS = 3
_EVENT_KINDS = {"ERR", "MODE", "EV", "MSG", "ARM", "MAVC", "AUXF"}

_INSTRUCTIONS = """\
Diagnoses ArduPilot flight logs (.bin DataFlash logs and .tlog telemetry logs) from local files.
Start with analyze_log: its findings come from deterministic checks and carry official ArduPilot
doc links, so ground every claim in them. Its flights say how each one ended, its `setup` what the estimator
steers by, the gains, the parameters few other craft fly with and the moments that stand out. A wrong setting is the
cause the findings miss most. If the user has not said
what they saw or want to know, ask: a log without a fault does not tell why it was sent. For a crash,
incident_timeline puts every event in order around the impact. vehicle_profile gives the airframe's
power margin. query_timeseries, list_events and get_params drill into a finding; recommend_tuning is
advice only and is never applied. The findings do not name every cause. When none explains what the
user saw, read the seconds before it (event_snapshot for attitude, altitude, sticks, motor outputs and
battery in one table, list_events for commands, switches and messages) and say plainly that the
conclusion is your own reading, with the records it rests on; never present it as a finding."""

mcp = MCPServer(
    "ardupilot-mcp",
    title="ArduPilot log diagnosis",
    description="Deterministic diagnosis of ArduPilot flight logs, offline and read-only.",
    instructions=_INSTRUCTIONS,
    website_url="https://github.com/furkanisikay/ardupilot-mcp",
    version=__version__,
)

# Every tool reads local files only: no side effects, same answer on a repeated call.
_READONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)


# (mtime, ctime, size) of a file when it was parsed: a copy that keeps the old mtime still changes the ctime.
_Key = tuple[int, int, int]


@dataclass
class _Entry:
    key: _Key
    log: FlightLog
    report: DiagnosisReport | None = None
    timeline: IncidentTimeline | None = None
    # Computes the diagnosis and the timeline once, however many threads ask for them.
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)


# Parsed logs (and their diagnosis, once computed), most recently used last.
# Bounded, because a parsed log can take hundreds of MB and a long conversation may
# open many logs; a conversation usually works on one or two at a time.
_CACHE: OrderedDict[str, _Entry] = OrderedDict()
_CACHE_MAX = 2
# The SDK runs tools on worker threads. _CACHE_LOCK guards the dict and is never held
# while a log is parsed; a per-file lock makes concurrent calls on one log share a single
# parse while the other tools go on answering from the cache.
_CACHE_LOCK = threading.Lock()
_PARSE_LOCKS: dict[str, threading.Lock] = {}


def _cached(apath: str, key: _Key) -> _Entry | None:
    cached = _CACHE.get(apath)
    if cached is not None and cached.key == key:
        _CACHE.move_to_end(apath)
        return cached
    return None


def _local_file(path: str, what: str) -> str:
    """The absolute path of a file a tool may open.

    What is wrong with it is raised as a ToolError: the SDK replaces the text of any other exception with
    "Error executing tool", so the user would never learn that the path was wrong.
    """
    if not path.strip():
        raise ToolError(f"no path given: pass the full path of the {what}")
    apath = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(apath):
        raise ToolError(f"{apath} is a folder: pass the full path of one {what}")
    if not os.path.exists(apath):
        raise ToolError(f"{what} not found: {apath} (the path must be on the computer this server runs on)")
    if not os.path.isfile(apath):  # opening a pipe or a device could block for ever
        raise ToolError(f"{apath} is not a regular file")
    if not os.path.getsize(apath):
        raise ToolError(f"{apath} is empty (0 bytes): copy or download the {what} again")
    return apath


def _entry(path: str) -> _Entry:
    apath = _local_file(path, "log file")
    st = os.stat(apath)
    key = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    with _CACHE_LOCK:
        hit = _cached(apath, key)
        if hit is not None:
            return hit
        parse_lock = _PARSE_LOCKS.setdefault(apath, threading.Lock())
    with parse_lock:
        with _CACHE_LOCK:
            hit = _cached(apath, key)  # another thread parsed it while we waited
            if hit is not None:
                return hit
        # Parse before evicting anything, so a log that fails to parse costs no cached log.
        try:
            entry = _Entry(key, parse_tlog(apath) if is_tlog(apath) else parse_bin(apath))
        except (OSError, ValueError) as exc:  # unreadable, or not a log: the parsers say which
            raise ToolError(str(exc)) from exc
        with _CACHE_LOCK:
            _CACHE.pop(apath, None)
            while len(_CACHE) >= _CACHE_MAX:
                _CACHE.popitem(last=False)
            _CACHE[apath] = entry
        return entry


def _load(path: str) -> FlightLog:
    return _entry(path).log


def _report(entry: _Entry) -> DiagnosisReport:
    """The diagnosis of a cached log, computed once: analyze_log and incident_timeline share it."""
    with entry.lock:
        if entry.report is None:
            entry.report = diagnose(entry.log)
        return entry.report


def _rec_time(rec: dict) -> float | None:
    """The normalised flight-relative timestamp of a record, as a float or None."""
    t = rec.get("timestamp")
    return float(t) if isinstance(t, (int, float)) else None


def _finite_number(v: object) -> TypeGuard[int | float]:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _in_window(t: float | None, start_s: float | None, end_s: float | None) -> bool:
    if t is None:
        return start_s is None and end_s is None
    if start_s is not None and t < start_s:
        return False
    if end_s is not None and t > end_s:
        return False
    return True


@mcp.tool(annotations=_READONLY)
def analyze_log(path: str) -> DiagnosisReport:
    """Run the full deterministic diagnostic suite over an ArduPilot .bin log (or a ground station's .tlog).

    A .tlog is the telemetry the ground station received: a few Hz, the primary sensor
    and EKF core only, and gaps where the radio link dropped. Checks that would read a
    link dropout as a vehicle fault (log integrity, timing) are skipped on it; prefer
    the onboard .bin when the user has it.

    Returns severity-ranked findings (each with concrete evidence AND official
    ArduPilot doc links), a plain-language summary, `setup` (height and heading sources, gains, settings
    few other craft have, and extremes: the first place to look when no finding explains what the user saw), and
    `guidance`. Read the cited references for the log's firmware version, call
    `vehicle_profile` for the airframe's physical configuration, and fold in any
    real-world details the user gives — then explain and cite sources. Every
    finding is grounded in the log, but they do not name every cause: when none explains
    what the user saw, read the seconds before it with `list_events` and `query_timeseries`
    and call the result your own reading, with the records it rests on.
    """
    report = _report(_entry(path))
    # Every finding names its check: the checks that ran are 4 KB of the answer that say nothing.
    return report.model_copy(update={"results": [r for r in report.results if r.status == CheckStatus.ERROR]})


@mcp.tool(annotations=_READONLY)
def incident_timeline(path: str) -> IncidentTimeline:
    """What went wrong first, and what followed: the onset (where the best-ranked finding that is an event began), the impact (crash
    check, crash disarm, or the log ending while armed), and every firmware verdict, error, failsafe mode
    change and finding in time order, each tagged before_onset / onset / after_onset / impact / after_impact (no_onset when nothing stands out as the start).
    Use it to answer "what failed first, and is the rest just the crash?". Time order only — never causation.
    """
    entry = _entry(path)
    with entry.lock:
        if entry.timeline is None:
            entry.timeline = build_timeline(entry.log, _report(entry).findings)
        timeline = entry.timeline
    shown = _fold_repeats([e.model_copy() for e in timeline.events], lambda e: (e.source, e.label, e.phase))
    return timeline.model_copy(update={"events": shown})


@mcp.tool(annotations=_READONLY)
def forum_report(path: str) -> ForumReport:
    """A Markdown reply to paste into a discuss.ardupilot.org thread: vehicle and firmware, what went
    wrong first (onset and impact), the findings with their corroborating log records, and a small text
    plot of the data behind each one. It contains no GPS positions and is returned as text (nothing is
    written to disk). Review it with the user and add what they saw before they post it.
    """
    entry = _entry(path)
    # The report's own incident summary (onset, impact, conditions) is all the reply needs.
    report = _report(entry)
    return ForumReport(path=path, markdown=build_forum_report(entry.log, report, report.incident))


@mcp.tool(annotations=_READONLY)
def compare_logs(path_a: str, path_b: str) -> LogComparison:
    """What changed between two logs of the same vehicle ("it flew fine last week")? Lists configuration
    parameters that differ (separately from values the autopilot learns/counts itself), parameters present
    in only one log, the firmware change, and flight metrics side by side (vibration, hover throttle,
    battery/board voltage minimums). Differences only — it does not judge which side is right.
    By convention A is the earlier/good flight and B the later/bad one.
    """
    return compare_logs_impl(_load(path_a), _load(path_b))


@mcp.tool(annotations=_READONLY)
def log_summary(path: str) -> LogSummary:
    """Cheap orientation: vehicle, firmware, duration, message counts, flight modes, max altitude, integrity."""
    return _load(path).summary()


@mcp.tool(annotations=_READONLY)
def vehicle_profile(path: str) -> VehicleProfile:
    """Physical / architecture profile of the aircraft inferred from the log.

    Frame class & type, motor count, battery cells/capacity, and — the key physical
    insight — the hover throttle and resulting power margin / thrust-to-weight.
    `unusual_settings` lists the parameters set to a value that few of several hundred
    other craft of this kind have. Most are meant that way: look for one that bears on
    what the user saw, and check it with `get_params` and the flight.
    Use this to reason about the craft physically and to combine with real-world
    details the user gives (weight, prop diameter, motor KV, wind).
    """
    return build_profile(_load(path))


@mcp.tool(annotations=_READONLY)
def list_events(
    path: str,
    kinds: list[str] | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    contains: str | None = None,
) -> EventTimeline:
    """Decoded timeline of errors, modes, events, messages and the commands that changed the flight, with who gave them.
    ``kinds`` filters families (ERR, MODE, EV, MSG, ARM, MAVC, AUXF); times are seconds; ``contains`` keeps the
    events whose text has it (any case). Of the records that say the same, the third carries how many more there
    are (``more``) and when the last came (``last_s``): narrow ``start_s``/``end_s`` to see each one. Mode changes
    and arming are always all listed.
    """
    log = _load(path)
    wanted = {k.upper() for k in kinds} if kinds else None
    if wanted and (unknown := wanted - _EVENT_KINDS):
        raise ToolError(f"unknown kinds {sorted(unknown)}; the families are {sorted(_EVENT_KINDS)}")
    events: list[EventRecord] = []

    if wanted is None or "ERR" in wanted:
        for r in log.get("ERR"):
            raw_subsys, raw_ecode = r.get("Subsys"), r.get("ECode")
            if not (_finite_number(raw_subsys) and _finite_number(raw_ecode)):
                continue  # a corrupt record (missing, NaN, inf or non-numeric fields)
            subsys, ecode = int(raw_subsys), int(raw_ecode)
            name = meta.err_subsystem_name(subsys)
            if subsys == meta.ERR_FLIGHT_MODE:
                label = f"{name}: could not switch to {meta.mode_name(ecode, log.meta.vehicle_kind)}"
            elif subsys == meta.ERR_EKF_PRIMARY:
                label = f"{name}: primary EKF core changed to {ecode}"
            elif ecode == 0:
                label = f"{name} cleared"
            else:
                said = meta.err_code_name(subsys, ecode)
                label = f"{name} error (ECode {ecode}{f': {said}' if said else ''})"
            events.append(
                EventRecord(
                    time_s=_rec_time(r), kind="ERR", name=label, raw={"Subsys": subsys, "ECode": ecode}
                )
            )
    if wanted is None or "MODE" in wanted:
        for r in log.get("MODE"):
            num = r.get("ModeNum", r.get("Mode"))
            raw: dict[str, float | int | str]
            if isinstance(num, str):
                name, raw = meta.mode_name(num), {"Mode": num}
            elif _finite_number(num):
                name, raw = meta.mode_name(int(num), log.meta.vehicle_kind), {"Mode": int(num)}
            else:
                continue
            rsn = log.mode_reason(r)
            who = meta.MODE_REASONS.get(rsn or 0)
            name = f"Mode -> {name}" + (f" (by {who})" if who else "")
            events.append(EventRecord(time_s=_rec_time(r), kind="MODE", name=name, raw=raw))
    if wanted is None or "EV" in wanted:
        for r in log.get("EV"):
            eid = r.get("Id")
            if not _finite_number(eid):
                continue
            events.append(
                EventRecord(time_s=_rec_time(r), kind="EV", name=meta.ev_name(int(eid)), raw={"Id": int(eid)})
            )
    if wanted is None or "ARM" in wanted:
        for r in log.get("ARM"):
            state, method = r.get("ArmState"), r.get("Method")
            if not _finite_number(state):
                continue
            raw = {"ArmState": int(state)}
            name = "Armed" if state else "Disarmed"
            if _finite_number(method):
                raw["Method"] = int(method)
                name += f" (by {meta.ARM_METHODS.get(int(method), f'method {int(method)}')})"
            if _finite_number(r.get("Forced")):
                raw["Forced"] = int(r["Forced"])
                name += ", forced" if r["Forced"] else ""
            events.append(EventRecord(time_s=_rec_time(r), kind="ARM", name=name, raw=raw))
    if wanted is None or "MAVC" in wanted:
        for r in log.get("MAVC"):
            if r.get("Cmd") != meta.CMD_ARM_DISARM and r.get("Cmd") not in meta.FLIGHT_MAV_COMMANDS:
                continue  # it asked for data or moved a camera
            res = r.get("Res")
            result = (meta.MAV_RESULTS.get(int(res)) if _finite_number(res) else None) or f"result {res}"
            raw = {k: r[k] for k in ("Cmd", "P1", "P2", "Res", "SS", "SC") if _finite_number(r.get(k))}
            if r.get("Cmd") == meta.CMD_MOTOR_TEST:
                raw |= {k: r[k] for k in ("P3", "P4") if _finite_number(r.get(k))}
            name = f"MAVLink command: {meta.mav_command_name(r, log.meta.vehicle_kind)} ({result})"
            events.append(EventRecord(time_s=_rec_time(r), kind="MAVC", name=name, raw=raw))
    if wanted is None or "AUXF" in wanted:
        switches = meta.FLIGHT_AUX_FUNCTIONS | {k: f for k, (f, _) in meta.DISARMING_AUX.items()}
        for r in log.get("AUXF"):
            function, pos, source = r.get("function"), r.get("pos"), r.get("source")
            if function not in switches or pos not in (0, 1, 2):
                continue
            name = f"{switches[int(function)]} {meta.AUX_POSITIONS[int(pos)]}"
            name += f" (by {meta.AUXF_SOURCES[int(source)]})" if source in meta.AUXF_SOURCES else ""
            name += "" if r.get("result") else ", refused"
            raw = {k: r[k] for k in ("function", "pos", "source", "result") if _finite_number(r.get(k))}
            events.append(EventRecord(time_s=_rec_time(r), kind="AUXF", name=name, raw=raw))
    if wanted is None or "MSG" in wanted:
        for r in log.get("MSG"):
            text = r.get("Message") or r.get("Msg")
            if isinstance(text, str):
                events.append(EventRecord(time_s=_rec_time(r), kind="MSG", name=text.strip()))

    text = (contains or "").lower()
    events = [e for e in events if _in_window(e.time_s, start_s, end_s) and text in e.name.lower()]
    events.sort(key=lambda e: e.time_s if e.time_s is not None else math.inf)
    return EventTimeline(path=path, events=_fold_repeats(events, _event_key), total=len(events))


def _event_key(e: EventRecord) -> tuple | None:
    """What makes two log records say the same; None for one that is always shown: a mode change or an arming."""
    if e.kind in ("MODE", "ARM") or e.raw.get("Cmd") == meta.CMD_ARM_DISARM:
        return None
    return e.kind, re.sub(r"\d+", "#", e.name) if e.kind == "MSG" else e.name


_E = TypeVar("_E", EventRecord, TimelineEvent)


def _fold_repeats(events: list[_E], key: Callable[[_E], tuple | None]) -> list[_E]:
    """The events without those that repeat an earlier one for the _SAME_EVENTS + 1st time or more: the last shown counts them."""
    seen: dict[tuple | None, list[_E]] = {}
    shown = []
    for e in events:
        same = seen.setdefault(key(e), [])
        if key(e) is not None and len(same) >= _SAME_EVENTS:
            same[-1].more += 1
            same[-1].last_s = e.time_s
            last = same[-1]
            if isinstance(e, EventRecord) and isinstance(last, EventRecord) and e.name != last.name:
                last.last_name = e.name
            continue
        same.append(e)
        shown.append(e)
    return shown


@mcp.tool(annotations=_READONLY)
def event_snapshot(
    path: str, time_s: float | None = None, before_s: float = 6.0, after_s: float = 2.0
) -> MomentTable:
    """The seconds around one moment in a single table of 20 rows: mode, altitude (barometer, EKF, asked), sink and
    speed, asked and actual roll/pitch/yaw, sticks, every motor and control surface by name, battery and shake,
    with the events logged in the same seconds. The first call to make when the findings do not explain an event:
    it shows whether the craft followed what it was told, and which output was at its limit before it stopped to.

    Without ``time_s`` it takes the impact, else a disarm in the air, else the first critical finding, else the onset.
    Widen ``before_s`` for a slow change; ``query_timeseries`` gives every sample of one message.
    """
    entry = _entry(path)
    basis = "asked for"
    if time_s is None:
        time_s, basis = _key_moment(entry)
        if time_s is None:
            raise ToolError("the log shows no impact, critical finding or onset: pass time_s")
    if not (_finite_number(before_s) and _finite_number(after_s) and before_s >= 0 and after_s >= 0):
        raise ToolError("before_s and after_s must be 0 or more seconds")
    if not before_s + after_s:
        raise ToolError("before_s and after_s are both 0: there is nothing to show")
    end = entry.log.meta.duration_s
    if time_s + after_s <= 0 or (end is not None and time_s - before_s >= end):
        raise ToolError(f"nothing was logged there: the log runs from 0 to {end or 0:.1f} s")
    table = moment(entry.log, time_s, before_s, after_s)
    table.path, table.basis = path, basis
    table.events = list_events(path, start_s=time_s - before_s, end_s=time_s + after_s).events
    return table


def _key_moment(entry: _Entry) -> tuple[float | None, str]:
    """When the thing to explain happened, and what says so."""
    report = _report(entry)
    incident = report.incident
    if incident is not None and incident.impact_s is not None:
        return incident.impact_s, f"impact: {incident.impact_basis}"
    if report.flights and report.flights[-1].ended_badly:
        return report.flights[-1].disarmed_s, f"last flight: {report.flights[-1].ended}"
    for f in report.findings:
        if f.severity == Severity.CRITICAL and f.evidence.time_start_s is not None:
            return f.evidence.time_start_s, f"finding: {f.title}"
    if incident is not None and incident.onset_s is not None:
        return incident.onset_s, f"onset: {incident.onset_basis}"
    return None, ""


@mcp.tool(annotations=_READONLY)
def query_timeseries(
    path: str,
    message_type: str,
    fields: list[str],
    start_s: float | None = None,
    end_s: float | None = None,
    max_points: int = 1000,
    instance: int | None = None,
) -> TimeseriesResult:
    """Numeric time series for a message type and fields, for drilling into a finding.

    Multi-instance messages (VIBE/IMU per IMU, GPS per receiver, MAG per compass, BAT per
    battery, XKF* per EKF core) are returned one instance at a time: pass ``instance``
    (default: the first one; see ``available_instances``). Values are aligned with
    ``times_s`` by index, in the units of current firmware whatever the log's own scale (m, m/s, deg, deg/s, V, A,
    CTUN.ThO 0 to 1 on a copter and percent on a plane). A window with more than ``max_points`` records is thinned to
    the ones that hold each field's lowest and highest value, stretch by stretch: every peak stays, but the times are
    uneven and an average of the answer is not the average of the flight. One answer never holds more than 5000 numbers,
    so narrow ``start_s``/``end_s`` to see every sample.
    """
    log = _load(path)
    if not log.has(message_type):
        return TimeseriesResult(
            path=path,
            message_type=message_type,
            fields=fields,
            note=f"message type {message_type!r} not present in this log; log_summary counts the types it has.",
        )
    insts = log.instances(message_type)
    multi = log.instance_field(message_type) is not None
    notes: list[str] = []
    if multi and instance is None:
        instance = insts[0]
        if len(insts) > 1:
            notes.append(f"returning instance {instance} of {insts}; pass instance= for the others")
    if multi and instance not in insts:
        return TimeseriesResult(
            path=path,
            message_type=message_type,
            fields=fields,
            instance=instance,
            available_instances=insts,
            note=f"instance {instance} not present; available: {insts}.",
        )
    if not multi and instance not in (None, 0):
        # A single-instance message has only instance 0; returning it under another
        # number would pass one sensor's data off as another's.
        return TimeseriesResult(
            path=path,
            message_type=message_type,
            fields=fields,
            instance=instance,
            available_instances=[0],
            note=f"{message_type} has a single instance (0); instance {instance} is not present.",
        )
    present = set(log.fields(message_type))
    missing = [f for f in fields if f not in present]
    if missing:
        notes.append(f"field(s) {missing} not in {message_type}; available: {sorted(present)}")

    times, cols = log.aligned(message_type, fields, instance if multi else None)
    lo = start_s if start_s is not None else -math.inf
    hi = end_s if end_s is not None else math.inf
    win = (times >= lo) & (times <= hi)
    n = int(win.sum())
    # max_points <= 0 means "no decimation", as far as one answer can hold.
    most = max(1, _MAX_VALUES // (len(fields) + 1))
    cap = min(max_points, most) if max_points > 0 else most
    inside = {f: cols[f][win] for f in fields}
    keep = _envelope(list(inside.values()), n, cap) if n > cap else np.arange(n)
    sel_t = times[win][keep]
    series = {f: _json_numbers(inside[f][keep]) for f in fields}
    if n > cap:
        notes.append(
            f"thinned from {n} to {sel_t.size} records, those with each field's lowest and highest value in every stretch: "
            "do not average them; narrow start_s/end_s for every sample"
        )
    outputs = [f for f in fields if message_type == "RCOU" and f in present]
    if (
        n
        and outputs
        and not any(np.nan_to_num(inside[f]).any() for f in outputs)
        and not set(outputs) & set(output_channels(log).values())
    ):
        driven = ", ".join(f"{what} {channel}" for what, channel in output_channels(log).items())
        notes.append(
            f"{outputs} drive nothing there" + (f"; this craft's outputs are {driven}" if driven else "")
        )
    if not n:
        notes.append(f"no record in that window; the log runs from 0 to {log.meta.duration_s or 0:.1f} s")
    elif empty := [f for f in fields if f in present and all(v is None for v in series[f])]:
        notes.append(f"field(s) {empty} hold no number there (text, or a sensor that measures nothing)")
    return TimeseriesResult(
        path=path,
        message_type=message_type,
        fields=fields,
        instance=instance if multi else None,
        available_instances=insts if multi else [],
        times_s=sel_t.round(6).tolist(),  # the log's clock counts microseconds
        series=series,
        sample_count=n,
        downsampled=n > cap,
        note="; ".join(notes) or None,
    )


def _envelope(columns: list[np.ndarray], n: int, cap: int) -> np.ndarray:
    """Which of ``n`` records to show, ``cap`` at most: the lowest and highest value of every column in each stretch of them."""
    # Fewer points than extremes: the window is one stretch, and the first extremes fill the answer.
    stretches = max(1, cap // max(1, 2 * len(columns)))
    keep: list[int] = []
    for part in np.array_split(np.arange(n), stretches):
        for v in columns:
            if (idx := part[np.isfinite(v[part])]).size:
                keep += [int(idx[np.argmin(v[idx])]), int(idx[np.argmax(v[idx])])]
    return np.array(sorted(dict.fromkeys(keep[:cap])) or [0])


def _json_numbers(values: np.ndarray) -> list[float | None]:
    """The samples as JSON can hold them: no NaN, and a 32-bit one as it was logged (0.02, not 0.019999999552965164)."""
    with np.errstate(over="ignore"):
        single = values.astype(np.float32)
    return [
        None if not math.isfinite(v) else float(str(s)) if float(s) == v and abs(v) < 2**24 else v
        for v, s in zip(values.tolist(), single, strict=True)
    ]


@mcp.tool(annotations=_READONLY)
def get_params(path: str, name_glob: str | None = None, changed_only: bool = False) -> ParamResult:
    """Parameter values recorded in the log's PARM dump. ``name_glob`` is a case-insensitive glob, e.g. 'INS_HNTCH_*'.

    Includes `total` (full param count), `metadata_url` (version-specific definitions to interpret values), and a
    `note` if the snapshot looks incomplete (truncated log) — in which case ask the user for their exported .param
    file and read it with `load_param_file`. `documented` gives each returned param's documented range, units,
    listed values and bitmask bits for the log's firmware (bundled, offline); a value outside the documented range
    or list is not necessarily wrong (some defaults, e.g. 0 = disabled, lie outside). `undocumented` names params
    that release does not document. `changed_from_default` gives the firmware default of each returned param that
    was set to something else (logs from firmware 4.3 or later); `changed_only` returns only those params.
    """
    log = _load(path)
    all_params = log.params
    total = len(all_params)
    params = all_params
    if name_glob:
        pat = name_glob.upper()
        params = {k: v for k, v in params.items() if fnmatch(k.upper(), pat)}
    changed = log.changed_params()
    if changed_only:
        params = {k: v for k, v in params.items() if k in changed}

    note: str | None = None
    if changed_only and not log.param_defaults():
        note = (
            "this log does not record the firmware's defaults, so changed_only has nothing to compare with."
        )
    elif log.meta.integrity != LogIntegrity.OK:
        note = (
            "the log is truncated/partial, so this parameter snapshot may be incomplete — "
            "ask the user for their exported .param file and read it with load_param_file."
        )
    elif total < _LOW_PARAM_COUNT:
        note = (
            f"only {total} parameters were logged (a full ArduPilot config is ~800-1400); the PARM "
            "dump may be incomplete — consider load_param_file for the full config."
        )
    if name_glob and not params:
        nothing = (
            f"no parameter matches {name_glob!r}; put * around a word to find it anywhere, e.g. '*HOVER*'"
        )
        note = f"{nothing}; {note}" if note else nothing
    result = ParamResult(
        path=path,
        params=dict(sorted(params.items())),
        matched=len(params),
        total=total,
        source="log",
        changed_from_default={k: changed[k][1] for k in sorted(params) if k in changed},
        metadata_url=docs.versioned_param_doc_url(log.meta.firmware_version, log.meta.vehicle_kind),
        note=note,
    )
    return _document(result, log.meta.firmware_version, log.meta.vehicle_kind)


def _document(result: ParamResult, firmware_version: str | None, vehicle_kind: str | None) -> ParamResult:
    """Attach the bundled documented metadata of the returned params, when it fits."""
    catalog = catalog_for(firmware_version, vehicle_kind)
    if catalog is None:
        return result
    result.metadata_version = catalog.label
    result.undocumented = [k for k in result.params if k not in catalog.params]
    if result.matched <= _DOC_LIMIT:
        result.documented = {k: d for k in result.params if (d := catalog.doc(k)) is not None}
    else:
        hint = f"documented metadata is attached for at most {_DOC_LIMIT} params; narrow with name_glob"
        result.note = f"{result.note}; {hint}" if result.note else hint
    return result


@mcp.tool(annotations=_READONLY)
def load_param_file(path: str, name_glob: str | None = None, firmware: str | None = None) -> ParamResult:
    """Load a user-exported ArduPilot parameter file (.param / .params).

    The authoritative *complete* configuration — use it when the log's PARM snapshot is truncated/incomplete,
    or to compare the flown config (get_params) against the user's current/intended config. ``name_glob`` filters.
    ``firmware`` (e.g. 'ArduCopter V4.6.3', from the log's log_summary) attaches the documented metadata and
    lists names that release does not document (typos, script or other-firmware params).
    """
    apath = _local_file(path, "parameter file")
    try:
        all_params = parse_param_file(apath)
    except OSError as exc:
        raise ToolError(f"could not read the parameter file: {exc}") from exc
    total = len(all_params)
    params = all_params
    if name_glob:
        pat = name_glob.upper()
        params = {k: v for k, v in params.items() if fnmatch(k.upper(), pat)}
    note = (
        f"loaded {total} parameters from a parameter file"
        if total
        else ("no parameters parsed — is this a Mission Planner .param or QGC .params file?")
    )
    result = ParamResult(
        path=path,
        params=dict(sorted(params.items())),
        matched=len(params),
        total=total,
        source="file",
        note=note,
    )
    if not firmware:
        return result
    kind = meta.vehicle_kind(firmware, meta.frame_class(all_params))
    result.metadata_url = docs.versioned_param_doc_url(firmware, kind)
    result = _document(result, firmware, kind)
    if result.metadata_version is None:
        hint = (
            f"no bundled parameter metadata fits firmware {firmware!r} "
            "(give the vehicle and version, e.g. 'ArduCopter V4.6.3')"
        )
        result.note = f"{result.note}; {hint}" if result.note else hint
    return result


@mcp.tool(annotations=_READONLY)
def recommend_tuning(path: str, area: str | None = None) -> TuningReport:
    """Advisory tuning recommendations (harmonic notch from the batch sampler, a fast IMU, the in-flight FFT or ESC RPM; PID; autotune). Recommendation ONLY — never applied."""
    log = _load(path)
    notes: list[str] = []
    recs = []
    try:
        from .tuning import analyze_tuning  # lazy: keep server importable if module is mid-build
    except Exception as exc:  # noqa: BLE001
        return TuningReport(path=path, recommendations=[], notes=[f"tuning module unavailable: {exc}"])

    sel: TuningArea | None = None
    if area:
        try:
            sel = TuningArea(area.strip().lower())
        except ValueError:
            notes.append(f"unknown tuning area {area!r}; valid: notch, pid, autotune. Running all.")
    # The PID advice must not contradict the diagnosis, nor count the crash as bad tuning.
    findings = _report(_entry(path)).findings if sel in (None, TuningArea.PID) else []
    recs = analyze_tuning(log, sel.value if sel else None, findings, notes)
    for r in recs:
        if not r.references:
            r.references = docs.tuning_references(r.area.value, log.meta.vehicle_kind)
    return TuningReport(path=path, recommendations=recs, notes=notes)


@mcp.tool(annotations=_READONLY)
def list_checks() -> CheckCatalog:
    """List the registered diagnostic checks (the extensible catalogue)."""
    infos: list[CheckInfo] = [c.info() for c in get_checks()]
    return CheckCatalog(checks=infos, total=len(infos))
