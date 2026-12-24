# SPDX-License-Identifier: AGPL-3.0-only
"""Core data model for the ArduPilot log-diagnosis MCP server.

All types are Pydantic models so MCP tools can emit validated structured content
(``structuredContent`` on the wire) and auto-generate output schemas. The deterministic
check engine is the single source of truth; the LLM only narrates these structures.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, PrivateAttr


class Severity(str, Enum):
    """Finding severity, ordered INFO < WARN < CRITICAL."""

    INFO = "info"
    WARN = "warn"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "warn": 1, "critical": 2}[self.value]


class Evidence(BaseModel):
    """Deterministic, quotable evidence backing a finding.

    Everything here comes straight from the log so a human can verify the claim.
    """

    time_start_s: float | None = Field(
        default=None, description="Flight-relative start time of the evidence window (s)."
    )
    time_end_s: float | None = Field(
        default=None, description="Flight-relative end time of the evidence window (s)."
    )
    message_types: list[str] = Field(
        default_factory=list, description="DataFlash message types the evidence was drawn from."
    )
    samples: dict[str, float] = Field(
        default_factory=dict,
        description="Named numeric evidence, e.g. {'max_VibeX': 62.0, 'clip0': 38}.",
    )
    detail: str | None = Field(default=None, description="Optional extra free-text context for the evidence.")


class Reference(BaseModel):
    """A pointer to authoritative ArduPilot documentation for a finding."""

    title: str
    url: str


class Finding(BaseModel):
    """A single deterministic diagnostic conclusion."""

    check_id: str = Field(description="Id of the check that produced this finding.")
    severity: Severity
    title: str = Field(description="Short human-readable headline.")
    explanation: str = Field(
        description="Deterministic, plain-language explanation of what was detected and why it matters."
    )
    evidence: Evidence = Field(default_factory=Evidence)
    recommendation: str | None = Field(
        default=None,
        description="Optional advisory next step (e.g. a parameter to inspect). Never an applied change.",
    )
    references: list[Reference] = Field(
        default_factory=list,
        description="Official ArduPilot docs for this issue — the LLM should read/cite them, "
        "consulting the firmware version in log_summary for version-specific behaviour.",
    )
    after_impact: bool = Field(
        default=False,
        description="True when the evidence starts at or after the crash/impact the log records: "
        "likely a consequence of the crash, not its cause. Listed after the other findings.",
    )
    related: list[str] = Field(
        default_factory=list,
        description="Other findings that recorded the same event (an ERR, a failsafe mode change, a "
        "firmware message), folded into this one so the event is reported once.",
    )
    explained_by: list[str] = Field(
        default_factory=list,
        description="Titles of other findings in this report that this one names as its explanation "
        "(a loss of control that began where a configuration finding says the aircraft was flying). "
        "The report lists each of those before this one.",
    )
    # When the same warning came again (dedupe.join_repeats), for the timeline.
    _repeats_s: list[float] = PrivateAttr(default_factory=list)
    # Every stretch the finding counted, where its evidence is the worst one (rcin), for dedupe.merge_duplicates.
    _windows: list[tuple[float, float]] = PrivateAttr(default_factory=list)
    # What joined it from another core, IMU or axis (dedupe.join_twins), for the timeline.
    _twins: list[tuple[float, str]] = PrivateAttr(default_factory=list)


class CheckStatus(str, Enum):
    RAN = "ran"
    SKIPPED = "skipped"  # required data not present in the log
    ERROR = "error"  # the check raised; never aborts the whole diagnosis


class CheckResult(BaseModel):
    """Outcome of running one check, including the "couldn't run" cases."""

    check_id: str
    title: str
    status: CheckStatus
    skipped_reason: str | None = Field(
        default=None, description="Why the check was skipped, e.g. 'VIBE not logged'."
    )
    error: str | None = Field(default=None, description="Error message if the check raised.")
    finding_count: int = Field(default=0, description="Number of findings this check produced.")
    findings: list[Finding] = Field(
        default_factory=list,
        description="The check's findings. Empty inside DiagnosisReport.results: the report lists every "
        "finding once, in DiagnosisReport.findings (filter by check_id), to keep the payload small.",
    )


class LogIntegrity(str, Enum):
    OK = "ok"
    TRUNCATED = "truncated"  # log ends abruptly (common after a crash)
    PARTIAL = "partial"  # parsed but errors were encountered mid-stream


class LogSummary(BaseModel):
    """Cheap orientation metadata about a parsed log."""

    path: str
    vehicle_type: str | None = None
    firmware_version: str | None = None
    board: str | None = None
    duration_s: float | None = None
    start_time_s: float | None = None
    available_messages: list[str] = Field(default_factory=list)
    message_counts: dict[str, int] = Field(default_factory=dict)
    flight_modes: list[str] = Field(default_factory=list)
    max_altitude_m: float | None = Field(
        default=None,
        description="Highest it rose above where it armed (m), the largest `max_height_m` of `flights` - not AMSL.",
    )
    integrity: LogIntegrity = LogIntegrity.OK
    integrity_detail: str | None = None
    source: str = Field(
        default="dataflash",
        description="'dataflash' (the onboard .bin log) or 'tlog' (a ground station's MAVLink telemetry log).",
    )


class SkippedCheck(BaseModel):
    check_id: str
    title: str
    reason: str


class TimelineEvent(BaseModel):
    time_s: float | None = None
    source: str = Field(description="firmware (MSG verdict), err, mode, event, or finding:<check_id>.")
    label: str
    severity: Severity | None = None
    phase: str = Field(
        description="before_onset | onset | after_onset | impact | after_impact; no_onset: this log has none to be before or after"
    )
    more: int = Field(
        default=0, description="How many later ones of the same phase say the same and were left out."
    )
    last_s: float | None = Field(default=None, description="When the last of those left out was logged.")


class IncidentTimeline(BaseModel):
    """What went wrong first, and what followed. Order in time only — never causation."""

    path: str
    onset_s: float | None = Field(
        default=None,
        description="When the best-ranked finding that is an event began, while armed and before the impact; without one the "
        "earliest error or failsafe. Earlier anomalies are tagged before_onset.",
    )
    onset_basis: str | None = Field(default=None, description="The event that marks the onset.")
    impact_s: float | None = Field(
        default=None, description="Time of the crash/impact, when the log shows one."
    )
    impact_basis: str | None = None
    log_ended_armed: bool = Field(
        default=False,
        description="The recording stops with no disarm on record; when it records no arming at all, only if it stops 10 m or more up.",
    )
    first_anomaly_check_id: str | None = Field(
        default=None, description="Check (or 'firmware'/'err'/'mode') of the onset event."
    )
    events: list[TimelineEvent] = Field(default_factory=list)
    conditions: list[str] = Field(
        default_factory=list,
        description="WARN+ findings that describe the whole flight or configuration (compass statistics, "
        "parameters, boot messages, flight-long windows): context, never the onset.",
    )
    caveats: list[str] = Field(default_factory=list)
    # The armed stretch that ended in the impact (or in the next takeoff after it).
    _impact_flight: tuple[float, float] | None = PrivateAttr(default=None)


class ForumReport(BaseModel):
    """A Markdown reply for a forum thread, built from the deterministic diagnosis."""

    path: str
    markdown: str = Field(
        description="Paste-ready Markdown: vehicle, what went wrong first, findings with text plots. "
        "Contains no GPS positions."
    )


class LoggingAdvice(BaseModel):
    """A logging setting that would let the next log answer more (advice only, never applied)."""

    missing: str = Field(description="Message (or data rate) the log lacks.")
    needed_for: str = Field(description="What the diagnosis could not judge without it.")
    setting: str = Field(description="The parameter change that logs it.")
    bitmask_bit: int | None = None


class Flight(BaseModel):
    """One armed stretch of the log."""

    armed_s: float
    disarmed_s: float = Field(description="The end of the log when it stops armed.")
    in_the_air_s: float = Field(
        description="Off the ground by the vehicle's own records (STAT, land detector); without them all of the armed time."
    )
    max_height_m: float | None = Field(
        default=None,
        description="Above where it armed: the middle one of the autopilot's estimate, the barometer and the GPS. None when they do not tell.",
    )
    ended: str = Field(description="How it ended, as far as the log shows.")
    ended_badly: bool = Field(description="It hit the ground, or was disarmed or cut off in the air.")


class DiagnosisReport(BaseModel):
    """Top-level structured output of ``analyze_log`` — the reliable backbone."""

    log_summary: LogSummary
    findings: list[Finding] = Field(
        default_factory=list,
        description="All findings: before the impact first, most severe first, and each finding that another names as its explanation just before it.",
    )
    setup: list[str] = Field(
        default_factory=list,
        description="What the estimator takes height and heading from, the gains, the settings few other craft have, and the largest speed, lean "
        "and current of the log. Facts, not findings: compare them with what the user saw.",
    )
    results: list[CheckResult] = Field(
        default_factory=list,
        description="Per-check outcomes. The analyze_log tool gives only the checks that failed to run.",
    )
    checks_skipped: list[SkippedCheck] = Field(default_factory=list)
    critical_count: int = 0
    warn_count: int = 0
    info_count: int = 0
    summary_text: str = Field(
        default="",
        description="Deterministic summary skeleton. The LLM enriches this; it never invents findings.",
    )
    references: list[Reference] = Field(
        default_factory=list, description="De-duplicated documentation links across all findings."
    )
    logging_advice: list[LoggingAdvice] = Field(
        default_factory=list,
        description="Copter/Heli: LOG_BITMASK bits that are off and whose data a check needed.",
    )
    flights: list[Flight] = Field(
        default_factory=list, description="Every armed stretch: how long, how high and how it ended."
    )
    incident: IncidentTimeline | None = Field(
        default=None,
        description="Onset/impact summary when the log shows an anomaly while armed; the full event list "
        "is available from the incident_timeline tool.",
    )
    guidance: str = Field(
        default="",
        description="How the LLM should use this report: read the cited docs for the log's firmware "
        "version, factor in the vehicle_profile (frame, motors, battery, power margin) and any "
        "physical details (weight, prop size) the user provides, then explain and cite sources.",
    )


# ---- Auxiliary tool output models -------------------------------------------------


class EventRecord(BaseModel):
    time_s: float | None = None
    kind: str = Field(description="Event family: ERR, MODE, EV, MSG, FAILSAFE.")
    name: str = Field(description="Decoded human-readable event, e.g. 'GPS glitch cleared'.")
    raw: dict[str, float | int | str] = Field(default_factory=dict)
    more: int = Field(
        default=0,
        description="How many later records say the same (numbers in the text aside) and were left out.",
    )
    last_s: float | None = Field(default=None, description="When the last of those left out was logged.")
    last_name: str | None = Field(default=None, description="Its text, when the numbers in it differ.")


class EventTimeline(BaseModel):
    path: str
    events: list[EventRecord] = Field(default_factory=list)
    total: int = Field(default=0, description="Records that matched, those left out included.")


class MomentTable(BaseModel):
    """The seconds around one moment, every signal on the same rows."""

    path: str
    time_s: float = Field(description="The moment the table was built around.")
    basis: str = Field(default="", description="Why this moment: asked for, or what the log shows there.")
    columns: list[str] = Field(default_factory=list)
    rows: list[list[float | str | None]] = Field(
        default_factory=list,
        description="A value per column (the median from t_s to the next row); null where nothing was logged.",
    )
    sources: dict[str, str] = Field(
        default_factory=dict,
        description="Message, field and unit of each column. A signal without a column was not logged.",
    )
    events: list[EventRecord] = Field(
        default_factory=list, description="Errors, mode changes, events and messages in the same seconds."
    )


class TimeseriesResult(BaseModel):
    path: str
    message_type: str
    fields: list[str]
    instance: int | None = Field(
        default=None, description="Sensor/core instance returned (multi-instance messages only)."
    )
    available_instances: list[int] = Field(
        default_factory=list, description="Instances this message type has in the log (e.g. one per IMU/GPS)."
    )
    times_s: list[float] = Field(default_factory=list)
    series: dict[str, list[float | None]] = Field(
        default_factory=dict,
        description="One value per entry of times_s (aligned by index); null where a record lacks the field.",
    )
    sample_count: int = 0
    downsampled: bool = False
    note: str | None = None


class ParamDoc(BaseModel):
    """A parameter's documented metadata for the firmware release (apm.pdef.xml facts).

    Documentation, not a firmware-enforced limit: some defaults (0 = disabled) lie outside
    the Range, and a values list often names only the common choices.
    """

    range: list[float] | None = Field(default=None, description="Documented [min, max] (recommended span).")
    units: str | None = None
    values: list[float] | None = Field(default=None, description="Value codes the documentation lists.")
    bits: list[int] | None = Field(default=None, description="Documented bit positions of a bitmask.")
    read_only: bool = False
    reboot_required: bool = False


class ParamResult(BaseModel):
    path: str
    params: dict[str, float] = Field(default_factory=dict)
    matched: int = Field(default=0, description="Params returned after the name filter.")
    total: int = Field(default=0, description="Total params available in the source (before filtering).")
    source: str = Field(default="log", description="'log' (PARM dump) or 'file' (exported .param).")
    changed_from_default: dict[str, float] = Field(
        default_factory=dict,
        description="Firmware default, as the log records it, of each returned param set to something else.",
    )
    metadata_url: str | None = Field(
        default=None,
        description="Version-specific parameter definitions (apm.pdef.xml) — meanings, ranges, values and "
        "bitmasks (not defaults). The LLM should consult this to interpret values.",
    )
    metadata_version: str | None = Field(
        default=None,
        description="Which bundled release `documented` comes from, and how it matches the log's firmware.",
    )
    documented: dict[str, ParamDoc] = Field(
        default_factory=dict,
        description="Bundled documented metadata of the returned params (when at most 200 are returned).",
    )
    undocumented: list[str] = Field(
        default_factory=list,
        description="Returned params the release documents nowhere: script-added params, typos, or another "
        "firmware's params.",
    )
    note: str | None = Field(
        default=None, description="Completeness caveat (e.g. truncated log -> snapshot may be partial)."
    )


class ParamChange(BaseModel):
    name: str
    a: float
    b: float


class MetricPair(BaseModel):
    a: float | None = None
    b: float | None = None


class LogComparison(BaseModel):
    """Differences between two logs (A = earlier/good, B = later/bad, by convention)."""

    path_a: str
    path_b: str
    firmware_a: str | None = None
    firmware_b: str | None = None
    firmware_changed: bool = False
    changed: list[ParamChange] = Field(
        default_factory=list, description="Configuration parameters whose value differs (user changes)."
    )
    learned_changed: list[ParamChange] = Field(
        default_factory=list,
        description="Values the autopilot learns or counts itself, or the ground station sets (STAT_*, MOT_THST_HOVER, gyro "
        "offsets, SRn_* stream rates...).",
    )
    added: list[str] = Field(default_factory=list, description="Parameters only in log B.")
    removed: list[str] = Field(default_factory=list, description="Parameters only in log A.")
    metrics: dict[str, MetricPair] = Field(
        default_factory=dict,
        description="Flight metrics side by side. max_Vibe* are of the time in the air, a crash included; hover_throttle is "
        "CTUN.ThO in level hover, the throttle asked for, else learned (MOT_THST_HOVER).",
    )
    notes: list[str] = Field(default_factory=list)


class TuningArea(str, Enum):
    NOTCH = "notch"
    PID = "pid"
    AUTOTUNE = "autotune"


class TuningRecommendation(BaseModel):
    area: TuningArea
    title: str
    explanation: str
    suggested_params: dict[str, float] = Field(
        default_factory=dict, description="Advisory parameter values. NOT applied — recommendation only."
    )
    evidence: Evidence = Field(default_factory=Evidence)
    confidence: str = Field(default="medium", description="low | medium | high")
    references: list[Reference] = Field(default_factory=list)


class TuningReport(BaseModel):
    path: str
    recommendations: list[TuningRecommendation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CheckInfo(BaseModel):
    check_id: str
    title: str
    requires: list[str]
    category: str
    description: str


class CheckCatalog(BaseModel):
    checks: list[CheckInfo] = Field(default_factory=list)
    total: int = 0


class UnusualSetting(BaseModel):
    """A parameter value that few other craft of the same kind fly with."""

    name: str
    value: float
    most_common: float = Field(description="The value most craft of this kind have.")
    usual_ranges: list[list[float]] = Field(
        description="[low, high] ranges in which at least 5% of the craft have a value close by; low equals high for a code."
    )


class VehicleProfile(BaseModel):
    """Physical / architecture profile of the aircraft, inferred from the log.

    Gives the LLM the concrete configuration to reason about (and to combine with
    real-world dimensions the user supplies: weight, prop size, motor KV, ...).
    """

    path: str
    vehicle_type: str | None = None
    vehicle_kind: str | None = None
    firmware_version: str | None = None
    frame_class: int | None = None
    frame_class_name: str | None = None
    frame_type: int | None = None
    frame_type_name: str | None = None
    motor_count: int | None = Field(default=None, description="Number of lift motors implied by the frame.")
    outputs: dict[str, str] = Field(
        default_factory=dict,
        description="What each servo/motor output drives, with the place of a lift motor: the RCOU field that logs it.",
    )
    battery_cells: int | None = Field(default=None, description="Estimated LiPo cell count (S).")
    battery_capacity_mah: float | None = None
    nominal_voltage_v: float | None = None
    max_voltage_v: float | None = None
    hover_throttle: float | None = Field(
        default=None,
        description="What it hovers on (0..1), measured in level hover: the share of full thrust the motor outputs give, else "
        "CTUN.ThO, the throttle asked for before the firmware's corrections for battery voltage and air density; else "
        "MOT_THST_HOVER. `assessment` says which.",
    )
    power_margin_pct: float | None = Field(
        default=None, description="Spare throttle above hover (100*(1-hover)); low = underpowered."
    )
    thrust_to_weight_estimate: float | None = Field(
        default=None, description="Rough max-thrust/weight (~1/hover_throttle)."
    )
    yaw_output_median: float | None = Field(
        default=None,
        description="Copter, QuadPlane: median yaw controller output in flight (RATE.YOut, -1 to 1, positive clockwise). 0 is a craft "
        "in balance; a steady one means one spin direction works harder than the other (a tilted motor, unlike motors or props, or "
        "wind on the fin). The motors check reports it from 0.12 on, held for 90% of the flight, or less on a craft that hovers on little.",
    )
    assessment: list[str] = Field(
        default_factory=list, description="Plain-language physical observations (e.g. 'underpowered')."
    )
    unusual_settings: list[UnusualSetting] = Field(
        default_factory=list,
        description="Parameters set to a value few of several hundred other craft of this kind have, the most telling "
        "first and 15 at most. Not wrong for that: check those that bear on what the user saw. Empty for rovers, boats and "
        "subs, which have no table.",
    )
    notes: list[str] = Field(default_factory=list)
    references: list[Reference] = Field(default_factory=list)
