# SPDX-License-Identifier: AGPL-3.0-only
"""Score diagnosis reports against labelled real flights.

Each label category maps to the checks whose findings would point a reader at that
cause. A report *hits* when its first WARN/CRITICAL finding (report order: before the
impact, most severe first) comes from one of those checks; *top-3* counts a hit in the
first three. A CRITICAL finding from any other check is a *false critical*: on a flight
whose cause was something else, it would send the reader down the wrong path. Findings
that only record the crash itself (ERR CRASH_CHECK, the crash-check disarm) name no
cause and are never false; nor is one that states the labelled cause itself (``cause``). For ``not_a_fault`` flights every other CRITICAL is false. ``pilot_error`` and ``firmware_bug``
have no check that could name them; they only count towards false criticals.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from ardupilot_mcp.model import DiagnosisReport, Severity

# Label category -> checks whose findings name that cause.
CATEGORY_CHECKS: dict[str, set[str]] = {
    "vibration": {"vibration"},
    "power_brownout": {"power"},
    "thrust_loss_motor_esc": {"thrust_loss", "motors", "esc"},
    "compass_interference": {"compass", "calibration", "circling"},
    "gps": {"gps", "sensors"},
    "ekf": {"ekf", "baro"},
    "rc_failsafe_link": {"rcin"},
    "tuning_oscillation": {"attitude"},
    "mechanical_frame": {"motors", "attitude"},
    # landing: a flare that left the sink in place names the flare timing parameters.
    "configuration": {"config", "param_audit", "calibration", "prearm", "sensors", "landing"},
    "not_a_fault": set(),
    "pilot_error": set(),
    "firmware_bug": set(),
}
# Categories where no check can name the cause: scored for false criticals only.
UNSCORABLE = {"not_a_fault", "pilot_error", "firmware_bug"}

# The events, firmware and integrity checks report many subsystems; their title says
# which one. ERR subsystem names: ardupilot_mcp/ardupilot_meta.ERR_SUBSYSTEMS.
_TITLE_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("EKF", "ekf"),
    ("FAILSAFE_RADIO", "rc_failsafe_link"),
    ("Error: RADIO", "rc_failsafe_link"),
    ("radio failsafe", "rc_failsafe_link"),
    ("FAILSAFE_BATT", "power_brownout"),
    ("battery failsafe", "power_brownout"),
    ("GPS", "gps"),
    ("COMPASS", "compass_interference"),
    ("THRUST_LOSS", "thrust_loss_motor_esc"),
    ("thrust loss", "thrust_loss_motor_esc"),
    ("Yaw imbalance", "mechanical_frame"),
    ("vibration", "vibration"),
    ("VIBE", "vibration"),
    # The EKF lost its position source (GPS): dead-reckoning verdict, ERR and ModeReason 50.
    ("dead reckoning", "ekf"),
    ("dead reckoning", "gps"),
    ("dead-reckoning", "ekf"),
    ("dead-reckoning", "gps"),
    ("DEADRECKON", "ekf"),
    ("DEADRECKON", "gps"),
    ("INTERNAL_ERROR", "firmware_bug"),
    # A mission that disarms the vehicle in the air is a setup error.
    ("mission item", "configuration"),
    # A recording that stops mid-flight is the brown-out signature (integrity check).
    ("ended while armed", "power_brownout"),
)
_TITLE_ROUTED = ("events", "firmware", "integrity")
# Findings of other checks whose title names a cause beyond their check's categories.
_TITLE_EXTRA: tuple[tuple[str, str, str], ...] = (
    # motors: a yaw loop turning the wrong way is a frame type or motor direction set wrong.
    ("motors", "against the controller", "configuration"),
)
# Events/firmware titles that mark the crash itself (ERR CRASH_CHECK, the crash-check
# disarm, ModeReason 19). They name no cause, so they are never a false critical.
_IMPACT_TITLES: tuple[str, ...] = ("CRASH_CHECK", "crash and disarmed", "crash failsafe")


def finding_categories(check_id: str, title: str) -> set[str]:
    """Label categories a finding points at."""
    if check_id in _TITLE_ROUTED:
        return {cat for key, cat in _TITLE_CATEGORIES if key.lower() in title.lower()}
    extra = {cat for check, key, cat in _TITLE_EXTRA if check == check_id and key.lower() in title.lower()}
    return extra | {cat for cat, checks in CATEGORY_CHECKS.items() if check_id in checks}


def is_impact_marker(check_id: str, title: str) -> bool:
    """True for a finding that records the crash itself rather than a cause."""
    return check_id in ("events", "firmware") and any(k.lower() in title.lower() for k in _IMPACT_TITLES)


@dataclass
class Score:
    id: str
    category: str
    expected: list[str]
    top_check: str | None
    hit: bool | None  # None = category not scorable
    top3: bool | None
    onset_check: str | None
    false_criticals: list[str] = field(default_factory=list)
    false_criticals_before_impact: int = 0
    false_criticals_explained: int = 0  # the report itself names another finding as their cause
    cause_top1: bool | None = None  # None = no cause pattern for this entry
    cause_top3: bool | None = None


def names_cause(entry: dict, check_id: str, title: str) -> bool:
    """True when a finding states the entry's labelled cause (its ``cause`` patterns)."""
    return any(
        re.fullmatch(check, check_id) and re.search(pattern, title, re.IGNORECASE)
        for check, pattern in entry.get("cause", [])
    )


def score_report(entry: dict, report: DiagnosisReport) -> Score:
    cat = entry["category"]
    accepted = {cat, *entry.get("secondary", [])}
    ranked = [f for f in report.findings if f.severity in (Severity.WARN, Severity.CRITICAL)]
    top = ranked[0].check_id if ranked else None
    scorable = cat not in UNSCORABLE
    hit = (
        (bool(ranked) and cat in finding_categories(ranked[0].check_id, ranked[0].title))
        if scorable
        else None
    )
    top3 = any(cat in finding_categories(f.check_id, f.title) for f in ranked[:3]) if scorable else None
    false_findings = [
        f
        for f in report.findings
        if f.severity == Severity.CRITICAL
        and not (finding_categories(f.check_id, f.title) & accepted)
        and not is_impact_marker(f.check_id, f.title)
        and not names_cause(entry, f.check_id, f.title)
    ]
    false_crit = [f.check_id for f in false_findings]
    primary = CATEGORY_CHECKS.get(cat, set())
    onset = report.incident.first_anomaly_check_id if report.incident else None
    return Score(
        id=entry["id"],
        category=cat,
        expected=sorted(primary),
        top_check=top,
        hit=hit,
        top3=top3,
        onset_check=onset,
        false_criticals=false_crit,
        false_criticals_before_impact=sum(1 for f in false_findings if not f.after_impact),
        false_criticals_explained=sum(1 for f in false_findings if f.explained_by),
        cause_top1=names_cause(entry, ranked[0].check_id, ranked[0].title)
        if "cause" in entry and ranked
        else (False if "cause" in entry else None),
        cause_top3=any(names_cause(entry, f.check_id, f.title) for f in ranked[:3])
        if "cause" in entry
        else None,
    )


def summarize(scores: list[Score]) -> dict:
    scored = [s for s in scores if s.hit is not None]
    fc = Counter(c for s in scores for c in s.false_criticals)
    return {
        "logs": len(scores),
        "scored": len(scored),
        "top1_hits": sum(1 for s in scored if s.hit),
        "top3_hits": sum(1 for s in scored if s.top3),
        "logs_with_false_critical": sum(1 for s in scores if s.false_criticals),
        "false_criticals_total": sum(len(s.false_criticals) for s in scores),
        "false_criticals_by_check": dict(fc.most_common()),
        "false_criticals_before_impact": sum(s.false_criticals_before_impact for s in scores),
        "false_criticals_explained": sum(s.false_criticals_explained for s in scores),
        "cause_scored": sum(1 for s in scores if s.cause_top1 is not None),
        "cause_top1": sum(1 for s in scores if s.cause_top1),
        "cause_top3": sum(1 for s in scores if s.cause_top3),
    }
