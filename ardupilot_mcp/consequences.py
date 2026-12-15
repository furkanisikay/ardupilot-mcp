# SPDX-License-Identifier: AGPL-3.0-only
"""Estimator rejections that began while the aircraft was already out of control.

A tumbling aircraft makes the EKF's innovations jump: the IMU sees rates and accelerations
far outside normal flight and the GPS velocity no longer matches the prediction, so the
velocity, position and compass test ratios cross 1.0. An EKF rejection that begins inside
an attitude-tracking failure (or within ``SLACK_S`` of its end) began after the loss of
control, so it cannot have caused it. It stays in the report as a WARN that says so,
instead of a CRITICAL that reads as a second, independent fault.

The same holds after motors stop driving: the aircraft drops, and the fall moves it in a way
the EKF's prediction did not expect. The firmware's "Potential Thrust Loss" is not counted: it
flags saturated motors on a craft that may fly on for minutes (one forum log, 233 s).

Design choice; the loss of control is the attitude check's CRITICAL (for Copter, the
firmware's own loss-of-control line of 30 deg held for 1 s) or the esc check's CRITICAL for
motors that lost power while still commanded, or an attitude WARN whose roll, pitch or lean
error passed the firmware's 30 deg loss-of-control angle without holding it for 1 s (a growing
oscillation crosses zero every swing).
"""

from __future__ import annotations

from .checks.attitude import LEAN_CRIT_DEG
from .checks.config import RC_RETURN_DISARM_TITLE
from .checks.gps import LATE_EKF_FOLLOW_S
from .checks.motors import UNDERPOWERED_TITLE
from .model import Finding, Severity

# Design choice: an EKF rejection up to this long after a loss of control ends still
# belongs to it (the test ratios are filtered and lag the motion).
SLACK_S = 2.0
# Design choice: an attitude loss is the thrust loss's consequence only when it starts within
# this long of the thrust loss beginning. On the real logs the linked ones start 1.0-2.1 s after
# it; the next one starts 18.9 s after, while thrust boost was still logged, a separate event.
THRUST_LOSS_ATTITUDE_S = 5.0
# Checks whose CRITICAL is a loss of control: attitude lost, or motors that stopped driving
# (the esc check has no other CRITICAL).
LOSS_OF_CONTROL_CHECKS = {"attitude": "the loss of attitude control", "esc": "the loss of motor power"}


def _loss_of_control(findings: list[Finding]) -> list[tuple[float, float, str, Finding]]:
    """(start, end, what, finding) for every loss-of-control finding."""
    out = [
        (
            f.evidence.time_start_s,
            f.evidence.time_end_s or f.evidence.time_start_s,
            LOSS_OF_CONTROL_CHECKS[f.check_id],
            f,
        )
        for f in findings
        if f.check_id in LOSS_OF_CONTROL_CHECKS
        and f.severity == Severity.CRITICAL
        and f.evidence.time_start_s is not None
    ]
    # An attitude warning whose roll/pitch error went past the firmware's loss-of-control
    # angle was out of control too, even when an oscillation kept it from holding 1 s.
    out += [
        (
            f.evidence.time_start_s,
            f.evidence.time_end_s or f.evidence.time_start_s,
            "the attitude excursion",
            f,
        )
        for f in findings
        if f.check_id == "attitude"
        and f.severity == Severity.WARN
        and f.evidence.time_start_s is not None
        and _peak_tilt_error(f) >= LEAN_CRIT_DEG
    ]
    return out


def downgrade_rejections_after_loss_of_control(findings: list[Finding]) -> list[Finding]:
    """EKF CRITICALs that began during a loss-of-control CRITICAL become WARNs that say so."""
    windows = [(a, b, what) for a, b, what, _ in _loss_of_control(findings)]
    if not windows:
        return findings
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "ekf" or f.severity != Severity.CRITICAL or t is None:
            continue
        hit = [(a, what) for a, b, what in windows if a < t <= b + SLACK_S]
        if not hit:
            continue
        onset, what = min(hit)
        f.severity = Severity.WARN
        f.explanation += (
            f" It began {t - onset:.1f} s after {what} at t={onset:.1f}s, so it cannot have "
            "caused it: an aircraft out of control makes the estimator's innovations jump."
        )
        f.evidence.samples["after_loss_of_control_s"] = round(t - onset, 1)
    return findings


def link_position_rejections_to_late_gps(findings: list[Finding]) -> list[Finding]:
    """EKF position rejections the GPS update-rate finding traced to its late frames name it."""
    for gps in findings:
        if gps.check_id != "gps" or not gps.evidence.samples.get("ekf_rejections_linked"):
            continue
        g0, g1 = gps.evidence.time_start_s, gps.evidence.time_end_s
        if g0 is None or g1 is None:
            continue
        for f in findings:
            t = f.evidence.time_start_s
            if f.check_id != "ekf" or "position variance (SP)" not in f.title or t is None:
                continue
            if g0 - LATE_EKF_FOLLOW_S <= t <= g1 + LATE_EKF_FOLLOW_S and gps.title not in f.explained_by:
                f.explained_by.append(gps.title)
                f.explanation += (
                    f" It began while the GPS was delivering late frames ({gps.title.lower()}), and the EKF's "
                    "position rejections followed those frames, so the receiver is the cause to fix first."
                )
    return findings


def link_rejections_to_earlier_compass(findings: list[Finding]) -> list[Finding]:
    """An EKF velocity/position rejection inside an earlier compass rejection (same core) names it.

    The EKF predicts velocity by rotating the IMU's velocity increments through its attitude,
    yaw included; a yaw pulled off by bad magnetometer data makes that prediction disagree with
    the GPS, so the compass rejection that was already running is the cause to look at first.
    """
    mags = [f for f in findings if f.check_id == "ekf" and "magnetometer variance (SM)" in f.title]
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "ekf" or not ("(SV)" in f.title or "(SP)" in f.title) or t is None:
            continue
        for m in mags:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            same_core = m.evidence.samples.get("ekf_core") == f.evidence.samples.get("ekf_core")
            if (
                same_core
                and m0 is not None
                and m1 is not None
                and m0 < t <= m1
                and m.title not in f.explained_by
            ):
                f.explained_by.append(m.title)
                f.explanation += (
                    f" The compass rejection on the same core began {t - m0:.1f} s earlier and was still "
                    "running: a yaw estimate pulled off by bad magnetometer data makes the predicted velocity "
                    "disagree with the GPS, so check the compass first."
                )
    return findings


def link_recording_end_to_loss_of_control(findings: list[Finding]) -> list[Finding]:
    """A recording that ended armed at the end of a loss of control names it: the crash cut it."""
    windows = _loss_of_control(findings)
    for f in findings:
        end = f.evidence.samples.get("log_end_s")
        if f.check_id != "integrity" or f.title != "Recording ended while armed" or end is None:
            continue
        hit = [(a, what, g) for a, b, what, g in windows if b >= float(end) - SLACK_S]
        if not hit:
            continue
        a, what, g = min(hit, key=lambda h: h[0])
        if g.title not in f.explained_by:
            f.explained_by.append(g.title)
            f.explanation += (
                f" It stopped at the end of {what} that began at t={a:.1f}s, so the crash it led to is what "
                "cut the recording, not a power loss in the air."
            )
    return findings


def link_attitude_loss_to_yaw_imbalance(findings: list[Finding]) -> list[Finding]:
    """An attitude CRITICAL during a yaw imbalance that was already running names it.

    A constant yaw correction is a mechanical fault (twisted mounts, mismatched motors) that was
    there before the attitude was lost, and it had already used up part of the yaw headroom.
    """
    imbalances = [f for f in findings if f.check_id == "motors" and f.title.startswith("Yaw imbalance")]
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or t is None:
            continue
        for m in imbalances:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            if m0 is None or m1 is None or not m0 < t <= m1 + SLACK_S or m.title in f.explained_by:
                continue
            f.explained_by.append(m.title)
            f.explanation += (
                f" A constant yaw correction had been running for {t - m0:.1f} s when the attitude was lost "
                "(see the yaw imbalance finding): an earlier mechanical fault that had already used up part "
                "of the yaw headroom, so fix it first."
            )
    return findings


def link_attitude_loss_to_thrust_loss(findings: list[Finding]) -> list[Finding]:
    """An attitude CRITICAL that starts during a thrust loss already under way names it."""
    losses = [f for f in findings if f.check_id == "thrust_loss" and f.severity == Severity.CRITICAL]
    for f in findings:
        t = f.evidence.time_start_s
        if f.check_id != "attitude" or f.severity != Severity.CRITICAL or t is None:
            continue
        for m in losses:
            m0, m1 = m.evidence.time_start_s, m.evidence.time_end_s
            if (
                m0 is None
                or m1 is None
                or not m0 <= t <= min(m1 + SLACK_S, m0 + THRUST_LOSS_ATTITUDE_S)
                or m.title in f.explained_by
            ):
                continue
            f.explained_by.append(m.title)
            f.explanation += (
                f" The thrust loss had begun {t - m0:.1f} s before (see the thrust-loss finding): the attitude "
                "was lost because that motor stopped producing its share of thrust."
            )
    return findings


def link_thrust_loss_to_underpowered(findings: list[Finding]) -> list[Finding]:
    """A thrust-loss finding on a copter that hovers above the usual throttle range names it.

    Copter's thrust-loss check fires when the throttle is near its maximum while the copter still
    descends; a copter that needs most of its throttle to hover reaches that in ordinary flight.
    A thrust loss found from a loss of attitude toward one motor (``peak_err_deg``) is a failed
    motor, not weight, and is left alone.
    """
    under = [f for f in findings if f.check_id == "motors" and f.title.startswith(UNDERPOWERED_TITLE)]
    if not under:
        return findings
    for f in findings:
        if (
            f.check_id != "thrust_loss"
            or "peak_err_deg" in f.evidence.samples
            or under[0].title in f.explained_by
        ):
            continue
        f.explained_by.append(under[0].title)
        f.explanation += (
            " The copter hovers near the top of its throttle range (see the underpowered finding), so "
            "running out of thrust is expected from its weight before any motor fault; fix that first."
        )
    return findings


def link_disarm_to_rc_return(findings: list[Finding]) -> list[Finding]:
    """The in-flight disarm the events check reports names the switch-on-RC-return finding for it."""
    for cause in (f for f in findings if f.check_id == "config" and f.title == RC_RETURN_DISARM_TITLE):
        t = cause.evidence.time_end_s
        for f in findings:
            if (
                f.check_id == "events"
                and f.title.startswith("Disarmed in flight")
                and t is not None
                and f.evidence.time_start_s == t
                and cause.title not in f.explained_by
            ):
                f.explained_by.append(cause.title)
                f.explanation += (
                    " This disarm came from the arm/disarm switch as the RC link returned (see that finding)."
                )
    return findings


def _peak_tilt_error(f: Finding) -> float:
    """The largest roll, pitch or lean tracking error an attitude finding recorded (deg)."""
    peaks = [
        float(v)
        for k, v in f.evidence.samples.items()
        if k.startswith("peak_err_deg_") and not k.endswith("_yaw") and isinstance(v, (int, float))
    ]
    return max(peaks, default=0.0)


def explanations_first(findings: list[Finding]) -> list[Finding]:
    """Move each finding another one names in ``explained_by`` to just before it.

    Runs on the sorted list. Only titles present in the report move; a finding is moved once,
    in front of the first finding that names it.
    """
    out = list(findings)
    for f in findings:
        for title in f.explained_by:
            causes = [c for c in out if c.title == title and c is not f]
            if not causes:
                continue
            cause = causes[0]
            if out.index(cause) > out.index(f):
                out.remove(cause)
                out.insert(out.index(f), cause)
    return out
