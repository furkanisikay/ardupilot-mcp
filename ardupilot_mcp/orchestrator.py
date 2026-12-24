# SPDX-License-Identifier: AGPL-3.0-only
"""Diagnosis orchestrator: run the check registry over a FlightLog.

This is the reliable backbone. It runs every registered check (with skip/error
isolation), aggregates findings, ranks them by severity then time (a finding another one names
as its explanation goes in front of it), and produces
a deterministic ``summary_text`` skeleton. The LLM enriches that summary; it
never invents findings the engine did not produce.
"""

from __future__ import annotations

from . import ardupilot_docs as docs
from .ardupilot_meta import names_in_log
from .checks.attitude import NOISE_TITLE, AttitudeTrackingCheck, advise_on_named_setting
from .checks.base import Check, get_checks
from .checks.events import MOTOR_TEST_TITLE
from .checks.gps import NO_FIX
from .checks.prearm import BLOCKED_TITLE, BLOCKED_TITLES, is_arming_failure
from .consequences import (
    airspeed_sensor_before_its_limits,
    downgrade_after_impact,
    downgrade_critical_battery_flown_out,
    downgrade_flown_out,
    downgrade_gps_loss_after_loss_of_control,
    downgrade_loss_flown_on_after,
    downgrade_losses_after_hit,
    downgrade_manual_throttle_drop_after_failure,
    downgrade_rc_loss_after_loss_of_control,
    downgrade_rc_loss_before_return_disarm,
    downgrade_recovered_attitude_loss,
    downgrade_rejections_after_loss_of_control,
    downgrade_rejections_flown_through,
    downgrade_transition_flown_home,
    downgrade_vibration_from_loss,
    downgrade_voltage_drop_after_loss_of_control,
    earlier_flight_last,
    explanations_first,
    fault_of_the_moment_first,
    flown_through_warnings,
    is_shifted_accelerometer,
    join_overload_to_gps_loss,
    link_attitude_loss_to_airspeed_jumps,
    link_attitude_loss_to_control_setup,
    link_attitude_loss_to_missing_tune,
    link_attitude_loss_to_oscillation,
    link_attitude_loss_to_plane_failsafe,
    link_attitude_loss_to_running_fault,
    link_attitude_loss_to_spent_pack,
    link_attitude_loss_to_steep_launch,
    link_attitude_loss_to_throttle_cut,
    link_attitude_loss_to_thrust_loss,
    link_attitude_loss_to_yaw_imbalance,
    link_attitude_to_interlock,
    link_compass_rejection_to_interference,
    link_disarm_to_battery_failsafe,
    link_disarm_to_rc_glitches,
    link_disarm_to_rc_return,
    link_disarm_to_stick_switch,
    link_faults_to_stopped_unit,
    link_height_rejections_to_barometer,
    link_lane_jump_to_yaw_source,
    link_loss_to_blind_flight,
    link_position_rejections_to_late_gps,
    link_power_loss_to_tumble,
    link_recording_end_to_loss_of_control,
    link_rejections_to_earlier_compass,
    link_rejections_to_gps_height,
    link_rejections_to_shifted_accelerometer,
    link_rejections_to_turned_external_nav,
    link_rejections_to_vibration,
    link_rejections_to_vibration_trigger,
    link_rejections_to_wrong_gps,
    link_rejections_to_wrong_heading,
    link_shaking_stop_to_oscillation,
    link_thrust_loss_to_falling_pack,
    link_thrust_loss_to_oscillation,
    link_thrust_loss_to_underpowered,
    link_to_barometer_jump,
    link_to_running_cause,
    link_velocity_rejections_to_gps_loss,
    link_velocity_rejections_to_late_vz,
    link_vibration_to_oscillation,
    name_the_motor_that_kept_it_down,
    note_oscillation_on_power_loss,
    note_steady_error_without_integrator,
    recovered_loss_first,
    spikes_of_the_crash,
    survived_faults_last,
)
from .dedupe import fold_related, join_repeats, join_twins, merge_duplicates
from .flight_log import FlightLog
from .flights import DROP_S, flight_of_impact, flights
from .logging_advice import logging_advice
from .model import (
    CheckStatus,
    DiagnosisReport,
    Finding,
    Flight,
    IncidentTimeline,
    Reference,
    Severity,
    SkippedCheck,
)
from .setup_lines import setup_lines
from .timeline import (
    END_ARMED_LABEL,
    FLOWN_ON_S,
    REPORTS,
    build_timeline,
    closest_to_impact,
    hard_hits,
    is_setting,
    is_symptom,
    leading_finding,
    seen_again_until,
    split_conditions,
)

_GUIDANCE = (
    "Ground your explanation in the cited references and the firmware version in log_summary "
    "(behaviour and parameter meanings can differ by version). Compare `setup` with what the user saw: a wrong setting "
    "is the cause the findings miss most. Call the vehicle_profile tool for "
    "the airframe's physical configuration (frame, motor count, battery cells, hover throttle, power margin), and weave in any real-world details the user gives (weight, prop/motor size, wind). "
    "Report only what the deterministic findings show; cite the doc links rather than inventing causes. "
    "Start from how each flight ended (`flights`): a landing is not a crash, whatever the findings say. "
    "When `incident` has an impact, read back from it. Its onset is where the best-ranked finding of that flight "
    "that is an event began; the vehicle may have flown on from it for minutes. Findings flagged after_impact are consequences of the crash, unless they began in a later flight; say what "
    "preceded what, not what caused what. "
    "A finding's `related` list names the other log records of the same event (ERR, failsafe mode "
    "change, firmware message): they corroborate it, they are not separate problems."
)


# Notes of what was commanded, and of a compass that is switched off: they close the list, whenever the first command came.
_NOTES = ("Flight commands given in the air", "Armed by force")


def _finding_sort_key(
    f: Finding, critical: set[str], plane: bool = False, flown: frozenset[str] | set[str] = frozenset()
) -> tuple[bool, int, bool, float]:
    # Consequences of a crash last; then most severe first; then a warning that a critical finding already
    # explains, a symptom, a GPS or supply warning the vehicle flew on after (flown), messages it took off with anyway, and a
    # QuadPlane's noisy lift-motor output (labelled as the
    # cause on two of the 8 forum logs that have it, against six of 11 copters), after those that stand on their own; then earliest evidence first.
    t = f.evidence.time_start_s if f.evidence.time_start_s is not None else float("inf")
    # What kept a vehicle that never armed from arming is the answer to its log, except for want of a fix alone, as on every bench.
    # An accelerometer the EKF flew on that averages wrong upsets the height all flight long: it opens the warnings. On the
    # eight forum logs with one the label names the vibration, the accelerometer or its calibration.
    if is_shifted_accelerometer(f):
        t = float("-inf")
    later = (
        (
            f.check_id == "prearm"
            and "Takeoff blocked" not in f.title
            and (
                not f.title.startswith(BLOCKED_TITLE)
                or (f.title.endswith(f"({NO_FIX})") and "; " not in f.title)
            )
        )
        or is_symptom(f)
        or not critical.isdisjoint(f.explained_by)
    )
    later = later or f.title in flown or (plane and f.title.startswith(NOISE_TITLE))
    if f.title.startswith(_NOTES) or f.title.endswith(", switched off)"):
        later, t = True, float("inf")
    later = later and (f.severity != Severity.CRITICAL or is_symptom(f, REPORTS))
    return (f.after_impact, -f.severity.rank, later, t)


def diagnose(log: FlightLog, checks: list[Check] | None = None) -> DiagnosisReport:
    """Run all checks and assemble a DiagnosisReport."""
    checks = checks if checks is not None else get_checks()

    results = [c.execute(log) for c in checks]

    findings: list[Finding] = []
    for r in results:
        r.finding_count = len(r.findings)
        findings.extend(r.findings)
        # Each finding is reported once, in the top-level list: duplicating it in
        # results[] doubled the payload (and the LLM's token bill) for no information.
        r.findings = []
    # One event, one finding: ERR/MODE/firmware echoes join the finding that measured it.
    findings = merge_duplicates(findings, log.params)
    # An EKF rejection that began during a loss of control is its consequence, not a cause.
    findings = downgrade_rejections_after_loss_of_control(findings, log)
    # So does a pack that sags while the motors fight for the attitude.
    findings = downgrade_voltage_drop_after_loss_of_control(findings)
    # A GPS and a compass that stopped at one moment explain what the EKF and the firmware did next.
    findings = link_faults_to_stopped_unit(findings)
    findings = join_overload_to_gps_loss(findings)
    # Rejections on an external position whose axes do not match the heading are its effect.
    findings = link_rejections_to_turned_external_nav(findings)
    findings = link_lane_jump_to_yaw_source(findings)
    # An EKF position rejection the GPS rate finding traced to late frames names it as its cause.
    findings = link_position_rejections_to_late_gps(findings)
    # EKF rejections of a GPS that lost its altitude while it was the height source name it.
    findings = link_rejections_to_gps_height(findings)
    # So do rejections of a receiver that was about to lose its fix.
    findings = link_velocity_rejections_to_gps_loss(findings)
    # Height rejections during lane switches that the barometer set off name them.
    findings = link_height_rejections_to_barometer(findings)
    findings = link_to_barometer_jump(findings)
    # Velocity rejections with a receiver whose vertical velocity comes late are its effect.
    findings = link_velocity_rejections_to_late_vz(findings)
    # Height and velocity rejections on an accelerometer that averages wrong name it.
    findings = link_rejections_to_shifted_accelerometer(findings)
    # EKF rejections that begin during critical vibration name it.
    findings = link_rejections_to_vibration(findings)
    # So do those on a lane whose vibration set off the firmware's vibration compensation in normal flight.
    # This makes the vibration of a secondary IMU critical, so it runs before the links that ask for a critical cause.
    findings = link_rejections_to_vibration_trigger(findings)
    # A yaw spin, a failed transition or an in-flight disarm that begins inside the fault behind it names it.
    findings = downgrade_manual_throttle_drop_after_failure(findings)
    findings = link_to_running_cause(findings)
    # What the attitude does while the interlock holds the drive off follows from that.
    findings = link_attitude_to_interlock(findings)
    findings = name_the_motor_that_kept_it_down(findings)
    findings = link_thrust_loss_to_falling_pack(findings, log)
    # The EKF rejects a compass that motor current moves.
    findings = link_compass_rejection_to_interference(findings)
    # A velocity/position rejection inside an earlier compass rejection on the same core names it.
    findings = link_rejections_to_earlier_compass(findings)
    # One without either, in a stretch flown on a wrong heading, names that.
    findings = link_rejections_to_wrong_heading(findings, log)
    # One that still has no explanation, while the receiver's own data are wrong, names the GPS finding.
    findings = link_rejections_to_wrong_gps(findings)
    # An attitude loss during a yaw imbalance that was already running names it.
    findings = link_attitude_loss_to_yaw_imbalance(findings, log)
    # A thrust-loss finding on a copter that hovers high in its throttle range names that.
    findings = link_thrust_loss_to_underpowered(findings)
    # One that named motor after motor in an oscillating copter names the oscillation.
    findings = link_thrust_loss_to_oscillation(findings)
    # ESCs that cut out after an oscillating output had been heated by it.
    findings = note_oscillation_on_power_loss(findings)
    # An attitude loss that starts while a motor's thrust loss is under way is its consequence.
    findings = link_attitude_loss_to_thrust_loss(findings, log)
    # The motors' power went only after the craft had tipped over.
    findings = link_power_loss_to_tumble(findings)
    # Vibration that starts with a motor's thrust loss is its effect.
    findings = downgrade_vibration_from_loss(findings, log)
    # A body that swings faster than the vibration filter's cutoff is in the vibration reading.
    findings = link_vibration_to_oscillation(findings, log)
    # An attitude loss inside a running battery, RC, yaw-spin or attitude fault is its consequence.
    findings = link_attitude_loss_to_running_fault(findings, log)
    # A plane lost while its radio failsafe was still on names it.
    findings = link_attitude_loss_to_plane_failsafe(findings)
    # One on a plane whose airspeed reading was jumping names the sensor.
    findings = link_attitude_loss_to_airspeed_jumps(findings, log)
    # An attitude loss on a vehicle with a dead rate integrator or a reversed rudder names that.
    findings = link_attitude_loss_to_control_setup(findings, log)
    findings = note_steady_error_without_integrator(findings, log)
    # One on a craft whose controller was oscillating until then names the oscillation.
    findings = link_attitude_loss_to_oscillation(findings)
    # An attitude loss after a launch too steep to fly is the stall that launch caused.
    findings = link_attitude_loss_to_steep_launch(findings)
    # The in-flight disarm a switch made as the RC link returned names that finding.
    findings = link_disarm_to_rc_return(findings)
    # One that followed a battery failsafe names it.
    findings = link_disarm_to_battery_failsafe(findings)
    # A loss of control in the mode the EKF failsafe chose names the navigation fault.
    findings = link_loss_to_blind_flight(findings, log)
    # An attitude loss while the throttle input is cut off names the cut.
    findings = link_attitude_loss_to_throttle_cut(findings)
    # One of a copter that already sank at full throttle names its low battery.
    findings = link_attitude_loss_to_spent_pack(findings, log)
    # A loss that none of these explains names a tune never made for this airframe.
    findings = link_attitude_loss_to_missing_tune(findings)
    # Advice about the minimum airspeed waits for a sensor that reads too low.
    findings = airspeed_sensor_before_its_limits(findings)
    # One made by a flight stick names the switch on that stick's channel.
    findings = link_disarm_to_stick_switch(findings)
    findings = link_disarm_to_rc_glitches(findings)
    # An RC loss the failsafe flew through until that disarm did not bring the vehicle down.
    findings = downgrade_rc_loss_before_return_disarm(findings)
    # A recording that ended armed at the end of a loss of control names it.
    if not log.meta.end_unread:  # there only the reading ended
        findings = link_recording_end_to_loss_of_control(findings)
    # One that stopped while the craft shook names the oscillation before it.
    findings = link_shaking_stop_to_oscillation(findings)
    # An RC link that failed during a loss of control did not start it.
    findings = downgrade_rc_loss_after_loss_of_control(findings, log)
    # Nor did a GPS that lost the sky in it.
    findings = downgrade_gps_loss_after_loss_of_control(findings, log)
    # A supply, GPS or RC link lost with a hard hit was knocked out by it.
    hits = hard_hits(log)
    findings = downgrade_losses_after_hit(findings, hits)
    # An EKF rejection that was over long before the flight ended did not end it.
    findings = downgrade_rejections_flown_through(findings, hits, log.meta.vehicle_kind)
    # A failed transition the QuadPlane landed from brought nothing down.
    findings = downgrade_transition_flown_home(findings, log.armed_intervals(), hits)
    # Flags after-impact findings (it must run before sorting).
    timeline = build_timeline(log, findings)
    findings = downgrade_after_impact(findings, log.armed_intervals(), timeline.impact_s)
    if timeline.impact_basis != END_ARMED_LABEL:  # there the recording ended, not the flight
        findings = spikes_of_the_crash(findings, timeline.impact_s)
    # What came and went long before a flight ended without a loss did not end it.
    findings = downgrade_flown_out(findings, log, timeline.impact_s, hits)
    # A pack that reached its critical level and still carried the vehicle to the end of the flight.
    findings = downgrade_critical_battery_flown_out(
        findings, log.armed_intervals(), timeline.impact_s, log, hits
    )
    # An attitude loss the vehicle recovered from and landed after did not bring it down.
    if any(f.check_id == "attitude" and f.severity == Severity.CRITICAL for f in findings):
        attitude = AttitudeTrackingCheck()
        recovered = attitude.recovered_at(log) if timeline.impact_s is None else None
        findings = (
            downgrade_recovered_attitude_loss(findings, recovered)
            if recovered is not None
            else downgrade_loss_flown_on_after(findings, attitude.flew_on_for(log, timeline.impact_s))
        )
    # The same warning over and over is one line with its times.
    findings = join_repeats(findings)
    critical = {f.title for f in findings if f.severity == Severity.CRITICAL}
    # A weak fix or a sagging pack that was over long before the flight was.
    flown = flown_through_warnings(findings, log, timeline.impact_s)
    findings.sort(key=lambda f: _finding_sort_key(f, critical, log.meta.vehicle_kind == "plane", flown))
    # A navigation fault the vehicle had flown through is not the first suspect for a loss of control.
    findings = survived_faults_last(findings)
    # Nor is a bare loss of attitude in a flight before the one that crashed.
    findings = earlier_flight_last(findings, timeline._impact_flight[0] if timeline._impact_flight else None)
    # Nor are sensor warnings before a loss of attitude the vehicle happened to recover from.
    findings = recovered_loss_first(findings)
    # A launch or a setting that went wrong just before a bare loss of attitude tells more than the loss.
    findings = fault_of_the_moment_first(findings)
    # A finding another one names as its explanation is listed before it.
    findings = explanations_first(findings)
    # The same of another EKF core, IMU or axis is one line.
    findings = join_twins(findings)
    # A loss that a setting explains advises on the setting, not on the airframe; it names the finding by its last title.
    findings = advise_on_named_setting(findings)
    timeline = build_timeline(log, findings)  # its onset follows the ranking
    incident = None
    if (
        timeline.onset_s is not None
        or timeline.impact_s is not None
        or timeline.conditions
        or leading_finding(findings, timeline)
    ):
        incident = timeline.model_copy(update={"events": []})

    # Attach authoritative ArduPilot doc references to each finding (vehicle-aware).
    kind = log.meta.vehicle_kind
    for f in findings:
        f.explanation = names_in_log(f.explanation, log.params)
        f.recommendation = f.recommendation and names_in_log(f.recommendation, log.params)
        if not f.references:
            f.references = docs.references_for(f.check_id, kind)
        f.related = fold_related(f.related, capped=bool(f._repeats_s))
    version_ref = docs.version_reference(log.meta.firmware_version, kind)
    report_refs = _dedupe_refs(
        [ref for f in findings for ref in f.references]
        + docs.baseline_references(kind)
        + ([version_ref] if version_ref else [])
    )

    skipped = [
        SkippedCheck(check_id=r.check_id, title=r.title, reason=r.skipped_reason or "")
        for r in results
        if r.status == CheckStatus.SKIPPED
    ]

    crit = sum(1 for f in findings if f.severity == Severity.CRITICAL)
    warn = sum(1 for f in findings if f.severity == Severity.WARN)
    info = sum(1 for f in findings if f.severity == Severity.INFO)

    flown_stretches = flights(log, timeline.impact_s, timeline.impact_basis)
    return DiagnosisReport(
        log_summary=log.summary(),
        findings=findings,
        setup=setup_lines(log, timeline.impact_s),
        results=results,
        checks_skipped=skipped,
        critical_count=crit,
        warn_count=warn,
        info_count=info,
        summary_text=_build_summary(
            log, findings, results, crit, warn, info, len(skipped), incident, flown_stretches
        ),
        references=report_refs,
        guidance=_GUIDANCE,
        flights=flown_stretches,
        incident=incident,
        logging_advice=logging_advice(log),
    )


def _dedupe_refs(refs: list[Reference]) -> list[Reference]:
    seen: set[str] = set()
    out: list[Reference] = []
    for r in refs:
        if r.url not in seen:
            seen.add(r.url)
            out.append(r)
    return out


def _which_flight(stretches: list[Flight], t: float | None, after_s: float = 0.0) -> str:
    """ " (flight 2)" for a moment in one of several flights, or up to ``after_s`` past its disarm."""
    if t is None or len(stretches) < 2:
        return ""
    n = next((n for n, x in enumerate(stretches, 1) if x.armed_s - 0.1 <= t <= x.disarmed_s + after_s), None)
    return f" (flight {n})" if n else ""


def _build_summary(
    log: FlightLog,
    findings: list[Finding],
    results: list,
    crit: int,
    warn: int,
    info: int,
    n_skipped: int,
    incident: IncidentTimeline | None,
    stretches: list[Flight],
) -> str:
    s = log.summary()
    lines: list[str] = []
    head = s.vehicle_type or "Vehicle"
    if s.firmware_version:
        head += f" ({s.firmware_version})"
    dur = f"{s.duration_s:.0f}s" if s.duration_s is not None else "unknown duration"
    lines.append(f"{head}, {dur} log.")

    if s.integrity.value != "ok":
        lines.append(
            f"Log integrity: {s.integrity.value} ({s.integrity_detail or 'see log_integrity finding'})."
        )

    if not stretches and (kept := next((f for f in findings if f.title.startswith(BLOCKED_TITLES)), None)):
        # The question such a log comes with; its finding may rank behind the measured fault.
        lines.append(
            f"{'Never armed' if log.never_armed else 'No arming is recorded'} in this log. {kept.title}. {kept.recommendation}"
        )
    elif log.never_armed and not any(
        is_arming_failure(str(r.get("Message") or "").lower()) for r in log.get("MSG")
    ):
        lines.append("Never armed in this log, and the firmware named no reason against it.")
    if not stretches and (test := next((f for f in findings if f.title == MOTOR_TEST_TITLE), None)):
        lines.append(
            f"{test.title}: {test.evidence.samples['tests']:.0f} run(s) from {test.evidence.time_start_s:.0f} s to "
            f"{test.evidence.time_end_s:.0f} s (see that finding)."
        )
    if len(stretches) > 3:
        lines.append(f"{len(stretches)} armed stretches, all in `flights`; the last ones:")
    crashed = flight_of_impact(stretches, incident.impact_s if incident else None) + 1
    for n, x in enumerate(stretches, 1):
        if n <= len(stretches) - 3 and n != crashed:
            continue
        top_m = f", up to {x.max_height_m:.0f} m" if x.max_height_m else ""
        lines.append(
            f"Flight {n} of {len(stretches)} (armed {x.armed_s:.0f}-{x.disarmed_s:.0f}s{top_m}): {x.ended}."
        )

    if incident is not None:
        armed = log.armed_intervals()
        first, late = leading_finding(findings, incident), closest_to_impact(findings, incident)
        event = ""
        if incident.onset_s is not None:
            event = f"{incident.onset_basis} @ {incident.onset_s:.0f}s{_which_flight(stretches, incident.onset_s)}"
            before = (incident.impact_s or 0.0) - incident.onset_s
            if before >= FLOWN_ON_S:
                event += f", {before:.0f} s before the impact"
                if not late:
                    event += f" (no event that stands on its own began in the last {FLOWN_ON_S:.0f} s)"
            event += "."
        if first:
            t, again = first.evidence.time_start_s, seen_again_until(first, incident)
            when = " (no single moment)" if t is None else f" @ {t:.0f}s{_which_flight(stretches, t)}"
            if again is not None:
                when = f", last seen @ {again:.0f}s{_which_flight(stretches, again)}, first{when}"
            behind = f"; the leading event ranks behind it: {event}" if event else "."
            if not event and stretches and is_setting(first, armed):
                lost = any(x.ended_badly for x in stretches)
                lines.append(
                    f"No {'finding shows how the flight went wrong' if lost else 'event while armed stands out'}. The best-ranked finding is a setting, a statistic or a state from the start: {first.title}{when}."
                )
            else:
                lines.append(f"Leading finding: {first.title}{when}{behind}")
        elif event:
            calm = incident.impact_s is None and not crit and not any(x.ended_badly for x in stretches)
            lines.append(
                f"Leading event{' while armed' if stretches else ''}"
                f"{' (no flight ended badly and no finding is critical)' if calm and stretches else ''}: {event}"
            )
        # Behind the leading event: on 25 forum logs with both, that one names the labelled cause on 14 and this one on 6.
        if late:
            t = late.evidence.time_start_s
            lines.append(f"Closest to the impact: {late.title} @ {t:.0f}s{_which_flight(stretches, t)}.")
        settings, lasting, moments = split_conditions(findings, incident, armed)
        for label, titles in (
            (
                "Settings, statistics and notes (context, not the onset)",
                [c for c in settings if stretches or not c.startswith(BLOCKED_TITLES)],
            ),
            ("From the start of the flight and through most of it", lasting),
            ("Also measured in flight", moments),
        ):
            if titles:
                more = f" (+{len(titles) - 3} more)" if len(titles) > 3 else ""
                lines.append(f"{label}: {'; '.join(titles[:3])}{more}.")
        if incident.impact_s is not None:
            n_after = sum(1 for f in findings if f.after_impact)
            tail = f"; {n_after} finding(s) start after it and are listed last" if n_after else ""
            which = _which_flight(stretches, incident.impact_s, DROP_S)
            lines.append(f"Impact: {incident.impact_basis} @ {incident.impact_s:.0f}s{which}{tail}.")

    if not findings:
        lines.append("No issues detected by the deterministic checks.")
    else:
        lines.append(f"{crit} critical, {warn} warning, {info} info finding(s).")
        top = findings[: min(3, len(findings))]
        for f in top:
            when = f" @ {f.evidence.time_start_s:.0f}s" if f.evidence.time_start_s is not None else ""
            when += _which_flight(stretches, f.evidence.time_start_s)
            lines.append(f"- [{f.severity.value}] {f.title}{when}")

    ran = sum(1 for r in results if r.status == CheckStatus.RAN)
    errored = sum(1 for r in results if r.status == CheckStatus.ERROR)
    tail = f"{ran} checks ran"
    if n_skipped:
        tail += f", {n_skipped} skipped (data not logged)"
    if errored:
        tail += f", {errored} errored"
    lines.append(tail + ".")
    return "\n".join(lines)
