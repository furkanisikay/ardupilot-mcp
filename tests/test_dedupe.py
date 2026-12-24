"""Tests for merging one event's echoes into the finding that measured it."""

from __future__ import annotations

import re

from ardupilot_mcp.ardupilot_meta import ERR_SUBSYSTEMS
from ardupilot_mcp.checks.firmware import FAILSAFE_REASONS, VERDICTS
from ardupilot_mcp.checks.util import make_finding
from ardupilot_mcp.dedupe import (
    MERGE_SLACK_S,
    VERDICT_TOPICS,
    fold_related,
    join_repeats,
    merge_duplicates,
    topic,
)
from ardupilot_mcp.model import Finding, Severity
from tests.helpers import make_flight_log

_SUBSYS = {name: n for n, name in ERR_SUBSYSTEMS.items()}
_REASON = {label: n for n, label in FAILSAFE_REASONS.items()}


def _f(check: str, sev: Severity, title: str, t0: float | None, t1: float | None = None):
    """A finding as its check produces it, structured samples included."""
    samples: dict[str, float] = {}
    if check == "events" and (m := re.match(r"Error: (\w+) \(ECode (\d+)\)", title)):
        samples = {"Subsys": _SUBSYS[m.group(1)], "ECode": int(m.group(2))}
    if check == "firmware" and title.startswith("Mode changed by "):
        samples = {"mode_reason": _REASON[title.removeprefix("Mode changed by ")]}
    return make_finding(
        check, sev, title, "x", time_start_s=t0, time_end_s=t1, message_types=[check.upper()], samples=samples
    )


def test_failsafe_echoes_join_the_measured_finding_and_raise_its_severity():
    rc = _f("rcin", Severity.WARN, "RC signal loss", 10.0, 14.0)
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_RADIO (ECode 1)", 10.5)
    mode = _f("firmware", Severity.WARN, "Mode changed by radio failsafe", 10.6)
    out = merge_duplicates([rc, err, mode])
    assert out == [rc]
    assert rc.severity == Severity.CRITICAL
    assert rc.related == [
        "events: Error: FAILSAFE_RADIO (ECode 1) at t=10.5s",
        "firmware: Mode changed by radio failsafe at t=10.6s",
    ]
    assert "EVENTS" in rc.evidence.message_types


def test_gcs_failsafe_echoes_collapse_into_one_finding():
    verdict = _f("firmware", Severity.WARN, "Firmware triggered a GCS failsafe", 30.0)
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_GCS (ECode 1)", 30.1)
    mode = _f("firmware", Severity.WARN, "Mode changed by GCS failsafe", 30.2)
    out = merge_duplicates([verdict, err, mode])
    assert out == [verdict] and verdict.severity == Severity.CRITICAL


def test_a_fence_breach_is_one_finding_that_names_the_fence():
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_FENCE (ECode 1)", 71.1)
    mode = _f("firmware", Severity.WARN, "Mode changed by fence breach", 71.1)
    assert merge_duplicates([mode, err]) == [err]
    terrain = _f("events", Severity.WARN, "Error: FAILSAFE_TERRAIN (ECode 1)", 71.2)
    assert merge_duplicates([terrain, err]) == [terrain, err]
    back = _f("firmware", Severity.WARN, "Mode changed by terrain failsafe", 71.2)
    assert merge_duplicates([terrain, back]) == [back]
    dead = _f("events", Severity.WARN, "Error: FAILSAFE_DEADRECKON (ECode 1)", 80.0)
    mode = _f("firmware", Severity.WARN, "Mode changed by dead-reckoning failsafe", 80.1)
    assert merge_duplicates([dead, mode]) == [mode]


def test_echo_far_from_the_event_stays_separate():
    rc = _f("rcin", Severity.WARN, "RC signal loss", 10.0, 14.0)
    late = _f("events", Severity.CRITICAL, "Error: FAILSAFE_RADIO (ECode 1)", 14.0 + MERGE_SLACK_S + 1)
    assert merge_duplicates([rc, late]) == [rc, late]


def test_different_topics_never_merge():
    rc = _f("rcin", Severity.WARN, "RC signal loss", 10.0, 14.0)
    batt = _f("events", Severity.CRITICAL, "Error: FAILSAFE_BATT (ECode 1)", 11.0)
    assert merge_duplicates([rc, batt]) == [rc, batt]


def test_echoes_without_a_measurement_collapse_into_the_firmware_message():
    # The firmware's own message names more than its ERR record, so it carries the event;
    # the event still starts at the earliest echo.
    a = _f("events", Severity.CRITICAL, "Error: CRASH_CHECK (ECode 1)", 50.0)
    b = _f("firmware", Severity.CRITICAL, "Firmware detected a crash and disarmed", 50.1)
    c = _f("firmware", Severity.CRITICAL, "Mode changed by crash failsafe", 50.2)
    out = merge_duplicates([a, b, c])
    assert out == [b] and len(b.related) == 2
    assert b.evidence.time_start_s == 50.0


def test_echoes_of_equal_rank_collapse_into_the_first():
    a = _f("events", Severity.CRITICAL, "Error: CRASH_CHECK (ECode 1)", 50.0)
    b = _f("events", Severity.CRITICAL, "Error: CRASH_CHECK (ECode 1)", 50.3)
    assert merge_duplicates([a, b]) == [a]


def test_an_info_finding_never_hosts_a_failsafe():
    lane = _f("ekf", Severity.INFO, "EKF primary core changed (lane switch)", 100.0, 120.0)
    err = _f("events", Severity.CRITICAL, "Error: EKFCHECK (ECode 2)", 110.0)
    out = merge_duplicates([lane, err])
    assert out == [lane, err] and lane.severity == Severity.INFO


def test_battery_failsafe_joins_battery_findings_only():
    batt = _f("power", Severity.WARN, "Battery reached low-voltage threshold", 200.0, 260.0)
    vcc = _f("power", Severity.WARN, "Board voltage (Vcc) dipped", 205.0)
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_BATT (ECode 1)", 210.0)
    out = merge_duplicates([batt, vcc, err])
    assert out == [batt, vcc] and batt.related and not vcc.related
    assert topic(vcc) is None


def test_the_most_severe_nearby_measurement_hosts_the_echo():
    warn = _f("ekf", Severity.WARN, "EKF velocity variance (SV)", 30.0, 31.0)
    crit = _f("ekf", Severity.CRITICAL, "EKF position variance (SP)", 32.0, 33.0)
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_EKFINAV (ECode 1)", 31.5)
    merge_duplicates([warn, crit, err])
    assert crit.related and not warn.related


def test_findings_without_a_time_are_left_alone():
    rc = _f("rcin", Severity.WARN, "RC signal loss", None)
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_RADIO (ECode 1)", None)
    assert merge_duplicates([rc, err]) == [rc, err]


def test_battery_failsafe_trails_the_threshold_by_batt_low_timer():
    # ArduCopter 4.6.3 SITL: threshold crossed at 342.4 s, FAILSAFE_BATT at 352.5 s.
    batt = _f("power", Severity.WARN, "Battery reached low-voltage threshold", 342.4)
    err = _f("events", Severity.CRITICAL, "Error: FAILSAFE_BATT (ECode 1)", 352.5)
    assert merge_duplicates([batt, err]) == [batt] and batt.severity == Severity.CRITICAL
    # With a 2 s timer the same gap is a separate event.
    batt2 = _f("power", Severity.WARN, "Battery reached low-voltage threshold", 342.4)
    err2 = _f("events", Severity.CRITICAL, "Error: FAILSAFE_BATT (ECode 1)", 352.5)
    assert merge_duplicates([batt2, err2], {"BATT_LOW_TIMER": 2}) == [batt2, err2]


def test_an_aggregated_echo_does_not_stretch_the_host_window():
    # A mode change repeated through the flight spans first..last occurrence; the host keeps
    # its own measured window (a stretched one reads as a flight-long condition).
    rc = _f("rcin", Severity.WARN, "RC signal loss", 10.0, 14.0)
    mode = _f("firmware", Severity.WARN, "Mode changed by radio failsafe", 10.6, 300.0)
    assert merge_duplicates([rc, mode]) == [rc]
    assert rc.evidence.time_end_s == 14.0


def test_separate_events_do_not_chain_into_one():
    errs = [_f("events", Severity.CRITICAL, "Error: FAILSAFE_RADIO (ECode 1)", t) for t in (10, 14, 18, 22)]
    out = merge_duplicates(errs)
    assert out == [errs[0], errs[2]]


def test_verdict_topics_name_real_firmware_verdicts():
    assert set(VERDICT_TOPICS) <= {v.title for v in VERDICTS}


def test_an_echo_that_came_first_moves_the_start_earlier():
    gps = _f("gps", Severity.CRITICAL, "GPS lost 3D fix during the flight", 50.5, 60.0)
    fs = _f("events", Severity.CRITICAL, "Error: FAILSAFE_GPS (ECode 1)", 46.0)
    merge_duplicates([gps, fs])
    assert gps.evidence.time_start_s == 46.0 and gps.evidence.time_end_s == 60.0


def test_the_end_of_an_earlier_glitch_does_not_move_the_start():
    # Forum log 88482_0: "GPS Glitch cleared" at 44.9 s, the next glitch at 48.3 s.
    glitch = _f("firmware", Severity.WARN, "Firmware reported a GPS glitch or compass error", 48.3)
    cleared = _f("prearm", Severity.INFO, "In-flight note: GPS Glitch cleared", 44.9)
    kept = merge_duplicates([glitch, cleared])
    assert kept == [glitch] and glitch.evidence.time_start_s == 48.3


def test_lane_switch_records_join_the_ekf_lane_switch_finding():
    lane = _f("ekf", Severity.INFO, "EKF primary core changed (lane switch)", 100.0, 120.0)
    baro = _f("ekf", Severity.WARN, "EKF lane switches driven by the barometer height", 100.0, 120.0)
    err = make_finding(
        "events",
        Severity.INFO,
        "EKF primary core changed to 1",
        "x",
        time_start_s=101.0,
        samples={"Subsys": 24, "core": 1},
    )
    assert merge_duplicates([lane, err]) == [lane] and lane.related
    assert merge_duplicates([baro, err]) == [baro] and baro.related


def test_in_flight_status_line_joins_the_event():
    rc = _f("rcin", Severity.WARN, "RC signal loss", 10.0, 14.0)
    note = _f("prearm", Severity.INFO, "Startup note: Radio Failsafe", 10.2)
    assert merge_duplicates([rc, note]) == [rc]


def test_reworded_title_does_not_change_the_topic():
    err = make_finding(
        "events", Severity.CRITICAL, "Radio failsafe ERR", "x", time_start_s=1.0, samples={"Subsys": 5}
    )
    assert topic(err) == "radio"


def test_an_internal_error_record_joins_the_finding_that_decodes_it():
    # Forum log 136161_0: ERR INTERNAL_ERROR 3 s before the PM record with the mask.
    err = _f("events", Severity.WARN, "Error: INTERNAL_ERROR (ECode 1)", 10.0)
    health = _f("health", Severity.WARN, "Autopilot raised internal errors", 13.0)
    health.evidence.samples["internal_error_mask"] = 1024.0
    assert merge_duplicates([err, health]) == [health]
    assert health.evidence.time_start_s == 10.0 and health.severity == Severity.WARN


def test_a_repeated_warning_is_one_finding():
    # Forum log 65365_4 logs the same refused mode change five times.
    errs = [_f("events", Severity.WARN, "Error: FLIGHT_MODE (ECode 5)", t) for t in (16.9, 45.5, 83.7)]
    other = _f("events", Severity.WARN, "Error: FLIGHT_MODE (ECode 6)", 50.0)
    late = _f("events", Severity.WARN, "Error: FLIGHT_MODE (ECode 5)", 90.0)
    late.after_impact = True
    crit = [_f("events", Severity.CRITICAL, "Motors stopped in flight", t) for t in (20.0, 30.0)]
    # Whatever order the check lists them in.
    out = join_repeats([errs[1], errs[0], errs[2], other, late, *crit])
    assert out == [errs[0], other, late, *crit]
    assert errs[0].evidence.time_end_s == 83.7 and "the last time at t=83.7s" in errs[0].explanation
    assert [r.rsplit("t=", 1)[1] for r in errs[0].related] == ["45.5s", "83.7s"]
    assert not other.related and "again" not in other.explanation


def test_an_err_record_the_firmware_repeats_is_one_critical_finding():
    # Forum log 82913_0: the fence failsafe came three times and pushed the disarm in the air out of the top three.
    def fence(t: float, severity: Severity = Severity.CRITICAL) -> Finding:
        return make_finding(
            "events",
            severity,
            "Error: FAILSAFE_FENCE (ECode 4)",
            "x",
            time_start_s=t,
            samples={"Subsys": 9, "ECode": 4},
        )

    repeats, warned = [fence(t) for t in (10.0, 20.0, 30.0)], fence(5.0, Severity.WARN)
    disarmed = [_f("events", Severity.CRITICAL, "Disarmed in flight (RC switch)", t) for t in (40.0, 50.0)]
    assert join_repeats([warned, *repeats, *disarmed]) == [warned, repeats[0], *disarmed]
    assert repeats[0].evidence.time_end_s == 30.0 and len(repeats[0].related) == 2
    # Forum log 73859_0: seventeen of them as notes, logged after the disarm.
    notes = [fence(t, Severity.INFO) for t in (60.0, 70.0)]
    assert join_repeats(notes) == notes[:1]


def test_a_startup_message_with_another_number_is_the_same_message():
    said = [
        _f("prearm", Severity.WARN, f"Startup warning: PreArm: EKF3 Yaw inconsistent by {n} deg", 10.0 * n)
        for n in (21, 24, 30)
    ]
    assert join_repeats(said) == said[:1]
    assert "inconsistent by 30 deg at t=300.0s" in said[0].related[-1]


def test_the_last_of_many_repeats_is_the_last_one_named():
    # Cut to ten lines first, the folded line said "(10 times, last at t=110.0s)" of thirty until t=300 s.
    (f,) = join_repeats(
        [_f("events", Severity.WARN, "Error: RADIO (ECode 1)", 10.0 * k) for k in range(1, 31)]
    )
    line = "events: Error: RADIO (ECode 1) at t=20.0s (29 times, last at t=300.0s)"
    assert fold_related(f.related, capped=True) == [line]
    # Lines of another core or IMU are added behind, whatever their time; one without a time is no last one.
    assert fold_related(["gps: Loss at t=30.0s", "gps: Loss at t=9.0s"]) == [
        "gps: Loss at t=9.0s (2 times, last at t=30.0s)"
    ]
    assert fold_related(["gps: Loss", "gps: Loss"]) == ["gps: Loss (2 times)"]
    gaps = [f"integrity: Gap at t={k}.0s (Gap {k})" for k in range(12)]
    other = [f"events: Error {k} at t={k}.0s" for k in range(12)]
    assert fold_related([*gaps, *other], capped=True)[-1] == "and 3 more"
    assert len(fold_related(other)) == 12


def test_many_repeats_are_not_all_listed_but_stay_in_the_timeline():
    from ardupilot_mcp.timeline import build_timeline

    (f,) = join_repeats(
        [_f("events", Severity.WARN, "Error: RADIO (ECode 1)", 10.0 * k) for k in range(1, 31)]
    )
    assert len(f.related) == 29
    log = make_flight_log({"EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": int(400e6), "Id": 11}]})
    assert [e.time_s for e in build_timeline(log, [f]).events if e.source == "finding:events"] == [
        10.0 * k for k in range(1, 31)
    ]


def test_the_same_of_another_core_or_axis_is_one_line():
    from ardupilot_mcp.dedupe import join_twins

    def f(check, title, start, end, severity=Severity.CRITICAL, advice="Balance the props.", **kw):
        made = make_finding(check, severity, title, "It peaked at 3. More.", recommendation=advice, **kw)
        made.evidence.time_start_s, made.evidence.time_end_s = start, end
        return made

    sh0 = f("ekf", "EKF height variance (SH) (core 0)", 10.0, 20.0)
    sh1 = f("ekf", "EKF height variance (SH) (core 1)", 12.0, 22.0, Severity.WARN)
    later = f("ekf", "EKF height variance (SH) (core 2)", 300.0, 310.0)
    y = f("vibration", "Elevated VibeY vibration", 5.0, 30.0)
    z = f("vibration", "Elevated VibeZ vibration", 6.0, 30.0, advice="Balance the props. Look at the arms.")
    loss = f("attitude", "Attitude tracking failure (roll)", 25.0, 26.0)
    loss.explained_by = [sh1.title, z.title]
    compass = [f("compass", f"Compass interference (compass {n})", 1.0, 2.0) for n in (1, 2)]
    kept = join_twins([sh0, y, z, sh1, later, loss, *compass])
    assert kept == [sh0, y, later, loss, *compass]
    assert sh0.related == ["ekf: EKF height variance (SH) (core 1) at t=12.0s (It peaked at 3)"]
    assert y.title == "Elevated VibeY and VibeZ vibration"
    assert y.recommendation == "Balance the props. Look at the arms."
    assert loss.explained_by == [sh0.title, y.title]


def test_the_other_axis_of_an_attitude_loss_joins_it_unless_it_has_its_own_cause():
    from ardupilot_mcp.dedupe import join_twins

    first, second, stall = (
        "Attitude tracking failure (roll)",
        "Attitude tracking failure (pitch)",
        "Stalled: too slow to stay in the air",
    )

    def run(own=(), host=(stall,), named=(first,), title=first, severity=Severity.CRITICAL):
        a, b = _f("attitude", Severity.CRITICAL, title, 10.0), _f("attitude", severity, second, 12.0)
        a.explained_by, b.explained_by = list(host), [*own, *named]
        return [(f.title, len(f.related)) for f in join_twins([a, b])]

    both = [("Attitude tracking failure (roll and pitch)", 1)]
    assert run() == run(own=[stall]) == both  # forum logs 97108_1 and 57706_0
    assert run(severity=Severity.WARN) == [(first, 1)]  # named after the axis that was lost
    apart = [(first, 0), (second, 0)]
    assert run(own=["Elevator held"]) == apart
    assert run(named=()) == apart
    suffixed = f"{first} as motor 3 lost thrust"
    assert run(title=suffixed, named=(suffixed,))[0] == (suffixed, 0)


def test_a_folded_repeat_names_the_largest():
    # Forum log 110673_0: the first gap is 24 s, a later one 38 s.
    def gap(t: float, size: float) -> Finding:
        text = f"A {size:.2f} s gap in IMU logging starts at t={t:.2f} s. The rest."
        return make_finding(
            "timing", Severity.WARN, "Logging gap", text, time_start_s=t, samples={"gap_s": size}
        )

    (host,) = join_repeats([gap(50.0, 24.0), gap(157.0, 38.0), gap(200.0, 5.0)])
    assert (
        "The largest came at t=157.0s: A 38.00 s gap in IMU logging starts at t=157.00 s." in host.explanation
    )
    (host,) = join_repeats([gap(50.0, 38.0), gap(157.0, 24.0)])
    assert "largest" not in host.explanation

    def prearm(t: float, off: int) -> Finding:
        return _f("prearm", Severity.WARN, f"Startup warning: PreArm: Compass offsets too high ({off})", t)

    (host,) = join_repeats([prearm(5.0, 610), prearm(9.0, 905)])
    assert "The largest came at t=9.0s" in host.explanation and "(905)" in host.explanation

    # An instance number or a voltage is no size.
    for said in ("Gyro {} not healthy", "Battery {} low voltage failsafe"):
        titles = [f"Startup warning: PreArm: {said.format(n)}" for n in (1, 2)]
        (host,) = join_repeats(
            [_f("prearm", Severity.WARN, x, t) for x, t in zip(titles, (5.0, 9.0), strict=True)]
        )
        assert "largest" not in host.explanation


def test_a_record_that_repeats_is_named_once():
    failsafe = "events: Error: FAILSAFE_RADIO (ECode 1) at t="
    lines = fold_related(
        [f"{failsafe}83.5s", f"{failsafe}84.2s", f"{failsafe}411.0s", "power: Sag at t=5.0s", "and 7 more"]
    )
    assert lines == [f"{failsafe}83.5s (3 times, last at t=411.0s)", "power: Sag at t=5.0s", "and 7 more"]


def test_a_failsafe_at_any_of_the_counted_drops_joins_the_rc_loss():
    # Forum log 79582_0: nine drops, the worst at 109 s, the failsafe of another one at 132 s.
    rc = _f("rcin", Severity.WARN, "RC signal loss", 109.4, 114.4)
    rc._windows = [(70.5, 71.0), (109.4, 114.4), (132.0, 134.9)]
    at = [_f("events", Severity.WARN, "Error: FAILSAFE_RADIO (ECode 1)", t) for t in (70.6, 132.2, 300.0)]
    assert merge_duplicates([rc, *at]) == [rc, at[2]]
    assert rc.evidence.time_start_s == 109.4 and len(rc.related) == 2
    # Forum log 135872_0: the firmware's message counts 13 failsafes, one of them (at 90 s) too short for a measured loss.
    rc = _f("rcin", Severity.WARN, "RC signal loss", 109.4, 114.4)
    rc._windows = [(70.5, 71.0), (109.4, 114.4)]
    said = _f("firmware", Severity.WARN, "Firmware triggered a radio failsafe", 70.6, 114.0)
    short = _f("events", Severity.WARN, "Error: RADIO (ECode 2)", 90.0)
    assert merge_duplicates([rc, said, short]) == [rc]
