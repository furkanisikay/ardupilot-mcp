"""Tests for the log integrity check."""

from __future__ import annotations

from ardupilot_mcp.checks.integrity import IntegrityCheck
from ardupilot_mcp.flight_log import FlightLog, LogMeta
from ardupilot_mcp.model import CheckStatus, LogIntegrity, Severity
from tests.helpers import build_series, interleave_instances, make_flight_log


def test_always_runs_even_on_empty_log():
    # requires=set() -> the check is never skipped, even with no messages.
    log = make_flight_log({})
    result = IntegrityCheck().execute(log)
    assert result.status == CheckStatus.RAN


def test_ok_integrity_no_findings():
    # Default integrity is OK -> no finding.
    log = make_flight_log({})
    findings = IntegrityCheck().run(log)
    assert findings == []


def test_ok_integrity_with_data_no_findings():
    # A clean log with real messages still produces nothing from this check.
    log = make_flight_log(
        {"ATT": [{"TimeUS": 0, "Roll": 1.0}, {"TimeUS": 1_000_000, "Roll": 2.0}]},
        integrity=LogIntegrity.OK,
    )
    findings = IntegrityCheck().run(log)
    assert findings == []


def test_truncated_emits_single_warn():
    log = make_flight_log({}, integrity=LogIntegrity.TRUNCATED)
    findings = IntegrityCheck().run(log)
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == Severity.WARN
    assert f.title == "Log is truncated"
    assert f.evidence.samples["truncated"] == 1.0
    assert f.recommendation is not None


def test_truncated_surfaces_integrity_detail():
    # The parser's detail string must be passed through to evidence.detail.
    meta = LogMeta(
        integrity=LogIntegrity.TRUNCATED,
        integrity_detail="stream ended at offset 12345 with no FMT terminator",
    )
    log = FlightLog(messages={}, meta=meta, path="synthetic.bin")
    findings = IntegrityCheck().run(log)
    assert len(findings) == 1
    assert findings[0].evidence.detail == "stream ended at offset 12345 with no FMT terminator"


def test_partial_emits_single_warn():
    log = make_flight_log({}, integrity=LogIntegrity.PARTIAL)
    findings = IntegrityCheck().run(log)
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == Severity.WARN
    assert f.title == "Log parsed with errors"
    assert f.evidence.samples["partial"] == 2.0


def test_partial_surfaces_integrity_detail():
    meta = LogMeta(
        integrity=LogIntegrity.PARTIAL,
        integrity_detail="3 undecodable messages dropped",
    )
    log = FlightLog(messages={}, meta=meta, path="synthetic.bin")
    findings = IntegrityCheck().run(log)
    assert findings[0].evidence.detail == "3 undecodable messages dropped"


def test_findings_carry_check_id():
    log = make_flight_log({}, integrity=LogIntegrity.TRUNCATED)
    findings = IntegrityCheck().run(log)
    assert findings[0].check_id == "integrity"


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    check = get_check("integrity")
    assert check is not None
    assert check.title == "Log integrity"
    assert check.category == "integrity"
    assert check.requires == set()


def test_recording_ended_while_armed_is_flagged():
    att = build_series(0.0, 10.0, Roll=[0.0] * 100)  # 0..9.9 s
    log = make_flight_log({"ATT": att, "EV": [{"TimeUS": 2_000_000, "Id": 10}]})
    f = [x for x in IntegrityCheck().run(log) if x.title == "Recording ended while armed"]
    assert f and f[0].severity == Severity.WARN


def test_a_recording_that_ends_level_on_the_ground_most_likely_stood():
    def found(end_height, lean=1.0, throttle=0.0, tumble=0.0):
        n = 200
        log = make_flight_log(
            {
                "ATT": build_series(
                    0.0, 10.0, Roll=[lean] * n, Pitch=[0.0] * 60 + [tumble] * 5 + [0.0] * 135
                ),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 20 + [30.0] * 100 + [end_height] * 80),
                "CTUN": build_series(0.0, 10.0, ThO=[0.4] * 120 + [throttle] * 80),
                "EV": [{"TimeUS": 0, "Id": 10}],
            }
        )
        (f,) = [x for x in IntegrityCheck().run(log) if x.title.startswith("Recording ended while armed")]
        return "most likely stood on the ground" in f.explanation

    assert found(1.0)  # 39211_0
    assert not found(1.0, lean=60.0) and not found(-9.0)
    assert not found(1.0, throttle=0.38)  # 32542_0 hovered at 1.35 m
    assert not found(1.0, tumble=86.0)  # 102892_0 had stalled and fallen


def test_normal_disarm_is_clean():
    att = build_series(0.0, 10.0, Roll=[0.0] * 100)
    ev = [{"TimeUS": 2_000_000, "Id": 10}, {"TimeUS": 9_000_000, "Id": 11}]
    assert IntegrityCheck().run(make_flight_log({"ATT": att, "EV": ev})) == []


def test_rearms_without_any_disarm_record_say_nothing_about_the_end():
    # A Copter 3.2.1 forum log (143010_1) re-armed four times and holds no DISARMED event.
    att = build_series(0.0, 10.0, Roll=[0.0] * 100)
    ev = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 5_000_000, "Id": 10}]
    assert IntegrityCheck().run(make_flight_log({"ATT": att, "EV": ev})) == []


def test_one_arm_written_as_ev_and_arm_still_counts_as_one():
    att = build_series(0.0, 10.0, Roll=[0.0] * 100)
    log = make_flight_log(
        {"ATT": att, "EV": [{"TimeUS": 2_000_000, "Id": 10}], "ARM": [{"TimeUS": 2_000_000, "ArmState": 1}]}
    )
    assert [f.title for f in IntegrityCheck().run(log)] == ["Recording ended while armed"]


def _stops_flying(
    *,
    kind="copter",
    height=20.0,
    fall=0.0,
    lean=0.0,
    jolt=0.0,
    vz=0.0,
    att=True,
    imu2=False,
    hit=0.0,
    params=None,
    unread=False,
    **more,
):
    """Armed at 0 s, climbs to ``height`` in 10 s and stops recording at 30 s; the rest applies to the last second."""
    n = 300
    alt = [min(i / 100, 1.0) * height - max(i - (n - 20), 0) * fall / 10 for i in range(n)]
    last = [float(i >= n - 10) for i in range(n)]
    acc = [-9.8 - jolt * last[i] - 0.1 * (i % 2) for i in range(n)]  # a live sensor is never quite still
    acc[200] -= hit  # ten seconds before the end
    zero = [0.0] * n
    messages = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 10.0, isFlying=[1.0] * n),
        "BARO": build_series(0.0, 10.0, Alt=alt),
        "GPS": build_series(0.0, 10.0, Status=[3] * n, Spd=[5.0] * n, VZ=[vz * x for x in last]),
        "IMU": build_series(0.0, 10.0, AccX=zero, AccY=zero, AccZ=acc),
    }
    if imu2:  # the first IMU is dead, the second one lives
        live = build_series(0.0, 10.0, AccX=zero, AccY=zero, AccZ=acc)
        messages["IMU"] = interleave_instances(
            "I", {0: build_series(0.0, 10.0, AccX=zero, AccY=zero, AccZ=zero), 1: live}
        )
    if att:
        roll = [lean * x for x in last]
        messages["ATT"] = build_series(0.0, 10.0, DesRoll=zero, Roll=roll, DesPitch=zero, Pitch=zero)
    log = make_flight_log(messages | more, params=params, vehicle_kind=kind)
    log.meta.duration_s = (n - 1) / 10
    log.meta.end_unread = unread
    findings = IntegrityCheck().run(log)
    if not findings:
        return None
    (f,) = findings
    assert ("stood at 4.70 V in this flight" in f.explanation) == ("POWR" in more)
    assert ("no arming" in f.explanation) == (not log.has("EV"))
    assert ("The file goes on" in f.explanation) == unread
    return f.severity, "under control" in f.title


def test_a_recording_that_stops_while_the_craft_still_flies_as_told_is_critical():
    # Forum logs 146149_0 and 133132_0: the autopilot lost its supply in the air.
    controlled = (Severity.CRITICAL, True)
    assert _stops_flying() == controlled
    assert _stops_flying(kind="plane") == controlled
    assert _stops_flying(imu2=True) == controlled
    assert _stops_flying(POWR=build_series(0.0, 10.0, Vcc=[4.7] * 300)) == controlled  # forum log 63350_0
    # Helicopter 45544_0 shook itself apart, the attitude still near its target: 430 deg/s against the 12 asked for.
    zero = [0.0] * 300

    def turning(dps):
        swing = [dps * (-1) ** i if i >= 290 else 0.0 for i in range(300)]
        return build_series(0.0, 10.0, RDes=zero, R=swing, PDes=zero, P=zero)

    assert _stops_flying(kind="heli", RATE=turning(300.0)) == (
        Severity.CRITICAL,
        False,
    )  # "in the air and shaking"
    # Turning one way only is no shaking: it may be the start of a roll-over.
    spin = build_series(
        0.0, 10.0, RDes=zero, R=[130.0 if i >= 296 else 0.0 for i in range(300)], PDes=zero, P=zero
    )
    assert _stops_flying(kind="heli", RATE=spin) == (Severity.WARN, False)
    assert _stops_flying(kind="heli", RATE=turning(70.0)) == controlled  # the most of 16 forum logs


def test_a_recording_cut_while_the_logger_dropped_records_is_no_supply_fault():
    # Forum log 141549_0 (2840 records a second refused); the others that stop in the air refused 44 a second at most.
    def dsf(per_s):
        return build_series(0.0, 1.0, Dp=[float(per_s * i) for i in range(30)])

    assert _stops_flying(DSF=dsf(2840)) == (Severity.WARN, True)
    assert _stops_flying(DSF=dsf(44)) == (Severity.CRITICAL, True)


def test_a_log_without_arming_records_that_stops_in_the_middle_of_the_flight_is_critical():
    # Forum log 112596_0 (LOG_DISARMED 0) has neither EV nor ARM and lost its supply in the air.
    bare = {"kind": "plane", "params": {"LOG_DISARMED": 0}, "EV": []}
    assert _stops_flying(**bare) == (Severity.CRITICAL, True)
    assert _stops_flying(**bare, jolt=60.0) is None  # such a log also ends with every crash and landing
    assert _stops_flying(**bare, height=0.4) is None


def test_a_recording_cut_by_a_crash_a_landing_or_a_bench_run_is_not_under_control():
    plain = (Severity.WARN, False)
    assert _stops_flying(lean=40.0) == plain
    assert _stops_flying(fall=8.0) == plain
    assert _stops_flying(vz=9.0) == plain
    assert _stops_flying(jolt=60.0) == plain
    assert _stops_flying(jolt=60.0, imu2=True) == plain
    assert _stops_flying(height=0.4) == plain  # never left the ground
    assert _stops_flying(kind="rover") == plain
    assert _stops_flying(att=False) == plain  # nothing shows the attitude
    assert _stops_flying(lean=float("nan")) == plain
    assert _stops_flying(hit=100.0) == plain  # it may hang in a tree
    throttle = build_series(0.0, 10.0, ThO=[0.5] * 280 + [0.1] * 20)
    assert _stops_flying(CTUN=throttle) == plain  # it stands on a roof with the motors at idle
    assert _stops_flying(STAT=[]) == plain  # nothing says that it ever took off


def test_a_recording_that_goes_on_unread_did_not_stop_in_the_air():
    # A corrupt block in the middle of the flight ended the reading, and the report called it a power loss in the air.
    assert _stops_flying(unread=True) == (Severity.WARN, False)
    assert _stops_flying(unread=False) == (Severity.CRITICAL, True)
