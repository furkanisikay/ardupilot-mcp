"""Tests for the startup & pre-arm messages check."""

from __future__ import annotations

from ardupilot_mcp.checks.prearm import StartupMessagesCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log


def _msg_log(messages):
    """Build a log with a MSG block from a list of (timeUS, text) pairs."""
    recs = [{"TimeUS": t, "Message": m} for t, m in messages]
    return make_flight_log({"MSG": recs})


def _statustext_log(messages):
    recs = [{"TimeUS": t, "Text": m} for t, m in messages]
    return make_flight_log({"STATUSTEXT": recs})


def test_always_runs_even_without_msg():
    # requires=set() -> never SKIPPED; with no MSG/STATUSTEXT it RAN with no findings.
    result = StartupMessagesCheck().execute(make_flight_log({}))
    assert result.status == CheckStatus.RAN
    assert result.findings == []


def test_empty_message_block_no_findings():
    log = make_flight_log({"MSG": []})
    assert StartupMessagesCheck().run(log) == []


def test_routine_only_log_produces_no_findings():
    # A typical clean boot: banner, board id, frame, gps, init, alignment.
    msgs = [
        (0, "ArduCopter V4.5.7 (2a3dc4b7)"),
        (1, "ChibiOS: 6a85082c"),
        (2, "fmuv5 00380021 32325111 37383239"),
        (3, "Param space used: 1091/5376"),
        (4, "RCOut: PWM:1-16"),
        (5, "Frame: QUAD/X"),
        (6, "GPS 1: detected as u-blox at 230400 baud"),
        (7, "EKF2 IMU0 initial yaw alignment complete"),
        (8, "EKF2 IMU0 initialised"),
    ]
    assert StartupMessagesCheck().run(_msg_log(msgs)) == []


def test_prearm_not_calibrated_is_warn():
    # Leading routine line at t=0 anchors the rebased clock so the notable
    # line keeps its 1.0s offset.
    log = _msg_log([(0, "Frame: QUAD/X"), (1_000_000, "PreArm: Compass not calibrated")])
    findings = StartupMessagesCheck().run(log)
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == Severity.WARN
    assert "not calibrated" in f.explanation.lower()
    assert f.evidence.time_start_s == 1.0
    assert f.evidence.message_types == ["MSG"]


def test_initialised_routine_message_ignored():
    log = _msg_log([(0, "EKF2 IMU0 initialised")])
    assert StartupMessagesCheck().run(log) == []


def test_ground_mag_anomaly_is_info():
    log = _msg_log([(0, "Frame: QUAD"), (5_000_000, "EKF2 IMU0 ground mag anomaly, yaw re-aligned")])
    findings = StartupMessagesCheck().run(log)
    assert len(findings) == 1
    f = findings[0]
    assert f.severity == Severity.INFO
    assert "ground mag anomaly" in f.explanation.lower()
    assert f.evidence.time_start_s == 5.0


def test_glitch_and_reset_are_info():
    log = _msg_log([(0, "GPS Glitch"), (1_000_000, "EKF3 IMU0 forced reset")])
    findings = StartupMessagesCheck().run(log)
    assert len(findings) == 2
    assert all(f.severity == Severity.INFO for f in findings)


def test_error_and_failed_are_warn():
    log = _msg_log(
        [
            (0, "GPS Glitch or Compass error"),
            (1_000_000, "PreArm: Logging failed"),
        ]
    )
    findings = StartupMessagesCheck().run(log)
    sev = {f.severity for f in findings}
    assert sev == {Severity.WARN}
    # The GPS-glitch line is a firmware verdict, reported once by the firmware check.
    assert [f.title for f in findings] == ["Startup warning: PreArm: Logging failed"]


def test_dedupe_identical_lines_keeps_earliest_timestamp():
    log = _msg_log(
        [
            (0, "Frame: QUAD"),  # routine anchor at t=0
            (3_000_000, "PreArm: Need 3D Fix"),
            (1_000_000, "PreArm: Need 3D Fix"),
            (5_000_000, "PreArm: Need 3D Fix"),
        ]
    )
    findings = StartupMessagesCheck().run(log)
    assert len(findings) == 1
    assert findings[0].evidence.time_start_s == 1.0


def test_distinct_imu_lines_are_separate_findings():
    # Different IMU numbers -> distinct text -> two findings.
    log = _msg_log(
        [
            (0, "EKF2 IMU0 ground mag anomaly, yaw re-aligned"),
            (1_000_000, "EKF2 IMU1 ground mag anomaly, yaw re-aligned"),
        ]
    )
    findings = StartupMessagesCheck().run(log)
    assert len(findings) == 2


def test_statustext_source_is_read():
    log = _statustext_log(
        [
            (0, "EKF2 IMU0 initialised"),  # routine anchor at t=0
            (2_000_000, "PreArm: Battery 1 below minimum arming voltage"),
        ]
    )
    findings = StartupMessagesCheck().run(log)
    assert len(findings) == 1
    assert findings[0].severity == Severity.WARN
    assert findings[0].evidence.time_start_s == 2.0


def test_board_id_line_is_ignored():
    # Two+ 8-hex tokens -> board-id line -> routine.
    log = _msg_log([(0, "PX4v2 00480026 3435510B 38393730 error")])
    # Even with an 'error' token, the hex board-id rule filters it.
    assert StartupMessagesCheck().run(log) == []


def test_cap_at_six_findings_with_overflow_note():
    msgs = [(i * 1_000_000, f"PreArm: problem number {i}") for i in range(8)]
    findings = StartupMessagesCheck().run(_msg_log(msgs))
    assert len(findings) == 6
    last = findings[-1]
    assert last.evidence.samples["notable_messages"] == 8
    assert last.evidence.samples.get("shown") == 6
    assert "showing the first" in last.explanation


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("prearm") is not None


def test_a_message_that_only_mentions_prearm_is_not_a_prearm_failure():
    # The firmware writes "PreArm: <reason>" (AP_Arming.cpp); a script's own status line that
    # merely contains the word is not a pre-arm failure.
    log = make_flight_log(
        {
            "MSG": [
                {"TimeUS": 1_000_000, "Message": "Meteor bridge FINAL: RX48 + prearm 5Hz started"},
                {"TimeUS": 2_000_000, "Message": "PreArm: Compass not calibrated"},
            ]
        }
    )
    titles = [f.title for f in StartupMessagesCheck().run(log)]
    assert any("PreArm: Compass not calibrated" in t for t in titles)
    assert not any("Meteor" in t for t in titles)


def test_prearm_mid_line_is_not_a_prearm_failure():
    log = make_flight_log({"MSG": [{"TimeUS": 1_000_000, "Message": "Lua: prearm: ok"}]})
    assert all(f.severity != Severity.WARN for f in StartupMessagesCheck().run(log))


def test_arming_failures_are_never_routine_boot_chatter():
    # "calibrated" and " ready" mark routine lines, but not inside a refusal to arm.
    texts = [
        "PreArm: Compass calibrated requires reboot",
        "PreArm: Accels calibrated requires reboot",
        "Arm: GPS not ready",
    ]
    findings = StartupMessagesCheck().run(_msg_log([(1_000_000 * i, t) for i, t in enumerate(texts, 1)]))
    assert len(findings) == 3
    assert {f.severity for f in findings} == {Severity.WARN}


def test_an_arm_refusal_is_a_warning():
    findings = StartupMessagesCheck().run(
        _msg_log([(1_000_000, "Arm: Battery below minimum arming voltage")])
    )
    assert [f.severity for f in findings] == [Severity.WARN]


def _armed_after(messages, arm_us, params=None):
    recs = [{"TimeUS": t, "Message": m} for t, m in messages]
    return make_flight_log({"MSG": recs, "EV": [{"TimeUS": arm_us, "Id": 10}]}, params=params)


def test_an_arming_refusal_cleared_by_a_later_arm_is_a_note():
    log = _armed_after([(1_000_000, "PreArm: GPS 1: Bad fix")], 5_000_000)
    (f,) = StartupMessagesCheck().run(log)
    assert f.severity == Severity.INFO
    assert f.title == "Startup note: PreArm: GPS 1: Bad fix"
    assert "armed at 4.0 s" in f.explanation  # times start at the first record (1 s)


def test_an_arming_refusal_before_a_forced_arm_stays_a_warning():
    recs = [{"TimeUS": 1_000_000, "Message": "PreArm: GPS 1: Bad fix"}]
    arm = [{"TimeUS": 5_000_000, "ArmState": 1, "ArmChecks": 0, "Forced": 1, "Method": 0}]
    log = make_flight_log({"MSG": recs, "EV": [{"TimeUS": 5_000_000, "Id": 10}], "ARM": arm})
    (f,) = StartupMessagesCheck().run(log)
    assert f.severity == Severity.WARN


def test_an_arming_refusal_after_the_last_arm_stays_a_warning():
    log = _armed_after([(9_000_000, "PreArm: Compasses inconsistent")], 5_000_000)
    (f,) = StartupMessagesCheck().run(log)
    assert f.severity == Severity.WARN


def test_how_the_vehicle_was_put_away_after_the_flight_is_a_note():
    lines = (
        "PreArm: Hardware safety switch",
        "PreArm: Motors Emergency Stopped",
        "PreArm: Radio failsafe on",
        "Arm: RTL mode not armable",
        "PreArm: Motor Interlock Enabled",
        "PreArm: Compass calibrated requires reboot",
        "PreArm: In landing sequence",
        "PreArm: AUTO missing takeoff waypoint",
        "Arm: Battery failsafe",
        "PreArm: Battery 1 below minimum arming voltage",
        "PreArm: PreArm: Battery 1 voltage 10.8 below minimum 11.0",
    )
    for text in lines:
        (f,) = StartupMessagesCheck().run(_armed_after([(9_000_000, text)], 5_000_000))
        assert f.severity == Severity.INFO and "stood on the ground" in f.explanation
        # Without a flight before it, the refusal is why the vehicle would not arm.
        (f,) = StartupMessagesCheck().run(make_flight_log({"MSG": [{"TimeUS": 9_000_000, "Message": text}]}))
        assert f.severity == Severity.WARN
    # A sensor that disagrees after the flight may have done so in it (forum log 126100_0).
    (f,) = StartupMessagesCheck().run(_armed_after([(9_000_000, "PreArm: Gyros inconsistent")], 5_000_000))
    assert f.severity == Severity.WARN


def test_a_message_in_flight_is_no_startup_note():
    # Forum log 123223_0: the radio failsafe that landed the aircraft.
    msgs = {
        "MSG": [{"TimeUS": 30_000_000, "Message": "RC Short Failsafe: switched to QLAND"}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 10.0, isFlying=[1] * 600),
    }
    (f,) = StartupMessagesCheck().run(make_flight_log(msgs, vehicle_kind="plane"))
    assert f.title.startswith("In-flight note: RC Short Failsafe") and "informational" not in f.explanation


def _in_flight_titles(*lines, at=30, **messages):
    msgs = {
        "MSG": [{"TimeUS": int(t * 1e6), "Message": m} for t, m in lines],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 10.0, isFlying=[0] * 100 + [1] * 500),
        **messages,
    }
    return [f.title for f in StartupMessagesCheck().run(make_flight_log(msgs, vehicle_kind="plane"))]


def test_what_the_firmware_gives_up_in_flight_is_told():
    text = "PrecLand: Target Lost"
    assert _in_flight_titles((30, text)) == [f"In-flight note: {text}"]
    assert _in_flight_titles((3, text)) == []  # on the ground it changes nothing
    assert _in_flight_titles((30, "No Crash Detected!")) == []


def test_what_ends_the_flight_is_a_warning_and_a_change_of_estimator_a_note():
    # Forum log 28155_0: Plane calls it a crash once it is armed and does not fly any more.
    down = build_series(0.0, 10.0, isFlying=[1] * 250 + [0] * 350)
    assert _in_flight_titles((30, "Crash detected"), STAT=down) == ["In-flight warning: Crash detected"]
    for text in (
        "Terminating due to fence breach",
        "Uncommanded engine stop",
        "Governor Fault: Rotor Overspeed",
        "Landing gear was not deployed",
    ):
        assert _in_flight_titles((30, text)) == [f"In-flight warning: {text}"]
        assert _in_flight_titles((3, text)) == []
    for text in ("AHRS: DCM active", "EKF3 IMU0 stopped aiding"):
        assert _in_flight_titles((30, text)) == [f"In-flight note: {text}"]
        assert _in_flight_titles((3, text)) == []  # normal while the EKF starts
    assert _in_flight_titles((30, "AHRS: EKF3 active")) == []
    # Copter logs the parachute as an event too, and the events check tells of the disarm.
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 30_000_000, "Id": 51}]
    assert _in_flight_titles((30, "Parachute: Released"), EV=ev) == ["In-flight note: Parachute: Released"]


def test_a_part_of_the_firmware_that_failed_is_told_whenever_it_says_so():
    for text in (
        "EKF3 not enough memory",
        "Fence corrupt",
        "Chip full, logging stopped",
        "AP_Logger: stuck thread (write)",
        "Generator: Not healthy",
        "Failed to initialise RC function (4)",
        "ILAB: Gyros failure",
        "Internal pressure critical!",
    ):
        assert _in_flight_titles((3, text)) == [f"Startup warning: {text}"]
    # Arming clears a refusal to arm, not a part that failed at boot.
    (f,) = StartupMessagesCheck().run(_armed_after([(1_000_000, "EKF3 not enough memory")], 5_000_000))
    assert f.severity == Severity.WARN
    assert _in_flight_titles((3, "EKF3 IMU0 initialised"), (4, "Mission storage OK")) == []
    # Forum log gh20710_0: another MAVLink system's line.
    assert _in_flight_titles((3, "SRC=254/190:2128 MM Failed to initialize Arduino")) == []


def test_a_long_list_of_startup_lines_does_not_hide_one_in_flight():
    ground = [(1 + i / 10, f"PreArm: problem number {i}") for i in range(8)]
    titles = _in_flight_titles(*ground, (30, "Parachute: Released"))
    assert titles[-1] == "In-flight warning: Parachute: Released" and len(titles) == 7
    routine = [
        (20 + i, f"IMU0 fast fifo reset {i}") for i in range(4)
    ]  # says nothing about the flight's course
    assert len(_in_flight_titles(*ground, *routine)) == 6


def test_a_refused_mode_with_its_error_record_is_left_to_the_events_check():
    line = (30, "Mode change to LOITER failed: requires position")
    err = [{"TimeUS": 30_000_000, "Subsys": 10, "ECode": 5}]
    assert _in_flight_titles(line, ERR=err) == []
    assert _in_flight_titles(line) == ["In-flight warning: Mode change to LOITER failed: requires position"]


def test_a_takeoff_the_esc_rpm_check_blocked():
    # Forum log 113256_0 stayed on the ground; 127472_0 took off once its ESCs reported.
    for top, severity in ((0.3, Severity.WARN), (20.0, Severity.INFO)):
        log = make_flight_log(
            {
                "MSG": [{"TimeUS": 5_000_000, "Message": "Takeoff blocked: waiting for ESC RPM"}],
                "EV": [{"TimeUS": 0, "Id": 10}],
                "ATT": build_series(0.0, 5.0, Roll=[0.0] * 100),
                "BARO": build_series(0.0, 5.0, Alt=[0.0, 0.1] * 25 + [top] * 50),
            },
            vehicle_kind="copter",
        )
        (f,) = StartupMessagesCheck().run(log)
        assert f.severity == severity and ("TKOFF_RPM_MIN" in f.explanation) is (severity == Severity.WARN)
