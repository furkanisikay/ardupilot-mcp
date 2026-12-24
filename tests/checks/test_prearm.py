"""Tests for the startup & pre-arm messages check."""

from __future__ import annotations

from ardupilot_mcp.checks.prearm import StartupMessagesCheck
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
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
    assert [f.title for f in findings] == ["Would not arm: Logging failed"]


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


def test_the_same_note_of_two_cores_is_one_finding():
    log = _msg_log(
        [
            (0, "EKF2 IMU0 ground mag anomaly, yaw re-aligned"),
            (1_000_000, "EKF2 IMU1 ground mag anomaly, yaw re-aligned"),
        ]
    )
    (f,) = StartupMessagesCheck().run(log)
    assert "IMU0" in f.title and "1 more time(s)" in f.explanation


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
    msgs = [(i * 1_000_000, f"Sensor error number {i}") for i in range(8)]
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
    assert titles == ["Would not arm: Compass not calibrated"]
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
    assert len(findings) == 1 and len(findings[0].related) == 3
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


def test_a_message_after_the_last_flight_is_no_startup_note_while_still_armed():
    # Forum log 53229_0: it lay on the ground, still armed, when SmartRTL gave up.
    msgs = {
        "MSG": [{"TimeUS": 30_000_000, "Message": "SmartRTL deactivated: bad position"}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 10.0, isFlying=[1] * 250 + [0] * 350),
    }
    (f,) = StartupMessagesCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
    assert f.title == "After-flight warning: SmartRTL deactivated: bad position"
    msgs["STAT"] = build_series(0.0, 10.0, isFlying=[0] * 350 + [1] * 250)
    (f,) = StartupMessagesCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
    assert f.title.startswith("Startup")


def test_a_refusal_after_the_last_flight_speaks_of_no_later_flight():
    # Forum log 118894_0: refused after the landing, then armed once more without taking off.
    log = make_flight_log(
        {
            "MSG": [{"TimeUS": 30_000_000, "Message": "PreArm: Check mag field (xy diff:129>100)"}],
            "EV": [{"TimeUS": t * 1_000_000, "Id": n} for t, n in ((0, 10), (27, 11), (40, 10), (45, 11))],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * 250 + [0] * 350),
        },
        vehicle_kind="copter",
    )
    (f,) = StartupMessagesCheck().run(log)
    assert f.title.startswith("After-flight") and "no flight followed" in f.explanation


def test_an_autotune_that_gave_up_is_no_pre_arm_message():
    # Forum log 137245_0.
    def said(text):
        log = make_flight_log(
            {
                "MSG": [{"TimeUS": 30_000_000, "Message": text}],
                "EV": [{"TimeUS": 0, "Id": 10}],
                "STAT": build_series(0.0, 10.0, isFlying=[0] * 100 + [1] * 500),
            },
            vehicle_kind="copter",
        )
        (f,) = StartupMessagesCheck().run(log)
        return f.explanation

    twitch = said("AutoTune: Twitch Size Determination Failed")
    assert "reached the lean limit of the test" in twitch and "pre-arm" not in twitch
    assert "AutoTune gave up. It put the gains from before the tune back" in said("AutoTune: Failed")
    assert "AutoTune" not in said("SmartRTL deactivated: bad position").replace("SmartRTL", "")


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


def _bench(*lines, seconds=100, params=None, **messages):
    """A log that opens at boot and never arms; ``lines`` are (s, text)."""
    msgs = {
        "MSG": [{"TimeUS": int(t * 1e6), "Message": m} for t, m in lines],
        "ATT": build_series(0.0, 10.0, Roll=[0.0] * (10 * seconds), Pitch=[0.0] * (10 * seconds)),
        **messages,
    }
    return make_flight_log(msgs, params={"LOG_DISARMED": 1, **(params or {})})


def test_what_still_kept_it_from_arming_is_one_finding():
    # Forum log 81954_0: the transmitter came on, the calibrations stayed missing.
    lines = [
        (t, f"PreArm: {m}")
        for t in (15, 45, 75)
        for m in ("Throttle below Failsafe", "Compass not calibrated", "3D Accel calibration needed")
        if t < 75 or "Throttle" not in m
    ]
    (f,) = StartupMessagesCheck().run(_bench(*lines))
    assert f.title == "Would not arm: Compass not calibrated; 3D Accel calibration needed"
    assert f.severity == Severity.WARN and (f.evidence.time_start_s, f.evidence.time_end_s) == (15.0, 75.0)
    assert '"Throttle below Failsafe" (last at 45 s)' in f.explanation
    assert "alibrate the compass" in f.recommendation and "transmitter" not in f.recommendation


def test_a_refusal_the_checks_stopped_reporting_is_a_note():
    line = (15, "PreArm: Gyros inconsistent")
    (f,) = StartupMessagesCheck().run(_bench(line))  # 85 s of records follow, the checks speak every 30 s
    assert f.severity == Severity.INFO and f.title == "Never armed, last refused for: Gyros inconsistent"
    (f,) = StartupMessagesCheck().run(_bench(line, seconds=40))
    assert f.severity == Severity.WARN and f.title == "Would not arm: Gyros inconsistent"
    # "Arm:" comes only with an attempt: silence after it clears nothing.
    (f,) = StartupMessagesCheck().run(_bench((15, "Arm: Throttle too high")))
    assert f.severity == Severity.WARN and "1 attempt(s) to arm" in f.explanation
    # Before 4.3 Plane's checks spoke only to somebody who tried to arm.
    log = _bench(line)
    log.meta.vehicle_kind, log.meta.firmware_version = "plane", "ArduPlane V4.0.7 (f0d8ca5e)"
    (f,) = StartupMessagesCheck().run(log)
    assert f.severity == Severity.WARN and "1 attempt(s) to arm" in f.explanation
    log.meta.firmware_version = "ArduPlane V4.3.7 (2d1a8a28)"
    assert StartupMessagesCheck().run(log)[0].severity == Severity.INFO


def test_numbers_in_a_refusal_do_not_make_it_another():
    (f,) = StartupMessagesCheck().run(
        _bench(
            (60, "PreArm: Check mag field:  908, max 875, min 185"),
            (90, "PreArm: Check mag field:  909, max 875, min 185"),
        )
    )
    assert f.title == "Would not arm: Check mag field: 909, max 875, min 185" and len(f.related) == 1


def _position(status, ss, checks=0, params=None, said=()):
    n = 500
    log = _bench(
        (2, "EKF3 IMU0 tilt alignment complete"),
        *said,
        (90, "PreArm: Need Position Estimate"),
        params={"GPS1_TYPE": 1, "EK3_SRC1_POSXY": 3, "EK3_SRC1_YAW": 1, "AHRS_EKF_TYPE": 3, **(params or {})},
        **(
            {"GPS": build_series(0.0, 5.0, I=[0] * n, Status=[status] * n, NSats=[17] * n)}
            if status is not None
            else {}
        ),
        XKF4=build_series(0.0, 5.0, C=[0] * n, SS=[ss] * n, GPS=[checks] * n),
    )
    (f,) = StartupMessagesCheck().run(log)
    return f


def test_a_missing_position_names_what_the_ekf_lacked():
    none = 1 | 1 << 5 | 1 << 7 | 1 << 16  # attitude, height, constant position mode
    good = none | 1 << 15  # the GPS passed its checks
    assert _position(None, none).title == "Would not arm: Need Position Estimate (no GPS data)"
    assert _position(1, none).title.endswith("(no 3D GPS fix)")
    late = _position(3, none, checks=1 << 6)
    assert late.title.endswith("(the EKF does not trust the GPS yet)") and "HDOP" in late.explanation
    # Forum log 138132_1: no compass and the heading from GSF, which works in flight only.
    gsf = _position(3, good, params={"EK3_SRC1_YAW": 8, "COMPASS_ENABLE": 0})
    assert gsf.title.endswith("(the EKF has no heading)") and "only in flight" in gsf.explanation
    # With a position, or with another source of position nothing is guessed.
    plain = "Would not arm: Need Position Estimate"
    waits = _position(3, good, said=[(3, "EKF3 IMU0 MAG0 initial yaw alignment complete")])
    assert waits.title.endswith("(the EKF had not started on the GPS)") and "gyro bias" in waits.explanation
    assert _position(3, good | 1 << 9).title == plain
    assert "external navigation" in _position(1, none, params={"EK3_SRC1_POSXY": 6}).title
    assert _position(3, none | 1 << 9, params={"EK3_SRC1_POSXY": 6}).title == plain
    # Forum log 117116_0 opens after the EKF's start; a compass that was never found gives no heading at all.
    lost = {"COMPASS_USE": 1, "COMPASS_DEV_ID": 0}
    bare = _bench((90, "PreArm: Compass not healthy"), params=lost)
    (f,) = StartupMessagesCheck().run(bare)
    assert "every COMPASS_DEV_ID is 0" in f.explanation and "SDA and SCL" in f.recommendation
    # Forum log 133536_0: the position came from nowhere by the settings, with a good GPS.
    nowhere = _position(3, good, params={"EK3_SRC1_POSXY": 0, "EK3_SRC1_VELXY": 5})
    assert nowhere.title.endswith("(EK3_SRC1_POSXY is 0)") and "Optical flow" in nowhere.explanation
    assert _position(0, none).title.endswith("(the GPS does not answer)")
    for seconds, said in (
        (100, " (the GPS does not answer)"),
        (60, ""),
    ):  # it stopped alone, or the log had stopped
        old = build_series(0.0, 5.0, I=[0] * 200, Status=[3] * 200, NSats=[17] * 200)
        log = _bench((90, "PreArm: Need Position Estimate"), seconds=seconds, params={"GPS_TYPE": 1}, GPS=old)
        assert StartupMessagesCheck().run(log)[0].title == plain + said


def test_a_primary_gps_that_is_not_there_makes_every_receiver_unhealthy():
    # Forum log 133536_0: a steady 5 Hz and 9 satellites, GPS_PRIMARY 1 and GPS_TYPE2 0 (AP_GPS::is_healthy).
    def said(**params):
        (f,) = StartupMessagesCheck().run(_bench((90, "PreArm: GPS 1: not healthy"), params=params))
        return f.explanation + f.recommendation

    assert "names receiver 2, and GPS_TYPE2 is 0" in said(GPS_PRIMARY=1, GPS_TYPE=1, GPS_TYPE2=0)
    assert "Set GPS_PRIMARY to 0" in said(GPS_PRIMARY=1, GPS1_TYPE=1, GPS2_TYPE=0)
    assert "data come late" in said(GPS_PRIMARY=0, GPS_TYPE=1, GPS_TYPE2=0)


def test_a_refusal_is_not_answered_with_waiting_for_a_position_that_is_there():
    def advice(text, kind="copter", **params):
        log = _bench((90, f"PreArm: {text}"), params=params)
        log.meta.vehicle_kind = kind
        (f,) = StartupMessagesCheck().run(log)
        return f.explanation + f.recommendation

    for text, word in (
        ("GPS[2] yaw not available", "antennas"),  # forum log 145446_0
        ("GPS 2: Bad fix", "GPS_TYPE to 0"),
        ("GPS 1: primary but TYPE 0", "GPS_PRIMARY"),
        ("GPS_AUTO_SWITCH==2 but no blending", "to 1"),
        ("Battery 1 capacity failsafe critical >= low", "BATTx_CRT_VOLT"),
        ("Throttle radio min too high", "alibrate the radio"),
        ("AHRS: GPS speed error 1.2 (needs 0.5)", "own checks"),  # forum log 98592_0
        ("Vehicle breaching Polygon fence", "outside its own fence"),
    ):
        said = advice(text)
        assert word in said and "ait for a GPS position" not in said, text
    # Forum log 44928_0: the numbers in the way, not only that there are some.
    assert "RC4_MIN is 1387, and the firmware wants at most 1300" in advice(
        "Yaw radio min too high", RC4_MIN=1387
    )
    assert "RC4_MAX is 1664" in advice("Yaw radio max too low", RC4_MAX=1664)
    assert "BRD_SAFETYENABLE 0" in advice("Hardware safety switch", BRD_SAFETYENABLE=1)
    assert "Stabilize" in advice("Need Position Estimate")
    assert "Stabilize" not in advice(
        "GPS 1: Bad fix", kind="ArduPlane"
    )  # Plane asks for the fix in every mode


def test_a_new_refusal_after_the_flight_is_one_warning_and_an_old_one_none():
    # Forum log 89664_0: the stick was not centred for the second flight.
    ev = [{"TimeUS": 5_000_000, "Id": 10}, {"TimeUS": 40_000_000, "Id": 11}]
    text = "PreArm: Pitch (RC2) is not neutral"
    (f,) = StartupMessagesCheck().run(_bench((0, "Frame: QUAD"), (50, text), (80, text), EV=ev))
    assert f.title == "Would not arm again: Pitch (RC2) is not neutral" and f.severity == Severity.WARN
    (f,) = StartupMessagesCheck().run(_bench((2, text), (80, text), EV=ev))
    assert f.title.startswith("Startup note: ") and f.severity == Severity.INFO


def test_a_refusal_named_once_as_the_craft_came_to_rest_is_a_note():
    # Forum logs 86513_2 and 145627_0: the arming checks run on their own, and the rotor was still turning.
    ev = [{"TimeUS": 5_000_000, "Id": 10}, {"TimeUS": 40_000_000, "Id": 11}]
    text = "PreArm: Gyros inconsistent"

    def judged(*lines, seconds):
        (f,) = StartupMessagesCheck().run(_bench((0, "Frame: QUAD"), *lines, seconds=seconds, EV=ev))
        return f.severity, "named this once" in f.explanation

    assert judged((44, text), seconds=50) == (Severity.INFO, True)
    assert judged((44, text), (74, text), seconds=80) == (Severity.WARN, False)  # it lasted
    assert judged((44, "Arm: Gyros inconsistent"), seconds=50) == (
        Severity.WARN,
        False,
    )  # somebody tried to arm


def test_a_log_that_never_armed_opens_its_summary_with_the_reason():
    log = _bench(
        (60, "PreArm: Battery 1 low voltage failsafe"), (90, "PreArm: Battery 1 low voltage failsafe")
    )
    report = diagnose(log)
    assert report.findings[0].title == "Would not arm: Battery 1 low voltage failsafe"
    assert (
        "Never armed in this log. Would not arm: Battery 1 low voltage failsafe. Charge the pack"
        in report.summary_text
    )
    assert "named no reason" in diagnose(_bench((1, "Frame: QUAD"))).summary_text
    # The health check speaks for an internal error.
    assert (
        "No arming"
        not in diagnose(_bench((90, "PreArm: Internal errors 0x800 l:240 watchdog_rst"))).summary_text
    )


def test_a_battery_refusal_without_a_pack_does_not_say_to_charge_it():
    # Forum log 84469_0: the monitor reads 0.66 V on USB power.
    def advice(volts):
        text = "PreArm: Battery 1 low voltage failsafe"
        (f,) = StartupMessagesCheck().run(
            _bench((60, text), (90, text), BAT=build_series(0.0, 1.0, Volt=[volts] * 120))
        )
        return f

    empty = advice(0.66)
    assert "0.66 V" in empty.explanation and empty.recommendation.startswith("Plug the battery in")
    assert advice(10.4).recommendation.startswith("Charge the pack")


def test_the_missing_fix_explains_only_what_needs_a_position():
    n = 500
    gps = build_series(0.0, 5.0, I=[0] * n, Status=[1] * n, NSats=[0] * n)
    lines = [
        (90, "PreArm: EKF compass variance"),
        (90, "PreArm: GPS 1: Bad fix"),
        (90, "PreArm: Something new"),
    ]
    (f,) = StartupMessagesCheck().run(_bench(*lines, params={"GPS_TYPE": 1}, GPS=gps))
    # A setting (or a text nobody explained), the position, then the estimate that needs it.
    assert f.title == "Would not arm: Something new; GPS 1: Bad fix (no 3D GPS fix); EKF compass variance"
    assert '"Something new".' in f.explanation  # quoted, no advice made up


def test_a_crash_dump_that_blocks_is_left_to_the_health_check_without_what_had_cleared():
    lines = [
        (5, "PreArm: Accels inconsistent"),
        *((t, "PreArm: CrashDump data detected") for t in (35, 65, 95)),
    ]
    assert StartupMessagesCheck().run(_bench(*lines)) == []


def test_the_same_ekf_note_of_every_core_and_reset_is_one_line():
    # Forum logs 32941_0 (36 yaw resets) and 100868_0 (three cores).
    msgs = [(0, "Frame: QUAD")]
    msgs += [(k * 1_000_000, f"EKF yaw reset {a}") for k, a in ((1, "3.41"), (2, "-7.09"), (3, "3.41"))]
    msgs += [(4_000_000 + k, f"EKF3 IMU{k} MAG0 ground mag anomaly, yaw re-aligned") for k in range(3)]
    resets, cores = StartupMessagesCheck().run(_msg_log(msgs))
    assert (
        resets.title.endswith("EKF yaw reset, 3 times, up to 7.1 deg")
        and "t=2.0 s (-7.09 deg)" in resets.explanation
    )
    assert "EKF3 IMU0 MAG0" in cores.title and "2 more time(s)" in cores.explanation


def test_a_lone_yaw_reset_says_how_far_the_heading_moved():
    # Forum log 79479_0: "EKF yaw reset 141.45" while the logged heading moved by 11 deg.
    def run(said):
        yaw = [330.0] * 20 + [319.0] * 20
        msg = [
            {"TimeUS": 0, "Message": "Frame: QUAD"},
            {"TimeUS": 2_000_000, "Message": f"EKF yaw reset {said}"},
        ]
        (f,) = StartupMessagesCheck().run(
            make_flight_log({"MSG": msg, "ATT": build_series(0.0, 10.0, Yaw=yaw)})
        )
        return f.explanation

    assert "moved by only 11 deg" in run("141.45") and "moved by" not in run("-11.20")


def test_an_attitude_disagreement_that_came_back_after_the_flight_is_not_waved_away():
    # Forum log 116067_0: "DCM Roll/Pitch inconsistent" before and after a flight whose horizon was 28 deg off.
    def run(after):
        lines = [
            (0, "Frame: QUAD"),
            (1_000_000, "PreArm: AHRS: DCM Roll/Pitch inconsistent 24 deg."),
            (40_000_000, after),
        ]
        log = make_flight_log(
            {
                "MSG": [{"TimeUS": t, "Message": m} for t, m in lines],
                "ARM": [{"TimeUS": 5_000_000, "ArmState": 1}, {"TimeUS": 30_000_000, "ArmState": 0}],
                "EV": [{"TimeUS": 5_000_000, "Id": 10}, {"TimeUS": 30_000_000, "Id": 11}],
            },
            vehicle_kind="copter",
        )
        return next(f for f in StartupMessagesCheck().run(log) if "24 deg" in f.title).explanation

    assert "refused again at 40.0 s" in run("PreArm: AHRS: DCM Roll/Pitch inconsistent 21 deg. Wai")
    assert "says nothing about the flight" in run("PreArm: Hardware safety switch")
