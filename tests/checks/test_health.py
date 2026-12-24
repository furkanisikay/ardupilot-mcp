"""Tests for the flight-controller health check (watchdog, MON, internal errors)."""

from __future__ import annotations

from ardupilot_mcp.checks.health import CRASH_DUMP_TITLE, FROZEN_TITLE, HealthCheck, health_owns
from ardupilot_mcp.checks.prearm import StartupMessagesCheck
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, make_flight_log


def _wdog(ft: int, fl: int = 122, tsk: int = -2) -> list[dict]:
    return [
        {"TimeUS": int(t * 1e6), "Tsk": tsk, "IE": 0, "FL": fl, "FT": ft, "TN": "Ardu"}
        for t in (1.4, 2.4, 3.4)
    ]


def _msg(*lines: tuple[float, str]) -> list[dict]:
    return [{"TimeUS": int(t * 1e6), "Message": m} for t, m in lines]


def _titles(findings):
    return [(f.title, f.severity) for f in findings]


def test_clean_log_has_no_findings():
    pm = build_series(0.0, 1.0, InE=[0] * 10, NLon=[0] * 10, NL=[4000] * 10)
    assert HealthCheck().run(make_flight_log({"PM": pm, "MSG": _msg((1.0, "Frame: QUAD/X"))})) == []
    assert HealthCheck().run(make_flight_log({})) == []


def test_hard_fault_watchdog_is_critical():
    # The 86622 forum log (CUAV-X7+): WDOG FT=3 FL=122, boot texts restoring the attitude.
    log = make_flight_log(
        {
            "WDOG": _wdog(3),
            "MSG": _msg((0.2, "Restored watchdog attitude 1 6 8"), (0.2, "Forcing safety off for watchdog")),
            "PM": build_series(0.0, 10.0, InE=[2048] * 3),
        }
    )
    findings = HealthCheck().run(log)
    assert _titles(findings) == [("Flight controller was reset by its watchdog", Severity.CRITICAL)]
    f = findings[0]
    assert f.evidence.time_start_s == 0.2  # the boot texts, before the first WDOG record
    assert f.evidence.samples["fault_type"] == 3 and f.evidence.samples["fault_line"] == 122
    assert "Hard Fault" in f.explanation and "safety switch was off" in f.explanation


def test_hang_without_fault_on_the_bench_is_a_warning():
    # The 138782 forum log: FT=0, task 6, nothing about arming or the safety switch.
    findings = HealthCheck().run(make_flight_log({"WDOG": _wdog(0, fl=0, tsk=6)}))
    assert _titles(findings) == [("Flight controller was reset by its watchdog", Severity.WARN)]
    assert "no fault recorded" in findings[0].explanation
    assert "extremely serious" not in findings[0].explanation


def test_armed_at_reset_is_critical_even_without_a_fault():
    log = make_flight_log(
        {"WDOG": _wdog(0, fl=0, tsk=6), "MSG": _msg((0.1, "Forcing logging for watchdog reset"))}
    )
    findings = HealthCheck().run(log)
    assert findings[0].severity is Severity.CRITICAL
    assert findings[0].evidence.samples["armed_at_reset"] == 1


def test_telemetry_text_alone_reports_the_watchdog():
    text = "WDG: T54 SL0 FL127 FT3 FA0 FTP180 FLR806BBF9 FICSR4196355 MM0 MC0 IE0 IEC0 TN:Ardu"
    findings = HealthCheck().run(make_flight_log({"MSG": _msg((10.0, text))}))
    assert _titles(findings) == [("Flight controller was reset by its watchdog", Severity.CRITICAL)]
    assert findings[0].evidence.samples["fault_line"] == 127


def test_internal_errors_decoded_from_pm():
    pm = build_series(0.0, 1.0, InE=[0] * 5 + [0x4000 | 0x8000] * 5)
    findings = HealthCheck().run(make_flight_log({"PM": pm}))
    assert _titles(findings) == [("Autopilot raised internal errors", Severity.WARN)]
    assert "spi_fail, main_loop_stuck" in findings[0].explanation
    assert findings[0].evidence.time_start_s == 5.0


def test_internal_errors_from_the_prearm_text_and_prearm_defers():
    log = make_flight_log({"MSG": _msg((15.0, "PreArm: Internal errors 0x100000 l:917 flow_of_ctr"))})
    assert _titles(HealthCheck().run(log)) == [("Autopilot raised internal errors", Severity.WARN)]
    assert StartupMessagesCheck().run(log) == []


def test_the_texts_of_a_firmware_without_wdog_report_the_watchdog():
    # Forum log 47335_3 (Plane 3.9.8) has neither WDOG nor "WDG:".
    texts = _msg((0.3, "Restored watchdog home"), (0.3, "Forcing safety off for watchdog"))
    (f,) = HealthCheck().run(make_flight_log({"MSG": texts}))
    assert (f.title, f.severity) == ("Flight controller was reset by its watchdog", Severity.CRITICAL)
    assert "does not say whether" in f.explanation and "FT=" not in f.explanation
    assert "fault_type" not in f.evidence.samples and f.evidence.time_start_s == 0.0
    (f,) = HealthCheck().run(make_flight_log({"MSG": _msg((0.3, "Restored watchdog home"))}))
    assert f.severity == Severity.WARN
    assert not HealthCheck().run(make_flight_log({"MSG": _msg((0.3, "Watchdog enabled"))}))


def test_watchdog_bit_is_not_reported_twice():
    log = make_flight_log({"WDOG": _wdog(3), "PM": build_series(0.0, 1.0, InE=[2048] * 3)})
    assert [f.title for f in HealthCheck().run(log)] == ["Flight controller was reset by its watchdog"]


def test_main_loop_stall_while_armed():
    mon = [{"TimeUS": 20_000_000, "Dly": 620, "Tsk": 4}, {"TimeUS": 40_000_000, "Dly": 250, "Tsk": 4}]
    ev = [{"TimeUS": 10_000_000, "Id": 10}, {"TimeUS": 30_000_000, "Id": 11}]
    findings = HealthCheck().run(make_flight_log({"MON": mon, "EV": ev}))
    assert _titles(findings) == [("Main loop stalled while armed", Severity.WARN)]
    assert findings[0].evidence.samples == {"max_delay_ms": 620, "records": 1}


def test_short_stall_is_info_and_disarmed_stall_is_ignored():
    ev = [{"TimeUS": 0, "Id": 10}]
    short = make_flight_log({"MON": [{"TimeUS": 5_000_000, "Dly": 240}], "EV": ev})
    assert _titles(HealthCheck().run(short)) == [("Main loop stalled while armed", Severity.INFO)]
    disarmed = make_flight_log(
        {"MON": [{"TimeUS": 5_000_000, "Dly": 900}], "EV": [{"TimeUS": 9_000_000, "Id": 10}]}
    )
    assert HealthCheck().run(disarmed) == []


def test_health_owns_and_bare_prearm_line():
    assert health_owns("PreArm: Internal errors (0x800)")
    assert health_owns("WDG: T6 SL0 FL0 FT0 FA0")
    assert not health_owns("PreArm: Compass not calibrated")
    log = make_flight_log({"MSG": _msg((1.0, "PreArm:"), (1.0, "PreArm: Compass not calibrated"))})
    assert [f.title for f in StartupMessagesCheck().run(log)] == ["Would not arm: Compass not calibrated"]


def test_outputs_that_stand_still_in_flight_are_a_dead_io_processor():
    # Forum log 143216_0: the outputs froze at 82.3 s, iomcu_reset followed, and the copter fell.
    def found(freeze, equal=False, kind="copter", **params):
        n = 200  # 20 s at 10 Hz
        out = {f"C{c}": [1450.0 + c * 10 + 5 * (i % 3) for i in range(n)] for c in range(1, 5)}
        for c in out:
            out[c][100 : 100 + freeze] = [1500.0 if equal else 1450.0 + 10 * int(c[1])] * freeze
        msgs = {
            "RCOU": build_series(0.0, 10.0, **out),
            "MSG": [{"TimeUS": 11_000_000, "Message": "Internal Errors 0x1000"}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        findings = HealthCheck().run(make_flight_log(msgs, params=params, vehicle_kind=kind))
        return [f for f in findings if f.title == "Motor outputs froze in flight"]

    (f,) = found(40)
    assert (
        f.severity == Severity.CRITICAL
        and 9.8 < f.evidence.time_start_s < 10.1
        and "iomcu_reset" in f.explanation
    )
    assert (
        found(40, FRAME_CLASS=8) == [] == found(40, FRAME_CLASS=9)
    )  # the centred vanes of a single or a coax
    assert found(5) == [] and found(40, equal=True) == [] and found(40, kind="plane") == []


def test_outputs_pinned_by_full_correction_or_not_on_a_motor_are_not_frozen():
    def found(still, imu=None, **params):
        n = 200
        out = {f"C{c}": [1450.0 + c * 10 + 60 * (i % 3 - 1) for i in range(n)] for c in range(1, 13)}
        for c, v in still.items():
            out[c][100:140] = [v] * 40
        msgs = {"RCOU": build_series(0.0, 10.0, **out), "EV": [{"TimeUS": 0, "Id": 10}]}
        if imu is not None:
            msgs["IMU"] = build_series(0.0, 10.0, GyrX=[imu] * n, GyrY=[0.0] * n, GyrZ=[0.0] * n)
        findings = HealthCheck().run(make_flight_log(msgs, params=params, vehicle_kind="copter"))
        return [f for f in findings if f.title == "Motor outputs froze in flight"]

    assert found({"C1": 1950.0, "C2": 1100.0, "C3": 1500.0, "C4": 1500.0}) == []
    assert (
        len(found({"C1": 1950.0, "C2": 1472.0, "C3": 1481.0, "C4": 1491.0})) == 1
    )  # one at its limit holds no other
    mid = {"C1": 1462.0, "C2": 1472.0, "C3": 1481.0, "C4": 1491.0}
    assert len(found(mid)) == 1 and len(found(mid, imu=0.3)) == 1
    assert found(mid, imu=0.001) == []  # 132194_0: a wreck lying still has nothing to correct
    on_aux = {f"SERVO{n}_FUNCTION": 24.0 + n for n in range(9, 13)}  # motors 1-4 on outputs 9-12
    assert found(mid, **on_aux) == []


def test_outputs_frozen_in_the_middle_of_a_calm_hover_are_reported():
    # The held values are also the highest and lowest seen in flight; only the ends of the motor range excuse them.
    n = 400
    held = {"C1": 1620.0, "C2": 1430.0, "C3": 1500.0, "C4": 1510.0}
    rcou = build_series(
        0.0, 10.0, **{c: [v + (i % 3 - 1) for i in range(200)] + [v] * 200 for c, v in held.items()}
    )
    log = make_flight_log(
        {
            "RCOU": rcou,
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
            "CTUN": build_series(0.0, 10.0, ThO=[0.4] * n, Alt=[20.0] * n),
        },
        params={"MOT_PWM_MIN": 1000, "MOT_PWM_MAX": 2000},
        vehicle_kind="copter",
    )
    assert any(f.title == FROZEN_TITLE and f.severity == Severity.CRITICAL for f in HealthCheck().run(log))


def test_a_crash_dump_tells_of_an_earlier_failure():
    # Forum log 88993_0. 4.6 refuses to arm over it: "PreArm: CrashDump data detected" (144108_0).
    for text in ("Logging @SYS/crash_dump.bin", "Saved crash_dump.bin", "PreArm: CrashDump data detected"):
        log = make_flight_log({"MSG": _msg((11.3, text))})
        assert _titles(HealthCheck().run(log)) == [(CRASH_DUMP_TITLE, Severity.WARN)]
        assert StartupMessagesCheck().run(log) == []


def test_the_internal_error_mask_of_copter_4_3_has_no_0x():
    log = make_flight_log({"MSG": _msg((15.0, "Internal Errors 800"))})
    (f,) = HealthCheck().run(log)
    assert f.evidence.samples["internal_error_mask"] == 0x800
    assert HealthCheck().run(make_flight_log({"MSG": _msg((15.0, "Internal error detected"))})) == []


def test_a_nan_is_a_calculation_and_not_a_bus():
    # Forum log 115598_0: NaN 8 ms after a mode command from a companion computer.
    msgs = {
        "PM": build_series(0.0, 1.0, InE=[0] * 5 + [0x400] * 5, ErrL=[0] * 5 + [856] * 5),
        "ERR": [{"TimeUS": 3_500_000, "Subsys": 30, "ECode": 1}],
        "MAVC": [{"TimeUS": 3_492_000, "Cmd": 176, "P1": 1.0, "P2": 4.0, "Res": 0}],
    }
    (f,) = HealthCheck().run(make_flight_log(msgs))
    assert f.evidence.time_start_s == 3.5 and "8 ms after the MAVLink command" in f.explanation
    assert "not a bus" in f.explanation and "source line 856" in f.recommendation
    msgs["MAVC"][0]["TimeUS"] = 1_000_000
    (f,) = HealthCheck().run(make_flight_log(msgs))
    assert "MAVLink command" not in f.explanation
    (f,) = HealthCheck().run(make_flight_log({"PM": build_series(0.0, 1.0, InE=[0x4400] * 5)}))
    assert "a bus, a driver" in f.explanation  # a second fault beside it
