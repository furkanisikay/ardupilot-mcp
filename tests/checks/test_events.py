"""Tests for the events check (errors, failsafes & mode/event timeline)."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from tests.helpers import build_series, make_flight_log


def test_always_runs_but_empty_when_no_event_messages():
    # requires=set() -> never SKIPPED; with no ERR/MODE/EV it RAN with no findings.
    log = make_flight_log({})
    result = EventsCheck().execute(log)
    assert result.status == CheckStatus.RAN
    assert result.findings == []


def test_clean_flight_no_err_findings_only_info_timeline():
    # A clean flight: a normal mode timeline and lifecycle events, no ERR onsets.
    mode = build_series(0.0, 1.0, ModeNum=[0.0, 5.0, 6.0])  # STABILIZE -> LOITER -> RTL
    ev = build_series(0.0, 1.0, Id=[10.0, 16.0, 11.0])  # ARMED, TAKEOFF, DISARMED
    findings = EventsCheck().run(make_flight_log({"MODE": mode, "EV": ev}))
    # No errors -> no WARN/CRITICAL.
    assert not any(f.severity in (Severity.WARN, Severity.CRITICAL) for f in findings)
    assert all(f.severity == Severity.INFO for f in findings)


def test_err_critical_subsystem_battery_failsafe():
    # Subsys 6 == FAILSAFE_BATT is in CRITICAL_ERR_SUBSYSTEMS -> CRITICAL.
    err = build_series(0.0, 1.0, Subsys=[6.0], ECode=[1.0])
    findings = EventsCheck().run(make_flight_log({"ERR": err}))
    crit = [f for f in findings if f.severity == Severity.CRITICAL]
    assert crit, "expected a critical battery-failsafe finding"
    f = crit[0]
    assert "FAILSAFE_BATT" in f.title
    assert "ECode 1" in f.title
    assert f.evidence.samples["Subsys"] == 6
    assert f.evidence.samples["ECode"] == 1
    assert "ERR" in f.evidence.message_types


def test_a_battery_failsafe_of_a_monitor_that_measures_no_pack_is_no_emergency():
    def found(volts):
        msgs = {"ERR": [_at(5.0, Subsys=6, ECode=1)], "BAT": build_series(0.0, 1.0, Volt=[volts] * 8)}
        return next(f for f in EventsCheck().run(make_flight_log(msgs)) if "FAILSAFE_BATT" in f.title)

    f = found(0.03)  # forum log 32272_0
    assert f.severity == Severity.WARN and "never read more than 0.03 V" in f.explanation
    assert found(3.4).severity == Severity.CRITICAL  # one lithium cell


def test_a_main_loop_that_stopped_is_critical_in_flight_only():
    # Copter::failsafe_check (ArduCopter/failsafe.cpp) idles and disarms the motors.
    msgs = {
        "ERR": [{"TimeUS": 30_000_000, "Subsys": 19, "ECode": 1}],
        "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
    }
    (f,) = [f for f in EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter")) if "Error" in f.title]
    assert f.title == "Error: CPU (ECode 1)" and f.severity == Severity.CRITICAL
    msgs["EV"] = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 40_000_000, "Id": 28}]
    (f,) = [f for f in EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter")) if "Error" in f.title]
    assert f.severity == Severity.WARN  # still on the ground


def test_err_noncritical_subsystem_is_warn():
    # Subsys 3 == COMPASS is not in CRITICAL_ERR_SUBSYSTEMS -> WARN.
    err = build_series(0.0, 1.0, Subsys=[3.0], ECode=[2.0])
    findings = EventsCheck().run(make_flight_log({"ERR": err}))
    warns = [f for f in findings if f.severity == Severity.WARN]
    assert warns, "expected a warn-level compass error finding"
    f = warns[0]
    assert "COMPASS" in f.title
    assert f.evidence.samples["Subsys"] == 3
    assert f.evidence.samples["ECode"] == 2
    assert not any(x.severity == Severity.CRITICAL for x in findings)


def test_err_ecode_zero_is_cleared_no_finding():
    # ECode == 0 clears an error and must NOT produce a finding.
    err = build_series(0.0, 1.0, Subsys=[6.0], ECode=[0.0])
    findings = EventsCheck().run(make_flight_log({"ERR": err}))
    assert findings == []


def test_err_onset_then_clear_emits_only_onset():
    # Onset (ECode 1) then clear (ECode 0): exactly one finding for the onset.
    err = build_series(0.0, 1.0, Subsys=[6.0, 6.0], ECode=[1.0, 0.0])
    findings = EventsCheck().run(make_flight_log({"ERR": err}))
    err_findings = [f for f in findings if "FAILSAFE_BATT" in f.title]
    assert len(err_findings) == 1
    assert err_findings[0].severity == Severity.CRITICAL
    assert err_findings[0].evidence.time_start_s == 0.0


def test_mode_timeline_single_info_with_names_and_dedupe():
    # Consecutive duplicate (two STABILIZE) collapses; names decoded from ModeNum.
    mode = build_series(0.0, 1.0, ModeNum=[0.0, 0.0, 5.0, 6.0])
    findings = EventsCheck().run(make_flight_log({"MODE": mode}))
    info = [f for f in findings if f.severity == Severity.INFO and "mode" in f.title.lower()]
    assert len(info) == 1
    f = info[0]
    assert "STABILIZE -> LOITER -> RTL" in f.explanation
    # 4 raw records, 3 distinct consecutive modes after dedupe.
    assert f.evidence.samples["mode_changes"] == 3
    assert f.evidence.samples["mode_records"] == 4


def test_mode_timeline_accepts_string_mode_field():
    # When ModeNum is absent, a string Mode field is used verbatim.
    mode = [
        {"TimeUS": 0, "Mode": "STABILIZE"},
        {"TimeUS": 1_000_000, "Mode": "AUTO"},
    ]
    findings = EventsCheck().run(make_flight_log({"MODE": mode}))
    info = [f for f in findings if f.severity == Severity.INFO]
    assert info
    assert "STABILIZE -> AUTO" in info[0].explanation


def test_ev_summary_counts_key_lifecycle_events():
    # ARMED(10), AUTO_ARMED(15), LAND_COMPLETE(18), DISARMED(11).
    ev = build_series(0.0, 1.0, Id=[10.0, 15.0, 18.0, 11.0])
    findings = EventsCheck().run(make_flight_log({"EV": ev}))
    info = [f for f in findings if f.severity == Severity.INFO and "event" in f.title.lower()]
    assert len(info) == 1
    f = info[0]
    assert f.evidence.samples["ev_count"] == 4
    assert f.evidence.samples["ev_ARMED"] == 1
    assert f.evidence.samples["ev_AUTO_ARMED"] == 1
    assert f.evidence.samples["ev_DISARMED"] == 1


def test_ev_summary_is_single_finding_even_with_many_events():
    # Many EV records still collapse to exactly one INFO finding.
    ids = [10.0, 25.0, 41.0, 60.0, 11.0]  # ARMED, SET_HOME, FENCE_ENABLE, EKF_ALT_RESET, DISARMED
    ev = build_series(0.0, 2.0, Id=ids)
    findings = EventsCheck().run(make_flight_log({"EV": ev}))
    ev_findings = [f for f in findings if "EV" in f.evidence.message_types]
    assert len(ev_findings) == 1
    assert ev_findings[0].evidence.samples["ev_count"] == 5


def test_combined_err_mode_ev_all_present():
    err = build_series(0.0, 1.0, Subsys=[7.0], ECode=[1.0])  # FAILSAFE_GPS -> CRITICAL
    mode = build_series(0.0, 1.0, ModeNum=[0.0, 6.0])  # STABILIZE -> RTL
    ev = build_series(0.0, 1.0, Id=[10.0, 11.0])  # ARMED, DISARMED
    findings = EventsCheck().run(make_flight_log({"ERR": err, "MODE": mode, "EV": ev}))
    sevs = {f.severity for f in findings}
    assert Severity.CRITICAL in sevs  # the GPS failsafe
    assert Severity.INFO in sevs  # mode timeline + ev summary
    titles = {f.title for f in findings}
    assert any("FAILSAFE_GPS" in t for t in titles)


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("events") is not None


def test_ekf_primary_is_a_lane_switch_not_an_error():
    # ArduCopter/ekf_check.cpp logs ERR EKF_PRIMARY with the new primary core as ECode:
    # core 0 is a switch too, not a "cleared" error.
    errs = [{"TimeUS": 5_000_000, "Subsys": 24, "ECode": 1}, {"TimeUS": 9_000_000, "Subsys": 24, "ECode": 0}]
    findings = [f for f in EventsCheck().run(make_flight_log({"ERR": errs})) if "EKF primary" in f.title]
    assert [f.title for f in findings] == ["EKF primary core changed to 1", "EKF primary core changed to 0"]
    assert all(f.severity == Severity.INFO for f in findings)


def test_a_flight_mode_error_names_the_mode_it_could_not_enter():
    log = make_flight_log({"ERR": [{"TimeUS": 1_000_000, "Subsys": 10, "ECode": 6}]})
    (finding,) = EventsCheck().run(log)
    assert "could not switch to RTL" in finding.explanation


def test_a_corrupt_err_record_is_skipped():
    log = make_flight_log({"ERR": [{"TimeUS": 1_000_000, "Subsys": float("nan"), "ECode": float("nan")}]})
    assert EventsCheck().run(log) == []


def test_a_failed_switch_to_mode_zero_is_reported():
    log = make_flight_log({"ERR": [{"TimeUS": 1_000_000, "Subsys": 10, "ECode": 0}]})
    (finding,) = EventsCheck().run(log)
    assert "could not switch to STABILIZE" in finding.explanation


def _disarm_log(method: int, land_events: list[dict]):
    ev = [
        {"TimeUS": 0, "Id": 10},
        {"TimeUS": 2_000_000, "Id": 28},
        *land_events,
        {"TimeUS": 20_000_000, "Id": 11},
    ]
    arm = [{"TimeUS": 0, "ArmState": 1, "Method": 2}, {"TimeUS": 20_000_000, "ArmState": 0, "Method": method}]
    return make_flight_log({"EV": ev, "ARM": arm}, vehicle_kind="copter")


def test_failsafe_disarm_in_flight_is_a_warning():
    # ARM.Method 7 = battery failsafe (AP_Arming::Method): the autopilot stopped the motors aloft.
    f = [x for x in EventsCheck().run(_disarm_log(7, [])) if x.title.startswith("Disarmed in flight")]
    assert [(x.title, x.severity) for x in f] == [("Disarmed in flight (battery failsafe)", Severity.WARN)]


def test_switch_disarm_in_flight_is_info():
    f = [x for x in EventsCheck().run(_disarm_log(2, [])) if x.title.startswith("Disarmed in flight")]
    assert [x.severity for x in f] == [Severity.INFO]


def _aloft_disarm_log(*, height=40.0, lean_err=2.0, falls=True, sinking=0.0, spin_dps=0.0):
    """A copter disarmed by switch at 20 s, ``height`` m above the place it armed at."""
    log = _disarm_log(2, [])
    t = np.arange(0.0, 30.0, 0.1)
    alt = np.minimum(t * 5, height)
    if falls:
        alt = np.where(t > 20.0, np.maximum(height - 4.9 * (t - 20.0) ** 2, 0.0), alt)
    alt = alt - sinking * np.clip(t - 18.0, 0.0, None)
    zero = np.zeros(t.size)
    att = {"DesRoll": zero, "Roll": zero + lean_err, "DesPitch": zero, "Pitch": zero}
    msgs = {
        "BARO": build_series(0.0, 10.0, Alt=alt),
        "ATT": build_series(0.0, 10.0, **att, DesYaw=zero, Yaw=(spin_dps * t) % 360.0),
    }
    return make_flight_log({"EV": log.get("EV"), "ARM": log.get("ARM"), **msgs}, vehicle_kind="copter")


def test_a_height_the_gps_does_not_confirm_is_no_drop():
    # A barometer that fails or drifts puts a copter on the ground up in the air.
    def severity(gps_climb, fix=3):
        log = _aloft_disarm_log()
        t = np.arange(0.0, 30.0, 0.2)
        alt = 100.0 + np.minimum(t * 5, gps_climb)
        gps = build_series(0.0, 5.0, Alt=alt, Status=[fix] * t.size, Spd=[0.0] * t.size)
        log = make_flight_log(
            {**{k: log.get(k) for k in ("EV", "ARM", "BARO", "ATT")}, "GPS": gps}, vehicle_kind="copter"
        )
        return [f.severity for f in EventsCheck().run(log) if f.title.startswith("Disarmed in flight")]

    assert severity(38.0) == [Severity.CRITICAL]
    assert severity(1.0) == [Severity.INFO]
    assert severity(1.0, fix=1) == [Severity.CRITICAL]  # nothing to check it against


def test_without_an_arm_message_a_disarm_that_dropped_the_vehicle_is_still_found():
    # 120807_0, Copter 4.0.5: only EV 11 says that it was disarmed at 18 m.
    def found(crash=False, chute=False, **kw):
        log = _aloft_disarm_log(**kw)
        messages = {k: log.get(k) for k in ("EV", "BARO", "ATT")}
        if crash:
            messages["ERR"] = [{"TimeUS": 20_000_000, "Subsys": 12, "ECode": 1}]
        if chute:
            messages["EV"] = [*messages["EV"], {"TimeUS": 20_000_000, "timestamp": 20.0, "Id": 51}]
        log = make_flight_log(messages, vehicle_kind="copter")
        return [
            (f.title, f.severity) for f in EventsCheck().run(log) if f.title.startswith("Disarmed in flight")
        ]

    assert found() == [("Disarmed in flight (unknown)", Severity.CRITICAL)]
    assert found(falls=False) == found(lean_err=40.0) == found(height=5.0) == []
    assert found(crash=True) == []  # the crash check disarmed it
    assert found(chute=True, lean_err=40.0) == []  # the crash check's parachute
    assert found(chute=True) == [
        ("Disarmed in flight (parachute)", Severity.CRITICAL)
    ]  # nothing had called for it


def test_switch_disarm_that_dropped_a_controlled_vehicle_is_critical():
    # Forum log 102748_0: switched off and on again at 40 m while climbing level.
    (f,) = [x for x in EventsCheck().run(_aloft_disarm_log()) if x.title.startswith("Disarmed in flight")]
    assert f.severity == Severity.CRITICAL and f.evidence.samples["height_m"] == 40.0
    assert f.evidence.time_start_s == 20.0 and 22.0 < f.evidence.time_end_s < 24.0
    assert "RCx_OPTION" in f.recommendation and "propellers off" in f.recommendation


def test_an_in_flight_disarm_by_the_yaw_stick_points_at_the_rudder_setting():
    log = _aloft_disarm_log()
    arm = [{**r, "Method": 0} for r in log.get("ARM")]
    log = make_flight_log({m: log.get(m) for m in ("EV", "BARO", "ATT")} | {"ARM": arm})
    (f,) = [x for x in EventsCheck().run(log) if x.title == "Disarmed in flight (rudder stick)"]
    assert "ARMING_RUDDER to 1" in f.recommendation and "transmitter" not in f.recommendation


def test_a_yaw_stick_disarm_while_the_copter_falls_on_a_zero_throttle_in_stabilize():
    # 142840_0: 1000 m down in Stabilize with the stick at zero, then the yaw stick to the left for 2 s.
    def found(stick=1100.0, mode=0, method=0, more=None, **kw):
        log = _aloft_disarm_log(sinking=8.0, **kw)
        msgs = {m: log.get(m) for m in ("EV", "BARO", "ATT")}
        msgs["ARM"] = [{**r, "Method": method} for r in log.get("ARM")]
        msgs["MODE"] = [{"TimeUS": 0, "timestamp": 0.0, "Mode": mode, "ModeNum": mode, "Rsn": 1}]
        msgs["RCIN"] = build_series(0.0, 10.0, C3=[stick] * 300)
        params = {"RC3_MIN": 1100.0, "RC3_MAX": 1900.0, **(more or {})}
        (f,) = [
            x
            for x in EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter", params=params))
            if x.title.startswith("Disarmed in flight")
        ]
        return f

    f = found()
    assert f.severity == Severity.CRITICAL and "ARMING_RUDDER to 1" in f.recommendation
    assert f.title == "Disarmed in flight (rudder stick) in Stabilize with the throttle down"
    assert "full left for 2 s" in f.explanation
    assert found(stick=1500.0).severity == Severity.INFO  # it fell with the throttle up: something had failed
    assert found(mode=5).severity == Severity.INFO  # Loiter holds the height at any stick
    # In air mode the motors work on with the stick down, so that fall had another reason.
    assert found(more={"RC7_OPTION": 84.0}).severity == Severity.INFO
    assert found(mode=1, more={"ACRO_OPTIONS": 1.0}).severity == Severity.INFO
    assert found(mode=1).severity == found(more={"ACRO_OPTIONS": 1.0}).severity == Severity.CRITICAL
    assert found(lean_err=40.0).severity == Severity.INFO  # out of control
    f = found(method=2)  # the switch of a pilot who watches it fall
    assert f.title == "Disarmed in flight (RC switch)" and f.severity == Severity.INFO


@pytest.mark.parametrize(
    "kw", [{"height": 5.0}, {"lean_err": 40.0}, {"falls": False}, {"sinking": 8.0}, {"spin_dps": 200.0}]
)
def test_switch_disarm_low_after_a_loss_of_control_or_without_a_fall_is_info(kw):
    (f,) = [x for x in EventsCheck().run(_aloft_disarm_log(**kw)) if x.title.startswith("Disarmed in flight")]
    assert (
        f.severity == Severity.INFO and f.recommendation is None
    )  # most often the pilot's own emergency stop


def test_the_motor_stop_switch_in_flight_is_judged_like_a_disarm():
    from ardupilot_mcp.checks.events import MOTOR_STOP_TITLE

    def stops(**kw):
        log = _aloft_disarm_log(**kw)
        ev = [e for e in log.get("EV") if e["Id"] != 11] + [
            {"TimeUS": 20_000_000, "timestamp": 20.0, "Id": 54}
        ]
        stopped = make_flight_log(
            {"EV": ev, "BARO": log.get("BARO"), "ATT": log.get("ATT")}, vehicle_kind="copter"
        )
        return [f.severity for f in EventsCheck().run(stopped) if f.title == MOTOR_STOP_TITLE]

    assert stops() == [Severity.CRITICAL]
    assert stops(lean_err=40.0) == [Severity.INFO]


def test_switch_disarm_right_after_touchdown_is_not_in_flight():
    # LAND_COMPLETE_MAYBE (17) a second before: the pilot disarmed on the ground.
    land = [{"TimeUS": 19_000_000, "Id": 17}]
    assert not [
        x for x in EventsCheck().run(_disarm_log(2, land)) if x.title.startswith("Disarmed in flight")
    ]


def test_disarm_is_not_judged_without_a_land_detector_record():
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 20_000_000, "Id": 11}]
    arm = [{"TimeUS": 20_000_000, "ArmState": 0, "Method": 7}]
    log = make_flight_log({"EV": ev, "ARM": arm}, vehicle_kind="copter")
    assert not [x for x in EventsCheck().run(log) if x.title.startswith("Disarmed in flight")]


def test_land_events_written_by_the_disarm_itself_do_not_hide_it():
    # The firmware writes LAND_COMPLETE (18) and LAND_COMPLETE_MAYBE (17) at the disarm instant,
    # in the air too; only land events before the disarm put it on the ground.
    land = [{"TimeUS": 20_000_000, "Id": 18}, {"TimeUS": 20_000_000, "Id": 17}]
    f = [x for x in EventsCheck().run(_disarm_log(7, land)) if x.title.startswith("Disarmed in flight")]
    assert [x.severity for x in f] == [Severity.WARN]


def _vibe_trigger_log(vibe_z, clips):
    from tests.helpers import build_series, make_flight_log

    n = len(vibe_z)
    vibe = build_series(0.0, 10.0, VibeX=[5.0] * n, VibeY=[5.0] * n, VibeZ=vibe_z, Clip=clips)
    err = [{"TimeUS": 8_000_000, "Subsys": 29, "ECode": 1}]
    return make_flight_log({"VIBE": vibe, "ERR": err, "EV": [{"TimeUS": 0, "Id": 10}]})


def test_vibration_compensation_with_low_vibration_points_at_the_height_estimate():
    # Forum logs 145303 (oscillating PSC) and 145599 (poor GPS): peak <= 15 m/s^2, no clips.
    from ardupilot_mcp.checks.events import EventsCheck

    f = [
        x for x in EventsCheck().run(_vibe_trigger_log([8.0] * 100, [0] * 100)) if "FAILSAFE_VIBE" in x.title
    ]
    assert (
        f and "vibration did not trigger it" in f[0].explanation and "VibeZ peak 8 m/s^2" in f[0].explanation
    )


def test_vibration_compensation_with_high_vibration_says_so():
    from ardupilot_mcp.checks.events import EventsCheck

    vz = [8.0] * 60 + [70.0] * 40
    clips = [0] * 60 + list(range(40))
    f = [x for x in EventsCheck().run(_vibe_trigger_log(vz, clips)) if "FAILSAFE_VIBE" in x.title]
    assert f and "Vibration was high" in f[0].explanation and "did not trigger" not in f[0].explanation


@pytest.mark.parametrize(
    ("source", "function", "expected"), [(4, 153, "CRITICAL"), (1, 153, "INFO"), (4, 9, "INFO")]
)
def test_disarm_in_flight_by_a_mission_item_is_critical(source, function, expected):
    # Forum log 138209_0: DO_AUX_FUNCTION 153 low right after RTL, 32 us after the ARM record.
    from tests.helpers import make_flight_log

    log = make_flight_log(
        {
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
            "ARM": [
                {"TimeUS": 0, "ArmState": 1, "Method": 2},
                {"TimeUS": 30_000_000, "ArmState": 0, "Method": 2},
            ],
            "AUXF": [{"TimeUS": 30_000_032, "function": function, "pos": 0, "source": source, "result": 1}],
        }
    )
    f = [x for x in EventsCheck().run(log) if x.title.startswith("Disarmed in flight")]
    assert [x.severity.name for x in f] == [expected]
    assert ("mission item" in f[0].title) == (expected == "CRITICAL")
    assert (f[0].recommendation or "").startswith("Remove that item") == (expected == "CRITICAL")


def test_disarm_by_an_arm_switch_on_the_yaw_stick_is_critical():
    from tests.helpers import make_flight_log

    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}]
    arm = [{"TimeUS": 0, "ArmState": 1, "Method": 2}, {"TimeUS": 30_000_000, "ArmState": 0, "Method": 2}]
    log = make_flight_log({"EV": ev, "ARM": arm}, params={"RC4_OPTION": 153})
    f = [x for x in EventsCheck().run(log) if x.title.startswith("Disarmed in flight")]
    assert [x.severity for x in f] == [Severity.CRITICAL] and "yaw stick" in f[0].explanation
    assert f[0].recommendation.startswith("Set RC4_OPTION to 0")


@pytest.mark.parametrize(
    ("cleared", "land_s", "method", "expected"),
    [
        (True, 50, 2, Severity.WARN),  # Benchmark 143210_0: back inside, landed, disarmed by the pilot.
        (False, 50, 2, Severity.CRITICAL),  # never came back inside: a flyaway
        (True, None, 2, Severity.CRITICAL),  # disarmed in the air
        (True, 50, 12, Severity.CRITICAL),  # the crash check ended it
    ],
)
def test_a_fence_breach_that_ended_in_a_landing_is_a_warning(cleared, land_s, method, expected):
    from tests.helpers import make_flight_log

    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}]
    ev += [{"TimeUS": land_s * 1_000_000, "Id": 18}] if land_s else []
    arm = [{"TimeUS": 0, "ArmState": 1, "Method": 2}, {"TimeUS": 52_000_000, "ArmState": 0, "Method": method}]
    err = [{"TimeUS": 20_000_000, "Subsys": 9, "ECode": 2}]
    err += [{"TimeUS": 25_000_000, "Subsys": 9, "ECode": 0}] if cleared else []
    found = EventsCheck().run(make_flight_log({"EV": ev, "ARM": arm, "ERR": err}))
    (f,) = [x for x in found if "FAILSAFE_FENCE" in x.title]
    assert f.severity == expected


def test_a_failsafe_error_after_disarming_is_a_note():
    # Benchmark log 145232_0: the transmitter switched off 80 s after the disarm (ERR RADIO).
    from tests.helpers import make_flight_log

    ev = [{"TimeUS": 10_000_000, "Id": 10}, {"TimeUS": 100_000_000, "Id": 11}]
    err = [{"TimeUS": 180_000_000, "Subsys": 2, "ECode": 2}, {"TimeUS": 50_000_000, "Subsys": 6, "ECode": 1}]
    found = EventsCheck().run(make_flight_log({"EV": ev, "ERR": err}))
    f = {x.title: x for x in found if x.title.startswith("Error")}
    radio, batt = f["Error: RADIO (ECode 2)"], f["Error: FAILSAFE_BATT (ECode 1)"]
    assert radio.severity == Severity.INFO and "disarmed at the time" in radio.explanation
    assert batt.severity == Severity.CRITICAL  # the battery failsafe in flight stays critical


def test_a_battery_failsafe_error_at_the_low_level_is_a_warning():
    from tests.helpers import make_flight_log

    ev = [{"TimeUS": 10_000_000, "Id": 10}]
    err = [{"TimeUS": 50_000_000, "Subsys": 6, "ECode": 1}]
    msg = [{"TimeUS": 50_000_000, "Message": "Battery 1 is low 10.58V used 3731 mAh"}]
    f = [
        x for x in EventsCheck().run(make_flight_log({"EV": ev, "ERR": err, "MSG": msg})) if "BATT" in x.title
    ]
    assert [x.severity for x in f] == [Severity.WARN]


def _interlock_log(events, *, kind="heli", params=None, **kw):
    log = _aloft_disarm_log(**kw)
    ev = [e for e in log.get("EV") if e["Id"] != 11]
    ev += [{"TimeUS": int(t * 1e6), "timestamp": t, "Id": i} for t, i in events]
    return make_flight_log(
        {"EV": ev, "BARO": log.get("BARO"), "ATT": log.get("ATT")}, params=params or {}, vehicle_kind=kind
    )


def test_a_switch_that_kept_the_motors_off_while_the_throttle_was_raised():
    # Forum log 7716_0: CH10_OPT 32, channel 10 at 1100 us through the log; armed, throttle up, disarmed after seconds.
    def found(params, ids=(), stick=1500.0, kind="copter", c10=1100.0):
        ev = [(1.0, 10), *((2.0, i) for i in ids), (11.0, 11)]
        n = 150
        rcin = build_series(
            0.0, 10.0, C3=[1100.0] * 40 + [stick] * 60 + [1100.0] * 50, C10=[c10] * (n - 1) + [1100.0]
        )
        msgs = {"EV": [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ev], "RCIN": rcin}
        log = make_flight_log(msgs, params=params, vehicle_kind=kind)
        return [f for f in EventsCheck().run(log) if "kept the motors off" in f.title]

    for name in ("CH10_OPT", "RC10_OPTION"):
        (f,) = found({name: 32.0})
        assert f.severity == Severity.WARN and f.title.startswith("The motor interlock")
        assert name in f.explanation and "channel 10 stood at 1100 us" in f.explanation
    (f,) = found({"RC10_OPTION": 32.0}, c10=1900.0)
    assert "stood at" not in f.explanation
    (f,) = found({"RC9_OPTION": 31.0}, ids=(54,))
    assert f.title.startswith("The emergency stop switch") and "RC9_OPTION" in f.explanation
    assert not found({"CH10_OPT": 32.0}, ids=(57,))  # the motors were released
    assert not found({"CH10_OPT": 32.0}, stick=1110.0)  # nobody asked for thrust
    assert not found({"CH10_OPT": 32.0}, kind="heli")  # armed like this on purpose
    assert not found({})  # nothing says what held them


def test_the_motor_interlock_switched_off_in_flight():
    # Forum log 119050_0: RC3_OPTION 32 put the interlock on the throttle stick of a helicopter.
    def found(log):
        return [f for f in EventsCheck().run(log) if f.title == "Motor interlock switched off in flight"]

    params = {"RC3_OPTION": 32.0, "RCMAP_THROTTLE": 3.0, "H_RSC_RUNUP_TIME": 26.0}
    (f,) = found(_interlock_log([(20.0, 56), (21.0, 57)], params=params))
    assert f.severity == Severity.CRITICAL and "RC3_OPTION is 32" in f.explanation and "26 s" in f.explanation
    assert f.recommendation.startswith("Move the motor interlock to a switch of its own")
    (f,) = found(
        _interlock_log([(20.0, 56)])
    )  # on a switch of its own, under control and well above the ground
    assert f.severity == Severity.CRITICAL and "RC3" not in f.explanation
    assert "propellers off" in f.recommendation
    (f,) = found(_interlock_log([(20.0, 56), (21.0, 57)], falls=False))  # a practice autorotation
    assert f.severity == Severity.INFO
    low = _interlock_log(
        [(20.0, 56), (21.0, 57)], height=10.0
    )  # too short a fall for the speed to tell: the hit does
    accz = [-9.8] * 214 + [-120.0] * 3 + [-9.8] * 83
    imu = build_series(0.0, 10.0, AccX=[0.0] * 300, AccY=[0.0] * 300, AccZ=accz)
    msgs = {m: low.get(m) for m in ("EV", "BARO", "ATT")} | {"IMU": imu}
    (f,) = found(make_flight_log(msgs, vehicle_kind="heli"))
    assert f.severity == Severity.CRITICAL
    # The firmware logs EV 56 with the emergency stop and with every disarm as well.
    assert found(_interlock_log([(20.0, 54), (20.0, 56)])) == []
    assert found(_interlock_log([(20.0, 56), (20.0, 11)])) == []


def test_an_ekf_failsafe_before_the_takeoff_is_a_warning():
    def severity(t):
        msgs = {
            "ERR": [{"TimeUS": int(t * 1e6), "Subsys": 16, "ECode": 2}],
            "EV": [
                {"TimeUS": 0, "Id": 10},
                {"TimeUS": 20_000_000, "Id": 28},
                {"TimeUS": 60_000_000, "Id": 11},
            ],
        }
        found = EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
        return next(f.severity for f in found if f.title.startswith("Error: EKFCHECK"))

    assert severity(10.0) == Severity.WARN and severity(30.0) == Severity.CRITICAL


def test_a_disarm_that_moved_nothing_was_on_the_ground():
    # Forum log 145690_12: no landing event, the height 0.1 m before and 3 s after.
    assert not [
        x
        for x in EventsCheck().run(_aloft_disarm_log(height=0.0, falls=False))
        if x.title.startswith("Disarmed in flight")
    ]


def _at(t: float, **fields) -> dict:
    return {"TimeUS": int(t * 1e6), **fields}


def _titles(log) -> list[tuple[str, Severity]]:
    return [(f.title, f.severity) for f in EventsCheck().run(log)]


def _flight(modes=(), *, kind="copter", version="ArduCopter V4.5.7", params=None, disarm=60.0, **messages):
    """Armed at 1 s, in the air from 2 s, disarmed at ``disarm``; ``modes`` are (time s, mode number, reason)."""
    ev = [_at(0, Id=15), _at(1, Id=10), _at(2, Id=28), _at(disarm, Id=11), *messages.pop("EV", [])]
    mode = [_at(t, Mode=n, ModeNum=n, Rsn=r) for t, n, r in modes]
    return make_flight_log(
        {"EV": sorted(ev, key=lambda r: r["TimeUS"]), "MODE": mode, **messages},
        vehicle_kind=kind,
        firmware_version=version,
        params=params,
    )


def test_a_forced_disarm_by_a_mavlink_command_names_the_command():
    # 75604_0: MAV_CMD_COMPONENT_ARM_DISARM with P2 21196 at 10 m. A refused one (Res 4) did not disarm.
    def found(p2=21196, res=0, height=8.0, arm=True):
        log = _aloft_disarm_log(height=height)
        msgs = {m: log.get(m) for m in ("EV", "BARO", "ATT")}
        msgs["MAVC"] = [_at(20.0, Cmd=400, P1=0.0, P2=float(p2), Res=res)]
        if arm:
            msgs["ARM"] = [{**r, "Method": 1} for r in log.get("ARM")]
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [f for f in EventsCheck().run(log) if f.title.startswith("Disarmed in flight")]

    (f,) = found()
    assert (f.title, f.severity) == ("Disarmed in flight (MAVLink command, forced)", Severity.CRITICAL)
    assert "21196" in f.explanation and "MAVC" in f.evidence.message_types
    (f,) = found(p2=0)
    assert (f.title, f.severity) == ("Disarmed in flight (MAVLink command)", Severity.INFO)
    assert found(height=4.5)[0].severity == Severity.INFO
    assert found(res=4)[0].title == "Disarmed in flight (MAVLink command)"
    (f,) = found(arm=False)  # before ARM.Method existed the command alone says who
    assert f.title == "Disarmed in flight (MAVLink command, forced)"


def test_a_plane_disarmed_by_switch_at_height_is_critical():
    # 91619_0: 78 m on the barometer, which Plane sets back to zero as it disarms. Out of control first, it is a note.
    def severity(lean_err):
        t = np.arange(0.0, 30.0, 0.1)
        zero = np.zeros(t.size)
        att = {"DesRoll": zero, "Roll": zero + lean_err, "DesPitch": zero, "Pitch": zero}
        log = make_flight_log(
            {
                "ARM": [_at(0, ArmState=1, Method=2), _at(20, ArmState=0, Method=2)],
                "STAT": build_series(0.0, 10.0, isFlying=((t > 2) & (t < 22)).astype(int)),
                "BARO": build_series(0.0, 10.0, Alt=np.where(t <= 20.0, np.minimum(t * 8, 78.0), 0.0)),
                "ATT": build_series(0.0, 10.0, **att, DesYaw=zero, Yaw=zero),
            },
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
            firmware_version="ArduPlane V4.5.7",
        )
        (f,) = [x for x in EventsCheck().run(log) if x.title.startswith("Disarmed in flight")]
        return f.severity

    assert severity(20.0) == Severity.CRITICAL  # a bank a plane flies with
    assert severity(93.0) == Severity.INFO


def test_a_ground_station_that_commands_a_mode_against_the_pilot():
    title = "Ground station or companion computer kept commanding LAND against the pilot's switch"

    def found(*modes):
        return (title, Severity.WARN) in _titles(_flight([(0, 5, 1), *modes]))

    assert found((20, 9, 2), (20.1, 5, 1), (22.1, 9, 2))  # 43291_0
    assert not found((20, 9, 2), (20.1, 5, 1), (30, 9, 2))  # asked again later: a new command
    assert not found((20, 9, 1), (20.1, 5, 1), (22.1, 9, 1))  # the pilot's own switch
    assert not found((20, 9, 2), (20.1, 5, 1), (22.1, 6, 2))  # another mode
    assert not found((20, 9, 4), (20.1, 5, 1), (22.1, 9, 4))  # a failsafe


def test_the_mode_timeline_says_who_changed_the_mode():
    def text(*modes, **kw):
        (f,) = [x for x in EventsCheck().run(_flight(modes, **kw)) if x.title == "Flight mode timeline"]
        return f.explanation

    said = text((0, 5, 1), (20, 9, 2), (30, 6, 53), (40, 5, 1))
    assert "LAND (ground station or companion computer)" in said and "RTL (auxiliary switch)" in said
    assert "In brackets" in said and "-> LOITER (ground" not in said and "Flight modes: LOITER ->" in said
    assert "In brackets" not in text((0, 5, 1), (20, 9, 1))
    # Plane numbered the reasons differently until 4.0.4: 9 was the fence there.
    assert "RTL (fence breach)" in text((0, 5, 1), (20, 11, 9), kind="plane", version="ArduPlane V4.0.0")
    # So did Rover until 4.0 and Sub until 4.1.
    old_rover = {"kind": "rover", "version": "ArduRover V3.5.2"}
    assert "HOLD (mission end)" in text((0, 0, 1), (20, 4, 4), **old_rover)
    assert "HOLD (battery failsafe)" in text((0, 0, 1), (20, 4, 4), kind="rover", version="ArduRover V4.0.0")
    assert "SURFACE (leak failsafe)" in text((0, 0, 1), (20, 9, 13), kind="sub", version="ArduSub V4.0.3")


@pytest.mark.parametrize(
    ("version", "kind", "mode", "message", "expected"),
    [
        ("ArduCopter V4.5.7", "copter", 5, "Mode change to LOITER failed: requires position", "LOITER, it needs a position estimate (GPS)"),
        ("ArduCopter V4.0.7", "copter", 16, "Mode change failed: POSHOLD requires position", "POSHOLD, it needs a position estimate (GPS)"),
        ("ArduCopter V3.6.12", "copter", 5, "Flight mode change failed", "LOITER, it needs a position estimate (GPS)"),
        ("ArduCopter V3.6.12", "copter", 15, "Flight mode change failed", "AUTOTUNE"),  # several reasons, none given
        ("ArduCopter V3.6.12", "heli", 5, "Flight mode change failed", "LOITER"),  # or the rotor was too slow
        ("ArduCopter V4.5.7", "copter", 21, "Mode change to SMARTRTL failed: initialisation fai", "SMART_RTL"),
        ("ArduCopter V4.5.7", "copter", 5, "", "LOITER"),
        ("ArduCopter V4.6.3", "copter", 27, "Mode change to AUTO RTL failed: No landing sequence found", "AUTO_RTL, No landing sequence found"),
        ("ArduPlane V4.5.7", "plane", 22, "No such mode 22", "QAUTOTUNE, this firmware build does not have it"),
        ("ArduCopter V3.2.1", "copter", 3, "", "AUTO, it needs a position estimate (GPS) and a stored mission"),  # 60087_0
        ("ArduCopter V4.0.7", "copter", 3, "Auto: Missing Takeoff Cmd", "AUTO, the mission does not start with a takeoff"),
    ],
)  # fmt: skip
def test_a_refused_mode_gives_the_firmwares_reason(version, kind, mode, message, expected):
    log = _flight(
        kind=kind,
        version=version,
        ERR=[_at(20, Subsys=10, ECode=mode)],
        MSG=[_at(20, Message=message), _at(40, Message="Mode change to RTL failed: need alt estimate")],
    )
    assert (f"Mode refused: {expected}", Severity.WARN) in _titles(log)


def test_a_refused_mode_names_the_one_the_vehicle_went_to_instead():
    # 143837_0: the battery failsafe asked for SMART_RTL and got LAND.
    def said(land_at):
        log = _flight([(0, 5, 1), (land_at, 9, 4)], ERR=[_at(20, Subsys=10, ECode=21)])
        return next(f.explanation for f in EventsCheck().run(log) if f.title.startswith("Mode refused"))

    assert "went to LAND instead" in said(20.001)
    assert "stayed in the mode it was in" in said(25)


def test_a_mode_refused_while_the_pilot_had_the_gps_off_says_so():
    # 125871_1: thirteen tests with the GPS Disable switch, LOITER asked for in one of them.
    def title(on, off):
        said = [(on, "RC7: GPSDisable HIGH"), (20, "Mode change to LOITER failed: requires position")]
        msg = [_at(t, Message=m) for t, m in sorted([*said, (off, "RC7: GPSDisable LOW")])]
        found = _titles(_flight(ERR=[_at(20, Subsys=10, ECode=5)], MSG=msg))
        return next(t for t, _ in found if t.startswith("Mode refused"))

    assert title(15, 25).endswith("needs a position estimate and the pilot had switched the GPS off")
    assert title(10, 15).endswith("it needs a position estimate (GPS)")


def test_auto_on_an_empty_mission():
    # 42859_1: MIS_TOTAL copied from another vehicle, all items blank. 33873_0a has such items and never flew AUTO.
    def found(ids, modes=((0, 5, 1), (20, 3, 1), (22, 5, 1)), **kw):
        cmd = [_at(0.5, CTot=len(ids), CNum=i, CId=c) for i, c in enumerate(ids)]
        return [
            x for x in _titles(_flight(modes, CMD=cmd, params={"MIS_TOTAL": 4.0}, **kw)) if "ission" in x[0]
        ]

    skip = [_at(20.1, Message="Skipping invalid cmd #0")]
    assert found([16, 0, 0, 0], MSG=skip) == [("AUTO switched on with an empty mission", Severity.WARN)]
    assert found([16, 0, 0, 0], modes=((0, 5, 1),)) == []
    assert found([16, 22, 16, 20]) == []
    assert found([16, 22, 0, 20], MSG=skip) == [("Mission items skipped as invalid", Severity.INFO)]


def test_autotune_left_before_the_disarm_did_not_save():
    def found(*ev):
        return dict(_titles(_flight(EV=[_at(t, Id=i) for t, i in ev]))).get("AutoTune gains not saved")

    assert found((10, 30), (40, 33), (50, 31)) == Severity.WARN  # finished, then the pilot changed the mode
    assert found((10, 30), (30, 31)) == Severity.INFO  # given up half way
    assert not found((10, 30), (40, 33), (60, 37))  # disarmed in AutoTune: saved
    assert not found((10, 30), (30, 31), (35, 30), (60, 37))  # resumed and saved
    assert not found((10, 30), (40, 33))


def _commands(log) -> str:
    return next(
        (f.explanation for f in EventsCheck().run(log) if f.title == "Flight commands given in the air"), ""
    )


def test_flight_commands_name_the_switch_and_the_mavlink_command():
    auxf = [
        _at(t, function=f, pos=2, source=s, result=1) for t, f, s in ((0.5, 65, 1), (20, 65, 1), (21, 90, 3))
    ]
    auxf.append(_at(22, function=9, pos=2, source=1, result=1))  # the camera does not change the flight
    mavc = [_at(t, Cmd=c, P1=1.0, P2=4.0, Res=r) for t, c, r in ((30, 176, 0), (31, 22, 4), (32, 512, 0))]
    said = _commands(_flight(AUXF=auxf, MAVC=mavc))
    assert (
        "GPS disable HIGH by RC switch at t=20.0;" in said
        and "EKF source set HIGH by MAVLink at t=21.0" in said
    )
    assert "mode GUIDED by MAVLink command at t=30.0" in said
    assert "takeoff" not in said and "camera" not in said and "512" not in said
    assert _commands(_flight(AUXF=auxf[:1])) == ""  # on the ground


def test_flight_commands_before_auxf_come_from_the_switch_channel():
    def said(option, high=(20.0, 25.0), rtl_at=20.1, **params):
        t = np.arange(0.0, 60.0, 0.1)
        c3 = params.pop("C3", np.full(t.size, 1500))
        rcin = build_series(0.0, 10.0, C7=np.where((t >= high[0]) & (t < high[1]), 1900, 1100), C3=c3)
        params = {"RC7_OPTION": float(option), **params}
        modes = [(1, 5, 1), (rtl_at, 6, 1)]
        return _commands(_flight(modes, version="ArduCopter V4.0.7", params=params, RCIN=rcin))

    assert "RTL HIGH by RC switch at t=20.0; RTL LOW by RC switch at t=25.0" in said(4)
    assert "RTL LOW by RC switch at t=20.0" in said(4, rtl_at=25.1, RC7_REVERSED=1.0, RC_OPTIONS=128.0)
    assert said(9) == ""  # camera trigger
    assert said(4, rtl_at=40.0) == ""  # 58366_0: a fork that uses the number for something else
    assert said(4, high=(20.0, 20.1)) == ""  # shorter than the firmware's debounce
    lost = {
        "C3": np.where((np.arange(0.0, 60.0, 0.1) >= 19.9) & (np.arange(0.0, 60.0, 0.1) < 25.1), 900, 1500)
    }
    assert said(4, FS_THR_ENABLE=1.0, **lost) == ""  # 37984_0: without a link the firmware reads no switch


def test_an_arming_by_force_is_a_note():
    def found(forced):
        arm = [_at(1, ArmState=1, Forced=forced, Method=1), _at(60, ArmState=0, Forced=0, Method=1)]
        return ("Armed by force: the arming checks were skipped", Severity.INFO) in _titles(_flight(ARM=arm))

    assert found(1) and not found(0)


def test_an_arming_by_force_names_what_it_overrode():
    """Forum log 120347_0: the pack had set off its failsafe, and the refused arming was forced."""
    from ardupilot_mcp.checks.firmware import FirmwareVerdictsCheck

    def found(refusal, at):
        arm = [
            {"TimeUS": 0, "ArmState": 1, "Forced": 0},
            {"TimeUS": 20_000_000, "ArmState": 0, "Forced": 0},
            {"TimeUS": 40_000_000, "ArmState": 1, "Forced": 1},
        ]
        msg = [
            {"TimeUS": 10_000_000, "Message": "Battery Failsafe"},
            {"TimeUS": int(at * 1e6), "Message": refusal},
        ]
        log = make_flight_log({"ARM": arm, "MSG": msg}, vehicle_kind="copter")
        [forced] = [f for f in EventsCheck().run(log) if f.title.startswith("Armed by force")]
        [pack] = [f for f in FirmwareVerdictsCheck().run(log) if "battery failsafe" in f.title]
        return "refused with: " in forced.explanation, "armed by force" in pack.explanation

    assert found("Arm: Battery failsafe", 38.0) == (True, True)
    twice = {"ARM": [{"TimeUS": t, "ArmState": 1, "Forced": 1} for t in (2_000_000, 92_000_000)]}
    twice["MSG"] = [{"TimeUS": 0, "Message": "Arm: Compass not healthy"}]
    log = make_flight_log(twice, vehicle_kind="copter")
    [forced] = [f for f in EventsCheck().run(log) if f.title.startswith("Armed by force")]
    assert "Just before the one at t=2.0s" in forced.explanation
    assert found("Arm: Compass not healthy", 38.0) == (True, False)
    assert found("Arm: Battery failsafe", 30.0) == (False, False)  # an earlier try


def test_a_disarm_whose_motors_carried_nothing_was_on_the_ground():
    # 144054_0, 109568_0, 141495_1: isFlying lags the landing, the vehicle weighs on its wheels throughout.
    def found(*, force=9.8, fell_s=0.4, speed=0.0, drop=0.0, height=1.5, kind="copter", gps=True, hz=25.0):
        log = _disarm_log(2, [])
        t = np.arange(0.0, 30.0, 1 / hz)
        # The propeller wash moves the barometer, so its height alone does not tell.
        alt = np.where(t < 18.0, height + 1.0, np.where(t < 20.5, height, height - drop))
        zero = np.zeros(t.size)
        az = np.where((t > 20.0) & (t < 20.0 + fell_s), -force, -9.8)
        msgs = {
            "BARO": build_series(0.0, hz, Alt=np.where(t < 2.0, 0.0, alt)),
            "IMU": build_series(0.0, hz, AccX=zero, AccY=zero, AccZ=az),
        }
        if gps:
            msgs["GPS"] = build_series(0.0, hz, Spd=zero + speed)
        log = make_flight_log({"EV": log.get("EV"), "ARM": log.get("ARM"), **msgs}, vehicle_kind=kind)
        return any(t.startswith("Disarmed in flight") for t, _ in _titles(log))

    assert not found()
    assert found(force=1.0, fell_s=0.8)  # it fell, from 3 m
    # 104386_0, 137549_0: cut half a metre up it had landed; 83770_0, 130747_0: the barometer drifts and jumps with the propeller wash.
    assert not found(force=1.0) and not found(drop=3.0) and not found(height=30.0)
    assert found(speed=15.0)
    assert found(height=30.0, kind="plane")
    assert not found(gps=False) and found(gps=False, kind="plane")  # a wing carries the plane
    assert not found(drop=3.0, kind="plane")  # Plane sets its height to zero as it disarms
    assert found(hz=5.0)  # too few samples to see a short fall


def test_a_radio_failsafe_before_arming_says_what_it_kept():
    # Forum log 54620_0: "it acted on nothing", though it was why the copter would not arm.
    def told(message, at=60.0, armed=100):
        err = [{"TimeUS": 53_000_000, "Subsys": 5, "ECode": 1}]
        ev = [{"TimeUS": armed * 1_000_000, "Id": 10}, {"TimeUS": (armed + 10) * 1_000_000, "Id": 11}]
        msg = [{"TimeUS": int(at * 1e6), "Message": message}]
        found = EventsCheck().run(
            make_flight_log({"ATT": [{"TimeUS": 0, "Roll": 0.0}], "EV": ev, "ERR": err, "MSG": msg})
        )
        (f,) = [x for x in found if x.title.startswith("Error: FAILSAFE_RADIO")]
        assert "directly affects flight safety" not in f.explanation
        return f.explanation

    assert 'kept the vehicle from arming: "PreArm: Radio failsafe on" at t=60s' in told(
        "PreArm: Radio failsafe on"
    )
    assert "Throttle below Failsafe" in told("PreArm: Throttle below Failsafe")
    assert "kept the vehicle" not in told("PreArm: Compass not calibrated")
    assert "kept the vehicle" not in told("PreArm: Radio failsafe on", at=20.0)  # before it, not of it
    assert "kept the vehicle" not in told(
        "PreArm: Radio failsafe on", armed=20
    )  # switched off after the flight


def test_a_refused_mode_tells_what_the_position_lacked():
    # Forum log 71545_0: Loiter was asked for before the EKF had started on a good GPS.
    n = 100
    word = 1 | 1 << 2 | 1 << 5 | 1 << 7 | 1 << 15
    msgs = {
        "MSG": [{"TimeUS": 10_000_000, "Message": "Mode change to LOITER failed: requires position"}],
        "ERR": [{"TimeUS": 10_000_000, "Subsys": 10, "ECode": 5}],
        "GPS": build_series(0.0, 5.0, I=[0] * n, Status=[3] * n, NSats=[16] * n),
        "NKF4": build_series(0.0, 5.0, C=[0] * n, SS=[word] * n, GPS=[0] * n),
    }
    (f,) = [x for x in EventsCheck().run(make_flight_log(msgs)) if x.title.startswith("Mode refused")]
    assert f.title.endswith("the EKF had not started on the GPS")
    assert "had not started to use it (NKF4.SS" in f.explanation


def test_an_ekf_failsafe_on_a_craft_that_has_not_moved_is_a_warning():
    # Forum logs 25282_0 and 41956_0: the land detector had them flying as the throttle went up, and they still stood there.
    def severity(*, height=0.4, lean=0.5, baro="BARO"):
        n = 200
        alt = {"BARO": "Alt", "CTUN": "BarAlt"}
        msgs = {
            "ERR": [{"TimeUS": 10_000_000, "Subsys": 16, "ECode": 2}],
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 5_000_000, "Id": 28}],
            "ATT": build_series(0.0, 10.0, Roll=[0.0] * 80 + [lean] * 120, Pitch=[0.0] * n),
            baro: build_series(0.0, 10.0, **{alt[baro]: [0.0] * 60 + [height] * 140}),
        }
        found = EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
        return next(f.severity for f in found if f.title.startswith("Error: EKFCHECK"))

    assert severity() == Severity.WARN and severity(baro="CTUN") == Severity.WARN
    assert severity(height=6.0) == Severity.CRITICAL  # a calm climb
    assert severity(lean=8.0) == Severity.CRITICAL


def _refused(*mavc, height=0.0, **extra):
    msgs = {"CTUN": build_series(0.0, 10.0, Alt=[height] * 600), "MAVC": list(mavc)}
    log = make_flight_log(msgs | {"EV": [_at(10.0, Id=10), _at(50.0, Id=11)]} | extra, vehicle_kind="copter")
    return [f for f in EventsCheck().run(log) if f.title == "Take-off command refused while armed"]


def test_a_takeoff_command_that_the_armed_copter_turns_down():
    # Forum log 119838_0: 3 m asked for while the height estimate, without a position, had run away to 853 m.
    asked = {"Cmd": 22, "Z": 3.0}
    (f,) = _refused(_at(12.0, Res=4, **asked), height=853.0)
    assert f.severity == Severity.WARN and "asked for 3.0 m" in f.explanation and "853.0 m" in f.explanation
    (f,) = _refused(_at(12.0, Res=4, **asked))
    assert f.severity == Severity.INFO and "motor interlock" in f.explanation
    # With a position the firmware compares the height above home, not the one above its start.
    (f,) = _refused(
        _at(12.0, Res=4, **asked), height=853.0, POS=build_series(0.0, 10.0, RelHomeAlt=[0.0] * 600)
    )
    assert "853" not in f.explanation
    assert _refused(_at(5.0, Res=4, **asked)) == []  # not armed: that is the reason (80581_0, 133132_0)
    assert _refused(_at(12.0, Res=0, **asked)) == []
    assert _refused(_at(12.0, Res=4, **asked), _at(14.0, Res=0, **asked)) == []  # the next one worked


def test_an_error_code_with_a_known_meaning_says_it():
    def said(subsys, ecode):
        err = build_series(0.0, 1.0, Subsys=[subsys], ECode=[ecode])
        return EventsCheck().run(make_flight_log({"ERR": err}))[0].explanation

    assert "ECode 2 (bad variance)" in said(16.0, 2.0)
    assert "ECode 2 (late frame" in said(2.0, 2.0)
    assert "ECode 1 at" in said(6.0, 1.0)  # no name of its own: the number is all there is
    assert "breached" in said(9.0, 1.0) and "breached" not in said(9.0, 16.0)


def _motor_test_log(asked=20.0, result=0, turned=1200.0):
    n = 200
    out = {f"C{i}": [1000.0] * n for i in range(1, 5)}
    out["C2"] = [1000.0] * 50 + [turned] * 50 + [1000.0] * 100
    return make_flight_log(
        {
            "MAVC": [
                {
                    "TimeUS": 5_000_000,
                    "timestamp": 4.95,
                    "Cmd": 209,
                    "P1": 3,
                    "P2": 0,
                    "P3": asked,
                    "P4": 5.0,
                    "Res": result,
                }
            ],
            "RCOU": build_series(0.0, 10.0, **out),
            "BAT": build_series(0.0, 10.0, Volt=[12.0] * n, Curr=[0.2] * 50 + [7.5] * 50 + [0.2] * 100),
        },
        params={
            "FRAME_CLASS": 1.0,
            "FRAME_TYPE": 1.0,
            **{f"SERVO{i}_FUNCTION": 32.0 + i for i in range(1, 5)},
        },
        vehicle_kind="copter",
    )


def test_a_motor_test_names_the_motor_its_output_time_and_current():
    # 88454_0: a log with nothing in it but three motor tests.
    (f,) = [
        f for f in EventsCheck().run(_motor_test_log()) if f.title == "Motor test from the ground station"
    ]
    assert f.severity == Severity.INFO
    assert "motor2 (rear left, C2) at up to 1200 us for 4.9 s from t=5.0s, 7.5 A at most" in f.explanation
    assert "Motor test from the ground station: 1 run(s)" in diagnose(_motor_test_log()).summary_text


def test_a_motor_test_that_turned_nothing_is_left_out():
    # A refused command, a stop command (throttle 0) and one that no output followed.
    for log in (_motor_test_log(result=4), _motor_test_log(asked=0.0), _motor_test_log(turned=1000.0)):
        assert not [f for f in EventsCheck().run(log) if f.title == "Motor test from the ground station"]


def test_a_leap_of_the_arm_switch_channel_with_others_disarmed_the_copter():
    # 129676_0: damaged frames threw RC7, the arm switch, and the disarm came as it fell back.
    def found(leap, others=3, option=154.0, back=100):
        log = _aloft_disarm_log()
        n = 300
        cols = {f"C{i}": [1500.0] * n for i in range(1, 9)}
        cols["C7"] = [1000.0] * 185 + [leap] * (115 - back) + [1000.0] * back
        for i in range(1, others + 1):
            cols[f"C{i}"] = [1500.0] * 185 + [1100.0] * (115 - back) + [1500.0] * back
        msgs = {k: log.get(k) for k in ("EV", "BARO", "ATT", "ARM")} | {
            "RCIN": build_series(0.0, 10.0, **cols)
        }
        log = make_flight_log(msgs, params={"RC7_OPTION": option}, vehicle_kind="copter")
        return next(f for f in EventsCheck().run(log) if f.title.startswith("Disarmed in flight"))

    f = found(1500.0)
    assert f.severity == Severity.CRITICAL and "RCIN" in f.evidence.message_types
    assert "RC7_OPTION 154" in f.explanation and "with 3 others" in f.explanation
    # A hand, no pulse, not the arm switch, and a pilot who threw every switch in the fall (100868_0, 109349_0): they stay there.
    for more in ({"others": 0}, {"leap": 0.0}, {"option": 9.0}, {"back": 0}):
        assert "RCIN" not in found(**{"leap": 1500.0, **more}).evidence.message_types


def _autotune(rate=2.0, stick=1500.0, twitches=0, dz=20.0, hz=10.0, gas=1500.0, left=110.0, **messages):
    """100 s of AutoTune in the air; the roll turns at ``rate`` deg/s and changes side with every record."""
    n = int(100 * hz)
    shake = [rate * (-1) ** i for i in range(n)]
    flat = [0.0] * n
    return _flight(
        ((0, 2, 1), (10, 15, 1), (left, 2, 1)),
        disarm=110.0,
        params={"RC1_TRIM": 1500.0, "RC1_DZ": dz},
        RATE=build_series(5.0, hz, R=shake, P=flat, Y=flat),
        ATT=build_series(
            5.0, hz, **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), flat)
        ),
        RCIN=build_series(5.0, hz, C1=[stick] * n, C2=[1500.0] * n, C3=[gas] * n, C4=[1500.0] * n),
        ATUN=[_at(12 + i, Axis=0, TuneStep=0, Targ=90.0, Max=80.0, SP=4.5) for i in range(twitches)],
        **messages,
    )


def test_an_autotune_that_waited_says_what_it_waited_for():
    def found(**kw):
        return next(
            (f for f in EventsCheck().run(_autotune(**kw)) if f.title.startswith("AutoTune waited")), None
        )

    shaken = found(rate=30.0)  # forum logs 131743_0 and 146483_0
    assert shaken.severity == Severity.WARN and "did not come to rest" in shaken.explanation
    assert "0 tests in" in shaken.title and "2 tests in" in found(rate=30.0, twitches=2).title
    assert "the roll stick, at 1560 us" in found(stick=1560.0).explanation
    # Forum logs 131181_0, 98493_0, 61382_0 and 30683_0: the throttle stick above the middle asks for a climb.
    high = found(gas=1600.0)
    assert "for the throttle stick to be centred" in high.title and "leave it there" in high.recommendation
    assert found(gas=1600.0, left=35.0) and found(left=35.0) is None and found(gas=1570.0, left=35.0) is None
    # Forum log 17593_0: calm at 10 Hz, sticks centred, RCn_DZ 10.
    assert "RC1_DZ 10" in found(dz=10.0).explanation and "RC1_DZ" not in found().explanation
    # The firmware's own word for it (forum log 96277_0).
    said = [_at(30, Message="AutoTune: failing to level, please tune manually")]
    assert "the firmware said so" in found(MSG=said).explanation
    # The firmware names what it waits for (forum logs 57807_0, Copter 4.0, and 76889_0, Copter 4.1).
    said = [
        _at(30 + 2 * i, Message=f"AutoTune: {w} > 15.0)")
        for i, w in enumerate(("WFL (Rate(Y)) (19.1", "WFL (Angle(R)) (6.1", "Leveling (Rate(Y) 19.1"))
    ]
    assert (
        "3 times that it waited for a level copter, 2 times because of its yaw rate"
        in found(rate=30.0, twitches=10, MSG=said).explanation
    )
    assert found(rate=30.0, twitches=20) is None  # it was tuning


def test_an_angle_p_that_autotune_cut_to_a_part_is_a_warning():
    def found(low, peaks=(104.0, 87.0), axis=0):
        gains = [8.4 * (low / 8.4) ** (i / 19) for i in range(20)]
        rows = [
            _at(12 + i, Axis=axis, TuneStep=3, Targ=100.0, Max=peaks[i % 2], SP=g)
            for i, g in enumerate(gains)
        ]
        return [f for f in EventsCheck().run(_flight(ATUN=rows)) if f.title.startswith("AutoTune cut")]

    (f,) = found(1.8)  # forum log 18457_0
    assert f.title == "AutoTune cut the roll angle P from 8.4 to 1.8" and "Loiter or PosHold" in f.explanation
    assert "to one side" not in found(1.8, peaks=(104.0, 103.0))[0].explanation
    assert "ATC_ANG_PIT_P" in found(1.8, axis=1)[0].explanation
    assert not found(5.0) and not found(1.8, axis=2)
