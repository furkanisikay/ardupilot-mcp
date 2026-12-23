"""Tests for the events check (errors, failsafes & mode/event timeline)."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.model import CheckStatus, Severity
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
