"""Tests for the firmware-verdicts check."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.checks.firmware import FirmwareVerdictsCheck
from ardupilot_mcp.model import Severity
from ardupilot_mcp.timeline import build_timeline
from tests.helpers import build_series, make_flight_log


def _msgs(*lines: tuple[float, str]) -> list[dict]:
    return [{"TimeUS": int(t * 1e6), "Message": m} for t, m in lines]


def test_no_messages_no_findings():
    assert FirmwareVerdictsCheck().run(make_flight_log({})) == []


def test_routine_messages_are_ignored():
    log = make_flight_log({"MSG": _msgs((0, "ArduCopter V4.6.3"), (1, "EKF3 IMU0 is using GPS"))})
    assert FirmwareVerdictsCheck().run(log) == []


def test_thrust_loss_is_left_to_the_thrust_loss_check():
    log = make_flight_log({"MSG": _msgs((0, "ArduCopter V4.6.3"), (12.5, "Potential Thrust Loss (4)"))})
    assert FirmwareVerdictsCheck().run(log) == []


def test_yaw_imbalance_is_warn_with_percentage():
    log = make_flight_log({"MSG": _msgs((0, "boot"), (30, "Yaw Imbalance 84%"))})
    [f] = FirmwareVerdictsCheck().run(log)
    assert f.severity == Severity.WARN
    assert f.evidence.samples["value_pct"] == 84


def test_yaw_imbalance_on_a_helicopter_is_about_its_tail():
    def found(off, kind="heli", **params):
        msgs = {
            "MSG": _msgs((0, "boot"), (30, "Yaw Imbalance 23%")),
            "ATT": build_series(0.0, 10.0, DesYaw=[359.0] * 600, Yaw=[(359.0 + off) % 360] * 600),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        [f] = FirmwareVerdictsCheck().run(make_flight_log(msgs, vehicle_kind=kind, params=params))
        return f

    f = found(3.0)  # forum log 124060_0: RTL waited over home for the heading
    assert f.severity == Severity.WARN and "3.0 deg off its target" in f.explanation
    assert "RTL starts to come down" in f.explanation
    assert "tail linkage" in f.recommendation and "motor mount" not in f.recommendation
    assert "H_YAW_TRIM" not in f.recommendation  # new in 4.5
    assert "H_YAW_TRIM" in found(3.0, H_YAW_TRIM=0.0).recommendation
    assert "tail" not in found(3.0, FRAME_CLASS=11.0).recommendation  # two rotors and no tail
    f = found(1.0)
    assert "held it up" not in f.explanation
    assert f.severity == Severity.INFO and "RTL" not in f.explanation  # the integrator does its work
    f = found(1.0, "copter")
    assert f.severity == Severity.WARN and "tail" not in f.explanation + f.recommendation


def test_a_helicopter_that_rtl_kept_over_home_for_its_heading_says_so():
    def text(speed=0.2, sink=0.0, off=4.0, **params):
        msgs = {
            "MSG": _msgs((0, "boot"), (30, "Yaw Imbalance 38%")),
            "MODE": [{"TimeUS": 0, "ModeNum": 2}, {"TimeUS": 20_000_000, "ModeNum": 6}],
            "ATT": build_series(0.0, 10.0, DesYaw=[195.0] * 600, Yaw=[195.0 - off] * 600),
            "CTUN": build_series(0.0, 10.0, DAlt=[24.0 - sink * i / 10 for i in range(600)]),
            "GPS": build_series(0.0, 5.0, Spd=[speed] * 300, Status=[3] * 300),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        [f] = FirmwareVerdictsCheck().run(
            make_flight_log(msgs, vehicle_kind="heli", params={"RTL_LOIT_TIME": 5000.0, **params})
        )
        return f.explanation

    assert (
        "from t=20s RTL stood over home at one height for 40 s with the heading 4.0 deg off" in text()
    )  # 124060_0
    assert "held it up" not in text(speed=5.0) + text(sink=0.5) + text(off=1.0)
    assert "held it up" not in text(RTL_ALT_FINAL=200.0)
    assert not any("RTL" in text(WP_YAW_BEHAVIOR=b) for b in (0.0, 2.0))  # RTL keeps the heading it has


def test_crash_disarm_is_critical():
    log = make_flight_log({"MSG": _msgs((0, "boot"), (50, "Crash: Disarming: AngErr=60>30, Accel=0.1<3.0"))})
    [f] = FirmwareVerdictsCheck().run(log)
    assert f.severity == Severity.CRITICAL


def test_failsafe_mode_reasons_are_grouped():
    modes = [
        {"TimeUS": 0, "Mode": 5, "ModeNum": 5, "Rsn": 1},
        {"TimeUS": 90_000_000, "Mode": 6, "ModeNum": 6, "Rsn": 3},
        {"TimeUS": 300_000_000, "Mode": 6, "ModeNum": 6, "Rsn": 3},
        {"TimeUS": 400_000_000, "Mode": 9, "ModeNum": 9, "Rsn": 4},
    ]
    findings = FirmwareVerdictsCheck().run(make_flight_log({"MODE": modes}, vehicle_kind="copter"))
    titles = {f.title: f for f in findings}
    radio = titles["Mode changed by radio failsafe"]
    assert radio.severity == Severity.WARN
    assert radio.evidence.samples["occurrences"] == 2
    assert "RTL" in radio.explanation
    assert "Mode changed by battery failsafe" in titles


def test_pilot_mode_changes_are_not_findings():
    modes = [
        {"TimeUS": 0, "Mode": 5, "ModeNum": 5, "Rsn": 1},
        {"TimeUS": 1_000_000, "Mode": 2, "ModeNum": 2, "Rsn": 2},
    ]
    assert FirmwareVerdictsCheck().run(make_flight_log({"MODE": modes})) == []


def test_plane_gcs_failsafe_off_is_its_end_not_a_failsafe():
    def run(*texts):
        msgs = _msgs(*((40 + i, t) for i, t in enumerate(texts)))
        return FirmwareVerdictsCheck().run(make_flight_log({"MSG": msgs}, vehicle_kind="plane"))

    assert run("GCS Failsafe Off") == []
    (f,) = run("GCS Failsafe On: RTL", "GCS Failsafe Off")
    assert f.evidence.samples["occurrences"] == 1


def test_announced_failsafes_are_verdicts_and_cleared_lines_are_not():
    log = make_flight_log(
        {
            "MSG": _msgs(
                (0, "boot"),
                (40, "Radio Failsafe - Returning to Launch"),
                (45, "Radio Failsafe Cleared"),
                (60, "Battery Failsafe"),
                (70, "GCS Failsafe Cleared"),
            )
        }
    )
    found = {f.title: f for f in FirmwareVerdictsCheck().run(log)}
    assert set(found) == {"Firmware triggered a radio failsafe", "Firmware triggered a battery failsafe"}
    radio = found["Firmware triggered a radio failsafe"]
    assert radio.severity == Severity.CRITICAL and radio.evidence.samples["occurrences"] == 1


def test_quadplane_transition_failure_and_assists():
    # Messages as ArduPlane writes them (quadplane.cpp, VTOL_Assist.cpp); the texts are as
    # forum logs 140907_0, 142096_0 and 143882_0 carry them.
    log = make_flight_log(
        {
            "MSG": _msgs(
                (0, "ArduPlane V4.6.3"),
                (40, "Transition failed, exceeded time limit"),
                (55, "Alt assist 4.2m"),
                (60, "Angle assist r=45 p=-10"),
            ),
            "MODE": [
                {"TimeUS": 0, "Mode": 5, "ModeNum": 5, "Rsn": 1},
                {"TimeUS": 40_100_000, "Mode": 20, "ModeNum": 20, "Rsn": 23},
            ],
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    titles = {f.title: f.severity for f in FirmwareVerdictsCheck().run(log)}
    assert titles["QuadPlane transition to forward flight failed"] == Severity.CRITICAL
    assert titles["VTOL motors assisted: altitude too low"] == Severity.WARN
    assert titles["VTOL motors assisted: attitude error"] == Severity.WARN
    assert "Mode changed by failed VTOL transition" in titles


def test_vtol_thrust_loss_is_reported_by_the_firmware_check():
    # Plane 4.7 (quadplane.cpp thrust_loss_check), as forum logs 144992_0 and 145010_1 carry it.
    log = make_flight_log(
        {"MSG": _msgs((0, "ArduPlane V4.7.0"), (173, "Potential VTOL Thrust Loss (1)"))},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    f = [x for x in FirmwareVerdictsCheck().run(log) if "thrust loss" in x.title]
    assert [(x.title, x.severity) for x in f] == [("Firmware detected VTOL thrust loss", Severity.CRITICAL)]
    assert f[0].evidence.samples["motor"] == 1  # the suspect motor (index + 1)


def test_vtol_thrust_loss_whose_descent_stopped_is_a_warning():
    # Forum log 144992_0: 3.4 m/s down at full throttle, climbing again at 77% two seconds later.
    from ardupilot_mcp.checks.events import EventsCheck

    def severities(climb: float, thr: float) -> list[Severity]:
        log = make_flight_log(
            {
                "MSG": _msgs((0, "ArduPlane V4.7.0"), (173, "Potential VTOL Thrust Loss (1)")),
                "ERR": [{"TimeUS": 173_000_000, "Subsys": 25, "ECode": 1}],
                "QTUN": [
                    {"TimeUS": 172_000_000, "CRt": 1.0, "ThO": 0.5},  # before the message: not counted
                    {"TimeUS": 175_000_000, "CRt": climb, "ThO": thr},
                ],
            },
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
        )
        found = FirmwareVerdictsCheck().run(log) + EventsCheck().run(log)
        return [f.severity for f in found if "thrust loss" in f.title or "THRUST_LOSS" in f.title]

    assert severities(0.02, 0.77) == [Severity.WARN, Severity.WARN]
    assert severities(-1.0, 0.77) == [Severity.CRITICAL, Severity.CRITICAL]  # still sinking
    assert severities(0.0, 0.04) == [Severity.CRITICAL, Severity.CRITICAL]  # a wreck, still armed
    assert severities(0.5, 1.0) == [Severity.CRITICAL, Severity.CRITICAL]  # no throttle to spare


def test_radio_failsafe_that_continued_the_mission_is_a_warning_with_an_rc_recommendation():
    log = make_flight_log(
        {
            "MSG": [{"TimeUS": 5_000_000, "Message": "Radio Failsafe - Continuing Auto"}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
    )
    f = [x for x in FirmwareVerdictsCheck().run(log) if "Radio" in x.title]
    assert [(x.severity, x.title) for x in f] == [(Severity.WARN, "Radio failsafe: the mission continued")]
    assert f[0].recommendation.startswith("Check the RC link")


def test_every_firmware_verdict_gets_a_recommendation_for_its_own_subject():
    from ardupilot_mcp.checks.firmware import VERDICTS, _recommendation

    for v in VERDICTS:
        rec = _recommendation(v, make_flight_log({}))
        if rec.startswith("Check the sensors"):
            # Only estimator verdicts point at the sensors behind the estimate.
            assert any(k in v.title for k in ("EKF", "GPS", "dead reckoning")), v.title


def test_a_battery_failsafe_at_the_low_level_is_a_warning():
    # Benchmark logs 143837 and 145352: "Battery 1 is low" then the failsafe; the pack ran down.
    low = _msgs((59.9, "Battery 1 is low 21.34V used 1682 mAh"), (60, "Battery Failsafe"))
    f = [x for x in FirmwareVerdictsCheck().run(make_flight_log({"MSG": low})) if "battery" in x.title]
    assert [x.severity for x in f] == [Severity.WARN]
    # Benchmark log 140954: the low failsafe, then the critical one; the finding stays critical.
    both = low + _msgs((119.9, "Battery 1 is critical 22.66V used 5982 mAh"), (120, "Battery Failsafe"))
    f = [x for x in FirmwareVerdictsCheck().run(make_flight_log({"MSG": both})) if "battery" in x.title]
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_a_critical_level_reached_on_a_healthy_pack_is_a_warning():
    # Forum log 144295: "critical" at 15.10 V on a 4S pack, 3.8 V per cell.
    msgs = _msgs((30.9, "Battery 1 is critical 15.10V used 104 mAh"), (30.9, "Battery Failsafe"))
    bat = [{"TimeUS": 0, "Volt": 15.9}, {"TimeUS": 30_900_000, "Volt": 15.1}]
    no_action = {"BATT_FS_CRT_ACT": 0.0}
    for params, severity in (
        (no_action, Severity.WARN),
        (no_action | {"BATT_CRT_MAH": 100.0}, Severity.CRITICAL),
        ({"BATT_FS_CRT_ACT": 1.0}, Severity.CRITICAL),  # it landed a good pack: that ended the flight
    ):
        log = make_flight_log({"MSG": msgs, "BAT": bat}, params=params)
        f = [x for x in FirmwareVerdictsCheck().run(log) if "battery failsafe" in x.title]
        assert [x.severity for x in f] == [severity]


def test_a_battery_failsafe_the_pilot_overrode_and_flew_on_is_a_warning():
    # Benchmark log 140954_0: RTL by the battery failsafe, Loiter by the pilot 4.7 s later, then 599 s more.
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 700_000_000, "Id": 11}]
    modes = [
        {"TimeUS": 566_000_000, "Mode": 6, "ModeNum": 6, "Rsn": 4},
        {"TimeUS": 571_000_000, "Mode": 5, "ModeNum": 5, "Rsn": 1},
    ]
    found = [
        f
        for f in FirmwareVerdictsCheck().run(make_flight_log({"EV": ev, "MODE": modes}))
        if "overridden" in f.title
    ]
    assert [f.evidence.samples["flew_on_s"] for f in found] == [129.0]
    # Disarmed soon after the switch (landed): not an override that flew on.
    ev[1]["TimeUS"] = 580_000_000
    assert not [
        f
        for f in FirmwareVerdictsCheck().run(make_flight_log({"EV": ev, "MODE": modes}))
        if "overridden" in f.title
    ]


def _ekf_variance_after_disarm(landed: bool):
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 5_000_000, "Id": 28}]
    if landed:
        ev.append({"TimeUS": 95_000_000, "Id": 18})
    ev.append({"TimeUS": 100_000_000, "Id": 11})
    arm = [{"TimeUS": 0, "ArmState": 1, "Method": 2}, {"TimeUS": 100_000_000, "ArmState": 0, "Method": 2}]
    msg = _msgs((0, "boot"), (101, "EKF variance"))
    return make_flight_log({"EV": ev, "ARM": arm, "MSG": msg}, vehicle_kind="copter")


def test_ekf_variance_on_the_ground_after_a_landing_disarm_is_not_reported():
    # Forum 138886_0 and 145352_0: EKF3 stops aiding at disarm and reports variance a second later.
    assert FirmwareVerdictsCheck().run(_ekf_variance_after_disarm(landed=True)) == []


def test_ekf_variance_after_a_disarm_in_flight_is_reported():
    # Forum 141707_0: disarmed in the air, the vehicle was still falling.
    (f,) = FirmwareVerdictsCheck().run(_ekf_variance_after_disarm(landed=False))
    assert f.title == "Firmware reported EKF variance"


@pytest.mark.parametrize(("takeoff_s", "severity"), [(3.0, Severity.INFO), (1.5, Severity.WARN)])
def test_ekf_variance_that_clears_before_the_takeoff_is_a_note(takeoff_s, severity):
    # Forum logs 13356_0 and 13607_0: reported 0.9 s after arming, cleared before the craft left the ground.
    ev = [
        {"TimeUS": 0, "Id": 10},
        {"TimeUS": int(takeoff_s * 1e6), "Id": 28},
        {"TimeUS": 100_000_000, "Id": 11},
    ]
    err = [
        {"TimeUS": 900_000, "Subsys": 16, "ECode": 2},
        {"TimeUS": 2_200_000, "Subsys": 16, "ECode": 0},
    ]
    log = make_flight_log({"EV": ev, "ERR": err, "MSG": _msgs((0.9, "EKF variance"))}, vehicle_kind="copter")
    (f,) = FirmwareVerdictsCheck().run(log)
    assert f.severity == severity
    (error,) = [x for x in EventsCheck().run(log) if x.title.startswith("Error")]
    assert (error.severity == Severity.INFO) is (severity == Severity.INFO)
    assert (build_timeline(log, []).onset_s is None) is (severity == Severity.INFO)


def test_ekf_variance_after_the_flight_does_not_say_that_it_stood_on_the_ground():
    # Forum log 141707_0: disarmed in the air at 11 m, the variance came once it had fallen.
    def run(sank):
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}, {"TimeUS": 20_000_000, "Id": 11}]
        err = [{"TimeUS": 21_000_000, "Subsys": s, "ECode": 1 + s % 2} for s in (16, 17)]
        err += [{"TimeUS": 23_000_000, "Subsys": s, "ECode": 0} for s in (16, 17)]
        alt = [11.0 if i < 200 else 11.0 - sank * min(i - 200, 40) / 40 for i in range(300)]
        msgs = {
            "EV": ev,
            "ERR": err,
            "MSG": _msgs((21.0, "EKF variance")),
            "BARO": build_series(0.0, 10.0, Alt=alt),
        }
        (f,) = FirmwareVerdictsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
        return f

    f = run(sank=1.0)
    assert (
        f.severity == Severity.INFO
        and "once the flight was over" in f.explanation
        and "stood" not in f.explanation
    )
    assert "once the flight" not in run(sank=60.0).explanation  # it still falls


def test_vibration_compensation_without_vibration_names_the_changed_altitude_gains():
    # Forum log 145303_0: PSC_JERK_Z 30 instead of 5, VibeZ under 7 m/s^2.
    def run(vibe_z):
        parm = [
            {"TimeUS": 1, "Name": "PSC_JERK_Z", "Value": 30.0, "Default": 5.0},
            {"TimeUS": 2, "Name": "PSC_POSZ_P", "Value": 1.0, "Default": 1.0},
        ]
        vibe = build_series(
            0.0, 10.0, VibeX=[5.0] * 100, VibeY=[5.0] * 100, VibeZ=[vibe_z] * 100, Clip=[0.0] * 100
        )
        msgs = {"MSG": _msgs((8.0, "Vibration compensation ON")), "VIBE": vibe, "PARM": parm}
        log = make_flight_log(msgs, params={r["Name"]: r["Value"] for r in parm}, vehicle_kind="copter")
        (f,) = [x for x in FirmwareVerdictsCheck().run(log) if "vibration compensation" in x.title]
        return f

    quiet = run(6.0)
    assert "PSC_JERK_Z 30 (default 5)." in quiet.explanation and "PSC_POSZ_P" not in quiet.explanation
    assert "PSC_*" in quiet.recommendation and "props" not in quiet.recommendation
    assert "props" in run(60.0).recommendation


def test_an_altitude_assist_on_a_planned_approach_is_a_note():
    # Forum log 103142_0: Q_ASSIST_ALT 70, the demanded altitude falling through it on the way home.
    def severity(asked):
        msgs = {
            "MSG": [{"TimeUS": 10_000_000, "Message": "Alt assist 69.0m"}],
            "TECS": build_series(0.0, 10.0, h=[69.0] * 200, hdem=[asked] * 200),
        }
        log = make_flight_log(msgs, params={"Q_ENABLE": 1.0, "Q_ASSIST_ALT": 70.0}, vehicle_kind="plane")
        (f,) = [f for f in FirmwareVerdictsCheck().run(log) if f.title.startswith("VTOL motors assisted")]
        return f.severity

    assert severity(65.0) == Severity.INFO and severity(100.0) == Severity.WARN


def test_the_advice_names_the_parameters_this_firmware_has():
    def text(msg, kind, **params):
        log = make_flight_log({"MSG": _msgs((0, "boot"), (50, msg))}, params=params, vehicle_kind=kind)
        (f,) = FirmwareVerdictsCheck().run(log)
        return f.explanation + f.recommendation

    plane = text("GCS Failsafe On: RTL", "plane")  # 143696_0
    assert "FS_GCS_ENABL," in plane and "FS_LONG_TIMEOUT" in plane
    assert "FS_GCS_ENABLE" not in plane and "FS_GCS_TIMEOUT" not in plane
    copter = text("GCS Failsafe - RTL", "copter")
    assert "FS_GCS_ENABLE" in copter and "FS_GCS_TIMEOUT" in copter and "FS_LONG" not in copter
    new, old = (
        text("Transition failed, exceeded time limit", "plane", **{n: 12.0})
        for n in ("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    )
    assert "AIRSPEED_MIN" in new and "ARSPD_FBW_MIN" not in new
    assert "ARSPD_FBW_MIN" in old and "AIRSPEED_MIN" not in old


def test_a_glitch_message_on_the_bench_is_not_a_verdict_on_the_flight():
    def titles(t_us):
        msgs = {
            "MSG": [{"TimeUS": t_us, "Message": "GPS Glitch or Compass error"}],
            "EV": [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 9_000_000, "Id": 11}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [f.title for f in FirmwareVerdictsCheck().run(log)]

    assert titles(5_000_000) == ["Firmware reported a GPS glitch or compass error"]
    assert titles(12_000_000) == []  # forum log 135798_1: 2.8 s after the disarm


@pytest.mark.parametrize("source", ["MSG", "ERR"])
def test_a_gps_glitch_with_a_receiver_that_rates_itself_good_is_the_ekf_disagreeing(source):
    # Forum log 27480_0: SAcc under 0.7 m/s; calcGpsGoodForFlight takes the receiver's word at 1.5 m/s or the EKF's test ratios.
    def text(accuracy):
        records = {
            "MSG": {"TimeUS": 40_000_000, "Message": "GPS Glitch or Compass error"},
            "ERR": {"TimeUS": 40_000_000, "Subsys": 11, "ECode": 2},
        }
        msgs = {
            source: [records[source]],
            "EV": [{"TimeUS": 1_000_000, "Id": 10}],
            "GPA": build_series(0.0, 5.0, SAcc=accuracy),
        }
        log = make_flight_log(msgs, vehicle_kind="copter")
        check = FirmwareVerdictsCheck() if source == "MSG" else EventsCheck()
        (f,) = [f for f in check.run(log) if "GPS" in f.title]
        return f.explanation

    assert "it was the EKF that disagreed" in text([0.7] * 200)
    assert "disagreed" not in text([0.7] * 150 + [3.0] * 50)  # the receiver doubted itself
    assert "disagreed" not in text([0.0] * 200)  # it gives no accuracy


def test_a_transition_that_starts_over_again_and_again_has_a_jumping_airspeed():
    def found(times, high=9.2):
        lines = [
            line
            for i in range(times)
            for line in (
                (20 + 0.02 * i, "Transition started airspeed 2.6"),
                (20.01 + 0.02 * i, f"Transition airspeed reached {high}"),
                (20.01 + 0.02 * i, "Transition done"),
            )
        ]
        return FirmwareVerdictsCheck().run(
            make_flight_log({"MSG": _msgs((0, "boot"), *lines, (900, "Transition started airspeed 2.6"))})
        )

    (f,) = found(40)  # gh25290_1
    assert f.severity == Severity.WARN and f.evidence.samples == {"starts": 40, "low_ms": 2.6, "high_ms": 9.2}
    assert f.evidence.time_end_s < 30  # not the ordinary start a quarter of an hour later
    assert not found(6)  # gusts around the minimum airspeed
    assert not found(40, high=2.8)  # a speed that hovers about the threshold


def test_a_failsafe_mode_on_the_ground_or_repeated_at_the_head_of_a_log_is_no_event():
    def found(at, first=1):
        modes = [
            {"TimeUS": int(0.03e6), "Mode": 0, "ModeNum": 0, "Rsn": first},
            {"TimeUS": int(at * 1e6), "Mode": 6, "ModeNum": 6, "Rsn": 3},
        ]
        ev = [{"TimeUS": int(20e6), "Id": 10}, {"TimeUS": int(90e6), "Id": 11}]
        log = make_flight_log({"MODE": modes, "EV": ev}, vehicle_kind="copter")
        return [f for f in FirmwareVerdictsCheck().run(log) if f.title == "Mode changed by radio failsafe"]

    assert found(50)[0].severity == Severity.WARN
    (ground,) = found(5)  # 146414_0: the transmitter was still off
    assert ground.severity == Severity.INFO and "disarmed each time" in ground.explanation
    assert found(50, first=3)[0].evidence.samples["occurrences"] == 1  # 71030_0


def test_a_radio_failsafe_that_took_no_action_is_a_warning():
    from ardupilot_mcp.checks.events import EventsCheck

    # Forum log 70970_0: the link dropped while the copter was landing already (ArduCopter/events.cpp, "Continuing Landing").
    for text in (
        "Radio Failsafe - Continuing Landing",
        "Radio + Battery Failsafe - Continuing Landing",
        "Radio Failsafe - Continuing Guided Mode",
    ):
        msgs = {"MSG": _msgs((40, text)), "ERR": [{"TimeUS": 40_000_000, "Subsys": 5, "ECode": 1}]}
        (f,) = FirmwareVerdictsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
        assert (f.severity, f.title) == (Severity.WARN, "Radio failsafe: no action taken")
        (err,) = EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
        assert err.severity == Severity.WARN
    msgs = {**msgs, "MSG": _msgs((40, "Radio Failsafe - Returning to Launch"))}
    (err,) = EventsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
    assert err.severity == Severity.CRITICAL


def test_a_terrain_failsafe_names_the_rangefinder_that_saw_no_ground():
    # Forum log 47549_0: no valid distance above 15 m, while the terrain database had the height all along.
    def told(status, last_s=5.0, **params):
        t = np.arange(0.0, 60.0, 0.1)
        stat = np.where(t >= 56.0 - last_s, status, 4.0)
        rfnd = build_series(
            0.0, 10.0, Dist1=np.where(stat == 4, 9.0, 0.01), Stat1=stat, Orient1=np.full(t.size, 25.0)
        )
        modes = [{"TimeUS": 0, "ModeNum": 3, "Rsn": 1}, {"TimeUS": 56_000_000, "ModeNum": 6, "Rsn": 11}]
        log = make_flight_log({"RFND": rfnd, "MODE": modes}, params=params, vehicle_kind="copter")
        (f,) = [x for x in FirmwareVerdictsCheck().run(log) if x.title == "Mode changed by terrain failsafe"]
        assert ("did not see the ground" in f.explanation) is ("terrain database" in f.recommendation)
        return "did not see the ground" in f.explanation

    assert told(2.0) and told(3.0)
    assert not told(4.0)  # the sensor saw the ground: the reason lies elsewhere
    assert not told(2.0, last_s=2.0)
    assert not told(2.0, WPNAV_RFND_USE=0.0)  # the terrain database gave the height
