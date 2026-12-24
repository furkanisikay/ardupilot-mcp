"""Tests for the Plane settings whose effect the flight shows (param_audit findings)."""

from __future__ import annotations

import math

from ardupilot_mcp.checks.param_audit import ParamAuditCheck
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, make_flight_log

FBWA, AUTOTUNE, AUTO, RTL, LOITER, QLOITER = 5, 8, 10, 11, 12, 19


def _found(messages, params, mode, title, version="ArduPlane V4.6.3"):
    n = max(len(v) for v in messages.values())
    log = make_flight_log(
        {
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n, Armed=[1] * n),
            "ARM": [{"TimeUS": 0, "ArmState": 1}],
            **messages,
        },
        params=params,
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        firmware_version=version,
    )
    return [f for f in ParamAuditCheck().run(log) if title in f.title]


def _assisted(aspd, throttle, mode=AUTO, **params):
    n = len(aspd)
    messages = {
        "CTUN": build_series(0.0, 10.0, As=aspd),
        "GPS": build_series(0.0, 10.0, Spd=aspd),
        "QTUN": build_series(0.0, 10.0, ThO=throttle if isinstance(throttle, list) else [throttle] * n),
    }
    p = {"Q_ENABLE": 1.0, "Q_ASSIST_SPEED": 14.0, "AIRSPEED_MIN": 12.0, **params}
    return _found(messages, p, mode, "Q_ASSIST_SPEED above")


def test_assist_speed_above_the_speed_flown():
    [f] = _assisted([12.5] * 600, 0.3)  # 103296_1: helped for the whole flight
    assert f.severity == Severity.WARN and "the lift motors kept helping" in f.title
    assert f.evidence.samples["longest_assist_s"] > 55
    [f] = _assisted([14.0] * 300, 0.3, Q_ASSIST_SPEED=18.0, AIRSPEED_MIN=21.0)  # 94698_0: slow for 25 s
    assert f.severity == Severity.WARN


def test_assist_speed_only_a_note_or_nothing_without_the_effect():
    [f] = _assisted([18.0] * 600, 0.0)  # above AIRSPEED_MIN, but the plane was faster
    assert f.severity == Severity.INFO
    [f] = _assisted([12.5] * 600, 0.3, mode=QLOITER)  # a hover in wind
    assert f.severity == Severity.INFO
    low = {"Q_ASSIST_SPEED": 9.0}
    assert _assisted([8.0] * 100 + [16.0] * 500, [0.3] * 100 + [0.0] * 500, **low) == []  # one transition
    assert _assisted([12.5] * 600, 0.3, Q_TAILSIT_ENABLE=1.0) == []


def test_assist_speed_advice_fits_the_values():
    [f] = _assisted([14.0] * 300, 0.3, Q_ASSIST_SPEED=18.0, AIRSPEED_MIN=21.0)
    assert "already lies 3 m/s below" in f.recommendation and "Set Q_ASSIST_SPEED" not in f.recommendation
    [f] = _assisted([12.5] * 600, 0.0, Q_ASSIST_SPEED=100.0, AIRSPEED_MIN=5.0)  # 114819_0
    assert "never 0" in f.recommendation


def _landing(speeds, decel, start=None, status=None, version="ArduPlane V4.2.3"):
    """QPOS and GPS of a landing approach flown at ``speeds`` (10 Hz) that starts to brake where Q_TRANS_DECEL says."""
    pos, dist = -(start or speeds[0] ** 2 / (2 * decel)), []
    for v in speeds:
        dist.append(abs(pos))
        pos += v * 0.1
    n = len(speeds)
    messages = {
        "QPOS": build_series(0.0, 10.0, State=[3] * n, Dist=dist),
        "GPS": build_series(0.0, 10.0, Spd=speeds, Status=status or [3] * n),
    }
    params = {"Q_ENABLE": 1.0, "Q_TRANS_DECEL": decel}
    return _found(messages, params, AUTO, "Overshot the VTOL landing point", version)


def test_overshoot_of_the_vtol_landing_point():
    late = [max(18.0 - 0.12 * i, 0.0) for i in range(200)]  # brakes at 1.2 m/s/s
    [f] = _landing(late, 3.0)
    assert f.severity == Severity.WARN
    assert abs(f.evidence.samples["measured_decel"] - 1.2) < 0.1
    assert "about 1.2 m/s/s" in f.recommendation
    assert _landing(late, 1.0) == []  # it braked harder than set: something else carried it past
    good = [max(18.0 - 0.25 * i, 1.0) for i in range(100)]  # at walking pace over the point
    assert _landing(good, 2.5) == []


def test_overshoot_not_blamed_on_the_setting():
    late = [max(18.0 - 0.12 * i, 0.0) for i in range(200)]
    assert _landing(late, 3.0, start=30.0) == []  # the landing mode came on too close for any setting
    assert (
        _landing(late, 1.3, start=400.0) == []
    )  # and here it did not start to brake at the point's distance
    [f] = _landing(late, 3.0, start=18.0**2 / 6 + 36.0, version="ArduPlane V4.6.3")  # 2 s earlier from 4.3 on
    assert "plus 2 s of flight" in f.explanation
    lost = [3] * 60 + [0] * 140  # 107723_3: the GPS went during the overshoot
    assert _landing(late, 3.0)[0].evidence.samples["overshoot_m"] > 60
    [f] = _landing(late, 3.0, status=lost)
    assert f.evidence.samples["overshoot_m"] < 60


def _turn(demand, aspd, params, seconds=30, version="ArduPlane V4.6.3", title="Stall prevention", roll=None):
    n = seconds * 10
    messages = {
        "ATT": build_series(0.0, 10.0, DesRoll=[demand] * n, Roll=[demand if roll is None else roll] * n),
        "CTUN": build_series(0.0, 10.0, As=[aspd] * n),
    }
    p = {"STALL_PREVENTION": 1.0, "AIRSPEED_MIN": 15.0, "ROLL_LIMIT_DEG": 45.0, **params}
    return _found(messages, p, FBWA, title, version)


def test_stall_prevention_limits_the_bank():
    [f] = _turn(25.0, 14.0, {})  # 28875_1: below the minimum, 25 of 45 deg
    assert f.severity == Severity.WARN and "sensor first" not in f.explanation
    faster = math.degrees(math.acos((15.0 / 17.0) ** 2))
    assert _turn(-faster, 17.0, {})  # above it: the bank whose load factor the wing can carry
    [f] = _turn(25.0, 2.6, {})
    assert "sensor first" in f.explanation and "lower AIRSPEED_MIN" not in f.recommendation


def test_stall_prevention_not_blamed():
    assert _turn(25.0, 14.0, {}, seconds=15) == []  # a normal slow turn
    assert _turn(-25.0, 14.0, {}, roll=0.6) == []  # 56689_0: it never reached the bank it was allowed
    assert _turn(25.0, 25.0, {}) == []  # a gentle turn with speed to spare
    assert _turn(25.0, 14.0, {"ROLL_LIMIT_DEG": 25.0}) == []  # the roll limit is the same
    assert _turn(25.0, 14.0, {"STALL_PREVENTION": 0.0}) == []
    stall = {"AIRSPEED_STALL": 10.0}
    assert _turn(25.0, 14.0, stall, version="ArduPlane V4.7.0") == []  # 4.7 reckons from the stall speed
    assert _turn(25.0, 14.0, stall)


def test_roll_limit_in_the_wrong_unit():
    old = {"ROLL_LIMIT_DEG": None, "STALL_PREVENTION": 0.0}

    def found(demand, **params):
        p = {k: v for k, v in {**old, **params}.items() if v is not None}
        n = 300
        messages = {"ATT": build_series(0.0, 10.0, DesRoll=[demand] * n, Roll=[demand] * n)}
        return _found(messages, p, FBWA, "Roll limit of", "ArduPlane V3.7.1")

    [f] = found(0.35, LIM_ROLL_CD=35.0)  # 18167_0
    assert f.severity == Severity.CRITICAL and "35 deg is 3500" in f.recommendation
    assert found(0.0, LIM_ROLL_CD=35.0) == []  # nobody asked for a turn
    assert found(35.0, LIM_ROLL_CD=3500.0) == []
    assert found(35.0, ROLL_LIMIT_DEG=35.0) == []


def _autotune(axes, **params):
    records = sorted(
        (r for a in axes for r in build_series(1.0, 10.0, Axis=[a] * 300, State=[1] * 300)),
        key=lambda r: r["TimeUS"],
    )
    p = {"YAW_RATE_ENABLE": 1.0, "ACRO_YAW_RATE": 0.0, **params}
    return _found({"ATRP": records}, p, AUTOTUNE, "Yaw autotune never started")


def test_yaw_autotune_needs_a_yaw_rate():
    [f] = _autotune([0, 1])  # 138468_0
    assert f.severity == Severity.WARN
    assert _autotune([0, 1, 2]) == []
    assert _autotune([0, 1], YAW_RATE_ENABLE=0.0) == []  # no yaw rate controller to tune
    assert _autotune([0, 1], ACRO_YAW_RATE=90.0) == []
    assert _autotune([0, 1], AUTOTUNE_AXES=3.0) == []  # yaw left out on purpose


def _circle(mode, seconds=30, demand=30.0, roll=None, **params):
    n = seconds * 10
    messages = {
        "ATT": build_series(0.0, 10.0, DesRoll=[demand] * n, Roll=[demand if roll is None else roll] * n),
        "GPS": build_series(0.0, 10.0, Spd=[18.0] * n),
    }
    p = {"LIM_ROLL_CD": 3000.0, "WP_LOITER_RAD": 15.0, "RTL_RADIUS": 0.0, **params}
    return _found(messages, p, mode, "tighter than the roll limit allows")


def test_loiter_radius_tighter_than_the_roll_limit_allows():
    [f] = _circle(LOITER)  # 104226_0: 18 m/s at 30 deg is a 57 m circle
    assert f.severity == Severity.WARN and f.title.startswith("WP_LOITER_RAD")
    assert f.evidence.samples["tightest_radius_m"] == 57.2
    assert _circle(RTL, RTL_RADIUS=20.0)[0].title.startswith("RTL_RADIUS")
    assert _circle(LOITER, WP_LOITER_RAD=80.0) == []  # wide enough: something else holds the bank
    assert _circle(LOITER, seconds=15) == []  # turning onto the circle
    assert _circle(LOITER, demand=22.0) == []
    assert _circle(LOITER, roll=1.0) == []  # it does not bank: another fault
    assert _circle(FBWA) == []  # the pilot's own turn


def _tilt(yaw_out, version="ArduPlane V4.6.3", **params):
    p = {
        "Q_ENABLE": 1.0,
        "Q_TILT_ENABLE": 1.0,
        "Q_TILT_MASK": 5.0,
        "Q_TILT_TYPE": 2.0,
        "Q_TILT_YAW_ANGLE": 0.0,
        **params,
    }
    rate = {"RATE": build_series(0.0, 10.0, YOut=yaw_out)}
    return _found(rate, p, QLOITER, "Tilt-rotor without yaw control", version)


def test_vectored_tilt_without_a_yaw_angle():
    [f] = _tilt([1.0] * 100 + [0.2] * 500)  # 141417_0
    assert f.severity == Severity.WARN
    assert _tilt([0.1] * 600)[0].severity == Severity.INFO  # not seen to matter
    assert _tilt([1.0] * 600, Q_TILT_YAW_ANGLE=12.0) == []
    assert _tilt([1.0] * 600, Q_TILT_TYPE=0.0) == []  # yaws with the motor speeds
    assert _tilt([1.0] * 600, "ArduPlane V4.0.9") == []  # there the motor speeds yaw it as well


def _auto_sticks(mode=AUTO, title="", check="param_audit", reason=1, seconds=30, **values):
    """A plane in a mode that steers itself, with constant stick pulses (roll, pitch, throttle) and settings."""
    from ardupilot_mcp.checks.calibration import CalibrationCheck

    n = seconds * 10
    roll, pitch, throttle = (
        values.pop(k, v) for k, v in (("roll", 1500.0), ("pitch", 1500.0), ("throttle", 1100.0))
    )
    log = make_flight_log(
        {
            "MODE": [{"TimeUS": 0, "ModeNum": mode, "Rsn": reason}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n, Armed=[1] * n),
            "ARM": [{"TimeUS": 0, "ArmState": 1}],
            "GPS": build_series(0.0, 10.0, Spd=[18.0] * n),
            "RCIN": build_series(
                0.0, 10.0, C1=[roll] * n, C2=[pitch] * n, C3=[throttle] * n, C4=[1500.0] * n
            ),
        },
        params={
            **{
                f"RC{c}_{k}": v
                for c in (1, 2, 3, 4)
                for k, v in (("MIN", 1000.0), ("MAX", 2000.0), ("TRIM", 1500.0))
            },
            "STICK_MIXING": 1.0,
            "THROTTLE_NUDGE": 1.0,
            "ROLL_LIMIT_DEG": 45.0,
            "PTCH_LIM_MAX_DEG": 20.0,
            "PTCH_LIM_MIN_DEG": -25.0,
            "AIRSPEED_CRUISE": 15.0,
            "AIRSPEED_MAX": 25.0,
            "ARSPD_USE": 1.0,
            **values,
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        firmware_version="ArduPlane V4.6.3",
    )
    run = CalibrationCheck() if check == "calibration" else ParamAuditCheck()
    return [f for f in run.run(log) if title in f.title]


def test_a_stick_off_its_trim_steers_the_automatic_modes():
    held = {"title": "Stick off its trim steered", "check": "calibration"}
    [f] = _auto_sticks(pitch=1300.0, **held)  # 68946_1: a stick 200 us off, too far for a rest off its centre
    assert f.severity == Severity.WARN and "(pitch)" in f.title
    assert f.evidence.samples["pitch_auto_input"] == -0.36  # (1470 - 1300) / (1470 - 1000)
    assert f.evidence.samples["pitch_auto_deg"] == -9.0
    [f] = _auto_sticks(roll=1900.0, RC1_REVERSED=1.0, **held)
    assert (
        f.evidence.samples["roll_auto_deg"] < -45
    )  # beyond half its travel a stick counts for up to twice the limit


def test_a_stick_that_does_not_act_is_not_blamed():
    held = {"pitch": 1300.0, "title": "Stick off its trim steered", "check": "calibration"}
    assert _auto_sticks(STICK_MIXING=0.0, **held) == []
    assert _auto_sticks(mode=FBWA, **held) == []  # there the stick is the command
    assert _auto_sticks(throttle=900.0, **held) == []  # below THR_FS_VALUE: the radio link is lost
    assert _auto_sticks(reason=10, **held) == []  # the fence brings the plane back and takes no stick
    assert _auto_sticks(seconds=8, **held) == []
    assert _auto_sticks(title=held["title"], check="calibration", pitch=1440.0) == []


def test_a_throttle_stick_above_the_middle_speeds_the_automatic_flight_up():
    [f] = _auto_sticks(throttle=1800.0, title="THROTTLE_NUDGE")
    assert f.severity == Severity.INFO
    assert f.evidence.samples["added_airspeed_ms"] == 5.9  # (2 x (1800 - 1030) / 970 - 1) x 10 m/s
    [f] = _auto_sticks(throttle=1800.0, title="THROTTLE_NUDGE", ARSPD_USE=0.0, TRIM_THROTTLE=45.0)
    assert f.evidence.samples["added_throttle_points"] == 32.3
    assert _auto_sticks(throttle=1500.0, title="THROTTLE_NUDGE") == []
    assert _auto_sticks(throttle=1800.0, title="THROTTLE_NUDGE", THROTTLE_NUDGE=0.0) == []


def _power_limited(aspd=6.0, throttle=25.0, amps=40.0, mode=7, **params):
    n = 300
    messages = {
        "CTUN": build_series(0.0, 10.0, As=[aspd] * n, ThO=[throttle] * n),
        "BAT": build_series(0.0, 10.0, Volt=[24.0] * n, Curr=[amps] * n),
    }
    p = {"BATT_WATT_MAX": 750.0, "AIRSPEED_MIN": 17.0, "THR_MAX": 90.0, **params}
    return _found(messages, p, mode, "Battery power limit")


def test_the_battery_power_limit_holds_the_throttle():
    [f] = _power_limited()  # 144054_0: 960 W in the transition, the pusher at 25%
    assert f.severity == Severity.WARN and f.evidence.samples["battery_w"] == 960
    assert _power_limited(BATT_WATT_MAX=0.0) == []
    assert _power_limited(amps=20.0) == []  # under the limit: something else holds the throttle
    assert _power_limited(throttle=88.0) == []  # it had its throttle
    assert _power_limited(aspd=20.0) == []  # fast enough
    assert _power_limited(mode=QLOITER) == []  # a hover needs no forward throttle
    assert _power_limited(mode=FBWA) == []  # the pilot's stick sets it
    assert _power_limited(mode=AUTO, Q_ENABLE=1.0) == []  # may hover at a VTOL waypoint
    assert len(_power_limited(mode=AUTO, Q_ENABLE=0.0)) == 1


def _launch(rise_s=0.2, mode=AUTO, function=73, version="ArduPlane V3.8.4", **params):
    ramp = [min(100.0, 100.0 * k / 10 / rise_s) for k in range(150)]
    rcou = build_series(0.0, 10.0, C5=[1000] * 50 + [1000 + 10 * v for v in ramp])
    p = {
        "SERVO5_FUNCTION": function,
        "SERVO5_MIN": 1000.0,
        "SERVO5_MAX": 2000.0,
        "THR_SLEWRATE": 100.0,
        "TKOFF_THR_SLEW": 33.0,
        **params,
    }
    return _found({"RCOU": rcou}, p, mode, "past its slew limit", version=version)


def test_a_twin_motor_output_that_ignores_the_slew_limit():
    [f] = _launch()  # 37840_0: 0 to 100% in 0.3 s
    assert f.severity == Severity.WARN and "3.9.6" in f.recommendation
    assert "3.9.6" not in _launch(version="ArduPlane V4.0.9")[0].explanation
    assert "3.9.6" not in _launch(function=70)[0].explanation


def test_a_throttle_within_its_slew_limit_or_without_one():
    assert _launch(rise_s=1.0) == []  # 100% a second
    assert _launch(mode=FBWA) == []  # the pilot's stick
    assert _launch(THR_SLEWRATE=0.0) == []  # no limit
    assert _launch(TKOFF_THR_SLEW=-1.0) == []  # 35048_2, 89643_0
    assert _launch(function=33) == []  # a lift motor
    assert _launch(Q_ENABLE=1.0) == []  # may be a tailsitter that hovers


def _handover(aspd=22.0, before=74.0, after=0.0, stays_s=10, old=FBWA, **params):
    modes = [(0, old), (15, AUTO), (15 + stays_s, FBWA)]
    messages = {
        "MODE": [{"TimeUS": int(s * 1e6), "ModeNum": m} for s, m in modes],
        "CTUN": build_series(0.0, 10.0, As=[aspd] * 300, ThO=[before] * 150 + [after] * 150),
    }
    return _found(
        messages,
        {"TRIM_ARSPD_CM": 1800.0, "ARSPD_USE": 1.0, **params},
        FBWA,
        "Throttle closed on the switch to AUTO",
    )


def test_the_throttle_closes_on_a_plane_faster_than_its_cruise_airspeed():
    [f] = _handover()  # 64456_0
    assert f.severity == Severity.WARN and f.evidence.samples["cruise_ms"] == 18.0
    assert _handover(stays_s=14)[0].severity == Severity.INFO  # nobody took it back at once
    assert _handover(aspd=18.5) == []  # no faster than asked: not this setting
    assert _handover(after=30.0) == []
    assert _handover(before=10.0) == []  # it was gliding already
    assert _handover(ARSPD_USE=0.0) == []  # TECS has no airspeed to slow down for
    assert _handover(ARSPD_USE=0.0, TECS_SYNAIRSPEED=1.0)
    assert _handover(old=RTL) == []  # the autopilot had the throttle before too


def _stick_down(stick=1000.0, sink=0.0, mode=QLOITER, version="ArduPlane V4.7.3", **params):
    messages = {
        "RCIN": build_series(0.0, 10.0, C3=[stick] * 300),
        "QTUN": build_series(0.0, 10.0, DAlt=[50.0 - sink * k / 10 for k in range(300)]),
    }
    p = {
        "Q_ENABLE": 1.0,
        "Q_PILOT_SPD_DN": 0.7,
        "Q_PILOT_SPD_UP": 2.5,
        "RC3_MIN": 1000.0,
        "RC3_MAX": 2000.0,
        **params,
    }
    return _found(messages, p, mode, "Throttle stick down did not descend", version=version)


def test_a_pilot_descent_speed_under_one_is_cut_to_zero():
    [f] = _stick_down()  # gh35736_0
    assert f.severity == Severity.WARN and f.evidence.samples["Q_PILOT_SPD_DN"] == 0.7
    assert "Q_PILOT_SPD_UP" in _stick_down(Q_PILOT_SPD_DN=0.0, Q_PILOT_SPD_UP=0.5)[0].title
    assert _stick_down(sink=0.7) == []  # it came down: a release without the fault
    assert _stick_down(stick=1500.0) == []  # nobody asked for a descent
    assert _stick_down(Q_PILOT_SPD_DN=1.5) == []  # becomes 1 and still descends
    assert _stick_down(version="ArduPlane V4.6.3") == []
    assert _stick_down(mode=AUTO) == []
