"""Tests for the launch check (a plane thrown too steeply to fly)."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.launch import NOT_TAKEN_TITLE, LaunchCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log


def _launch(
    *,
    pitch: float = 70.0,
    back_down: bool = True,
    gps_before: float = 0.1,
    shake: bool = False,
    rolls_on: float = 0.0,
):
    """10 s armed in the hand, thrown at t=10 s; at its launch height again at 13 s or climbing away."""
    t = np.arange(0.0, 20.0, 0.1)
    acc = np.where((t >= 9.95) & (t < 10.2), 40.0, 5.0)
    if shake:
        acc[50] = 29.0
    since = t - 10.0
    arc = np.maximum(0.0, 9.0 - 4.0 * (since - 1.5) ** 2) if back_down else 4.0 * since
    alt = np.where(since > 0, arc, 0.0)
    pit = np.where(t < 10.0, pitch, pitch - 40.0)
    spd = np.where(t < 10.0, gps_before, np.where(back_down & (t > 13.2), rolls_on, 12.0))
    return make_flight_log(
        {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "IMU": build_series(0.0, 10.0, AccX=list(acc)),
            "BARO": build_series(0.0, 10.0, Alt=list(alt)),
            "ATT": build_series(0.0, 10.0, Pitch=list(pit)),
            "GPS": build_series(0.0, 10.0, Spd=list(spd)),
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def test_skipped_without_the_messages_and_on_other_vehicles():
    assert LaunchCheck().execute(make_flight_log({}, vehicle_kind="plane")).status == CheckStatus.SKIPPED
    assert LaunchCheck.vehicles == {"plane"}


def test_a_near_vertical_throw_that_fell_back_is_critical():
    # Forum logs 141884_0 (70 deg, down after 2.5 s) and 143223_0 (65 deg, down after 1.9 s).
    (f,) = LaunchCheck().run(_launch())
    assert f.severity == Severity.CRITICAL and "70 deg nose-up" in f.explanation
    assert f.evidence.samples["launch_acc_ms2"] == 40.0
    assert 10.0 <= f.evidence.time_start_s < 10.2 and 12.5 < f.evidence.time_end_s < 13.5


def test_a_shake_in_the_hand_is_not_the_throw():
    (f,) = LaunchCheck().run(_launch(shake=True))  # 141884_0 was shaken 6 s before the throw
    assert f.evidence.time_start_s > 9.0


def test_level_throws_and_steep_ones_that_flew_away_are_clean():
    assert LaunchCheck().run(_launch(pitch=20.0)) == []
    assert LaunchCheck().run(_launch(pitch=44.0)) == []
    assert LaunchCheck().run(_launch(back_down=False)) == []


def test_a_jolt_after_the_aircraft_was_moving_is_not_a_launch():
    assert LaunchCheck().run(_launch(gps_before=12.0)) == []


# -- too slow --------------------------------------------------------------------------


def _slow(
    *,
    top: float = 6.0,
    push: float = 40.0,
    flies_on: bool = False,
    amps=None,
    held: bool = True,
    mode: int = 13,
    fix: int = 3,
    params=None,
    sensor=None,
):
    """Carried at walking pace, launched at t=10 s to ``top`` m/s; it rolls over from 10.3 s and is down at 11.5 s."""
    t = np.arange(0.0, 20.0, 0.1)
    since = t - 10.0
    fly = (since >= 0) & (since < 1.5)
    roll = np.where(since >= 0.3, 90.0 if held else 0.0, 0.0)
    if not held:
        roll[(since >= 0.3) & (since < 0.5)] = 40.0  # one wobble of the hand
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
        "IMU": build_series(0.0, 10.0, AccX=list(np.where((since > -0.2) & (since < 0.5), push, 0.5))),
        "BARO": build_series(0.0, 10.0, Alt=list(np.where(fly, 2.0, 0.0))),
        "ATT": build_series(
            0.0, 10.0, Roll=list(roll), DesRoll=[0.0] * t.size, Pitch=[5.0] * t.size, DesPitch=[5.0] * t.size
        ),
        "GPS": build_series(
            0.0,
            10.0,
            Spd=list(np.where(fly | (flies_on & (since > 0)), top, 1.0)),
            GCrs=[0.0] * t.size,
            Status=[fix] * t.size,
        ),
    }
    if amps is not None:
        msgs["BAT"] = build_series(0.0, 10.0, Curr=list(np.where(t < 5, 40.0, amps)))
        msgs["CTUN"] = build_series(0.0, 10.0, ThO=[100.0] * t.size)
    if sensor is not None:
        msgs["ARSP"] = build_series(0.0, 10.0, Airspeed=list(np.where(fly, sensor, 0.0)))
    return LaunchCheck().run(
        make_flight_log(
            msgs,
            params={"ARSPD_FBW_MIN": 9.0, **(params or {})},
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
        )
    )


SENSOR = {"ARSPD_TYPE": 1, "ARSPD_USE": 1}


def test_a_plane_that_dipped_to_its_launch_height_and_flew_on_is_clean():
    assert _slow(flies_on=True, params=SENSOR, sensor=6.0) == []
    assert LaunchCheck().run(_launch(rolls_on=12.0)) == []


def test_a_launch_judged_by_ground_speed_alone_is_a_warning():
    [f] = _slow()
    assert f.severity == Severity.WARN and "in wind this launch may have been fast enough" in f.explanation


def test_a_launch_without_motor_power_names_the_motor_first():
    [f] = _slow(amps=0.3)
    assert "The motor did not run" in f.explanation and f.recommendation.startswith(
        "Find out first why the motor"
    )
    assert "did not run" not in _slow(amps=30.0)[0].explanation


def test_a_launch_that_never_reached_the_minimum_airspeed_is_critical():
    [f] = _slow(params=SENSOR, sensor=6.0)  # forum logs 68125_0 (5.9 of 9 m/s) and 102892_0 (8.5 of 9 m/s)
    assert f.severity == Severity.CRITICAL and f.title == "Launched too slowly to fly"
    assert f.evidence.samples["fastest_mps"] == 6.0 and 9.9 < f.evidence.time_start_s < 10.2
    assert f.evidence.samples["on_ground_until_s"] > 19


def test_launches_that_flew_or_were_none_are_not_slow():
    assert _slow(top=11.0) == []
    assert _slow(push=6.0) == []  # a take-off roll
    assert len(_slow(push=20.0)) == 1  # a gentle throw
    assert _slow(held=False) == []  # 122289_0 wobbled as it left the hand and flew away
    assert _slow(mode=0) == []  # MANUAL has no demanded attitude
    assert _slow(fix=1) == []  # no speed without a fix
    assert _slow(params={"Q_ENABLE": 1}) == [] and _slow(params={"ARSPD_FBW_MIN": 0.0}) == []


def test_a_launch_into_the_wind_is_judged_by_the_airspeed_sensor():
    sensor = {"ARSPD_TYPE": 1, "ARSPD_USE": 1}
    assert _slow(params=sensor, sensor=12.0) == []
    assert len(_slow(params=sensor, sensor=7.0)) == 1
    # A dead sensor: the ground speed decides.
    assert _slow(params=sensor, sensor=0.0, top=12.0) == []
    assert _slow(params=sensor, sensor=0.0)[0].evidence.samples["fastest_mps"] == 6.0


# -- the motor never started -------------------------------------------------------------


def _missed(*, min_speed=4.0, triggered=(), bad=False, before=0.1, after=8.0, speed_then=3.0):
    """Armed at 0 s, thrown at 10 s; the GPS reads ``speed_then`` in the firmware's window and ``after`` later on."""
    t = np.arange(0.0, 30.0, 0.1)
    spd = np.where(t < 9.9, before, np.where(t < 10.6, speed_then, np.where(t < 14.0, after, 0.1)))
    said = [(10.0, "Armed AUTO, xaccel = 16.1 m/s/s, waiting 0.2 sec")]
    said += [(10.1, "Bad launch AUTO")] * bad + [(x, "Triggered AUTO. GPS speed = 4.4") for x in triggered]
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "IMU": build_series(0.0, 10.0, AccX=[5.0] * t.size),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * t.size),
        "ATT": build_series(0.0, 10.0, Pitch=[5.0] * t.size),
        "GPS": build_series(0.0, 10.0, Spd=list(spd)),
        "MSG": [{"TimeUS": int(x * 1e6), "Message": m} for x, m in said],
    }
    log = make_flight_log(msgs, params={"TKOFF_THR_MINSPD": min_speed}, vehicle_kind="plane")
    return [f for f in LaunchCheck().run(log) if f.title == NOT_TAKEN_TITLE]


def test_a_throw_the_automatic_takeoff_did_not_take():
    # Forum logs 91664_0, 80437_1 and 123764_1: the GPS speed was under TKOFF_THR_MINSPD in the 0.3 s after the throw.
    (f,) = _missed()
    assert f.severity == Severity.CRITICAL and "GPS speed was 3.0 m/s" in f.explanation
    assert "TKOFF_THR_MINSPD to 0" in f.recommendation
    (f,) = _missed(triggered=(25.0,))  # a later throw of the same log flew
    assert f.severity == Severity.WARN
    (f,) = _missed(bad=True, min_speed=0.0)
    assert "Bad launch AUTO" in f.explanation and "level" in f.recommendation


def test_a_throw_that_started_the_motor_or_was_none_is_left_alone():
    assert not _missed(triggered=(10.2,))
    assert not _missed(triggered=(11.3,))  # 61489_0: on wheels the motor starts when the speed is there
    assert not _missed(after=3.0)  # shaken in the hand
    assert not _missed(before=15.0)  # 18167_0: switched to a take-off in flight
    assert not _missed(min_speed=0.0)  # neither condition explains it
