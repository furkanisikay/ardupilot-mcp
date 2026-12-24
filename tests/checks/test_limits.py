# SPDX-License-Identifier: AGPL-3.0-only
"""Settings that hold the vehicle back (``checks/limits.py``), each with a flight that comes close and is fine."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.limits import _legs
from ardupilot_mcp.checks.param_audit import ParamAuditCheck
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, make_flight_log

RATE = 10.0
RC = {f"RC{n}_{k}": v for n in (1, 2, 3) for k, v in (("MIN", 1000.0), ("MAX", 2000.0), ("TRIM", 1500.0))}


def _log(messages, params, mode=0, kind="ArduCopter", version="V4.5.7"):
    head = {
        "ARM": [{"TimeUS": 0, "ArmState": 1}],
        "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
    }
    return make_flight_log(
        {**head, **messages},
        params={**RC, **params},
        vehicle_type=kind,
        vehicle_kind=kind.removeprefix("Ardu").lower(),
        firmware_version=f"{kind} {version}",
    )


def _titles(log, text):
    return [f for f in ParamAuditCheck().run(log) if text in f.title]


def test_far_outside_the_documented_range_is_one_note_with_the_worst_three():
    params = {
        "FENCE_ALT_MAX": 90000.0,  # millimetres or centimetres for metres
        "RTL_ALT": -2010.0,
        "ATC_RAT_RLL_P": 50.0,
        "ATC_ANG_YAW_P": 4500.0,
        "WPNAV_RADIUS": 200.0,
    }
    (f,) = _titles(_log({}, params), "outside its documented range")
    assert f.severity is Severity.INFO
    assert "ATC_ANG_YAW_P" in f.title and "FENCE_ALT_MAX" in f.title and "ATC_RAT_RLL_P" in f.title
    assert "WPNAV_RADIUS" not in f.explanation and "1 more" in f.explanation


def test_a_value_a_little_outside_or_switched_off_or_the_default_is_no_note():
    params = {
        "ATC_RAT_RLL_P": 0.6,
        "ATC_ANG_YAW_P": 1.5,
        "RTL_ALT": 0.0,
        "PILOT_SPEED_DN": 0.0,
        "FENCE_ALT_MAX": 1500.0,
    }
    assert not _titles(_log({}, params), "outside its documented range")
    default = {"PARM": [{"TimeUS": 0, "Name": "ATC_ANG_YAW_P", "Value": 4500.0, "Default": 4500.0}]}
    assert not _titles(_log(default, {"ATC_ANG_YAW_P": 4500.0}), "outside its documented range")


def test_a_firmware_older_than_the_bundled_ranges_is_read_with_the_oldest():
    log = _log({}, {"LIM_ROLL_CD": 35.0}, kind="ArduPlane", version="V3.7.1")
    (f,) = _titles(log, "outside its documented range")
    assert "0.35 degrees" in f.explanation


def _stick_and_target(tc, reached):
    n = 200
    stick = np.where((np.arange(n) > 50) & (np.arange(n) < 100), 1700.0, 1500.0)
    asked = (stick - 1500.0) / 500.0 * 30.0
    messages = {
        "ATT": build_series(
            0, RATE, DesRoll=asked * reached, Roll=asked * reached, DesPitch=np.zeros(n), Pitch=np.zeros(n)
        ),
        "RCIN": build_series(0, RATE, C1=stick, C2=np.full(n, 1500.0), C3=np.full(n, 1500.0)),
    }
    return _log(messages, {"ATC_INPUT_TC": tc, "ANGLE_MAX": 3000.0})


def test_a_lean_target_that_crawls_after_the_stick():
    (f,) = _titles(_stick_and_target(44.0, 0.04), "ATC_INPUT_TC")
    assert f.severity is Severity.CRITICAL and f.evidence.samples["asked_deg"] == 12.0
    # The same long setting with a target that does follow (the filter is not in the path), and a usual one.
    assert not [
        f for f in _titles(_stick_and_target(1.5, 0.9), "ATC_INPUT_TC") if f.severity is not Severity.INFO
    ]
    assert not _titles(_stick_and_target(0.3, 0.04), "ATC_INPUT_TC")


def test_a_stick_turned_by_simple_mode_is_answered_on_the_other_axis():
    log = _stick_and_target(1.2, 0.0)
    att = log._tables["ATT"].cols
    att["DesPitch"] = np.where((np.arange(200) > 50) & (np.arange(200) < 100), 11.0, 0.0)
    assert not [f for f in _titles(log, "ATC_INPUT_TC") if f.severity is not Severity.INFO]


FENCE = {
    "FENCE_ENABLE": 1.0,
    "FENCE_TYPE": 7.0,
    "FENCE_ALT_MAX": 90.0,
    "FENCE_MARGIN": 2.0,
    "AVOID_ENABLE": 3.0,
}


def _climb(params, top=88.0, mode=2, extra=None):
    """Full climb stick for 40 s: up at 2.5 m/s to ``top``."""
    n = 600
    t = np.arange(n) / RATE
    height = np.minimum(np.maximum(t - 10.0, 0.0) * 2.5, top)
    messages = {
        "CTUN": build_series(0, RATE, Alt=height),
        "RCIN": build_series(0, RATE, C3=np.where((t > 10) & (t < 58), 2000.0, 1500.0)),
        **(extra or {}),
    }
    return _log(messages, params, mode=mode)


def test_climb_stopped_by_the_altitude_fence():
    (f,) = _titles(_climb(FENCE), "Climb stopped")
    assert f.severity is Severity.WARN and "FENCE_ALT_MAX 90" in f.title
    assert f.evidence.samples["height_m"] == 88.0


def test_a_stopped_climb_away_from_the_fence_or_without_avoidance_is_not_named():
    assert not _titles(_climb(FENCE, top=60.0), "Climb stopped")  # stopped, but not by the fence
    assert not _titles(_climb({**FENCE, "AVOID_ENABLE": 0.0}), "Climb stopped")
    assert not _titles(_climb({**FENCE, "FENCE_TYPE": 6.0}), "Climb stopped")  # no altitude fence
    assert not _titles(_climb(FENCE, mode=0), "Climb stopped")  # the stick is thrust in STABILIZE


def test_climb_stopped_by_the_height_limit_of_optical_flow():
    params = {"FLOW_TYPE": 6.0, "EK3_SRC1_VELXY": 5.0, "RNGFND1_MAX_CM": 4000.0}
    rangefinder = {"RFND": build_series(0, RATE, Dist=np.full(600, 27.0))}
    (f,) = _titles(_climb(params, top=27.0, extra=rangefinder), "Climb stopped")
    assert "optical flow" in f.title and "RNGFND1_MAX_CM" in f.title
    assert not _titles(
        _climb({**params, "EK3_SRC1_VELXY": 3.0}, top=27.0, extra=rangefinder), "Climb stopped"
    )
    # The second source set navigates on flow, and only where XKFS says that it is in use.
    second = {**params, "EK3_SRC1_VELXY": 3.0, "EK3_SRC2_VELXY": 5.0}
    in_use = {**rangefinder, "XKFS": build_series(0, 1.0, SS=np.ones(60))}
    assert not _titles(_climb(second, top=27.0, extra=rangefinder), "Climb stopped")
    assert _titles(_climb(second, top=27.0, extra=in_use), "Climb stopped")
    # Forum log 10869_0: Copter 3.4 without a flow sensor, the reading only in CTUN.
    old = {"AHRS_EKF_TYPE": 2.0, "EK2_GPS_TYPE": 3.0, "RNGFND_MAX_CM": 400.0}
    log = _climb(
        old,
        top=2.1,
        extra={"CTUN": build_series(0, RATE, Alt=np.minimum(np.arange(600) / RATE, 2.1), SAlt=[2.1] * 600)},
    )
    (f,) = _titles(log, "Climb stopped")
    assert "EK2_GPS_TYPE 3 (no GPS)" in f.explanation and "1.8 m" in f.explanation
    low = {**params, "RNGFND1_MAX_CM": 200.0}  # a limit of 1 m, and the rangefinder reads 2.5 m
    above = {"RFND": build_series(0, RATE, Dist=np.full(600, 2.5))}
    assert not _titles(_climb(low, top=2.5, extra=above), "Climb stopped")


def test_a_stick_input_ends_the_precision_landing():
    event = {"EV": [{"TimeUS": 51_000_000, "Id": 73}]}
    (f,) = _titles(_log(event, {"PLND_ENABLED": 1.0, "LAND_REPOSITION": 1.0}, mode=9), "LAND_REPOSITION")
    assert f.severity is Severity.WARN and f.evidence.time_start_s == 51.0
    assert not _titles(
        _log(event, {"PLND_ENABLED": 0.0}, mode=9), "LAND_REPOSITION"
    )  # a pilot moving the landing point


def test_a_precision_landing_that_comes_back_or_never_saw_its_target_was_not_given_up():
    event = {"EV": [{"TimeUS": 51_000_000, "Id": 73}]}
    params = {"PLND_ENABLED": 1.0, "LAND_REPOSITION": 1.0, "PLND_OPTIONS": 1.0}
    (f,) = _titles(_log(event, params, mode=9), "LAND_REPOSITION")
    assert "PLND_OPTIONS 3" in f.recommendation
    assert not _titles(_log(event, {**params, "PLND_OPTIONS": 2.0}, mode=9), "LAND_REPOSITION")
    unseen = {**event, "PL": build_series(0, RATE, TAcq=np.zeros(600))}
    assert not _titles(_log(unseen, params, mode=9), "LAND_REPOSITION")


def _stick_down(throttle, motors, events=()):
    n = 300
    t = np.arange(n) / RATE
    error = np.interp(t, [20.0, 21.0], [0.0, 90.0])
    messages = {
        "ATT": build_series(
            0, RATE, DesRoll=np.zeros(n), Roll=error, DesPitch=np.zeros(n), Pitch=np.zeros(n)
        ),
        "RATE": build_series(
            0, RATE, ROut=np.where(t > 20, -0.8, 0.0), POut=np.zeros(n), AOut=np.where(t > 18, throttle, 0.3)
        ),
        "RCOU": build_series(0, RATE, **{f"C{k}": np.where(t > 18, motors, 1400.0) for k in range(1, 5)}),
        "BARO": build_series(0, RATE, Alt=np.interp(t, [2.0, 10.0], [0.0, 40.0])),
        "EV": [{"TimeUS": int(s * 1e6), "Id": i} for s, i in events],
    }
    params = {
        "FRAME_CLASS": 1.0,
        "FRAME_TYPE": 1.0,
        "MOT_PWM_MIN": 1000.0,
        "MOT_PWM_MAX": 2000.0,
        "ATC_THR_MIX_MAN": 0.1,
        **{f"SERVO{k}_FUNCTION": 32.0 + k for k in range(1, 5)},
    }
    return _log(messages, params)


def test_attitude_lost_with_the_throttle_closed_in_stabilize():
    (f,) = _titles(_stick_down(0.0, 1100.0), "zero throttle")
    assert f.severity is Severity.WARN and f.evidence.samples["atc_thr_mix_man"] == 0.1
    assert not _titles(_stick_down(0.3, 1100.0), "zero throttle")  # the throttle was open
    assert not _titles(
        _stick_down(0.0, 1800.0), "zero throttle"
    )  # the motors did push, and it turned over all the same


def test_motors_stopped_by_a_switch_are_not_lost_to_the_stick():
    assert not _titles(_stick_down(0.0, 1000.0, [(19.8, 56)]), "zero throttle")  # interlock off
    assert not _titles(_stick_down(0.0, 1000.0, [(19.8, 54)]), "zero throttle")  # emergency stop
    assert _titles(_stick_down(0.0, 1000.0, [(5.0, 54), (8.0, 55)]), "zero throttle")  # long since cleared


def test_oneshot125_outputs_are_read_at_full_width():
    log = _stick_down(0.0, 1100.0)
    (f,) = _titles(log, "zero throttle")
    for name in ("C1", "C2", "C3", "C4"):
        log._tables["RCOU"].cols[name] = log._tables["RCOU"].cols[name] / 8.0
    log._widen_oneshot_pulses()
    (g,) = _titles(log, "zero throttle")
    assert g.evidence.samples["motor_max_share"] == f.evidence.samples["motor_max_share"]


def test_half_a_servo_pair_has_no_output_for_the_other_half():
    # Forum log 70796_0: SERVO10_FUNCTION was 0 instead of 75.
    moving = {"RCOU": build_series(0, RATE, C9=np.linspace(1000.0, 1800.0, 100))}
    one = {"SERVO9_FUNCTION": 76.0, "SERVO10_FUNCTION": 0.0}
    (f,) = _titles(_log(moving, one, kind="ArduPlane"), "No output for the")
    assert f.severity is Severity.WARN and "SERVOn_FUNCTION is 75" in f.title
    (g,) = _titles(_log({}, one, kind="ArduPlane"), "No output for the")
    assert g.severity is Severity.INFO  # the setting alone
    assert not _titles(_log(moving, {**one, "SERVO10_FUNCTION": 75.0}, kind="ArduPlane"), "No output for the")
    assert not _titles(
        _log(moving, {"SERVO9_FUNCTION": 41.0}, kind="ArduPlane"), "No output for the"
    )  # not a pair


def test_half_a_pair_that_only_starts_up_or_is_left_over_is_a_note():
    start = {"RCOU": build_series(0, RATE, C9=np.where(np.arange(100) < 5, 0.0, 1500.0))}
    (f,) = _titles(_log(start, {"SERVO9_FUNCTION": 76.0}, kind="ArduPlane"), "No output for the")
    assert f.severity is Severity.INFO
    moving = {"RCOU": build_series(0, RATE, C9=np.linspace(1000.0, 1800.0, 100))}
    params = {"SERVO9_FUNCTION": 73.0, "SERVO3_FUNCTION": 70.0}
    (f,) = _titles(_log(moving, params, kind="ArduPlane"), "No output for the")
    assert f.severity is Severity.INFO


def _mission(items, track, **params):
    """WPNAV_ACCEL 50 with 12 m/s; ``items`` are (command, north, east, Prm3), home first, ``track`` (north, east)."""
    deg = 1.0 / 111319.5
    messages = {
        "CMD": [
            {"TimeUS": 0, "CNum": k, "CId": c, "Lat": y * deg + 1e-9, "Lng": x * deg, "Prm3": r}
            for k, (c, y, x, r) in enumerate(items)
        ],
        "GPS": build_series(
            0,
            2.0,
            Status=[3] * len(track),
            Lat=[y * deg for y, _ in track],
            Lng=[x * deg for _, x in track],
            Spd=[10.0] * len(track),
        ),
    }
    return _titles(
        _log(messages, {"WPNAV_SPEED": 1200.0, "WPNAV_ACCEL": 50.0, **params}, mode=3), "WPNAV_ACCEL is low"
    )


def test_every_kind_of_leg_belongs_to_the_mission():
    out = [(0.0, x) for x in range(0, 300, 5)] + [(y, 300.0) for y in range(0, 300, 5)]
    corner = [(16, 0.0, 0.0, 0.0), (16, 0.0, 300.0, 0.0), (16, 300.0, 300.0, 0.0)]
    back = [(300.0 - s, 300.0 - s) for s in range(0, 300, 4)]
    assert not _mission([*corner, (21, 0.0, 0.0, 0.0)], out + back)  # 146624_0: LAND at the start
    assert not _mission([*corner, (20, 0.0, 0.0, 0.0)], out + back)  # RTL
    (f,) = _mission(corner, out + back)
    assert "250 cm/s/s" in f.recommendation
    ring = [(40.0 * np.sin(a), 300.0 + 40.0 * np.cos(a)) for a in np.linspace(0.0, 12.0, 100)]
    turns = [corner[0], corner[2], (18, 0.0, 300.0, 40.0)]
    way = [(300.0 - y, 300.0) for y in range(0, 260, 5)]
    assert not _mission(turns, way + ring)
    assert _mission([*turns[:2], (18, 0.0, 300.0, 0.0)], way + ring)  # CIRCLE_RADIUS 10 m by default
    assert not _mission([*turns[:2], (18, 0.0, 300.0, 0.0)], way + ring, CIRCLE_RADIUS=4000.0)


def test_a_spline_leg_is_measured_along_its_curve():
    square = [
        (82, y, x, 0.0) for y, x in ((0.0, 0.0), (0.0, 200.0), (200.0, 200.0), (200.0, 0.0), (0.0, 0.0))
    ]
    points = np.array([(y, x) for _, y, x, _ in square])
    track = [tuple(p) for p in _legs(points, [True] * 5)]
    straight = np.array(
        [np.interp(np.arange(0, 100), np.arange(0, 101, 5), [p[k] for p in track[20:41]]) for k in (0, 1)]
    ).T
    assert max(y for y, _ in track) > 220.0  # it swings out of the square
    assert not _mission(square, [*track[:20], *map(tuple, straight), *track[41:]])
    assert _mission([(16, *p[1:]) for p in square], [*track[:20], *map(tuple, straight), *track[41:]])


def _corner(accel, beside, radius=200.0):
    """An L-shaped mission of 300 m legs, flown ``beside`` metres outside its corner."""
    deg = 1.0 / 111319.5
    items = [(0, 0.0, 0.0), (1, 0.0, 300.0), (2, 300.0, 300.0)]
    track = [(0.0, x) for x in range(0, 300, 5)] + [(y, 300.0 + beside) for y in range(0, 300, 5)]
    messages = {
        "CMD": [
            {"TimeUS": 0, "CNum": n, "CId": 16, "Lat": y * deg + 1e-9, "Lng": x * deg} for n, y, x in items
        ],
        "GPS": build_series(
            0,
            2.0,
            Status=[3] * len(track),
            Lat=[y * deg for y, _ in track],
            Lng=[x * deg for _, x in track],
            Spd=[10.0] * len(track),
        ),
    }
    return _log(messages, {"WPNAV_SPEED": 1200.0, "WPNAV_ACCEL": accel, "WPNAV_RADIUS": radius}, mode=3)


def test_mission_corners_cut_wide_by_a_low_acceleration():
    (f,) = _titles(_corner(50.0, 26.0), "WPNAV_ACCEL is low")  # forum log 48069_1
    assert f.severity is Severity.WARN and f.evidence.samples["stopping_distance_m"] == 144.0
    assert not _titles(_corner(250.0, 26.0), "WPNAV_ACCEL is low")  # off the path for another reason
    assert not _titles(_corner(50.0, 5.0), "WPNAV_ACCEL is low")  # on the path all the same
    assert not _titles(
        _corner(50.0, 26.0, radius=15000.0), "WPNAV_ACCEL is low"
    )  # 122250_0: a radius that allows it


def _breached(action, mode=10, change=None, disarm=False, kind="ArduPlane", version="V4.2.0", **params):
    """A fence breach at 20 s in ``mode``, with the mode change to ``change`` that answers it."""
    n = 600
    messages = {
        "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}]
        + ([{"TimeUS": 20_050_000, "Mode": change, "ModeNum": change}] if change is not None else []),
        "STAT": build_series(0.0, RATE, isFlying=[1] * n, Armed=[1] * n),
        "ERR": [
            {"TimeUS": 20_000_000, "Subsys": 9, "ECode": 4},
            {"TimeUS": 30_000_000, "Subsys": 9, "ECode": 0},
        ],
    }
    if disarm:
        messages["ARM"] = [{"TimeUS": 0, "ArmState": 1}, {"TimeUS": 20_100_000, "ArmState": 0}]
    log = _log(messages, {"FENCE_ACTION": action, **params}, kind=kind, version=version)
    return _titles(log, "Geofence breached and nothing happened")


def test_a_fence_breach_without_a_reaction():
    [f] = _breached(4.0)  # 79712_2: an action only Copter has
    assert f.severity == Severity.WARN and f.evidence.samples["breaches"] == 1
    assert "0, 1, 6, 7" in f.explanation
    [f] = _breached(1.0)
    assert "should have changed the mode" in f.explanation


def test_a_fence_breach_that_was_answered_or_only_reported():
    assert _breached(1.0, change=11) == []
    assert _breached(0.0) == []  # report only
    assert _breached(1.0, mode=11) == []  # already on its way home
    assert _breached(1.0, RTL_AUTOLAND=1.0) == []  # a landing sequence goes on
    assert _breached(1.0, mode=5, change=6, kind="ArduCopter", version="V4.6.3") == []
    assert _breached(1.0, mode=0, disarm=True, kind="ArduCopter", version="V4.6.3") == []
    assert len(_breached(1.0, mode=0, kind="ArduCopter", version="V4.6.3")) == 1


def _landing_mission(after_ms, items=((21, 10.0), (22, 15.0), (16, 20.0)), version="V4.0.3", **params):
    speed = [8.0] * 100 + [0.0] * 100 + [after_ms] * 200  # a landing from 10 s on, the next leg from 20 s
    messages = {
        "MODE": [{"TimeUS": 0, "Mode": 3, "ModeNum": 3}],
        "STAT": build_series(0.0, 10.0, isFlying=[1] * 400, Armed=[1] * 400),
        "PSC": build_series(0.0, 10.0, TVX=speed, TVY=[0.0] * 400),
        "CMD": [{"TimeUS": int(at * 1e6), "CId": item, "CNum": k} for k, (item, at) in enumerate(items)],
    }
    log = _log(messages, {"WPNAV_SPEED": 800.0, **params}, kind="ArduCopter", version=version)
    return _titles(log, "after the landing in the mission")


def test_a_mission_slowed_down_by_its_landing():
    [f] = _landing_mission(2.0)  # 57227_0
    assert f.severity == Severity.WARN and f.evidence.samples["speed_before_ms"] == 8.0
    assert "4.0.4" in f.recommendation


def test_a_mission_that_keeps_its_speed_or_was_told_to_slow_down():
    assert _landing_mission(8.0) == []
    assert _landing_mission(1.0) == []  # slower for another reason
    assert _landing_mission(2.0, version="V4.0.4") == []
    assert _landing_mission(2.0, WPNAV_SPEED=200.0) == []
    assert _landing_mission(2.0, items=((22, 15.0), (16, 20.0))) == []  # no landing
    assert _landing_mission(2.0, items=((21, 10.0), (178, 18.0), (16, 20.0))) == []  # told to


def test_a_stick_below_the_middle_sinks_at_each_switch_out_of_stabilize():
    # Forum logs 83397_0 and 130747_0: Stabilize for 20 s, PosHold for 10 s, and so on.
    def found(stick=1300.0, sink=2.0, switches=2, back=0):
        n = int(30 * switches * RATE)
        t = np.arange(n) / RATE
        hold = t % 30 >= 20
        alt = 20.0 - sink / 5.0 * np.clip(t % 30 - 20, 0, 5)
        modes = [(30.0 * k + a, m) for k in range(switches) for a, m in ((0.0, back), (20.0, 16))]
        log = _log(
            {
                "MODE": [{"TimeUS": int(a * 1e6), "ModeNum": m} for a, m in modes],
                "BARO": build_series(0.0, RATE, Alt=alt),
                "RCIN": build_series(0.0, RATE, C3=np.where(hold, stick, 1300.0)),
            },
            {"THR_DZ": 100.0},
        )
        return _titles(log, "Sinks after the switch")

    (f,) = found()
    assert f.severity == Severity.WARN and "to POSHOLD" in f.title and "40% to 60%" in f.explanation
    assert not found(stick=1450.0) and not found(sink=0.5) and not found(switches=1)
    assert not found(back=2)  # AltHold reads the stick in the same way
