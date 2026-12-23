# SPDX-License-Identifier: AGPL-3.0-only
"""Settings that hold the vehicle back (``checks/limits.py``), each with a flight that comes close and is fine."""

from __future__ import annotations

import numpy as np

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


def _plane(limit_cd, demand):
    n = 600
    messages = {
        "ATT": build_series(0, RATE, DesRoll=np.full(n, demand), Roll=np.zeros(n)),
        "STAT": build_series(0, RATE, isFlying=np.ones(n)),
    }
    return _log(messages, {"LIM_ROLL_CD": limit_cd}, mode=5, kind="ArduPlane")


def test_a_roll_limit_in_degrees_leaves_the_plane_unable_to_turn():
    (f,) = _titles(_plane(35.0, 0.35), "Roll limit")
    assert f.severity is Severity.CRITICAL and "LIM_ROLL_CD" in f.title
    assert not _titles(_plane(35.0, 0.0), "Roll limit")  # nothing asked for a bank
    assert not _titles(_plane(2000.0, 20.0), "Roll limit")  # a low limit that still turns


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
    low = {**params, "RNGFND1_MAX_CM": 200.0}  # a limit of 1 m, and the rangefinder reads 2.5 m
    above = {"RFND": build_series(0, RATE, Dist=np.full(600, 2.5))}
    assert not _titles(_climb(low, top=2.5, extra=above), "Climb stopped")


def _mission(lean, actual_speed, limit_cd=1500.0):
    n = 1000
    zero = np.zeros(n)
    messages = {
        "ATT": build_series(
            0, RATE, DesRoll=zero, Roll=zero, DesPitch=np.full(n, -lean), Pitch=np.full(n, -lean)
        ),
        "PSCN": build_series(0, RATE, TVN=np.full(n, 16.0), VN=np.full(n, actual_speed)),
        "PSCE": build_series(0, RATE, TVE=zero, VE=zero),
    }
    return _log(messages, {"ANGLE_MAX": limit_cd}, mode=3)


def test_speed_held_down_by_the_lean_limit():
    (f,) = _titles(_mission(15.0, 13.0), "Speed held down")
    assert f.severity is Severity.WARN and "ANGLE_MAX" in f.title
    assert not _titles(_mission(15.0, 15.8), "Speed held down")  # at the limit and as fast as asked
    assert not _titles(_mission(15.0, 13.0, limit_cd=3000.0), "Speed held down")  # slow for another reason


def test_a_stick_input_ends_the_precision_landing():
    event = {"EV": [{"TimeUS": 51_000_000, "Id": 73}]}
    (f,) = _titles(_log(event, {"PLND_ENABLED": 1.0, "LAND_REPOSITION": 1.0}, mode=9), "LAND_REPOSITION")
    assert f.severity is Severity.WARN and f.evidence.time_start_s == 51.0
    assert not _titles(
        _log(event, {"PLND_ENABLED": 0.0}, mode=9), "LAND_REPOSITION"
    )  # a pilot moving the landing point


def _stick_down(throttle, motors):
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


def test_oneshot125_outputs_are_read_at_full_width():
    (f,) = _titles(_stick_down(0.0, 1100.0), "zero throttle")
    log = _stick_down(0.0, 1100.0)
    for name in ("C1", "C2", "C3", "C4"):
        log._tables["RCOU"].cols[name] = log._tables["RCOU"].cols[name] / 8.0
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
