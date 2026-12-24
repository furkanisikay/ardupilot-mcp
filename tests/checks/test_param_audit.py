"""Tests for the parameter audit check."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.param_audit import (
    COLLECTIVE_ANGLE_TITLE,
    COLLECTIVE_FLOOR_TITLE,
    FLYBAR_TITLE,
    ParamAuditCheck,
)
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, make_flight_log


def _run(params, kind="copter"):
    return ParamAuditCheck().run(make_flight_log(params=params, vehicle_kind=kind))


def _titles(findings):
    return [f.title for f in findings]


def test_empty_params_no_findings():
    assert _run({}) == []


def test_accel_limit_disabled():
    f = _run({"ATC_ACCEL_P_MAX": 0.0})
    assert any("acceleration limit disabled" in t.lower() for t in _titles(f))
    assert f[0].severity == Severity.WARN


def test_accel_limit_zero_is_what_copter_3_2_ships_with():
    # Forum log 25282_0, Copter 3.2.1: one limit for roll and pitch, and 0 is the default of both.
    assert not any(
        "limit disabled" in t for t in _titles(_run({"ATC_ACCEL_RP_MAX": 0.0, "ATC_ACCEL_Y_MAX": 0.0}))
    )
    (f,) = _run({"ATC_ACCEL_Y_MAX": 0.0})
    assert f.title == "Yaw acceleration limit disabled" and "27000 cdeg/s/s" in f.recommendation
    assert "270 deg/s/s" in _run({"ATC_ACC_Y_MAX": 0.0})[0].recommendation  # Copter 4.7


def test_accel_limit_nonzero_ok():
    assert _run({"ATC_ACCEL_P_MAX": 110000.0}) == []
    assert _run({"ATC_ACC_P_MAX": 1100.0}) == []


def test_accel_limit_that_makes_every_turn_slow():
    # 28273_0: a large octocopter with 10 deg/s/s in yaw; 126196_0: 40 deg/s/s in roll, left by AutoTune
    [f] = _run({"ATC_ACCEL_Y_MAX": 1000.0, "ATC_ACCEL_R_MAX": 110000.0})
    assert f.title.startswith("Yaw acceleration limit so low") and "at least 6.0 s" in f.explanation
    assert _titles(_run({"ATC_ACCEL_R_MAX": 4000.0}))[0].startswith("Roll acceleration limit so low")
    assert _titles(_run({"ATC_ACC_Y_MAX": 10.0}))[0].startswith("Yaw acceleration limit so low")
    assert _run({"ATC_ACCEL_Y_MAX": 3000.0, "ATC_ACCEL_P_MAX": 6600.0}) == []  # large craft that flew well


def test_accel_limit_disabled_under_its_4_7_name_and_unit():
    f = _run({"ATC_ACC_P_MAX": 0.0, "ATC_ACC_R_MAX": 1100.0})
    assert _titles(f) == ["Pitch acceleration limit disabled"]
    assert f[0].evidence.samples == {"ATC_ACC_P_MAX": 0.0}
    assert "1100 deg/s/s" in f[0].recommendation and "cdeg" not in f[0].recommendation


def test_rate_gain_zero_warn():
    f = _run({"ATC_RAT_RLL_P": 0.0})
    assert any("rate gain is zero" in t.lower() for t in _titles(f))
    assert f[0].severity == Severity.WARN


def test_rate_gains_are_read_under_their_copter_3_3_names():
    # Forum log 11018_0 (Copter 3.3.3) flew with RATE_RLL_P and RATE_PIT_P 0.
    f = _run({"RATE_RLL_P": 0.0, "RATE_PIT_P": 0.0, "FRAME": 2.0})
    assert _titles(f) == ["Roll rate gain is zero", "Pitch rate gain is zero"]
    assert "RATE_RLL_P=0" in f[0].explanation and "~0.15)" in f[0].recommendation
    assert _run({"RATE_RLL_P": 0.15, "RATE_PIT_P": 0.15, "FRAME": 1.0}) == []
    # 0.044 is 0.0396 on an X frame and 0.056 on a plus frame, in today's unit.
    (low,) = _run({"RATE_RLL_P": 0.044, "FRAME": 1.0})
    assert "RATE_RLL_P=0.0440 is well below the ~0.15 default" in low.explanation
    assert _run({"RATE_RLL_P": 0.044, "FRAME": 0.0}) == []


def test_the_old_name_of_an_integrator_limit_and_of_the_charge_left():
    (f,) = _run({"RATE_RLL_IMAX": 0.0, "RATE_RLL_I": 0.1, "RATE_PIT_IMAX": 2000.0, "RATE_PIT_I": 0.1})
    assert "RATE_RLL_IMAX is 0" in f.title and "2000" in f.recommendation
    (f,) = _run({"ATC_RAT_RLL_IMAX": 0.0, "ATC_RAT_RLL_I": 0.1}, "heli")
    assert "default for this vehicle (0.4)" in f.recommendation  # 1 up to 4.1
    pack = {"BATT_CAPACITY": 5000.0, "FS_BATT_MAH": 4000.0}
    (f,) = _run(pack | {"FS_BATT_ENABLE": 1.0})
    assert "FS_BATT_MAH=4000" in f.explanation
    assert _run(pack | {"FS_BATT_ENABLE": 0.0}) == []  # the failsafe is off


def test_rate_gain_low_info():
    f = _run({"ATC_RAT_RLL_P": 0.027})
    assert f and f[0].severity == Severity.INFO and "low" in f[0].title.lower()


def test_rate_gain_high_info():
    f = _run({"ATC_RAT_RLL_P": 0.6})
    assert f and f[0].severity == Severity.INFO and "high" in f[0].title.lower()


def test_rate_gain_default_ok():
    assert _run({"ATC_RAT_RLL_P": 0.135, "ATC_RAT_PIT_P": 0.135}) == []


def test_battery_threshold_contradiction():
    f = _run({"BATT_CRT_VOLT": 14.0, "BATT_LOW_VOLT": 13.5})  # crit >= low
    assert any("critical voltage not below low" in t.lower() for t in _titles(f))


def test_battery_threshold_ok_and_disabled():
    assert _run({"BATT_CRT_VOLT": 13.2, "BATT_LOW_VOLT": 14.0}) == []  # correct order
    assert _run({"BATT_CRT_VOLT": 0.0, "BATT_LOW_VOLT": 14.0}) == []  # 0 = disabled, not a contradiction


def test_mot_spin_arm_above_min():
    f = _run({"MOT_SPIN_ARM": 0.15, "MOT_SPIN_MIN": 0.10})
    assert any("spin-arm above spin-min" in t.lower() for t in _titles(f))


def test_mot_pwm_zero_is_not_flagged():
    # 0/0 means "use the RC range" — a valid config, not an inverted range.
    assert _run({"MOT_PWM_MIN": 0.0, "MOT_PWM_MAX": 0.0}) == []


def test_mot_pwm_inverted():
    f = _run({"MOT_PWM_MIN": 1950.0, "MOT_PWM_MAX": 1100.0})
    assert any("pwm range inverted" in t.lower() for t in _titles(f))


def test_notch_enabled_unconfigured():
    f = _run({"INS_HNTCH_ENABLE": 1.0, "INS_HNTCH_FREQ": 0.0})
    assert any("notch enabled but unconfigured" in t.lower() for t in _titles(f))
    assert _run({"INS_HNTCH_ENABLE": 1.0, "INS_HNTCH_FREQ": 80.0}) == []
    # A notch that follows the measured motor speed: the frequency is only its lower limit.
    assert _run({"INS_HNTCH_ENABLE": 1.0, "INS_HNTCH_FREQ": 0.0, "INS_HNTCH_MODE": 3.0}) == []


def test_fence_enabled_no_boundary():
    zero = {"FENCE_ENABLE": 1.0, "FENCE_ALT_MAX": 0.0, "FENCE_RADIUS": 0.0}
    (f,) = _run(zero | {"FENCE_TYPE": 7.0})
    assert f.title == "Geofence limit of 0 m" and "FENCE_ALT_MAX and FENCE_RADIUS are 0" in f.explanation
    (f,) = _run(zero | {"FENCE_TYPE": 1.0})
    assert "FENCE_ALT_MAX is 0" in f.explanation
    assert _run(zero | {"FENCE_TYPE": 4.0}) == []  # the polygon alone
    assert _run({"FENCE_ENABLE": 1.0, "FENCE_ALT_MAX": 100.0, "FENCE_TYPE": 7.0}) == []


def test_multirotor_rules_skipped_on_rover():
    # Rate/accel/motor rules are multirotor-only; a rover with those params isn't flagged for them.
    f = _run({"ATC_RAT_RLL_P": 0.0, "ATC_ACCEL_P_MAX": 0.0}, kind="rover")
    assert f == []


def test_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("param_audit") is not None


def test_helicopter_default_rate_gain_is_not_flagged():
    # Heli's default ATC_RAT_RLL_P is 0.024 (AC_AttitudeControl_Heli.h); it flies on FF.
    log = make_flight_log(params={"ATC_RAT_RLL_P": 0.024, "ATC_RAT_PIT_P": 0.024}, vehicle_kind="heli")
    assert not [f for f in ParamAuditCheck().run(log) if "rate gain" in f.title]


def test_a_low_rate_gain_is_a_warning_on_a_copter_that_is_not_overpowered():
    # Forum logs 69913_0 (roll 0.027, hovers at 0.20: an AutoTune left it, it crashed at take-off) and 145480_1 (0.034 at 0.10).
    def severity(gain, hover):
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[hover] * 200),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        params = {"ATC_RAT_RLL_P": gain, "ATC_RAT_PIT_P": 0.11}
        log = make_flight_log(msgs, params=params, vehicle_kind="copter")
        return [(f.title, f.severity) for f in ParamAuditCheck().run(log) if "rate gain" in f.title]

    assert severity(0.0273, 0.20) == [("Unusually low roll rate gain", Severity.WARN)]
    assert severity(0.0338, 0.10) == [("Unusually low roll rate gain", Severity.INFO)]
    assert severity(0.05, 0.20) == []
    assert severity(0.03999999910593033, 0.20) == []  # the limit itself, as a log stores it (float32)


def test_a_flybar_head_with_rate_p_and_d_is_a_warning():
    def found(**params):
        log = make_flight_log(params=params, vehicle_kind="heli")
        return [f for f in ParamAuditCheck().run(log) if f.title == FLYBAR_TITLE]

    # Forum log 45544_0: the head shook itself apart.
    (f,) = found(H_FLYBAR_MODE=1.0, ATC_RAT_RLL_P=0.0, ATC_RAT_PIT_P=0.04, ATC_RAT_PIT_D=0.004)
    assert f.severity == Severity.WARN and "ATC_RAT_PIT_P 0.04, ATC_RAT_PIT_D 0.004" in f.explanation
    assert "RLL" not in f.explanation
    assert found(H_FLYBAR_MODE=1.0, ATC_RAT_RLL_P=0.0, ATC_RAT_RLL_D=0.0) == []  # as the guide sets it
    assert found(H_FLYBAR_MODE=0.0, ATC_RAT_RLL_P=0.024, ATC_RAT_RLL_D=0.001) == []  # flybarless


def _bat_log(volts, params):
    from tests.helpers import build_series

    bat = build_series(0.0, 10.0, Volt=volts, VoltR=volts, Curr=[10.0] * len(volts))
    return make_flight_log(
        {"BAT": bat, "EV": [{"TimeUS": 0, "Id": 10}]}, params=params, vehicle_kind="copter"
    )


def test_voltage_compensation_set_for_a_smaller_pack_never_acts():
    # A 12S pack (~47 -> 39 V) with MOT_BAT_VOLT_MAX left at 6S (25.2 V): the firmware clamps
    # the voltage to 25.2 V (Thrust_Linearization), so compensation never acts.
    volts = [47.0 - i * 0.02 for i in range(400)]
    log = _bat_log(volts, {"MOT_BAT_VOLT_MAX": 25.2, "MOT_BAT_VOLT_MIN": 22.2})
    f = [x for x in ParamAuditCheck().run(log) if "Voltage compensation" in x.title]
    assert [x.severity for x in f] == [Severity.WARN] and "never active" in f[0].title


def test_voltage_compensation_set_for_a_bigger_pack_is_pinned():
    # A 6S pack with MOT_BAT_VOLT_* for 12S: clamped at the floor, gains raised all flight.
    volts = [25.0 - i * 0.01 for i in range(400)]
    log = _bat_log(volts, {"MOT_BAT_VOLT_MAX": 50.4, "MOT_BAT_VOLT_MIN": 39.6})
    f = [x for x in ParamAuditCheck().run(log) if "Voltage compensation" in x.title]
    assert len(f) == 1 and "pinned" in f[0].title


def test_voltage_compensation_matching_the_pack_is_fine():
    volts = [25.0 - i * 0.01 for i in range(400)]
    log = _bat_log(volts, {"MOT_BAT_VOLT_MAX": 25.2, "MOT_BAT_VOLT_MIN": 19.8})
    assert not [x for x in ParamAuditCheck().run(log) if "Voltage compensation" in x.title]


def _plane_log(aspd, params, gps=None):
    from tests.helpers import build_series

    ctun = build_series(0.0, 10.0, As=aspd)
    stat = build_series(0.0, 10.0, isFlying=[1] * len(aspd))
    return make_flight_log(
        {"CTUN": ctun, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]}
        | ({"GPS": build_series(0.0, 10.0, Spd=[gps] * len(aspd), Status=[3] * len(aspd))} if gps else {}),
        params=params,
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def test_plane_flying_below_its_airspeed_minimum():
    def found(aspd, name="ARSPD_FBW_MIN", **more):
        log = _plane_log(aspd, {name: 18.0, **more})
        return [f for f in ParamAuditCheck().run(log) if f.title.endswith("above the speed flown")]

    [f] = found(
        [14.0] * 700 + [19.0] * 200
    )  # 56689_0: the roll integrator stood still and the plane flew away
    assert f.title.startswith("ARSPD_FBW_MIN") and f.severity == Severity.WARN
    assert found([14.0] * 700, name="AIRSPEED_MIN")[0].title.startswith("AIRSPEED_MIN")
    assert found([14.0] * 450 + [19.0] * 450) == []  # half of the flight: slow turns, a glide
    assert found([14.0] * 300) == []  # 30 s
    assert found([0.3] * 900) == []  # an estimate that stands still (57706_0)


def test_plane_flying_far_above_airspeed_max():
    # A wing at ~40 m/s with AIRSPEED_MAX 28 and SCALING_SPEED 15 (a real forum crash):
    # the surfaces get SCALING_SPEED / airspeed of their deflection (calc_speed_scaler).
    params = {"AIRSPEED_MAX": 28.0, "AIRSPEED_MIN": 12.0, "SCALING_SPEED": 15.0}
    log = _plane_log([20.0] * 100 + [40.0] * 200, params)
    f = [x for x in ParamAuditCheck().run(log) if x.title.startswith("Flew far above")]
    assert [x.severity for x in f] == [Severity.WARN]
    assert f[0].evidence.samples["median_speed_scaler"] == 0.38  # 15 / 40, above the 0.27 floor
    assert "real speeds" in f[0].explanation
    # Without a sensor and without a way back the log cannot tell a fast plane from a wrong wind estimate.
    log = _plane_log([20.0] * 100 + [40.0] * 200, params | {"ARSPD_TYPE": 0, "ARSPD_USE": 0}, gps=14.0)
    [f] = [x for x in ParamAuditCheck().run(log) if x.title.startswith("Flew far above")]
    assert "median 14.0 m/s" in f.explanation and "real speeds" not in f.explanation


def test_plane_inside_its_airspeed_range_is_fine():
    params = {"AIRSPEED_MAX": 32.0, "AIRSPEED_MIN": 12.0, "SCALING_SPEED": 24.0}
    log = _plane_log([24.0] * 290 + [33.0] * 10, params)
    assert not [x for x in ParamAuditCheck().run(log) if x.title.startswith("Flew far above")]
    log = _plane_log(
        [24.0] * 200 + [33.5] * 100, params
    )  # 73058_0: a few percent over for a fifth of the flight
    assert not [x for x in ParamAuditCheck().run(log) if x.title.startswith("Flew far above")]


def test_plane_airspeed_max_below_min():
    log = _plane_log([0.0] * 50, {"AIRSPEED_MAX": 8.0, "AIRSPEED_MIN": 9.0})
    f = [x for x in ParamAuditCheck().run(log) if x.title == "Airspeed maximum not above the minimum"]
    assert [x.severity for x in f] == [Severity.WARN]


def test_pre_4_5_airspeed_parameter_names():
    params = {"ARSPD_FBW_MAX": 22.0, "ARSPD_FBW_MIN": 9.0, "SCALING_SPEED": 13.0}
    log = _plane_log([28.0] * 300, params)
    f = [x for x in ParamAuditCheck().run(log) if x.title.startswith("Flew far above")]
    assert f and f[0].title == "Flew far above ARSPD_FBW_MAX"
    log = _plane_log([28.0] * 300, {**params, "TRIM_ARSPD_CM": 1200.0})
    (f,) = [x for x in ParamAuditCheck().run(log) if x.title.startswith("Flew far above")]
    assert "TRIM_ARSPD_CM" in f.recommendation and "AIRSPEED_CRUISE" not in f.recommendation


def test_gps_and_rangefinder_height_sources_are_noted():
    for src in (2, 3):
        log = make_flight_log(params={"EK3_SRC1_POSZ": src, "AHRS_EKF_TYPE": 3}, vehicle_kind="copter")
        f = [x for x in ParamAuditCheck().run(log) if x.title == "EKF height source is not the barometer"]
        assert [x.severity for x in f] == [Severity.INFO], src
    baro = make_flight_log(params={"EK3_SRC1_POSZ": 1}, vehicle_kind="copter")
    assert not [x for x in ParamAuditCheck().run(baro) if "height source" in x.title]


def test_pinned_compensation_gain_follows_the_firmware_formula():
    # 4S pack with 6S settings: r = 19.8 / 25.2, expo 0.65 -> gain 1 / (r*0.35 + 0.65*r^2) = 1.48.
    volts = [16.4 - i * 0.005 for i in range(400)]
    log = _bat_log(volts, {"MOT_BAT_VOLT_MAX": 25.2, "MOT_BAT_VOLT_MIN": 19.8})
    f = [x for x in ParamAuditCheck().run(log) if "pinned" in x.title]
    assert f and "1.48x" in f[0].explanation


def _yaw_log(**params):
    base = {"AHRS_EKF_TYPE": 3, "COMPASS_ENABLE": 1, "COMPASS_USE": 0, "COMPASS_USE2": 0, "COMPASS_USE3": 0}
    return make_flight_log({}, params={**base, **params}, vehicle_kind="copter")


def test_compassless_copter_without_a_yaw_source_is_a_warning():
    f = [
        x
        for x in ParamAuditCheck().run(_yaw_log(EK3_SRC1_YAW=0))
        if x.title == "No EKF yaw source for compass-less flight"
    ]
    assert f and f[0].severity == Severity.WARN and "EK3_SRC1_YAW=0 (None)" in f[0].explanation


def test_compassless_copter_with_gsf_or_gps_yaw_is_clean():
    for yaw in (2, 3, 6, 8):
        titles = [x.title for x in ParamAuditCheck().run(_yaw_log(EK3_SRC1_YAW=yaw))]
        assert "No EKF yaw source for compass-less flight" not in titles


def test_a_copter_with_a_compass_in_use_is_not_flagged():
    titles = [x.title for x in ParamAuditCheck().run(_yaw_log(EK3_SRC1_YAW=1, COMPASS_USE=1))]
    assert "No EKF yaw source for compass-less flight" not in titles


def test_a_compassless_plane_is_not_flagged():
    log = make_flight_log(
        {}, params={"COMPASS_ENABLE": 0, "EK3_SRC1_YAW": 1}, vehicle_type="ArduPlane", vehicle_kind="plane"
    )
    assert "No EKF yaw source for compass-less flight" not in [x.title for x in ParamAuditCheck().run(log)]


def test_a_compass_that_was_never_found_is_told():
    # Forum log 117116_0: COMPASS_USE is 1, and the firmware sets the COMPASS_DEV_ID of a compass it does not detect to 0.
    def found(**params):
        fs = ParamAuditCheck().run(_yaw_log(EK3_SRC1_YAW=1, COMPASS_USE=1, **params))
        return [x for x in fs if x.title.startswith("The autopilot found no compass")]

    (f,) = found(COMPASS_DEV_ID=0, COMPASS_DEV_ID2=0)
    assert f.severity == Severity.WARN and "SDA and SCL" in f.recommendation
    assert found(COMPASS_DEV_ID=0, COMPASS_DEV_ID2=7) == []


def _yaw_reset_log(reset_s: float):
    yaw = [10.0] * 50 + [180.0] * 50  # 10 s at 10 Hz; the heading jumps 170 deg at 5 s
    events = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 2_000_000, "Id": 28}]
    events.append({"TimeUS": int(reset_s * 1e6), "Id": 62})
    base = {"AHRS_EKF_TYPE": 3, "COMPASS_ENABLE": 0, "EK3_SRC1_YAW": 0}
    return make_flight_log(
        {"EV": sorted(events, key=lambda e: e["TimeUS"]), "ATT": build_series(0.0, 10.0, Yaw=yaw)},
        params=base,
        vehicle_kind="copter",
    )


def test_compassless_yaw_reset_in_flight_is_critical_at_the_reset():
    f = [x for x in ParamAuditCheck().run(_yaw_reset_log(4.95)) if "compass-less" in x.title]
    assert f and f[0].severity == Severity.CRITICAL
    assert f[0].evidence.time_start_s == 4.95
    assert f[0].evidence.samples["yaw_jump_deg"] == 170.0


def test_compassless_yaw_reset_on_the_ground_stays_a_warning():
    f = [x for x in ParamAuditCheck().run(_yaw_reset_log(1.5)) if "compass-less" in x.title]
    assert f and f[0].severity == Severity.WARN and f[0].evidence.time_start_s is None


def test_a_yaw_reset_flown_through_by_hand_is_a_warning():
    # Forum log 102748: 126 deg jump in Stabilize, roll and pitch within 2 deg, then 60 s of normal flight.
    # 138886 rolled 30 deg off its target at the jump; in Loiter the wrong heading itself is the danger.
    for mode, roll, severity in (
        (0, 2.0, Severity.WARN),
        (0, 30.0, Severity.CRITICAL),
        (5, 2.0, Severity.CRITICAL),
    ):
        log = _yaw_reset_log(4.95)
        att = [{**r, "Roll": roll, "DesRoll": 0.0, "Pitch": 0.0, "DesPitch": 0.0} for r in log.get("ATT")]
        log = make_flight_log(
            {"EV": log.get("EV"), "ATT": att, "MODE": [{"TimeUS": 0, "timestamp": 0.0, "ModeNum": mode}]},
            params=log.params,
            vehicle_kind="copter",
        )
        f = [x for x in ParamAuditCheck().run(log) if "compass-less" in x.title]
        assert [x.severity for x in f] == [severity]


def test_a_later_yaw_reset_that_upset_the_copter_is_the_one_reported():
    # Forum log 144150: a harmless reset at 15 s, then one at 413 s that threw it 17 deg off its target.
    log = _yaw_reset_log(4.95)
    events = [*log.get("EV"), {"TimeUS": 8_000_000, "timestamp": 8.0, "Id": 62}]
    att = [
        {**r, "Roll": 20.0 if r["TimeUS"] > 8_000_000 else 1.0, "DesRoll": 0.0, "Pitch": 0.0, "DesPitch": 0.0}
        for r in log.get("ATT")
    ]
    log = make_flight_log(
        {"EV": events, "ATT": att, "MODE": [{"TimeUS": 0, "timestamp": 0.0, "ModeNum": 0}]},
        params=log.params,
        vehicle_kind="copter",
    )
    f = [x for x in ParamAuditCheck().run(log) if "compass-less" in x.title]
    assert [(x.severity, x.evidence.time_start_s) for x in f] == [(Severity.CRITICAL, 8.0)]


def _slow_plane(slow_s, params, lift=None, then=24.0):
    # Forum log 143696: airspeed sensor at ~16 m/s, AIRSPEED_MIN 22, throttle at 100% for 46 s.
    n = 400
    slow = int(slow_s * 10)
    aspd = [24.0] * 50 + [15.0] * slow + [then] * (n - 50 - slow)
    thr = [60.0] * 50 + [100.0] * slow + [60.0] * (n - 50 - slow)
    log = make_flight_log(
        {
            "CTUN": build_series(0.0, 10.0, As=aspd, ThO=thr),
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            **({"QTUN": build_series(0.0, 10.0, ThO=[lift] * n)} if lift else {}),
            "EV": [{"TimeUS": 0, "Id": 10}],
        },
        params=params,
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    return [f for f in ParamAuditCheck().run(log) if "at full throttle" in f.title]


def test_a_plane_below_airspeed_min_at_full_throttle():
    params = {"AIRSPEED_MIN": 22.0, "AIRSPEED_MAX": 30.0, "ARSPD_TYPE": 8, "ARSPD_USE": 1}
    (f,) = _slow_plane(20.0, params)
    assert f.title == "Flew below AIRSPEED_MIN at full throttle" and f.severity == Severity.WARN
    assert f.evidence.time_start_s is not None and abs(f.evidence.time_start_s - 5.0) < 1e-6
    assert f.evidence.samples["median_airspeed_mps"] == 15.0
    assert _slow_plane(5.0, params) == []  # a launch at full power is short
    assert _slow_plane(20.0, {**params, "ARSPD_TYPE": 0}) == []  # no sensor: synthetic airspeed
    # Forum log 79479_0: a transition carried by the lift motors that did reach the speed; 140907_0 never got there.
    assert _slow_plane(20.0, params, lift=0.3) == []
    assert len(_slow_plane(20.0, params, lift=0.3, then=18.0)) == 1


def _parm_log(changed=(), other_accel_names="ATC_ACC_", **messages):
    from ardupilot_mcp.checks.param_audit import INITIAL_TUNE_PARAMS

    parm = []
    # A log has the acceleration limits under one of their two names.
    for i, name in enumerate(n for n in INITIAL_TUNE_PARAMS if not n.startswith(other_accel_names)):
        default = 0.0 if name in ("MOT_BAT_VOLT_MAX", "MOT_BAT_VOLT_MIN", "INS_HNTCH_ENABLE") else 0.1 + i
        value = default + 1.0 if name in changed else default
        parm.append({"TimeUS": 1000 + i, "Name": name, "Value": value, "Default": default})
    params = {r["Name"]: r["Value"] for r in parm}
    log = make_flight_log({"PARM": parm, **messages}, params=params, vehicle_kind="copter")
    return [f for f in ParamAuditCheck().run(log) if f.title == "Initial tuning parameters never set"]


def test_a_copter_that_never_left_the_ground_did_not_fly_untuned():
    def told(height):  # 101885_1: armed for 20 s and stood there
        baro = build_series(0.0, 5.0, Alt=[0.0] * 10 + [height] * 90)
        ev = [{"TimeUS": t, "Id": i} for t, i in ((0, 10), (0, 18), (2_000_000, 28 if height else 18))]
        att = build_series(0.0, 5.0, Roll=[0.0] * 100, Pitch=[0.0] * 100)
        (f,) = _parm_log(BARO=baro, EV=ev, ATT=att)
        return "flew untuned" in f.explanation

    assert told(5.0) and not told(0.0)


def test_a_copter_with_every_initial_tuning_parameter_at_default():
    # Forum logs 146609 and 144361: all 17 initial tuning parameters at their PARM.Default.
    (f,) = _parm_log()
    assert f.severity == Severity.WARN and f.evidence.samples["initial_params_at_default"] == 17
    assert "harmonic notch" in f.explanation and "battery-voltage" in f.explanation
    assert _parm_log(changed=("ATC_RAT_RLL_P",)) == []
    (f,) = _parm_log(other_accel_names="ATC_ACCEL_")  # Copter 4.7
    assert f.evidence.samples["initial_params_at_default"] == 17
    assert _parm_log(changed=("ATC_ACC_R_MAX",), other_accel_names="ATC_ACCEL_") == []


def test_a_throttle_notch_with_its_reference_far_above_hover_does_not_track():
    # Forum 139585_0: INS_HNTCH_MODE 1 with REF left at 1, hover throttle 0.31.
    notch = {"INS_HNTCH_ENABLE": 1, "INS_HNTCH_MODE": 1, "INS_HNTCH_FREQ": 96, "MOT_THST_HOVER": 0.31}
    (f,) = [x for x in _run({**notch, "INS_HNTCH_REF": 1.0}) if "notch" in x.title]
    assert f.severity == Severity.WARN and f.title == "Throttle notch does not track: INS_HNTCH_REF is 1.00"
    assert not [x for x in _run({**notch, "INS_HNTCH_REF": 0.33}) if "notch" in x.title]
    # REF 0 is a static notch, which can be meant (test_setup_steps.py); an ESC-RPM notch (MODE 3) uses REF 1 as a multiplier.
    assert not [x for x in _run({**notch, "INS_HNTCH_REF": 0.0}) if "Throttle notch" in x.title]
    assert not [x for x in _run({**notch, "INS_HNTCH_MODE": 3, "INS_HNTCH_REF": 1.0}) if "notch" in x.title]


def test_a_stale_hover_throttle_does_not_make_a_good_notch_reference_look_wrong():
    # MOT_HOVER_LEARN 0 leaves MOT_THST_HOVER as set; the copter flew at 0.45 throttle, REF 0.45.
    params = {"INS_HNTCH_ENABLE": 1, "INS_HNTCH_MODE": 1, "INS_HNTCH_FREQ": 96, "INS_HNTCH_REF": 0.45}
    params |= {"MOT_THST_HOVER": 0.20, "MOT_HOVER_LEARN": 0}
    ctun = build_series(0.0, 10.0, ThO=[0.45] * 100)
    log = make_flight_log({"CTUN": ctun}, params=params, vehicle_kind="copter")
    assert not [x for x in ParamAuditCheck().run(log) if "notch" in x.title]
    log = make_flight_log(
        {"CTUN": build_series(0.0, 10.0, ThO=[0.2] * 100)}, params=params, vehicle_kind="copter"
    )
    assert [x for x in ParamAuditCheck().run(log) if "notch" in x.title]


def test_a_rate_integrator_limited_to_zero_is_reported():
    # Forum log 142017_0: Q_A_RAT_PIT_IMAX 0 on a tilt-tricopter that looped.
    p = {
        "Q_ENABLE": 1,
        "Q_A_RAT_PIT_IMAX": 0,
        "Q_A_RAT_PIT_I": 0.15,
        "Q_A_RAT_RLL_IMAX": 0.5,
        "Q_A_RAT_RLL_I": 0.15,
    }
    title = "Rate integrator switched off: Q_A_RAT_PIT_IMAX is 0"
    assert title in _titles(_run(p, "plane"))
    assert title not in _titles(_run(p | {"Q_A_RAT_PIT_IMAX": 0.5}, "plane"))
    assert title not in _titles(_run(p | {"Q_A_RAT_PIT_I": 0}, "plane"))  # no integrator was asked for
    assert title not in _titles(_run(p | {"Q_ENABLE": 0}, "plane"))  # VTOL gains unused


def test_a_collective_range_past_the_servo_travel_leaves_no_cyclic():
    # Forum log 138795_0: H_COL_MIN 1300, H_COL_MAX 2100; it tipped over at takeoff.
    def titles(low, high, swash=3.0):
        params = {"H_COL_MIN": low, "H_COL_MAX": high, "H_SW_TYPE": swash}
        log = make_flight_log({}, params=params, vehicle_kind="heli")
        return [(f.title, f.severity) for f in ParamAuditCheck().run(log) if "Collective" in f.title]

    assert titles(1300.0, 2100.0) == [
        ("Collective range leaves the swashplate no cyclic travel: H_COL_MAX is 2100", Severity.CRITICAL)
    ]
    assert titles(1000.0, 1700.0)[0][1] == Severity.WARN
    old = make_flight_log(
        {}, params={"H_COL_MIN": 1000.0, "H_COL_MAX": 2000.0, "H_SWASH_TYPE": 1.0}, vehicle_kind="heli"
    )
    assert not [f for f in ParamAuditCheck().run(old) if "Collective" in f.title]  # the name up to 3.6
    assert titles(1250.0, 1750.0) == []
    assert titles(1300.0, 2100.0, swash=1.0) == []  # H1: the collective has its own servo


def test_collective_blade_angles_left_at_their_defaults():
    def found(low=-90.0, high=90.0, collective=0.6, height=20.0, landed=None, falls=0.0, mode=0, **params):
        alt = [height - falls * (i >= 310) for i in range(600)]
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[collective] * 600, Alt=alt),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}, *([{"TimeUS": landed * 1e6, "Id": 18}] if landed else [])],
        }
        params = {"H_COL_ANG_MIN": low, "H_COL_ANG_MAX": high, "H_COL_LAND_MIN": -2.0} | params
        log = make_flight_log(msgs, params=params, vehicle_kind="heli")
        return [f for f in ParamAuditCheck().run(log) if f.title.startswith(COLLECTIVE_ANGLE_TITLE)]

    (f,) = found(ARMING_CHECK=0.0)
    assert f.severity == Severity.WARN and "49% of the collective's travel" in f.explanation
    assert "refuses to arm" in f.explanation
    (f,) = found(collective=0.42)  # forum log 103922_0 climbed away in Loiter
    assert f.severity == Severity.CRITICAL and "median of 42%" in f.explanation
    assert found(collective=0.42, mode=5)[0].severity == Severity.WARN  # Loiter logs what it asks for
    assert found(collective=0.42, mode=23)[0].severity == Severity.WARN  # and so does Follow
    assert found(landed=30.0)[0].severity == Severity.WARN  # a landing on a roof
    (f,) = found(landed=30.0, falls=15.0)  # forum log 87049_0: taken for landed 42 m up
    assert f.severity == Severity.CRITICAL and "At t=30s, 20 m up" in f.explanation
    assert found(landed=30.0, height=1.0)[0].severity == Severity.WARN  # a landing
    assert found(-10.0, 12.0) == [] and found(-25.0, 21.0) == []
    assert (
        "refuses to arm" not in found(-80.0, 90.0, ARMING_CHECK=8.0)[0].explanation
    )  # it only compares the defaults


def _heli(msgs, **params):
    angles = {"H_COL_ANG_MIN": -10.0, "H_COL_ANG_MAX": 12.0, "H_COL_LAND_MIN": -2.0}
    log = make_flight_log(
        {"EV": [{"TimeUS": 0, "Id": 10}]} | msgs,
        params={k: v for k, v in (angles | params).items() if v is not None},
        vehicle_kind="heli",
    )
    return ParamAuditCheck().run(log)


def test_a_collective_floor_above_the_hover_collective():
    def found(collective=0.5, mode=0, speed=0.5, sink=0.0, seconds=60, roll=0.0, landed=False, **params):
        n = seconds * 10
        msgs = {
            "ATT": build_series(0.0, 10.0, Roll=[roll] * n, Pitch=[0.0] * n),
            "EV": [{"TimeUS": 0, "Id": 10}, *([{"TimeUS": 1e6, "Id": 18}] if landed else [])],
            "CTUN": build_series(
                0.0, 10.0, ThO=[collective] * n, Alt=[90 - sink * i / 10 if i > 10 else 80 for i in range(n)]
            ),
            "GPS": build_series(0.0, 5.0, Spd=[speed] * (n // 2), Status=[3] * (n // 2)),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        }
        return [f for f in _heli(msgs, **params) if f.title.startswith(COLLECTIVE_FLOOR_TITLE)]

    old = {
        "H_COL_ANG_MIN": None,
        "H_COL_ANG_MAX": None,
        "H_COL_MIN": 1300.0,
        "H_COL_MAX": 1800.0,
        "H_COL_MID": 1627.0,
    }
    (f,) = found(**old)  # forum log 68137_0, flown by hand
    assert f.severity == Severity.CRITICAL and "H_COL_MID is 1627" in f.title and "65%" in f.explanation
    assert "median of 50%" in f.explanation
    (f,) = found(mode=5, **old)  # and in Loiter, as 75270_0
    assert "For 60 s in such a mode" in f.explanation
    assert found(collective=0.4, H_COL_ANG_MIN=None, H_LAND_COL_MIN=450.0)[0].title.endswith(
        "H_LAND_COL_MIN is 450"
    )  # up to 3.6
    assert found(H_COL_LAND_MIN=3.0)
    assert not found() and not found(mode=5)  # the floor is 36% of the travel
    assert not found(collective=0.7, **old)
    assert not found(mode=5, sink=1.0, **old)  # a descent
    assert not found(mode=5, speed=8.0, **old)  # no floor in forward flight
    assert not found(mode=26, **old)  # Autorotate lowers the collective on purpose
    assert not found(mode=5, seconds=8, **old)
    assert not found(sink=1.0, **old) and not found(roll=170.0, **old)  # autorotation, inverted flight
    assert not found(landed=True, **old) and not found(
        mode=5, landed=True, **old
    )  # standing, the take-off not logged


def test_a_helicopter_that_takes_itself_for_landed_in_the_air():
    def found(height=38.0, falls=15.0, disarmed=None, **params):
        alt = [height - falls * (i >= 310) for i in range(600)]
        events = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 30e6, "Id": 18}]
        if disarmed:
            events.append({"TimeUS": disarmed * 1e6, "Id": 11})
        msgs = {"CTUN": build_series(0.0, 10.0, ThO=[0.5] * 600, Alt=alt), "EV": events}
        return [f for f in _heli(msgs, **params) if f.title.startswith("Landing detected in the air")]

    (f,) = found()  # forum log 143468_0, in RTL
    assert f.severity == Severity.CRITICAL and "38 m up" in f.title and "H_COL_LAND_MIN -2" in f.explanation
    assert not found(height=5.0) and not found(falls=0.5)
    (f,) = found(H_COL_ANG_MIN=None, H_COL_ANG_MAX=None, H_COL_LAND_MIN=None, H_COL_MID=1500.0)  # 4.0 and 4.1
    assert f.recommendation.startswith("Lower H_COL_MID until")
    assert not found(disarmed=30.1)  # disarming logs a landing of its own


def test_a_rotor_that_slows_as_the_collective_rises():
    def found(low, high, mode=1.0, runup=True, **params):
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[0.35] * 300 + [0.75] * 300, Alt=[20.0] * 600),
            "RPM": build_series(0.0, 10.0, rpm1=[low] * 300 + [high] * 300),
            "EV": [{"TimeUS": 0, "Id": 10}, *([{"TimeUS": 1e6, "Id": 58}] if runup else [])],
        }
        found = _heli(msgs, H_RSC_MODE=mode, H_RSC_GOV_RPM=1500.0, H_RSC_GOV_RANGE=100.0, **params)
        return [f for f in found if f.title.startswith("Rotor speed not held")]

    (f,) = found(1260.0, 980.0)  # forum log 129104_0
    assert f.severity == Severity.INFO and "from 1260 to 980 rpm" in f.title
    assert "30-40% collective" in f.explanation and "transmitter channel" in f.explanation
    (f,) = found(1300.0, 1290.0, mode=4.0)  # forum log 111928_0: the governor never took over
    assert f.severity == Severity.WARN and "governor set to 1500 rpm" in f.title
    assert not found(1300.0, 1290.0, mode=2.0)  # H_RSC_GOV_RPM is not used
    assert not found(1505.0, 1495.0, mode=4.0)
    assert not found(1260.0, 1180.0) and not found(980.0, 1260.0)
    assert not found(1260.0, 980.0, runup=False)


def test_helicopter_autotune_past_its_frequency_limit():
    def found(text, **params):
        msgs = {"MSG": [{"TimeUS": 94e6, "Message": text}]}
        return [f for f in _heli(msgs, **params) if "frequency range" in f.title]

    (f,) = found("AutoTune: Exceeded frequency range", AUTOTUNE_FRQ_MAX=70.0)  # forum log 91915_0
    assert f.severity == Severity.WARN and "AUTOTUNE_FRQ_MAX 70" in f.title
    assert not found("AutoTune: Max Gain Determination Failed")


def test_a_lean_limit_that_holds_the_speed_down():
    def found(lean=15.0, asked=16.0, flown=13.0, mode=3, limit=None, kind="heli", leaned=None):
        n = 300
        msgs = {
            "ATT": build_series(
                0.0,
                10.0,
                DesRoll=[0.0] * n,
                DesPitch=[-lean] * n,
                Roll=[0.0] * n,
                Pitch=[-(lean if leaned is None else leaned)] * n,
            ),
            "PSCN": build_series(0.0, 10.0, DVN=[asked] * n, VN=[flown] * n),
            "PSCE": build_series(0.0, 10.0, DVE=[0.0] * n, VE=[0.0] * n),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params=limit or {"ANGLE_MAX": 1500.0}, vehicle_kind=kind)
        return [f for f in ParamAuditCheck().run(log) if f.title.startswith("Lean angle limit")]

    (f,) = found()  # forum log 132302_0
    assert f.severity == Severity.WARN and f.title.endswith("ANGLE_MAX is 15 deg")
    assert "asked for 16.0 m/s and the craft flew 13.0" in f.explanation
    assert found(kind="copter", limit={"ATC_ANGLE_MAX": 15.0})[0].title.endswith("ATC_ANGLE_MAX is 15 deg")
    assert found(limit={"ANGLE_MAX": 3000.0, "PSC_ANGLE_MAX": 15.0})[0].title.endswith(
        "PSC_ANGLE_MAX is 15 deg"
    )
    assert not found(lean=12.0) and not found(flown=15.5)
    assert not found(flown=20.0)  # blown along faster than asked
    assert not found(flown=0.0) and not found(flown=-5.0)  # held by a tree, flying the other way
    assert not found(leaned=3.0)
    assert not found(mode=5) and not found(kind="plane")


def test_custom_mounting_angle_that_the_firmware_ignores():
    # Forum log 42009_0: AHRS_CUSTOM_YAW 180 with AHRS_ORIENTATION left at 0; it flipped at takeoff.
    def run(orient, yaw):
        return [
            t for t in _titles(_run({"AHRS_ORIENTATION": orient, "AHRS_CUSTOM_YAW": yaw})) if "mounting" in t
        ]

    assert run(0, 180) == ["Custom board mounting angle is set but not used"]
    assert run(100, 180) == []
    assert run(0, 0) == []


def test_custom_mounting_angle_under_its_4_2_name():
    def run(**p):
        return [f for f in _run({"AHRS_ORIENTATION": 0, "CUST_ROT1_YAW": 180, **p}) if "mounting" in f.title]

    (f,) = run()
    assert "CUST_ROT1_YAW 180" in f.explanation and "is 101 (Custom)" in f.explanation
    assert run(AHRS_ORIENTATION=101) == []
    assert run(COMPASS_ORIENT2=101) == []  # the angle is the compass's
    assert run(CUST_ROT1_YAW=0) == []


def test_custom_mounting_angle_left_over_from_another_board():
    # Forum log 105639_0: CUST_ROT1_ROLL -90 unused, and the copter stood level and flew: the board is not turned.
    def run(roll_deg):
        att = {"ATT": build_series(0.0, 10.0, Roll=[roll_deg] * 60, Pitch=[0.0] * 60)}
        log = make_flight_log(
            att, params={"AHRS_ORIENTATION": 0, "CUST_ROT1_ROLL": -90}, vehicle_kind="copter"
        )
        return [f for f in ParamAuditCheck().run(log) if "mounting" in f.title]

    assert run(0.2) == []
    assert len(run(89.0)) == 1


def _pitch_loss_log(*, elev=300.0, aspd=26.0, rate=-5.0, mode=5, i_term=0.0, params=None, atrp=None):
    """10 s of level flight, then the nose 30 deg below its target for 3 s (forum log 117787_1)."""
    n, t = 130, 100
    level, lost = [0.0] * t, n - t
    return make_flight_log(
        {
            "MODE": [{"TimeUS": 0, "timestamp": 0.0, "ModeNum": mode}],
            "ATT": build_series(0.0, 10.0, DesRoll=[0.0] * n, Roll=[0.0] * n, DesPitch=level + [10.0] * lost,
                                Pitch=level + [-20.0] * lost),
            "AETR": build_series(0.0, 10.0, Ail=[0.0] * n, Elev=level + [elev] * lost, SS=[0.5] * n),
            "CTUN": build_series(0.0, 10.0, As=[aspd] * n),
            "PIDP": build_series(0.0, 10.0, Tar=level + [35.0] * lost, Act=level + [rate] * lost, P=[0.0] * n,
                                 I=[i_term] * n, D=[0.0] * n, FF=[1.0] * n),
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            "EV": [{"TimeUS": 0, "Id": 10}],
            **({"ATRP": atrp} if atrp else {}),
        },
        params={"AIRSPEED_MIN": 9.0, "AIRSPEED_MAX": 30.0, "SCALING_SPEED": 13.0, **(params or {})},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )  # fmt: skip


def _weak(log):
    return [f for f in ParamAuditCheck().run(log) if f.title.startswith("Pitch control too weak")]


def test_a_plane_that_hardly_used_its_elevator_while_losing_pitch():
    (f,) = _weak(_pitch_loss_log())
    assert f.severity == Severity.WARN and f.title == "Pitch control too weak: elevator barely used"
    assert f.evidence.samples["elevator_used_toward_target"] == 0.07


def test_the_v_tail_mixer_and_the_speed_scaler_are_named_when_they_held_the_elevator_back():
    vtail = {"SERVO2_FUNCTION": 79.0, "SERVO4_FUNCTION": 80.0, "MIXING_GAIN": 0.5}
    assert _weak(_pitch_loss_log(params=vtail))[0].title.endswith("(MIXING_GAIN)")
    assert _weak(_pitch_loss_log(params={**vtail, "MIXING_GAIN": 1.0}))[0].title.endswith("barely used")
    # MIXING_GAIN drives nothing on a plane with a conventional tail.
    assert _weak(_pitch_loss_log(params={"SERVO2_FUNCTION": 19.0, "MIXING_GAIN": 0.5}))[0].title.endswith(
        "used"
    )
    assert _weak(_pitch_loss_log(params={"AIRSPEED_MAX": 22.0}))[0].title.endswith("(SCALING_SPEED)")


def test_an_integrator_that_held_the_elevator_the_other_way_is_named():
    (f,) = _weak(_pitch_loss_log(elev=-300.0, i_term=-13.0))  # forum log 128317_1
    assert f.title.endswith("(integrator)") and "in the opposite direction" in f.explanation


def test_an_autotune_that_cut_the_pitch_gain_is_named():
    def atrp(last_p, axis=1, n=100):
        return build_series(0.0, 10.0, Axis=[axis] * n, P=[0.072] * 50 + [last_p] * (n - 50))

    (f,) = _weak(_pitch_loss_log(mode=8, atrp=atrp(0.019)))  # forum log 102244_0
    assert "AUTOTUNE cut its gain" in f.title and "0.072 to 0.019" in f.explanation
    earlier = [
        r for r in atrp(0.019) if not 4.9 < r["TimeUS"] / 1e6 < 7.0
    ]  # a new session began on the low gain
    # Kept, roll, ended 2 s earlier, an earlier session.
    for other in (atrp(0.070), atrp(0.019, axis=0), atrp(0.019, n=80), earlier):
        assert "AUTOTUNE" not in _weak(_pitch_loss_log(mode=8, atrp=other))[0].title


def test_a_pitch_loss_with_another_picture_is_not_a_weak_pitch_loop():
    assert not _weak(_pitch_loss_log(elev=4500.0))  # full travel: a stall, a linkage, a reversed surface
    assert not _weak(_pitch_loss_log(elev=1800.0))  # forum log 106039_0
    assert not _weak(_pitch_loss_log(rate=30.0))  # turning as asked: a lag, not a loss of authority
    assert not _weak(_pitch_loss_log(aspd=6.0))  # below AIRSPEED_MIN: a stall
    assert not _weak(_pitch_loss_log(mode=0))  # MANUAL: the pilot moved the elevator
    assert not _weak(_pitch_loss_log(mode=18))  # QHOVER: the motors hold the attitude


def _slow_roll_log(response=0.3, ail=500.0, aspd=20.0, mode=5, asked_s=6.0, drop=(), **params):
    """FBWA with a 15 deg roll error (30 deg/s asked at the default time constant) while the plane rolls at ``response`` of it."""
    n, on = 200, round(asked_s * 10)
    roll = [0.0] * 100 + [30.0 * response * 0.1 * k for k in range(on)]
    roll += [roll[-1]] * (n - len(roll))
    want = [r + (15.0 if 100 <= k < 100 + on else 0.0) for k, r in enumerate(roll)]
    zero = [0.0] * n
    msgs = {
        "MODE": [{"TimeUS": 0, "timestamp": 0.0, "ModeNum": mode}],
        "ATT": build_series(0.0, 10.0, DesRoll=want, Roll=roll, DesPitch=zero, Pitch=zero),
        "AETR": build_series(0.0, 10.0, Ail=[ail] * n, Elev=zero, SS=[0.5] * n),
        "CTUN": build_series(0.0, 10.0, As=[aspd] * n),
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    return make_flight_log(
        {m: rows for m, rows in msgs.items() if m not in drop},
        params={"AIRSPEED_MIN": 9.0, "AIRSPEED_MAX": 30.0, "SCALING_SPEED": 13.0, **params},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def _weak_roll(log):
    return [f for f in ParamAuditCheck().run(log) if f.title.startswith("Roll control too weak")]


def test_a_plane_that_rolls_slowly_with_aileron_travel_to_spare():
    # Forum logs 56689_0, 94084_0, 137589_0 and 144973_0.
    (f,) = _weak_roll(_slow_roll_log())
    assert f.severity == Severity.WARN and f.title.endswith("travel to spare")
    assert 0.2 < f.evidence.samples["roll_response"] < 0.4 and "RLL2SRV_P" in f.recommendation
    assert f.evidence.samples["aileron_used_toward_target"] == 0.11
    assert "RLL_RATE_FF" in _weak_roll(_slow_roll_log(RLL_RATE_P=0.05))[0].recommendation
    (f,) = _weak_roll(_slow_roll_log(AIRSPEED_MAX=15.0))
    assert f.title.endswith("(SCALING_SPEED)") and f.evidence.samples["speed_scaler"] == 0.5
    # It rolls the other way (144973_0).
    assert "did not turn that way at all" in _weak_roll(_slow_roll_log(response=-0.2))[0].explanation


def test_a_slow_roll_with_another_picture_is_not_a_weak_roll_loop():
    assert not _weak_roll(_slow_roll_log(response=0.8))  # rolls as asked
    assert not _weak_roll(
        _slow_roll_log(ail=3600.0)
    )  # nearly full aileron: a stall, a linkage, a warped wing
    assert not _weak_roll(_slow_roll_log(aspd=8.0))  # below AIRSPEED_MIN the ailerons are weak
    assert not _weak_roll(_slow_roll_log(asked_s=2.0))
    assert not _weak_roll(_slow_roll_log(mode=0))  # MANUAL: no roll target is flown
    assert not _weak_roll(_slow_roll_log(mode=18))  # QHOVER: the motors hold the attitude
    for message in ("ATT", "AETR", "CTUN"):
        assert not _weak_roll(_slow_roll_log(drop=(message,)))


def test_a_low_battery_reserve_of_most_of_the_pack_is_a_warning():
    # Forum log 120807_0: 1000 of 1300 mAh, so RTL took over after 300 mAh.
    def found(left):
        log = make_flight_log(
            {}, params={"BATT_CAPACITY": 1300.0, "BATT_LOW_MAH": left}, vehicle_kind="copter"
        )
        return [f.severity for f in ParamAuditCheck().run(log) if "most of the pack left" in f.title]

    assert found(1000.0) == [Severity.WARN] and found(300.0) == [] and found(0.0) == []


def test_a_critical_battery_level_set_as_the_charge_used_is_named():
    # Forum log 141786_0: BATT_CRT_MAH 4500 of 5200 mAh fired after 700 mAh, above BATT_LOW_MAH 3500.
    def found(low, crt):
        params = {"BATT_CAPACITY": 5200.0, "BATT_LOW_MAH": low, "BATT_CRT_MAH": crt}
        log = make_flight_log({}, params=params, vehicle_kind="copter")
        return next(
            (f.explanation for f in ParamAuditCheck().run(log) if "most of the pack left" in f.title), ""
        )

    both = found(3500.0, 4500.0)
    assert both.startswith("BATT_CRT_MAH=4500") and "after 700 mAh" in both and "BATT_LOW_MAH=3500 is" in both
    assert "critical-battery failsafe" in found(1000.0, 4500.0) and "BATT_LOW_MAH" not in found(
        1000.0, 4500.0
    )
    assert found(3500.0, 500.0).startswith("BATT_LOW_MAH=3500") and not found(1000.0, 500.0)


def test_an_angle_gain_below_the_documented_range_is_a_warning():
    def found(roll):
        log = make_flight_log(
            {}, params={"ATC_ANG_RLL_P": roll, "ATC_ANG_PIT_P": 18.0}, vehicle_kind="copter"
        )
        return [f.title for f in ParamAuditCheck().run(log) if f.title.startswith("Angle gain")]

    assert found(1.74) == ["Angle gain below its documented range (ATC_ANG_RLL_P=1.7)"]
    assert found(3.0) == [] and found(20.0) == []  # AUTOTUNE leaves small copters above 12


def test_a_hover_throttle_set_far_above_the_flown_one_is_named():
    def found(param, flown, attr="title"):
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[flown] * 200, CRt=[0.0] * 200),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [5.0] * 190),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"MOT_THST_HOVER": param}, vehicle_kind="copter")
        return [getattr(f, attr) for f in ParamAuditCheck().run(log) if f.title.startswith("Hover throttle")]

    # A mode change hands over the flown throttle, so no jump is promised (73296_1) unless the value is out of the
    # integrator's reach (62151_0: 37 for 0.37).
    assert "shoots up" not in found(0.66, 0.20, "explanation")[0]
    assert "shoots up" in found(37.0, 0.38, "explanation")[0]
    # Forum log 101196_0: it climbed away in AltHold until the value was corrected.
    assert found(0.49, 0.18) == ["Hover throttle set too high: MOT_THST_HOVER is 0.49, it hovers at 0.18"]
    assert found(0.35, 0.21) == []
    assert found(0.35, 0.08) == []  # the motors check calls that copter overpowered


def test_a_hover_throttle_below_the_firmware_minimum_is_a_warning():
    def found(value, kind="copter"):
        log = make_flight_log({}, params={"MOT_THST_HOVER": value, "MOT_SPIN_MIN": 0.15}, vehicle_kind=kind)
        return [f.severity for f in ParamAuditCheck().run(log) if "below the firmware's minimum" in f.title]

    assert found(0.05) == [Severity.WARN]  # forum log 135798_1
    assert found(0.125) == [] and found(0.3) == [] and found(0) == [] and found(0.05, "heli") == []


def test_motor_range_and_thrust_curve_that_no_motor_has():
    def titles(**params):
        return {f.title: f for f in _run(params)}

    # Forum log 70128_0: the ESCs saw half throttle before arming.
    f = titles(MOT_PWM_MIN=1520.0, MOT_PWM_MAX=1940.0)[
        "Lowest motor output set far too high: MOT_PWM_MIN is 1520"
    ]
    assert f.severity == Severity.WARN and "52% throttle" in f.explanation
    assert not titles(MOT_PWM_MIN=1100.0, MOT_PWM_MAX=1940.0)
    # Forum logs 42348_0 and 34559_0.
    f = titles(MOT_THST_EXPO=-0.42)["Thrust curve bent the wrong way: MOT_THST_EXPO is -0.42"]
    assert f.severity == Severity.INFO
    assert not titles(MOT_THST_EXPO=0.65) and not titles(MOT_THST_EXPO=0.0)
    # Forum log 32272_0: eleven times the default.
    f = titles(ATC_RAT_RLL_P=1.5)["Unusually high roll rate gain"]
    assert f.severity == Severity.WARN and "11 times the default" in f.explanation
    assert titles(ATC_RAT_RLL_P=0.6)["Unusually high roll rate gain"].severity == Severity.INFO


def test_a_high_minimum_motor_output_that_motors_sat_on_is_named():
    def found(spin_min, low, kind="copter", prefix="MOT_", others=1500.0, roll=5.0, up=5.0):
        motors = {f"C{n}": [1500.0] * 100 + [others] * 100 for n in range(1, 5)}
        motors["C2"] = [1500.0] * 100 + [low] * 100
        log = make_flight_log(
            {
                "RCOU": build_series(0.0, 10.0, **motors),
                "ATT": build_series(0.0, 10.0, Roll=[roll] * 200, Pitch=[0.0] * 200),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [5.0] * 90 + [up] * 100),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={f"{prefix}SPIN_MIN": spin_min, "Q_ENABLE": 1.0}
            | {f"SERVO{n}_FUNCTION": 32.0 + n for n in range(1, 5)},
            vehicle_kind=kind,
        )
        return [f.title for f in ParamAuditCheck().run(log) if f.title.startswith("Minimum motor")]

    # Forum log 83840_0: MOT_SPIN_MIN 0.3, and motors that sat at 1300 us while the X8 swung.
    assert found(0.3, 1300.0) == ["Minimum motor output set high: MOT_SPIN_MIN is 0.30"]
    # Forum log 134455_0: 0.24, with a motor on the floor for a third of the flight.
    assert found(0.24, 1240.0) == ["Minimum motor output set high: MOT_SPIN_MIN is 0.24"]
    assert found(0.17, 1170.0) == []
    assert found(0.3, 1300.0, "plane", "Q_M_") == ["Minimum motor output set high: Q_M_SPIN_MIN is 0.30"]
    assert found(0.3, 1400.0) == []  # high, but no motor ever needed less
    assert found(0.3, 1000.0) == []  # stopped, not held at the floor
    assert found(0.3, 1300.0, others=1300.0) == []  # all on the floor: the throttle is closed
    assert found(0.3, 1300.0, roll=80.0) == []  # tumbling
    assert found(0.3, 1300.0, up=0.2) == []  # it stands, and the firmware has not seen the landing yet
    assert found(0.15, 1150.0) == []


def test_a_scaling_speed_at_half_the_speed_flown():
    def found(aspd, **params):
        base = {"AIRSPEED_MAX": 70.0, "AIRSPEED_MIN": 27.0, "SCALING_SPEED": 15.0}
        log = _plane_log(aspd, base | params)
        return [f for f in ParamAuditCheck().run(log) if "SCALING_SPEED" in f.title]

    (f,) = found([8.0] * 200 + [45.0] * 150)  # 143682_0; its taxi run does not count
    assert f.severity == Severity.WARN and f.evidence.samples["median_speed_scaler"] == 0.33
    assert f.evidence.time_start_s == 20.0
    assert not found([29.0] * 300)  # 145690_12
    assert not found([45.0] * 300, SCALING_SPEED=40.0)
    # Above AIRSPEED_MAX the other finding says the same.
    assert not found([45.0] * 300, AIRSPEED_MAX=35.0)


def test_attitude_lost_again_and_again_with_a_motor_at_its_floor():
    def found(
        times=(20.0, 25.0, 30.0),
        low=1150.0,
        others=1300.0,
        demand=0.5,
        error=70.0,
        height=20.0,
        recovers=True,
    ):
        n = 500
        t = [i / 10 for i in range(n)]
        near = [any(a <= x < a + 0.4 for a in times) for x in t]
        lost = near if recovers else [x >= times[0] for x in t]
        motors = {f"C{m}": [others if k else 1400.0 for k in near] for m in range(1, 5)}
        motors["C2"] = [low if k else 1400.0 for k in near]
        log = make_flight_log(
            {
                "RCOU": build_series(0.0, 10.0, **motors),
                "RATE": build_series(0.0, 10.0, ROut=[0.0] * n, POut=[-demand if k else 0.0 for k in near]),
                "ATT": build_series(
                    0.0, 10.0, Roll=[0.0] * n, DesRoll=[0.0] * n, Pitch=[error if k else 0.0 for k in lost], DesPitch=[0.0] * n
                ),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [height] * (n - 10)),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"MOT_SPIN_MIN": 0.15} | {f"SERVO{m}_FUNCTION": 32.0 + m for m in range(1, 5)},
            vehicle_kind="copter",
        )  # fmt: skip
        return [f for f in ParamAuditCheck().run(log) if f.title.startswith("Attitude lost")]

    (f,) = found()  # forum log 141307_0
    assert f.severity == Severity.WARN and f.evidence.samples["times"] == 3
    assert f.title == "Attitude lost 3 times with a motor at its minimum output (MOT_SPIN_MIN 0.15)"
    assert not found(times=(20.0, 25.0))  # a gust or a flip can do that
    assert not found(low=1250.0)  # no motor at the floor
    assert not found(others=1900.0)  # the other end of the range was in use: a lost thrust looks like this
    assert not found(demand=0.1)  # nothing asked the motors for more
    assert not found(error=15.0)
    assert not found(height=0.5)  # 105866_0: it tips on the ground
    assert not found(recovers=False)  # it never came back: a crash


def test_a_notch_on_every_motor_needs_a_narrow_bandwidth():
    # Forum 104971_2: four notches at half the frequency made the quad wobble, a narrow bandwidth cured it.
    notch = {
        "INS_HNTCH_ENABLE": 1, "INS_HNTCH_MODE": 3, "INS_HNTCH_REF": 1, "INS_HNTCH_OPTS": 2, "INS_HNTCH_FREQ": 60, "INS_HNTCH_BW": 30,
    }  # fmt: skip
    esc = {"ESC": build_series(0.0, 1.0, RPM=[6000.0, 6100.0], Instance=[0, 1])}
    one_esc = {"ESC": build_series(0.0, 1.0, RPM=[6000.0, 6100.0], Instance=[0, 0])}

    def run(kind="copter", msgs=esc, firmware="ArduCopter V4.6.0", **changed):
        log = make_flight_log(msgs, params={**notch, **changed}, vehicle_kind=kind)
        log.meta.firmware_version = firmware
        return [f for f in ParamAuditCheck().run(log) if "every motor" in f.title]

    (f,) = run()
    assert f.severity == Severity.INFO and "(15)" in f.recommendation
    assert run(INS_HNTCH_FREQ=45, INS_HNTCH_BW=22)  # half, entered as a whole number
    throttle = {"INS_HNTCH_MODE": 1, "INS_HNTCH_REF": 0.2}
    assert run(msgs={}, **throttle)
    assert (
        run(msgs={}, firmware="ArduCopter V4.5.7", **throttle) == []
    )  # one notch there, whatever the option says
    assert run(msgs={}, firmware=None, **throttle) == []
    assert run(INS_HNTCH_BW=20) == []
    assert run(INS_HNTCH_OPTS=4) == []  # one notch
    assert run(msgs={}) == run(msgs=one_esc) == []  # a notch per motor needs the speed of each
    assert run(INS_HNTCH_REF=0) == []  # static

    def flown(jump, seconds=8, kind="copter"):
        swing = np.random.default_rng(1).normal(0.0, jump, seconds * 10).tolist()
        flight = {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * len(swing)),
            "RATE": build_series(0.0, 10.0, ROut=[0.0] * len(swing), POut=swing),
        }
        [f] = run(kind=kind, msgs={**esc, **flight})
        return f

    f = flown(0.17)  # the 8 s that 104971_2 flew
    assert f.severity == Severity.WARN and "pitch output of the rate controller did jump" in f.explanation
    assert f.evidence.samples["output_jump"] == pytest.approx(0.15, abs=0.02)
    assert "10 Hz is too slow" in f.explanation
    for calm in (flown(0.02), flown(0.17, seconds=3), flown(0.17, kind="plane")):
        assert calm.severity == Severity.INFO and "did jump" not in calm.explanation
    assert run("heli") == []


def test_rotor_run_up_must_outlast_the_throttle_ramp():
    f = _run({"H_RSC_RUNUP_TIME": 10, "H_RSC_RAMP_TIME": 10}, "heli")
    assert [x.severity for x in f if "run-up time too short" in x.title] == [Severity.INFO]
    assert not any(
        "run-up" in t for t in _titles(_run({"H_RSC_RUNUP_TIME": 10, "H_RSC_RAMP_TIME": 5}, "heli"))
    )
    assert _run({"H_RSC_RUNUP_TIME": 1, "H_RSC_RAMP_TIME": 10}, "copter") == []


def test_autotune_on_settings_made_for_no_propeller():
    def found(mode=0, **params):
        base = {"INS_GYRO_FILTER": 20.0, "MOT_BAT_VOLT_MAX": 0.0, "ATC_ACCEL_Y_MAX": 27000.0}
        base |= {"ATC_ACCEL_R_MAX": 110000.0, "ATC_ACCEL_P_MAX": 110000.0}
        log = make_flight_log(
            {
                "MODE": [{"TimeUS": 0, "ModeNum": 5}, {"TimeUS": 30_000_000, "ModeNum": mode}],
                "EV": [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 60_000_000, "Id": 11}],
            },
            params=base | params,
            vehicle_kind="copter",
        )
        return [f for f in ParamAuditCheck().run(log) if "battery settings at" in f.title]

    (f,) = found(mode=15)  # 60455_0
    assert f.severity == Severity.WARN and "AutoTune began on them at t=30.0s" in f.explanation
    assert [f.severity for f in found()] == [Severity.INFO]
    assert not found(mode=15, INS_GYRO_FILTER=42.0)


def test_a_rate_gain_next_to_nothing_is_a_warning_whatever_the_hover():
    # Forum log 48434_0: P 0.01, no hover in the log to weigh it against.
    def severity(gain):
        params = {"ATC_RAT_RLL_P": gain, "ATC_RAT_PIT_P": 0.11}
        log = make_flight_log(params=params, vehicle_kind="copter")
        return [f.severity for f in ParamAuditCheck().run(log) if f.title == "Unusually low roll rate gain"]

    assert severity(0.01) == [Severity.WARN]
    assert severity(0.03) == [Severity.INFO]


def test_an_airspeed_estimate_far_over_the_gps_speed_is_wrong_not_flown():
    # Forum log 91518_0: no airspeed sensor, 41 m/s estimated while the GPS shows 14.
    from tests.helpers import build_series

    def titles(ground, back=None, **more):
        params = {"AIRSPEED_MAX": 22.0, "AIRSPEED_MIN": 9.0, "SCALING_SPEED": 15.0, "ARSPD_TYPE": 0.0, **more}
        log = _plane_log([40.0] * 300, params)
        speeds = [ground] * 200 + [ground if back is None else back] * 100
        gps = build_series(
            0.0, 10.0, I=[0] * 300, Spd=speeds, Status=[3] * 300, GCrs=[315.0] * 200 + [135.0] * 100
        )
        log = make_flight_log(
            {"CTUN": log.get("CTUN"), "STAT": log.get("STAT"), "EV": [{"TimeUS": 0, "Id": 10}], "GPS": gps},
            params=params,
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
        )
        found = [f for f in ParamAuditCheck().run(log) if "estimate runs" in f.title or "Flew far" in f.title]
        return [f.title for f in found]

    wrong = "The airspeed estimate runs far above the speed flown"
    assert titles(14.0) == [wrong]
    assert titles(14.0, ARSPD_TYPE=1.0, ARSPD_USE=0.0) == [wrong]
    assert titles(14.0, back=60.0) == ["Flew far above AIRSPEED_MAX"]  # a real wind: it helps on the way back
    assert titles(14.0, ARSPD_USE=0.0, ARSPD2_TYPE=1.0, ARSPD2_USE=1.0) == ["Flew far above AIRSPEED_MAX"]
    assert titles(31.0) == ["Flew far above AIRSPEED_MAX"]  # 9 m/s of wind ahead
    assert titles(14.0, ARSPD_TYPE=1.0, ARSPD_USE=1.0) == ["Flew far above AIRSPEED_MAX"]  # it was measured


def test_a_rangefinder_height_source_that_does_not_see_the_ground():
    # Forum log 137641_0: 0.05 m, "good", at 4.3 m by the barometer and the GPS.
    from tests.helpers import build_series

    def source(dist, gps_up=5.0, gps=True, high=5.0):
        n, up = 300, [0.0] * 50 + [5.0] * 125 + [high] * 125
        msgs = {
            "BARO": build_series(0.0, 10.0, Alt=[x + 0.01 * (i % 2) for i, x in enumerate(up)]),
            "RFND": build_series(
                0.0, 10.0, Dist=[dist if x else 0.05 for x in up], Stat=[4] * n, Orient=[25] * n
            ),
            "CTUN": build_series(0.0, 10.0, ThO=[0.4] * n),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 5_000_000, "Id": 28}],
        }
        if gps:
            alt = [100.0 + (gps_up if x else 0.0) for x in up]
            msgs["GPS"] = build_series(0.0, 10.0, Alt=alt, Status=[3] * n, Spd=[0.0] * n)
        log = make_flight_log(msgs, params={"EK3_SRC1_POSZ": 2, "AHRS_EKF_TYPE": 3}, vehicle_kind="copter")
        return [(f.title, f.severity) for f in ParamAuditCheck().run(log) if "height source" in f.title]

    noted = [("EKF height source is not the barometer", Severity.INFO)]
    assert source(0.05) == [
        ("The rangefinder is the EKF's height source and reads far too low", Severity.WARN)
    ]
    assert source(4.9) == noted
    assert source(1.0) == noted  # low over a hill or a roof the sensor is right
    assert source(1.0, high=10.0) != noted  # but not one that stays put while the craft climbs
    assert source(0.05, gps=False) == noted  # indoors nothing tells which of the two is wrong (119838_0)
    assert source(0.05, gps_up=0.5) == noted  # the barometer rose alone


@pytest.mark.parametrize(
    ("params", "on_gps"),
    [
        ({"AHRS_EKF_TYPE": 2, "EK2_ALT_SOURCE": 1, "EK2_GPS_TYPE": 0}, True),
        ({"AHRS_EKF_TYPE": 3, "EK3_ALT_SOURCE": 1, "EK3_GPS_TYPE": 0}, True),
        ({"AHRS_EKF_TYPE": 3, "EK3_SRC1_POSZ": 2, "EK3_SRC1_POSXY": 3}, True),
        # on optical flow it is what the setting was made for
        ({"AHRS_EKF_TYPE": 2, "EK2_ALT_SOURCE": 1, "EK2_GPS_TYPE": 3}, False),
        ({"AHRS_EKF_TYPE": 2, "EK2_ALT_SOURCE": 2}, False),
        ({"AHRS_EKF_TYPE": 2, "EK2_ALT_SOURCE": 0}, None),
        ({"AHRS_EKF_TYPE": 2, "EK3_ALT_SOURCE": 1}, None),  # not the EKF in use
    ],
)
def test_height_source_before_4_1(params, on_gps):
    found = [
        f
        for f in ParamAuditCheck().run(make_flight_log(params=params, vehicle_kind="copter"))
        if "height source" in f.title
    ]
    assert [f.severity for f in found] == ([] if on_gps is None else [Severity.INFO])
    if found:
        assert ("takes its position from the GPS" in found[0].explanation) is on_gps


def test_a_rate_gain_that_the_tuning_knob_set_to_zero():
    # Forum log 11018_0: TUNE 4 with TUNE_LOW and TUNE_HIGH 0 on Copter 3.3.3.
    params = {"RATE_RLL_P": 0.0, "RATE_PIT_P": 0.0, "FRAME": 2.0, "TUNE": 4.0}

    def told(param, value):
        knob = {"PTUN": build_series(0.0, 10.0, Param=[param] * 5, TunVal=[value] * 5)}
        log = make_flight_log(knob, params=params, vehicle_kind="copter")
        return ["PTUN" in f.explanation for f in ParamAuditCheck().run(log) if "gain is zero" in f.title]

    assert told(4, 0.0) == [True, True]
    assert told(49, 0.0) == [True, False]  # roll alone
    assert told(21, 0.0) == told(4, 0.15) == [False, False]  # the D gain; a knob that writes a real value


def test_a_battery_failsafe_without_a_level():
    none = {"BATT_MONITOR": 4.0, "BATT_FS_LOW_ACT": 2.0, "BATT_LOW_VOLT": 0.0, "BATT_LOW_MAH": 0.0}
    (f,) = _run(none)
    assert f.severity == Severity.INFO and "can never fire" in f.title
    for change in (
        {"BATT_FS_LOW_ACT": 0.0},
        {"BATT_LOW_VOLT": 14.0},
        {"BATT_LOW_MAH": 500.0},
        {"BATT_MONITOR": 0.0},
    ):
        assert _run(none | change) == []


def test_a_fence_without_a_kind():
    (f,) = _run({"FENCE_ENABLE": 1.0, "FENCE_TYPE": 0.0, "FENCE_ALT_MAX": 0.0})
    assert f.severity == Severity.INFO and "FENCE_TYPE is 0" in f.title
    assert _run({"FENCE_ENABLE": 0.0, "FENCE_TYPE": 0.0}) == []


def test_a_gps_height_source_says_how_far_it_left_the_barometer():
    # Forum log 128829_0: a hover 1 m up that the GPS height put 4 m under the ground.
    def text(low):
        n = 200
        log = make_flight_log(
            {
                "CTUN": build_series(0.0, 10.0, Alt=[0.0] * 50 + [low] * 150, BAlt=[0.0] * 50 + [1.0] * 150),
                "EV": [
                    {"TimeUS": 0, "Id": 10},
                    {"TimeUS": 500_000, "Id": 28},
                    {"TimeUS": n * 100_000, "Id": 11},
                ],
            },
            params={"EK3_SRC1_POSZ": 3},
            vehicle_kind="copter",
        )
        (f,) = [x for x in ParamAuditCheck().run(log) if x.title == "EKF height source is not the barometer"]
        return f.explanation

    assert "5.0 m below the barometer" in text(-4.0)
    assert "In this flight" not in text(0.5)
