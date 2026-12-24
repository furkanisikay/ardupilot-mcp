"""Tests for the sensor presence & health check."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.sensors import (
    AIRSPEED_DEAD_TITLE,
    AIRSPEED_JUMP_TITLE,
    SensorsCheck,
    accel_shift_finding,
)
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from tests.helpers import build_series, interleave_instances, make_flight_log


def _run(messages=None, *, params=None):
    log = make_flight_log(messages or {}, params=params)
    return SensorsCheck().run(log)


# -- always runs (requires is empty) -----------------------------------------


def test_never_skipped_even_on_empty_log():
    # requires=set() => the check always runs, never SKIPPED.
    log = make_flight_log({})
    result = SensorsCheck().execute(log)
    assert result.status == CheckStatus.RAN


def test_empty_log_no_findings():
    assert _run({}) == []


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("sensors") is not None


# -- rangefinder -------------------------------------------------------------


def test_rangefinder_configured_no_data_warns():
    findings = _run({}, params={"RNGFND_TYPE": 10})
    rng = [f for f in findings if "Rangefinder" in f.title]
    assert len(rng) == 1
    assert rng[0].severity == Severity.WARN
    assert rng[0].evidence.samples["rngfnd_type"] == 10


def test_rangefinder_numbered_param_configured_no_data_warns():
    # Modern firmware uses RNGFND1_TYPE (as in ov09/ov10 with type 30).
    findings = _run({}, params={"RNGFND1_TYPE": 30})
    rng = [f for f in findings if "Rangefinder" in f.title]
    assert len(rng) == 1
    assert rng[0].severity == Severity.WARN
    assert rng[0].evidence.samples["rngfnd_type"] == 30


def test_rangefinder_configured_with_rfnd_no_finding():
    rfnd = build_series(0.0, 5.0, Dist=[1.2] * 10)
    findings = _run({"RFND": rfnd}, params={"RNGFND_TYPE": 10})
    rng = [f for f in findings if "Rangefinder" in f.title]
    assert rng == []


def test_rangefinder_configured_with_legacy_rngfnd_no_finding():
    rngfnd = build_series(0.0, 5.0, Dist1=[1.2] * 10)
    findings = _run({"RNGFND": rngfnd}, params={"RNGFND1_TYPE": 30})
    rng = [f for f in findings if "Rangefinder" in f.title]
    assert rng == []


def test_rangefinder_not_configured_no_finding():
    # TYPE = 0 (present but disabled) -> not configured.
    findings = _run({}, params={"RNGFND_TYPE": 0, "RNGFND1_TYPE": 0})
    assert [f for f in findings if "Rangefinder" in f.title] == []


def test_rangefinder_absent_param_no_finding():
    assert _run({}, params={}) == []


# -- GPS ---------------------------------------------------------------------


def test_gps_configured_no_data_warns():
    # An explicitly chosen receiver type (2 = uBlox) that never logs -> WARN.
    findings = _run({}, params={"GPS1_TYPE": 2})
    gps = [f for f in findings if "GPS" in f.title]
    assert len(gps) == 1
    assert gps[0].severity == Severity.WARN
    assert gps[0].evidence.samples["gps_type"] == 2


def test_default_auto_gps_type_without_gps_modes_is_info():
    # GPS1_TYPE=1 (AUTO) is the default even on craft that never had a GPS.
    gps = [f for f in _run({}, params={"GPS1_TYPE": 1}) if "GPS" in f.title]
    assert len(gps) == 1 and gps[0].severity == Severity.INFO


def test_default_auto_gps_type_with_gps_mode_flown_warns():
    log = make_flight_log({}, params={"GPS1_TYPE": 1}, flight_modes=["STABILIZE", "LOITER"])
    gps = [f for f in SensorsCheck().run(log) if "GPS" in f.title]
    assert len(gps) == 1 and gps[0].severity == Severity.WARN


def test_gps_configured_with_data_no_finding():
    gps_recs = build_series(0.0, 5.0, Status=[3] * 10, NSats=[12] * 10)
    findings = _run({"GPS": gps_recs}, params={"GPS_TYPE": 1})
    assert [f for f in findings if "GPS" in f.title] == []


def test_gps_not_configured_no_finding():
    findings = _run({}, params={"GPS_TYPE": 0})
    assert [f for f in findings if "GPS" in f.title] == []


# -- compass health ----------------------------------------------------------


def test_compass_all_healthy_no_finding():
    mag = build_series(0.0, 10.0, Health=[1] * 50, MagX=[100.0] * 50)
    findings = _run({"MAG": mag})
    assert [f for f in findings if "Compass" in f.title] == []


def test_compass_half_unhealthy_warns():
    # 50% Health=0 -> well above the 20% threshold.
    health = [1] * 25 + [0] * 25
    mag = build_series(0.0, 10.0, Health=health, MagX=[100.0] * 50)
    findings = _run({"MAG": mag})
    comp = [f for f in findings if "Compass" in f.title]
    assert len(comp) == 1
    assert comp[0].severity == Severity.WARN
    assert comp[0].evidence.samples["unhealthy_fraction"] >= 0.20
    assert comp[0].evidence.samples["mag_samples"] == 50


def test_compass_just_below_threshold_no_finding():
    # 10% unhealthy (<= 20%) -> no finding (conservative).
    health = [0] * 5 + [1] * 45
    mag = build_series(0.0, 10.0, Health=health, MagX=[100.0] * 50)
    findings = _run({"MAG": mag})
    assert [f for f in findings if "Compass" in f.title] == []


def test_compass_no_mag_no_finding():
    assert [f for f in _run({}) if "Compass" in f.title] == []


# -- combined ----------------------------------------------------------------


def test_multiple_faults_each_reported_once():
    health = [0] * 30 + [1] * 20  # 60% unhealthy
    mag = build_series(0.0, 10.0, Health=health, MagX=[100.0] * 50)
    findings = _run({"MAG": mag}, params={"RNGFND1_TYPE": 30, "GPS_TYPE": 2})
    titles = [f.title for f in findings]
    assert any("Rangefinder" in t for t in titles)
    assert any("GPS" in t for t in titles)
    assert any("Compass" in t for t in titles)
    assert len(findings) == 3
    assert all(f.severity == Severity.WARN for f in findings)


def test_gps_not_logged_by_log_bitmask_is_not_a_silent_receiver():
    # Forum log 145362_0: GPS1_TYPE=2 but LOG_BITMASK=2496217 has the GPS bit (2) off.
    log = make_flight_log({}, params={"GPS1_TYPE": 2, "LOG_BITMASK": 2496217}, vehicle_kind="copter")
    assert [f for f in SensorsCheck().run(log) if "GPS" in f.title] == []
    on = make_flight_log({}, params={"GPS1_TYPE": 2, "LOG_BITMASK": 2496217 | 4}, vehicle_kind="copter")
    assert [f.title for f in SensorsCheck().run(on)] == ["GPS configured but no data logged"]


def test_copter_rangefinder_not_logged_without_the_ctun_bit():
    # Copter logs RFND under MASK_LOG_CTUN (bit 4; ArduCopter/sensors.cpp).
    log = make_flight_log({}, params={"RNGFND1_TYPE": 8, "LOG_BITMASK": 0b1}, vehicle_kind="copter")
    assert [f for f in SensorsCheck().run(log) if "Rangefinder" in f.title] == []


def _gyros(*units, armed=True, field=None, params=None):
    """IMU log at 10 Hz for 20 s; each unit is a function time -> X rate in rad/s, ``field`` the angle the compass turned."""
    recs = []
    for inst, rate in enumerate(units):
        for i in range(200):
            x = rate(i / 10)
            recs.append({"TimeUS": i * 100_000, "I": inst, "GyrX": x, "GyrY": x / 2, "GyrZ": 0.0, "GH": 1})
    recs.sort(key=lambda r: r["TimeUS"])
    msgs = {"IMU": recs, "EV": [{"TimeUS": 0, "Id": 10}] if armed else [{"TimeUS": 0, "Id": 11}]}
    if field is not None:
        a = np.array([field(i / 10) for i in range(200)])
        msgs["MAG"] = build_series(
            0.0, 10.0, I=[0] * 200, MagX=200 * np.sin(a), MagY=-400 * np.sin(a), MagZ=447 * np.cos(a)
        )
    log = make_flight_log(msgs, params=params or {}, vehicle_kind="copter")
    return [f for f in SensorsCheck().run(log) if "Gyro" in f.title]


def test_a_gyro_that_claims_a_fast_turn_the_other_one_does_not_see():
    def still(t):
        return 0.01 * (int(t * 10) % 3)

    def stuck(t):
        return 4.5 if t >= 10 else still(t)

    (f,) = _gyros(still, stuck)
    assert (f.title, f.severity) == ("Gyro failed in flight (IMU1)", Severity.CRITICAL)
    (g,) = _gyros(still, lambda t: stuck(t) + still(t))  # both move: the log does not say which one lies
    assert g.title == "Gyro failed in flight (IMU0 or IMU1)"
    assert "IMU1 if the craft was steady then, IMU0 if it really turned" in g.explanation
    # A compass tells them apart: the field stays still, or it goes round with the craft.
    (g,) = _gyros(still, lambda t: stuck(t) + still(t), field=lambda t: 0.0)
    assert g.title == "Gyro failed in flight (IMU1)"
    (g,) = _gyros(still, lambda t: stuck(t) + still(t), field=lambda t: max(0.0, t - 10.0) * 5.03)
    assert g.title == "Gyro failed in flight (IMU0)"
    assert f.evidence.time_start_s == 10.0 and "health flag" in f.explanation
    (f,) = _gyros(still, stuck, armed=False)
    assert (f.title, f.severity) == ("Gyro failed on the ground (IMU1)", Severity.WARN)
    assert _gyros(still, lambda t: 4.5 if 10 <= t < 11 else still(t)) == []  # a knock, not a fault
    assert _gyros(still) == [] and _gyros(stuck, stuck) == []  # no second opinion; both see the turn
    assert _gyros(still, lambda t: float("nan")) == []


def test_a_gyro_that_is_switched_off_is_a_witness_and_no_suspect():
    # Forum log 103657_1: IMU1 of the board reads every turn with the opposite sign, and INS_USE is 0.
    def turn(t):
        return 2.0 + 0.01 * (int(t * 10) % 3) if t >= 10 else 0.01 * (int(t * 10) % 3)

    def mirrored(t):
        return -turn(t)

    assert _gyros(mirrored, turn, params={"INS_USE": 0.0, "INS_USE2": 1.0}) == []
    assert _gyros(turn, mirrored, params={"INS_USE": 1.0, "INS_USE2": 0.0}) == []
    (f,) = _gyros(mirrored, turn, params={"INS_USE": 1.0, "INS_USE2": 1.0})  # both fly the craft
    assert f.severity == Severity.CRITICAL
    (f,) = _gyros(mirrored, turn, mirrored, params={"INS_USE3": 0.0})  # it still measures: two against one
    assert f.title == "Gyro failed in flight (IMU1)"

    def still(t):
        return 0.01 * (int(t * 10) % 3)

    def stuck(t):
        return 9.0 if t >= 10 else still(t)

    (f,) = _gyros(stuck, still, params={"INS_USE2": 0.0})  # the only one in use fails
    assert (f.title, f.severity) == ("Gyro failed in flight (IMU0)", Severity.CRITICAL)
    (f,) = _gyros(
        still, stuck, lambda t: 3.0 + still(t), params={"INS_USE3": 0.0}
    )  # a bad spare hides nothing
    assert f.title == "Gyro failed in flight (IMU1)"


def test_the_gyro_that_froze_is_named_while_the_craft_really_spins():
    def spin(t):
        return 4.0 + 0.1 * (int(t * 10) % 3) if t >= 10 else 0.01 * (int(t * 10) % 3)

    (f,) = _gyros(spin, lambda t: 0.02)
    assert "(IMU1)" in f.title
    (f,) = _gyros(spin, spin, lambda t: 0.01 * (int(t * 10) % 2))  # not frozen, but alone against two
    assert "(IMU2)" in f.title


def test_an_unhealthy_compass_the_autopilot_does_not_use_is_information():
    # Forum log 103922_0: compass 3 is absent and COMPASS_USE3 is 0.
    mag = interleave_instances(
        "I",
        {
            0: build_series(0.0, 10.0, Health=[1] * 50, MagX=[100.0] * 50),
            1: build_series(0.0, 10.0, Health=[0] * 50, MagX=[0.0] * 50),
        },
    )
    for use, severity in ((0.0, Severity.INFO), (1.0, Severity.WARN)):
        (f,) = [f for f in _run({"MAG": mag}, params={"COMPASS_USE2": use}) if "Compass" in f.title]
        assert (f.title, f.severity) == ("Compass reported unhealthy (compass 2)", severity)


def test_an_airspeed_sensor_the_firmware_keeps_disabling():
    def found(*said, use=0.0, landed=None, back="Airspeed sensor 2 now OK. Re-enabled", **params):
        text = {True: "Airspeed sensor 2 failure. Disabling", False: back}
        again = [(landed, 11), (landed + 1.0, 10)] if landed else []
        log = make_flight_log(
            {
                "STAT": build_series(0.0, 10.0, isFlying=[0] * 100 + [1] * 900),
                "EV": [{"TimeUS": int(t * 1e6), "Id": i} for t, i in [(0, 10), *again]],
                "MSG": [{"TimeUS": int(t * 1e6), "Message": text[off]} for t, off in said]
                + [{"Message": text[True]}],
                "ARSP": build_series(0.0, 10.0, Airspeed=[7.0] * 1000),
                "GPS": build_series(0.0, 10.0, Spd=[14.0] * 1000, Status=[3] * 1000),
            },
            params={"ARSPD2_USE": use} | params,
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
        )
        return [f for f in SensorsCheck().run(log) if f.title.startswith("Airspeed sensor")]

    (f,) = found((20.0, True), (40.0, False), (50.0, True))  # 139620_0
    assert f.title == "Airspeed sensor 2 disabled in flight 2 times" and f.severity == Severity.WARN
    assert (f.evidence.time_start_s, f.evidence.time_end_s) == (20.0, 50.0)
    (f,) = found((20.0, True), use=1.0)  # 93970_0: once, and flown on without it
    assert f.title == "Airspeed sensor 2 disabled in flight: flown on without it for 80 s"
    assert "read 7 m/s (median) with 14 m/s over the ground" in f.explanation
    assert "flies on an estimate" in f.explanation
    assert "flies on an estimate" not in found((20.0, True), use=1.0, ARSPD_USE=1.0)[0].explanation
    assert not found((20.0, True), (35.0, False), use=1.0)  # taken back after 15 s
    gps = "Airspeed sensor 2, Re-enabled as GPS fall-back"
    assert not found((20.0, True), (35.0, False), use=1.0, back=gps)
    assert not found((20.0, True), use=1.0, landed=30.0)  # the next flight is not this one
    assert not found((20.0, True), (40.0, False))  # once: 121573_0, in its crash
    assert not found((2.0, True), (5.0, True), (20.0, True))  # the others on the ground


def test_an_accelerometer_that_does_not_average_one_g_in_flight():
    def found(second=-7.2, first=-9.8, height=5.0, seconds=60, roll=0.0, kind="copter", **params):
        n = seconds * 10
        imus = [
            {"TimeUS": i * 100_000, "I": k, "AccX": 0.0, "AccY": 0.0, "AccZ": -9.8 if i < 100 else z}
            for i in range(n)
            for k, z in ((0, first), (1, second))
        ]
        log = make_flight_log(
            {
                "IMU": imus,
                "ATT": build_series(0.0, 10.0, Roll=[roll] * n, Pitch=[0.0, 8.0] * (n // 2)),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 110 + [height] * (n - 110)),
                "EV": [{"TimeUS": 10_000_000, "Id": 10}],
            },
            params=params,
            vehicle_kind=kind,
        )
        return [f for f in SensorsCheck().run(log) if f.title.startswith("Accelerometer of IMU")]

    (f,) = found()  # forum log 113381_0; 54194_0 has it on its only IMU
    assert f.severity == Severity.WARN and f.title == "Accelerometer of IMU1 reads 2.6 m/s^2 off in flight"
    assert "landing it read 9.8" in f.explanation and "IMU0 9.8" in f.explanation
    assert found(kind="heli") and not found(kind="plane")
    assert not found(second=-9.0)  # the EKF can learn that
    assert not found(EK3_ACC_BIAS_LIM=2.8)
    assert not found(INS_USE2=0.0)  # switched off
    assert found(height=0.3)  # low or on the ground it has to read 1 g as well (136738_0)
    assert not found(seconds=25)  # too short to judge


def test_what_an_accelerometer_reads_after_the_crash_does_not_count():
    # Forum logs 53229_0, 105481_2: it lies on its side, but ATT shows another lean, so the vertical taken from it is wrong.
    def found(lost, jump=0.0):
        n, crash = 900, 400  # 40 s of flight, then 50 s armed on the ground
        side = [0.0] * crash + [-70.0 if lost else 0.0] * (n - crash)
        up = [-9.8] * crash + [-3.0] * (n - crash) if not jump else [-9.8] * n
        log = make_flight_log(
            {
                "IMU": build_series(0.0, 10.0, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=up),
                "ATT": build_series(
                    0.0, 10.0, Roll=side, DesRoll=[0.0] * n, Pitch=[0.0] * n, DesPitch=[0.0] * n
                ),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [5.0] * (n - 12) + [5.0 - jump] * 2),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            vehicle_kind="copter",
        )
        return [f for f in SensorsCheck().run(log) if "ccelerometer of" in f.title]

    assert not found(lost=True)
    assert found(lost=False)
    assert not found(
        lost=False, jump=60.0
    )  # 145616_1: a barometer that jumps at touchdown is no change of climb rate


def _shifted(first=-9.8, second=-9.8, before=-9.8, lane=0, vibe=(5.0, 5.0), since=30.0, ekf="XKF4", **params):
    """10 s on the ground, then 60 s of hover on which IMU0 and IMU1 read ``first`` and ``second``."""
    n = 700
    per_imu = [(i, k) for i in range(n) for k in (0, 1)]
    level = lambda i, k: before if i < 100 else (first, second)[k]  # noqa: E731
    return make_flight_log(
        {
            "IMU": [
                {"TimeUS": i * 100_000, "I": k, "AccX": 0.0, "AccY": 0.0, "AccZ": level(i, k)}
                for i, k in per_imu
            ],
            "VIBE": [
                {"TimeUS": i * 100_000, "IMU": k, "VibeX": vibe[k], "VibeY": 0.0, "VibeZ": vibe[k], "Clip": 0}
                for i, k in per_imu
            ],
            ekf: [
                {"TimeUS": i * 100_000, "C": k, "PI": lane if i > since * 10 else 0, "SV": 0.2, "SP": 0.2}
                | {"SM": 0.2, "SH": 2.0 if k == lane and 310 < i < 400 else 0.2}
                for i, k in per_imu
            ],
            "ATT": build_series(0.0, 10.0, Roll=[0.0] * n, Pitch=[0.0] * n),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 110 + [10.0] * (n - 110)),
            "EV": [{"TimeUS": 10_000_000, "Id": 10}],
            "MSG": [{"TimeUS": 31_500_000, "Message": "Vibration compensation ON"}],
        },
        params=params,
        vehicle_kind="copter",
    )


def test_an_accelerometer_right_at_rest_and_wrong_in_flight_is_vibration():
    # Forum log 84104_0: the board logs VIBE of its first IMU only, and the EKF switched to the second.
    report = diagnose(_shifted(second=-4.0, lane=1, vibe=(5.0, 0.0)))
    first = report.findings[0]
    assert (first.check_id, first.title) == (
        "vibration",
        "Vibration shifts the accelerometer of IMU1 by 5.8 m/s^2",
    )
    assert "EKF core 1 used it" in first.explanation and "first IMU only" in first.explanation
    height = next(f for f in report.findings if "(SH)" in f.title)
    assert first.title in height.explained_by
    note = next(f for f in report.findings if "vibration compensation" in f.title)
    assert first.title in note.explained_by and "VIBE is zero" in note.explanation
    # 113381_0, 87049_0, 89664_0: one the EKF never flew on explains nothing.
    spare = diagnose(_shifted(second=-4.0, lane=0, vibe=(5.0, 0.0)))
    f = next(f for f in spare.findings if "ccelerometer of IMU1" in f.title)
    assert f.check_id == "sensors" and "right at rest" in f.explanation
    assert "did not fly on it" in f.explanation and not any(f.title in g.explained_by for g in spare.findings)
    # 18350_0: in charge on the ground only. In the crash: for the last second only.
    for log in (_shifted(first=-4.0, lane=1, since=10.5), _shifted(second=-4.0, lane=1, since=69.0)):
        assert "did not fly on it" in accel_shift_finding(log).explanation
    # EKF2 has a mask of its own.
    old = _shifted(second=-4.0, ekf="NKF4", EK2_IMU_MASK=2.0, EK3_IMU_MASK=1.0)
    assert "EKF core 0 used it" in accel_shift_finding(old).explanation


def test_an_accelerometer_wrong_at_rest_too_is_its_calibration():
    (f,) = [f for f in diagnose(_shifted(first=-8.5, before=-8.5)).findings if "ccelerometer of" in f.title]
    assert f.check_id == "sensors" and "wrong at rest" in f.explanation and "Calibrate" in f.recommendation
    # The one the EKF flew on comes before a worse one it did not use.
    (f,) = [f for f in diagnose(_shifted(first=-8.5, second=-3.0)).findings if "ccelerometer of" in f.title]
    assert "IMU0" in f.title
    assert not [f for f in diagnose(_shifted()).findings if "ccelerometer of" in f.title]


def test_a_flight_that_ends_in_a_fall_does_not_make_its_accelerometer_faulty():
    def found(offset=0.0):
        level, fall = 230, 28  # 22 s at 40 m, then 2.8 s upside down in free fall
        n = 100 + level + fall
        z = [-9.8] * (100 + level) + [0.0] * fall
        height = [0.0] * 110 + [40.0] * (level - 10) + [40.0 - 4.9 * (i / 10.0) ** 2 for i in range(fall)]
        roll = [0.0] * (100 + level) + [180.0] * fall
        log = make_flight_log(
            {
                "IMU": build_series(0.0, 10.0, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=[a - offset for a in z]),
                "ATT": build_series(0.0, 10.0, Roll=roll, Pitch=[0.0] * n),
                "BARO": build_series(0.0, 10.0, Alt=height),
                "EV": [{"TimeUS": 10_000_000, "Id": 10}],
            },
            vehicle_kind="copter",
        )
        return [f for f in SensorsCheck().run(log) if f.title.startswith("Accelerometer of IMU")]

    assert not found()
    assert found(offset=-2.0)


def test_an_acrobatic_flight_averages_one_g_only_over_all_its_attitudes():
    az, roll = [], []
    for i in range(60 * 25):  # 4 s: 2.5 g upwards level, 0.5 g on its back, then a hover
        phase = i / 25 % 4
        az.append(-9.80665 * (2.5 if phase < 1 else 0.5 if phase < 2 else 1.0))
        roll.append(180.0 if 1 <= phase < 2 else 0.0)
    n = len(az)
    msgs = {
        "IMU": build_series(0.0, 25.0, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=az),
        "ATT": build_series(0.0, 25.0, Roll=roll, Pitch=[0.0] * n),
        "BARO": build_series(0.0, 25.0, Alt=list(np.minimum(np.arange(n) / 25 * 3.0, 30.0))),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    found = SensorsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
    assert not [f for f in found if f.title.startswith("Accelerometer")]


def test_a_log_that_never_armed_with_one_imu_still_gets_its_sensor_findings():
    n = 200
    msgs = {
        "IMU": build_series(0.0, 10.0, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=[-9.8] * n),
        "ATT": build_series(0.0, 10.0, Roll=[0.0] * n, Pitch=[0.0] * n),
        "BARO": build_series(0.0, 10.0, Alt=[0.1 * (i % 2) for i in range(n)]),
    }
    log = make_flight_log(msgs, params={"RNGFND1_TYPE": 10}, vehicle_kind="copter")
    assert [f.title for f in SensorsCheck().run(log)] == ["Rangefinder configured but no data logged"]
    # Copter 3.4 has no RFND message, only the reading in CTUN (10869_0).
    msgs["CTUN"] = build_series(0.0, 10.0, SAlt=[1.5] * n)
    assert not SensorsCheck().run(make_flight_log(msgs, params={"RNGFND_TYPE": 5}, vehicle_kind="copter"))


# -- readings no craft can produce -------------------------------------------


def _hover(
    height=None,
    gps=None,
    throttle=None,
    estimate=None,
    lane=None,
    params=None,
    armed=True,
    err=None,
    takeoff=None,
):
    """60 s of a copter at 10 Hz, 20 m up; each argument is a function time -> value."""
    t = np.arange(600) / 10

    def line(f, default):
        return [float((f or (lambda _: default))(x)) for x in t]

    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10 if armed else 11}],
        "BARO": build_series(0.0, 10.0, I=[0] * 600, Alt=line(height, 20.0)),
        "GPS": build_series(0.0, 10.0, I=[0] * 600, Alt=line(gps, 120.0), Spd=[0.0] * 600, Status=[3] * 600),
        "CTUN": build_series(
            0.0, 10.0, Alt=line(estimate, 20.0), DAlt=[20.0] * 600, ThO=line(throttle, 0.30)
        ),
        "XKF4": build_series(0.0, 10.0, C=[0] * 600, PI=[int(x) for x in line(lane, 0)]),
    }
    if err is not None:
        msgs["ERR"] = [{"TimeUS": int(err * 1e6), "Subsys": 18, "ECode": 4}]
    if takeoff is not None:
        msgs["EV"].append({"TimeUS": int(takeoff * 1e6), "Id": 28})
    log = make_flight_log(msgs, params=params or {}, vehicle_kind="copter")
    return [f for f in SensorsCheck().run(log) if f.title == "Barometer height jumped in flight"]


def _spike(by, seconds=0.1):
    return lambda t: 20.0 + (by if 30.0 <= t < 30.0 + seconds else 0.0)


def test_a_barometer_value_no_craft_can_reach():
    # Forum logs 51345_0 (one value 2214 m down, the EKF changed its core) and 126100_0 (5106 m up, the throttle closed).
    (f,) = _hover(_spike(-2200.0), lane=lambda t: 2 if 30.2 <= t < 30.4 else 0)
    assert f.severity == Severity.WARN and "the EKF changed its primary core" in f.explanation
    assert f.evidence.samples["jumps"] == 1 and abs(f.evidence.samples["jump_m"]) == 2200.0
    (f,) = _hover(_spike(5000.0), throttle=lambda t: 0.2 if 30.2 <= t < 30.6 else 0.35)
    assert f.severity == Severity.WARN and "from 0.35 to 0.20" in f.explanation
    (f,) = _hover(_spike(-2200.0))  # 132168_1: nothing came of it
    assert f.severity == Severity.INFO and "did not answer" in f.explanation
    (f,) = _hover(_spike(-2200.0), lane=lambda t: 2 if 30.2 <= t < 30.4 else 0, params={"BARO_PRIMARY": 1.0})
    assert f.severity == Severity.INFO and "takes its height from barometer 2" in f.explanation
    assert not _hover(_spike(20.0))  # what propeller wash and gusts do
    assert not _hover(_spike(-2200.0), armed=False)
    # A fast climb both sensors see is none, and neither is the impact that ends it.
    climb = [lambda t, base=b: base + 60.0 * min(max(t - 20.0, 0.0), 10.0) for b in (20.0, 120.0)]
    assert not _hover(climb[0], gps=climb[1])


def test_a_barometer_the_firmware_called_unhealthy_jumped_before_the_takeoff_too():
    # Forum log 63992_0: jumps from the arming on, ERR BARO unhealthy, and a radio failsafe on the ground after it.
    def twice(t):
        return _spike(-2200.0)(t) + (-2200.0 if 5.0 <= t < 5.1 else 0.0)

    (f,) = _hover(twice, err=31.0, takeoff=10.0)
    assert f.severity == Severity.WARN and "ERR BARO" in f.explanation
    assert 4.5 <= f.evidence.time_start_s <= 5.0
    (f,) = _hover(_spike(-2200.0), err=50.0, takeoff=10.0)
    assert f.severity == Severity.INFO and "ERR BARO" not in f.explanation


def test_a_barometer_step_that_moved_the_copter():
    # Forum log 20157_0: 9 m in 0.3 s in a steady hover; the throttle closed and the copter sank into the ground.
    step = _spike(9.0, 1.2)
    felt = {
        "throttle": lambda t: 0.22 if 30.3 <= t < 31.5 else 0.30,
        "estimate": lambda t: 21.2 if 30.5 <= t < 32.0 else 20.0,
    }
    (f,) = _hover(step, **felt)
    assert f.severity == Severity.WARN and "followed it by up to 1.2 m" in f.explanation
    assert not _hover(step)
    assert not _hover(step, throttle=felt["throttle"])  # the estimate did not follow
    assert not _hover(step, gps=lambda t: 126.0 if t >= 30.0 else 120.0, **felt)  # it really climbed
    assert not _hover(step, params={"BARO_PRIMARY": 1.0}, **felt)  # the height came from another one
    # 111390_0: a barometer that wanders by metres all the time.
    assert not _hover(lambda t: step(t) + 2.0 * (int(t * 10) % 2), **felt)


def test_an_ekf_that_answers_a_barometer_jump_names_it():
    from ardupilot_mcp.checks.sensors import BARO_JUMP_TITLE
    from ardupilot_mcp.checks.util import make_finding
    from ardupilot_mcp.consequences import link_to_barometer_jump

    def explained(title, start, severity=Severity.WARN):
        span = {"time_start_s": 30.0, "time_end_s": 30.2}
        jump = make_finding("sensors", severity, BARO_JUMP_TITLE, "x.", **span)
        f = make_finding("ekf", Severity.INFO, title, "x.", time_start_s=start)
        link_to_barometer_jump([f, jump])
        return f.explained_by

    assert explained("EKF primary core changed (lane switch)", 30.4) == [BARO_JUMP_TITLE]
    assert explained("EKF height variance (SH) (core 1)", 30.5) == [BARO_JUMP_TITLE]
    assert not explained("EKF height variance (SH) (core 1)", 40.0)
    assert not explained("EKF velocity variance (SV) (core 1)", 30.5)
    assert not explained(
        "EKF height variance (SH) (core 1)", 30.5, Severity.INFO
    )  # 47984_0: a jump that did nothing


def test_a_rangefinder_that_calls_zero_a_good_distance_in_the_air():
    # Forum log 86311_1: RNGFND1_MIN_CM 0, and the mission's landing climbed to 50 m.
    def found(
        dist=0.0, status=4, up=20.0, target=lambda t: 6.0 + max(0.0, t - 20.0), mode=3, old=False, **params
    ):
        t = np.arange(600) / 10
        readings = {"Dist": [dist if x >= 10 else 5.0 for x in t], "Stat": [status] * 600}
        if old:  # 3.6 to 4.0: two sensors in one record, the second one absent here
            fields = {f"{k}1": v for k, v in readings.items()} | {"Orient1": [25] * 600}
            fields |= {k: [0] * 600 for k in ("Dist2", "Stat2", "Orient2")}
        else:
            fields = readings | {"Instance": [0] * 600}
        log = make_flight_log(
            {
                "EV": [{"TimeUS": 0, "Id": 10}],
                "MODE": [{"TimeUS": 0, "ModeNum": mode, "Mode": mode}],
                "BARO": build_series(0.0, 10.0, I=[0] * 600, Alt=[0.0 if x < 5 else up for x in t]),
                "CTUN": build_series(0.0, 10.0, Alt=[up] * 600, DAlt=[target(x) for x in t]),
                "RFND": build_series(0.0, 10.0, **fields),
            },
            params=({"RNGFND_MIN_CM": 0.0} if old else {"RNGFND1_TYPE": 20.0, "RNGFND1_MIN_CM": 0.0})
            | params,
            vehicle_kind="copter",
        )
        return [f for f in SensorsCheck().run(log) if f.title.startswith("Rangefinder reads zero")]

    (f,) = found()
    assert (
        f.severity == Severity.WARN and "(RNGFND1_MIN_CM is 0)" in f.title and "rose by 40 m" in f.explanation
    )
    assert "WPNAV_RFND_USE to 0" in found(WPNAV_RFND_USE=1.0)[0].recommendation
    assert [f.severity for f in found(WPNAV_RFND_USE=0.0)] == [Severity.INFO]
    assert [f.severity for f in found(WP_RFND_USE=0.0)] == [Severity.INFO]  # its name from 4.7 on
    assert [f.severity for f in found(target=lambda t: 6.0)] == [Severity.INFO]
    assert [f.severity for f in found(mode=5)] == [Severity.INFO]  # the pilot climbed in Loiter
    assert not found(status=2) and not found(dist=0.2) and not found(up=1.0)
    assert "(RNGFND_MIN_CM is 0)" in found(old=True)[0].title and not found(old=True, dist=0.2)


def test_a_rangefinder_whose_distance_does_not_follow_the_height():
    # Forum log 120288_0: 16 m on the ground, 67 m at 22 m, and the landing never slowed down.
    def found(
        read,
        up=lambda t: 15 + 10 * np.sin(t / 5),
        gps=1.0,
        speed=0.0,
        status=4,
        kind="copter",
        fields=None,
        **params,
    ):
        t = np.arange(900) / 10
        height = np.where(t < 3, 0.0, up(t))
        dist = np.array([read(h) for h in height])
        rfnd = (
            {"Dist": list(dist), "Stat": [status] * 900, "Orient": [25] * 900}
            if fields is None
            else {k: ([v] * 900 if v != "dist" else list(dist)) for k, v in fields.items()}
        )
        log = make_flight_log(
            {
                "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 3_000_000, "Id": 28}],
                "BARO": build_series(0.0, 10.0, Alt=list(height)),
                "GPS": build_series(
                    0.0, 10.0, Alt=list(100 + gps * height), Spd=[speed] * 900, Status=[3] * 900
                ),
                "RFND": build_series(0.0, 10.0, **rfnd),
            },
            params={"RNGFND1_TYPE": 20.0, "RNGFND1_MAX_CM": 9500.0} | params,
            vehicle_kind=kind,
        )
        return [
            f for f in SensorsCheck().run(log) if f.title == "Rangefinder distance does not follow the height"
        ]

    (f,) = found(lambda h: 4 + 3 * h)
    assert (
        f.severity == Severity.WARN and "hard landing" in f.explanation and "RNGFND1_TYPE" in f.recommendation
    )
    assert found(lambda h: 0.05)  # stuck
    assert found(lambda h: 4 + 3 * h, kind="plane")[0].severity == Severity.INFO
    old = {"Dist1": "dist", "Stat1": 4, "Orient1": 25, "Dist2": 0.0, "Stat2": 0, "Orient2": 0}
    assert found(lambda h: 0.05, fields=old)  # one record for two sensors, up to 4.0
    assert not found(lambda h: h + 0.2) and not found(lambda h: 0.8 * h)
    assert not found(lambda h: 0.05, speed=5.0)  # following the terrain
    assert not found(lambda h: 0.05, gps=0.0)  # the barometer alone moved
    assert not found(lambda h: 96.0, status=3) and not found(lambda h: 0.0)
    assert not found(
        lambda h: 7.0, RNGFND1_MAX_CM=700.0, up=lambda t: 30 + 10 * np.sin(t / 5)
    )  # out of its reach
    assert not found(lambda h: 0.05, fields={"Dist": "dist", "Stat": 4, "Orient": 0})  # it looks ahead


def _plane_airspeed(airspeed, ground=lambda t: 25.0, qtun=False, healthy=1, arsp=None, **params):
    t = np.arange(600) / 10
    msgs = {
        "STAT": build_series(0.0, 10.0, isFlying=[1] * 600),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "GPS": build_series(0.0, 10.0, I=[0] * 600, Spd=[ground(x) for x in t], Status=[3] * 600),
        "ARSP": build_series(0.0, 10.0, I=[0] * 600, Airspeed=[airspeed(x) for x in t], H=[healthy] * 600),
    }
    for rec in msgs["ARSP"]:
        rec.update(arsp or {})
    if qtun:
        msgs["QTUN"] = build_series(0.0, 10.0, ThO=[0.4] * 600)
    log = make_flight_log(msgs, params=params, vehicle_type="ArduPlane", vehicle_kind="plane")
    return [f for f in SensorsCheck().run(log) if f.title in (AIRSPEED_JUMP_TITLE, AIRSPEED_DEAD_TITLE)]


def test_an_airspeed_sensor_in_use_that_reads_next_to_nothing():
    # Forum log 79903_1: 2.4 m/s all flight at 16 m/s over the ground, with a sensor that was not connected.
    (f,) = _plane_airspeed(lambda t: 2.4, ARSPD_USE=1.0)
    assert (f.title, f.severity) == (AIRSPEED_DEAD_TITLE, Severity.CRITICAL)
    (f,) = _plane_airspeed(lambda t: 0.0, healthy=0, ARSPD_USE=1.0)  # 64456_0: the driver says so itself
    assert f.severity == Severity.WARN
    assert not _plane_airspeed(lambda t: 2.4, ARSPD_USE=0.0)
    assert _plane_airspeed(lambda t: 2.4, arsp={"U": 1, "Pri": 0}, ARSPD_USE=1.0)
    assert not _plane_airspeed(lambda t: 2.4, arsp={"U": 0}, ARSPD_USE=2.0)  # used at zero throttle only
    assert not _plane_airspeed(lambda t: 2.4, arsp={"Pri": 1}, ARSPD_USE=1.0)  # flies on the other one
    assert not _plane_airspeed(lambda t: 13.0, ARSPD_USE=1.0)  # 12 m/s of wind from behind
    assert not _plane_airspeed(lambda t: 2.4, ground=lambda t: 4.0, ARSPD_USE=1.0)  # standing in the wind


def test_an_airspeed_that_jumps_while_the_ground_speed_stays():
    # Forum logs 32941_0 (falls to zero for one sample, over and over) and 143068_0 (the same with ARSPD_USE 0).
    def drops(t):
        return 0.0 if round(t * 10) % 50 == 25 else 25.0

    (f,) = _plane_airspeed(drops, ARSPD_USE=1.0)
    assert f.severity == Severity.WARN and f.evidence.samples["jumps"] == 12
    (f,) = _plane_airspeed(drops, ARSPD_USE=0.0)
    assert f.severity == Severity.INFO and "did not fly on it" in f.explanation
    assert not _plane_airspeed(drops, qtun=True)  # the wash of the lift motors
    assert not _plane_airspeed(lambda t: 0.0 if 30 <= t < 30.1 else 25.0)  # once
    assert not _plane_airspeed(lambda t: 25.0 + 8.0 * np.sin(t))  # gusts and turns

    def rush(t):
        return 25.0 if int(t / 2.5) % 2 else 10.0

    assert not _plane_airspeed(rush, ground=rush)  # the GPS sees it too


def _accels(*units, params=None, lean=lambda t: 0.0):
    """Copter in flight at 10 Hz for 20 s; each unit is a function time -> (x, y, z) in m/s^2."""
    recs = [
        {"TimeUS": i * 100_000, "I": n, "AccX": a[0], "AccY": a[1], "AccZ": a[2]}
        for i in range(200)
        for n, unit in enumerate(units)
        for a in [unit(i / 10)]
    ]
    log = make_flight_log(
        {
            "IMU": recs,
            "EV": [{"TimeUS": 0, "Id": 10}],
            "ATT": build_series(
                0.0,
                10.0,
                Roll=[lean(i / 10) for i in range(200)],
                **dict.fromkeys(("DesRoll", "Pitch", "DesPitch"), [0.0] * 200),
            ),
        },
        params={"EK3_ENABLE": 1.0, "EK3_IMU_MASK": 3.0} | (params or {}),
        vehicle_kind="copter",
    )
    return [f for f in SensorsCheck().run(log) if f.title.startswith("Accelerometer of IMU")]


def test_an_accelerometer_that_fails_in_flight():
    # Forum logs 26675_0 (stuck at 179, 182, 175 m/s^2) and 53229_0 (off by 8, 7 and -7 from one moment on).
    def good(t):
        return 0.0, 0.0, -9.8

    def bad(t):
        return (8.0, 7.0, -17.0) if t >= 10 else good(t)

    (f,) = _accels(good, bad)
    assert (f.title, f.severity) == ("Accelerometer of IMU1 failed", Severity.WARN)
    assert f.evidence.time_start_s == 10.0 and f.evidence.samples["ekf_core"] == 1
    (f,) = _accels(good, good, bad)  # 128352_0: no core runs on the third unit
    assert f.severity == Severity.INFO and "ekf_core" not in f.evidence.samples
    assert not _accels(good, bad, params={"INS_USE2": 0.0})
    assert not _accels(good, lambda t: bad(t) if t < 12 else good(t))  # a knock
    assert not _accels(bad, bad) and not _accels(bad)
    assert not _accels(good, bad, lean=lambda t: 120.0 if t >= 9 else 0.0)  # 81739_0: after control was lost


def test_a_rangefinder_under_its_minimum_leaves_optical_flow_without_a_height():
    def found(status=2, seconds=10, orient=25, height=0.0, **params):
        n = seconds * 10
        log = make_flight_log(
            {
                "EV": [{"TimeUS": 0, "Id": 10}],
                "RFND": build_series(
                    0.0,
                    10.0,
                    Instance=[0] * n,
                    Dist=[0.13] * n,
                    Stat=[2] * (n - 1) + [status],
                    Orient=[orient] * n,
                ),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 20 + [height] * (n - 20)),
            },
            params={"RNGFND1_TYPE": 19.0, "RNGFND1_MIN_CM": 30.0, "EK3_SRC1_VELXY": 5.0} | params,
        )
        return [f for f in SensorsCheck().run(log) if "optical flow has no height" in f.title]

    (f,) = found()  # 74277_4
    assert (
        f.severity == Severity.WARN and "0.13 m or less, under the 0.30 m of RNGFND1_MIN_CM" in f.explanation
    )
    assert f.title.startswith("Rangefinder too close to the ground")
    assert found(height=4.0)[0].title.startswith("Rangefinder reads under its minimum in flight")  # 144337_0
    assert not found(orient=0)  # it looks ahead
    assert not found(status=4)  # it read a distance it may use
    assert not found(seconds=3)
    assert not found(EK3_SRC1_VELXY=3.0)  # GPS gives the speed


def test_a_craft_flown_without_gps_sources_needs_no_gps_data():
    def found(**params):
        return [f.title for f in _run({}, params={"GPS_TYPE": 2.0, "AHRS_EKF_TYPE": 3.0} | params)]

    assert found() == found(EK3_SRC1_POSXY=3.0, EK3_SRC1_VELXY=3.0) == ["GPS configured but no data logged"]
    assert found(EK3_SRC1_POSXY=0.0, EK3_SRC1_VELXY=5.0) == []  # 115549_1: optical flow
    assert found(EK3_SRC1_VELXY=5.0, EK3_SRC2_VELXY=3.0) != []  # GPS on the second source set


def test_an_optical_flow_sensor_that_shows_the_turning_of_the_craft_too_large():
    # Forum log 102698_0: a HereFlow at scaler 0 showed 1.16 times the rate of the gyro on both axes.
    n = 1200
    t = np.arange(n) / 20.0
    body_x, body_y = 0.3 * np.sin(3 * t), 0.3 * np.sin(2.3 * t)
    north = 2.0 * np.sin(0.5 * t)  # 10 m up and heading north, so flowY carries north/10

    def run(scale_x, scale_y, noise=0.0, **params):
        shake = noise * np.random.default_rng(1).standard_normal(n)
        messages = {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 20.0, isFlying=[1.0] * n),
            "BARO": build_series(0.0, 20.0, Alt=[0.0] + [10.0] * (n - 1)),
            "XKF1": build_series(0.0, 20.0, C=[0] * n, VN=north.tolist(), VE=[0.0] * n, Yaw=[0.0] * n),
            "OF": build_series(
                0.0,
                20.0,
                Qual=[100.0] * n,
                flowX=(scale_x * body_x + shake).tolist(),
                flowY=(scale_y * (body_y + north / 10.0) + shake).tolist(),
                bodyX=body_x.tolist(),
                bodyY=body_y.tolist(),
            ),
        }
        log = make_flight_log(messages, params=params, vehicle_kind="copter")
        return [f for f in SensorsCheck().run(log) if "Optical flow scale" in f.title]

    (f,) = run(1.16, 1.16, EK3_SRC1_VELXY=5)
    assert f.severity == Severity.WARN and "FLOW_FXSCALER -138 and FLOW_FYSCALER -138" in f.recommendation
    (f,) = run(1.5, 1.5, EK3_SRC1_VELXY=3, FLOW_FXSCALER=200, FLOW_FYSCALER=200)  # 39349_0
    assert f.severity == Severity.INFO and "FLOW_FXSCALER -200" in f.recommendation
    assert not run(1.0, 1.0) and not run(0.7, 0.7)  # a late picture reads small as well
    assert not run(1.2, 2.0)  # one lens serves both axes
    assert not run(1.2, 1.2, noise=1.0)
