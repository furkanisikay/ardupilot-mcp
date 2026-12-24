"""Tests for the barometer-follows-throttle check."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.baro import BaroThrustCheck
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, make_flight_log

N = 1200  # 120 s at 10 Hz


def _log(baro_alt, gps_alt, throttle):
    msgs = {
        "GPS": build_series(0.0, 10.0, Alt=list(gps_alt), Status=[3] * N),
        "BARO": build_series(0.0, 10.0, Alt=list(baro_alt)),
        "CTUN": build_series(0.0, 10.0, ThO=list(throttle)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    return make_flight_log(msgs, vehicle_kind="copter")


def _flight(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / 10.0
    height = 20 + 3 * np.sin(t / 7.0)  # real height, the same for both sensors
    throttle = 0.4 + 0.15 * np.sign(np.sin(t / 3.0))  # punches up and down
    return t, height, throttle, rng


def test_barometer_that_follows_the_throttle_warns():
    # A cinewhoop's duct airflow: the baro reads ~15 m higher per full throttle (forum 145480).
    t, h, thr, rng = _flight()
    baro = h + 15.0 * thr + rng.normal(0, 0.3, N)
    gps = h + rng.normal(0, 0.8, N)
    f = BaroThrustCheck().run(_log(baro, gps, thr))
    assert [x.severity for x in f] == [Severity.WARN]
    assert f[0].evidence.samples["correlation"] > 0.6


def test_barometer_drifting_slowly_from_gps_is_fine():
    # Weather or temperature drift between the sensors is no thrust effect.
    t, h, thr, rng = _flight()
    baro = h + 0.1 * t + rng.normal(0, 0.3, N)
    gps = h + rng.normal(0, 0.8, N)
    assert BaroThrustCheck().run(_log(baro, gps, thr)) == []


def test_without_a_gps_fix_nothing_is_judged():
    # No 3D fix: no independent height to compare the barometer with.
    t, h, thr, rng = _flight()
    msgs = {
        "GPS": build_series(0.0, 10.0, Alt=list(h), Status=[1] * N),
        "BARO": build_series(0.0, 10.0, Alt=list(h + 15.0 * thr)),
        "CTUN": build_series(0.0, 10.0, ThO=list(thr)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    assert BaroThrustCheck().run(make_flight_log(msgs, vehicle_kind="copter")) == []


def test_gps_lag_in_hard_climbs_is_not_a_thrust_effect():
    # Throttle punches drive climbs; a GPS that lags 1 s makes baro - GPS follow the climb rate,
    # and so the throttle, with no airflow on the barometer at all.
    t = np.arange(N) / 10.0
    thr = 0.4 + 0.2 * np.sign(np.sin(t / 4.0))
    climb = 4.0 * (thr - 0.4)
    h = 20 + np.cumsum(climb) / 10.0
    gps = np.interp(t - 1.0, t, h)  # 1 s late
    assert BaroThrustCheck().run(_log(h, gps, thr)) == []


def _transition(ratio: float, *, kind: str = "plane", wind: float | None = 0.0, pitot=None):
    """Hover at 40 m, 60 s at 20 m/s in level flight, hover again; the baro is off by ratio * v^2 / 2g."""
    speed = np.where((np.arange(N) >= 300) & (np.arange(N) < 900), 20.0, 1.0)
    gps = np.full(N, 140.0)
    air = speed + (wind or 0.0) * (speed > 5)
    baro = 40.0 + ratio * air**2 / 19.6133
    msgs = {
        "GPS": build_series(0.0, 10.0, Alt=list(gps), Spd=list(speed), Status=[3] * N),
        "BARO": build_series(0.0, 10.0, Alt=list(baro)),
        "CTUN": build_series(0.0, 10.0, ThO=[0.5] * N),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    if wind is not None:
        msgs["ARSP"] = build_series(0.0, 10.0, Airspeed=pitot or list(air))
    return make_flight_log(msgs, vehicle_kind=kind)


def test_plane_barometer_that_steps_with_the_airspeed_warns():
    # 145846_0: the baro read about 20 m high in forward flight and the quadplane met the ground on its approach.
    f = BaroThrustCheck().run(_transition(0.8))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.WARN, "Barometer altitude changes with the airspeed")
    ]
    assert f[0].evidence.samples == {"altitude_step_m": 16.3, "pressure_ratio": 0.8, "speed_mps": 20.0}
    assert "16 m higher" in f[0].explanation and "BARO1_WCF_FWD (about -0.8" in f[0].recommendation


def test_plane_barometer_that_reads_low_in_flight_warns_too():
    f = BaroThrustCheck().run(_transition(-0.6))
    assert "12 m lower" in f[0].explanation and "about +0.6" in f[0].recommendation


def test_plane_barometer_factor_is_judged_against_the_air_not_the_ground():
    # A 12 m/s headwind: 0.38 of the pressure at 32 m/s would be 0.97 of that at the 20 m/s over the ground.
    assert BaroThrustCheck().run(_transition(0.38, wind=12.0)) == []
    (f,) = BaroThrustCheck().run(_transition(0.8, pitot=[7.0] * N))  # a blocked pitot tube
    assert f.evidence.samples["pressure_ratio"] == 0.8
    (f,) = BaroThrustCheck().run(_transition(0.8, wind=None))  # no airspeed sensor: no number to enter
    assert "about -" not in f.recommendation and "negative if it reads high" in f.recommendation


def test_plane_barometer_with_a_usual_pressure_error_is_clean():
    assert BaroThrustCheck().run(_transition(0.3)) == []


def test_copter_is_not_judged_by_its_airspeed():
    assert BaroThrustCheck().run(_transition(0.75, kind="copter")) == []


def _take_off(
    baro_jump: float,
    *,
    ekf_follows: bool = True,
    climb: float = 1.0,
    ground_drift: float = 0.0,
    start: float = 0.0,
    gps_lag: float = 0.0,
):
    """On the ground until 10 s, then a hover; the barometer reads ``baro_jump`` off from the spin-up for 5 s."""
    n = 300  # 30 s at 10 Hz
    t = np.arange(n) / 10.0
    height = climb * np.clip((t - 10.0) / 2.0, 0.0, 1.0)
    jump = np.where((t >= 10.0) & (t < 15.0), baro_jump, 0.0)
    msgs = {
        "GPS": build_series(
            0.0,
            10.0,
            Alt=list(100 + np.interp(t - gps_lag, t, height) + ground_drift * np.minimum(t, 10.0)),
            Status=[3] * n,
        ),
        "BARO": build_series(0.0, 10.0, Alt=list(height + jump)),
        "CTUN": build_series(
            0.0,
            10.0,
            ThO=list(np.where(t >= 10.0, 0.3, 0.0)),
            Alt=list(height + (jump if ekf_follows else 0.0)),
        ),
        "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 10_000_000, "Id": 28}],
    }
    for name in ("GPS", "BARO", "CTUN"):
        msgs[name] = msgs[name][round(start * 10) :]
    return BaroThrustCheck().run(make_flight_log(msgs, vehicle_kind="copter"))


def test_a_barometer_that_jumps_at_take_off_warns_when_the_height_follows():
    # Forum logs 133891_1 (up 7 m on a whoop) and 142695_2 (down 12 m).
    for jump in (8.0, -12.0):
        [f] = _take_off(jump)
        assert (f.severity, f.title) == (Severity.WARN, "Barometer altitude jumped as the propellers spun up")
        assert abs(f.evidence.samples["barometer_moved_m"] - jump) < 1.5
        assert abs(f.evidence.time_start_s - 10.0) < 0.5
    [f] = _take_off(-9.0, ekf_follows=False)  # 133248_0: the EKF took its height from the GPS
    assert f.severity == Severity.INFO


def test_a_usual_take_off_or_a_drifting_gps_is_no_barometer_jump():
    assert _take_off(-4.0) == []  # the ground effect EKF3 allows for
    assert _take_off(0.0, climb=30.0) == []  # a fast climb moves both
    assert _take_off(0.0, climb=20.0, gps_lag=1.2) == []  # the GPS altitude shows it 1.2 s later
    assert _take_off(8.0, ground_drift=1.0) == []  # the GPS altitude was not steady before take-off
    assert _take_off(8.0, start=8.5) == []  # half a second of ground is no reference (126872_5)


def test_barometer_at_half_the_standard_pressure_is_the_wrong_chip_type():
    # Forum log 55480_0: 499 hPa at 114 m, an MS5607 read as an MS5611.
    def run(pa, alt=114.0, status=3, kind="copter", **meta):
        msgs = {
            "GPS": build_series(0.0, 5.0, Alt=[alt] * 60, Status=[status] * 60),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 60, Press=[pa] * 60),
            "CTUN": build_series(0.0, 10.0, ThO=[0.0] * 60),
        }
        return BaroThrustCheck().run(make_flight_log(msgs, vehicle_kind=kind, **meta))

    (f,) = run(49933.0)
    assert "doubles the thrust" in f.explanation and "does not have the parameter" in f.recommendation
    assert "does not have" not in run(49933.0, params={"BARO_OPTIONS": 0.0})[0].recommendation
    (old,) = run(
        49933.0, firmware_version="ArduCopter V3.2.1 (36b405fb)"
    )  # 36836_0: no scaling with the air density yet
    assert "doubles" not in old.explanation and "tune again" not in old.recommendation
    (rc,) = run(49933.0, firmware_version="APM:Copter V3.4-rc2 (d5a5fa66)")
    assert "doubles the thrust" in rc.explanation
    (new,) = run(
        49933.0, firmware_version="ArduCopter V4.6.3 (3fc7011a)"
    )  # an H7 board takes the density from the height
    assert "boards such as F4" in new.explanation and "12% too small" in new.explanation
    assert len(run(50895.0, alt=60000.0)) == 1  # an altitude beyond the formula is no reference
    assert f.severity is Severity.INFO and "gains" in f.explanation and "BARO_OPTIONS" in f.recommendation
    assert "airspeed" in run(49933.0, kind="plane")[0].explanation
    assert len(run(50895.0, alt=0.0, status=1)) == 1  # no fix: sea level assumed
    assert run(100000.0) == [] and run(50000.0, alt=5500.0) == []  # the real pressure up there


def test_a_barometer_that_rises_as_the_motors_stop_warns_without_a_gps():
    # Forum log 121399_0: flown indoors, 9 m up within a second of the motors stopping.
    def found(rise, *, climb=0.0):
        n = 200  # the motors run from 5 to 15 s
        t = np.arange(n) / 10.0
        ran = (t >= 5.0) & (t < 15.0)
        msgs = {
            "BARO": build_series(0.0, 10.0, Alt=list(np.where(ran, -rise, 0.0))),
            "CTUN": build_series(0.0, 10.0, ThO=list(np.where(ran, 0.4, 0.0)), CRt=[climb] * n),
            "ATT": build_series(0.0, 10.0, Roll=[1.0] * n, Pitch=[0.0] * n),
            "RCOU": build_series(
                0.0, 10.0, **{f"C{i}": list(np.where(ran, 1500.0, 1000.0)) for i in range(1, 5)}
            ),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        params = {"FRAME_CLASS": 1.0, **{f"SERVO{i}_FUNCTION": 32.0 + i for i in range(1, 5)}}
        result = BaroThrustCheck().execute(make_flight_log(msgs, params=params, vehicle_kind="copter"))
        return [(f.title, f.severity) for f in result.findings]

    title = "Barometer altitude rose as the motors stopped"
    assert found(9.0) == [(title, Severity.WARN)]
    assert found(5.0) == [(title, Severity.INFO)]
    assert found(3.0) == []  # the ground effect the firmware expects
    assert found(9.0, climb=-2.5) == []  # it fell on: the height did change
