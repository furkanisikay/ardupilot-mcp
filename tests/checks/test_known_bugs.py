"""Tests for the table of fixed ArduPilot bugs (findings of the firmware check)."""

from __future__ import annotations

import pytest

from ardupilot_mcp.checks.known_bugs import KNOWN_BUGS, SIGNS, WRAP_S, known_bug_findings
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, make_flight_log

N = 1200  # two minutes at 10 Hz
CRSF = [{"TimeUS": 0, "Message": "RC Protocol: CRSF"}]


def _flight(version, params=None, start_s=None, stops=False, kind=None, **messages):
    """Two minutes in the air in AUTO; ``stops`` leaves the disarm out, so the recording ends in the air."""
    kind = kind or ("plane" if "Plane" in version else "copter")
    zero = [0.0] * N
    log = make_flight_log(
        {
            "MODE": [{"TimeUS": 0, "ModeNum": 10}],
            "ARM": [{"TimeUS": 0, "ArmState": 1}]
            + ([] if stops else [{"TimeUS": int(119.95e6), "ArmState": 0}]),
            "STAT": build_series(0.0, 10.0, isFlying=[1] * N),
            "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=zero, Pitch=zero, Yaw=zero),
            "BARO": build_series(0.0, 10.0, Alt=[min(i, 300) / 10.0 for i in range(N)]),
            "IMU": build_series(
                0.0, 10.0, AccX=zero, AccY=zero, AccZ=[-9.8 - 0.1 * (i % 2) for i in range(N)]
            ),
            **messages,
        },
        params=params or {},
        vehicle_kind=kind,
        firmware_version=version,
    )
    log.meta.start_time_s, log.meta.duration_s = start_s, 119.9
    return [(f.severity, f.title) for f in known_bug_findings(log)]


def test_table_is_consistent():
    for bug in KNOWN_BUGS:
        assert bug.sign in SIGNS and bug.source.startswith("https://github.com/ArduPilot/")
        assert all(since < fixed for since, fixed in bug.releases.values())


def test_crsf_bug_is_a_note_and_a_warning_when_the_recording_stops_in_the_air():
    [(severity, title)] = _flight("ArduPlane V4.5.0 (abc)", MSG=CRSF)
    assert severity is Severity.INFO and title.startswith("ArduPlane 4.5.0 has a known bug")
    [(severity, title)] = _flight("ArduPlane V4.2.0 (abc)", MSG=CRSF, stops=True)
    assert severity is Severity.WARN and "stopped in the air, and ArduPlane 4.2.0" in title


def test_crsf_stop_off_target_needs_damaged_frames():
    """Banked away from its target at the end: a stop in the air counts when the channels had jumped, else it is a note."""
    zero = [0.0] * N
    att = build_series(
        0.0, 10.0, DesRoll=zero, Roll=[25.0 if i > 1180 else 0.0 for i in range(N)], DesPitch=zero, Pitch=zero
    )
    low = [880.0 if i % 200 < 3 and i else 1500.0 for i in range(N)]
    rc = build_series(0.0, 10.0, C1=low, C2=low, C3=low, C4=[1500.0] * N)
    flat = build_series(0.0, 10.0, **{f"C{i}": [1500.0] * N for i in range(1, 5)})
    old = "ArduPlane V4.2.1 (abc)"
    assert _flight(old, MSG=CRSF, stops=True, ATT=att, RCIN=rc)[0][0] is Severity.WARN
    assert _flight(old, MSG=CRSF, stops=True, ATT=att, RCIN=flat)[0][0] is Severity.INFO


def test_release_alone_says_nothing():
    assert _flight("ArduPlane V4.5.0 (abc)", stops=True) == []  # another receiver
    assert _flight("ArduPlane V4.5.0 (abc)", MSG=[{"TimeUS": 0, "Message": "RC Protocol: SBUS"}]) == []


@pytest.mark.parametrize(
    "version",
    [
        "ArduPlane V4.5.1 (abc)",  # fixed
        "ArduPlane V4.4.4 (abc)",  # before the bug
        "ArduPlane V4.5.0-beta2 (abc)",  # may be older than the bug
        "ArduPlane V4.2.1-dev (abc)",
        "SomeFork V4.5.0 (abc)",
    ],
)
def test_other_releases_are_left_alone(version):
    assert _flight(version, MSG=CRSF, stops=True, kind="plane") == []


def test_i2c_storm_speaks_only_with_a_stop_and_not_on_an_f7_board():
    chibios = [{"TimeUS": 0, "Message": "ChibiOS: 0997003f"}]
    old = "ArduPlane V3.9.8 (abc)"
    assert _flight(old, MSG=chibios) == []
    [(severity, title)] = _flight(old, MSG=chibios, stops=True)
    assert severity is Severity.WARN and "I2C" in title
    watchdog = [*chibios, {"TimeUS": 0, "Message": "WDG: T-3 SL0 FL0 FT0 FA0"}]
    assert _flight(old, MSG=watchdog)[0][0] is Severity.WARN
    f7 = [*chibios, {"TimeUS": 0, "Message": "KakuteF7 002A0033"}]
    assert _flight(old, MSG=f7, stops=True) == []


def _bdshot(version="ArduCopter V4.3.2 (abc)", mask=15.0, start=WRAP_S - 60.0, rpm_after=5000.0):
    esc = build_series(0.0, 10.0, RPM=[5000.0 if i <= 600 else rpm_after for i in range(N)], Instance=[0] * N)
    return _flight(version, {"SERVO_BLH_BDMASK": mask}, start, ESC=esc)


def test_bidirectional_dshot_at_the_timer_wrap():
    assert _bdshot()[0][0] is Severity.INFO
    [(severity, title)] = _bdshot(rpm_after=0.0)
    assert severity is Severity.WARN and "71.6 minutes" in title
    assert _bdshot(start=0.0, rpm_after=0.0) == []  # powered up just before
    assert _bdshot(mask=0.0, rpm_after=0.0) == []
    assert _bdshot("ArduCopter V4.3.6 (abc)", rpm_after=0.0) == []


def _ms5525(speeds, sensor=3.0):
    gps = build_series(0.0, 10.0, Spd=[20.0] * N, Status=[3] * N)
    arsp = build_series(0.0, 10.0, Airspeed=speeds)
    return _flight("ArduPlane V3.8.2 (abc)", {"ARSPD_TYPE": sensor, "ARSPD_USE": 1.0}, GPS=gps, ARSP=arsp)


def test_ms5525_driver():
    jumps = [45.0 if i % 100 == 50 else 20.0 for i in range(N)]
    assert _ms5525(jumps)[0][0] is Severity.WARN
    assert _ms5525([20.0] * N)[0][0] is Severity.INFO
    assert _ms5525(jumps, sensor=1.0) == []  # MS4525


def _landing(
    rudder=1850.0, stick=1500.0, heading=160.0, land=True, alt=5.0, version="ArduPlane V4.0.7 (abc)"
):
    down = [30.0 if 10 <= i < 1000 else 2.0 if i else 0.0 for i in range(N)]
    zero = [0.0] * N
    return _flight(
        version,
        {"GROUND_STEER_ALT": alt, "SERVO4_FUNCTION": 21.0},
        ATT=build_series(
            0.0, 10.0, Roll=zero, Pitch=zero, Yaw=[0.0 if i < 500 else heading for i in range(N)]
        ),
        BARO=build_series(0.0, 10.0, Alt=down),
        RCIN=build_series(0.0, 10.0, C4=[stick] * N),
        RCOU=build_series(0.0, 10.0, C4=[1500.0 if i < 1000 else rudder for i in range(N)]),
        CMD=[{"TimeUS": int(90e6), "CId": 21 if land else 16}],
    )


def test_old_course_in_the_landing():
    [(severity, title)] = _landing()
    assert severity is Severity.WARN and "steers back to the course of the takeoff" in title
    for quiet in ({"rudder": 1520.0}, {"stick": 1900.0}, {"heading": 5.0}):
        assert _landing(**quiet)[0][0] is Severity.INFO
    for none in ({"land": False}, {"alt": 0.0}, {"version": "ArduPlane V4.1.5 (abc)"}):
        assert _landing(**none) == []


def _transition(demand, version="ArduPlane V4.3.5 (abc)", state=4):
    tecs = build_series(0.0, 10.0, h=[100.0] * N, hdem=[demand] * N)
    return _flight(
        version, {"Q_ENABLE": 1.0}, TECS=tecs, CMD=[{"TimeUS": int(60e6), "CId": 3000, "Prm1": state}]
    )


def test_old_height_demand_after_do_vtol_transition():
    assert _transition(5.0)[0][0] is Severity.WARN
    assert _transition(95.0)[0][0] is Severity.INFO
    assert _transition(5.0, state=3) == []  # to the hover
    assert _transition(5.0, "ArduPlane V4.4.0 (abc)") == []


def _gps_yaw(wind=0.0, yaw_source=2.0, off=True, version="ArduCopter V4.5.4 (abc)"):
    xkf2 = build_series(0.0, 10.0, VWN=[wind] * N, VWE=[wind] * N, C=[0] * N)
    msg = [{"TimeUS": int(80e6), "Message": "RC7: GPSDisable HIGH"}] if off else []
    params = {"EK3_SRC1_YAW": yaw_source, "EK3_DRAG_BCOEF_X": 100.0}
    return _flight(version, params, XKF2=xkf2, MSG=msg)


def test_no_wind_estimate_with_gps_yaw():
    [(severity, title)] = _gps_yaw()
    assert severity is Severity.WARN and "No dead reckoning" in title
    assert _gps_yaw(off=False)[0][0] is Severity.INFO
    assert _gps_yaw(wind=1.5) == _gps_yaw(yaw_source=1.0) == _gps_yaw(version="ArduCopter V4.7.2 (abc)") == []


def _speed_after_takeoff(
    version="ArduCopter V4.2.2 (abc)", command=2.0, flown=8.0, first=22, wpnav=1000.0, modes=((0, 3),)
):
    return _flight(
        version,
        {"WPNAV_SPEED": wpnav},
        MODE=[{"TimeUS": int(t * 1e6), "ModeNum": m} for t, m in modes],
        CMD=[
            {"TimeUS": t, "CId": cid, "Prm1": 0.0, "Prm2": v}
            for t, cid, v in ((1_000_000, first, 0.0), (9_000_000, 178, command), (9_000_000, 16, 0.0))
        ],
        PSCN=build_series(0.0, 10.0, DVN=[0.0] * 100 + [flown] * (N - 100)),
        PSCE=build_series(0.0, 10.0, DVE=[0.0] * N),
    )


def test_speed_command_after_the_takeoff_is_lost():
    [(severity, title)] = _speed_after_takeoff()
    assert severity is Severity.WARN and "speed command was ignored" in title
    assert _speed_after_takeoff(flown=2.0)[0][0] is Severity.INFO
    assert _speed_after_takeoff(command=10.0) == []  # the same as WPNAV_SPEED
    # out of AUTO and back in: the mission starts at WPNAV_SPEED again, as it should
    assert _speed_after_takeoff(modes=((0, 3), (9.5, 5), (20, 3)))[0][0] is Severity.INFO
    assert _speed_after_takeoff(first=16) == []  # after a waypoint it works
    for version in ("ArduCopter V4.1.5 (abc)", "ArduCopter V4.5.0 (abc)"):
        assert _speed_after_takeoff(version) == []
