"""Tests for the incident timeline (onset / impact ordering)."""

from __future__ import annotations

import pytest

from ardupilot_mcp.checks.attitude import LATE_LOOP_TITLE, SLOW_RATE_TITLE, SLUGGISH_TITLE
from ardupilot_mcp.checks.power import VCC_LOW_TITLE, VCC_UNSTABLE_TITLE
from ardupilot_mcp.checks.util import make_finding
from ardupilot_mcp.flights import flights
from ardupilot_mcp.model import Severity
from ardupilot_mcp.orchestrator import _build_summary, diagnose
from ardupilot_mcp.timeline import (
    END_ARMED_LABEL,
    END_DIVE_LABEL,
    HIT_LABEL,
    _ended_the_flight,
    build_timeline,
    leading_finding,
)
from tests.helpers import build_series, make_flight_log

ARMED = [{"TimeUS": 5_000_000, "Id": 10}]


def _crash_log():
    n = 900  # 90 s at 10 Hz
    vibe_z = [10.0] * 400 + [75.0] * 500  # vibration from t=40 s
    roll = [0.0] * 610 + [80.0] * 290  # tumbles after the crash at t=60 s
    return make_flight_log(
        {
            "EV": ARMED,
            "VIBE": build_series(0.0, 10.0, VibeX=[5.0] * n, VibeY=[5.0] * n, VibeZ=vibe_z),
            "ATT": build_series(
                0.0,
                10.0,
                DesRoll=[0.0] * n,
                Roll=roll,
                DesPitch=[0.0] * n,
                Pitch=[0.0] * n,
                DesYaw=[0.0] * n,
                Yaw=[0.0] * n,
            ),
            "ERR": [{"TimeUS": 60_000_000, "Subsys": 12, "ECode": 1}],
        },
        vehicle_kind="copter",
    )


def test_onset_precedes_impact_and_consequences_are_flagged():
    rep = diagnose(_crash_log())
    inc = rep.incident
    assert inc is not None
    assert inc.impact_s == 60.0 and "CRASH_CHECK" in (inc.impact_basis or "")
    assert inc.onset_s == 40.0 and inc.first_anomaly_check_id == "vibration"
    att = [f for f in rep.findings if f.check_id == "attitude"]
    assert att and all(f.after_impact for f in att)
    vib = [f for f in rep.findings if f.check_id == "vibration"]
    assert vib and not any(f.after_impact for f in vib)
    # Consequences are listed after everything else.
    assert rep.findings[-1].after_impact
    assert "Leading event while armed" in rep.summary_text


def test_timeline_phases_are_ordered():
    log = _crash_log()
    tl = build_timeline(log, diagnose(log).findings)
    phases = [e.phase for e in tl.events if e.time_s is not None]
    order = ["before_onset", "onset", "after_onset", "impact", "after_impact"]
    assert phases == sorted(phases, key=order.index)
    assert any(e.phase == "impact" for e in tl.events)


def test_clean_log_has_no_incident():
    n = 100
    log = make_flight_log(
        {
            "EV": ARMED + [{"TimeUS": 9_000_000, "Id": 11}],
            "VIBE": build_series(0.0, 10.0, VibeX=[5.0] * n, VibeY=[5.0] * n, VibeZ=[9.0] * n),
        }
    )
    assert diagnose(log).incident is None


def test_log_ending_armed_is_the_impact():
    n = 300
    log = make_flight_log({"EV": ARMED, "ATT": build_series(0.0, 10.0, Roll=[0.0] * n)})
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.log_ended_armed
    assert tl.impact_basis == "log ended while armed"
    assert tl.impact_s is not None and abs(tl.impact_s - 29.9) < 1e-6
    # The file goes on, but a corrupt block stopped the reading: nothing says how the flight ended (forum log 69170).
    log.meta.end_unread = True
    assert build_timeline(log, diagnose(log).findings).impact_s is None
    # Nor does a plane that happened to sink where the reading stopped end in a dive there.
    sinking = build_series(0.0, 5.0, Spd=[20.0] * 150, VZ=[6.0] * 150, Status=[3] * 150)
    plane = make_flight_log(
        {"EV": ARMED, "GPS": sinking, "ATT": build_series(0.0, 10.0, Roll=[0.0] * n)}, vehicle_kind="plane"
    )
    plane.meta.end_unread = True
    assert build_timeline(plane, diagnose(plane).findings).impact_s is None


def test_log_ending_armed_on_the_ground_is_not_an_impact():
    # Forum log 145787_1: armed for 4 s on the bench, altitude within 0.2 m, no ground speed.
    n = 300
    baro = build_series(0.0, 10.0, Alt=[0.1 * (i % 3) for i in range(n)])
    gps = build_series(0.0, 5.0, Status=[3] * 150, NSats=[12] * 150, HDop=[0.8] * 150, Spd=[0.05] * 150)
    log = make_flight_log(
        {"EV": ARMED, "BARO": baro, "GPS": gps, "ATT": build_series(0.0, 10.0, Roll=[0.0] * n)}
    )
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.log_ended_armed and tl.impact_s is None
    assert any("never left the ground" in c for c in tl.caveats)
    # The same log with a climb is a flight that stopped recording.
    climb = build_series(0.0, 10.0, Alt=[i * 0.05 for i in range(n)])
    log = make_flight_log(
        {"EV": ARMED, "BARO": climb, "GPS": gps, "ATT": build_series(0.0, 10.0, Roll=[0.0] * n)}
    )
    assert build_timeline(log, diagnose(log).findings).impact_basis == "log ended while armed"


def test_flight_long_conditions_are_not_the_onset():
    from ardupilot_mcp.checks.util import make_finding
    from ardupilot_mcp.model import Finding, Severity

    log = _crash_log()
    findings = diagnose(log).findings + [
        make_finding("gps", Severity.WARN, "High GPS HDOP, peak 3.0", "x", time_start_s=5.0, time_end_s=89.0),
        make_finding("compass", Severity.WARN, "Unstable compass field strength", "x", time_start_s=0.0),
    ]
    assert all(isinstance(f, Finding) for f in findings)
    tl = build_timeline(log, findings)
    assert tl.onset_s == 40.0  # the vibration, not the flight-long HDOP or compass statistic
    assert set(tl.conditions) >= {"High GPS HDOP, peak 3.0", "Unstable compass field strength"}


def test_log_disarmed_off_without_arm_records_has_no_impact():
    # LOG_DISARMED=0 and no EV/ARM at all: the end of the recording says nothing
    # about a crash (the integrity check stays silent too).
    att = build_series(0.0, 10.0, Roll=[0.0] * 200, DesRoll=[0.0] * 200)
    log = make_flight_log({"ATT": att}, params={"LOG_DISARMED": 0})
    tl = build_timeline(log, [])
    assert tl.impact_s is None and not tl.log_ended_armed


def test_crash_check_loss_of_control_is_an_anomaly_not_the_impact():
    att = build_series(0.0, 10.0, Roll=[0.0] * 300, DesRoll=[0.0] * 300)
    err = [{"TimeUS": 20_000_000, "Subsys": 12, "ECode": 2}]  # CRASH_CHECK_LOSS_OF_CONTROL
    ev = ARMED + [{"TimeUS": 29_000_000, "Id": 11}]
    tl = build_timeline(make_flight_log({"ATT": att, "ERR": err, "EV": ev}), [])
    assert tl.impact_s is None
    assert tl.onset_s == 20.0 and tl.first_anomaly_check_id == "err"


def test_an_error_code_is_spelled_out():
    err = [{"TimeUS": 20_000_000, "Subsys": 9, "ECode": 4}]
    tl = build_timeline(make_flight_log({"EV": ARMED, "ERR": err}, vehicle_kind="copter"), [])
    assert "ERR FAILSAFE_FENCE (ECode 4: polygon breached)" in [e.label for e in tl.events]


def test_ekf_primary_lane_switch_is_context_not_onset():
    # ERR EKF_PRIMARY's ECode is the new primary core (ArduCopter/ekf_check.cpp), not an error.
    log = make_flight_log(
        {"EV": ARMED, "ERR": [{"TimeUS": 20_000_000, "Subsys": 24, "ECode": 1}]},
        vehicle_kind="copter",
    )
    tl = build_timeline(log, [])
    assert tl.onset_s is None
    assert [e.label for e in tl.events if e.source == "err"] == ["EKF primary core changed to 1"]


def test_never_armed_log_has_no_onset_and_says_so():
    # A .tlog of a vehicle on the bench: arming is recorded (heartbeats) and never set.
    log = make_flight_log({"ATT": build_series(0.0, 10.0, Roll=[0.0] * 50)})
    log.meta.arming_recorded = True
    from ardupilot_mcp.model import Evidence, Finding, Severity

    f = Finding(
        check_id="ekf",
        severity=Severity.WARN,
        title="x",
        explanation="y",
        evidence=Evidence(time_start_s=2.0),
    )
    tl = build_timeline(log, [f])
    assert tl.onset_s is None
    assert any("never armed" in c for c in tl.caveats)
    assert not any("could not be determined" in c for c in tl.caveats)


def _plane_stop_log(jolt: float, sink: float | None = 6.0, slowing=(7.0, 3.0), fix=3):
    n = 400  # 40 s at 10 Hz; the plane flies at 15 m/s and stops between 30 and 31 s
    spd = [15.0] * 300 + list(slowing) + [0.0] * (100 - len(slowing))
    acc_z = [-9.8] * n
    acc_z[305] = -9.8 - jolt
    gps = {"Spd": spd, "Status": [3] * 300 + [fix] * 100} | ({} if sink is None else {"VZ": [sink] * n})
    return make_flight_log(
        {
            "EV": ARMED + [{"TimeUS": 38_000_000, "Id": 11}],
            "GPS": build_series(0.0, 10.0, **gps),
            "IMU": build_series(0.0, 10.0, AccZ=acc_z),
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        firmware_version="ArduPlane V4.5.7",
    )


def test_plane_stop_with_a_jolt_is_the_impact():
    log = _plane_stop_log(jolt=60.0)
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.impact_basis == "abrupt stop from flying speed"
    assert tl.impact_s is not None and abs(tl.impact_s - 30.5) < 1e-6  # the jolt, not the start of the stop


def test_plane_stop_without_a_jolt_is_not_an_impact():
    log = _plane_stop_log(jolt=10.0)  # a gentle stop, e.g. a belly landing in grass
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.impact_basis != "abrupt stop from flying speed"


def test_plane_belly_landing_is_not_an_impact():
    # A firm landing, not a descent into the ground: 10 m/s^2 is what friction on the belly can do.
    log = _plane_stop_log(jolt=60.0, sink=2.0, slowing=[15.0 - i for i in range(15)])
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.impact_basis != "abrupt stop from flying speed"


def test_plane_without_gps_vz_has_no_stop_impact():
    log = _plane_stop_log(jolt=60.0, sink=None)  # older GPS records carry no VZ
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.impact_basis != "abrupt stop from flying speed"


def test_second_gps_at_rest_is_not_a_stop():
    n = 400
    acc_z = [-9.8] * n
    acc_z[200] = -80.0  # a jolt in flight (a gust, a hard turn)
    gps0 = build_series(0.0, 10.0, Spd=[15.0] * n, VZ=[6.0] * n, I=[0] * n)
    gps1 = build_series(0.05, 10.0, Spd=[0.0] * n, VZ=[6.0] * n, I=[1] * n)
    log = make_flight_log(
        {
            "EV": ARMED + [{"TimeUS": 38_000_000, "Id": 11}],
            "GPS": sorted(gps0 + gps1, key=lambda r: r["TimeUS"]),
            "IMU": build_series(0.0, 10.0, AccZ=acc_z),
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.impact_basis != "abrupt stop from flying speed"


def _plane_dive_log(
    spd_end: float = 25.0, sink_end: float = 7.0, fix: int = 3, gps_n: int = 300, ev: list[dict] | None = None
):
    # LOG_DISARMED=0 and no arm records, like the real crash logs: armed for the whole log.
    n = 300  # 30 s at 10 Hz; the IMU runs to the end, the GPS for its first gps_n samples
    spd = [15.0] * (gps_n - 10) + [spd_end] * 10
    vz = [0.0] * (gps_n - 10) + [sink_end] * 10
    return make_flight_log(
        {
            "GPS": build_series(0.0, 10.0, Spd=spd, VZ=vz, Status=[fix] * gps_n),
            "IMU": build_series(0.0, 10.0, AccZ=[-9.8] * n),
        }
        | ({"EV": ev} if ev else {}),
        params={"LOG_DISARMED": 0},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        firmware_version="ArduPlane V4.5.7",
    )


def test_plane_log_ending_in_a_dive_is_the_impact():
    tl = build_timeline(_plane_dive_log(), [])
    assert tl.impact_basis == END_DIVE_LABEL
    assert tl.impact_s is not None and abs(tl.impact_s - 29.9) < 1e-6
    assert not tl.log_ended_armed  # no arm records: arming at the end is not known
    assert any(e.label == END_DIVE_LABEL and e.phase == "impact" for e in tl.events)
    assert any("still descending fast" in c for c in tl.caveats)


def test_plane_log_ending_at_rest_or_level_has_no_dive_impact():
    assert build_timeline(_plane_dive_log(spd_end=0.2, sink_end=0.0), []).impact_s is None  # landed
    assert build_timeline(_plane_dive_log(sink_end=0.5), []).impact_s is None  # level flight


def test_plane_dive_needs_a_3d_fix_and_a_gps_to_the_end():
    assert build_timeline(_plane_dive_log(fix=1), []).impact_s is None  # speeds without a fix
    assert build_timeline(_plane_dive_log(gps_n=200), []).impact_s is None  # the receiver stopped at 20 s


def test_telemetry_ending_in_a_dive_is_not_the_impact():
    log = _plane_dive_log()
    log.meta.source = "tlog"  # the radio link stopping, not the vehicle
    assert build_timeline(log, []).impact_s is None


def test_plane_dive_after_a_disarm_is_the_fall_not_the_armed_dive():
    log = _plane_dive_log(ev=ARMED + [{"TimeUS": 28_000_000, "Id": 11}])  # disarmed at 28 s, end at 29.9 s
    # Still diving 1.9 s after the disarm: it hit the ground disarmed, not under power.
    assert build_timeline(log, []).impact_basis == "log ended falling after a disarm"


def test_a_log_ending_seconds_after_a_disarm_while_falling_is_the_impact():
    # Forum log 144992: disarmed at 20 m by a stick-mapped switch, the log ends 3.2 s later at 15.7 m/s.
    n = 100  # 20 s of GPS at 5 Hz, falling over the last 3 s
    vz = [0.0] * 85 + [15.0] * 15
    gps = build_series(0.0, 5.0, Status=[3] * n, NSats=[12] * n, HDop=[0.8] * n, Spd=[10.0] * n, VZ=vz)
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 17_000_000, "Id": 11}]
    log = make_flight_log({"EV": ev, "GPS": gps, "ATT": build_series(0.0, 10.0, Roll=[0.0] * 200)})
    tl = build_timeline(log, diagnose(log).findings)
    assert tl.impact_basis == "log ended falling after a disarm"
    # A disarm long before the end (a landed vehicle whose GPS wanders) is not a fall.
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 5_000_000, "Id": 11}]
    log = make_flight_log({"EV": ev, "GPS": gps, "ATT": build_series(0.0, 10.0, Roll=[0.0] * 200)})
    assert build_timeline(log, diagnose(log).findings).impact_basis != "log ended falling after a disarm"


def _still_at_end_log(jolt: float):
    # Flies (GPS 10 m/s, rotating) until 20 s, a jolt at 19.5 s, then lies still and armed to 30 s.
    n = 300  # 30 s of IMU at 10 Hz
    moving = [0.5] * 200 + [0.0] * 100
    acc_z = [-9.8] * n
    acc_z[195] = -9.8 - jolt
    imu = build_series(
        0.0, 10.0, GyrX=moving, GyrY=[0.0] * n, GyrZ=[0.0] * n, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=acc_z
    )
    gps = build_series(0.0, 5.0, Spd=[10.0] * 100 + [0.0] * 50, VZ=[0.0] * 150, Status=[3] * 150)
    return make_flight_log({"EV": [{"TimeUS": 0, "Id": 10}], "IMU": imu, "GPS": gps})


def test_a_log_ending_still_after_a_jolt_puts_the_impact_at_the_jolt():
    # Forum log 142142: motors lost power at 487 s, a 93 m/s^2 jolt, then 65 s still and armed.
    tl = build_timeline(_still_at_end_log(jolt=60.0), [])
    assert tl.impact_basis == "jolt before the vehicle lay still, armed, to the end of the log"
    assert tl.impact_s is not None and abs(tl.impact_s - 19.5) < 0.05


def test_a_log_ending_still_after_a_soft_landing_has_no_impact():
    tl = build_timeline(_still_at_end_log(jolt=15.0), [])
    assert tl.impact_s is None
    assert any("landed" in c for c in tl.caveats)


def _two_flights(errs, landed=False):
    # Flight 1 armed 0-30 s, flight 2 armed from 40 s (disarmed at 80 s when it landed).
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 30_000_000, "Id": 11}, {"TimeUS": 40_000_000, "Id": 10}]
    ev += [{"TimeUS": 80_000_000, "Id": 11}] if landed else []
    return make_flight_log({"EV": ev, "ERR": errs}, vehicle_kind="copter")


def test_anomaly_from_an_earlier_flight_is_not_the_onset():
    gps = {"TimeUS": 20_000_000, "Subsys": 11, "ECode": 2}  # flight 1
    batt = {"TimeUS": 60_000_000, "Subsys": 6, "ECode": 1}  # flight 2
    crash = {"TimeUS": 70_000_000, "Subsys": 12, "ECode": 1}
    tl = build_timeline(_two_flights([gps, batt, crash]), [])
    assert tl.impact_s == 70.0 and tl.onset_s == 60.0 and "FAILSAFE_BATT" in (tl.onset_basis or "")
    assert any("earlier flight" in c and "@ 20s" in c for c in tl.caveats)
    assert [e.phase for e in tl.events if e.time_s == 20.0] == ["before_onset"]
    # Without an impact there is no crash flight: the earliest anomaly stays the onset.
    assert build_timeline(_two_flights([gps, batt], landed=True), []).onset_s == 20.0


def test_crash_flight_without_anomalies_has_no_onset():
    gps = {"TimeUS": 20_000_000, "Subsys": 11, "ECode": 2}
    tl = build_timeline(_two_flights([gps, {"TimeUS": 70_000_000, "Subsys": 12, "ECode": 1}]), [])
    assert tl.impact_s == 70.0 and tl.onset_s is None
    assert any("earlier flight" in c for c in tl.caveats)


def test_the_flight_that_ended_in_a_loss_of_control_is_the_crash_and_not_an_earlier_tip_over():
    # Forum log 103707_1: the crash check disarmed at takeoff, five minutes later a motor failed and the log ended armed.
    crash = {"TimeUS": 20_000_000, "Subsys": 12, "ECode": 1}
    end = {"TimeUS": 80_000_000, "Subsys": 6, "ECode": 0}

    def impact(lost_s):
        f = make_finding(
            "thrust_loss", Severity.CRITICAL, "Thrust loss on motor 1", "x.", time_start_s=lost_s
        )
        return build_timeline(_two_flights([crash, end]), [f]).impact_s

    assert impact(77.0) == 80.0
    assert impact(42.0) == 20.0  # it flew on for a while, so the recording says nothing about its end


def test_a_low_board_voltage_is_a_condition_and_not_the_onset():
    low = make_finding("power", Severity.WARN, VCC_LOW_TITLE, "x.", time_start_s=5.0)  # forum log 142786_0
    batt = {"TimeUS": 60_000_000, "Subsys": 6, "ECode": 1}
    assert build_timeline(_two_flights([batt], landed=True), [low]).onset_s == 60.0
    stopped = "Flight-controller board voltage (Vcc) low, then the log stopped in flight"
    f = make_finding("power", Severity.CRITICAL, stopped, "x.", time_start_s=5.0)
    assert build_timeline(_two_flights([batt], landed=True), [f]).onset_s == 5.0


@pytest.mark.parametrize(("lean", "ended"), [(110.0, True), (40.0, False)])
def test_a_hit_that_threw_the_copter_over_ended_the_flight(lean, ended):
    # Forum log 32040_0: from its target to 102 degrees within 0.3 s of the hit, then it came to lie level.
    n = 300
    acc = [-9.8 - 0.1 * (i % 2) for i in range(n)]
    acc[200] -= 80.0
    roll = [0.0] * 200 + [lean] * 8 + [0.0] * 92
    zero = [0.0] * n
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "IMU": build_series(0.0, 10.0, AccX=zero, AccY=zero, AccZ=acc),
        "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=roll, DesPitch=zero, Pitch=zero),
    }
    assert _ended_the_flight(make_flight_log(msgs, vehicle_kind="copter"), 20.0) is ended
    # 25640_0: up and away from that hit, and down again later. A barometer that fails (143577_0) first reads far too low.
    for alt, flew_on in (
        ([0.0] * 220 + [22.0] * 40, True),
        ([0.0] * 210 + [-30.0] * 10 + [22.0] * 40, False),
        ([0.0] * 220 + [22.0] * 3 + [0.0] * 37, False),  # one jump of a sensor (28155_0)
    ):
        up = {m: build_series(0.0, 10.0, Alt=alt + [0.0] * 40) for m in ("BARO", "CTUN")}
        after = _ended_the_flight(make_flight_log(msgs | up, vehicle_kind="copter"), 20.0)
        assert after is (ended and not flew_on)


@pytest.mark.parametrize(("rose", "ended"), [(5.0, False), (1.0, True)])
def test_a_copter_that_climbs_after_a_jolt_and_falls_later_crashed_in_the_fall(rose, ended):
    # Forum log 53229_0: a jolt at 7 m that put the accelerometer out, 5 m of climb, and the fall eight seconds later.
    zero = [0.0] * 300
    acc = [-9.8 - 0.1 * (i % 2) for i in range(300)]
    acc[150] -= 80.0
    acc[230] -= 80.0
    gyr = [1.0] * 231 + [0.0] * 69
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "IMU": build_series(0.0, 10.0, AccX=zero, AccY=zero, AccZ=acc, GyrX=gyr, GyrY=zero, GyrZ=zero),
        "ATT": build_series(
            0.0, 10.0, DesRoll=zero, Roll=[0.0] * 150 + [110.0] * 150, DesPitch=zero, Pitch=zero
        ),
        "CTUN": build_series(0.0, 10.0, Alt=[0.0] * 100 + [7.0] * 60 + [7.0 + rose] * 60 + [0.0] * 80),
        "GPS": build_series(0.0, 10.0, VZ=[0.0] * 220 + [8.0] * 10 + [0.0] * 70, Status=[3] * 300),
    }
    log = make_flight_log(msgs, vehicle_kind="copter")
    assert _ended_the_flight(log, 15.0) is ended and _ended_the_flight(log, 23.0)


def test_a_hard_touchdown_the_plane_went_around_from_is_no_impact():
    def impact(roll, stat=True):
        zero = [0.0] * 600
        att = build_series(
            0.0, 10.0, DesRoll=zero, Roll=[0.0] * 200 + [roll] * 400, DesPitch=zero, Pitch=zero
        )
        msgs = {"EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 59_000_000, "Id": 11}], "ATT": att}
        if stat:
            msgs["STAT"] = build_series(0.0, 1.0, isFlying=[1.0] * 60)
        log = make_flight_log(msgs, vehicle_kind="plane")
        hard = make_finding(
            "landing", Severity.WARN, "Flare did not slow the descent", "x.", time_start_s=19.0
        )
        hard.evidence.samples["final_touchdown_s"] = 20.0
        return build_timeline(log, [hard]).impact_s

    assert impact(0.0) is None and impact(60.0) == 20.0
    assert impact(0.0, stat=False) == 20.0  # it may as well stand on the runway, armed


@pytest.mark.parametrize("title", [SLUGGISH_TITLE, SLOW_RATE_TITLE, LATE_LOOP_TITLE, VCC_UNSTABLE_TITLE])
def test_a_craft_that_follows_late_all_flight_is_a_condition_and_not_the_onset(title):
    late = make_finding("attitude", Severity.WARN, title, "x.", time_start_s=30.0, time_end_s=60.0)
    timeline = build_timeline(_crash_log(), [late])
    assert title in timeline.conditions and timeline.onset_s != 30.0
    late.severity, late.title = (
        Severity.CRITICAL,
        "Attitude tracking failure (roll)",
    )  # an event at the same moment is the onset
    timeline = build_timeline(_crash_log(), [late])
    assert late.title not in timeline.conditions and timeline.onset_s == 30.0


def test_the_report_leads_with_the_best_ranked_finding_and_no_symptom():
    def warn(title, check="attitude", start=None, severity=Severity.WARN):
        return make_finding(check, severity, title, "x.", time_start_s=start, time_end_s=start)

    setting = warn("Roll and pitch rate gains too low")
    late = warn("Thrust loss on motor 2", "thrust_loss", 50.0)
    missed = warn("Sustained attitude tracking error (roll)", start=30.0)
    log = _crash_log()

    # 57160_1: a setting has no moment, so the line fell to an event that ranks behind it.
    timeline = build_timeline(log, [setting, late])
    assert timeline.onset_s == 50.0 and leading_finding([setting, late], timeline) is setting
    assert leading_finding([late, setting], timeline) is None  # the onset is the leading finding
    # With an impact the leading finding is one of the flight that ended there; a cut recording after it is what the wreck left.
    crash = build_timeline(log, [setting, late])
    crash.impact_s, crash._impact_flight = 60.0, (40.0, 70.0)
    other = warn("Motor imbalance", "motors", start=5.0)
    other.evidence.time_end_s = 20.0
    cut = warn("Log ends abruptly", "integrity", start=65.0)
    assert leading_finding([other, cut, late], crash) is None
    assert leading_finding([other, cut, setting, late], crash) is setting
    after = warn("After-flight warning: PreArm: GPS glitching", "prearm")
    assert leading_finding([after, late], timeline) is None
    # That the attitude missed its target tells how it showed; with a word on why, or once the craft is lost, it is an event.
    timeline = build_timeline(log, [missed, late])
    assert timeline.onset_s == 50.0 and leading_finding([missed, late], timeline) is None
    lost = warn("Attitude tracking failure (roll)", start=30.0, severity=Severity.CRITICAL)
    lost.evidence.time_end_s = 55.0
    assert build_timeline(log, [lost, late]).onset_s == 30.0
    why = warn("Attitude tracking failure (roll) as motor 2 stopped", start=30.0)
    assert build_timeline(log, [why, late]).onset_s == 30.0


def test_a_loss_of_attitude_it_flew_on_from_is_not_the_onset_of_the_crash():
    # Forum log 87408_0: a pitch loss over at 16 s, a climb to 45 m, the ground at 37 s.
    crash = {"TimeUS": 70_000_000, "Subsys": 12, "ECode": 1}

    def onset(end, title="Attitude tracking failure (pitch)"):
        lost = make_finding("attitude", Severity.CRITICAL, title, "x.", time_start_s=45.0, time_end_s=end)
        tl = build_timeline(_two_flights([crash]), [lost])
        return tl.onset_s, any("was over at" in c for c in tl.caveats), leading_finding([lost], tl)

    assert onset(50.0) == (None, True, None)
    assert onset(65.0)[:2] == (45.0, False)  # still lost shortly before the ground
    # One that says what broke stays, however long ago it was.
    assert onset(50.0, "Attitude tracking failure (roll) as motor 2 stopped")[0] == 45.0


def test_the_assist_that_answered_a_loss_of_attitude_is_not_the_onset():
    # Forum log 142096_0: the lift motors came in 5 s into the wallowing.
    lost = make_finding(
        "attitude",
        Severity.WARN,
        "Attitude tracking failure (roll)",
        "x.",
        time_start_s=45.0,
        time_end_s=50.0,
    )
    assist = make_finding(
        "firmware", Severity.WARN, "VTOL motors assisted: altitude too low", "x.", time_start_s=50.0
    )
    log = _two_flights([], landed=True)
    assert build_timeline(log, [assist, lost]).onset_s == 45.0
    tl = build_timeline(log, [assist, lost])
    assert any("not the start of a crash" in c for c in tl.caveats)
    lost.severity = Severity.CRITICAL
    assert not any("not the start of a crash" in c for c in build_timeline(log, [assist, lost]).caveats)


def test_no_onset_is_said_only_when_nothing_dated_from_the_flight_could_be_one():
    crash = {"TimeUS": 70_000_000, "Subsys": 12, "ECode": 1}

    def caveat(*found):
        return next(
            (c for c in build_timeline(_two_flights([crash]), list(found)).caveats if "no onset" in c), None
        )

    said = caveat()
    assert said and "a setting or a statistic may still be the cause" in said
    # Forum log 123223_0: a calibration finding dates from 1 s before the hit and leads the report.
    ailerons = make_finding(
        "calibration", Severity.CRITICAL, "Rolls away against its ailerons", "x.", time_start_s=69.0
    )
    assert caveat(ailerons) is None
    # Forum log 11502_0: a loss of attitude of the flight before is not one this flight went on from.
    lost = make_finding(
        "attitude",
        Severity.CRITICAL,
        "Attitude tracking failure (roll)",
        "x.",
        time_start_s=10.0,
        time_end_s=12.0,
    )
    assert "was over at" not in caveat(lost)


def test_the_hit_that_knocked_out_the_supply_is_the_impact_and_not_the_end_of_the_log():
    # Forum log 90510_0: the hit at 11.1 s, both packs with it, the log ends at 11.4 s.
    def judged(**samples):
        drop = make_finding(
            "power",
            Severity.WARN,
            "Sudden voltage drop (battery 1)",
            "x.",
            time_start_s=89.5,
            samples=samples,
        )
        n = 900
        log = make_flight_log(
            {"EV": ARMED, "BARO": build_series(0.0, 10.0, Alt=[0.0] * 100 + [20.0] * 800)},
            vehicle_kind="copter",
        )
        assert log.meta.duration_s == pytest.approx(n / 10, abs=0.2)
        tl = build_timeline(log, [drop])
        return tl.impact_s, tl.impact_basis, tl.onset_s

    assert judged(hit_s=89.4) == (89.4, HIT_LABEL, None)
    assert judged()[1:] == (END_ARMED_LABEL, 89.5)


def test_a_firmware_error_that_is_a_symptom_is_none_under_its_longer_label_either():
    # Forum log 86311_1: "ERR FAILSAFE_FENCE (ECode 1: maximum altitude breached)" is the finding "Error: FAILSAFE_FENCE (ECode 1)".
    fence = [{"TimeUS": s * 1_000_000, "Subsys": 9, "ECode": 1} for s in (50, 60)]
    found = make_finding("events", Severity.WARN, "Error: FAILSAFE_FENCE (ECode 1)", "x.", time_start_s=50.0)
    assert build_timeline(_two_flights(fence, landed=True), [found]).onset_s is None
    other = {"TimeUS": 60_000_000, "Subsys": 9, "ECode": 2}  # another breach, which no finding judged
    assert build_timeline(_two_flights([fence[0], other], landed=True), [found]).onset_s == 60.0


def _summary(log, findings):
    timeline = build_timeline(log, findings)
    stretches = flights(log, timeline.impact_s, timeline.impact_basis)
    crit = sum(f.severity == Severity.CRITICAL for f in findings)
    return _build_summary(log, findings, [], crit, 0, 0, 0, timeline, stretches).splitlines()


def test_the_summary_names_what_came_just_before_the_impact():
    # Forum log 146571_0: a lane switch at 45 s led the summary of a flight that the battery ended at 429 s.
    def warn(title, check, start, **kw):
        return make_finding(check, Severity.WARN, title, "x.", time_start_s=start, time_end_s=start, **kw)

    log = _crash_log()  # the crash check at 60 s
    lane = warn("EKF lane switches driven by the barometer height", "ekf", 10.0)
    cut = warn("Sudden voltage drop", "power", 58.0)
    lines = _summary(log, [lane, cut])
    assert "Closest to the impact: Sudden voltage drop @ 58s." in lines
    lead = next(n for n, ln in enumerate(lines) if ln.startswith("Leading event"))
    assert "50 s before the impact." in lines[lead] and lines[lead + 1].startswith("Closest to the impact")
    assert any("no event that stands on its own began in the last 30 s" in ln for ln in _summary(log, [lane]))
    cut.explained_by = [lane.title]  # then the first one tells it
    assert not any(ln.startswith("Closest") for ln in _summary(log, [lane, cut]))
    assert not any(ln.startswith("Closest") for ln in _summary(log, [warn("Yaw spin", "motors", 45.0), cut]))


def test_the_summary_says_each_thing_once_and_calls_no_event_a_setting():
    def warn(title, check, start, end=None):
        return make_finding(check, Severity.WARN, title, "x.", time_start_s=start, time_end_s=end)

    log = _crash_log()
    fast = warn("Flew far above ARSPD_FBW_MAX", "param_audit", 40.0)
    swing = warn("Rate controller output oscillates (roll)", "attitude", 5.0, 89.0)
    drift = warn("EKF magnetometer variance (SM)", "ekf", 5.0, 89.0)
    jump = warn("Barometer height jumped in flight", "sensors", 50.0)
    weak = warn("Compass interference from motors/current", "compass", 5.0)
    lost = warn("Yaw spin", "motors", 55.0)
    text = "\n".join(_summary(log, [fast, lost, swing, drift, jump, weak]))
    assert text.count(fast.title) == 2  # the leading finding, and the ranked list
    assert "notes (context, not the onset): Compass interference from motors/current." in text
    assert f"through most of it: {swing.title}; {drift.title}." in text
    assert "Also measured in flight: Barometer height jumped in flight @ 50s." in text
    # 42009_0: with nothing but a setting there is no event to lead with.
    weak.evidence.time_start_s = None
    calm = make_flight_log({"EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 20_000_000, "Id": 11}]})
    (line,) = [ln for ln in _summary(calm, [weak]) if weak.title in ln and "[" not in ln]
    assert line.startswith("No event while armed stands out.")


def test_the_summary_dates_a_finding_in_the_flight_that_crashed():
    # Forum log 120347_0: a battery failsafe in flight 3 and again in flight 9, which crashed.
    crash = {"TimeUS": 70_000_000, "Subsys": 12, "ECode": 1}
    log = _two_flights([crash])
    f = make_finding(
        "firmware", Severity.CRITICAL, "Firmware triggered a battery failsafe", "x.", time_start_s=10.0, time_end_s=65.0
    )  # fmt: skip
    (line,) = [ln for ln in _summary(log, [f]) if ln.startswith("Leading finding")]
    assert "last seen @ 65s (flight 2), first @ 10s (flight 1)" in line


def _timeline_of(msgs, findings=(), **kw):
    log = make_flight_log(msgs, **kw)
    return build_timeline(log, list(findings) or diagnose(log).findings)


def test_a_stop_harder_than_a_slide_is_an_impact_without_a_sink():
    # gh25290_1: a QuadPlane flew flat into the ground, 9.7 to 0 m/s in 0.6 s, sinking at 1.9-2.9 m/s.
    def basis(**kw):
        log = _plane_stop_log(jolt=60.0, sink=2.0, slowing=[10.0, 6.0, 1.0], **kw)
        return build_timeline(log, diagnose(log).findings).impact_basis

    assert basis() == "abrupt stop from flying speed"
    assert basis(fix=1) != "abrupt stop from flying speed"  # a GPS that lost its fix reads 0 m/s


def test_a_cleared_error_is_an_event_and_an_error_has_one_row():
    # Forum log 88482_0: ERR GPS (glitch) at 48.3 s stood twice, and its end not at all.
    errs = [{"TimeUS": 8_000_000, "Subsys": 11, "ECode": 2}, {"TimeUS": 9_000_000, "Subsys": 11, "ECode": 0}]
    tl = _timeline_of({"EV": ARMED, "ERR": errs, "ATT": build_series(0.0, 10.0, Roll=[0.0] * 200)})
    rows = [e for e in tl.events if "GPS" in e.label]
    assert [round(e.time_s, 1) for e in rows] == [8.0, 9.0]
    assert "cleared" in rows[1].label and "cleared" not in rows[0].label


def test_without_an_onset_nothing_is_before_it():
    tl = _timeline_of(
        {
            "EV": [*ARMED, {"TimeUS": 9_000_000, "Id": 11}],
            "MODE": [{"TimeUS": 1_000_000, "Mode": 5, "ModeNum": 5, "Rsn": 1}],
        }
    )
    assert tl.onset_s is None and {e.phase for e in tl.events} == {"no_onset"}


def test_a_note_that_starts_after_the_impact_is_flagged_too():
    note = make_finding("attitude", Severity.INFO, "Brief spike", "x", time_start_s=33.0)
    before = make_finding("attitude", Severity.INFO, "Early spike", "x", time_start_s=5.0)
    build_timeline(_plane_stop_log(jolt=60.0), [note, before])
    assert note.after_impact and not before.after_impact
