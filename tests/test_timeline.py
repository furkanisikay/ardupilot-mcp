"""Tests for the incident timeline (onset / impact ordering)."""

from __future__ import annotations

from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.timeline import build_timeline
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
    assert "First anomaly while armed" in rep.summary_text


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


def _plane_stop_log(jolt: float, sink: float | None = 6.0):
    n = 400  # 40 s at 10 Hz; the plane flies at 15 m/s and stops between 30 and 31 s
    spd = [15.0] * 300 + [7.0, 3.0] + [0.0] * 98
    acc_z = [-9.8] * n
    acc_z[305] = -9.8 - jolt
    gps = {"Spd": spd, "Status": [3] * n} | ({} if sink is None else {"VZ": [sink] * n})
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
    log = _plane_stop_log(jolt=60.0, sink=2.0)  # a firm landing, not a descent into the ground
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
