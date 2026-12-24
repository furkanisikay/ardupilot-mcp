"""Tests for the EKF / estimator health check."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.ekf import (
    EXTNAV_TITLE,
    GROUND_HEIGHT_TITLE,
    LANE_JUMP_TITLE,
    LEFT_BOTH_TITLE,
    RUNAWAY_TITLE,
    SOURCE_SWITCH_TITLE,
    YAW_LATE_TITLE,
    EKFCheck,
)
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from tests.helpers import build_series, interleave_instances, make_flight_log


def _xkf4(records):
    return make_flight_log({"XKF4": records})


def _nkf4(records):
    return make_flight_log({"NKF4": records})


def test_no_ekf_message_returns_empty():
    # Neither XKF4 nor NKF4 present: the check runs but produces nothing.
    log = make_flight_log({"VIBE": build_series(0.0, 10.0, VibeX=[1.0] * 10)})
    result = EKFCheck().execute(log)
    assert result.status == CheckStatus.RAN
    assert result.findings == []


def test_run_returns_empty_when_no_ekf():
    assert EKFCheck().run(make_flight_log({})) == []


def test_clean_flight_no_findings():
    # All variance ratios comfortably low -> no findings.
    recs = build_series(
        0.0,
        5.0,
        SV=[0.2] * 50,
        SP=[0.15] * 50,
        SH=[0.25] * 50,
        SM=[0.3] * 50,
        SVT=[0.1] * 50,
    )
    assert EKFCheck().run(_xkf4(recs)) == []


def test_critical_velocity_variance_xkf4():
    # SV ramps up to 1.3 and stays above 1.0 for 1.5 s -> the velocity sensor was being
    # rejected for longer than the firmware's EKF failsafe waits -> CRITICAL.
    sv = [0.2] * 20 + [round(0.2 + i * (1.1 / 14), 3) for i in range(15)] + [1.3] * 15
    recs = build_series(
        0.0,
        10.0,
        SV=sv,
        SP=[0.2] * 50,
        SH=[0.2] * 50,
        SM=[0.2] * 50,
        SVT=[0.2] * 50,
    )
    findings = EKFCheck().run(_xkf4(recs))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "velocity" in f.title]
    assert crit, "expected a critical EKF velocity finding"
    assert crit[0].evidence.samples["max_SV"] > 1.0
    # High vibration rejects a good GPS as well (forum log 141295_0): that comes before the receiver.
    rec = crit[0].recommendation
    assert rec.index("vibration") < rec.index("check the GPS")
    assert crit[0].evidence.message_types == ["XKF4"]
    # Timing window is populated from when the ratio first crossed the warn line.
    assert crit[0].evidence.time_start_s is not None
    assert crit[0].evidence.time_end_s is not None


def test_brief_rejection_is_a_warning():
    # SV above 1.0 for 0.3 s: a rejection shorter than the 1 s the firmware's EKF failsafe
    # waits for (EKF_CHECK_ITERATIONS_MAX, ekf_check.cpp) is a warning, not critical; under 2 it is a note.
    sv = [0.2] * 47 + [2.6] * 3
    recs = build_series(0.0, 10.0, SV=sv, SP=[0.2] * 50, SH=[0.2] * 50, SM=[0.2] * 50)
    vel = [f for f in EKFCheck().run(_xkf4(recs)) if "velocity" in f.title]
    assert [f.severity for f in vel] == [Severity.WARN]
    assert "brief" in vel[0].explanation
    low = build_series(0.0, 10.0, SV=[0.2] * 47 + [1.6] * 3, SP=[0.2] * 50, SH=[0.2] * 50, SM=[0.2] * 50)
    assert [f.severity for f in EKFCheck().run(_xkf4(low)) if "velocity" in f.title] == [Severity.INFO]
    # The compass alike, up to a higher peak and as long as it adds up to little (BRIEF_SM_RATIO, BRIEF_SM_TOTAL_S).
    for sm, severity in (
        ([0.2] * 47 + [2.6] * 3, Severity.INFO),
        ([0.2] * 47 + [3.6] * 3, Severity.WARN),
        ([0.2, 1.6, 1.6, 1.6, 1.6] * 10, Severity.WARN),
    ):
        recs = build_series(0.0, 10.0, SV=[0.2] * 50, SP=[0.2] * 50, SH=[0.2] * 50, SM=sm)
        assert [f.severity for f in EKFCheck().run(_xkf4(recs)) if "SM" in f.title] == [severity]
    # ... unless the firmware's own EKF check acted (ERR subsystem 16).
    err = make_flight_log(
        {
            "XKF4": low,
            "ERR": [{"TimeUS": 4_900_000, "Subsys": 16, "ECode": 2}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
    )
    assert [f.severity for f in EKFCheck().run(err) if "velocity" in f.title] == [Severity.WARN]


def test_rejection_on_the_ground_is_ignored():
    # SH far above 1.0 before arming (the vehicle on the bench) is not a flight problem.
    sh = [3.0] * 30 + [0.2] * 70
    recs = build_series(0.0, 10.0, SV=[0.2] * 100, SP=[0.2] * 100, SH=sh, SM=[0.2] * 100)
    log = make_flight_log({"XKF4": recs, "EV": [{"TimeUS": 4_000_000, "Id": 10}]})
    assert [f for f in EKFCheck().run(log) if "height" in f.title] == []


def test_warn_position_variance():
    # SP peaks at 0.9: above WARN (0.8) but never crosses the 1.0 rejection line.
    sp = [0.3] * 40 + [0.9] * 10
    recs = build_series(
        0.0,
        10.0,
        SV=[0.2] * 50,
        SP=sp,
        SH=[0.2] * 50,
        SM=[0.2] * 50,
        SVT=[0.2] * 50,
    )
    findings = EKFCheck().run(_xkf4(recs))
    pos = [f for f in findings if "position" in f.title]
    assert pos, "expected a position finding"
    assert pos[0].severity == Severity.WARN
    assert pos[0].evidence.samples["max_SP"] == 0.9
    # No critical anywhere in this flight.
    assert not any(f.severity == Severity.CRITICAL for f in findings)


def test_height_critical_and_mag_alone_warning():
    # Height and compass over 1.0: height is critical; the compass, rejected while velocity and
    # position stay trusted, is a warning (the EKF check never acts on it alone).
    recs = build_series(
        0.0,
        5.0,
        SV=[0.2] * 20,
        SP=[0.2] * 20,
        SH=[0.3] * 15 + [1.4] * 5,
        SM=[0.3] * 15 + [1.2] * 5,
        SVT=[0.2] * 20,
    )
    findings = EKFCheck().run(_xkf4(recs))
    height = [f for f in findings if "height" in f.title]
    mag = [f for f in findings if "magnetometer" in f.title]
    assert height and height[0].severity == Severity.CRITICAL
    assert mag and mag[0].severity == Severity.WARN
    assert height[0].evidence.samples["max_SH"] == 1.4
    assert "barometer" in height[0].recommendation and "satellites" not in height[0].recommendation
    assert mag[0].recommendation is None or "vibration" not in mag[0].recommendation
    assert mag[0].evidence.samples["max_SM"] == 1.2


def test_nkf4_fallback_used_when_no_xkf4():
    # Legacy EKF2 log: only NKF4 present, velocity (SV) test ratio over 1.0.
    # (SVT is intentionally not analysed — in NKF4 it is a tilt-error metric, not
    # a normalised innovation test ratio.)
    recs = build_series(
        0.0,
        5.0,
        SV=[0.3] * 15 + [1.5] * 5,
        SP=[0.2] * 20,
        SH=[0.2] * 20,
        SM=[0.2] * 20,
    )
    findings = EKFCheck().run(_nkf4(recs))
    vel = [f for f in findings if "velocity" in f.title]
    assert vel, "expected a velocity finding from NKF4"
    assert vel[0].severity == Severity.CRITICAL
    assert vel[0].evidence.message_types == ["NKF4"]
    assert vel[0].evidence.samples["max_SV"] == 1.5


def test_xkf4_preferred_over_nkf4():
    # When both exist, XKF4 wins and NKF4 is ignored.
    xkf = build_series(0.0, 5.0, SV=[0.2] * 20)  # clean XKF4
    nkf = build_series(0.0, 5.0, SV=[1.9] * 20)  # noisy NKF4 (should be ignored)
    log = make_flight_log({"XKF4": xkf, "NKF4": nkf})
    findings = EKFCheck().run(log)
    assert findings == [], "XKF4 (clean) must take precedence over NKF4"


def test_missing_fields_are_skipped():
    # Only SV logged; other sensor fields absent -> no spurious findings for them.
    recs = build_series(0.0, 10.0, SV=[0.1] * 30)
    assert EKFCheck().run(_xkf4(recs)) == []


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("ekf") is not None


def test_compass_rejected_alone_is_a_warning():
    # Benchmark logs 144427_0, 128873_2: SM over 1 for seconds while SV/SP stay low; the
    # firmware's EKF check never acts on the compass alone (ekf_over_threshold).
    n = 50
    recs = build_series(
        0.0, 10.0, SV=[0.2] * n, SP=[0.2] * n, SH=[0.1] * n, SM=[0.2] * 10 + [1.6] * 30 + [0.2] * 10
    )
    f = [x for x in EKFCheck().run(_xkf4(recs)) if "SM" in x.title]
    assert [x.severity for x in f] == [Severity.WARN]
    assert "never acts on the compass alone" in f[0].explanation
    # Forum log 143505_0: no receiver ever had a fix, so the GPS carried nothing.
    assert "GPS" not in f[0].explanation.split("so the EKF")[1]  # no GPS records: nothing to say about a fix
    flow = {"FLOW_TYPE": 5, "EK3_SRC1_VELXY": 5}  # 115549_1: with a fix too, the GPS is not what it flies on
    for status, params, told in ((3, {}, True), (1, {}, False), (3, flow, False)):
        log = make_flight_log(
            {
                "XKF4": recs,
                "GPS": build_series(0.0, 5.0, Status=[status] * 25),
                "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 0, "Id": 28}],
            },
            params=params,
            vehicle_kind="copter",
        )
        (sm,) = [x for x in EKFCheck().run(log) if "SM" in x.title]
        assert ("carried on from GPS" in sm.explanation) is told


def test_a_ratio_under_the_rejection_line_is_a_note():
    # Forum log 107807_4 peaks at 0.82: the EKF used every reading.
    n = 50
    near = [0.2] * 10 + [0.9] * 30 + [0.2] * 10
    recs = build_series(0.0, 10.0, SV=near, SP=[0.2] * n, SH=[0.1] * n, SM=near)
    found = {f.title: f for f in EKFCheck().run(_xkf4(recs))}
    assert found["EKF magnetometer variance (SM)"].severity == Severity.INFO
    assert "used every reading" in found["EKF magnetometer variance (SM)"].explanation
    assert found["EKF velocity variance (SV)"].severity == Severity.INFO


def test_compass_rejected_with_velocity_stays_critical():
    n = 50
    sm = [0.2] * 10 + [1.6] * 30 + [0.2] * 10
    sv = [0.2] * 10 + [0.9] * 30 + [0.2] * 10  # over FS_EKF_THRESH 0.8 at the same time
    recs = build_series(0.0, 10.0, SV=sv, SP=[0.2] * n, SH=[0.1] * n, SM=sm)
    f = [x for x in EKFCheck().run(_xkf4(recs)) if "SM" in x.title]
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_compass_rejection_with_a_velocity_blip_is_a_warning():
    # Forum log 143268: 95 s of compass rejection; velocity joined it only for 0.6 s, as the motors cut out.
    n = 50
    for joint, severity in ((6, Severity.WARN), (12, Severity.CRITICAL)):
        sv = [0.1] * (40 - joint) + [1.4] * joint + [0.1] * 10
        recs = build_series(0.0, 10.0, SV=sv, SP=[0.1] * n, SH=[0.1] * n, SM=[0.2] * 5 + [9.0] * 45)
        f = [x for x in EKFCheck().run(_xkf4(recs)) if "SM" in x.title]
        assert [x.severity for x in f] == [severity]


def test_a_velocity_rejection_that_starts_at_a_source_switch_names_it():
    # Forum log 144361: set 3 (ExternalNav) to set 1 (GPS), then 2 s of velocity rejection.
    n = 100
    sv = [0.1] * 50 + [1.6] * 20 + [0.1] * 30
    ekf = build_series(0.0, 10.0, SV=sv, SP=[0.1] * n, SH=[0.1] * n, SM=[0.1] * n)
    for switch, linked in ((49, True), (20, False)):  # just before the rejection; 3 s before it
        sets = build_series(0.0, 10.0, SS=[2] * switch + [0] * (n - switch))
        found = EKFCheck().run(make_flight_log({"XKF4": ekf, "XKFS": sets}))
        f = next(x for x in found if "(SV)" in x.title)
        assert f.severity == Severity.CRITICAL
        assert f.explained_by == ([SOURCE_SWITCH_TITLE] if linked else [])
        assert any(x.title == SOURCE_SWITCH_TITLE for x in found) is linked


def test_a_rejection_records_a_receiver_that_was_wrong_itself():
    # Forum logs 33955_0 (a 17.8 m step, no accuracy logged) and 137589_0 (GPA.SAcc 4.6 m/s) against a craft that
    # flies fast and straight: its velocity accounts for every metre.
    n = 100
    sp = [0.1] * 50 + [1.6] * 20 + [0.1] * 30
    ekf = build_series(0.0, 10.0, SV=[0.1] * n, SP=sp, SH=[0.1] * n, SM=[0.1] * n)

    def noted(step_m=0.0, sacc=0.3, used=1, source_set=0, **params):
        north = [20.0 * i / 10 + (step_m if i >= 50 else 0.0) for i in range(n)]
        gps = build_series(
            0.0,
            10.0,
            Status=[3] * n,
            Lat=[47.0 + m / 1.1132e5 for m in north],
            Lng=[8.0] * n,
            Spd=[20.0] * n,
            GCrs=[0.0] * n,
            U=[used] * n,
        )
        sets = build_series(0.0, 10.0, SS=[source_set] * n)
        gpa = build_series(0.0, 10.0, SAcc=[0.3] * 45 + [sacc] * 20 + [0.3] * 35)
        log = make_flight_log({"XKF4": ekf, "GPS": gps, "GPA": gpa, "XKFS": sets}, params=params)
        samples = next(f for f in EKFCheck().run(log) if "(SP)" in f.title).evidence.samples
        return {k: v for k, v in samples.items() if k.startswith("gps_")}

    assert noted() == {}
    assert noted(step_m=2.0) == {}
    assert noted(step_m=17.8) == {"gps_doubtful_at_s": 5.0, "gps_position_step_m": 17.8}
    assert noted(sacc=4.6) == {"gps_doubtful_at_s": 5.0, "gps_speed_accuracy_mps": 4.6}
    assert noted(step_m=17.8, EK3_SRC1_POSXY=6) == {}  # the EKF flew on an external position
    assert noted(step_m=17.8, source_set=1, EK3_SRC2_POSXY=6) == {}
    assert noted(step_m=17.8, used=0) == {}  # the other receiver was in use
    # Forum log 108252_0: poor accuracy as the rejection began, the worst of it long after. The worst moment counts.
    sp[60] = 2.5
    ekf = build_series(0.0, 10.0, SV=[0.1] * n, SP=sp, SH=[0.1] * n, SM=[0.1] * n)
    assert noted(sacc=4.6)["gps_doubtful_at_s"] == 6.0


def _spin_up(shift, climb, velz=0.0, idle_s=5.0):
    """Disarmed-still, motors on at 10 s, takeoff idle_s later; the EKF climbs on the ground."""
    n, lift = 300, 10.0 + idle_s
    t = np.arange(n) / 10.0
    accel = -9.81 + np.where(t > 10.0, shift, 0.0)
    vd = -climb * np.clip((t - 10.0) / idle_s, 0.0, 1.0)
    msgs = {
        "XKF4": build_series(0.0, 10.0, SV=[0.1] * n, SP=[0.1] * n, SH=[0.1] * n, SM=[0.1] * n, PI=[0] * n),
        "XKF1": build_series(0.0, 10.0, VD=vd, C=[0] * n),
        "IMU": build_series(0.0, 10.0, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=accel),
        "ATT": build_series(0.0, 10.0, Roll=[0.0] * n, Pitch=[0.0] * n),
        "CTUN": build_series(0.0, 10.0, ThO=np.where(t >= lift, 0.3, 0.0)),
        "EV": [{"TimeUS": int(s * 1e6), "Id": i} for s, i in ((9.9, 10), (10.0, 57), (lift + 0.5, 28))],
    }
    return make_flight_log(msgs, params={"EK3_SRC1_VELZ": velz}, vehicle_kind="copter")


def test_an_accelerometer_that_shifts_at_spin_up_with_no_vertical_velocity_source():
    # Forum logs 145616_0/1/2 and 145352_0: the EKF climbed at 0.3 m/s with the craft on the ground.
    (f,) = EKFCheck().run(_spin_up(-0.13, 0.4))
    assert f.severity == Severity.WARN and f.title.startswith("EKF height drifts once the motors spin")
    assert f.evidence.samples == {"accel_shift_ms2": -0.13, "ekf_climb_on_ground_ms": 0.4}


def test_a_small_corrected_or_unrelated_spin_up_shift_is_not_reported():
    assert EKFCheck().run(_spin_up(-0.05, 0.4)) == []
    assert EKFCheck().run(_spin_up(-0.13, 0.05)) == []
    assert EKFCheck().run(_spin_up(-0.13, -0.4)) == []  # the EKF moved against the shift
    assert EKFCheck().run(_spin_up(-0.13, 0.4, velz=3.0)) == []  # GPS vertical velocity corrects it


def _shaken(vibz, end=60.0, imu_mask=3.0):
    """Lane 1 (IMU1) flies and rejects velocity at 20-23 s; vibration compensation goes on at 21.5 s."""
    n = int(end * 10)
    t = np.arange(n) / 10.0
    rec = {"SP": [0.1] * n, "SH": [0.1] * n, "SM": [0.1] * n, "PI": [1] * n}
    sv = np.where((t >= 20) & (t < 23), 2.0, 0.1)
    vibe = {
        i: build_series(0.0, 10.0, VibeX=[5.0] * n, VibeY=[5.0] * n, VibeZ=z, Clip=[0] * n)
        for i, z in ((0, [5.0] * n), (1, vibz(t)))
    }
    ekf = {0: build_series(0.0, 10.0, SV=[0.1] * n, **rec), 1: build_series(0.0, 10.0, SV=sv, **rec)}
    msgs = {
        "XKF4": interleave_instances("C", ekf),
        "VIBE": interleave_instances("IMU", vibe),
        "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": int(end * 1e6), "Id": 11}],
        "MSG": [{"TimeUS": 21_500_000, "Message": "Vibration compensation ON"}],
    }
    return make_flight_log(msgs, params={"EK3_IMU_MASK": imu_mask}, vehicle_kind="copter")


def test_a_rejection_on_a_shaken_lane_names_the_vibration_and_the_vibration_leads():
    # Forum logs 94668_0 and 141295_0: vibration compensation in normal flight, the EKF's reaction led.
    findings = diagnose(_shaken(lambda t: np.where(t > 10, 45.0, 5.0))).findings
    assert findings[0].check_id == "vibration" and findings[0].severity == Severity.CRITICAL
    ekf = next(f for f in findings if f.title.startswith("EKF velocity variance"))
    assert ekf.explained_by == [findings[0].title]


def test_vibration_that_came_with_the_fall_or_the_event_is_not_named():
    for log in (
        _shaken(lambda t: np.where(t > 20, 45.0, 5.0)),  # rose with the rejection
        _shaken(lambda t: np.where(t > 10, 45.0, 5.0), end=26.0),  # the flight ended right after
        _shaken(lambda t: np.where(t > 10, 45.0, 5.0), imu_mask=1.0 + 4.0),  # lane 1 uses IMU2
    ):
        ekf = [f for f in diagnose(log).findings if f.title.startswith("EKF velocity variance")]
        assert ekf and all(not f.explained_by for f in ekf)


def _external_nav(turn_deg, posxy=6.0):
    """40 s of flight heading 30 deg, surging north and east; the external position is turned by turn_deg."""
    n = 2000
    t = np.arange(n) / 50.0
    accel = np.sin(t) + 0.7j * np.sin(1.7 * t)  # north + i east
    pos = -np.sin(t) - 0.7j * np.sin(1.7 * t) / 1.7**2
    body = accel * np.exp(-1j * np.radians(30.0))
    seen = pos * np.exp(1j * np.radians(turn_deg))
    seen[1000] = np.nan  # a lost frame
    ratios = {"SV": [0.1] * n, "SH": [0.1] * n, "SM": [0.1] * n}
    sp = np.where((t > 20) & (t < 23), 2.0, 0.1)
    msgs = {
        "VISP": build_series(0.0, 50.0, PX=seen.real, PY=seen.imag),
        "IMU": build_series(0.0, 50.0, AccX=body.real, AccY=body.imag, AccZ=[-9.81] * n),
        "ATT": build_series(0.0, 50.0, Roll=[0.0] * n, Pitch=[0.0] * n, Yaw=[30.0] * n),
        "XKF4": build_series(0.0, 50.0, SP=sp, **ratios),
    }
    return diagnose(make_flight_log(msgs, params={"EK3_SRC1_POSXY": posxy}, vehicle_kind="copter")).findings


def test_an_external_position_turned_against_the_heading_leads_the_rejections():
    # Forum log 113798_0: motion capture set up 90 deg off.
    findings = _external_nav(-90.0)
    assert findings[0].title == EXTNAV_TITLE and findings[0].severity == Severity.CRITICAL
    assert findings[0].evidence.samples["turned_deg"] == -90
    rejected = next(f for f in findings if f.title.startswith("EKF position variance"))
    assert rejected.explained_by == [EXTNAV_TITLE]


def test_an_aligned_or_unused_external_position_is_not_reported():
    for findings in (_external_nav(10.0), _external_nav(-90.0, posxy=3.0)):
        assert not [f for f in findings if f.title == EXTNAV_TITLE]


def test_a_compass_rejection_the_firmware_would_act_on_stays_critical():
    # Velocity joins for 0.8 s of every second: ekf_check.cpp counts down only one pass per good sample.
    def severity(good):
        sv = [0.1 if i % 10 < good else 1.5 for i in range(200)]
        recs = build_series(0.0, 10.0, SV=sv, SP=[0.1] * 200, SH=[0.1] * 200, SM=[1.6] * 200)
        return next(f.severity for f in EKFCheck().run(_xkf4(recs)) if "SM" in f.title)

    assert severity(good=2) == Severity.CRITICAL and severity(good=6) == Severity.WARN


def test_a_plane_without_the_ekf_check_is_not_told_about_it():
    # Plane before 4.1 (65883_0) has no FS_EKF_THRESH and no ekf_check.cpp.
    n = 50
    recs = build_series(0.0, 10.0, SV=[0.2] * n, SP=[0.2] * n, SH=[0.1] * n, SM=[0.2] * 10 + [1.6] * 40)
    log = _xkf4(recs)
    log.meta.vehicle_kind = "plane"
    (old,) = [x for x in EKFCheck().run(log) if "SM" in x.title]
    log.params["FS_EKF_THRESH"] = 0.8
    (new,) = [x for x in EKFCheck().run(log) if "SM" in x.title]
    assert old.severity == new.severity == Severity.WARN
    assert "FS_EKF_THRESH" not in old.explanation and "EKF check" not in old.explanation
    assert "FS_EKF_THRESH 0.80" in new.explanation


def _lanes(sh, sv=0.1, *, at=(20, 40, 60), armed=(0, 100), lean=0.0, more=None, **params):
    """Two cores for 100 s whose primary changes at ``at``; the height ratio is ``sh`` in the 5 s before each change."""
    n = 1000
    pi = [float(sum(i >= 10 * a for a in at) % 2) for i in range(n)]
    near = [any(10 * a - 50 < i <= 10 * a for a in at) for i in range(n)]
    core = build_series(
        0.0, 10.0, SV=[sv] * n, SP=[0.1] * n, SH=[sh if x else 0.05 for x in near], SM=[0.05] * n, PI=pi
    )
    ev = [{"TimeUS": int(armed[0] * 1e6), "Id": 10}, {"TimeUS": int(armed[1] * 1e6), "Id": 11}]
    zero = [0.0] * n
    att = build_series(0.0, 10.0, DesRoll=zero, Roll=[lean] * n, DesPitch=zero, Pitch=zero)
    messages = {"XKF4": interleave_instances("C", {0: core, 1: core}), "EV": ev, "ATT": att} | (more or {})
    log = make_flight_log(messages, params=params)
    return [(f.severity, f.title) for f in EKFCheck().run(log) if "lane switch" in f.title]


def test_lane_switches_after_a_height_error_name_the_barometer():
    # 102980_0: the autopilot in a sealed body; four switches, each with the height error on top.
    baro = [(Severity.WARN, "EKF lane switches driven by the barometer height")]
    other = [(Severity.INFO, "EKF primary core changed (lane switch)")]
    assert _lanes(0.55) == baro
    assert _lanes(0.55, sv=0.6) == other  # the GPS velocity counts as much
    assert _lanes(0.3) == other  # no height error to speak of
    assert _lanes(0.55, at=(20, 40)) == other  # too few to call it a pattern
    assert _lanes(0.55, armed=(80, 100)) == other  # on the ground
    assert _lanes(0.55, lean=50.0) == other  # 116493_0: a stalled plane upsets every sensor
    assert _lanes(0.55, EK3_SRC1_POSZ=2.0) == other  # a rangefinder is the height source
    assert _lanes(0.55, EK3_ALT_SOURCE=0.0) == baro
    assert _lanes(0.55, EK3_ALT_SOURCE=2.0) == other  # GPS height, before 4.1
    assert _lanes(float("nan")) == other
    assert _lanes(0.55, EK3_AFFINITY=2.0) == other  # each core has its own barometer
    assert (
        _lanes(0.55, more={"XKFS": build_series(0.0, 10.0, SS=[1.0] * 1000)}) == other
    )  # another source set
    assert _lanes(0.55, more={"VIBE": build_series(0.0, 10.0, VibeZ=[70.0] * 1000)}) == other


def test_a_velocity_rejection_after_the_heading_was_taken_from_the_compass_says_so():
    # 90510_0: the motors moved the compass at takeoff and the EKF turned its heading to it.
    def since(message, core=0, **params):
        rec = build_series(0.0, 10.0, SV=[0.1] * 150 + [0.95] * 50)
        streams = {0: rec, 1: rec} if core else {0: rec}
        log = make_flight_log(
            {"XKF4": interleave_instances("C", streams), "MSG": [{"TimeUS": 10_000_000, "Message": message}]},
            params=params,
        )
        found = [f for f in EKFCheck().run(log) if "(SV)" in f.title]
        return found[core].evidence.samples.get("yaw_realigned_s_before")

    assert since("EKF3 IMU0 MAG0 ground mag anomaly, yaw re-aligned") == 5.0
    assert since("EKF3 IMU1 MAG0 ground mag anomaly, yaw re-aligned", core=1) == 5.0
    assert since("EKF3 IMU1 MAG0 ground mag anomaly, yaw re-aligned") is None  # another core
    # EK3_IMU_MASK 6: core 0 runs on the second IMU.
    assert since("EKF3 IMU1 MAG0 ground mag anomaly, yaw re-aligned", EK3_IMU_MASK=6.0) == 5.0
    assert since("EKF3 IMU0 MAG0 in-flight yaw alignment complete") is None  # every flight does this


def test_the_heading_jump_of_a_realignment_is_named_without_measured_interference():
    # Forum log 47031_0: one wrong reading, then the heading jumped by 80 deg and the craft flew off.
    def told(jump):
        sv = build_series(0.0, 10.0, SV=[0.1] * 150 + [1.6] * 50)
        yaw = build_series(0.0, 10.0, Yaw=[350.0] * 110 + [(350.0 + jump) % 360.0] * 90)
        msg = [{"TimeUS": 10_000_000, "Message": "EKF3 IMU0 MAG0 ground mag anomaly, yaw re-aligned"}]
        log = make_flight_log({"XKF4": sv, "ATT": yaw, "MSG": msg})
        return next(f.explanation for f in EKFCheck().run(log) if "(SV)" in f.title)

    assert "The heading jumped by 80 deg at t=11.0 s" in told(80.0)
    assert "yaw re-aligned" in told(5.0) and "jumped" not in told(5.0)


def _rejected(*, bad=(20.0, 22.0), sp=0.2, end=100.0, err_s=None, extra=None):
    """EKF velocity rejection during ``bad`` in one flight that lasts until ``end``."""
    n = int(end * 10)
    ratio = [1.3 if bad[0] <= i / 10 < bad[1] else 0.2 for i in range(n)]
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": int(end * 1e6), "Id": 11}],
        "XKF4": build_series(
            0.0, 10.0, SV=ratio, SP=[sp if r > 1 else 0.2 for r in ratio], SH=[0.2] * n, SM=[0.2] * n
        ),
        **(extra or {}),
    }
    if err_s is not None:
        msgs["ERR"] = [{"TimeUS": int(err_s * 1e6), "Subsys": 16, "ECode": 2}]
    return [f for f in diagnose(make_flight_log(msgs)).findings if "velocity variance" in f.title]


def test_a_rejection_the_vehicle_flew_through_is_a_warning():
    (f,) = _rejected()  # 50724_0, 109650_0, 142202_1
    assert f.severity == Severity.WARN and "flown through" in f.explanation


def test_a_rejection_that_mattered_stays_critical():
    for case in (
        {"bad": (80.0, 82.0)},  # the flight ended 18 s later
        {"sp": 1.2},  # the firmware's own EKF check trips on velocity and position together
        {"err_s": 22.0},  # it said so
    ):
        (f,) = _rejected(**case)
        assert f.severity == Severity.CRITICAL and "flown through" not in f.explanation, case


def test_a_rejection_followed_by_a_loss_of_control_stays_critical():
    n = 1000
    fell = [80.0 if 300 <= i < 330 else 0.0 for i in range(n)]
    att = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=fell,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    (f,) = _rejected(extra={"ATT": att})
    assert f.severity == Severity.CRITICAL


def test_a_rejection_without_the_other_ratios_stays_critical():
    n = 1000
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "XKF4": build_series(0.0, 10.0, SV=[1.3 if 200 <= i < 220 else 0.2 for i in range(n)]),
    }
    (f,) = [f for f in diagnose(make_flight_log(msgs)).findings if "velocity variance" in f.title]
    assert f.severity == Severity.CRITICAL


def test_time_on_the_ground_and_a_second_hop_are_not_flight_after_a_rejection():
    def ev(*events):
        return {"extra": {"EV": [{"TimeUS": int(t * 1e6), "Id": i} for t, i in events]}}

    hop = _rejected(end=132.0, **ev((0, 10), (1, 28), (30, 18), (110, 28), (130, 18), (132, 11)))
    assert [f.severity for f in hop] == [Severity.CRITICAL]  # it landed 8 s after the rejection
    one = _rejected(end=132.0, **ev((0, 10), (1, 28), (130, 18), (132, 11)))
    assert [f.severity for f in one] == [Severity.WARN]


def test_a_rejection_flown_through_claims_only_what_was_checked():
    n = 1000
    zero = [0.0] * n
    fell = [80.0 if 620 <= i < 650 else 0.0 for i in range(n)]  # lost 40 s after the rejection
    att = build_series(0.0, 10.0, DesRoll=zero, Roll=fell, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero)

    def one(kind):
        ratio = [1.3 if 200 <= i < 220 else 0.2 for i in range(n)]
        flat = [0.2] * n
        msgs = {
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 100_000_000, "Id": 11}],
            "XKF4": build_series(0.0, 10.0, SV=ratio, SP=flat, SH=flat, SM=flat),
            "ATT": att,
        }
        found = diagnose(make_flight_log(msgs, vehicle_kind=kind)).findings
        return next(f for f in found if "velocity variance" in f.title)

    copter, plane = one("copter"), one("plane")
    assert copter.severity == plane.severity == Severity.WARN
    assert "no control was lost in the 30 s after it" in copter.explanation
    assert "EKF check never tripped" in copter.explanation
    assert "EKF check" not in plane.explanation  # it runs in a QuadPlane's position modes only
    # No check judges whether a rover or a sub lost control.
    assert one("rover").severity == one("sub").severity == Severity.CRITICAL


def _core_heights(core_2, core_0=0.3, *, primary=0.0, lean=0.0, armed=(10, 100), **params):
    """Findings for two cores' height innovations (m), functions of time or constants, at 10 Hz for 100 s."""
    t = np.arange(0, 100, 0.1)
    ipd = {0: core_0, 2: core_2}
    cores = {c: [float(f(x)) if callable(f) else f for x in t] for c, f in ipd.items()}
    n = t.size
    log = make_flight_log(
        {
            "XKF3": interleave_instances("C", {c: build_series(0, 10, IPD=v) for c, v in cores.items()}),
            "XKF4": interleave_instances(
                "C",
                {
                    c: build_series(0, 10, SV=[0.1] * n, SP=[0.1] * n, SH=[0.1] * n, PI=[primary] * n)
                    for c in cores
                },
            ),
            "ATT": build_series(
                0, 10, Roll=[lean] * n, DesRoll=[0.0] * n, Pitch=[0.0] * n, DesPitch=[0.0] * n
            ),
            "EV": [{"timestamp": float(armed[0]), "Id": 10}, {"timestamp": float(armed[1]), "Id": 11}],
        },
        params=params,
    )
    found = [f for f in EKFCheck().run(log) if f.title.startswith("EKF height diverged")]
    return [(f.severity, f.title[-8:], f.evidence.samples["height_error_m"]) for f in found]


def test_a_core_whose_height_runs_away_alone_is_named():
    # 73859_0: a third core went bad and was then flown on, at a low height test ratio.
    away = lambda t: 0.5 * max(0.0, t - 20)  # noqa: E731
    assert _core_heights(away, primary=2.0) == [(Severity.WARN, "(core 2)", 40.0)]
    assert _core_heights(away) == [(Severity.INFO, "(core 2)", 40.0)]
    assert _core_heights(lambda t: -away(t), primary=2.0) == [(Severity.WARN, "(core 2)", 40.0)]
    assert _core_heights(away, EK3_ALT_M_NSE=10.0) == []  # inside a gate of 50 m
    assert _core_heights(away, EK3_AFFINITY=2.0) == []  # each core has its own barometer
    assert _core_heights(away, EK3_SRC1_POSZ=3.0) == []  # GPS height, whose noise is another one
    assert _core_heights(away, EK3_ALT_SOURCE=2.0) == []  # the same before 4.1


def test_a_height_error_that_is_not_one_cores_own_is_not_reported():
    jump = lambda t: 40.0 if t > 50 else 0.0  # noqa: E731
    assert _core_heights(jump, jump) == []  # the sensor left both cores
    # 82966_0: the barometer jumped, and the other core was reset to it.
    assert _core_heights(jump, lambda t: 40.0 if 50 < t < 51 else 0.0) == []
    assert _core_heights(lambda t: 40.0 if 50 < t < 51.5 else 0.0) == []  # too short
    assert _core_heights(jump, lean=50.0) == []  # a fall upsets every sensor
    assert _core_heights(jump, armed=(60, 61)) == []  # on the ground


def test_an_attitude_that_jumps_at_a_lane_switch_is_an_estimate_not_a_turn():
    def found(roll=(2.0, -178.0), gyro=0.1, switch=10.0, before=0.0, back=False, **params):
        n = 200
        t = [i / 10 for i in range(n)]
        zero = [0.0] * n
        att = build_series(
            0.0,
            10.0,
            DesRoll=zero,
            Roll=[roll[10.0 <= x < 10.4 or (x >= 10.0 and not back)] for x in t],
            DesPitch=[before] * n,
            Pitch=zero,
        )
        log = make_flight_log(
            {
                "XKF4": build_series(0.0, 10.0, PI=[float(x >= switch) for x in t]),
                "ATT": att,
                "IMU": build_series(0.0, 10.0, GyrX=[gyro] * n, GyrY=zero),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params=params,
        )
        return [f for f in EKFCheck().run(log) if f.title == LANE_JUMP_TITLE]

    (f,) = found()  # 38764_0
    assert f.severity == Severity.CRITICAL and f.evidence.samples["attitude_jump_deg"] == 180.0
    assert not found(roll=(2.0, 20.0))  # the cores differ a little
    assert not found(gyro=15.0, roll=(2.0, 90.0))  # the craft did turn
    assert not found(switch=15.0)  # no switch at the jump
    assert not found(before=50.0)  # it was falling already
    (f,) = found(back=True)  # 101181_0 flew on for a minute
    assert f.severity == Severity.WARN and "flew on under control" in f.explanation
    assert not found(Q_TAILSIT_ENABLE=1.0)  # its attitude changes frame at a transition


def test_a_velocity_that_runs_away_on_the_ground_before_arming():
    def found(speeds=(10.0, 30.0), primary=1.0, gps=0.1, fix=4.0, flown=True):
        n = 200
        # Armed and put away again, or flown at the second arming.
        events = {5.0: 10, 6.0: 11} | ({10.0: 10, 11.0: 28} if flown else {15.0: 28})
        arm = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in events.items()]
        cores = [build_series(0.0, 10.0, VN=[0.0] * n, VE=[v] * n) for v in speeds]
        log = make_flight_log(
            {
                "XKF1": interleave_instances("C", dict(enumerate(cores))),
                "XKF4": build_series(
                    0.0, 10.0, SV=[0.1] * n, **({"PI": [primary] * n} if primary is not None else {})
                ),
                "GPS": build_series(0.0, 5.0, Spd=[gps] * 100, Status=[fix] * 100),
                "EV": arm,
            }
        )
        return [f for f in EKFCheck().run(log) if f.title == RUNAWAY_TITLE]

    (f,) = found()  # gh29384_0
    assert f.severity == Severity.CRITICAL and f.evidence.samples["max_velocity_ms"] == 30.0
    assert f.evidence.time_start_s == 10.0 and "core 0 at 10 m/s, core 1 at 30 m/s" in f.explanation
    assert found(speeds=(0.1, 30.0), primary=0.0)[0].severity == Severity.WARN  # a core not in use
    # Without the number of the primary core.
    assert found(speeds=(0.1, 30.0), primary=None)[0].severity == Severity.WARN
    assert found(primary=None)[0].severity == Severity.CRITICAL
    assert found(flown=False)[0].severity == Severity.WARN
    assert not found(speeds=(0.1, 2.3))  # a drift every filter shows
    assert not found(gps=10.0)  # it does move: launched from a car or a boat
    assert not found(fix=1.0)  # without a fix the speed of the receiver says nothing


def test_a_velocity_that_ran_away_unseen_before_a_log_that_records_only_while_armed():
    # Forum log 73859_0: nothing logged before arming; the standby core stood at 57 m/s, then the EKF switched to it.
    def found(speed=57.0, switch=20.0, gps=0.03, back=99.0):
        n = 200
        t = [10.0 + 0.1 * i for i in range(n)]
        cores = [build_series(10.0, 10.0, VN=[0.0] * n, VE=[v] * n) for v in (0.0, speed)]
        for r, x in zip(cores[1], t, strict=True):
            r["VE"] = 0.0 if x >= back else speed
        log = make_flight_log(
            {
                "XKF1": interleave_instances("C", dict(enumerate(cores))),
                "XKF4": build_series(10.0, 10.0, SV=[0.1] * n, PI=[1.0 if x >= switch else 0.0 for x in t]),
                "GPS": build_series(10.1, 5.0, Spd=[gps] * 100, Status=[4.0] * 100),
                "EV": [{"TimeUS": int(x * 1e6), "Id": i} for x, i in ((10.0, 10), (15.0, 28), (29.0, 11))],
            }
        )
        return [f for f in EKFCheck().run(log) if f.title == RUNAWAY_TITLE]

    (f,) = found()
    assert f.severity == Severity.CRITICAL
    assert "after arming" in f.explanation and "flew on it at t=10.0s" in f.explanation
    assert found(switch=99.0)[0].severity == Severity.WARN  # never flown on
    assert found(back=16.0)[0].severity == Severity.WARN  # it had come back before the switch
    assert not found(speed=2.6)  # the next highest of 995 forum logs
    assert not found(gps=8.0)  # already moving


def test_a_plane_whose_ekf_got_its_yaw_minutes_after_takeoff():
    def found(
        aligned=80.0, kind="plane", status=128, sacc=1.6, compass=0.0, first=None, how="yaw aligned using GPS",
        moved=10.0,
    ):  # fmt: skip
        n = 1000
        said = [(aligned, f"EKF3 IMU0 {how}")] + ([(1.0, first)] if first else [])
        log = make_flight_log(
            {
                "XKF4": build_series(0.0, 10.0, SV=[0.1] * n, SS=[status] * n),
                "GPA": build_series(0.0, 5.0, SAcc=[sacc] * 500),
                "GPS": build_series(
                    0.0, 5.0, Spd=[0.4 if i < 5 * moved else 16.0 for i in range(500)], Status=[3] * 500
                ),
                "STAT": build_series(0.0, 10.0, isFlying=[0] * 100 + [1] * 900),
                "EV": [{"TimeUS": 0, "Id": 10}],
                "MSG": [{"TimeUS": int(t * 1e6), "Message": m} for t, m in sorted(said)],
            },
            params={"COMPASS_ENABLE": compass},
            vehicle_kind=kind,
        )
        log.meta.duration_s = 100.0
        return [f for f in EKFCheck().run(log) if f.title.startswith(YAW_LATE_TITLE)]

    (f,) = found()  # 91518_0
    assert f.severity == Severity.WARN and f.title.endswith("70 s into the flight")
    assert "No compass is in use" in f.explanation and "1.6 m/s" in f.explanation
    assert "starts only under 1 m/s" in f.explanation
    # The ground course has no such limit, so the GPS is no reason there.
    (g,) = found(compass=1.0, how="yaw aligned to GPS velocity")
    assert "m/s in that time" not in g.explanation and "No compass" not in g.explanation
    assert not found(moved=78.0)  # 114629_1: STAT.isFlying was set while it still stood on the ground
    assert not found(aligned=42.0)  # 79903_1, 146120_0: half a minute
    assert not found(status=16)  # it had a position all along
    assert not found(kind="copter")
    assert not found(how="MAG0 initial yaw alignment complete")  # 131237_0: after a reset in flight
    assert not found(first="EKF3 IMU0 MAG0 initial yaw alignment complete")
    assert not found(first="EKF3 IMU0 initial yaw alignment complete")  # up to 4.0
    assert not found(first="EKF2 IMU0 ext nav yaw alignment complete")


def test_a_rejected_height_names_a_barometer_that_stepped_by_itself():
    # Forum log 123961_0: BARO.Alt up 30 m in half a second.
    def height(climb):
        n = 200
        t = np.arange(n) / 10.0
        alt = np.where(t < 10.0, 20.0, 32.0)
        down = np.where((t >= 9.6) & (t < 10.4), -climb, 0.0)
        sh = [0.2] * 100 + [1.5] * 30 + [0.2] * 70
        msgs = {
            "XKF4": build_series(0.0, 10.0, SV=[0.2] * n, SP=[0.2] * n, SH=sh, SM=[0.2] * n),
            "XKF1": build_series(0.0, 10.0, VD=list(down)),
            "BARO": build_series(0.0, 10.0, Alt=list(alt)),
        }
        (f,) = [f for f in EKFCheck().run(make_flight_log(msgs)) if "(SH)" in f.title]
        return f

    f = height(0.0)
    assert f.evidence.samples["barometer_step_m"] == 12.0 and "pressure at the barometer" in f.explanation
    assert "barometer_step_m" not in height(20.0).evidence.samples  # the EKF climbed as well


def _heights(ekf, baro, gps, *, arm=2.0, params=None, more=None, kind="copter"):
    n = len(ekf)
    msgs = {
        "XKF4": build_series(0.0, 10.0, SV=[0.1] * n, SP=[0.1] * n, SH=[0.1] * n, SM=[0.1] * n, PI=[0] * n),
        "XKF1": build_series(0.0, 10.0, PD=[-h for h in ekf], VD=[0.0] * n),
        "BARO": build_series(0.0, 10.0, Alt=baro),
        "GPS": build_series(0.0, 10.0, Alt=gps, Status=[3] * n, Spd=[0.0] * n),
        "EV": [
            {"TimeUS": int(arm * 1e6), "Id": 10},
            {"TimeUS": int(arm * 1e6) + 500_000, "Id": 28},
            {"TimeUS": n * 100_000, "Id": 11},
        ],
        **(more or {}),
    }
    return EKFCheck().run(make_flight_log(msgs, params=params or {}, vehicle_kind=kind))


def test_an_ekf_height_that_leaves_barometer_and_gps_is_told():
    def off(ekf, baro=5.0, gps=5.0, lean=0.0):
        up = lambda h: [0.0] * 30 + [float(h)] * 170  # noqa: E731
        flat = dict.fromkeys(("DesRoll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * 200)
        att = {"ATT": build_series(0.0, 10.0, Roll=[lean] * 200, **flat)}
        fs = _heights(up(ekf), up(baro), up(gps), more=att)
        return [f for f in fs if f.title == LEFT_BOTH_TITLE]

    # Forum log 18717_0: 2 m in the estimate, 5 m by the barometer and by the GPS.
    (f,) = off(1.0)
    assert (
        f.severity == Severity.INFO
        and "4.0 m below the barometer" in f.explanation
        and "climb" in f.explanation
    )
    assert off(25.0)[0].severity == Severity.WARN
    assert off(4.0) == []
    assert off(1.0, lean=60.0) == []  # a craft that falls out of control upsets every sensor
    assert off(1.0, gps=1.0) == []  # the GPS sides with the estimate: the barometer is the odd one
    assert off(1.0, gps=15.0) == []  # the two witnesses do not agree
    # Forum log 83360_0: core 0 runs away while the vehicle flies on core 1.
    n, up = 200, [0.0] * 30 + [5.0] * 170
    two = build_series(0.0, 10.0, PD=[-5.0 * h for h in up], C=[0] * n)
    two += build_series(0.0, 10.0, PD=[-h for h in up], C=[1] * n)
    for core, found in ((0, 1), (1, 0)):
        pi = build_series(
            0.0, 10.0, SV=[0.1] * n, SP=[0.1] * n, SH=[0.1] * n, SM=[0.1] * n, PI=[core] * n, C=[0] * n
        )
        fs = _heights(up, up, up, more={"XKF1": two, "XKF4": pi})
        assert len([f for f in fs if f.title == LEFT_BOTH_TITLE]) == found
    # Two cores that lie 20 m apart all along: a lane switch in flight moves the firmware's height target by that, so it is no error.
    apart = build_series(0.0, 10.0, PD=[-h for h in up], C=[0] * n)
    apart += build_series(0.0, 10.0, PD=[-20.0 - h for h in up], C=[1] * n)
    lanes = [0] * 100 + [1] * 100
    pi = build_series(0.0, 10.0, SV=[0.1] * n, SP=[0.1] * n, SH=[0.1] * n, SM=[0.1] * n, PI=lanes, C=[0] * n)
    for arm in (2.0, 15.0):  # the switch in flight, or while the vehicle waits
        fs = _heights(up, up, up, arm=arm, more={"XKF1": apart, "XKF4": pi})
        assert not {f.title for f in fs} & {LEFT_BOTH_TITLE, GROUND_HEIGHT_TITLE}
    # A rangefinder's height follows the terrain.
    assert not [
        f
        for f in _heights([0.0] * 30 + [25.0] * 170, up, up, params={"EK3_SRC1_POSZ": 2})
        if f.title == LEFT_BOTH_TITLE
    ]


def test_an_ekf_height_that_runs_away_before_arming_names_the_rangefinder_offset():
    # Forum log 119838_0: RNGFND1_POS_Z 1 with a sensor that reads 0.03 m on the ground.
    def ran(top, **params):
        n = 200
        climb = [top * i / 100 for i in range(100)] + [float(top)] * 100
        rfnd = {"RFND": build_series(0.0, 10.0, Dist=[0.03] * n, Stat=[4] * n)}
        fs = _heights(climb, [0.0] * n, [0.0] * n, arm=10.0, params=params, more=rfnd)
        return [f for f in fs if f.title == GROUND_HEIGHT_TITLE]

    (f,) = ran(400.0, EK3_SRC1_POSZ=2, RNGFND1_POS_Z=1.0, RNGFND1_GNDCLEAR=0)
    assert f.severity == Severity.WARN and "lifts the height by the 1.00 m" in f.explanation
    assert "EK3_SRC1_YAW" not in f.explanation + f.recommendation
    assert "RNGFND1_GNDCLEAR to what" in f.recommendation and "in centimetres" in f.recommendation
    (f,) = ran(400.0, EK3_SRC1_POSZ=2, RNGFND1_POS_Z=1.0, RNGFND1_GNDCLR=0.3)  # Copter 4.7
    assert "expects 0.30 m (RNGFND1_GNDCLR)" in f.explanation and "in metres. Then" in f.recommendation
    (f,) = ran(400.0, EK3_SRC1_POSZ=2, RNGFND1_POS_Z=1.0, EK3_SRC1_YAW=0)  # what keeps the resets coming
    assert "again and again" in f.explanation and "heading source" in f.recommendation
    (f,) = ran(400.0, EK3_SRC1_POSZ=1, RNGFND1_POS_Z=1.0)
    assert "rangefinder" not in f.explanation
    assert ran(5.0, EK3_SRC1_POSZ=2, RNGFND1_POS_Z=1.0) == []
    (f,) = ran(400.0, EK3_SRC1_POSZ=2, RNGFND1_POS_Z=-1.0)  # the EKF takes no less than the clearance
    assert "RNGFND1_POS_Z" not in f.explanation


def test_a_heading_the_ekf_turns_to_the_gps_track_in_flight():
    # Forum log 108827_0: 319 deg by the compass, 167 deg by the GPS track.
    def turned(after, said="EKF3 IMU0 yaw aligned to GPS velocity", **params):
        n = 200
        zero = dict.fromkeys(("Roll", "DesRoll", "Pitch", "DesPitch", "DesYaw"), [0.0] * n)
        more = {
            "ATT": build_series(0.0, 10.0, Yaw=[319.0] * 100 + [after] * 100, **zero),
            "MSG": [{"TimeUS": 9_900_000, "Message": said}],
        }
        fs = _heights([0.0] * 30 + [9.0] * 170, [0.0] * 30 + [9.0] * 170, [0.0] * n, params=params, more=more)
        return [f for f in fs if f.title.startswith("EKF turned its heading")]

    (f,) = turned(167.0, COMPASS_USE=1)
    assert f.severity == Severity.INFO and "152 deg" in f.title and "from 319 to 167" in f.explanation
    assert turned(167.0, COMPASS_USE=1, EK3_SRC1_YAW=8) == []  # the heading was not the compass's
    assert turned(167.0, COMPASS_USE=1, EK3_MAG_CAL=5) == []
    assert turned(330.0) == [] and turned(167.0, said="EKF3 IMU0 is using GPS") == []
    assert (
        turned(167.0, COMPASS_USE=0, COMPASS_USE2=0, COMPASS_USE3=0) == []
    )  # there it is how the heading is found


def test_a_plane_without_a_compass_does_not_fly_backwards():
    # Forum log 74035_0: on straight legs without a compass the EKF heading walked away from the GPS course by more than 90 deg.
    def found(yaw, held=60, **params):
        n = 300
        zero = dict.fromkeys(("Roll", "DesRoll", "Pitch", "DesPitch", "DesYaw"), [0.0] * n)
        more = {
            "ATT": build_series(0.0, 10.0, Yaw=[10.0] * 150 + [yaw] * held + [10.0] * (150 - held), **zero),
            "GPS": build_series(0.0, 10.0, I=[0] * n, Status=[3] * n, Spd=[15.0] * n, GCrs=[10.0] * n),
        }
        params = {"COMPASS_USE": 0, "COMPASS_USE2": 0, **params}
        up = [0.0] * 30 + [90.0] * 270
        fs = _heights(up, up, up, params=params, more=more, kind="plane")
        return [f for f in fs if f.title.startswith("Heading is about")]

    (f,) = found(130.0)
    assert f.severity == Severity.WARN and "120 deg" in f.title and "COMPASS_USE2 are 0" in f.explanation
    assert (f.evidence.samples["off_from_s"], f.evidence.samples["longest_s"]) == (15.0, 6.0)
    assert found(60.0) == [] and found(130.0, held=15) == []  # a strong crosswind, a passing slip
    assert found(130.0, COMPASS_USE=1) == [] and found(130.0, EK3_SRC1_YAW=2) == []
