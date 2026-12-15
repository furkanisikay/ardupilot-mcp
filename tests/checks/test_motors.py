"""Tests for the motors check."""

from __future__ import annotations

from ardupilot_mcp.checks.motors import MotorsCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log


def _log(rcou_records):
    return make_flight_log({"RCOU": rcou_records})


def test_skipped_when_no_rcou():
    log = make_flight_log({})
    result = MotorsCheck().execute(log)
    assert result.status == CheckStatus.SKIPPED
    assert "RCOU" in (result.skipped_reason or "")


def test_clean_balanced_no_findings():
    # All four motors balanced around 1500, no saturation -> nothing to report.
    recs = build_series(
        0.0,
        10.0,
        C1=[1500.0] * 50,
        C2=[1505.0] * 50,
        C3=[1495.0] * 50,
        C4=[1500.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    assert findings == []


def test_inactive_channels_ignored():
    # C1 active ~1500; C2..C4 idle at ~1000 (below ACTIVE_MIN_PWM). With only one
    # active motor there is no balance to assess and no saturation -> no findings.
    recs = build_series(
        0.0,
        10.0,
        C1=[1500.0] * 50,
        C2=[1000.0] * 50,
        C3=[1000.0] * 50,
        C4=[1000.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    assert findings == []


def test_warn_imbalance():
    # C1 mean ~1700 vs others ~1500 -> spread ~200 PWM (>150, <300) -> WARN.
    recs = build_series(
        0.0,
        10.0,
        C1=[1700.0] * 50,
        C2=[1500.0] * 50,
        C3=[1500.0] * 50,
        C4=[1500.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    imb = [f for f in findings if "imbalance" in f.title.lower()]
    assert imb, "expected an imbalance finding"
    assert imb[0].severity == Severity.WARN
    assert imb[0].evidence.samples["mean_C1"] == 1700.0
    assert 190.0 <= imb[0].evidence.samples["imbalance_pwm"] <= 210.0


def test_critical_imbalance():
    # C1 mean ~1850 vs others ~1500 -> spread ~350 PWM (>300) -> CRITICAL.
    recs = build_series(
        0.0,
        10.0,
        C1=[1850.0] * 50,
        C2=[1500.0] * 50,
        C3=[1500.0] * 50,
        C4=[1500.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    imb = [f for f in findings if "imbalance" in f.title.lower()]
    assert imb, "expected an imbalance finding"
    assert imb[0].severity == Severity.CRITICAL
    assert imb[0].evidence.samples["mean_C1"] == 1850.0
    assert imb[0].evidence.samples["imbalance_pwm"] >= 300.0


def test_critical_saturation_all_pinned():
    # All four motors pinned at 1990 -> 100% above 1950 -> CRITICAL saturation.
    # (They are balanced with one another, so the only findings are saturation.)
    recs = build_series(
        0.0,
        10.0,
        C1=[1990.0] * 50,
        C2=[1990.0] * 50,
        C3=[1990.0] * 50,
        C4=[1990.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    sat = [f for f in findings if "saturation" in f.title.lower()]
    assert sat, "expected saturation findings"
    assert all(f.severity == Severity.CRITICAL for f in sat)
    # One saturation finding per active motor.
    assert len(sat) == 4
    c1 = next(f for f in sat if "C1" in f.title)
    assert c1.evidence.samples["frac_saturated_C1"] == 1.0
    # No imbalance finding since all means are equal.
    assert not any("imbalance" in f.title.lower() for f in findings)


def test_warn_saturation_partial():
    # C1 above 1950 for 30/50 samples (60%? no -> use 18/50=36% for WARN band).
    # 18 samples saturated -> 36% (>20%, <50%) -> WARN.
    c1 = [1990.0] * 18 + [1500.0] * 32
    recs = build_series(
        0.0,
        10.0,
        C1=c1,
        C2=[1500.0] * 50,
        C3=[1500.0] * 50,
        C4=[1500.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    sat = [f for f in findings if "saturation" in f.title.lower()]
    assert sat, "expected a saturation finding"
    assert sat[0].severity == Severity.WARN
    assert abs(sat[0].evidence.samples["frac_saturated_C1"] - 0.36) < 1e-6


def test_no_saturation_below_threshold():
    # C1 saturated for only 5/50 = 10% (<20%) -> no saturation finding.
    c1 = [1990.0] * 5 + [1500.0] * 45
    recs = build_series(
        0.0,
        10.0,
        C1=c1,
        C2=[1500.0] * 50,
        C3=[1500.0] * 50,
        C4=[1500.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    assert not any("saturation" in f.title.lower() for f in findings)


def test_eight_motor_frame_supported():
    # An octocopter: C1..C8 all active and balanced -> no findings.
    recs = build_series(
        0.0,
        10.0,
        C1=[1500.0] * 30,
        C2=[1500.0] * 30,
        C3=[1500.0] * 30,
        C4=[1500.0] * 30,
        C5=[1500.0] * 30,
        C6=[1500.0] * 30,
        C7=[1500.0] * 30,
        C8=[1500.0] * 30,
    )
    findings = MotorsCheck().run(_log(recs))
    assert findings == []


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("motors") is not None


def test_a_motor_held_exactly_at_the_saturation_pwm_counts():
    n = 300
    findings = MotorsCheck().run(
        _log(build_series(0.0, 10.0, C1=[1950.0] * n, C2=[1500.0] * n, C3=[1500.0] * n, C4=[1500.0] * n))
    )
    assert any(f.title == "Motor saturation (C1)" for f in findings)


def test_tri_tail_servo_is_not_a_motor():
    # Tri: motors 1, 2 and 4; the yaw servo sits on the Motor7 function (AP_MotorsTri.cpp).
    n = 50
    rcou = build_series(0.0, 10.0, C1=[1600] * n, C2=[1600] * n, C4=[1600] * n, C7=[1350] * n)
    params = {
        "FRAME_CLASS": 7,
        "SERVO1_FUNCTION": 33,
        "SERVO2_FUNCTION": 34,
        "SERVO4_FUNCTION": 36,
        "SERVO7_FUNCTION": 39,
    }
    log = make_flight_log({"RCOU": rcou}, params=params, vehicle_kind="copter")
    assert MotorsCheck().run(log) == []


def test_saturation_follows_mot_pwm_max():
    # MOT_PWM_MAX 1900: a motor held at 1900 is at its maximum, though below 1950.
    n = 50
    rcou = build_series(0.0, 10.0, C1=[1900] * n, C2=[1700] * n, C3=[1700] * n, C4=[1700] * n)
    params = {"FRAME_CLASS": 1, "MOT_PWM_MIN": 1000, "MOT_PWM_MAX": 1900}
    log = make_flight_log({"RCOU": rcou}, params=params, vehicle_kind="copter")
    sat = [f for f in MotorsCheck().run(log) if f.title.startswith("Motor saturation")]
    assert [f.title for f in sat] == ["Motor saturation (C1)"]
    assert sat[0].evidence.samples["saturation_pwm"] == 1855.0


def _yaw_log(yaw_out):
    from tests.helpers import build_series

    n = len(yaw_out)
    rcou = build_series(0.0, 10.0, C1=[1500.0] * n, C2=[1500.0] * n, C3=[1500.0] * n, C4=[1500.0] * n)
    rate = build_series(0.0, 10.0, YOut=yaw_out)
    return make_flight_log({"RCOU": rcou, "RATE": rate}, params={"FRAME_CLASS": 1})


def test_a_yaw_output_held_to_one_side_is_a_yaw_imbalance():
    f = [x for x in MotorsCheck().run(_yaw_log([0.3] * 90 + [0.0] * 10)) if "Yaw imbalance" in x.title]
    assert len(f) == 1 and f[0].severity == Severity.WARN
    assert f[0].evidence.samples["yaw_out_median"] == 0.3
    assert "clockwise" in f[0].explanation


def test_a_yaw_output_that_crosses_zero_is_balanced():
    out = [0.3, -0.3] * 50  # corrects both ways: disturbances, not a constant torque
    assert not [x for x in MotorsCheck().run(_yaw_log(out)) if "Yaw imbalance" in x.title]


def test_a_small_constant_yaw_output_is_balanced():
    assert not [x for x in MotorsCheck().run(_yaw_log([0.1] * 100)) if "Yaw imbalance" in x.title]
