"""Tests for the loss-of-control consequence pass."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.attitude import GUST_TXT, TURNED_TXT
from ardupilot_mcp.checks.ekf import LANE_JUMP_TITLE
from ardupilot_mcp.checks.motors import ZERO_CLIMB_TITLE
from ardupilot_mcp.checks.power import OVERLOAD_TITLE
from ardupilot_mcp.checks.sensors import AIRSPEED_DEAD_TITLE
from ardupilot_mcp.checks.util import make_finding
from ardupilot_mcp.consequences import (
    TRANSITION_FAILED_TITLE,
    airspeed_sensor_before_its_limits,
    downgrade_after_impact,
    downgrade_critical_battery_flown_out,
    downgrade_flown_out,
    downgrade_loss_flown_on_after,
    downgrade_losses_after_hit,
    downgrade_rc_loss_after_loss_of_control,
    downgrade_recovered_attitude_loss,
    downgrade_rejections_after_loss_of_control,
    downgrade_transition_flown_home,
    join_overload_to_gps_loss,
    link_attitude_loss_to_oscillation,
    link_attitude_loss_to_thrust_loss,
    link_faults_to_stopped_unit,
    link_lane_jump_to_yaw_source,
    link_thrust_loss_to_falling_pack,
    link_to_running_cause,
    link_velocity_rejections_to_late_vz,
    link_vibration_to_oscillation,
    name_the_motor_that_kept_it_down,
    note_oscillation_on_power_loss,
    spikes_of_the_crash,
)
from ardupilot_mcp.model import Severity
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.timeline import hard_hits, is_symptom
from tests.helpers import build_series, interleave_instances, make_flight_log


def _att(t0, t1):
    return make_finding(
        "attitude", Severity.CRITICAL, "Attitude tracking failure (roll)", "x", time_start_s=t0, time_end_s=t1
    )


def _ekf(t0):
    return make_finding(
        "ekf", Severity.CRITICAL, "EKF velocity variance (SV)", "x.", time_start_s=t0, time_end_s=t0 + 2
    )


def test_an_ekf_rejection_inside_a_loss_of_control_is_a_warning_that_says_so():
    ekf = _ekf(12.0)
    downgrade_rejections_after_loss_of_control([_att(10.0, 15.0), ekf])
    assert ekf.severity == Severity.WARN
    assert ekf.evidence.samples["after_loss_of_control_s"] == 2.0
    assert "cannot have caused it" in ekf.explanation


def test_an_ekf_rejection_before_the_loss_of_control_stays_critical():
    ekf = _ekf(8.0)
    downgrade_rejections_after_loss_of_control([_att(10.0, 15.0), ekf])
    assert ekf.severity == Severity.CRITICAL


def test_an_ekf_rejection_long_after_a_recovered_loss_of_control_stays_critical():
    ekf = _ekf(40.0)
    downgrade_rejections_after_loss_of_control([_att(10.0, 15.0), ekf])
    assert ekf.severity == Severity.CRITICAL


def test_an_ekf_rejection_after_motors_lost_power_is_a_warning_that_says_so():
    esc = make_finding(
        "esc",
        Severity.CRITICAL,
        "Motors lost power while still commanded",
        "x",
        time_start_s=10.0,
        time_end_s=30.0,
    )
    ekf = _ekf(11.0)
    downgrade_rejections_after_loss_of_control([esc, ekf])
    assert ekf.severity == Severity.WARN
    assert "after the loss of motor power" in ekf.explanation


def test_other_checks_are_left_alone():
    gps = make_finding("gps", Severity.CRITICAL, "GPS lost 3D fix", "x", time_start_s=12.0)
    downgrade_rejections_after_loss_of_control([_att(10.0, 15.0), gps])
    assert gps.severity == Severity.CRITICAL


def test_a_finding_named_as_the_explanation_is_listed_before_the_one_that_names_it():
    from ardupilot_mcp.consequences import explanations_first

    att = _att(10.0, 15.0)
    att.explained_by = ["Flew far above AIRSPEED_MAX"]
    cause = make_finding("param_audit", Severity.WARN, "Flew far above AIRSPEED_MAX", "x", time_start_s=9.0)
    other = make_finding("gps", Severity.WARN, "Low GPS satellite count", "x", time_start_s=5.0)
    assert explanations_first([att, other, cause]) == [cause, att, other]


def test_an_explanation_missing_from_the_report_changes_nothing():
    from ardupilot_mcp.consequences import explanations_first

    att = _att(10.0, 15.0)
    att.explained_by = ["Flew far above AIRSPEED_MAX"]
    other = make_finding("gps", Severity.WARN, "Low GPS satellite count", "x")
    assert explanations_first([att, other]) == [att, other]


def test_a_position_rejection_traced_to_late_gps_frames_is_listed_after_the_gps():
    from ardupilot_mcp.consequences import explanations_first, link_position_rejections_to_late_gps

    gps = make_finding(
        "gps",
        Severity.WARN,
        "GPS2 update rate dropped below the autopilot's health limit",
        "x",
        time_start_s=24.1,
        time_end_s=160.0,
        samples={"ekf_rejections_linked": 1},
    )
    ekf = make_finding(
        "ekf", Severity.CRITICAL, "EKF position variance (SP) (core 1)", "x.", time_start_s=24.2
    )
    other = make_finding("ekf", Severity.CRITICAL, "EKF velocity variance (SV)", "x.", time_start_s=30.0)
    link_position_rejections_to_late_gps([ekf, other, gps])
    assert ekf.explained_by == [gps.title] and other.explained_by == []
    assert explanations_first([ekf, other, gps])[0] is gps
    # Without the traced link the rejection stands on its own.
    gps.evidence.samples["ekf_rejections_linked"] = 0
    ekf.explained_by = []
    link_position_rejections_to_late_gps([ekf, gps])
    assert ekf.explained_by == []


def test_rejections_during_a_wrong_gps_height_name_the_gps():
    from ardupilot_mcp.consequences import link_rejections_to_gps_height

    def ekf(t):
        return make_finding("ekf", Severity.CRITICAL, "EKF velocity variance (SV)", "x.", time_start_s=t)

    def gps(sev):
        title = "GPS altitude ran away from the barometer"
        return make_finding("gps", sev, title, "x", time_start_s=252.0, time_end_s=340.0)

    before, during = ekf(200.0), ekf(253.0)
    link_rejections_to_gps_height([before, during, gps(Severity.CRITICAL)])
    assert before.explained_by == [] and during.explained_by == ["GPS altitude ran away from the barometer"]
    during = ekf(253.0)
    link_rejections_to_gps_height([during, gps(Severity.WARN)])  # the GPS was not the height source
    assert during.explained_by == []
    title = "EKF height source is not the barometer"
    rangefinder = make_finding("param_audit", Severity.INFO, title, "EK2_ALT_SOURCE=1 makes the rangefinder")
    link_rejections_to_gps_height([ekf(253.0), gps(Severity.CRITICAL), rangefinder])
    assert rangefinder.severity == Severity.INFO  # not the GPS
    setting = make_finding("param_audit", Severity.INFO, title, "EK3_SRC1_POSZ=3 makes GPS the source")
    link_rejections_to_gps_height([ekf(200.0), gps(Severity.CRITICAL), setting])
    assert setting.severity == Severity.INFO  # no rejection to explain
    link_rejections_to_gps_height([during, gps(Severity.CRITICAL), setting])  # 141345_0
    assert during.explained_by == ["GPS altitude ran away from the barometer", setting.title]
    assert setting.severity == Severity.WARN


def test_rejections_during_critical_vibration_name_it():
    # Forum log 115319_0: 13,000 clipping events, then the position and the height were rejected.
    from ardupilot_mcp.consequences import link_rejections_to_vibration

    shake = make_finding(
        "vibration",
        Severity.CRITICAL,
        "Accelerometer clipping (IMU0)",
        "x",
        time_start_s=12.7,
        time_end_s=137.6,
    )
    before, during = _ekf(10.0), _ekf(83.0)
    compass = make_finding(
        "ekf", Severity.CRITICAL, "EKF magnetometer variance (SM)", "x.", time_start_s=83.0, time_end_s=90.0
    )
    link_rejections_to_vibration([before, during, compass, shake])
    assert during.explained_by == [shake.title]
    assert before.explained_by == [] and compass.explained_by == []
    # Forum log 90207_0: both began at one moment, 0.8 ms apart in two message types. Half a second is not one moment.
    together, earlier = _ekf(12.6992), _ekf(12.2)
    link_rejections_to_vibration([together, earlier, shake])
    assert together.explained_by == [shake.title] and "began 0.0 s into" in together.explanation
    assert earlier.explained_by == []


def test_a_compass_rejection_names_motor_interference_on_a_compass_in_use():
    from ardupilot_mcp.checks.util import make_finding
    from ardupilot_mcp.consequences import link_compass_rejection_to_interference

    def pair(severity):
        field = make_finding(
            "compass",
            severity,
            "Compass interference from motors/current",
            "x",
            samples={"interference_pct": 80.0},
        )
        reject = make_finding("ekf", Severity.WARN, "EKF magnetometer variance (SM)", "x", time_start_s=10.0)
        plain, turned = _ekf(20.0), _ekf(20.0)
        turned.evidence.samples["yaw_realigned_s_before"] = 3.0
        link_compass_rejection_to_interference([field, reject, plain, turned])
        assert not plain.explained_by
        assert turned.explained_by == reject.explained_by
        return field.title in reject.explained_by

    assert pair(Severity.WARN)
    assert not pair(Severity.INFO)  # in the grey zone, or a compass that is switched off


def test_ekf_variance_during_a_fall_after_a_disarm_is_a_consequence():
    disarm = make_finding(
        "events", Severity.CRITICAL, "Disarmed in flight (RC switch)", "x", time_start_s=88.1, time_end_s=90.5
    )
    ekf = _ekf(89.0)
    downgrade_rejections_after_loss_of_control([disarm, ekf])
    assert ekf.severity == Severity.WARN


def test_only_a_fault_that_was_over_is_listed_after_a_disarm():
    # A pilot stops the motors of a flyaway because of the fault that is still running.
    from ardupilot_mcp.consequences import survived_faults_last

    def gps(t0, t1):
        return make_finding(
            "gps", Severity.CRITICAL, f"GPS glitch {t0}", "x.", time_start_s=t0, time_end_s=t1
        )

    disarm = make_finding(
        "events",
        Severity.CRITICAL,
        "Disarmed in flight (RC switch)",
        "x",
        time_start_s=200.0,
        time_end_s=203.0,
    )
    over, running = gps(20.0, 25.0), gps(30.0, 200.0)
    assert survived_faults_last([over, running, disarm]) == [running, disarm, over]
    hit = _att(200.0, 203.0)  # the flyaway ended in a collision
    assert survived_faults_last([running, hit]) == [running, hit]


def test_a_velocity_rejection_inside_an_earlier_compass_rejection_names_it():
    from ardupilot_mcp.consequences import link_rejections_to_earlier_compass

    def ekf(title, t0, t1, core):
        return make_finding(
            "ekf", Severity.WARN, title, "x.", time_start_s=t0, time_end_s=t1, samples={"ekf_core": core}
        )

    sm = ekf("EKF magnetometer variance (SM) (core 0)", 10.0, 35.0, 0)
    sv = ekf("EKF velocity variance (SV) (core 0)", 15.0, 36.0, 0)
    other_core = ekf("EKF velocity variance (SV) (core 1)", 15.0, 36.0, 1)
    before = ekf("EKF position variance (SP) (core 0)", 5.0, 6.0, 0)
    link_rejections_to_earlier_compass([sm, sv, other_core, before])
    assert sv.explained_by == [sm.title]
    assert other_core.explained_by == [] and before.explained_by == []
    used = ekf("EKF magnetometer variance (SM) (core 0)", 10.0, 35.0, 0)
    used.evidence.samples["max_SM"] = 0.9  # never rejected, so it explains nothing
    alone = ekf("EKF velocity variance (SV) (core 0)", 15.0, 36.0, 0)
    link_rejections_to_earlier_compass([used, alone])
    assert alone.explained_by == []
    calm = ekf("EKF velocity variance (SV) (core 0)", 30.0, 36.0, 0)
    calm.evidence.samples["compass_high_s_before"] = (
        25.0  # forum log 140808_0: the satellites went, not the compass
    )
    link_rejections_to_earlier_compass([sm, calm])
    assert calm.explained_by == []


def test_an_ekf_rejection_inside_an_attitude_warning_past_30_degrees_is_a_warning():
    osc = make_finding(
        "attitude",
        Severity.WARN,
        "Sustained attitude tracking error (roll) after a roll oscillation",
        "x",
        time_start_s=213.1,
        time_end_s=215.2,
        samples={"peak_err_deg_lean": 120.2, "peak_err_deg_yaw": 10.0},
    )
    ekf = _ekf(213.4)
    downgrade_rejections_after_loss_of_control([osc, ekf])
    assert ekf.severity == Severity.WARN and "attitude excursion" in ekf.explanation
    # A small tracking error is not a loss of control.
    osc.evidence.samples = {"peak_err_deg_roll": 20.0, "peak_err_deg_yaw": 60.0}
    ekf = _ekf(213.4)
    downgrade_rejections_after_loss_of_control([osc, ekf])
    assert ekf.severity == Severity.CRITICAL


def test_an_attitude_loss_during_an_earlier_yaw_imbalance_names_it():
    from ardupilot_mcp.consequences import explanations_first, link_attitude_loss_to_yaw_imbalance

    yaw = make_finding(
        "motors",
        Severity.WARN,
        "Yaw imbalance: constant yaw correction in flight",
        "x",
        time_start_s=4.9,
        time_end_s=54.8,
    )
    att = _att(51.0, 54.8)
    link_attitude_loss_to_yaw_imbalance([att, yaw])
    assert att.explained_by == [yaw.title]
    assert explanations_first([att, yaw])[0] is yaw
    late = _att(80.0, 82.0)
    link_attitude_loss_to_yaw_imbalance([late, yaw])
    assert late.explained_by == []
    # A QuadPlane's imbalance was measured in its hover: it says nothing about a loss on the wing (135787_0).
    yaw.evidence.samples["vtol_only"] = 1.0
    winged = _att(51.0, 54.8)
    link_attitude_loss_to_yaw_imbalance([winged, yaw])
    assert winged.explained_by == []


def test_a_fall_toward_a_motor_that_failed_seconds_before_names_that_motor_not_the_yaw_imbalance():
    # Forum log 78702_0: motor 1 of a hexacopter gave out at 265.8 s and the craft rolled over at 273.2 s.
    from ardupilot_mcp.consequences import (
        link_attitude_loss_to_thrust_loss,
        link_attitude_loss_to_yaw_imbalance,
    )

    def explained(roll=60.0, disarm=30.0):
        zero = [0.0] * 300
        log = make_flight_log(
            {
                "EV": [{"TimeUS": int(at * 1e6), "Id": k} for at, k in ((0, 10), (disarm, 11))],
                "ATT": build_series(
                    0.0, 10.0, DesRoll=zero, Roll=[0.0] * 200 + [roll] * 100, DesPitch=zero, Pitch=zero
                ),
            },
            params={"FRAME_CLASS": 1.0, "FRAME_TYPE": 0.0},
            vehicle_kind="copter",
        )
        yaw = make_finding(
            "motors",
            Severity.WARN,
            "Yaw imbalance: constant yaw correction in flight",
            "x",
            time_start_s=1.0,
            time_end_s=29.0,
        )
        lost = _crit("thrust_loss", "Thrust loss on motor 1", 12.0, 13.0)
        lost.evidence.samples["motor"] = 1.0
        att = _att(20.0, 25.0)
        findings = [att, yaw, lost]
        link_attitude_loss_to_yaw_imbalance(findings, log)
        link_attitude_loss_to_thrust_loss(findings, log)
        return att.explained_by

    assert explained() == ["Thrust loss on motor 1"]  # a plus frame: motor 1 is on the right
    assert explained(roll=-60.0) == []  # the other way: that motor was not it, and neither was the imbalance
    assert explained(disarm=16.0) == [
        "Yaw imbalance: constant yaw correction in flight"
    ]  # an earlier flight's motor


def test_a_recording_that_ended_at_the_end_of_a_loss_of_control_names_it():
    from ardupilot_mcp.consequences import link_recording_end_to_loss_of_control

    def ended():
        return make_finding(
            "integrity",
            Severity.WARN,
            "Recording ended while armed",
            "x.",
            time_start_s=147.9,
            time_end_s=215.2,
            samples={"armed_at_s": 147.9, "log_end_s": 215.2},
        )

    end = ended()
    att = _att(213.1, 215.2)
    link_recording_end_to_loss_of_control([end, att])
    assert end.explained_by == [att.title] and "cut the recording" in end.explanation
    # A loss of control the craft recovered from long before the log stopped says nothing.
    end = ended()
    link_recording_end_to_loss_of_control([end, _att(100.0, 105.0)])
    assert end.explained_by == []


def test_a_thrust_loss_on_an_underpowered_copter_names_it():
    from ardupilot_mcp.consequences import explanations_first, link_thrust_loss_to_underpowered

    under = make_finding("motors", Severity.WARN, "Underpowered: hovers at 69% throttle", "x")
    loss = make_finding("thrust_loss", Severity.CRITICAL, "Thrust loss on motor 4", "x.", time_start_s=50.0)
    link_thrust_loss_to_underpowered([loss, under])
    assert loss.explained_by == [under.title] and "hovers near the top" in loss.explanation
    assert explanations_first([loss, under])[0] is under
    lift = make_finding(
        "motors", Severity.WARN, "No thrust headroom in the hover: lift motor 2 at its maximum", "x"
    )
    weak = make_finding("thrust_loss", Severity.CRITICAL, "Thrust loss on motor 2", "x.", time_start_s=50.0)
    link_thrust_loss_to_underpowered([weak, lift])
    assert weak.explained_by == [lift.title] and "The copter" not in weak.explanation
    alone = make_finding("thrust_loss", Severity.CRITICAL, "Thrust loss on motor 4", "x.")
    link_thrust_loss_to_underpowered([alone])
    assert alone.explained_by == []
    # Found from the vehicle tipping toward the motor: a failed motor, not the weight.
    tipped = make_finding(
        "thrust_loss", Severity.CRITICAL, "Thrust loss on motor 4", "x.", samples={"peak_err_deg": 60.0}
    )
    spun = make_finding(
        "thrust_loss", Severity.CRITICAL, "Thrust loss: yaw spin", "x.", samples={"peak_yaw_rate_dps": 200.0}
    )
    link_thrust_loss_to_underpowered([tipped, spun, under])
    assert tipped.explained_by == [] and spun.explained_by == []


def test_an_attitude_loss_during_a_thrust_loss_names_it():
    from ardupilot_mcp.consequences import link_attitude_loss_to_thrust_loss

    loss = make_finding(
        "thrust_loss", Severity.CRITICAL, "Thrust loss on motor 1", "x.", time_start_s=645.5, time_end_s=646.5
    )
    att = _att(645.8, 650.0)
    link_attitude_loss_to_thrust_loss([att, loss])
    assert att.explained_by == [loss.title] and "thrust loss had begun 0.3 s" in att.explanation
    corner = make_finding(
        "thrust_loss",
        Severity.WARN,
        "The corner of motor 2 dropped for a moment",
        "x.",
        time_start_s=20.0,
        time_end_s=21.0,
    )
    fell = _att(20.2, 21.0)
    link_attitude_loss_to_thrust_loss([fell, corner])
    assert fell.explained_by == [corner.title] and "check that motor first" in fell.explanation
    early = _att(640.0, 650.0)  # lost before the motor did: not its consequence
    link_attitude_loss_to_thrust_loss([early, loss])
    assert early.explained_by == []
    # A long firmware detection (thrust boost logged for half a minute): a loss far into it is
    # a separate event.
    long_loss = make_finding(
        "thrust_loss",
        Severity.CRITICAL,
        "Thrust loss on motor 1, 4",
        "x.",
        time_start_s=797.5,
        time_end_s=830.3,
    )
    late = _att(816.4, 820.0)
    link_attitude_loss_to_thrust_loss([late, long_loss])
    assert late.explained_by == []
    # Held level against the weak motor until that was lost: one failure (forum logs 83521_0, 72610_0).
    at_its_end = _att(831.5, 834.0)
    link_attitude_loss_to_thrust_loss([at_its_end, long_loss])
    assert at_its_end.explained_by == [long_loss.title]
    assert "that motor stopped producing" in at_its_end.explanation
    # Forum log 144361_0: six boosts over 333 s in one finding, with a landing between them.
    long_loss.evidence.time_start_s = 497.0
    again = _att(831.5, 834.0)
    link_attitude_loss_to_thrust_loss([again, long_loss])
    assert again.explained_by == []
    after = _att(832.5, 835.0)
    link_attitude_loss_to_thrust_loss([after, long_loss])
    assert after.explained_by == []


def test_an_attitude_loss_does_not_name_another_motor_than_the_thrust_loss_behind_it():
    def title(motor, start=734.0):
        loss = _crit("thrust_loss", "Thrust-loss pattern on motor 6", start, 757.0)  # forum log 29778_0
        f = _crit("attitude", f"Attitude tracking failure (roll) as motor {motor} lost thrust", 737.0, 759.0)
        link_attitude_loss_to_thrust_loss([loss, f])
        return f.title

    assert title(5) == "Attitude tracking failure (roll)"
    assert title(6).endswith("as motor 6 lost thrust")
    assert title(5, start=745.0).endswith(
        "as motor 5 lost thrust"
    )  # not linked: it began before the other motor


def test_an_attitude_loss_one_sample_before_the_motor_saturates_names_the_thrust_loss():
    # Benchmark log 142364_0: lean past the limit at 317.81 s, motor 4 at maximum from 317.85 s.
    from ardupilot_mcp.consequences import link_attitude_loss_to_thrust_loss

    loss = make_finding(
        "thrust_loss",
        Severity.CRITICAL,
        "Thrust loss on motor 4",
        "x.",
        time_start_s=317.85,
        time_end_s=325.4,
    )
    att, earlier = _att(317.81, 319.3), _att(317.5, 319.3)
    link_attitude_loss_to_thrust_loss([att, earlier, loss])
    assert att.explained_by == [loss.title] and "began at the same moment" in att.explanation
    assert earlier.explained_by == []


def test_vibration_that_starts_with_a_thrust_loss_is_its_effect():
    from ardupilot_mcp.consequences import downgrade_vibration_from_loss

    loss = make_finding(
        "thrust_loss", Severity.CRITICAL, "Thrust loss on motor 4", "x.", time_start_s=317.8, time_end_s=325.4
    )
    with_it, before = (
        make_finding("vibration", Severity.CRITICAL, "Elevated VibeX vibration", "x.", time_start_s=t)
        for t in (317.7, 314.9)
    )
    downgrade_vibration_from_loss([with_it, before, loss])
    assert with_it.severity == Severity.WARN and with_it.explained_by == [loss.title]
    assert before.severity == Severity.CRITICAL and before.explained_by == []  # it may be the cause
    # Thrust boost stayed logged for minutes: what begins to shake later has its own cause.
    later = make_finding("vibration", Severity.CRITICAL, "Elevated VibeX vibration", "x.", time_start_s=400.0)
    loss.evidence.time_end_s = 540.0
    downgrade_vibration_from_loss([later, loss])
    assert later.severity == Severity.CRITICAL and later.explained_by == []


def test_an_attitude_loss_after_the_motors_lost_power_names_it():
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    dead = make_finding(
        "esc",
        Severity.CRITICAL,
        "Motors lost power while still commanded",
        "x.",
        time_start_s=271.8,
        time_end_s=272.9,
    )
    att = _att(272.6, 274.0)
    link_attitude_loss_to_running_fault([att, dead])
    assert att.explained_by == [dead.title]


def test_the_disarm_event_names_the_switch_on_rc_return_finding():
    from ardupilot_mcp.checks.config import RC_RETURN_DISARM_TITLE
    from ardupilot_mcp.consequences import link_disarm_to_rc_return

    cause = make_finding(
        "config", Severity.CRITICAL, RC_RETURN_DISARM_TITLE, "x.", time_start_s=1332.4, time_end_s=1336.8
    )
    disarm = make_finding("events", Severity.INFO, "Disarmed in flight (switch)", "x.", time_start_s=1336.8)
    other = make_finding("events", Severity.INFO, "Disarmed in flight (switch)", "x.", time_start_s=1901.6)
    link_disarm_to_rc_return([disarm, other, cause])
    assert disarm.explained_by == [cause.title] and other.explained_by == []


def test_an_rc_loss_that_ended_before_the_switch_disarm_is_a_warning():
    # Forum logs 141707_0 and 135872_0: RTL flew on until the returning link moved the arm switch.
    from ardupilot_mcp.checks.config import RC_RETURN_DISARM_TITLE
    from ardupilot_mcp.consequences import downgrade_rc_loss_before_return_disarm

    def loss(start: float, end: float):
        return make_finding(
            "rcin", Severity.CRITICAL, "RC signal loss", "x.", time_start_s=start, time_end_s=end
        )

    cause = make_finding(
        "config", Severity.CRITICAL, RC_RETURN_DISARM_TITLE, "x.", time_start_s=298.2, time_end_s=298.4
    )
    caught, later = loss(269.3, 298.1), loss(269.3, 320.0)
    downgrade_rc_loss_before_return_disarm([caught, later, cause])
    assert caught.severity == Severity.WARN and caught.explained_by == [cause.title]
    assert later.severity == Severity.CRITICAL and later.explained_by == []
    alone = loss(269.3, 298.1)
    downgrade_rc_loss_before_return_disarm([alone])
    assert alone.severity == Severity.CRITICAL


def _crit(check: str, title: str, start: float, end: float, types: tuple[str, ...] = ()):
    return make_finding(
        check,
        Severity.CRITICAL,
        title,
        "x.",
        time_start_s=start,
        time_end_s=end,
        message_types=list(types),
    )


def test_a_motor_that_falls_in_a_tip_over_at_takeoff_is_no_failed_motor_for_certain():
    tip = _crit("motors", "Tipped over at takeoff against the controller", 17.75, 18.4)  # 70128_0
    motor = _crit("thrust_loss", "Thrust loss on motor 4", 18.15, 18.9)
    link_to_running_cause([tip, motor])
    assert motor.severity == Severity.WARN and motor.explained_by == [tip.title]


def test_an_attitude_loss_names_the_running_fault_it_began_in():
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    battery = _crit("power", "Battery reached critical voltage", 1159.2, 1168.3)  # 140954_0
    during, before, long_after = _att(1165.7, 1170.1), _att(1100.0, 1101.0), _att(1171.0, 1172.0)
    link_attitude_loss_to_running_fault([battery, during, before, long_after])
    assert battery.title in during.explained_by and before.explained_by == []
    assert battery.title not in long_after.explained_by

    flown = _crit("rcin", "RC signal loss", 344.1, 345.1, ("RCIN", "RCI2"))  # 145881_0
    caught = _crit("rcin", "RC signal loss", 344.1, 345.1, ("RCIN",))
    for loss, expected in ((flown, [flown.title]), (caught, [])):
        att = _att(345.3, 347.4)
        link_attitude_loss_to_running_fault([loss, att])
        assert att.explained_by == expected


@pytest.mark.parametrize(
    ("out", "climb", "named"), [(1.0, -3.0, True), (0.6, -3.0, False), (1.0, 1.0, False)]
)
def test_an_attitude_loss_of_a_copter_that_sank_at_full_throttle_names_its_low_battery(out, climb, named):
    from ardupilot_mcp.consequences import link_attitude_loss_to_spent_pack

    # Forum log 66804_1: 3 s at full throttle and still sinking at 3 to 5 m/s on a pack whose failsafe had fired two minutes before.
    log = make_flight_log(
        {"CTUN": build_series(0.0, 10.0, ThO=[0.7] * 170 + [out] * 30, CRt=[-1.0] * 170 + [climb] * 30)},
        vehicle_kind="copter",
    )
    failsafe = _crit("events", "Error: FAILSAFE_BATT (ECode 1)", 5.0, 5.0)
    att = _att(20.0, 22.0)
    link_attitude_loss_to_spent_pack([att, failsafe], log)
    assert att.explained_by == ([failsafe.title] if named else [])
    alone = _att(20.0, 22.0)
    link_attitude_loss_to_spent_pack([alone], log)
    assert alone.explained_by == []


def test_an_attitude_loss_in_a_later_flight_names_the_yaw_spin_of_that_flight():
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    # Benchmark log 144952_0: spins at 4.8 s and, two flights later, at 97.2 s.
    spin = _crit("motors", "Yaw spin against the controller right after takeoff", 4.8, 6.1)
    spin.evidence.samples.update(last_start_s=97.2, last_end_s=98.0)
    during, between = _att(97.5, 99.5), _att(50.0, 51.0)
    link_attitude_loss_to_running_fault([spin, during, between])
    assert during.explained_by == [spin.title] and "0.3 s after" in during.explanation
    assert between.explained_by == []


def test_a_second_axis_names_the_first_attitude_loss_only():
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    pitch = _crit("attitude", "Attitude tracking failure (pitch)", 41.3, 44.3)  # 142491_0
    roll = _crit("attitude", "Attitude tracking failure (roll)", 44.5, 48.3)
    link_attitude_loss_to_running_fault([roll, pitch])
    assert roll.explained_by == [pitch.title] and pitch.explained_by == []


def test_attitude_losses_after_a_steep_launch_name_it():
    from ardupilot_mcp.consequences import link_attitude_loss_to_steep_launch

    launch = _crit("launch", "Launched too steeply to fly", 18.0, 20.0)
    launch.evidence.samples["on_ground_until_s"] = 60.0
    stall, wreck, next_flight = _att(19.0, 19.9), _att(43.0, 44.7), _att(80.0, 82.0)
    link_attitude_loss_to_steep_launch([stall, wreck, next_flight, launch])
    assert stall.severity == Severity.CRITICAL and stall.explained_by == [launch.title]
    assert wreck.severity == Severity.WARN and "come down" in wreck.explanation  # 143223_0
    assert next_flight.severity == Severity.CRITICAL and next_flight.explained_by == []
    slow, loss = _crit("launch", "Launched too slowly to fly", 18.0, 20.0), _att(19.0, 19.9)
    slow.evidence.samples["on_ground_until_s"] = 60.0
    link_attitude_loss_to_steep_launch([slow, loss])
    assert loss.explained_by == [slow.title] and "too slow to fly" in loss.explanation


def test_a_stall_replaces_the_roll_against_the_ailerons():
    from ardupilot_mcp.checks.calibration import ROLLS_AGAINST_TITLE, UNANSWERED_TITLE
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    stall = _crit("attitude", "Stalled: too slow to stay in the air", 959.0, 962.0)
    for title in (ROLLS_AGAINST_TITLE, UNANSWERED_TITLE):
        rolls = _crit("calibration", title, 959.5, 961.0)
        assert link_attitude_loss_to_running_fault([stall, rolls]) == [stall]
        assert link_attitude_loss_to_running_fault([rolls]) == [rolls]


def test_a_roll_that_does_not_answer_the_ailerons_is_named_by_the_roll_loss():
    from ardupilot_mcp.checks.calibration import UNANSWERED_TITLE
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    fault = make_finding(
        "calibration", Severity.WARN, UNANSWERED_TITLE, "x.", time_start_s=48.0, time_end_s=55.0
    )
    loss = _crit("attitude", "Attitude tracking failure (roll)", 48.6, 55.0)
    link_attitude_loss_to_control_setup([loss, fault])
    assert loss.explained_by == [UNANSWERED_TITLE]
    weak = make_finding(
        "param_audit", Severity.WARN, "Roll control too weak: slow to turn with aileron travel to spare", "x."
    )
    loss = _crit("attitude", "Attitude tracking failure (roll)", 48.6, 55.0)
    link_attitude_loss_to_control_setup([loss, fault, weak])  # 144973_0: this one says why
    assert loss.explained_by == [weak.title]


def test_the_first_attitude_loss_names_a_switched_off_integrator():
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    dead = make_finding(
        "param_audit", Severity.WARN, "Rate integrator switched off: Q_A_RAT_RLL_IMAX is 0", "x."
    )
    first, second = _att(374.4, 376.0), _att(375.1, 376.0)
    link_attitude_loss_to_control_setup([second, dead, first])
    assert first.explained_by == [dead.title] and second.explained_by == []
    motor = _crit("thrust_loss", "Thrust loss on motor 1", 374.0, 376.0)
    failed = _att(374.4, 376.0)
    failed.explained_by.append(motor.title)
    link_attitude_loss_to_control_setup([failed, dead, motor])
    # Forum log 98276_0: five flights on the same setting, then the loss.
    events = [{"TimeUS": int(s * 1e6), "Id": i} for s, i in ((0, 10), (40, 11), (50, 10), (90, 11))]
    t = np.arange(0.0, 90.0, 0.5)
    # 142017_0 was armed before as well, but had never left the ground: there the setting is the reason.
    for height, start, linked in ((8.0, 60.0, False), (8.0, 30.0, True), (0.5, 60.0, True)):
        up = np.where((t > 5.0) & (t < 35.0), height, 0.0)
        log = make_flight_log({"EV": events, "BARO": build_series(0.0, 2.0, Alt=up)}, vehicle_kind="copter")
        loss = _att(start, start + 5.0)
        link_attitude_loss_to_control_setup([dead, loss], log)
        assert bool(loss.explained_by) is linked
    assert failed.explained_by == [motor.title]


def test_the_first_attitude_loss_names_a_reversed_rudder():
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    rudder = _crit("calibration", "Rudder works backwards", 26.6, 1111.5)  # forum log 107732_0
    loss = _att(1109.9, 1111.5)
    link_attitude_loss_to_control_setup([rudder, loss])
    assert loss.explained_by == [rudder.title] and "wrong way" in loss.explanation


def test_a_weak_pitch_loop_is_named_before_the_airspeed_range():
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    weak = make_finding(
        "param_audit", Severity.WARN, "Pitch control too weak: elevator barely used (MIXING_GAIN)", "x."
    )
    loss = _att(14.0, 18.4)  # forum log 117787_1
    loss.explained_by = ["Flew far above AIRSPEED_MAX"]
    link_attitude_loss_to_control_setup([weak, loss])
    assert loss.explained_by == [weak.title, "Flew far above AIRSPEED_MAX"]
    assert loss.severity == Severity.CRITICAL


def test_a_weak_roll_control_is_named_by_a_roll_loss_only():
    from ardupilot_mcp.checks.param_audit import WEAK_ROLL_TITLE
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    weak = make_finding("param_audit", Severity.WARN, WEAK_ROLL_TITLE + " (SCALING_SPEED)", "x.")
    roll, pitch = _att(217.0, 220.0), _att(217.0, 220.0)  # forum log 137589_0
    roll.title, pitch.title = "Attitude tracking failure (roll)", "Attitude tracking failure (pitch)"
    link_attitude_loss_to_control_setup([weak, roll])
    link_attitude_loss_to_control_setup([weak, pitch])
    assert roll.explained_by == [weak.title] and pitch.explained_by == []


def test_an_unexplained_attitude_loss_names_a_missing_tune():
    from ardupilot_mcp.consequences import link_attitude_loss_to_missing_tune

    untuned = make_finding("param_audit", Severity.WARN, "Initial tuning parameters never set", "x.")
    loss = _att(51.3, 54.5)  # forum log 146609_0
    link_attitude_loss_to_missing_tune([loss, untuned])
    assert loss.explained_by == [untuned.title]
    explained = _att(51.3, 54.5)
    explained.explained_by = ["Thrust loss on motor 2"]
    link_attitude_loss_to_missing_tune([explained, untuned])
    assert explained.explained_by == ["Thrust loss on motor 2"]


@pytest.mark.parametrize(
    "title",
    [
        "Unusually low roll rate gain",  # forum logs 69913_0, 90253_0
        "Roll rate gain is zero",  # 11018_0
        "Sluggish roll and pitch: the helicopter follows its targets late",  # 135104_0
        "Constant roll offset in flight (6 deg off the target)",  # 81252_0
    ],
)
def test_an_unexplained_roll_loss_names_a_roll_control_too_weak_to_follow(title):
    from ardupilot_mcp.consequences import link_attitude_loss_to_missing_tune

    weak = make_finding("param_audit", Severity.WARN, title, "x.")
    roll, pitch = _att(9.0, 12.0), _att(9.0, 12.0)
    roll.title, pitch.title = "Attitude tracking failure (roll)", "Attitude tracking failure (pitch)"
    link_attitude_loss_to_missing_tune([roll, weak])
    assert roll.explained_by == [title]
    if "roll and pitch" not in title:
        link_attitude_loss_to_missing_tune([pitch, weak])
        assert pitch.explained_by == []


def test_an_attitude_loss_nothing_else_explains_names_an_angle_gain_out_of_range():
    from ardupilot_mcp.checks.param_audit import _angle_gains
    from ardupilot_mcp.consequences import explanations_first, link_attitude_loss_to_missing_tune

    (gain,) = _angle_gains({"ATC_ANG_RLL_P": 1.74, "ATC_ANG_PIT_P": 18.0})
    loss = _att(431.8, 433.9)
    link_attitude_loss_to_missing_tune([loss, gain])
    assert loss.explained_by == [gain.title] and "may not hold this airframe" in loss.explanation
    assert explanations_first([loss, gain]) == [gain, loss]
    # A loss with an explanation of its own keeps it (135782_0: the motors' power went), and a recovered one names nothing.
    explained, recovered = _att(431.8, 433.9), _att(301.4, 302.9)
    explained.explained_by = ["Motors lost power while still commanded"]
    recovered.severity = Severity.WARN
    link_attitude_loss_to_missing_tune([explained, gain])
    link_attitude_loss_to_missing_tune([recovered, gain])
    assert (
        explained.explained_by == ["Motors lost power while still commanded"] and not recovered.explained_by
    )
    # Forum log 88325_0 lost pitch, whose gain is in range: named, and said so.
    pitch = _crit("attitude", "Attitude tracking failure (pitch)", 431.8, 433.9)
    link_attitude_loss_to_missing_tune([pitch, gain])
    assert pitch.explained_by == [gain.title] and "on the other axis" in pitch.explanation
    assert "other axis" not in loss.explanation


def _whole_report(found, **log):
    """The report on these findings, through every pass, in the order the orchestrator runs them."""
    from ardupilot_mcp.checks.base import Check
    from ardupilot_mcp.orchestrator import diagnose

    class Given(Check):
        id = title = category = description = "given"

        def run(self, log):
            return found

    return diagnose(make_flight_log(log, vehicle_kind="copter"), checks=[Given()]).findings


def test_a_missing_tune_is_named_only_when_no_other_link_explains_the_loss():
    from ardupilot_mcp.checks.attitude import OSC_AT_LOSS
    from ardupilot_mcp.checks.param_audit import UNTUNED_TITLE, _angle_gains
    from ardupilot_mcp.checks.rcin import THROTTLE_CUT_TITLE

    modes = [{"TimeUS": 0, "ModeNum": 5, "Rsn": 1}, {"TimeUS": 50_000_000, "ModeNum": 9, "Rsn": 6}]
    swing = _crit("attitude", "Rate controller output oscillates (roll)", 5.0, 61.0)
    swing.severity, swing.evidence.samples[OSC_AT_LOSS] = Severity.WARN, 1.0
    causes = (
        (_crit("gps", "GPS lost 3D fix during the flight", 45.0, 80.0), {"MODE": modes}),
        (_crit("rcin", THROTTLE_CUT_TITLE, 55.0, 70.0), {}),
        (swing, {}),
    )
    for cause, log in causes:
        for setting in (
            make_finding("param_audit", Severity.WARN, UNTUNED_TITLE, "x."),
            _angle_gains({"ATC_ANG_RLL_P": 2.0})[0],
        ):
            loss = _att(60.0, 62.0)
            _whole_report([cause, setting, loss], **log)
            assert loss.explained_by == [cause.title], setting.title


def test_a_fault_measured_at_one_moment_explains_the_loss_on_its_axis_at_that_moment():
    from ardupilot_mcp.checks.calibration import NOSE_FALLS_TITLE, NOSE_RISES_TITLE
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    def pitch(t0, t1):
        return _crit("attitude", "Attitude tracking failure (pitch)", t0, t1)

    roll, lost = _att(58.6, 60.4), pitch(179.0, 183.8)  # forum log 120353_0
    falls = _crit("calibration", NOSE_FALLS_TITLE, 181.9, 183.9)
    link_attitude_loss_to_control_setup([roll, lost, falls])
    assert roll.explained_by == [] and lost.explained_by == [falls.title]
    early, running = pitch(100.0, 102.0), pitch(889.6, 929.6)  # forum log 89643_0
    rises = _crit("calibration", NOSE_RISES_TITLE, 921.5, 922.1)
    link_attitude_loss_to_control_setup([early, running, rises])
    assert early.explained_by == [] and running.explained_by == [rises.title]
    # Without a loss on its own axis, the roll that began during it is its effect (65883_0); one before it is not.
    before, during = _att(58.6, 60.4), _att(382.7, 384.2)
    rises = _crit("calibration", NOSE_RISES_TITLE, 382.4, 383.2)
    link_attitude_loss_to_control_setup([before, during, rises])
    assert before.explained_by == [] and during.explained_by == [rises.title]


def test_a_recording_that_stopped_while_the_craft_shook_names_the_oscillation():
    from ardupilot_mcp.consequences import link_shaking_stop_to_oscillation

    osc = _crit("attitude", "Uncommanded roll oscillation", 20.0, 40.0)
    stop = _crit("integrity", "Recording ended while armed, in the air and shaking", 5.0, 41.0)
    plain = _crit("integrity", "Recording ended while armed", 5.0, 41.0)
    link_shaking_stop_to_oscillation([stop, plain, osc])
    assert stop.explained_by == [osc.title] and plain.explained_by == []
    alone = _crit("integrity", "Recording ended while armed, in the air and shaking", 5.0, 41.0)
    link_shaking_stop_to_oscillation([alone])
    assert alone.explained_by == []


def test_a_battery_feed_cut_in_the_fall_of_a_failed_motor_is_a_warning():
    from ardupilot_mcp.consequences import downgrade_voltage_drop_after_loss_of_control

    def severity(title, *others):
        cut = _crit("power", title, 366.6, 366.8)  # forum log 103707_1
        downgrade_voltage_drop_after_loss_of_control([cut, *others])
        return cut.severity

    feed = "Sudden voltage drop: the battery feed was cut"
    motor = _crit("thrust_loss", "Thrust loss on motor 1", 363.5, 366.0)
    assert severity(feed, motor) == Severity.WARN
    assert severity(feed, _crit("thrust_loss", "Thrust loss on motor 1", 340.0, 342.0)) == Severity.CRITICAL
    assert severity(feed, _att(363.5, 366.0)) == Severity.CRITICAL  # the cut may be why the attitude went
    assert severity("Sudden voltage drop", motor) == Severity.CRITICAL


def test_a_radio_failsafe_long_before_a_motor_failed_is_listed_after_it():
    from ardupilot_mcp.consequences import survived_faults_last

    motor = _crit("thrust_loss", "Thrust-loss pattern on motor 6", 734.0, 750.0)  # forum log 29778_0
    radio = _crit("firmware", "Mode changed by radio failsafe", 684.4, 760.0)
    assert survived_faults_last([radio, motor]) == [motor, radio]
    radio = _crit("firmware", "Mode changed by radio failsafe", 728.0, 760.0)
    assert survived_faults_last([radio, motor]) == [radio, motor]
    radio, lost = _crit("firmware", "Mode changed by radio failsafe", 684.4, 760.0), _att(734.0, 736.0)
    assert survived_faults_last([radio, lost]) == [radio, lost]  # what the failsafe did may have led to it


def test_a_bare_attitude_loss_of_an_earlier_flight_is_listed_after_the_motor_that_failed():
    from ardupilot_mcp.consequences import earlier_flight_last

    tipped, crash = _att(7.9, 9.0), _crit("firmware", "Firmware detected a crash and disarmed", 9.9, 9.9)
    motor = _crit("thrust_loss", "Thrust loss on motor 1", 363.5, 366.0)  # forum log 103707_1
    assert earlier_flight_last([tipped, crash, motor], 291.4) == [motor, tipped, crash]
    assert earlier_flight_last([tipped, crash, motor], 0.0) == [tipped, crash, motor]  # the same flight
    assert earlier_flight_last([tipped, crash, motor], None) == [tipped, crash, motor]
    wired = _crit("motors", "Tipped over at takeoff against the controller", 7.9, 9.0)
    assert earlier_flight_last([wired, motor], 291.4) == [wired, motor]  # it names its fault


def test_a_navigation_fault_the_vehicle_flew_through_is_listed_after_the_loss_of_control():
    from ardupilot_mcp.consequences import survived_faults_last

    dead = _crit("esc", "Motors lost power while still commanded", 97.8, 98.9)  # forum log 143268_0
    long_running = _crit("ekf", "EKF magnetometer variance (SM)", 4.2, 99.1)
    over = _crit("gps", "GPS lost 3D fix during the flight", 60.0, 70.0)
    recent = _crit("compass", "Unstable compass field strength", 90.0, 99.0)
    order = survived_faults_last([long_running, over, recent, dead])
    assert order == [recent, dead, long_running, over]
    assert "flew on under control" in long_running.explanation and "flew on" not in recent.explanation
    assert survived_faults_last([long_running, over]) == [long_running, over]  # no loss of control


def test_a_receiver_that_kept_losing_its_fix_is_listed_after_the_motor_that_failed_minutes_later():
    from ardupilot_mcp.consequences import survived_faults_last

    motor = _crit("thrust_loss", "Thrust loss on motor 4", 1085.4, 1087.5)  # forum log 101332_0
    gps = _crit("gps", "GPS2 lost 3D fix during the flight", 789.2, 1085.2)
    assert survived_faults_last([gps, motor]) == [motor, gps]
    hit = _att(1085.4, 1087.5)  # without a motor to blame the position may have led to it
    assert survived_faults_last([gps, hit]) == [gps, hit]


def test_an_attitude_error_while_the_interlock_is_off_names_it():
    from ardupilot_mcp.checks.events import INTERLOCK_TITLE
    from ardupilot_mcp.consequences import link_attitude_to_interlock

    def run(error_s):  # forum log 90624_0: the switch went off 1 m up, the roll error came two seconds later
        stop = make_finding("events", Severity.INFO, INTERLOCK_TITLE, "x", time_start_s=31.3, time_end_s=38.6)
        error = make_finding(
            "attitude",
            Severity.WARN,
            "Sustained attitude tracking error (roll)",
            "x",
            time_start_s=error_s,
            time_end_s=38.0,
        )
        link_attitude_to_interlock([stop, error])
        return stop.severity, error.explained_by

    assert run(33.5) == (Severity.WARN, [INTERLOCK_TITLE])
    assert run(30.0) == (Severity.INFO, [])  # control was going already


def test_two_receivers_that_lose_the_fix_together_say_so_once():
    from ardupilot_mcp.consequences import link_velocity_rejections_to_gps_loss

    receivers = [_crit("gps", f"GPS{n} lost 3D fix during the flight", 60.0, 70.0) for n in (1, 2)]
    ekf = _crit("ekf", "EKF position variance (SP)", 60.5, 64.0)
    link_velocity_rejections_to_gps_loss([*receivers, ekf])
    assert ekf.explained_by == [r.title for r in receivers]
    assert ekf.explanation.count("around the same moment") == 1


def test_a_yaw_spin_during_a_thrust_loss_names_it():
    loss = _crit("thrust_loss", "Thrust loss on motor 1", 100.0, 120.0)
    spin = _crit("motors", "Yaw spin against the controller in flight", 118.0, 121.0)
    link_attitude_loss_to_thrust_loss([loss, spin])
    assert spin.explained_by == ["Thrust loss on motor 1"]
    assert "the heading was lost" in spin.explanation


def test_a_yaw_spin_on_one_pinned_motor_names_the_thrust_loss_of_that_motor():
    # Forum log 98067_0: the copter spun with motor 4 at its maximum, 11 s before the thrust-loss pattern was complete.
    from ardupilot_mcp.consequences import explanations_first

    def run(pinned, spin_s=71.7):
        loss = _crit("thrust_loss", "Thrust loss on motor 4", 82.7, 83.3)
        loss.evidence.samples["motor"] = 4
        spin = _crit("motors", "Yaw spin against the controller in flight", spin_s, spin_s + 5.0)
        if pinned:
            spin.evidence.samples["pinned_motor"] = pinned
        link_attitude_loss_to_thrust_loss([spin, loss])
        return spin, explanations_first([spin, loss])[0].title

    spin, first = run(4)
    assert first == "Thrust loss on motor 4" and "began 11.0 s after this" in spin.explanation
    assert "began 7.3 s before this" in run(4, spin_s=90.0)[0].explanation
    for pinned in (2, None):  # another motor, or none that stood out: two events
        assert run(pinned)[0].explained_by == []


def test_an_esc_cut_out_after_an_oscillating_output_mentions_the_heat():
    noise = make_finding("attitude", Severity.WARN, "Rate controller output oscillates (roll)", "x")
    cut = _crit("esc", "Motors lost power while still commanded", 100.0, 101.0)
    assert "overheats ESCs" not in note_oscillation_on_power_loss([cut])[0].explanation
    note_oscillation_on_power_loss([noise, cut])
    assert "overheats ESCs" in cut.explanation and cut.explained_by == []


def test_velocity_rejections_name_a_late_receiver_only_when_it_was_in_use():
    # Forum log 145422_0: a RemoteID module relayed the GPS data late.
    def run(share):
        late = make_finding(
            "gps",
            Severity.WARN,
            "GPS2 vertical velocity lags its altitude by 0.4 s",
            "x",
            samples={"in_use_share": share},
        )
        sv = make_finding(
            "ekf", Severity.WARN, "EKF velocity variance (SV) (core 0)", "x", time_start_s=180.0
        )
        link_velocity_rejections_to_late_vz([late, sv])
        return sv.explained_by

    assert run(1.0) == ["GPS2 vertical velocity lags its altitude by 0.4 s"]
    assert run(0.1) == []


def test_a_voltage_drop_while_the_motors_fight_for_the_attitude_is_a_warning():
    # Forum log 98528_0: 6 V in 0.1 s, 18 s into a growing swing, with no current sensor.
    from ardupilot_mcp.consequences import downgrade_voltage_drop_after_loss_of_control

    def drop(t, compensated):
        return make_finding(
            "power",
            Severity.CRITICAL,
            "Sudden voltage drop",
            "x.",
            time_start_s=t,
            samples={"load_compensated": compensated},
        )

    during, before, measured = drop(105.0, 0.0), drop(90.0, 0.0), drop(105.0, 1.0)
    downgrade_voltage_drop_after_loss_of_control([_att(100.0, 110.0), during, before, measured])
    assert during.severity == Severity.WARN and "driven hard" in during.explanation
    assert before.severity == measured.severity == Severity.CRITICAL


def test_a_stall_explains_the_attitude_loss_and_comes_before_a_compass_rejection():
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault, survived_faults_last

    mag = _crit("ekf", "EKF magnetometer variance (SM) (core 0)", 168.8, 180.6)  # forum log 57706_0
    speed = _crit("ekf", "EKF velocity variance (SV) (core 0)", 168.8, 180.6)
    stall = _crit("attitude", "Stalled: too slow to stay in the air", 171.4, 176.0)
    loss = _att(172.4, 176.0)
    stall.evidence.samples["pilot_set_throttle"] = 1.0  # FBWA
    link_attitude_loss_to_running_fault([mag, speed, stall, loss])
    assert loss.explained_by == [stall.title] and stall.explained_by == []
    assert survived_faults_last([mag, speed, stall, loss]) == [speed, stall, loss, mag]
    assert survived_faults_last([mag, loss]) == [mag, loss]
    # TECS flying on GPS speed less an EKF wind estimate: a wrong heading can be why it flew too slowly.
    stall.evidence.samples["pilot_set_throttle"] = 0.0
    assert survived_faults_last([mag, stall, loss]) == [mag, stall, loss]


def test_a_stall_after_the_forward_motor_stopped_is_its_effect():
    from ardupilot_mcp.consequences import (
        downgrade_rejections_after_loss_of_control,
        link_attitude_loss_to_running_fault,
    )

    motor = _crit(
        "esc", "Forward motor lost power while still commanded", 1110.6, 1262.6
    )  # forum log 99302_0
    stall = _crit("attitude", "Stalled: too slow to stay in the air", 1153.3, 1156.7)
    loss = _att(1154.3, 1156.7)
    link_attitude_loss_to_running_fault([motor, stall, loss])
    assert stall.severity == Severity.WARN and stall.explained_by == [motor.title]
    assert loss.severity == Severity.CRITICAL and motor.title in loss.explained_by
    # A gliding plane is still under control: an EKF rejection meanwhile stands on its own.
    ekf = _crit("ekf", "EKF velocity variance (SV)", 1200.0, 1210.0)
    downgrade_rejections_after_loss_of_control([motor, ekf])
    assert ekf.severity == Severity.CRITICAL


def test_a_finding_that_began_inside_the_fault_behind_it_names_it():
    # Forum logs 129116 (yaw spin in vibration), 140907 (transition at full throttle, too slow) and
    # 115319 (disarmed while the EKF's height had left the barometer).
    slow = make_finding(
        "param_audit",
        Severity.WARN,
        "Flew below AIRSPEED_MIN at full throttle",
        "x.",
        time_start_s=55.5,
        time_end_s=74.2,
    )
    pairs = (
        (
            _crit("motors", "Yaw spin against the controller right after takeoff", 16.3, 16.9),
            _crit("vibration", "Elevated VibeZ vibration", 15.1, 19.4),
        ),
        (_crit("firmware", "QuadPlane transition to forward flight failed", 74.5, 74.5), slow),
        (
            _crit("events", "Disarmed in flight (RC switch)", 132.4, 136.0),
            _crit("ekf", "EKF height variance (SH)", 115.4, 132.4),
        ),
        (
            _crit("events", "Error: FAILSAFE_FENCE (ECode 1)", 149.7, 149.7),
            _crit("motors", ZERO_CLIMB_TITLE, 144.0, 154.7),
        ),
        (
            _crit("events", "Disarmed in flight (RC switch)", 154.8, 154.8),
            _crit("motors", ZERO_CLIMB_TITLE, 144.0, 154.7),
        ),
    )
    for effect, cause in pairs:
        link_to_running_cause([effect, cause])
        assert effect.explained_by == [cause.title] and effect.severity == Severity.CRITICAL

    later = _crit("vibration", "Elevated VibeZ vibration", 16.5, 19.4)  # the spin shook it, not the reverse
    spin = _crit("motors", "Yaw spin against the controller in flight", 16.3, 16.9)
    assert link_to_running_cause([spin, later])[0].explained_by == []


def test_a_gps_unit_that_stops_in_a_loss_of_control_is_not_the_cause():
    # Forum logs 135472_0, 140954_0 and 143216_0.
    unit = make_finding(
        "gps", Severity.CRITICAL, "GPS and compass stopped together", "x", time_start_s=11.0, time_end_s=30.0
    )
    ekf = _ekf(12.0)
    link_faults_to_stopped_unit([_att(10.0, 15.0), unit, ekf])
    assert unit.severity == Severity.WARN and "did not cause it" in unit.explanation
    assert ekf.explained_by == []


def test_an_overcurrent_of_the_peripheral_ports_is_told_by_the_gps_that_stopped_with_it():
    def told(gps_t, title="GPS and compass stopped together"):
        gps = _crit("gps", title, gps_t, 30.0)
        over = make_finding(
            "power", Severity.WARN, OVERLOAD_TITLE, "An overcurrent.", time_start_s=11.0, time_end_s=11.5
        )
        return join_overload_to_gps_loss([gps, over])

    (gps,) = told(10.5)  # forum logs 79582_0, 91009_0 and 50142_1
    assert gps.explanation.endswith("An overcurrent.") and OVERLOAD_TITLE in gps.related[0]
    assert len(told(10.8, "GPS lost 3D fix during the flight")) == 1  # 16834_0
    assert len(told(5.0)) == len(told(12.0)) == 2  # 18553_0: another event


def test_no_lift_off_names_the_motor_that_also_showed_the_thrust_loss_pattern():
    def told(motor, outputs="1 stood at the maximum (motor5) and motor6 at 1381 us"):
        stuck = make_finding(
            "motors", Severity.CRITICAL, "No lift-off at full throttle", outputs, time_start_s=356.0
        )
        pattern = make_finding(
            "thrust_loss", Severity.WARN, "x", "x", time_start_s=11.5, samples={"motor": motor}
        )
        return name_the_motor_that_kept_it_down([stuck, pattern])[0]

    f = told(5.0)  # forum log 28770_1
    assert "Motor 5 also showed the thrust-loss pattern at t=11.5s" in f.explanation
    assert f.recommendation.startswith("Check motor 5 first")
    assert "first suspect" not in told(2.0).explanation
    assert "first suspect" not in told(5.0, "2 stood at the maximum (motor1, motor5)").explanation


def test_power_lost_in_a_tumble_names_the_loss_of_control():
    from ardupilot_mcp.consequences import link_power_loss_to_tumble

    motor = _crit("thrust_loss", "Thrust loss on motor 1", 64.2, 64.5)
    power = _crit("esc", "Motors lost power while still commanded", 65.1, 66.0)
    link_power_loss_to_tumble([motor, _att(64.4, 65.0), power])
    assert power.explained_by == []  # the power went first
    power.evidence.samples["tumbled_at_s"] = 64.5
    link_power_loss_to_tumble([_att(64.4, 65.0), motor, power])
    assert power.explained_by == [motor.title]


def test_vibration_a_motor_outlived_is_listed_after_its_failure():
    from ardupilot_mcp.consequences import survived_faults_last

    clip = _crit("vibration", "Accelerometer clipping (IMU0)", 43.0, 2494.0)  # forum log 125755_0
    motor = _crit("thrust_loss", "Thrust loss on motor 4", 2493.6, 2494.0)
    assert survived_faults_last([clip, motor]) == [motor, clip]
    late = _crit("vibration", "Accelerometer clipping (IMU0)", 2480.0, 2494.0)
    assert survived_faults_last([late, motor]) == [late, motor]


def test_a_thrust_loss_after_the_motors_lost_power_names_it():
    power = _crit("esc", "Motors lost power while still commanded", 189.8, 194.1)  # forum log 143932_0
    thrust = _crit("thrust_loss", "Thrust loss", 191.7, 192.7)
    link_to_running_cause([thrust, power])
    assert thrust.explained_by == [power.title] and power.explained_by == []


def test_an_attitude_loss_the_vehicle_recovered_from_is_a_warning():
    lost = _att(10.0, 12.0)
    downgrade_recovered_attitude_loss([lost], None)
    assert lost.severity == Severity.CRITICAL
    downgrade_recovered_attitude_loss([lost, _ekf(11.0)], 12.0)
    assert lost.severity == Severity.WARN and "came down level" in lost.explanation
    # Forum log 142096_0: the last excursion of the log ended at 725 s, this one at 599 s.
    first = _att(10.0, 12.0)
    downgrade_recovered_attitude_loss([first], 90.0)
    assert "by 12.0 s" in first.explanation


def test_a_loss_the_plane_flew_on_after_is_a_warning_and_a_later_one_is_not():
    lost, later = _att(10.0, 12.0), _att(130.0, 132.0)
    assert downgrade_loss_flown_on_after([lost], None)[0].severity == Severity.CRITICAL
    downgrade_loss_flown_on_after([lost, later], (12.0, 157.0))
    assert lost.severity == Severity.WARN and "another 157 s" in lost.explanation
    assert "came down level" not in lost.explanation  # that flight may have ended in a crash
    assert later.severity == Severity.CRITICAL


def test_rejections_as_the_gps_fix_is_lost_name_the_gps():
    # Forum log 140808_0: the velocity ratio rose 1 s before the receiver reported the lost fix.
    from ardupilot_mcp.consequences import link_velocity_rejections_to_gps_loss

    def explained(t, *others):
        gps = make_finding(
            "gps",
            Severity.CRITICAL,
            "GPS lost 3D fix during the flight",
            "x",
            time_start_s=76.3,
            time_end_s=100.0,
        )
        ekf = make_finding("ekf", Severity.CRITICAL, "EKF velocity variance (SV)", "x.", time_start_s=t)
        link_velocity_rejections_to_gps_loss([ekf, gps, *others])
        return bool(ekf.explained_by)

    assert explained(75.3) and explained(77.0) and not explained(60.0)
    tumble = make_finding(
        "attitude", Severity.CRITICAL, "Attitude tracking failure (roll)", "x", time_start_s=75.0
    )
    assert not explained(75.3, tumble)

    # Forum log 101332_0: two receivers lost it together, and the report said the same sentence twice.
    pair = [
        make_finding(
            "gps", Severity.CRITICAL, f"GPS{n} lost 3D fix during the flight", "x", time_start_s=76.3
        )
        for n in (2, 1)
    ]
    ekf = make_finding("ekf", Severity.CRITICAL, "EKF position variance (SP)", "x.", time_start_s=76.3)
    link_velocity_rejections_to_gps_loss([ekf, *pair])
    assert len(ekf.explained_by) == 2
    assert ekf.explanation.count("so look at the GPS first") == 1
    assert ekf.explanation.endswith("GPS1 lost its fix at t=76.3s as well.")


def test_a_rejection_at_its_worst_as_the_gps_fix_is_lost_names_the_gps():
    # Forum log 103657_1: brief rejections from 26 s on, the 14 s one while the fix was gone (337 to 352 s).
    from ardupilot_mcp.consequences import link_velocity_rejections_to_gps_loss

    def explained(title, peak):
        gps = make_finding(
            "gps",
            Severity.CRITICAL,
            "GPS lost 3D fix during the flight",
            "x",
            time_start_s=337.5,
            time_end_s=352.1,
        )
        ekf = make_finding(
            "ekf", Severity.CRITICAL, title, "x.", time_start_s=26.2, samples={"peak_at_s": peak}
        )
        link_velocity_rejections_to_gps_loss([ekf, gps])
        return ekf.explained_by

    assert explained("EKF velocity variance (SV)", 349.0) == ["GPS lost 3D fix during the flight"]
    assert not explained("EKF velocity variance (SV)", 186.0)  # the worst one was another event
    assert not explained("EKF height variance (SH)", 349.0)


def test_rejections_of_a_receiver_that_was_wrong_itself_name_the_gps():
    # Forum log 33955_0: a GPS altitude that ran away, only a warning, as the EKF rejected the stepping position.
    from ardupilot_mcp.consequences import explanations_first, link_rejections_to_wrong_gps

    def linked(*others, gps_title="GPS altitude ran away from the barometer", known=(), **samples):
        gps = make_finding("gps", Severity.WARN, gps_title, "x", time_start_s=233.6, time_end_s=256.3)
        ekf = make_finding(
            "ekf", Severity.CRITICAL, "EKF position variance (SP)", "x.", time_start_s=233.8, samples=samples
        )
        ekf.explained_by = list(known)
        link_rejections_to_wrong_gps([ekf, gps, *others])
        return ekf, gps

    wrong = {"gps_doubtful_at_s": 233.8, "gps_position_step_m": 17.8}
    ekf, gps = linked(**wrong)
    assert ekf.explained_by == [gps.title] and "stepped 18 m" in ekf.explanation
    assert ekf.severity == Severity.CRITICAL and gps.severity == Severity.WARN
    assert explanations_first([ekf, gps]) == [gps, ekf]
    # A receiver whose own data were fine (the barometer or the EKF may be wrong), another receiver, a GPS finding
    # that says nothing about the solution, a rejection already explained, or one inside a loss of control.
    assert linked()[0].explained_by == []
    assert (
        linked(gps_receiver=2, gps_title="GPS1 altitude ran away from the barometer", **wrong)[0].explained_by
        == []
    )
    assert linked(gps_title="High GPS HDOP, peak 2.3", **wrong)[0].explained_by == []
    assert linked(known=["Elevated VibeZ vibration"], **wrong)[0].explained_by == ["Elevated VibeZ vibration"]
    assert linked(_att(230.0, 240.0), **wrong)[0].explained_by == []


def test_rejections_while_flying_on_a_wrong_heading_name_it():
    # Forum log 88482_0: a heading 104 deg wrong for the whole flight, compass and position rejected all through it.
    from ardupilot_mcp.consequences import link_rejections_to_wrong_heading

    title = "Heading is about 104 deg wrong in flight"
    off = {"heading_error_deg": -104.0, "off_from_s": 25.0, "off_to_s": 40.0}

    def explained(ekf, start, end, known=(), others=(), rejected=(17.0, 60.0)):
        ratio = [1.5 if rejected[0] <= s / 10 <= rejected[1] else 0.8 for s in range(700)]
        log = make_flight_log({"XKF4": build_series(0.0, 10.0, SM=ratio, SV=ratio, SP=ratio, SH=ratio)})
        heading = make_finding("compass", Severity.WARN, title, "x.", samples=off)
        f = make_finding(
            "ekf", Severity.CRITICAL, ekf, "x.", time_start_s=start, time_end_s=end, message_types=["XKF4"]
        )
        f.explained_by.extend(known)
        link_rejections_to_wrong_heading([f, heading, *others], log)
        return f.explained_by

    assert explained("EKF magnetometer variance (SM)", 17.0, 60.0) == [title]
    assert explained("EKF position variance (SP)", 30.0, 35.0) == [title]
    # 130747_0: every rejection came after that stretch.
    assert not explained("EKF magnetometer variance (SM)", 17.0, 60.0, rejected=(41.0, 60.0))
    # Another stretch, the height, a cause already found, or a craft that was tumbling.
    assert not explained("EKF position variance (SP)", 41.0, 60.0)
    assert not explained("EKF height variance (SH)", 17.0, 60.0)
    assert explained("EKF magnetometer variance (SM)", 17.0, 60.0, known=["Compass interference"]) == [
        "Compass interference"
    ]
    assert not explained("EKF velocity variance (SV)", 30.0, 35.0, others=[_att(28.0, 36.0)])


def test_a_gps_glitch_while_flying_on_a_wrong_heading_names_it():
    # Forum log 27480_0: a healthy receiver, a heading 158 deg wrong from negative COMPASS_DIA values.
    from ardupilot_mcp.consequences import link_rejections_to_wrong_heading

    title = "Heading is about 158 deg wrong in flight"

    def linked(t, others=()):
        off = {"heading_error_deg": -158.0, "off_from_s": 13.0, "off_to_s": 53.0}
        heading = make_finding("compass", Severity.WARN, title, "x.", samples=off)
        glitch = make_finding("events", Severity.WARN, "Error: GPS (ECode 2)", "x.", time_start_s=t)
        link_rejections_to_wrong_heading([heading, glitch, *others], make_flight_log({}))
        return glitch, heading

    glitch, heading = linked(19.4)
    assert glitch.explained_by == [title] and "no fault of the GPS" in glitch.explanation
    assert heading.explained_by == []
    assert linked(80.0)[0].explained_by == [] and linked(5.0)[0].explained_by == []
    assert linked(19.4, [_att(18.0, 30.0)])[0].explained_by == []  # it was tumbling
    backwards = "Compass 1 reads the field backwards: COMPASS_DIA_X/Y/Z are negative"
    assert linked(19.4, [make_finding("calibration", Severity.WARN, backwards, "x.")])[1].explained_by == [
        backwards
    ]


def test_height_rejections_in_barometer_lane_switches_name_the_barometer():
    # Forum logs 146571_0, 145480_0 and 145480_1.
    from ardupilot_mcp.checks.ekf import LANE_BARO_TITLE
    from ardupilot_mcp.consequences import link_height_rejections_to_barometer

    def explained(title, start, end, cause=LANE_BARO_TITLE):
        lanes = make_finding("ekf", Severity.WARN, cause, "x.", time_start_s=44.0, time_end_s=429.0)
        f = make_finding("ekf", Severity.CRITICAL, title, "x.", time_start_s=start, time_end_s=end)
        link_height_rejections_to_barometer([f, lanes])
        return f.explained_by

    assert explained("EKF height variance (SH) (core 1)", 47.0, 176.0) == [LANE_BARO_TITLE]
    assert not explained("EKF height variance (SH) (core 1)", 440.0, 450.0)
    assert not explained("EKF velocity variance (SV) (core 1)", 47.0, 176.0)
    assert not explained(
        "EKF height variance (SH) (core 1)", 47.0, 176.0, "EKF primary core changed (lane switch)"
    )


def test_a_flight_stick_that_disarmed_the_vehicle_puts_its_switch_first():
    # Forum log 144992_0: RC4_OPTION 153 on the yaw stick.
    from ardupilot_mcp.checks.config import STICK_ARM_TITLE
    from ardupilot_mcp.consequences import link_disarm_to_stick_switch

    def run(severity):
        setup = make_finding("config", Severity.WARN, STICK_ARM_TITLE, "x.")
        disarm = make_finding("events", severity, "Disarmed in flight (RC switch)", "x.", time_start_s=176.0)
        link_disarm_to_stick_switch([disarm, setup])
        return setup.severity, setup.evidence.time_start_s, disarm.explained_by

    assert run(Severity.CRITICAL) == (Severity.CRITICAL, 176.0, [STICK_ARM_TITLE])
    assert run(Severity.INFO) == (Severity.WARN, None, [])


def test_a_voltage_drop_on_a_vehicle_that_had_tipped_over_is_a_warning():
    from ardupilot_mcp.consequences import downgrade_voltage_drop_after_loss_of_control

    def severity(lean, *others):
        samples = {"load_compensated": 1.0, "lean_error_before_deg": lean}
        title = "Sudden voltage drop"
        drop = make_finding("power", Severity.CRITICAL, title, "x.", time_start_s=50.0, samples=samples)
        downgrade_voltage_drop_after_loss_of_control([drop, *others])
        return drop.severity

    motor = make_finding("thrust_loss", Severity.CRITICAL, "Thrust loss on motor 2", "x.", time_start_s=48.0)
    assert severity(110.0, motor) == Severity.WARN
    assert severity(20.0, motor) == Severity.CRITICAL  # still upright: the pack may be the cause
    assert severity(110.0) == Severity.CRITICAL  # nothing else explains the upset


def test_vibration_that_starts_with_the_yaw_spin_is_not_its_cause():
    # A propeller that breaks starts both at once.
    from ardupilot_mcp.consequences import link_to_running_cause

    def explained(t):
        shake = make_finding(
            "vibration",
            Severity.CRITICAL,
            "Elevated VibeZ vibration (IMU0)",
            "x.",
            time_start_s=10.0,
            time_end_s=60.0,
        )
        spin = make_finding(
            "motors", Severity.CRITICAL, "Yaw spin against the controller in flight", "x.", time_start_s=t
        )
        link_to_running_cause([spin, shake])
        return bool(spin.explained_by)

    assert explained(20.0) and not explained(10.3)


def test_a_thrust_loss_with_the_pack_collapsed_names_the_pack_not_the_weight():
    from ardupilot_mcp.consequences import link_thrust_loss_to_underpowered

    weight = make_finding(
        "motors", Severity.WARN, "Underpowered: hovers at 70% throttle", "x.", time_start_s=5.0
    )
    thrust = _crit("thrust_loss", "Thrust loss", 112.9, 114.0)  # forum log 57299_0
    pack = _crit("power", "Battery reached critical voltage", 112.5, 115.0)
    link_thrust_loss_to_underpowered([weight, thrust, pack])
    link_thrust_loss_to_underpowered([weight, thrust, pack])  # already linked: not named twice
    assert thrust.explained_by == [pack.title]


def test_a_motor_at_maximum_on_a_collapsed_battery_names_the_battery():
    from ardupilot_mcp.consequences import link_to_running_cause

    pack = _crit("power", "Battery reached critical voltage", 1159.2, 1168.3)  # forum log 140954_0
    outputs, before = _crit("thrust_loss", "Thrust loss on motor 3", 1162.6, 1163.3), _crit("thrust_loss", "Thrust loss on motor 3", 1100.0, 1101.0)  # fmt: skip
    detected = _crit("thrust_loss", "Thrust loss on motor 3", 1162.6, 1163.3)
    detected.evidence.samples["messages"] = 1  # the firmware's own verdict
    held = _crit("power", "Battery reached critical voltage", 5.0, 9.0)
    held.evidence.samples |= {"min_volt": 13.0, "crit_volt": 14.0}
    alone = _crit("thrust_loss", "Thrust loss on motor 1", 7.0, 8.0)
    link_to_running_cause([held, alone])  # enough voltage left to turn every motor
    assert (alone.severity, alone.explained_by) == (Severity.CRITICAL, [])
    link_to_running_cause([pack, outputs, before, detected])
    assert (outputs.severity, outputs.explained_by) == (Severity.WARN, [pack.title])
    assert (before.severity, before.explained_by) == (Severity.CRITICAL, [])
    assert (detected.severity, detected.explained_by) == (Severity.CRITICAL, [pack.title])


def _critical(check, title, t0, **samples):
    return make_finding(
        check, Severity.CRITICAL, title, "x.", time_start_s=t0, time_end_s=t0 + 0.1, samples=samples
    )


def test_a_supply_gps_or_rc_link_lost_with_a_hard_hit_is_a_warning_that_says_so():
    # Forum logs 90510_0 (a fence at 11.1 s, then both packs) and 119050_0 (GPS, then the RC link a second later).
    lost = [
        _critical("power", "Sudden voltage drop (battery 1)", 11.05),
        _critical("gps", "GPS lost 3D fix during the flight", 11.0, loss_windows=1.0),
        _critical("rcin", "RC signal loss", 12.1, loss_windows=1.0),
    ]
    downgrade_losses_after_hit(lost, [11.1])
    assert [f.severity for f in lost] == [Severity.WARN] * 3
    assert all("hard hit" in f.explanation for f in lost)
    # Forum log 90510_0: a drop that is only a WARN of its own came with the hit all the same, so it is no onset.
    drop, before = (_critical("power", "Sudden voltage drop (battery 1)", t) for t in (11.15, 9.0))
    drop.severity = before.severity = Severity.WARN
    downgrade_losses_after_hit([drop, before], [11.1])
    assert is_symptom(drop) and not is_symptom(before)


def test_a_loss_before_a_hit_long_after_it_or_at_other_times_too_stays_critical():
    lost = [
        _critical("power", "Sudden voltage drop", 9.0),  # the pack failed first, then it fell
        _critical("power", "Sudden voltage drop", 14.0),
        _critical("gps", "GPS lost 3D fix during the flight", 11.2, loss_windows=3.0),
        _critical("esc", "Motors lost power while still commanded", 11.2),
    ]
    downgrade_losses_after_hit(lost, [11.1])
    assert {f.severity for f in lost} == {Severity.CRITICAL}
    empty = [_critical("power", "Battery reached critical voltage", 11.9)]  # no step: the pack ran down there
    downgrade_losses_after_hit(empty, [11.1])
    assert empty[0].severity == Severity.CRITICAL


def test_a_hard_hit_is_a_jolt_out_of_a_calm_flight_while_armed():
    def hits(acc, kind="copter"):
        n = len(acc)
        msgs = {
            "IMU": build_series(0.0, 50.0, AccX=acc, AccY=[0.0] * n, AccZ=[-9.8] * n),
            "EV": [{"TimeUS": 1_000_000, "Id": 10}],
        }
        return hard_hits(make_flight_log(msgs, vehicle_kind=kind))

    calm = [0.0] * 250
    assert len(hits(calm + [30.0, 90.0, 60.0] + [0.0] * 20)) == 1
    crash, launch = calm + [-60.0] * 3 + [0.0] * 20, calm + [60.0] * 3 + [0.0] * 20
    assert len(hits(crash, "plane")) == 1 and hits(launch, "plane") == []  # the catapult
    n = 273
    rows = {i: build_series(0.0, 50.0, AccX=[0.0] * n, AccY=[0.0] * n, AccZ=z) for i, z in (
        (0, [-9.8, -9.7] * 50 + [-9.8] * 173), (1, [-9.8, -9.7] * 125 + [-90.0] * 3 + [-9.8] * 20))}  # fmt: skip
    msgs = {"IMU": interleave_instances("I", rows), "EV": [{"TimeUS": 1_000_000, "Id": 10}]}
    assert len(hard_hits(make_flight_log(msgs))) == 1  # the first unit froze after two seconds
    msgs = {"IMU": build_series(0.0, 50.0, AccX=launch, AccY=[0.0] * n, AccZ=[-9.8] * n), "EV": msgs["EV"]}
    for flying, count in ((0, 0), (1, 1)):
        msgs["STAT"] = build_series(0.0, 10.0, isFlying=[flying] * 55)
        assert (
            len(hard_hits(make_flight_log(msgs, vehicle_kind="plane"))) == count
        )  # flying, it slid into something
    assert hits(calm + [25.0] * 3 + [0.0] * 20) == []  # a firm landing
    assert hits([40.0, 0.0] * 100 + [90.0] + [0.0] * 20) == []  # vibration before it
    assert hits([0.0] * 10 + [90.0] + calm) == []  # carried around before arming


def test_a_failed_transition_is_a_warning_only_when_the_aircraft_landed_and_was_armed_again():
    def run(armed, *others, hits=()):
        f = _critical("firmware", TRANSITION_FAILED_TITLE, 27.0, occurrences=1.0)
        downgrade_transition_flown_home([f, *others], armed, list(hits))
        return f.severity

    assert run([(0.0, 57.0), (395.0, 437.0)], _att(425.0, 430.0)) == Severity.WARN  # forum log 123223_0
    assert run([(0.0, 57.0)]) == Severity.CRITICAL  # nothing shows how it ended
    assert (
        run([(0.0, 57.0), (395.0, 437.0)], hits=[30.0]) == Severity.CRITICAL
    )  # it fell, and was armed on the bench
    assert run([(0.0, 57.0), (395.0, 437.0)], _att(50.0, 55.0)) == Severity.CRITICAL


def test_a_thrust_loss_that_names_every_motor_in_an_oscillation_names_it():
    from ardupilot_mcp.consequences import link_thrust_loss_to_oscillation

    def pair(motors, t=20.0, opposed=None, title="Thrust loss on motor 1, 2, 3, 4"):
        swing = make_finding(
            "attitude",
            Severity.WARN,
            "Rate controller output oscillates (pitch)",
            "x",
            time_start_s=3.0,
            time_end_s=90.0,
        )
        loss = _crit("thrust_loss", title, t, 80.0)  # forum log 53734_3
        loss.evidence.samples["motors_named"] = motors
        if opposed:
            loss.evidence.samples["opposite_motors_named"] = opposed
        link_thrust_loss_to_oscillation([loss, swing])
        return loss.explained_by, loss.severity

    swung = (["Rate controller output oscillates (pitch)"], Severity.WARN)
    alone = ([], Severity.CRITICAL)
    assert pair(4.0) == swung  # no motor failed, so it is no critical finding on one
    assert pair(2.0) == alone  # two neighbours can be one weak side
    assert pair(4.0, t=1.0) == alone  # it came before the oscillation
    assert pair(4.0, title="Potential thrust loss: lack of headroom, no single motor") == (
        swung[0],
        Severity.CRITICAL,
    )
    # Forum log 81810_0: two opposite motors in turn, and a failed motor keeps its opposite down.
    assert pair(2.0, opposed=1.0) == swung


@pytest.mark.parametrize(("t", "severity"), [(19.4, Severity.WARN), (17.0, Severity.CRITICAL)])
def test_a_motor_that_did_not_stop_a_growing_swing_is_the_swing(t, severity):
    from ardupilot_mcp.consequences import link_thrust_loss_to_oscillation

    swing = _crit(
        "attitude", "Growing pitch oscillation on the lift motors", 17.7, 22.3
    )  # forum log 100269_0
    loss = _crit("thrust_loss", "Thrust loss on motor 1", t, 19.9)
    loss.explanation = "That corner was not producing its thrust: a failed motor."
    link_thrust_loss_to_oscillation([loss, swing])
    assert loss.severity == severity
    assert ("not producing its thrust in time:" in loss.explanation) == (severity == Severity.WARN)


def test_vibration_before_a_motor_pinned_under_control_is_listed_after_it():
    from ardupilot_mcp.consequences import survived_faults_last

    shake = _crit("vibration", "Elevated VibeZ vibration", 33.5, 52.6)  # forum log 67291_0
    motor = _crit("thrust_loss", "Thrust loss on motor 3", 46.1, 54.6)
    assert survived_faults_last([shake, motor]) == [shake, motor]
    motor.evidence.samples["peak_err_deg"] = 169.0
    assert survived_faults_last([shake, motor]) == [motor, shake]


def test_a_launch_or_setting_fault_just_before_a_bare_loss_leads():
    from ardupilot_mcp.consequences import fault_of_the_moment_first

    def order(fault, at, lost=None):
        lost = lost or _att(10.0, 12.0)
        f = make_finding(fault, Severity.WARN, "A fault", "x", time_start_s=at)
        return [x.title for x in fault_of_the_moment_first([lost, f])][0]

    assert order("launch", 9.8) == order("param_audit", 5.0) == "A fault"
    assert order("vibration", 9.8) != "A fault"  # a sensor may as well show the loss itself
    assert order("param_audit", 2.0) != "A fault" and order("param_audit", 10.5) != "A fault"
    named = _att(10.0, 12.0)
    named.explained_by.append("Thrust loss on motor 1")
    assert order("param_audit", 9.0, named) != "A fault"


def test_an_attitude_loss_it_recovered_from_comes_before_sensor_warnings():
    from ardupilot_mcp.consequences import recovered_loss_first

    mag = make_finding("ekf", Severity.WARN, "EKF magnetometer variance (SM)", "x", time_start_s=5.0)
    setting = make_finding("param_audit", Severity.WARN, "A setting", "x", time_start_s=5.0)
    lost = _att(10.0, 12.0)
    assert recovered_loss_first([mag, setting, lost]) == [mag, setting, lost]
    downgrade_recovered_attitude_loss([lost], 12.0)
    assert recovered_loss_first([mag, setting, lost]) == [setting, lost, mag]
    lost.explained_by.append(mag.title)
    assert recovered_loss_first([mag, setting, lost]) == [mag, setting, lost]
    fatal = _att(10.0, 12.0)
    fatal.severity = Severity.WARN
    end = make_finding("integrity", Severity.WARN, "Recording ended while armed", "x", time_start_s=13.0)
    assert recovered_loss_first([mag, setting, fatal, end]) == [mag, setting, fatal, end]
    end.explained_by.append(
        fatal.title
    )  # 145571_0: it ended the flight, the setting had been flown with for minutes
    assert recovered_loss_first([mag, setting, fatal, end]) == [fatal, mag, setting, end]


def test_a_disarm_soon_after_a_battery_failsafe_names_it_and_the_setting():
    from ardupilot_mcp.checks.param_audit import LOW_MAH_TITLE
    from ardupilot_mcp.consequences import link_disarm_to_battery_failsafe

    def named(at, early=True):
        title = "Firmware triggered a battery failsafe"
        failsafe = make_finding("firmware", Severity.WARN, title, "x", time_start_s=80.0)
        setting = make_finding("param_audit", Severity.WARN, LOW_MAH_TITLE, "x")
        disarm = make_finding(
            "events", Severity.CRITICAL, "Disarmed in flight (unknown)", "x", time_start_s=at
        )
        link_disarm_to_battery_failsafe([disarm, failsafe] + [setting] * early)
        return disarm.explained_by, failsafe.explained_by

    title = "Firmware triggered a battery failsafe"
    assert named(91.0) == ([LOW_MAH_TITLE, title], [LOW_MAH_TITLE])  # 120807_0
    assert named(91.0, early=False) == ([title], [])
    assert named(79.0)[0] == named(200.0)[0] == []


def test_an_attitude_loss_while_the_throttle_input_is_cut_names_the_cut():
    from ardupilot_mcp.consequences import link_attitude_loss_to_throttle_cut

    title = "Throttle input cut off in one step"

    def named(at, lean=0.0, more=()):
        cut = make_finding(
            "rcin", Severity.WARN, title, "x", time_start_s=662.3, time_end_s=669.9,
            samples={"lean_error_before_deg": lean},
        )  # fmt: skip
        loss = make_finding(
            "attitude", Severity.CRITICAL, "Attitude tracking failure (roll)", "x", time_start_s=at
        )
        link_attitude_loss_to_throttle_cut([loss, cut, *more])
        return loss.explained_by

    assert named(666.2) == [title]  # 141437_0
    assert named(660.0) == []  # the pilot cut the throttle because control was lost
    assert named(700.0) == []
    assert named(666.2, lean=25.0) == []  # it was going down already
    assert named(666.2, more=[_crit("thrust_loss", "Thrust loss on motor 1", 662.0, 663.0)]) == []


def test_a_recording_that_stopped_in_the_air_names_the_voltage_drop_before_it():
    from ardupilot_mcp.consequences import link_to_running_cause

    def named(drop_end, title="Recording ended while armed, in the air and under control"):
        drop = make_finding(
            "power", Severity.CRITICAL, "Sudden voltage drop", "x", time_start_s=20.0, time_end_s=drop_end
        )
        end = make_finding("integrity", Severity.CRITICAL, title, "x", time_start_s=drop_end + 0.5)
        link_to_running_cause([end, drop])
        end_later = make_finding("integrity", Severity.CRITICAL, title, "x", time_start_s=drop_end + 60.0)
        link_to_running_cause([end_later, drop])
        return end.explained_by, end_later.explained_by

    assert named(21.0) == (["Sudden voltage drop"], [])  # 97012_0
    assert named(21.0, title="Recording ended while armed") == ([], [])


def test_an_attitude_loss_names_a_stick_centre_that_demanded_the_lean():
    from ardupilot_mcp.consequences import link_attitude_loss_to_control_setup

    trim = make_finding(
        "calibration",
        Severity.WARN,
        "Stick centre set at the end of its travel (roll, pitch)",
        "x.",
        samples={"pitch_demand_deg": -31.8, "roll_demand_deg": 0.0},
    )
    pitch = _crit("attitude", "Attitude tracking failure (pitch)", 127.3, 130.0)  # forum log 116994_0
    link_attitude_loss_to_control_setup([trim, pitch])
    assert pitch.explained_by == [trim.title]
    roll = _crit("attitude", "Attitude tracking failure (roll)", 18.0, 20.0)
    link_attitude_loss_to_control_setup([trim, roll])
    assert roll.explained_by == []


def test_an_attitude_loss_names_the_gyro_or_the_idle_motors_behind_it():
    from ardupilot_mcp.consequences import link_to_running_cause

    for check, title in (
        ("sensors", "Gyro failed in flight (IMU1)"),
        ("rcin", "Motors at idle in the air: throttle at zero in Stabilize, then RTL"),
    ):
        cause = _crit(check, title, 301.37, 349.0)
        loss, before = _att(301.45, 303.0), _att(290.0, 291.0)
        link_to_running_cause([before, loss, cause])
        assert loss.explained_by == [title] and before.explained_by == []


def test_grey_zone_interference_is_a_warning_once_the_ekf_rejects_the_compass():
    from ardupilot_mcp.consequences import link_compass_rejection_to_interference

    def run(severity):
        cause = make_finding(
            "compass",
            Severity.INFO,
            "Compass interference from motors/current (compass 1)",
            "x.",
            samples={"interference_pct": 51.0},
        )
        mag = _crit("ekf", "EKF magnetometer variance (SM) (core 0)", 1467.0, 3252.0)  # forum log 28290_0
        mag.severity = severity
        link_compass_rejection_to_interference([cause, mag])
        return cause.severity, mag.explained_by

    assert run(Severity.CRITICAL) == (Severity.WARN, ["Compass interference from motors/current (compass 1)"])
    assert run(Severity.WARN) == (Severity.INFO, [])


def test_clipping_that_starts_after_the_attitude_loss_is_its_effect():
    from ardupilot_mcp.consequences import downgrade_vibration_from_loss

    def run(t):
        lost = _crit("attitude", "Attitude tracking failure (roll)", 391.3, 401.6)  # forum log 131743_0
        clip = _crit("vibration", "Accelerometer clipping (IMU0)", t, 482.4)
        downgrade_vibration_from_loss([lost, clip])
        return clip.severity, clip.explained_by

    assert run(391.5) == (Severity.WARN, ["Attitude tracking failure (roll)"])
    zero = [0.0] * 5000
    level = {
        "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=zero, Pitch=zero),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    lost = _crit("attitude", "Attitude tracking failure (roll)", 391.3, 401.6)
    clip = _crit("vibration", "Accelerometer clipping (IMU0)", 391.5, 482.4)
    downgrade_vibration_from_loss([lost, clip], make_flight_log(level, vehicle_kind="copter"))
    assert clip.severity == Severity.CRITICAL  # it flew on level and went on clipping
    assert run(391.0) == (Severity.CRITICAL, [])


def test_an_attitude_loss_names_the_oscillation_that_ran_until_then():
    # Forum logs 131743_0 and 132485_0: the outputs oscillated from take-off until the copter rolled over.
    def run(*others, still=1.0, title="Attitude tracking failure (roll)"):
        noise = make_finding(
            "attitude",
            Severity.WARN,
            "Rate controller output oscillates (roll)",
            "x",
            time_start_s=5.0,
            samples={"oscillating_at_loss": still} if still else {},
        )
        loss = _crit("attitude", title, 100.0, 103.0)
        link_attitude_loss_to_oscillation([noise, loss, *others])
        return loss.explained_by

    assert run() == ["Rate controller output oscillates (roll)"]
    assert run(_crit("vibration", "Accelerometer clipping (IMU0)", 101.0, 102.0)) != []  # the crash itself
    assert run(_crit("vibration", "Accelerometer clipping (IMU0)", 20.0, 102.0)) == []
    assert run(_crit("thrust_loss", "Thrust loss on motor 1", 99.0, 102.0)) == []
    assert run(still=0.0) == []
    assert run(title="Attitude tracking failure (roll) as motor 3 lost thrust") == []
    # The growing swing of a QuadPlane is critical itself and does not name itself (138573_0).
    swing, loss = (
        _crit("attitude", "Growing diagonal oscillation on the lift motors", 98.0, 99.9),
        _att(100.0, 101.0),
    )
    swing.evidence.samples["oscillating_at_loss"] = 1.0
    link_attitude_loss_to_oscillation([swing, loss])
    assert (
        loss.explained_by == [swing.title]
        and not swing.explained_by
        and "through the flight" not in loss.explanation
    )


def test_an_rc_link_lost_while_tumbling_is_a_warning_unless_something_explains_it():
    from ardupilot_mcp.consequences import downgrade_rc_loss_after_loss_of_control

    def run(t, title="Firmware triggered a radio failsafe", explained=()):
        rc = _crit("firmware", title, t, t + 1.0)
        rc.explained_by = list(explained)
        downgrade_rc_loss_after_loss_of_control([_att(10.0, 15.0), rc])
        return rc.severity

    assert run(12.0) == Severity.WARN  # forum log 82430_0
    assert run(10.3) == Severity.CRITICAL  # reported late, it may have come first
    assert run(12.0, explained=["Motor outputs froze in flight"]) == Severity.CRITICAL  # 143216_0


def test_a_gps_lost_while_tumbling_is_a_warning_and_one_lost_before_it_is_not():
    from ardupilot_mcp.consequences import downgrade_gps_loss_after_loss_of_control

    def run(t, title="GPS lost 3D fix during the flight", windows=1.0, others=(), lean=90.0):
        roll = [0.0] * 100 + [lean] * 300
        log = make_flight_log({"ATT": build_series(0.0, 10.0, Roll=roll, Pitch=[0.0] * 400)})
        gps = _crit("gps", title, t, t + 1.0)
        gps.evidence.samples["loss_windows"] = windows
        downgrade_gps_loss_after_loss_of_control([_att(10.0, 15.0), gps, *others], log)
        return gps.severity

    assert run(10.5) == Severity.WARN  # forum log 48069_1
    assert run(11.0, title="Low GPS2 satellite count, min 0") == Severity.WARN
    assert run(9.5) == Severity.CRITICAL  # it may have started the loss
    assert run(10.5, lean=35.0) == Severity.CRITICAL  # the antenna still saw the sky
    assert run(30.0) == Severity.CRITICAL
    assert run(12.0, windows=3.0) == Severity.CRITICAL  # lost at other times too
    assert run(12.0, title="GPS and compass stopped together") == Severity.CRITICAL
    named = _crit("ekf", "EKF velocity variance (SV)", 40.0, 45.0)
    named.explained_by = ["GPS lost 3D fix during the flight"]
    assert run(12.0, others=[named]) == Severity.CRITICAL


def test_a_cut_battery_feed_explains_the_attitude_and_the_thrust_that_went():
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    title = "Sudden voltage drop: the battery feed was cut"
    cut, loss = _crit("power", title, 59.5, 64.0), _att(60.3, 62.0)
    thrust = _crit("thrust_loss", "Thrust loss on motor 1", 59.9, 62.0)
    link_to_running_cause([cut, thrust])
    link_attitude_loss_to_running_fault([cut, loss])
    assert title in loss.explained_by and title in thrust.explained_by
    # 112596_0: the board's supply is logged a moment before the pack
    board = _crit(
        "power", "Flight-controller board voltage (Vcc) low, then the log stopped in flight", 59.4999, 60.0
    )
    link_to_running_cause([cut, board])
    assert board.explained_by == [title] and not cut.explained_by
    rolls = _crit("calibration", "Rolls away against its ailerons", 58.0, 59.0)
    hit = _att(60.3, 62.0)
    link_attitude_loss_to_running_fault([cut, hit, rolls])  # 123223_0: the pack came off in the crash
    assert title not in hit.explained_by


def test_a_stall_in_one_flight_keeps_the_aileron_fault_of_another():
    from ardupilot_mcp.checks.attitude import STALL_TITLE
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    def kept(at):
        stall = _crit("attitude", STALL_TITLE, 299.7, 304.0)
        rolls = _crit("calibration", "Rolls away against its ailerons", at, at + 2.5)
        return rolls in link_attitude_loss_to_running_fault([stall, rolls])

    assert kept(60.0) and not kept(299.0)


def test_a_switch_to_stabilize_while_already_falling_did_not_start_the_fall():
    from ardupilot_mcp.checks.rcin import DROP_TITLE
    from ardupilot_mcp.consequences import downgrade_manual_throttle_drop_after_failure

    def run(lost_at):
        drop, loss = _crit("rcin", DROP_TITLE, 61.2, 65.2), _att(lost_at, lost_at + 2)
        downgrade_manual_throttle_drop_after_failure([drop, loss])
        link_to_running_cause([drop, loss])
        return drop.severity, drop.explained_by, loss.explained_by

    assert run(60.3) == (Severity.WARN, ["Attitude tracking failure (roll)"], [])
    assert run(62.0) == (Severity.CRITICAL, [], [DROP_TITLE])
    assert run(54.0) == (Severity.CRITICAL, [], [])  # over five seconds before the switch


def test_a_pack_that_is_empty_by_its_cells_is_empty_whatever_the_level_is_set_to():
    from ardupilot_mcp.consequences import _battery_held

    def held(**samples):
        return _battery_held(_critical("power", "Battery reached critical voltage", 1.0, **samples))

    assert held(min_volt=11.9, crit_volt=12.0) and not held(min_volt=11.9, crit_volt=12.0, min_cell_volt=2.7)


def _flight(att: dict[str, list[float]] | None = None, n: int = 600, **kwargs):
    base = {k: [0.0] * n for k in ("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw")}
    return make_flight_log(
        {
            "ATT": build_series(0.0, 10.0, **{**base, **(att or {})}),
            "EV": [{"timestamp": 0.0, "Id": 10}, {"timestamp": n / 10.0, "Id": 11}],
        },
        **kwargs,
    )


def test_a_link_lost_long_after_the_first_thrust_warning_or_in_level_flight_again_is_its_own_fault():
    def severity(*earlier, log=None):
        rc = _crit("rcin", "RC signal loss", 63.4, 99.0)
        downgrade_rc_loss_after_loss_of_control([*earlier, rc], log)
        return rc.severity

    assert severity(_crit("thrust_loss", "Thrust loss on motor 3", 61.0, 90.0)) == Severity.WARN
    assert severity(_crit("thrust_loss", "Thrust loss on motor 3", 20.0, 90.0)) == Severity.CRITICAL
    level = _flight({"Roll": [0.0] * 600 + [90.0] * 20 + [0.0] * 380}, n=1000)
    assert severity(_att(60.0, 62.0)) == Severity.WARN
    assert severity(_att(60.0, 62.0), log=level) == Severity.CRITICAL


def test_vibration_on_a_copter_that_spins_upright_is_no_tumble():
    from ardupilot_mcp.consequences import downgrade_vibration_from_loss

    def severity(roll):
        shake = _crit("vibration", "Elevated VibeZ vibration", 20.5, 40.0)
        spin = _crit("motors", "Yaw spin against the controller in flight", 20.0, 50.0)
        log = _flight({"Roll": [0.0] * 200 + [roll] * 400})
        downgrade_vibration_from_loss([spin, shake], log)
        return shake.severity

    assert severity(0.0) == Severity.CRITICAL and severity(90.0) == Severity.WARN


def test_what_follows_in_the_same_fall_is_a_consequence_until_the_vehicle_is_level_again():
    # Forum log 78702_0: the EKF and the radio went after the attitude finding had ended, in the same fall.
    fallen = _flight({"Roll": [0.0] * 100 + [90.0] * 500})
    level = _flight({"Roll": [0.0] * 100 + [90.0] * 50 + [0.0] * 450})
    short = _flight({"Roll": [0.0] * 100 + [90.0] * 50 + [0.0] * 60}, n=210)  # it ends six seconds later
    for log, severity in (
        (fallen, Severity.WARN),
        (level, Severity.CRITICAL),
        (short, Severity.CRITICAL),
        (None, Severity.CRITICAL),
    ):
        ekf, rc = _ekf(20.0), _crit("firmware", "Firmware triggered a radio failsafe", 20.0, 21.0)
        downgrade_rejections_after_loss_of_control([_att(10.0, 15.0), ekf], log)
        downgrade_rc_loss_after_loss_of_control([_att(10.0, 15.0), rc], log)
        assert (ekf.severity, rc.severity) == (severity, severity)
    late = _ekf(30.0)  # past FALL_S
    downgrade_rejections_after_loss_of_control([_att(10.0, 15.0), late], fallen)
    assert late.severity == Severity.CRITICAL


def test_an_attitude_loss_in_the_same_fall_names_the_loss_before_it():
    # Forum logs 137243_0 (4.8 s after the motor's finding ended) and 110938_0 (2.3 s after the first axis).
    from ardupilot_mcp.consequences import link_attitude_loss_to_running_fault

    fallen = _flight({"Roll": [0.0] * 100 + [90.0] * 500})
    level = _flight({"Roll": [0.0] * 100 + [90.0] * 20 + [0.0] * 480})
    for log, expected in ((fallen, ["Motors lost power while still commanded"]), (level, []), (None, [])):
        motors = _crit("esc", "Motors lost power while still commanded", 10.0, 12.0)
        att = _att(16.8, 18.7)
        link_attitude_loss_to_running_fault([motors, att], log)
        assert att.explained_by == expected


def test_a_mode_change_by_the_radio_failsafe_in_a_loss_of_control_is_a_warning():
    # Forum log 49961_0: the copter had been tumbling for 1.8 s.
    title = "Mode changed by radio failsafe"
    during, before = _crit("firmware", title, 12.0, 12.0), _crit("firmware", title, 9.0, 9.0)
    downgrade_rc_loss_after_loss_of_control([_att(10.0, 15.0), during, before])
    assert (during.severity, before.severity) == (Severity.WARN, Severity.CRITICAL)


def test_an_ekf_rejection_in_the_first_seconds_of_a_thrust_loss_is_a_warning():
    # Forum logs 67291_0, 121336_0 and 133605_0: 0.7 to 3.1 s after the motor saturated.
    for t, severity in (
        (13.1, Severity.WARN),
        (30.0, Severity.CRITICAL),  # it flew on with the weak motor
        (8.0, Severity.CRITICAL),  # before it
    ):
        ekf = _ekf(t)
        downgrade_rejections_after_loss_of_control(
            [_crit("thrust_loss", "Thrust loss on motor 3", 10.0, 60.0), ekf]
        )
        assert ekf.severity == severity


def test_what_began_after_the_impact_is_a_warning_until_the_next_arming():
    def severity(t: float, title: str = "Attitude tracking failure (roll)", after: bool = True) -> Severity:
        f = _crit("attitude", title, t, t + 1.0)
        f.after_impact = after
        downgrade_after_impact([f], [(0.0, 40.0), (60.0, 90.0)], 30.0)
        return f.severity

    assert severity(31.0) == Severity.WARN
    assert severity(70.0) == Severity.CRITICAL  # the next flight
    assert severity(31.0, title="Firmware detected a crash and disarmed") == Severity.CRITICAL
    assert severity(20.0, after=False) == Severity.CRITICAL


def test_a_critical_pack_that_carried_the_flight_home_is_a_warning():
    # Forum logs 108977_0 and 144548_0, against 103338_0 (thrust lost) and 25581_0 (the pack collapsed).
    def severity(
        *others,
        cell: float = 3.28,
        volts: float = 13.0,
        impact: float | None = None,
        log=None,
        hits: tuple[float, ...] = (),
    ) -> list[Severity]:
        pack = _crit("power", "Battery reached critical voltage", 50.0, 60.0)
        pack.evidence.samples.update({"min_volt": volts, "crit_volt": 13.2, "min_cell_volt": cell})
        failsafe = _crit("firmware", "Firmware triggered a battery failsafe", 48.0, 48.0)
        downgrade_critical_battery_flown_out([pack, failsafe, *others], [(0.0, 90.0)], impact, log, hits)
        return [pack.severity, failsafe.severity]

    home, kept = [Severity.WARN] * 2, [Severity.CRITICAL] * 2
    assert severity() == home
    assert severity(_crit("thrust_loss", "Thrust loss on motor 1", 70.0, 72.0)) == kept
    assert severity(_att(20.0, 22.0)) == kept  # the same flight had lost control already
    assert severity(cell=2.7) == kept
    assert severity(volts=9.0, cell=2.9) == kept
    assert severity(impact=80.0) == kept
    assert severity(hits=(85.0,)) == kept  # it came down hard
    flown_on = _crit("thrust_loss", "Thrust loss on motor 1, flown on the other motors", 20.0, 80.0)
    flown_on.severity = Severity.WARN
    assert severity(flown_on) == kept
    assert severity(log=_flight()) == kept  # no motor outputs in the log: nobody knows
    alone = _crit("firmware", "Firmware triggered a battery failsafe", 48.0, 48.0)
    downgrade_critical_battery_flown_out([alone], [(0.0, 90.0)], None)
    assert alone.severity == Severity.CRITICAL  # no voltage finding to judge the pack by
    stopped = _crit("integrity", "Recording ended while armed", 65.0, 65.0)
    stopped.severity = Severity.WARN
    assert severity(stopped) == kept


def test_a_pack_at_its_low_level_is_judged_like_one_at_its_critical_level():
    def run(volts: float, impact: float | None = None):
        pack = _crit("power", "Battery reached low-voltage threshold", 50.0, 60.0)
        pack.evidence.samples.update({"min_volt": volts, "low_volt": 10.5})
        return downgrade_critical_battery_flown_out([pack], [(0.0, 90.0)], impact)[0]

    assert run(10.11).severity == Severity.WARN  # forum log 9874_0, which landed
    assert "no margin left" not in run(10.11).explanation
    assert run(10.03, impact=80.0).severity == Severity.CRITICAL  # 29795_0
    assert run(8.23).severity == Severity.CRITICAL  # 87079_0, a pack that gave way


def test_a_switch_with_the_stick_down_names_the_vibration_the_pilot_took_over_from():
    from ardupilot_mcp.checks.rcin import DROP_TITLE
    from ardupilot_mcp.consequences import downgrade_manual_throttle_drop_after_failure

    def run(check, title, start, end):
        drop = _crit("rcin", DROP_TITLE, 46.0, 50.0)
        downgrade_manual_throttle_drop_after_failure([_crit(check, title, start, end), drop])
        return drop.severity, drop.explained_by

    shaken, height = "Elevated VibeY vibration", "EKF height variance (SH)"
    assert run("vibration", shaken, 18.0, 48.0) == (Severity.CRITICAL, [shaken])
    assert run("ekf", height, 45.2, 47.3) == (Severity.CRITICAL, [height])  # forum log 11778_1
    assert run("vibration", shaken, 18.0, 30.0) == (Severity.CRITICAL, [])  # over long before
    assert run("vibration", shaken, 47.0, 48.0) == (Severity.CRITICAL, [])  # it came after the switch
    assert run("ekf", "EKF velocity variance (SV)", 10.0, 48.0) == (Severity.CRITICAL, [])  # 104106_0


def test_a_passing_fault_flown_on_from_for_a_minute_is_a_warning_that_says_so():
    # Forum logs 9711_0, 96221_0, 104226_0, 14862_0 and 130076_0: over long before a flight that ended well.
    def passing(disarm=100.0, *others, check="ekf", title="EKF velocity variance (SV)", kind="copter", **kw):
        samples = {"min_volt": 12.42, "crit_volt": 13.2, "min_cell_volt": 3.1} if check == "power" else {}
        f = make_finding(
            check, Severity.CRITICAL, title, "x.", time_start_s=10.0, time_end_s=15.0, samples=samples
        )
        zero = [0.0] * 1200
        log = make_flight_log(
            {
                "EV": [{"TimeUS": int(at * 1e6), "Id": k} for at, k in ((0, 10), (1, 28), (disarm, 11))],
                "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=zero, Pitch=zero),
                "ERR": kw.get("err", []),
            },
            vehicle_kind=kind,
        )
        downgrade_flown_out([f, *others], log, kw.get("impact"), kw.get("hits", ()))
        return f

    f = passing()
    assert f.severity == Severity.WARN
    assert "It was over by 15.0s and the vehicle flew on for 85 s" in f.explanation
    assert "find it before the next flight" in f.explanation
    for check, title in (
        ("firmware", "Firmware reported EKF variance"),
        ("events", "Error: FAILSAFE_FENCE (ECode 1)"),
        ("power", "Battery reached critical voltage"),
        ("motors", ZERO_CLIMB_TITLE),
    ):
        assert passing(check=check, title=title).severity == Severity.WARN
    # A dead sensor or a motor without power stays one however the flight went.
    assert passing(check="sensors", title="Gyro failed in flight (IMU2)").severity == Severity.CRITICAL
    assert passing(check="esc", title="Motors lost power while still commanded").severity == Severity.CRITICAL

    kept = [
        passing(70.0),  # the flight ended 55 s after it: it may have ended it
        passing(100.0, _att(80.0, 82.0)),  # control was lost later in that flight
        passing(100.0, _crit("events", "Disarmed in flight (RC switch)", 90.0, 90.0)),
        passing(impact=95.0),
        passing(err=[{"TimeUS": 95_000_000, "Subsys": 12, "ECode": 1}]),
        passing(hits=(60.0,)),
        passing(kind="rover"),
    ]
    assert [f.severity for f in kept] == [Severity.CRITICAL] * len(kept)
    assert passing(120.0, hits=(20.0,)).severity == Severity.WARN  # a jolt it flew on from for 100 s

    again = make_finding("ekf", Severity.CRITICAL, "EKF velocity variance (SV)", "x.", time_start_s=80.0)
    assert (
        passing(100.0, again).severity == again.severity == Severity.CRITICAL
    )  # its last time was not flown through


def test_a_recording_cut_under_control_ends_the_flight_except_for_the_pack():
    from ardupilot_mcp.checks.integrity import CUT_UNDER_CONTROL_TITLE

    zero = [0.0] * 1000
    log = make_flight_log(
        {
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
            "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=zero, Pitch=zero),
        },
        vehicle_kind="copter",
    )
    end = log.meta.duration_s = 99.9
    ekf, pack = _ekf(10.0), _crit("power", "Battery reached critical voltage", 10.0, 15.0)
    pack.evidence.samples.update({"min_volt": 13.0, "crit_volt": 13.2, "min_cell_volt": 3.25})
    downgrade_flown_out([ekf, pack], log, end)
    assert ekf.severity == Severity.CRITICAL  # nobody knows how it ended
    downgrade_flown_out([ekf, pack, _crit("integrity", CUT_UNDER_CONTROL_TITLE, end, end)], log, end)
    assert ekf.severity == Severity.WARN
    assert pack.severity == Severity.CRITICAL  # forum log 145846_0: it may be what stopped the recording


def test_a_pack_is_judged_by_its_cells_when_its_critical_level_is_set_above_them():
    from ardupilot_mcp.consequences import _battery_held

    def held(volts, crit, cell=None):
        f = _crit("power", "Battery reached critical voltage", 10.0, 15.0)
        f.evidence.samples.update(
            {"min_volt": volts, "crit_volt": crit} | ({"min_cell_volt": cell} if cell else {})
        )
        return _battery_held(f, by_cells=True)

    assert held(12.38, 14.0, 3.1)  # forum log 101722_3: a 4S pack at 3.1 V per cell, the level set to 3.5
    assert not held(12.38, 14.0)  # the cells are not known
    assert not held(11.0, 14.0, 2.75)
    assert not held(11.6, 13.2, 2.9)  # the usual level: 0.88 of it
    pack = _crit("power", "Battery reached critical voltage", 10.0, 15.0)
    pack.evidence.samples.update({"min_volt": 12.38, "crit_volt": 14.0, "min_cell_volt": 3.1})
    downgrade_critical_battery_flown_out([pack], [(0.0, 90.0)], None)
    assert pack.severity == Severity.WARN
    assert "3.10 V per cell: the configured level is above 3.3 V" in pack.explanation
    assert "no margin" not in pack.explanation


def test_a_climb_at_zero_throttle_names_the_oscillation_running_then():
    shaking = _crit("attitude", "Rate controller output oscillates (roll and pitch)", 40.0, 160.0)
    shaking.severity = Severity.WARN
    during, later = (
        _crit("motors", ZERO_CLIMB_TITLE, 144.0, 154.7),  # forum log 139902_0
        _crit("motors", ZERO_CLIMB_TITLE, 180.0, 190.0),
    )
    link_to_running_cause([shaking, during, later])
    assert during.explained_by == [shaking.title] and during.severity == Severity.CRITICAL
    assert later.explained_by == []


def test_a_loss_of_control_in_the_mode_the_ekf_failsafe_chose_names_the_navigation_fault():
    from ardupilot_mcp.consequences import link_loss_to_blind_flight

    def loss(reason, at, kind="copter"):
        modes = [{"TimeUS": 0, "ModeNum": 5, "Rsn": 1}, {"TimeUS": 50_000_000, "ModeNum": 9, "Rsn": reason}]
        gps, att = _crit("gps", "GPS lost 3D fix during the flight", 45.0, 80.0), _att(at, at + 2.0)
        link_loss_to_blind_flight([gps, att], make_flight_log({"MODE": modes}, vehicle_kind=kind))
        assert att.severity == Severity.CRITICAL
        return att.explained_by

    assert loss(6, 60.0) == ["GPS lost 3D fix during the flight"]  # 140808_0, 49427_0
    assert loss(1, 60.0) == []  # the pilot chose LAND
    assert loss(6, 50.4) == []  # 105481_2: control was going as the failsafe acted
    assert loss(6, 60.0, "plane") == []
    assert loss(6, 200.0) == []  # the six forum logs lost control within 53 s


def test_blind_flight_explains_a_loss_in_the_same_flight_only():
    from ardupilot_mcp.consequences import link_loss_to_blind_flight

    def loss(lost, *, disarm=90.0, gps_from=45.0):
        events = [(0.0, 10), (disarm, 11), (disarm + 2.0, 10), (140.0, 11)]
        log = make_flight_log(
            {
                "MODE": [
                    {"TimeUS": 0, "ModeNum": 5, "Rsn": 1},
                    {"TimeUS": 50_000_000, "ModeNum": 2, "Rsn": 6},
                ],
                "EV": [{"TimeUS": int(t * 1e6), "Id": i} for t, i in events],
            },
            vehicle_kind="copter",
        )
        link_loss_to_blind_flight(
            [_crit("gps", "GPS lost 3D fix during the flight", gps_from, 80.0), lost], log
        )
        return lost.explained_by

    assert loss(_att(80.0, 82.0)) == ["GPS lost 3D fix during the flight"]
    assert loss(_att(80.0, 82.0), gps_from=51.5) == ["GPS lost 3D fix during the flight"]  # reported late
    assert loss(_att(80.0, 82.0), disarm=60.0) == []  # the next flight
    assert loss(_crit("esc", "Motors lost power while still commanded", 80.0, 82.0)) == []


def test_a_sensor_that_reads_too_low_comes_before_the_minimum_airspeed():
    def advice(sensor):
        findings = [
            make_finding("calibration", Severity.WARN, sensor, "x"),
            make_finding(
                "param_audit",
                Severity.WARN,
                "ARSPD_FBW_MIN above the speed flown",
                "x",
                recommendation="lower it",
            ),
        ]
        return airspeed_sensor_before_its_limits(findings)[1].recommendation

    assert advice("Airspeed sensor 1 reads about 16% too low").startswith(
        "Airspeed sensor 1 reads about 16% too low (see"
    )
    assert advice("Airspeed sensor 1 reads about 16% too high") == "lower it"


def test_an_airspeed_sensor_that_measures_nothing_explains_the_slow_flight():
    def explained(severity):  # forum log 79903_1
        slow = make_finding("param_audit", Severity.WARN, "Flew below ARSPD_FBW_MIN at full throttle", "x")
        findings = [make_finding("sensors", severity, AIRSPEED_DEAD_TITLE, "x"), slow]
        return airspeed_sensor_before_its_limits(findings)[1].explained_by

    assert explained(Severity.CRITICAL) == [AIRSPEED_DEAD_TITLE]
    assert explained(Severity.WARN) == []  # the autopilot did not fly on it


def test_a_lean_toward_the_motor_the_thrust_loss_names_a_moment_later_names_it():
    # Forum logs 129381_0 and 61014_1: Copter's check waits until the attitude error is under 30 deg, then for 1 s.
    def linked(
        roll: float,
        pitch: float,
        title: str = "Thrust loss on motor 2",
        found: float = 6.0,
        reported: bool = True,
    ) -> bool:
        n = 100
        lean = [0.0] * 50 + [1.0] * 10 + [0.0] * 40  # 10 Hz: leans from 5.0 to 5.9 s
        att = build_series(
            0.0,
            10.0,
            Roll=[roll * x for x in lean],
            DesRoll=[0.0] * n,
            Pitch=[pitch * x for x in lean],
            DesPitch=[0.0] * n,
        )
        log = make_flight_log(
            {"ATT": att}, params={"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0}, vehicle_kind="copter"
        )
        lost = _att(5.0, 6.0)
        motor = make_finding(
            "thrust_loss",
            Severity.CRITICAL,
            title,
            "x.",
            time_start_s=found,
            time_end_s=found + 2.7,
            samples={"motor": 2.0, **({"messages": 1.0} if reported else {})},
        )
        link_attitude_loss_to_thrust_loss([lost, motor], log)
        assert ("check that motor first" in lost.explanation) == bool(lost.explained_by)
        return lost.explained_by == [motor.title]

    assert linked(-74.0, 29.0)  # back and left, where motor 2 of a quad X sits
    assert not linked(74.0, -29.0)  # away from it: the motor at its maximum was answering the lean
    assert not linked(74.0, 29.0)  # toward motor 4
    assert not linked(-74.0, 29.0, title="Thrust loss on motor 2, 4")  # no single motor
    assert not linked(
        -74.0, 29.0, reported=False
    )  # read from the outputs: the firmware reported nothing late
    assert not linked(-74.0, 29.0, found=7.4)  # back on its target for longer than the check needs


def test_vibration_that_lasts_as_long_as_a_fast_body_swing_names_it():
    # Forum logs 20039_0, 58380_0 and 93323_2 (a match); 143932_0 and 144503_0 (vibration that went on without the swing).
    def linked(
        title: str,
        start: float,
        end: float,
        hz: float = 10.0,
        severity: Severity = Severity.WARN,
        rate: float = 90.0,
    ):
        swing = make_finding(
            "attitude",
            Severity.WARN,
            "Uncommanded roll oscillation",
            "x.",
            time_start_s=25.0,
            time_end_s=40.0,
            samples={"roll_osc_hz": hz, "roll_rate_rms_dps": rate},
        )
        shake = make_finding(
            "vibration",
            severity,
            title,
            "x.",
            time_start_s=start,
            time_end_s=end,
            samples={"max_VibeZ": 45.0},
        )
        link_vibration_to_oscillation([shake, swing])
        assert ("10 Hz" in shake.explanation) == bool(shake.explained_by)
        return shake.explained_by == [swing.title]

    assert linked("Elevated VibeZ vibration", 24.4, 39.3)
    assert linked("Elevated VibeY vibration (IMU0)", 27.0, 39.0)
    assert not linked("Elevated VibeX vibration", 24.4, 39.3)  # along the roll axis
    assert not linked("Elevated VibeZ vibration", 14.6, 189.8)  # it shook without the swing too
    assert not linked("Elevated VibeZ vibration", 24.4, 39.3, hz=3.5)  # the filter takes it out
    assert not linked("Elevated VibeZ vibration", 24.4, 39.3, rate=8.0)  # too weak: it needs an arm of 5 m
    assert not linked("Elevated VibeZ vibration", 24.4, 39.3, severity=Severity.CRITICAL)


def test_critical_vibration_that_is_the_body_swing_itself_names_the_oscillation():
    # Forum log 99121_0: 17 Hz in roll, folded to 2.7 Hz in both sensors of the 25 Hz IMU record.
    def linked(title="Elevated VibeY vibration (IMU0)", own=1.0):
        t = np.arange(1000) / 25.0
        phase = 2 * np.pi * 17.3 * t
        push = own * 17.0 * np.cos(phase) + (1 - own) * 17.0 * np.cos(2 * np.pi * 7.9 * t)
        imu = build_series(
            0.0, 25.0, GyrX=3.0 * np.sin(phase), GyrY=0.0 * t, AccX=0.0 * t, AccY=push, AccZ=0.0 * t - 9.8
        )
        swing = make_finding(
            "attitude",
            Severity.WARN,
            "Uncommanded roll oscillation",
            "x.",
            time_start_s=10.0,
            time_end_s=20.0,
            samples={"roll_osc_hz": 17.0, "roll_rate_rms_dps": 167.0},
        )
        shake = _crit("vibration", title, 7.0, 20.0)
        link_vibration_to_oscillation([shake, swing], make_flight_log({"IMU": imu}))
        assert shake.severity == Severity.CRITICAL
        return shake.explained_by == [swing.title]

    assert linked() and linked("Accelerometer clipping (IMU0)")
    assert not linked("Elevated VibeZ vibration (IMU0)")  # across the swing nothing lifts
    assert not linked(own=0.3)  # most of the push comes from something else


def test_an_attitude_loss_after_the_receiver_was_misread_names_it():
    from ardupilot_mcp.checks.rcin import PROTOCOL_TITLE

    def linked(t_att):
        read = make_finding(
            "rcin", Severity.CRITICAL, PROTOCOL_TITLE, "x", time_start_s=30.0, time_end_s=40.0
        )
        att = _att(t_att, t_att + 5)
        link_to_running_cause([read, att])
        return "read as another protocol" in att.explanation

    assert linked(31.0) and not linked(10.0)


def test_a_pack_that_gives_way_explains_the_thrust_loss():
    # Forum log 87079_0: 10.4 V in the hover, 8.4 V at full throttle; the failsafe level was passed long before.
    def run(volts_at_loss, title="Battery reached low-voltage threshold"):
        loss = _crit("thrust_loss", "Thrust loss on motor 4", 34.0, 41.0)
        low = _crit("power", title, 21.0, 41.0)
        low.severity = Severity.WARN
        volts = [10.4 if i < 330 else volts_at_loss for i in range(420)]
        log = make_flight_log({"BAT": build_series(0.0, 10.0, Volt=volts)})
        link_thrust_loss_to_falling_pack([loss, low], log)
        return loss.explained_by, low.severity

    assert run(8.4) == (["Battery reached low-voltage threshold"], Severity.CRITICAL)
    assert run(9.3) == ([], Severity.WARN)
    assert run(8.4, "Sudden voltage drop") == ([], Severity.WARN)


def test_a_lane_jump_without_a_yaw_source_names_the_missing_source():
    jump = make_finding("ekf", Severity.CRITICAL, LANE_JUMP_TITLE, "x", time_start_s=5.0)
    source = make_finding("param_audit", Severity.CRITICAL, "No EKF yaw source for compass-less flight", "x")
    assert link_lane_jump_to_yaw_source([jump])[0].explained_by == []
    link_lane_jump_to_yaw_source([jump, source])  # 138886_0
    assert jump.explained_by == [source.title]


def test_a_plane_that_lost_its_attitude_while_its_airspeed_jumped_names_the_sensor():
    # Forum log gh7188_0: nine jumps in the ten seconds before the loss.
    from ardupilot_mcp.checks.sensors import AIRSPEED_JUMP_TITLE
    from ardupilot_mcp.consequences import link_attitude_loss_to_airspeed_jumps
    from tests.helpers import build_series, make_flight_log

    def linked(until, severity=Severity.WARN):
        speed = [0.0 if i < until * 10 and i % 20 == 10 else 25.0 for i in range(600)]
        log = make_flight_log(
            {"ARSP": build_series(0.0, 10.0, I=[0] * 600, Airspeed=speed)}, vehicle_kind="plane"
        )
        jumps = make_finding("sensors", severity, AIRSPEED_JUMP_TITLE, "x", time_start_s=5.0)
        att = _att(50.0, 55.0)
        link_attitude_loss_to_airspeed_jumps([jumps, att], log)
        return att

    att = linked(60)
    assert att.explained_by == [AIRSPEED_JUMP_TITLE] and "had jumped 5 times" in att.explanation
    assert not linked(35).explained_by  # it had been steady for 15 s
    assert not linked(60, Severity.INFO).explained_by  # the autopilot did not fly on it


def test_vibration_that_was_normal_until_the_impact_is_what_the_crash_left():
    def severity(critical_from: float | None) -> Severity:
        f = _crit("vibration", "Elevated VibeZ vibration", 12.0, 45.0)  # a first short peak long before
        if critical_from is not None:
            f.evidence.samples["critical_from_s"] = critical_from
        downgrade_after_impact([f], [(0.0, 60.0)], 30.0)
        return f.severity

    assert severity(33.0) == Severity.WARN  # forum log 121336_0
    assert severity(20.0) == Severity.CRITICAL and severity(None) == Severity.CRITICAL


def test_more_effects_name_the_fault_that_was_under_way():
    from ardupilot_mcp.checks.calibration import BOARD_WRONG_TITLE
    from ardupilot_mcp.checks.ekf import LANE_JUMP_TITLE, RUNAWAY_TITLE
    from ardupilot_mcp.checks.integrity import CUT_UNDER_CONTROL_TITLE
    from ardupilot_mcp.checks.rcin import ZERO_TITLE

    def cause(check, title, t0, t1, severity=Severity.WARN):
        return make_finding(check, severity, title, "x.", time_start_s=t0, time_end_s=t1)

    def named(effect, c):
        link_to_running_cause([effect, c])
        return effect.explained_by == [c.title] and effect.severity == Severity.CRITICAL

    crit = Severity.CRITICAL
    # 49961_0: the oscillation is found in windows, so it may be dated just after the climb it caused.
    swing = cause("attitude", "Uncommanded roll oscillation", 13.1, 16.1)
    assert named(_crit("motors", ZERO_CLIMB_TITLE, 12.9, 17.0), swing)
    assert not named(_crit("motors", ZERO_CLIMB_TITLE, 11.0, 12.0), swing)
    # 83493_0: a wrong orientation stays wrong.
    board = cause("calibration", f"{BOARD_WRONG_TITLE} (AHRS_ORIENTATION 0)", 0.0, None, crit)
    assert named(_crit("motors", "Yaw spin against the controller in flight", 107.0, 109.0), board)
    # gh29384_0: a runaway velocity acts at the lift-off that follows, not minutes later.
    away = cause("ekf", RUNAWAY_TITLE, 263.0, None, crit)
    assert named(_att(272.0, 280.0), away) and not named(_att(400.0, 402.0), away)
    # 87611_0 and 37840_0: settings that show their effect at one moment.
    for title in (
        "Attitude lost at zero throttle in STABILIZE: no authority left",
        "Throttle rose from 0 to 100% in 0.3 s, past its slew limit",
    ):
        moment = cause("param_audit", title, 12.7, 12.9)
        assert named(_att(12.9, 14.0), moment) and not named(_att(20.0, 21.0), moment)
        assert not named(_att(12.0, 14.0), moment)
    # 94668_0: the shaken lane had lost the horizon.
    shake = cause("vibration", "Elevated VibeZ vibration (IMU2)", 11.4, 513.0, crit)
    jump = _crit("ekf", LANE_JUMP_TITLE, 511.1, 511.2)
    assert named(jump, shake)
    # 28957_1 and 33228_0: a recording that ends in the middle of something is no riddle; 118356_0 stays one.
    for c in (shake, cause("rcin", ZERO_TITLE, 505.0, 513.0, crit)):
        assert named(_crit("integrity", CUT_UNDER_CONTROL_TITLE, 513.0, 513.0), c)
        assert not named(_crit("integrity", CUT_UNDER_CONTROL_TITLE, 600.0, 600.0), c)


def test_a_gps_loss_joined_with_an_earlier_glitch_counts_from_the_loss():
    # Forum log 105481_2: the glitch message at 15.1 s, the loss of control at 16.0 s, the last fix at 16.6 s.
    from ardupilot_mcp.consequences import downgrade_gps_loss_after_loss_of_control

    def severity(lost_from: float) -> Severity:
        att = build_series(0.0, 10.0, Roll=[0.0] * 160 + [120.0] * 100, Pitch=[0.0] * 260)
        gps = _crit("gps", "GPS lost 3D fix during the flight", 15.1, 37.5)
        gps.evidence.samples["lost_from_s"] = lost_from
        findings = [_att(16.0, 17.3), gps]
        downgrade_gps_loss_after_loss_of_control(findings, make_flight_log({"ATT": att}))
        return gps.severity

    assert severity(16.6) == Severity.WARN
    assert severity(15.1) == Severity.CRITICAL


def test_a_short_radio_failsafe_with_a_landing_after_it_is_a_warning():
    # Forum log 121991_0: 0.8 s without the link, RTL, landed and disarmed 15 s later.
    def run(lasted=0.8, impact=None, landed=True, cleared=True):
        err = [{"TimeUS": 20_000_000, "Subsys": 5, "ECode": 1}]
        err += [{"TimeUS": int((20 + lasted) * 1e6), "Subsys": 5, "ECode": 0}] if cleared else []
        ev = [(0, 10), (1, 28), *([(34, 18)] if landed else []), (35, 11)]
        log = make_flight_log(
            {
                "EV": [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ev],
                "ERR": err,
                "ATT": build_series(0.0, 10.0, Roll=[0.0] * 500),
            },
            vehicle_kind="copter",
        )
        rc = _crit("rcin", "RC signal loss", 20.0, 20.0 + min(lasted, 10.0))
        return downgrade_flown_out([rc], log, impact)[0]

    f = run()
    assert f.severity == Severity.WARN and "did not bring the vehicle down" in f.explanation
    for kept in (run(lasted=5.0), run(impact=34.0), run(landed=False), run(cleared=False)):
        assert kept.severity == Severity.CRITICAL


def test_an_attitude_loss_on_an_axis_without_integrator_names_the_lean_error_before_it():
    # Forum log 98276_0: the roll hung 5 deg off its target for seconds before it was lost.
    from ardupilot_mcp.consequences import note_steady_error_without_integrator

    def run(before, setting="ATC_RAT_RLL_IMAX"):
        dead = make_finding(
            "param_audit", Severity.WARN, f"Rate integrator switched off: {setting} is 0", "x."
        )
        loss = _att(10.0, 12.0)
        t = np.arange(0.0, 12.0, 0.1)
        att = build_series(0.0, 10.0, DesRoll=[10.0] * t.size, Roll=10.0 - before(t))
        log = make_flight_log({"ATT": att, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind="copter")
        note_steady_error_without_integrator([dead, loss], log)
        return "the roll already hung 5 deg" in loss.explanation

    assert run(lambda t: np.full(t.size, 5.0))
    assert not run(lambda t: np.full(t.size, 1.0))
    assert not run(lambda t: 5.0 + 15.0 * np.sin(6 * t))  # an oscillation around it
    assert not run(lambda t: np.full(t.size, 5.0), "ATC_RAT_YAW_IMAX")


@pytest.mark.parametrize("text", [GUST_TXT, TURNED_TXT])
@pytest.mark.parametrize(
    ("start", "after", "says"),
    [(20.4, True, "after the impact"), (18.7, False, "before the impact"), (10.0, False, "gust")],
)
def test_a_spike_of_the_crash_is_no_gust(start, after, says, text):
    # Forum log 71140_1: "usually a gust" about the wreck.
    f = make_finding(
        "attitude", Severity.INFO, "Brief attitude tracking spike (roll)", text, time_start_s=start
    )
    f.after_impact = after
    spikes_of_the_crash([f], 20.0)
    assert says in f.explanation and ("gust" in f.explanation.replace("not as a gust", "")) == (
        says == "gust"
    )


def test_a_spike_before_the_end_of_the_recording_is_no_part_of_a_crash():
    n = 600
    zero = dict.fromkeys(("DesRoll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * n)
    msgs = {
        "ATT": build_series(0.0, 10.0, Roll=[0.0] * 585 + [35.0] * 4 + [0.0] * 11, **zero),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 50 + [20.0] * 550),
        "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 5_000_000, "Id": 28}],
    }
    result = diagnose(make_flight_log(msgs, vehicle_kind="copter"))
    (f,) = [f for f in result.findings if f.title.startswith("Brief attitude tracking spike")]
    assert "part of the crash" not in f.explanation
