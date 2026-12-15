"""Tests for the loss-of-control consequence pass."""

from __future__ import annotations

from ardupilot_mcp.checks.util import make_finding
from ardupilot_mcp.consequences import downgrade_rejections_after_loss_of_control
from ardupilot_mcp.model import Severity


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
    alone = make_finding("thrust_loss", Severity.CRITICAL, "Thrust loss on motor 4", "x.")
    link_thrust_loss_to_underpowered([alone])
    assert alone.explained_by == []
    # Found from the vehicle tipping toward the motor: a failed motor, not the weight.
    tipped = make_finding(
        "thrust_loss", Severity.CRITICAL, "Thrust loss on motor 4", "x.", samples={"peak_err_deg": 60.0}
    )
    link_thrust_loss_to_underpowered([tipped, under])
    assert tipped.explained_by == []


def test_an_attitude_loss_during_a_thrust_loss_names_it():
    from ardupilot_mcp.consequences import link_attitude_loss_to_thrust_loss

    loss = make_finding(
        "thrust_loss", Severity.CRITICAL, "Thrust loss on motor 1", "x.", time_start_s=645.5, time_end_s=646.5
    )
    att = _att(645.8, 650.0)
    link_attitude_loss_to_thrust_loss([att, loss])
    assert att.explained_by == [loss.title] and "thrust loss had begun 0.3 s" in att.explanation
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
