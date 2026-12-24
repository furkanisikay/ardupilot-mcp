"""Tests for the attitude tracking check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ardupilot_mcp.checks.attitude import (
    BOUNCE_TITLE,
    HARD_LEAN_TITLE,
    HEIGHT_SWING_TITLE,
    LATE_LOOP_TITLE,
    NOISE_TITLE,
    OSC_AT_LOSS,
    SLOW_RATE_TITLE,
    SLUGGISH_TITLE,
    THROTTLE_NOISE_TITLE,
    AttitudeTrackingCheck,
    _jump_level,
    _oscillation_findings,
    _swings,
    _throttle_noise_finding,
    lost_spells,
)
from ardupilot_mcp.checks.util import make_finding
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from tests.helpers import build_series, make_flight_log


def _log(att_records, *, rcou_records=None):
    messages = {"ATT": att_records}
    if rcou_records is not None:
        messages["RCOU"] = rcou_records
    return make_flight_log(messages)


def test_skipped_when_no_att():
    log = make_flight_log({})
    result = AttitudeTrackingCheck().execute(log)
    assert result.status == CheckStatus.SKIPPED
    assert "ATT" in (result.skipped_reason or "")


def test_clean_flight_no_findings():
    # Perfect tracking: actual == desired on every axis -> no findings.
    n = 100
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[5.0] * n,
        Roll=[5.0] * n,
        DesPitch=[-3.0] * n,
        Pitch=[-3.0] * n,
        DesYaw=[90.0] * n,
        Yaw=[90.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    assert findings == []


def test_small_tracking_error_no_findings():
    # A few degrees of lag everywhere is normal -> nothing flagged.
    n = 100
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[10.0] * n,
        Roll=[12.0] * n,  # 2 deg
        DesPitch=[0.0] * n,
        Pitch=[5.0] * n,  # 5 deg
        DesYaw=[0.0] * n,
        Yaw=[8.0] * n,  # 8 deg
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    assert findings == []


def test_critical_sustained_roll_divergence():
    # Roll diverges from DesRoll by ~35 deg for 2 s (20 samples @ 10 Hz),
    # then recovers -> CRITICAL roll finding.
    n = 50
    des = [0.0] * n
    roll = [0.0] * 10 + [35.0] * 20 + [0.0] * 20  # 2 s at 35 deg error
    recs = build_series(
        0.0,
        10.0,
        DesRoll=des,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "roll" in f.title.lower()]
    assert crit, "expected a critical roll finding"
    f = crit[0]
    assert f.evidence.samples["peak_err_deg_roll"] >= 25
    assert f.evidence.samples["worst_duration_s_roll"] >= 1.0
    # Worst window should sit inside the divergence (1.0 s .. 2.9 s region).
    assert f.evidence.time_start_s is not None
    assert f.evidence.time_start_s >= 1.0


def test_brief_spike_is_a_note():
    # 35 deg error but for only 0.3 s (3 samples @ 10 Hz): a transient it recovered from, INFO.
    n = 50
    des = [0.0] * n
    roll = [0.0] * 20 + [35.0] * 3 + [0.0] * 27
    recs = build_series(
        0.0,
        10.0,
        DesRoll=des,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    roll_findings = [f for f in findings if "roll" in f.title.lower()]
    assert roll_findings, "expected a roll finding"
    assert roll_findings[0].severity == Severity.INFO
    assert not any(f.severity == Severity.CRITICAL for f in findings)
    assert roll_findings[0].evidence.samples["peak_err_deg_roll"] >= 30


def test_warn_sustained_moderate_band():
    # ~20 deg sustained error for 2 s -> WARN (15-25 band), not CRITICAL.
    n = 50
    des = [0.0] * n
    pitch = [0.0] * 10 + [20.0] * 20 + [0.0] * 20
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=[0.0] * n,
        DesPitch=des,
        Pitch=pitch,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    pitch_findings = [f for f in findings if "pitch" in f.title.lower()]
    assert pitch_findings, "expected a pitch finding"
    assert pitch_findings[0].severity == Severity.WARN
    assert not any(f.severity == Severity.CRITICAL for f in findings)
    assert 15 <= pitch_findings[0].evidence.samples["peak_err_deg_pitch"] <= 25


def test_yaw_error_is_wrapped():
    # Desired yaw 350, actual yaw 5 -> naive diff is -345 but wrapped is +15,
    # which is small -> NO finding. Confirms circular wrapping works.
    n = 100
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=[0.0] * n,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[350.0] * n,
        Yaw=[5.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    assert findings == [], "wrapped yaw error of 15 deg must not trigger a finding"


def test_yaw_wrapped_large_error_critical():
    # Desired 0, actual 200 -> wrapped error is -160 (abs 160), sustained 2 s.
    n = 50
    des = [0.0] * n
    yaw = [0.0] * 10 + [200.0] * 20 + [0.0] * 20
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=[0.0] * n,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=des,
        Yaw=yaw,
    )
    findings = AttitudeTrackingCheck().run(_log(recs))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "yaw" in f.title.lower()]
    assert crit, "expected a critical yaw finding"
    # 200 wrapped -> 160, not 200.
    assert crit[0].evidence.samples["peak_err_deg_yaw"] == 160.0


def test_motor_saturation_enrichment():
    # Sustained critical roll divergence WITH saturated motors -> the explanation
    # mentions underpowered, and the sample flag is set.
    n = 50
    des = [0.0] * n
    roll = [0.0] * 10 + [35.0] * 20 + [0.0] * 20
    att = build_series(
        0.0,
        10.0,
        DesRoll=des,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    rcou = build_series(
        0.0,
        10.0,
        C1=[1980.0] * n,
        C2=[1975.0] * n,
        C3=[1990.0] * n,
        C4=[1985.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(att, rcou_records=rcou))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "roll" in f.title.lower()]
    assert crit, "expected a critical roll finding"
    f = crit[0]
    assert f.evidence.samples.get("motors_saturated") == 1.0
    # The enrichment adds a distinct RCOU sentence on top of the base message.
    assert "rcou" in f.explanation.lower()
    assert "saturated" in f.explanation.lower()
    assert "RCOU" in f.evidence.message_types


def test_no_motor_saturation_no_enrichment():
    # Same divergence but motors well below saturation -> no enrichment.
    n = 50
    des = [0.0] * n
    roll = [0.0] * 10 + [35.0] * 20 + [0.0] * 20
    att = build_series(
        0.0,
        10.0,
        DesRoll=des,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    rcou = build_series(
        0.0,
        10.0,
        C1=[1500.0] * n,
        C2=[1500.0] * n,
        C3=[1500.0] * n,
        C4=[1500.0] * n,
    )
    findings = AttitudeTrackingCheck().run(_log(att, rcou_records=rcou))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "roll" in f.title.lower()]
    assert crit
    assert "motors_saturated" not in crit[0].evidence.samples
    # No RCOU enrichment sentence when motors are not saturated.
    assert "rcou" not in crit[0].explanation.lower()
    assert "RCOU" not in crit[0].evidence.message_types


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("attitude") is not None


def test_plane_yaw_is_not_judged():
    # ArduPlane logs DesYaw as a 0 placeholder, so heading != 0 is not an error.
    n = 100
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=[0.0] * n,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[120.0] * n,
    )
    log = make_flight_log({"ATT": recs}, vehicle_type="ArduPlane", vehicle_kind="plane")
    assert AttitudeTrackingCheck().run(log) == []


def test_ground_time_after_landing_is_not_judged():
    # Upside down on the ground after LAND_COMPLETE: not an in-flight tracking failure.
    n = 300
    roll = [0.0] * 200 + [170.0] * 100
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    ev = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 3_000_000, "Id": 28}, {"TimeUS": 19_500_000, "Id": 18}]
    log = make_flight_log({"ATT": recs, "EV": ev}, vehicle_kind="copter")
    assert AttitudeTrackingCheck().run(log) == []


def test_in_flight_divergence_still_critical_with_land_detector():
    n = 300
    roll = [0.0] * 100 + [40.0] * 30 + [0.0] * 170
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    ev = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 3_000_000, "Id": 28}, {"TimeUS": 25_000_000, "Id": 18}]
    log = make_flight_log({"ATT": recs, "EV": ev}, vehicle_kind="copter")
    f = AttitudeTrackingCheck().run(log)
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_a_missing_demand_sample_does_not_shift_demand_against_actual():
    # Roll tracks a square-wave demand exactly; one NaN DesRoll used to offset the
    # two series by a sample and turn the steps into a tracking error.
    n = 600
    roll = [30.0 if (i // 5) % 2 == 0 else -30.0 for i in range(n)]
    des = list(roll)
    des[40] = float("nan")
    recs = build_series(
        0.0,
        50.0,
        Roll=roll,
        DesRoll=des,
        Pitch=[0.0] * n,
        DesPitch=[0.0] * n,
        Yaw=[0.0] * n,
        DesYaw=[0.0] * n,
    )
    assert AttitudeTrackingCheck().run(_log(recs)) == []


def test_motor_saturation_is_judged_in_the_divergence_window_only():
    n = 1000  # 20 s at 50 Hz; roll diverges 30 deg from 12 s on
    roll = [0.0] * 600 + [30.0] * 400
    att = build_series(
        0.0,
        50.0,
        Roll=roll,
        DesRoll=[0.0] * n,
        Pitch=[0.0] * n,
        DesPitch=[0.0] * n,
        Yaw=[0.0] * n,
        DesYaw=[0.0] * n,
    )
    # Motors at 1500 for 12 s, pinned at 2000 for the last 8 s: the whole-flight mean is
    # below saturation, the window's mean above it.
    c1 = [1500.0] * 600 + [2000.0] * 400
    rcou = build_series(0.0, 50.0, C1=c1, C2=c1, C3=c1, C4=c1)
    findings = AttitudeTrackingCheck().run(_log(att, rcou_records=rcou))
    crit = [f for f in findings if f.severity is Severity.CRITICAL]
    assert crit and crit[0].evidence.samples.get("motors_saturated") == 1.0


def test_a_one_sample_spike_still_sees_the_motor_outputs_around_it():
    n = 500  # 10 s at 50 Hz, a single 40 deg roll sample at 5 s
    roll = [0.0] * n
    roll[250] = 40.0
    att = build_series(
        0.0,
        50.0,
        Roll=roll,
        DesRoll=[0.0] * n,
        Pitch=[0.0] * n,
        DesPitch=[0.0] * n,
        Yaw=[0.0] * n,
        DesYaw=[0.0] * n,
    )
    c1 = [2000.0] * 100  # 10 Hz, every motor pinned
    rcou = build_series(0.03, 10.0, C1=c1, C2=c1, C3=c1, C4=c1)
    (finding,) = AttitudeTrackingCheck().run(_log(att, rcou_records=rcou))
    assert finding.evidence.samples.get("motors_saturated") == 1.0


def _plane_banked_turn(mode_num: int):
    # 5 s banked at 40 deg while ATT.DesRoll stays 0.
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * 100,
        Roll=[0.0] * 30 + [40.0] * 50 + [0.0] * 20,
        DesPitch=[0.0] * 100,
        Pitch=[0.0] * 100,
        DesYaw=[0.0] * 100,
        Yaw=[0.0] * 100,
    )
    mode = [{"TimeUS": 0, "Mode": mode_num, "ModeNum": mode_num, "Rsn": 1}]
    return make_flight_log({"ATT": recs, "MODE": mode}, vehicle_type="ArduPlane", vehicle_kind="plane")


def test_plane_stabilize_banked_turn_is_not_a_tracking_failure():
    # ArduPlane STABILIZE writes nav_roll_cd = 0 while the pilot banks with stick mixing
    # (mode_stabilize.cpp): DesRoll is no target, so the bank is no error.
    for mode in (0, 2, 3, 4):  # MANUAL, STABILIZE, TRAINING, ACRO
        assert AttitudeTrackingCheck().run(_plane_banked_turn(mode)) == [], mode


def test_plane_fbwa_banked_against_zero_target_is_a_failure():
    # FBWA does command the bank angle, so the same divergence is a tracking failure.
    findings = AttitudeTrackingCheck().run(_plane_banked_turn(5))
    assert [f.severity for f in findings] == [Severity.CRITICAL]


def _copter(n, **series):
    fields = {"DesRoll": 0.0, "Roll": 0.0, "DesPitch": 0.0, "Pitch": 0.0, "DesYaw": 0.0, "Yaw": 0.0}
    cols = {k: series.get(k, [v] * n) for k, v in fields.items()}
    return make_flight_log({"ATT": build_series(0.0, 10.0, **cols)}, vehicle_kind="copter")


def test_copter_lean_error_over_30_deg_for_1_s_is_critical_and_named_by_axis():
    # Copter's parachute check: 30 deg off the target for 1 s is a loss of control.
    n = 50
    f = AttitudeTrackingCheck().run(_copter(n, Roll=[0.0] * 10 + [35.0] * 10 + [0.0] * 30))
    assert [(x.severity, x.title) for x in f] == [(Severity.CRITICAL, "Attitude tracking failure (roll)")]
    assert f[0].evidence.samples["peak_err_deg_lean"] == 35.0
    assert f[0].evidence.samples["peak_err_deg_roll"] == 35.0
    assert "loss-of-control" in f[0].explanation


def test_a_loss_of_control_is_named_after_the_axis_that_went_first():
    # Forum log 105866_1: pitch 63 deg off within 0.3 s with roll on its target, then 180 deg of roll in the tumble.
    pitch = [0.0] * 10 + [35.0, 45.0, 55.0, 60.0] + [60.0] * 16 + [0.0] * 20
    roll = [0.0] * 15 + [90.0, 170.0] + [170.0] * 13 + [0.0] * 20
    (f,) = [
        x for x in AttitudeTrackingCheck().run(_copter(50, Roll=roll, Pitch=pitch)) if "yaw" not in x.title
    ]
    assert f.title == "Attitude tracking failure (pitch)" and "mostly in roll" in f.explanation
    assert "It began in pitch" in f.explanation
    tie = [0.0] * 10 + [30.0, 32.0, 34.0, 36.0] + [170.0] * 16 + [0.0] * 20
    pitch = [0.0] * 10 + [31.0, 33.0, 35.0, 37.0] + [40.0] * 16 + [0.0] * 20
    titles = {x.title for x in AttitudeTrackingCheck().run(_copter(50, Roll=tie, Pitch=pitch))}
    assert "Attitude tracking failure (roll)" in titles


def test_a_loss_of_control_is_dated_from_its_first_excursion():
    # Forum log 144100_0: the figures come from the worst excursion, 12 s after a motor had failed.
    first, worst = [35.0] * 12, [90.0] * 20
    near = [0.0] * 50 + first + [0.0] * 20 + worst + [0.0] * 20
    (f,) = AttitudeTrackingCheck().run(_copter(len(near), Roll=near))
    assert f.evidence.time_start_s == 5.0 and f.evidence.samples["peak_err_deg_roll"] == 90.0
    apart = [0.0] * 50 + first + [0.0] * 80 + worst + [0.0] * 20
    (f,) = AttitudeTrackingCheck().run(_copter(len(apart), Roll=apart))
    assert f.evidence.time_start_s == 14.2


def test_a_vehicle_handled_after_the_motor_stop_switch_is_not_out_of_control():
    # Forum log 133889_0: stopped at 271.6 s, picked up and turned over 2 s later, still armed.
    roll = [0.0] * 80 + [90.0] * 40
    att = _copter(120, Roll=roll).get("ATT")
    stop, clear = {"TimeUS": 5_000_000, "Id": 54}, {"TimeUS": 7_500_000, "Id": 55}

    def run(ev):
        return AttitudeTrackingCheck().run(make_flight_log({"ATT": att, "EV": ev}, vehicle_kind="copter"))

    assert run([stop]) == []
    assert [f.severity for f in run([stop, clear])] == [Severity.CRITICAL]
    # A loss that made the pilot stop the motors is one.
    assert [f.severity for f in run([{"TimeUS": 8_500_000, "Id": 54}])] == [Severity.CRITICAL]


def test_copter_lean_error_under_30_deg_is_a_warning():
    # 28 deg for 3 s is over the old 25 deg line but under the firmware's 30 deg.
    n = 60
    f = AttitudeTrackingCheck().run(_copter(n, Pitch=[0.0] * 10 + [28.0] * 30 + [0.0] * 20))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.WARN, "Sustained attitude tracking error (pitch)")
    ]


def test_copter_roll_and_pitch_give_one_lean_finding():
    n = 50
    f = AttitudeTrackingCheck().run(
        _copter(n, Roll=[0.0] * 10 + [40.0] * 20 + [0.0] * 20, Pitch=[0.0] * 10 + [35.0] * 20 + [0.0] * 20)
    )
    assert len(f) == 1 and f[0].severity == Severity.CRITICAL
    assert f[0].evidence.samples["peak_err_deg_lean"] > 40.0


def test_copter_heading_divergence_is_at_most_a_warning():
    # The motor mixer gives yaw whatever room roll and pitch leave, and the crash check
    # ignores heading: a held lean with a lost heading is not a loss of control.
    n = 50
    f = AttitudeTrackingCheck().run(_copter(n, Yaw=[0.0] * 10 + [60.0] * 30 + [0.0] * 10))
    assert [(x.severity, x.title) for x in f] == [(Severity.WARN, "Heading not held (yaw)")]
    assert f[0].evidence.samples["peak_err_deg_yaw"] == 60.0
    assert "heading ran further off than this" in f[0].explanation  # at or past the 45 deg cap


def test_a_heading_that_runs_ahead_of_a_held_stick_is_a_note():
    # Forum log 99712_0: the pilot held full yaw and the hexacopter turned at 170 deg/s.
    def judged(stick, rate):
        n = 50
        yaw = [0.0] * 10 + [(rate * (i + 1) / 10 + 180) % 360 - 180 for i in range(30)] + [0.0] * 10
        want = [0.0] * 10 + [(y + 60 * np.sign(rate) + 180) % 360 - 180 for y in yaw[10:40]] + [0.0] * 10
        rcin = build_series(0.0, 10.0, C4=[1500] * 10 + [stick] * 30 + [1500] * 10)
        log = make_flight_log(
            {"ATT": _copter(n, Yaw=yaw, DesYaw=want).get("ATT"), "RCIN": rcin},
            params={"RC4_MIN": 1000, "RC4_MAX": 2000, "RC4_TRIM": 1500},
            vehicle_kind="copter",
        )
        (f,) = [f for f in AttitudeTrackingCheck().run(log) if f.title == "Heading not held (yaw)"]
        return f.severity

    assert judged(2000, 90.0) == Severity.INFO
    assert judged(1000, 90.0) == Severity.WARN  # it spins against the stick
    assert judged(1700, 90.0) == Severity.WARN and judged(2000, 20.0) == Severity.WARN


def test_a_craft_that_has_not_moved_since_it_was_armed_lost_no_heading():
    # Forum log 48145_9: 27 deg of "heading not held" with the helicopter on its skids.
    def found(turned):
        n = 100
        att = build_series(
            0.0,
            10.0,
            **{k: [0.0] * n for k in ("DesRoll", "Roll", "DesPitch", "Pitch")},
            Yaw=[0.0] * 30 + [turned] * 70,
            DesYaw=[0.0] * 30 + [turned + 40.0] * 70,
        )
        ctun = build_series(0.0, 10.0, BarAlt=[0.0] * n)
        log = make_flight_log(
            {"ATT": att, "CTUN": ctun, "EV": [{"TimeUS": 1_000_000, "Id": 10}]}, vehicle_kind="copter"
        )
        return [f.title for f in AttitudeTrackingCheck().run(log)]

    assert "Heading not held (yaw)" not in found(0.0)
    assert "Heading not held (yaw)" in found(90.0)  # it spun on its skids


def _heli(lost_s, *, tail=0.4, mode=5, **params):
    n, lost = 80, int(lost_s * 10)
    cols = {k: [0.0] * n for k in ("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw")}
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "ATT": build_series(0.0, 10.0, Yaw=[0.0] * 10 + [60.0] * lost + [0.0] * (n - 10 - lost), **cols),
        "RATE": build_series(0.0, 10.0, YOut=[tail] * n),
    }
    log = make_flight_log(messages, params=params, vehicle_kind="heli")
    return [f for f in AttitudeTrackingCheck().run(log) if f.title == "Heading not held (yaw)"]


def test_a_helicopter_that_loses_its_heading_is_told_about_its_tail():
    (f,) = _heli(5.0, tail=1.0)
    assert f.severity == Severity.WARN and "The tail was at its limit" in f.explanation
    assert "motor mixer" not in f.explanation and "linkage" in f.recommendation
    (f,) = _heli(5.0)
    assert f.severity == Severity.WARN and "up to 40% of the tail" in f.explanation


def test_a_helicopter_heading_that_lagged_for_a_moment_is_a_note():
    # Forum logs 118575_0, 145269_0 and 15982_1, healthy flights: 1.1 to 2.1 s with the tail short of its limit.
    assert [f.severity for f in _heli(2.0)] == [Severity.INFO]
    assert [f.severity for f in _heli(2.0, tail=1.0)] == [Severity.WARN]


def test_acro_with_an_external_gyro_has_no_heading_target():
    # Forum log 30493_0: the stick goes straight to the gyro, so DesYaw is no demand.
    assert not _heli(5.0, mode=1, H_TAIL_TYPE=1.0)
    assert _heli(5.0, mode=5, H_TAIL_TYPE=1.0) and _heli(5.0, mode=1, H_TAIL_TYPE=0.0)


def test_a_heading_error_under_the_firmware_cap_is_quoted_as_it_is():
    f = AttitudeTrackingCheck().run(_copter(50, Yaw=[0.0] * 10 + [38.0] * 30 + [0.0] * 10))
    assert "error up to 38 deg." in f[0].explanation


def test_before_4_5_the_heading_cap_is_120_deg_over_the_yaw_angle_p():
    # Copter-4.4.4 thrust_heading_rotation_angles: the cap is radians(120) / ATC_ANG_YAW_P.
    yaw = [0.0] * 10 + [27.0] * 30 + [0.0] * 10
    log = _copter(50, Yaw=yaw)
    log.meta.firmware_version, log.params["ATC_ANG_YAW_P"] = "ArduCopter V4.4.4", 4.5
    f = AttitudeTrackingCheck().run(log)
    assert "lead the actual heading (27 deg)" in f[0].explanation
    assert "error up to 27 deg." not in f[0].explanation


def test_copter_near_90_deg_pitch_euler_differences_are_not_errors():
    # At -85 deg pitch, roll 30 / yaw -30 is within 3 deg of roll 0 / yaw 0: Euler roll and
    # yaw turn about nearly the same axis there, so their differences mean nothing.
    n = 50
    log = _copter(
        n,
        DesPitch=[-85.0] * n,
        Pitch=[-85.0] * n,
        Roll=[0.0] * 10 + [30.0] * 30 + [0.0] * 10,
        Yaw=[0.0] * 10 + [-30.0] * 30 + [0.0] * 10,
    )
    assert AttitudeTrackingCheck().run(log) == []


def test_copter_heading_is_not_judged_while_the_lean_error_is_over_30_deg():
    # The controller scales its yaw correction down above AC_ATTITUDE_THRUST_ERROR_ANGLE.
    n = 50
    f = AttitudeTrackingCheck().run(
        _copter(n, Roll=[0.0] * 10 + [90.0] * 30 + [0.0] * 10, Yaw=[0.0] * 10 + [90.0] * 30 + [0.0] * 10)
    )
    assert [x.title for x in f] == ["Attitude tracking failure (roll)"]


def _plane_with_airspeed(airspeed):
    n = 100
    att = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=[0.0] * 50 + [40.0] * 20 + [0.0] * 30,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    ctun = build_series(0.0, 10.0, As=airspeed)
    return make_flight_log(
        {"ATT": att, "CTUN": ctun},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        params={"AIRSPEED_MAX": 22.0, "AIRSPEED_MIN": 12.0, "SCALING_SPEED": 15.0},
    )


def test_plane_loss_of_control_above_airspeed_max_names_the_speed_and_surface_scaling():
    # Flown at 30 m/s on AIRSPEED_MAX 22 and SCALING_SPEED 15: the surfaces get 15/30 = 0.5x.
    f = [
        x
        for x in AttitudeTrackingCheck().run(_plane_with_airspeed([30.0] * 100))
        if x.severity == Severity.CRITICAL
    ]
    assert f and f[0].evidence.samples["airspeed_at_onset"] == 30.0
    assert f[0].evidence.samples["speed_scaler_at_onset"] == 0.5
    assert "above AIRSPEED_MAX (22 m/s)" in f[0].explanation
    assert f[0].explained_by == ["Flew far above AIRSPEED_MAX"]


def test_plane_speed_note_needs_a_flight_spent_above_airspeed_max():
    # Above AIRSPEED_MAX only in the dive that followed the loss of control: no note.
    speeds = [15.0] * 50 + [30.0] * 10 + [15.0] * 40
    f = [
        x
        for x in AttitudeTrackingCheck().run(_plane_with_airspeed(speeds))
        if x.severity == Severity.CRITICAL
    ]
    assert f and "airspeed_at_onset" not in f[0].evidence.samples


def _plane_roll(des, roll, modes=None, params=None, extra=None):
    n = len(des)
    att = build_series(
        0.0,
        10.0,
        DesRoll=des,
        Roll=roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    msgs = {"ATT": att, **(extra or {})}
    if modes:
        msgs["MODE"] = [{"TimeUS": 0, "ModeNum": m, "Mode": m} for m in modes]
    return make_flight_log(msgs, vehicle_type="ArduPlane", vehicle_kind="plane", params=params)


def _full_deflection_step(params):
    # AUTOTUNE-style roll step from -55 to +55 deg; the roll follows at 30 deg/s for about 3.4 s.
    des = [-55.0] * 20 + [55.0] * 60
    roll = [-55.0] * 22 + [min(55.0, -55.0 + 3.0 * i) for i in range(58)]
    return _plane_roll(des, roll, modes=[8], params=params)


def test_plane_lag_held_back_by_the_rate_limit_is_a_note():
    # RLL2SRV_RMAX 40 deg/s: the controller needs (110 - 40 x 0.8) / 40 + 4 x 0.8 = 5.2 s.
    f = AttitudeTrackingCheck().run(_full_deflection_step({"RLL2SRV_TCONST": 0.8, "RLL2SRV_RMAX": 40.0}))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.INFO, "Attitude lagged a step in the demand (roll)")
    ]


def test_plane_lag_longer_than_the_controller_needs_stays_critical():
    # No rate limit: four time constants (3.2 s) is all a first-order lag takes.
    f = AttitudeTrackingCheck().run(_full_deflection_step({"RLL2SRV_TCONST": 0.8, "RLL2SRV_RMAX": 0.0}))
    assert [x.severity for x in f] == [Severity.CRITICAL]


def _roll_pid(i_term):
    # 10 Hz PIDR: the demanded roll rate is +40 deg/s while P and FF push +8 deg of aileron.
    n = 60
    return {
        "PIDR": build_series(
            0.0, 10.0, Tar=[40.0] * n, P=[2.0] * n, I=[i_term] * n, D=[0.0] * n, FF=[6.0] * n
        )
    }


def test_plane_critical_names_an_integrator_holding_the_surface_back():
    des = [0.0] * 20 + [40.0] * 40
    roll = [0.0] * 60  # never follows
    f = AttitudeTrackingCheck().run(_plane_roll(des, roll, modes=[5], extra=_roll_pid(-12.0)))
    assert [x.severity for x in f] == [Severity.CRITICAL]
    s = f[0].evidence.samples
    assert s["integrator_against_deg"] == 12.0 and s["other_terms_toward_deg"] == 8.0
    assert s["integrator_held_fraction"] == 1.0
    assert "PIDR.I, median 12 deg of aileron" in f[0].explanation
    assert "PIDR" in f[0].evidence.message_types


def test_plane_integrator_note_needs_the_integrator_to_outweigh_the_rest():
    des = [0.0] * 20 + [40.0] * 40
    f = AttitudeTrackingCheck().run(_plane_roll(des, [0.0] * 60, modes=[5], extra=_roll_pid(-5.0)))
    assert [x.severity for x in f] == [Severity.CRITICAL]
    assert "integrator_held_fraction" not in f[0].evidence.samples


def test_plane_lag_after_a_demand_step_is_a_note():
    # A turn reversal: the demand jumps from +45 to -45 deg and the roll follows over 1.6 s.
    des = [45.0] * 20 + [-45.0] * 40
    roll = [45.0] * 20 + [45.0 - 90.0 * min(1.0, i / 16) for i in range(40)]
    f = AttitudeTrackingCheck().run(_plane_roll(des, roll, modes=[10]))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.INFO, "Attitude lagged a step in the demand (roll)")
    ]
    assert "RLL2SRV_TCONST" in f[0].explanation


def _reversal(roll_after):
    # The demand swings from +45 to -45 deg over 1.6 s (a turn reversal in RTL), so most of its
    # move comes after the error grows past the warning floor.
    des = [45.0] * 20 + [45.0 - 5.625 * i for i in range(16)] + [-45.0] * 40
    return _plane_roll(des, [45.0] * 24 + roll_after, modes=[11])


def test_plane_lag_behind_a_moving_demand_is_a_note():
    # The roll keeps turning toward the demand the whole time, only slower than it moved.
    f = AttitudeTrackingCheck().run(_reversal([45.0 - 4.5 * min(i, 20) for i in range(52)]))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.INFO, "Attitude lagged a step in the demand (roll)")
    ]
    assert "kept rotating toward it (100% of the time" in f[0].explanation


def test_plane_rotating_away_from_a_moving_demand_stays_critical():
    # The aircraft rolls further right while the demand goes left, then recovers: an upset.
    # Over within 1.2 s, so only the direction of the rotation decides.
    roll = [45.0 + 3.0 * i for i in range(6)] + [60.0 - 15.0 * min(i, 7) for i in range(46)]
    f = AttitudeTrackingCheck().run(_reversal(roll))
    assert [x.severity for x in f] == [Severity.CRITICAL]
    assert f[0].evidence.samples["worst_duration_s_roll"] < 2.0


def test_plane_lag_longer_than_four_time_constants_stays_critical():
    # Turning toward the demand, but far slower than RLL2SRV_TCONST allows.
    f = AttitudeTrackingCheck().run(_reversal([45.0 - 2.0 * min(i, 45) for i in range(52)]))
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_plane_divergence_without_a_demand_step_stays_critical():
    des = [0.0] * 60
    roll = [0.0] * 20 + [40.0] * 12 + [0.0] * 28
    f = AttitudeTrackingCheck().run(_plane_roll(des, roll, modes=[10]))
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_plane_long_divergence_after_a_step_stays_critical():
    des = [45.0] * 20 + [-45.0] * 60
    roll = [45.0] * 80  # never follows the reversal
    f = AttitudeTrackingCheck().run(_plane_roll(des, roll, modes=[10]))
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_plane_vtol_mode_step_is_not_excused():
    des = [45.0] * 20 + [-45.0] * 40
    roll = [45.0] * 20 + [45.0 - 90.0 * min(1.0, i / 16) for i in range(40)]
    f = AttitudeTrackingCheck().run(_plane_roll(des, roll, modes=[19]))  # QLOITER
    assert [x.severity for x in f] == [Severity.CRITICAL]


def _oscillating_copter(*, rate_hz=10.0, cycles=3.0, amp=60.0, des_roll_amp=0.0, noise=0.0, lean_deg=35.0):
    """Roll rate swinging at 1 Hz from t=2 s, then the roll error held at ``lean_deg`` from t=5 s."""
    n_att = 80  # 8 s at 10 Hz
    roll = [0.0] * 50 + [lean_deg] * 15 + [0.0] * 15
    des_roll = [des_roll_amp * math.sin(2 * math.pi * i / 10) for i in range(n_att)]
    att = build_series(
        0.0,
        10.0,
        DesRoll=des_roll,
        Roll=roll,
        DesPitch=[0.0] * n_att,
        Pitch=[0.0] * n_att,
        DesYaw=[0.0] * n_att,
        Yaw=[0.0] * n_att,
    )
    n_rate = int(8 * rate_hz)
    r = []
    for i in range(n_rate):
        t = i / rate_hz
        swing = amp * math.sin(2 * math.pi * (t - 2.0)) if 5.0 - cycles <= t <= 5.0 else 0.0
        r.append(swing + (noise if i % 2 else -noise))
    rate = build_series(0.0, rate_hz, R=r, P=[0.0] * n_rate, Y=[0.0] * n_rate)
    return make_flight_log({"ATT": att, "RATE": rate}, vehicle_kind="copter")


def test_copter_lean_finding_after_an_uncommanded_oscillation_names_it():
    f = AttitudeTrackingCheck().run(_oscillating_copter())
    assert [(x.severity, x.title) for x in f] == [
        (Severity.CRITICAL, "Attitude tracking failure (roll) after a roll oscillation")
    ]
    s = f[0].evidence.samples
    assert s["osc_swings"] >= 4 and s["osc_target_moved_deg"] == 0.0
    assert "uncommanded roll oscillation" in f[0].explanation
    assert "RATE" in f[0].evidence.message_types


def test_a_slow_swing_that_drags_its_target_along_names_low_rate_gains():
    # Forum log 98528_0: 0.6 Hz in Loiter, the attitude covering twice what the target did, rate P at half the default.
    n = 400  # 40 s at 10 Hz
    wave = np.sin(2 * np.pi * 0.6 * np.arange(n) / 10)
    grow = np.where(np.arange(n) < 100, 0.0, np.where(np.arange(n) < 300, 25.0, 0.0))
    zero = np.zeros(n)
    att = build_series(0.0, 10.0, DesPitch=grow * wave * 0.4, Pitch=grow * wave, DesRoll=zero, Roll=zero)
    att = [a | {"DesYaw": 0.0, "Yaw": 0.0, "Roll": 80.0 * (25.0 <= i / 10 < 28.0)} for i, a in enumerate(att)]
    rate = build_series(0.0, 10.0, P=grow * 3.8 * np.roll(wave, -4), R=zero, Y=zero)
    log = make_flight_log(
        {"ATT": att, "RATE": rate},
        params={"ATC_RAT_PIT_P": 0.075, "ATC_ANG_PIT_P": 4.5},
        vehicle_kind="copter",
    )
    (f,) = [x for x in AttitudeTrackingCheck().run(log) if x.severity == Severity.CRITICAL]
    assert "after a pitch oscillation" in f.title and "too low for the angle gain" in f.explanation
    assert "halve" not in f.recommendation
    log.params["ATC_RAT_PIT_P"] = 0.2
    (f,) = [x for x in AttitudeTrackingCheck().run(log) if x.severity == Severity.CRITICAL]
    assert "halve" in f.recommendation


def test_a_loss_that_swings_up_during_autotune_names_autotune():
    # Forum log 145446_0: the roll swung 129 deg one way and 72 the other, the pilot left AutoTune, then it fell.
    n = 200  # 20 s at 10 Hz
    roll = np.zeros(n)
    roll[100:125] = np.repeat([50.0, -60.0, 70.0, -80.0, 90.0], 5)
    roll[104:125:5] = 0.0  # through the target
    roll[125:145] = 60.0
    zero = np.zeros(n)
    att = build_series(0.0, 10.0, DesRoll=zero, Roll=roll, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero)
    for mode, named in ((15, True), (5, False)):
        modes = [
            {"TimeUS": 5_000_000, "Mode": mode, "ModeNum": mode},
            {"TimeUS": 12_400_000, "Mode": 0, "ModeNum": 0},
        ]
        log = make_flight_log({"ATT": att, "MODE": modes}, vehicle_kind="copter")
        (f,) = [x for x in AttitudeTrackingCheck().run(log) if x.severity == Severity.CRITICAL]
        assert f.title.endswith("during AutoTune") is named
        assert ("an oscillation the rate loop did not damp" in f.explanation) is named
        assert f.evidence.time_start_s == 10.0


def test_copter_oscillation_note_keeps_a_warning_a_warning():
    # Under 30 deg the lean finding stays a warning; the note never raises the severity.
    f = AttitudeTrackingCheck().run(_oscillating_copter(lean_deg=25.0))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.WARN, "Sustained attitude tracking error (roll) after a roll oscillation")
    ]


def test_copter_swings_the_target_asked_for_are_not_an_oscillation():
    f = AttitudeTrackingCheck().run(_oscillating_copter(des_roll_amp=10.0))  # target moves 20 deg
    assert f and not any("oscillation" in x.title or "osc_swings" in x.evidence.samples for x in f)


def test_copter_one_and_a_half_cycles_are_not_an_oscillation():
    f = AttitudeTrackingCheck().run(_oscillating_copter(cycles=1.4))
    assert [x.title for x in f] == ["Attitude tracking failure (roll)"]


def test_copter_fast_rate_log_is_averaged_before_counting_swings():
    # At 400 Hz, sample-to-sample noise flips the sign every sample; averaged into 0.1 s blocks
    # it is gone, and the 1 Hz swings under it are still seen.
    f = AttitudeTrackingCheck().run(_oscillating_copter(rate_hz=400.0, noise=40.0))
    assert f[0].title == "Attitude tracking failure (roll) after a roll oscillation"
    noise_only = AttitudeTrackingCheck().run(_oscillating_copter(rate_hz=400.0, amp=0.0, noise=40.0))
    assert [x.title for x in noise_only] == ["Attitude tracking failure (roll)"]


def test_a_rate_record_a_moment_older_than_the_one_before_it_does_not_stop_the_check():
    # At 100 Hz, and the second record is stamped 20 ms before the first one.
    n = 300
    rate = build_series(1.0, 100.0, R=[40.0 * math.sin(2 * math.pi * i / 100) for i in range(n)])
    rate[1]["TimeUS"] -= 30_000
    log = make_flight_log({"RATE": rate, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind="copter")
    assert len(_swings(log, "R", 4.0)) >= 3


def test_copter_oscillation_without_a_lean_finding_is_not_judged():
    assert AttitudeTrackingCheck().run(_oscillating_copter(lean_deg=0.0)) == []


def _corner_copter(arm_s=0.0, opposite=1180.0, **kind):
    """Quad X hovering; from 5.0 s motor 1 at full output, motor 2 at minimum, the body rolling toward
    motor 1 against the demand; the roll error passes 30 deg at 5.5 s and holds."""
    n = 80  # 8 s at 10 Hz
    ts = [i / 10 for i in range(n)]
    fail = [5.0 <= t < 5.6 for t in ts]
    att = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * n,
        Roll=[40.0 if t >= 5.5 or 0.1 <= t < kind.get("on_its_side_until", 0.0) else 0.0 for t in ts],
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )
    rate = build_series(
        0.0,
        10.0,
        R=[150.0 if f else 0.0 for f in fail],
        RDes=[-200.0 if f else 0.0 for f in fail],
        P=[0.0] * n,
        PDes=[0.0] * n,
    )
    rcou = build_series(
        0.0,
        10.0,
        C1=[1960.0 if f else 1500.0 for f in fail],
        C2=[opposite if f else 1500.0 for f in fail],
        C3=[1500.0] * n,
        C4=[1500.0] * n,
    )
    params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
    ev = [{"TimeUS": int(arm_s * 1e6), "Id": 10}, *kind.get("events", [])]
    params |= kind.get("params", {})
    speed = build_series(0.0, 10.0, As=[2.0] * n)
    return make_flight_log(
        {"ATT": att, "RATE": rate, "RCOU": rcou, "EV": ev, "CTUN": speed, **kind.get("messages", {})},
        params=params,
        vehicle_kind=kind.get("vehicle_kind", "copter"),
    )


def test_copter_lean_after_a_corner_falls_at_full_output_names_the_motor(monkeypatch):
    # 70128_0: in a tip-over at takeoff the motors may be in the wrong order, and then the corner of the driven motor falls too.
    monkeypatch.setattr("ardupilot_mcp.checks.motors._tip_over_finding", lambda log: True)
    assert AttitudeTrackingCheck().run(_corner_copter())[0].title == "Attitude tracking failure (roll)"
    monkeypatch.undo()
    f = AttitudeTrackingCheck().run(_corner_copter())
    assert [(x.severity, x.title) for x in f] == [
        (Severity.CRITICAL, "Attitude tracking failure (roll) as motor 1 lost thrust")
    ]
    s = f[0].evidence.samples
    assert s["corner_motor"] == 1.0 and s["corner_start_s"] == 5.0 and s["corner_held_s"] == 0.6
    assert "motor 2 far below it" in f[0].explanation
    assert f[0].recommendation.startswith("Inspect motor 1")
    # The report leads with that motor, not with the attitude it lost.
    top, attitude = diagnose(_corner_copter()).findings[:2]
    assert (top.check_id, top.severity, top.title) == (
        "thrust_loss",
        Severity.CRITICAL,
        "Thrust loss on motor 1",
    )
    assert attitude.check_id == "attitude" and attitude.explained_by == [top.title]


def test_a_craft_whose_target_jumps_onto_it_went_over_and_did_not_come_back():
    def found(target_follows=True, opposite=1160.0):
        n = 100  # 10 s at 10 Hz; from 6.0 s it falls to the rear right, and at 6.4 s the pilot stops the motors
        fall = {60: 6.0, 61: 10.0, 62: 17.0, 63: 26.0, 64: 42.0}
        lean = [fall.get(i, 48.0 if i > 64 and target_follows else 0.0) for i in range(n)]
        want = [x if i > 64 else 0.0 for i, x in enumerate(lean)]
        falling = [60 <= i <= 64 for i in range(n)]
        messages = {
            "ATT": build_series(
                0.0, 10.0, DesRoll=want, Roll=lean, DesPitch=want, Pitch=lean, DesYaw=[0.0] * n, Yaw=[0.0] * n
            ),
            "RCOU": build_series(
                0.0,
                10.0,
                C1=[1330.0] * n,
                C2=[1400.0] * n,
                C3=[opposite if f else 1450.0 for f in falling],
                C4=[1800.0 if f else 1450.0 for f in falling],
            ),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0}
        return AttitudeTrackingCheck().run(make_flight_log(messages, params=params, vehicle_kind="copter"))

    (f,) = found()  # forum log 17584_2: 0.1 s past 30 deg, and it lay on the ground
    assert (f.severity, f.title) == (Severity.CRITICAL, "The craft went over toward motor 4 (roll)")
    assert "It fell toward motor 4" in f.explanation and "usually a gust" not in f.explanation
    assert (f.recommendation or "").startswith("Check motor 4 first")
    (f,) = found(opposite=1600.0)  # another motor ran lowest: that is no correction against this fall
    assert f.title == "The craft went over (roll)" and "It fell toward" not in f.explanation
    (f,) = found(target_follows=False)  # it came back to its target
    assert (f.severity, f.title) == (Severity.INFO, "Brief attitude tracking spike (roll)")


def test_a_motor_lost_low_after_a_new_arming_is_no_wreck_that_rolls_over():
    # Forum log 41956_0: tipped over, was set up and armed again, and lost motor 3 at 1 m.
    from ardupilot_mcp.checks.thrust_loss import ThrustLossCheck

    def titles(*events):
        again = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in events]
        low = {"BARO": build_series(0.0, 10.0, Alt=[0.0] * 40 + [0.5] * 40)}
        log = _corner_copter(on_its_side_until=0.5, events=again, messages=low)
        return [f.title for f in ThrustLossCheck().run(log)]

    assert titles((0.7, 11), (0.8, 10)) == ["Thrust loss on motor 1"]
    assert titles() == []


def test_a_hovering_tiltrotor_that_falls_at_one_corner_lost_that_motor():
    # Forum log 114819_0: motor 2 at full output, motor 1 still at a quarter of its range.
    from ardupilot_mcp.checks.thrust_loss import ThrustLossCheck

    vtol = {
        "Q_ENABLE": 1.0,
        "Q_TILT_MASK": 15.0,
        "Q_FRAME_CLASS": 1.0,
        "Q_FRAME_TYPE": 1.0,
        "Q_M_SPIN_MAX": 0.95,
    }

    def titles(airspeed_min):
        params = vtol | {"Q_M_PWM_MIN": 1000.0, "Q_M_PWM_MAX": 2000.0, "AIRSPEED_MIN": airspeed_min}
        log = _corner_copter(opposite=1250.0, params=params, vehicle_kind="plane")
        return [f.title for f in ThrustLossCheck().run(log)]

    assert titles(12.0) == ["Thrust loss on motor 1"]
    assert titles(2.0) == []  # flying on its wing


def test_copter_corner_pattern_right_after_take_off_is_not_a_thrust_loss():
    # Armed 4 s in: under 3 s of flight before the pattern, as when a copter tips over on take-off.
    f = AttitudeTrackingCheck().run(_corner_copter(arm_s=4.0))
    assert f and "corner_motor" not in f[0].evidence.samples
    assert "lost thrust" not in f[0].title


def _plane_log(*, flat_s=6.0, ail=0.0, later=None, mode=5, ss=0.001, gps_spd=18.0, params=None):
    # 2 s level, then roll diverges 40 deg from DesRoll for flat_s, then 2 s level again.
    n_div = int(flat_s * 10)
    roll = [0.0] * 20 + [40.0] * n_div + [0.0] * 20
    n = len(roll)
    zeros = [0.0] * n
    att = build_series(
        0.0, 10.0, DesRoll=zeros, Roll=roll, DesPitch=zeros, Pitch=zeros, DesYaw=zeros, Yaw=zeros
    )
    turned = [ail] * n_div if later is None else [ail] * 15 + [later] * (n_div - 15)  # from 1.5 s on
    aetr = build_series(0.0, 10.0, Ail=[0.0] * 20 + turned + [0.0] * 20, SS=[ss] * n)
    messages = {
        "ATT": att,
        "AETR": aetr,
        "CTUN": build_series(0.0, 10.0, As=zeros),
        "GPS": build_series(0.0, 5.0, Spd=[gps_spd] * (n // 2)),
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
    }
    return make_flight_log(
        messages,
        params={"AIRSPEED_MIN": 9.0} if params is None else params,
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def _roll(log):
    return next(f for f in AttitudeTrackingCheck().run(log) if "(roll)" in f.title)


def test_plane_flat_ailerons_with_speed_scaler_floor_are_named():
    # 146120_0: FBWA, AETR.Ail ~0 and AETR.SS = 0.001 while the GPS speed was 18 m/s.
    f = _roll(_plane_log())
    assert f.severity == Severity.CRITICAL
    assert f.evidence.samples["roll_surfaces_flat_s"] >= 5.0
    assert f.evidence.samples["speed_scaler"] == 0.001
    assert f.evidence.samples["gps_speed_mps"] == 18.0
    assert "AETR" in f.evidence.message_types
    assert "speed scaler" in f.explanation


def test_plane_flat_ailerons_without_scaler_floor_are_reported_alone():
    f = _roll(_plane_log(ss=1.0))
    assert f.evidence.samples["roll_surfaces_flat_s"] >= 5.0
    assert "speed_scaler" not in f.evidence.samples


def test_plane_scaler_floor_at_low_ground_speed_is_not_named():
    # A low-speed VTOL-assisted hover: the floor is the firmware working as designed.
    f = _roll(_plane_log(gps_spd=3.0))
    assert "roll_surfaces_flat_s" not in f.evidence.samples


def test_an_aileron_that_reaches_its_end_after_the_first_second_is_not_called_unused():
    # Forum log 92798_0: 58% in the first second, at its end soon after while the bank grew.
    f = _roll(_plane_log(ail=-2500.0, later=-4500.0))
    assert "at most 56% of its travel" in f.explanation and "but at 3.5 s it was at its end" in f.explanation
    assert "control left to ask for" not in f.explanation
    for later in (-2500.0, 4500.0):  # never at its end, or at the end that turns it further away
        assert "control left to ask for" in _roll(_plane_log(ail=-2500.0, later=later)).explanation


def test_plane_moving_ailerons_are_not_flagged():
    f = _roll(_plane_log(ail=-4500.0))
    assert "roll_surfaces_flat_s" not in f.evidence.samples


def test_plane_flat_ailerons_in_vtol_modes_are_not_flagged():
    # QSTABILIZE flies on the VTOL motors and holds the surfaces at low airspeed by design.
    f = _roll(_plane_log(mode=17))
    assert "roll_surfaces_flat_s" not in f.evidence.samples


def test_plane_brief_flat_ailerons_are_not_flagged():
    f = _roll(_plane_log(flat_s=2.0))
    assert "roll_surfaces_flat_s" not in f.evidence.samples


_PSC_47 = {"PSC_NE_VEL_P": 1.8, "PSC_NE_VEL_I": 1.0, "PSC_NE_VEL_D": 0.15, "WP_ACC": 1.5, "WP_JERK": 0.5}


def _velocity_copter(swing_mss, att_err_deg=0.5, *, seconds=200.0, steady_mss=0.0, params=None):
    # AUTO at 10 Hz: the velocity loop adds TAN - DAN = steady + swing * sin(2 pi t / 3.5 s) to the
    # path's acceleration (DAN = 0); the pitch target follows it and the pitch misses it by att_err.
    n = int(seconds * 10)
    t = [i / 10.0 for i in range(n)]
    loop = [steady_mss + swing_mss * math.sin(2 * math.pi * x / 3.5) for x in t]
    des = [-math.degrees(math.atan(a / 9.80665)) for a in loop]
    miss = [att_err_deg * math.sqrt(2) * math.sin(2 * math.pi * x / 2.3) for x in t]
    zeros = [0.0] * n
    verr = [0.3 * math.sin(2 * math.pi * x / 3.5 - 1.0) for x in t]
    msgs = {
        "PSCN": build_series(0.0, 10.0, DAN=zeros, TAN=loop, TVN=verr, VN=zeros),
        "PSCE": build_series(0.0, 10.0, DAE=zeros, TAE=zeros, TVE=zeros, VE=zeros),
        "ATT": build_series(
            0.0,
            10.0,
            DesRoll=zeros,
            Roll=zeros,
            DesPitch=des,
            Pitch=[d + m for d, m in zip(des, miss, strict=True)],
            DesYaw=zeros,
            Yaw=zeros,
        ),
        "MODE": [{"TimeUS": 0, "Mode": 3, "ModeNum": 3, "Rsn": 1}],
    }
    return make_flight_log(msgs, params=params if params is not None else _PSC_47, vehicle_kind="copter")


def test_copter_velocity_loop_swinging_a_followed_lean_target_is_a_warning():
    f = AttitudeTrackingCheck().run(_velocity_copter(1.4))
    assert [(x.severity, x.title) for x in f] == [
        (Severity.WARN, "Velocity loop swinging the lean target (AUTO)")
    ]
    s = f[0].evidence.samples
    assert s["velocity_loop_accel_rms_mss"] > 0.9 and s["attitude_err_rms_deg"] < 1.0
    assert s["windows_swinging"] == s["windows_total"] >= 6
    assert f[0].evidence.time_start_s == 2.0
    assert "PSC_NE_VEL_P 1.8" in f[0].recommendation and "WP_JERK 0.5" in f[0].recommendation


def test_copter_velocity_loop_names_the_4_6_parameters_on_a_4_6_log():
    params = {"PSC_VELXY_P": 2.0, "PSC_VELXY_I": 1.0, "PSC_VELXY_D": 0.5, "WPNAV_ACCEL": 250.0}
    f = AttitudeTrackingCheck().run(_velocity_copter(1.4, params=params))
    rec = f[0].recommendation
    assert "PSC_VELXY_P 2" in rec and "WPNAV_ACCEL 250" in rec and "WPNAV_JERK" in rec
    assert "PSC_NE_VEL" not in rec


def test_copter_velocity_loop_is_not_blamed_when_the_attitude_misses_its_target():
    # Same swing, but the attitude misses the target by 4 deg RMS: that is not the velocity loop.
    assert AttitudeTrackingCheck().run(_velocity_copter(1.4, att_err_deg=4.0)) == []


def test_copter_small_velocity_corrections_and_a_steady_wind_lean_are_normal():
    assert AttitudeTrackingCheck().run(_velocity_copter(0.6)) == []
    # A steady 2.5 m/s^2 the loop holds against drag or wind is removed with the running mean.
    assert AttitudeTrackingCheck().run(_velocity_copter(0.3, steady_mss=2.5)) == []


def test_copter_velocity_loop_needs_enough_windows():
    # 60 s of flight gives three 30 s windows, under the four the finding needs; 80 s gives five.
    assert AttitudeTrackingCheck().run(_velocity_copter(1.4, seconds=60.0)) == []
    assert len(AttitudeTrackingCheck().run(_velocity_copter(1.4, seconds=80.0))) == 1


def _output_log(jump, *, seconds=60, hz=10.0, vehicle="copter", hover=None, parm=()):
    n = int(seconds * hz)
    zero = [0.0] * n
    out = [jump * (1 if int(i * 10 / hz) % 2 else -1) for i in range(n)]
    msgs = {
        "RATE": build_series(0.0, hz, ROut=out, POut=zero),
        "ATT": build_series(
            0.0,
            10.0,
            **dict.fromkeys(
                ("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * (seconds * 10)
            ),
        ),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "PARM": [{"TimeUS": 0, "Name": k, "Value": v, "Default": d} for k, v, d in parm],
    }
    if hover is not None:
        msgs["CTUN"] = build_series(0.0, 10.0, ThO=[hover] * (seconds * 10))
    log = make_flight_log(msgs, vehicle_kind=vehicle, params={k: v for k, v, _ in parm})
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith(NOISE_TITLE)]


def _noise_titles(*args, **kw):
    return [(f.title, f.severity) for f in _output_log(*args, **kw)]


def test_a_smaller_oscillation_counts_on_a_copter_that_hovers_on_little_throttle():
    # Forum log 130915_0: 4% of full output, a third of the 13% throttle it hovers on.
    (f,) = _output_log(0.045, hover=0.13)
    assert f.severity is Severity.WARN and "hovers on 13% throttle" in f.explanation
    assert _output_log(0.045, hover=0.30) == []  # the same jump on a normal hover (143210_0)
    assert _output_log(0.012, hover=0.03) == []  # a third of next to nothing
    assert _output_log(0.045, hover=130.0) == []  # not a share of full output
    assert _output_log(0.045, hover=0.13, vehicle="heli") == []  # its roll output tilts the rotor
    (f,) = _output_log(0.07, hover=0.5)
    assert "hovers on" not in f.explanation


def test_an_oscillation_names_rate_gains_left_at_the_firmware_defaults():
    rates = [
        (f"ATC_RAT_{a}_{t}", v, v)
        for a in ("RLL", "PIT")
        for t, v in zip("PID", (0.135, 0.135, 0.0036), strict=True)
    ]
    (f,) = _output_log(0.07, parm=rates)
    assert "still the firmware defaults (ATC_RAT_RLL_P 0.135)" in f.explanation
    (f,) = _output_log(0.07, parm=[("ATC_RAT_RLL_P", 0.08, 0.135), *rates[1:]])
    assert "firmware defaults" not in f.explanation
    (f,) = _output_log(0.07, parm=rates[:3])  # the pitch defaults are not logged
    assert "firmware defaults" not in f.explanation


def _late_heli(late_roll, late_pitch, *, seconds=90, size=6.0, vehicle="heli", **params):
    """Lean targets that wander at 0.1 to 0.35 Hz, followed the given times later."""
    t = np.arange(seconds * 20) / 20.0
    want = lambda x: size * (np.sin(0.7 * x) + np.sin(1.3 * x + 1) + 0.7 * np.sin(2.2 * x))  # noqa: E731
    att = {
        "DesRoll": want(t),
        "Roll": want(t - late_roll),
        "DesPitch": want(t + 9),
        "Pitch": want(t + 9 - late_pitch),
    }
    zero = [0.0] * t.size
    msgs = {
        "ATT": build_series(0.0, 20.0, **{k: v.tolist() for k, v in att.items()}, DesYaw=zero, Yaw=zero),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    log = make_flight_log(msgs, vehicle_kind=vehicle, params=params)
    return [f for f in AttitudeTrackingCheck().run(log) if f.title == SLUGGISH_TITLE]


def test_a_helicopter_that_follows_its_targets_late_is_sluggish():
    # Forum log 138486_0: 0.25 s on both axes with feed-forward 0.15 and P and D at zero.
    gains = {"ATC_RAT_RLL_FF": 0.15, "ATC_RAT_PIT_FF": 0.2, "ATC_RAT_RLL_P": 0.0, "ATC_ANG_RLL_P": 4.5}
    (f,) = _late_heli(0.25, 0.20, **gains)
    assert f.severity is Severity.WARN
    assert f.evidence.samples["roll_lag_s"] == 0.25 and f.evidence.samples["pitch_lag_s"] == 0.2
    assert "about 0.22 s" in f.explanation and "RLL_FF 0.15 (the firmware default), " in f.explanation
    assert "PIT_FF 0.2, " in f.explanation and f.explanation.count("default") == 1
    assert "First ATC_RAT_RLL_FF and ATC_RAT_PIT_FF" in f.recommendation
    (f,) = _late_heli(
        0.25, 0.25, ATC_RAT_RLL_VFF=0.06, ATC_RAT_PIT_VFF=0.06, ATC_RAT_RLL_P=0.024
    )  # Copter 3.4.6
    assert "ATC_RAT_RLL_VFF 0.06" in f.explanation and "default" not in f.explanation


def test_a_helicopter_that_tracks_well_or_shows_too_little_is_not_sluggish():
    assert _late_heli(0.10, 0.10) == []  # the slowest healthy forum helicopter
    assert _late_heli(0.25, 0.05) == []  # one axis only
    assert _late_heli(0.25, 0.25, seconds=40) == []
    assert _late_heli(0.25, 0.25, size=0.5) == []  # hardly asked to move
    assert _late_heli(0.25, 0.25, ATC_RATE_FF_ENAB=0.0) == []  # lags by design
    assert _late_heli(0.25, 0.25, vehicle="copter") == []


def _late_copter(
    late_roll,
    late_pitch,
    *,
    seconds=90,
    hz=10.0,
    size=5.0,
    vehicle="copter",
    lost_at=None,
    title=SLOW_RATE_TITLE,
    **params,
):
    """Turn-rate targets that wander at 0.1 to 0.6 Hz, followed the given times later."""
    t = np.arange(int(seconds * hz)) / hz
    want = lambda x: size * (np.sin(0.7 * x) + np.sin(1.9 * x + 1) + 0.7 * np.sin(3.6 * x))  # noqa: E731
    late = np.where(t < (lost_at or np.inf), 1.0, 0.0)  # in step with its target from the loss of attitude on
    rate = {
        "RDes": want(t),
        "R": want(t - late_roll * late),
        "PDes": want(t + 9),
        "P": want(t + 9 - late_pitch * late),
    }
    zero = [0.0] * t.size
    roll = zero if lost_at is None else [0.0 if x < lost_at else 60.0 for x in t]
    msgs = {
        "RATE": build_series(0.0, hz, **{k: v.tolist() for k, v in rate.items()}, ROut=zero, POut=zero),
        "ATT": build_series(
            0.0, hz, DesRoll=zero, Roll=roll, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero
        ),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    gains = {"ATC_RAT_RLL_P": 0.1, "ATC_RAT_PIT_P": 0.1, "ATC_ANG_RLL_P": 4.5, **params}
    log = make_flight_log(msgs, vehicle_kind=vehicle, params=gains)
    return [f for f in AttitudeTrackingCheck().run(log) if f.title == title]


@pytest.mark.parametrize("hz", [10.0, 400.0])
def test_a_multicopter_with_low_rate_gains_and_a_late_turn_rate_names_the_gains(hz):
    # Forum log 107280_2: 0.22 and 0.24 s on a rate P of 0.10.
    (f,) = _late_copter(0.24, 0.26, hz=hz)
    assert f.severity is Severity.WARN
    assert f.evidence.samples == {"roll_rate_lag_s": 0.24, "pitch_rate_lag_s": 0.26}
    assert "ATC_RAT_RLL_P 0.1, ATC_RAT_PIT_P 0.1" in f.explanation and "about 0.22 s" in f.explanation
    assert "ATC_RAT_xxx_FLTD and _FLTT are" in f.recommendation
    (f,) = _late_copter(0.24, 0.26, hz=hz, ATC_RAT_RLL_FILT=20.0)
    assert "ATC_RAT_xxx_FILT is" in f.recommendation  # up to 3.6


def test_a_late_turn_rate_without_low_gains_or_enough_flight_names_no_gain():
    assert _late_copter(0.12, 0.14) == []  # 143560_1
    assert _late_copter(0.30, 0.10) == []  # one axis only
    assert _late_copter(0.24, 0.26, ATC_ANG_RLL_P=2.5) == []  # still faster than a slow angle loop
    # At the default (a float32) or above it: a heavy craft or a failing motor (51962_1, 137474_0).
    default = float(np.float32(0.135))
    assert _late_copter(0.30, 0.30, ATC_RAT_RLL_P=default, ATC_RAT_PIT_P=default) == []
    assert _late_copter(0.30, 0.30, ATC_RAT_PIT_P=0.16) == []
    # A Y6 starts on 0.1 (Copter::allocate_motors).
    assert _late_copter(0.30, 0.30, FRAME_CLASS=5) == []
    (f,) = _late_copter(0.30, 0.30, FRAME_CLASS=5, ATC_RAT_RLL_P=0.08, ATC_RAT_PIT_P=0.08)
    assert "default of 0.1:" in f.explanation
    assert _late_copter(0.30, 0.30, seconds=40) == []
    assert _late_copter(0.30, 0.30, size=0.5) == []  # hardly asked to turn
    assert _late_copter(0.30, 0.30, vehicle="heli") == []  # a helicopter flies on its feed-forward


def test_a_turn_rate_too_late_for_the_angle_gain_is_named_on_any_rate_gain():
    # Forum log 40664_0: 0.30 s late on an angle P of 6, with rate gains over the default. 56 s of flight.
    gains = {"ATC_RAT_RLL_P": 0.167, "ATC_RAT_PIT_P": 0.167, "ATC_ANG_RLL_P": 6.0, "ATC_ANG_PIT_P": 6.0}
    (f,) = _late_copter(0.30, 0.30, seconds=56, title=LATE_LOOP_TITLE, **gains)
    assert f.severity is Severity.WARN
    assert "1.8 in roll and 1.8 in pitch" in f.explanation and "below 3.3" in f.recommendation
    assert _late_copter(0.24, 0.30, title=LATE_LOOP_TITLE, **gains) == []  # 1.44 in roll: still stable
    assert _late_copter(0.30, 0.30, title=LATE_LOOP_TITLE, **{**gains, "ATC_RAT_RLL_P": 0.0}) == []


def test_only_the_flight_before_the_loss_of_attitude_is_measured_for_a_late_turn_rate():
    assert _late_copter(0.30, 0.30, seconds=90, lost_at=45.0) == []
    (f,) = _late_copter(0.30, 0.30, seconds=300, lost_at=80.0)
    assert f.evidence.time_end_s < 80.0 and f.evidence.samples["roll_rate_lag_s"] == 0.3


def test_a_copter_that_sinks_at_full_throttle_in_a_hard_lean_is_told():
    # Forum logs 60077_0 (2 m at 16 m/s) and 115598_0 (69 m down at 45 deg).
    def found(fall=0.2, lean=35.0, throttle=1.0, mode=5, off=0.0, level=0):
        n = 400
        on = [200 <= i < 260 for i in range(n)]
        height = [50.0 - fall * min(max(i - 200, 0), 60) for i in range(n)]
        pitch = [-lean if o else 0.0 for o in on]
        zero = [0.0] * n
        aim = [p + (off if o else 0.0) for p, o in zip(pitch, on, strict=True)]
        msgs = {
            "ATT": build_series(
                0.0,
                10.0,
                DesPitch=aim,
                Pitch=pitch,
                **dict.fromkeys(("DesRoll", "Roll", "DesYaw", "Yaw"), zero),
            ),
            "CTUN": build_series(
                0.0,
                10.0,
                ThO=[throttle if 200 <= i < 260 + level else 0.32 for i in range(n)],
                Alt=height,
                DAlt=[51.5] * n,
            ),
            "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [f for f in AttitudeTrackingCheck().run(log) if f.title == HARD_LEAN_TITLE]

    (f,) = found()
    assert f.severity is Severity.WARN and f.evidence.time_start_s == 20.0
    assert "In the hover it needs 32%" in f.explanation and "LOIT_SPEED" in f.recommendation
    (f,) = found(fall=0.04)
    assert f.severity is Severity.INFO
    assert not found(fall=0.0) and not found(lean=10.0) and not found(throttle=0.8)
    assert not found(mode=0)  # in Stabilize the pilot holds the height
    assert found(level=8) and not found(
        level=20
    )  # 29795_0: level again and still at full throttle, a weak battery
    assert not found(off=15.0)  # it did not follow its target: that is a failure of its own


def test_an_output_that_oscillates_in_parts_of_the_flight_is_told_with_them():
    # Forum log 104386_0: calm in the hover on 6% throttle, shaking at speed. The other 44 logs with it are reported already.
    def found(turned=40.0, asked=5.0, jump=0.08, spells=3, hover=0.06):
        n = 600
        on = [i // 50 % 4 == 0 and i // 200 < spells for i in range(n)]
        side = [(-1) ** (i // 2) for i in range(n)]
        zero = [0.0] * n
        rate = {
            "R": [turned * s * o for s, o in zip(side, on, strict=True)],
            "RDes": [asked * s * o for s, o in zip(side, on, strict=True)],
            "ROut": [jump * s * o for s, o in zip(side, on, strict=True)],
        }
        msgs = {
            "RATE": build_series(0.0, 10.0, **rate, P=zero, PDes=zero, POut=zero),
            "ATT": build_series(
                0.0, 10.0, **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), zero)
            ),
            "CTUN": build_series(0.0, 10.0, ThO=[hover] * n),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [f for f in AttitudeTrackingCheck().run(log) if "in parts of the flight" in f.title]

    (f,) = found()
    assert f.title == f"{NOISE_TITLE} in parts of the flight (roll)" and f.severity is Severity.WARN
    assert "For 15 s in all" in f.explanation and "ATC_RAT_RLL_P, I and D" in f.recommendation
    assert not found(asked=30.0)  # the pilot asked for it
    assert not found(spells=2) and not found(hover=0.3) and not found(turned=5.0)


def test_an_output_that_oscillates_all_flight_is_a_warning():
    # Forum logs 143061_0 and 132194_0: 6-7% of full output from sample to sample, then the ESCs cut out.
    assert _noise_titles(0.07) == [(f"{NOISE_TITLE} (roll)", Severity.WARN)]
    assert _noise_titles(0.07, hz=400.0) == [
        (f"{NOISE_TITLE} (roll)", Severity.WARN)
    ]  # same at a high logging rate


def _quadplane_noise(*, out=0.0, d=0.0, p=0.0, lift=0.5, seconds=60, **params):
    """A QuadPlane whose pitch output, D term and P term jump by the given amounts from sample to sample."""
    n = seconds * 10
    flip = [1 if i % 2 else -1 for i in range(n)]
    zero = [0.0] * n
    msgs = {
        "RATE": build_series(0.0, 10.0, ROut=zero, POut=[out * f for f in flip]),
        "PIQR": build_series(0.0, 10.0, P=zero, I=zero, D=zero),
        "PIQP": build_series(0.0, 10.0, P=[p * f for f in flip], I=zero, D=[d * f for f in flip]),
        "QTUN": build_series(0.0, 10.0, ThO=[lift] * n),
        "ARM": [{"TimeUS": 0, "ArmState": 1}],
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
        "ATT": build_series(
            0.0, 10.0, **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), zero)
        ),
    }
    log = make_flight_log(
        msgs, vehicle_kind="plane", params={"Q_ENABLE": 1.0, "Q_A_RAT_PIT_D": 0.04, **params}
    )
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith(NOISE_TITLE)]


def test_quadplane_output_noise_is_judged_on_the_lift_motors_only():
    (f,) = _quadplane_noise(out=0.1)
    assert f.title == f"{NOISE_TITLE} (pitch)" and "Q_A_RAT_PIT_P/I/D" in f.recommendation
    assert _quadplane_noise(out=0.1, lift=0.0) == []  # the wing carries it
    assert _quadplane_noise(out=0.02) == []


def test_the_rate_gains_come_down_before_the_notch_filter_is_set_up():
    # Initial tuning flight (Copter wiki): halve the gains to a quiet hover first, then the notch. Forum logs 142783_0, 130951_0.
    (f,) = _quadplane_noise(out=0.1)
    rec = f.recommendation
    assert rec.startswith("Halve Q_A_RAT_RLL_P/I/D and Q_A_RAT_PIT_P/I/D first")
    assert rec.index("until the output is quiet") < rec.index("set up the harmonic notch filter")
    (f,) = _quadplane_noise(out=0.1, INS_HNTCH_ENABLE=1.0)  # one that is on is checked, not set up
    assert "check that the harmonic notch filter" in f.recommendation and "set up" not in f.recommendation


def test_quadplane_d_term_noise_names_the_d_gain():
    # Tailsitter 81822_0: the output jumps by 5%, the D term by 9% and the P term by 1%.
    (f,) = _quadplane_noise(out=0.03, d=0.09, p=0.012)
    assert "Q_A_RAT_PIT_D (0.04) is too high" in f.explanation
    assert f.recommendation.startswith("Halve Q_A_RAT_PIT_D first.")
    assert _quadplane_noise(out=0.03, d=0.09, p=0.05) == []  # P jumps as well: not the D gain alone


def test_a_quiet_or_short_or_fixed_wing_output_is_not():
    assert _output_log(0.013) == []
    assert _output_log(0.07, seconds=15) == []
    assert _output_log(0.07, vehicle="plane") == []


def _stall_log(
    *,
    slow=7.0,
    cruise=14.0,
    bank=30.0,
    alt=40.0,
    mode=5,
    sensor=True,
    wind=0.0,
    qtun=None,
    qfield="ThO",
    params=None,
    lost_roll=110.0,
    after=0,
    turn_at=None,
):
    """60 s of level flight, 5 s at ``slow`` m/s, then the plane rolls off its target for 3 s (forum log 82892_0)."""
    fast, slow_n, lost = 600, 50, 30
    n = fast + slow_n + lost + after
    speed = [cruise] * fast + [slow] * (slow_n + lost) + [cruise] * after
    roll = [0.0] * fast + [bank] * slow_n + [lost_roll] * lost + [0.0] * after
    zero, des = [0.0] * n, [0.0] * fast + [bank] * (slow_n + lost) + [0.0] * after
    if turn_at is not None:  # a turn asked for at once, that the plane rolls into over 2 s
        des[turn_at:] = [55.0] * (n - turn_at)
        roll[turn_at:] = [min(55.0, 2.75 * i) for i in range(n - turn_at)]
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "ATT": build_series(
            0.0, 10.0, DesRoll=des, Roll=roll, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero
        ),
        "BARO": build_series(0.0, 10.0, Alt=[alt] * n),
        "GPS": build_series(0.0, 10.0, Spd=[v + wind for v in speed], GCrs=zero),
        "XKF2": build_series(0.0, 10.0, VWN=[wind] * n, VWE=zero),
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    if sensor:
        messages["ARSP"] = build_series(0.0, 10.0, Airspeed=speed)
    if qtun is not None:
        messages["QTUN"] = build_series(0.0, 10.0, **{qfield: [qtun] * n})
    return make_flight_log(
        messages,
        params={"AIRSPEED_MIN": 9.0, "ARSPD_TYPE": 1.0, "ARSPD_USE": float(sensor), **(params or {})},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def _stalls(log):
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Stalled")]


def test_a_plane_lost_below_its_minimum_airspeed_stalled():
    (f,) = _stalls(_stall_log())
    assert f.severity == Severity.CRITICAL and "ARSP.Airspeed" in f.explanation
    assert f.evidence.samples["airspeed_mps"] == 7.0
    assert f.evidence.samples["slowest_for_bank_mps"] == 9.7  # 9 / sqrt(cos 30)


def test_the_stall_speed_grows_with_the_bank():
    assert _stalls(_stall_log(slow=11.0, bank=55.0))  # 9 / sqrt(cos 55) = 11.9
    assert not _stalls(_stall_log(slow=11.0, bank=10.0))
    # With AIRSPEED_STALL set, that is what the load factor raises: 7 / sqrt(cos 55) = 9.2.
    assert not _stalls(_stall_log(slow=11.0, bank=55.0, params={"AIRSPEED_STALL": 7.0}))
    assert _stalls(_stall_log(slow=9.1, bank=55.0, params={"AIRSPEED_STALL": 7.0}))


def test_without_a_sensor_the_stall_is_judged_on_gps_speed_less_wind():
    (f,) = _stalls(_stall_log(sensor=False, wind=6.0))  # 13 m/s over the ground, 7 through the air
    assert f.evidence.samples["airspeed_mps"] == 7.0 and "XKF2" in f.explanation
    assert not _stalls(_stall_log(sensor=False, slow=12.0, wind=-6.0))  # slow over the ground only


def test_slow_flight_that_is_not_a_stall():
    assert not _stalls(_stall_log(slow=14.0))  # lost at cruise speed: something else
    assert not _stalls(_stall_log(alt=2.0))  # the flare
    assert not _stalls(_stall_log(mode=18))  # QHOVER
    for field in ("ThO", "ThrOut"):  # ThrOut before 4.0
        assert not _stalls(_stall_log(mode=10, qtun=0.5, qfield=field))  # a VTOL phase of AUTO
    assert not _stalls(_stall_log(cruise=8.0))  # AIRSPEED_MIN does not describe this plane (107732_0)
    assert not _stalls(_stall_log(params={"AIRSPEED_MIN": 0.0}))


def _slow_corner_copter(turn, peak=1800.0, opposite=1150.0):
    log = _corner_copter(opposite=opposite)
    rate, out = log.get("RATE"), log.get("RCOU")
    for i, speed in enumerate(turn):
        rate[50 + i]["R"] = speed
        out[50 + i]["C1"] = peak
    return make_flight_log(
        {m: log.get(m) for m in ("ATT", "EV", "CTUN")} | {"RATE": rate, "RCOU": out},
        params={"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0},
        vehicle_kind="copter",
    )


def test_a_dead_motor_below_full_output_with_the_opposite_one_at_minimum_is_named():
    # Forum log 128352_0: the mixer lowers the opposite motor first, so the dead one stood at 80%.
    turn = [90.0, 150.0, 200.0, 250.0, 300.0, 350.0]
    f = AttitudeTrackingCheck().run(_slow_corner_copter(turn))
    assert f[0].title.endswith("as motor 1 lost thrust") and "up to 80% output" in f[0].explanation
    # Neither end of the range reached: a strong correction only.
    assert "motor" not in AttitudeTrackingCheck().run(_slow_corner_copter(turn, opposite=1250.0))[0].title


def test_a_turn_that_the_correction_slowed_is_not_a_dead_motor():
    # Forum log 88482_0: 257 deg/s, 85, then 277 and on.
    f = AttitudeTrackingCheck().run(_slow_corner_copter([257.0, 85.0, 277.0, 298.0, 354.0, 360.0]))
    assert "motor" not in f[0].title


def test_a_wing_drop_at_the_slowest_speed_of_the_flight_is_a_stall_above_airspeed_min():
    # Forum log 103274_1: AIRSPEED_MIN 9 on a plane that stalled at 14 m/s in a 40 deg turn.
    (f,) = _stalls(_stall_log(slow=13.0, cruise=19.0, bank=40.0, lost_roll=-120.0))
    assert f.severity == Severity.CRITICAL
    assert "set below the speed this wing stalls at" in f.explanation and "AIRSPEED_MIN" in f.recommendation
    assert not _stalls(
        _stall_log(slow=13.0, cruise=19.0, bank=40.0, lost_roll=110.0)
    )  # rolled on into the turn
    assert not _stalls(_stall_log(slow=17.0, cruise=19.0, bank=20.0, lost_roll=-120.0))  # at a usual speed


def test_a_loss_the_plane_flew_out_of_is_dated_as_recovered():
    check = AttitudeTrackingCheck()
    assert check.recovered_at(_stall_log(after=200)) == pytest.approx(68.0, abs=0.2)
    assert check.recovered_at(_stall_log(after=50)) is None  # the flight ended 5 s later
    assert check.recovered_at(_stall_log()) is None
    assert check.recovered_at(_stall_log(after=200, alt=2.0)) is None  # it was down


def test_a_plane_that_flew_on_for_a_minute_did_not_come_down_from_the_loss():
    # Forum log 99973_0: it hit a hillside in its landing, 154 s after the loss.
    check = AttitudeTrackingCheck()
    long = _stall_log(after=900)
    assert check.flew_on_for(long, None) == pytest.approx((68.0, 89.9), abs=0.2)
    assert check.flew_on_for(long, 140.0) == pytest.approx((68.0, 72.0), abs=0.2)
    assert check.flew_on_for(long, 100.0) is None  # it hit something 32 s later
    assert check.flew_on_for(_stall_log(after=300), None) is None
    assert check.flew_on_for(_stall_log(after=900, alt=2.0), None) is None
    long.get("MODE").append({"TimeUS": 68_000_000, "timestamp": 68.0, "ModeNum": 0})
    assert check.flew_on_for(long, None) is None  # the pilot had to take over in MANUAL (137589_0)


def test_a_lag_behind_a_turn_reversal_is_not_the_last_loss():
    # Forum log 89891_0: the turns of its RTL, minutes after the loss, hid that it had flown on.
    check, turn = AttitudeTrackingCheck(), 1500  # 150 s
    log = _stall_log(after=900, turn_at=turn)
    assert "Attitude lagged a step in the demand (roll)" in {
        f.title for f in check.run(_stall_log(slow=14.0, bank=0.0, lost_roll=0.0, after=900, turn_at=turn))
    }
    assert check.flew_on_for(log, None) == pytest.approx((68.0, 89.9), abs=0.2)


def _vtol_swing(peaks, *, lag_s=0.3, mode=19, half_s=0.8, **params):
    """Pitch error swinging through ``peaks`` to alternating sides; the turn acceleration trails POut by ``lag_s``."""
    step, w = 0.02, np.pi / half_s
    t = np.arange(0.0, len(peaks) * half_s, step)
    size = np.array(peaks)[np.minimum((t / half_s).astype(int), len(peaks) - 1)]
    pitch = size * np.sin(w * t)
    out = 0.5 * np.sin(w * (t + lag_s))
    rate = -np.cos(w * t)  # acceleration is sin(w t)
    n = t.size
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 50.0, isFlying=[1] * n),
        "ATT": build_series(
            0.0, 50.0, DesRoll=[0.0] * n, Roll=[0.0] * n, DesPitch=[0.0] * n, Pitch=pitch.tolist()
        ),
        "RATE": build_series(0.0, 50.0, R=[0.0] * n, ROut=[0.0] * n, P=rate.tolist(), POut=out.tolist()),
    }
    log = make_flight_log(messages, params={"Q_ENABLE": 1.0, **params}, vehicle_kind="plane")
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Growing")]


def test_a_growing_swing_on_the_lift_motors_is_a_loss_of_control():
    (f,) = _vtol_swing([16, 22, 41, 43, 55])  # forum log 140099_0
    assert f.severity == Severity.CRITICAL
    assert f.title == "Growing pitch oscillation on the lift motors: slow motors or ESCs (0.3 s late)"
    assert f.evidence.samples["swings"] == 5 and f.evidence.samples["peak_deg"] >= 54
    (quick,) = _vtol_swing([16, 22, 41, 43, 55], lag_s=0.06)
    assert quick.title == "Growing pitch oscillation on the lift motors" and "Halve" in quick.recommendation


def test_swings_that_do_not_grow_or_are_not_on_the_lift_motors_are_not_a_growing_oscillation():
    assert not _vtol_swing([25, 22, 30, 17])  # settles (136161_0)
    assert not _vtol_swing([97, 30, 63, 30, 173])  # a tumble after the loss (144100_0)
    assert not _vtol_swing([16, 40, 50])
    assert not _vtol_swing([16, 22, 41, 43, 55], mode=5)
    assert not _vtol_swing([16, 22, 41, 43, 55], Q_ENABLE=0.0)


def test_turn_rate_that_swings_up_into_the_loss_is_a_growing_oscillation():
    """Forum log 138573_0: thrown over on the line between two opposite motors before the angle had swung four times."""

    def found(*peaks, mode=19, asked=0.0):
        half = 20  # samples at 50 Hz, 0.4 s
        turn = np.zeros(200)
        for k, peak in enumerate(peaks):
            turn[100 + k * half : 100 + (k + 1) * half] = (
                (-1) ** k * peak * np.sin(np.pi * np.arange(half) / half)
            )
        angle = np.cumsum(turn) / 50 * math.sqrt(0.5)
        still = [0.0] * 200
        messages = {
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 50.0, isFlying=[1] * 200),
            "ATT": build_series(
                0.0, 50.0, DesRoll=asked * angle, Roll=angle, DesPitch=-asked * angle, Pitch=-angle
            ),
            "RATE": build_series(
                0.0,
                50.0,
                R=turn * math.sqrt(0.5),
                ROut=still,
                P=-turn * math.sqrt(0.5),
                POut=still,
            ),
        }
        log = make_flight_log(messages, params={"Q_ENABLE": 1.0}, vehicle_kind="plane")
        return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Growing")]

    (f,) = found(37, 65, 131, 400)
    assert f.title == "Growing diagonal oscillation on the lift motors" and f.severity == Severity.CRITICAL
    assert f.evidence.time_start_s == pytest.approx(2.2, abs=0.05) and f.evidence.samples["swings"] >= 3
    assert not found(0, 38, 500)  # one swing the other way, then the fall: a motor (84979_6)
    assert not found(60, 65, 70, 500)  # it does not grow
    assert not found(37, 65, 131, 400, mode=5)
    # Forum log 8805_0: the pilot threw the stick from end to end, and the target went across with it.
    assert found(37, 65, 131, 900, asked=0.35) and not found(37, 65, 131, 900, asked=0.6)


def test_a_quadplane_standing_on_the_ground_does_not_fail_to_track():
    # Forum log 140119_0: 25 deg of pitch demand at a quarter of the lift throttle, never off the ground.
    def losses(pitch, speed=0.05, mode=17):
        n = 250
        messages = {
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 50.0, isFlying=[1] * n),
            "GPS": build_series(0.0, 50.0, Spd=[speed] * n),
            "ATT": build_series(
                0.0, 50.0, DesRoll=[0.0] * n, Roll=[0.0] * n, DesPitch=[-30.0] * n, Pitch=pitch
            ),
        }
        log = make_flight_log(messages, params={"Q_ENABLE": 1.0}, vehicle_kind="plane")
        return [f for f in AttitudeTrackingCheck().run(log) if f.severity == Severity.CRITICAL]

    assert not losses([1.0] * 250)
    assert losses([1.0] * 250, speed=6.0)
    assert losses([1.0] * 250, mode=5)
    assert losses([float(i % 50) / 5 for i in range(250)])  # it moves, so it is in the air


def test_a_tailsitter_that_stands_up_from_its_belly_does_not_fail_to_track():
    # Forum log 87408_0: its VTOL attitude reads -86 deg of pitch at rest and swings to 0 as the motors stand it up.
    def losses(height, frame=10.0, pitch=None):
        n = 250
        pitch = pitch or [-86.0] * 100 + [-86.0 + 0.9 * i for i in range(96)] + [0.0] * 54
        messages = {
            "MODE": [{"TimeUS": 0, "ModeNum": 17}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 50.0, isFlying=[1] * n),
            "GPS": build_series(0.0, 50.0, Spd=[0.05] * n),
            "BARO": build_series(0.0, 50.0, Alt=[height * i / n for i in range(n)]),
            "ATT": build_series(
                0.0, 50.0, DesRoll=[0.0] * n, Roll=[0.0] * n, DesPitch=[0.0] * n, Pitch=pitch
            ),
        }
        params = {"Q_ENABLE": 1.0, "Q_FRAME_CLASS": frame}
        log = make_flight_log(messages, params=params, vehicle_kind="plane")
        return [f for f in AttitudeTrackingCheck().run(log) if f.severity == Severity.CRITICAL]

    assert not losses(1.0)
    assert losses(20.0)  # it is in the air: that is a real loss
    assert losses(1.0, frame=1.0)  # a level QuadPlane that turns through 86 deg has tipped over
    # Armed upright, it falls on its nose right at takeoff.
    assert losses(1.0, pitch=[0.0] * 50 + [-0.9 * i for i in range(96)] + [-70.0 - i % 9 for i in range(104)])


def test_roll_demand_jumps_inside_the_loiter_circle_are_the_l1_controller():
    # Forum log 143791_0: WP_LOITER_RAD 300, Loiter entered from near the centre.
    def found(blips, *, cross=-200.0, mode=12, width=4):
        n = 750
        des = [0.0] * n
        for at, deg in blips:
            i = int(at * 25)
            des[i : i + width] = [deg] * width
        messages = {
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 25.0, isFlying=[1] * n),
            "NTUN": build_series(0.0, 25.0, XT=[cross] * n),
            "ATT": build_series(0.0, 25.0, DesRoll=des, Roll=[0.0] * n, DesPitch=[0.0] * n, Pitch=[0.0] * n),
        }
        run = AttitudeTrackingCheck().run(make_flight_log(messages, vehicle_kind="plane"))
        return [f for f in run if f.title.startswith("Roll demand jumped")]

    (f,) = found([(2.0, -45.0), (14.0, -45.0), (25.0, -28.0)])
    assert f.severity == Severity.WARN and "hard left and back 3 times" in f.title
    assert not found([(2.0, -45.0)])
    assert not found([(2.0, -45.0), (14.0, 45.0)])
    assert not found([(2.0, -45.0), (14.0, -45.0)], cross=30.0)  # outside the circle
    assert not found([(2.0, -45.0), (14.0, -45.0)], mode=5)  # the pilot's stick
    assert not found([(2.0, -45.0), (14.0, -45.0)], width=50)  # a turn


def _rolled_over(roll_deg, *, mode=17, params=None, held_s=1.0, up_m=30.0, **more):
    """5 s level, then a roll to ``roll_deg`` with the demand copying it, as after a switch into a VTOL mode."""
    roll = [0.0] * 50 + [roll_deg] * int(held_s * 10) + [0.0] * 30
    zeros = [0.0] * len(roll)
    att = build_series(
        0.0, 10.0, DesRoll=roll, Roll=roll, DesPitch=zeros, Pitch=zeros, DesYaw=zeros, Yaw=zeros
    )
    return make_flight_log(
        {
            "ATT": att,
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 5 + [up_m] * (len(roll) - 5)),
            **more,
        },
        params=params or {},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def test_plane_rolled_over_is_critical_even_when_the_demand_followed_it():
    # 65883_0: a QuadPlane pitched up in the transition and rolled to 154 deg as the pilot switched to QSTABILIZE.
    f = AttitudeTrackingCheck().run(_rolled_over(150.0))
    assert [(x.severity, x.title) for x in f] == [(Severity.CRITICAL, "Rolled over in flight")]
    assert f[0].evidence.samples["peak_bank_deg"] == 150
    assert f[0].evidence.time_start_s == pytest.approx(4.9)
    assert "(ROLL_LIMIT_DEG, Q_ANGLE_MAX)" in f[0].explanation
    old = AttitudeTrackingCheck().run(_rolled_over(150.0, params={"LIM_ROLL_CD": 4500.0}))
    assert "(LIM_ROLL_CD, Q_ANGLE_MAX)" in old[0].explanation


def test_plane_that_rolls_over_at_takeoff_height_and_falls_on_is_in_the_air():
    # Launched from a hill: back at the height of the hilltop, 60 m over the valley.
    def alt(low):
        return build_series(0.0, 10.0, Alt=[0.0] * 5 + [30.0] * 40 + [0.5] * 10 + [low] * 35)

    assert len(AttitudeTrackingCheck().run(_rolled_over(150.0, BARO=alt(-30.0)))) == 1
    assert AttitudeTrackingCheck().run(_rolled_over(150.0, BARO=alt(0.0))) == []


def test_plane_bank_inside_the_limits_or_a_glitch_is_not_rolled_over():
    assert AttitudeTrackingCheck().run(_rolled_over(80.0)) == []
    assert AttitudeTrackingCheck().run(_rolled_over(150.0, held_s=0.1)) == []


@pytest.mark.parametrize(
    ("mode", "params"),
    [
        (0, {}),
        (4, {}),
        (23, {}),
        (17, {"Q_TAILSIT_ENABLE": 1.0}),
        (17, {"Q_FRAME_CLASS": 10.0}),
        (5, {"RC7_OPTION": 43.0}),
    ],
)
def test_plane_rolling_on_purpose_is_not_rolled_over(mode, params):
    assert AttitudeTrackingCheck().run(_rolled_over(150.0, mode=mode, params=params)) == []


def test_plane_upside_down_on_the_ground_or_by_command_is_not_rolled_over():
    def titles(**kw):
        return [f.title for f in AttitudeTrackingCheck().run(_rolled_over(150.0, **kw))]

    assert titles(up_m=1.0) == [] and titles(EV=[]) == []
    assert titles(mode=10) == ["Rolled over in flight"]
    assert titles(mode=10, params={"SCR_ENABLE": 1.0}) == [
        "Rolled over in flight"
    ]  # no script in the mission
    for command in (210, 42702):
        assert titles(mode=10, CMD=[{"TimeUS": 0, "CId": command}]) == []
    assert titles(params={"TRIK_ENABLE": 1.0}) == []
    fast = build_series(0.0, 10.0, Spd=[15.0] * 90)
    landed = build_series(
        0.0, 10.0, Alt=[0.0] * 5 + [30.0] * 20 + [30.0 - 1.5 * k for k in range(20)] + [0.2] * 45
    )
    assert titles(BARO=landed, GPS=fast) == []  # it turned over on the runway half a second after touchdown
    assert titles(up_m=-10.0, GPS=fast) == ["Rolled over in flight"]  # over a valley
    back = build_series(0.0, 10.0, C7=[1900.0] * 51 + [1000.0] * 39)  # it turns back after the switch
    assert titles(mode=5, params={"RC7_OPTION": 43.0}, RCIN=back) == []
    turned = {"RC7_OPTION": 43.0, "RC7_REVERSED": 1.0, "RC_OPTIONS": 160.0}
    assert titles(mode=5, params=turned, RCIN=build_series(0.0, 10.0, C7=[1000.0] * 90)) == []
    for name, value in (("RC7_OPTION", 43.0), ("INVERTEDFLT_CH", 7.0)):
        for pwm, expected in ((1000.0, ["Rolled over in flight"]), (1900.0, [])):
            rcin = build_series(0.0, 10.0, C7=[pwm] * 90)
            assert titles(mode=5, params={name: value}, RCIN=rcin) == expected


def _spike(peak, mode=0, asked=0.0):
    n = 50
    zero = [0.0] * n
    roll = [0.0] * 20 + [peak] * 3 + [0.0] * 27
    want = [0.0] * 15 + [asked] * 5 + [0.0] * 30
    att = build_series(0.0, 10.0, DesRoll=want, Roll=roll, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero)
    log = make_flight_log({"ATT": att, "MODE": [{"TimeUS": 0, "ModeNum": mode}]}, vehicle_kind="copter")
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Brief")]


@pytest.mark.parametrize(
    ("east_m", "mode", "listed_s", "over"),
    [(0.3, 3, 1.0, True), (30.0, 3, 1.0, False), (0.3, 5, 1.0, False), (0.3, 3, None, False)],
)
def test_a_heading_lost_over_the_region_of_interest_says_so(east_m, mode, listed_s, over):
    # Forum log 133473_0: 0.3 m from the point the bearing to it, and with it the heading target, turned by 200 deg in a second.
    n = 50
    msgs = {
        "EV": [{"TimeUS": 500_000, "Id": 10}],
        "ATT": _copter(n, Yaw=[0.0] * 10 + [60.0] * 30 + [0.0] * 10).get("ATT"),
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        # The list logged at the start does not say that the item ran.
        "CMD": [{"TimeUS": int((listed_s or 0.1) * 1e6), "CId": 201, "Lat": 45.0, "Lng": 12.0}],
        "GPS": build_series(0.0, 10.0, Lat=[45.0] * n, Lng=[12.0 + east_m / 78715.0] * n),
    }
    log = make_flight_log(msgs, vehicle_kind="copter")
    (f,) = [f for f in AttitudeTrackingCheck().run(log) if f.title == "Heading not held (yaw)"]
    assert ("region of interest" in f.explanation) == over == ("does not pass over it" in f.recommendation)


def test_a_spike_past_a_quarter_turn_is_not_called_a_gust():
    (small,), (large,) = _spike(35.0, asked=14.0), _spike(170.0)  # 142491_0: 170 deg at the crash
    assert "usually a gust" in small.explanation and "gust" in small.recommendation
    assert "usually a gust" not in large.explanation and "gust" not in large.recommendation


def test_a_spike_without_a_moving_target_is_no_input():
    # Forum log 64179_0: 39 deg of pitch on lift-off with the stick in the middle.
    (f,) = _spike(39.0)
    assert "moved by only 0 deg" in f.explanation and "aggressive input" not in f.explanation


@pytest.mark.parametrize(("p", "out", "short"), [(0.05, 0.12, True), (0.05, 0.5, False), (0.18, 0.12, False)])
def test_a_heading_lost_with_a_yaw_controller_that_hardly_asks_is_not_the_mixers(p, out, short):
    # Forum log 17089_0: 90 deg/s short of its target with 15% of the output, on a yaw P of 0.05.
    n = 50
    log = make_flight_log(
        {
            "ATT": _copter(n, Yaw=[0.0] * 10 + [60.0] * 30 + [0.0] * 10).get("ATT"),
            "RATE": build_series(0.0, 10.0, YOut=[out] * n),
        },
        params={"ATC_RAT_YAW_P": p, "MOT_YAW_HEADROOM": 200},
        vehicle_kind="copter",
    )
    (f,) = [f for f in AttitudeTrackingCheck().run(log) if f.title == "Heading not held (yaw)"]
    assert ("asked for too little" in f.explanation) == short == ("raise ATC_RAT_YAW_P" in f.recommendation)


@pytest.mark.parametrize(
    ("params", "back", "lost"),
    [
        ({"Q_TAILSIT_MOTMX": 15.0}, 15, False),
        ({"Q_TAILSIT_ENABLE": 1.0}, 15, False),
        ({"Q_TAILSIT_ENABLE": 1.0}, 90, True),  # it never stood up
        ({}, 15, True),
    ],
)
def test_a_tailsitter_that_stands_up_has_not_lost_its_attitude(params, back, lost):
    # Forum log 45514_20: 76 deg off its target for 1.1 s after the switch from FBWA to QHOVER, all of it the turn onto the tail.
    n = 200
    zero = [0.0] * n
    pitch = [0.0] * 50 + [-80.0] * back + [0.0] * (150 - back)
    log = make_flight_log(
        {
            "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=zero, Pitch=pitch),
            "MODE": [{"TimeUS": 0, "ModeNum": 5}, {"TimeUS": 5_000_000, "ModeNum": 18}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
        },
        params={"Q_ENABLE": 1.0, "Q_FRAME_CLASS": 1.0} | params,
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    found = [f for f in AttitudeTrackingCheck().run(log) if f.severity == Severity.CRITICAL]
    assert bool(found) == lost


def test_a_spike_in_acro_is_a_flip_and_not_a_crash():
    # Forum log 30493_0: a helicopter looping in ACRO; near the vertical the roll angle jumps.
    (f,) = _spike(170.0, mode=1)
    assert "ACRO or FLIP" in f.explanation and "as in a tumble or a crash" not in f.explanation
    (f,) = _spike(170.0, mode=2)
    assert "as in a tumble or a crash" in f.explanation


def test_the_roll_error_is_wrapped():
    n = 100
    zero = [0.0] * n
    att = build_series(0.0, 10.0, DesRoll=[178.0] * n, Roll=[-178.0] * n, DesPitch=zero, Pitch=zero)
    acro = [{"TimeUS": 0, "ModeNum": 4}]  # inverted on purpose, so only the tracking counts
    log = make_flight_log({"ATT": att, "MODE": acro}, vehicle_type="ArduPlane", vehicle_kind="plane")
    assert AttitudeTrackingCheck().run(log) == []


def test_the_stall_advice_names_the_parameters_this_firmware_has():
    log = _stall_log()
    log.params["ARSPD_FBW_MIN"] = log.params.pop("AIRSPEED_MIN")
    log.params.update(LIM_ROLL_CD=4500.0, LIM_PITCH_MAX=2000.0)
    (old,), (new,) = _stalls(log), _stalls(_stall_log())
    text = old.explanation + old.recommendation
    assert "ARSPD_FBW_MIN 9" in text and "LIM_ROLL_CD, LIM_PITCH_MAX" in text
    assert not any(n in text for n in ("AIRSPEED_MIN", "ROLL_LIMIT_DEG", "PTCH_LIM_MAX_DEG"))
    assert "AIRSPEED_MIN 9" in new.explanation and "ROLL_LIMIT_DEG, PTCH_LIM_MAX_DEG" in new.recommendation


def test_a_loss_a_setting_explains_advises_on_the_setting():
    from ardupilot_mcp.checks.attitude import (
        AIRFRAME_ADVICE,
        AIRFRAME_ADVICE_BY_KIND,
        advise_on_named_setting,
    )
    from ardupilot_mcp.checks.util import make_finding

    def loss(*causes, cause_check="param_audit", advice=AIRFRAME_ADVICE):
        f = make_finding(
            "attitude",
            Severity.CRITICAL,
            "Attitude tracking failure (roll)",
            "",
            recommendation=advice,
        )
        f.explained_by = list(causes)
        others = [make_finding(cause_check, Severity.CRITICAL, c, "") for c in causes]
        return advise_on_named_setting([f, *others])[0].recommendation

    assert "airframe" not in loss("Reversed rudder") and "'Reversed rudder'" in loss("Reversed rudder")
    assert loss("Motor 3 failed", cause_check="thrust_loss") == AIRFRAME_ADVICE
    # Forum log 114913_0, a QuadPlane: the advice for a plane names no motor.
    plane = loss("Motor 3 failed", cause_check="thrust_loss", advice=AIRFRAME_ADVICE_BY_KIND["plane"])
    assert "'Motor 3 failed'" in plane and "control surfaces" not in plane
    assert "'Stalled'" in loss("Stalled", cause_check="limits")
    assert loss("Attitude tracking failure (pitch)", cause_check="attitude") == AIRFRAME_ADVICE
    assert loss() == AIRFRAME_ADVICE


def test_a_throttle_output_that_oscillates_while_holding_altitude_is_a_warning():
    def found(jump, mode=2, seconds=40, gain=0.5, steady=True, name="PSC_ACCZ_"):
        n = seconds * 10
        sign = [(-1) ** i for i in range(n)] if steady else np.random.default_rng(1).choice([-1, 1], n)
        flat = dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * n)
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[0.13 + jump * int(x) for x in sign]),
            "ATT": build_series(0.0, 10.0, **flat),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={f"{name}P": gain, f"{name}I": 2 * gain}, vehicle_kind="copter")
        return [f for f in AttitudeTrackingCheck().run(log) if f.title == THROTTLE_NOISE_TITLE]

    # Forum log 113149_0: 0.096 on a quad that hovers at 0.13 with the default vertical gains.
    (f,) = found(0.07)
    assert f.severity == Severity.WARN and "PSC_ACCZ_P 0.5" in f.explanation
    assert "here 0.13 and 0.26" in f.recommendation
    (f,) = found(0.07, gain=0.1)  # no advice to raise gains that are already lower
    assert "Halve PSC_ACCZ_P and PSC_ACCZ_I" in f.recommendation and "0.13" not in f.recommendation
    (f,) = found(0.07, name="THR_ACCEL_")  # Copter 3.2, forum log 17266_0
    assert "THR_ACCEL_P 0.5" in f.explanation and "PSC_" not in f.explanation + f.recommendation
    assert "sets THR_ACCEL_P from the hover throttle" in f.recommendation
    # thrust follows the throttle: 0.25 g is the limit, at this hover 0.033; less than that only as one steady tone
    assert found(0.03) and found(0.05, steady=False) and not found(0.02, steady=False)
    assert found(0.03, seconds=15) == []  # a short spell takes half of every jump at 0.5 g
    assert found(0.07, mode=0) == []  # Stabilize: the pilot's own throttle


def test_a_small_steady_throttle_oscillation_is_a_warning():
    def found(size, hz=3.5, mode=2, seconds=40, on=1e9, noise=0.0):
        rng = np.random.default_rng(1)
        wave = [size * math.sin(2 * math.pi * hz * i / 10) * (i / 10 < on) for i in range(seconds * 10)]
        out = [0.21 + w + noise * float(rng.standard_normal()) for w in wave]
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=out),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"PSC_ACCZ_P": 0.5, "PSC_ACCZ_I": 1.0}, vehicle_kind="copter")
        return _throttle_noise_finding(log, "attitude")

    # Forum log 85103_0: 3.5 Hz at 1.5% of full output (rms) on a 21% hover, cured by the vertical gains.
    f = found(0.02)
    assert (
        f.severity == Severity.WARN
        and "swung steadily at 3.5 Hz or faster (logged 10 times a second" in f.explanation
    )
    assert f.evidence.samples["throttle_osc_hz"] == pytest.approx(3.5, abs=0.1)
    assert "here 0.21 and 0.42" in f.recommendation
    assert found(0.01) is None  # 0.03 g
    assert found(0.02, hz=1.2) is None  # the altitude loops and the pilot move the throttle this slowly
    assert found(0.02, on=10.0) is None  # two windows only
    assert found(0.0, noise=0.014) is None  # as large, without one frequency
    assert found(0.02, mode=0) is None  # Stabilize


def _tone_log(
    *,
    kind="heli",
    hz=4.0,
    size=20.0,
    asked=0.0,
    out=0.05,
    seconds=40,
    on=(0.0, 1e9),
    p=0.2,
    d=1.0,
    params=None,
    **more,
):
    """A flight at 10 Hz of logging whose roll rate swings at ``hz`` between the times ``on``, with a still target."""
    n = seconds * 10
    wave = [math.sin(2 * math.pi * hz * i / 10 + 0.3) if on[0] <= i / 10 < on[1] else 0.0 for i in range(n)]
    zero = [0.0] * n
    msgs = {
        "RATE": build_series(
            0.0,
            10.0,
            RDes=[asked * w for w in wave],
            R=[size * w for w in wave],
            ROut=[out * w for w in wave],
            POut=zero,
        ),
        "PIDR": build_series(0.0, 10.0, P=[p * out * w for w in wave], I=zero, D=[d * out * w for w in wave]),
        "ATT": build_series(
            0.0, 10.0, **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), zero)
        ),
        "EV": [{"TimeUS": 0, "Id": 10}],
        **more,
    }
    log = make_flight_log(msgs, vehicle_kind=kind, params=params or {"ATC_RAT_RLL_D": 0.001})
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Uncommanded")]


def test_a_rate_loop_that_oscillates_by_itself_names_the_gain():
    # Helicopter 143932_0: 16 deg/s of roll at 4.7 Hz through the flight, the D term six times the P term.
    (f,) = _tone_log()
    assert f.title == "Uncommanded roll oscillation" and f.severity == Severity.WARN
    assert "ATC_RAT_RLL_D (0.001) is the first gain to lower" in f.explanation
    # Forum log 134167_1: the term that makes the output leads the advice; without one all three come down together.
    assert f.recommendation.startswith(
        "Halve ATC_RAT_RLL_D (0.001) first; if it still oscillates, halve ATC_RAT_RLL_P and ATC_RAT_RLL_I too; "
    )
    assert _tone_log(p=0.9, d=1.0)[0].recommendation.startswith("Halve ATC_RAT_RLL_P, ATC_RAT_RLL_I and ")
    assert "or faster" in f.explanation  # logged at 10 Hz: the true frequency may be higher
    assert "ATC_RAT_RLL_P" in _tone_log(p=0.9, d=1.0)[0].recommendation  # no term leads
    assert _tone_log(SIDD=build_series(0.0, 10.0, Targ=[0.0] * 400)) == []  # system identification
    assert _tone_log(kind="copter", MODE=[{"TimeUS": 0, "ModeNum": 25}]) == []
    # Forum log 95759_1: a strong X8 answers 1.5% of full output (rms) with 7 deg/s of roll.
    assert _tone_log(kind="copter", size=9.0, out=0.021) and not _tone_log(kind="copter", size=9.0, out=0.012)


def test_a_short_swing_of_roll_and_pitch_at_one_frequency():
    # Forum logs 144691_1 and 54349_0: 2.4 Hz on both axes for a few seconds, too short for the rate loop's own rule.
    def found(roll=2.0, pitch=2.0, hz=2.4, pitch_hz=2.4, asked=0.0, on=(20.0, 26.0), kind="copter"):
        t = [i / 10 for i in range(400)]

        def swing(size, f):
            return [size * math.sin(2 * math.pi * f * x) if on[0] <= x < on[1] else 0.0 for x in t]

        r, p, still = swing(roll, hz), swing(pitch, pitch_hz), [0.0] * 400
        att = build_series(
            0.0,
            10.0,
            DesRoll=[asked * x for x in r],
            Roll=r,
            DesPitch=still,
            Pitch=p,
            DesYaw=still,
            Yaw=still,
        )
        rate = build_series(0.0, 10.0, RDes=still, R=still, ROut=still, PDes=still, P=still, POut=still)
        return _tone_log(kind=kind, ATT=att, RATE=rate, PIDR=[])

    (f,) = found()
    assert f.title == "Uncommanded roll and pitch oscillation" and f.severity == Severity.WARN
    assert "about 2.4 times a second" in f.explanation and 18 <= (f.evidence.time_start_s or 0) <= 22
    assert found(kind="heli") and not found(kind="plane")  # a wing's gusts excite its own slow swing
    assert found(pitch=0.0) == [] and found(roll=0.3) == []  # one axis alone; too small
    assert found(pitch_hz=3.6) == []  # two frequencies: not one loop or part
    assert found(asked=0.5) == []  # the target moved with it
    assert found(on=(20.0, 20.5)) == []  # one bump


def _heli_jumps(axis, jump, *, asked=0.0, kind="heli", seconds=60, **params):
    """A helicopter whose ``axis`` rate is noise of ``jump`` deg/s rms at 10 Hz, with ``asked`` of it in the target."""
    n = seconds * 10
    rate = {a: [0.0] * n for a in "RPY"} | {axis: list(np.random.default_rng(1).normal(0.0, jump, n))}
    rate |= {f"{a}Des": [asked * v for v in rate[a]] for a in "RPY"} | {f"{a}Out": [0.0] * n for a in "RPY"}
    return _tone_log(kind=kind, seconds=seconds, params=params, RATE=build_series(0.0, 10.0, **rate), PIDR=[])


def test_a_helicopters_rate_that_jumps_through_the_flight():
    # Forum log 126741_0: the tail shook by 55 deg/s from one record to the next, its target by 13.
    (f,) = _heli_jumps("Y", 55.0)
    assert f.title == "Uncommanded yaw oscillation" and f.severity == Severity.WARN
    assert "tail servo" in f.recommendation and f.evidence.samples["yaw_rate_jump_dps"] > 45
    (f,) = _heli_jumps("R", 55.0)
    assert f.title == "Uncommanded roll oscillation" and "blade tracking" in f.recommendation
    old = {f"RATE_YAW_{g}": 0.5 for g in "PID"}  # their names up to Copter 3.3
    (f,) = _heli_jumps("Y", 55.0, **old)
    assert "RATE_YAW_P 0.5" in f.explanation and f.recommendation.startswith("Halve RATE_YAW_P, RATE_YAW_I")
    assert _heli_jumps("Y", 25.0) == []
    assert _heli_jumps("Y", 55.0, asked=0.5) == []  # the pilot or the heading loop asked for it
    assert _heli_jumps("Y", 55.0, kind="copter") == []  # NOISE_* judges a copter by its output
    assert _heli_jumps("Y", 55.0, seconds=8) == []


def _sway_log(hz=1.0, size=2.0, asked=0.0, until=40.0, mode=10, kind="plane", field="Roll", **params):
    """A plane in AUTO for 60 s whose angle swings around its target until ``until``."""
    n = 60 * 25
    wave = [size * math.sin(2 * math.pi * hz * i / 25) if i / 25 < until else 0.0 for i in range(n)]
    angles = dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * n)
    angles |= {field: wave, f"Des{field}": [asked * w for w in wave]}
    msgs = {
        "ATT": build_series(0.0, 25.0, **angles),
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "ARM": [{"TimeUS": 0, "ArmState": 1}],
        "STAT": build_series(0.0, 10.0, isFlying=[1] * 600),
    }
    log = make_flight_log(msgs, vehicle_kind=kind, vehicle_type="ArduPlane", params=params)
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Uncommanded")]


def test_a_plane_that_swings_around_a_still_target_for_most_of_the_flight():
    # Forum log 140393_0: roll swings once a second by 1.3 deg rms in 61% of the flight; the rate target swings along.
    (f,) = _sway_log(RLL_RATE_P=0.1, RLL2SRV_TCONST=0.5)
    assert f.title == "Uncommanded roll oscillation" and f.severity == Severity.WARN
    assert (
        "RLL_RATE_P 0.1, RLL2SRV_TCONST 0.5" in f.explanation and "raise RLL2SRV_TCONST" in f.recommendation
    )
    assert 0.5 < f.evidence.samples["roll_osc_flight_share"] < 0.75
    assert _sway_log(field="Pitch", PTCH2SRV_P=1.0)[0].recommendation.count("PTCH2SRV_P")  # up to Plane 4.0
    assert _sway_log(until=25.0) == []  # gusts or turns: less than half of the flight
    assert _sway_log(size=0.8) == [] and _sway_log(hz=0.6) == []
    assert _sway_log(asked=0.7) == []  # the navigation asked for it
    assert (
        _sway_log(mode=0) == [] and _sway_log(mode=8) == []
    )  # MANUAL has no target; AUTOTUNE shakes on purpose


def test_a_yaw_oscillation_needs_more_output_than_a_roll_oscillation():
    # Forum logs 135787_0 and 80581_0 swing in yaw on 1 to 2% of full output, both with another fault.
    def found(out):
        wave = [math.sin(2 * math.pi * 4.0 * i / 10 + 0.3) for i in range(400)]
        yaw = build_series(
            0.0, 10.0, YDes=[0.0] * 400, Y=[20.0 * w for w in wave], YOut=[out * w for w in wave]
        )
        return [f.title for f in _tone_log(size=0.0, RATE=yaw)]

    assert found(0.05) == ["Uncommanded yaw oscillation"] and found(0.021) == []


def test_a_slow_yaw_oscillation_shows_in_the_rate_target_of_the_angle_loop():
    # QuadPlane 144005_0: 0.6 Hz with 10% of the output around a still heading target; the angle loop (ATC_ANG_YAW_P 4.5) makes
    # a rate target of 4.5 / (2 pi 0.6) = 1.2 times the rate out of the swing itself.
    def found(out=0.14, asked=1.0, turn=0.0, seconds=40):
        w = 2 * math.pi * 0.6
        phase = [w * i / 10 for i in range(seconds * 10)]
        angle = [-7.0 / w * math.cos(p) for p in phase]
        zero = [0.0] * len(phase)
        rate = build_series(
            0.0,
            10.0,
            YDes=[-asked * 4.5 * a for a in angle],
            Y=[7.0 * math.sin(p) for p in phase],
            YOut=[-out * math.sin(p) for p in phase],
        )
        att = build_series(
            0.0,
            10.0,
            **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch"), zero),
            DesYaw=[90 + turn * a for a in angle],
            Yaw=[90 + a for a in angle],
        )
        return _tone_log(kind="copter", size=0.0, seconds=seconds, RATE=rate, ATT=att)

    (f,) = found()
    assert f.title == "Uncommanded yaw oscillation" and f.severity == Severity.WARN
    assert "no more than the angle loop makes" in f.explanation and "Halve ATC_ANG_YAW_P" in f.recommendation
    assert not found(asked=2.0)  # something else asks for the turn rate
    assert not found(turn=1.0)  # the heading target itself swings
    assert not found(out=0.05)  # a weak answer: the craft is pushed around (69636_0, 28290_0)
    assert not found(seconds=20)


def test_an_oscillation_in_a_short_hop_is_found_when_the_output_swings_hard():
    # QuadPlane 95644_1: 13 s of hover, 15 deg/s of roll with 30% of the output. Fixed windows of 5 s hold only two of them.
    (f,) = _tone_log(seconds=20, on=(6.0, 14.0), out=0.3)
    assert f.title == "Uncommanded roll oscillation" and "For about 1" in f.explanation
    assert _tone_log(seconds=20, on=(6.0, 14.0), out=0.05) == []  # a gust may do that
    assert _tone_log(seconds=20, on=(3.0, 7.0), out=0.3) == []  # four seconds: a landing leg that rocks
    assert _tone_log(seconds=60, on=(6.0, 14.0), out=0.3) == []  # a long flight is judged as before


def test_a_slow_oscillation_lowers_the_angle_gain_and_not_the_rate_p():
    # Simulated loops: an oscillation under 1.2 Hz for each 1/s of angle P grows when the rate P is halved.
    def advice(hz, full=False, **more):
        angle = [
            20.0 / (2 * math.pi * hz) * math.cos(2 * math.pi * (hz % 10) * i / 10 + 0.3) for i in range(400)
        ]
        zero = [0.0] * 400
        att = build_series(
            0.0, 10.0, DesRoll=zero, Roll=angle, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero
        )
        (f,) = _tone_log(ATT=att, **more)
        if full:
            return f.recommendation
        return f.recommendation.split(";")[0], f.explanation

    rec, text = advice(4.0, p=1.0, d=0.2)
    assert (
        rec == "Halve ATC_ANG_RLL_P (4.5) and ATC_RAT_RLL_I and fly again, and leave ATC_RAT_RLL_P as it is"
    )
    assert "at about 4 Hz" in text
    # Forum log 95759_1: without the terms in the log, less rate P and D cured what looked like a slow one.
    assert "if that does not help, halve ATC_RAT_RLL_P" in advice(4.0, full=True, PIDR=[])
    assert advice(4.0, p=0.2, d=1.0)[0] == "Halve ATC_RAT_RLL_D (0.001) first"  # the D term keeps it going
    rec, text = advice(
        14.0, p=1.0, d=0.2
    )  # folded down to 4 Hz by the logging, seen from the size of the angle
    assert rec.startswith("Halve ATC_RAT_RLL_P") and "at about 14 Hz" in text


def test_a_sampling_grid_that_rounds_past_the_end_of_the_record():
    t = (12_345_678 + np.arange(100) * 100_000) / 1e6
    for k in range(200):
        assert _jump_level(t + k / 1e6, np.zeros(100), 5.0) == 0.0


def test_a_short_violent_oscillation_is_enough_and_a_short_small_one_is_not():
    # Helicopter 134167_1: 150 deg/s for five seconds, then gone.
    assert len(_tone_log(size=150.0, on=(20.0, 25.0))) == 1
    assert _tone_log(size=20.0, on=(20.0, 25.0)) == []


def test_a_motion_the_target_asks_for_or_the_controller_does_not_drive_is_not_an_oscillation():
    assert _tone_log(asked=15.0) == []
    assert _tone_log(out=0.005) == []
    assert _tone_log(size=4.0) == []
    assert _tone_log(kind="plane") == []  # the lift motors are off


def test_a_hard_shake_the_rate_log_folds_away_is_read_from_the_gyro():
    # Helicopter 20039_0: 10 Hz of roll, which RATE at 10 Hz shows standing still and IMU at 25 Hz does not.
    def found(hz=10.0, size=170.0, on=(20.0, 26.0), logged=25.0, other=0.0, **more):
        times = [i / logged for i in range(int(40 * logged))]
        held = [on[0] <= t < on[1] for t in times]
        gyro = [
            math.radians(size * math.sin(2 * math.pi * hz * t) + other * math.sin(2 * math.pi * 6.3 * t)) * h
            for t, h in zip(times, held, strict=True)
        ]
        still = [0.0] * len(times)
        return _tone_log(hz=10.0, IMU=build_series(0.0, logged, GyrX=gyro, GyrY=still), **more)

    (f,) = found()
    assert f.title == "Uncommanded roll oscillation" and f.severity == Severity.WARN
    assert "10.0 Hz or faster (logged 25 times a second" in f.explanation
    assert "too slowly to tell the two apart" in f.explanation and "LOG_BITMASK bit 0" in f.recommendation
    assert (
        "too slowly to show what the roll rate controller did" in f.explanation
    )  # its output folds away as well
    assert "IMU" in f.evidence.message_types and abs(f.evidence.time_start_s - 20.0) <= 1.0
    (f,) = found(hz=12.5, logged=400.0)
    assert "about 12.3 Hz" in f.explanation and "the rotor only at 741 rpm or less" in f.explanation
    (f,) = found(kind="copter")
    assert "rotor" not in f.explanation
    assert found(size=70.0) == []  # 50 deg/s rms: a gust or a loose part gets there too
    assert found(other=120.0) == []  # two frequencies share the motion
    assert found(hz=2.0) == []  # a pilot moves the stick this fast

    def drives(out):
        zero = [0.0] * 400
        swing = [out * math.sin(2 * math.pi * 4.3 * i / 10) for i in range(400)]
        return {"RATE": build_series(0.0, 10.0, RDes=zero, R=zero, ROut=swing, POut=zero)}

    (f,) = found(hz=4.3, logged=50.0, **drives(0.1))
    assert (
        "too slowly to tell the two apart" in f.explanation
    )  # 45.7 Hz of rotor would look the same at this rate
    assert found(hz=4.3, logged=50.0, **drives(0.0)) == []  # the controller has no part in it
    assert found(on=(20.0, 20.5)) == []  # one jolt
    assert found(kind="plane") == []
    assert found(SIDD=build_series(0.0, 10.0, Targ=[0.0] * 400)) == []

    # 48108_0: a QuadPlane in QStabilize with the throttle stick at zero now and then; on its wing it is not judged.
    def lifts(mode):
        return found(kind="plane", MODE=[{"TimeUS": 0, "ModeNum": mode, "Rsn": 1}])

    (f,) = lifts(17)
    assert f.title == "Uncommanded roll oscillation" and "Q_A_RAT_RLL_P" in f.recommendation
    assert lifts(5) == []


def test_a_tailsitter_is_not_read_in_the_axes_of_its_imu():
    # Its RATE is logged in the axes of the hover, so what the IMU calls roll is the yaw there.
    from ardupilot_mcp.checks.attitude import _burst_finding

    def found(**params):
        t = np.arange(0.0, 40.0, 0.02)
        zero = [0.0] * 400
        names = ("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw")
        msgs = {
            "IMU": build_series(
                0.0, 50.0, GyrX=np.radians(150.0) * np.sin(2 * np.pi * 8.0 * t), GyrY=0.0 * t
            ),
            "RATE": build_series(0.0, 10.0, RDes=zero, R=zero, ROut=zero),
            "ATT": build_series(0.0, 10.0, **dict.fromkeys(names, zero)),
            "MODE": [{"TimeUS": 0, "ModeNum": 17}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="plane", params={"Q_ENABLE": 1.0, **params})
        return _burst_finding(log, "attitude", "roll", None)

    assert found(Q_FRAME_CLASS=1.0) is not None
    assert found(Q_FRAME_CLASS=10.0) is None and found(Q_TAILSIT_ENABLE=1.0) is None


def test_a_collective_that_swings_while_the_height_is_held_names_the_vertical_gain_or_the_rotor_head():
    def found(size=0.12, hz=3.7, on=(20.0, 28.0), mode=2, kind="heli", **params):
        out = [
            0.6 + size * math.sin(2 * math.pi * hz * i / 10) * (on[0] <= i / 10 < on[1]) for i in range(400)
        ]
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=out),
            "ATT": build_series(
                0.0,
                10.0,
                **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * 400),
            ),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params=params or {"ACCEL_Z_P": 0.5}, vehicle_kind=kind)
        return [f for f in AttitudeTrackingCheck().run(log) if f.title == BOUNCE_TITLE]

    (f,) = found()  # forum log 17026_0
    assert f.severity == Severity.WARN and "ACCEL_Z_P is 0.5, above the 0.28" in f.explanation
    assert "sets for helicopters from 3.6 on" in f.explanation  # 0.5 was the default before
    assert f.recommendation.startswith("Set ACCEL_Z_P to 0.28 or less")
    (f,) = found(PSC_ACCZ_P=0.28)  # forum log 53539_0: blade tracking, not the gain
    assert "look at the rotor head first" in f.explanation and f.recommendation.startswith(
        "Check blade tracking"
    )
    assert "above the 0.028" in found(PSC_D_ACC_P=0.05)[0].explanation  # its unit from 4.7 on
    assert found(size=0.05) == [] and found(hz=0.5) == [] and found(on=(20.0, 21.0)) == []
    assert found(mode=0) == []  # Stabilize: the pilot's own collective
    assert found(kind="copter") == []


def _wing_log(hz=3.4, size=45.0, out=8.0, windows=6, mode=5, **params):
    n = 60 * 25
    wave = [math.sin(2 * math.pi * hz * i / 25) if i / 25 < windows * 5 else 0.0 for i in range(n)]
    zero = [0.0] * n
    msgs = {
        "PIDP": build_series(
            0.0,
            25.0,
            Tar=zero,
            Act=[size * w for w in wave],
            P=[out * w for w in wave],
            I=zero,
            D=[0.1 * w for w in wave],
            FF=zero,
        ),
        "ATT": build_series(
            0.0, 25.0, **dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), zero)
        ),
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "ARM": [{"TimeUS": 0, "ArmState": 1}],
        "STAT": build_series(0.0, 10.0, isFlying=[1] * 600),
    }
    log = make_flight_log(msgs, vehicle_kind="plane", vehicle_type="ArduPlane", params=params)
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Uncommanded")]


def test_a_plane_whose_elevator_flutters_names_the_fixed_wing_gain():
    # Forum log 73403_0: 3.4 Hz in pitch in every turn after AUTOTUNE, 7 deg of elevator command.
    (f,) = _wing_log()
    assert (
        f.title == "Uncommanded pitch oscillation"
        and "PTCH_RATE_P is the first gain to lower" in f.explanation
    )
    assert f.severity == Severity.WARN
    assert [x.severity for x in _wing_log(size=20.0)] == [
        Severity.INFO
    ]  # 14 deg/s rms: healthy planes do that
    assert _wing_log(hz=1.0) == [] and _wing_log(out=1.0) == [] and _wing_log(windows=3) == []
    assert _wing_log(mode=0) == []  # MANUAL: the rate controller does not drive the surfaces
    (f,) = _wing_log(PTCH2SRV_P=1.2)  # up to Plane 4.0, where P is the feed-forward on the demanded rate
    assert "Halve PTCH2SRV_P (1.2), PTCH2SRV_I and PTCH2SRV_D" in f.recommendation


def _yaw_log(size=17.0, out=1.0, turn=0.0, mode=5, seconds=30, kind="copter", qtun=None, **params):
    n = seconds * 10
    wave = [math.sin(2 * math.pi * i / 30) for i in range(n)]
    zero = [0.0] * n
    msgs = {
        "RATE": build_series(
            0.0, 10.0, ROut=zero, POut=zero, YDes=zero, Y=zero, YOut=[-(out or 0.0) * w for w in wave]
        ),
        "ATT": build_series(
            0.0,
            10.0,
            DesRoll=zero,
            Roll=zero,
            DesPitch=zero,
            Pitch=zero,
            DesYaw=[(355 + turn * i / 10) % 360 for i in range(n)],
            Yaw=[(355 + turn * i / 10 + size * w) % 360 for i, w in enumerate(wave)],
        ),
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    if out is None:
        del msgs["RATE"]
    if qtun is not None:
        msgs |= {"QTUN": qtun, "STAT": build_series(0.0, 10.0, isFlying=[1] * n)}
    log = make_flight_log(msgs, vehicle_kind=kind, params={"Q_ENABLE": 1.0} | params)
    return [f for f in AttitudeTrackingCheck().run(log) if f.title == "Uncommanded yaw oscillation"]


def test_a_heading_that_swings_around_a_still_target_is_an_oscillation():
    # Forum log 122473_4: 17 deg to each side every 3 s, with the yaw output at full both ways.
    (f,) = _yaw_log()
    assert "ran to full in both directions" in f.explanation and "ATC_ACC_Y_MAX" in f.recommendation
    (f,) = _yaw_log(out=0.3)
    assert "ATC_ANG_YAW_P" in f.recommendation
    assert _yaw_log(size=7.0) == [] and _yaw_log(turn=20.0) == [] and _yaw_log(seconds=9) == []
    assert _yaw_log(mode=15) == []  # AutoTune twitches the yaw on purpose
    old = _yaw_log(ATC_ACCEL_Y_MAX=27000.0)[0].recommendation
    assert "Lower ATC_ACCEL_Y_MAX (27000)" in old  # its name before Copter 4.7
    old = _yaw_log(out=0.3, STB_YAW_P=4.5, RATE_YAW_P=0.2)[0].recommendation
    assert "Lower STB_YAW_P (4.5)" in old and "tune RATE_YAW_P (0.2)" in old  # and up to Copter 3.3
    (f,) = _yaw_log(out=None)
    assert "never ran to full" not in f.explanation and "not logged" in f.explanation
    lift = build_series(0.0, 10.0, ThO=[0.4] * 300)
    assert len(_yaw_log(kind="plane", mode=20, qtun=lift)) == 1
    assert _yaw_log(kind="plane", mode=22, qtun=lift) == []  # QAUTOTUNE


def test_a_position_hold_that_swings_up_is_the_velocity_loop():
    # Forum logs 114677_0, 75213_0 and 145555_0: Loiter, each correction larger than the last, the craft with it.
    def found(*peaks, mode=5, follow=1.0, stick=1500.0, **params):
        half = 25  # samples at 50 Hz, 0.5 s
        lean = np.zeros(1500)
        for k, peak in enumerate(peaks):
            lean[500 + k * half : 500 + (k + 1) * half] = (
                (-1) ** k * peak * np.sin(np.pi * np.arange(half) / half)
            )
        zero = [0.0] * 1500
        msgs = {
            "ATT": build_series(
                0.0, 50.0, DesRoll=lean, Roll=follow * lean, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero
            ),
            "RCIN": build_series(0.0, 50.0, C1=[stick] * 1500, C2=[1500.0] * 1500),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter", params={"PSC_VELXY_P": 2.4, **params})
        return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Position hold swings up")]

    (f,) = found(4, 8, 14, 22)
    assert f.severity == Severity.WARN and "12, 22, 36 deg across" in f.explanation
    assert "about 1.0 Hz" in f.explanation and "PSC_VELXY_P (2.4)" in f.recommendation
    assert 10.0 <= f.evidence.time_start_s <= 10.5 and "optical flow" not in f.explanation
    assert "optical flow" in found(4, 8, 14, 22, FLOW_TYPE=1.0, EK3_SRC1_VELXY=5.0)[0].explanation
    assert "Tune roll and pitch first" not in f.recommendation
    assert "Tune roll and pitch first" in found(4, 8, 14, 22, follow=1.3)[0].recommendation
    # Forum log 145616_1: no source for the speed and no satellites.
    (f,) = found(4, 8, 14, 22, EK3_SRC1_VELXY=0.0)
    assert (
        "no sensor to take the horizontal speed from" in f.explanation
        and "Set EK3_SRC1_VELXY" in f.recommendation
    )
    assert not found(14, 14, 14, 14)  # it does not grow
    assert not found(22, 14, 8, 4)  # it dies out
    assert not found(4, 8, 14, 22, follow=2.5)  # a craft that does not follow: the target answers a fall
    assert not found(4, 8, 14, 22, stick=1800.0) and not found(4, 8, 14, 22, mode=3)  # a pilot, a mission


def test_a_lean_target_shaken_by_the_velocity_loop_names_its_gain():
    # Forum log 126920_0: Loiter, the pitch target at 7 Hz, the velocity controller's D term six times its P term.
    def found(hz=7.0, mode=5):
        n = 30 * 50
        wave = [math.sin(2 * math.pi * hz * i / 50) for i in range(n)]
        zero = [0.0] * n
        lean = [2.0 * w for w in wave]
        msgs = {
            "ATT": build_series(
                0.0, 50.0, DesRoll=zero, Roll=zero, DesPitch=lean, Pitch=lean, DesYaw=zero, Yaw=zero
            ),
            "PIDN": build_series(0.0, 50.0, P=[4 * w for w in wave], I=zero, D=[25 * w for w in wave]),
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter", params={"PSC_VELXY_D": 0.5})
        return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Velocity loop oscillates")]

    (f,) = found()
    assert f.recommendation.startswith("Halve PSC_VELXY_D (0.5)")
    assert found(hz=1.0) == [] and found(mode=0) == []


def test_a_few_seconds_of_violent_altitude_hold_are_enough():
    # Forum log 133017_0: a quad that hovers at 7% throttle, twice 3 s of AltHold before the pilot switched back.
    def found(jump, seconds=6):
        n = 400
        held = [100 <= i < 100 + seconds * 10 for i in range(n)]
        flat = dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * n)
        msgs = {
            "CTUN": build_series(
                0.0,
                10.0,
                ThO=[0.07 + (jump * (1 if i % 2 else -1) if h else 0.0) for i, h in enumerate(held)],
            ),
            "ATT": build_series(0.0, 10.0, **flat),
            "MODE": [
                {"TimeUS": 0, "ModeNum": 0},
                {"TimeUS": 10_000_000, "ModeNum": 2},
                {"TimeUS": 10_000_000 + seconds * 1_000_000, "ModeNum": 0},
            ],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [f for f in AttitudeTrackingCheck().run(log) if f.title == THROTTLE_NOISE_TITLE]

    assert len(found(0.05)) == 1
    assert found(0.01) == [] and found(0.05, seconds=3) == []


def test_an_oscillation_explains_only_a_loss_on_its_axis_while_it_still_runs():
    # Forum log 107364_0: roll oscillated on the lift motors, then the plane dived in pitch 3 s after they had stopped.
    def marked(axis, kind="plane", lift_off_s=60.0, drop=(), **more):
        n = 600
        zero = [0.0] * n
        flat = dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), zero)
        msgs = {
            "RATE": build_series(0.0, 10.0, ROut=[0.1 if i % 2 else -0.1 for i in range(n)], POut=zero),
            "QTUN": build_series(0.0, 10.0, ThO=[0.3 if i / 10 < lift_off_s else 0.0 for i in range(n)]),
            "ATT": build_series(0.0, 10.0, **flat),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "ARM": [{"TimeUS": 0, "ArmState": 1}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            "RCOU": build_series(0.0, 10.0, C1=[1500.0] * n),
            **more,
        }
        frame = {f"{q}FRAME_{k}": 1.0 for q in ("", "Q_") for k in ("CLASS", "TYPE")}
        msgs = {m: rows for m, rows in msgs.items() if m not in drop}
        log = make_flight_log(msgs, vehicle_kind=kind, params={"Q_ENABLE": 1.0} | frame)
        loss = make_finding(
            "attitude", Severity.CRITICAL, f"Attitude tracking failure ({axis})", "x", time_start_s=50.0
        )
        (f,) = [f for f in _oscillation_findings(log, "attitude", [loss]) if f.title.startswith(NOISE_TITLE)]
        return OSC_AT_LOSS in f.evidence.samples

    assert marked("roll") and marked("roll", kind="copter")
    assert not marked("pitch") and not marked("roll", lift_off_s=47.0)
    # Without the outputs a dead motor cannot be ruled out, and a hit just before the loss is its cause.
    assert not marked("roll", kind="copter", drop=("RCOU",))
    acc = [-9.8 - 0.1 * (i % 2) - 100.0 * (2480 <= i < 2485) for i in range(3000)]
    hit = build_series(0.0, 50.0, AccX=[0.0] * 3000, AccY=[0.0] * 3000, AccZ=acc)
    assert not marked("roll", kind="copter", IMU=hit)


# -- a QuadPlane lost as its lift motors stopped ---------------------------------------


def _after_transition(
    *, stop_s=10.0, lost_s=10.4, mode=5, quad=1.0, tilt=0.0, before=0.0, speed=14.0, trn=None
):
    """10 Hz: the lift motors run until ``stop_s``, the nose falls 40 deg from ``lost_s`` on for 3 s."""
    t = np.arange(0.0, 20.0, 0.1)
    pitch = np.where(
        (t >= lost_s) & (t < lost_s + 3.0), -40.0, np.where((t > stop_s - 1) & (t <= stop_s), before, 0.0)
    )
    zero = [0.0] * t.size
    log = make_flight_log(
        {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
            "ATT": build_series(0.0, 10.0, Roll=zero, DesRoll=zero, Pitch=list(pitch), DesPitch=zero),
            "QTUN": build_series(
                0.0,
                10.0,
                ThO=list(np.where(t <= stop_s, 0.4, 0.0)),
                **({} if trn is None else {"Trn": list(np.where(t <= stop_s, trn, 2.0))}),
            ),
            "GPS": build_series(0.0, 10.0, Spd=[speed] * t.size, GCrs=zero),
        },
        params={"Q_ENABLE": quad, "AIRSPEED_MIN": 7.0, "Q_TILT_MASK": tilt, "Q_TILT_MAX": 45.0},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    return next(f for f in AttitudeTrackingCheck().run(log) if "tracking failure" in f.title)


def test_a_loss_as_the_lift_motors_stop_says_so():
    f = _after_transition(tilt=3.0)  # forum log 140403_0
    assert f.title == "Attitude tracking failure (pitch) as the transition to forward flight ended"
    assert "14.0 m/s (AIRSPEED_MIN 7 m/s)" in f.explanation and "Q_TILT_MAX (45 deg)" in f.recommendation
    assert "Q_TILT_MAX" not in _after_transition().recommendation
    assert "Q_TRANSITION_MS (5 s)" in f.recommendation and "transition" in _after_transition(trn=1.0).title


def test_a_loss_at_another_time_does_not_name_the_transition():
    assert "transition" not in _after_transition(lost_s=13.0).title
    assert "transition" not in _after_transition(quad=0.0).title
    assert "transition" not in _after_transition(speed=0.0).title  # the end of a landing
    assert "transition" not in _after_transition(trn=0.0).title  # it still waits for its airspeed
    assert "transition" not in _after_transition(mode=19).title  # still a hover mode
    assert "transition" not in _after_transition(before=-30.0).title  # out of control before


def _plane_on_wheels(*, speed=5.0, alt=0.0, roll=3.0, air=None):
    """A plane rolls out with the roll stick held over (forum log 109650_0 at 287 s)."""
    n = 100
    return _plane_roll(
        [0.0] * 40 + [25.0] * 40 + [0.0] * 20,
        [0.0] * 40 + [roll] * 40 + [0.0] * 20,
        modes=[5],
        params={"AIRSPEED_MIN": 9.0, "ARSPD_TYPE": 1, "ARSPD_USE": 1},
        extra={
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            **({"ARSP": build_series(0.0, 10.0, Airspeed=[air] * n)} if air else {}),
            "GPS": build_series(0.0, 10.0, Spd=[speed] * n, Status=[3] * n),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] + [alt] * (n - 1)),
        },
    )


def test_a_plane_on_its_wheels_is_not_judged_against_the_roll_demand():
    assert not [f for f in AttitudeTrackingCheck().run(_plane_on_wheels()) if f.severity != Severity.INFO]


def test_a_slow_plane_off_the_ground_or_leaning_is_judged():
    for case in ({"alt": 20.0}, {"speed": 15.0}, {"roll": -30.0}, {"air": 14.0}):  # 68125_0; a headwind
        found = [f for f in AttitudeTrackingCheck().run(_plane_on_wheels(**case)) if "roll" in f.title]
        assert found and found[0].severity != Severity.INFO, case


def _copter_on_the_ground(*, roll=1.0, throttle=0.0, acc_z=-9.8, since=20.0, rock=0.0, sink=0.0):
    """30 s at 10 Hz: level and hovering until ``since``, then ``roll`` while the demand stands at 34 deg the other way."""
    time = np.arange(0, 30, 0.1)
    down = time >= since
    level = [0.0] * time.size
    att = build_series(
        0.0,
        10.0,
        DesRoll=np.where(down, -34.0, 0.0).tolist(),
        Roll=np.where(
            down, roll + rock * np.where((time > 23) & (time < 26), np.sin(12 * time), 0.0), 0.0
        ).tolist(),
        DesPitch=level,
        Pitch=level,
        DesYaw=level,
        Yaw=level,
    )
    ctun = build_series(
        0.0,
        10.0,
        ThO=np.where(down, throttle, 0.25).tolist(),
        Alt=np.where(down | (time < 1.0), 0.1, 9.0).tolist(),
    )
    imu = build_series(0.0, 10.0, AccX=level, AccY=level, AccZ=np.where(down, acc_z, -9.8).tolist())
    baro = build_series(0.0, 10.0, Alt=(200 - sink * np.maximum(time - since, 0.0)).tolist())
    log = make_flight_log(
        {"ATT": att, "CTUN": ctun, "IMU": imu, "BARO": baro, "EV": build_series(0.0, 10.0, Id=[10])},
        vehicle_kind="copter",
    )
    return [f.severity for f in AttitudeTrackingCheck().run(log) if "Attitude tracking failure" in f.title]


def test_a_copter_that_stands_on_the_ground_is_not_out_of_control():
    # The land detector does not report a landing while the demand is over 15 deg, so the log says "flying" (63746_0).
    assert _copter_on_the_ground() == []
    # Armed leaning on something and still lying like that (116067_0).
    assert _copter_on_the_ground(roll=30.0, since=0.0) == []
    # Rocked on the ground for 3 s between two still stretches (116994_0).
    assert _copter_on_the_ground(rock=4.0) == []


@pytest.mark.parametrize(
    "case",
    [
        {"roll": 40.0},  # it lies on its side after a crash
        {"throttle": 0.25},  # it hovers and does not follow
        {"acc_z": -1.0},  # it falls with the motors at idle
        {"sink": 15.0},  # it falls at a steady speed
    ],
)
def test_a_copter_that_flies_falls_or_lies_on_its_side_is_judged(case):
    assert _copter_on_the_ground(**case) == [Severity.CRITICAL]


def test_an_oscillation_with_the_firmware_gains_asks_for_a_mechanical_cause():
    # Forum log 64484_1: all gains at their defaults, a twisted motor mount.
    def told(**gains):
        log = _oscillating_copter()
        stock = {
            f"ATC_RAT_{a}_{k}": v
            for a in ("RLL", "PIT")
            for k, v in (("P", 0.135), ("I", 0.135), ("D", 0.0036))
        }
        log.params.update(stock | gains)
        return AttitudeTrackingCheck().run(log)[0]

    assert "firmware's defaults" in told().explanation
    assert told().recommendation.startswith("Inspect the motor mounts")
    raised = told(ATC_RAT_RLL_P=0.2)
    assert "firmware's defaults" not in raised.explanation and raised.recommendation.startswith("Retune")
    # Copter 3.4 to 3.6 had I 0.09, and 3.3 counted the same gains in another unit under other names.
    assert "(P 0.135, I 0.09, D 0.0036)" in told(ATC_RAT_RLL_I=0.09, ATC_RAT_PIT_I=0.09).explanation
    assert "firmware's defaults" not in told(ATC_RAT_RLL_I=0.09).explanation
    y6 = {"FRAME_CLASS": 5, "ATC_RAT_RLL_D": 0.006, "ATC_RAT_PIT_D": 0.006}
    assert "(P 0.1, I 0.135, D 0.006)" in told(**y6, ATC_RAT_RLL_P=0.1, ATC_RAT_PIT_P=0.1).explanation
    log = _oscillating_copter()
    log.params.update(
        {f"RATE_{a}_{k}": v for a in ("RLL", "PIT") for k, v in (("P", 0.15), ("I", 0.1), ("D", 0.004))}
    )
    assert "(P 0.15, I 0.1, D 0.004)" in AttitudeTrackingCheck().run(log)[0].explanation


def test_the_twitches_of_autotune_are_no_output_oscillation():
    # Forum log 83297_1: loud in the twitches (ATDE), quiet while it levels. 96277_0: AutoTune never got level enough to twitch.
    n = 600

    def found(quiet_level, twitches=True):
        shaken = [i % 50 < 15 for i in range(n)]
        out = [0.0 if quiet_level and not s else 0.09 if i % 2 else -0.09 for i, s in enumerate(shaken)]
        attitude = dict.fromkeys(("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw"), [0.0] * n)
        msgs = {
            "RATE": build_series(0.0, 10.0, ROut=out, POut=[0.0] * n),
            "ATT": build_series(0.0, 10.0, **attitude),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": 0, "Mode": 15, "ModeNum": 15}],
        }
        if twitches:
            msgs["ATDE"] = [{"TimeUS": i * 100_000, "Angle": 1.0, "Rate": 9.0} for i in range(n) if shaken[i]]
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [f.title for f in AttitudeTrackingCheck().run(log) if f.title.startswith(NOISE_TITLE)]

    assert found(quiet_level=True) == []
    assert found(quiet_level=False) == [f"{NOISE_TITLE} (roll)"]  # it oscillates while it levels too
    assert found(quiet_level=False, twitches=False) == [f"{NOISE_TITLE} (roll)"]


def test_a_height_that_swings_with_its_target_and_the_rangefinder():
    # Forum log 93876_0: GUIDED over one spot, 0.23 Hz, the target half a second behind the copter.
    def found(
        target=0.7, read=1.0, speed=0.2, mode=4, stick=0.0, rate=0.23, gps=1.0, height=0.7, kind="copter"
    ):
        t = np.arange(400) / 10
        swing = np.sin(2 * np.pi * rate * t)
        log = make_flight_log(
            {
                "EV": [{"timestamp": 0.0, "Id": 10}, {"timestamp": 0.1, "Id": 28}],
                "MODE": [{"timestamp": 0.0, "ModeNum": mode, "Mode": mode}],
                "ATT": build_series(
                    0.0,
                    10.0,
                    **{k: [0.0] * 400 for k in ("DesRoll", "Roll", "DesPitch", "Pitch", "DesYaw", "Yaw")},
                ),
                "CTUN": build_series(
                    0.0,
                    10.0,
                    Alt=list(np.where(t < 1.0, 0.0, 5 + height * swing)),
                    DAlt=list(5 + target * np.sin(2 * np.pi * rate * (t - 0.5))),
                ),
                "RFND": build_series(
                    0.0, 10.0, Dist=list(5 + read * height * swing), Stat=[4] * 400, Orient=[25] * 400
                ),
                "GPS": build_series(
                    0.0, 10.0, Alt=list(50 + gps * height * swing), Spd=[speed] * 400, Status=[3] * 400
                ),
                "RCIN": build_series(0.0, 10.0, C3=list(1500 + stick * swing)),
            },
            params={"WPNAV_RFND_USE": 1.0, "PSC_POSZ_P": 1.0},
            vehicle_kind=kind,
        )
        return [f for f in AttitudeTrackingCheck().run(log) if f.title == HEIGHT_SWING_TITLE]

    (f,) = found()
    assert f.severity == Severity.WARN and "every 4 s" in f.explanation
    assert "WPNAV_RFND_USE 0" in f.recommendation and "PSC_POSZ_P" in f.recommendation
    assert found(mode=5) and not found(mode=5, stick=100.0)  # in Loiter the pilot can ask for it
    assert not found(target=0.0)  # a swing the target has no part in
    assert not found(read=0.0)  # the ground follows, or the sensor looks at something else
    assert not found(speed=4.0) and not found(rate=0.07) and not found(gps=0.0)
    assert not found(height=0.1) and not found(kind="plane")


def test_a_craft_that_never_moved_since_arming_did_not_lose_its_attitude():
    # Forum logs 25518_0 and 80211_0: the demand ran 45 deg away from a craft that still stood where it was armed.
    def lost(*, height=0.3, roll=0.5, kind="copter", baro=True):
        n = 300
        later = [i >= 200 for i in range(n)]
        zero = [0.0] * n
        att = build_series(
            0.0,
            10.0,
            DesRoll=[45.0 if x else 0.0 for x in later],
            Roll=[roll if x else 0.0 for x in later],
            **dict.fromkeys(("DesPitch", "Pitch", "DesYaw", "Yaw"), zero),
        )
        msgs = {
            "ATT": att,
            "CTUN": build_series(0.0, 10.0, ThO=[0.6] * n),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 5_000_000, "Id": 28}],
        }
        if baro:
            msgs["BARO"] = build_series(0.0, 10.0, Alt=[0.0] * 100 + [height] * 200)
        log = make_flight_log(msgs, vehicle_kind=kind)
        return [f.severity for f in AttitudeTrackingCheck().run(log) if "tracking failure" in f.title]

    assert lost() == [] and lost(kind="heli") == []
    assert lost(height=5.0) == [Severity.CRITICAL]  # it hung in the air
    assert lost(roll=-6.0) == [Severity.CRITICAL]  # it moved
    assert lost(baro=False) == [Severity.CRITICAL]  # nothing tells its height


def test_a_loss_that_began_with_a_far_stick_says_so(monkeypatch):
    # 67656_0: the pitch stick back to two thirds, and the quad went over backwards a second later.
    def found(stick, *, before=0.0, kind="copter"):
        n, at = 60, 20  # the stick moves at 2.0 s, the error passes 30 deg at 2.6 s
        pitch = [before] * at + [before + 5.0 * i for i in range(20)] + [100.0 + before] * 20
        asked = [before] * at + [before + min(20.0, 5.0 * i) for i in range(40)]
        log = _copter(n, DesPitch=asked, Pitch=pitch)
        rc = build_series(0.0, 10.0, C1=[1500.0] * n, C2=[1500.0] * at + [stick] * (n - at))
        rtl = {
            "MODE": [{"TimeUS": 0, "Mode": 11, "ModeNum": 11}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            "GPS": build_series(0.0, 10.0, Spd=[15.0] * n, Status=[3] * n),
        }
        rc = [r | {"C3": 1500.0} for r in rc]
        rtl = rtl if kind == "plane" else {}
        log = make_flight_log({"ATT": log.get("ATT"), "RCIN": rc, **rtl}, vehicle_kind=kind)
        (f,) = [f for f in AttitudeTrackingCheck().run(log) if f.severity == Severity.CRITICAL]
        return f

    f = found(1900.0)
    assert "Just before, the pitch stick had moved" in f.explanation and "nose up (RCIN.C2)" in f.explanation
    assert f.evidence.samples["stick_share"] == 1.0
    f = found(1900.0, kind="plane")  # 106039_0: STICK_MIXING moves the demand itself
    assert "adds the stick to what it asks for" in f.explanation and "could not achieve" in f.explanation
    assert "stick_share" not in found(1600.0).evidence.samples  # a small input
    assert "stick_share" not in found(1100.0).evidence.samples  # the other way: the pilot fights it
    assert (
        "stick_share" not in found(1900.0, before=-20.0).evidence.samples
    )  # it leaned already: a correction
    monkeypatch.setattr("ardupilot_mcp.timeline.hard_hits", lambda _log: [2.3])
    assert "stick_share" not in found(1900.0).evidence.samples  # 99712_0: it struck meanwhile


def test_a_plane_too_slow_all_flight_long_says_it_can_stall():
    # 63860_0: never faster than AIRSPEED_MIN, so the stall finding has no faster flight to compare with.
    def lost(**kw):
        log = _stall_log(cruise=kw.get("slow", 7.0), **kw)
        assert _stalls(log) == []
        return next(f for f in AttitudeTrackingCheck().run(log) if f.severity == Severity.CRITICAL)

    f = lost(slow=7.0)
    assert (
        "began at 7.0 m/s, below AIRSPEED_MIN (9 m/s)" in f.explanation
        and f.evidence.samples["airspeed_mps"] == 7.0
    )
    assert (
        "ARSP.Airspeed" in f.explanation
        and "the GPS ground speed" in lost(slow=7.0, sensor=False).explanation
    )
    for more in (
        {"slow": 8.8},
        {"slow": 0.5},
        {"mode": 19},
        {"qtun": 0.4},
    ):  # near it, a dead sensor, VTOL flight
        assert "airspeed_mps" not in lost(**more).evidence.samples


def test_a_plane_flown_into_the_ground_on_a_full_nose_down_stick(monkeypatch):
    # 87408_0: a tailsitter in FBWA.
    monkeypatch.setattr("ardupilot_mcp.timeline.hard_hits", lambda _log: [10.0])

    def found(stick, down=-30.0, mode=5, mixing=1.0):
        n = 110
        pitch = [0.0] * 80 + list(np.linspace(0.0, down, 20)) + [0.0] * 10
        zero = [0.0] * n
        msgs = {
            "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=pitch, Pitch=pitch),
            "RCIN": build_series(0.0, 10.0, C2=[1500.0] * 80 + [stick] * 30),
            "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
        }
        log = make_flight_log(
            msgs, params={"STICK_MIXING": mixing}, vehicle_type="ArduPlane", vehicle_kind="plane"
        )
        return [f.title for f in AttitudeTrackingCheck().run(log)]

    assert found(1100.0) == ["Flew into the ground with the pitch stick fully nose down"]
    assert found(1900.0) == found(1400.0) == found(1100.0, down=5.0) == []
    assert found(1100.0, mode=10, mixing=0.0) == []  # AUTO without stick mixing: the stick had no say
    assert found(1100.0, mixing=0.0)  # FBWA follows it either way


def _plane_pitch(want, got, **more):
    n = len(want)
    zero = dict.fromkeys(("DesRoll", "Roll", "DesYaw", "Yaw"), [0.0] * n)
    msgs = {"ATT": build_series(0.0, 10.0, DesPitch=want, Pitch=got, **zero)}
    if more:
        msgs["AETR"] = build_series(0.0, 10.0, **more)
    log = make_flight_log(msgs, vehicle_type="ArduPlane", vehicle_kind="plane")
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Attitude tracking failure")]


def test_a_plane_error_that_its_demand_made_says_so():
    # Forum log 13784_0: the height controller swings the pitch demand and the plane follows it late.
    t = np.arange(200) / 10.0
    swing = lambda late: list(20.0 * np.sin(2 * np.pi * np.maximum(t - 5.0 - late, 0.0) / 3.5))  # noqa: E731
    (f,) = _plane_pitch(swing(0.0), swing(1.2))
    assert "The demand itself swung" in f.explanation and "1.2 s late" in f.explanation
    assert "Find out first what moved the demand" in f.recommendation
    # Forum log 141495_1: the demand leaps from one end to the other between two records.
    want, got = [-40.0] * 50 + [40.0] * 60, [-45.0] * 85 + [35.0] * 25
    (f,) = _plane_pitch(want, got)
    assert "jumped from -40 to 40 deg" in f.explanation and "(1 such jump" in f.explanation
    # The craft leaves a steady demand by itself.
    (f,) = _plane_pitch([0.0] * 80, [0.0] * 40 + [-40.0] * 40)
    assert "demand itself" not in f.explanation and "Find out first" not in f.recommendation


def test_a_loss_of_control_says_whether_the_outputs_had_room_left():
    def plane(elevator):
        n = 80
        (f,) = _plane_pitch(
            [0.0] * n,
            [0.0] * 40 + [-40.0] * 40,
            Ail=[0.0] * n,
            Elev=elevator if isinstance(elevator, list) else [elevator] * n,
            SS=[1.0] * n,
        )
        return f.explanation

    assert "at its end in 100% of the records" in plane(4500.0)
    assert "used at most 30% of its travel" in plane(-1350.0)

    # Forum log 57348_0: at the end of its travel only as the second ended.
    late = plane([0.0] * 49 + [4500.0] + [0.0] * 30)
    assert "at its end in" in late and "no more to give" not in late

    def copter(first, others=1500.0, **more):
        n = 80
        flat = dict.fromkeys(("DesRoll", "Roll", "DesYaw", "Yaw", "DesPitch"), [0.0] * n)
        msgs = {
            "ATT": build_series(0.0, 10.0, Pitch=[0.0] * 40 + [-50.0] * 40, **flat),
            "RCOU": build_series(0.0, 10.0, C1=first, C2=[others] * n, C3=[others] * n, C4=[others] * n),
        }
        params = {"MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0, "FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0}
        params |= {f"SERVO{i + 1}_FUNCTION": 33.0 + i for i in range(4)} | more
        log = make_flight_log(msgs, params=params, vehicle_kind="copter")
        (f,) = [
            x for x in AttitudeTrackingCheck().run(log) if x.title.startswith("Attitude tracking failure")
        ]
        return f.explanation

    assert "every motor output stayed between its limits" in copter([1500.0] * 80)
    assert "underpowered" not in copter([1500.0] * 80)
    assert "stayed between its limits" in copter(
        [1500.0] * 80, SERVO9_FUNCTION=33.0
    )  # motor 1 on two outputs
    assert "had no more to give there" in copter([1500.0] * 40 + [1950.0] * 8 + [1500.0] * 32)
    assert "motor1 was at its maximum" in copter([1500.0] * 45 + [1950.0] * 2 + [1500.0] * 33)


def _qloiter_turn(turned: float, *, mode=19, seconds=8.0, firmware=None, **params):
    """A tricopter QuadPlane asked to turn right at 66 deg/s, 45 deg behind its target for ``seconds``."""
    n, k = 200, int(seconds * 10)
    zeros = [0.0] * n
    err = [0.0] * 50 + [45.0] * k + [0.0] * (150 - k)
    msgs = {
        "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "ATT": build_series(
            0.0, 10.0, DesRoll=zeros, Roll=zeros, DesPitch=zeros, Pitch=zeros, DesYaw=err, Yaw=zeros
        ),
        "RATE": build_series(0.0, 10.0, YDes=[66.0] * n, Y=[turned] * n, R=zeros, P=zeros),
        "GPS": build_series(0.0, 5.0, Spd=[10.0] * 100, Status=[3] * 100, Alt=[50.0] * 100),
    }
    log = make_flight_log(
        msgs,
        params={"Q_ENABLE": 1, "Q_FRAME_CLASS": 7} | params,
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        firmware_version=firmware,
    )
    return [f for f in AttitudeTrackingCheck().run(log) if f.title.startswith("Heading not held")]


def test_a_quadplane_that_turns_against_the_asked_yaw_is_a_warning():
    # Forum log 143955_0: +66 deg/s asked, -43 turned, 340 deg round in QLOITER.
    (f,) = _qloiter_turn(-43.0)
    assert f.severity == Severity.WARN and "43 deg/s the other way" in f.explanation
    assert not _qloiter_turn(-43.0, mode=10)  # on the wing DesYaw is no target
    assert not _qloiter_turn(-43.0, Q_ENABLE=0)


def test_a_quadplane_heading_that_falls_behind_is_a_note():
    (f,) = _qloiter_turn(2.0)
    assert f.severity == Severity.INFO and "hardly turned" in f.explanation
    assert not _qloiter_turn(2.0, seconds=3.0)
    assert not _qloiter_turn(60.0)  # it turns as asked, only late
    # Before 4.5 the target may lead by 120 deg / Q_A_ANG_YAW_P: 27 deg at 4.5, so 45 deg is no target of the controller.
    assert not _qloiter_turn(2.0, firmware="ArduPlane V4.4.4", Q_A_ANG_YAW_P=4.5)
    assert _qloiter_turn(2.0, firmware="ArduPlane V4.4.4", Q_A_ANG_YAW_P=2.5)
    assert _qloiter_turn(2.0, firmware="ArduPlane V4.6.3", Q_A_ANG_YAW_P=4.5)
    # A frame that yaws by motor torque: the motors check names the spin.
    assert [f.severity for f in _qloiter_turn(-43.0, Q_FRAME_CLASS=1)] == [Severity.INFO]


def test_a_loss_of_control_begins_with_the_first_swing_as_the_firmware_counts():
    # Forum log 88407_0: motor 4 failed at 1047.4 s, the craft swung through its target and stayed over 30 deg only after the impact.
    def spells(*stretches):
        err = np.concatenate([np.full(n, deg) for n, deg in stretches])
        return lost_spells(np.arange(err.size) / 10.0, err)

    assert spells((20, 0.0), (7, 90.0), (2, 5.0), (6, 90.0), (20, 0.0)) == [(2.0, pytest.approx(3.4))]
    assert (
        spells((20, 0.0), (3, 90.0), (3, 5.0), (3, 90.0), (3, 5.0), (3, 90.0)) == []
    )  # as long under as over
    assert spells((20, 0.0), (12, 90.0), (15, 0.0), (12, 90.0)) == [
        (2.0, pytest.approx(3.1)),
        (pytest.approx(4.7), pytest.approx(5.8)),
    ]
