"""Tests for the motors check."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.motors import (
    SPIN_IN_FLIGHT_TITLE,
    TIP_OVER_TITLE,
    VANE_TITLE,
    ZERO_CLIMB_TITLE,
    MotorsCheck,
    _tipped_toward,
)
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, interleave_instances, make_flight_log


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


def test_a_tumble_says_nothing_of_the_balance():
    # Forum log 40664_0: the outputs stand apart only from the loss of attitude on.
    def titles(roll):
        n = 200
        zero = [0.0] * n
        apart = [1500.0] * 100 + [1900.0] * 100
        log = make_flight_log(
            {
                "RCOU": build_series(0.0, 10.0, C1=apart, C2=[1500.0] * n, C3=[1500.0] * n, C4=[1500.0] * n),
                "ATT": build_series(
                    0.0, 10.0, DesRoll=zero, Roll=zero[:100] + [roll] * 100, DesPitch=zero, Pitch=zero
                ),
            }
        )
        return [f.title for f in MotorsCheck().run(log)]

    assert "Motor output imbalance" in titles(5.0)
    assert "Motor output imbalance" not in titles(90.0)


def test_critical_imbalance(monkeypatch):
    # C1 mean ~1950 vs others ~1500 -> spread ~450 PWM (>400) -> CRITICAL.
    recs = build_series(
        0.0,
        10.0,
        C1=[1950.0] * 50,
        C2=[1500.0] * 50,
        C3=[1500.0] * 50,
        C4=[1500.0] * 50,
    )
    findings = MotorsCheck().run(_log(recs))
    imb = [f for f in findings if "imbalance" in f.title.lower()]
    assert imb, "expected an imbalance finding"
    assert imb[0].severity == Severity.CRITICAL
    assert imb[0].evidence.samples["mean_C1"] == 1950.0
    assert imb[0].evidence.samples["imbalance_pwm"] >= 400.0
    # 9118_3: a board mounted backwards; the average of three failed takeoffs is no fault of its own
    tip = imb[0].model_copy(update={"title": TIP_OVER_TITLE})
    monkeypatch.setattr("ardupilot_mcp.checks.motors._tip_over_finding", lambda log: tip)
    (imb,) = [f for f in MotorsCheck().run(_log(recs)) if "imbalance" in f.title.lower()]
    assert imb.severity == Severity.WARN


def test_saturation_with_all_pinned_is_a_warning():
    # All four motors pinned at 1990 -> 100% above 1950 -> a saturation warning each.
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
    assert all(f.severity == Severity.WARN for f in sat)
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
    assert [f.severity for f in findings if f.title == "Motor saturation (output C1)"] == [Severity.WARN]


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
    assert [f.title for f in sat] == ["Motor saturation (motor 1)"]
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


def test_a_small_yaw_output_is_much_for_a_craft_that_hovers_on_little_throttle():
    # Forum log 87353_2: 0.07 of yaw output on a throttle of 0.115.
    from tests.helpers import build_series

    def found(out=0.07, throttle=0.115, rate=0.0, seconds=30):
        n = seconds * 10
        yaw = out if isinstance(out, list) else [out] * n
        rec = build_series(0.0, 10.0, YOut=yaw, Y=[rate] * n, YDes=[0.0] * n, AOut=[throttle] * n)
        log = make_flight_log({"RATE": rec}, params={"FRAME_CLASS": 1})
        return [f for f in MotorsCheck().run(log) if f.title.startswith("Yaw imbalance")]

    (f,) = found()
    assert f.severity == Severity.WARN and f.evidence.samples["yaw_out_median"] == 0.07
    assert "1.9 times the thrust of the other" in f.explanation  # (1 + 0.304) / (1 - 0.304)
    assert not found(throttle=0.3)  # the same output on a heavier craft
    assert not found(out=[0.07, -0.07] * 150)  # corrects both ways
    assert not found(rate=20.0)  # it is turning
    assert not found(seconds=8)


def _spin_log(spin_at_s, flights=((0.0, 10.0),)):
    # Benchmark log 144952_0: a props-out quad on FRAME_TYPE 1; 1.1 s after each takeoff the yaw
    # demand and output went positive while the copter yawed negative, up to 193 deg/s.
    t = [i * 0.02 for i in range(int(max(end for _, end in flights) / 0.02))]
    y, yd, yo = [], [], []
    for s in t:
        spinning = any(
            a <= s - start < a + 1.0 for start, a in zip((f[0] for f in flights), spin_at_s, strict=True)
        )
        y.append(-150.0 if spinning else 0.0)
        yd.append(60.0 if spinning else 0.0)
        yo.append(0.4 if spinning else 0.0)
    rate = build_series(0.0, 50.0, Y=y, YDes=yd, YOut=yo)
    rcou = build_series(0.0, 50.0, **{f"C{n}": [1500.0] * len(t) for n in range(1, 5)})
    ev = []
    for start, end in flights:
        ev += [{"TimeUS": int(start * 1e6), "Id": 10}, {"TimeUS": int(end * 1e6) - 20_000, "Id": 11}]
    return make_flight_log({"RCOU": rcou, "RATE": rate, "EV": ev}, params={"FRAME_CLASS": 1, "FRAME_TYPE": 1})


def _spin(log):
    return [
        f for f in MotorsCheck().run(log) if f.title == "Yaw spin against the controller right after takeoff"
    ]


def test_a_yaw_spin_against_the_controller_at_takeoff_is_critical():
    (f,) = _spin(_spin_log([1.0]))
    assert f.severity == Severity.CRITICAL
    assert f.evidence.time_start_s is not None and 0.9 <= f.evidence.time_start_s <= 1.2
    assert f.evidence.samples["peak_yaw_rate_dps"] == 150
    assert "FRAME_TYPE 1, X" in f.explanation


def test_a_yaw_spin_later_in_flight_is_not_a_reversed_frame():
    assert _spin(_spin_log([6.0])) == []


def test_a_reversed_frame_spins_in_every_flight():
    two = ((0.0, 5.0), (10.0, 15.0))
    assert len(_spin(_spin_log([1.0, 1.0], two))) == 1
    assert _spin(_spin_log([1.0, 3.5], two)) == []  # the second flight took off cleanly


def _hover_log(out, tho=0.4, lean=0.0, height=5.0, width=1, peaks=0, **params):
    """20 s in the air at ``out`` of the output range on every motor."""
    n = 200
    pwm = [(1000.0 + 1000.0 * out) / width] * n
    return make_flight_log(
        {
            "RCOU": build_series(
                0.0, 10.0, C1=pwm, C2=pwm[:20] + [1950.0] * peaks + pwm[20 + peaks :], C3=pwm, C4=pwm
            ),
            "CTUN": build_series(0.0, 10.0, ThO=[tho] * n, CRt=[0.0] * n),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [height] * (n - 10)),
            "ATT": build_series(0.0, 10.0, Roll=[lean] * n, Pitch=[0.0] * n),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 500_000, "Id": 28}],
        },
        params={"FRAME_CLASS": 1, "FRAME_TYPE": 1, "MOT_THST_HOVER": 0.35, **params},
        vehicle_kind="copter",
    )


CURVE = {"MOT_SPIN_MIN": 0.15, "MOT_SPIN_MAX": 0.95, "MOT_THST_EXPO": 0.65}


def test_outputs_left_on_motors_the_frame_does_not_have_do_not_count():
    # Forum log 132001_0: a quad with outputs 5 to 8 still set to motors 5 to 8, which log 0.
    log = _hover_log(0.80, **CURVE, **{f"SERVO{n}_FUNCTION": 32 + n for n in range(1, 9)})
    msgs = {m: log.get(m) for m in ("CTUN", "BARO", "ATT", "EV")}
    msgs["RCOU"] = [{**r, "C5": 0.0, "C6": 0.0, "C7": 0.0, "C8": 0.0} for r in log.get("RCOU")]
    spare = make_flight_log(msgs, params=dict(log.params), vehicle_kind="copter")
    assert MotorsCheck._motor_channels(spare)[0] == ["C1", "C2", "C3", "C4"]
    assert _under(spare)[0].title == "Underpowered: hovers at 71% of its thrust"


def test_an_overpowered_copter_whose_outputs_were_raised_gives_both_numbers():
    # Forum log 126130_0: CTUN.ThO 0.10, but the firmware doubles it because the barometer reads half the pressure.
    def text(out):
        log = _hover_log(out, tho=0.09, **CURVE)
        return next(f for f in MotorsCheck().run(log) if f.title.startswith("Overpowered")).explanation

    assert "give 22% of their full thrust" in text(0.45) and "of their full thrust" not in text(0.28)


def _under(log):
    return [f for f in MotorsCheck().run(log) if f.title.startswith("Underpowered")]


def test_a_hover_that_takes_most_of_the_thrust_is_underpowered_whatever_the_parameter_says():
    # Forum log 130636_1: CTUN.ThO 0.52 and MOT_THST_HOVER 0.58, but the outputs at 80% of their range give 71% of the thrust.
    (f,) = _under(_hover_log(0.80, tho=0.52, **CURVE))
    assert f.severity == Severity.WARN and f.title == "Underpowered: hovers at 71% of its thrust"
    assert f.evidence.samples["hover_throttle"] == 0.71 and "CTUN.ThO reads 0.52" in f.explanation
    assert "MOT_THST_HOVER 0.35: the firmware takes both before it raises the outputs" in f.explanation
    (oneshot,) = _under(_hover_log(0.80, tho=0.52, width=8, **CURVE))  # 47139_1: pulses of 125 to 250 us
    assert oneshot.title == f.title
    assert (
        _under(_hover_log(0.80, tho=0.52, **CURVE | {"FRAME_CLASS": 8})) == []
    )  # its motors 1 to 4 are vanes


def test_a_high_hover_parameter_alone_is_not_underpowered():
    # Forum log 134888_0: 0.65 in the parameter, 0.33 flown. 119564_0 never hovered with its 0.69.
    assert _under(_hover_log(0.55, MOT_THST_HOVER=0.69, **CURVE)) == []
    assert _under(_hover_log(0.80, height=0.5, MOT_THST_HOVER=0.69, **CURVE)) == []


def test_a_lean_takes_thrust_and_is_no_hover():
    assert _under(_hover_log(0.80, lean=25.0, **CURVE)) == []


def test_without_the_thrust_curve_the_throttle_output_counts():
    (f,) = _under(_hover_log(0.80, tho=0.70))
    assert f.title == "Underpowered: hovers at 70% throttle" and "CTUN.ThO" in f.explanation
    assert _under(_hover_log(0.80, tho=0.50)) == []


def test_a_hover_over_the_usual_range_or_with_motors_at_their_maximum_has_little_headroom():
    from ardupilot_mcp.checks.motors import LITTLE_HEADROOM_TITLE

    (f,) = _under(_hover_log(0.74, **CURVE))  # 90489_0: 61%, just over ArduPilot's 0.2-0.6
    assert f.title == "Underpowered: hovers at 61% of its thrust" and f.evidence.samples["threshold"] == 0.6

    def little(out, peaks):
        log = _hover_log(out, peaks=peaks, **CURVE)
        return [f for f in MotorsCheck().run(log) if f.title.startswith(LITTLE_HEADROOM_TITLE)]

    (f,) = little(0.70, 30)  # 55480_0
    assert f.severity == Severity.WARN and f.evidence.samples["at_max_share"] >= 0.1
    assert little(0.70, 0) == [] and little(0.70, 4) == []  # a short correction
    assert little(0.55, 30) == []  # thrust to spare: that one motor is the question, not the weight
    (f,) = little(0.715, 2)  # 141765_0: at 57% a moment at the maximum is enough
    assert f.evidence.samples["at_max_share"] == 0.01 and "and for 1.0% of the flight" in f.explanation
    assert little(0.715, 0) == []  # 62426_0: at 55% and never at a maximum


def test_an_uncalibrated_esc_range_leaves_out_the_hover_share(monkeypatch):
    # Forum log 115162_0: ESCs that sleep up to 49% give another thrust than the outputs say.
    from ardupilot_mcp.checks import motors
    from ardupilot_mcp.checks.util import make_finding

    asleep = make_finding("motors", Severity.WARN, "Motors stand still", "", message_types=["RCOU"])
    assert len(_under(_hover_log(0.80, **CURVE))) == 1
    monkeypatch.setattr(motors, "_esc_range_finding", lambda log, channels: asleep)
    found = MotorsCheck().run(
        _hover_log(
            0.80, SERVO1_FUNCTION=33, SERVO2_FUNCTION=34, SERVO3_FUNCTION=35, SERVO4_FUNCTION=36, **CURVE
        )
    )
    assert asleep in found and not [f for f in found if "hovers at" in f.title]


def test_a_motor_function_on_a_second_output_counts_once():
    # Forum log 90552_1: motors 1 to 4 again on outputs 15 to 18, which RCOU does not have.
    mirrored = {f"SERVO{n}_FUNCTION": 33.0 + (n - 1) % 14 for n in (1, 2, 3, 4, 15, 16, 17, 18)}
    log = _hover_log(0.80, **CURVE, **mirrored)
    assert MotorsCheck()._motor_channels(log) == (["C1", "C2", "C3", "C4"], True)
    assert len(_under(log)) == 1


def _takeoff(
    *, sign, flown_m=0.3, angle_p=6.0, seconds=6.0, turned_round=False, swung=False, settling=0, fought=False
):
    """A copter lifting off with a small tilt; ``sign`` -1 makes its pitch correction act backwards.

    ``settling``: so many first ATT samples lie 40 degrees off. ``turned_round``: from 50 ms after 25 degrees the output pushes the other way, as past the tumble.
    """
    n, dt = int(seconds * 100), 0.01
    pitch, rate, out = np.zeros(n), np.zeros(n), np.zeros(n)
    first = 200 if fought else 1
    pitch[first - 1] = 1.0
    for i in range(first, n):
        out[i] = np.clip(0.004 * (-angle_p * pitch[i - 1] - rate[i - 1]), -1.5, 1.5)
        rate[i] = rate[i - 1] + dt * sign * 900.0 * out[i]
        pitch[i] = np.clip(pitch[i - 1] + dt * rate[i], -85, 85)
    zero = np.zeros(n)
    if turned_round:
        over = int(np.flatnonzero(np.abs(pitch) > 25.0)[0]) + 5
        out[over:] = -out[over:]
        if swung:
            rate[over - 60 : over - 50] = -40.0
    roll_rate, roll_out = zero.copy(), zero.copy()
    if fought:
        roll_rate[10:31], roll_out[10:31] = 300.0, -0.5
    shown = pitch.copy()
    shown[:settling] = -40.0
    msgs = {
        "RATE": build_series(
            0.0,
            100.0,
            R=roll_rate,
            ROut=roll_out,
            P=rate,
            POut=out,
            Y=zero,
            YOut=zero,
            YDes=zero,
            AOut=zero + 0.2,
        ),
        "ATT": build_series(0.0, 100.0, Roll=zero, DesRoll=zero, Pitch=shown, DesPitch=zero),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [flown_m] * (n // 10 - 10)),
        "RCOU": build_series(0.0, 10.0, **{f"C{k}": [1050.0] * (n // 10) for k in range(1, 5)}),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    log = make_flight_log(msgs, params={"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0}, vehicle_kind="copter")
    return [f for f in MotorsCheck().run(log) if f.title == TIP_OVER_TITLE]


def test_a_copter_tipped_over_by_its_own_correction_at_takeoff_is_critical():
    # Forum logs 105866, 69283, 25187 (motor order) and 56965 (AHRS_ORIENTATION).
    (f,) = _takeoff(sign=-1)
    assert f.severity == Severity.CRITICAL
    assert "AHRS_ORIENTATION" in f.explanation and "FRAME_TYPE 1" in f.explanation


def test_a_tip_over_tells_what_the_craft_did_just_before_it():
    # Forum log 71298_2: it thrashed at 600 deg/s in roll and pitch 2 s before it tipped.
    (f,) = _takeoff(sign=-1, fought=True)
    assert (
        "had fought its controller before, between 0.1 and 0.3 s, at up to 300 deg/s in roll against"
        in f.explanation
    )
    assert "had fought" not in _takeoff(sign=-1)[0].explanation


def test_a_tip_over_whose_output_turned_round_right_after_it_still_counts():
    # Forum log 9118_3: at 10 Hz the last sample within the lag came after the tumble.
    (f,) = _takeoff(sign=-1, turned_round=True)
    assert f.severity == Severity.CRITICAL and f.evidence.samples["opposing_output"] >= 0.4
    # 122589_0 and 127808_0: the craft had swung back the other way within the last second, so its correction works.
    assert _takeoff(sign=-1, turned_round=True, swung=True) == []


def test_an_attitude_still_settling_at_the_start_does_not_hide_the_tip_over():
    # Forum log 62779_0 starts armed, with the pitch 40 degrees off for its first samples.
    (f,) = _takeoff(sign=-1, settling=20)
    assert f.severity == Severity.CRITICAL and f.evidence.time_start_s > 0.2
    assert _takeoff(sign=1, settling=20) == []


def test_a_correction_that_works_or_a_copter_that_flew_is_not_a_wrong_setup():
    assert _takeoff(sign=1) == []
    assert _takeoff(sign=-1, flown_m=5.0) == []


def test_a_tip_over_that_falls_at_the_hardest_driven_motor_names_it():
    # Forum log 89417_0: motor 2 gave little thrust; the quad rolled left and pitched up onto it.
    def tipped(roll_dps, c2, rpm=None, **params):
        n = 20
        ramp = [i / n for i in range(n)]
        msgs = {
            "RATE": build_series(0.0, 10.0, R=[roll_dps * r for r in ramp], P=[50.0 * r for r in ramp]),
            "RCOU": build_series(
                0.0,
                10.0,
                C1=[1600.0 - 400 * r for r in ramp],
                C2=[1600.0 + (c2 - 1600.0) * r for r in ramp],
                C3=[1650.0] * n,
                C4=[1680.0] * n,
            ),
        }
        if rpm:
            msgs["ESC"] = interleave_instances(
                "Instance", {i: build_series(0.0, 10.0, RPM=[r] * n) for i, r in rpm.items()}
            )
        params |= {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
        found = _tipped_toward(make_flight_log(msgs, params=params, vehicle_kind="copter"), 0.0, 1.9)
        return found and found[0]

    assert tipped(-60.0, 1950.0) == 2
    assert tipped(0.0, 1950.0) is None  # it fell backwards, between two motors
    assert tipped(-60.0, 1600.0) is None  # the correction went to another motor: a wrong motor order
    # The speed is logged under the output's number. A propeller as fast as the others: something held the craft down.
    assert tipped(-60.0, 1950.0, {0: 6000.0, 1: 6200.0, 2: 6000.0, 3: 6000.0}) is None
    assert tipped(-60.0, 1950.0, {0: 6000.0, 1: 300.0, 2: 6000.0, 3: 6000.0}) == 2
    assert (
        tipped(-60.0, 1950.0, {0: 6000.0, 1: 11000.0, 2: 6000.0, 3: 6000.0}) == 2
    )  # it had thrown its propeller


def test_a_quadplane_that_turns_slowly_but_steadily_against_the_controller_at_takeoff():
    # Forum log 20896_0: an X frame whose arms twist; 68 deg/s for 3 s after liftoff.
    def run(seconds, **params):
        n = 500
        spin = [1.0 if 0.5 <= i * 0.02 < 0.5 + seconds else 0.0 for i in range(n)]
        cols = {
            "Y": [-70.0 * s for s in spin],
            "YDes": [70.0 * s for s in spin],
            "YOut": [0.45 * s for s in spin],
        }
        msgs = {"RATE": build_series(0.0, 50.0, **cols), "EV": [{"TimeUS": 0, "Id": 10}]}
        params = {"Q_ENABLE": 1.0, "Q_FRAME_CLASS": 1.0, "Q_FRAME_TYPE": 1.0, **params}
        return [
            f.title for f in MotorsCheck().run(make_flight_log(msgs, params=params, vehicle_kind="plane"))
        ]

    assert run(3.0) == ["Yaw spin against the controller right after takeoff"]
    assert run(0.6) == []
    assert run(3.0, Q_FRAME_CLASS=7.0) == []  # a tricopter yaws with a servo
    assert run(3.0, Q_TILT_ENABLE=1.0, Q_TILT_TYPE=2.0) == []
    assert run(3.0, Q_TILT_MASK=3.0, Q_TILT_TYPE=2.0) == []  # before 4.2 there was no Q_TILT_ENABLE
    assert run(3.0, Q_TILT_ENABLE=1.0, Q_TILT_TYPE=0.0) != []  # these tilt only to fly forward
    assert run(3.0, Q_ENABLE=0.0) == []


def test_a_level_copter_that_spins_against_its_yaw_output_in_flight():
    # Forum log 101517_0: the mount of motor 4 came loose and turned on its arm.
    def run(rate=230.0, throttle=0.3, tilt=5.0, pushing=0.0):
        n = 1000
        spin = np.array([1.0 if 12.0 <= i * 0.02 < 13.8 else 0.0 for i in range(n)])
        zero = np.zeros(n)
        msgs = {
            "RATE": build_series(
                0.0, 50.0, Y=rate * spin, YDes=-70.0 * spin, YOut=-1.0 * spin, AOut=zero + throttle
            ),
            "ATT": build_series(0.0, 50.0, Roll=tilt * spin, DesRoll=zero, Pitch=zero, DesPitch=zero),
            "RCOU": build_series(
                0.0, 50.0, **{f"C{k}": 1150.0 + pushing * (k < 3) * spin for k in range(1, 5)}
            ),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"FRAME_CLASS": 1, "FRAME_TYPE": 1}, vehicle_kind="copter")
        return [(f.title, f.severity) for f in MotorsCheck().run(log)]

    assert run() == [(SPIN_IN_FLIGHT_TITLE, Severity.CRITICAL)]
    assert run(rate=40.0) == []
    assert run(throttle=0.05) == []  # motors near idle have no torque to yaw with
    assert run(tilt=60.0) == []  # the attitude is lost already
    # 96442_0 came down with the throttle at zero, and the yaw correction alone drove two motors up.
    assert (SPIN_IN_FLIGHT_TITLE, Severity.CRITICAL) in run(throttle=0.0, pushing=450.0)


def test_a_spin_with_one_motor_alone_at_its_maximum_names_that_motor():
    # Forum log 98067_0: motor 4 pinned while the others had room. In 128873_2 (twisted mounts) both motors of one spin
    # direction rose together and none reached its maximum.
    def run(*pwm, n=1000):
        spin = np.array([1.0 if 12.0 <= i * 0.02 < 13.8 else 0.0 for i in range(n)])
        zero = np.zeros(n)
        msgs = {
            "RATE": build_series(
                0.0, 50.0, Y=97.0 * spin, YDes=-80.0 * spin, YOut=-0.7 * spin, AOut=zero + 0.4
            ),
            "ATT": build_series(0.0, 50.0, Roll=zero, DesRoll=zero, Pitch=zero, DesPitch=zero),
            "RCOU": build_series(
                0.0, 50.0, **{f"C{k + 1}": 1500.0 + (v - 1500.0) * spin for k, v in enumerate(pwm)}
            ),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"FRAME_CLASS": 1, "FRAME_TYPE": 1}, vehicle_kind="copter")
        (f,) = [x for x in MotorsCheck().run(log) if x.title == SPIN_IN_FLIGHT_TITLE]
        return f

    dead = run(1560.0, 1540.0, 1500.0, 1950.0)
    assert dead.evidence.samples["pinned_motor"] == 4
    assert "Motor 4 (C4) alone" in dead.explanation and dead.recommendation.startswith("Check motor 4 first")
    assert (
        "pinned_motor" not in run(1200.0, 1150.0, 1950.0, 1915.0).evidence.samples
    )  # a yaw correction and no failure
    back = run(
        1560.0, 1540.0, 1500.0, 1950.0, n=5000
    )  # 54786_0: it flew on for minutes, another motor failed later
    assert back.severity == Severity.WARN and "flew on for 86 s" in back.explanation
    assert "pinned_motor" not in back.evidence.samples
    for pwm in (
        (1200.0, 1150.0, 1650.0, 1620.0),
        (1200.0, 1150.0, 1950.0, 1950.0),
    ):  # a mount; no yaw power left
        twisted = run(*pwm)
        assert "pinned_motor" not in twisted.evidence.samples and "mount or arm" in twisted.explanation


def test_a_hover_below_the_firmwares_hover_floor_is_overpowered():
    def found(out, **params):
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[out] * 200, CRt=[0.0] * 200),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [5.0] * 190),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params=params, vehicle_kind="copter")
        return [f for f in MotorsCheck().run(log) if f.title.startswith("Overpowered")]

    (new,), (old,) = found(0.06), found(0.06, PSC_ACCZ_P=0.5, PSC_ACCZ_I=1.0)
    assert new.title == "Overpowered: hovers at 6% throttle" and found(0.12) == []
    # Renamed in 4.7, and counted in tenths there.
    assert "PSC_D_ACC_P to about 0.013 and PSC_D_ACC_I to about 0.025" in new.recommendation
    assert "PSC_ACCZ_P to about 0.12 and PSC_ACCZ_I to about 0.25" in old.recommendation
    oldest = found(0.06, RATE_RLL_P=0.15, RATE_PIT_P=0.15, ACCEL_Z_P=0.5, ACCEL_Z_I=1.0)[0].recommendation
    assert "lower RATE_RLL_P and RATE_PIT_P" in oldest and "ATC_RAT" not in oldest  # up to Copter 3.3
    assert "ACCEL_Z_P to about 0.12 and ACCEL_Z_I to about 0.25" in oldest
    assert "PSC_ACCZ_P is 0.5, 4.0 times what the initial setup gives it" in old.explanation
    assert "times what the initial" not in found(0.06, PSC_ACCZ_P=0.13, PSC_ACCZ_I=0.26)[0].explanation


def _quadplane_hover(out, *, speed=1.0, mode=19, alt=10.0, n=200, **params):
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "QTUN": build_series(0.0, 10.0, ThO=[out] * n, CRt=[0.0] * n),
        "BARO": build_series(0.0, 10.0, Alt=[alt] * n),
        "GPS": build_series(0.0, 10.0, Spd=[speed] * n),
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
    }
    log = make_flight_log(messages, params={"Q_ENABLE": 1.0, **params}, vehicle_kind="plane")
    return [f for f in MotorsCheck().run(log) if f.title.startswith("Underpowered")]


def test_a_quadplane_without_hover_margin_is_underpowered():
    # Forum log 136346_0: 0.85 in QLOITER while Q_M_THST_HOVER still says 0.50.
    (f,) = _quadplane_hover(0.85, Q_M_THST_HOVER=0.5)
    assert f.severity == Severity.WARN and f.title == "Underpowered: hovers at 85% throttle"
    assert not _quadplane_hover(0.60)
    assert not _quadplane_hover(0.26, Q_M_THST_HOVER=0.66)  # a leftover learned value (142017_0)


def test_lift_motors_working_hard_outside_a_hover_say_nothing_about_the_margin():
    assert not _quadplane_hover(0.79, speed=13.0)  # 137162_0
    assert not _quadplane_hover(0.85, mode=5)  # assisting the wing in FBWA
    assert not _quadplane_hover(0.85, alt=0.2)
    assert not _quadplane_hover(0.85, n=20)


def _lift_motors(at_max_s, *, others=1530.0, mode=17, function=36, roll=0.0, climb=0.0):
    # Forum log 140119_0: a tricopter QuadPlane whose centre of gravity sits over the rear motor.
    n = 400
    high = int(at_max_s * 20)
    rear = [2000.0] * high + [1700.0] * (n - high)
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "RCOU": build_series(0.0, 20.0, C3=[others] * n, C4=rear, C5=[others] * n, C6=[1900.0] * n),
        "ATT": build_series(0.0, 20.0, Roll=[roll] * n, Pitch=[0.0] * n),
        "BARO": build_series(0.0, 20.0, Alt=[0.1 * (i % 2) + climb * i / 20 for i in range(n)]),
    }
    params = {
        "Q_ENABLE": 1.0,
        "Q_FRAME_CLASS": 7.0,
        "Q_M_PWM_MIN": 1000.0,
        "Q_M_PWM_MAX": 2000.0,
        "Q_M_SPIN_MAX": 1.0,
        "SERVO3_FUNCTION": 34.0,
        "SERVO4_FUNCTION": float(function),
        "SERVO5_FUNCTION": 33.0,
        "SERVO6_FUNCTION": 39.0,  # the yaw servo, not a motor
    }
    log = make_flight_log(messages, params=params, vehicle_kind="plane")
    return [f for f in MotorsCheck().run(log) if f.title.startswith("Lift motor")]


def test_one_lift_motor_held_at_its_maximum_is_reported():
    (f,) = _lift_motors(12.0)
    assert f.severity == Severity.CRITICAL and f.title.startswith("Lift motor 4 held")
    assert 11.8 < f.evidence.samples["at_max_s"] <= 12.0 and f.evidence.samples["others_level"] == 0.53
    assert not _lift_motors(2.7)  # a correction (103274_1)
    assert not _lift_motors(12.0, others=1850.0)  # all of them near the top: no margin, not one corner
    assert not _lift_motors(12.0, mode=5)
    assert _lift_motors(12.0, roll=20.0) and not _lift_motors(12.0, roll=179.0)  # 145153_0: on its back


def test_a_lift_motor_at_its_maximum_in_a_climb_brought_nothing_down():
    # Forum log 89325_0: 8 m up in 6 s with the rear motor at its maximum; the crash came with the next transition.
    (f,) = _lift_motors(6.2, climb=1.3)
    assert f.severity == Severity.WARN and "still climbed 8 m" in f.explanation
    assert "lets it drop" not in f.explanation
    for rate in (0.1, -1.0):  # it stays where it is, or sinks
        (f,) = _lift_motors(6.2, climb=rate)
        assert f.severity == Severity.CRITICAL and "lets it drop" in f.explanation


def _lift_headroom(share, *, others=1580.0, climb=0.0, speed=1.0, mode=18, flying=1, **pwm):
    """A quad QuadPlane in a VTOL mode, motor 2 at its maximum ``share`` of every two seconds."""
    n = 400
    high = [1950.0 if i % 20 < share * 20 else 1800.0 for i in range(n)]
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "RCOU": build_series(0.0, 10.0, C5=[others] * n, C6=high, C7=[others] * n, C8=[others] * n),
        "QTUN": build_series(0.0, 10.0, ThO=[0.5] * n, CRt=[climb] * n),
        "GPS": build_series(0.0, 10.0, Spd=[speed] * n),
        "STAT": build_series(0.0, 10.0, isFlying=[flying] * n),
    }
    params = {
        "Q_ENABLE": 1.0,
        "Q_FRAME_CLASS": 1.0,
        "Q_M_PWM_MIN": 1000.0,
        "Q_M_PWM_MAX": 2000.0,
        "Q_M_SPIN_MAX": 0.95,
    }
    params |= {f"SERVO{4 + k}_FUNCTION": 32.0 + k for k in (1, 2, 3, 4)} | pwm
    log = make_flight_log(messages, params=params, vehicle_kind="plane")
    return [f for f in MotorsCheck().run(log) if "headroom in the hover" in f.title]


def test_the_lift_motors_of_an_older_quadplane_have_their_own_range():
    # Forum log 45313_0 (Plane 3.9): Q_M_PWM_MIN and _MAX at 0, RC3 from 1102 to 1926.
    old = {"Q_M_PWM_MIN": 0.0, "Q_M_PWM_MAX": 0.0, "RC3_MIN": 1102.0, "RC3_MAX": 1926.0}
    assert len(_lift_headroom(0.5, **old, Q_THR_MIN_PWM=1000.0, Q_THR_MAX_PWM=2000.0)) == 1
    # On a range up to 2200 the same 1950 us is no maximum.
    assert _lift_headroom(0.5, **old, Q_THR_MIN_PWM=1000.0, Q_THR_MAX_PWM=2200.0) == []


def test_a_lift_motor_at_its_maximum_for_much_of_the_hover_has_no_headroom():
    # Forum log 91975_0: motor 2 at its maximum for 49% of the hover, the others at 60%.
    (f,) = _lift_headroom(0.5)
    assert f.severity == Severity.WARN
    assert f.title == "No thrust headroom in the hover: lift motor 2 at its maximum 50% of the time"
    assert f.evidence.samples["motor"] == 2.0 and "output C6" in f.explanation
    # All four at the limit: none of them is the odd one out.
    (f,) = _lift_headroom(1.0, others=1950.0)
    assert "lift motors 1 and 2 and 3 and 4 at their maximum" in f.title
    assert "move the balance" not in (f.recommendation or "")


def test_a_lift_motor_at_its_maximum_now_and_then_or_outside_a_hover_is_no_missing_headroom():
    assert not _lift_headroom(0.1)  # 144992_0, 136161_0: corrections
    assert not _lift_headroom(0.5, climb=2.0)
    assert not _lift_headroom(0.5, speed=13.0)
    assert not _lift_headroom(0.5, mode=5)  # assisting the wing in FBWA
    assert not _lift_headroom(0.5, flying=0)  # on the ground


def _little_lift(hover=1780.0, peaks=2, alt=5.0, **changed):
    """A quad QuadPlane in QHOVER, all lift motors at ``hover`` and motor 2 at its maximum for ``peaks`` of 20 samples."""
    n = 400
    out = {f"C{c}": [hover] * n for c in (5, 7, 8)}
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": 18}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "RCOU": build_series(0.0, 10.0, C6=[1950.0 if i % 20 < peaks else hover for i in range(n)], **out),
        "QTUN": build_series(0.0, 10.0, ThO=[0.5] * n, CRt=[0.0] * n),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [alt] * (n - 10)),
        "ATT": build_series(0.0, 10.0, Roll=[1.0] * n, Pitch=[1.0] * n),
        "GPS": build_series(0.0, 10.0, Spd=[1.0] * n),
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
    }
    params = {"Q_ENABLE": 1.0, "Q_FRAME_CLASS": 1.0, "Q_M_PWM_MIN": 1000.0, "Q_M_PWM_MAX": 2000.0}
    params |= {"Q_M_SPIN_MIN": 0.15, "Q_M_SPIN_MAX": 0.95, "Q_M_THST_EXPO": 0.65}
    params |= {f"SERVO{4 + k}_FUNCTION": 32.0 + k for k in (1, 2, 3, 4)} | changed
    log = make_flight_log(messages, params=params, vehicle_kind="plane")
    return [f for f in MotorsCheck().run(log) if f.title.startswith("Little thrust headroom")]


def test_a_quadplane_that_hovers_high_and_touches_a_motors_maximum_has_little_headroom():
    # Forum log 27180_0: 57% of the lift thrust in the hover, a motor at its maximum in 10% of it, and it sinks whenever it yaws.
    (f,) = _little_lift()
    assert f.severity == Severity.WARN and "lift motors' thrust" in f.title
    assert f.evidence.samples == {"hover_throttle": 0.68, "at_max_share": 0.1}
    assert not _little_lift(peaks=0)  # high, but nothing ran out
    assert not _little_lift(hover=1550.0)  # corrections of a craft with thrust to spare
    assert not _little_lift(alt=0.5)
    assert not _little_lift(Q_TILT_MASK=3.0)  # tilted motors also drive it forward


def test_a_climb_that_a_closed_throttle_does_not_stop_is_lifted_by_the_minimum_output():
    def found(climb, out=0.0, height=9.0):
        n, k = 300, 200  # 10 Hz; the throttle closes at 20 s
        rise = [5.0 + height * min(1.0, max(0.0, (i - k) / 50)) for i in range(n)]
        msgs = {
            "CTUN": build_series(
                0.0, 10.0, ThO=[0.2] * k + [out] * 50 + [0.2] * 50, CRt=[0.0] * k + climb * 50 + [0.0] * 50
            ),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + rise[10:]),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"MOT_SPIN_MIN": 0.1}, vehicle_kind="copter")
        return [(f.title, f.severity) for f in MotorsCheck().run(log)]

    assert found([1.8]) == [(ZERO_CLIMB_TITLE, Severity.CRITICAL)]
    assert found([1.8], out=0.05) == []  # still asked for thrust
    assert found([6.0], height=3.0) == []  # 6 m/s coasts 1.8 m without any thrust
    assert found([-1.0], height=-4.0) == []


def test_a_dash_traded_for_height_is_not_lifted_by_the_minimum_output():
    n = 300
    rise = [5.0 + 9.0 * min(1.0, max(0.0, (i - 200) / 50)) for i in range(n)]

    def titles(speed):
        msgs = {
            "CTUN": build_series(
                0.0,
                10.0,
                ThO=[0.2] * 200 + [0.0] * 50 + [0.2] * 50,
                CRt=[0.0] * 200 + [1.8] * 50 + [0.0] * 50,
            ),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + rise[10:]),
            "GPS": build_series(0.0, 10.0, Spd=[speed] * n),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        return [f.title for f in MotorsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))]

    assert titles(1.0) == [ZERO_CLIMB_TITLE] and titles(15.0) == []  # 15 m/s is worth 11 m


def test_a_diagonal_that_works_harder_is_a_yaw_torque_and_takes_in_the_firmware_message():
    from ardupilot_mcp.checks.firmware import FirmwareVerdictsCheck
    from ardupilot_mcp.checks.motors import YAW_PAIR_TITLE
    from ardupilot_mcp.dedupe import merge_duplicates

    def run(c1, c2, c3, c4):
        rcou = build_series(0.0, 10.0, C1=[c1] * 100, C2=[c2] * 100, C3=[c3] * 100, C4=[c4] * 100)
        msg = [{"TimeUS": 5_000_000, "Message": "Yaw Imbalance 38%"}]
        params = {"FRAME_CLASS": 1, "FRAME_TYPE": 1}
        log = make_flight_log({"RCOU": rcou, "MSG": msg}, params=params, vehicle_kind="copter")
        found = merge_duplicates(MotorsCheck().run(log) + FirmwareVerdictsCheck().run(log))
        return [f.title for f in found]

    assert run(1502, 1456, 1218, 1210) == [YAW_PAIR_TITLE]  # forum log 98592_0
    # One motor far above its partner is one motor, and no yaw torque alone (83731_0); one that lags is none either (106052_0).
    assert run(1312, 1313, 1488, 1809) == ["Motor output imbalance", "Firmware reported a yaw imbalance"]
    assert run(1388, 1567, 1578, 1578) == ["Motor output imbalance", "Firmware reported a yaw imbalance"]
    # Motors 1 and 4 are the right side of an X quad: a matter of balance, so the message stands alone.
    assert run(1502, 1210, 1218, 1456) == ["Motor output imbalance", "Firmware reported a yaw imbalance"]


def test_the_spin_directions_of_six_and_eight_motors_are_told_apart():
    from ardupilot_mcp.checks.motors import YAW_PAIR_TITLE

    def run(frame, *outs):
        rcou = build_series(0.0, 10.0, **{f"C{i + 1}": [v] * 100 for i, v in enumerate(outs)})
        params = {"FRAME_CLASS": frame[0], "FRAME_TYPE": frame[1]}
        log = make_flight_log({"RCOU": rcou}, params=params, vehicle_kind="copter")
        (f,) = (f for f in MotorsCheck().run(log) if f.title.startswith("Motor output imbalance"))
        return f

    hexa = run((2, 1), 1619, 1363, 1614, 1371, 1372, 1614)  # forum log 99459_0
    assert hexa.title == YAW_PAIR_TITLE and "(motor 1, motor 3 and motor 6)" in hexa.explanation
    assert run((2, 0), 1281, 1568, 1340, 1547, 1557, 1327).title == YAW_PAIR_TITLE  # 53951_0
    assert run((3, 0), 1227, 1257, 1375, 1391, 1359, 1375, 1226, 1258).title == YAW_PAIR_TITLE  # 53229_0
    # A yaw torque and a weight off the middle: two motors work as hard, so none is blamed (60077_0).
    both = run((4, 1), 1591, 1690, 1520, 1597, 1609, 1676, 1499, 1613)
    assert both.title == "Motor output imbalance" and "motor 6 runs almost as hard" in both.explanation
    assert "89 PWM lies between the two spin directions" in both.explanation
    assert "102 PWM lies across the craft" in both.explanation and "single hot" not in both.recommendation
    front = run((1, 1), 1473, 1323, 1467, 1227)  # 35024_0: motors 1 and 3 are the front of an X quad
    assert "240 PWM lies across the craft, with the front side working harder" in front.explanation
    assert (
        "with the front right side" in run((1, 0), 1473, 1323, 1467, 1300).explanation
    )  # a plus: 1 right, 3 front
    # Motor 1 makes too little thrust: the mixer asks two thirds of what is missing from it, and takes a third from its opposite.
    weak = run((2, 1), 1700, 1400, 1550, 1550, 1550, 1550)
    assert (
        weak.title == "Motor output imbalance" and "a single hot motor, here motor 1" in weak.recommendation
    )


def test_motors_that_stand_still_until_half_output_have_an_uncalibrated_esc():
    """Forum log 115162_0: motors commanded from 7 to 50% with the vibration at rest, then all start at once."""

    def found(wake_at, params=None, rest=0.02, n=100):
        out = [1000.0] * 20 + [1080.0] * 30 + [1080.0 + 100 * (i + 1) for i in range(6)] + [1650.0] * (n - 56)
        msgs = {
            "RCOU": build_series(0.0, 10.0, **{f"C{c}": out for c in (1, 2, 3, 4)}),
            "VIBE": build_series(
                0.0, 10.0, **{f"Vibe{a}": [2.5 if u >= wake_at else rest for u in out] for a in "XYZ"}
            ),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        p = {"FRAME_CLASS": 1, "MOT_PWM_MIN": 1000, "MOT_PWM_MAX": 2000, **(params or {})}
        log = make_flight_log(msgs, params=p, vehicle_kind="copter")
        return [f.title for f in MotorsCheck().run(log) if "ESC range" in f.title]

    assert found(1550) == ["Motors stand still up to 48% output: ESC range not calibrated"]
    assert found(1080) == [] and found(1200) == []  # turning at idle; starting a little late
    assert found(9999) == []  # never starts: a bench run without a flight battery
    assert found(1550, {"MOT_PWM_TYPE": 6}) == []  # DShot has no range to learn
    assert found(1550, rest=0.5) == []  # shaken on the ground: nothing to compare with


def test_a_strong_yaw_bias_that_gusts_interrupt_is_still_one():
    def found(out):
        return [f for f in MotorsCheck().run(_yaw_log(out)) if f.title.startswith("Yaw imbalance")]

    (f,) = found([-0.3] * 80 + [0.1] * 20)  # 146551_0, 121620_0: past 0.12 in 75% of the flight, not in 90%
    assert f.explanation.startswith("For 75% of the flight") and f.evidence.samples["yaw_out_median"] == -0.3
    assert not found([-0.17] * 80 + [0.1] * 20)  # weak and not steady
    assert not found([-0.3] * 70 + [0.1] * 30)


def _quadplane_quad(
    yaw_out=0.0, *, outputs=(1500.0,) * 4, mode=19, speed=1.0, seconds=20.0, turning=0.0, **params
):
    n = int(seconds * 10)
    log = make_flight_log(
        {
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            "RATE": build_series(0.0, 10.0, YOut=[yaw_out] * n, YDes=[60.0] * n, Y=[turning] * n),
            "GPS": build_series(0.0, 10.0, Spd=[speed] * n, Status=[3] * n),
            "RCOU": build_series(0.0, 10.0, **{f"C{5 + i}": [v] * n for i, v in enumerate(outputs)}),
        },
        params={
            "Q_ENABLE": 1.0,
            "Q_FRAME_CLASS": 1.0,
            "Q_FRAME_TYPE": 1.0,
            "Q_M_PWM_MIN": 1000.0,
            "Q_M_PWM_MAX": 2000.0,
            **{f"SERVO{5 + i}_FUNCTION": 33.0 + i for i in range(4)},
            **params,
        },
        vehicle_kind="plane",
    )
    return [f.title.split(":")[0] for f in MotorsCheck().run(log)]


def test_a_quadplane_hover_shows_a_yaw_imbalance():
    assert _quadplane_quad(0.3) == ["Yaw imbalance"]  # 146551_0
    assert _quadplane_quad(0.3, mode=5) == []  # on the wing the rudder holds the heading
    assert _quadplane_quad(0.3, speed=15.0) == []
    assert _quadplane_quad(0.3, seconds=8.0) == []  # a few seconds of hover
    assert _quadplane_quad(0.3, Q_TILT_ENABLE=1.0, Q_TILT_TYPE=2.0) == []  # yaws by tilting its motors


def test_a_quadplane_hover_is_weighed_without_the_time_its_motors_spin_up():
    """Forum log 146414_0: isFlying is set before the lift motors carry the craft, with no yaw output yet."""

    def found(yaw_out, kind="plane"):
        idle, hover = 60, 200
        n = idle + hover
        log = make_flight_log(
            {
                "MODE": [{"TimeUS": 0, "ModeNum": 19 if kind == "plane" else 5}],
                "EV": [{"TimeUS": 0, "Id": 10}],
                "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
                "RATE": build_series(
                    0.0,
                    10.0,
                    YOut=[0.0] * idle + [yaw_out] * hover,
                    AOut=[0.05] * idle + [0.25] * hover,
                    YDes=[0.0] * n,
                    Y=[0.0] * n,
                ),
            },
            params={"Q_ENABLE": 1.0, "Q_FRAME_CLASS": 1.0, "Q_FRAME_TYPE": 1.0, "FRAME_CLASS": 1.0},
            vehicle_kind=kind,
        )
        return [f for f in MotorsCheck().run(log) if f.title.startswith("Yaw imbalance")]

    (f,) = found(-0.11)
    assert "a throttle of only 0.25" in f.explanation
    assert not found(-0.08)  # a third of the throttle
    assert not found(-0.11, "copter")  # a copter's landed flag clears at the liftoff


def test_a_craft_that_turns_the_same_way_at_every_takeoff_has_a_yaw_imbalance():
    """Forum log 146567_3: the output is too small and too short for the whole flight to show it."""

    def found(errors, *, out=-0.2, from_s=2.0, kind="plane", asked=(0.0,) * 4, **params):
        want, yaw, output, events, armed_s = [], [], [], [], 20
        for i, error in enumerate(errors):
            start = i * 30
            events += [{"TimeUS": start * 10**6, "Id": 10}, {"TimeUS": (start + armed_s) * 10**6, "Id": 11}]
            for step in range(300):
                turned = from_s <= step / 10.0 < from_s + 3.0
                want.append(-asked[i] if turned else 0.0)
                yaw.append(error - asked[i] if turned else 0.0)
                output.append((out if error > 0 else -out) if turned else 0.0)
        n = len(yaw)
        zero = [0.0] * n
        throttle = [0.35 if i % 300 < armed_s * 10 else 0.0 for i in range(n)]
        log = make_flight_log(
            {
                "MODE": [{"TimeUS": 0, "ModeNum": 19 if kind == "plane" else 5}],
                "EV": events,
                "STAT": build_series(0.0, 10.0, isFlying=[int(v > 0) for v in throttle]),
                "RATE": build_series(0.0, 10.0, YOut=output, AOut=throttle, YDes=zero, Y=zero),
                "ATT": build_series(
                    0.0,
                    10.0,
                    Yaw=[v % 360 for v in yaw],
                    DesYaw=[v % 360 for v in want],
                    **dict.fromkeys(("Roll", "DesRoll", "Pitch", "DesPitch"), zero),
                ),
            },
            params={
                "Q_ENABLE": 1.0,
                "Q_FRAME_CLASS": 1.0,
                "Q_FRAME_TYPE": 1.0,
                "FRAME_CLASS": 1.0,
                **params,
            },
            vehicle_kind=kind,
        )
        return [f for f in MotorsCheck().run(log) if f.title.startswith("Yaw imbalance")]

    (f,) = found([30.0, 40.0, 25.0])
    assert (
        f.severity == Severity.WARN and "In each of the 3 flights the craft turned clockwise" in f.explanation
    )
    assert f.evidence.samples["yaw_off_deg"] == 40.0 and f.evidence.time_start_s == 2.0
    assert "counter-clockwise away" in found([-30.0, -30.0])[0].explanation
    assert not found([30.0, 30.0], asked=[60.0, 60.0])  # it follows a commanded turn, 30 deg behind
    (lag,) = found([30.0, 30.0, 30.0], asked=[0.0, 60.0, 0.0])  # 91975_0: so in one of its flights
    assert "In 2 of the 3 flights" in lag.explanation and lag.evidence.samples["flights"] == 2
    assert len(found([30.0, 30.0], kind="copter")) == 1
    assert not found([30.0, -30.0])  # a gust: once each way
    assert not found([30.0, 5.0])  # one flight held its heading
    assert not found([30.0])  # one takeoff proves no pattern
    assert not found([30.0, 30.0], out=0.2)  # the output drives it: a commanded or reversed yaw
    assert not found([30.0, 30.0], out=-0.05)  # nothing fights it
    assert not found([30.0, 30.0], from_s=0.0)  # already off its target on the ground (98737_0)
    assert not found([30.0, 30.0], from_s=14.0)  # later in the flight
    assert not found([30.0, 30.0], Q_TILT_ENABLE=1.0, Q_TILT_TYPE=2.0)  # yaws by tilting its motors


def test_both_motors_of_one_spin_direction_at_their_maximum():
    title = "Motors 1 and 2 (one spin direction) held at maximum output"
    pinned = (1950.0, 1940.0, 1650.0, 1670.0)
    assert _quadplane_quad(outputs=pinned, mode=10, speed=36.0) == [title]  # 146571_0, a tailsitter in AUTO
    assert _quadplane_quad(outputs=pinned, seconds=4.0) == []  # a turn on the spot
    assert _quadplane_quad(outputs=pinned, mode=10, speed=36.0, turning=60.0) == []  # a long one
    assert _quadplane_quad(outputs=(1950.0, 1940.0, 1900.0, 1890.0)) == []  # all near the top: too heavy
    assert _quadplane_quad(outputs=(1950.0, 1650.0, 1940.0, 1670.0)) == []  # one side: a pitch or roll demand


def test_a_craft_eased_up_spins_seconds_after_the_landed_flag_cleared():
    # Forum log 26288_0: flagged as flying at 3.8 s, off the ground and spinning at 8.2 s.
    def run(rises_at):
        log = _spin_log([4.5])
        alt = [0.0 if i / 10.0 < rises_at else 3.0 for i in range(100)]
        baro = build_series(0.0, 10.0, Alt=alt)
        msgs = {m: log.get(m) for m in ("RCOU", "RATE", "EV")}
        return _spin(make_flight_log({**msgs, "BARO": baro}, params=log.params))

    assert len(run(4.0)) == 1 and "0.6 s after leaving the ground" in run(4.0)[0].explanation
    assert run(1.0) == []  # it had flown for seconds


def test_the_vanes_of_a_single_copter_are_no_motors():
    def found(c4, frame=8, pitch=20.0):
        n = 100
        log = make_flight_log(
            {
                "RCOU": build_series(0.0, 10.0, C1=[1350] * n, C4=c4, C5=[1500] * n, C6=[1500] * n),
                "ATT": build_series(
                    0.0,
                    10.0,
                    Roll=[0.0] * n,
                    DesRoll=[0.0] * n,
                    Pitch=[0.0] * 50 + [pitch] * 50,
                    DesPitch=[0.0] * n,
                ),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"FRAME_CLASS": frame, "SERVO4_MIN": 1040, "SERVO4_MAX": 1940}
            | {f"SERVO{o}_FUNCTION": 32 + o for o in (1, 4, 5, 6)},
            vehicle_kind="copter",
        )
        return [f.title for f in MotorsCheck().run(log)]

    stuck = [1490] * 50 + [1940] * 50
    assert found(stuck) == [f"Control flap on output 4 {VANE_TITLE}"]  # 84217_0
    assert found(stuck, pitch=2.0) == []  # it still holds the attitude
    assert found([1940] * 50 + [1700] * 50) == []  # at the end only while level
    assert VANE_TITLE not in " ".join(found(stuck, frame=1))
    # A telemetry log without the attitude targets.
    log = make_flight_log(
        {"RCOU": build_series(0.0, 10.0, C1=stuck), "ATT": build_series(0.0, 10.0, Roll=[0.0] * 100)},
        params={"FRAME_CLASS": 8, "SERVO1_FUNCTION": 33},
        vehicle_kind="copter",
    )
    assert MotorsCheck().execute(log).status == CheckStatus.RAN


def test_a_motor_is_called_by_its_number_and_not_by_its_output():
    # Forum log 56706_0: a hexa with motor 6 on output 4 and motor 4 on output 5.
    n = 50
    motors = {1: 5, 2: 3, 3: 2, 4: 6, 5: 4, 6: 1}  # output: motor
    rcou = build_series(0.0, 10.0, **{f"C{c}": [1950.0 if c == 4 else 1400.0] * n for c in motors})
    params = {"FRAME_CLASS": 2, "FRAME_TYPE": 1} | {f"SERVO{c}_FUNCTION": 32 + m for c, m in motors.items()}
    found = MotorsCheck().run(make_flight_log({"RCOU": rcou}, params=params, vehicle_kind="copter"))
    by_title = {f.title: f for f in found}
    assert "motor 6 (output C4) averages" in by_title["Motor output imbalance"].explanation
    assert "motor 6 (output C4)" in by_title["Motor output imbalance"].recommendation
    assert "Motor saturation (motor 6)" in by_title
