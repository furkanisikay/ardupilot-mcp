"""Tests for the thrust-loss check.

The output pattern is modelled on ArduCopter 4.6.3 SITL with SIM_ENGINE_FAIL=1,
SIM_ENGINE_MUL=0.55 on a quad plus frame: the firmware logged "Potential Thrust
Loss (2)" while C2 sat at 1950 us, C1 (the motor opposite it) at ~1521 us and C3/C4
at ~1557 us, sinking at full throttle output, about 10 degrees of requested lean.
"""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.checks.firmware import FirmwareVerdictsCheck
from ardupilot_mcp.checks.motors import MotorsCheck
from ardupilot_mcp.checks.thrust_loss import (
    ThrustLossCheck,
    corner_geometry,
    frame_geometry,
    motor_channel,
    not_that_motor,
    opposite_side,
    pwm_range,
    spin_pairs_at_limit,
)
from ardupilot_mcp.model import Severity
from ardupilot_mcp.motor_geometry import FRAME_GEOMETRY, FRAME_YAW
from ardupilot_mcp.timeline import build_timeline
from tests.helpers import build_series, make_flight_log

QUAD_PLUS = {"FRAME_CLASS": 1, "FRAME_TYPE": 0}
HOVER = (1591.0, 1591.0, 1591.0, 1591.0)
LOST_2 = (1521.0, 1950.0, 1557.0, 1557.0)


def _flight(
    outputs: tuple[float, float, float, float] = LOST_2,
    *,
    seconds: float = 3.0,
    thr_in: float = 1.5,
    thr_out: float = 1.0,
    climb: float = -2.0,
    des_roll: float = 9.7,
    roll: float = -5.0,
    msgs: list[tuple[float, str]] | None = None,
    extra: dict | None = None,
    params: dict | None = None,
) -> object:
    rate = 20.0
    n_hover, n_fault = 200, int(seconds * rate)
    cols = {f"C{i + 1}": [HOVER[i]] * n_hover + [outputs[i]] * n_fault for i in range(4)}
    rcou = build_series(0.0, rate, **cols)
    ctun = build_series(
        0.0,
        rate,
        ThI=[0.36] * n_hover + [thr_in] * n_fault,
        ThO=[0.36] * n_hover + [thr_out] * n_fault,
        CRt=[0.0] * n_hover + [climb] * n_fault,
    )
    att = build_series(
        0.0,
        rate,
        DesRoll=[0.2] * n_hover + [des_roll] * n_fault,
        Roll=[0.2] * n_hover + [roll] * n_fault,
        DesPitch=[0.1] * n_hover + [-2.5] * n_fault,
        Pitch=[0.1] * n_hover + [4.0] * n_fault,
    )
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 500_000, "Id": 28}]
    messages = {"RCOU": rcou, "CTUN": ctun, "ATT": att, "EV": ev}
    if msgs:
        messages["MSG"] = [{"TimeUS": int(t * 1e6), "Message": m} for t, m in msgs]
    messages.update(extra or {})
    return make_flight_log(messages, params={**QUAD_PLUS, **(params or {})}, vehicle_kind="copter")


def test_geometry_table_covers_the_common_frames():
    for key, count in {(1, 0): 4, (1, 1): 4, (2, 1): 6, (3, 1): 8, (14, 1): 10}.items():
        assert len(FRAME_GEOMETRY[key]) == count


def test_yaw_table_goes_with_the_geometry():
    assert set(FRAME_YAW) == set(FRAME_GEOMETRY)
    assert all(len(FRAME_YAW[k]) == len(FRAME_GEOMETRY[k]) for k in FRAME_GEOMETRY)
    assert FRAME_YAW[(1, 1)] == (1.0, 1.0, -1.0, -1.0)  # quad X: 1 and 2 turn counter-clockwise
    assert FRAME_YAW[(2, 1)] == (-1.0, 1.0, -1.0, 1.0, 1.0, -1.0)  # hexa X: 2, 4 and 5 do


def test_opposite_motor_follows_the_frame():
    plus = FRAME_GEOMETRY[(1, 0)]
    assert opposite_side(plus, 1) == [0]  # motor 2 (left) faces motor 1 (right)
    quad_x = FRAME_GEOMETRY[(1, 1)]
    assert opposite_side(quad_x, 0) == [1]  # front-right faces rear-left
    octaquad_x = FRAME_GEOMETRY[(4, 1)]
    assert len(opposite_side(octaquad_x, 0)) == 2  # a coaxial pair sits opposite


def test_unknown_frame_has_no_geometry():
    log = make_flight_log({}, params={"FRAME_CLASS": 6})  # heli
    assert frame_geometry(log) is None


def test_hover_without_fault_reports_nothing():
    assert ThrustLossCheck().run(_flight(HOVER)) == []


def test_signature_alone_is_warn_and_names_the_motor():
    [f] = ThrustLossCheck().run(_flight())
    assert f.severity == Severity.WARN
    assert f.evidence.samples["motor"] == 2
    assert "opposite motor (1)" in f.explanation
    assert f.evidence.time_start_s is not None and abs(f.evidence.time_start_s - 10.0) < 0.1


def test_firmware_message_is_critical_and_corroborated():
    log = _flight(msgs=[(11.0, "Potential Thrust Loss (2)")])
    [f] = ThrustLossCheck().run(log)
    assert f.severity == Severity.CRITICAL
    assert f.title == "Thrust loss on motor 2"
    assert f.evidence.samples["signature_motor"] == 2
    # The firmware check leaves this verdict to the thrust-loss check: one finding, not two.
    assert FirmwareVerdictsCheck().run(log) == []


def test_motb_thrust_boost_alone_is_critical():
    motb = build_series(0.0, 10.0, FailFlags=[2] * 100 + [3] * 20)
    [f] = ThrustLossCheck().run(_flight(HOVER, extra={"MOTB": motb}))
    assert f.severity == Severity.CRITICAL
    assert f.evidence.samples["thrust_boost_s"] > 1.0


def test_err_thrust_loss_alone_is_critical():
    err = [{"TimeUS": 11_000_000, "Subsys": 25, "ECode": 1}]
    [f] = ThrustLossCheck().run(_flight(HOVER, extra={"ERR": err}))
    assert f.severity == Severity.CRITICAL


def test_shorter_than_a_second_is_ignored():
    assert ThrustLossCheck().run(_flight(seconds=0.6)) == []


def test_climbing_is_not_thrust_loss():
    assert ThrustLossCheck().run(_flight(climb=1.5)) == []


def test_low_throttle_is_not_thrust_loss():
    assert ThrustLossCheck().run(_flight(thr_in=0.5, thr_out=0.6)) == []


def test_saturated_throttle_output_counts_like_the_firmware_upper_limit():
    # Firmware: throttle_in >= 0.9 OR motors at their upper throttle limit.
    [f] = ThrustLossCheck().run(_flight(thr_in=0.5, thr_out=1.0))
    assert f.severity == Severity.WARN


def test_a_level_craft_that_comes_down_with_one_motor_at_its_maximum_names_it():
    # Forum log 29701_0: 0.89 to 0.93 of throttle, so the firmware's 0.9 never held for a second; 4.5 m/s down.
    def found(sink, **more):
        alt = [20.0] * 200 + [20.0 - sink * i / 20 for i in range(60)]
        flight = _flight(
            **{"thr_in": 0.6, "thr_out": 0.8, "extra": {"BARO": build_series(0.0, 20.0, Alt=alt)}, **more}
        )
        return ThrustLossCheck().run(flight)

    (f,) = found(4.5)
    assert (f.title, f.severity) == ("Thrust-loss pattern on motor 2", Severity.WARN)
    assert "came down at 4.5 m/s" in f.explanation and f.evidence.time_start_s == 10.0
    assert found(1.0) == []  # an ordinary descent
    assert found(4.5, outputs=HOVER) == [] and found(4.5, seconds=0.6) == []


def test_a_motor_on_an_output_past_14_is_read_from_rco2():
    # Forum logs 142148_0, 145577_0, 146567_3: motors on SERVO13 to 16; RCOU ends at C14.
    base = _flight(roll=-35.0)
    t, cols = base.aligned("RCOU", ["C1", "C2", "C3", "C4"])
    us = [int(x * 1e6) for x in t]
    rcou = [{"TimeUS": u, "C13": a, "C14": b} for u, a, b in zip(us, cols["C1"], cols["C4"], strict=True)]
    rco2 = [{"TimeUS": u + 5, "C15": a, "C16": b} for u, a, b in zip(us, cols["C2"], cols["C3"], strict=True)]
    functions = {
        "SERVO13_FUNCTION": 33,
        "SERVO14_FUNCTION": 36,
        "SERVO15_FUNCTION": 34,
        "SERVO16_FUNCTION": 35,
    }
    (f,) = ThrustLossCheck().run(_flight(roll=-35.0, extra={"RCOU": rcou, "RCO2": rco2}, params=functions))
    assert f.title == "Thrust loss on motor 2" and "(C15)" in f.explanation
    late = [
        {**r, "TimeUS": r["TimeUS"] + 45_000} for r in rco2[::4]
    ]  # records of another moment are not used
    assert (
        ThrustLossCheck().run(_flight(roll=-35.0, extra={"RCOU": rcou, "RCO2": late}, params=functions)) == []
    )


def test_large_requested_lean_is_not_the_firmware_pattern():
    # Outside the firmware's 15 deg lean gate; the motor pattern still ends in a 30 deg error.
    (f,) = ThrustLossCheck().run(_flight(des_roll=25.0))
    assert f.title == "Thrust loss on motor 2"
    assert f.evidence.samples["peak_err_deg"] > 30


def test_a_motor_pinned_by_a_hit_is_not_what_failed():
    # Forum log 32040_0: flew into something, was thrown over and then had motors at their maximum fighting it.
    def found(hit_s, lean=0.0):
        acc = [-9.8 - 0.1 * (i % 2) for i in range(1300)]
        acc[int(hit_s * 100)] -= 80.0
        imu = build_series(0.0, 100.0, AccX=[0.0] * 1300, AccY=[0.0] * 1300, AccZ=acc)
        zero = [0.0] * 260
        att = build_series(
            0.0, 20.0, DesRoll=zero, Roll=[0.0] * 195 + [-lean] * 15 + [-35.0] * 50, DesPitch=zero, Pitch=zero
        )  # the motor is pinned from 10.0 s, the attitude goes at 10.5 s
        return [f.title for f in ThrustLossCheck().run(_flight(extra={"IMU": imu, "ATT": att}))]

    assert found(10.3) == []
    assert found(10.7) == ["Thrust loss on motor 2"]  # it had tipped over before it hit anything
    assert found(10.3, lean=20.0) == ["Thrust loss on motor 2"]  # 118894_0: it was tipping over already


def test_a_firmware_pattern_that_lasts_is_critical():
    # Forum log 29778_0: motor 6 alone at its maximum for 16 s on firmware 3.x, which has no thrust-loss check.
    assert [f.severity for f in ThrustLossCheck().run(_flight(seconds=2.0))] == [Severity.WARN]
    (f,) = ThrustLossCheck().run(_flight(seconds=8.0))
    assert f.severity == Severity.CRITICAL and f.title.startswith("Thrust-loss pattern on motor 2")


def test_a_thrust_loss_message_with_the_motors_at_idle_is_no_motor_failure():
    # Forum log 65833_0: armed, the stick up and the interlock off; the check goes by the throttle that is asked for.
    msgs = [(12.5, "Potential Thrust Loss (1)")]
    idle = (1010.0,) * 4
    assert ThrustLossCheck().run(_flight(idle, msgs=msgs)) == []
    err = [{"TimeUS": 12_500_000, "Subsys": 25, "ECode": 1}]
    log = _flight(idle, extra={"ERR": err})
    assert [f.severity for f in EventsCheck().run(log) if "THRUST" in f.title] == [Severity.INFO]
    assert build_timeline(log, []).onset_s is None
    (f,) = ThrustLossCheck().run(_flight(msgs=msgs))
    assert f.severity == Severity.CRITICAL


def test_two_opposite_motors_named_in_turn_are_marked():
    def marked(second):  # quad plus: 1 sits opposite 2
        msgs = [(11.0, "Potential Thrust Loss (2)"), (12.0, f"Potential Thrust Loss ({second})")]
        (f,) = ThrustLossCheck().run(_flight(msgs=msgs))
        return f.evidence.samples.get("opposite_motors_named")

    assert marked(1) == 1.0 and marked(3) is None


def test_a_pinned_motor_that_ends_in_lost_attitude_is_a_critical_thrust_loss():
    (f,) = ThrustLossCheck().run(_flight(roll=-35.0))
    assert f.severity == Severity.CRITICAL
    assert f.title == "Thrust loss on motor 2"
    assert "tilting toward that motor's side" in f.explanation
    assert "three phase wires, connectors and solder joints" in f.recommendation
    assert f.evidence.time_start_s == 10.0  # when the motor first reached maximum


def test_a_tilt_away_from_the_pinned_motor_is_not_its_thrust_loss():
    # Motor 2 (left on a plus frame) pinned, but the vehicle rolls right: not that motor failing.
    assert ThrustLossCheck().run(_flight(roll=40.0)) == []


def test_attitude_lost_before_the_motor_pinned_is_not_its_thrust_loss():
    # A tumble (collision, earlier fault) pins motors as the controller fights it; the motor
    # was not what failed when the attitude was already gone before it reached maximum.
    n_hover, n_tumble, n_fault = 160, 40, 60
    att = build_series(
        0.0,
        20.0,
        DesRoll=[0.2] * (n_hover + n_tumble + n_fault),
        Roll=[0.2] * n_hover + [-60.0] * (n_tumble + n_fault),
        DesPitch=[0.1] * (n_hover + n_tumble + n_fault),
        Pitch=[0.1] * (n_hover + n_tumble + n_fault),
    )
    assert ThrustLossCheck().run(_flight(thr_in=0.4, thr_out=0.4, climb=0.0, extra={"ATT": att})) == []


def test_a_copter_spinning_before_the_motor_pinned_is_not_under_control():
    # Rolling over at 360 deg/s it passes level each turn: one level sample is not control.
    n_hover, n_spin, n_fault = 160, 40, 60
    spin = [((-18.0 * i + 180) % 360) - 180 for i in range(n_spin + n_fault)]
    att = build_series(
        0.0,
        20.0,
        DesRoll=[0.2] * (n_hover + n_spin + n_fault),
        Roll=[0.2] * n_hover + spin,
        DesPitch=[0.1] * (n_hover + n_spin + n_fault),
        Pitch=[0.1] * (n_hover + n_spin + n_fault),
    )
    assert ThrustLossCheck().run(_flight(thr_in=0.4, thr_out=0.4, climb=0.0, extra={"ATT": att})) == []


def test_a_tumble_that_passes_level_before_the_motor_pinned_is_not_under_control():
    # Forum log 15871_0: motor 4 let go, and motor 1 reached its maximum 4 s later while the copter tumbled.
    def named(level_s):
        n = int(level_s * 20)
        roll = [0.2] * (180 - n) + [-60.0] * 20 + [0.2] * n + [40.0 * 0.2] * 5 + [-60.0] * 55
        flat = [0.1] * 260
        att = build_series(0.0, 20.0, DesRoll=[0.2] * 260, Roll=roll, DesPitch=flat, Pitch=flat)
        return bool(ThrustLossCheck().run(_flight(thr_in=0.4, thr_out=0.4, climb=0.0, extra={"ATT": att})))

    assert not named(1.0)
    assert named(4.0)


def test_a_pinned_motor_at_low_throttle_under_control_is_not_reported():
    # A copter with power to spare holds one motor high in a manoeuvre: not a loss on its own.
    assert ThrustLossCheck().run(_flight(thr_in=0.5, thr_out=0.4)) == []


def test_a_pinned_motor_at_low_throttle_that_loses_attitude_is_reported():
    (f,) = ThrustLossCheck().run(_flight(thr_in=0.5, thr_out=0.4, roll=-35.0))
    assert f.severity == Severity.CRITICAL and f.evidence.samples["motor"] == 2


def test_opposite_not_lowest_is_not_the_signature():
    # C2 pinned, but the motor opposite it is the highest of the rest: not a lost motor.
    assert ThrustLossCheck().run(_flight((1700.0, 1950.0, 1557.0, 1557.0))) == []


def test_two_motors_pinned_is_overload_not_one_motor():
    assert ThrustLossCheck().run(_flight((1521.0, 1950.0, 1950.0, 1557.0))) == []


def test_motor_order_from_servo_functions():
    # Motor 2 wired to output 5: its PWM is read from C5, not C2.
    log = _flight(
        HOVER,
        params={"SERVO1_FUNCTION": 33, "SERVO5_FUNCTION": 34, "SERVO3_FUNCTION": 35, "SERVO4_FUNCTION": 36},
        extra={"RCOU": build_series(0.0, 20.0, **_moved_outputs())},
    )
    [f] = ThrustLossCheck().run(log)
    assert f.evidence.samples["motor"] == 2 and "(C5)" in f.explanation


def _moved_outputs() -> dict[str, list[float]]:
    n_hover, n_fault = 200, 60
    return {
        "C1": [HOVER[0]] * n_hover + [LOST_2[0]] * n_fault,
        "C2": [1000.0] * (n_hover + n_fault),
        "C3": [HOVER[2]] * n_hover + [LOST_2[2]] * n_fault,
        "C4": [HOVER[3]] * n_hover + [LOST_2[3]] * n_fault,
        "C5": [HOVER[1]] * n_hover + [LOST_2[1]] * n_fault,
    }


def test_signature_far_from_the_detection_is_not_used_as_corroboration():
    # The firmware detected at t=100 s; the pattern in the outputs is at t=10..13 s.
    [f] = ThrustLossCheck().run(_flight(msgs=[(100.0, "Potential Thrust Loss (2)")]))
    assert f.severity == Severity.CRITICAL
    assert "signature_motor" not in f.evidence.samples


def test_firmware_finding_names_the_output_channel():
    log = _flight(
        HOVER,
        msgs=[(11.0, "Potential Thrust Loss (2)")],
        params={"SERVO11_FUNCTION": 34},
    )
    [f] = ThrustLossCheck().run(log)
    assert "motor 2 = output C11" in f.explanation


def test_onset_is_before_the_detection():
    # The firmware fires after 1 s of the pattern: the loss began at least 1 s earlier.
    err = [{"TimeUS": 30_000_000, "Subsys": 25, "ECode": 1}]
    [f] = ThrustLossCheck().run(_flight(HOVER, extra={"ERR": err}))
    assert f.evidence.time_start_s == 29.0
    # With a corroborating output pattern, the pattern's own start is the onset.
    [g] = ThrustLossCheck().run(_flight(msgs=[(11.5, "Potential Thrust Loss (2)")]))
    assert abs(g.evidence.time_start_s - 10.0) < 0.1


def test_heli_firmware_detection_is_still_reported():
    # Copter runs thrust_loss_check on heli frames too; the firmware check leaves it to this one.
    log = make_flight_log(
        {"MSG": [{"TimeUS": 11_000_000, "Message": "Potential Thrust Loss (1)"}]},
        params={"FRAME_CLASS": 6},
        vehicle_kind="heli",
    )
    assert ThrustLossCheck().applicable(log)[0]
    [f] = ThrustLossCheck().run(log)
    assert f.severity == Severity.CRITICAL


def test_default_output_is_not_claimed_as_configured():
    [f] = ThrustLossCheck().run(_flight(HOVER, msgs=[(11.0, "Potential Thrust Loss (2)")]))
    assert "Wiring from SERVOn_FUNCTION" not in f.explanation
    assert "default output is assumed: motor 2 = output C2" in f.explanation


def test_pwm_range_zero_falls_back_to_the_throttle_channel():
    log = make_flight_log({}, params={"MOT_PWM_MIN": 0, "MOT_PWM_MAX": 0, "RC3_MIN": 1100, "RC3_MAX": 1900})
    assert pwm_range(log) == (1100.0, 1900.0)
    old = make_flight_log(
        {}, params={"FRAME": 1, "RC3_MIN": 1100, "RC3_MAX": 1900}
    )  # no MOT_PWM_MIN before 3.4
    assert pwm_range(old) == (1100.0, 1900.0)
    assert pwm_range(make_flight_log({}, params={"MOT_PWM_MIN": 0, "MOT_PWM_MAX": 0})) == (1000.0, 2000.0)
    assert pwm_range(make_flight_log({}, params={"MOT_PWM_MIN": 1050, "MOT_PWM_MAX": 1950})) == (
        1050.0,
        1950.0,
    )


def test_motor_output_not_logged_skips_the_pattern():
    # Motor 2 wired to output 15, which RCOU (C1..C14) does not log.
    log = _flight(params={"SERVO2_FUNCTION": 0, "SERVO15_FUNCTION": 34})
    assert ThrustLossCheck().run(log) == []


def test_a_hovering_quadplane_tipped_over_by_a_pinned_motor():
    # Forum logs 140907_0 (motor 4) and 144100_0 (motor 3).
    def titles(speed, airspeed=("CTUN", "As"), ground=None, **extra):
        copter = _flight(thr_in=0.4, thr_out=0.4, roll=-60.0)
        n = len(copter.get("RCOU"))
        messages = {k: copter.get(k) for k in ("RCOU", "ATT", "EV")}
        messages[airspeed[0]] = build_series(0.0, 20.0, **{airspeed[1]: [speed] * n})
        if ground is not None:
            messages["GPS"] = build_series(0.0, 20.0, Spd=[ground] * n, Status=[3] * n)
        params = {"Q_ENABLE": 1, "Q_FRAME_CLASS": 1, "Q_FRAME_TYPE": 0, "AIRSPEED_MIN": 14.0, **extra}
        log = make_flight_log(messages, params=params, vehicle_kind="plane")
        return [f.title for f in ThrustLossCheck().run(log)]

    assert titles(4.0) == ["Thrust loss on motor 2"]
    assert titles(12.0) == []  # near flying speed the wing can tip it over too
    # Plane 3.8 has no CTUN.As (21768_0).
    assert titles(4.0, ("ARSP", "Airspeed")) == ["Thrust loss on motor 2"]
    assert titles(12.0, ("ARSP", "Airspeed")) == []
    # An airspeed sensor that reads 20 m/s while the craft stands level over one point (63807_0).
    assert titles(20.0, ground=0.3) == ["Thrust loss on motor 2"]
    assert titles(20.0, ground=15.0) == []
    assert titles(4.0, Q_TILT_MASK=3) == []
    assert titles(4.0, Q_ENABLE=0) == []


def test_a_motor_that_grips_again_throws_the_copter_the_other_way():
    # Forum log 137474_0: motor 3 at maximum for 1.2 s with its opposite at minimum, then the craft rolled away from it.
    def run(opposite):
        n_hover, n_fault, n_after = 200, 30, 20
        cols = {
            f"C{i + 1}": [1591.0] * n_hover + [v] * n_fault + [1591.0] * n_after
            for i, v in enumerate((opposite, 1950.0, 1557.0, 1557.0))
        }
        n = n_hover + n_fault + n_after
        zero = [0.0] * n
        att = build_series(
            0.0,
            20.0,
            DesRoll=zero,
            Roll=[0.0] * (n_hover + n_fault) + [60.0] * n_after,
            DesPitch=zero,
            Pitch=zero,
        )
        msgs = {"RCOU": build_series(0.0, 20.0, **cols), "ATT": att, "EV": [{"TimeUS": 0, "Id": 10}]}
        log = make_flight_log(msgs, params={**QUAD_PLUS, "MOT_SPIN_MIN": 0.15}, vehicle_kind="copter")
        return [f.title for f in ThrustLossCheck().run(log)]

    assert run(1160.0) == ["Thrust loss on motor 2"]
    assert run(1521.0) == []  # there was correction left to make


def test_a_level_copter_spinning_at_full_throttle_lost_a_motor():
    # Forum log 139836_0: a broken motor wire; the craft stayed level, spun at 160 deg/s and sank.
    def run(throttle, yaw=-150.0):
        n_hover, n_fault = 100, 20
        n = n_hover + n_fault
        zero = [0.0] * n
        rate = build_series(
            0.0,
            20.0,
            Y=[0.0] * n_hover + [yaw] * n_fault,
            YDes=[0.0] * n_hover + [75.0] * n_fault,
            YOut=[0.0] * n_hover + [0.7] * n_fault,
            AOut=[0.3] * n_hover + [throttle] * n_fault,
        )
        cols = {
            f"C{i + 1}": [1591.0] * n_hover + [v] * n_fault
            for i, v in enumerate((1850.0, 1950.0, 1250.0, 1250.0))
        }
        att = build_series(0.0, 20.0, DesRoll=zero, Roll=zero, DesPitch=zero, Pitch=zero)
        msgs = {
            "RATE": rate,
            "ATT": att,
            "RCOU": build_series(0.0, 20.0, **cols),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"FRAME_CLASS": 1, "FRAME_TYPE": 1}, vehicle_kind="copter")
        return [(f.title, f.severity) for f in ThrustLossCheck().run(log)]

    assert run(1.0) == [("Thrust loss on motor 2: yaw spin at full throttle", Severity.CRITICAL)]
    assert run(0.4) == []  # a yaw fault, not a missing motor
    assert run(1.0, yaw=150.0) == []  # turning the way it was told to


def test_a_thrust_loss_message_under_the_emergency_stop_is_not_a_motor_failure():
    # Forum log 93198_0: the pilot hit the stop at 67.1 s; the check fired as the copter fell.
    def found(stop_s):
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": int(stop_s * 1e6), "Id": 54}]
        msg = [{"TimeUS": 68_300_000, "Message": "Potential Thrust Loss (1)"}]
        err = [{"TimeUS": 68_300_000, "Subsys": 25, "ECode": 1}]
        log = make_flight_log({"EV": ev, "MSG": msg, "ERR": err}, vehicle_kind="copter")
        return [f.severity for f in ThrustLossCheck().run(log)]

    assert found(67.1) == []
    assert found(70.0) == [Severity.CRITICAL]


def _calm_fall(roll=(3.0, 13.0, 50.0, 129.0), hover_err=0.5, rate=(60.0, 200.0, 290.0, 410.0), peak=1935.0):
    """Quad X at 10 Hz: calm hover to 8.0 s, then a fall to the right and forward onto motor 1 within 0.4 s."""
    n, fall = 100, 80

    def col(before, during, after):
        return [before] * fall + list(during) + [after] * (n - fall - len(during))

    att = build_series(
        0.0, 10.0, DesRoll=[0.0] * n, Roll=col(hover_err, roll, roll[-1]), DesPitch=[0.0] * n,
        Pitch=col(0.0, [-0.8 * x for x in roll], 0.0),
    )  # fmt: skip
    rates = build_series(
        0.0, 10.0, R=col(0.0, rate, rate[-1]), RDes=[0.0] * n, ROut=col(0.0, (-0.2, -0.5, -0.6, -0.6), 0.0),
        P=col(0.0, [-0.8 * x for x in rate], 0.0), PDes=[0.0] * n, POut=col(0.0, (0.2, 0.4, 0.5, 0.5), 0.0),
    )  # fmt: skip
    out = build_series(
        0.0, 10.0, C1=col(1280.0, (1405.0, 1555.0, 1719.0, peak), 1500.0), C2=[1250.0] * n,
        C3=[1400.0] * n, C4=[1300.0] * n,
    )  # fmt: skip
    params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
    msgs = {
        "ATT": att,
        "RATE": rates,
        "RCOU": out,
        "EV": [{"TimeUS": 0, "Id": 10}],
        "CTUN": build_series(0.0, 10.0, ThO=[0.4] * n),
    }
    return make_flight_log(msgs, params=params, vehicle_kind="copter")


def test_a_calm_hover_that_falls_straight_at_a_motor_names_it():
    # Forum log 42527_0: over in 0.4 s, too fast for the corner pattern.
    (f,) = ThrustLossCheck().run(_calm_fall())
    assert (f.severity, f.title) == (Severity.CRITICAL, "Thrust loss on motor 1")
    assert f.evidence.samples["fall_direction_cos"] > 0.95 and "out of a calm hover" in f.explanation
    # 89417_0 fell 1.5 s after it had left the ground: it had not hovered.
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 0, "Id": 18}, {"TimeUS": 6_500_000, "Id": 28}]
    msgs = {m: _calm_fall().get(m) for m in ("ATT", "RATE", "RCOU", "CTUN")} | {"EV": ev}
    (g,) = ThrustLossCheck().run(make_flight_log(msgs, params=_calm_fall().params, vehicle_kind="copter"))
    assert "hover" not in g.explanation and "1.7 s after takeoff" in g.explanation
    assert ThrustLossCheck().run(_calm_fall(hover_err=6.0)) == []  # not calm
    assert ThrustLossCheck().run(_calm_fall(peak=1800.0)) == []  # the motor was not driven to full output
    # Forum log 140808_0 hit a tree: the motor stopped the turn before the craft was over.
    hit = _calm_fall(roll=(10.0, 25.0, 38.0, 40.0), rate=(130.0, 200.0, 60.0, 20.0))
    assert ThrustLossCheck().run(hit) == []


def test_a_heli_message_names_no_motor_and_a_rotor_without_drive_is_no_thrust_loss():
    msg = [{"TimeUS": 25_000_000, "Message": "Potential Thrust Loss (1)"}]
    ev = [{"TimeUS": 0, "Id": 10}]
    heli = {"params": {"FRAME_CLASS": 6}, "vehicle_kind": "heli"}
    [f] = ThrustLossCheck().run(make_flight_log({"MSG": msg, "EV": ev}, **heli))
    assert f.title == "Thrust loss" and "names nothing" in f.explanation and "motor" not in f.evidence.samples
    # The interlock came back on at 20 s and the rotor needs H_RSC_RUNUP_TIME (10 s) to run up.
    ev += [
        {"TimeUS": 18_000_000, "Id": 56},
        {"TimeUS": 20_000_000, "Id": 57},
        {"TimeUS": 60_000_000, "Id": 11},
    ]
    assert ThrustLossCheck().run(make_flight_log({"MSG": msg, "EV": ev}, **heli)) == []


def test_a_detection_in_a_descent_that_even_motors_were_ending_is_a_warning():
    # Forum log 104106_0: 8.0 to 2.3 m/s within the second before the message, all outputs near full.
    def run(outputs, slows):
        log = _flight(outputs, msgs=[(12.0, "Potential Thrust Loss (1)")], params={"MOT_PWM_MIN": 1000})
        ctun = log.get("CTUN")
        for r in ctun[200:]:
            r["CRt"] = -8.0 + slows * (r["timestamp"] - 10.0)
        msgs = {m: log.get(m) for m in ("RCOU", "ATT", "EV", "MSG")}
        [f] = ThrustLossCheck().run(
            make_flight_log({**msgs, "CTUN": ctun}, params=log.params, vehicle_kind="copter")
        )
        return f

    even = (1780.0, 1760.0, 1780.0, 1770.0)
    f = run(even, 3.0)
    assert f.severity == Severity.WARN and "from 5.0 to 2.0 m/s" in f.explanation
    assert run(even, 0.5).severity == Severity.CRITICAL  # still falling: not enough thrust
    assert run(LOST_2, 3.0).severity == Severity.CRITICAL  # one motor far above the rest
    # Every motor near full output: a dead one would not show in the outputs.
    f = run((1950.0, 1930.0, 1950.0, 1940.0), 3.0)
    assert f.severity == Severity.WARN and "no failed motor" not in f.title + f.explanation


def test_a_motor_that_stands_in_the_esc_telemetry_is_a_thrust_loss_even_when_the_fall_slows():
    from ardupilot_mcp.checks.thrust_loss import slowing_descent

    log = _flight((1950.0, 1930.0, 1950.0, 1940.0))
    ctun = [
        r | {"CRt": -8.0 + 3.0 * (r["timestamp"] - 10.0)} if r["timestamp"] >= 10.0 else r
        for r in log.get("CTUN")
    ]
    for dead_rpm, amps, slowing in ((5000.0, 10.0, True), (0.0, 10.0, False), (13000.0, 1.0, False)):
        esc = [
            r | {"Instance": i}
            for i in range(4)
            for r in build_series(
                0.0,
                10.0,
                RPM=[5000.0] * 105 + [dead_rpm if i == 1 else 5000.0] * 25,
                Curr=[10.0] * 105 + [amps if i == 1 else 10.0] * 25,
            )
        ]
        unused = [r | {"Instance": 4, "RPM": 0.0, "Curr": 0.0} for r in esc[:130]]  # nothing on that output
        for motors in (esc, esc + unused):
            msgs = {m: log.get(m) for m in ("RCOU", "ATT", "EV")} | {"CTUN": ctun, "ESC": motors}
            found = slowing_descent(make_flight_log(msgs, params=log.params, vehicle_kind="copter"), 12.0)
            assert (found is not None) == slowing


def test_a_calm_fall_is_judged_at_the_loss_of_attitude():
    from ardupilot_mcp.checks.thrust_loss import _calm_fall_note

    log = _calm_fall()
    assert _calm_fall_note(log, 8.2) is not None
    assert _calm_fall_note(log, 9.5) is None  # another event, later in the flight


def test_a_thrust_loss_message_starts_when_the_named_motor_was_pinned():
    # Forum log 78702_0: motor 1 at its maximum for 7 s of spinning before the firmware's conditions were met.
    log = _flight(seconds=8.0, thr_out=0.5, thr_in=0.5, msgs=[(17.5, "Potential Thrust Loss (2)")])
    [f] = ThrustLossCheck().run(log)
    assert abs(f.evidence.time_start_s - 10.0) < 0.1 and f.evidence.samples["message_s"] == 17.5
    other = _flight(seconds=8.0, thr_out=0.5, thr_in=0.5, msgs=[(17.5, "Potential Thrust Loss (3)")])
    [g] = ThrustLossCheck().run(other)  # another motor was pinned: it says nothing about the named one
    assert g.evidence.time_start_s == 16.5


def _unanswered(
    tilt=(6.0, 15.0, 27.0, 40.0, 53.0, 60.0),
    rate=(40.0, 100.0, 130.0, 130.0, 80.0, 40.0),
    fall=80,
    held=0.0,
    drop=(),
    **changes,
):
    """Quad X at 10 Hz: hover to 8.0 s, then motor 2 at maximum and motor 1 at minimum while the nose rises onto motor 2."""
    n = fall + 20
    out = {"C1": 1120.0, "C2": 1950.0, "C3": 1380.0, "C4": 1900.0} | changes.pop("outputs", {})

    def col(before, during):
        return [before] * fall + list(during) + [during[-1]] * (n - fall - len(during))

    rcou = {c: [1600.0] * fall + [v] * (n - fall) for c, v in out.items()}
    msgs = {
        # Motor 2 (rear left) has factors +roll, -pitch: without it the craft rolls left and pitches up.
        "ATT": build_series(
            0.0, 10.0, DesRoll=[0.0] * n, Roll=col(-held, [-0.7 * x for x in tilt]), DesPitch=[0.0] * n,
            Pitch=col(0.0, [0.7 * x for x in tilt]),
        ),
        "RATE": build_series(
            0.0, 10.0, R=col(0.0, [-0.7 * x for x in rate]), RDes=[0.0] * n, ROut=[0.0] * n,
            P=col(0.0, [0.7 * x for x in rate]), PDes=[0.0] * n, POut=[0.0] * n,
        ),
        "RCOU": build_series(0.0, 10.0, **rcou),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "CTUN": build_series(0.0, 10.0, ThO=[0.4] * n),
    }  # fmt: skip
    msgs |= {m: changes.pop(m) for m in ("BARO", "ATT") if m in changes}
    msgs = {m: rows for m, rows in msgs.items() if m not in drop}
    params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0} | changes
    return make_flight_log(msgs, params=params, vehicle_kind="copter")


def test_a_full_correction_that_never_turns_the_craft_back_names_the_motor():
    # Forum logs 132001_0 (motor 4 near full output as well), 132570_0, 133605_0, 129529_0 and 29310_0.
    (f,) = ThrustLossCheck().run(_unanswered())
    assert (f.severity, f.title) == (Severity.CRITICAL, "Thrust loss on motor 2")
    assert f.evidence.samples["tilt_after_deg"] > 50 and 7.8 <= f.evidence.time_start_s <= 8.1
    # The craft turned back at once: the motor worked, something else had tilted it.
    assert ThrustLossCheck().run(_unanswered(rate=(40.0, 100.0, 20.0, -90.0, -150.0, -80.0))) == []
    # Hardly any correction between the two motors.
    assert ThrustLossCheck().run(_unanswered(outputs={"C1": 1800.0})) == []
    # The motor was not at its maximum.
    assert ThrustLossCheck().run(_unanswered(outputs={"C2": 1850.0})) == []
    # It tipped over at takeoff (122589_0), the log began just before, or it lay on its side already.
    takeoff = _unanswered()
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 0, "Id": 18}, {"TimeUS": 7_000_000, "Id": 28}]
    msgs = {m: takeoff.get(m) for m in ("ATT", "RATE", "RCOU", "CTUN")} | {"EV": ev}
    assert ThrustLossCheck().run(make_flight_log(msgs, params=takeoff.params, vehicle_kind="copter")) == []
    assert ThrustLossCheck().run(_unanswered(fall=20)) == []
    # The pilot had thrown it over to that side 2.5 s before: it swings past the new angle.
    leaned = [dict(r) for r in takeoff.get("ATT")]
    for r in leaned:
        if 5.3 <= r["TimeUS"] / 1e6 < 6.2:
            r |= {"DesRoll": 30.0, "Roll": 30.0, "DesPitch": -30.0, "Pitch": -30.0}
    assert ThrustLossCheck().run(_unanswered(ATT=leaned)) == []
    assert ThrustLossCheck().run(_unanswered(held=45.0)) == []
    for message in ("RATE", "ATT", "RCOU"):
        assert ThrustLossCheck().run(_unanswered(drop=(message,))) == []
    # The outputs of a frame without a known geometry name no motor.
    assert ThrustLossCheck().run(_unanswered(FRAME_CLASS=15.0)) == []


def test_pwm_range_type_outputs_reach_the_servo_limits():
    # Forum log 129529_0: MOT_PWM_TYPE 8, so MOT_PWM_MIN/MAX are 1000/2000 and full output is 1860 us.
    outputs = {"C1": 1220.0, "C2": 1860.0, "C3": 1400.0, "C4": 1820.0}
    assert ThrustLossCheck().run(_unanswered(outputs=outputs)) == []
    (f,) = ThrustLossCheck().run(_unanswered(outputs=outputs, MOT_PWM_TYPE=8.0))
    assert f.title == "Thrust loss on motor 2"
    log = _unanswered(MOT_PWM_TYPE=8.0, SERVO5_FUNCTION=33.0, SERVO5_MIN=1050.0, SERVO5_MAX=1950.0)
    assert pwm_range(log) == (1050.0, 1950.0)
    assert pwm_range(_unanswered(MOT_PWM_TYPE=9.0)) == (1100.0, 1900.0)
    # Each output has its own range: 1700 us is full output for motor 2 here, and far from it with motor 1's range.
    own = {
        "MOT_PWM_TYPE": 8.0,
        "SERVO1_MIN": 1000.0,
        "SERVO1_MAX": 2000.0,
        "SERVO2_MIN": 1100.0,
        "SERVO2_MAX": 1700.0,
    }
    (f,) = ThrustLossCheck().run(_unanswered(outputs=outputs | {"C2": 1680.0}, **own))
    assert f.title == "Thrust loss on motor 2"


def test_a_craft_that_touched_down_or_flew_on_level_has_all_its_motors():
    def names(**kw):
        return [f.title for f in ThrustLossCheck().run(_unanswered(**kw))]

    # A leg that catches at touchdown tips a healthy copter over; 42527_0 lost a motor that low, in a hover.
    landing = build_series(
        0.0, 10.0, Alt=[0.0] * 5 + [6.0] * 25 + [6.0 - 0.12 * k for k in range(50)] + [0.0] * 20
    )
    hover = build_series(0.0, 10.0, Alt=[0.0] * 5 + [6.0] * 20 + [0.3] * 75)
    assert names(BARO=landing) == [] and names(BARO=hover) == ["Thrust loss on motor 2"]
    past = build_series(
        0.0, 10.0, Alt=[0.0] * 5 + [6.0] * 25 + [6.0 - 0.12 * k for k in range(50)] + [-10.0] * 20
    )
    assert names(BARO=past) == ["Thrust loss on motor 2"]  # over lower ground it fell past the takeoff height
    # A gust tipped it: it came back and flew on without that motor at its maximum.
    n, gust = 250, _unanswered()

    def back(rows, **level):
        return rows + [rows[-1] | {"TimeUS": k * 100_000, "timestamp": k / 10} | level for k in range(100, n)]

    msgs = {"ATT": back(gust.get("ATT"), Roll=0.0, Pitch=0.0), "RATE": gust.get("RATE"), "EV": gust.get("EV")}
    for full, title in (
        (1600.0, []),
        (1950.0, ["Thrust loss on motor 2"]),
    ):  # a hexacopter flies on with a dead one
        log = make_flight_log(
            msgs | {"RCOU": back(gust.get("RCOU"), C2=full)}, params=gust.params, vehicle_kind="copter"
        )
        assert [f.title for f in ThrustLossCheck().run(log)] == title
    # An octocopter with its load at the front drives the front motors harder all the time.
    for before, title in ((1400.0, ["Thrust loss on motor 1"]), (1560.0, [])):
        assert _octo_gust(before) == title
    # A stick thrown over to that side.
    thrown = [r | {"DesRoll": 45.0 if r["TimeUS"] < 7_500_000 else 0.0} for r in gust.get("ATT")]
    assert names(ATT=[r | {"Roll": r["DesRoll"] + r["Roll"]} for r in thrown]) == []


def _octo_gust(front: float) -> list[str]:
    """An octocopter tipped forward by a gust that flies on: motor 1 pinned in it, at 1560 us after it, at ``front`` before."""
    n = 300
    t = np.arange(n) / 10
    tipped = (t >= 10) & (t < 13)
    out = {f"C{k}": np.full(n, 1400.0) for k in range(1, 9)}
    out["C1"] = np.where(tipped, 1950.0, np.where(t < 10, front, 1560.0))
    out["C2"] = np.where(tipped, 1100.0, 1400.0)
    zero = np.zeros(n)
    att = {"DesRoll": zero, "Roll": zero, "DesPitch": zero, "Pitch": np.where(tipped, -50.0, 0.0)}
    log = make_flight_log(
        {
            "ATT": build_series(0.0, 10.0, **att, DesYaw=zero, Yaw=zero),
            "RCOU": build_series(0.0, 10.0, **out),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
        },
        params={"FRAME_CLASS": 3.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
        | {f"SERVO{k}_FUNCTION": 32.0 + k for k in range(1, 9)},
        vehicle_kind="copter",
    )
    return [] if not_that_motor(log, 10.0, "C1") else ["Thrust loss on motor 1"]


def test_a_coaxial_arm_names_both_of_its_motors():
    from ardupilot_mcp.checks.thrust_loss import same_side_txt

    assert (
        same_side_txt(FRAME_GEOMETRY[(4, 1)], 0) == "1/6" and same_side_txt(FRAME_GEOMETRY[(1, 1)], 0) == "1"
    )


def test_a_hexacopter_flown_level_on_a_dead_motor_names_it():
    # Forum log 83521_0: motor 3 at 81% and motor 4 opposite at its minimum for 10 s, the craft level, then it rolls over.
    n, m = 100, 200

    def flown(driven=0.81, low=0.15, seconds=10.0, tilt=0.0, frame=2.0, jitter=0.0, **more):
        k = int(seconds * 20)
        level = {1: 0.55, 2: 0.6, 3: driven, 4: low, 5: 0.6, 6: 0.53}
        cols = {
            f"C{i}": [1500.0] * n + [1000.0 + 1000.0 * v] * k + [1500.0] * (m - k) for i, v in level.items()
        }
        for i in range(n, n + k, 20):  # once a second the correction lets go for a moment
            cols["C3"][i] -= 1000.0 * jitter
        att = build_series(
            0.0,
            20.0,
            DesRoll=[0.0] * (n + m),
            Roll=[0.0] * (n + k) + [tilt] * (m - k),
            DesPitch=[0.0] * (n + m),
            Pitch=[0.0] * (n + m),
        )
        return make_flight_log(
            {"RCOU": build_series(0.0, 20.0, **cols), "ATT": att, "EV": [{"TimeUS": 0, "Id": 10}]}
            | {"CTUN": build_series(0.0, 20.0, ThO=[0.35] * (n + m), CRt=[-0.5] * (n + m))}
            | more,
            params={"FRAME_CLASS": frame, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0},
            vehicle_kind="copter",
        )

    def titles(**flight):
        return [(f.title, f.severity) for f in ThrustLossCheck()._carried_motor_findings(flown(**flight))]

    title = "Thrust loss on motor 3, flown on the other motors"
    assert titles() == [(title, Severity.WARN)]
    assert titles(seconds=9.0, tilt=-60.0) == [(title, Severity.CRITICAL)]
    assert titles(driven=0.68) == []  # an unbalanced load (97012_0)
    assert titles(low=0.3) == []  # the opposite motor still has room: a lean or a gust, held
    assert titles(seconds=2.4) == [] and titles(seconds=4.0) == []  # a correction (53734_3)
    assert titles(jitter=0.2) == [(title, Severity.WARN)]  # 77581_0: never 3 s without a break
    # The firmware names the motor late, or another one: only its own long run moves the start.
    for motor, start in ((3, 5.0), (5, 13.0)):  # 13 s: the second the firmware waits
        msg = [{"TimeUS": 14_000_000, "Message": f"Potential Thrust Loss ({motor})"}]
        (f,) = ThrustLossCheck().run(flown(MSG=msg))
        assert (
            f.title == f"Thrust loss on motor {motor}" and abs((f.evidence.time_start_s or 0) - start) < 0.6
        )
    assert titles(frame=1.0) == []  # a quad cannot stay level on three

    # Forum log 32965_0: motor 3 failed at the takeoff, and the craft spun without its torque. Less of a lead is enough then.
    def spin(rate, out=-0.8, before=0):
        turned = {
            "Y": [0.0] * (n + before) + [rate] * (m - before),
            "YDes": [0.0] * n + [-90.0] * m,
            "YOut": [0.0] * n + [out] * m,
        }
        return {
            "driven": 0.72,
            "seconds": 4.0,
            "RATE": build_series(0.0, 20.0, **turned, AOut=[0.3] * (n + m)),
        }

    assert titles(**spin(160.0)) == [(title, Severity.CRITICAL)]
    assert titles(**spin(20.0)) == [] and titles(**spin(160.0, out=0.8)) == []
    assert (
        titles(**spin(160.0) | {"driven": 0.55}) == []
    )  # below the motors beside the axis: no motor stands out
    spins = [f.title for f in MotorsCheck().run(flown(**spin(160.0))) if f.title.startswith("Yaw spin")]
    assert spins == [
        "Yaw spin against the controller in flight"
    ]  # and not a craft whose motors turn the wrong way


def test_a_tricopter_corner_that_falls_names_its_motor():
    # Forum log 145153_0: the rear motor (4) of a tilt-rotor tricopter plane at full output while the tail fell.
    tri = {"FRAME_CLASS": 7.0, "outputs": {"C1": 1150.0, "C2": 1150.0, "C3": 1990.0, "C4": 1950.0}}
    (f,) = ThrustLossCheck().run(_unanswered(**tri))
    assert (f.severity, f.title) == (Severity.CRITICAL, "Thrust loss on motor 4")
    assert "(C4)" in f.explanation and "motor 1/2 at" in f.explanation
    # The tail came back up at once: the motor worked.
    assert ThrustLossCheck().run(_unanswered(rate=(40.0, 100.0, 20.0, -90.0, -150.0, -80.0), **tri)) == []
    # With the single motor in front (PLUSREV) the same outputs push the nose up: that motor works.
    assert ThrustLossCheck().run(_unanswered(FRAME_TYPE=6.0, **tri)) == []
    log = _unanswered(**tri)
    geo = corner_geometry(log)
    assert (opposite_side(geo, 3), opposite_side(geo, 0), opposite_side(geo, 1)) == ([0, 1], [1, 3], [0, 3])
    assert opposite_side(geo, 2) == []  # a tricopter has no motor 3
    assert (
        frame_geometry(log) is None
    )  # rules that compare a motor with all the others must not read output 3


def test_a_front_corner_of_a_tricopter_names_its_motor():
    # Forum log 123680_0: the left motor (2) at full output while the craft rolled left and motor 1 went down; the rear one held.
    def run(**outputs):
        log = _unanswered(FRAME_CLASS=7.0, outputs={"C1": 1300.0, "C3": 1500.0, "C4": 1650.0} | outputs)
        msgs = {m: log.get(m) for m in ("RCOU", "EV", "CTUN")}
        # Motor 2 has factors +roll, +pitch: without it the craft rolls left and pitches down.
        msgs["ATT"] = [r | {"Pitch": -r["Pitch"]} for r in log.get("ATT")]
        msgs["RATE"] = [r | {"P": -r["P"]} for r in log.get("RATE")]
        return ThrustLossCheck().run(make_flight_log(msgs, params=log.params, vehicle_kind="copter"))

    (f,) = run()
    assert (f.severity, f.title) == (Severity.CRITICAL, "Thrust loss on motor 2")
    assert "motor 1/4 at" in f.explanation
    assert run(C1=1800.0, C4=1800.0) == []  # all motors high: overload, not one motor


def test_a_motor_that_fails_after_an_earlier_loss_was_recovered():
    # Forum logs 54786_0 and 123680_0: AutoTune twitches past 30 deg, level hover, then the failure.
    def run(level_s, height=20.0):
        log = _unanswered(fall=280)
        att = log.get("ATT")
        end = 280 - round(level_s * 10)
        for r in att[end - 3 : end]:
            r["Roll"] = 40.0
        msgs = {m: log.get(m) for m in ("RATE", "RCOU", "CTUN", "EV")} | {"ATT": att}
        msgs["BARO"] = build_series(
            0.0, 10.0, Alt=[0.0] * 10 + [20.0] * (end - 10) + [height] * (len(att) - end)
        )
        return ThrustLossCheck().run(make_flight_log(msgs, params=log.params, vehicle_kind="copter"))

    (f,) = run(12.0)
    assert (f.severity, f.title) == (Severity.CRITICAL, "Thrust loss on motor 2")
    assert 27.8 <= f.evidence.time_start_s <= 28.1
    # Past 30 deg again after 3 s: still the same loss (58812_0, a landing without GPS into trees).
    assert run(3.0) == []
    assert run(12.0, height=0.2) == []  # the wreck rolls over


def test_a_motor_that_dropped_its_corner_before_it_was_pinned_began_to_fail_then():
    """Forum log 17775_1: motor 4 let its corner fall at 228.7 s, the craft caught itself and went over at 238 s."""

    def run(first):
        n = 200
        ts = [i / 10 for i in range(n)]
        drop = [first and 8.0 <= t < 8.6 for t in ts]  # motor 2 (rear left): rolls left and pitches up
        pinned = [13.0 <= t < 15.5 for t in ts]
        tilt = [35.0 if d and t >= 8.3 else 60.0 if t >= 14.5 else 0.0 for t, d in zip(ts, drop, strict=True)]
        msgs = {
            "ATT": build_series(
                0.0, 10.0, DesRoll=[0.0] * n, Roll=[-0.7 * x for x in tilt], DesPitch=[0.0] * n,
                Pitch=[0.7 * x for x in tilt],
            ),
            "RATE": build_series(
                0.0, 10.0, R=[-90.0 * d for d in drop], RDes=[90.0 * d for d in drop], ROut=[0.0] * n,
                P=[90.0 * d for d in drop], PDes=[-90.0 * d for d in drop], POut=[0.0] * n,
            ),
            "RCOU": build_series(
                0.0, 10.0, C1=[1120.0 if d or p else 1600.0 for d, p in zip(drop, pinned, strict=True)],
                C2=[1950.0 if d or p else 1600.0 for d, p in zip(drop, pinned, strict=True)],
                C3=[1600.0] * n, C4=[1600.0] * n,
            ),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "CTUN": build_series(0.0, 10.0, ThO=[0.4] * n),
        }  # fmt: skip
        params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0}
        (f,) = ThrustLossCheck().run(make_flight_log(msgs, params=params, vehicle_kind="copter"))
        assert (f.severity, f.title) == (Severity.CRITICAL, "Thrust loss on motor 2")
        return f

    early, late = run(True), run(False)
    assert early.evidence.time_start_s == 8.0 and "It began before that: at t=8.0s" in early.explanation
    assert late.evidence.time_start_s == 13.0 and "It began before that" not in late.explanation
    assert early.evidence.time_end_s == late.evidence.time_end_s


def test_the_frame_class_of_an_old_quadplane():
    def plane(version, frame_class, **params):
        return make_flight_log(
            params={"Q_FRAME_CLASS": frame_class, "Q_FRAME_TYPE": 1.0, **params},
            vehicle_kind="plane",
            firmware_version=f"ArduPlane V{version}",
        )

    quad, hexa = FRAME_GEOMETRY[(1, 1)], FRAME_GEOMETRY[(2, 1)]
    # Plane 3.7 and older: 0 is a quad, 1 a hexa (forum log 10124_0). From 3.8 on 0 is "undefined", flown as a quad (20896_0).
    assert frame_geometry(plane("3.6.0", 0.0)) == quad and frame_geometry(plane("3.7.1", 1.0)) == hexa
    assert frame_geometry(plane("3.8.0", 0.0)) == quad and frame_geometry(plane("3.8.0", 1.0)) == quad
    assert frame_geometry(plane("4.6.3", 2.0)) == hexa and frame_geometry(plane("4.6.3", 10.0)) is None
    # Those versions name an output's function RCn_FUNCTION.
    assert motor_channel(plane("3.6.0", 0.0, RC9_FUNCTION=33.0), 1) == "C9"
    log = make_flight_log(params={f"RC{n}_FUNCTION": 24.0 + n for n in range(9, 13)}, vehicle_kind="plane")
    assert MotorsCheck._motor_channels(log) == (["C9", "C10", "C11", "C12"], True)
    params = {f"SERVO{n}_FUNCTION": float(20 + n) for n in range(13, 17)}
    assert MotorsCheck._motor_channels(make_flight_log({}, params=params))[0] == [
        "C13",
        "C14",
        "C15",
        "C16",
    ]  # RCO2


def _named_by_firmware(outputs, hover_pwm=1591.0, climb=-0.5):
    """A level quad X whose firmware names motor 3 while its motors run at ``outputs``."""
    n, k = 200, 40
    cols = {f"C{i + 1}": [hover_pwm] * n + [outputs[i]] * k for i in range(4)}
    m = n + k
    log = make_flight_log(
        {
            "RCOU": build_series(0.0, 20.0, **cols),
            "CTUN": build_series(0.0, 20.0, ThI=[0.6] * m, ThO=[0.6] * m, CRt=[0.0] * n + [climb] * k),
            "ATT": build_series(
                0.0, 20.0, DesRoll=[0.0] * m, Roll=[0.0] * m, DesPitch=[0.0] * m, Pitch=[0.0] * m
            ),
            "BARO": build_series(0.0, 20.0, Alt=[0.0] * 10 + [5.0] * (m - 10)),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 500_000, "Id": 28}],
            "MSG": [{"TimeUS": 11_500_000, "Message": "Potential Thrust Loss (3)"}],
        },
        params={
            "FRAME_CLASS": 1,
            "FRAME_TYPE": 1,
            "MOT_SPIN_MIN": 0.15,
            "MOT_SPIN_MAX": 0.95,
            "MOT_THST_EXPO": 0.65,
        },
        vehicle_kind="copter",
    )
    (f,) = ThrustLossCheck().run(log)
    assert f.severity == Severity.CRITICAL
    return f


def test_a_copter_that_hovers_near_its_limit_has_no_failed_motor_in_the_firmware_message():
    f = _named_by_firmware((1780.0, 1790.0, 1900.0, 1830.0), hover_pwm=1800.0)
    assert f.title == "Thrust loss for lack of headroom: hovers at 71% of its thrust"
    assert (
        _named_by_firmware((1890.0, 1900.0, 1950.0, 1200.0), hover_pwm=1800.0).title
        == "Thrust loss on motor 3"
    )  # heavy, and its opposite idles as it does when a motor fails
    assert (
        "needs 71% of its thrust just to hover" in f.explanation
        and "Inspect that motor" not in f.recommendation
    )


def test_two_opposite_motors_above_the_others_are_a_yaw_torque_and_no_failed_motor():
    f = _named_by_firmware((1550.0, 1510.0, 1920.0, 1810.0))  # forum log 51962_1
    assert f.title == "Thrust loss for lack of headroom: one spin direction at its limit"
    assert "motors 3 and 4 both ran above the other two" in f.explanation


def test_a_motor_far_above_its_opposite_or_in_a_fast_fall_is_still_named():
    for outputs, climb in (
        (
            (1420.0, 1530.0, 1950.0, 1660.0),
            -0.4,
        ),  # 137629_0: motor 3 stopped, its opposite is second but far below
        ((1550.0, 1510.0, 1920.0, 1420.0), -0.4),  # the opposite lowered, as the mixer does for a dead motor
        ((1550.0, 1510.0, 1920.0, 1810.0), -4.0),  # falling: the outputs no longer show what the weight takes
    ):
        assert _named_by_firmware(outputs, climb=climb).title == "Thrust loss on motor 3"


def test_two_spin_directions_that_take_turns_at_the_limit_are_not_called_a_steady_torque():
    # Forum log 144337_0: motors 3 and 4 lead at the first warning, 1 and 2 at the later ones.
    n = 40
    up, down = [1940.0] * n, [1330.0] * n
    log = make_flight_log(
        {
            "RCOU": build_series(0.0, 20.0, C1=down + up, C2=down + up, C3=up + down, C4=up + down),
            "CTUN": build_series(0.0, 20.0, CRt=[-0.5] * 2 * n),
        },
        params={"FRAME_CLASS": 1, "FRAME_TYPE": 1},
        vehicle_kind="copter",
    )
    assert spin_pairs_at_limit(log, [1.5]) == [(3, 4)]
    assert spin_pairs_at_limit(log, [1.5, 3.5]) == [(3, 4), (1, 2)]


def _dropped_corner(
    *, lean=1.0, asked=0.0, peak=1950.0, all_rise=False, back=True, mode=5, alt=10.0, other_corner_too=False
):
    """Quad X at 10 Hz: at 12.0 s the corner of motor 2 (rear left) falls 33 deg and the craft is level again at 13.2 s."""
    n, at = 200, 120
    fall = [lean * x for x in (12.0, 24.0, 33.0, 32.0, 28.0, 20.0, 14.0, 10.0, 7.0, 5.5)]
    tilt, wish = np.zeros(n), np.zeros(n)
    tilt[at : at + 10] = fall
    if not back:
        tilt[at + 10 :] = 33.0
    wish[at - 2 : at + 10] = asked
    side = np.ones(n)
    out = {c: np.full(n, 1500.0) for c in ("C1", "C2", "C3", "C4")}
    out["C2"][at : at + 5] = peak
    if all_rise:
        for c in ("C1", "C3", "C4"):
            out[c][at : at + 5] = 1930.0
    if other_corner_too:  # the opposite corner, front left, six seconds later
        tilt[at + 60 : at + 70], side[at + 60 : at + 70] = fall, -1.0
        out["C3"][at + 60 : at + 65] = peak
    r = 0.7071
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        "EV": [{"TimeUS": 0, "Id": 10}],
        "ATT": build_series(
            0.0, 10.0, DesRoll=list(-r * wish), Roll=list(-r * tilt), DesPitch=list(r * wish), Pitch=list(r * side * tilt)
        ),
        "RCOU": build_series(0.0, 10.0, **{c: list(v) for c, v in out.items()}),
        "CTUN": build_series(0.0, 10.0, ThO=[0.4] * n),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 5 + [alt] * (n - 5)),
    }  # fmt: skip
    params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
    return ThrustLossCheck().run(make_flight_log(messages, params=params, vehicle_kind="copter"))


def test_a_corner_that_drops_and_comes_back_names_its_motor_as_a_warning():
    # Forum log 100508_0: 33 deg toward motor 2 with that motor at its maximum, back in 1.2 s.
    (f,) = _dropped_corner()
    assert (f.severity, f.title) == (
        Severity.WARN,
        "The corner of motor 2 dropped for a moment and came back",
    )
    assert f.evidence.samples["peak_err_deg"] == 33.0 and "One hard gust" in f.explanation


def test_a_lean_with_another_reason_is_no_dropped_corner():
    assert not _dropped_corner(
        peak=1880.0
    )  # 137474_0, 97877_1: not at its maximum, and the label names another motor
    assert not _dropped_corner(all_rise=True)  # every motor pushed: a climb or a gust
    assert not _dropped_corner(asked=-10.0)  # the target jumped to the other side, the craft only lags
    assert not _dropped_corner(lean=0.7)  # 72610_0: 22 deg in a windy descent
    assert not _dropped_corner(mode=15)  # AutoTune twitches the craft itself
    assert not _dropped_corner(alt=0.3)  # a leg that catches the ground
    assert not _dropped_corner(other_corner_too=True)  # two corners in turn


def test_a_corner_that_never_comes_back_is_left_to_the_loss_of_attitude():
    assert not any("came back" in f.title for f in _dropped_corner(back=False))


def test_a_weak_motor_below_its_maximum_lets_its_side_fall():
    # Forum log 87022_0 (hexa): motor 1 burnt out at 60% output while the opposite motor stood at idle for seconds.
    def run(lean=30.0, opposite=1150.0, weak=1700.0, before=0.0, alt=30.0, hover=1450.0):
        n, a, b = 300, 200, 215
        tilt, out = np.full(n, before), {c: np.full(n, hover) for c in ("C1", "C2", "C3", "C4")}
        tilt[a:b] = lean
        tilt[b:] = 0.0
        out["C2"][a:b], out["C1"][a:b] = weak, opposite  # quad X: rear left and front right
        r = 0.7071
        zero = np.zeros(n)
        messages = {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=-r * tilt, DesPitch=zero, Pitch=r * tilt),
            "RCOU": build_series(0.0, 10.0, **out),
            "CTUN": build_series(0.0, 10.0, ThO=[0.3] * n),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 5 + [alt] * (n - 5)),
        }
        params = {"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
        log = make_flight_log(messages, params=params, vehicle_kind="copter")
        return [(f.severity, f.title) for f in ThrustLossCheck().run(log)]

    assert run() == [(Severity.CRITICAL, "Thrust loss on motor 2")]
    assert run(lean=12.0) == []
    assert run(opposite=1300.0) == []  # there was more correction to give
    assert run(before=15.0) == []  # it had not held its target
    assert run(alt=0.5) == []
    # Forum logs 50593_1 (1 m up) and 55598_0 (opposite motor cut, but not to idle): the same fall with a wide lead, a warning.
    pattern = [(Severity.WARN, "Thrust-loss pattern on motor 2")]
    assert run(alt=1.1, weak=1850.0) == pattern
    assert run(opposite=1230.0) == pattern
    assert run(alt=1.1, opposite=1300.0) == []
    assert run(alt=0.5, weak=1850.0) == []  # tipping over on the ground
    assert run(alt=1.1, weak=1850.0, before=15.0) == []
    assert run(hover=np.nan, weak=np.nan, opposite=np.nan) == []  # outputs that hold no number
    assert (
        run(lean=-30.0) == []
    )  # it falls away from the motor that works hardest: that is the correction's lag


def test_a_thrust_loss_message_names_the_other_motors_that_ran_as_high():
    # Forum log 77975_0: motor 6 is named, motor 2 beside it stands at the maximum too.
    def told(outputs):
        [f] = ThrustLossCheck().run(_flight(outputs, msgs=[(12.0, "Potential Thrust Loss (2)")]))
        return f.explanation

    assert "Motor 3 ran as high then" in told((1300.0, 1950.0, 1930.0, 1300.0))
    assert "ran as high then" not in told((1300.0, 1950.0, 1850.0, 1300.0))
