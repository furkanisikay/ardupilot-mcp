"""Tests for the ESC power & temperature check."""

from __future__ import annotations

import pytest

from ardupilot_mcp.checks.esc import SILENT_ESC_TITLE, EscCheck
from ardupilot_mcp.model import Severity
from tests.helpers import build_series, interleave_instances, make_flight_log

N = 300  # 30 s at 10 Hz
PARAMS = {"FRAME_CLASS": 1, "MOT_SPIN_MIN": 0.08, "MOT_PWM_MIN": 1000, "MOT_PWM_MAX": 2000}


def _flight(curr, volt, out, *, params=None, esc=None):
    bat = build_series(0.0, 10.0, Volt=volt, Curr=curr)
    rcou = build_series(0.0, 10.0, **{f"C{n}": out for n in range(1, 5)})
    msgs = {"BAT": bat, "RCOU": rcou, "EV": [{"TimeUS": 0, "Id": 10}]}
    if esc is not None:
        msgs["ESC"] = esc
    return make_flight_log(msgs, params=params or PARAMS, vehicle_kind="copter")


def test_no_battery_or_outputs_no_findings():
    assert EscCheck().run(make_flight_log({}, vehicle_kind="copter")) == []


def test_motors_lose_power_while_commanded():
    # The 132194 forum crash: 8.6 A -> 0.2 A while RCOU still asks ~1300 us, voltage holds
    # (rises once unloaded), the log keeps running.
    curr = [8.5] * 150 + [0.2] * 150
    volt = [14.9] * 150 + [15.1] * 150
    findings = EscCheck().run(_flight(curr, volt, [1300] * N))
    assert [(f.title, f.severity) for f in findings] == [
        ("Motors lost power while still commanded", Severity.CRITICAL)
    ]
    assert findings[0].evidence.time_start_s == 15.0
    assert findings[0].evidence.samples["volt_after"] == 15.1


def test_landing_with_motors_at_idle_is_not_a_power_cut():
    curr = [8.5] * 150 + [0.2] * 150
    out = [1400] * 150 + [1050] * 150  # outputs at spin-min after touchdown
    assert EscCheck().run(_flight(curr, [14.9] * N, out)) == []


def test_a_big_craft_that_falls_and_then_lies_armed_at_idle_lost_its_motors():
    # Forum log 141765_0: 60 A -> 1.7 A (the electronics) at 182.7 s; it fell for 2 s and lay at idle.
    curr = [60.0] * 150 + [1.7] * 150
    out = [1650] * 170 + [1080] * 130
    findings = EscCheck().run(_flight(curr, [21.0] * 150 + [22.1] * 150, out))
    assert [f.title for f in findings] == ["Motors lost power while still commanded"]
    assert findings[0].evidence.samples["mean_motor_output_pwm"] == 1650
    assert "replace the ESC before flying again" in findings[0].recommendation
    brief = [1650] * 155 + [1080] * 145  # commanded for only 0.5 s after the current fell: a landing
    assert EscCheck().run(_flight(curr, [21.0] * N, brief)) == []


def test_a_wreck_lying_still_did_not_lose_its_motors_in_the_air():
    # Benchmark log 128873_2: upside down on the ground for 0.5 s before the current ended.
    log = _flight([34.0] * 150 + [0.9] * 150, [14.0] * N, [1450] * N)
    for spin, expected in ((0.02, 0), (1.2, 1)):
        imu = build_series(0.0, 10.0, GyrX=[spin] * N, GyrY=[0.0] * N, GyrZ=[0.0] * N)
        msgs = {m: log.get(m) for m in ("BAT", "RCOU", "EV")} | {"IMU": imu}
        assert len(EscCheck().run(make_flight_log(msgs, params=PARAMS, vehicle_kind="copter"))) == expected


def test_battery_disconnect_is_left_to_the_power_check():
    curr = [8.5] * 150 + [0.0] * 150
    volt = [14.9] * 150 + [0.5] * 150  # the pack itself is gone
    assert EscCheck().run(_flight(curr, volt, [1300] * N)) == []


def test_a_single_low_current_sample_is_a_glitch():
    curr = [8.5] * 150 + [0.2] * 3 + [8.5] * 147
    assert EscCheck().run(_flight(curr, [14.9] * N, [1300] * N)) == []


def test_a_current_that_read_nothing_before_while_the_craft_flew_on_shows_no_cut():
    # Forum log 69850_0: 0 A for a second at the hover output, 130 A at a lower one, and then "0 A for 1.4 s".
    curr = [8.5] * 50 + ([0.0] * 8 + [40.0] * 12) * 5 + [0.0] * 150
    assert EscCheck().run(_flight(curr, [14.9] * N, [1300] * N)) == []
    # At a lower output a craft may draw as little and still fly: the cut stands.
    out = [1300] * 50 + ([1100] * 8 + [1300] * 12) * 5 + [1300] * 150
    assert len(EscCheck().run(_flight(curr, [14.9] * N, out))) == 1


def test_a_cut_that_the_end_of_the_recording_cuts_short_counts():
    # Forum log 29310_0: five samples at 0.1 A before the log ends, the outputs at up to 1950 us.
    curr, volt = [20.0] * 150 + [0.1] * 6, [23.6] * 150 + [24.5] * 6
    (f,) = EscCheck().run(_flight(curr, volt, [1600] * 156))
    assert f.title == "Motors lost power while still commanded"
    assert "to the end of the recording" in f.explanation
    assert (
        EscCheck().run(_flight(curr[:-3], volt[:-3], [1600] * 153)) == []
    )  # too few samples to tell from a glitch


def _esc(temps_by_inst):
    return interleave_instances(
        "Instance",
        {
            i: build_series(0.0, 10.0, Temp=t, RPM=[0.0] + [5000.0] * (len(t) - 1))
            for i, t in temps_by_inst.items()
        },
    )


def _temp_log(temps_by_inst):
    msgs = {"ESC": _esc(temps_by_inst), "EV": [{"TimeUS": 0, "Id": 10}]}
    return make_flight_log(msgs, params=PARAMS, vehicle_kind="copter")


def test_hot_escs_within_the_protection_range_are_noted():
    # Heated from 30 to 110 degC: inside BLHeli_S's 80-140 degC protection-threshold range.
    temps = [30.0] * 100 + [110.0] * 200
    f = [x for x in EscCheck().run(_temp_log({0: temps, 1: [30.0] * N})) if x.title == "Hot ESCs"]
    assert [x.severity for x in f] == [Severity.INFO]
    assert f[0].evidence.samples["hottest_held_temp_c"] == 110.0


def test_escs_above_every_threshold_warn():
    temps = [30.0] * 100 + [150.0] * 200
    f = [x for x in EscCheck().run(_temp_log({0: temps})) if x.title == "Hot ESCs"]
    assert [x.severity for x in f] == [Severity.WARN]


def test_a_brief_temperature_spike_is_ignored():
    temps = [30.0] * 150 + [150.0] * 10 + [30.0] * 140  # 1 s
    assert EscCheck().run(_temp_log({0: temps})) == []


def test_temperature_already_high_with_the_motor_stopped_is_not_judged():
    # One log reads 140-160 degC from power-on and never rises with load.
    findings = EscCheck().run(_temp_log({0: [159.0] * N}))
    assert [f.title for f in findings] == ["ESC temperature telemetry not judged"]
    assert findings[0].severity == Severity.INFO


def _quadplane(curr, volt, out, params=None, second_curr=None):
    p = {
        "Q_ENABLE": 1,
        "Q_M_SPIN_MIN": 0.15,
        "Q_M_PWM_MIN": 1000,
        "Q_M_PWM_MAX": 2000,
        **{f"SERVO{n}_FUNCTION": 33 + n - 9 for n in range(9, 13)},
        **(params or {}),
    }
    bat = build_series(0.0, 10.0, Volt=volt, Curr=curr)
    if second_curr is not None:
        bat = interleave_instances("Inst", {0: bat, 1: build_series(0.0, 10.0, Volt=volt, Curr=second_curr)})
    rcou = build_series(0.0, 10.0, **{f"C{n}": out for n in range(9, 13)})
    return make_flight_log(
        {"BAT": bat, "RCOU": rcou, "EV": [{"TimeUS": 0, "Id": 10}]}, params=p, vehicle_kind="plane"
    )


def test_quadplane_vtol_motors_losing_power():
    # Forum log 142142_0: 46 A -> 0 A while the VTOL motors (SERVO9-12) were driven at 1800+ us.
    findings = EscCheck().run(_quadplane([46.0] * 150 + [0.0] * 150, [22.9] * 150 + [24.2] * 150, [1850] * N))
    assert [(f.title, f.severity) for f in findings] == [
        ("Motors lost power while still commanded", Severity.CRITICAL)
    ]


def test_the_power_cut_is_judged_on_the_battery_that_feeds_the_motors():
    # Forum log 31535_1: battery 1 fed the forward motor (0-20 A), battery 2 the four lift motors (75 A).
    forward = [20.0] * 150 + [0.0] * 150
    assert EscCheck().run(_quadplane(forward, [16.4] * N, [1850] * N)) != []
    lift = [60.0, 61.0] * (N // 2)
    assert EscCheck().run(_quadplane(forward, [16.4] * N, [1850] * N, second_curr=lift)) == []
    spike = [0.5] * 40 + [90.0] + [0.5] * (N - 41)
    for broken in ([60.0] * N, spike):  # a monitor that never moves, or jumped once, does not feed them
        assert EscCheck().run(_quadplane(forward, [16.4] * N, [1850] * N, second_curr=broken)) != []


def test_plane_without_vtol_motors_is_not_judged_for_a_power_cut():
    findings = EscCheck().run(_quadplane([46.0] * 150 + [0.0] * 150, [22.9] * N, [1850] * N, {"Q_ENABLE": 0}))
    assert findings == []


def _forward_log(
    *,
    cut_a=5.0,
    throttle=90.0,
    volt_after=15.0,
    alt_end=100.0,
    before_a=50.0,
    mode=10,
    qtun=None,
    again_a=(),
    eased_from=90.0,
):
    """60 s of powered flight, then 40 s with the throttle open and ``cut_a`` amps (forum log 99302_0)."""
    n, on = 1000, 600
    off = n - on
    sink = [200.0 - (200.0 - alt_end) * k / off for k in range(off)]
    return make_flight_log(
        {
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
            "BAT": build_series(
                0.0,
                10.0,
                Volt=[15.0] * on + [volt_after] * off,
                Curr=[before_a] * on + [cut_a] * (off - len(again_a)) + list(again_a),
            ),
            "CTUN": build_series(0.0, 10.0, ThO=[90.0] * (on - 30) + [eased_from] * 30 + [throttle] * off),
            "BARO": build_series(0.0, 10.0, Alt=[200.0] * on + sink),
            "GPS": build_series(0.0, 10.0, Spd=[18.0] * n),
            "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
            "EV": [{"TimeUS": 0, "Id": 10}],
            **({"QTUN": build_series(0.0, 10.0, ThO=[qtun] * on)} if qtun else {}),
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def test_a_plane_whose_forward_motor_stopped_at_open_throttle():
    (f,) = EscCheck().run(_forward_log())
    assert f.severity == Severity.CRITICAL and f.title == "Forward motor lost power while still commanded"
    assert f.evidence.time_start_s == 60.0
    assert f.evidence.samples["current_same_throttle_earlier_a"] == 50.0


def test_a_forward_motor_that_drew_its_current_again_had_not_failed():
    (f,) = EscCheck().run(_forward_log(again_a=[45.0] * 100))  # forum log 109650_0
    assert f.severity == Severity.WARN and "drew its current again" in f.explanation
    for short in ([45.0] * 20, [8.0] * 100):  # 2 s of it, or far less than before: the motor stayed gone
        (f,) = EscCheck().run(_forward_log(again_a=short))
        assert f.severity == Severity.CRITICAL and "drew its current again" not in f.explanation


def test_a_current_that_fell_as_the_throttle_came_down_is_a_note():
    # Forum logs 42576_0 and 109650_0, both good flights: the air turns the propeller for a while.
    (f,) = EscCheck().run(_forward_log(again_a=[45.0] * 100, throttle=82.0, eased_from=95.0))
    assert f.severity == Severity.INFO and "had just come down" in f.explanation
    # Forum log 98734_0: the title still said that the motor lost power.
    assert "lost power" not in f.title and "had stopped" not in f.explanation
    (f,) = EscCheck().run(_forward_log(throttle=82.0, eased_from=95.0))  # it stayed gone
    assert f.severity == Severity.CRITICAL


def test_a_motor_that_came_back_once_and_then_stopped_for_good_is_critical():
    curr = [50.0] * 600 + [5.0] * 100 + [45.0] * 200 + [5.0] * 400
    n = len(curr)
    alt = [200.0] * 600 + [200.0 - 0.3 * k for k in range(100)] + [170.0] * 200
    alt += [170.0 - 0.4 * k for k in range(400)]
    msgs = {
        "MODE": [{"TimeUS": 0, "ModeNum": 10}],
        "BAT": build_series(0.0, 10.0, Volt=[15.0] * n, Curr=curr),
        "CTUN": build_series(0.0, 10.0, ThO=[90.0] * n),
        "BARO": build_series(0.0, 10.0, Alt=alt),
        "GPS": build_series(0.0, 10.0, Spd=[18.0] * n),
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    (f,) = EscCheck().run(make_flight_log(msgs, vehicle_type="ArduPlane", vehicle_kind="plane"))
    assert f.severity == Severity.CRITICAL and f.evidence.time_start_s == 90.0


def test_a_low_current_that_is_not_a_stopped_forward_motor():
    assert not EscCheck().run(_forward_log(throttle=10.0))  # the throttle was cut
    assert not EscCheck().run(_forward_log(cut_a=25.0))  # half the current: a dive or a lighter load
    assert not EscCheck().run(_forward_log(volt_after=9.0))  # the battery failed
    assert not EscCheck().run(_forward_log(alt_end=200.0))  # only the sensor died: the plane kept its height
    assert not EscCheck().run(_forward_log(before_a=0.5, cut_a=0.0))  # the sensor never read
    assert not EscCheck().run(_forward_log(mode=18))  # QHOVER: the pusher is not flying the plane
    assert not EscCheck().run(_forward_log(qtun=0.4))  # the lift motors drew the earlier current


def test_a_craft_that_does_not_fall_kept_its_motors():
    # Forum log 125755_0: a fuel cell carried the load, so the battery current fell to nothing in a hover.
    log = _flight([8.5] * 150 + [0.2] * 150, [14.9] * N, [1300] * N)
    for climb, expected in ((-0.5, 0), (-5.0, 1)):
        ctun = build_series(0.0, 10.0, CRt=[0.0] * 150 + [climb] * 150)
        msgs = {m: log.get(m) for m in ("BAT", "RCOU", "EV")} | {"CTUN": ctun}
        assert len(EscCheck().run(make_flight_log(msgs, params=PARAMS, vehicle_kind="copter"))) == expected


def test_a_craft_still_in_the_air_half_a_minute_later_kept_its_motors():
    # Forum logs 91678_1 (a dip of the current while it was thrown about, then 138 s of hover) and 20763_0; a wreck that
    # lies armed for a minute (142142_0) fell and does not come down any further.
    n, cut = 1000, 150
    msgs = {
        "BAT": build_series(0.0, 10.0, Volt=[14.9] * n, Curr=[8.5] * cut + [0.2] * (n - cut)),
        "RCOU": build_series(0.0, 10.0, C1=[1300] * n, C2=[1300] * n, C3=[1300] * n, C4=[1300] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "CTUN": build_series(0.0, 10.0, CRt=[0.0] * cut + [-3.0] * 30 + [-0.2] * (n - cut - 30)),
    }
    for later, landed, expected in ((12.0, 6.0, 0), (0.0, 0.0, 1), (1.0, 0.0, 1)):
        alt = [15.0] * cut + [later] * (n - cut - 100) + [landed] * 100
        log = make_flight_log(
            msgs | {"BARO": build_series(0.0, 10.0, Alt=alt)}, params=PARAMS, vehicle_kind="copter"
        )
        assert len(EscCheck().run(log)) == expected


def test_power_lost_after_the_craft_tipped_over_is_a_warning():
    # Forum logs 42527_0 and 49427_0: the tumble came first.
    log = _flight([8.5] * 150 + [0.2] * 150, [14.9] * N, [1300] * N)
    for over_at, severity in ((144, Severity.WARN), (155, Severity.CRITICAL)):
        zero = [0.0] * N
        roll = [0.0] * over_at + [90.0] * (N - over_at)
        att = build_series(0.0, 10.0, DesRoll=zero, Roll=roll, DesPitch=zero, Pitch=zero)
        msgs = {m: log.get(m) for m in ("BAT", "RCOU", "EV")} | {"ATT": att}
        (f,) = EscCheck().run(make_flight_log(msgs, params=PARAMS, vehicle_kind="copter"))
        assert f.severity == severity and ("tumbled_at_s" in f.evidence.samples) == (
            severity == Severity.WARN
        )


def test_the_telemetry_of_all_escs_stopping_before_the_tumble_makes_the_power_loss_the_cause():
    # Forum log 135782_0: the telemetry stopped at 42.66 s, the craft tipped over at 42.85 s, the current went at 43.3 s.
    log = _flight([8.5] * 150 + [0.2] * 150, [14.9] * N, [1300] * N)
    zero = [0.0] * N
    att = build_series(0.0, 10.0, DesRoll=zero, Roll=[0.0] * 144 + [90.0] * 156, DesPitch=zero, Pitch=zero)

    def run(*samples: int):
        rows = [build_series(0.0, 10.0, RPM=[9000.0] * n) for n in samples]
        esc = interleave_instances("Instance", dict(enumerate(rows)))
        msgs = {m: log.get(m) for m in ("BAT", "RCOU", "EV")} | {"ATT": att, "ESC": esc}
        (f,) = EscCheck().run(make_flight_log(msgs, params=PARAMS, vehicle_kind="copter"))
        return f

    f = run(142, 142, 142, 142)
    assert f.severity == Severity.CRITICAL and "tumbled_at_s" not in f.evidence.samples
    assert f.evidence.time_start_s == pytest.approx(14.2) and "all 4 ESCs" in f.explanation
    assert run(148, 148, 148, 148).severity == Severity.WARN  # it stopped with the tumble
    assert run(N, N, N, N).severity == Severity.WARN  # it never stopped
    assert run(142, N, N, N).severity == Severity.WARN  # one ESC only
    assert run(142).severity == Severity.WARN  # a single ESC reports


def _glide_log(
    *, dive=0.0, sink=2.5, throttle=80.0, des_pitch=10.0, roll=10.0, climbed=60.0, curr=None, regain=False
):
    """20 s of climb, 40 s of cruise, then 20 s with the throttle at ``throttle`` in which the plane sinks (121573_0)."""
    n, on = 1000 if regain else 800, 600
    after = [climbed - sink * k / 10 for k in range(200)]
    after += [after[-1] + 2.0 * k / 10 for k in range(n - on - 200)]
    alt = [climbed * k / 200 for k in range(200)] + [climbed] * (on - 200)
    msgs = {
        "MODE": [{"TimeUS": 0, "ModeNum": 10}],
        "CTUN": build_series(0.0, 10.0, ThO=[80.0] * 200 + [50.0] * 400 + [throttle] * (n - on), As=[15.0] * on + [15.0 + dive] * (n - on)),
        "BARO": build_series(0.0, 10.0, Alt=alt + after),
        "GPS": build_series(0.0, 10.0, Spd=[14.0] * n),
        "ATT": build_series(0.0, 10.0, Roll=[roll] * n, DesRoll=[roll] * n, Pitch=[0.0] * n, DesPitch=[des_pitch] * n)
        if des_pitch is not None
        else build_series(0.0, 10.0, Roll=[roll] * n, Pitch=[0.0] * n),
        "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }  # fmt: skip
    if curr is not None:
        msgs["BAT"] = build_series(0.0, 10.0, Volt=[15.0] * n, Curr=[curr] * n)
    return make_flight_log(msgs, vehicle_type="ArduPlane", vehicle_kind="plane")


def test_a_plane_that_glides_down_with_the_throttle_open_lost_its_motor():
    (f,) = EscCheck().run(_glide_log())
    assert f.severity == Severity.CRITICAL and f.title == "Forward motor lost power while still commanded"
    assert f.evidence.samples["energy_height_loss_ms"] >= 1.0 and f.evidence.time_start_s >= 55.0
    assert not EscCheck().run(_glide_log(sink=0.5))  # it nearly held its height
    assert not EscCheck().run(_glide_log(throttle=30.0))  # a descent on a closed throttle
    assert not EscCheck().run(_glide_log(des_pitch=-15.0))  # a commanded dive
    assert not EscCheck().run(_glide_log(roll=80.0))  # a spiral
    assert not EscCheck().run(_glide_log(climbed=5.0))  # it had never climbed on that throttle
    assert not EscCheck().run(_glide_log(regain=True))  # it climbed again: a gust or a hard turn (145690_12)
    assert not EscCheck().run(_glide_log(des_pitch=None))  # the demand is not logged
    assert not EscCheck().run(_glide_log(dive=8.0))  # out of a dive, with drag to pay for its speed
    assert not EscCheck().run(_glide_log(curr=40.0))  # the motor still drew its current


def test_a_helicopter_motor_that_stops_while_its_output_is_held():
    # Forum log 143932_0: 17 A to 0.4 A with the rotor speed output held; the rotor carried it for two seconds.
    n, cut = 300, 150
    msgs = {
        "BAT": build_series(0.0, 10.0, Volt=[42.3] * cut + [43.7] * cut, Curr=[17.0] * cut + [0.5] * cut),
        "RCOU": build_series(0.0, 10.0, C1=[1400.0] * n, C8=[1660.0] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "CTUN": build_series(0.0, 10.0, CRt=[0.0] * (cut + 25) + [-4.0] * (cut - 25)),
    }
    params = {
        "FRAME_CLASS": 6,
        "SERVO1_FUNCTION": 33,
        "SERVO8_FUNCTION": 31,
        "SERVO8_MIN": 1100,
        "SERVO8_MAX": 1900,
    }
    (f,) = EscCheck().run(make_flight_log(msgs, params=params, vehicle_kind="heli"))
    assert f.severity == Severity.CRITICAL and f.evidence.time_start_s == 15.0
    assert "stored energy" in f.explanation
    # Throttle hold (the output goes to its minimum) is an autorotation, not a failure.
    msgs["RCOU"] = build_series(0.0, 10.0, C1=[1400.0] * n, C8=[1660.0] * cut + [1100.0] * cut)
    assert EscCheck().run(make_flight_log(msgs, params=params, vehicle_kind="heli")) == []


def test_full_throttle_without_lift_off_or_current_is_reported():
    # Forum log 139328_0: an ESC power limit held low-kV motors back; 2.3 A at 90 % throttle.
    def run(amps, climb=0.0):
        thr = [0.0] * 100 + [0.9] * 20 + [0.0] * 30
        alt = [0.1] * 100 + [0.1 + climb] * 50
        msgs = {
            "BAT": build_series(0.0, 10.0, Volt=[23.4] * 150, Curr=[1.3] * 100 + [amps] * 20 + [1.3] * 30),
            "CTUN": build_series(0.0, 10.0, ThO=thr, Alt=alt),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        return EscCheck().run(make_flight_log(msgs, params=PARAMS, vehicle_kind="copter"))

    (f,) = run(2.3)
    assert f.severity == Severity.WARN and f.title.startswith("No lift-off at high throttle")
    assert run(35.0) == []  # the motors turn: too heavy, or a weak battery
    assert len(run(2.3, climb=0.8)) == 1  # propeller wash on the barometer
    assert run(2.3, climb=1.2) == [] and run(2.3, climb=3.0) == []


def _fall(*, carried=0.1, out=1700, yaw_rate=2.0, climb=-3.0, curr=None, before=0.0, second_imu=None):
    """12 s in a hover, then half a second in which the propellers carry ``carried`` g."""
    n, k = 500, 300  # 25 Hz
    fall = range(k, k + 13)
    noise = [0.01 * (i % 3) for i in range(n)]  # a live accelerometer never repeats itself

    def during(hover, falling):
        return [falling if i in fall else hover for i in range(n)]

    msgs = {
        "IMU": build_series(0.0, 25.0, AccX=noise, AccY=[0.0] * n, AccZ=during(-9.8, -9.8 * carried)),
        "RCOU": build_series(0.0, 25.0, **{f"C{m}": during(1450, out) for m in range(1, 5)}),
        "RATE": build_series(0.0, 25.0, Y=during(0.0, yaw_rate)),
        "CTUN": build_series(0.0, 25.0, CRt=[before] * (k + 5) + [climb] * (n - k - 5)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    if second_imu is not None:
        z = [-9.8] * n if second_imu == "stuck" else during(-9.8, -9.8 * second_imu)
        other = build_series(
            0.0, 25.0, AccX=[0.0] * n if second_imu == "stuck" else noise, AccY=[0.0] * n, AccZ=z
        )
        msgs["IMU"] = [r | {"I": i} for i, imu in enumerate((msgs["IMU"], other)) for r in imu]
    if curr is not None:
        msgs["BAT"] = build_series(0.0, 25.0, Volt=[22.0] * n, Curr=during(200.0, curr))
    found = EscCheck().run(make_flight_log(msgs, params=PARAMS, vehicle_kind="copter"))
    return [(f.title, f.severity, f.evidence.time_start_s) for f in found]


def test_free_fall_with_the_outputs_up_is_a_loss_of_all_motors():
    lost = [("Motors lost power while still commanded", Severity.CRITICAL, 12.0)]
    assert _fall() == lost  # no battery monitor
    assert _fall(curr=70.0) == lost  # a monitor whose reading lags: 144337_0

    assert _fall(carried=0.5) == []  # the other motors still carry
    assert _fall(yaw_rate=150.0) == []  # one motor stopped and took its yaw torque along: 139836_0
    assert _fall(out=1200) == []  # the throttle was closed: a dive or a drop
    assert _fall(climb=-0.2) == []  # it never fell: the accelerometer is wrong
    assert _fall(before=-3.0) == []  # nor in a steady descent
    assert _fall(second_imu=0.1) == lost and _fall(second_imu=1.0) == []  # they disagree
    assert _fall(second_imu="stuck") == lost and _fall(second_imu=0.4) == lost  # dead, or a little off


def test_a_full_telemetry_byte_is_no_temperature():
    # 124711_0: two ESCs report 0 and 255, the others steps of nothing.
    hot = [30.0] * 100 + [110.0] * (N - 100)
    assert any(f.title == "Hot ESCs" for f in EscCheck().run(_temp_log({0: hot})))
    assert not any(
        f.title == "Hot ESCs" for f in EscCheck().run(_temp_log({0: hot, 1: [0.0, 255.0] * (N // 2)}))
    )
    stray = [150.0 if i > 100 else 30.0 for i in range(N)]
    stray[150] = 255.0
    (f,) = [x for x in EscCheck().run(_temp_log({0: stray})) if x.title == "Hot ESCs"]
    assert f.evidence.samples["hottest_held_temp_c"] == 150.0


def test_a_forward_motor_that_stops_while_the_throttle_dips_and_the_lift_motors_catch_the_plane():
    # Forum log 141495_1: 0.2 A for 13 s, the throttle once at 45%; the sensor reads 0.3 A in the hover, so the lift motors are not on it.
    def run(hover_a, dip_a=20.0, after_ms=18.0):
        n = 1200
        thr = (
            [70.0] * 300 + [45.0] * 300 + [70.0] * 20 + [45.0] * 20 + [70.0] * 60 + [0.0] * 100 + [70.0] * 400
        )
        curr = [40.0] * 300 + [dip_a] * 300 + [0.2] * 100 + [hover_a] * 100 + [40.0] * 400
        lift = [0.0] * 640 + [0.4] * 560
        alt = [100.0] * 600 + [100.0 - 0.4 * k for k in range(100)] + [60.0] * 500
        log = make_flight_log(
            {
                "MODE": [{"TimeUS": 0, "ModeNum": 10}],
                "BAT": build_series(0.0, 10.0, Volt=[23.0] * n, Curr=curr),
                "CTUN": build_series(0.0, 10.0, ThO=thr),
                "QTUN": build_series(0.0, 10.0, ThO=lift),
                "BARO": build_series(0.0, 10.0, Alt=alt),
                "GPS": build_series(0.0, 10.0, Spd=[18.0] * 800 + [after_ms] * 400),
                "STAT": build_series(0.0, 10.0, isFlying=[1] * n),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
        )
        return [f for f in EscCheck().run(log) if f.title == "Forward motor lost power while still commanded"]

    (f,) = run(0.3)
    assert f.evidence.time_start_s == 60.0 and f.severity == Severity.WARN  # it drew its current again later
    assert "reads the forward motor alone" in f.explanation
    (down,) = run(0.3, after_ms=0.0)  # 140979_1: its current came back only on the ground
    assert down.severity == Severity.CRITICAL
    assert not run(60.0)  # the lift motors are on this sensor: 4 s on the wing are too short
    assert not run(60.0, dip_a=0.5)


def test_motors_that_send_no_speed_over_bidirectional_dshot():
    # Forum log 137549_0: an octocopter on a board whose outputs 5 to 8 cannot read the ESCs back.
    def found(speaking, mask=255.0, mode=3.0):
        params = {f"SERVO{n}_FUNCTION": 32.0 + n for n in range(1, 9)}
        params |= {
            "SERVO_BLH_BDMASK": mask,
            "INS_HNTCH_ENABLE": 1.0,
            "INS_HNTCH_MODE": mode,
            "FRAME_CLASS": 3.0,
            "FRAME_TYPE": 1.0,
        }
        esc = interleave_instances(
            "Instance", {i: build_series(0.0, 10.0, RPM=[9000.0] * 20) for i in speaking}
        )
        log = make_flight_log({"ESC": esc}, params=params, vehicle_kind="copter")
        return [f for f in EscCheck().run(log) if f.title == SILENT_ESC_TITLE]

    (f,) = found(range(4))
    assert (
        f.severity == Severity.WARN and "motor5 (output 5)" in f.explanation and "motor4" not in f.explanation
    )
    assert f.evidence.samples == {"motors_asked": 8, "motors_silent": 4}
    (f,) = found(range(4), mode=1.0)  # 118077_0: the notch follows the throttle
    assert f.severity == Severity.INFO
    assert not found(range(8)) and not found(range(4), mask=15.0)
    assert not found(range(8, 12), mask=15.0)  # an older build that counts the outputs differently
