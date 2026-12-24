# SPDX-License-Identifier: AGPL-3.0-only
"""Ground time the land detector does not report: idle motors on the ground, and a craft that lies where it crashed."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.attitude import AttitudeTrackingCheck, airborne_mask, standing_mask
from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.checks.firmware import CRASH_TITLE, FirmwareVerdictsCheck
from ardupilot_mcp.checks.motors import MotorsCheck
from ardupilot_mcp.checks.rcin import THROTTLE_CUT_TITLE, RCInputCheck
from ardupilot_mcp.checks.thrust_loss import ThrustLossCheck
from ardupilot_mcp.model import Severity
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.timeline import _climbed_away, lying_after_hits
from tests.helpers import build_series, make_flight_log

T = np.arange(0.0, 40.0, 0.1)
HIT_S = 30.0


def _log(*, throttle, lean=0.0, want=0.0, height=10.0, hit=False, outputs=None, disarm=39.0, **messages):
    """Armed at 0 s and flying from 1 s by the land detector, which never reports a landing."""
    zero = np.zeros(T.size)
    acc_z = np.full(T.size, -9.81)
    if hit:
        acc_z[np.isclose(T, HIT_S)] = -80.0
    outputs = outputs if outputs is not None else [1500.0] * 4
    msgs = {
        "ATT": build_series(0.0, 10.0, DesRoll=zero + want, Roll=zero + lean, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero),
        "CTUN": build_series(0.0, 10.0, ThO=zero + throttle),
        "IMU": build_series(0.0, 10.0, AccX=zero, AccY=zero, AccZ=acc_z, GyrX=zero, GyrY=zero, GyrZ=zero),
        "BARO": build_series(0.0, 10.0, Alt=zero + height),
        "RCOU": build_series(0.0, 10.0, **{f"C{i + 1}": zero + v for i, v in enumerate(outputs)}),
        "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}, {"TimeUS": int(disarm * 1e6), "Id": 11}],
        **messages,
    }  # fmt: skip
    return make_flight_log(msgs, vehicle_kind="copter", params={"FRAME_CLASS": 1.0, "FRAME_TYPE": 1.0})


def test_a_copter_that_landed_and_tips_over_without_throttle_is_on_the_ground():
    # Forum log 66455_0: it stood for five seconds, then fell over, and no landing was ever reported.
    def stands(tipping_throttle, lean=60.0, idle=0.0):
        throttle = np.where(T < 20.0, 0.3, np.where(T < 28.0, idle, tipping_throttle))
        height = np.where(T < 2.0, 0.0, np.where(T < 19.0, 10.0, 0.0))
        return standing_mask(
            _log(throttle=throttle, lean=np.where(T < 28.0, 0.0, lean), height=height),
            np.array([10.0, 25.0, 32.0]),
        ).tolist()

    assert stands(0.0) == [False, True, True]
    assert stands(0.04) == [False, True, False]  # its throttle was raised: a takeoff that flips (69283_1)
    assert stands(0.3) == [False, True, False]
    assert stands(0.3, idle=0.3) == [False, False, False]


def test_a_throttle_that_is_not_recorded_is_no_idle_throttle():
    # Forum log 10077_0: CTUN.ThO is 0 through three flights.
    height = np.where(T < 2.0, 0.0, 10.0)
    assert not standing_mask(_log(throttle=0.0, height=height), T).any()
    assert standing_mask(_log(throttle=0.0, height=0.0), T[:-1]).all()  # it never flew


def _crashed(**kw):
    """Hovers, leans over in the last second before it hits the ground at HIT_S, and lies there armed."""
    lean = np.where(T < HIT_S - 0.5, 0.0, 70.0)
    height = np.where(T < 2.0, 0.0, np.where(T < HIT_S, 10.0, 0.0))
    return _log(**{"throttle": 0.3, "lean": lean, "height": height, "hit": True} | kw)


def test_the_time_a_craft_lies_after_its_crash_is_not_flight():
    log = _crashed()
    (span,) = lying_after_hits(log)
    assert abs(span[0] - HIT_S) < 0.2 and span[1] == 39.0
    assert airborne_mask(log, np.array([20.0, 35.0])).tolist() == [True, False]
    assert airborne_mask(
        _log(throttle=0.3, height=np.where(T < 2.0, 0.0, 10.0)), np.array([20.0, 35.0])
    ).tolist() == [True, True]


def test_a_disarm_after_the_impact_is_not_in_flight():
    # Forum log 67240_0: the pilot disarmed 0.7 s after the crash.
    def told(log):
        return any(f.title.startswith("Disarmed in flight") for f in EventsCheck().run(log))

    arm = [{"TimeUS": 0, "ArmState": 1, "Method": 2}, {"TimeUS": 30_700_000, "ArmState": 0, "Method": 2}]
    assert not told(_crashed(ARM=arm, disarm=30.7))
    falls = _log(
        throttle=0.3, height=np.where(T < 2.0, 0.0, 10.0), ARM=arm, disarm=30.7, IMU=[]
    )  # its constant 1 g is no fall
    assert told(falls)


def test_motor_averages_count_the_flight_and_not_the_wreck():
    # Forum log 65966_0: motor 1 stood at its maximum for 20 s after the crash.
    def told(log):
        return {f.title for f in MotorsCheck().run(log) if f.title.startswith(("Motor output", "Motor sat"))}

    pinned = np.where(T < HIT_S, 1500.0, 1950.0)
    outputs = [pinned, 1500.0, 1500.0, 1500.0]
    up = np.where(T < 2.0, 0.0, 10.0)
    assert told(_log(throttle=0.3, height=up, outputs=[np.where(T < 25.0, 1500.0, 1950.0), *outputs[1:]])) == {
        "Motor saturation (motor 1)", "Motor output imbalance"
    }  # fmt: skip
    assert told(_crashed(outputs=outputs)) == set()
    # Idle on the ground at the start hides nothing: 200 us apart in the air.
    split = np.where(T < 20.0, 1150.0, 1700.0)
    level = np.where(T < 20.0, 1150.0, 1500.0)
    ground = np.where(T < 20.0, 0.0, 0.3)
    height = np.where(T < 21.0, 0.0, 10.0)
    outputs = [split, level, level, level]
    assert told(_log(throttle=ground, height=height, outputs=outputs)) == {"Motor output imbalance"}
    # Four seconds in the air say nothing about its balance.
    assert told(_log(throttle=ground, height=height, outputs=outputs, disarm=24.0)) == set()


def test_a_thrust_loss_message_of_a_wreck_names_no_motor():
    message = [{"TimeUS": 32_000_000, "Message": "Potential Thrust Loss (1)"}]
    assert ThrustLossCheck().run(_crashed(MSG=message)) == []
    (f,) = ThrustLossCheck().run(_log(throttle=0.3, MSG=message))
    assert f.title == "Thrust loss on motor 1"


def test_a_crash_check_on_a_craft_that_stands_level_is_no_crash():
    # Forum log 20928_0: a bench run without propellers, the demand wound up to 34 deg.
    message = [{"TimeUS": 38_000_000, "Message": "Crash: Disarming"}]

    def told(**kw):
        found = FirmwareVerdictsCheck().run(_log(**{"height": 0.0, "want": 34.0, "MSG": message} | kw))
        return next(
            (f.severity, "had not tipped over" in f.explanation) for f in found if f.title == CRASH_TITLE
        )

    assert told(throttle=0.0) == (Severity.WARN, True)
    assert told(throttle=0.0, lean=np.where(T < 30.0, 0.0, 50.0)) == (Severity.CRITICAL, False)
    # 25518_0: tied down with the motors running. With the height of a flight it had been in the air.
    assert told(throttle=0.3) == (Severity.WARN, True)
    assert told(throttle=0.3, height=np.minimum(T, 5.0)) == (Severity.CRITICAL, False)

    # The firmware writes the ERR record with the message: neither makes it a crash again.
    def report(**kw):
        error = [{"TimeUS": 38_000_000, "Subsys": 12, "ECode": 1}]
        return diagnose(
            _log(**{"height": 0.0, "want": 34.0, "MSG": message, "ERR": error, "throttle": 0.0} | kw)
        )

    calm = report()
    assert calm.critical_count == 0 and not (calm.incident and calm.incident.impact_s)
    assert not any(flight.ended_badly for flight in calm.flights)
    only_err = report(MSG=[])  # the message was not logged
    assert only_err.critical_count == 0 and "had not tipped over" in only_err.findings[0].explanation
    assert only_err.flights[0].ended == "never left the ground; the crash check disarmed it at 38.0 s"
    assert report(lean=np.where(T < 30.0, 0.0, 50.0)).incident.impact_s is not None


def test_a_copter_that_climbs_away_from_a_bounce_was_not_ended_by_it():
    # Forum log 69639_0: a bounce at 0.6 m, 12 m high four seconds later and disarmed there.
    def lies(height):
        return bool(lying_after_hits(_crashed(height=height, disarm=35.0)))

    ground = np.where(T < 2.0, 0.0, np.where(T < HIT_S, 10.0, 0.0))
    assert lies(ground)
    assert not lies(np.where(T < HIT_S, ground, 3.0 * (T - HIT_S)))
    # A barometer that swings about after the hit (143577_0) is no climb.
    swings = np.where(T < HIT_S + 0.5, ground, np.where(T < 32.0, -100.0, 15.0))
    assert not _climbed_away(_crashed(height=swings, disarm=35.0), HIT_S)


def test_a_loss_that_the_crash_cut_short_is_dated_from_before_the_hit():
    # Forum log 55598_0: 30 deg off for half a second, the hit, and only the wreck was off its target for longer.
    def start(first):
        lean = np.where((T >= first) & (T < first + 0.7), 45.0, np.where(T < HIT_S + 0.2, 0.0, 170.0))
        found = AttitudeTrackingCheck().run(_crashed(lean=lean))
        return next(f.evidence.time_start_s for f in found if f.severity == Severity.CRITICAL)

    assert abs(start(28.8) - 28.8) < 0.05
    assert abs(start(25.0) - 30.2) < 0.05  # it had recovered for four seconds: another matter


def test_a_motor_at_its_maximum_under_a_wreck_lost_no_thrust():
    # Forum log 65966_0: the craft lay level enough after its crash, motor 1 at its maximum.
    def episodes(hit):
        full, low = np.where(T < 32.0, 1500.0, 1950.0), np.where(T < 32.0, 1500.0, 1200.0)
        lean = np.where(T < HIT_S - 0.5, 0.0, np.where(T < HIT_S + 0.5, 70.0 * hit, 0.0))
        log = _crashed(lean=lean, hit=hit, outputs=[full, low, 1500.0, 1500.0])
        return [e["motor"] for e in ThrustLossCheck()._signature_episodes(log, firmware_gate=False)]

    assert episodes(False) == [1]
    assert episodes(True) == []


def test_a_throttle_dropped_on_the_ground_is_no_cut_in_the_air():
    # Forum log 66455_0: the copter stood on higher ground with idle motors when the throttle switch went down.
    def told(thrust):
        zero = np.zeros(T.size)
        rcin = build_series(
            0.0, 10.0, C1=zero + 1500, C2=zero + 1500, C3=np.where(T < 33.0, 1450.0, 1000.0), C4=zero + 1500
        )
        height = np.where(T < 2.0, 0.0, 10.0)
        log = _log(
            throttle=np.where(T < 20.0, 0.3, thrust),
            height=height,
            RCIN=rcin,
            MODE=[{"TimeUS": 0, "ModeNum": 0}],
        )
        return THROTTLE_CUT_TITLE in [f.title for f in RCInputCheck().run(log)]

    assert told(0.3)
    assert not told(0.0)


def test_a_wreck_that_rests_nearly_level_did_crash():
    # Forum log 42859_1: a hard hit at 16 s, then 25 s on the ground until the crash check, at 10 deg by then.
    message = [{"TimeUS": 38_000_000, "Message": "Crash: Disarming"}]

    def told(jolt):
        t = np.arange(0.0, 40.0, 0.02)
        z = np.where(np.abs(t - 20.0) < 0.05, jolt, -9.8)
        imu = build_series(0.0, 50.0, AccX=[0.0] * t.size, AccY=[0.0] * t.size, AccZ=z.tolist())
        log = _log(height=0.0, want=34.0, throttle=0.0, MSG=message, IMU=imu)
        return next(f.severity for f in FirmwareVerdictsCheck().run(log) if f.title == CRASH_TITLE)

    assert told(-9.8) == Severity.WARN
    assert told(-150.0) == Severity.CRITICAL


def test_a_gps_that_wanders_does_not_lift_a_copter_with_idle_motors():
    # Forum log 77069_0: under a roof the GPS read 6 m/s while the copter stood armed for three seconds with the throttle down.
    def stood(throttle):
        gps = build_series(0.0, 5.0, Spd=[6.0] * 200, Status=[3] * 200)
        return bool(_log(throttle=throttle, height=0.0, GPS=gps).on_the_ground())

    assert stood(0.0)
    assert not stood(0.3)
