"""Tests for the FlightLog domain model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ardupilot_mcp.flight_log import FlightLog, LogMeta
from ardupilot_mcp.model import LogIntegrity
from tests.helpers import build_series, make_flight_log


def test_has_get_count():
    log = make_flight_log({"ATT": [{"TimeUS": 0, "Roll": 1.0}, {"TimeUS": 1000, "Roll": 2.0}]})
    assert log.has("ATT")
    assert not log.has("VIBE")
    assert log.count("ATT") == 2
    assert log.get("VIBE") == []


def test_timestamp_normalised_from_timeus_and_rebased():
    # TimeUS is microseconds since boot; the log is rebased to flight-relative,
    # so a single record at 2 s boot-time becomes t=0, with the boot origin kept
    # in meta.start_time_s.
    log = make_flight_log({"ATT": [{"TimeUS": 2_000_000, "Roll": 1.0}]})
    rec = log.get("ATT")[0]
    assert rec["timestamp"] == 0.0
    assert log.meta.start_time_s == 2.0


def test_times_are_flight_relative():
    # Records starting at 100 s boot-time are rebased to start at 0.
    log = make_flight_log(
        {
            "ATT": [
                {"TimeUS": 100_000_000, "Roll": 1.0},
                {"TimeUS": 101_000_000, "Roll": 2.0},
            ]
        }
    )
    t, _ = log.series("ATT", "Roll")
    assert list(t) == [0.0, 1.0]
    assert log.meta.start_time_s == 100.0
    assert abs(log.meta.duration_s - 1.0) < 1e-6


def test_series_aligned_and_skips_missing():
    recs = [
        {"TimeUS": 0, "Roll": 1.0},
        {"TimeUS": 1_000_000},  # missing Roll -> skipped in series
        {"TimeUS": 2_000_000, "Roll": 3.0},
    ]
    log = make_flight_log({"ATT": recs})
    t, v = log.series("ATT", "Roll")
    assert list(v) == [1.0, 3.0]
    assert list(t) == [0.0, 2.0]


def test_field_skips_non_numeric():
    log = make_flight_log({"MSG": [{"TimeUS": 0, "Message": "hello"}]})
    assert log.field("MSG", "Message").size == 0


def test_meta_times_filled():
    recs = build_series(10.0, 10.0, Roll=[1.0] * 11)  # 11 samples over 1s starting at 10s
    log = make_flight_log({"ATT": recs})
    assert log.meta.start_time_s == 10.0
    assert abs(log.meta.duration_s - 1.0) < 1e-6


def test_summary_reports_messages_and_meta():
    log = make_flight_log(
        {"ATT": [{"TimeUS": 0, "Roll": 1.0}], "VIBE": [{"TimeUS": 0, "VibeX": 5.0}]},
        flight_modes=["STABILIZE", "LOITER"],
        max_altitude_m=42.0,
    )
    s = log.summary()
    assert set(s.available_messages) == {"ATT", "VIBE"}
    assert s.message_counts == {"ATT": 1, "VIBE": 1}
    assert s.flight_modes == ["STABILIZE", "LOITER"]
    assert s.max_altitude_m == 42.0
    assert s.vehicle_type == "ArduCopter"


def test_duration_anchored_to_reference_clock():
    # ATT (a reference FC stream) spans ~10 s; a GPS family logged on a different
    # clock (~10000 s, as some pre-2015 logs do) must NOT inflate the duration.
    att = build_series(0.0, 50.0, Roll=[1.0] * 500)  # 0..~10 s
    gps = [{"TimeUS": int((10_000.0 + i * 0.2) * 1_000_000), "Status": 3} for i in range(100)]
    log = make_flight_log({"ATT": att, "GPS": gps})
    assert log.meta.duration_s is not None and log.meta.duration_s < 20.0


def test_a_second_flight_after_a_long_break_counts_into_the_duration():
    # 77440_0: two flights in eight minutes, and a third half an hour later.
    first = build_series(0.0, 10.0, Roll=[1.0] * 400)
    later = build_series(2400.0, 10.0, Roll=[1.0] * 40)
    assert make_flight_log({"ATT": first + later}).meta.duration_s == pytest.approx(2403.9)


def test_corrupt_outlier_timestamp_does_not_inflate_duration():
    # A single garbage ATT timestamp (a multi-day value, as seen in some old logs)
    # must not define the flight duration; the IQR fence rejects it.
    rolls = [1.0] * 200
    recs = build_series(0.0, 50.0, Roll=rolls)  # ~4 s of clean ATT
    recs[100]["TimeUS"] = 3_000_000_000_000  # one corrupt sample (~34 days)
    log = make_flight_log({"ATT": recs})
    assert log.meta.duration_s is not None and log.meta.duration_s < 60.0


def test_empty_log_is_safe():
    log = FlightLog(messages={}, meta=LogMeta())
    assert log.available_messages == set()
    assert isinstance(log.times("ATT"), np.ndarray)
    assert log.summary().integrity == LogIntegrity.OK


def test_armed_intervals_pairs_arm_and_disarm():
    att = build_series(0.0, 10.0, Roll=[0.0] * 300)  # 0..29.9 s
    ev = [{"TimeUS": 2_000_000, "Id": 10}, {"TimeUS": 9_000_000, "Id": 11}, {"TimeUS": 15_000_000, "Id": 10}]
    log = make_flight_log({"ATT": att, "EV": ev})
    assert log.armed_intervals() == [(2.0, 9.0), (15.0, pytest.approx(29.9))]


def test_log_starting_armed_is_armed_from_its_start():
    # LOG_DISARMED=0: the file opens at arming, so the ARM record is often missing
    # and the first edge seen is the disarm.
    att = build_series(0.0, 10.0, Roll=[0.0] * 300)
    log = make_flight_log({"ATT": att, "ARM": [{"TimeUS": 20_000_000, "ArmState": 0}]})
    assert log.armed_intervals() == [(0.0, 20.0)]


def test_log_opening_with_the_refused_arming_persistence_arms_after_the_pause():
    # Forum 128618_0: 14 s logged after a refused arming (the logger's 15 s persistence), a 17.6 s
    # pause, then the flight (AUTO_ARMED at 34.1 s) until the disarm.
    t = [i / 10 for i in range(143)] + [31.8 + i / 10 for i in range(300)]
    att = [{"TimeUS": int(x * 1e6), "Roll": 0.0} for x in t]
    ev = [{"TimeUS": 34_100_000, "Id": 15}]
    log = make_flight_log({"ATT": att, "EV": ev, "ARM": [{"TimeUS": 61_000_000, "ArmState": 0}]})
    assert log.armed_intervals() == [(pytest.approx(31.8), 61.0)]


def test_a_plane_arms_at_its_throttle_armed_message_when_the_event_is_lost():
    # Forum 106024_0 (ArduPlane 4.4): bench time on a small supply, "Throttle armed" at 296.7 s, no event.
    att = build_series(0.0, 10.0, Roll=[0.0] * 600)
    disarm = {"TimeUS": 50_000_000, "ArmState": 0}
    said = [{"TimeUS": 30_000_000, "Message": "Throttle armed"}]
    late = [{"TimeUS": 55_000_000, "Message": "Throttle armed"}]
    log = make_flight_log({"ATT": att, "MSG": said, "ARM": [disarm]}, vehicle_kind="plane")
    assert log.armed_intervals() == [(30.0, 50.0)]
    # Said only after the disarm: that arm is another flight's, this one still opened armed.
    log = make_flight_log({"ATT": att, "MSG": late, "ARM": [disarm]}, vehicle_kind="plane")
    assert log.armed_intervals() == [(0.0, 50.0)]
    # No record at all (forum 114913_0).
    log = make_flight_log({"ATT": att, "MSG": said}, vehicle_kind="plane", params={"LOG_DISARMED": 0})
    assert log.armed_intervals() == [(30.0, pytest.approx(59.9))]


def test_an_arm_refusal_before_the_flight_shows_the_log_did_not_open_armed():
    # Forum 146609_0: "Arm: LAND mode not armable" at 1.3 s, no arm record, the flight from 19.3 s.
    att = build_series(0.0, 10.0, Roll=[0.0] * 300)
    msg = [{"TimeUS": 1_300_000, "Message": "Arm: LAND mode not armable"}]
    ev = [{"TimeUS": 19_300_000, "Id": 15}]
    log = make_flight_log({"ATT": att, "MSG": msg, "EV": ev, "ARM": [{"TimeUS": 25_000_000, "ArmState": 0}]})
    assert log.armed_intervals() == [(pytest.approx(1.3), 25.0)]


def test_a_copter_arms_at_the_mode_record_that_ends_the_logging_pause():
    # Forum 146609_0: the logger pauses 15 s after the refusal (16.2 s) and resumes at 17.3 s with
    # the MODE record Copter writes on arming; a pause with no MODE record at its end is no arm.
    att = build_series(0.0, 10.0, Roll=[0.0] * 163) + build_series(17.3, 10.0, Roll=[0.0] * 130)
    msg = [{"TimeUS": 1_300_000, "Message": "Arm: LAND mode not armable"}]
    ev = [{"TimeUS": 19_300_000, "Id": 15}]
    msgs = {"ATT": att, "MSG": msg, "EV": ev, "ARM": [{"TimeUS": 25_000_000, "ArmState": 0}]}
    mode = [{"TimeUS": 17_300_000, "Mode": 5}]
    log = make_flight_log({**msgs, "MODE": mode}, vehicle_kind="copter")
    assert log.armed_intervals() == [(pytest.approx(17.3), 25.0)]
    log = make_flight_log({**msgs, "MODE": [{"TimeUS": 5_000_000, "Mode": 5}]}, vehicle_kind="copter")
    assert log.armed_intervals() == [(pytest.approx(1.3), 25.0)]


def test_no_arm_edges_with_log_disarmed_off_means_whole_log_armed():
    att = build_series(0.0, 10.0, Roll=[0.0] * 300)
    log = make_flight_log({"ATT": att}, params={"LOG_DISARMED": 0})
    assert log.armed_intervals() == [(0.0, pytest.approx(29.9))]
    assert make_flight_log({"ATT": att}, params={"LOG_DISARMED": 1}).armed_intervals() == []


@pytest.mark.parametrize(
    ("log_disarmed", "firmware", "never_armed"),
    [
        (1, "ArduCopter V4.5.5", True),  # logs from boot: an arm would have left EV/ARM
        (3, "ArduCopter V4.6.3", True),
        (2, "ArduCopter V4.6.3", False),  # not logging while disarmed on USB
        (0, "ArduCopter V4.6.3", False),
        (1, "ArduCopter V3.6.12", False),  # no claim about pre-4 arm records
        (1, None, False),
    ],
)
def test_logging_from_boot_without_arm_records_means_never_armed(log_disarmed, firmware, never_armed):
    att = build_series(0.0, 10.0, Roll=[0.0] * 30)
    log = make_flight_log({"ATT": att}, params={"LOG_DISARMED": log_disarmed}, firmware_version=firmware)
    assert log.never_armed is never_armed
    mask = log.armed_mask(np.array([1.0]))
    assert (mask is not None and not mask.any()) if never_armed else (mask is None or bool(mask.all()))


@pytest.mark.parametrize(("said", "never_armed"), [((), True), (("Throttle armed",), False)])
def test_a_log_of_a_refused_arming_alone_never_armed(said, never_armed):
    # Forum log 110673_0: LOG_DISARMED 0, "Arm: Compasses inconsistent" and no arm record.
    att = build_series(0.0, 10.0, Roll=[0.0] * 300)
    lines = ["Arm: Compasses inconsistent", *said]
    msg = [{"TimeUS": (5 + i) * 1_000_000, "Message": m} for i, m in enumerate(lines)]
    log = make_flight_log(
        {"ATT": att, "MSG": msg}, params={"LOG_DISARMED": 0}, firmware_version="ArduCopter V4.4.2"
    )
    assert log.never_armed is never_armed
    assert bool(log.armed_intervals()) is not never_armed


@pytest.mark.parametrize(
    ("events", "never_armed"), [((), True), ((10,), False), ((11,), False), ((28,), False)]
)
def test_a_log_that_only_speaks_of_failed_prearm_checks_never_armed(events, never_armed):
    # Forum logs 100173_0 and 102950_0: "PreArm: ..." comes only while disarmed; an arm, a disarm or a takeoff leaves its event.
    att = build_series(0.0, 10.0, Roll=[0.0] * 300)
    msg = [{"TimeUS": 5_000_000, "Message": "PreArm: Compass not calibrated"}]
    ev = [{"TimeUS": 20_000_000, "Id": i} for i in events]
    log = make_flight_log(
        {"ATT": att, "MSG": msg, "EV": ev}, params={"LOG_DISARMED": 0}, firmware_version="ArduCopter V4.4.2"
    )
    assert log.never_armed is never_armed


@pytest.mark.parametrize(
    ("params", "sink", "flying_until"),
    [
        ({}, 0.0, 6.0),  # stopped at 6 s, the flag falls at 8 s
        ({"Q_ENABLE": 1}, 0.0, 8.0),  # a QuadPlane can hover
        ({}, 5.0, 8.0),  # no ground speed because it falls vertically
    ],
)
def test_a_plane_that_stopped_is_on_the_ground_before_is_flying_says_so(params, sink, flying_until):
    # Benchmark log 142129_0: still from 99.3 s, isFlying 0 at 101.9 s.
    t = np.arange(0.0, 10.0, 0.2)
    gps = build_series(0.0, 5.0, Spd=np.where(t <= 6.0, 15.0, 0.0), VZ=[sink] * t.size, Status=[3] * t.size)
    stat = [{"TimeUS": 0, "isFlying": 1}, {"TimeUS": 8_000_000, "isFlying": 0}]
    log = make_flight_log(
        {"GPS": gps, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]}, params=params, vehicle_kind="plane"
    )
    assert float(t[log.flying_mask(t)][-1]) == pytest.approx(flying_until, abs=0.21)


@pytest.mark.parametrize(("speed", "q_enable", "flew"), [(2.0, 0, False), (15.0, 0, True), (2.0, 1, True)])
def test_a_plane_carried_to_the_launch_is_not_flying(speed, q_enable, flew):
    # Forum log 98076_0: isFlying read 1 for 4 s at 2 m/s, 20 s before the launch.
    t = np.arange(0.0, 10.0, 0.2)
    gps = build_series(0.0, 5.0, Spd=[speed] * t.size, VZ=[0.0] * t.size, Status=[3] * t.size)
    stat = [{"TimeUS": 0, "isFlying": 1}, {"TimeUS": 8_000_000, "isFlying": 0}]
    log = make_flight_log(
        {"GPS": gps, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]},
        params={"Q_ENABLE": q_enable},
        vehicle_kind="plane",
    )
    assert bool(log.flying_mask(t).any()) is flew


def test_flying_mask_uses_plane_is_flying():
    att = build_series(0.0, 10.0, Roll=[0.0] * 100)
    stat = [
        {"TimeUS": 0, "isFlying": 0},
        {"TimeUS": 4_000_000, "isFlying": 1},
        {"TimeUS": 8_000_000, "isFlying": 0},
    ]
    log = make_flight_log({"ATT": att, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]})
    t = np.array([1.0, 5.0, 9.0])
    assert list(log.flying_mask(t)) == [False, True, False]


def test_a_copter_whose_motors_idle_is_on_the_ground_whatever_the_land_detector_says():
    def flying(kind="copter", idle_s=20):
        pwm = [1500.0] * 10 + [1100.0] * idle_s + [1500.0] * (30 - idle_s)
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}, {"TimeUS": 39_000_000, "Id": 18}]
        msgs = {"EV": ev, "RCOU": build_series(0.0, 1.0, **{f"C{m}": pwm for m in (1, 2, 3, 4)})}
        params = {"FRAME_CLASS": 1.0, "MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0}
        log = make_flight_log(msgs, params=params, vehicle_kind=kind)
        return list(log.flying_mask(np.array([5.0, 12.0, 20.0, 35.0])))

    assert flying() == [True, True, False, True]  # 42625_0 lay there for a minute before EV LAND_COMPLETE
    assert flying(idle_s=4) == flying("heli") == [True] * 4


def test_records_with_an_int_field_missing_from_some_records():
    log = make_flight_log(
        {"EV": [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 2_000_000, "Id": 11, "Extra": 3}]}
    )
    recs = log.get("EV")
    assert [r["Id"] for r in recs] == [10, 11]
    assert "Extra" not in recs[0] and recs[1]["Extra"] == 3
    assert isinstance(recs[1]["Extra"], int)


def test_series_many_keeps_fields_of_one_record_together():
    recs = build_series(0.0, 10.0, A=[1.0, 2.0, 3.0, 4.0], B=[10.0, float("nan"), 30.0, 40.0])
    log = make_flight_log({"X": recs})
    t, (a, b) = log.series_many("X", ["A", "B"])
    assert a.tolist() == [1.0, 3.0, 4.0]
    assert b.tolist() == [10.0, 30.0, 40.0]
    assert t.tolist() == pytest.approx([0.0, 0.2, 0.3])


def test_an_event_before_the_first_imu_sample_sets_the_time_origin():
    # Logging that starts at arming writes EV ARM just before the first IMU sample.
    log = make_flight_log(
        {"IMU": build_series(100.0, 50.0, AccX=[0.0] * 500), "EV": [{"TimeUS": 99_700_000, "Id": 10}]}
    )
    assert log.times("EV").tolist() == [0.0]
    assert log.times("IMU")[0] == pytest.approx(0.3)
    assert log.armed_window()[0] == 0.0


def test_a_corrupt_zero_timestamp_does_not_move_the_time_origin():
    log = make_flight_log(
        {
            "IMU": build_series(200.0, 50.0, AccX=[0.0] * 500),
            "MSG": [{"TimeUS": 0, "Message": "corrupt"}, {"TimeUS": 201_000_000, "Message": "ok"}],
        }
    )
    assert log.times("IMU")[0] == 0.0
    assert log.meta.duration_s == pytest.approx(9.98)


def test_batches_are_decoded_once_when_threads_read_them_together():
    import threading
    import time

    calls = []

    def loader(_log):
        calls.append(1)
        time.sleep(0.05)
        return ["batch"]

    log = make_flight_log({})
    log._batch_loader = loader
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(list(log.batches))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == [1]
    assert seen == [["batch"]] * 4


def test_arming_clears_a_motor_stop_whose_clearing_was_not_logged():
    # Forum log 98528_0: the switch went back while nothing was logged, and every later flight looked stopped.
    ev = [
        {"TimeUS": int(t * 1e6), "Id": i}
        for t, i in ((0, 10), (5, 54), (6, 11), (20, 10), (30, 54), (31, 55))
    ]
    log = make_flight_log({"EV": ev, "ATT": build_series(0.0, 1.0, Roll=[0.0] * 40)})
    assert log.motor_stops() == [(5.0, 20.0), (30.0, 31.0)]
    # A switch that arms with the stop on (RCx_OPTION 165) proves nothing.
    log.params["RC7_OPTION"] = 165.0
    assert log.motor_stops()[0] == (5.0, 31.0)


def test_a_later_flight_whose_arm_was_not_logged_is_an_armed_interval():
    # Forum 144361_0: disarm at 277.5 s, the logger pauses and resumes on the next arm, disarm at 375.0 s.
    att = build_series(0.0, 10.0, Roll=[0.0] * 300) + build_series(50.0, 10.0, Roll=[0.0] * 300)
    ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((2, 15), (20, 11), (52, 15), (70, 11))]
    arm = [{"TimeUS": int(t * 1e6), "ArmState": 0} for t in (20, 70)]
    mode = [{"TimeUS": 50_000_000, "Mode": 0}]
    log = make_flight_log({"ATT": att, "EV": ev, "ARM": arm, "MODE": mode}, vehicle_kind="copter")
    assert log.armed_intervals() == [(0.0, 20.0), (pytest.approx(50.0), 70.0)]
    ground = make_flight_log({"ATT": att, "EV": ev[:2] + ev[3:], "ARM": arm}, vehicle_kind="copter")
    assert ground.armed_intervals() == [(0.0, 20.0)]  # nothing took off before the second disarm


def test_a_plane_log_without_events_uses_its_flying_flag_for_a_later_arm():
    # Forum log 21768_0 (Plane 3.8): disarms at 19 s and 51 s, then a flight that ends with the third disarm.
    arm = [{"TimeUS": int(t * 1e6), "ArmState": 0} for t in (19, 51, 477)]
    stat = build_series(0.0, 1.0, isFlying=[0.0] * 85 + [1.0] * 390 + [0.0] * 5)
    att = build_series(0.0, 1.0, Roll=[0.0] * 480)
    log = make_flight_log({"ATT": att, "ARM": arm, "STAT": stat}, vehicle_kind="plane")
    assert log.armed_intervals() == [(0.0, 19.0), (85.0, 477.0)]


def _rates(scale: float, *, imu_rest_s: float = 0.0):
    """RATE and gyro of one swing; ``imu_rest_s`` of still gyro is logged before RATE starts."""
    dps = [30.0, -20.0, 10.0, -40.0] * 25
    rest = int(imu_rest_s * 10)
    gyro = [0.001] * rest + [math.radians(v) for v in dps]
    raw = [v * scale for v in dps]
    return make_flight_log(
        {
            "IMU": build_series(0.0, 10.0, GyrX=gyro, GyrY=gyro, GyrZ=gyro),
            "RATE": build_series(
                imu_rest_s, 10.0, RDes=raw, R=raw, PDes=raw, P=raw, YDes=raw, Y=raw, YOut=[0.4] * 100
            ),
        }
    )


def test_centidegree_rates_of_old_firmware_are_read_as_deg_per_s():
    log = _rates(100.0)
    assert log.series("RATE", "Y")[1][:2].tolist() == [30.0, -20.0]
    assert log.series("RATE", "RDes")[1][:2].tolist() == [30.0, -20.0]
    assert log.series("RATE", "YOut")[1][0] == 0.4  # an output, not a rate


def test_deg_per_s_rates_are_left_alone_even_when_the_imu_also_logged_the_ground():
    log = _rates(1.0, imu_rest_s=60.0)
    assert log.series("RATE", "Y")[1][:2].tolist() == [30.0, -20.0]


def test_a_disarm_lost_in_a_hole_of_the_record_ends_the_armed_time_there():
    # Forum log 135798_1 with the block that holds its disarm deleted: carrying the copter away was an attitude loss.
    def armed(hole=slice(100, 130), moves_after=False, kind="copter", then=1000, sink=0.0, first=1, width=1):
        n = 300
        out = [then if i >= 115 and not moves_after else 1400 + i % 7 for i in range(n)]
        camera = [1500 if i >= 115 else 1100 for i in range(n)]
        cols = {f"C{k}": camera for k in range(1, first)} | {f"C{first + k}": out for k in range(4)}
        rcou = build_series(0.0, 10.0, **{k: [x / width for x in v] for k, v in cols.items()})
        del rcou[hole]
        baro = build_series(0.0, 10.0, Alt=[50.0 - sink * i / 10 for i in range(n)])
        messages = {"RCOU": rcou, "EV": [{"TimeUS": 1_000_000, "Id": 10}], "BARO": baro}
        params = {f"SERVO{first + k}_FUNCTION": 33.0 + k for k in range(4)}
        return make_flight_log(messages, vehicle_kind=kind, params=params).armed_intervals()

    assert armed() == [(1.0, pytest.approx(13.0))]
    whole = [(1.0, pytest.approx(29.9))]
    assert armed(moves_after=True) == whole  # it flew on
    assert armed(hole=slice(0, 0)) == whole  # nothing is missing: the motors stopped, armed
    assert armed(kind="plane") == whole
    # Outputs that stand still are not stopped motors: idling on a closed throttle (142840_0, 5.5 s), or all at full.
    assert armed(then=1030) == whole and armed(then=1950) == whole
    assert armed(sink=8.0) == whole  # stopped by a switch, and falling
    assert armed(then=1030, width=8) == whole  # OneShot125: an eighth of the pulse, the same idling
    assert armed(width=8) == [(1.0, pytest.approx(13.0))]
    assert armed(first=5) == [(1.0, pytest.approx(13.0))]
    assert armed(first=5, moves_after=True) == whole  # the camera on output 1 stands still, the motors do not


def test_an_arm_after_a_pause_in_the_record_starts_a_new_flight():
    # Copter 3.2 (forum logs 25282_0, 44767_0, 143010_0) stops logging at the disarm and logs no disarm.
    def armed(again_s, hole):
        att = [
            r for r in build_series(0.0, 10.0, Roll=[0.0] * 400) if not hole[0] < r["TimeUS"] / 1e6 < hole[1]
        ]
        ev = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": int(again_s * 1e6), "Id": 10}]
        return make_flight_log({"ATT": att, "EV": ev}).armed_intervals()

    first, second = armed(10.0, (10.0, 20.0))
    assert first == (1.0, 10.0) and second == (pytest.approx(20.0), pytest.approx(39.9))
    whole = [(1.0, pytest.approx(39.9))]
    assert armed(10.0, (0.0, 0.0)) == whole  # a ground station that arms an armed vehicle
    assert armed(10.0, (10.0, 12.1)) == whole  # a short hole in flight (37003_0)
    assert armed(1.2, (1.3, 8.0)) == whole  # the same arming logged twice (103274_1)


def test_a_renamed_parameter_is_found_under_its_old_name_and_unit():
    def log(kind="copter", **params):
        return make_flight_log(params=params, vehicle_kind=kind)

    old = {"RATE_RLL_P": 0.15, "STB_RLL_P": 4.0, "RNGFND_MIN_CM": 20.0}
    x = log(**old, FRAME=1.0)
    assert x.param("ATC_RAT_RLL_P") == pytest.approx(0.135) and x.param_name("ATC_RAT_RLL_P") == "RATE_RLL_P"
    assert x.param("ATC_ANG_RLL_P") == 4.0 and x.param("RNGFND1_MIN") == pytest.approx(0.2)
    assert x.params == old | {"FRAME": 1.0}  # the log's own names and numbers stay
    assert log(**old, FRAME=0.0).param("ATC_RAT_RLL_P") == pytest.approx(0.1905)
    assert log("heli", **old, FRAME=1.0).param("ATC_RAT_RLL_P") == pytest.approx(0.1905)
    # Today's name wins, several names given by hand are returned as they are, and what cannot be converted is not guessed.
    assert log(ATC_RAT_RLL_P=0.1, RATE_RLL_P=0.15, FRAME=1.0).param("ATC_RAT_RLL_P") == 0.1
    assert log(RNGFND1_MIN_CM=20.0).param("RNGFND1_MIN", "RNGFND1_MIN_CM") == 20.0
    assert log(MOT_SPIN_ARMED=70.0).param("MOT_SPIN_ARM") is None
    assert log(MOT_SPIN_ARMED=70.0).param_name("MOT_SPIN_ARM") == "MOT_SPIN_ARM"


def test_attitude_the_logger_dropped_is_taken_from_the_fast_record():
    def angle(i, dt):
        return {"TimeUS": int(i * dt * 1e6), "DesRoll": 0.0, "Roll": float(i % 30), "Dt": 0.0025}

    fast = [angle(i, 0.0025) for i in range(8000)]  # 20 s at 400 Hz
    starved = FlightLog({"ATT": [angle(0, 1.0), angle(1, 1.0)], "ANG": fast})
    assert 25 <= starved.count("ATT") / 20 <= 26 and "Dt" not in starved.fields("ATT")
    whole = FlightLog({"ATT": [angle(i, 0.1) for i in range(200)], "ANG": fast})
    assert whole.count("ATT") == 200
