import numpy as np
import pytest

from ardupilot_mcp import server
from ardupilot_mcp.flights import flight_of_impact, flights
from ardupilot_mcp.forum_report import build_forum_report
from ardupilot_mcp.model import Evidence, Finding, Flight, Severity
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.profile import build_profile
from ardupilot_mcp.timeline import (
    DISARM_FALL_LABEL,
    END_ARMED_LABEL,
    END_DIVE_LABEL,
    HIT_LABEL,
    build_timeline,
    hard_hits,
    stood_at_end,
)
from tests.helpers import build_series, make_flight_log


def _log(alt, sink, speed, disarm_s: float | None = 20.0, kind="copter", **more):
    # Armed from 0 s; barometer and GPS at 5 Hz.
    n = len(alt)
    ev = [{"TimeUS": 0, "Id": 10}] + ([{"TimeUS": int(disarm_s * 1e6), "Id": 11}] if disarm_s else [])
    msgs = {
        "EV": ev,
        "BARO": build_series(0.0, 5.0, Alt=alt),
        "GPS": build_series(0.0, 5.0, Spd=speed, VZ=sink, Status=[3] * n),
        **more,
    }
    return make_flight_log(msgs, vehicle_kind=kind)


UP = [0.0] * 10 + [20.0] * 80


@pytest.mark.parametrize(
    ("alt", "sink", "speed", "ended", "bad"),
    [
        ([0.0, 0.1] * 60, 0.0, 0.0, "never left the ground", False),
        (UP + [0.0] * 30, 0.5, 1.0, "landed and disarmed", False),
        (UP + [20.0] * 11 + [5.0] * 19, 9.0, 1.0, "disarmed in the air and fell, 20 m above where it armed", True),
        (UP + [20.0] * 11 + [0.0] * 19, 0.0, 26.0, "disarmed at 26 m/s, 20 m above where it armed", True),
        # The barometer jumps with the props' wash at the disarm, the GPS stands still.
        (UP + [5.0] * 10 + [0.0] * 20, 0.0, 0.0, "landed and disarmed", False),
    ],
)  # fmt: skip
def test_how_a_flight_ended(alt, sink, speed, ended, bad):
    (flight,) = flights(_log(alt, [sink] * 120, [speed] * 120), None, None)
    assert (flight.ended, flight.ended_badly) == (ended, bad)


def test_a_copter_that_goes_over_where_it_stands_did_not_fall_to_the_ground():
    # 46056_0: down since 72 s with the motors running, it spun with the yaw stick held and went over at 81 s.
    def ended(down_at, roll):
        ground = [0.02 * (i % 3) for i in range(120)]
        alt = [20.0 if 10 <= i < down_at * 5 else g for i, g in enumerate(ground)]
        att = build_series(0.0, 5.0, Roll=[0.0] * 90 + [roll] * 30, Pitch=[0.0] * 120)
        gps = build_series(0.0, 5.0, Alt=alt, Spd=[0.0] * 120, VZ=[0.0] * 120, Status=[3] * 120)
        log = _log(alt, [0.0] * 120, [0.0] * 120, disarm_s=24.0, ATT=att, GPS=gps)
        (flight,) = flights(log, 18.0, HIT_LABEL)
        assert flight.ended_badly
        return flight.ended

    assert ended(10, 90.0) == "went over on or close to the ground at 18.0 s"
    assert ended(17, 90.0) == "hit the ground at 18.0 s"  # it fell from 20 m in the last second
    assert ended(10, 0.0) == "hit the ground at 18.0 s"


def test_a_flight_with_an_impact_or_cut_off():
    log = _log(UP + [20.0] * 10, [0.0] * 100, [1.0] * 100, disarm_s=None)
    (hit,) = flights(log, 12.0, HIT_LABEL)
    assert hit.ended == "hit the ground at 12.0 s" and hit.ended_badly
    (cut,) = flights(log, log.meta.duration_s, END_ARMED_LABEL)
    assert cut.ended == "the recording stops, 20 m above where it armed" and cut.ended_badly
    (cut,) = flights(log, None, None)  # the timeline saw no impact in it
    assert cut.ended.startswith("the recording stops") and cut.ended_badly
    (checked,) = flights(log, 12.0, "ERR CRASH_CHECK (ECode 1)")  # no jolt went before the crash check
    assert checked.ended == "the crash check disarmed it at 12.0 s, 20 m above where it armed"


def test_the_summary_and_the_finding_on_a_disarm_give_one_answer():
    # 104386_0: cut just above the ground, it had landed; 113798_0: it fell and bounced from 1.4 m; the GPS saw neither.
    def said(fell_s):
        imu = _imu(5.0, 0.0, 0.0, 1500)
        for r in imu[1000 : 1000 + int(fell_s * 50)]:
            r["AccZ"] = -1.0
        log = _log(
            UP + [3.0] * 10 + [1.4] * 5 + [0.0] * 45,
            [0.0] * 150,
            [0.0] * 150,
            IMU=imu,
            EV=[{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (1, 28), (20, 11))],
            ARM=[
                {"TimeUS": 0, "ArmState": 1, "Method": 2},
                {"TimeUS": 20_000_000, "ArmState": 0, "Method": 2},
            ],
        )
        report = diagnose(log)
        return report.flights[0].ended, any(f.title.startswith("Disarmed in flight") for f in report.findings)

    assert said(0.3) == ("landed and disarmed", False)
    assert said(0.9) == ("disarmed before the land detector saw it land, 3 m above where it armed", True)


def test_the_report_and_its_summary_say_how_the_flight_ended():
    report = diagnose(_log(UP + [0.0] * 30, [0.5] * 120, [1.0] * 120))
    assert [f.ended for f in report.flights] == ["landed and disarmed"]
    assert "Flight 1 of 1 (armed 0-20s, up to 20 m): landed and disarmed." in report.summary_text


def _imu(hit_s: float, size: float, still_from: float, n: int):
    acc = [-9.8] * n
    acc[int(hit_s * 50)] = -9.8 - size
    turn = [0.5 if i < still_from * 50 else 0.0 for i in range(n)]
    zero = [0.0] * n
    return build_series(0.0, 50.0, GyrX=turn, GyrY=zero, GyrZ=zero, AccX=zero, AccY=zero, AccZ=acc)


@pytest.mark.parametrize(
    ("size", "sink", "found"), [(30.0, 15.0, True), (8.0, 15.0, False), (30.0, 1.0, False)]
)
def test_a_fall_that_ends_in_stillness_is_the_impact(size, sink, found):
    # Falls from 10 to 12 s, one jolt, then lies still; a copter that brakes into a calm hover has no jolt.
    vz = [0.0] * 50 + [sink] * 10 + [0.0] * 60
    log = _log(UP + [0.0] * 30, vz, [1.0] * 120, IMU=_imu(12.0, size, 12.1, 1200))
    assert (build_timeline(log, []).impact_s == pytest.approx(12.0)) is found


@pytest.mark.parametrize(("roll", "found"), [(60.0, True), (3.0, False)])
def test_a_hard_hit_ends_the_flight_when_the_craft_was_upset_before_it_or_lay_over_after(roll, found):
    att = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * 200,
        Roll=[0.0] * 100 + [roll] * 100,
        DesPitch=[0.0] * 200,
        Pitch=[0.0] * 200,
    )
    log = _log(UP + [0.0] * 30, [0.5] * 120, [1.0] * 120, IMU=_imu(12.0, 60.0, 0.0, 1200), ATT=att)
    assert (build_timeline(log, []).impact_basis == HIT_LABEL) is found


@pytest.mark.parametrize(
    ("mode", "seen", "hits"), [(18, 12.5, [14.0]), (18, 16.0, [12.0]), (0, 12.5, [12.0])]
)
def test_the_push_of_the_hand_in_throw_mode_is_no_hit(mode, seen, hits):
    # Forum log 22556_0: thrown at 240.3 s, seen at 240.8 s. The hit after it counts, also within the calm that a hit needs before it.
    imu = _imu(12.0, 60.0, 0.0, 1200)
    imu[int(14.0 * 50)]["AccZ"] = -70.0
    ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (seen, 28))]
    log = _log(UP, [0.0] * 90, [1.0] * 90, IMU=imu, EV=ev, MODE=[{"TimeUS": 0, "ModeNum": mode}])
    assert hard_hits(log) == pytest.approx(hits)


def test_a_copter_log_that_stops_in_a_fall_ends_in_an_impact():
    log = _log(UP + [20.0] * 10, [0.0] * 90 + [12.0] * 10, [1.0] * 100, disarm_s=None)
    tl = build_timeline(log, [])
    assert tl.impact_basis == END_DIVE_LABEL
    assert (
        flights(log, tl.impact_s, tl.impact_basis)[0].ended
        == "the recording stops in a fast descent, 20 m above where it armed"
    )


def test_an_onset_the_vehicle_flew_on_from_is_said_so():
    err = [{"TimeUS": 2_000_000, "Subsys": 6, "ECode": 1}, {"TimeUS": 58_000_000, "Subsys": 16, "ECode": 2}]
    err.append({"TimeUS": 60_000_000, "Subsys": 12, "ECode": 1})
    tl = build_timeline(make_flight_log({"EV": [{"TimeUS": 0, "Id": 10}], "ERR": err}), [])
    assert tl.onset_s == 2.0
    assert any("flew on for 58 s after the onset" in c and "@ 58s" in c for c in tl.caveats)


def test_the_timeline_tool_folds_what_repeats_within_a_phase(monkeypatch):
    err = [{"TimeUS": t * 1_000_000, "Subsys": 5, "ECode": 1} for t in range(1, 11)]
    err.append({"TimeUS": 12_000_000, "Subsys": 12, "ECode": 1})
    log = make_flight_log({"EV": [{"TimeUS": 0, "Id": 10}], "ERR": err})
    entry = server._Entry((0, 0, 0), log)
    monkeypatch.setattr(server, "_entry", lambda _p: entry)
    for _ in range(2):  # the stored timeline keeps every event
        radio = [e for e in server.incident_timeline("x").events if "RADIO" in e.label and e.source == "err"]
        assert [(e.time_s, e.more, e.last_s) for e in radio] == [
            (1.0, 0, None), (2.0, 0, None), (3.0, 0, None), (4.0, 6, 10.0)]  # fmt: skip


@pytest.mark.parametrize(("mode", "found"), [(0, False), (5, True)])  # MANUAL, FBWA
def test_a_plane_without_an_attitude_target_was_not_upset(mode, found):
    att = build_series(
        0.0, 10.0, DesRoll=[0.0] * 200, Roll=[0.0] * 100 + [45.0] * 20 + [0.0] * 80, DesPitch=[0.0] * 200, Pitch=[0.0] * 200
    )  # fmt: skip
    imu, modes = _imu(12.0, 60.0, 0.0, 1200), [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}]
    log = _log(UP + [0.0] * 30, [0.5] * 120, [1.0] * 120, kind="plane", IMU=imu, ATT=att, MODE=modes)
    assert (build_timeline(log, []).impact_basis == HIT_LABEL) is found


def test_a_loss_of_control_found_just_after_the_hit_it_led_to_is_no_consequence():
    att = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * 200,
        Roll=[0.0] * 110 + [60.0] * 90,
        DesPitch=[0.0] * 200,
        Pitch=[0.0] * 200,
    )
    log = _log(UP + [0.0] * 30, [0.5] * 120, [1.0] * 120, IMU=_imu(12.0, 60.0, 0.0, 1200), ATT=att)
    found = [
        Finding(
            check_id=c, title=c, severity=Severity.CRITICAL, explanation="", evidence=Evidence(time_start_s=t)
        )
        for c, t in (("attitude", 12.5), ("ekf", 12.5), ("attitude", 15.0))
    ]
    build_timeline(log, found)
    assert [f.after_impact for f in found] == [False, True, True]


@pytest.mark.parametrize(("rise", "again"), [(20.0, 14.0), (2.0, None)])
def test_a_later_flight_in_the_same_armed_stretch_is_no_consequence_of_the_impact(rise, again):
    # Down at 11 s after the hit at 5 s, up again from 14 s to 60 s; a wreck that is carried away does not rise far.
    n = 60 * 5
    ev = [(0, 10), (0.5, 28), (6, 18), (13.5, 28), (59, 18), (60, 11)]
    log = _log(
        [20.0] * 25 + [0.0] * 50 + [rise] * 200 + [0.0] * 25,
        [5.0] * 30 + [0.0] * (n - 30),
        [1.0] * n,
        EV=[{"TimeUS": int(t * 1e6), "Id": i} for t, i in ev],
        IMU=_imu(5.0, 60.0, 0.0, 3000),
    )
    late = Finding(
        check_id="ekf",
        title="late",
        severity=Severity.CRITICAL,
        explanation="",
        evidence=Evidence(time_start_s=40.0),
    )
    timeline = build_timeline(log, [late])
    assert timeline.impact_s == pytest.approx(5.0, abs=0.1)
    assert late.after_impact is (again is None)
    ended = flights(log, timeline.impact_s, timeline.impact_basis)[0].ended
    assert ("took off again" in ended) is (again is not None)


@pytest.mark.parametrize(("rise", "after"), [(20.0, [True, False, False]), (2.0, [True, True, True])])
def test_a_short_flight_armed_anew_is_no_consequence_of_the_impact(rise, after):
    # Hit at 5 s, disarmed at 6 s; armed again at 20 s and in the air for 8 s only. A wreck that is armed again stays down.
    ev = [(0, 10), (0.5, 28), (5.5, 18), (6, 11), (20, 10), (22, 28), (30, 18), (31, 11)]
    log = _log(
        [20.0] * 25 + [0.0] * 90 + [rise] * 35 + [0.0] * 50,
        [5.0] * 30 + [0.0] * 170,
        [1.0] * 200,
        EV=[{"TimeUS": int(t * 1e6), "Id": i} for t, i in ev],
        IMU=_imu(5.0, 60.0, 0.0, 2000),
    )
    found = [
        Finding(
            check_id="ekf", title=str(t), severity=Severity.CRITICAL, explanation="", evidence=Evidence(time_start_s=t)
        )
        for t in (6.5, 21.0, 25.0)  # the wreck, armed again but not yet up, in the air
    ]  # fmt: skip
    timeline = build_timeline(log, found)
    assert timeline.impact_s == pytest.approx(5.0, abs=0.1)
    assert [f.after_impact for f in found] == after
    assert any("took off again" in c for c in timeline.caveats) is not after[1]


@pytest.mark.parametrize(
    ("alt", "first", "last", "tail", "ended", "bad"),
    [
        (UP + [0.0] * 30, 0.0, 170.0, 0, "came down and lay over (lean 170 deg)", True),
        (UP + [0.0] * 30, 0.0, 30.0, 0, "landed and disarmed", False),
        ([0.0] * 120, 0.0, 60.0, 0, "tipped over on the ground (lean 60 deg)", True),
        ([0.0] * 120, 60.0, 60.0, 0, "armed while it lay over (lean 60 deg)", False),
        ([0.0] * 120, 60.0, 60.0, 1, "never left the ground", False),
    ],
)  # fmt: skip
def test_a_craft_that_lies_over_did_not_land(alt, first, last, tail, ended, bad):
    att = build_series(0.0, 10.0, Roll=[first] * 150 + [last] * 90, Pitch=[0.0] * 240)
    log = _log(alt, [0.5] * 120, [1.0] * 120, ATT=att)
    log.params["Q_TAILSIT_ENABLE"] = tail
    flight = flights(log, None, None)[0]
    assert (flight.ended, flight.ended_badly) == (ended, bad)


def test_a_disarm_in_the_last_half_second_or_a_landing_before_it_is_no_cut_recording():
    n = 100
    log = _log(UP[:80] + [0.0] * 20, [0.5] * n, [0.0] * n, disarm_s=19.7)
    assert flights(log, None, None)[0].ended == "landed and disarmed"
    ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (1, 28), (16, 18))]
    down = _log(UP[:80] + [0.0] * 20, [0.5] * n, [0.0] * n, EV=ev)
    (flight,) = flights(down, None, None)
    assert flight.ended == "landed at about 16 s; the recording stops armed" and not flight.ended_badly


def test_a_height_needs_no_barometer_sample_in_the_first_second():
    log = _log([20.0] * 5 + UP + [0.0] * 30, [0.5] * 125, [1.0] * 125)
    late = build_series(3.0, 5.0, Alt=[0.0] * 10 + [15.0] * 40 + [0.0] * 30)
    log = make_flight_log(
        {"EV": log.get("EV"), "GPS": log.get("GPS"), "BARO": late, "IMU": _imu(9.0, 0.0, 0.0, 1200)}
    )
    (flight,) = flights(log, None, None)
    assert flight.max_height_m == 15.0 and flight.ended == "landed and disarmed"
    log = make_flight_log({"EV": log.get("EV"), "GPS": log.get("GPS")})
    assert flights(log, None, None)[0].ended == "disarmed; the log does not show whether it flew"


def test_a_barometer_that_jumped_does_not_give_the_height():
    # Forum log 126100_0: 5150 m on a flight of 51 m.
    n = 120
    gps = build_series(
        0.0, 5.0, Spd=[1.0] * n, VZ=[0.0] * n, Status=[3] * n, Alt=[100.0 + a for a in UP + [0.0] * 30]
    )
    log = _log(UP[:50] + [5150.0] + UP[51:] + [0.0] * 30, [0.0] * n, [1.0] * n, GPS=gps)
    assert flights(log, None, None)[0].max_height_m == 20.0


def test_a_crash_check_names_the_time_of_the_hit_before_it():
    # The firmware writes it once the craft has lain still or out of control for 2 s (forum log 78702_0).
    err = [{"TimeUS": 15_000_000, "Subsys": 12, "ECode": 1}]
    log = _log(UP + [0.0] * 30, [0.5] * 120, [1.0] * 120, IMU=_imu(12.0, 30.0, 0.0, 1200), ERR=err)
    timeline = build_timeline(log, [])
    assert timeline.impact_s == pytest.approx(12.0) and "at 15.0 s" in (timeline.impact_basis or "")
    assert flights(log, timeline.impact_s, timeline.impact_basis)[0].ended == "hit the ground at 12.0 s"


def test_the_flight_of_the_impact_is_the_one_shown():
    a, b, c = (
        Flight(armed_s=t, disarmed_s=t + 10, in_the_air_s=5, ended="x", ended_badly=False)
        for t in (0, 20, 40)
    )
    assert [flight_of_impact([a, b, c], t) for t in (None, 5.0, 31.0, 38.0)] == [2, 0, 1, 2]


def test_a_crash_check_without_a_jolt_names_the_end_of_the_fast_descent():
    # Forum log 145916_0: 6.4 m/s down, then a bounce, and no jolt of FALL_JOLT_MS2 in the IMU record.
    err = [{"TimeUS": 15_000_000, "Subsys": 12, "ECode": 1}]
    log = _log(UP + [0.0] * 30, [0.0] * 50 + [6.0] * 10 + [0.0] * 60, [1.0] * 120, ERR=err)
    timeline = build_timeline(log, [])
    assert timeline.impact_s == pytest.approx(12.0) and "at 15.0 s" in (timeline.impact_basis or "")


def test_the_second_receiver_is_the_gps_when_the_first_logged_nothing():
    log = make_flight_log(
        {"GPS2": build_series(0.0, 5.0, Spd=[3.0] * 10, Status=[3] * 10)}, params={"GPS_TYPE": 1}
    )
    assert log.series("GPS", "Spd")[1].tolist() == [3.0] * 10
    assert "Only the second GPS logged data" in [f.title for f in diagnose(log).findings]


def test_a_hit_high_above_the_takeoff_is_not_the_ground_there():
    # Forum log 104106_0: into a roof 12 m up. The barometer alone lags in a fall, so the GPS has to agree.
    def ended(gps_alt):
        gps = build_series(0.0, 5.0, Spd=[1.0] * 100, VZ=[0.0] * 100, Status=[3] * 100, Alt=gps_alt)
        (hit,) = flights(_log(UP + [20.0] * 10, [0.0] * 100, [1.0] * 100, GPS=gps), 12.0, HIT_LABEL)
        return hit.ended

    assert ended([100.0] * 10 + [118.0] * 90) == (
        "hit an obstacle or higher ground at 12.0 s, about 18 m above where it armed"
    )
    assert ended([100.0] * 100) == "hit the ground at 12.0 s"
    # 87096_0: into level ground at 17 m/s, with both sensors still metres up at the jolt and at the bottom half a second later.
    assert ended([100.0] * 10 + [118.0] * 52 + [100.0] * 38) == "hit the ground at 12.0 s"


def test_a_recording_cut_after_the_landing_shows_no_impact():
    # Forum log 28273_0: the land detector had it on the ground 0.7 s before the pilot pulled the battery.
    def timeline(landed_s):
        log = _log([0.0, 0.1] * 10 + [20.0] * 60 + [0.0] * 20, [0.0] * 100, [1.0] * 100, disarm_s=None)
        ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0.0, 10), (1.0, 28), (landed_s, 18))]
        msgs = {m: log.get(m) for m in ("BARO", "GPS")}
        return build_timeline(make_flight_log({**msgs, "EV": ev}, vehicle_kind="copter"), [])

    assert timeline(18.0).log_ended_armed and timeline(18.0).impact_s is None
    assert timeline(19.7).log_ended_armed  # a crash sets the flag too, at the very end (11283_0)


@pytest.mark.parametrize(
    ("sink", "jolt", "ended", "bad"),
    [
        (2.4, 60.0, "came down hard at 15 s, still sinking at 2.4 m/s, then landed at about 16 s and disarmed", False),
        (4.5, 60.0, "hit the ground at 15 s, sinking at 4.5 m/s", True),
        (1.2, 60.0, "landed at about 16 s and disarmed", False),  # a bounce at a normal sink
        (2.4, 15.0, "landed at about 16 s and disarmed", False),  # fast down, slowed before the ground
    ],
)  # fmt: skip
def test_a_hard_touchdown_is_no_plain_landing(sink, jolt, ended, bad):
    # Forum log 94432_4: "landed", with a jolt at 2.4 m/s down.
    # It shakes before the ground, so no hit out of a calm ends the flight by itself (54786_0).
    acc = [
        -9.8 - (jolt if i == 150 else 25.0 * (i % 2) if 100 < i < 150 else 0.01 * (i % 2)) for i in range(200)
    ]
    imu = build_series(0.0, 10.0, AccX=[0.0] * 200, AccY=[0.0] * 200, AccZ=acc)
    ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (1, 28), (16, 18), (20, 11))]
    log = _log(UP[:75] + [0.0] * 45, [0.0] * 60 + [sink] * 16 + [0.0] * 44, [0.0] * 120, EV=ev, IMU=imu)
    (flight,) = flights(log, None, None)
    assert (flight.ended, flight.ended_badly) == (ended, bad)


def test_a_flare_is_no_hard_touchdown():
    # Forum log 80380_0: 2.4 m/s down a second before the ground, 1.2 as it touched.
    from ardupilot_mcp.flights import _hard_touchdown

    acc = [-9.8 - (60.0 if i == 150 else 0.01 * (i % 2)) for i in range(200)]
    imu = build_series(0.0, 10.0, AccX=[0.0] * 200, AccY=[0.0] * 200, AccZ=acc)

    def touched(last):
        sink = [0.0] * 60 + [2.4] * 12 + [last] * 48
        return _hard_touchdown(_log(UP[:75] + [0.0] * 45, sink, [0.0] * 120, IMU=imu), 16.0, 0.0)

    assert touched(1.2) is None
    assert touched(2.4) == (15.0, 2.4)


@pytest.mark.parametrize(
    ("throttle", "event", "stood"), [(0.0, 17, True), (0.3, 17, False), (0.0, 28, False)]
)
def test_a_copter_with_a_closed_throttle_and_its_full_weight_on_the_ground_had_landed(throttle, event, stood):
    # Forum log 25162_0: the power went 0.8 s after LAND_COMPLETE_MAYBE, before the land detector was done.
    def ev(t, i):
        return {"TimeUS": int(t * 1e6), "Id": i}

    log = _log(
        UP[:80] + [0.0] * 20,
        [0.5] * 100,
        [0.0] * 100,
        EV=[ev(0, 10), ev(1, 28), ev(19, event)],
        IMU=_imu(1.0, 0.0, 30.0, 1000),
        ATT=build_series(0.0, 10.0, Roll=[1.0] * 200, Pitch=[0.0] * 200),
        CTUN=build_series(0.0, 10.0, ThO=[0.3] * 180 + [throttle] * 20),
    )
    assert (stood_at_end(log) is not None) is stood
    report = diagnose(log)
    assert report.flights[0].ended.startswith("landed at about 18 s") is stood
    assert (report.incident is None or report.incident.impact_s is None) is stood
    (cut,) = [f for f in report.findings if f.title.startswith("Recording ended while armed")]
    assert ("By then it had landed" in cut.explanation) is stood


@pytest.mark.parametrize(
    ("events", "roll", "stood"), [((17, 18), 1.0, True), ((18,), 1.0, False), ((17, 18), 80.0, False)]
)
def test_without_an_accelerometer_both_stages_of_the_land_detector_say_that_it_landed(events, roll, stood):
    # Forum log 9489_0 (Copter 3.2, no IMU records) stops with LAND_COMPLETE, as RTL disarms on it.
    ev = [
        {"TimeUS": int(t * 1e6), "Id": i} for t, i in zip((0, 1, 19.2, 20), (10, 28, *events), strict=False)
    ]
    log = _log(
        UP[:80] + [0.0] * 20,
        [0.5] * 100,
        [0.0] * 100,
        EV=ev,
        ATT=build_series(0.0, 10.0, Roll=[1.0] * 190 + [roll] * 10, Pitch=[0.0] * 200),
        CTUN=build_series(0.0, 10.0, ThO=[0.3] * 200),
    )
    assert (stood_at_end(log) is not None) is stood


def test_a_recording_that_stops_on_the_ground_while_armed():
    # Forum log 45751_0: "never left the ground", but the file ends with the throttle on its way up.
    def ended(throttle, disarm_s=None):
        ctun = build_series(0.0, 10.0, ThO=[throttle] * 240)
        log = _log([0.0, 0.1] * 60, [0.0] * 120, [0.0] * 120, disarm_s=disarm_s, CTUN=ctun)
        return flights(log, None, None)[0].ended

    assert ended(0.58) == "never left the ground; the recording stops armed, the throttle at 58%"
    assert ended(0.0) == "never left the ground; the recording stops armed"
    assert ended(0.58, disarm_s=20.0) == "never left the ground"


def test_the_summary_names_the_flight_of_a_finding():
    # Forum log 9874_0: the battery finding belongs to the flight after the crash.
    volts = build_series(0.0, 5.0, Volt=[16.0] * 200 + [9.0] * 100, Curr=[10.0] * 300)
    ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (20, 11), (30, 10), (59, 11))]
    alt = ([0.0] * 10 + [20.0] * 80 + [0.0] * 60) * 2
    log = _log(alt, [0.5] * 300, [1.0] * 300, EV=ev, BAT=volts)
    log.params["BATT_LOW_VOLT"] = 14.0
    assert "@ 40s (flight 2)" in diagnose(log).summary_text
    one = _log(
        alt[:150], [0.5] * 150, [1.0] * 150, BAT=build_series(0.0, 5.0, Volt=[9.0] * 150, Curr=[10.0] * 150)
    )
    one.params["BATT_LOW_VOLT"] = 14.0
    assert "(flight" not in diagnose(one).summary_text


def _on_the_ground(pwm, mode=2, ev=(), params=None, kind="copter"):
    log = _log(
        [0.0, 0.1] * 50, [0.0] * 100, [0.0] * 100, kind=kind,
        RCIN=build_series(0.0, 5.0, C3=[1000] * 50 + [pwm] * 50),
        MODE=[{"TimeUS": 0, "ModeNum": mode}],
        CTUN=build_series(0.0, 5.0, ThO=[0.0] * 100),
    )  # fmt: skip
    msgs = {m: log.get(m) for m in ("BARO", "GPS", "RCIN", "MODE", "CTUN")}
    msgs["EV"] = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in sorted([(0.0, 10), (20.0, 11), *ev])]
    log = make_flight_log(
        msgs, vehicle_kind=kind, params={"RC3_MIN": 1000, "RC3_MAX": 2000, **(params or {})}
    )
    return flights(log, None, None)[0].ended


def test_why_an_armed_copter_stayed_on_the_ground():
    on = [(2.0, 57)]
    low = "never left the ground; the throttle stick never went past "
    assert _on_the_ground(1410, ev=on).startswith(low + "60%")  # forum log 34703_0, AltHold
    assert (
        _on_the_ground(1410, mode=0, ev=on) == "never left the ground"
    )  # by hand it may leave the ground below the middle
    assert _on_the_ground(1700, ev=on) == "never left the ground"  # it asked for a climb: other findings tell
    assert _on_the_ground(1410, mode=3, ev=on) == "never left the ground"  # a mission does not read the stick
    held = [(0.0, 18)]  # the event log works, but no INTERLOCK_ENABLED came
    assert _on_the_ground(1700, ev=held) == "never left the ground"
    assert "motor interlock stayed off" in _on_the_ground(1700, ev=held, params={"RC7_OPTION": 32})
    assert "emergency stop switch" in _on_the_ground(1700, ev=[*held, (1.0, 54)])
    assert "emergency stop" not in _on_the_ground(1700, ev=[*held, (1.0, 54), (1.5, 55), (2.0, 57)])


def test_the_reports_tell_the_flight_of_the_impact_and_a_later_one_that_went_wrong():
    # Hit at 5 s, disarmed at 6 s; the second flight is disarmed 20 m up and falls (87611_0).
    imu = _imu(5.0, 60.0, 0.0, 2000)
    for r in imu[1500:1600]:
        r["AccZ"] = -0.5
    ev = [(0, 10), (0.5, 28), (5.5, 18), (6, 11), (20, 10), (22, 28), (30, 11)]
    log = _log(
        [20.0] * 25 + [0.0] * 85 + [20.0] * 45 + [0.0] * 45,
        [5.0] * 30 + [0.0] * 120 + [9.0] * 10 + [0.0] * 40,
        [1.0] * 200,
        EV=[{"TimeUS": int(t * 1e6), "Id": i} for t, i in ev],
        IMU=imu,
    )
    report = diagnose(log)
    assert "@ 5s (flight 1)" in next(
        line for line in report.summary_text.split("\n") if line.startswith("Impact:")
    )
    text = build_forum_report(log, report)
    assert "**Flight 1 of 2:** hit" in text and "**Last flight:** disarmed in the air and fell" in text


def test_a_fall_after_a_disarm_in_the_air_is_the_impact_of_that_flight():
    # Forum logs 87611_0 and 144835_1: the crash was looked for in the flight before, or nowhere.
    def impact(size):
        log = _log(
            UP + [20.0] * 11 + [5.0] * 19, [0.0] * 90 + [9.0] * 30, [1.0] * 120, IMU=_imu(21.5, size, 0, 1200)
        )
        tl = build_timeline(log, [])
        return tl.impact_s, tl.impact_basis, diagnose(log).flights[0].ended

    at, basis, ended = impact(50.0)
    assert at == pytest.approx(21.5) and basis == DISARM_FALL_LABEL
    assert ended == "disarmed in the air and fell, 20 m above where it armed"
    assert impact(8.0)[1] != DISARM_FALL_LABEL  # no jolt: the log does not show where it came down


def _hop(*, sway=0.0, drop=9.8, baro=0.0, ev=()):
    """Armed 0-20 s; the land detector has it off the ground from 2 s to 18 s. ``drop`` is what AccZ reads for 0.5 s at 17 s."""
    n = 1000  # 50 Hz
    t = np.arange(n) / 50
    accz = np.where((t > 17.0) & (t < 17.5), -drop, -9.8)
    height = np.where((t > 3.0) & (t < 17.0), baro, 0.0)
    log = make_flight_log(
        {
            "EV": [{"TimeUS": int(s * 1e6), "Id": i} for s, i in ((0, 10), (2, 28), (18, 18), (20, 11))],
            "ERR": [{"TimeUS": int(s * 1e6), "Subsys": 12, "ECode": 1} for s in ev],
            "ATT": build_series(0.0, 50.0, Roll=sway * np.sin(t), Pitch=np.zeros(n)),
            "IMU": build_series(0.0, 50.0, AccX=np.zeros(n), AccY=np.zeros(n), AccZ=accz),
            "BARO": build_series(0.0, 50.0, Alt=height),
            "CTUN": build_series(0.0, 50.0, ThO=[0.4] * n),
        },
        vehicle_kind="copter",
    )
    (flight,) = flights(log, None, None)
    return log, flight


def test_a_copter_that_stood_still_did_not_fly_for_any_tool():
    # Forum log 23307_0: its land detector says "not landed" from the first throttle on, but nothing moved.
    log, flight = _hop()
    assert (flight.ended, flight.in_the_air_s, flight.max_height_m) == ("never left the ground", 0.0, 0.0)
    flying = log.flying_mask(np.array([10.0]))
    assert flying is not None and not flying.any()
    assert log.highest_climb() == 0.0 and build_profile(log).hover_throttle is None


def test_a_hop_that_no_height_shows_is_still_time_in_the_air():
    # Forum log 121404_0: hops of a second, below the 1.5 m that count as a flight by height; 27180_0 made forty.
    for moved in ({"sway": 5.0}, {"drop": 5.0}):
        log, flight = _hop(**moved)
        assert flight.ended == "stayed below 1.5 m and was disarmed" and flight.in_the_air_s == 16.0
        assert not flight.ended_badly
        assert build_profile(log).hover_throttle is None  # hops are no steady hover


def test_a_barometer_that_jumps_without_a_gps_gives_no_height():
    # Forum log 63992_0: 2970 m and -1844 m while it stood on the ground.
    alt = [0.0] * 40 + [2970.0] * 30 + [230.0] * 30 + [-1844.0] * 20
    (flight,) = flights(_log(alt, [0.0] * 120, [0.0] * 120, GPS=[]), None, None)
    assert flight.max_height_m is None and not flight.ended_badly
    assert flight.ended == "disarmed; the log does not show whether it flew"


@pytest.mark.parametrize(
    ("source", "after", "height"),
    [
        (1.0, 0.0, 9.0),  # 39705_0: the rangefinder hung at 0.3 m
        (1.0, 5.0, 0.2),  # 83770_0: a barometer that drifts on the ground too
        (0.0, 0.0, 0.2),  # an estimate from the barometer itself is no second opinion
    ],
)
def test_without_a_gps_the_barometer_judges_a_height_from_another_sensor(source, after, height):
    alt = [0.0] * 10 + [9.0] * 80 + [0.0] * 11 + [after] * 19
    pos = build_series(0.0, 5.0, RelHomeAlt=[0.0] * 10 + [0.2] * 110)
    log = _log(alt, [0.0] * 120, [0.0] * 120, GPS=[], POS=pos, NKF4=build_series(0.0, 5.0, SV=[0.1] * 120))
    log.params["EK2_ALT_SOURCE"] = source
    assert flights(log, None, None)[0].max_height_m == height


def test_a_recording_that_stops_in_a_roll_high_up_did_not_lie_there():
    # Forum logs 39705_0, 99897_0: past 60 deg at 6 to 9 m when the record ended.
    att = build_series(0.0, 10.0, Roll=[0.0] * 180 + [70.0] * 20, Pitch=[0.0] * 200)
    log = _log(UP + [20.0] * 10, [0.5] * 100, [1.0] * 100, disarm_s=None, ATT=att)
    (flight,) = flights(log, None, None)
    assert flight.ended == "the recording stops, 20 m above where it armed" and flight.ended_badly


def test_a_barometer_that_sinks_in_the_propeller_wash_gives_no_height():
    # Forum log 121399_0: 10 m "down" in every flight, and no GPS to tell the real height.
    log, flight = _hop(sway=5.0, baro=-10.0)
    assert flight.max_height_m is None and log.highest_climb() is None
    assert flight.ended == "disarmed; nothing in the log tells how high it was"


def test_a_flight_the_crash_check_ended_did_not_land():
    # Forum log 103707_1: the report's impact lies in a later flight.
    _, flight = _hop(baro=3.0, ev=[19.9])
    assert flight.ended == "the crash check disarmed it at 19.9 s" and flight.ended_badly


def test_the_height_is_the_middle_one_of_three_sources():
    # Forum logs 129378_0 (barometer off), 38764_0 (EKF off): each source fails alone.
    def top(ekf, baro, gps, fix=3):
        def climbs(to):
            return [0.0] * 10 + [to] * 90

        log = make_flight_log(
            {
                "EV": [{"TimeUS": 0, "Id": 10}],
                "POS": build_series(0.0, 5.0, RelHomeAlt=climbs(ekf)),
                "BARO": build_series(0.0, 5.0, Alt=climbs(baro)),
                "GPS": build_series(0.0, 5.0, Alt=climbs(gps), Status=[fix] * 100),
            },
            vehicle_kind="copter",
        )
        (flight,) = flights(log, None, None)
        assert flight.max_height_m == log.highest_climb()  # log_summary takes the same one
        return flight.max_height_m

    assert top(18.0, 60.0, 17.0) == 18.0
    assert top(130.0, 17.0, 18.0) == 18.0
    assert top(18.0, 25.0, 90.0, fix=1) == 18.0  # without a fix the autopilot's own estimate


def test_a_log_without_arming_records_that_stops_high_up_ended_armed():
    # Forum log 76576_0 (LOG_DISARMED 0) stops 17 m up; such a log also stops armed after every normal landing.
    def ended_armed(height):
        log = make_flight_log(
            {
                "STAT": build_series(0.0, 5.0, isFlying=[1] * 100, Armed=[1] * 100),
                "BARO": build_series(0.0, 5.0, Alt=[0.0] * 10 + [height] * 90),
            },
            params={"LOG_DISARMED": 0},
            vehicle_kind="plane",
        )
        return build_timeline(log, []).log_ended_armed

    assert ended_armed(17.0) and not ended_armed(4.0)


def test_a_slow_rover_is_not_told_as_a_flight():
    def told(kind):
        n = 600
        msgs = {
            "ARM": [
                {"TimeUS": 1_000_000, "ArmState": 1, "Method": 1},
                {"TimeUS": 59_000_000, "ArmState": 0, "Method": 1},
            ],
            "ATT": build_series(
                0.0, 10.0, Roll=[0.0] * n, Pitch=[0.1] * n, Yaw=[i * 2 % 360 for i in range(n)]
            ),
            "GPS": build_series(0.0, 5.0, Alt=[100.0] * 300, Spd=[2.5] * 300, Status=[3.0] * 300),
            "BARO": build_series(0.0, 10.0, Alt=[0.1] * n),
        }
        return flights(make_flight_log(msgs, vehicle_kind=kind), None, None)[0].in_the_air_s

    assert told("rover") == told("sub") == 0.0


def test_full_power_on_the_ground_does_not_hide_the_flight_after_it():
    # The props turn at 95% for 5 s before it lifts, and it then flies for 30 s at 3 m within one arming.
    def told(lean):
        n = 600
        alt = (
            [0.0] * 150
            + [min(3.0, i / 10) for i in range(300)]
            + [3.0 - min(3.0, i / 10) for i in range(150)]
        )
        roll = [0.3] * 150 + [lean * np.sin(i / 5) for i in range(300)] + [0.3] * 150
        msgs = {
            "ARM": [
                {"TimeUS": 1_000_000, "ArmState": 1, "Method": 1},
                {"TimeUS": 59_000_000, "ArmState": 0, "Method": 1},
            ],
            "EV": [{"TimeUS": 15_000_000, "Id": 28}, {"TimeUS": 50_000_000, "Id": 18}],
            "ATT": build_series(
                0.0, 10.0, Roll=roll, Pitch=[0.0] * n, Yaw=[0.0] * n, DesRoll=roll, DesPitch=[0.0] * n
            ),
            "CTUN": build_series(
                0.0, 10.0, ThO=[0.0] * 100 + [0.95] * 50 + [0.85] * 300 + [0.1] * 150, Alt=alt, CRt=[0.0] * n
            ),
            "BARO": build_series(0.0, 10.0, Alt=alt),
        }
        return flights(make_flight_log(msgs, vehicle_kind="copter"), None, None)[0]

    assert told(6.0).max_height_m == 3.0 and told(6.0).in_the_air_s > 25.0
    assert told(0.0).max_height_m == 0.0  # only the barometer moved: the props' wash


def test_a_drifting_height_is_no_flight_when_nothing_moved():
    # 108398_1: 1.9 m on a drifting GPS and barometer, no flight in the records and the lean within 1 deg.
    def told(lean):
        n = 400
        msgs = {
            "EV": [
                {"TimeUS": at * 1_000_000, "Id": what}
                for at, what in (
                    (0, 10),
                    (29, 11),
                    (31, 10),
                    (32, 28),
                    (38, 18),
                    (39, 11),
                )  # the second one flew
            ],
            "ATT": build_series(0.0, 10.0, Roll=[lean * np.sin(i / 5) for i in range(n)], Pitch=[0.0] * n),
            "BARO": build_series(0.0, 10.0, Alt=[i / 150 for i in range(n)]),
        }
        return flights(make_flight_log(msgs, vehicle_kind="copter"), None, None)[0]

    assert (told(0.5).ended, told(0.5).max_height_m) == ("never left the ground", 0.0)
    assert told(6.0).max_height_m > 1.5


def test_a_copter_without_the_thrust_to_fly_did_not_leave_the_ground():
    # 74340_0: "not landed" by its events and 2.1 m by the EKF, but the throttle never passed 0.1% and the barometer stayed down.
    def told(throttle, baro):
        n = 140
        rising = [min(i / 40, 1.0) for i in range(n)]
        zero = [0.0] * n
        msgs = {
            "EV": [
                {"TimeUS": at * 1_000_000, "Id": what} for at, what in ((0, 10), (5, 28), (10, 18), (13, 11))
            ],
            "ATT": build_series(0.0, 10.0, Roll=zero, Pitch=zero, Yaw=zero),
            "CTUN": build_series(0.0, 10.0, ThO=[throttle] * n, Alt=[2.1 * r for r in rising]),
            "BARO": build_series(0.0, 10.0, Alt=[baro * r for r in rising]),
            "GPS": build_series(0.0, 10.0, Alt=[5.0 * r for r in rising], Spd=zero, Status=[3] * n),
        }
        return flights(make_flight_log(msgs, vehicle_kind="copter"), None, None)[0].ended

    assert told(0.001, 0.5) == "never left the ground"
    assert told(0.3, 0.5) != "never left the ground" != told(0.001, 2.0)


@pytest.mark.parametrize(
    ("felt", "throttle", "flew"),
    [(1.0, 0.02, False), (0.2, 0.02, True), (1.0, 0.3, True)],
)
def test_a_copter_swung_by_hand_at_idle_did_not_fly(felt, throttle, flew):
    # Forum log 50653_2: 2% throttle and 2 A, +-20 deg of roll and the accelerometer reads gravity by the lean.
    n = 400
    roll = [15.0 * np.sin(i / 5) for i in range(n)]
    zero = [0.0] * n
    side = [-9.80665 * felt * np.sin(np.radians(r)) for r in roll]
    log = make_flight_log(
        {
            "EV": [{"TimeUS": at * 1_000_000, "Id": what} for at, what in ((0, 10), (1, 28), (38, 11))],
            "ATT": build_series(0.0, 10.0, Roll=roll, Pitch=zero),
            "IMU": build_series(0.0, 10.0, AccX=zero, AccY=side, AccZ=[-9.8] * n),
            "CTUN": build_series(0.0, 10.0, ThO=[throttle] * n),
            "BARO": build_series(0.0, 10.0, Alt=[i / 150 for i in range(n)]),
        },
        vehicle_kind="copter",
    )
    (flight,) = flights(log, None, None)
    assert (flight.in_the_air_s > 0) is flew
    assert (flight.ended == "never left the ground") is not flew


def test_a_copter_whose_throttle_was_closed_in_the_air_and_that_lay_over_as_the_detector_saw_it_down():
    # Forum log 14218_0: the stick went to zero at 1 m in STABILIZE, it fell and lay at 59 deg, and was set upright before the end.
    def said(closed_s):
        n = 240
        roll = [0.0] * 125 + [10.0 * i for i in range(1, 6)] + [60.0] * 60 + [2.0] * (n - 190)
        zero = [0.0] * n
        log = _log(
            UP[:60] + [0.0] * 60,
            [0.5] * 120,
            [0.5] * 120,
            disarm_s=None,
            EV=[{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (1, 28), (17.5, 18))],
            ATT=build_series(
                0.0, 10.0, DesRoll=zero, Roll=roll, DesPitch=zero, Pitch=zero, DesYaw=zero, Yaw=zero
            ),
            CTUN=build_series(0.0, 10.0, ThO=[0.4 if i < closed_s * 10 else 0.0 for i in range(n)]),
            MODE=[{"TimeUS": 0, "ModeNum": 0}],
        )
        report = diagnose(log)
        (lost,) = [f for f in report.findings if f.title.startswith("Attitude tracking failure")]
        return report.flights[0].ended, "The throttle had been closed" in lost.explanation

    assert said(12.0) == ("came down and lay over (lean 60 deg)", True)
    assert said(13.0)[1] is False  # closed in answer to the loss
