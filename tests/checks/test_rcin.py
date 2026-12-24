"""Tests for the RC input check."""

from __future__ import annotations

import pytest

from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.checks.firmware import FirmwareVerdictsCheck
from ardupilot_mcp.checks.rcin import RCInputCheck, continued_auto
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log


def _log(records):
    return make_flight_log({"RCIN": records})


def test_skipped_without_rcin():
    result = RCInputCheck().execute(make_flight_log({}))
    assert result.status == CheckStatus.SKIPPED


def test_normal_flight_no_finding():
    # Throttle low-ish, but roll/pitch/yaw centred — never all low together.
    n = 200
    recs = build_series(
        0.0,
        10.0,
        C1=[1500.0] * n,
        C2=[1500.0] * n,
        C3=[1100.0] * n,
        C4=[1500.0] * n,
    )
    assert RCInputCheck().run(_log(recs)) == []


def test_rc_loss_to_end_is_critical():
    # All four channels healthy, then all drop to ~990 us for the last 3 s.
    good, bad = 170, 30  # 30 samples @10Hz = 3 s

    def ch(hi):
        return [hi] * good + [990.0] * bad

    recs = build_series(
        0.0,
        10.0,
        C1=ch(1500.0),
        C2=ch(1500.0),
        C3=ch(1100.0),
        C4=ch(1500.0),
    )
    findings = RCInputCheck().run(_log(recs))
    assert findings, "expected an RC signal-loss finding"
    f = findings[0]
    assert f.severity == Severity.CRITICAL
    assert f.evidence.samples["lost_to_end"] == 1.0
    assert f.evidence.samples["min_pwm_us"] <= 1000


def test_brief_dropout_is_warning_not_critical():
    # A short (~0.7 s) all-low dropout mid-flight that recovers -> WARN.
    pattern_lo = 7  # ~0.7 s at 10 Hz
    n = 200
    c = [1500.0] * 80 + [990.0] * pattern_lo + [1500.0] * (n - 80 - pattern_lo)
    c3 = [1100.0] * 80 + [990.0] * pattern_lo + [1100.0] * (n - 80 - pattern_lo)
    recs = build_series(0.0, 10.0, C1=c, C2=c, C3=c3, C4=c)
    findings = RCInputCheck().run(_log(recs))
    assert findings
    assert findings[0].severity == Severity.WARN
    assert findings[0].evidence.samples["lost_to_end"] == 0.0


def test_throttle_alone_low_is_not_rc_loss():
    # Only throttle low (normal idle/landing); others centred -> no finding.
    n = 150
    recs = build_series(
        0.0,
        10.0,
        C1=[1500.0] * n,
        C2=[1500.0] * n,
        C3=[980.0] * n,
        C4=[1500.0] * n,
    )
    assert RCInputCheck().run(_log(recs)) == []


def test_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("rcin") is not None


def test_a_receiver_that_comes_on_late_was_not_lost_before():
    # Forum log 74371_0: a mission without a radio, and its first pulse came at the end.
    c = [0.0] * 300 + [1500.0] * 100
    rcin = build_series(0.0, 10.0, C1=c, C2=c, C3=c, C4=c)
    assert RCInputCheck().run(make_flight_log({"RCIN": rcin, "EV": [{"TimeUS": 0, "Id": 10}]})) == []


def test_the_loss_reports_the_minimum_inside_the_loss_window():
    # 800 us at boot (before arming), the loss itself sits at 990 us.
    c = [800.0] * 20 + [1500.0] * 180 + [990.0] * 100 + [1500.0] * 100
    log = make_flight_log(
        {"RCIN": build_series(0.0, 10.0, C1=c, C2=c, C3=c, C4=c), "EV": [{"TimeUS": 3_000_000, "Id": 10}]}
    )
    findings = RCInputCheck().run(log)
    assert [f.evidence.samples["min_pwm_us"] for f in findings] == [990.0]


def test_no_rc_receiver_at_all_is_not_a_link_loss():
    # ArduSub logs RCIN while a MAVLink joystick drives it: HAS_VALID_INPUT is never set.
    # No link existed, so none was lost.
    n = 100
    rcin = build_series(0.0, 10.0, C1=[0] * n, C2=[0] * n, C3=[0] * n, C4=[0] * n)
    rci2 = build_series(0.0, 10.0, Flags=[0] * n)
    ev = [{"TimeUS": 0, "Id": 10}]
    log = make_flight_log({"RCIN": rcin, "RCI2": rci2, "EV": ev}, vehicle_kind="sub")
    findings = RCInputCheck().run(log)
    assert [(f.title, f.severity) for f in findings] == [("No RC input in this log", Severity.INFO)]


def test_no_rc_receiver_without_rci2_is_not_a_link_loss():
    n = 100
    rcin = build_series(0.0, 10.0, C1=[0] * n, C2=[0] * n, C3=[0] * n, C4=[0] * n)
    log = make_flight_log({"RCIN": rcin, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind="sub")
    assert [f.severity for f in RCInputCheck().run(log)] == [Severity.INFO]


def _glitch_log(params, us=875.0, rsn=1):
    # The 145881 forum logs (FrSky Fport): every channel jumps to 875 us for 1 s while
    # RCI2.Flags keeps reporting valid input; the mode channel falls with it.
    n = 200
    c = [1500.0] * 100 + [us] * 10 + [1500.0] * 90
    c3 = [1400.0] * 100 + [us] * 10 + [1400.0] * 90
    rcin = build_series(0.0, 10.0, C1=c, C2=c, C3=c3, C4=c)
    rci2 = build_series(0.0, 10.0, Flags=[1] * n)
    msgs = {
        "RCIN": rcin,
        "RCI2": rci2,
        "EV": [{"TimeUS": 0, "Id": 10}],
        "MODE": [{"TimeUS": 10_100_000, "Mode": 0, "Rsn": rsn}],
    }
    return make_flight_log(msgs, params=params, vehicle_kind="copter")


def test_receiver_sending_its_own_failsafe_values_is_caught_despite_valid_flags():
    findings = RCInputCheck().run(_glitch_log({"FS_THR_ENABLE": 0}))
    assert [(f.title, f.severity) for f in findings] == [("RC signal loss", Severity.CRITICAL)]
    text = findings[0].explanation
    assert "kept reporting valid input" in text and "FS_THR_ENABLE is 0" in text and "mode changed" in text
    assert "yaw stick" not in text
    # Forum log 26036_0: no receiver at all behind a data link, 0 us on every channel, and the GCS failsafe chose RTL.
    text = RCInputCheck().run(_glitch_log({"FS_THR_ENABLE": 0}, us=0.0, rsn=5))[0].explanation
    assert "taking 0 us for the sticks" in text and "mode changed" not in text


def test_glitch_with_the_failsafe_on_is_a_warning():
    findings = RCInputCheck().run(_glitch_log({"FS_THR_ENABLE": 1}))
    assert [(f.title, f.severity) for f in findings] == [("RC signal loss", Severity.WARN)]


def test_rc_failsafe_tested_on_the_ground_is_not_an_in_flight_loss():
    # Benchmark log 141676_0: a plane on the ground (isFlying 0) with the transmitter off.
    n = 100
    rcin = build_series(0.0, 10.0, C1=[1500.0] * n, C2=[1500.0] * n, C3=[1000.0] * n, C4=[1500.0] * n)
    rci2 = build_series(0.0, 10.0, Flags=[1] * 30 + [2] * 40 + [1] * 30)
    stat = [{"TimeUS": 0, "isFlying": 0}]
    log = make_flight_log(
        {"RCIN": rcin, "RCI2": rci2, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind="plane"
    )
    assert RCInputCheck().run(log) == []


def _flag_loss(msgs, vehicle_kind="copter"):
    """Valid RC input, lost (failsafe flag set) from 10 s to 13 s, back until 20 s."""
    n = 200
    flags = [1.0 if not 100 <= i < 130 else 2.0 for i in range(n)]
    rci2 = build_series(0.0, 10.0, Flags=flags)
    msg = [{"TimeUS": int(t * 1e6), "Message": m} for t, m in msgs]
    return make_flight_log(
        {"RCI2": rci2, "MSG": msg, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind=vehicle_kind
    )


def test_a_loss_the_mission_flew_through_is_a_warning():
    # Copter in AUTO with FS_OPTIONS continue-in-AUTO: no action, the link came back.
    f = RCInputCheck().run(
        _flag_loss([(10.0, "Radio Failsafe - Continuing Auto"), (13.0, "Radio Failsafe Cleared")])
    )
    assert [x.severity for x in f] == [Severity.WARN]
    assert "Continuing Auto" in f[0].explanation


def test_the_wording_of_copter_4_0_and_the_pulse_width_of_plane_3_are_read():
    # Forum logs 77581_0 ("Continuing Auto Mode") and 28155_0 ("Throttle failsafe on 982").
    log = _flag_loss([(10.0, "Radio Failsafe - Continuing Auto Mode")])
    assert continued_auto(log, 10.0, 13.0) and not continued_auto(log, 15.0, 16.0)
    msg = [
        {"TimeUS": 10_000_000, "Message": "Throttle failsafe on 982"},
        {"TimeUS": 25_000_000, "Message": "Throttle failsafe off 1500"},
    ]
    log = make_flight_log(
        {
            "MSG": msg,
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": 0, "Mode": 5, "Rsn": 1}, {"TimeUS": 11_000_000, "Mode": 11, "Rsn": 3}],
            "STAT": build_series(0.0, 10.0, isFlying=[1] * 600),
        },
        vehicle_kind="plane",
    )
    assert [f.title for f in RCInputCheck().run(log)] == ["Radio failsafe in flight"]


def test_copter_3_6_flies_the_mission_on_without_saying_so():
    def continued(mode, params):
        log = make_flight_log({"MODE": [{"TimeUS": 0, "Mode": mode}]}, params=params, vehicle_kind="copter")
        return continued_auto(log, 10.0, 13.0)

    assert continued(3, {"FS_THR_ENABLE": 2})
    assert not continued(5, {"FS_THR_ENABLE": 2}) and not continued(3, {"FS_THR_ENABLE": 1})
    assert not continued(3, {"FS_THR_ENABLE": 2, "FS_OPTIONS": 0})  # 4.0 and later announce it


def test_a_3_s_loss_with_a_failsafe_action_stays_critical():
    f = RCInputCheck().run(_flag_loss([(10.0, "Radio Failsafe - Returning to Launch")]))
    assert [x.severity for x in f] == [Severity.CRITICAL]


def _recovered_loss(flown_s, modes=()):
    """The _flag_loss loss (10-13 s, radio failsafe raised and cleared), then ``flown_s`` of flight."""
    n = int((13.0 + flown_s) * 10)
    flags = [1.0 if not 100 <= i < 130 else 2.0 for i in range(n)]
    err = [{"TimeUS": 10_000_000, "Subsys": 5, "ECode": 1}, {"TimeUS": 13_000_000, "Subsys": 5, "ECode": 0}]
    msg = [{"TimeUS": 10_000_000, "Message": "Radio Failsafe - Returning to Launch"}]
    return make_flight_log(
        {
            "RCI2": build_series(0.0, 10.0, Flags=flags),
            "ATT": build_series(0.0, 10.0, Roll=[0.0] * n),
            "ERR": err,
            "MSG": msg,
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": int(t * 1e6), "Mode": m, "Rsn": r} for t, m, r in modes],
        },
        vehicle_kind="copter",
    )


def test_a_loss_the_vehicle_flew_on_from_for_minutes_is_a_warning():
    # Forum 142836_0: a 2.6 s loss with a failsafe, then 1065 s more of flight before an unrelated end.
    long_after = _recovered_loss(90.0)
    f = RCInputCheck().run(long_after)
    assert [x.severity for x in f] == [Severity.WARN]
    assert "kept flying for at least 60 s" in f[0].explanation
    (fw,) = [x for x in FirmwareVerdictsCheck().run(long_after) if "radio failsafe" in x.title]
    assert fw.severity == Severity.WARN
    (ev,) = [x for x in EventsCheck().run(long_after) if "FAILSAFE_RADIO (ECode 1)" in x.title]
    assert ev.severity == Severity.WARN
    # A log that ends 20 s after the loss: the loss may have ended the flight.
    short_after = _recovered_loss(20.0)
    assert [x.severity for x in RCInputCheck().run(short_after)] == [Severity.CRITICAL]
    (fw,) = [x for x in FirmwareVerdictsCheck().run(short_after) if "radio failsafe" in x.title]
    assert fw.severity == Severity.CRITICAL


def test_a_flight_the_failsafe_mode_carried_to_its_end_still_ended_on_the_loss():
    # Copter stays in the failsafe's RTL after the link returns until the pilot changes mode.
    rtl = [(10.0, 6, 3)]
    stayed = _recovered_loss(90.0, rtl)
    assert [x.severity for x in RCInputCheck().run(stayed)] == [Severity.CRITICAL]
    (ev,) = [x for x in EventsCheck().run(stayed) if "FAILSAFE_RADIO (ECode 1)" in x.title]
    assert ev.severity == Severity.CRITICAL
    taken_back = _recovered_loss(90.0, [*rtl, (20.0, 5, 1)])
    assert [x.severity for x in RCInputCheck().run(taken_back)] == [Severity.WARN]


def test_a_throttle_that_falls_alone_and_at_once_was_not_the_pilot():
    # Forum log 141437_0: 1590 to 1155 us in 0.1 s in Loiter, the other sticks untouched, FS_THR_ENABLE 0.
    def cut(yaw=1500.0, mode=5, back=False, failsafe=0):
        n = 200
        thr = [1590.0] * 100 + [1155.0] * 100
        if back:
            thr[150:] = [1590.0] * 50
        msgs = {
            "RCIN": build_series(
                0.0, 10.0, C1=[1500.0] * n, C2=[1500.0] * n, C3=thr, C4=[1500.0] * 100 + [yaw] * 100
            ),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 20 + [5.0] * 80 + [2.0] * 100),
            "MODE": [{"TimeUS": 0, "Mode": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        params = {"RC3_MIN": 1105, "RC3_MAX": 1925, "FS_THR_ENABLE": failsafe, "FS_THR_VALUE": 1160}
        log = make_flight_log(msgs, params=params, vehicle_kind="copter")
        return [f for f in RCInputCheck().run(log) if f.title == "Throttle input cut off in one step"]

    (f,) = cut()
    assert f.severity == Severity.WARN and "FS_THR_ENABLE 0" in f.explanation
    assert cut(yaw=1520.0) == []  # a thumb
    assert cut(mode=6) == []  # RTL does not fly the stick
    assert cut(back=True) == []
    assert cut(failsafe=1) == []  # below FS_THR_VALUE the radio failsafe takes it, and it is not flown


def test_sticks_that_fall_to_one_impossible_value_are_a_receiver_glitch():
    # Forum log 69107_0: 879 us on all sticks but pitch for 0.7 s, then on all four for one record.
    def glitches(spots, value=879.0):
        n = 200
        roll, pitch, yaw = [1494.0] * n, [1494.0] * n, [1494.0] * n
        for a, b in spots:
            roll[a:b] = yaw[a:b] = [value] * (b - a)
        msgs = {"RCIN": build_series(0.0, 10.0, C1=roll, C2=pitch, C3=[1500.0] * n, C4=yaw)}
        found = RCInputCheck().run(make_flight_log(msgs))
        return [f.severity for f in found if f.title.startswith("RC glitches")]

    assert glitches([(50, 57), (120, 121)]) == [Severity.WARN]
    assert glitches([(50, 57)]) == []
    assert glitches([(50, 57), (120, 121)], value=1000.0) == []  # full stick
    dead = [0.0] * 200  # a channel nothing is connected to
    msgs = {"RCIN": build_series(0.0, 10.0, C1=[1494.0] * 200, C2=dead, C3=[1500.0] * 200, C4=dead)}
    found = RCInputCheck().run(make_flight_log(msgs, vehicle_kind="rover"))
    assert not [f for f in found if f.title.startswith("RC glitches")]


def test_the_failsafe_parameter_is_the_vehicles_own():
    (plane,) = RCInputCheck().run(_flag_loss([], vehicle_kind="plane"))
    (copter,) = RCInputCheck().run(_flag_loss([]))
    assert "THR_FAILSAFE" in plane.recommendation and "FS_THR_ENABLE" not in plane.recommendation
    assert "FS_THR_ENABLE" in copter.recommendation and "RC_FS_TIMEOUT" not in copter.recommendation


def test_a_switch_out_of_stabilize_with_the_throttle_down_leaves_the_motors_at_idle():
    """Forum log 126622_0: Auto, Stabilize for 0.45 s with the stick at its bottom, RTL; the motors never came back."""

    def found(stick=1000.0, out=1085.0, manual=0, stay=0.45, fall=8.0):
        t1 = 5.0 + stay
        times = [i / 10 for i in range(100)]
        pwm = [out if t >= t1 else 1400.0 for t in times]
        msgs = {
            "RCIN": build_series(
                0.0, 10.0, C1=[1500.0] * 100, C2=[1500.0] * 100, C3=[stick] * 100, C4=[1500.0] * 100
            ),
            "RCOU": build_series(0.0, 10.0, C1=pwm, C2=pwm, C3=pwm, C4=pwm),
            "BARO": build_series(0.0, 10.0, Alt=[0.0] + [50.0 - fall * max(0.0, t - t1) for t in times[1:]]),
            "MODE": [
                {"TimeUS": int(t * 1e6), "Mode": m, "ModeNum": m} for t, m in ((0, 3), (5.0, manual), (t1, 6))
            ],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        p = {"RC3_MIN": 1000, "RC3_MAX": 2000, "RC3_DZ": 30, "FRAME_CLASS": 1, "MOT_SPIN_ARM": 0.085}
        p |= {"MOT_PWM_MIN": 1000, "MOT_PWM_MAX": 2000}
        log = make_flight_log(msgs, params=p, vehicle_kind="copter")
        return [(f.title, f.severity) for f in RCInputCheck().run(log) if "at idle" in f.title]

    assert found() == [
        ("Motors at idle in the air: throttle at zero in Stabilize, then RTL", Severity.CRITICAL)
    ]
    assert found(stick=1300.0) == []  # stick up: the firmware goes on flying
    assert found(out=1300.0) == [] and found(manual=5) == [] and found(stay=0.2) == []
    assert found(fall=0.1) == []  # already standing on the ground


def test_a_throttle_at_zero_in_stabilize_stops_the_motors_in_the_air():
    """Forum log 25640_0: 23 m up in Stabilize, the stick pulled to its bottom; it turned over and fell."""

    def found(stick=1000.0, out=1100.0, mode=0, sink=8.0, until=8.0, n=100, lean=0.0):
        times = [i / 10 for i in range(n)]
        down = [5.0 <= t < until for t in times]
        msgs = {
            "RCIN": build_series(0.0, 10.0, C3=[stick if d else 1500.0 for d in down]),
            "RCOU": build_series(
                0.0, 10.0, **{f"C{m}": [out if d else 1400.0 for d in down] for m in (1, 2, 3, 4)}
            ),
            "BARO": build_series(
                0.0, 10.0, Alt=[0.0] * 11 + [23.0 - sink * min(max(0.0, t - 5.0), 3.0) for t in times[11:]]
            ),
            "ATT": build_series(0.0, 10.0, Roll=[lean] * n, Pitch=[0.0] * n),
            "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        p = {"RC3_MIN": 1000, "RC3_MAX": 2000, "FRAME_CLASS": 1, "MOT_PWM_MIN": 1000, "MOT_PWM_MAX": 2000}
        log = make_flight_log(msgs, params=p, vehicle_kind="copter")
        return [(f.title, f.severity) for f in RCInputCheck().run(log) if "at idle" in f.title]

    title = "Motors at idle in the air: throttle at zero in Stabilize"
    assert found() == [(title, Severity.CRITICAL)]
    assert found(n=250) == [(title, Severity.WARN)]  # 62151_0: the stick came up again and it flew on
    assert found(n=130, sink=4.0) == [
        (title, Severity.WARN)
    ]  # in the air for 5 s more at one height: caught as well
    assert found(n=130) == [(title, Severity.CRITICAL)]  # it lies on the ground
    assert found(lean=170.0) == []  # 31874_0: it had turned over before
    assert found(mode=2) == [] == found(stick=1200.0)  # AltHold; a stick that is only low
    assert found(out=1300.0) == []  # air mode keeps the motors at work
    assert found(sink=0.2) == [] == found(until=5.3)  # standing on the ground; a short touch


def test_a_radio_failsafe_that_disarmed_on_the_ground_is_not_critical():
    """Forum log 120347_0: armed for a moment with no RC link, hours before the flight that counts."""

    def severities(airborne, landed_logged=True, arm=True):
        ev = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 5_000_000, "Id": 11}]
        if airborne:
            ev.insert(1, {"TimeUS": 2_000_000, "Id": 28})
        else:
            ev[1:1] = [{"TimeUS": 2_000_000, "Id": 28}, {"TimeUS": 4_000_000, "Id": 18}]
        ev = ev if landed_logged else [ev[0], ev[-1]]
        msgs = {
            "EV": ev,
            "ARM": [
                {"TimeUS": 1_000_000, "ArmState": 1, "Method": 1},
                {"TimeUS": 5_000_000, "ArmState": 0, "Method": 16},
            ],
            "MSG": [{"TimeUS": 5_000_000, "Message": "Radio Failsafe - Disarming"}],
            "ERR": [{"TimeUS": 5_000_000, "Subsys": 5, "ECode": 1}],
            "BARO": build_series(0.0, 10.0, Alt=[0.0] * 20 + [10.0 if airborne else 0.0] * 60),
        }
        if not arm:
            del msgs["ARM"]  # up to 4.0 there is none (63992_0)
        log = make_flight_log(msgs, vehicle_kind="copter")
        found = FirmwareVerdictsCheck().run(log) + EventsCheck().run(log)
        return {f.severity for f in found if "radio" in f.title.lower() or "FAILSAFE_RADIO" in f.title}

    assert severities(False) == {Severity.WARN}
    assert Severity.CRITICAL in severities(True)
    assert Severity.CRITICAL in severities(True, landed_logged=False)  # not known to be on the ground
    assert severities(False, arm=False) == {Severity.WARN}
    assert Severity.CRITICAL in severities(True, arm=False)


def test_a_switch_to_stabilize_with_the_throttle_down_that_drops_the_copter():
    def found(stick=985.0, before=5, after=0, fall_to=0.5, others=1500.0):
        n = 200
        log = make_flight_log(
            {
                "RCIN": build_series(
                    0.0, 10.0, C1=[1500.0] * 100 + [others] * 100, C2=[1500.0] * 100 + [others] * 100,
                    C3=[1500.0] * 60 + [1400.0, 1250.0, 1100.0] + [stick] * 137, C4=[1500.0] * 100 + [others] * 100,
                ),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [8.0] * 100 + [fall_to] * (n - 110)),
                "MODE": [{"TimeUS": 0, "ModeNum": before}, {"TimeUS": 10_000_000, "ModeNum": after}],
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"RC3_MIN": 957.0, "RC3_MAX": 2028.0},
            vehicle_kind="copter",
        )  # fmt: skip
        return [(f.severity, f.title) for f in RCInputCheck().run(log)]

    title = "Switched to Stabilize or Acro with the throttle stick at zero"
    assert found() == [(Severity.CRITICAL, title)]  # forum log 104106_0
    assert found(fall_to=3.0) == [(Severity.WARN, title)]  # caught in time
    assert found(fall_to=7.0) == []  # it hardly sank
    assert found(fall_to=float("nan")) == []  # the barometer dropped out
    assert found(stick=1450.0) == []
    assert title not in [t for _, t in found(before=0)] and found(after=2) == []  # no switch to the stick
    assert title not in [t for _, t in found(stick=875.0, others=875.0)]  # the link was lost


def test_a_switch_to_stabilize_with_the_throttle_up_that_leaps_off_the_ground():
    def found(idle=0.0, sink=-0.2, thrust=0.21, climb=4.0, before=9, after=0, kind="copter"):
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, 10.0, C3=[1500.0] * 200),
                "CTUN": build_series(
                    0.0, 10.0, ThO=[idle] * 100 + [thrust] * 100, CRt=[sink] * 100 + [climb] * 100
                ),
                "MODE": [{"TimeUS": 0, "ModeNum": before}, {"TimeUS": 9_950_000, "ModeNum": after}],
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"MOT_THST_HOVER": 0.2},
            vehicle_kind=kind,
        )  # fmt: skip
        return [f.severity for f in RCInputCheck().run(log) if f.title.startswith("Leapt off the ground")]

    assert found() == [Severity.WARN]  # forum log 144835_1: Land, then Stabilize with the stick up
    assert found(idle=0.2, sink=1.5) == []  # it flew already
    assert found(sink=-0.7) == []  # still coming down
    assert found(thrust=0.05, climb=0.0) == [] and found(climb=0.3) == []  # it stayed on the ground
    assert found(before=0) == [] and found(after=5) == [] and found(kind="heli") == []


def test_the_manual_throttle_drop_is_not_a_descent_or_an_rc_loss_that_was_over():
    title = "Switched to Stabilize or Acro with the throttle stick at zero"

    def found(*, sink=0.0, back_at=None, lost=None, step=False, creeps=False, noise=0.0, low=False, fall=8.0):
        t = [k / 10 for k in range(400)]
        stick = [1500.0 if x < (19.95 if step else 19.0) else 1000.0 for x in t]
        if back_at:
            stick = [1500.0 if x >= back_at else s for x, s in zip(t, stick, strict=True)]
        top = 4.0 if low else 30.0
        alt = [top if x < 20 else max(top - fall * (x - 20), 0.0) for x in t]
        if sink:
            alt = [6.0 - sink * max(x - 18.0, 0.0) if x < 18 + 6.0 / sink else 0.0 for x in t]
        alt = [0.0] * 10 + [a - noise * (k % 7) for k, a in enumerate(alt)][10:]
        if creeps:  # the stick leaves the floor at once and reaches the hover throttle too late
            stick = [
                1000.0 + 250 * min(x - 20.0, 2.0) if x >= 20 else s for x, s in zip(t, stick, strict=True)
            ]
        sticks = {f"C{n}": [1500.0] * 400 for n in (1, 2, 4)} | {"C3": stick}
        if lost:
            for v in sticks.values():
                v[int(lost[0] * 10) : int(lost[1] * 10)] = [880.0] * int((lost[1] - lost[0]) * 10)
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, 10.0, **sticks),
                "BARO": build_series(0.0, 10.0, Alt=alt),
                "MODE": [{"TimeUS": 0, "ModeNum": 5}, {"TimeUS": 20_000_000, "ModeNum": 0}],
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"RC3_MIN": 1000.0, "RC3_MAX": 2000.0, "FS_THR_ENABLE": 0.0},
            vehicle_kind="copter",
        )
        return {f.title: f.severity for f in RCInputCheck().run(log)}

    assert found()[title] == Severity.CRITICAL
    assert title not in found(sink=1.3)  # an ordinary descent that went on
    assert title not in found(low=True, fall=1.1)  # a landing that began with the switch
    assert title not in found(back_at=20.3)  # the stick was on its way up
    assert found(creeps=True)[title] == Severity.CRITICAL
    assert found(sink=0.0, noise=0.02)[title] == Severity.CRITICAL
    assert found(lost=(16.5, 17.5))[title] == Severity.CRITICAL  # the link was back
    assert title in found(step=True)


def test_a_plane_that_never_gets_its_radio_back():
    from ardupilot_mcp.checks.util import make_finding
    from ardupilot_mcp.consequences import link_attitude_loss_to_plane_failsafe

    def found(*said, disarm=None, kind="plane", took_over=True, ends=None, height=50.0):
        n = 1000  # the receiver repeats its last values: RCIN shows nothing
        sticks = {f"C{i}": [1500.0] * n for i in (1, 2, 4)} | {"C3": [1600.0] * n}
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, 10.0, **sticks),
                "STAT": build_series(0.0, 10.0, isFlying=[0] * 100 + [1] * 900),
                "MODE": [{"TimeUS": 0, "ModeNum": 10, "Rsn": 1}]
                + [{"TimeUS": int(t * 1e6), "ModeNum": 1, "Rsn": 3} for t, on in said if on and took_over]
                + [{"TimeUS": int(t * 1e6), "ModeNum": 10, "Rsn": 1} for t, on in said if not on],
                **({"ATT": build_series(0.0, 10.0, Roll=[0.0] * int(ends * 10))} if ends else {}),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 100 + [50.0] * 90 + [height] * 810),
                "EV": [{"TimeUS": 0, "Id": 10}]
                + ([{"TimeUS": int(disarm * 1e6), "Id": 11}] if disarm else []),
                "MSG": [
                    {"TimeUS": int(t * 1e6), "Message": f"Throttle failsafe {'on' if on else 'off'}"}
                    for t, on in said
                ]
                + [{"Message": "Throttle failsafe on"}],  # a damaged record without its time
            },
            vehicle_type="ArduPlane",
            vehicle_kind=kind,
        )
        return [f for f in RCInputCheck().run(log) if f.title == "Radio failsafe in flight"]

    (f,) = found((20.0, True))  # 110938_0
    assert f.severity == Severity.WARN and f.evidence.time_start_s == 20.0
    assert f.evidence.samples["failsafe_s"] > 79 and "never got it back" in f.explanation
    lost = make_finding(
        "attitude", Severity.CRITICAL, "Attitude tracking failure (roll)", "x.", time_start_s=90.0
    )
    link_attitude_loss_to_plane_failsafe([lost, f])
    assert lost.explained_by == [f.title] and "for 70 s" in lost.explanation

    (f,) = found((20.0, True), (40.0, False))  # it came back: a later loss is another matter
    assert f.evidence.samples["failsafe_s"] == 20.0
    lost.explained_by.clear()
    link_attitude_loss_to_plane_failsafe([lost, f])
    assert lost.explained_by == []

    assert not found((20.0, True), (24.8, False))  # 137589_0: shorter than the long failsafe
    assert not found((20.0, True), (24.8, False), ends=100.0)  # and it flew on
    (f,) = found((20.0, True), (24.8, False), ends=25.0)  # 107467_0a: the record ends with it
    assert "after 4.8 s, but the flight or its record ended" in f.explanation and f.severity == Severity.WARN
    assert not found((20.0, True), disarm=24.0, ends=25.0, height=1.0)  # switched off as it rolled out
    assert found((20.0, True), disarm=24.0, ends=25.0)
    assert not found((5.0, True))  # on the ground
    assert not found((60.0, True), disarm=50.0)  # the transmitter switched off after the flight
    assert not found((20.0, True), kind="copter")
    assert not found((20.0, True), took_over=False)  # 145846_0: a mission flown on without a pilot


def test_the_receiver_read_as_another_protocol_in_flight():
    # 70766_0: the roll passed 30 deg 1 s after it. The first decode of a transmitter switched on on the ground is routine.
    import numpy as np

    from ardupilot_mcp.checks.rcin import PROTOCOL_TITLE

    def found(at=30.0, rolls_at=31.0, signal=1500.0, name="SBUS", first=""):
        t = np.arange(0.0, 60.0, 0.1)
        zero, live = np.zeros(t.size), np.where(t < at, signal, 1500.0)
        log = make_flight_log(
            {
                "EV": [{"TimeUS": int(s * 1e6), "Id": i} for s, i in ((0, 15), (1, 10), (10, 28), (59, 11))],
                "RCIN": build_series(0.0, 10.0, C1=live, C2=live, C3=live, C4=live),
                "ATT": build_series(
                    0.0, 10.0, DesRoll=zero, Roll=np.where(t < rolls_at, 0.0, 60.0), DesPitch=zero, Pitch=zero
                ),
                "MSG": [
                    {"TimeUS": int(s * 1e6), "Message": f"RCInput: decoding {n}"}
                    for s, n in ((2, first), (at, name))
                    if n
                ],
            }
        )
        return [(f.severity, f.explanation) for f in RCInputCheck().run(log) if f.title == PROTOCOL_TITLE]

    ((severity, text),) = found()
    assert severity == Severity.CRITICAL and "as SBUS" in text and "within 1.0 s" in text
    ((severity, text),) = found(rolls_at=99.0)
    assert severity == Severity.INFO and "held its attitude" in text
    ((severity, text),) = found(rolls_at=25.0, name="UNKNOWN")  # 30619_0: control was gone before it
    assert severity == Severity.INFO and "before it" in text and "no protocol it knows" in text
    assert found(at=5.0) == []  # on the ground
    assert found(name="SBUS(2)", first="SBUS(1)") == []  # the same protocol on another port
    assert len(found(name="SBUS(1)", first="CRSF(1)")) == 1
    assert found(signal=0.0) == []  # nothing was received before


@pytest.mark.parametrize(
    ("back", "switches", "severity"), [(True, False, "WARN"), (True, True, "CRITICAL"), (False, False, None)]
)
def test_channels_that_jump_away_and_back_are_damaged_frames(back, switches, severity):
    # Forum log 33507_0: two sets of values take turns; a pilot's quick move stays where it went.
    n = 300
    ch = {f"C{i}": [1500.0] * n for i in range(1, 9)}
    for k in (50, 100, 150):
        for i in (1, 2, 3, 5):
            ch[f"C{i}"][k : k + 1 if back else n] = [1800.0 + 2 * k] * (1 if back else n - k)
    modes = [{"TimeUS": int(k * 1e5), "Mode": 5, "ModeNum": 5} for k in (50, 100, 150)] if switches else []
    log = make_flight_log({"RCIN": build_series(0.0, 10.0, **ch), "MODE": modes})
    found = [f for f in RCInputCheck().run(log) if "jump to other values" in f.title]
    assert [f.severity.name for f in found] == ([severity] if severity else [])
    # Channel 5 changes the mode and jumped too; channel 7, the arm switch here, did not.
    named = make_flight_log(
        {"RCIN": build_series(0.0, 10.0, **ch)}, params={"FLTMODE_CH": 5, "RC7_OPTION": 153}
    )
    for f in (f for f in RCInputCheck().run(named) if "jump to other values" in f.title):
        assert "the mode switch (RC5) in 3 and the arm switch (RC7) in 0 moved too" in f.explanation
    # The same steps on channels that a script overrides over MAVLink are its commands.
    rci2 = build_series(0.0, 10.0, OMask=[0b10111] * n)
    log = make_flight_log({"RCIN": build_series(0.0, 10.0, **ch), "MODE": modes, "RCI2": rci2})
    assert not [f for f in RCInputCheck().run(log) if "jump to other values" in f.title]


def test_roll_and_pitch_thrown_together_by_a_loose_stick_contact():
    # Forum log 13799_0: 1498/1497 -> 1001/2003 us in one record and back, the sticks still before and after.
    def run(times, ramp=0.0, held=10, mask=0):
        ch = {f"C{i}": [1500.0] * 300 for i in range(1, 9)}
        for k in times:
            ch["C1"][k : k + held], ch["C2"][k : k + held] = [1001.0] * held, [2003.0] * held
            ch["C1"][k - 1] -= ramp
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 100_000, "Id": 28}]
        rci2 = build_series(0.0, 10.0, OMask=[mask] * 300)
        log = make_flight_log(
            {"RCIN": build_series(0.0, 10.0, **ch), "RCI2": rci2, "EV": ev}, vehicle_kind="copter"
        )
        return [f for f in RCInputCheck().run(log) if "roll and pitch jump" in f.title]

    (f,) = run((100, 200))
    assert f.severity is Severity.CRITICAL and f.evidence.samples["jumps"] == 4
    assert run((100,)) == [] and run((100, 200), ramp=100.0) == []  # too few; a stick already on its way
    # 61150_0: a slow link repeats each value for two or three records while the pilot stirs the sticks.
    assert run(range(100, 200, 6), held=3) == []
    assert run((100, 200), mask=0b11) == []  # a script flies roll and pitch over MAVLink
    assert len(run((100, 200), mask=0b100)) == 1  # it holds only the throttle


def test_channels_that_stand_still_to_the_end_with_a_stick_off_centre_are_a_dead_link():
    # Forum log 62240_0: the receiver held its last values for 69 s.
    def run(pitch=1390.0, still_from=200, end=600, rest=1500.0, **params):
        moving = [1500.0 + k % 7 for k in range(still_from)]
        ch = {f"C{i}": moving + [rest] * (end - still_from) for i in range(1, 9)}
        ch["C2"] = moving + [pitch] * (end - still_from)
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 100_000, "Id": 28}]
        log = make_flight_log(
            {"RCIN": build_series(0.0, 10.0, **ch), "EV": ev}, vehicle_kind="copter", params=params
        )
        return [f for f in RCInputCheck().run(log) if f.title.startswith("RC input frozen")]

    (f,) = run()
    assert f.severity is Severity.CRITICAL and "pitch -110 us" in f.explanation
    assert f.evidence.time_start_s == pytest.approx(20.0) and f.evidence.samples["held_s"] == pytest.approx(
        39.9
    )
    assert run(pitch=1500.0) == []  # nobody touches the sticks
    assert run(pitch=0.0, rest=0.0) == []  # no radio at all
    assert (
        run(FS_THR_ENABLE=1.0, FS_THR_VALUE=1510.0) == []
    )  # the held throttle is below the threshold: the failsafe runs
    assert run(still_from=400) == []  # 20 s


def _flutter(times, held_s=0.3, armed_at=None, said=None, **params):
    n = 300
    err = [
        {"TimeUS": int((t + d) * 1e6), "Subsys": 5, "ECode": c}
        for t in times
        for d, c in ((0.0, 1), (held_s, 0))
    ]
    throttle = [874.0 if any(t <= k / 10 < t + held_s for t in times) else 1000.0 for k in range(n)]
    sticks = [1500.0 + k % 7 for k in range(n)]
    msgs = {"RCIN": build_series(0.0, 10.0, C1=sticks, C2=sticks, C3=throttle, C4=sticks), "ERR": err}
    msgs["ARM"] = [{"TimeUS": 0, "ArmState": 0}] + (
        [{"TimeUS": int(armed_at * 1e6), "ArmState": 1}] if armed_at is not None else []
    )
    if said:
        msgs["MSG"] = [{"TimeUS": 20_000_000, "Message": said}]
    log = make_flight_log(msgs, params={"FS_THR_VALUE": 925.0, **params})
    return [f for f in RCInputCheck().run(log) if "again and again" in f.title]


def test_a_receiver_that_drops_out_again_and_again_on_the_ground():
    [f] = _flutter([5, 7, 9, 12])  # 54620_0
    assert f.severity == Severity.WARN and f.evidence.samples["short_drops"] == 4
    assert "874" in f.explanation and "FS_THR_VALUE" in f.explanation
    assert "from arming" not in f.explanation
    for said in ("PreArm: Radio failsafe on", "Arm: Collective below failsafe"):
        [f] = _flutter([5, 7, 9, 12], said=said)
        assert f'kept the vehicle from arming: "{said}"' in f.explanation
    assert _flutter([5, 7]) == []
    assert _flutter([5, 9, 13], held_s=2.0) == []  # a transmitter switched off and on
    assert _flutter([5, 7, 9, 12], armed_at=1.0) == []  # the flight has its own rules


def test_a_receiver_that_falls_back_to_its_preset_values():
    from ardupilot_mcp.checks.rcin import PRESET_TITLE

    # Forum log 13560_0: every channel goes to the neutral 1493 us, the mode channel too, and at last it stays there.
    def run(drops, preset=1493.0, wobble=0.0, switches=3, params=None, err=(), mask=0):
        n = 1000
        ch = {f"C{i}": [1500.0 + 40 * (i == 2) + 3 * (k // 20 % 2) for k in range(n)] for i in range(1, 5)}
        ch |= {f"C{i}": [1900.0 if i < 5 + switches else preset] * n for i in range(5, 9)}
        for a, b in drops:
            for i, c in enumerate(ch.values()):
                c[a:b] = [preset + (wobble if i == 0 and k % 5 == 0 else 0.0) for k in range(b - a)]
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, 10.0, **ch),
                "RCI2": build_series(0.0, 10.0, OMask=[mask] * n),
                "MODE": [{"TimeUS": 0, "ModeNum": 3}]
                + [{"TimeUS": int(a * 1e5 + 1e5), "ModeNum": 0} for a, _ in drops],
                "ERR": [{"TimeUS": int(t * 1e6), "Subsys": 5, "ECode": 1} for t in err],
            },
            params=params or {},
            vehicle_kind="copter",
        )
        return RCInputCheck().run(log)

    def found(*args, **kwargs):
        return [f for f in run(*args, **kwargs) if f.title == PRESET_TITLE]

    (f,) = found([(100, 130), (200, 250), (300, 340), (500, 1000)])
    assert f.severity == Severity.CRITICAL and f.evidence.time_start_s == 50.0
    assert f.evidence.samples["drops"] == 4 and f.evidence.samples["mode_changes_with_them"] == 4
    assert "did not come back" in f.explanation and "1493 us, for the 50 s" in f.explanation
    assert not found([(100, 130), (200, 250), (300, 340)], mask=0xFF)  # overridden over MAVLink
    (f,) = found([(100, 130), (200, 250), (300, 340)])  # it came back each time
    assert f.severity == Severity.WARN and f.evidence.time_start_s == 10.0
    assert (
        found([(100, 130), (500, 1000)]) == []
    )  # too few to tell from a transmitter that switches by itself
    assert found([(100, 130), (200, 250), (300, 340)], wobble=30.0) == []  # a hand on the stick
    assert found([(100, 130), (200, 250), (300, 340)], switches=1) == []  # the pilot's mode switch
    drops = [(100, 130), (200, 250), (300, 340), (500, 1000)]
    assert not any("frozen" in f.title for f in run(drops))  # one finding for one loss
    # the autopilot sees the loss: throttle preset below the threshold, or its own failsafe record
    assert found(drops, preset=960.0, params={"FS_THR_ENABLE": 1, "FS_THR_VALUE": 975}) == []
    assert found(drops, err=[51.0]) == []


def test_arming_with_the_throttle_stick_up():
    from ardupilot_mcp.checks.rcin import ARM_UP_TITLE

    def found(throttle=1493.0, mode=0, moves=0.0, kind="copter", rate=10.0):
        n = 200
        centre = [1493.0] * 150 + [1493.0 + moves] * 50
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, rate, C1=centre, C2=centre, C3=[throttle] * n, C4=centre),
                "MODE": [{"TimeUS": 0, "ModeNum": mode}],
                "EV": [{"TimeUS": 5_000_000, "Id": 10}, {"TimeUS": 9_000_000, "Id": 11}, {"TimeUS": 12_000_000, "Id": 10}],
            },
            params={"RC3_MIN": 982.0, "RC3_MAX": 2005.0},
            vehicle_kind=kind,
        )  # fmt: skip
        return [f for f in RCInputCheck().run(log) if f.title.startswith(ARM_UP_TITLE)]

    (f,) = found()  # 65833_0: a receiver that sends 1493 us on every stick
    assert (
        f.severity == Severity.CRITICAL and "never move" in f.title and "50% of its travel" in f.explanation
    )
    assert f.evidence.time_start_s == 5.0 and f.evidence.samples["armings"] == 2
    (f,) = found(moves=100.0)  # live sticks, the pilot's own mistake
    assert f.severity == Severity.WARN and "never move" not in f.title
    (f,) = found(rate=25.0)  # 8 s of log do not show that the sticks never move
    assert f.severity == Severity.WARN and "never move" not in f.title
    assert found(throttle=990.0) == [] and found(throttle=1105.0) == []  # 102748_0 armed at 12%
    assert found(mode=2) == [] and found(kind="plane") == []  # AltHold with a sprung throttle stick
    assert found(throttle=0.0) == []


def test_no_receiver_and_a_mode_that_flies_the_sticks():
    from ardupilot_mcp.checks.rcin import NO_INPUT_TITLE, ZERO_TITLE

    def titles(pwm=0.0, mode=16, lean=-30.0, pitch=-28.0, version="ArduCopter V3.5.5", **params):
        zero, asked = [0.0] * 100, [0.0] * 100 + [lean] * 100
        sticks = {f"C{i}": [pwm] * 200 for i in (1, 2, 3, 4)}
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, 10.0, **sticks),
                "ATT": build_series(0.0, 10.0, DesRoll=asked, DesPitch=zero + [pitch] * 100),
                "MODE": [{"TimeUS": 0, "ModeNum": 3}, {"TimeUS": 9_900_000, "ModeNum": mode}],
                "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
            },
            vehicle_kind="copter",
            firmware_version=version,
            params=params,
        )
        return [(f.title, f.severity) for f in RCInputCheck().run(log)]

    assert titles() == [(f"{ZERO_TITLE} (POSHOLD)", Severity.CRITICAL)]  # 33228_0
    assert titles(pitch=31.0, RC2_REVERSED=1.0) == [(f"{ZERO_TITLE} (POSHOLD)", Severity.CRITICAL)]
    assert titles(lean=-3.0) == [(NO_INPUT_TITLE, Severity.INFO)]  # it held its place
    assert titles(pitch=0.0) == [(NO_INPUT_TITLE, Severity.INFO)]  # a lean against the wind
    # From 4.0 on the firmware asks for no lean without a receiver (Mode::get_pilot_desired_lean_angles).
    assert titles(version="ArduCopter V4.6.3") == [(NO_INPUT_TITLE, Severity.INFO)]
    assert titles(mode=4) == [(NO_INPUT_TITLE, Severity.INFO)]  # GUIDED leans for its target
    assert titles(pwm=1500.0) == []


def test_a_drop_from_low_height_counts_too():
    # 79294_2: RTL had lifted it to 2.9 m when the pilot switched to Stabilize with the stick down.
    from ardupilot_mcp.checks.rcin import DROP_TITLE

    def found(height):
        log = make_flight_log(
            {
                "RCIN": build_series(0.0, 10.0, C1=[1500.0] * 200, C2=[1500.0] * 200, C3=[982.0] * 200, C4=[1500.0] * 200),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [height] * 93 + [0.2] * 97),
                "MODE": [{"TimeUS": 0, "ModeNum": 6}, {"TimeUS": 10_000_000, "ModeNum": 0}],
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"RC3_MIN": 982.0, "RC3_MAX": 2006.0},
            vehicle_kind="copter",
        )  # fmt: skip
        return [f.severity for f in RCInputCheck().run(log) if f.title == DROP_TITLE]

    assert found(2.9) == [Severity.CRITICAL]
    assert found(1.5) == []


def test_a_stick_cut_by_dual_rates():
    # Forum log 63452_0: full aileron came to the same value again and again, half of the calibrated travel.
    def run(stop, params=None):
        ail = ([1517.0] * 20 + [1450.0] * 3 + [stop] * 10) * 4
        rest = {"C2": [1514.0] * len(ail), "C3": [1500.0] * len(ail), "C4": [1514.0] * len(ail)}
        log = _log(build_series(0.0, 10.0, C1=ail, **rest))
        log.meta.vehicle_kind = "plane"
        log.params.update(
            {"RC1_MIN": 1094.0, "RC1_TRIM": 1517.0, "RC1_MAX": 1934.0, "LIM_ROLL_CD": 4500.0} | (params or {})
        )
        return [
            f for f in RCInputCheck().run(log) if f.title == "A stick never gives its full calibrated travel"
        ]

    (f,) = run(1307.0)
    assert f.severity is Severity.INFO and "4 times at 1307 us, 50% of the way" in f.explanation
    assert "at most 22 of the 45 degrees" in f.explanation
    assert not run(1094.0)
    assert not run(1307.0, {"RC1_MIN": 1290.0})
