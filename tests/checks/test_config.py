"""Tests for the configuration safety check."""

from __future__ import annotations

from ardupilot_mcp.checks.config import FULL_PARAM_SET, ConfigSafetyCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log


def _run(params, vehicle_kind="copter"):
    log = make_flight_log({}, params=params, vehicle_kind=vehicle_kind)
    return ConfigSafetyCheck().run(log)


def test_empty_params_no_findings():
    assert _run({}) == []


def test_check_always_runs_even_with_no_messages():
    # requires is empty, so the check runs (status RAN) regardless of messages.
    log = make_flight_log({}, params={}, vehicle_kind="copter")
    result = ConfigSafetyCheck().execute(log)
    assert result.status == CheckStatus.RAN
    assert result.findings == []


# -- ARMING_CHECK ------------------------------------------------------------


def test_arming_check_zero_warns():
    findings = _run({"ARMING_CHECK": 0})
    arm = [f for f in findings if "Arming safety checks disabled" in f.title]
    assert len(arm) == 1
    assert arm[0].severity == Severity.WARN
    assert arm[0].evidence.samples["ARMING_CHECK"] == 0


def test_arming_check_one_no_finding():
    findings = _run({"ARMING_CHECK": 1})
    assert not any("Arming" in f.title for f in findings)


def test_arming_check_negative_bitmask_no_finding():
    # -9 is a bitmask (checks enabled), must NOT be flagged.
    findings = _run({"ARMING_CHECK": -9})
    assert findings == []


def test_arming_check_large_bitmask_no_finding():
    findings = _run({"ARMING_CHECK": 6138})
    assert findings == []


# -- BATT_MONITOR ------------------------------------------------------------


def test_batt_monitor_zero_info():
    findings = _run({"BATT_MONITOR": 0})
    batt = [f for f in findings if "battery monitor" in f.title.lower()]
    assert len(batt) == 1
    assert batt[0].severity == Severity.INFO
    assert batt[0].evidence.samples["BATT_MONITOR"] == 0


def test_a_pack_measured_by_a_later_monitor_is_not_unmeasured():
    # Forum log 143530_0: BATT_MONITOR 0, BATT3_MONITOR 9, and BAT holds 13.6 to 16.4 V.
    assert _run({"BATT_MONITOR": 0, "BATT2_MONITOR": 0, "BATT3_MONITOR": 9}) == []


def test_batt_monitor_configured_no_finding():
    findings = _run({"BATT_MONITOR": 4})
    assert findings == []


# -- FS_THR_ENABLE -----------------------------------------------------------


def test_fs_thr_disabled_info_on_copter():
    findings = _run({"FS_THR_ENABLE": 0}, vehicle_kind="copter")
    fs = [f for f in findings if "failsafe disabled" in f.title.lower()]
    assert len(fs) == 1
    assert fs[0].severity == Severity.INFO
    assert fs[0].evidence.samples["FS_THR_ENABLE"] == 0


def test_fs_thr_disabled_skipped_on_rover():
    # FS_THR_ENABLE is copter/plane/heli only; rover must not produce it.
    findings = _run({"FS_THR_ENABLE": 0}, vehicle_kind="rover")
    assert findings == []


def test_fs_thr_disabled_runs_on_unknown_kind():
    # Unknown/None vehicle kind still evaluates (avoid false negatives).
    findings = _run({"FS_THR_ENABLE": 0}, vehicle_kind=None)
    assert any("failsafe disabled" in f.title.lower() for f in findings)


def test_fs_thr_enabled_no_finding():
    findings = _run({"FS_THR_ENABLE": 1}, vehicle_kind="copter")
    assert findings == []


# -- combined / registry -----------------------------------------------------


def test_multiple_risky_params_all_flagged():
    findings = _run({"ARMING_CHECK": 0, "BATT_MONITOR": 0, "FS_THR_ENABLE": 0})
    titles = {f.title for f in findings}
    assert "Arming safety checks disabled" in titles
    assert "No battery monitor configured" in titles
    assert "RC/throttle failsafe disabled" in titles
    sev = {f.title: f.severity for f in findings}
    assert sev["Arming safety checks disabled"] == Severity.WARN
    assert sev["No battery monitor configured"] == Severity.INFO
    assert sev["RC/throttle failsafe disabled"] == Severity.INFO


def test_clean_config_no_findings():
    findings = _run({"ARMING_CHECK": 1, "BATT_MONITOR": 4, "FS_THR_ENABLE": 1})
    assert findings == []


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("config") is not None


def test_arm_disarm_switch_on_a_stick_channel():
    # Forum log 144992_0: RC4_OPTION=153 (ArmDisarm) on the yaw stick disarmed a QuadPlane in flight.
    from ardupilot_mcp.checks.config import ConfigSafetyCheck

    log = make_flight_log({}, params={"RC4_OPTION": 153, "RCMAP_YAW": 4})
    assert [f.title for f in ConfigSafetyCheck().run(log)] == ["Arm/disarm switch on a stick channel"]
    spare = make_flight_log({}, params={"RC7_OPTION": 153})
    assert ConfigSafetyCheck().run(spare) == []
    remapped = make_flight_log({}, params={"RC7_OPTION": 153, "RCMAP_YAW": 7})
    assert [f.evidence.samples for f in ConfigSafetyCheck().run(remapped)] == [{"channel": 7}]


def test_a_switch_function_on_the_flight_mode_channel():
    def found(kind="copter", msgs=None, **params):
        log = make_flight_log(msgs or {}, params=params, vehicle_kind=kind)
        return [f for f in ConfigSafetyCheck().run(log) if f.title.startswith("Flight mode channel shared")]

    # Forum log 134888_0: mode and arm/disarm on RC7, and the same function on RC5.
    (f,) = found(FLTMODE_CH=7, RC7_OPTION=153, RC5_OPTION=153)
    assert f.severity == Severity.WARN and "153 (ArmDisarm)" in f.title and "RC5_OPTION" in f.explanation
    assert found(FLTMODE_CH=5, RC5_OPTION=9)  # any function, as the firmware's own arming check has it
    assert found("rover", MODE_CH=8, RC8_OPTION=41)
    assert not found(FLTMODE_CH=5, RC7_OPTION=153, RC5_OPTION=0)
    assert not found(FLTMODE_CH=0, RC7_OPTION=153)  # no mode channel
    assert not found(RC5_OPTION=153)  # which channel selects the mode is not in the log

    from tests.helpers import build_series

    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "RCIN": build_series(0.0, 10.0, C7=[1000.0] * 30 + [1500.0] * 30 + [2000.0] * 40),
        "MODE": [{"TimeUS": 0, "ModeNum": 0}],
    }
    modes = {"FLTMODE1": 0, "FLTMODE4": 2, "FLTMODE6": 5}
    (f,) = found(msgs=msgs, FLTMODE_CH=7, RC7_OPTION=153, **modes)
    assert f.evidence.samples["mode_switch_moves"] == 2 and "never changed" in f.explanation
    same = dict.fromkeys(modes, 5)  # every position selects Loiter: the mode has nothing to change to
    assert "never changed" not in found(msgs=msgs, FLTMODE_CH=7, RC7_OPTION=153, **same)[0].explanation
    msgs["MODE"].append({"TimeUS": 3_000_000, "ModeNum": 5})
    assert "never changed" not in found(msgs=msgs, FLTMODE_CH=7, RC7_OPTION=153, **modes)[0].explanation


def _flap_log(reversed_input: float):
    from tests.helpers import build_series

    n = 100  # 10 s armed, the flap switch at its low end (999 us), flaps fully out
    params = {"RC7_OPTION": 208, "RC7_REVERSED": reversed_input, "RC7_MIN": 1100, "RC7_MAX": 1900}
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "RCIN": build_series(0.0, 10.0, C7=[999.0] * n),
        "AETR": build_series(0.0, 10.0, Flap=[100.0] * n),
    }
    return make_flight_log(msgs, params=params, vehicle_kind="plane")


def test_a_reversed_flap_input_that_put_the_flaps_out_is_a_warning():
    # Benchmark log 141676_0: RC7 reversed, full flap with the switch low, retracted on RC failsafe.
    f = [x for x in ConfigSafetyCheck().run(_flap_log(1)) if "Flap input" in x.title]
    assert [(x.severity, x.evidence.samples["channel"]) for x in f] == [(Severity.WARN, 7)]
    assert not [x for x in ConfigSafetyCheck().run(_flap_log(0)) if "Flap input" in x.title]


def _rc_return_log(clear_s, params=None, rcin=None, fw="ArduCopter V4.5.7"):
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 2_000_000, "Id": 28}]
    arm = [{"TimeUS": 30_000_000, "ArmState": 0, "Method": 2}]  # AUXSWITCH
    err = [
        {"TimeUS": 10_000_000, "Subsys": 5, "ECode": 2},
        {"TimeUS": int(clear_s * 1e6), "Subsys": 5, "ECode": 0},
    ]
    msgs = {"EV": ev, "ARM": arm, "ERR": err}
    if rcin:
        msgs["RCIN"] = rcin
    return make_flight_log(
        msgs, params=params or {"RC9_OPTION": 154}, vehicle_kind="copter", firmware_version=fw
    )


def _rc_return(log):
    return [f for f in ConfigSafetyCheck().run(log) if "RC link returned" in f.title]


def test_a_switch_disarm_right_after_the_rc_link_returned_is_critical():
    (f,) = _rc_return(_rc_return_log(29.8))
    assert f.severity == Severity.CRITICAL
    assert f.evidence.samples["after_clear_s"] == 0.2
    assert "RC9_OPTION ArmDisarm with AirMode" in f.explanation


def test_the_switch_rcin_shows_in_its_disarm_position_is_the_one_named():
    # Benchmark log 135872_0: RC9 (ArmDisarm) went from 1935 to 1055 us as ARM logged the disarm.
    # RC6 is a Disarm switch too but stayed low (Disarm acts on high); option 165 never disarms.
    rcin = [
        {"TimeUS": int(t * 1e6), "C6": 1000.0, "C9": 1935.0 if t < 30.0 else 1055.0}
        for t in (29.6, 29.9, 30.1)
    ]
    params = {"RC6_OPTION": 81, "RC7_OPTION": 165, "RC9_OPTION": 153}
    (f,) = _rc_return(_rc_return_log(29.8, params, rcin))
    assert f.evidence.samples["channel"] == 9
    assert "RC9 at 1055 us" in f.explanation and "RC6" not in f.explanation and "RC7" not in f.explanation


def _rcin_shows_rc7(params, c7, fw="ArduCopter V4.5.7"):
    rcin = [{"TimeUS": int(t * 1e6), "C7": c7} for t in (29.9, 30.1)]
    (f,) = _rc_return(_rc_return_log(29.8, params, rcin, fw))
    return "RCIN shows RC7" in f.explanation


def test_rc_reversed_flips_a_switch_only_when_rc_options_allows_it():
    # RC_Channel::read_3pos_switch honours RCn_REVERSED only with RC_OPTIONS bit 7 (ALLOW_SWITCH_REV).
    base = {"RC7_OPTION": 153, "RC7_REVERSED": 1}
    assert _rcin_shows_rc7({**base, "RC_OPTIONS": 32}, 1100.0)
    assert _rcin_shows_rc7({**base, "RC_OPTIONS": 128}, 1900.0)
    assert not _rcin_shows_rc7({**base, "RC_OPTIONS": 128}, 1100.0)


def test_an_out_of_range_pulse_is_not_a_switch_position():
    # read_3pos_switch ignores pulses at or below 800 us (no signal) and at or above 2200 us.
    assert not _rcin_shows_rc7({"RC7_OPTION": 153}, 0.0)
    assert _rcin_shows_rc7({"RC7_OPTION": 153}, 1000.0)
    # RC_MIN_LIMIT_PWM was 900 us up to 4.2.
    assert _rcin_shows_rc7({"RC7_OPTION": 153}, 850.0)
    assert not _rcin_shows_rc7({"RC7_OPTION": 153}, 850.0, "ArduCopter V4.2.3")


def test_an_emergency_stop_switch_alone_does_not_explain_a_disarm():
    assert _rc_return(_rc_return_log(29.8, {"RC9_OPTION": 165})) == []


def test_a_switch_disarm_long_after_the_link_returned_is_not_tied_to_it():
    assert _rc_return(_rc_return_log(15.0)) == []


def _low_return(*, rally=None, end=5.0, mode=21, kind="plane", **params):
    """60 s at 100 m, then an RTL that comes down to ``end`` m over 40 s."""
    n = 100
    messages = {
        "MODE": [{"TimeUS": 0, "ModeNum": 10}, {"TimeUS": 60_000_000, "ModeNum": mode}],
        "BARO": build_series(
            0.0, 1.0, Alt=[100.0] * 60 + [100.0 + (end - 100.0) * i / 39 for i in range(40)]
        ),
        "GPS": build_series(0.0, 1.0, Lat=[53.0] * n, Lng=[-1.0] * n),
    }
    if rally is not None:
        messages["RALY"] = [
            {
                "TimeUS": 0,
                "Tot": len(rally),
                "Seq": i,
                "Lat": 53.0 + d,
                "Lng": -1.0,
                "Alt": alt,
                "Flags": flags,
            }
            for i, (d, alt, flags) in enumerate(rally)
        ]
    base = {"Q_ENABLE": 1.0, "Q_RTL_ALT": 40.0, "Q_RTL_MODE": 1.0, "RALLY_LIMIT_KM": 5.0}
    log = make_flight_log(messages, params={**base, **params}, vehicle_kind=kind)
    return [f for f in ConfigSafetyCheck().run(log) if f.title.startswith("RTL ")]


def test_an_rtl_to_a_rally_point_on_the_ground_is_reported():
    (f,) = _low_return(rally=[(0.01, 0, 12)])  # Flags 12: frame valid, above home (forum log 136161_0)
    assert f.severity == Severity.WARN and "rally point 0 m above home" in f.title
    assert f.evidence.time_start_s == 60.0
    assert _low_return(rally=[(0.02, 60, 12), (0.01, 0, 12)])  # the nearest one counts
    assert not _low_return(rally=[(0.01, 60, 12), (0.02, 0, 12)])
    assert not _low_return(rally=[(0.01, 0, 4)])  # above sea level: its height over home is not known
    assert not _low_return(rally=[(0.1, 0, 12)])  # 11 km away, past RALLY_LIMIT_KM
    assert not _low_return(rally=[(0.01, 0, 12)], RALLY_INCL_HOME=1.0)  # home may have been nearer
    assert not _low_return(rally=[(0.01, 0, 12)], kind="copter")


def test_a_quadplane_rtl_that_ends_at_a_low_q_rtl_alt_is_reported():
    (f,) = _low_return(mode=11, Q_RTL_MODE=2.0, Q_RTL_ALT=0.0)  # forum log 142285_0
    assert "Q_RTL_ALT, 0 m" in f.title
    assert not _low_return(mode=11, Q_RTL_MODE=0.0, Q_RTL_ALT=0.0)  # a plain RTL circles at RTL_ALTITUDE
    assert not _low_return(Q_ENABLE=0.0, Q_RTL_ALT=0.0)
    assert not _low_return()  # 40 m
    assert not _low_return(Q_RTL_ALT=0.0, end=95.0)  # the pilot took over before it came down


def test_an_airspeed_calibration_that_ran_into_its_limit_is_reported():
    def found(**params):
        base = {"ARSPD_TYPE": 8.0, "ARSPD_AUTOCAL": 1.0, "ARSPD_RATIO": 4.0}  # forum log 101680_0
        log = make_flight_log({}, params={**base, **params}, vehicle_kind="plane")
        return [f for f in ConfigSafetyCheck().run(log) if f.title.startswith("Airspeed sensor calibration")]

    (f,) = found()
    assert f.severity == Severity.WARN and "ARSPD_RATIO 4" in f.title
    assert found(ARSPD_RATIO=1.0)
    assert not found(ARSPD_RATIO=2.6)
    assert not found(ARSPD_AUTOCAL=0.0)  # set by hand
    assert not found(ARSPD_TYPE=0.0)


def test_the_return_altitude_is_named_as_the_firmware_names_it():
    (old,) = _low_return(mode=11, Q_RTL_MODE=2.0, Q_RTL_ALT=0.0, ALT_HOLD_RTL=10000.0)
    assert "ALT_HOLD_RTL" in old.recommendation and "RTL_ALTITUDE" not in old.explanation + old.recommendation


def test_arming_skipchk_is_the_inverse_of_arming_check():
    # 4.7: forum log 144973_0 has -1 (converted from ARMING_CHECK 0), 146712_0 leaves out two checks only.
    for value in (-1, (1 << 21) - 2):
        (f,) = _run({"ARMING_SKIPCHK": value})
        assert "Arming safety checks disabled" in f.title
        assert f.evidence.samples == {"ARMING_SKIPCHK": value} and "ARMING_CHECK" not in f.explanation
    assert _run({"ARMING_SKIPCHK": 0}) == []
    assert _run({"ARMING_SKIPCHK": 1081856}) == []


# -- settings the arming checks refuse -----------------------------------------


def test_one_function_on_two_switches():
    # Forum 144295_0: RC6_OPTION and RC10_OPTION are both ArmDisarm.
    pair = {"RC6_OPTION": 153, "RC10_OPTION": 153, "RC7_OPTION": 9, "RC8_OPTION": 0, "RC9_OPTION": 0}
    (f,) = _run(pair)
    assert f.severity == Severity.INFO and "RC6_OPTION and RC10_OPTION 153 (ArmDisarm)" in f.title
    assert _run({**pair, "RC10_OPTION": 154}) == []
    assert _run({"RC6_OPTION": 300, "RC10_OPTION": 300}) == []  # 123223_0: 4.5 arms with it
    (f,) = _run({"RC6_OPTION": 213, "RC10_OPTION": 213})
    assert "moved last" not in f.explanation and "from one channel" in f.explanation
    # On the flight mode channel the conflict has its own finding, which names the twin.
    assert not any("One switch function" in x.title for x in _run({**pair, "FLTMODE_CH": 6}))


def test_throttle_failsafe_level_at_the_lowest_stick():
    level = {"FS_THR_ENABLE": 1, "FS_THR_VALUE": 975, "RC3_MIN": 982}
    (f,) = _run(level)
    assert (
        f.severity == Severity.INFO
        and "lowering the stick" in f.explanation
        and "at most 10 us above" in f.explanation
    )
    assert "below it" in _run({**level, "RC3_MIN": 960})[0].explanation
    assert "lost link can go unseen" in _run({**level, "FS_THR_VALUE": 905, "RC3_MIN": 1100})[0].explanation
    assert _run({**level, "RC3_MIN": 986}) == []
    assert not any("level" in x.title for x in _run({**level, "FS_THR_ENABLE": 0}))
    assert _run(level, "plane") == []  # THR_FAILSAFE and THR_FS_VALUE there
    assert _run({**level, "RCMAP_THROTTLE": 1, "RC1_MIN": 1100}) == []
    assert _run({**level, "RC3_REVERSED": 1}) == []


def test_quadplane_assistance_left_at_its_default():
    quad = {"Q_ENABLE": 1, "Q_ASSIST_SPEED": 0}
    (f,) = _run(quad, "plane")
    assert f.severity == Severity.INFO and "Q_ASSIST_SPEED is 0" in f.title
    assert _run({**quad, "Q_ASSIST_SPEED": -1}, "plane") == []  # left out on purpose
    assert _run({**quad, "Q_TAILSIT_ENABLE": 1}, "plane") == []
    assert _run({**quad, "Q_FRAME_CLASS": 10}, "plane") == []
    assert _run({"Q_ENABLE": 0, "Q_ASSIST_SPEED": 0}, "plane") == []


FULL = {f"X{i}": 0.0 for i in range(FULL_PARAM_SET)}


def _gimbal(version="ArduCopter V4.6.3", **params):
    log = make_flight_log(
        params=FULL | {"ARMING_CHECK": 1} | params, vehicle_kind="copter", firmware_version=version
    )
    return [(f.severity, f.title) for f in ConfigSafetyCheck().run(log) if "gimbal" in f.title.lower()]


def test_gimbal_port_on_a_firmware_without_gimbal_support():
    [(severity, title)] = _gimbal(SERIAL1_PROTOCOL=7)
    assert severity is Severity.WARN and "built without gimbal support" in title
    assert _gimbal(SERIAL1_PROTOCOL=2) == []
    assert _gimbal(SERIAL1_PROTOCOL=8, MNT1_TYPE=8, MNT2_TYPE=0) == []
    # a log that holds only some of the parameters proves nothing
    short = make_flight_log(params={"SERIAL1_PROTOCOL": 7}, vehicle_kind="copter")
    assert not any("gimbal" in f.title for f in ConfigSafetyCheck().run(short))


def test_gimbal_driver_and_port_that_do_not_meet():
    assert "driver is off" in _gimbal(SERIAL1_PROTOCOL=8, MNT1_TYPE=0)[0][1]
    [(severity, title)] = _gimbal(SERIAL1_PROTOCOL=2, MNT1_TYPE=8)
    assert severity is Severity.INFO and title == "The gimbal driver has no serial port (MNT1_TYPE 8)"
    assert _gimbal(SERIAL1_PROTOCOL=2, MNT1_TYPE=1) == []  # servo
    assert _gimbal(SERIAL1_PROTOCOL=2, NET_P1_PROTOCOL=8, MNT1_TYPE=8) == []  # over the network


def test_gimbal_left_to_a_script_that_left_no_trace():
    assert (
        "cannot leave the gimbal to a script" in _gimbal("ArduCopter V4.3.7", SCR_ENABLE=1, MNT1_TYPE=9)[0][1]
    )
    [(severity, title)] = _gimbal(SCR_ENABLE=1, MNT1_TYPE=9)
    assert severity is Severity.WARN and title.startswith("No gimbal script seems to run")
    assert _gimbal(SCR_ENABLE=1, MNT1_TYPE=9, VIEP_DEBUG=0) == []


def test_script_switch_without_scripting():
    def found(**params):
        log = make_flight_log(params=FULL | params, vehicle_kind="copter")
        return [f.title for f in ConfigSafetyCheck().run(log) if "for a script" in f.title]

    assert found(RC7_OPTION=300, SCR_ENABLE=0) == [
        "A switch is set up for a script, but no script can run (RC7_OPTION 300)"
    ]
    assert found(RC7_OPTION=300, SCR_ENABLE=1) == found(RC7_OPTION=31, SCR_ENABLE=0) == []


def test_stick_channel_calibrated_over_next_to_nothing_is_a_wrong_radio_calibration():
    # Forum log 33064_0: RC2_MIN 1486, RC2_MAX 1487, the receiver sent 1000 to 2000 us.
    def run(low, high, sent=(1000.0, 1500.0, 2000.0)):
        params = {"RC2_MIN": low, "RC2_TRIM": 1500.0, "RC2_MAX": high}
        log = make_flight_log(
            {"RCIN": build_series(0.0, 10.0, C2=list(sent))}, params=params, vehicle_kind="plane"
        )
        return [f for f in ConfigSafetyCheck().run(log) if f.title.startswith("Radio calibration")]

    (f,) = run(1486.0, 1487.0)
    assert f.severity is Severity.WARN and "pitch (RC2)" in f.title and "lies outside" in f.explanation
    assert run(1000.0, 2000.0) == [] and run(1486.0, 1487.0, sent=(1486.0, 1487.0)) == []


def _tailsitter(params=None, stick=1900.0, mode=17, **extra):
    messages = {
        "MODE": [
            {"TimeUS": 0, "Mode": 0, "ModeNum": 0},
            {"TimeUS": 10_000_000, "Mode": mode, "ModeNum": mode},
        ],
        "RCIN": build_series(0.0, 10.0, C3=[1000.0] * 150 + [stick] * 150),
    }
    params = {"Q_ENABLE": 1, "Q_ASSIST_SPEED": -1, "ARMING_REQUIRE": 0, **(params or {})}
    log = make_flight_log(messages | extra, params=params, vehicle_kind="plane")
    return [f for f in ConfigSafetyCheck().run(log) if "never armed" in f.title]


def test_a_quadplane_that_leaves_out_arming_never_switches_its_lift_motors_on():
    # Forum log 23293_0: no throttle in QSTABILIZE and QHOVER.
    (f,) = _tailsitter()
    assert f.severity == Severity.WARN and "t=15.0s" in f.explanation
    assert f.evidence.time_start_s == 0.0  # off from the start
    assert _tailsitter({"ARMING_REQUIRE": 1}) == []
    assert _tailsitter({"Q_ENABLE": 0}) == []
    assert _tailsitter(stick=1100.0) == []  # nobody asked for throttle
    assert _tailsitter(mode=5) == []  # FBWA: the forward motor needs no arming
    assert _tailsitter(ARM=[{"TimeUS": 5_000_000, "ArmState": 1}]) == []  # armed all the same
    assert _tailsitter(QTUN=build_series(0.0, 10.0, ThO=[0.3] * 10)) == []  # the lift motors ran


def test_the_mode_channel_advice_does_not_promise_a_check_the_log_disproves():
    # Forum log 143560_1: 4.6.3 armed with the conflict and with every arming check on.
    def advice(fw="ArduCopter V4.6.3", **arm):
        record = {"TimeUS": 0, "ArmState": 1, "ArmChecks": 1, "Forced": 0} | arm
        log = make_flight_log(
            {"ARM": [record]}, params={"FLTMODE_CH": 5, "RC5_OPTION": 153}, firmware_version=fw
        )
        return next(
            f for f in ConfigSafetyCheck().run(log) if "Flight mode channel" in f.title
        ).recommendation

    assert "do not count on that check" in advice()
    assert "do not count on that check" in advice("ArduCopter V4.7.2", ArmChecks=0x1FFFFE)  # bit 0 is gone
    assert all(
        "from 4.1 the firmware refuses" in a
        for a in (advice(ArmChecks=0), advice(Forced=1), advice("ArduCopter V4.0.7"))
    )
