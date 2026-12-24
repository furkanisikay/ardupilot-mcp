"""Tests for the battery & power check."""

from __future__ import annotations

from ardupilot_mcp.checks.integrity import IntegrityCheck
from ardupilot_mcp.checks.motors import no_lift_finding
from ardupilot_mcp.checks.power import RISING_VOLTAGE_TITLE, SERVO_RAIL_TITLE, PowerCheck
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.profile import build_profile
from tests.helpers import build_series, interleave_instances, make_flight_log


def _log(bat_records, *, params=None):
    return make_flight_log({"BAT": bat_records}, params=params)


def test_skipped_when_no_bat():
    log = make_flight_log({})
    result = PowerCheck().execute(log)
    assert result.status == CheckStatus.SKIPPED
    assert "BAT" in (result.skipped_reason or "")


def test_clean_flight_no_findings():
    # Flat, healthy voltage well above any threshold; modest steady current.
    recs = build_series(
        0.0,
        10.0,
        Volt=[16.0] * 50,
        Curr=[8.0] * 50,
    )
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2}
    findings = PowerCheck().run(_log(recs, params=params))
    assert findings == []


def test_a_voltage_scaled_up_from_noise_is_not_judged():
    # Forum log 106024_0: BATT_VOLT_MULT 9671, 20 V at rest and 35 V in flight: noise on an open pin.
    recs = build_series(0.0, 10.0, Volt=[20.0] * 100 + [35.0] * 100 + [20.0] * 100, Curr=[0.1] * 300)
    params = {"BATT_MONITOR": 4.0, "BATT_VOLT_MULT": 9671.0, "BATT_CRT_VOLT": 30.0}
    (f,) = PowerCheck().run(_log(recs, params=params))
    assert f.severity is Severity.WARN and "9671" in f.explanation and "BATT_VOLT_PIN" in f.recommendation
    # The largest real one (108252_0), and a monitor that does not use the scale, are judged as before.
    for other in ({"BATT_VOLT_MULT": 138.5}, {"BATT_MONITOR": 8.0}):
        titles = [f.title for f in PowerCheck().run(_log(recs, params={**params, **other}))]
        assert "Battery reached critical voltage" in titles


def test_critical_below_crt_volt():
    # Voltage sags below the configured critical threshold -> CRITICAL.
    volt = [16.0] * 30 + [13.0] * 20  # ends at 13.0, below BATT_CRT_VOLT=13.2
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[10.0] * 50)
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2}
    findings = PowerCheck().run(_log(recs, params=params))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "critical" in f.title.lower()]
    assert crit, "expected a critical voltage finding"
    assert crit[0].evidence.samples["min_volt"] <= crit[0].evidence.samples["crit_volt"]
    assert crit[0].evidence.samples["min_volt"] == 13.0


def test_an_unset_critical_voltage_is_given_for_the_cell_count():
    # Forum log 103338_0: the failsafe voltages were never set for the pack.
    def advice(**params):
        recs = build_series(0.0, 10.0, Volt=[16.4] * 30 + [12.6] * 200, Curr=[10.0] * 230)
        found = PowerCheck().run(_log(recs, params=params))
        return next(f.recommendation for f in found if f.title == "Battery reached critical voltage")

    assert "BATT_LOW_VOLT and BATT_CRT_VOLT to about 14.0 and 13.2 V (4 cells)" in advice()
    assert "BATT_CRT_VOLT" not in advice(BATT_LOW_VOLT=14.0, BATT_CRT_VOLT=13.2)
    # Forum log 25581_0, Copter 3.5: the older name, with one level.
    old = advice(FS_BATT_VOLTAGE=10.5)
    assert "FS_BATT_VOLTAGE to about 14.0 V (4 cells)" in old and "BATT_LOW_VOLT" not in old
    assert (
        "FS_BATT_ENABLE to 1" in advice(FS_BATT_VOLTAGE=10.5, FS_BATT_ENABLE=0)
        and "FS_BATT_ENABLE" not in old
    )


def test_warn_below_low_volt_only():
    # Below low but above critical -> WARN, not CRITICAL.
    volt = [16.0] * 30 + [13.8] * 20  # min 13.8: <= LOW (14.0), > CRT (13.2)
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[10.0] * 50)
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2}
    findings = PowerCheck().run(_log(recs, params=params))
    low = [f for f in findings if "low-voltage" in f.title.lower()]
    assert low, "expected a low-voltage warning"
    assert low[0].severity == Severity.WARN
    assert low[0].evidence.samples["min_volt"] == 13.8
    assert not any(f.severity == Severity.CRITICAL for f in findings)


def test_sag_compensated_failsafe_judges_the_resting_voltage():
    # Forum 144337_0: BATT_FS_VOLTSRC 1, raw voltage under BATT_LOW_VOLT for most of the flight at
    # 200-300 A while the resting voltage, which the failsafe uses, never went below it.
    volt = [16.0] * 30 + [13.8] * 120
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2}
    recs = build_series(0.0, 10.0, Volt=volt, VoltR=[15.2] * 150, Curr=[80.0] * 150)
    assert [f for f in PowerCheck().run(_log(recs, params=params)) if "low-voltage" in f.title]
    sag = {**params, "BATT_FS_VOLTSRC": 1}
    assert not [f for f in PowerCheck().run(_log(recs, params=sag)) if "low-voltage" in f.title]
    rested = build_series(0.0, 10.0, Volt=volt, VoltR=[16.0] * 30 + [13.9] * 120, Curr=[80.0] * 150)
    (f,) = [f for f in PowerCheck().run(_log(rested, params=sag)) if "low-voltage" in f.title]
    assert (
        f.explanation.startswith("The resting voltage the failsafe judges")
        and f.evidence.samples["min_volt"] == 13.9
    )


def test_derives_thresholds_from_cells_without_params():
    # No BATT_*_VOLT params: thresholds are derived from the estimated cell count.
    # A 4S pack (peak ~16.6 V) dropping to 12.0 V is below 4*3.3 = 13.2 V critical.
    volt = [16.6] * 30 + [12.0] * 20
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[5.0] * 50)
    findings = PowerCheck().run(_log(recs))  # no params
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "critical voltage" in f.title.lower()]
    assert crit, "expected a cell-derived critical-voltage finding"
    assert "derived" in crit[0].explanation.lower()


def test_no_finding_when_voltage_healthy_without_params():
    # Healthy 4S voltage, no params -> derived thresholds not breached -> no finding.
    recs = build_series(0.0, 10.0, Volt=[15.5] * 50, Curr=[5.0] * 50)
    findings = PowerCheck().run(_log(recs))
    assert not any(f.severity == Severity.CRITICAL for f in findings)


def test_sudden_drop_warn():
    # A fast -3V step that STAYS down (real brown-out, not a 1-sample glitch) -> WARN.
    volt = [16.0] * 25 + [13.0] * 25  # fast 3 V drop, sustained
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[8.0] * 50)
    # High thresholds so the dip does not also trip the min-voltage rule.
    params = {"BATT_LOW_VOLT": 10.0, "BATT_CRT_VOLT": 9.0}
    findings = PowerCheck().run(_log(recs, params=params))
    drop = [f for f in findings if "sudden" in f.title.lower()]
    assert drop, "expected a sudden voltage drop finding"
    assert drop[0].severity == Severity.WARN
    assert drop[0].evidence.samples["drop_volt"] >= 2.0
    assert drop[0].evidence.samples["drop_volt"] == 3.0


def test_a_critical_level_set_above_a_healthy_cell_is_a_warning():
    # Forum log 144295: 15.2 V on a 4S pack that never went under 3.6 V per cell.
    volts = [15.9] * 100 + [14.5] * 200
    for crt, full, severity in (
        (15.2, 16.8, Severity.WARN),
        (15.2, 21.0, Severity.CRITICAL),  # a 5S pack that was empty all along
        (13.2, 16.8, None),
    ):
        log = make_flight_log(
            {"BAT": build_series(0.0, 10.0, Volt=volts)},
            params={"BATT_CRT_VOLT": crt, "MOT_BAT_VOLT_MAX": full},
        )
        f = [x for x in PowerCheck().run(log) if x.title == "Battery reached critical voltage"]
        assert [x.severity for x in f] == ([severity] if severity else [])

    deep = make_flight_log(
        {"BAT": build_series(0.0, 10.0, Volt=[*volts, *([15.4] * 50), *([12.0] * 200)])},
        params={"BATT_CRT_VOLT": 15.2, "MOT_BAT_VOLT_MAX": 16.8},
    )
    f = [x for x in PowerCheck().run(deep) if x.title == "Battery reached critical voltage"]
    assert [x.severity for x in f] == [Severity.CRITICAL]  # it emptied later in the flight


def test_sudden_drop_critical():
    # A -5V fast collapse that stays down -> CRITICAL sudden-drop finding.
    volt = [16.0] * 25 + [11.0] * 25  # 5 V fast collapse, sustained
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[8.0] * 50)
    params = {"BATT_LOW_VOLT": 8.0, "BATT_CRT_VOLT": 7.0}
    findings = PowerCheck().run(_log(recs, params=params))
    drop = [f for f in findings if "sudden" in f.title.lower()]
    assert drop, "expected a sudden voltage drop finding"
    assert drop[0].severity == Severity.CRITICAL
    assert drop[0].evidence.samples["drop_volt"] == 5.0


def test_slow_decline_is_not_a_sudden_drop():
    # Gradual discharge over many samples: no single fast step -> no drop finding.
    volt = [16.0 - 0.1 * i for i in range(50)]  # 16.0 down to ~11.1, 0.1V/step
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[8.0] * 50)
    params = {"BATT_LOW_VOLT": 9.0, "BATT_CRT_VOLT": 8.0}
    findings = PowerCheck().run(_log(recs, params=params))
    assert not any("sudden" in f.title.lower() for f in findings)


def test_sag_is_the_fall_when_the_load_comes_on():
    # Forum log 25282_0: 12.7 V at rest and 9 V at 37 A.
    params = {"BATT_LOW_VOLT": 10.0, "BATT_CRT_VOLT": 9.0}
    recs = build_series(0.0, 10.0, Volt=[16.0] * 25 + [14.5] * 25, Curr=[2.0] * 25 + [32.0] * 25)
    (sag,) = [f for f in PowerCheck().run(_log(recs, params=params)) if "sag" in f.title.lower()]
    assert sag.severity == Severity.INFO
    assert sag.evidence.samples["sag_volt"] == 1.5 and sag.evidence.samples["resistance_ohm"] == 0.05
    assert "from 16.00 to 14.50 V" in sag.explanation and "from 2 to 32 A" in sag.explanation


def test_a_volt_on_twelve_cells_is_no_sag():
    recs = build_series(0.0, 10.0, Volt=[50.0] * 25 + [48.5] * 25, Curr=[2.0] * 25 + [32.0] * 25)
    assert not [f for f in PowerCheck().run(_log(recs)) if "sag" in f.title.lower()]


def test_a_pack_that_empties_under_a_steady_load_does_not_sag():
    # Forum log 115546_0: 40 A all flight while the pack goes from 23.9 to 22.5 V.
    recs = build_series(0.0, 10.0, Volt=[23.9 - 0.002 * k for k in range(900)], Curr=[40.0] * 900)
    assert not [f for f in PowerCheck().run(_log(recs)) if "sag" in f.title.lower()]


def test_no_sag_when_current_low():
    # Same voltage spread but low current -> no sag finding.
    volt = [16.0] * 25 + [13.5] * 25
    curr = [5.0] * 50  # below HIGH_CURRENT_A
    recs = build_series(0.0, 10.0, Volt=volt, Curr=curr)
    params = {"BATT_LOW_VOLT": 10.0, "BATT_CRT_VOLT": 9.0}
    findings = PowerCheck().run(_log(recs, params=params))
    assert not any("sag" in f.title.lower() for f in findings)


def test_single_sample_glitch_ignored():
    # A 1-sample -4V dip that immediately recovers is sensor noise, not a brown-out.
    volt = [16.0] * 25 + [12.0] + [16.0] * 24
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[8.0] * 50)
    params = {"BATT_LOW_VOLT": 8.0, "BATT_CRT_VOLT": 7.0}
    findings = PowerCheck().run(_log(recs, params=params))
    assert not any("sudden" in f.title.lower() for f in findings)


def test_implausible_voltage_scale_skipped():
    # Some logs have no real battery monitor / an odd scale (e.g. raw ~2400).
    recs = build_series(0.0, 10.0, Volt=[2447.0] * 30 + [2407.0] * 20, Curr=[0.0] * 50)
    assert PowerCheck().run(_log(recs)) == []


def test_works_on_older_curr_message():
    # Copter 3.x logs the battery as CURR (same Volt/Curr fields), not BAT.
    volt = [16.0] * 30 + [13.0] * 20
    recs = build_series(0.0, 10.0, Volt=volt, Curr=[10.0] * 50)
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2}
    log = make_flight_log({"CURR": recs}, params=params)
    # It must run (not skip) and find the critical voltage from CURR.
    result = PowerCheck().execute(log)
    assert result.status == CheckStatus.RAN
    crit = [f for f in result.findings if f.severity == Severity.CRITICAL]
    assert crit and crit[0].evidence.message_types == ["CURR"]


def test_skipped_when_no_power_message():
    result = PowerCheck().execute(make_flight_log({"ATT": build_series(0.0, 10.0, Roll=[0.0] * 10)}))
    assert result.status == CheckStatus.SKIPPED


def test_board_voltage_only_still_runs():
    # Only board-voltage POWR present (Vcc), no BAT/CURR -> the Vcc check runs; stable 5 V is clean.
    log = make_flight_log({"POWR": build_series(0.0, 10.0, Vcc=[5.0] * 10)})
    result = PowerCheck().execute(log)
    assert result.status == CheckStatus.RAN
    assert result.findings == []


def _armed(extra: dict) -> dict:
    return {"EV": [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 9_000_000, "Id": 11}], **extra}


def test_vcc_below_minimum_while_armed_is_a_warning():
    # LogAnalyzer's FAIL level, reported as WARN like the PM long-loop check.
    vcc = [5.05] * 40 + [4.3] * 5 + [5.05] * 55
    log = make_flight_log(_armed({"POWR": build_series(0.0, 10.0, Vcc=vcc)}))
    f = [x for x in PowerCheck().run(log) if "Vcc" in x.title]
    assert f and f[0].severity == Severity.WARN
    assert f[0].title == "Flight-controller board voltage (Vcc) below 4.6 V"
    assert f[0].evidence.samples["min_vcc"] == 4.3


def test_vcc_brownout_before_arming_is_ignored():
    vcc = [4.3] * 5 + [5.05] * 95  # USB/bench sag before arming at t=1 s
    log = make_flight_log(_armed({"POWR": build_series(0.0, 10.0, Vcc=vcc)}))
    assert [x for x in PowerCheck().run(log) if "Vcc" in x.title] == []


def test_a_board_voltage_that_never_moves_is_no_measurement():
    # Forum log 71963_0: 3.295-3.297 V through 23 minutes of flight.
    def vcc(values):
        log = make_flight_log(_armed({"POWR": build_series(0.0, 50.0, Vcc=values)}))
        return [f.title for f in PowerCheck().run(log) if "Vcc" in f.title]

    assert vcc([3.295 + 0.001 * (i % 3) for i in range(500)]) == []
    assert vcc([4.30 + 0.02 * (i % 3) for i in range(500)]) == [
        "Flight-controller board voltage (Vcc) below 4.6 V"
    ]


def test_vcc_ripple_is_warn():
    vcc = [5.0, 5.35] * 50
    log = make_flight_log(_armed({"POWR": build_series(0.0, 10.0, Vcc=vcc)}))
    f = [x for x in PowerCheck().run(log) if "Vcc" in x.title]
    assert f and f[0].severity == Severity.WARN


def test_second_battery_uses_its_own_thresholds():
    from tests.helpers import interleave_instances

    n = 60
    main = build_series(0.0, 10.0, Volt=[16.4 - 0.01 * i for i in range(n)], Curr=[10.0] * n)
    payload = build_series(0.0, 10.0, Volt=[7.4] * n, Curr=[0.5] * n)
    bat = interleave_instances("Inst", {0: main, 1: payload})
    log = make_flight_log({"BAT": bat}, params={"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2})
    assert PowerCheck().run(log) == []  # 7.4 V is healthy for the 2S payload pack
    log = make_flight_log({"BAT": bat}, params={"BATT2_LOW_VOLT": 7.6})
    f = PowerCheck().run(log)
    assert [x.title for x in f] == ["Battery reached low-voltage threshold (battery 2)"]


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("power") is not None


def test_low_voltage_window_starts_at_the_first_crossing():
    # The failsafe timer counts from the first sample at the threshold, not the minimum.
    from ardupilot_mcp.checks.power import PowerCheck

    volts = [12.0] * 10 + [10.9] * 10 + [10.5] * 10
    log = make_flight_log(
        {"BAT": build_series(0.0, 1.0, Volt=volts, Curr=[5.0] * 30)}, params={"BATT_LOW_VOLT": 11.0}
    )
    [f] = [x for x in PowerCheck().run(log) if x.title == "Battery reached low-voltage threshold"]
    assert f.evidence.time_start_s == 10.0 and f.evidence.time_end_s == 20.0


def test_a_low_supply_is_over_once_the_voltage_is_back_and_a_later_dip_does_not_stretch_it():
    from ardupilot_mcp.checks.power import PowerCheck

    def end(gap):
        volts = [15.6] * 100 + [11.4] * 12 + [15.6] * gap + [13.1] * 2 + [15.6] * 20
        bat = build_series(0.0, 1.0, Volt=volts, Curr=[5.0] * len(volts))
        log = make_flight_log(
            {"BAT": bat, "EV": [{"TimeUS": 0, "Id": 10}]},
            params={"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2},
        )
        [f] = [x for x in PowerCheck().run(log) if x.title == "Battery reached critical voltage"]
        return f.evidence.time_end_s

    assert end(480) == 111.0  # not 593
    assert end(4) == 117.0  # still the same low stretch


def test_a_momentary_sag_does_not_start_the_low_voltage_window():
    # A dip under load at takeoff, recovery, then a sustained fall (BATT_LOW_TIMER 10 s).
    volts = [12.0] * 5 + [10.8] + [12.0] * 10 + [10.9] * 15
    log = make_flight_log(
        {"BAT": build_series(0.0, 1.0, Volt=volts, Curr=[5.0] * len(volts))}, params={"BATT_LOW_VOLT": 11.0}
    )
    [f] = [x for x in PowerCheck().run(log) if x.title == "Battery reached low-voltage threshold"]
    assert f.evidence.time_start_s == 16.0


def test_a_persistent_drop_is_found_behind_a_larger_glitch():
    volts = [16.0] * 400
    volts[100] = 11.0  # a one-sample glitch that recovers
    volts[250:] = [13.0] * 150  # a 3 V drop that stays
    findings = PowerCheck().run(_log(build_series(0.0, 10.0, Volt=volts, Curr=[10.0] * 400)))
    drop = [f for f in findings if f.title == "Sudden voltage drop"]
    assert len(drop) == 1
    assert drop[0].evidence.samples["drop_volt"] == 3.0
    assert drop[0].evidence.time_start_s == 24.9


def test_zero_volts_before_arming_is_not_a_critical_battery():
    volts = [0.0] * 50 + [16.4] * 500
    log = make_flight_log(
        {
            "BAT": build_series(0.0, 10.0, Volt=volts, Curr=[5.0] * 550),
            "EV": [{"TimeUS": 5_000_000, "Id": 10}, {"TimeUS": 54_000_000, "Id": 11}],
        },
        params={"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0},
    )
    assert PowerCheck().run(log) == []


def test_a_sag_shorter_than_the_failsafe_timer_is_not_a_threshold_finding():
    volts = [16.0] * 300
    volts[100:120] = [12.5] * 20  # 2 s below the 13 V critical level, then recovers
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0, "BATT_LOW_TIMER": 10.0}
    findings = PowerCheck().run(_log(build_series(0.0, 10.0, Volt=volts, Curr=[40.0] * 300), params=params))
    assert not [
        f
        for f in findings
        if "voltage" in f.title and "threshold" in f.title or "critical voltage" in f.title
    ]


def test_a_pack_that_collapses_at_the_end_is_critical_before_the_timer_expires():
    volts = [16.0] * 300 + [12.0] * 30  # 3 s below critical until the log ends
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0, "BATT_LOW_TIMER": 10.0}
    findings = PowerCheck().run(_log(build_series(0.0, 10.0, Volt=volts, Curr=[40.0] * 330), params=params))
    crit = [f for f in findings if f.title == "Battery reached critical voltage"]
    assert len(crit) == 1 and crit[0].evidence.time_start_s == 30.0


def test_a_load_sag_cut_short_by_the_end_of_the_log_is_not_a_low_battery():
    # Forum log 143625: a full 4S pack sags 16.0 -> 13.4 V at 34 A in the last 6 s of a crash
    # log, while the firmware's resting voltage stays at 15.1 V or more.
    volts = [16.0] * 300 + [13.4] * 60
    rest = [16.0] * 300 + [15.2] * 60
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0, "BATT_LOW_TIMER": 8.0}

    def _threshold_findings(findings):
        return [f for f in findings if f.title.startswith("Battery reached")]

    bat = build_series(0.0, 10.0, Volt=volts, VoltR=rest, Curr=[34.0] * 360)
    assert not _threshold_findings(PowerCheck().run(_log(bat, params=params)))
    # A pack whose resting voltage fell too gave out before the timer expired.
    bat = build_series(0.0, 10.0, Volt=volts, VoltR=[16.0] * 300 + [13.8] * 60, Curr=[34.0] * 360)
    assert _threshold_findings(PowerCheck().run(_log(bat, params=params)))


def test_a_low_run_does_not_span_a_disarmed_gap():
    # Each flight ends 3 s below BATT_LOW_VOLT; the 3 minutes between them are disarmed.
    volts = [16.0] * 270 + [13.8] * 30 + [13.8] * 1800 + [13.8] * 30 + [16.0] * 270
    log = make_flight_log(
        {
            "BAT": build_series(0.0, 10.0, Volt=volts, Curr=[20.0] * len(volts)),
            "EV": [
                {"TimeUS": 0, "Id": 10},
                {"TimeUS": 30_000_000, "Id": 11},
                {"TimeUS": 210_000_000, "Id": 10},
                {"TimeUS": 240_000_000, "Id": 11},
            ],
        },
        params={"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 12.0, "BATT_LOW_TIMER": 10.0},
    )
    findings = PowerCheck().run(log)
    # The first flight's run reaches the end of its armed period and counts; the
    # second flight's ends above the threshold and must not join the first one.
    low = [f for f in findings if f.title == "Battery reached low-voltage threshold"]
    assert len(low) == 1 and low[0].evidence.time_start_s == 27.0


def test_the_last_sample_of_a_crash_spike_is_not_a_critical_battery():
    volts = [16.0] * 300 + [12.0]  # one sample below critical as the log ends
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0, "BATT_LOW_TIMER": 10.0}
    findings = PowerCheck().run(_log(build_series(0.0, 10.0, Volt=volts, Curr=[40.0] * 301), params=params))
    assert not [f for f in findings if f.title == "Battery reached critical voltage"]


def test_a_zero_low_timer_still_requires_the_default_hold():
    volts = [16.0] * 300
    volts[100:120] = [12.5] * 20  # 2 s below critical
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0, "BATT_LOW_TIMER": 0.0}
    findings = PowerCheck().run(_log(build_series(0.0, 10.0, Volt=volts, Curr=[40.0] * 300), params=params))
    assert not [f for f in findings if f.title == "Battery reached critical voltage"]


def test_the_end_of_a_voltage_spike_is_not_a_sudden_drop():
    # Forum log 137474_0: two samples of 111.6 V on a 43 V pack.
    volt = [43.1] * 25 + [111.6] * 2 + [42.9] * 25
    findings = PowerCheck().run(_log(build_series(0.0, 10.0, Volt=volt, Curr=[50.0] * 52)))
    assert not [f for f in findings if "Sudden" in f.title]


def test_without_a_current_sensor_a_drop_as_the_motors_load_up_is_not_a_sudden_drop():
    # Forum log 107723_3: a QuadPlane's VTOL takeoff, 33.1 -> 30.4 V on 8 cells, no current sensor.
    bat = build_series(0.0, 10.0, Volt=[33.1] * 25 + [30.4] * 25)

    def drops(tho):
        msgs = {"BAT": bat, "QTUN": build_series(0.0, 10.0, ThO=tho)}
        return [
            f for f in PowerCheck().run(make_flight_log(msgs, vehicle_kind="plane")) if "Sudden" in f.title
        ]

    assert drops([0.0] * 22 + [0.6] * 28) == []
    assert drops([0.6] * 50)


def test_sag_under_a_current_spike_is_not_a_sudden_drop():
    # 12S pack: current jumps 10 -> 120 A and the terminal voltage sags 49 -> 45.7 V for the
    # rest of the climb. The firmware's resting voltage (BAT.VoltR = Volt + Curr x Res) stays
    # flat, as on a real 50 kg copter log (0.03 ohm); that is load, not a loose connector.
    volt = [49.0] * 25 + [45.7] * 25
    curr = [10.0] * 25 + [120.0] * 25
    rest = [49.3] * 25 + [49.3] * 25
    recs = build_series(0.0, 10.0, Volt=volt, VoltR=rest, Curr=curr, Res=[0.03] * 50)
    findings = PowerCheck().run(_log(recs, params={"BATT_LOW_VOLT": 40.0, "BATT_CRT_VOLT": 38.0}))
    assert not [f for f in findings if "sudden" in f.title.lower()]


def test_resting_voltage_collapse_is_still_a_sudden_drop():
    # Current falls to zero and the resting voltage collapses: a disconnect, not load.
    volt = [15.4] * 25 + [10.1] * 25
    rest = [16.7] * 25 + [10.1] * 25
    curr = [31.5] * 25 + [0.6] * 25
    recs = build_series(0.0, 10.0, Volt=volt, VoltR=rest, Curr=curr, Res=[0.04] * 50)
    findings = PowerCheck().run(_log(recs, params={"BATT_LOW_VOLT": 9.0, "BATT_CRT_VOLT": 8.0}))
    drop = [f for f in findings if "sudden" in f.title.lower()]
    assert drop and drop[0].severity == Severity.CRITICAL
    assert drop[0].evidence.samples["load_compensated"] == 1.0


def _flown(volt, curr, *, kind="copter", params=None):
    recs = build_series(0.0, 10.0, Volt=volt, Curr=curr)
    p = {"BATT_MONITOR": 4, **(params or {})}
    return make_flight_log({"BAT": recs, "EV": [{"TimeUS": 0, "Id": 10}]}, params=p, vehicle_kind=kind)


def test_monitor_reading_no_current_in_flight():
    # The 141734 / 144203 benchmark logs: a hovering copter with BAT.Curr at 0.0-0.1 A.
    findings = PowerCheck().run(_flown([16.0] * 300, [0.05] * 300))
    assert [(f.title, f.severity) for f in findings] == [
        ("Battery monitor reads no current in flight", Severity.WARN)
    ]
    assert findings[0].evidence.samples == {"max_curr": 0.05}


def test_no_current_on_the_ground_says_nothing_of_the_sensor():
    # Forum log 18121_0 idled for 20 s and never left the ground.
    for top, found in ((0.3, 0), (5.0, 1)):
        log = _flown([16.0] * 300, [0.05] * 300)
        baro = build_series(0.0, 10.0, Alt=[0.0] * 50 + [top] * 250)
        log = make_flight_log(
            {"BAT": log.get("BAT"), "EV": log.get("EV"), "BARO": baro},
            params=log.params,
            vehicle_kind="copter",
        )
        assert len(PowerCheck().run(log)) == found


def test_monitor_reading_no_voltage_in_flight():
    # The 142576 forum log: BATT_MONITOR=4 reading 0.11 V while the copter flew.
    findings = PowerCheck().run(_flown([0.11] * 300, [0.02] * 300))
    assert [f.title for f in findings] == ["Battery monitor reads no pack voltage in flight"]


def test_dead_monitor_needs_a_flying_copter_and_a_measuring_monitor():
    low = ([16.0] * 300, [0.05] * 300)
    assert PowerCheck().run(_flown(*low, kind="plane")) == []  # a plane glides with the motor off
    assert PowerCheck().run(_flown(*low, params={"BATT_MONITOR": 3})) == []  # voltage-only monitor
    assert PowerCheck().run(_flown(*low, params={"BATT_MONITOR": 11})) == []  # fuel flow
    short = ([16.0] * 80, [0.05] * 80)  # 8 s of flight
    assert PowerCheck().run(_flown(*short)) == []
    assert PowerCheck().run(_flown([16.0] * 300, [0.05] * 299 + [6.0])) == []


def test_an_unstable_rail_is_dated_at_its_dip():
    # Forum log 110081_0: the dip came near the end, so it is not the first thing that happened.
    vcc = [5.2] * 80 + [4.85] * 3 + [5.2] * 17
    (f,) = [
        x
        for x in PowerCheck().run(make_flight_log(_armed({"POWR": build_series(0.0, 10.0, Vcc=vcc)})))
        if "unstable" in x.title
    ]
    assert (f.evidence.time_start_s, f.evidence.time_end_s) == (8.0, 8.2)
    # 42576_0: a rail that moved again later was not over at its first dip.
    vcc[50] = 4.7
    (f,) = PowerCheck().run(make_flight_log(_armed({"POWR": build_series(0.0, 10.0, Vcc=vcc)})))
    assert (f.evidence.time_start_s, f.evidence.time_end_s) == (5.0, 8.2)


def test_low_vcc_then_the_log_stops_armed_is_a_brownout():
    # The 144427_0 benchmark log: Vcc around 4.6 V, under it most of the flight, dipping to
    # 4.42 V, then logging ends in flight.
    vcc = [4.58, 4.62] * 30 + [4.42] * 5 + [4.6] * 35
    log = make_flight_log({"POWR": build_series(0.0, 10.0, Vcc=vcc), "EV": [{"TimeUS": 0, "Id": 10}]})
    f = [x for x in PowerCheck().run(log) if "Vcc" in x.title]
    assert [(x.title, x.severity) for x in f] == [
        ("Flight-controller board voltage (Vcc) low, then the log stopped in flight", Severity.CRITICAL)
    ]
    assert f[0].evidence.samples["low_share"] == 0.35
    # Forum log 114819_0: it tumbled first, so the log ended in the impact.
    level = [0.0] * 100
    att = build_series(0.0, 10.0, DesRoll=level, Roll=[0.0] * 90 + [90.0] * 10, DesPitch=level, Pitch=level)
    tumbled = make_flight_log({"POWR": log.get("POWR"), "EV": log.get("EV"), "ATT": att})
    assert [x.severity for x in PowerCheck().run(tumbled) if "Vcc" in x.title] == [Severity.WARN]


def test_a_log_that_ends_armed_after_the_landing_did_not_brown_out_in_flight():
    # Forum log 101680_0: landed, then unplugged 79 s later without a disarm.
    def vcc_severity(flying_s, jolt=0.0):
        acc = [-9.8] * 1000
        acc[int(flying_s * 10) - 10] -= jolt
        messages = {
            "POWR": build_series(0.0, 10.0, Vcc=[4.5, 4.45] * 500),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 10.0, isFlying=[float(i < flying_s * 10) for i in range(1000)]),
            "IMU": build_series(0.0, 10.0, AccX=[0.0] * 1000, AccY=[0.0] * 1000, AccZ=acc),
        }
        log = make_flight_log(messages, vehicle_kind="plane")
        log.meta.duration_s = 99.9
        (recording,) = [f for f in IntegrityCheck().run(log) if f.title == "Recording ended while armed"]
        (vcc,) = [f for f in PowerCheck().run(log) if "Vcc" in f.title]
        return vcc.severity, recording.severity

    assert vcc_severity(40.0, jolt=18.0) == (Severity.WARN, Severity.INFO)
    assert vcc_severity(100.0) == (Severity.CRITICAL, Severity.WARN)  # still flying
    assert vcc_severity(40.0, jolt=100.0) == (Severity.CRITICAL, Severity.WARN)  # it hit the ground


def test_one_vcc_dip_at_impact_is_not_a_brownout():
    # The 145881_0 forum log: Vcc steady at 4.64 V, one 4.44 V sample as the copter hits the
    # ground, the log ends armed.
    vcc = [4.64] * 99 + [4.44]
    log = make_flight_log({"POWR": build_series(0.0, 10.0, Vcc=vcc), "EV": [{"TimeUS": 0, "Id": 10}]})
    f = [x for x in PowerCheck().run(log) if "Vcc" in x.title]
    assert [(x.title, x.severity) for x in f] == [
        ("Flight-controller board voltage (Vcc) below 4.6 V", Severity.WARN)
    ]


def test_a_resting_voltage_of_zero_without_a_current_sensor_is_not_a_low_battery():
    # 4.1+ logs the raw resting estimate, which stays 0 without a current sensor; the failsafe
    # judges MAX(Volt, VoltR), so a healthy 16 V pack is no failsafe.
    bat = build_series(0.0, 10.0, Volt=[16.0] * 100, VoltR=[0.0] * 100, Curr=[0.0] * 100)
    params = {"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.2, "BATT_FS_VOLTSRC": 1}
    findings = PowerCheck().run(_log(bat, params=params))
    assert not [f for f in findings if f.title.startswith("Battery reached")]


def test_a_current_sensor_that_reads_a_load_before_arming():
    # Forum log 143210_0: 50 A on the bench and in the air.
    def run(idle, monitor=4):
        recs = build_series(0.0, 10.0, Volt=[16.0] * 300, Curr=[idle] * 100 + [30.0] * 200)
        rcou = build_series(0.0, 10.0, C1=[1500.0] * 300)
        msgs = {"BAT": recs, "RCOU": rcou, "EV": [{"TimeUS": 10_000_000, "Id": 10}]}
        log = make_flight_log(msgs, params={"BATT_MONITOR": monitor}, vehicle_kind="copter")
        return [(f.title, f.severity) for f in PowerCheck().run(log)]

    assert run(50.0) == [("Battery monitor reads 50 A while disarmed", Severity.WARN)]
    assert run(1.6) == []
    assert run(50.0, monitor=3) == []  # a voltage-only monitor


def test_a_current_that_the_motors_do_not_move():
    # 94629_7: 3.8 A on the ground and 3.7 A in the air; 95759_1: -9.7 A on the ground and -21 A in the air.
    def run(ground, air, *, second=None, monitor=4, throttle=0.4, **used):
        n = 300
        packs = [
            build_series(0.0, 10.0, Volt=[16.0] * n, Curr=[g] * 60 + [a] * (n - 60))
            for g, a in ((ground, air), *([second] if second else []))
        ]
        msgs = {
            "BAT": interleave_instances("Inst", dict(enumerate(packs))) if second else packs[0],
            "EV": [{"TimeUS": 3_000_000, "Id": 10}, {"TimeUS": 6_000_000, "Id": 28}],
            "CTUN": build_series(0.0, 10.0, ThO=[throttle] * n),
            "ERR": [{"TimeUS": 20_000_000, "Subsys": 6, "ECode": 1}],
        }
        params = {"BATT_MONITOR": monitor, "BATT2_MONITOR": 4, **used}
        log = make_flight_log(msgs, params=params, vehicle_kind="copter")
        return [f for f in diagnose(log).findings if "does not follow" in f.title]

    (f,) = run(3.8, 3.7)
    assert f.severity == Severity.INFO and f.evidence.samples["ground_curr"] == 3.8
    (f,) = run(3.8, 3.7, BATT_LOW_MAH=5000.0)  # a failsafe that counts on it
    assert f.severity == Severity.WARN and "BATT_LOW_MAH cannot work" in f.explanation
    assert run(-9.7, -21.0)
    assert not run(0.05, 1.05)  # 98592_0: far too little, but it follows the motors
    assert not run(3.8, 3.7, monitor=3)  # voltage only
    assert not run(3.8, 3.7, throttle=0.0)  # 145200_2: the motors never ran
    assert not run(3.8, 3.7, second=(0.5, 30.0))  # the other pack carries the motors


def test_a_failsafe_level_too_low_for_the_pack():
    # 56883_0: BATT_LOW_VOLT 10.5 on a 4S pack that hovered below 3 V per cell for 28 s; the failsafe never fired.
    def run(low_v, held_s, **params):
        volt = [16.3] * 150 + [low_v] * int(held_s * 10) + [14.0] * 50
        found = PowerCheck().run(
            _flown(volt, [15.0] * len(volt), params={"BATT_LOW_VOLT": 10.5, "BATT_CRT_VOLT": 0.0, **params})
        )
        return [f for f in found if "too low" in f.title]

    (f,) = run(11.2, 28)
    assert f.severity == Severity.WARN and "3.0 V per cell" in f.title and "10.5 V" in f.explanation
    assert (f.evidence.time_start_s, f.evidence.samples["min_cell_volt"]) == (15.0, 2.8)
    # A sag shorter than BATT_LOW_TIMER, or a pack that stayed healthy: only the setting is wrong.
    for volt, held in ((11.2, 5), (14.0, 28)):
        (f,) = run(volt, held)
        assert f.severity == Severity.INFO and f.evidence.samples["failsafe_cell_volt"] == 2.62
    # Packs with the same mistake share one note.
    pack = build_series(0.0, 10.0, Volt=[16.3] * 100, Curr=[15.0] * 100)
    msgs = {"BAT": interleave_instances("Inst", {0: pack, 1: pack, 2: pack})}
    levels = {"BATT_LOW_VOLT": 10.5, "BATT2_LOW_VOLT": 10.5, "BATT3_LOW_VOLT": 10.5}
    (f,) = [f for f in PowerCheck().run(make_flight_log(msgs, params=levels)) if "too low" in f.title]
    assert f.explanation.endswith("The same goes for battery 2, 3.")
    # A level that fits a Li-ion pack, and one that the critical level makes good.
    assert not run(14.0, 28, BATT_LOW_VOLT=11.4)
    assert not run(14.0, 28, BATT_CRT_VOLT=13.2)


def test_a_failsafe_level_the_pack_never_reached_does_not_mean_an_empty_pack():
    # 100269_0: 12S levels, and a monitor that read 19-32 V and rose in flight.
    def run(peak, low, crt):
        volt = [peak - 7.0] * 150 + [peak] * 150
        params = {"BATT_LOW_VOLT": low, "BATT_CRT_VOLT": crt}
        # The failsafe fires on it, and its CRITICAL is no reason to call the pack empty.
        msgs = {
            "BAT": build_series(0.0, 10.0, Volt=volt, Curr=[20.0] * 300),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "ERR": [{"TimeUS": 10_000_000, "Subsys": 6, "ECode": 1}],
        }
        log = make_flight_log(msgs, params={"BATT_MONITOR": 4, **params}, vehicle_kind="copter")
        return [(f.title, f.severity) for f in diagnose(log).findings if f.title.startswith("Battery ")]

    assert run(32.3, 43.2, 42.0) == [
        ("Battery failsafe voltage is above anything the pack ever read", Severity.WARN)
    ]
    # An empty 12S pack that was flown all the same.
    assert ("Battery reached critical voltage", Severity.CRITICAL) in run(41.0, 43.2, 42.0)


def test_a_sudden_drop_carries_the_lean_error_before_it():
    # 143642_0: the pack gave way on a tumbling copter; a commanded 70 deg lean is no upset, and a current surge no excuse.
    def drop(amps, roll=0.0, demanded=0.0):
        msgs = {
            "BAT": build_series(0.0, 10.0, Volt=[50.0] * 25 + [40.0] * 25, Curr=[13.0] * 25 + [amps] * 25),
            "ATT": build_series(
                0.0,
                10.0,
                Roll=[0.0] * 15 + [roll] * 35,
                DesRoll=[0.0] * 15 + [demanded] * 35,
                Pitch=[0.0] * 50,
                DesPitch=[0.0] * 50,
            ),
        }
        log = make_flight_log(msgs, params={"BATT_LOW_VOLT": 8.0, "BATT_CRT_VOLT": 7.0})
        (f,) = [f for f in PowerCheck().run(log) if f.title == "Sudden voltage drop"]
        assert f.severity == Severity.CRITICAL
        return f.evidence.samples["lean_error_before_deg"]

    assert drop(2.0, roll=110.0) == 110 and drop(2.0, roll=70.0, demanded=70.0) == 0 and drop(73.0) == 0


def test_a_pack_that_gives_way_under_load_does_not_wait_for_the_failsafe_timer():
    # 57299_0: a 3S pack at 4.6 V while it delivered 35 A, for less than BATT_LOW_TIMER.
    def crit(seconds, amps=35.0):
        n = int(seconds * 10)
        volts = [12.0] * 100 + [5.0] * n + [11.5] * 100
        recs = build_series(0.0, 10.0, Volt=volts, Curr=[20.0] * 100 + [amps] * n + [20.0] * 100)
        params = {"BATT_CRT_VOLT": 10.0, "BATT_LOW_TIMER": 10.0}
        return [f for f in PowerCheck().run(_log(recs, params=params)) if "critical voltage" in f.title]

    assert [f.severity for f in crit(3.0)] == [Severity.CRITICAL]
    assert crit(1.0) == [] and crit(3.0, amps=0.0) == []  # a glitch; an unplugged pack


def test_a_pack_that_only_sagged_is_not_near_depletion():
    # Forum log 116493_0: 30.4 V at 93 A in the climb, then 36.5 V for an hour, with no level configured.
    def low(after, **params):
        volts = [37.8] * 20 + [30.5] * 120 + [after] * 600
        log = make_flight_log({"BAT": build_series(0.0, 10.0, Volt=volts)}, params=params)
        (f,) = [f for f in PowerCheck().run(log) if f.title == "Battery reached low-voltage threshold"]
        return f

    assert low(36.5).severity == Severity.INFO and "sag under load" in low(36.5).explanation
    assert low(30.6).severity == Severity.WARN and "warning point" in low(30.6).explanation
    assert low(36.5, BATT_LOW_VOLT=31.0).severity == Severity.WARN  # the owner's own level


def test_a_drained_pack_that_rests_after_the_landing_did_not_only_sag():
    volts = [12.3] * 200 + [10.1] * 100 + [11.2] * 600
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 30_000_000, "Id": 11}]
    log = make_flight_log({"BAT": build_series(0.0, 10.0, Volt=volts), "EV": ev}, vehicle_kind="copter")
    (f,) = [f for f in PowerCheck().run(log) if f.title == "Battery reached low-voltage threshold"]
    assert f.severity == Severity.WARN and "sag under load" not in f.explanation


def _sagged(after_v: float, *, params=None, end_v: float | None = None, climb_v: float = 8.9):
    """3S: 20 s at 12.3 V, a 12 s climb at ``climb_v`` and 25 A, then 40 s of cruise at ``after_v``, the last 15 at ``end_v``."""
    volt = [12.3] * 200 + [climb_v] * 120 + [after_v] * 250 + [end_v or after_v] * 150
    findings = PowerCheck().run(
        _flown(volt, [5.0] * 200 + [25.0] * 120 + [6.0] * 400, kind="plane", params=params)
    )
    return [(f.severity, f.title) for f in findings if "critical voltage" in f.title]


def test_a_sag_the_pack_recovers_from_is_a_warning_when_the_level_is_estimated():
    # 82633_0: 9.3 V for 13 s in the climb, then 3.75 V per cell to the end of the flight 138 s later.
    assert _sagged(11.4) == [(Severity.WARN, "Battery sagged below the critical voltage under load")]


def test_a_pack_that_stays_low_or_a_configured_level_is_still_critical():
    critical = [(Severity.CRITICAL, "Battery reached critical voltage")]
    assert _sagged(10.2) == critical  # 3.4 V per cell: never back above the low level
    assert _sagged(11.4, end_v=9.5) == critical  # it came back once and was empty at the end
    assert _sagged(11.4, params={"BATT_LOW_VOLT": 10.5, "BATT_CRT_VOLT": 9.9}) == critical
    # Forum logs 74176_0 and 145846_0: over 3.0 V per cell the pack still carried the flight, and nobody had set a level.
    assert _sagged(10.2, climb_v=9.4) == [(Severity.WARN, "Battery reached critical voltage")]
    assert _sagged(10.2, climb_v=9.4, params={"BATT_LOW_VOLT": 10.5, "BATT_CRT_VOLT": 9.9}) == critical


def test_the_advice_names_only_the_parameters_this_monitor_has():
    def advice(volt, curr, **params):
        (f,) = PowerCheck().run(_flown([volt] * 300, [curr] * 300, params=params))
        return f.recommendation

    analog = {"BATT_CURR_PIN": 3.0, "BATT_AMP_PERVLT": 40.0, "BATT_AMP_OFFSET": 0.0}
    assert "BATT_CURR_PIN / BATT_AMP_PERVLT / BATT_AMP_OFFSET" in advice(16.0, 0.05, **analog)
    can = advice(16.0, 0.05, BATT_MONITOR=8.0, BATT_CURR_MULT=1.0)  # 146609_0
    assert "and BATT_CURR_MULT, then" in can and "PIN" not in can
    assert "BATT_" not in advice(0.11, 0.02, BATT_MONITOR=7.0)


def _cut(volt, curr, **kw):
    return [
        (f.severity, f.title)
        for f in PowerCheck().run(_flown(volt, curr, **kw))
        if f.severity != Severity.INFO
    ]


def test_voltage_and_current_that_fall_together_are_a_cut_feed():
    # 97012_0: a burnt power switch, 20 V and 37 A to 6 V and nothing.
    title = "Sudden voltage drop: the battery feed was cut"
    volt, curr = [20.0] * 200 + [12.0, 8.0] + [6.0] * 20, [37.0] * 200 + [0.0] * 22
    p = {"BATT_LOW_VOLT": 17.5, "BATT_CRT_VOLT": 17.0}
    assert _cut(volt, curr, params=p) == [
        (Severity.CRITICAL, title)
    ]  # and no "critical voltage" for a pack not measured
    assert _cut(volt, curr, params=p, kind="plane") == [(Severity.CRITICAL, title)]
    # 50267_0: a light craft that hovers on 8.6 A; the finding on "motor 1" 0.2 s later was the same cut.
    assert _cut(volt, [8.6] * 200 + [0.5] + [0.0] * 21, params=p) == [(Severity.CRITICAL, title)]
    both = interleave_instances(
        "Inst",
        {
            0: build_series(0.0, 10.0, Volt=[20.0] * 222, Curr=[37.0] * 222),
            1: build_series(0.0, 10.0, Volt=volt, Curr=curr),
        },
    )
    log = make_flight_log({"BAT": both, "EV": [{"TimeUS": 0, "Id": 10}]}, params=p | {"BATT2_CRT_VOLT": 17.0})
    assert [f.title for f in PowerCheck().run(log) if "feed was cut" in f.title] == [title + " (battery 2)"]


def test_a_current_limiter_that_holds_the_throttle_down_is_reported():
    def found(asked, limit, climb=-1.6, volt=13.2, amps=5.0, most=70.0):
        n = len(asked)
        log = make_flight_log(
            {
                "CTUN": build_series(0.0, 10.0, ThO=asked, ThH=[0.38] * n, CRt=[climb] * n),
                "MOTB": build_series(0.0, 10.0, ThLimit=limit),
                "BAT": build_series(0.0, 10.0, Volt=[volt] * n, Curr=[amps] * n),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"MOT_BAT_CURR_MAX": most, "MOT_BAT_VOLT_MIN": 13.5, "MOT_BAT_VOLT_MAX": 16.8},
            vehicle_kind="copter",
        )
        return [f for f in PowerCheck().run(log) if "limiter" in f.title]

    falling = [1.0 - 0.8 * min(i, 100) / 100 for i in range(160)]  # to the fifth it stops at
    pushed = [0.42] * 100 + [0.9] * 60
    (f,) = found(pushed, falling)  # forum log 31874_0
    assert f.severity == Severity.CRITICAL and f.evidence.time_start_s == 10.0
    assert "at the lowest 50%" in f.explanation and "under MOT_BAT_VOLT_MIN (13.5 V" in f.explanation
    (f,) = found(pushed, falling, climb=0.3, volt=15.0, amps=90.0)
    assert f.severity == Severity.WARN and "above MOT_BAT_CURR_MAX (70 A" in f.explanation
    assert not found([0.42] * 160, falling)  # nobody asked for more
    assert not found(pushed, [1.0] * 160)
    assert not found(pushed, falling, most=0.0)  # the limiter is off
    assert not found([0.42] * 153 + [0.9] * 7, falling)  # 0.7 s (17775_1)


def test_an_overcurrent_of_the_peripheral_ports_is_reported_when_it_rises_in_flight():
    # AP_HAL::AnalogIn::PowerStatusFlag: 1 brick valid, 8 peripheral ports, 16 high-power ports, 32 changed while armed.
    def found(flags, armed_s=0, **params):
        powr = build_series(0.0, 10.0, Vcc=[5.1] * len(flags), Flags=flags)
        log = make_flight_log(
            {"POWR": powr, "EV": [{"TimeUS": armed_s * 1_000_000, "Id": 10}]},
            vehicle_kind="copter",
            params=params,
        )
        return [f for f in PowerCheck().run(log) if "peripheral ports overloaded" in f.title]

    (f,) = found([1] * 100 + [41] + [33] * 50 + [41] * 2 + [33] * 50)  # forum log 16834_0
    assert f.severity == Severity.WARN and f.evidence.samples["overcurrents"] == 2
    assert (f.evidence.time_start_s, f.evidence.time_end_s) == (10.0, 15.2)
    assert "high-power" not in f.explanation
    (f,) = found([1] * 100 + [49] + [33] * 50)  # 72851_0
    assert "high-power peripheral ports in flight, at t=10.0s" in f.explanation
    assert not found([17] * 200)  # set from the first record on: a pin the board does not use (135496_0)
    assert not found([4] * 100 + [65535] + [4] * 100)  # a broken record (11283_0)
    # Forum log 66506_0: a short in the telemetry cable. 143260_0a has the flag all the time as well, with a GPS that works.
    dark = found([15] * 200, GPS_TYPE=9.0)
    assert (
        "GPS and compass silent" in dark[0].title
        and not found([15] * 200)
        and not found([1] * 200, GPS_TYPE=9.0)
    )
    assert not found([1] * 100 + [41] + [33] * 100, armed_s=15)  # on the bench


def test_a_sag_a_glitch_and_a_load_that_ends_are_not_a_cut_feed():
    def cut(volt, curr):
        return any("feed was cut" in t for _, t in _cut(volt, curr))

    assert not cut([20.0] * 200 + [12.0] * 20, [37.0] * 200 + [90.0] * 20)  # the load pulls the pack down
    assert not cut(
        [20.0] * 200 + [6.0] * 3 + [20.0] * 40, [37.0] * 200 + [0.0] * 3 + [37.0] * 40
    )  # it came back
    assert not cut([20.0] * 200 + [21.0] * 20, [37.0] * 200 + [0.0] * 20)  # landed and disarmed
    assert not cut([20.0] * 200 + [6.0] * 20, [float("nan")] * 220)  # no current sensor
    assert not cut([20.0] * 200 + [6.0] * 20, [2.0] * 220)  # no load to lose


def test_a_pack_below_the_compensation_floor_is_critical_although_the_failsafe_is_set_lower():
    # 103338_0: a 3S pack held at 9.6 V with MOT_BAT_VOLT_MIN 9.9 and the failsafe at 9.5 V.
    def critical(volt=9.6, tail=None, **params):
        p = {
            "MOT_BAT_VOLT_MIN": 9.9,
            "MOT_BAT_VOLT_MAX": 12.6,
            "BATT_CRT_VOLT": 9.5,
            "BATT_LOW_VOLT": 9.5,
            **params,
        }
        volts = [12.4] * 100 + [volt] * 200 + ([tail] * 100 if tail else [])
        found = PowerCheck().run(_flown(volts, [20.0] * len(volts), params=p))
        return [f for f in found if f.title == "Battery reached critical voltage"]

    (f,) = critical()
    assert f.severity == Severity.CRITICAL and "MOT_BAT_VOLT_MIN" in f.explanation
    assert f.evidence.samples["crit_volt"] == 9.9
    assert not critical(volt=10.4)
    assert not critical(MOT_BAT_VOLT_MIN=0.0)
    assert not critical(MOT_BAT_VOLT_MAX=0.0)  # the compensation is off
    assert not critical(volt=11.0, MOT_BAT_VOLT_MIN=13.2)  # left from a 4S pack
    assert not critical(MOT_BAT_IDX=1)  # the mixer reads another battery
    full = {"MOT_BAT_VOLT_MIN": 39.6, "MOT_BAT_VOLT_MAX": 50.4, "BATT_CRT_VOLT": 36.0, "BATT_LOW_VOLT": 36.0}
    volts = [46.5] * 100 + [37.8] * 200  # a 12S pack that was not full: 46.5 V is also 11S at 4.2 V
    found = PowerCheck().run(_flown(volts, [20.0] * 300, params=full))
    assert "Battery reached critical voltage" in [f.title for f in found]
    two_cells = critical(volt=9.6, MOT_BAT_VOLT_MIN=13.2, MOT_BAT_VOLT_MAX=16.8)
    assert not two_cells  # 12.4 V at rest is a 3S pack, the setting is for a 4S one
    volts = [12.4] * 100 + [9.6] * 200 + [11.5] * 100
    p = {"MOT_BAT_VOLT_MIN": 9.9, "MOT_BAT_VOLT_MAX": 12.6, "BATT_CRT_VOLT": 9.5, "BATT_LOW_VOLT": 9.5}
    back = [f for f in PowerCheck().run(_flown(volts, [20.0] * 400, params=p)) if "critical" in f.title]
    assert [f.severity for f in back] == [Severity.WARN]  # the climb is over and the pack recovered
    blind = PowerCheck().run(
        _flown(volts[:300], [float("nan")] * 300, params=p)
    )  # 103338_0: no current sensor
    assert [f.severity for f in blind if "critical" in f.title] == [Severity.CRITICAL]
    wreck = PowerCheck().run(_flown(volts, [20.0] * 300 + [0.0] * 100, params=p))
    assert [f.severity for f in wreck if "critical" in f.title] == [
        Severity.CRITICAL
    ]  # it rests with the motors stopped


def test_the_compensation_floor_is_judged_on_the_resting_voltage_the_mixer_uses():
    def critical(**params):
        n = 300
        p = {"BATT_MONITOR": 4, "MOT_BAT_VOLT_MIN": 9.9, "MOT_BAT_VOLT_MAX": 12.6, "BATT_CRT_VOLT": 9.0}
        bat = build_series(
            0.0, 10.0, Volt=[12.4] * 100 + [9.6] * 200, VoltR=[12.5] * 100 + [10.6] * 200, Curr=[30.0] * n
        )
        log = make_flight_log(
            {"BAT": bat, "EV": [{"TimeUS": 0, "Id": 10}]}, params=p | params, vehicle_kind="copter"
        )
        return [f for f in PowerCheck().run(log) if f.title == "Battery reached critical voltage"]

    assert not critical() and critical(MOT_OPTIONS=1.0)  # bit 0: the raw voltage


def test_a_cut_feed_the_vehicle_flew_on_with_is_a_warning_and_judging_goes_on():
    title = "Sudden voltage drop: the battery feed was cut"

    def found(volt, curr, alt=None, kind="copter", other=None, **extra):
        n = len(volt)
        if other is not None:
            packs = {
                0: build_series(0.0, 10.0, Volt=volt, Curr=curr),
                1: build_series(0.0, 10.0, Volt=[16.0] * n, Curr=[other] * n),
            }
            extra["BAT"] = interleave_instances("Inst", packs)
        msgs = {
            "BAT": build_series(0.0, 10.0, Volt=volt, Curr=curr),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 1_000_000, "Id": 28}],
            "BARO": build_series(0.0, 10.0, Alt=alt or [0.0] * 10 + [30.0] * (n - 10)),
            **extra,
        }
        p = {"BATT_MONITOR": 4, "BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0}
        found = PowerCheck().run(make_flight_log(msgs, params=p, vehicle_kind=kind))
        return {f.title.removesuffix(" (battery 1)"): f for f in found if f.severity != Severity.INFO}

    gone = [16.0] * 200 + [0.0] * 200, [25.0] * 200 + [0.0] * 200
    f = found(*gone)[title]
    assert f.severity == Severity.WARN and "flew on" in f.explanation
    fell = [0.0] * 10 + [30.0] * 190 + [max(30.0 - 0.5 * k, 0.0) for k in range(200)]
    f = found(*gone, alt=fell)[title]
    assert f.severity == Severity.CRITICAL and f.evidence.time_end_s > 39
    # The other pack still feeds its motors, but the craft came down without this one.
    assert found(*gone, alt=fell, other=30.0)[title].severity == Severity.CRITICAL
    # A plane glides for a while without power; one that climbs again has it.
    climbs = [0.0] * 10 + [30.0] * 240 + [30.0 + 0.2 * k for k in range(150)]
    assert found(*gone, kind="plane")[title].severity == Severity.CRITICAL
    assert found(*gone, alt=climbs, kind="plane")[title].severity == Severity.WARN
    # A contact that still lets a third of the current through: the voltage collapsed inside the cut.
    assert title in found([22.0] * 200 + [8.0] * 200, [100.0] * 200 + [20.0] * 200, alt=fell)
    # The plug came back; the pack ran empty minutes later.
    volt = [16.0] * 100 + [0.0] * 50 + [15.8] * 50 + [12.0] * 200
    later = found(volt, [25.0] * 100 + [0.0] * 50 + [25.0] * 250)
    assert later[title].severity == Severity.WARN and "Battery reached critical voltage" in later
    # A pack that still delivers half of its current a second later collapsed.
    assert title not in found([16.0] * 200 + [6.0] * 200, [60.0] * 200 + [22.0] * 200, alt=fell)


def test_a_rail_that_falls_as_the_recording_ends_in_the_air_is_a_lost_supply():
    # Forum log 112596_0: a plane, no arming records, 4.78 V until the last 0.4 s.
    def vcc_finding(tail: list[float], flying: float = 1.0, roll: float = 0.0, jolt: float = 0.0):
        vcc = [4.78] * (300 - len(tail)) + tail
        att = {"DesRoll": [0.0] * 300, "Roll": [roll] * 300, "DesPitch": [0.0] * 300, "Pitch": [0.0] * 300}
        log = make_flight_log(
            {
                "POWR": build_series(0.0, 10.0, Vcc=vcc),
                "STAT": build_series(0.0, 10.0, isFlying=[flying] * 300),
                "ATT": build_series(0.0, 10.0, **att),
                "IMU": build_series(
                    0.0,
                    50.0,
                    AccX=[0.0] * 1475 + [jolt] * 3 + [0.0] * 18,
                    AccY=[0.0] * 1496,
                    AccZ=[-9.8] * 1496,
                ),
            },
            params={"LOG_DISARMED": 0},
            vehicle_type="ArduPlane",
            vehicle_kind="plane",
        )
        log.meta.duration_s = 29.92
        (f,) = [f for f in PowerCheck().run(log) if "Vcc" in f.title]
        return f

    fall = [4.72, 4.37, 3.85, 3.63, 3.43]
    lost = vcc_finding(fall)
    assert lost.severity == Severity.CRITICAL
    assert lost.title == "Flight-controller board voltage (Vcc) low, then the log stopped in flight"
    assert round(lost.evidence.time_start_s or 0.0, 1) == 29.6
    assert vcc_finding([*fall, 4.78]).severity == Severity.WARN  # the rail came back
    assert vcc_finding(fall, flying=0.0).severity == Severity.WARN  # unplugged on the ground
    assert vcc_finding(fall, jolt=90.0).severity == Severity.WARN  # it flew into the ground, level
    assert vcc_finding(fall, roll=80.0).severity == Severity.WARN  # it had tumbled: the impact cut it


def test_a_pack_that_read_low_only_on_the_ground_is_no_critical_battery():
    # Forum log 70227_0: the pack fell under its critical level after the crash.
    def titles(landed_s: float) -> list[str]:
        log = make_flight_log(
            {
                "BAT": build_series(0.0, 10.0, Volt=[16.0] * 300 + [12.0] * 200, Curr=[8.0] * 500),
                "EV": [
                    {"timestamp": 0.0, "Id": 10},
                    {"timestamp": 1.0, "Id": 28},
                    {"timestamp": landed_s, "Id": 18},
                    {"timestamp": 49.0, "Id": 11},
                ],
            },
            params={"BATT_LOW_VOLT": 14.0, "BATT_CRT_VOLT": 13.0},
        )
        return [f.title for f in PowerCheck().run(log)]

    assert "Battery reached critical voltage" in titles(45.0)
    assert "Battery reached critical voltage" not in titles(29.0)


def test_a_supply_that_stays_low_is_not_over_at_its_lowest_reading():
    n = 2000
    arm = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 200_000_000, "Id": 11}]
    sinking = [12.6 - 1.3 * min(i / 800, 1.0) + (0.05 if i > 1000 else 0.0) for i in range(n)]

    def found(volt, title, **params):
        bat = build_series(0.0, 10.0, Volt=volt, Curr=[20.0] * n)
        log = make_flight_log({"EV": arm, "BAT": bat}, vehicle_kind="copter", params=params)
        return next(f for f in diagnose(log).findings if f.title.startswith(title))

    # Forum logs 129644_0 and 80581_0: at its lowest early, then under the level to the landing.
    low = found(sinking, "Battery reached low-voltage", BATT_LOW_VOLT=11.4, BATT_CRT_VOLT=10.5)
    assert low.evidence.time_end_s > 199.0 and "flew on" not in low.explanation
    # The level is too high for this pack (126196_0), but the pack did stay under it.
    crit = found(sinking, "Battery reached critical", BATT_LOW_VOLT=12.0, BATT_CRT_VOLT=11.4)
    assert crit.evidence.time_end_s > 199.0 and "flew on" not in crit.explanation
    dip = [10.8 if 700 <= i < 900 else 12.4 for i in range(n)]
    over = found(dip, "Battery reached low-voltage", BATT_LOW_VOLT=11.4, BATT_CRT_VOLT=10.0)
    assert over.evidence.time_end_s < 91.0 and "flew on" in over.explanation


def test_a_board_supply_that_stays_low_is_not_over_at_its_lowest_reading():
    arm = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 100_000_000, "Id": 11}]

    def found(vcc):
        log = make_flight_log({"EV": arm, "POWR": build_series(0.0, 10.0, Vcc=vcc)}, vehicle_kind="copter")
        return next(f for f in diagnose(log).findings if "(Vcc)" in f.title)

    held = found([5.0 if i < 300 else 4.3 if i == 310 else 4.4 for i in range(1000)])  # 103338_0
    assert held.evidence.time_end_s > 99.0 and "flew on" not in held.explanation
    dip = found([4.4 if 300 <= i < 310 else 5.0 for i in range(1000)])
    assert dip.evidence.time_end_s < 32.0 and "flew on" in dip.explanation


def _full_throttle_on_the_ground(low_v=8.8, wobble=0.1, height=0.0):
    """10 s armed, full throttle from 3 to 8 s with the stick held over; the craft stands there."""
    t = [i / 10.0 for i in range(100)]
    full = [3.0 <= s < 8.0 for s in t]
    att = build_series(
        0.0,
        10.0,
        DesRoll=[-42.0 if f else 0.0 for f in full],
        Roll=[wobble * (i % 2) for i in range(100)],
        DesPitch=[0.0] * 100,
        Pitch=[0.0] * 100,
        DesYaw=[0.0] * 100,
        Yaw=[0.0] * 100,
    )
    return make_flight_log(
        {
            "ATT": att,
            "CTUN": build_series(0.0, 10.0, ThO=[1.0 if f else 0.1 for f in full]),
            "BARO": build_series(0.0, 10.0, Alt=[height * f + 0.1 * (i % 2) for i, f in enumerate(full)]),
            "BAT": build_series(
                0.0, 10.0, Volt=[low_v if f else 12.7 for f in full], Curr=[30.0 if f else 1.0 for f in full]
            ),
            "RCOU": build_series(
                0.0,
                10.0,
                **{
                    f"C{n}": [(1900.0 if n > 1 else 1200.0) if f else 1100.0 for f in full]
                    for n in range(1, 5)
                },
            ),
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 500_000, "Id": 28}],
        },
        params={"FRAME_CLASS": 1},
        vehicle_kind="copter",
    )


def test_motors_that_cut_out_as_the_throttle_rises_are_told_from_a_weak_pack():
    # Forum log 22273_0: 124 A and 12.5 V of 16.7 V on the way up, then 0 A at full output for 26 s.
    def found(amps_up, amps_full):
        log = _full_throttle_on_the_ground(low_v=12.6)
        ramp = [2.0 <= i / 10.0 < 3.0 for i in range(100)]
        full = [3.0 <= i / 10.0 < 8.0 for i in range(100)]
        idle = [
            0.0 if i < 20 else 0.5 if r else 1.0 if f else 0.0
            for i, (r, f) in enumerate(zip(ramp, full, strict=True))
        ]
        amps = [amps_up if r else amps_full if f else 1.0 for r, f in zip(ramp, full, strict=True)]
        volts = [9.4 if r else 12.6 for r in ramp]
        msgs = {m: log.get(m) for m in ("ATT", "BARO", "RCOU", "EV")}
        msgs |= {
            "CTUN": build_series(0.0, 10.0, ThO=idle),
            "BAT": build_series(0.0, 10.0, Volt=volts, Curr=amps),
        }
        fs = diagnose(make_flight_log(msgs, params={"FRAME_CLASS": 1}, vehicle_kind="copter")).findings
        return next((f.check_id, f.title, f.explanation) for f in fs if f.title.startswith("No lift-off"))

    check, title, text = found(120.0, 0.0)
    assert (check, title) == ("motors", "No lift-off at full throttle: the motors cut out together")
    assert "120 A" in text and "9.4 V" in text
    assert (
        found(30.0, 28.0)[1] == "No lift-off at full throttle: the battery gives way"
    )  # still running: the pack sags
    assert found(3.0, 0.0)[1] != title  # a monitor that hardly reads a current tells nothing


def test_a_copter_that_stays_on_the_ground_at_full_throttle():
    # Forum log 25282_0: 3S pack down to 2.94 V per cell; 134598_0: the ESCs were set up for another motor.
    def found(**kw):
        fs = diagnose(_full_throttle_on_the_ground(**kw)).findings
        lost = any(f.check_id == "attitude" and f.severity is Severity.CRITICAL for f in fs)
        assert lost is bool({"height", "wobble"} & set(kw))  # standing on the ground is no attitude failure
        # Outputs that wind apart against the ground or in a tumble say nothing of the balance.
        assert not any("imbalance" in f.title for f in fs)
        return [(f.check_id, f.title) for f in fs if f.title.startswith("No lift-off")]

    assert found() == [("power", "No lift-off at full throttle: the battery gives way")]
    assert found(low_v=12.0) == [("motors", "No lift-off at full throttle")]
    # Forum log 123689_0: "the outputs were at their maximum" stood there with one of them near idle.
    log = _full_throttle_on_the_ground(low_v=12.0)
    log.params.update({"MOT_PWM_MIN": 1100, "MOT_PWM_MAX": 1900})
    said = no_lift_finding(log, "motors").explanation
    assert "Of the 4 motor outputs 3 stood at the maximum" in said and "at 1200 us" in said
    for r in log.get("RCOU"):
        r["C1"] = r["C2"]
    even = make_flight_log(
        {m: log.get(m) for m in ("ATT", "CTUN", "BARO", "BAT", "RCOU", "EV")},
        params=dict(log.params),
        vehicle_kind="copter",
    )
    assert "The outputs were at their maximum" in no_lift_finding(even, "motors").explanation
    # Forum log 133986_0: 24.8 V of 24.8 V at full throttle, and DShot asked for on outputs that run as PWM.
    assert "no sag at all" not in said and "too heavy" in said
    rest = _full_throttle_on_the_ground(low_v=12.0)
    msgs = {m: rest.get(m) for m in ("ATT", "CTUN", "BARO", "RCOU", "EV")}
    msgs["BAT"] = build_series(0.0, 10.0, Volt=[12.6] * 100, Curr=[0.0] * 100)
    msgs["MSG"] = [{"TimeUS": 0, "Message": "RCOut: PWM:1-13"}]
    said = no_lift_finding(
        make_flight_log(msgs, params={"FRAME_CLASS": 1, "MOT_PWM_TYPE": 6}, vehicle_kind="copter"), "motors"
    ).explanation
    assert "no sag at all" in said and "too heavy" not in said and "asks for DShot600" in said
    # BRD_IO_DSHOT: the line comes before the IO processor switches its outputs on. A gap between the PWM groups changes nothing.
    for line, io_dshot, told in (
        ("RCOut: PWM:1-13", 1, False),
        ("RCOut: PWM:1-11 PWM:13-14", 0, True),
        ("RCOut: DS600:1-4 PWM:5-13", 0, False),
    ):
        msgs["MSG"] = [{"TimeUS": 0, "Message": line}]
        params = {"FRAME_CLASS": 1, "MOT_PWM_TYPE": 6, "BRD_IO_DSHOT": io_dshot}
        said = no_lift_finding(
            make_flight_log(msgs, params=params, vehicle_kind="copter"), "motors"
        ).explanation
        assert ("asks for DShot600" in said) is told
    # A voltage that stands still beside a current that does not is a bad reading, not an unloaded pack.
    msgs["BAT"] = build_series(0.0, 10.0, Volt=[12.6] * 100, Curr=[60.0] * 100)
    said = no_lift_finding(
        make_flight_log(msgs, params={"FRAME_CLASS": 1}, vehicle_kind="copter"), "motors"
    ).explanation
    assert "no sag at all" not in said and "too heavy" in said
    log = _full_throttle_on_the_ground(low_v=12.0)
    log.params["MOT_THST_HOVER"] = 0.2  # 123689_0: a hover throttle typed in before is no power margin now
    assert build_profile(log).hover_throttle is None
    assert found(height=20.0) == []
    assert found(wobble=6.0) == []


def test_a_corrupt_vcc_record_is_not_a_board_voltage():
    # Forum log 11283_0: one record of 1655 reads 655.3 V, the top of the logged 16-bit value.
    def vcc(*odd):
        volts = [5.05] * 40 + list(odd) + [5.05] * (60 - len(odd))
        log = make_flight_log(_armed({"POWR": build_series(0.0, 10.0, Vcc=volts)}))
        return [x for x in PowerCheck().run(log) if "Vcc" in x.title]

    assert vcc(655.34) == []
    assert vcc(*[6.2] * 20)  # too high for the board, but a voltage


def test_a_servo_rail_that_collapses_under_load():
    def found(dip=4.5, usual=6.7, dips=3, kind="heli"):
        n = 1000
        rail = [dip if i % 100 < 5 and i // 100 < dips else usual for i in range(n)]
        log = make_flight_log(
            {
                "POWR": build_series(0.0, 10.0, Vcc=[5.2] * n, VServo=rail),
                "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 0, "Id": 28}],
            },
            vehicle_kind=kind,
        )
        return [f for f in PowerCheck().run(log) if f.title == SERVO_RAIL_TITLE]

    (f,) = found()  # 117790_0
    assert f.severity == Severity.WARN and f.evidence.samples["min_vservo"] == 4.5
    assert found(kind="plane")
    assert not found(dip=5.5)  # 82%: 58380_0 and 108942_1
    assert not found(dips=1)
    assert not found(dip=0.16)  # switched off or unplugged: 143710_0
    assert not found(usual=0.2, dip=0.1)  # nothing feeds the rail
    assert not found(kind="copter")  # no servo to starve


def test_a_low_voltage_says_how_much_of_the_pack_was_counted_and_not_that_it_was_empty():
    # Forum log 48604_4: "nearing depletion" stood there with 1.3 of 5 Ah used.
    def said(used, **params):
        n = 200
        volts = [12.4] * 50 + [10.0] * 150
        bat = build_series(0.0, 10.0, Volt=volts, CurrTot=[used * i / n for i in range(n)])
        log = make_flight_log({"BAT": bat}, params={"BATT_LOW_VOLT": 10.5, **params})
        (f,) = [f for f in PowerCheck().run(log) if f.title == "Battery reached low-voltage threshold"]
        assert "depletion" not in f.explanation
        return f.explanation

    assert "of the 5000 mAh by then (BATT_CAPACITY)" in said(2000.0, BATT_CAPACITY=5000)
    assert "mAh by then." in said(2000.0, BATT_CAPACITY=3300)  # the default says nothing about the pack
    assert "mAh" not in said(10.0, BATT_CAPACITY=5000)  # no current sensor behind it


def test_a_no_lift_with_hardly_any_current_says_the_motors_were_not_loaded():
    # 134598_0: 6.5 A at full throttle; 108398_1 and 133986_0: a monitor that reads 0.0 A all along.
    def text(rest, peak):
        log = _full_throttle_on_the_ground(low_v=12.6)
        msgs = {m: log.get(m) for m in ("ATT", "BARO", "RCOU", "CTUN")}
        amps = [peak if r["ThO"] > 0.5 else rest for r in log.get("CTUN")]
        msgs["BAT"] = build_series(0.0, 10.0, Volt=[12.6] * len(amps), Curr=amps)
        msgs["EV"] = [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 1_100_000, "Id": 28}]
        fs = diagnose(make_flight_log(msgs, params={"FRAME_CLASS": 1}, vehicle_kind="copter")).findings
        return next(f.explanation for f in fs if f.title == "No lift-off at full throttle")

    assert "The battery gave 6.0 A at most" in text(0.1, 6.0)
    for rest, peak in ((0.0, 0.0), (0.1, 30.0), (3.0, 6.0)):  # dead, loaded, an offset
        assert "The battery gave" not in text(rest, peak)


def test_a_second_battery_is_advised_on_its_own_settings():
    # Forum logs 87096_0 and 127472_0: the advice on battery 2 named battery 1's level.
    packs = [
        build_series(0.0, 10.0, Volt=[v] * 100 + [low] * 200, Curr=[c] * 300)
        for v, low, c in ((16.0, 16.0, 30.0), (16.0, 13.5, 0.1))
    ]
    params = {"BATT_MONITOR": 4, "BATT2_MONITOR": 4, "BATT_LOW_VOLT": 12.0, "BATT2_LOW_VOLT": 14.0}
    msgs = {"BAT": interleave_instances("Inst", dict(enumerate(packs))), "EV": [{"TimeUS": 0, "Id": 10}]}
    found = PowerCheck().run(make_flight_log(msgs, params=params, vehicle_kind="copter"))
    (low,) = [f for f in found if f.title == "Battery reached low-voltage threshold (battery 2)"]
    assert "BATT2_LOW_VOLT" in low.recommendation and "BATT_" not in low.recommendation
    # Battery 1 measured the flight current: that monitor 2 reads none is no fault.
    (idle,) = [f for f in found if f.title == "Battery monitor reads no current in flight (battery 2)"]
    assert idle.severity == Severity.INFO and "Battery 1 measured the flight current" in idle.explanation


def test_a_voltage_that_rises_with_the_current_is_a_wrong_reading():
    # Forum log 27672_3: 15.5 V at 18 A before the take-off, 17.7 V at 21 A in flight; a pack only sags under load.
    def found(volt, curr):
        log = _flown([15.5] * 100 + [volt] * 300, [1.0] * 100 + [curr] * 300, params={"BATT_LOW_VOLT": 17.0})
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 10_000_000, "Id": 28}]
        log = make_flight_log({"BAT": log.get("BAT"), "EV": ev}, params=log.params, vehicle_kind="copter")
        return [f.title for f in PowerCheck().run(log)]

    assert found(17.7, 20.0) == [
        RISING_VOLTAGE_TITLE
    ]  # and the voltage is not judged against the failsafe level
    assert RISING_VOLTAGE_TITLE not in found(15.0, 20.0)
    assert RISING_VOLTAGE_TITLE not in found(15.7, 20.0)  # within the noise
    assert RISING_VOLTAGE_TITLE not in found(17.7, 2.0)  # no load that could have moved it


def test_a_voltage_that_rises_with_the_motor_outputs_is_a_wrong_reading():
    # Forum log 32115_0: 25.8 V standing, 32.7 V in flight, up and down with the motors, while the current stays at 0.5 A.
    def found(answers):
        out = [1100 if i < 100 else 1400 + 100 * (i // 20 % 2) for i in range(400)]
        volt = [25.8 + 0.017 * (o - 1100) if answers else 25.8 + 6.0 * (i >= 250) for i, o in enumerate(out)]
        log = _flown(volt, [0.5] * 400, params={"BATT_LOW_VOLT": 17.0})
        ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 10_000_000, "Id": 28}]
        rcou = build_series(0.0, 10.0, **{f"C{n}": out for n in range(1, 5)})
        log = make_flight_log(
            {"BAT": log.get("BAT"), "EV": ev, "RCOU": rcou}, params=log.params, vehicle_kind="copter"
        )
        return [f.title for f in PowerCheck().run(log)]

    title = "Battery voltage rises with the motor outputs: the reading is wrong"
    assert title in found(True)
    assert title not in found(False)
