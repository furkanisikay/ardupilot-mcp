"""Tests for documentation references, version-aware doc links, and vehicle profile."""

from __future__ import annotations

import pytest

from ardupilot_mcp import ardupilot_docs as docs
from ardupilot_mcp.ardupilot_meta import (
    estimate_cells,
    frame_class_name,
    motor_count_for_frame,
    names_in_log,
)
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.profile import build_profile
from tests.helpers import build_series, interleave_instances, make_flight_log

# ---- references on findings/report ------------------------------------------


def _vibe_log():
    recs = build_series(
        0.0,
        10.0,
        VibeX=[10.0] * 50,
        VibeY=[10.0] * 50,
        VibeZ=[70.0] * 50,
        Clip0=[0] * 50,
        Clip1=[0] * 50,
        Clip2=[0] * 50,
    )
    return make_flight_log({"VIBE": recs}, vehicle_kind="copter")


def test_findings_carry_doc_references():
    rep = diagnose(_vibe_log())
    vib = next(f for f in rep.findings if f.check_id == "vibration")
    assert vib.references, "vibration findings should carry doc references"
    assert any("vibration" in r.url for r in vib.references)


def test_report_aggregates_references_and_guidance():
    rep = diagnose(_vibe_log())
    assert rep.references  # de-duplicated across findings + baseline
    urls = [r.url for r in rep.references]
    assert len(urls) == len(set(urls)), "report references must be de-duplicated"
    assert any("parameters" in u for u in urls)  # baseline param reference
    assert "firmware version" in rep.guidance.lower()


def test_vehicle_aware_reference_swaps_common_page():
    refs = docs.references_for("vibration", "plane")
    assert any("/plane/" in r.url for r in refs)  # common-* page served under plane path


# ---- version-specific parameter docs ----------------------------------------


def test_versioned_param_doc_for_modern_firmware():
    url = docs.versioned_param_doc_url("ArduCopter V4.5.7 (abc1234)", "copter")
    assert url == "https://autotest.ardupilot.org/Parameters/versioned/Copter/stable-4.5.7/apm.pdef.xml"


def test_no_versioned_param_doc_for_old_firmware():
    assert docs.versioned_param_doc_url("APM:Copter V3.6.4 (abc)", "copter") is None
    assert docs.versioned_param_doc_url(None, "copter") is None


def test_version_reference_in_report_for_4x_only():
    log4 = make_flight_log(
        {"VIBE": _vibe_log().get("VIBE")}, vehicle_kind="copter", firmware_version="ArduCopter V4.6.0 (x)"
    )
    rep4 = diagnose(log4)
    assert any("versioned" in r.url for r in rep4.references)


# ---- cell / frame helpers ---------------------------------------------------


def test_estimate_cells_high_cell_counts():
    # 47.6 V fits 11S (4.33 V/cell) and 12S (3.97 V/cell); a real 12S forum log read 11S.
    assert estimate_cells(47.6) == 12
    assert estimate_cells(23.05) == 6  # 3.84 V/cell; rounding V/4.2 gave 5S at 4.6 V/cell -> None
    # A pack resting at 3.8 V/cell is ambiguous by voltage alone; MOT_BAT_VOLT_MAX (4.2 V x cells,
    # ArduPilot "Setting up for tuning") decides.
    assert estimate_cells(45.6, {"MOT_BAT_VOLT_MAX": 50.4}) == 12
    assert estimate_cells(45.6, {"MOT_BAT_VOLT_MIN": 39.6}) == 12
    # A hint the measured voltage contradicts (set for 6S, flying 12S) is ignored.
    assert estimate_cells(47.3, {"MOT_BAT_VOLT_MAX": 25.2}) == 12


def test_estimate_cells():
    assert estimate_cells(16.8) == 4  # 4S
    assert estimate_cells(25.2) == 6  # 6S
    assert estimate_cells(12.6) == 3  # 3S
    assert estimate_cells(2447.0) is None  # implausible scale
    assert estimate_cells(None) is None


def test_frame_helpers():
    assert frame_class_name(1) == "Quad"
    assert motor_count_for_frame(2) == 6  # hexa
    assert motor_count_for_frame(6) is None  # heli -> no simple motor count


# ---- vehicle profile --------------------------------------------------------


def test_vehicle_profile_extracts_physical_config():
    bat = build_series(0.0, 10.0, Volt=[16.6] * 30 + [15.0] * 20, Curr=[20.0] * 50)
    log = make_flight_log(
        {"BAT": bat},
        params={"FRAME_CLASS": 1, "FRAME_TYPE": 1, "MOT_THST_HOVER": 0.5, "BATT_CAPACITY": 5000},
        vehicle_kind="copter",
    )
    p = build_profile(log)
    assert p.frame_class_name == "Quad"
    assert p.frame_type_name == "X"
    assert p.motor_count == 4
    assert p.battery_cells == 4
    assert p.battery_capacity_mah == 5000
    assert abs(p.hover_throttle - 0.5) < 1e-6
    assert abs(p.power_margin_pct - 50.0) < 1e-6
    assert abs(p.thrust_to_weight_estimate - 2.0) < 1e-6
    assert any("Quad" in a for a in p.assessment)


def test_profile_flags_underpowered():
    bat = build_series(0.0, 10.0, Volt=[25.2] * 50, Curr=[40.0] * 50)
    log = make_flight_log(
        {"BAT": bat},
        params={"FRAME_CLASS": 2, "MOT_THST_HOVER": 0.7},  # hexa hovering at 70%
        vehicle_kind="copter",
    )
    p = build_profile(log)
    assert p.battery_cells == 6
    assert any("underpowered" in a.lower() for a in p.assessment)


def test_the_profile_prefers_the_hover_it_can_measure():
    from tests.checks.test_motors import CURVE, _hover_log

    p = build_profile(_hover_log(0.80, **CURVE))  # MOT_THST_HOVER 0.35
    assert p.hover_throttle == pytest.approx(0.71, abs=0.01)
    (hover,) = [a for a in p.assessment if "Underpowered" in a]
    assert "hovers at 71% of its thrust (measured in level hover: the motor outputs, RCOU" in hover
    assert (
        "CTUN.ThO, what is asked for before the firmware corrects" in hover and "is 40%)" in hover
    )  # two numbers, both named
    level = next(a for a in build_profile(_hover_log(0.80, tho=0.7, **CURVE)).assessment if "hovers" in a)
    assert "CTUN.ThO" not in level  # they agree, one is enough


def test_a_throttle_without_a_hover_gives_no_thrust_to_weight():
    # Forum log 48434_0: 14% by the median throttle, never in a level hover.
    ctun = build_series(0.0, 10.0, ThO=[0.14] * 100)
    p = build_profile(make_flight_log({"CTUN": ctun}, params={"FRAME_CLASS": 1}, vehicle_kind="copter"))
    assert p.hover_throttle is None and p.thrust_to_weight_estimate is None
    assert not any("hovers at" in a for a in p.assessment) and any(
        "no steady level hover" in n for n in p.notes
    )


def test_a_steady_yaw_correction_below_the_warning_is_a_number():
    # Forum log 137257_0: -0.11 all flight, no finding.
    rate = build_series(0.0, 10.0, YOut=[-0.11] * 200)
    quad = {"FRAME_CLASS": 1, "FRAME_TYPE": 1}
    assert (
        build_profile(make_flight_log({"RATE": rate}, params=quad, vehicle_kind="copter")).yaw_output_median
        == -0.11
    )
    assert build_profile(make_flight_log({}, params=quad, vehicle_kind="copter")).yaw_output_median is None


def test_a_rover_and_a_helicopter_have_no_copter_frame():
    def airframe(kind, **params):
        return build_profile(make_flight_log(params={"FRAME_TYPE": 0, **params}, vehicle_kind=kind))

    rover = airframe("rover", FRAME_CLASS=2, SERVO1_FUNCTION=26)
    assert (rover.frame_class_name, rover.frame_type_name, rover.motor_count) == ("Boat", None, None)
    assert rover.assessment == ["Airframe: Boat."] and rover.outputs == {"ground_steering": "RCOU.C1"}
    heli = airframe("heli", FRAME_CLASS=6)
    assert (heli.frame_class_name, heli.frame_type_name) == ("Heli", None)


def test_a_submarine_has_no_hover_throttle():
    p = build_profile(make_flight_log(params={"MOT_THST_HOVER": 0.5}, vehicle_kind="sub"))
    assert p.hover_throttle is None and p.power_margin_pct is None


def test_firmware_defaults_are_not_told_as_the_craft():
    bat = build_series(0.0, 10.0, Volt=[25.0] * 50, Curr=[1.0] * 50)
    params = {"FRAME_CLASS": 1, "MOT_THST_HOVER": 0.3499999940395355, "BATT_CAPACITY": 3300}
    p = build_profile(make_flight_log({"BAT": bat}, params=params, vehicle_kind="copter"))
    assert p.hover_throttle is None and p.thrust_to_weight_estimate is None
    assert any("may never have been entered" in a for a in p.assessment)


def test_plane_cruise_throttle_is_not_a_hover_throttle():
    from ardupilot_mcp.profile import _hover_throttle

    ctun = build_series(0.0, 10.0, ThO=[0.55] * 100)
    plane = make_flight_log({"CTUN": ctun}, vehicle_type="ArduPlane", vehicle_kind="plane")
    copter = make_flight_log({"CTUN": ctun}, vehicle_kind="copter")
    assert _hover_throttle(plane) == (None, False)
    assert _hover_throttle(copter) == (0.55, True)


def test_plane_reports_link_to_plane_pages():
    urls = [r.url for c in ("power", "rcin", "ekf", "config") for r in docs.references_for(c, "plane")]
    urls += [r.url for r in docs.baseline_references("plane") + docs.tuning_references("autotune", "plane")]
    assert urls and all("/plane/" in u for u in urls)
    assert "https://ardupilot.org/plane/docs/parameters.html" in urls
    assert any(
        u.endswith("/copter/docs/failsafe-battery.html")
        for u in [r.url for r in docs.references_for("power", "copter")]
    )


def test_a_helicopter_has_no_power_margin():
    # MOT_THST_HOVER on a helicopter is learned from the collective (94127_0: 42%).
    p = build_profile(
        make_flight_log({}, params={"FRAME_CLASS": 6, "MOT_THST_HOVER": 0.42}, vehicle_kind="heli")
    )
    assert p.hover_throttle is None and p.thrust_to_weight_estimate is None
    assert not any("hovers at" in a for a in p.assessment)


def test_the_cell_count_says_which_battery_it_is():
    two = interleave_instances(
        "Inst", {i: build_series(0.0, 1.0, Volt=[v] * 5, Curr=[1.0] * 5) for i, v in ((0, 33.9), (1, 37.6))}
    )
    p = build_profile(make_flight_log({"BAT": two}, vehicle_kind="plane"))
    assert any(a.startswith("Battery 1 of 2: ") for a in p.assessment)


def test_helicopter_tuning_links_are_the_helicopter_guides():
    assert "traditional-helicopter-manual-tuning" in docs.references_for("attitude", "heli")[0].url
    assert "traditional-helicopter-autotune" in docs.tuning_references("autotune", "heli")[0].url
    assert "helicopter" not in docs.references_for("attitude", "copter")[0].url


def test_a_hover_nobody_measured_is_no_healthy_margin():
    # Forum log 145200_2 never lifted off.
    p = build_profile(
        make_flight_log(params={"FRAME_CLASS": 1, "MOT_THST_HOVER": 0.31}, vehicle_kind="copter")
    )
    (line,) = [a for a in p.assessment if "headroom" in a]  # a number is there, so no "not measured"
    assert line.startswith(
        "Power margin by the stored hover throttle only: hovers at 31% throttle (MOT_THST_HOVER as stored"
    )


def test_the_margin_of_the_average_hides_a_motor_at_its_maximum(monkeypatch):
    # Forum log 38145_0: 41% on average, one motor at its maximum half of the time.
    from ardupilot_mcp import profile, setup_lines

    def margin(share, hover=0.41):
        monkeypatch.setattr(setup_lines, "motor_at_maximum", lambda log, until_s: (share, 150.0, 10.0))
        monkeypatch.setattr(profile, "_hover_throttle", lambda log: (hover, False))
        p = build_profile(make_flight_log(params={"FRAME_CLASS": 1}, vehicle_kind="copter"))
        return next(a for a in p.assessment if "hovers at" in a)

    assert "at its maximum for 50% of the flight" in margin(0.5) and "Healthy" not in margin(0.5)
    assert "at its maximum" not in margin(0.02)
    assert "plenty of authority" in margin(0.02, 0.25) and "plenty" not in margin(0.5, 0.25)


def test_a_throttle_margin_does_not_speak_for_a_collapsing_pack():
    # Forum log 87342_2: 9.2 V on 3S in flight.
    def told(volts):
        n = 200
        msgs = {
            "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 0, "Id": 28}],
            "BAT": build_series(0.0, 10.0, Volt=[12.4] * 100 + [volts] * 100, Curr=[20.0] * n),
            "CTUN": build_series(0.0, 10.0, ThO=[0.33] * n, Alt=[10.0] * n),
        }
        return " ".join(
            build_profile(
                make_flight_log(
                    msgs, params={"FRAME_CLASS": 2, "MOT_THST_HOVER": 0.33}, vehicle_kind="copter"
                )
            ).assessment
        )

    assert "down to 9.2 V (3.1 V a cell)" in told(9.2) and "Healthy" not in told(9.2)
    assert "says nothing about the battery" not in told(11.1)


def test_advice_names_a_planes_gains_as_firmware_before_4_1_did():
    # AP_RollController::convert_pid: the old D is today's P, and today's feed-forward is made of the old P.
    text = "raise PTCH_RATE_FF and PTCH_RATE_P"
    assert names_in_log(text, {"PTCH2SRV_P": 1.0, "PTCH2SRV_D": 0.1}) == "raise PTCH2SRV_P and PTCH2SRV_D"
    assert names_in_log(text, {"PTCH_RATE_P": 0.1, "PTCH_RATE_FF": 0.4}) == text
