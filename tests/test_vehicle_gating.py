"""Vehicle-kind gating: checks only run on the vehicle types they make sense for."""

from __future__ import annotations

import pytest

from ardupilot_mcp import ardupilot_meta as meta
from ardupilot_mcp.ardupilot_meta import frame_class, vehicle_kind
from ardupilot_mcp.checks.attitude import AttitudeTrackingCheck
from ardupilot_mcp.checks.motors import MotorsCheck
from ardupilot_mcp.model import CheckStatus
from tests.helpers import build_series, make_flight_log


def test_vehicle_kind_detection():
    assert vehicle_kind("ArduCopter") == "copter"
    assert vehicle_kind("ArduCopter", frame_class=6) == "heli"  # heli FRAME_CLASS
    assert vehicle_kind("ArduPlane") == "plane"
    assert vehicle_kind("Rover") == "rover"
    assert vehicle_kind("ArduSub") == "sub"
    assert vehicle_kind(None) == "unknown"


def test_helicopter_from_before_frame_class_is_known_by_its_parameters():
    # Forum log 17026_0 (APM:Copter V3.4.6-heli): no FRAME_CLASS, so it was judged as a multirotor.
    assert vehicle_kind("ArduCopter", frame_class({"H_COL_MIN": 1250.0})) == "heli"
    assert vehicle_kind("ArduCopter", frame_class({"MOT_SPIN_MIN": 0.15})) == "copter"
    assert vehicle_kind("ArduCopter", frame_class({"FRAME_CLASS": 1.0, "H_COL_MIN": 1250.0})) == "copter"


def _rcou_log(kind):
    recs = build_series(0.0, 10.0, C1=[1500.0] * 50, C2=[1500.0] * 50, C3=[1500.0] * 50, C4=[1500.0] * 50)
    return make_flight_log({"RCOU": recs}, vehicle_kind=kind)


@pytest.mark.parametrize("kind", ["heli", "rover", "sub"])
def test_motors_skipped_on_non_multirotor(kind):
    result = MotorsCheck().execute(_rcou_log(kind))
    assert result.status == CheckStatus.SKIPPED
    assert kind in (result.skipped_reason or "")


def test_motor_balance_is_not_judged_on_a_plane():
    # Its outputs are control surfaces; only a QuadPlane's hover is looked at, through RATE.
    log = _rcou_log("plane")
    for i, rec in enumerate(log.get("RCOU")):
        rec["C1"] = 1900.0 if i else 1100.0
    assert MotorsCheck().run(log) == []


def test_motors_runs_on_copter_and_unknown():
    assert MotorsCheck().execute(_rcou_log("copter")).status == CheckStatus.RAN
    # Unknown vehicle kind must NOT be gated out (avoid false negatives).
    assert MotorsCheck().execute(_rcou_log(None)).status == CheckStatus.RAN


def _att_log(kind):
    recs = build_series(
        0.0,
        10.0,
        DesRoll=[0.0] * 50,
        Roll=[0.0] * 50,
        DesPitch=[0.0] * 50,
        Pitch=[0.0] * 50,
        DesYaw=[0.0] * 50,
        Yaw=[0.0] * 50,
    )
    return make_flight_log({"ATT": recs}, vehicle_kind=kind)


def test_attitude_skipped_on_rover():
    result = AttitudeTrackingCheck().execute(_att_log("rover"))
    assert result.status == CheckStatus.SKIPPED


@pytest.mark.parametrize("kind", ["copter", "heli", "plane"])
def test_attitude_runs_on_attitude_controlled_vehicles(kind):
    assert AttitudeTrackingCheck().execute(_att_log(kind)).status == CheckStatus.RAN


def test_sub_surftrak_mode_is_named():
    from ardupilot_mcp.ardupilot_meta import mode_name

    assert mode_name(21, "sub") == "SURFTRAK"  # ArduSub/mode.h


def test_sub_leak_and_depth_sensor_failsafes_are_critical():
    from ardupilot_mcp.checks.events import EventsCheck
    from ardupilot_mcp.model import Severity
    from tests.helpers import make_flight_log

    err = [{"TimeUS": 1_000_000, "Subsys": 27, "ECode": 1}, {"TimeUS": 2_000_000, "Subsys": 26, "ECode": 1}]
    log = make_flight_log({"ERR": err}, vehicle_type="ArduSub", vehicle_kind="sub")
    findings = EventsCheck().run(log)
    assert {f.title for f in findings if f.severity == Severity.CRITICAL} >= {
        "Error: FAILSAFE_LEAK (ECode 1)",
        "Error: FAILSAFE_SENSORS (ECode 1)",
    }


def test_the_codes_that_newer_and_older_firmware_adds_have_names():
    # Copter-3.6 defines.h; AP_Logger.h, ModeReason.h, AP_Arming.h and ArduPlane/mode.h of master.
    assert (meta.mode_name(26, "plane"), meta.mode_name(27, "plane")) == ("AUTOLAND", "GLIDE")
    assert meta.MODE_REASONS[54] == "fixed-wing autoland" and meta.ARM_METHODS[37] == "turtle mode"
    assert meta.err_code_name(18, 4) == "unhealthy" and meta.ev_name(73) == "LAND_REPO_ACTIVE"
