# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for settings that leave a copter without a position (findings of the param_audit check)."""

from __future__ import annotations

import pytest

from ardupilot_mcp.checks.events import EventsCheck
from ardupilot_mcp.checks.position_setup import position_setup
from ardupilot_mcp.checks.prearm import StartupMessagesCheck
from ardupilot_mcp.model import Severity
from tests.helpers import make_flight_log

FLOW = {
    "AHRS_EKF_TYPE": 3,
    "EK3_SRC1_POSXY": 0,
    "EK3_SRC1_VELXY": 5,
    "EK3_SRC1_POSZ": 1,
    "FLOW_TYPE": 1,
    "RNGFND1_TYPE": 0,
}
GSF = {"AHRS_EKF_TYPE": 3, "EK3_SRC1_YAW": 8, "COMPASS_ENABLE": 0}
MOVING_BASELINE = {"AHRS_EKF_TYPE": 3, "EK3_MAG_CAL": 3, "GPS_TYPE": 18, "COMPASS_USE": 0, "COMPASS_USE2": 0}


def _log(params, *messages, status=3, version="ArduCopter V4.6.2", kind="copter", refused=False):
    msgs = {
        "GPS": [{"TimeUS": i * 1_000_000, "Status": status} for i in range(60)],
        "MSG": [{"TimeUS": int(t * 1e6), "Message": m} for t, m in messages],
    }
    if refused:
        msgs["ERR"] = [{"TimeUS": 40_000_000, "Subsys": 10, "ECode": 5}]
        msgs["MSG"].append(
            {"TimeUS": 40_000_000, "Message": "Mode change to LOITER failed: requires position"}
        )
    return make_flight_log(msgs, params=params, vehicle_kind=kind, firmware_version=version)


def _titles(log):
    return [f.title for f in position_setup(log)]


@pytest.mark.parametrize(
    "params",
    [FLOW, {"AHRS_EKF_TYPE": 2, "EK2_GPS_TYPE": 3, "FLOW_ENABLE": 1, "RNGFND_TYPE": 0, "RNGFND2_TYPE": 0}],
)
def test_flow_without_a_rangefinder(params):
    [f] = position_setup(_log(params))
    assert f.severity is Severity.WARN and "no rangefinder is set up" in f.title


@pytest.mark.parametrize(
    "change",
    [
        {"RNGFND2_TYPE": 20},
        {"EK3_SRC1_POSXY": 3},  # the GPS gives the position, the flow helps
        {"EK3_SRC1_VELXY": 3},
        {"FLOW_TYPE": 0},
        {"AHRS_EKF_TYPE": 2},
    ],
)
def test_flow_with_another_source_is_left_alone(change):
    assert _titles(_log(FLOW | change)) == []
    assert _titles(_log(FLOW, kind="plane")) == []
    assert _titles(_log(FLOW | {"EK3_SRC2_POSXY": 3})) == []  # a switch can choose the GPS in flight


def test_a_mode_refused_on_flow_alone_does_not_blame_the_gps():
    def refused(params):
        log = _log(params, refused=True)
        assert _titles(log) == []  # the refused mode says it
        return next(f for f in EventsCheck().run(log) if f.title.startswith("Mode refused"))

    f = refused(FLOW)
    assert f.title == "Mode refused: LOITER, optical flow without a rangefinder gives no position"
    assert "RNGFND1_TYPE" in f.recommendation
    assert "(GPS)" in refused(FLOW | {"EK3_SRC1_POSXY": 3}).title
    f = refused(FLOW | {"RNGFND1_TYPE": 1})
    assert "optical flow gave none" in f.title and "rangefinder reads" in f.recommendation


NEED = (25, "PreArm: Need Position Estimate")


def test_an_arming_refused_on_flow_alone_names_the_setting():
    log = _log(FLOW, NEED)
    [f] = [f for f in StartupMessagesCheck().run(log) if "Need Position" in f.title]
    assert (
        "optical flow without a rangefinder gives no position" in f.title
        and "RNGFND1_TYPE" in f.recommendation
    )
    assert _titles(log) == []  # one finding, not two


def test_gps_heading_not_read_before_4_1():
    old = "ArduCopter V4.0.9"
    [title] = _titles(_log(MOVING_BASELINE, version=old))
    assert title == "The EKF does not read the GPS heading: EK3_MAG_CAL is 3, not 5"
    for change in ({"EK3_MAG_CAL": 5}, {"COMPASS_USE": 1}, {"GPS_TYPE": 1}, {"EK3_SRC1_YAW": 2}):
        assert _titles(_log(MOVING_BASELINE | change, version=old)) == []
