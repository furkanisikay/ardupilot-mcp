# SPDX-License-Identifier: AGPL-3.0-only
"""Settings that leave the EKF without a position or a heading, whatever the GPS does (findings of the ``param_audit`` check).

The firmware only says "Need Position Estimate" or "requires position" then, which reads like a GPS fault. The events check (a
refused mode) and the prearm check (a refused arming) take the reason from here, through ``gps.why_no_position``.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .util import make_finding

NEED_POSITION = "need position estimate"  # "PreArm: Need Position Estimate" (ArduCopter/AP_Arming.cpp)
_COMPASS_USE = ("COMPASS_USE", "COMPASS_USE2", "COMPASS_USE3")
# AP_NavEKF_Source.h: SourceXY::OPTFLOW, SourceZ::RANGEFINDER. EKx_GPS_TYPE 3 is "No GPS" up to 4.0, which leaves
# the flow (AP_NavEKF2.cpp, AP_NavEKF3.cpp).
SRC_FLOW, SRC_Z_RANGEFINDER, GPS_TYPE_NO_GPS = 5, 2, 3
# AP_GPS.h: the two halves of a moving baseline (u-blox), the first receivers that gave ArduPilot a heading.
GPS_MOVING_BASELINE = (17, 18)
EXTERNAL_YAW = (
    5  # EK3_MAG_CAL before 4.1 (AP_NavEKF3_MagFusion.cpp, Copter-4.0.7: only then is the GPS heading read)
)


class Setup(NamedTuple):
    """Why this setup has no position: for a refused mode, and as a finding of its own."""

    reason: str
    title: str
    explanation: str
    recommendation: str
    at: float | None = None  # when the firmware said so


def _said(log: FlightLog, text: str) -> float | None:
    return next(
        (float(r["timestamp"]) for r in log.get("MSG") if text in str(r.get("Message", "")).lower()), None
    )


def _flow_alone(p: dict[str, float]) -> str:
    """The setting that makes optical flow the only position source of the EKF in use, "" without one."""
    ekf = int(p.get("AHRS_EKF_TYPE", 3))
    if ekf == 3 and "EK3_SRC1_VELXY" in p:
        flow = p["EK3_SRC1_VELXY"] == SRC_FLOW and p.get("EK3_SRC1_POSXY") == 0
        # A second source set gives a position of its own once the pilot or a script switches to it.
        flow = flow and not any(p.get(f"EK3_SRC{n}_POSXY") for n in (2, 3))
        return "EK3_SRC1_VELXY 5" if flow and p.get("EK3_SRC1_POSZ") != SRC_Z_RANGEFINDER else ""
    name, height = f"EK{ekf}_GPS_TYPE", f"EK{ekf}_ALT_SOURCE"
    return f"{name} 3" if p.get(name) == GPS_TYPE_NO_GPS and p.get(height) != 1 else ""


def no_position_setup(log: FlightLog) -> Setup | None:
    """The setting that keeps this copter without a position."""
    p = log.params
    if log.meta.vehicle_kind not in ("copter", "heli"):
        return None
    flow = _flow_alone(p)
    ranges = [v for k, v in p.items() if re.fullmatch(r"RNGFND\w?_TYPE", k)]
    if flow and (p.get("FLOW_TYPE") or p.get("FLOW_ENABLE")) and ranges and not any(ranges):
        return Setup(
            "optical flow without a rangefinder gives no position",
            "Optical flow is the position source, and no rangefinder is set up",
            f"{flow} makes optical flow the only source of the horizontal position, and every RNGFNDn_TYPE is 0. The flow sensor "
            "sees angles, and only the height above the ground turns them into a speed: the EKF reports a position from flow only "
            "while a rangefinder gives it that height. So Loiter, PosHold, Auto, Guided and RTL are refused, however good the GPS is.",
            "Fit a rangefinder that looks down and set RNGFND1_TYPE and RNGFND1_ORIENT 25, or make the GPS the source again "
            "(EK3_SRC1_POSXY and EK3_SRC1_VELXY 3).",
            _said(log, NEED_POSITION),
        )
    return None


def _gps_heading_not_read(log: FlightLog) -> list[Finding]:
    """Up to 4.0: a moving-baseline GPS pair and no compass, but the EKF3 not told to take the heading from it."""
    p = log.params
    cal = p.get("EK3_MAG_CAL")
    pair = [k for k in ("GPS_TYPE", "GPS_TYPE2") if p.get(k) in GPS_MOVING_BASELINE]
    if (
        "EK3_SRC1_YAW" in p
        or p.get("AHRS_EKF_TYPE") != 3
        or cal in (None, EXTERNAL_YAW)
        or not pair
        or not any(k in p for k in _COMPASS_USE)
        or any(p.get(k) for k in _COMPASS_USE)
    ):
        return []
    return [
        make_finding(
            "param_audit",
            Severity.WARN,
            f"The EKF does not read the GPS heading: EK3_MAG_CAL is {cal:g}, not 5",
            f"{' and '.join(f'{k} {p[k]:.0f}' for k in pair)} is a GPS that measures the heading, and no compass is in use (COMPASS_USE 0). "
            f"Before 4.1 EKF3 takes the heading from the GPS only with EK3_MAG_CAL 5 (external yaw sensor); with {cal:g} it goes on "
            "waiting for a compass, never gets a heading and does not use the GPS position either.",
            recommendation="Set EK3_MAG_CAL to 5 and reboot. From 4.1 on the setting is EK3_SRC1_YAW 2 instead.",
            message_types=["PARM"],
            samples={"ek3_mag_cal": float(cal)},
        )
    ]


def position_setup(log: FlightLog) -> list[Finding]:
    from .events import position_refused  # late: the events check reads this module

    out = _gps_heading_not_read(log)
    why = no_position_setup(log)
    # a refused mode or a refused arming names it already, with its moment
    if why is not None and not position_refused(log) and not (log.never_armed and why.at is not None):
        out.append(
            make_finding(
                "param_audit",
                Severity.WARN,
                why.title,
                why.explanation,
                recommendation=why.recommendation,
                time_start_s=why.at,
                message_types=["PARM"] + (["MSG"] if why.at is not None else []),
            )
        )
    return out
