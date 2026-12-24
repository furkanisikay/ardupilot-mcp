# SPDX-License-Identifier: AGPL-3.0-only
"""Settings that leave the EKF without a position or a heading, whatever the GPS does (findings of the ``param_audit`` check).

The firmware only says "Need Position Estimate" or "requires position" then, which reads like a GPS fault. The events check takes the
reason from here for a refused mode, and the prearm check leaves that message to this finding.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .util import make_finding

NEED_POSITION = "need position estimate"  # "PreArm: Need Position Estimate" (ArduCopter/AP_Arming.cpp)
_COMPASS_USE = ("COMPASS_USE", "COMPASS_USE2", "COMPASS_USE3")
# AP_NavEKF_Source.h: SourceXY::OPTFLOW, SourceZ::RANGEFINDER, SourceYaw::GSF. EKx_GPS_TYPE 3 is "No GPS" up to 4.0, which leaves
# the flow (AP_NavEKF2.cpp, AP_NavEKF3.cpp).
SRC_FLOW, SRC_Z_RANGEFINDER, SRC_YAW_GSF, GPS_TYPE_NO_GPS = 5, 2, 8, 3
# AP_GPS.h: the two halves of a moving baseline (u-blox), the first receivers that gave ArduPilot a heading.
GPS_MOVING_BASELINE = (17, 18)
EXTERNAL_YAW = (
    5  # EK3_MAG_CAL before 4.1 (AP_NavEKF3_MagFusion.cpp, Copter-4.0.7: only then is the GPS heading read)
)
FIX_3D = 3
_ALIGNED = re.compile(r"yaw aligned|yaw alignment complete|is using GPS")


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
        return "EK3_SRC1_VELXY 5" if flow and p.get("EK3_SRC1_POSZ") != SRC_Z_RANGEFINDER else ""
    name, height = f"EK{ekf}_GPS_TYPE", f"EK{ekf}_ALT_SOURCE"
    return f"{name} 3" if p.get(name) == GPS_TYPE_NO_GPS and p.get(height) != 1 else ""


def no_position_setup(log: FlightLog, refused_at: float | None = None) -> Setup | None:
    """The setting that keeps this copter without a position, as a refused mode or the arming check at that moment shows."""
    p = log.params
    if log.meta.vehicle_kind not in ("copter", "heli"):
        return None
    asked = refused_at if refused_at is not None else _said(log, NEED_POSITION)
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
            asked,
        )
    if asked is None:
        return None
    tg, status = log.series("GPS", "Status", min(log.instances("GPS"), default=None))
    if not (status[tg <= asked][-1:] >= FIX_3D).any() or any(
        _ALIGNED.search(str(r.get("Message", ""))) and float(r["timestamp"]) <= asked for r in log.get("MSG")
    ):
        return None  # without a fix the GPS is the reason
    if p.get("AHRS_EKF_TYPE", 3) == 3 and p.get("EK3_SRC1_YAW") == SRC_YAW_GSF:
        return Setup(
            "the heading from the GPS course (GSF) needs the craft to move first",
            "No heading while standing still: the yaw source is the GPS course (GSF)",
            "EK3_SRC1_YAW is 8 (GSF): the EKF works out the heading from how the GPS speed answers to the accelerations. A copter that "
            "stands still gives it nothing to work with, and without a heading the EKF does not use the GPS position. So the missing "
            f"position (t={asked:.0f}s) does not mean a weak GPS: it had a 3D fix, and no message says that the yaw was aligned.",
            "Take off in a mode that needs no position (Stabilize, AltHold) and fly a little until the log says that the yaw is aligned, "
            "or carry the craft round a circle of a few metres before arming. To arm in Loiter, Auto or Guided use a compass "
            "(EK3_SRC1_YAW 1) or a GPS that measures the heading (2).",
            asked,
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
    # a refused mode names it already, with its moment
    if why is not None and not position_refused(log):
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
