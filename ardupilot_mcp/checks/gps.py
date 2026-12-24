# SPDX-License-Identifier: AGPL-3.0-only
"""GPS quality check.

Reads the ``GPS`` message and grades three independent concerns that each
degrade position-hold / RTL reliability:

* **Fix quality** — ``Status`` is the fix type (0/1 = no fix, 2 = 2D, 3 = 3D,
  4 = DGPS, 5 = RTK float, 6 = RTK fixed). A 3D fix (Status >= 3) is the
  minimum for GPS-aided flight. Losing it *after* acquiring it mid-flight is a
  hard failure; never acquiring one means the log flew (or sat) without usable
  GPS.
* **Satellite count** — ``NSats``. ArduPilot wants roughly 6+ sats for a stable
  solution; dipping below ~4 means the receiver cannot even maintain a 3D fix.
* **HDOP** — ``HDop`` (horizontal dilution of precision). Under ~1.5 is good,
  and ArduPilot's default ``GPS_HDOP_GOOD`` arming gate is 1.4; rising HDOP
  means the satellite geometry is poor and the horizontal position is loose.

It also reports, per receiver, an update rate too slow for AP_GPS's health test (GPA.Delta),
a reported accuracy (GPA.HAcc) outside EKF3's limit, and a vertical velocity (VZ) that lags
the receiver's own altitude.

Judged in flight (``FlightLog.flying_mask``): armed, and airborne where the log says so, so a
plane with ARMING_REQUIRE=0, armed from boot, is not judged while its GPS still acquires on
the ground. A fix loss, satellite drop or HDOP excursion
is critical when it lasts 1 s; a shorter one is a dropout (warning). Emits at most
one finding per concern (fix, sats, hdop) per receiver, each
citing the concrete min/max value, threshold and time window.

Multiple receivers: modern firmware logs every GPS under the one ``GPS`` message,
told apart by the ``I`` instance field (0 = GPS1, 1 = GPS2, 2 = the blended
solution when GPS_AUTO_SWITCH=2; Copter-4.6.3 libraries/AP_GPS). Each receiver is
judged on its own samples. A problem on one receiver while another physical
receiver held a 3D fix for the same window is downgraded from CRITICAL to WARN:
the autopilot can keep navigating on the healthy unit, so it is a hardware fault
to fix, not a loss of navigation. This only applies when GPS_AUTO_SWITCH != 0
(0 = always use the primary receiver).
"""

from __future__ import annotations

import re

import numpy as np

from ..ardupilot_meta import COPTER_MODES
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .ekf import (
    EKF_CHECK_LAG_S,
    EKF_CHECK_SUBSYS,
    FALLBACK_MSG,
    GPS_STEP_M,
    PREFERRED_MSG,
    SPEED_ACC_BAD,
    WARN_RATIO,
    gps_position_step,
)
from .position_setup import no_position_setup
from .rcin import FLEW_ON_S, flew_on_after
from .sensors import GPS_MODES
from .util import (
    NO_COMPASS_WIRING,
    intervals_above,
    longest_run_above,
    make_finding,
    no_compass_found,
    no_compass_why,
    safe_max,
    safe_min,
    wrap_180,
)
from .vibration import flies_on_ekf2

# LogErrorSubsystem: a radio, battery or ground station failsafe and a refused flight mode (AP_Logger.h).
GPS_WANTED_ERR = {5, 6, 8, 10}
# Fix-type thresholds (ArduPilot GPS Status enum).
FIX_3D = 3  # Status >= 3 is a usable 3D fix.
# GPS instance id used for the blended solution (GPS_AUTO_SWITCH=2): it is derived
# from the physical receivers, so only receivers 0/1 are judged when present.
# Source: Copter-4.6.3 libraries/AP_GPS/AP_GPS_config.h (GPS_BLENDED_INSTANCE = GPS_MAX_RECEIVERS = 2).
BLENDED_INSTANCE = 2

# Satellite-count thresholds.
SATS_WARN = 6  # below this the solution is marginal.
SATS_CRIT = 4  # below this a 3D fix cannot be held.

# HDOP thresholds (horizontal dilution of precision).
HDOP_WARN = 2.0  # above ~2 the geometry is getting poor (good is < ~1.5).
HDOP_CRIT = 5.0  # above 5 the horizontal position is effectively unusable.
# Without a fix the receiver reports a sentinel HDOP (~99.99); that is "no signal",
# not real dilution, and is already covered by the fix/sats findings.
HDOP_SENTINEL = 50.0
# Design choice: a fix loss, satellite drop or HDOP excursion is critical when it lasts this
# long. A shorter one is a dropout of a sample or two (GPS logs at 5-10 Hz), which the EKF
# rides through on its inertial prediction. On the 48 benchmark crash logs every such run
# in flight lasted either 0.2 s (one sample) or 4.4 s and more.
LOSS_MIN_DURATION_S = 1.0

# A pilot can switch the GPS off in flight with an aux switch (RCx_OPTION 65, GPS Disable).
# The firmware announces every move as "RC%i: %s %s" (RC_Channel::read_aux), and while the
# switch is HIGH AP_GPS::status() reports NO_FIX, which is what GPS.Status logs (Write_GPS).
# Source: Copter-4.6.3 libraries/RC_Channel/RC_Channel.cpp, libraries/AP_GPS/AP_GPS.h.
GPS_DISABLE_RE = re.compile(r"RC\d+: GPSDisable (HIGH|MIDDLE|LOW)$")

# The EKF announces the source it starts navigating on: "EKF3 IMU%u is using GPS", "... fusing
# optical flow", "... is using external nav data", "... is using range beacons". When it named
# another source and never the GPS (indoors, on flow), the GPS was not what the flight flew on.
# Source: Copter-4.6.3 libraries/AP_NavEKF3/AP_NavEKF3_Control.cpp (setAidingMode) and
# AP_NavEKF3_OptFlowFusion.cpp (FuseOptFlow).
OTHER_AIDING_RE = re.compile(
    r"EKF3 IMU\d+ (fusing optical flow|is using external nav data|is using range beacons|started relative aiding)"
)
USING_GPS_RE = re.compile(r"EKF3 IMU\d+ is using GPS")
# The same fact in the EKF's own status word, for a log that missed those lines (they go out
# when aiding starts, often before logging does). XKF4.SS is nav_filter_status, set in
# NavEKF3_core::updateFilterStatus (Copter-4.6.3 AP_NavEKF3_Control.cpp). A relative position
# also comes from GPS or airspeed navigation, so flow is proven by takeoff_detected, which only
# the optical-flow measurement path sets (detectOptFlowTakeoff), and GPS ruled out by
# horiz_pos_abs and using_gps never set.
SS_HORIZ_POS_REL_BIT = 3
SS_HORIZ_POS_ABS_BIT = 4
SS_FLOW_TAKEOFF_BIT = 10
SS_USING_GPS_BIT = 13
RELATIVE = "a relative position (optical flow or odometry)"


# AP_GPS update-rate health (libraries/AP_GPS/AP_GPS.cpp, Copter-4.6.3): a frame more than
# 245 ms after the last ("200 ms (5Hz) + 45 ms buffer") is delayed; the receiver is unhealthy
# with two delayed frames in a row, or when the running average delta (0.98 old + 0.02 new,
# frames under 2 s) reaches 215 ms (333 ms for an RTK moving-baseline rover, not judged).
GPS_MAX_DELTA_MS = 245.0
GPS_DELAY_THRESHOLD = 2
GPS_AVG_DELTA_MAX_MS = 215.0
# Design choice: report the rate when the firmware's rule holds the receiver unhealthy for at
# least this share of the armed time (benchmark: one log at 100%, a 1 Hz NMEA pair; the next
# highest any log reaches is 7%).
GPS_SLOW_SHARE = 0.10
# Below that share, a receiver is still reported when the same rule failed at any moment of
# armed time (the firmware then counts it as unhealthy), or when its late frames (above
# GPS_MAX_DELTA_MS) were followed, at least LATE_EKF_MIN times and for at least half of the
# EKF's position-rejection onsets (XKF4/NKF4.SP rising above ekf.WARN_RATIO), within
# LATE_EKF_FOLLOW_S. Design choices: on the benchmark and 4 forum pools only 142202's two logs
# (an Emlid receiver at 202 ms, the one in use) fail the rule in short bursts, and only
# 142202_1 has late frames followed by rejections (4 of 4); the next log has 1 of 5.
LATE_EKF_FOLLOW_S = 0.5
LATE_EKF_MIN = 2


# EKF3 starts using a GPS only once its reported horizontal accuracy is within 5 m, scaled by
# EK3_CHECK_SCALE (percent, default 100) ("GPS horiz error", AP_NavEKF3_VehicleStatus.cpp
# calcGpsGoodToAlign, Copter-4.6.3). GPA.HAcc 655.35 m is the "not reported" value.
EKF_HACC_LIMIT_M = 5.0
# Once a GPS has passed, the thresholds are raised by this factor for hysteresis (same
# function), so in flight the limit is 6.5 m at the default scale.
EKF_ALIGNED_HYSTERESIS = 1.3
HACC_NOT_REPORTED_M = 655.0
# Design choice: in flight, a receiver whose reported accuracy stays outside that limit this
# long is degraded.
HACC_MIN_DURATION_S = 10.0


# EKF3 stamps a GPS sample's position and velocity with one time: arrival minus the receiver
# lag (AP_GPS::get_lag: GPSn_DELAY_MS when set, else the driver's figure, 0.12-0.22 s for
# u-blox; AP_NavEKF3_Measurements.cpp readGpsData, Copter-4.6.3). A vertical velocity (GPS.VZ)
# that trails the same receiver's altitude (GPS.Alt) is therefore fused late by that
# difference, and no GPSn_DELAY_MS value can correct it.
# Design choices, measured on the 47 benchmark and 7 forum logs (docs/SOURCES.md): the climb
# rate of GPS.Alt is compared with -GPS.VZ in 10 s windows of flight with vertical motion.
VZ_LAG_GRID_HZ = 20.0
VZ_LAG_WINDOW_S = 10.0
VZ_LAG_SMOOTH_S = 0.25  # moving average on the altitude before differentiating it
VZ_LAG_SCAN_S = (-0.5, 1.5)  # positive = VZ later than the altitude
VZ_LAG_MAX_SPACING_S = 0.25  # the receiver must log at 4 Hz or faster to resolve the lag
VZ_LAG_MAX_GAP_S = 0.5  # a window may not span a gap in the receiver's samples
VZ_LAG_MIN_CLIMB_SD = 0.2  # m/s; a window without vertical motion has nothing to align
VZ_LAG_MIN_CORR = 0.8  # the best shift must explain the climb rate well
VZ_LAG_MIN_WINDOWS = 3
VZ_LAG_WARN_S = 0.3  # every qualifying window shows at least this lag

VZ_LAG_TITLE = "vertical velocity lags its altitude"
ALT_RUNAWAY_TITLE = "altitude ran away from the barometer"
ALT_APART_TITLE = "altitude and the barometer moved apart"
# GPS altitude against the barometer: with a 3D fix, the difference between them moves by this much in
# this time,
# for at least LOSS_MIN_DURATION_S, and no other receiver moves with this one (then the barometer is wrong).
ALT_RUNAWAY_M, ALT_RUNAWAY_WINDOW_S = 40.0, 10.0
# The receiver is named as the wrong one only when it doubted itself then: EKF3 stops calling the GPS speed accuracy
# good above this (m/s, sAccFilterState2 in NavEKF3_core::calcGpsGoodForFlight, AP_NavEKF3_VehicleStatus.cpp,
# Copter-4.6.3), or when its position stepped GPS_STEP_M past its own speed. https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_NavEKF3/AP_NavEKF3_VehicleStatus.cpp
ALT_DOUBT_SACC = 1.5
# Two receivers on one craft see the same sky. The EKF starts on a GPS only while its speed accuracy (GPA.SAcc) is within 1.0 m/s
# times EK3_CHECK_SCALE / 100 (150 by default on Plane), unless bit 2 of EK3_GPS_CHECK is off (gpsSpdAccFail in
# NavEKF3_core::calcGpsGoodToAlign, AP_NavEKF3_VehicleStatus.cpp, Copter-4.6.3; EKF2 the same with its own two). Design choice: a receiver whose
# median in flight is past that, with the other within it and at less than half, is the one at fault. Of 110 forum logs with two receivers
# that report it 107842_0 (1.11 against 0.30, labelled so) and 73859_0 (1.15 against 0.21) do; no other at that ratio has a poor one past 0.6. In 102616_0 both are poor.
PAIR_POOR_SACC, PAIR_RATIO, GPS_CHECK_SPEED = 1.0, 0.5, 1 << 2
PAIR_TITLE = "is far less accurate than"


# Design choice: fewer changes of the receiver in use than this are a fix lost and found again. AP_GPS::update_primary (Copter-4.6.3)
# changes to a receiver with one satellite more after 20 s and with two more after 5 s. GPS_AUTO_SWITCH 4 is "use primary if 3D fix or better".
PRIMARY_CHANGES = 5
METERS_PER_DEG = 111_320.0

# A receiver that sends nothing for GPS_TIMEOUT_MS is logged once with no fix and no satellites (AP_GPS.cpp
# update_instance), so a record that late, without a fix, means silence rather than a poor signal. A compass
# is unhealthy (MAG.Health 0) once it is 500 ms without a reading (AP_Compass::read). Copter-4.6.3.
GPS_TIMEOUT_S = 4.0
GPS_TYPE_MAV = 14  # AP_GPS::GPS_Type
COMPASS_TIMEOUT_S = 0.5
ERR_COMPASS_UNHEALTHY = (3, 4)  # Subsys COMPASS, ECode UNHEALTHY (AP_Logger.h)
# Design choice: GPS and compass stopped together when their last readings are this close. On the forum logs
# the four such pairs are 0.0-0.5 s apart.
STOPPED_TOGETHER_S = 1.0
STOPPED_TITLE = "stopped together"
# A receiver measures its velocity (Doppler shift) and its position (range) separately, and reflections spoil the position first. Design
# choice: within DRIFT_WINDOW_S the position moves DRIFT_M more than the velocity adds up to, while that velocity says less than DRIFT_M,
# in a mode that holds a position with this receiver. A WARN when the receiver's own accuracy doubles meanwhile or the drift reaches
# DRIFT_WARN_M. Of 776 forum copters 15 have it. Seven warn: four labels name the GPS or a glitch of it (58282_0, 141345_0, 9711_0,
# 33955_0), and 145617_0, 103854_0 and 56316_2 something else or nothing.
DRIFT_WINDOW_S, DRIFT_M, DRIFT_WARN_M, DRIFT_BEFORE_S, DRIFT_WORSE = 6.0, 5.0, 15.0, 60.0, 2.0
DRIFT_TITLE = "position drifted while its own speed stood still"
SILENT_FROM_TXT = "The receiver sent nothing at all from t={:.1f}s"
NOT_BACK_NOTE = "they did not both come back"
# "GPS 1: specified as DroneCAN1-125": the CAN node (UAVCAN before 4.3).
GPS_NODE_RE = re.compile(r"GPS (\d): specified as (?:UAVCAN|DroneCAN)\d-(\d+)")
DEVID_BUS_CAN = 3  # AP_HAL::Device::BUS_TYPE_UAVCAN: bits 0-2 of a COMPASS_DEV_ID; bits 8-15 are the node.


# A log without a flight says nothing about the GPS unless the autopilot asked for one: a pre-arm message about the fix, the
# position or the EKF's heading, over NO_FIX_MIN_S of records (design choice).
NO_FIX_REFUSAL = re.compile(r"(?i)^(PreArm|Arm): .*(GPS|position|yaw inconsistent)")
NO_FIX_MIN_S = 20.0


# XKF4/NKF4.SS bits (nav_filter_status) and .GPS bits (nav_gps_status), AP_Nav_Common.h, Copter-4.6.3.
SS_PRED_POS_ABS_BIT = 9
SS_GPS_QUALITY_GOOD_BIT = 15
SS_CONST_POS_BIT = 7
EKF_GPS_CHECKS = (
    "speed accuracy",
    "horizontal accuracy",
    "heading",
    "number of satellites",
    "vertical velocity",
    "position drift",
    "HDOP",
    "vertical speed",
    "3D fix",
    "horizontal speed",
    "vertical accuracy",
)
NO_FIX = "no 3D GPS fix"
SRC_POSXY_GPS = 3  # EK3_SRC1_POSXY
SRC_VELXY_FLOW = 5  # EK3_SRC1_VELXY
OTHER_POSITION_SOURCES = {4: "beacon system", 6: "external navigation system"}
NO_GPS_STATUS = 0  # AP_GPS::GPS_Status NO_GPS: no receiver heard
NO_POSITION_WINDOW_S = 5.0  # design choice: the records this close before a refusal tell the state it met
YAW_GSF, YAW_COMPASS = 8, 1  # EK3_SRC1_YAW
YAW_GPS, YAW_GPS_FALLBACK = 2, 3
# Without a heading from the GPS for this long EKF3 goes over to the compass with EK3_SRC1_YAW 3, and to nothing with 2 (SelectMagFusion,
# AP_NavEKF3_MagFusion.cpp, Copter-4.3.8 and 4.6.3).
GPS_YAW_LOST_S = 10.0
YAW_HELD_DEG = 15.0  # design choice: a drift this small steers no mode the wrong way
_YAW_ALIGNED = re.compile(r"EKF[23] IMU\d+ .*yaw.*align", re.IGNORECASE)


def why_no_position(log: FlightLog, t: float, relative: bool = False) -> tuple[str, str, str] | None:
    """(short reason, sentence, what to do) for a vehicle whose EKF had no GPS position at ``t``, else None.

    NavEKF3_core::readyToUseGPS starts on the GPS with a tilt and a yaw alignment, a learned gyro bias and a receiver that
    passes calcGpsGoodToAlign. An EKF set to another position source is judged by its settings alone.
    """
    if setup := no_position_setup(log):
        return setup.reason, setup.explanation, setup.recommendation
    p = log.params
    ekf = "XKF4" if log.has("XKF4") else "NKF4"
    words, failed = 0, 0
    for core in log.instances(ekf):
        te, (ss, checks) = log.series_many(ekf, ["SS", "GPS"], core)
        near = (te >= t - NO_POSITION_WINDOW_S) & (te <= t + 1.0) & np.isfinite(ss) & np.isfinite(checks)
        if near.any():
            words |= int(ss[near][-1])
            failed |= int(checks[near][-1])
    has_position = bool(words & (1 << SS_HORIZ_POS_ABS_BIT | 1 << SS_PRED_POS_ABS_BIT))
    source = p.get("EK3_SRC1_POSXY", SRC_POSXY_GPS)
    if source != SRC_POSXY_GPS and p.get("AHRS_EKF_TYPE", 3) == 3:
        name = OTHER_POSITION_SOURCES.get(int(source))
        if source == 0 and not has_position:
            flow = p.get("EK3_SRC1_VELXY") == SRC_VELXY_FLOW
            if flow and relative:  # Copter::position_ok takes the position that optical flow gives as well
                to, quality = log.series("OF", "Qual")
                now = quality[(to >= t - NO_POSITION_WINDOW_S) & (to <= t)]
                return (
                    "optical flow gave none",
                    "The EKF navigates on optical flow (EK3_SRC1_VELXY 5, EK3_SRC1_POSXY 0), and that gave no position."
                    + (
                        f" The flow sensor's quality (OF.Qual) was {float(np.median(now)):.0f} of 255."
                        if now.size
                        else ""
                    ),
                    "Check that the flow sensor sees a well-lit ground with texture and that the rangefinder reads: flow needs both.",
                )
            return (
                "EK3_SRC1_POSXY is 0",
                "EK3_SRC1_POSXY is 0: the EKF is set to take its position from nothing, so it does not use the GPS for it, however good the GPS is."
                + (
                    " Optical flow (EK3_SRC1_VELXY 5) gives it a speed and only a rough position from where it started."
                    if flow
                    else ""
                ),
                "Set EK3_SRC1_POSXY to 3 to use the GPS, or switch off what needs a position, such as the fence (FENCE_ENABLE 0).",
            )
        if name is None or has_position:
            return None
        return (
            f"no position from the {name}",
            f"EK3_SRC1_POSXY is {source:g}: the EKF takes its position from the {name}, not from a GPS, and it had none.",
            f"Check that the {name} runs and that its data reach the autopilot, or set EK3_SRC1_POSXY to 3 to use a GPS.",
        )
    free = log.meta.vehicle_kind != "plane"  # Plane checks its GPS in every mode
    types = [p[k] for k in ("GPS_TYPE", "GPS1_TYPE", "GPS_TYPE2", "GPS2_TYPE") if k in p]
    if types and not any(types):
        return (
            "no GPS is set up",
            "No GPS is set up (GPS_TYPE is 0), so the EKF has nothing to take a position from.",
            "Set GPS_TYPE (GPS1_TYPE since 4.6) to 1 and reboot"
            + (", or arm in a mode without GPS." if free else "."),
        )
    fixes, stopped = [], False
    for inst in log.instances("GPS"):
        tg, (status, sats) = log.series_many("GPS", ["Status", "NSats"], inst)
        near = (tg >= t - NO_POSITION_WINDOW_S) & (tg <= t + 1.0)
        if near.any():
            fixes.append((float(status[near].max()), int(sats[near].max())))
        stopped |= bool(tg.size) and tg[-1] < t - NO_POSITION_WINDOW_S
    # After a disarm the messages go on in a log whose other records have stopped (LOG_DISARMED 0: 65562_0, 129676_0).
    ta = log.times("ATT")
    stopped &= bool(((ta >= t - 1.0) & (ta <= t + 1.0)).any())
    if (stopped and not fixes) or (fixes and max(fixes)[0] == NO_GPS_STATUS):
        return (
            "the GPS does not answer",
            "The autopilot heard no GPS receiver then"
            + (" (GPS.Status 0)." if fixes else ": its records had stopped before the refusal."),
            "Check the wiring and supply of the GPS, its serial port (SERIALx_PROTOCOL 5) and GPS_TYPE.",
        )
    if not fixes:
        if log.has("GPS") or not types:
            return None
        return (
            "no GPS data",
            "A GPS is set up, but this log holds no GPS record: the receiver never answered.",
            "Check the wiring, the serial port (SERIALx_PROTOCOL 5) and GPS_TYPE.",
        )
    fix, seen = max(fixes)
    if fix < FIX_3D:
        return (
            NO_FIX,
            f"The GPS had no 3D fix then (GPS.Status {fix:.0f}, {seen} satellites).",
            "Wait outdoors with a clear view of the sky for the fix; if none comes, check the antenna and what transmits next to it.",
        )
    if not words or has_position:
        return None  # nothing logged, or it did have a position
    names = [name for bit, name in enumerate(EKF_GPS_CHECKS) if failed >> bit & 1]
    passed = bool(words >> SS_GPS_QUALITY_GOOD_BIT & 1)
    if names and not passed:
        return (
            "the EKF does not trust the GPS yet",
            f"The GPS had a 3D fix, but the EKF's own checks still failed it ({ekf}.GPS: {', '.join(names)}).",
            "Leave the vehicle still under a clear sky until the EKF says that it is using the GPS.",
        )
    said = [str(r.get("Message") or "") for r in log.get("MSG") if float(r.get("timestamp", t)) <= t]
    aligned = any(_YAW_ALIGNED.search(m) for m in said)
    yaw = p.get("EK3_SRC1_YAW")
    off = no_compass_why(log)
    waiting = bool(words >> SS_CONST_POS_BIT & 1)
    # Only a log that holds the EKF's start can tell that no yaw alignment came. Without a compass none comes on the ground.
    if (
        passed
        and not aligned
        and (
            any("tilt alignment complete" in m for m in said)
            or (waiting and off and yaw in (None, YAW_COMPASS))
        )
    ):
        why, do = (
            (
                " EK3_SRC1_YAW is 8 (GSF): the estimator behind it finds the heading from the motion the GPS and the IMU see, and it runs only in flight, "
                "so a vehicle on the ground never gets it.",
                "Switch a calibrated compass on (COMPASS_ENABLE 1, COMPASS_USE 1, EK3_SRC1_YAW 1)"
                + (
                    ", or take off in a mode that needs no position (Stabilize, AltHold) and fly about until the EKF reports its yaw alignment."
                    if free
                    else "."
                ),
            )
            if yaw == YAW_GSF
            else (
                " The heading has to come from the compass"
                + (" (EK3_SRC1_YAW 1)" if yaw else "")
                + f", but no compass is in use: {off}.",
                NO_COMPASS_WIRING
                if no_compass_found(log)
                else "Switch a calibrated compass on, or choose another EK3_SRC1_YAW.",
            )
            if yaw in (None, YAW_COMPASS) and off
            else ("", "Look at the source of the heading: the compass, or EK3_SRC1_YAW.")
        )
        return (
            "the EKF has no heading",
            f"The GPS was good ({seen} satellites, the EKF's own checks passed), but no EKF core reported a yaw alignment, and "
            f"without a heading the EKF does not use the GPS.{why}",
            do,
        )
    if passed and waiting:
        return (
            "the EKF had not started on the GPS",
            f"The GPS was good ({seen} satellites, the EKF's own checks passed), but the EKF had not started to use it "
            f"({ekf}.SS: constant position mode). It also needs a heading and a learned gyro bias, which take time after power-up.",
            "Wait until the EKF reports that it is using the GPS.",
        )
    return None


def _vz_lag_windows(log: FlightLog, inst: int) -> list[tuple[float, float, float, float]]:
    """(start, end, lag s, correlation) of each flight window where GPS.VZ aligns with GPS.Alt.

    The lag is the shift of -VZ that best matches the climb rate of the receiver's own
    altitude; windows whose best shift is at the edge of the scan are left out.
    """
    t, (status, alt, vz) = log.series_many("GPS", ["Status", "Alt", "VZ"], inst)
    fix = status >= FIX_3D
    t, alt, vz = t[fix], alt[fix], vz[fix]
    if t.size < 50 or t[-1] <= t[0] or float(np.median(np.diff(t))) > VZ_LAG_MAX_SPACING_S:
        return []
    dt = 1.0 / VZ_LAG_GRID_HZ
    grid = np.arange(t[0], t[-1], dt)
    half = round(VZ_LAG_SMOOTH_S / dt) // 2
    # Centred moving average; edge padding keeps the ends from sagging towards zero.
    padded = np.pad(np.interp(grid, t, alt), half, mode="edge")
    smooth_alt = np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")
    climb = np.gradient(smooth_alt, dt)
    # Grid points in flight that lie between two receiver samples no more than MAX_GAP apart.
    j = np.clip(np.searchsorted(t, grid), 1, t.size - 1)
    ok = (t[j] - t[j - 1]) <= VZ_LAG_MAX_GAP_S
    flying = log.flying_mask(grid)
    if flying is not None:
        ok &= flying
    lags = np.arange(VZ_LAG_SCAN_S[0], VZ_LAG_SCAN_S[1] + dt / 2, dt)
    size = round(VZ_LAG_WINDOW_S * VZ_LAG_GRID_HZ)
    idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []
    out: list[tuple[float, float, float, float]] = []
    for run in runs:
        for k in range(run.size // size):
            w = grid[run[k * size : (k + 1) * size]]
            a = climb[run[k * size : (k + 1) * size]]
            a = a - a.mean()
            if a.std() < VZ_LAG_MIN_CLIMB_SD:
                continue
            b = -np.interp(w[None, :] + lags[:, None], t, vz)
            b = b - b.mean(axis=1, keepdims=True)
            den = np.sqrt((a * a).sum() * (b * b).sum(axis=1))
            r = np.where(den > 0, (b @ a) / np.where(den > 0, den, 1.0), -1.0)
            best = int(np.argmax(r))
            if 0 < best < lags.size - 1 and r[best] >= VZ_LAG_MIN_CORR:
                out.append((float(w[0]), float(w[-1]), float(lags[best]), float(r[best])))
    return out


def _timing_unhealthy(delta_ms: np.ndarray) -> np.ndarray:
    """Per GPA sample, whether AP_GPS::is_healthy's timing test fails after that frame.

    The firmware's running average starts at boot, not where the log starts (a log opened at
    arming begins long after), so it is seeded with the log's median gap: seeding it with the
    first logged frame would carry one slow frame at the log's start through ~150 frames.
    """
    bad = np.zeros(delta_ms.shape, dtype=bool)
    steady = delta_ms[np.isfinite(delta_ms) & (delta_ms < 2000) & (delta_ms > 0)]
    avg: float | None = float(np.median(steady)) if steady.size else None
    delayed = 0
    for i, d in enumerate(delta_ms):
        if not np.isfinite(d):
            continue
        delayed = delayed + 1 if d > GPS_MAX_DELTA_MS else 0
        if d < 2000:
            avg = float(d) if avg is None or avg <= 0 else 0.98 * avg + 0.02 * float(d)
        bad[i] = delayed >= GPS_DELAY_THRESHOLD or (avg is not None and avg >= GPS_AVG_DELTA_MAX_MS)
    return bad


def _in_flight(log: FlightLog, times: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """``times`` and ``arrays`` restricted to flight (``FlightLog.flying_mask``).

    Each flight on its own: a log with several flights would otherwise count the time on
    the ground between them. Unknown arming keeps every sample.
    """
    mask = log.flying_mask(times)
    if mask is None:
        return (times, *arrays)
    return (times[mask], *(a[mask] for a in arrays))


MODE_REASON_EKF_FAILSAFE = 6  # ModeReason::EKF_FAILSAFE (AP_Vehicle/ModeReason.h)
FLEW_ON_TXT = (
    f" The satellites came back and the vehicle kept flying for at least {FLEW_ON_S:.0f} s after, so the loss "
    "alone did not bring it down."
)
# AP_GPS::GPS_Status: 5 is an RTK float solution, 6 a fixed one (AP_GPS.h). Design choice: a receiver at float for half of the
# flight is reported, as information (122069_0 0.55; the two other forum receivers that lost the fixed solution 0.34 and 0.32).
GPS_RTK_FLOAT, GPS_RTK_FIXED = 5, 6
RTK_FLOAT_SHARE = 0.5


# Copter modes whose requires_GPS() is false (Copter-4.6.3 ArduCopter/mode.h): STABILIZE, ACRO, ALT_HOLD, SPORT, FLIP,
# GUIDED_NOGPS, SYSTEMID, AUTOROTATE. LAND, AUTOTUNE and FLOWHOLD are left out: they hold a position when they have one.
NO_POSITION_MODES = {0, 1, 2, 13, 14, 20, 25, 26}
POSZ_GPS = 3  # AP_NavEKF_Source::SourceZ::GPS
# With GPS as the EKF's height source (EK3_SRC1_POSZ 3) its height is the receiver's altitude less that of the EKF origin (ORGN). Design
# choice: ORIGIN_OFF_M or more apart as the vehicle is armed, the barometer's own height taken off. A home that is not locked moves to
# the vehicle at each arming (AP_Arming.cpp), and then heights above home are right: 128873_2 stands 26 m from its origin and 0 m from
# home, 142294_0 56 m from both. So the height above home (POS.RelHomeAlt) must be as wrong.
ORIGIN_OFF_M = 20.0
ORIGIN_TITLE = "GPS altitude moved away from the EKF origin before takeoff"
EK2_ALT_GPS = 2  # EK2_ALT_SOURCE: 0 Baro, 1 rangefinder, 2 GPS


# The "GPS Glitch" of Copter (ERR GPS ECode 2 and its message) is the EKF's gpsAccuracyGood going false (calcGpsGoodForFlight): the
# receiver's own speed accuracy, held with a time constant of 10 s, passes 1.5 m/s, or the velocity or position test ratio stays over 1
# for 1 s. Three time constants back a hold of 10 m/s, the most it takes, is under 1 m/s.
GLITCH_SACC, GLITCH_HOLD_S = 1.5, 30.0


def gps_glitch_note(log: FlightLog, ts: float | None) -> str:
    """Which of the two raised a GPS glitch at ``ts``, when the receivers' own speed accuracy settles it."""
    if ts is None:
        return ""
    receivers: list[int | None] = [*log.instances("GPA")]
    rated = [log.series("GPA", "SAcc", i) for i in receivers or [None]]
    near = np.concatenate([a[(t >= ts - GLITCH_HOLD_S) & (t <= ts) & (a > 0)] for t, a in rated])
    if not near.size or float(near.max()) >= GLITCH_SACC:
        return ""
    return (
        " The firmware raises this when the receiver rates its own speed accuracy worse than 1.5 m/s, or when the EKF rejects the GPS "
        f"velocity or position for more than 1 s. The receiver rated it at {float(near.max()):.1f} m/s at worst in the {GLITCH_HOLD_S:.0f} s before "
        "(GPA.SAcc), so it was the EKF that disagreed. A wrong heading or vibration does that as well as a jump in the GPS position."
    )


def _held_low(times: np.ndarray, nsats: np.ndarray) -> tuple[float, float] | None:
    """The longest row of records with too few satellites for a fix, when it lasted LOSS_MIN_DURATION_S although records are missing."""
    low = np.flatnonzero(nsats < SATS_CRIT)
    rows = np.split(low, np.flatnonzero(np.diff(low) > 1) + 1)
    first, last = max(
        ((float(times[r[0]]), float(times[r[-1]])) for r in rows if r.size), key=lambda s: s[1] - s[0]
    )
    return (first, last) if last - first >= LOSS_MIN_DURATION_S else None


def _not_flown_on(log: FlightLog, f: Finding) -> None:
    """CRITICAL -> WARN when a copter flew the whole loss in modes that use no position and the EKF failsafe stayed quiet.

    Copter::failsafe_ekf_event itself does nothing in such a mode (ArduCopter/ekf_check.cpp).
    """
    t0, t1 = f.evidence.time_start_s, f.evidence.time_end_s
    if log.meta.vehicle_kind not in ("copter", "heli") or t0 is None or t1 is None:
        return
    if log.params.get("EK2_ALT_SOURCE") == EK2_ALT_GPS or any(
        log.params.get(f"EK3_SRC{k}_POSZ") == POSZ_GPS for k in (1, 2, 3)
    ):
        return  # the GPS gave the height that AltHold holds
    window = np.arange(t0, t1 + 0.1, 0.1)
    flying = log.flying_mask(window)
    window = window[flying] if flying is not None else window
    # The EKF can give up moments before the receiver reports the loss, and the failsafe's mode is then the one flown in.
    acted = any(
        r.get("Subsys") in EKF_CHECK_SUBSYS
        and r.get("ECode")
        and t0 - EKF_CHECK_LAG_S <= float(r["timestamp"]) <= t1 + 10.0
        for r in log.get("ERR")
    )
    modes = sorted((float(r["timestamp"]), log.mode_reason(r)) for r in log.get("MODE") if "timestamp" in r)
    acted = acted or next((r for a, r in reversed(modes) if a <= t0), None) == MODE_REASON_EKF_FAILSAFE
    if acted or not window.size or not log.mode_mask(window, NO_POSITION_MODES).all():
        return
    f.severity = Severity.WARN
    f.explanation += (
        " The copter was in modes that use no position all that time (Stabilize, AltHold or the like) and the EKF failsafe "
        "did not act, so the GPS did not steer this flight. Loiter, RTL and Auto would not have worked."
    )


@register_check
class GpsCheck(Check):
    id = "gps"
    title = "GPS quality"
    category = "gps"
    requires = {"GPS"}
    description = (
        "GPS fix quality, satellite count and HDOP; update rate, reported accuracy, a vertical "
        "velocity lagging the altitude, and a GPS and compass that stop together."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        # Evaluate GPS over the flight window so the pre-arm acquisition
        # phase (sats climbing from 0, no fix yet) and post-land idling don't
        # look like in-flight GPS failures.
        insts = log.instances("GPS")
        receivers = [i for i in insts if i < BLENDED_INSTANCE] or insts
        if not receivers:
            return []
        multi = len(receivers) > 1
        if log.never_armed:  # fix and satellite quality are judged in flight
            missing = [
                self._no_fix_no_arming_finding(log, i, f"GPS{i + 1}" if multi else "GPS") for i in receivers
            ]
            return [f for f in missing if f is not None] if None not in missing else []
        findings: list[Finding] = []
        other = _other_aiding(log)
        for inst in receivers:
            label = f"GPS{inst + 1}" if multi else "GPS"
            for sub in (self._fix_finding, self._sats_finding, self._hdop_finding):
                f = sub(log, inst, label)
                if f is None:
                    continue
                if multi:
                    f.evidence.samples["gps_instance"] = inst
                    self._downgrade_if_covered(log, f, inst, receivers)
                if other:
                    f.severity = Severity.INFO
                    f.explanation += (
                        f" The EKF navigated on {other} and never reported using the GPS, so the "
                        "GPS was not the position source this flight relied on."
                    )
                elif f.severity == Severity.CRITICAL:
                    _not_flown_on(log, f)
                findings.append(f)
            for extra in (
                self._rate_finding(log, inst, label),
                self._accuracy_finding(log, inst, label),
                None if other else self._drift_finding(log, inst, label),
                self._rtk_float_finding(log, inst, label),
                self._vz_lag_finding(log, inst, label),
                self._altitude_runaway_finding(log, inst, label, receivers),
                self._stopped_with_compass_finding(log, inst, label, receivers),
                self._no_date_finding(log, inst, label),
            ):
                if extra is not None:
                    findings.append(extra)
        whole = (
            self._origin_height_finding(log, receivers[0]),
            self._worse_receiver_finding(log, receivers),
            self._primary_changes_finding(log, receivers),
            _heading_missing(log, receivers),
        )
        return findings + [f for f in whole if f is not None]

    def _primary_changes_finding(self, log: FlightLog, receivers: list[int]) -> Finding | None:
        """The autopilot went to and fro between two receivers in flight (GPS.U marks the one in use)."""
        used = [i for i in receivers if "U" in log.fields("GPS") and log.series("GPS", "U", i)[1].any()]
        if len(used) != 2:
            return None
        tracks = [log.series_many("GPS", ["U", "Lat", "Lng", "Status"], i) for i in used]
        t, (use, lat, lng, status) = tracks[0]
        turned = np.flatnonzero(np.diff(use > 0)) + 1
        flying = log.flying_mask(t[turned])
        turned = turned if flying is None else turned[flying]
        if turned.size < PRIMARY_CHANGES:
            return None
        other = tracks[1]
        near = np.clip(np.searchsorted(other[0], t[turned]), 0, other[0].size - 1)
        both = (status[turned] >= FIX_3D) & (other[1][3][near] >= FIX_3D)
        north = lat[turned] - other[1][1][near]
        east = (lng[turned] - other[1][2][near]) * np.cos(np.radians(lat[turned]))
        apart = np.hypot(north, east)[both] * METERS_PER_DEG
        share = float(np.mean(use > 0))
        by_satellites = log.params.get("GPS_AUTO_SWITCH") == 1
        names = [f"GPS{i + 1}" for i in used]
        return make_finding(
            self.id,
            Severity.INFO,
            f"The GPS in use changed {turned.size} times in flight",
            f"Between t={t[turned[0]]:.1f}s and t={t[turned[-1]]:.1f}s the autopilot went to and fro between {names[0]} ({share:.0%} of the "
            f"log) and {names[1]}."
            + (
                " With GPS_AUTO_SWITCH 1 it takes the receiver with the better fix or more satellites, so two that see about the same "
                "swap places."
                if by_satellites
                else ""
            )
            + (
                f" At those moments their positions were {np.median(apart):.1f} m apart in the middle and {apart.max():.1f} m at most: that "
                "is the step the position made."
                if apart.size
                else ""
            ),
            recommendation="If the position twitches at these moments, "
            + (
                ""
                if not by_satellites
                else "set GPS_AUTO_SWITCH 4 (keep the primary while it has a 3D fix) and "
                if log.param_name("GPS_PRIMARY") in log.params
                else "set GPS_AUTO_SWITCH 0 (always the first receiver) and "  # 4 and the primary are new in 4.1
            )
            + "check that the GPS position offsets match where the antennas are.",
            time_start_s=float(t[turned[0]]),
            time_end_s=float(t[turned[-1]]),
            message_types=["GPS"],
            samples={
                "changes": float(turned.size),
                "first_receiver_share": round(share, 2),
                **({"largest_step_m": round(float(apart.max()), 1)} if apart.size else {}),
            },
        )

    def _worse_receiver_finding(self, log: FlightLog, receivers: list[int]) -> Finding | None:
        """One of two receivers rates its own speed too poor for the EKF while the other, under the same sky, is good."""
        reported = [i for i in receivers if i in log.instances("GPA")]
        if len(reported) != 2:
            return None
        rated: list[tuple[float, float, float, int]] = []
        for inst in reported:
            t, (hacc, sacc) = log.series_many("GPA", ["HAcc", "SAcc"], inst)
            tg, (nsats, status) = log.series_many("GPS", ["NSats", "Status"], inst)
            t, hacc, sacc = _in_flight(log, t, hacc, sacc)
            tg, nsats, status = _in_flight(log, tg, nsats, status)
            if min(t.size, tg.size) < 20 or float(np.mean(status >= FIX_3D)) < 0.5:
                return None  # a receiver without a fix is told by the fix finding
            rated.append((float(np.median(sacc)), float(np.median(hacc)), float(np.median(nsats)), inst))
        good, poor = sorted(rated)
        fixed = (
            f"GPS_AUTO_SWITCH, {primary}"
            if (primary := log.param_name("GPS_PRIMARY")) in log.params  # new in 4.1
            else "GPS_AUTO_SWITCH 0, always the first receiver"
            if good[3] == 0
            else "GPS_AUTO_SWITCH 3 in firmware 4.0; before that, plug it in as the first receiver"
        )
        ekf = "EKF2" if flies_on_ekf2(log) else "EKF3"
        prefix = f"EK{ekf[-1]}"
        limit = PAIR_POOR_SACC * (log.params.get(f"{prefix}_CHECK_SCALE") or 100.0) / 100.0
        if not 0.0 < good[0] <= limit < poor[0] or good[0] >= PAIR_RATIO * poor[0]:
            return None
        checked = int(log.params.get(f"{prefix}_GPS_CHECK", GPS_CHECK_SPEED)) & GPS_CHECK_SPEED
        starts = f"{ekf} does not start on a GPS worse than {limit:g} m/s, and a" if checked else "A"
        return make_finding(
            self.id,
            Severity.WARN,
            f"GPS{poor[3] + 1} {PAIR_TITLE} GPS{good[3] + 1}",
            f"In flight GPS{poor[3] + 1} rated its own speed good to {poor[0]:.1f} m/s and its position to {poor[1]:.1f} m "
            f"(medians of GPA.SAcc and HAcc, {poor[2]:.0f} satellites), GPS{good[3] + 1} to {good[0]:.1f} m/s and {good[1]:.1f} m "
            f"({good[2]:.0f} satellites). Both see the same sky, so what is wrong is at that receiver: its antenna, its place on the "
            f"craft or noise near it. {starts} switch to this one moves "
            "the position.",
            recommendation=f"Let the autopilot use GPS{good[3] + 1} until this is cured ({fixed}). Swap the places of the two receivers: if the poor accuracy moves with the unit, replace "
            "it; if it stays at the place, look for the electronics that radiate there (video transmitter, companion computer, "
            "camera, ESC wires) or for what covers the antenna.",
            # A property of the installation, not an event: no time.
            message_types=["GPA", "GPS"],
            samples={
                "gps_instance": poor[3],
                "median_sacc_ms": round(poor[0], 2),
                "other_median_sacc_ms": round(good[0], 2),
                "median_hacc_m": round(poor[1], 2),
                "other_median_hacc_m": round(good[1], 2),
            },
        )

    def _origin_height_finding(self, log: FlightLog, inst: int) -> Finding | None:
        """Armed with an EKF height that is wrong by as much as the receiver's altitude moved since the origin was set."""
        if log.params.get("EK3_SRC1_POSZ") != 3 or flies_on_ekf2(log):
            return None
        origins = [
            (float(r["timestamp"]), float(r["Alt"]))
            for r in log.get("ORGN")
            if r.get("Type") == 0 and "Alt" in r
        ]
        t, (alt, status) = log.series_many("GPS", ["Alt", "Status"], inst)
        tb, baro = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
        th, rel_home = log.series("POS", "RelHomeAlt")
        if not t.size or not tb.size:
            return None
        for armed_at, _ in log.armed_intervals():
            k = max(int(np.searchsorted(t, armed_at, side="right")) - 1, 0)
            # The records of one arming carry times a few hundredths of a second apart.
            origin = next((a for at, a in reversed(origins) if at <= armed_at + 0.5), None)
            if origin is None or status[k] < FIX_3D:
                continue
            seen = float(np.interp(armed_at, tb, baro))
            off = float(alt[k]) - origin - seen
            above_home = rel_home[(th >= armed_at) & (th <= armed_at + 1.0)]
            if (
                abs(off) < ORIGIN_OFF_M
                or not above_home.size
                or abs(float(np.median(above_home))) < ORIGIN_OFF_M
            ):
                continue
            way = "below" if off < 0 else "above"
            return make_finding(
                self.id,
                Severity.WARN,
                ORIGIN_TITLE,
                f"As the vehicle was armed at t={armed_at:.1f}s the receiver gave an altitude of {alt[k]:.0f} m, while the EKF origin had been set at "
                f"{origin:.0f} m and the barometer read {seen:.0f} m: the GPS height is {abs(off):.0f} m {way} where the vehicle stands. "
                "EK3_SRC1_POSZ is 3 (GPS), so the EKF takes its height from that receiver, and a height above the origin or home is "
                f"flown {abs(off):.0f} m too {'high' if off < 0 else 'low'}. The receiver's altitude changes like that when an RTK base sends another or a wrong "
                "position for itself, or when the origin was set on a poor fix.",
                recommendation="Compare the altitude shown with the real one before each takeoff. Enter the base station's surveyed position, height "
                "included, and restart the autopilot after the RTK fix has settled. The barometer (EK3_SRC1_POSZ = 1) does not have this fault.",
                time_start_s=armed_at,
                time_end_s=armed_at,
                message_types=["GPS", "ORGN", "BARO", "PARM"],
                samples={
                    "gps_alt_m": round(float(alt[k]), 1),
                    "origin_alt_m": round(origin, 1),
                    "baro_height_m": round(seen, 1),
                    "height_error_m": round(off, 1),
                    "threshold_m": ORIGIN_OFF_M,
                },
            )
        return None

    def _no_date_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """A receiver that gave a position and the time of week all flight, but never the week."""
        t, (week, tow, status) = log.series_many("GPS", ["GWk", "GMS", "Status"], inst)
        t, week, tow, status = _in_flight(log, t, week, tow, status)
        fixed = status >= FIX_3D
        kind = log.param(f"GPS{inst + 1}_TYPE", "GPS_TYPE" if inst == 0 else "GPS_TYPE2")
        if kind == GPS_TYPE_MAV:
            return None  # HIL_GPS carries no week (AP_GPS_MAV.cpp)
        if not fixed.any() or np.any(week[fixed] != 0) or not np.all(tow[fixed] > 0):
            return None
        return make_finding(
            self.id,
            Severity.WARN,
            f"{label} gives no date (GPS week 0)",
            f"{label} held a 3D fix and sent the time of week, but its week number stayed 0 for the whole flight. "
            "ArduPilot takes no date from such a receiver, so logs carry a wrong date unless another source sets the "
            "clock. The receiver is not sending the message that holds the week: its configuration did not take, or the "
            "module is faulty.",
            recommendation="Let ArduPilot configure the receiver (GPS_AUTO_CONFIG 1), check that both serial wires are "
            "connected, and update the receiver's firmware. Replace the module if the week stays 0.",
            message_types=["GPS"],
            samples={"gps_instance": inst},
        )

    def _stopped_with_compass_finding(
        self, log: FlightLog, inst: int, label: str, receivers: list[int]
    ) -> Finding | None:
        """The receiver and an external compass going silent at the same moment: their shared unit or cable."""
        mags = (log.instances("MAG") or [0]) if "Health" in log.fields("MAG") else []
        silent = _silences(log, inst)
        flying = log.flying_mask(silent)
        if flying is not None:
            silent = silent[flying]
        met: list[tuple[int, int, float, float]] = []
        for last in silent:
            for mag in mags:
                devid, internal = _compass_device(log, mag)
                stops = np.array([]) if internal else _compass_stops(log, mag)
                stops = stops[np.abs(stops - COMPASS_TIMEOUT_S - last) <= STOPPED_TOGETHER_S]
                if stops.size:
                    met.append((mag, devid, float(last), float(stops[0])))
                    break
        if not met:
            return self._receivers_stopped_finding(log, inst, receivers, silent, mags)
        also = [
            i
            for i in receivers
            if i != inst and (np.abs(_silences(log, i) - met[0][2]) <= STOPPED_TOGETHER_S).any()
        ]
        if also and min(also) < inst:
            return None  # told with the receiver listed before it
        f = self._stopped_finding(log, inst, label, receivers, also, *met[0])
        if len(met) > 1:
            f.explanation += (
                f" They stopped together again at t={', '.join(f'{x[2]:.1f}' for x in met[1:])}s."
            )
            f.evidence.samples["times_together"] = len(met)
            f._repeats_s = [x[2] for x in met[1:]]
        return f

    def _receivers_stopped_finding(
        self, log: FlightLog, inst: int, receivers: list[int], silent: np.ndarray, mags: list[int]
    ) -> Finding | None:
        """Two receivers going silent at the same moment, the compass not with them: the supply or bus they share."""
        pairs = [
            (float(last), i)
            for last in silent
            for i in receivers
            if i > inst and (np.abs(_silences(log, i) - last) <= STOPPED_TOGETHER_S).any()
        ]
        if not pairs:
            return None
        last, other = pairs[0]
        backs = []
        for i in (inst, other):
            t, status = log.series("GPS", "Status", i)
            backs.append(min(t[(t > last + STOPPED_TOGETHER_S) & (status >= FIX_3D)], default=None))
        back = None if None in backs else float(max(b for b in backs if b is not None))
        end = back if back is not None else float(log.times("GPS")[-1])
        later = [
            (float(s), m)
            for m in mags
            if not _compass_device(log, m)[1]
            for s in _compass_stops(log, m)
            if last < s <= end
        ]
        return make_finding(
            self.id,
            Severity.CRITICAL,
            f"GPS{inst + 1} and GPS{other + 1} {STOPPED_TITLE}",
            f"Both receivers sent their last positions at t={last:.1f}s, within {STOPPED_TOGETHER_S:.0f} s of each other, and then nothing for at "
            f"least {GPS_TIMEOUT_S:.0f} s; "
            + (f"both were back at t={back:.1f}s. " if back is not None else f"{NOT_BACK_NOTE}. ")
            + (f"Compass {later[0][1] + 1} fell silent at t={later[0][0]:.1f}s. " if later else "")
            + "Two receivers are two units, so one unit or its cable does not explain it: look at the supply, the hub or the bus they "
            "have in common. Sensors that stop at once point to what they share, not to interference or the sky view.",
            recommendation="Find what feeds both receivers (a regulator, a hub, the autopilot's peripheral supply), add up what hangs on it "
            "(telemetry radio, rangefinder, compass) against what it can deliver, and check its connectors: wiggle the wiring with the vehicle "
            "powered and watch both receivers for a dropout.",
            time_start_s=last,
            time_end_s=end,
            message_types=["GPS", "MAG"] if later else ["GPS"],
            samples={"gps_instance": inst, "other_gps": other, "times_together": len(pairs)},
        )

    def _stopped_finding(
        self,
        log: FlightLog,
        inst: int,
        label: str,
        receivers: list[int],
        also: list[int],
        mag: int,
        devid: int,
        last: float,
        stop: float,
    ) -> Finding:
        t, status = log.series("GPS", "Status", inst)
        tm, health = log.series("MAG", "Health", mag if log.instances("MAG") else None)
        fixed, healthy = t[(t > last) & (status >= FIX_3D)], tm[(tm > stop) & (health > 0)]
        back = max(float(fixed[0]), float(healthy[0])) if fixed.size and healthy.size else None
        names = ", ".join([label, *(f"GPS{i + 1}" for i in also)])
        nodes = [m for m in (GPS_NODE_RE.match(str(r.get("Message", ""))) for r in log.get("MSG")) if m]
        node = next((int(m.group(2)) for m in nodes if int(m.group(1)) == inst + 1), None)
        shared = node is not None and devid & 7 == DEVID_BUS_CAN and devid >> 8 & 0xFF == node
        f = make_finding(
            self.id,
            Severity.CRITICAL,
            f"{names} and compass {STOPPED_TITLE}",
            f"{names} sent {'their last positions' if also else 'its last position'} at t={last:.1f}s and compass {mag + 1} its last reading within "
            f"{max(abs(stop - COMPASS_TIMEOUT_S - last), 0.1):.1f} s of that. {'Each' if also else 'The'} receiver then sent nothing for at least "
            f"{GPS_TIMEOUT_S:.0f} s; "
            + (f"both were back at t={back:.1f}s. " if back is not None else f"{NOT_BACK_NOTE}. ")
            + (
                "Two receivers are two units, so one unit or its cable does not explain it: look at the supply, the hub or the bus they "
                "have in common. "
                if also
                else f"Both are the same CAN node ({node}), one unit on one cable. "
                if shared
                else "The two usually share one mast unit, one cable and one supply. "
            )
            + "Sensors that stop at once point to what they share, not to interference or the sky view.",
            recommendation=(
                "Find what feeds both receivers (a regulator, a hub, the autopilot's peripheral supply) and check it, its connectors and "
                "the common bus: wiggle the wiring with the vehicle powered and watch all of them for a dropout."
                if also
                else "Check the cable, the connectors and the supply of the combined GPS and compass unit: wiggle the "
                "cable with the vehicle powered and watch both for a dropout. Replace the cable before the unit."
            ),
            time_start_s=last,
            time_end_s=back if back is not None else float(t[-1]),
            message_types=["GPS", "MAG"],
            samples={
                "gps_instance": inst,
                "compass": mag + 1,
                **({"can_node": node} if shared and node else {}),
            },
        )
        if len(receivers) > 1:
            self._downgrade_if_covered(log, f, inst, receivers)
        return f

    @staticmethod
    def _receiver_param(log: FlightLog, inst: int, name: str) -> str:
        """``GPS2_GNSS_MODE``, or ``GPS_GNSS_MODE2`` before 4.6 renamed the per-receiver parameters."""
        return log.param_name(f"GPS{inst + 1}_{name}", f"GPS_{name}{inst + 1 if inst else ''}")

    def _rate_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """The receiver updating too slowly for AP_GPS's health test (GPA.Delta, 4.x)."""
        if not log.has("GPA") or inst not in (log.instances("GPA") or [0]):
            return None
        t, delta = log.series("GPA", "Delta", inst if log.instances("GPA") else None)
        if t.size < 20:
            return None
        bad = _timing_unhealthy(delta)
        armed = log.armed_mask(t)
        if armed is not None:
            t, delta, bad = t[armed], delta[armed], bad[armed]
        if t.size < 20:
            return None
        share = float(np.mean(bad))
        med = float(np.nanmedian(delta))
        if share < GPS_SLOW_SHARE:
            return self._late_frames_finding(log, inst, label, t, delta, bad, med)
        return make_finding(
            self.id,
            Severity.WARN,
            f"{label} updates too slowly for the autopilot",
            f"{label} delivered a position every {med:.0f} ms ({1000.0 / med:.1f} Hz, median GPA.Delta) while armed. "
            f"ArduPilot treats a receiver as unhealthy when frames arrive more than {GPS_MAX_DELTA_MS:.0f} ms apart "
            f"twice in a row or average {GPS_AVG_DELTA_MAX_MS:.0f} ms or more (it expects 5 Hz); by that rule it was "
            f"unhealthy for {share * 100:.0f}% of the armed time.",
            recommendation=(
                "Set the receiver to 5 Hz or faster. ArduPilot configures u-blox receivers itself "
                f"({self._receiver_param(log, inst, 'RATE_MS')}, "
                "GPS_AUTO_CONFIG) but not plain NMEA ones (GPS type 5), which must be set up with the maker's tool; enabling fewer "
                f"constellations ({self._receiver_param(log, inst, 'GNSS_MODE')}) can also restore the rate."
            ),
            # A share of the whole armed time, not an event: no time, so it does not lead the report.
            message_types=["GPA"],
            samples={"median_delta_ms": round(med), "unhealthy_share": round(share, 2)},
        )

    def _late_frames_finding(
        self,
        log: FlightLog,
        inst: int,
        label: str,
        t: np.ndarray,
        delta: np.ndarray,
        bad: np.ndarray,
        med: float,
    ) -> Finding | None:
        """Short bursts of the same timing failure, or late frames the EKF rejected position after."""
        late = t[delta > GPS_MAX_DELTA_MS]
        onsets = _ekf_position_onsets(log)
        followed = [float(g) for g in late if np.any((onsets >= g) & (onsets <= g + LATE_EKF_FOLLOW_S))]
        ekf_linked = len(followed) >= LATE_EKF_MIN and 2 * len(followed) >= onsets.size
        if not bad.any() and not ekf_linked:
            return None
        starts = ([float(t[bad][0])] if bad.any() else []) + (followed[:1] if ekf_linked else [])
        text = (
            f"{label} delivered a position every {med:.0f} ms ({1000.0 / med:.2f} Hz, median GPA.Delta) while armed, "
            f"at the edge of the 5 Hz ArduPilot expects, and {late.size} frames came more than "
            f"{GPS_MAX_DELTA_MS:.0f} ms after the last."
        )
        if bad.any():
            text += (
                f" Each late frame raises the firmware's running average of the gap; it reached "
                f"{GPS_AVG_DELTA_MAX_MS:.0f} ms or two late frames came in a row, so the autopilot counted {label} as "
                f"unhealthy, first at t={t[bad][0]:.1f}s."
            )
        if ekf_linked:
            when = ", ".join(f"{g:.1f}" for g in followed[:6])
            text += (
                f" Within {LATE_EKF_FOLLOW_S:.1f} s of {len(followed)} late frames (t={when}s) the EKF's position "
                f"test ratio rose above {WARN_RATIO:.1f}: the position jumps it rejected came from those frames."
            )
        return make_finding(
            self.id,
            Severity.WARN,
            f"{label} update rate dropped below the autopilot's health limit",
            text,
            recommendation=(
                "Make the receiver deliver 5 Hz with margin: enable fewer constellations "
                f"({self._receiver_param(log, inst, 'GNSS_MODE')}, or the "
                "maker's tool for a receiver ArduPilot does not configure) so its processor keeps up, or set a "
                "higher rate where it supports one."
            ),
            message_types=["GPA", "XKF4"] if ekf_linked else ["GPA"],
            time_start_s=min(starts),
            time_end_s=float(t[bad][-1]) if bad.any() else followed[-1],
            samples={
                "median_delta_ms": round(med),
                "late_frames": int(late.size),
                "unhealthy_frames": int(bad.sum()),
                "late_frames_before_ekf_rejection": len(followed),
                "ekf_rejections_linked": int(ekf_linked),
            },
        )

    def _rtk_float_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """An RTK receiver that flew at least RTK_FLOAT_SHARE of the time on a float solution."""
        t, status = log.series("GPS", "Status", inst if log.instances("GPS") else None)
        if not t.size:
            return None
        t, status = _in_flight(log, t, status)
        loose = status == GPS_RTK_FLOAT
        if not t.size or float(loose.mean()) < RTK_FLOAT_SHARE:
            return None
        share, fixed = float(loose.mean()), float((status == GPS_RTK_FIXED).mean())
        return make_finding(
            self.id,
            Severity.INFO,
            f"{label} RTK stayed at float for {share * 100:.0f}% of the flight",
            f"{label} had a float RTK solution (GPS.Status 5) for {share * 100:.0f}% of the flight and a fixed one (6) for "
            f"{fixed * 100:.0f}%. Only a fixed solution is good to a few centimetres; a float one can be off by some "
            "decimetres and drifts, so a landing or a return misses its point by about as much.",
            recommendation="Wait for RTK Fixed before arming when the landing point matters. If it does not come, check the "
            "stream of corrections (GPS.HDop, NSats and the ground station's RTK page), the base station's position and sky "
            "view, and noise near the antenna.",
            time_start_s=float(t[loose][0]),
            time_end_s=float(t[loose][-1]),
            message_types=["GPS"],
            samples={"float_share": round(share, 2), "fixed_share": round(fixed, 2)},
        )

    def _accuracy_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """The receiver's own horizontal accuracy (GPA.HAcc) outside EKF3's start limit in flight."""
        if not log.has("GPA") or inst not in (log.instances("GPA") or [0]):
            return None
        t, hacc = log.series("GPA", "HAcc", inst if log.instances("GPA") else None)
        if t.size < 20:
            return None
        t, hacc = _in_flight(log, t, hacc)
        reported = hacc < HACC_NOT_REPORTED_M
        if not reported.any():
            return None
        scale = float(log.params.get("EK3_CHECK_SCALE", 100.0) or 100.0) / 100.0
        limit = EKF_HACC_LIMIT_M * EKF_ALIGNED_HYSTERESIS * scale
        run = longest_run_above(t, np.where(reported, hacc, 0.0), limit)
        if run < HACC_MIN_DURATION_S:
            return None
        bad = reported & (hacc > limit)
        worst = float(np.nanmax(hacc[reported]))
        return make_finding(
            self.id,
            Severity.WARN,
            f"{label} reported poor accuracy in flight",
            f"In flight {label} rated its own horizontal accuracy (GPA.HAcc) worse than {limit:.1f} m for up to "
            f"{run:.0f} s at a time, peaking at {worst:.0f} m. EKF3 starts using a GPS only within 5 m and holds "
            "it to 1.3 times that once in use (EK3_CHECK_SCALE scales both); a position this loose pulls the "
            "EKF's position and, when GPS is the height source, its height.",
            recommendation=(
                "Look for interference near the GPS (power wiring, ESCs, video transmitters, a USB3 or SD-card "
                "source), the antenna's view of the sky and its ground plane; compare GPA.HAcc with NSats."
            ),
            time_start_s=float(t[bad][0]) if bad.any() else None,
            time_end_s=float(t[bad][-1]) if bad.any() else None,
            message_types=["GPA"],
            samples={"longest_s": round(run, 1), "peak_hacc_m": round(worst, 1), "limit_m": round(limit, 2)},
        )

    def _drift_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """The position wandered off while the same receiver's velocity stood still, in a mode that follows the position."""
        if log.meta.vehicle_kind == "plane":
            return None
        t, (status, lat, lng, speed, course) = log.series_many(
            "GPS", ["Status", "Lat", "Lng", "Spd", "GCrs"], inst
        )
        flying = log.flying_mask(t)
        if t.size < 20 or flying is None:
            return None
        fixed = (status >= FIX_3D) & (lat != 0)
        if not fixed.any():
            return None
        dt = np.r_[0.0, np.diff(t)]
        first = int(np.argmax(fixed))
        track = (
            np.array([lat - lat[first], (lng - lng[first]) * np.cos(np.radians(lat[first]))]) * METERS_PER_DEG
        )
        velocity = speed * np.array([np.cos(np.radians(course)), np.sin(np.radians(course))])
        flown = np.cumsum((velocity + np.c_[velocity[:, :1], velocity[:, :-1]]) / 2 * dt, axis=1)
        back = np.searchsorted(t, t - DRIFT_WINDOW_S)
        broken = np.r_[0, np.cumsum(~fixed | (dt > 1.0))]
        own = track - flown
        drift = np.hypot(*(own - own[:, back]))
        judged = flying & (t - t[0] > DRIFT_WINDOW_S) & (broken[1:] == broken[back])
        judged &= np.hypot(*(flown - flown[:, back])) < DRIFT_M
        judged &= log.mode_mask(t, {n for n, name in COPTER_MODES.items() if name in GPS_MODES})
        if "U" in log.fields("GPS"):
            judged &= log.series("GPS", "U", inst)[1] > 0
        hit = judged & (drift >= DRIFT_M)
        if not hit.any():
            return None
        worst = int(np.argmax(np.where(judged, drift, 0.0)))
        at = float(t[worst])
        ta, hacc = log.series("GPA", "HAcc", inst if log.instances("GPA") else None)
        since = at - DRIFT_WINDOW_S
        before, during = hacc[(ta >= since - DRIFT_BEFORE_S) & (ta < since)], hacc[(ta >= since) & (ta <= at)]
        rated = [float(np.median(before)), float(np.max(during))] if before.size and during.size else []
        worse = bool(rated) and rated[0] > 0 and DRIFT_WORSE * rated[0] <= rated[1] < HACC_NOT_REPORTED_M
        return make_finding(
            self.id,
            Severity.WARN if worse or drift[worst] >= DRIFT_WARN_M else Severity.INFO,
            f"{label} {DRIFT_TITLE}",
            f"Up to t={at:.1f}s the {label} position moved {drift[worst]:.0f} m further within {DRIFT_WINDOW_S:.0f} s than the velocity of the same receiver "
            f"(GPS.Spd, GPS.GCrs) accounts for, which is {np.hypot(*(flown[:, worst] - flown[:, back[worst]])):.1f} m. The velocity comes from "
            "the Doppler shift and is hard to disturb; reflected or weak signals shift the position. The autopilot was holding a position, so the "
            "craft follows such a drift, and to the pilot it flies off by itself."
            + (
                f" The receiver noticed: its accuracy went from {rated[0]:.1f} to {rated[1]:.1f} m (GPA.HAcc)."
                if worse
                else ""
            ),
            recommendation="Keep away from buildings, trees and metal at take-off and in low flight, and give the antenna a clear view of the sky "
            "away from the radio, video and USB 3 parts. Fly in AltHold or Stabilize when it wanders.",
            time_start_s=float(t[hit][0]) - DRIFT_WINDOW_S,
            time_end_s=float(t[hit][-1]),
            message_types=["GPS", "GPA"],
            samples={
                "drift_m": round(float(drift[worst]), 1),
                "window_s": DRIFT_WINDOW_S,
                **({"hacc_before_m": round(rated[0], 2), "hacc_peak_m": round(rated[1], 2)} if rated else {}),
            },
        )

    def _altitude_runaway_finding(
        self, log: FlightLog, inst: int, label: str, receivers: list[int]
    ) -> Finding | None:
        """A receiver that still claims a 3D fix while its altitude leaves the barometer's."""
        tb, baro = log.series("BARO", "Alt", 0 if log.instances("BARO") else None)
        if tb.size < 20:
            return None

        def change(i: int) -> tuple[np.ndarray, np.ndarray]:
            t, (alt, status) = log.series_many("GPS", ["Alt", "Status"], i)
            t, alt, status = _in_flight(log, t, alt, status)
            fixed = (status >= FIX_3D) & np.isfinite(alt)
            t, off = t[fixed], alt[fixed] - np.interp(t[fixed], tb, baro)
            return t, np.abs(off - off[np.searchsorted(t, t - ALT_RUNAWAY_WINDOW_S)]) if t.size else off

        t, moved = change(inst)
        if t.size < 20 or longest_run_above(t, moved, ALT_RUNAWAY_M) < LOSS_MIN_DURATION_S:
            return None
        k = int(np.argmax(moved > ALT_RUNAWAY_M))
        for i in receivers:
            to, mo = change(i) if i != inst else (t[:0], moved[:0])
            if to.size and np.interp(t[k], to, mo) > ALT_RUNAWAY_M / 2:
                return None  # two receivers left the barometer together: the barometer is the odd one out
        ivs = intervals_above(t, moved, ALT_RUNAWAY_M)
        start = max(float(t[k]) - ALT_RUNAWAY_WINDOW_S, float(t[0]))
        ta, acc = log.series("GPA", "SAcc", inst if log.instances("GPA") else None)
        fused = log.params.get("EK3_SRC1_POSZ") == 3
        peak = float(moved.max())
        end = float(ivs[-1].end_s)
        # Old builds log GPA with zeros when the receiver reports no accuracy.
        near = acc[(ta >= t[k] - ALT_RUNAWAY_WINDOW_S) & (ta <= end) & (acc > 0)]
        worst = float(near.max()) if near.size else None
        stepped = gps_position_step(log, inst, float(t[k]) - ALT_RUNAWAY_WINDOW_S, end) or 0.0
        rated_bad = worst is not None and worst > ALT_DOUBT_SACC
        doubted = rated_bad or stepped >= GPS_STEP_M
        # A receiver began to go wrong when its speed accuracy was last good for a whole second.
        good = intervals_above(ta[ta <= t[k]], -acc[ta <= t[k]], -SPEED_ACC_BAD, LOSS_MIN_DURATION_S)
        if doubted and good:
            start = good[-1].end_s
        samples: dict[str, float] = {
            "max_change_m": round(peak),
            "threshold_m": ALT_RUNAWAY_M,
            "window_s": ALT_RUNAWAY_WINDOW_S,
            "height_source": int(fused),
        }
        ekf = "EKF2" if flies_on_ekf2(log) else "EKF3"
        if worst is None or stepped >= GPS_STEP_M:
            samples["position_step_m"] = round(stepped, 1)
        if worst is not None:
            samples["worst_speed_accuracy_mps"] = round(worst, 2)
        return make_finding(
            self.id,
            Severity.CRITICAL if fused and doubted else Severity.WARN,
            f"{label} {ALT_RUNAWAY_TITLE if doubted else ALT_APART_TITLE}",
            f"{label} still reported a 3D fix, but within {ALT_RUNAWAY_WINDOW_S:.0f} s its altitude moved up to "
            f"{peak:.0f} m against the barometer (first past {ALT_RUNAWAY_M:.0f} m at t={t[k]:.1f}s). The aircraft "
            "cannot have moved for one sensor and not for the other: "
            + (
                "most likely the receiver's solution was wrong, because in that time "
                + (
                    f"it rated its own speed accuracy at {worst:.1f} m/s (GPA.SAcc; {ekf} calls it bad above "
                    f"{ALT_DOUBT_SACC:.1f})"
                    if rated_bad
                    else f"its position stepped {stepped:.0f} m further than its own speed allows"
                )
                + ", as with jamming, a blocked antenna or a failing receiver. "
                if doubted
                else (
                    f"one of them was wrong, and the log does not say which. The receiver rated its own speed accuracy at "
                    f"{worst:.1f} m/s or better all that time (GPA.SAcc; {ekf} calls it bad above {ALT_DOUBT_SACC:.1f}), so the "
                    "receiver saw nothing wrong with itself: look at the barometer first. "
                    if worst is not None
                    else "one of them was wrong, and the log does not say which, because it holds no accuracy from the receiver. "
                )
            )
            + (
                "EK3_SRC1_POSZ is 3 (GPS), so EKF3 took its height from this receiver"
                + (" and any height-controlled mode followed the error." if doubted else ".")
                if fused
                else f"{ekf} took its height from another source"
                + (", but GPS velocity and position came from the same solution." if doubted else ".")
            ),
            recommendation=(
                "Use the barometer (or a rangefinder) as the height source, EK3_SRC1_POSZ = 1, unless an RTK fix is "
                "guaranteed for the whole flight. "
                if fused and doubted
                else ""
            )
            + (
                ""
                if doubted
                else "Check the barometer: its opening must be free (no tape, glue or water), covered with open-cell foam and out of "
                "the airflow of the propellers and the flight. A closed body needs a vent. "
            )
            + (
                ""
                if worst is not None and not doubted
                else "Find what degraded the receiver: check satellite count and GPA accuracy around this time, the antenna "
                "and its cable, and radio transmitters or jamming near the site."
            ),
            time_start_s=start,
            time_end_s=end,
            message_types=["GPS", "BARO"],
            samples=samples,
        )

    def _vz_lag_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """The receiver's vertical velocity trailing its own altitude (GPS.VZ against GPS.Alt)."""
        wins = _vz_lag_windows(log, inst)
        if len(wins) < VZ_LAG_MIN_WINDOWS:
            return None
        lags = np.array([w[2] for w in wins])
        low = float(lags.min())
        if low < VZ_LAG_WARN_S:
            return None
        med = float(np.median(lags))
        fused = (
            " EK3_SRC1_VELZ is 3 (GPS), so EKF3 fuses that vertical velocity."
            if log.params.get("EK3_SRC1_VELZ") == 3
            else ""
        )
        # GPS.U: whether this receiver is the one in use (primary_sensor, AP_GPS.cpp Write_GPS).
        in_use = ""
        samples: dict[str, float] = {}
        tu, used = log.series("GPS", "U", inst)
        if len(log.instances("GPS")) > 1 and used.size:
            _, used = _in_flight(log, tu, used)
            if used.size:
                share = float(np.mean(used > 0))
                samples["in_use_share"] = round(share, 2)
                in_use = f" {label} was the receiver in use (GPS.U) for {share * 100:.0f}% of the flight."
        return make_finding(
            self.id,
            Severity.WARN,
            f"{label} {VZ_LAG_TITLE} by {med:.1f} s",
            f"In {len(wins)} windows of flight with vertical motion, {label}'s vertical velocity (GPS.VZ) "
            f"matched the climb rate of its own altitude (GPS.Alt) best when shifted {low:.2f}-"
            f"{float(lags.max()):.2f} s later (median {med:.2f} s, correlation {VZ_LAG_MIN_CORR} or better). "
            "A receiver's velocity normally lines up with its altitude within a sample. ArduPilot's EKF "
            "gives a GPS sample's position and velocity one delay (the receiver's DELAY_MS parameter, "
            "else the driver's own), so while it uses this receiver it takes the vertical velocity about "
            f"{med:.1f} s late and no delay setting can correct it; a late vertical velocity pulls the "
            f"height estimate behind the real climb and can make altitude hold oscillate.{fused}{in_use} "
            "This compares the receiver with itself: a device that delayed its altitude and velocity "
            "alike would not show here.",
            recommendation=(
                "Check what sits between the receiver and the autopilot (a RemoteID or other module that "
                "relays GPS data, a protocol converter) and connect the receiver directly or replace it. "
                "Until then, EK3_SRC1_VELZ = 0 stops EKF3 using GPS vertical velocity."
            ),
            # A property of the receiver over the whole flight, not an event: no time.
            message_types=["GPS"],
            samples={
                "median_lag_s": round(med, 2),
                "min_lag_s": round(low, 2),
                "windows": len(wins),
                "threshold_s": VZ_LAG_WARN_S,
                **samples,
            },
        )

    @staticmethod
    def _downgrade_if_covered(log: FlightLog, f: Finding, inst: int, receivers: list[int]) -> None:
        """CRITICAL -> WARN when another receiver held a 3D fix across the whole window."""
        if f.severity != Severity.CRITICAL:
            return
        # Only true when the autopilot is allowed to switch receivers
        # (GPS_AUTO_SWITCH: 0 = use primary only; default 1 = use best; 2 = blend;
        # 4 = primary while it has 3D fix, else best. Copter-4.6.3 libraries/AP_GPS/AP_GPS.cpp).
        if log.params.get("GPS_AUTO_SWITCH", 1.0) == 0:
            return
        t0, t1 = f.evidence.time_start_s, f.evidence.time_end_s
        for other in receivers:
            if other == inst:
                continue
            times, status = log.series("GPS", "Status", other)
            if t0 is not None and t1 is not None:
                mask = (times >= t0) & (times <= t1)
                times, status = times[mask], status[mask]
            if status.size and bool(np.all(status >= FIX_3D)):
                f.severity = Severity.WARN
                f.explanation += (
                    f" GPS{other + 1} kept a 3D fix throughout, so the autopilot could keep navigating "
                    "on it; this is a fault of one receiver (wiring, antenna, interference), not a loss "
                    "of GPS navigation."
                )
                return

    def _no_fix_no_arming_finding(self, log: FlightLog, inst: int, label: str) -> Finding | None:
        """A receiver without a fix all through a log in which the vehicle would not arm for want of a position."""
        times, (status, sats) = log.series_many("GPS", ["Status", "NSats"], inst)
        refused = [
            str(r.get("Message"))
            for r in log.get("MSG")
            if NO_FIX_REFUSAL.search(str(r.get("Message") or ""))
        ]
        if not refused or not times.size or times[-1] - times[0] < NO_FIX_MIN_S or status.max() >= FIX_3D:
            return None
        # A refusal that names a receiver speaks for that one only.
        own = [
            m for m in refused if (unit := re.search(r"GPS (\d)\b", m)) is None or int(unit[1]) == inst + 1
        ]
        seen = int(np.max(sats))
        return make_finding(
            self.id,
            Severity.WARN,
            f"{label} never achieved a 3D fix",
            f"In the {times[-1] - times[0]:.0f} s of this log the receiver never had a 3D fix, with "
            f"{seen or 'no'} satellite{'' if seen == 1 else 's'} in view at best (GPS.Status, GPS.NSats), and the vehicle was never armed"
            + (f': "{own[0]}"' if own else "")
            + ". Other pre-arm messages about a position, a fence or the heading of the EKF follow from it.",
            recommendation="Test outdoors with a clear view of the sky and wait for the fix: indoors these messages are expected. If there is "
            "still no satellite outside, check the antenna, its cable and what transmits next to it.",
            time_start_s=float(times[0]),
            time_end_s=float(times[-1]),
            message_types=["GPS", "MSG"],
            samples={"max_Status": int(status.max()), "max_NSats": seen, "fix_3d_threshold": FIX_3D},
        )

    def _fix_finding(self, log: FlightLog, inst: int = 0, label: str = "GPS") -> Finding | None:
        times, status = _in_flight(log, *log.series("GPS", "Status", inst))
        if status.size == 0:
            return None

        # Index of the first 3D fix, if any.
        achieved = np.flatnonzero(status >= FIX_3D)
        if achieved.size == 0:
            # Never reached a 3D fix at all.
            worst = safe_max(status) or 0.0
            # A copter flight in none of the modes that need a position does not use the GPS.
            needs_gps = {num for num, name in COPTER_MODES.items() if name in GPS_MODES}
            unused = (
                log.meta.vehicle_kind in ("copter", "heli")
                and bool(log.get("MODE"))
                and not log.mode_mask(times, needs_gps).any()
                # Nor one that asked for such a mode, or had a failsafe that would have used it.
                and not any(
                    r.get("Subsys") in GPS_WANTED_ERR
                    and r.get("ECode")
                    and times[0] <= float(r["timestamp"]) <= times[-1]
                    for r in log.get("ERR")
                )
            )
            return make_finding(
                self.id,
                Severity.INFO if unused else Severity.WARN,
                f"{label} never achieved a 3D fix",
                f"{label} Status never reached {FIX_3D} (3D fix) in the flight ({status.size} samples); "
                f"the best fix type seen was {int(worst)}. Without a 3D fix the GPS cannot "
                "supply usable position to the EKF."
                + (
                    " No mode of this flight uses a position, so the flight itself did not depend on it; Loiter, RTL and "
                    "Auto are refused until there is a fix."
                    if unused
                    else ""
                ),
                recommendation="Check antenna placement and interference; allow more time/clear sky to acquire a fix before flying.",
                time_start_s=float(times[0]) if times.size else None,
                time_end_s=float(times[-1]) if times.size else None,
                message_types=["GPS"],
                samples={
                    "max_Status": int(worst),
                    "min_Status": int(safe_min(status) or 0.0),
                    "fix_3d_threshold": FIX_3D,
                },
            )

        # A 3D fix was achieved; did Status ever drop below 3 afterwards?
        first_fix_i = int(achieved[0])
        first_fix_t = float(times[first_fix_i]) if first_fix_i < times.size else None
        post_times = times[first_fix_i:]
        post_status = status[first_fix_i:]
        switched_off = gps_switched_off(log, post_times)
        post_status = np.where(switched_off, float(FIX_3D), post_status)
        # intervals_above on the *negated* status finds windows where Status < FIX_3D.
        loss_intervals = intervals_above(post_times, -post_status, float(-FIX_3D))
        off_note = (
            f" The pilot's GPS Disable switch had the receiver off for {_seconds(post_times, switched_off):.0f} s; "
            "those windows are not counted."
            if switched_off.any()
            else ""
        )
        if not loss_intervals:
            if not switched_off.any():
                return None
            off_times = post_times[switched_off]
            return make_finding(
                self.id,
                Severity.INFO,
                f"{label} switched off by the pilot in flight",
                f"{label} reported no fix only while the pilot's GPS Disable switch (RCx_OPTION 65) was on, "
                f"{_seconds(post_times, switched_off):.0f} s in all between t={off_times[0]:.1f}s and "
                f"t={off_times[-1]:.1f}s. The firmware logs NO_FIX while that switch is high, whatever the "
                "receiver sees, so this is a commanded GPS outage, not a receiver fault.",
                time_start_s=float(off_times[0]),
                time_end_s=float(off_times[-1]),
                message_types=["GPS", "MSG"],
                samples={"switched_off_s": round(_seconds(post_times, switched_off), 1)},
            )

        min_after = safe_min(post_status) or 0.0
        t0 = loss_intervals[0].start_s
        t1 = loss_intervals[-1].end_s
        longest = longest_run_above(post_times, -post_status, float(-FIX_3D))
        # A receiver that sends nothing leaves one NO_FIX record per GPS_TIMEOUT_S, the first one that long after its
        # last frame, so the outage runs from the last good frame to the next one.
        silence = ""
        period = float(np.median(np.diff(post_times)))
        good = np.flatnonzero(post_status >= FIX_3D)
        spans = [(int(a), int(b), float(post_times[b])) for a, b in zip(good[:-1], good[1:], strict=True)]
        if good[-1] < post_times.size - 1:  # the fix never came back: to the end of that flight
            last = float(post_times[good[-1]])
            stop = next((e for s, e in log.armed_intervals() if s <= last <= e), float(post_times[-1]))
            spans.append((int(good[-1]), post_times.size - 1, max(stop, float(post_times[-1]))))
        t_att = log.times("ATT")
        for a, b, end in spans if not log.is_telemetry else []:
            start = float(post_times[a])
            flew = log.flying_mask(np.array([(start + end) / 2]))
            if (
                (b - a < 2 and post_status[b] >= FIX_3D)
                or end - start - period <= longest
                or (flew is not None and not flew[0])
            ):
                continue
            seen = np.concatenate(([start], t_att[(t_att > start) & (t_att < end)], [end]))
            if t_att.size and np.diff(seen).max() > GPS_TIMEOUT_S - 0.1:
                continue  # the log itself has a gap there
            gaps = np.diff([*post_times[a : b + 1], end])
            longest, t0, t1 = end - start - period, min(t0, start), max(t1, end)
            silence = (
                f"{SILENT_FROM_TXT.format(start)} to t={end:.1f}s, which points to its cable, "
                "connector or supply rather than to the sky view. "
                if gaps[0] > GPS_TIMEOUT_S - 0.1
                and gaps[gaps > GPS_TIMEOUT_S - 0.1].sum() >= (end - start) / 2
                else ""
            )
        lasting = longest >= LOSS_MIN_DURATION_S
        survived = lasting and flew_on_after(log, t1, MODE_REASON_EKF_FAILSAFE)
        return make_finding(
            self.id,
            Severity.CRITICAL if lasting and not survived else Severity.WARN,
            f"{label} lost 3D fix during the flight" if lasting else f"{label} 3D fix dropped out briefly",
            f"{label} first reached a 3D fix at t={first_fix_t:.1f}s but then dropped below 3D "
            f"(Status fell to {int(min_after)}) in {len(loss_intervals)} window(s) between "
            f"t={t0:.1f}s and t={t1:.1f}s, the longest {longest:.1f} s. "
            + silence
            + (
                "Status 0 means that the autopilot received no GPS messages, which a poor view of the sky does not cause. "
                if min_after == 0 and not silence
                else ""
            )
            + (
                "A mid-flight fix loss removes GPS position aiding and can trigger EKF failsafes or position drift."
                if lasting
                else f"No dropout lasted {LOSS_MIN_DURATION_S:.0f} s; the EKF rides through a missing sample or "
                "two on its inertial prediction."
            )
            + (FLEW_ON_TXT if survived else "")
            + off_note,
            recommendation="Before relying on GPS modes again, check the receiver's cable, connector and supply: move them while "
            "you watch the GPS status on the ground. Then look for interference near it (power wiring, ESCs, video transmitters, "
            "radar or other radio modules) and at the antenna's view of the sky.",
            time_start_s=t0,
            time_end_s=t1,
            message_types=["GPS"],
            samples={
                "first_fix_time_s": round(first_fix_t, 1) if first_fix_t is not None else 0.0,
                "min_Status_after_fix": int(min_after),
                "loss_windows": len(loss_intervals),
                "lost_from_s": round(t0, 1),
                "longest_loss_s": round(longest, 1),
                "fix_3d_threshold": FIX_3D,
            },
        )

    def _sats_finding(self, log: FlightLog, inst: int = 0, label: str = "GPS") -> Finding | None:
        times, (nsats, status) = log.series_many("GPS", ["NSats", "Status"], inst)
        times, nsats, status = _in_flight(log, times, nsats, status)
        if nsats.size == 0:
            return None
        if np.isfinite(status).any() and not np.any(status >= FIX_3D):
            # Never a 3D fix in flight (indoors, no sky view, no GPS in use): the fix finding
            # already says so, and a satellite count of 0 adds nothing to it.
            return None
        nmin = safe_min(nsats)
        if nmin is None or nmin >= SATS_WARN:
            return None

        # Dated from the first record under the level the text names, to the last under SATS_WARN.
        low_intervals = intervals_above(times, -nsats, float(-SATS_WARN))
        named = intervals_above(times, -nsats, float(-(SATS_CRIT if nmin < SATS_CRIT else SATS_WARN)))
        t0 = named[0].start_s if named else None
        t1 = low_intervals[-1].end_s if low_intervals else None

        longest_crit = longest_run_above(times, -nsats, float(-SATS_CRIT))
        if nmin < SATS_CRIT and longest_crit >= LOSS_MIN_DURATION_S:
            last = intervals_above(times, -nsats, float(-SATS_CRIT))[-1].end_s
            survived = flew_on_after(log, last, MODE_REASON_EKF_FAILSAFE)
            sev = Severity.WARN if survived else Severity.CRITICAL
            msg = (
                f"{label} satellite count dropped to {int(nmin)} (below {SATS_CRIT}); with this few "
                f"satellites the receiver cannot hold a 3D fix. Min across {nsats.size} samples "
                f"was {int(nmin)}." + (FLEW_ON_TXT if survived else "")
            )
            rec = (
                "Treat GPS position as unreliable. Before GPS-dependent flight check the receiver's cable and supply, the electronics "
                "near it (video transmitters, radar or other radio modules, ESCs) and the antenna's view of the sky."
            )
        elif nmin < SATS_CRIT and (held := _held_low(times, nsats)) is not None:
            sev = Severity.WARN
            msg = (
                f"{label} satellite count was below {SATS_CRIT} in every record from {held[0]:.1f} to {held[1]:.1f} s, with gaps "
                "between the records: the receiver had no usable reception for that long."
            )
            rec = "Check the GPS receiver's cable and supply, its antenna and interference sources."
        elif nmin < SATS_CRIT and (silent := _in_flight(log, _silences(log, inst))[0]).size:
            sev = Severity.WARN
            t0 = float(silent[0])
            msg = (
                f"{label} satellite count reads {int(nmin)} because the receiver had stopped sending: its last frame came at "
                f"t={silent[0]:.1f}s, and the firmware writes one record without satellites after {GPS_TIMEOUT_S:.0f} s of silence. The count "
                "says nothing about the reception."
            )
            rec = "Check the GPS receiver's cable, connector and supply."
        elif nmin < SATS_CRIT:
            sev = Severity.WARN
            msg = (
                f"{label} satellite count dipped to {int(nmin)} (below {SATS_CRIT}) for at most "
                f"{longest_crit:.1f} s, a dropout rather than a loss (none lasted {LOSS_MIN_DURATION_S:.0f} s)."
            )
            rec = "Check the GPS antenna, cable and interference sources if dropouts recur."
        else:
            sev = Severity.WARN
            msg = (
                f"{label} satellite count fell to a low of {int(nmin)} (below {SATS_WARN}); the "
                f"position solution is marginal. Min across {nsats.size} samples was {int(nmin)}."
            )
            rec = (
                "Wait for 6 or more satellites before arming in GPS modes. If the count stays low under an open sky, move the receiver "
                "away from the other electronics (video transmitters, radar or other radio modules, ESCs, power wiring)."
            )

        return make_finding(
            self.id,
            sev,
            f"Low {label} satellite count, min {int(nmin)}",
            msg,
            recommendation=rec,
            time_start_s=t0,
            time_end_s=t1,
            message_types=["GPS"],
            samples={
                "min_NSats": int(nmin),
                "warn_threshold": SATS_WARN,
                "crit_threshold": SATS_CRIT,
            },
        )

    def _hdop_finding(self, log: FlightLog, inst: int = 0, label: str = "GPS") -> Finding | None:
        # HDOP only means something when there's a fix. Drop no-fix sentinel
        # readings (~99.99) so we don't mislabel "no signal" as "poor geometry"
        # (the fix/sats findings already cover the no-fix case). Status comes from the
        # same records; without it, only the sentinel is dropped.
        times, (hdop, status) = log.series_many("GPS", ["HDop", "Status"], inst)
        if hdop.size:
            times, hdop, status = _in_flight(log, times, hdop, status)
            valid = (status >= FIX_3D) & (hdop < HDOP_SENTINEL)
        else:
            times, hdop = _in_flight(log, *log.series("GPS", "HDop", inst))
            valid = hdop < HDOP_SENTINEL
        if hdop.size == 0:
            return None
        times, hdop = times[valid], hdop[valid]
        if hdop.size == 0:
            return None
        hmax = safe_max(hdop)
        if hmax is None or hmax <= HDOP_WARN:
            return None

        longest_crit = longest_run_above(times, hdop, HDOP_CRIT)
        if hmax > HDOP_CRIT and longest_crit >= LOSS_MIN_DURATION_S:
            sev = Severity.CRITICAL
            threshold = HDOP_CRIT
            msg = (
                f"{label} HDOP peaked at {hmax:.1f} (above {HDOP_CRIT:.1f}); horizontal position is "
                "effectively unusable at this dilution. Good HDOP is under ~1.5."
            )
            rec = "Do not trust horizontal position; resolve the cause (sky view, interference, multipath) before GPS flight."
        else:
            sev = Severity.WARN
            threshold = HDOP_WARN
            brief = (
                f" It was above {HDOP_CRIT:.0f} for at most {longest_crit:.1f} s, a dropout rather than lasting "
                "poor geometry."
                if hmax > HDOP_CRIT
                else ""
            )
            msg = (
                f"{label} HDOP peaked at {hmax:.1f} (above {HDOP_WARN:.1f}); satellite geometry is "
                f"poor and the horizontal position is loose. Good HDOP is under ~1.5.{brief}"
            )
            rec = "Aim for HDOP under ~1.5 before arming in GPS modes; improve antenna placement/sky view."

        ivs = intervals_above(times, hdop, threshold)
        t0 = ivs[0].start_s if ivs else None
        t1 = ivs[-1].end_s if ivs else None
        return make_finding(
            self.id,
            sev,
            f"High {label} HDOP, peak {hmax:.1f}",
            msg,
            recommendation=rec,
            time_start_s=t0,
            time_end_s=t1,
            message_types=["GPS"],
            samples={
                "max_HDop": round(hmax, 2),
                "warn_threshold": HDOP_WARN,
                "crit_threshold": HDOP_CRIT,
            },
        )


def _silences(log: FlightLog, inst: int) -> np.ndarray:
    """When a receiver with a fix sent its last frame before AP_GPS gave it up for silent."""
    t, status = log.series("GPS", "Status", inst)
    return t[:-1][(np.diff(t) > GPS_TIMEOUT_S - 0.1) & (status[:-1] >= FIX_3D) & (status[1:] < 2)]


def _compass_stops(log: FlightLog, mag: int) -> np.ndarray:
    """When the compass was taken for unhealthy.

    Copter also writes an ERR record for its first compass. That one alone tells where no MAG is logged while the compass is
    unhealthy (before 4.1, and later with a single compass; 79582_0), and where the readings stutter between two MAG records (89920_0).
    """
    t, health = log.series("MAG", "Health", mag if log.instances("MAG") else None)
    said = [
        float(r["timestamp"])
        for r in log.get("ERR")
        if mag == 0 and (r.get("Subsys"), r.get("ECode")) == ERR_COMPASS_UNHEALTHY and "timestamp" in r
    ]
    return np.sort(np.append(t[1:][(health[1:] == 0) & (health[:-1] > 0)], said))


def _compass_device(log: FlightLog, mag: int) -> tuple[int, bool]:
    """(device id, known to be internal) of the compass logged as MAG instance ``mag`` (priority order)."""
    slots = {
        int(log.params.get(f"COMPASS_DEV_ID{n}", 0) or 0): log.params.get(ext)
        for n, ext in (("", "COMPASS_EXTERNAL"), ("2", "COMPASS_EXTERN2"), ("3", "COMPASS_EXTERN3"))
    }
    own = f"COMPASS_DEV_ID{mag + 1 if mag else ''}"
    devid = int(log.params.get(f"COMPASS_PRIO{mag + 1}_ID", 0) or log.params.get(own, 0) or 0)
    return devid, slots.get(devid) == 0


def gps_switched_off(log: FlightLog, times: np.ndarray) -> np.ndarray:
    """Samples logged while a GPS Disable aux switch was HIGH, from the firmware's announcements."""
    off = np.zeros(times.shape, dtype=bool)
    since: float | None = None
    for rec in log.get("MSG"):
        text, ts = rec.get("Message"), rec.get("timestamp")
        m = GPS_DISABLE_RE.match(text.strip()) if isinstance(text, str) else None
        if m is None or ts is None:
            continue
        if m.group(1) == "HIGH":
            since = float(ts) if since is None else since
        elif since is not None:
            off |= (times >= since) & (times < float(ts))
            since = None
    if since is not None:
        off |= times >= since
    return off


def _other_aiding(log: FlightLog) -> str | None:
    """The non-GPS source the EKF navigated on, unless it also used the GPS.

    From its announcements first, else from XKF4.SS: in flight a relative position with the
    optical-flow takeoff flag in the same sample, never an absolute position, and never the using-GPS flag.
    """
    texts = [t for t in (rec.get("Message") for rec in log.get("MSG")) if isinstance(t, str)]
    if any(USING_GPS_RE.search(t) for t in texts):
        return None
    ss_flow = False
    if log.has("XKF4") and "SS" in log.fields("XKF4"):
        times, ss = log.series("XKF4", "SS")
        ok = np.isfinite(ss)
        times, bits = times[ok], ss[ok].astype(np.int64)
        if np.any((bits >> SS_USING_GPS_BIT) & 1):
            return None
        flying = log.flying_mask(times)
        if flying is not None:
            bits = bits[flying]
        rel_flow = ((bits >> SS_HORIZ_POS_REL_BIT) & 1) & ((bits >> SS_FLOW_TAKEOFF_BIT) & 1)
        ss_flow = bool(rel_flow.any()) and not bool(np.any((bits >> SS_HORIZ_POS_ABS_BIT) & 1))
    for t in texts:
        m = OTHER_AIDING_RE.search(t)
        if m:
            name = m.group(1).removeprefix("fusing ").removeprefix("is using ")
            return RELATIVE if name == "started relative aiding" else name
    return "optical flow" if ss_flow else None


def _seconds(times: np.ndarray, mask: np.ndarray) -> float:
    """Total duration of the masked runs (sample spacing summed)."""
    return sum(iv.duration_s for iv in intervals_above(times, mask.astype(float), 0.5))


def _ekf_position_onsets(log: FlightLog) -> np.ndarray:
    """Times any EKF core's position test ratio (SP) rose above ekf.WARN_RATIO."""
    msg = PREFERRED_MSG if log.has(PREFERRED_MSG) else FALLBACK_MSG if log.has(FALLBACK_MSG) else None
    if msg is None:
        return np.array([])
    onsets: list[float] = []
    for core in log.instances(msg):
        t, sp = log.series(msg, "SP", core)
        high = (sp > WARN_RATIO).astype(int)
        onsets += list(t[1:][np.diff(high) == 1])
    return np.array(sorted(onsets))


def _heading_missing(log: FlightLog, receivers: list[int]) -> Finding | None:
    """The EKF takes its heading from the GPS, and while armed no receiver gave one for longer than EKF3 waits."""
    from .limits import source_set

    p, by_gps = log.params, (YAW_GPS, YAW_GPS_FALLBACK)
    if p.get("AHRS_EKF_TYPE", 3) != 3 or "Yaw" not in log.fields("GPS"):
        return None
    times, yaw = log.series("GPS", "Yaw")
    given = times[yaw != 0]  # Write_GPS logs 0 where gps_yaw_deg has no heading
    if not given.size or not receivers:
        return None
    holes = []
    for a, b in log.armed_intervals():
        edges = np.r_[a, given[(given > a) & (given < b)], min(b, float(times[-1]))]
        holes += [(float(e), float(d)) for e, d in zip(edges[:-1], np.diff(edges), strict=True)]
    holes = [
        (at, long)
        for at, long in holes
        if long > GPS_YAW_LOST_S and p.get(f"EK3_SRC{source_set(log, at)}_YAW") in by_gps
    ]
    if not holes:
        return None
    at, longest = max(holes, key=lambda h: h[1])
    name = f"EK3_SRC{source_set(log, at)}_YAW"
    source = p[name]
    # How far the EKF's heading was off when the GPS gave one again (71308_0: under 1 deg after both holes).
    ta, own = log.series("ATT", "Yaw")
    came = yaw[yaw != 0]
    back = [
        abs(float(wrap_180(own[min(int(np.searchsorted(ta, given[i])), ta.size - 1)] - came[i])))
        for i, end in ((int(np.searchsorted(given, s + long - 0.01)), s + long) for s, long in holes)
        if ta.size
        and i < given.size
        and given[i] <= end + 0.01  # not one that ended with the disarm (74197_0)
    ]
    held = len(back) == len(holes) and max(back) < YAW_HELD_DEG
    fell_back = [
        float(r["timestamp"])
        for r in log.get("MSG")
        if "yaw fallback active" in str(r.get("Message")) and "timestamp" in r
    ]
    covered = source == YAW_GPS_FALLBACK and any(
        s <= t <= s + long + 1.0 for s, long in holes for t in fell_back
    )
    effect = (
        "The EKF said that it went over to the compass meanwhile."
        if covered
        else f"The heading had held on the gyro: when the GPS gave one again, the EKF was at most {max(back):.0f} deg away from it."
        if held
        else "With 2 the EKF has no other source to go to. The heading then runs on the gyro and drifts, and only the GPS velocity "
        "corrects it while the vehicle speeds up or turns."
        if source == YAW_GPS
        else "With 3 the EKF goes over to the compass after 10 s in flight, but only a compass that agreed with the GPS before. "
        "It did not say that it did. The heading then runs on the gyro and drifts, and only the GPS velocity corrects it while the "
        "vehicle speeds up or turns."
    )
    return make_finding(
        "gps",
        # A plane never stops, so its GPS velocity keeps the heading: 143682_0 flew well through five holes of up to 26 s.
        Severity.INFO if covered or held or log.meta.vehicle_kind == "plane" else Severity.WARN,
        "The GPS gave no heading while armed, and the EKF takes its heading from it",
        f"{name} is {source:.0f}, which takes the heading from the GPS. From t={at:.1f}s no receiver gave one for {longest:.0f} s"
        + (f", and {len(holes)} times in all for over {GPS_YAW_LOST_S:.0f} s" if len(holes) > 1 else "")
        + f" (GPS.Yaw is 0). {effect} Loiter, RTL and Auto steer by that heading.",
        recommendation="The heading of two antennas needs an RTK fixed solution between them (GPS.Status 6 on the one that gives it). Give both "
        "antennas a clear sky, a ground plane and distance from transmitters, and check their spacing and the link between the receivers. Do not take "
        "off while the heading is missing. If a compass on this vehicle can be calibrated, "
        f"set {name} 3 and COMPASS_USE 1 as a fallback.",
        time_start_s=at,
        time_end_s=at + longest,
        message_types=["GPS", "PARM"],
        samples={"no_heading_s": round(longest, 1), "times": len(holes)},
    )
