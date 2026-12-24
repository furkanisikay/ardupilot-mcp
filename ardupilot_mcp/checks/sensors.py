# SPDX-License-Identifier: AGPL-3.0-only
"""Sensor presence & health check (wiring / connection / detection faults).

A sensor that is *configured* in the parameters but produces *no data* in the
log is a classic wiring/connection problem: the autopilot was told to expect the
device (a non-zero ``*_TYPE`` parameter) yet never logged a single message from
it, which usually means a loose cable, a wrong port, or the driver failing to
detect the unit. This check cross-references three independent sources and only
flags a sensor whose configuration and data clearly disagree:

* **Rangefinder** — ``RNGFND_TYPE`` / ``RNGFND1_TYPE`` > 0 declares a rangefinder
  on the first instance, but the log carries neither an ``RFND`` (modern) nor a
  ``RNGFND`` (legacy) message family. WARN.
* **GPS** — ``GPS_TYPE`` > 0 declares a GPS receiver, but the log carries no
  ``GPS`` message at all. WARN.
* **Compass health** — when ``MAG`` is logged it carries a per-sample ``Health``
  flag (1 = healthy, 0 = unhealthy). A healthy compass reads 1 almost always, so
  a large unhealthy fraction (> 20 %) indicates a failing/disconnected magnetometer.
  WARN.
* **Airspeed** — the firmware itself says each time it stops using an airspeed sensor that disagrees
  with the GPS or the EKF. Two or more times in one flight: WARN.
* **Accelerometer** (Copter, heli) — over a flight the vertical axis has to average 1 g. Further off than the EKF can
  learn as a bias: WARN. One that contradicts another unit for seconds: WARN when an EKF core runs on it.
* **Readings no craft can produce** — a barometer height or an airspeed that jumps while the GPS stays, and a rangefinder
  that calls 0 m good in the air. WARN when the flight answered it, otherwise a note.

This check always runs (``requires`` is empty) and guards every source
individually: a missing parameter or message simply skips that part, so the
check returns ``[]`` when nothing is both configured and silent. Being purely a
config/data cross-check it is deliberately conservative to avoid false positives.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..logging_advice import logging_disabled
from ..model import Finding, Severity
from .base import Check, register_check
from .util import Interval, intervals_above, make_finding
from .vibration import VIBE_NORMAL_MS2, flies_on_ekf2, lane_imu

# Parameters that declare a rangefinder on the first instance. >0 means "a
# rangefinder of this driver type is configured". Modern firmware uses
# RNGFND1_TYPE; older firmware used the un-numbered RNGFND_TYPE.
RNGFND_TYPE_PARAMS = ("RNGFND_TYPE", "RNGFND1_TYPE")
# Message families that prove a rangefinder actually logged data.
RNGFND_MESSAGES = ("RFND", "RNGFND")

# Parameter that declares a GPS receiver. >0 means GPS is configured. 4.6 renamed
# GPS_TYPE to GPS1_TYPE (AP_GPS.cpp: AP_SUBGROUPINFO(params[0], "1_", ...)).
GPS_TYPE_PARAMS = ("GPS_TYPE", "GPS1_TYPE")
GPS_TYPE_AUTO = 1  # GPS1_TYPE default: auto-detect (AP_GPS.cpp @Values 1:AUTO)
# Copter modes whose requires_GPS() is true (Copter-4.6.3 ArduCopter/mode.h), plus
# AUTO/AUTO_RTL, which need a position estimate for any waypoint mission.
GPS_MODES = {
    "BRAKE", "CIRCLE", "DRIFT", "GUIDED", "LOITER", "POSHOLD", "RTL", "SMART_RTL",
    "THROW", "AVOID_ADSB", "FOLLOW", "ZIGZAG", "AUTO", "AUTO_RTL",
}  # fmt: skip
GPS_MESSAGE = "GPS"

# Compass: MAG.Health is 1 (healthy) / 0 (unhealthy) per sample. A healthy
# compass is ~always 1, so only a large unhealthy fraction is a real fault.
MAG_UNHEALTHY_FRACTION = 0.20

# AP_Arming::ins_gyros_consistent refuses to arm when two gyros differ by more than 5 deg/s (AP_Arming.cpp, Copter-4.6.3).
# In flight they drift further apart for a moment in every shaken craft. Design choice: medians over GYRO_STEP_S that stay
# GYRO_APART_DPS apart for GYRO_APART_S. Of the forum logs 126100_0 does this for 48 s, every other one for 0.5 s at most.
GYRO_STEP_S, GYRO_APART_DPS, GYRO_APART_S = 0.5, 100.0, 3.0
GYRO_MAG_SAMPLES = 10  # compass samples needed to say which of two gyros is right
GYRO_TITLE = "Gyro failed"

# Optical flow: OF.flowX/Y is the turn rate of the picture, OF.bodyX/Y that of the craft. The picture turns with the craft and by speed
# over height (AP_NavEKF3_OptFlowFusion.cpp), so a fit of the flow on both gives the scale that FLOW_FXSCALER and FLOW_FYSCALER correct, in
# parts per thousand. AP_OpticalFlow_Calibrator.cpp (Copter-4.3.8) fits it from the same two rates.
# Design choice: report a scale more than FLOW_SCALE_OFF too large on both axes, which share one lens and so agree within FLOW_AXES_AGREE,
# where the fit follows the flow (FLOW_FIT_R) over FLOW_MIN_SAMPLES readings in flight. One too small is not reported: a picture that
# lags the gyro gives the same.
FLOW_SCALE_OFF, FLOW_AXES_AGREE, FLOW_FIT_R, FLOW_MIN_SAMPLES, FLOW_MIN_HEIGHT_M = 0.1, 1.25, 0.8, 300, 1.0
SRC_VELXY_FLOW, EKF_GPS_TYPE_FLOW = 5, 3

# Over a flight a craft gains no lasting vertical speed, so its accelerometers have to average 1 g along the vertical, aloft or
# on the ground. Vibration past what the sensor can follow, or a failing sensor, shifts that average, and the EKF takes the rest
# for motion. The limit is what it can learn as a bias: EK3_ACC_BIAS_LIM, 1 m/s^2 by default, and the same fixed in EKF2
# (constrain of accel_zbias). Design choice: mean over ACCEL_FLOWN_S or more, at any lean. Of 305 forum copters and
# helicopters 12 are past it. On the eight that flew on that IMU (17916_0, 18350_0, 39349_0, 54194_0, 84104_0, 90207_0,
# 94668_0, 136738_0) the label names vibration, the accelerometer or its calibration; on the four that did not (87049_0, 89664_0,
# 113381_0, 128352_0) it names something else.
ACCEL_BIAS_LIMIT, ACCEL_FLOWN_S = 1.0, 20.0
# After a crash the attitude is wrong, and so is the vertical taken from it. The angle of crash_check.cpp
# (CRASH_CHECK_ANGLE_DEVIATION_DEG, Copter-4.6.3); design choice: held for LEAN_LOST_S, where the firmware waits 2 s to disarm.
LEAN_LOST_DEG, LEAN_LOST_S = 30.0, 0.5
# Design choice: a core in charge for less of the flight than this did not fly the craft (a switch at takeoff or in the crash).
LANE_FLOWN_SHARE = 0.05
CLIMB_OVER_S = 0.5  # the climb rate at each end of the flight is the barometer's change over this long
GRAVITY = 9.80665

# AP_Airspeed::check_sensor_ahrs_wind_max_failures (AP_Airspeed_Health.cpp, Plane-4.6.2) stops using a sensor that
# disagrees with the GPS speed by more than ARSPD_WIND_MAX, or with the EKF by more than ARSPD_WIND_GATE, and takes it back
# when it agrees again. Once is a gust, a stall or a crash; design choice: two times in one flight are a sensor that does not fit.
# Once is enough when the sensor was in use and the plane flew on without it for AIRSPEED_OFF_S: 93970_0, 100 s (121573_0: 1.5 s, in its crash).
AIRSPEED_DISABLED = re.compile(r"Airspeed sensor (\d+) failure\. Disabling")
AIRSPEED_BACK = re.compile(r"Airspeed sensor (\d+)(?: now OK\.|,) Re-enabled")
AIRSPEED_DISABLED_MIN, AIRSPEED_OFF_S = 2, 20.0

# A reading that moves faster than the craft can, while another source stays, is wrong. All four below are design choices
# read off the forum logs; the changes are taken within JUMP_WITHIN_S.
JUMP_WITHIN_S, JUMP_APART_S = 0.25, 0.5
# Barometer: 200 m/s. Before control is lost, propeller wash, take-off and landing move it by 23 m at most in 783 logs; past
# that come only wrong values (126100_0 5106 m, 51345_0 2214 m, 132168_1 2067 m, 47984_0 226 m, 134825_0 81 m).
BARO_JUMP_M = 50.0
# A smaller step, 20 m/s, counts when the GPS did not move, the craft had held its height and its throttle, and both the
# height estimate and the throttle answered it (20157_0: 9 m, and the copter sank into the ground).
BARO_STEP_M, BARO_HELD_M, BARO_FOLLOWED_M = 5.0, 0.5, 1.0
BARO_STEP_OVER_NOISE = 5.0  # times what the barometer moved in the second before (111390_0 wanders by 5 m)
BARO_THROTTLE_STEADY, BARO_THROTTLE_SHARE = 0.05, 0.2
ERR_BARO_UNHEALTHY = (18, 4)  # LogErrorSubsystem::BARO, LogErrorCode::UNHEALTHY (AP_Logger.h)
BARO_ERR_WITHIN_S = 2.0  # design choice
BARO_JUMP_TITLE = "Barometer height jumped in flight"
# AP_RangeFinder_Backend::update_status (Copter-4.6.3): under RNGFNDn_MIN is status 2, over the maximum 3, else 4 (good), so with
# a minimum of 0 a reading of 0 is good. Design choice: RFND_UP_M off the ground for RFND_ZERO_S (one log: 86311_1, 44 s).
RFND_GOOD, RFND_UP_M, RFND_ZERO_S = 4, 3.0, 2.0
# AC_WPNav::get_terrain_offset (Copter-4.2.0): the ground is the height less the rangefinder's distance. Design choice: 10 m.
RFND_CLIMB_M, RFND_TARGET_MODES = 10.0, {3, 6, 9}  # AUTO, RTL, LAND
# RangeFinder::Status OutOfRangeLow; EK3_SRC1_VELXY 5 is optical flow. Design choice: every reading of 5 s armed or more.
RFND_TOO_LOW, SRC_OPTFLOW, RFND_LOW_S = 2, 5, 5.0
SRC_GPS = 3  # AP_NavEKF_Source::SourceXY
RFND_DOWN = 25  # ROTATION_PITCH_270
# A rangefinder that looks down has to gain what the craft climbs. Design choice: over RFND_FOLLOW_S, almost standing over one spot
# (GPS speed under RFND_FOLLOW_MS, so terrain does not matter) and no higher than RNGFNDn_MAX, the barometer moves RFND_FOLLOW_M or
# more, the GPS altitude confirms it, and the distance changes by less than half or more than twice that. It has to be so in
# RFND_FOLLOW_SHARE of RFND_FOLLOW_MIN such stretches (one starts every RFND_FOLLOW_STEP_S). Of the 204 forum logs with RFND 56 have
# that many: 137641_0 (1.0), 120288_0 (0.82) and 47984_0 (0.67) pass, the next one is at 0.23.
RFND_FOLLOW_S, RFND_FOLLOW_STEP_S, RFND_FOLLOW_M, RFND_FOLLOW_MS = 4.0, 0.5, 2.0, 2.0
RFND_FOLLOW_SHARE, RFND_FOLLOW_MIN = 0.6, 10
RFND_FOLLOW_TITLE = "Rangefinder distance does not follow the height"
# Airspeed: 40 m/s^2 along the flight path. Of the forum planes 32941_0 does it 92 times on the wing and 143068_0 39 times, every
# other one fewer than five times.
ARSPD_JUMP_MS, ARSPD_GROUND_MS, ARSPD_JUMPS = 10.0, 5.0, 5
AIRSPEED_JUMP_TITLE = "Airspeed sensor reading jumps in flight"
# An airspeed under a third of the GPS speed for half the flight: no wind blows from behind on every leg. Design choice, over
# ARSPD_DEAD_S on the wing at ARSPD_DEAD_GPS_MS or more; with ARSPD_USE set only 79903_1 (0.15) and 64456_0 (0) of the forum
# planes are under it, the next one reads 0.53.
ARSPD_DEAD_SHARE, ARSPD_DEAD_S, ARSPD_DEAD_GPS_MS = 1 / 3, 20.0, 8.0
AIRSPEED_DEAD_TITLE = "Airspeed sensor in use does not measure the airspeed"
# AP_Arming::ins_accels_consistent refuses to arm from 0.75 m/s^2 between two units (ARMING_ACCTHRESH, AP_Arming.cpp,
# Copter-4.6.3). Design choice in flight: medians over GYRO_STEP_S that stay 1 g apart for ACCEL_APART_S.
ACCEL_APART_MS2, ACCEL_APART_S = 10.0, 3.0


@register_check
class SensorsCheck(Check):
    id = "sensors"
    title = "Sensor presence & health"
    category = "sensors"
    requires: set[str] = set()  # always runs; each source is guarded inside run()
    description = "Configured-but-silent sensors, unhealthy sensors, a gyro that failed, an accelerometer whose average is wrong or that fails in flight, an airspeed sensor disabled in flight, and barometer, airspeed and rangefinder readings no craft can produce, from params + RFND/GPS/MAG/IMU/BARO/ARSP/MSG."

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        # In a telemetry log a missing message is the ground station's stream selection,
        # not a silent sensor, so only the onboard log can show "configured but no data".
        if not log.is_telemetry:
            findings.extend(self._rangefinder_finding(log))
            findings.extend(self._gps_finding(log))
        findings.extend(self._compass_health_finding(log))
        shift = accel_shift_finding(log)
        return findings + [
            f
            for f in (
                _failed_gyro_finding(log),
                _airspeed_disabled_finding(log),
                shift,
                _failed_accel_finding(log, shift),
                _barometer_jump_finding(log),
                _rangefinder_zero_finding(log),
                _rangefinder_too_low_finding(log),
                _rangefinder_unfollowing_finding(log),
                _airspeed_jump_finding(log),
                _airspeed_dead_finding(log),
                _flow_scale_finding(log),
            )
            if f and f.check_id == self.id  # a shift made by vibration is reported by that check
        ]

    # -- Rangefinder: configured (TYPE>0) but no RFND/RNGFND data -------------

    def _rangefinder_finding(self, log: FlightLog) -> list[Finding]:
        rng_type = self._configured_type(log, RNGFND_TYPE_PARAMS)
        if rng_type is None:
            return []  # not configured -> nothing to check
        if any(log.has(m) for m in RNGFND_MESSAGES):
            return []  # configured and logged data -> healthy
        if log.meta.vehicle_kind in ("copter", "heli") and logging_disabled(log, "CTUN"):
            return []  # Copter logs RFND under the CTUN bit (rangefinder.set_log_rfnd_bit, sensors.cpp)
        if log.series("CTUN", "SAlt")[1].any():
            return []  # Copter 3.4 wrote no RFND message, only the height it read (10869_0, 15874_0)
        t = int(rng_type)
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Rangefinder configured but no data logged",
                f"A rangefinder is configured (type {t}) but the log contains neither an "
                "RFND nor a RNGFND message — the sensor produced no data. This is a classic "
                "wiring/connection/detection fault: check wiring, connection, and that the "
                "sensor is detected.",
                recommendation=(
                    "Check the rangefinder wiring and connector, confirm it is on the correct "
                    "port/bus, and verify the autopilot detects it (RNGFND1_TYPE matches the hardware)."
                ),
                message_types=list(RNGFND_MESSAGES),
                samples={"rngfnd_type": t},
            )
        ]

    # -- GPS: configured (GPS_TYPE>0) but no GPS data ------------------------

    def _gps_finding(self, log: FlightLog) -> list[Finding]:
        gps_type = self._configured_type(log, GPS_TYPE_PARAMS)
        if gps_type is None:
            return []  # not configured -> nothing to check
        if log.merged_legacy.get(GPS_MESSAGE) == ["GPS2"]:
            return [
                make_finding(
                    self.id,
                    Severity.INFO,
                    "Only the second GPS logged data",
                    "The log has GPS2 records and no GPS records: the first receiver sent nothing, and the vehicle flew on the "
                    "second one. All GPS values in this report are the second receiver's.",
                    recommendation="If two receivers are fitted, check the first one's cable and port.",
                    message_types=["GPS2"],
                )
            ]
        if log.has(GPS_MESSAGE):
            return []  # configured and logged data -> healthy
        if logging_disabled(log, GPS_MESSAGE):
            return []  # LOG_BITMASK does not log GPS: no data says nothing (logging advice names the bit)
        sources = [v for k, v in log.params.items() if re.fullmatch(r"EK3_SRC[123]_(POSXY|VELXY)", k)]
        if sources and SRC_GPS not in sources and log.params.get("AHRS_EKF_TYPE") == 3:
            return []  # flown on optical flow or an external position: it needs no GPS (115549_1, 146149_0)
        t = int(gps_type)
        # GPS1_TYPE defaults to 1 (AUTO), so on a craft that never had a GPS the
        # parameter is "configured" by default. Only an explicitly chosen receiver
        # type, or flying a mode that needs GPS, makes the silence a real fault.
        gps_modes = sorted(set(log.meta.flight_modes) & GPS_MODES)
        sev = Severity.WARN if (t != GPS_TYPE_AUTO or gps_modes) else Severity.INFO
        return [
            make_finding(
                self.id,
                sev,
                "GPS configured but no data logged",
                f"A GPS is configured (GPS type {t}) but no GPS data was logged — the receiver "
                "produced no data. Check the GPS connection.",
                recommendation=(
                    "Check the GPS cable and connector and confirm the receiver is wired to the "
                    "configured serial port; a silent GPS is usually a wiring/connection fault."
                ),
                message_types=[GPS_MESSAGE],
                samples={"gps_type": t},
            )
        ]

    # -- Compass health: MAG.Health unhealthy for too much of the flight -----

    def _compass_health_finding(self, log: FlightLog) -> list[Finding]:
        if not log.has("MAG"):
            return []
        insts = log.instances("MAG")
        out: list[Finding] = []
        for inst in insts:
            times, health = log.series("MAG", "Health", inst)
            if health.size == 0:
                continue
            unhealthy_frac = float(np.count_nonzero(health == 0)) / float(health.size)
            if unhealthy_frac <= MAG_UNHEALTHY_FRACTION:
                continue
            pct = unhealthy_frac * 100.0
            # Time window of the first/last unhealthy sample for context.
            bad_idx = np.nonzero(health == 0)[0]
            label = f"Compass {inst + 1}" if len(insts) > 1 else "The compass"
            # MAG.I counts the compasses in priority order, as COMPASS_USE, _USE2 and _USE3 do (AP_Compass.cpp, _use_for_yaw).
            use = "COMPASS_USE" + ("" if inst == 0 else str(inst + 1))
            unused = log.params.get(use) == 0
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO if unused else Severity.WARN,
                    "Compass reported unhealthy" + (f" (compass {inst + 1})" if len(insts) > 1 else ""),
                    f"{label} (MAG.Health) reported unhealthy for {pct:.0f}% of the flight "
                    f"({int(unhealthy_frac * health.size)} of {int(health.size)} samples). A healthy "
                    "compass reads healthy almost always, so a sustained unhealthy reading points to a "
                    "failing or disconnected magnetometer."
                    + (f" {use} is 0, so the autopilot did not fly on it." if unused else ""),
                    recommendation=(
                        f"Nothing to repair for this flight. Look at its wiring only if you want to use it ({use} 1)."
                        if unused
                        else "Inspect the compass wiring/connector (especially external compasses), check for "
                        "interference, and confirm the magnetometer is detected and calibrated."
                    ),
                    time_start_s=float(times[bad_idx[0]]),
                    time_end_s=float(times[bad_idx[-1]]),
                    message_types=["MAG"],
                    samples={
                        "unhealthy_fraction": round(unhealthy_frac, 3),
                        "mag_samples": int(health.size),
                        "compass_instance": inst,
                    },
                )
            )
        return out

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _configured_type(log: FlightLog, param_names: tuple[str, ...]) -> float | None:
        """First positive ``*_TYPE`` value among ``param_names``, or None.

        A non-zero, present TYPE parameter means the device is configured. We
        return the type value (for evidence) and treat absent/zero as "not
        configured" so the check stays silent when nothing was declared.
        """
        for name in param_names:
            val = log.params.get(name)
            if val is not None and val > 0:
                return float(val)
        return None


def _flown_without_airspeed(log: FlightLog, number: int, since: float) -> tuple[float, str] | None:
    """(flight s until the sensor in use was taken back, what it read meanwhile), from AIRSPEED_OFF_S on."""
    if not log.params.get("ARSPD_USE" if number == 1 else f"ARSPD{number}_USE"):
        return None
    back = [
        float(r["timestamp"])
        for r in log.get("MSG")
        if (m := AIRSPEED_BACK.search(str(r.get("Message", ""))))
        and int(m[1]) == number
        and float(r.get("timestamp") or 0.0) > since
    ]
    inst = number - 1 if len(log.instances("ARSP")) > 1 else None
    t, speed = log.series("ARSP", "Airspeed", inst)
    flying = log.flying_mask(t)
    if flying is None:
        return None
    landed = next((z for a, z in log.armed_intervals() if a <= since <= z), np.inf)
    off = flying & (t >= since) & (t < min(landed, *back, np.inf))
    if not off.any() or float(t[off][-1]) - since < AIRSPEED_OFF_S:
        return None
    text = ""
    tg, ground = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    if tg.size:
        text = (
            f" From then on it read {float(np.median(speed[off])):.0f} m/s (median) with "
            f"{float(np.median(np.interp(t[off], tg, ground))):.0f} m/s over the ground (ARSP, GPS)."
        )
    return float(t[off][-1]) - since, text


def _airspeed_disabled_finding(log: FlightLog) -> Finding | None:
    """Plane stopped using an airspeed sensor again and again in flight because it disagreed with the other speeds."""
    said: dict[int, list[float]] = {}
    for rec in log.get("MSG"):
        m = AIRSPEED_DISABLED.search(str(rec.get("Message", "")))
        if m and rec.get("timestamp") is not None:
            said.setdefault(int(m[1]), []).append(float(rec["timestamp"]))
    for number, times in sorted(said.items(), key=lambda kv: -len(kv[1])):
        flying = log.flying_mask(np.array(times))
        at = [t for t, up in zip(times, flying, strict=True) if up] if flying is not None else times
        dropped = _flown_without_airspeed(log, number, at[0]) if len(at) == 1 else None
        if len(at) < AIRSPEED_DISABLED_MIN and dropped is None:
            continue
        limits = {k: v for k in ("ARSPD_WIND_MAX", "ARSPD_WIND_GATE") if (v := log.params.get(k))}
        return make_finding(
            SensorsCheck.id,
            Severity.WARN,
            f"Airspeed sensor {number} disabled in flight"
            + (f" {len(at)} times" if dropped is None else f": flown on without it for {dropped[0]:.0f} s"),
            (
                f"Between t={at[0]:.0f}s and t={at[-1]:.0f}s the firmware stopped using airspeed sensor {number} {len(at)} times "
                if dropped is None
                else f"At t={at[0]:.0f}s the firmware stopped using airspeed sensor {number} "
            )
            + '("Airspeed sensor failure. Disabling"). It does so when the measured airspeed stays too far from the GPS speed or '
            "from what the EKF expects"
            + (f" ({', '.join(f'{k}={v:g}' for k, v in limits.items())})" if limits else "")
            + "."
            + (dropped[1] if dropped is not None else "")
            + (
                " A sensor that is dropped again and again reads wrong most of the time"
                if dropped is None
                else " Causes"
                if any(log.params.get(k) for n, k in enumerate(("ARSPD_USE", "ARSPD2_USE"), 1) if n != number)
                else " The autopilot then flies on an estimate from the GPS speed and the wind. Causes"
            )
            + ": its ratio is off, the pitot tube "
            "or a hose leaks, is blocked or sits in disturbed air, or the sensor fails. A strong wind above the limit does it too.",
            recommendation="Compare ARSP.Airspeed with the GPS speed over a full circle. If it is off by a constant factor, "
            "calibrate the ratio (ARSPD_AUTOCAL, ARSPD_RATIO); otherwise check the tube, the hoses and the zero offset on the "
            "ground. If the readings are right, raise ARSPD_WIND_MAX to more than the strongest wind you fly in.",
            time_start_s=at[0],
            time_end_s=at[-1] if dropped is None else at[0] + dropped[0],
            message_types=["MSG"],
            samples={"sensor": float(number), "disabled_count": float(len(at))},
        )
    return None


def _compass_agrees(log: FlightLog, rates: dict[int, np.ndarray], start: float, end: float) -> int | None:
    """Which gyro's turn (deg/s, in ``rates``) the first compass sees too between ``start`` and ``end``; None when it cannot tell."""
    t, axes = log.series_many("MAG", ["MagX", "MagY", "MagZ"], min(log.instances("MAG"), default=None))
    inside = (t >= start) & (t <= end)
    field = np.array(axes)[:, inside] if t.size else np.zeros((3, 0))
    norm = np.linalg.norm(field, axis=0)
    if norm.size < GYRO_MAG_SAMPLES or not np.isfinite(norm).all() or (norm <= 0).any():
        return None
    field = field / norm
    turned = np.degrees(np.arccos(np.clip((field[:, 1:] * field[:, :-1]).sum(axis=0), -1.0, 1.0)))
    seen = float(np.median(turned / np.maximum(np.diff(t[inside]), 1e-3)))
    # A turn about the field itself does not move it, so only the part across it counts.
    off = {
        i: abs(float(np.median(np.linalg.norm(np.cross(w, field.T), axis=1))) - seen)
        for i, w in rates.items()
    }
    near, far = sorted(off, key=lambda i: off[i])[:2]
    return near if off[far] > GYRO_APART_DPS / 2 and off[far] > 3.0 * off[near] else None


def accel_shift_finding(log: FlightLog) -> Finding | None:
    """Copter, heli: the accelerometer that averages furthest from 1 g along the vertical in flight.

    One the EKF flew on comes before a worse one it did not use. The finding belongs to the vibration check when the
    sensor is only wrong with the motors running, and to this one otherwise.
    """
    from .attitude import height_over_takeoff

    ta, lean = log.series_many("ATT", ["Roll", "Pitch"])
    if log.meta.vehicle_kind not in ("copter", "heli") or not ta.size:
        return None
    sources: list[tuple[str, int | None]] = [("IMU", i) for i in log.instances("IMU")] or [("IMU", None)]
    if len(sources) == 1:
        sources += [("IMU2", None), ("IMU3", None)]  # one message per sensor before 4.1
    limit = log.params.get("EK3_ACC_BIAS_LIM", ACCEL_BIAS_LIMIT) or ACCEL_BIAS_LIMIT
    lost = _lean_lost(log)
    lanes = _lanes_flown(log, lost)
    found = []
    others = []
    for imu, (mtype, inst) in enumerate(sources):
        t, (ax, ay, az) = log.series_many(mtype, ["AccX", "AccY", "AccZ"], inst)
        if t.size < 2 or _switched_off(log, imu + 1):
            continue
        use = log.flying_mask(t)
        if use is None:
            continue
        use = use & (t < lost)
        r, p = (np.radians(np.interp(t, ta, a)) for a in lean)
        up = np.sin(p) * ax - np.cos(p) * (np.sin(r) * ay + np.cos(r) * az)
        # At every lean: a craft that pushes up level and falls on its back averages 1 g over both, not over the level part.
        seconds = np.count_nonzero(use) * float(np.median(np.diff(t)))
        if seconds < ACCEL_FLOWN_S:
            continue
        mean = float(np.mean(up[use]))
        # A flight that ends falling has gained vertical speed, which the accelerometer rightly leaves out.
        edges = np.flatnonzero(np.diff(np.concatenate([[0], use.astype(int), [0]])))
        gained = 0.0
        for a, b in zip(t[edges[::2]], t[edges[1::2] - 1], strict=True):
            h = height_over_takeoff(log, np.array([a, a + CLIMB_OVER_S, b - CLIMB_OVER_S, b]))
            if h is None:
                return None
            if b - a > 2 * CLIMB_OVER_S:
                gained += float((h[3] - h[2]) - (h[1] - h[0])) / CLIMB_OVER_S
        due = GRAVITY + gained / seconds
        # A barometer that jumps at either end would make up a change of climb rate, so the average has to be off without it too.
        off = min(abs(mean - due), abs(mean - GRAVITY))
        if off > limit:
            armed = log.armed_mask(t)
            still = up[~armed] if armed is not None else up[:0]
            rest = float(np.median(still)) if still.size >= 20 else None
            core = next((c for c in lanes if lane_imu(log, c) == imu), None)
            found.append((core is not None, off, imu, mtype, inst, mean, seconds, rest, due, core))
        else:
            others.append(f"IMU{imu} {mean:.1f}")
    if not found:
        return None
    _, off, imu, mtype, inst, mean, seconds, rest, due, core = max(found, key=lambda x: x[:2])
    level = _vibe_level(log, imu)
    # Right at rest and wrong with the motors running is not a calibration error. On an IMU the EKF never flew on and whose
    # vibration nobody measured it can as well be a broken sensor.
    right_at_rest = rest is not None and abs(rest - GRAVITY) <= limit / 2
    high = level is not None and level > VIBE_NORMAL_MS2
    shaken = log.has("VIBE") and (
        (right_at_rest and core is not None) or (high and (right_at_rest or rest is None))
    )
    cause = (
        " Vibration faster than the sensor can follow folds into its average (aliasing), and it can do so without clipping"
        + (
            "; VIBE says nothing about it, because this board measures the vibration of its first IMU only and logs zero for this one"
            if level is None
            else f"; VIBE read {level:.0f} m/s^2 on its worst axis (median)"
        )
        + ". A sensor that is failing can look the same."
        if shaken
        else " It reads as wrong at rest, so this is its calibration or the sensor itself."
        if rest is not None and not right_at_rest
        else " It is right at rest, so vibration shifts it in flight or the sensor is failing."
        if right_at_rest
        else " A bad accelerometer calibration does this, and so do strong vibration and a sensor that is failing."
    )
    return make_finding(
        "vibration" if shaken else SensorsCheck.id,
        Severity.WARN,
        f"Vibration shifts the accelerometer of IMU{imu} by {off:.1f} m/s^2"
        if shaken
        else f"Accelerometer of IMU{imu} reads {off:.1f} m/s^2 off in flight",
        f"Over {seconds:.0f} s of flight IMU{imu} ({mtype if inst is None else f'IMU, I={inst}'}) measured {mean:.1f} m/s^2 along "
        f"the vertical on average, where gravity and the change of its climb rate over that time make {due:.1f}."
        + (f" Before takeoff or after landing it read {rest:.1f}." if rest is not None else "")
        + (f" For comparison: {', '.join(others)}." if others else "")
        + f" The EKF can correct a constant error of {limit:.1f} m/s^2 at most; the rest it takes for motion, so its height and "
        "vertical speed drift away while it uses this IMU, and the height controller follows them."
        + (
            f" EKF core {core} used it in this flight."
            if core is not None
            else " The EKF did not fly on it here, but a switch to it would upset the height."
            if lanes
            else ""
        )
        + cause,
        recommendation="Reduce the vibration that reaches the flight controller (balance propellers or blades, tighten what is loose, "
        "soft mount, no taut cables) and compare the average again: AccZ of this IMU has to stay around -9.8 in a hover. If it stays "
        "wrong with little vibration, replace the board."
        if shaken or right_at_rest
        else "Calibrate the accelerometers and compare the average again: AccZ of this IMU has to stay around -9.8 in a hover. If it "
        "stays wrong, reduce the vibration that reaches the flight controller (balance propellers or blades, soft mount, no taut "
        "cables) and replace the board if that does not help.",
        message_types=[mtype, "ATT"],
        samples={"imu": imu, "mean_vertical_ms2": round(mean, 2), "bias_limit_ms2": round(limit, 2)}
        | ({"ekf_core": core} if core is not None else {}),
    )


def _lean_lost(log: FlightLog) -> float:
    """When the lean first stays LEAN_LOST_DEG off its target for LEAN_LOST_S in flight; from then on it is a fall or a wreck."""
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 2:
        return float("inf")
    off = np.maximum(np.abs((r - dr + 180) % 360 - 180), np.abs(p - dp)) > LEAN_LOST_DEG
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (flying & off).astype(int), [0]])))
    runs = zip(t[edges[::2]], t[edges[1::2] - 1], strict=True)
    return float(next((a for a, b in runs if b - a >= LEAN_LOST_S), np.inf))


def _lanes_flown(log: FlightLog, lost: float) -> list[int]:
    """EKF cores in charge for LANE_FLOWN_SHARE of the flight or more, up to the loss of attitude at ``lost``."""
    t, lane = log.series("NKF4" if flies_on_ekf2(log) else "XKF4", "PI")
    flying = log.flying_mask(t)
    if flying is None or not flying.any():
        return []
    cores, counts = np.unique(lane[flying & (t < lost) & np.isfinite(lane)], return_counts=True)
    return [int(c) for c, n in zip(cores, counts, strict=True) if n >= LANE_FLOWN_SHARE * counts.sum()] or [0]


def _lanes_run(log: FlightLog) -> list[int]:
    """EKF cores that run: one for each IMU in EK3_IMU_MASK (EK2_IMU_MASK)."""
    mask = int(log.params.get("EK2_IMU_MASK" if flies_on_ekf2(log) else "EK3_IMU_MASK", 0) or 0)
    return list(range(mask.bit_count()))


def _vibe_level(log: FlightLog, imu: int) -> float | None:
    """Median VIBE of the IMU's worst axis in flight; None when the board does not measure it.

    AP_InertialSensor::get_vibration_levels returns zero from INS_VIBRATION_CHECK_INSTANCES on, 1 on boards with less memory
    (AP_InertialSensor_config.h, Copter-4.6.3). Before 4.1 VIBE holds the primary IMU alone.
    """
    imus = log.instances("VIBE")
    if imu not in imus and len(imus) > 1:
        return None
    t, axes = log.series_many("VIBE", ["VibeX", "VibeY", "VibeZ"], imu if imu in imus else None)
    flying = log.flying_mask(t)
    if flying is None or not flying.any():
        return None
    level = max(float(np.nanmedian(a[flying])) for a in axes)
    return level if level > 0 else None


def _switched_off(log: FlightLog, number: int) -> bool:
    """Whether IMU ``number`` (from 1) is not used: INS_USE, INS_USE2, INS_USE3 or INS4_USE of 0."""
    name = f"INS{number}_USE" if number > 3 else f"INS_USE{number if number > 1 else ''}"
    return log.params.get(name, 1.0) == 0.0


def _failed_gyro_finding(log: FlightLog, without: tuple[int, ...] = ()) -> Finding | None:
    """One gyro reads a fast turn, or a constant value, for seconds while another one contradicts it."""
    gyros: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for inst in log.instances("IMU"):
        if inst in without:
            continue
        t, axes = log.series_many("IMU", ["GyrX", "GyrY", "GyrZ"], inst)
        raw = np.array(axes)
        ok = np.isfinite(raw).all(axis=0) if t.size else np.zeros(0, dtype=bool)
        if ok.any():
            gyros[inst] = (t[ok], np.degrees(raw[:, ok]))
    if len(gyros) < 2:
        return None
    start = min(float(t[0]) for t, _ in gyros.values())
    edges = np.arange(start, max(float(t[-1]) for t, _ in gyros.values()) + GYRO_STEP_S, GYRO_STEP_S)
    steps = {i: _step_medians(t, xyz, edges) for i, (t, xyz) in gyros.items()}
    apart: dict[tuple[int, int], list[Interval]] = {}
    for a in steps:
        for b in steps:
            if a < b:
                gap = np.nan_to_num(np.linalg.norm(steps[a] - steps[b], axis=0))
                runs = intervals_above(edges[:-1], gap, GYRO_APART_DPS, GYRO_APART_S)
                if runs:
                    apart[a, b] = runs
    if not apart:
        return None
    pair, runs = min(apart.items(), key=lambda kv: kv[1][0].start_s)
    run = runs[0]

    def reading(inst: int) -> np.ndarray:
        t, xyz = gyros[inst]
        window = xyz[:, (t >= run.start_s + GYRO_STEP_S) & (t <= run.end_s)]
        return window if window.size else np.zeros((3, 1))

    # The odd one out of three; of two, the one that does not move at all, else the one the compass contradicts.
    unsure = False
    suspects = [i for i in pair if sum(i in p for p in apart) > 1]
    frozen = [i for i in pair if float(np.ptp(reading(i), axis=1).max()) == 0.0]
    if len(suspects) == 1:
        bad = suspects[0]
    elif len(frozen) == 1:
        bad = frozen[0]
    elif (
        agrees := _compass_agrees(
            log, {i: np.median(reading(i), axis=1) for i in pair}, run.start_s, run.end_s
        )
    ) is not None:
        bad = pair[0] if agrees == pair[1] else pair[1]
    else:
        unsure = True
        bad = max(pair, key=lambda i: float(np.linalg.norm(np.median(reading(i), axis=1))))
    good = pair[0] if bad == pair[1] else pair[1]
    # A unit that is switched off is a witness and no suspect: neither the attitude estimate nor the rate controllers read
    # it, and it is often off for a reason. Look again without it.
    for inst in (bad, good) if unsure else (bad,):
        if _switched_off(log, inst + 1):
            return _failed_gyro_finding(log, (*without, inst))
    values = np.median(reading(bad), axis=1)
    # The exact moment: the first sample of the failed gyro that far from the other one.
    t, xyz = gyros[bad]
    tg, ref = gyros[good]
    off = np.linalg.norm(xyz - np.array([np.interp(t, tg, r) for r in ref]), axis=0) > GYRO_APART_DPS
    first = t[off & (t >= run.start_s - GYRO_STEP_S)]
    at = float(first[0]) if first.size else run.start_s
    airborne = log.flying_mask(np.array([at]))
    in_flight = airborne is not None and bool(airborne[0])
    health = log.series("IMU", "GH", bad)[1]
    return make_finding(
        SensorsCheck.id,
        Severity.CRITICAL if in_flight else Severity.WARN,
        f"{GYRO_TITLE} {'in flight' if in_flight else 'on the ground'} "
        + (f"(IMU{pair[0]} or IMU{pair[1]})" if unsure else f"(IMU{bad})"),
        f"From t={at:.1f}s the gyro of IMU{bad} read {values[0]:.0f}, {values[1]:.0f} and {values[2]:.0f} deg/s on X, Y and "
        f"Z for {run.duration_s + GYRO_STEP_S:.0f} s, while IMU{good} read "
        f"{', '.join(f'{v:.0f}' for v in np.median(reading(good), axis=1))} deg/s. Both are fixed to one airframe, so one of them "
        "is wrong; the firmware refuses to arm from a difference of 5 deg/s on."
        + (
            f" With only these two units the log does not say which: IMU{bad} if the craft was steady then, IMU{good} if it really turned."
            if unsure
            else ""
        )
        + (
            " Its health flag (IMU.GH) stayed good, so the firmware did not notice."
            if health.size and health.min() == 1
            else ""
        )
        + " An attitude estimate that uses this gyro turns with it, and the controller rolls the real craft to answer.",
        recommendation="Do not fly on this autopilot. Watch both gyros on the ground after a restart and with the board warm; if "
        "the fault comes back, replace the board. Disabling the unit (INS_USE, INS_USE2 or INS_USE3) leaves the craft without its spare.",
        time_start_s=at,
        time_end_s=run.end_s + GYRO_STEP_S,
        message_types=["IMU"],
        samples={
            "imu": float(bad),
            "difference_dps": round(run.peak),
            "apart_s": round(run.duration_s + GYRO_STEP_S, 1),
        },
    )


def _step_medians(t: np.ndarray, xyz: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Median of each axis between the edges, NaN where there is no sample."""
    cuts = np.searchsorted(t, edges)
    return np.array(
        [
            np.median(xyz[:, a:b], axis=1) if b > a else np.full(3, np.nan)
            for a, b in zip(cuts[:-1], cuts[1:], strict=True)
        ]
    ).T


def _jumps(t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(size, signed change) from each sample to the last one within JUMP_WITHIN_S.

    The size is what exceeds both standing still and going on as in the second before: neither a fast climb nor the
    impact that ends a fall is a jump. Zero where the log has a gap.
    """
    k = np.arange(t.size)
    to = np.minimum(
        np.maximum(np.searchsorted(t, t + JUMP_WITHIN_S + 1e-6, side="right") - 1, k + 1), t.size - 1
    )
    dt, dx = t[to] - t, x[to] - x
    past = np.searchsorted(t, t - 1.0)
    before = t - t[past]
    rate = np.where(before >= 0.5, (x - x[past]) / np.maximum(before, 1e-3), 0.0)
    size = np.minimum(np.abs(dx), np.abs(dx - rate * dt))
    return np.where((dt > 0) & (dt <= 2 * JUMP_WITHIN_S), size, 0.0), dx


def _starts(t: np.ndarray, size: np.ndarray, least: float) -> list[int]:
    """The largest jump of ``least`` or more in every JUMP_APART_S."""
    out: list[int] = []
    for i in np.flatnonzero(size >= least):
        if not out or t[i] - t[out[-1]] >= JUMP_APART_S:
            out.append(int(i))
        elif size[i] > size[out[-1]]:
            out[-1] = int(i)
    return out


def _change(t: np.ndarray, x: np.ndarray, at: float) -> float | None:
    """How far ``x`` moved from the second before ``at`` to the second after it, by medians."""
    before, after = x[(t >= at - 1.0) & (t < at)], x[(t > at) & (t <= at + 1.0)]
    return float(np.median(after) - np.median(before)) if before.size and after.size else None


def _barometer_jump_finding(log: FlightLog) -> Finding | None:
    """The barometer height moves in flight as no craft can, and what the autopilot did with it."""
    if not log.has("BARO"):
        return None
    lost = _lean_lost(log)
    tc, (height, target, throttle) = log.series_many("CTUN", ["Alt", "DAlt", "ThO"])
    holds = log.meta.vehicle_kind in ("copter", "heli") and tc.size > 0
    lane_type = "NKF4" if flies_on_ekf2(log) else "XKF4"
    tl, lane = log.series(lane_type, "PI")
    tg, (gps_alt, status) = log.series_many("GPS", ["Alt", "Status"], min(log.instances("GPS"), default=None))
    tg, gps_alt = tg[status >= 3], gps_alt[status >= 3]
    primary = int(log.params.get(log.param_name("BARO_PRIMARY", "GND_PRIMARY"), 0) or 0)  # renamed in 4.1
    found = []
    for inst in log.instances("BARO"):
        t, alt = log.series("BARO", "Alt", inst)
        flying = log.flying_mask(t)
        if flying is None or t.size < 10:
            continue
        size, change = _jumps(t, alt)
        for i in _starts(t, np.where(flying & (t < lost), size, 0.0), BARO_STEP_M):
            at, by = float(t[i]), float(change[i])
            gps = _change(tg, gps_alt, at)
            if gps is not None and gps * np.sign(by) > abs(by) / 3:
                continue  # the GPS saw the same
            said = []
            before, after = throttle[(tc >= at - 1.0) & (tc < at)], throttle[(tc > at) & (tc <= at + 1.5)]
            answered = followed = False
            # The height is taken from one barometer; another one's step moves nothing.
            if holds and inst == primary and before.size and after.size:
                usual = float(np.median(before))
                got = float(after.min() if by > 0 else after.max())
                # Up means less throttle, down more.
                answered = (
                    usual > 0
                    and (size[i] >= BARO_JUMP_M or float(np.ptp(before)) <= BARO_THROTTLE_STEADY)
                    and (usual - got) * np.sign(by) >= BARO_THROTTLE_SHARE * usual
                )
                error = height - target
                held, off = error[(tc >= at - 1.0) & (tc < at)], error[(tc > at) & (tc <= at + 2.0)]
                followed = (
                    abs(float(np.median(held))) < BARO_HELD_M
                    and float((off * np.sign(by)).max()) >= BARO_FOLLOWED_M
                )
                if answered:
                    said.append(f"the throttle went from {usual:.2f} to {got:.2f}")
                if answered and followed:
                    said.insert(
                        0,
                        f"the height estimate followed it by up to {float((off * np.sign(by)).max()):.1f} m",
                    )
            near = (tl > at - 0.1) & (tl <= at + 1.0)
            if (
                inst == primary
                and size[i] >= BARO_JUMP_M
                and np.count_nonzero(near) > 1
                and np.ptp(lane[near]) > 0
            ):
                said.append("the EKF changed its primary core")
            calm = alt[(t >= at - 1.0) & (t < at - JUMP_WITHIN_S)]
            quiet = calm.size > 0 and float(np.ptp(calm)) * BARO_STEP_OVER_NOISE <= size[i]
            if size[i] >= BARO_JUMP_M or (gps is not None and answered and followed and quiet):
                found.append((bool(said), float(size[i]), at, by, inst, gps, said, float(alt[i])))
    if not found:
        return None
    felt, _, at, by, inst, gps, said, level = max(found, key=lambda f: f[:2])
    found = [f for f in found if f[4] == inst]
    if inst == primary and any(
        (e.get("Subsys"), e.get("ECode")) == ERR_BARO_UNHEALTHY
        and any(abs(float(e.get("timestamp") or -1.0) - f[2]) <= BARO_ERR_WITHIN_S for f in found)
        for e in log.get("ERR")
    ):
        said = [*said, "the firmware took it for unhealthy (ERR BARO)"]
        felt = True
    # The same jumps between arming and takeoff belong to it: the EKF is already fed with them.
    t, alt = log.series("BARO", "Alt", inst)
    armed_at = next((a for a, b in log.armed_intervals() if a <= found[0][2] <= b), found[0][2])
    early = t[(t >= armed_at) & (t < found[0][2]) & (_jumps(t, alt)[0] >= BARO_JUMP_M)]
    first = float(early[0]) if early.size else found[0][2]
    name = "barometer" if len(log.instances("BARO")) < 2 else f"barometer {inst + 1}"
    return make_finding(
        SensorsCheck.id,
        Severity.WARN if felt else Severity.INFO,
        BARO_JUMP_TITLE,
        f"At t={at:.1f}s the height of the {name} (BARO.Alt) went from {level:.1f} m to {level + by:.1f} m within {JUMP_WITHIN_S:g} s. "
        "No craft moves like that, so the reading is wrong"
        + (f"; the GPS altitude moved {gps:.1f} m in that time" if gps is not None else "")
        + ". "
        + (
            f"Then {' and '.join(said)}. "
            if said
            else ("The flight did not answer it. " if holds else "")
            if inst == primary
            else f"The autopilot takes its height from barometer {primary + 1}, so the flight did not feel it. "
        )
        + (f"It happened {len(found)} times in this flight. " if len(found) > 1 else "")
        + "A single wrong value comes from the sensor or its bus. One that lasts longer can also be pressure: wind or "
        "propeller wash on the flight controller, or a hatch that opens.",
        recommendation="Check the barometer: its solder joints, cable and bus if it is external, and the foam and cover over it. "
        + (
            "Unplug whatever else hangs on its I2C bus (an external compass, a rangefinder) and see if the jumps stop. "
            if len(found) > 1
            else ""
        )
        + "If the "
        f"jumps come back, use another barometer ({log.param_name('BARO_PRIMARY', 'GND_PRIMARY')}) or replace the board."
        # Renamed in 4.1; firmware that has neither name has no such filter.
        + (
            f" {spread} makes the driver drop single readings that are far from the average."
            if (spread := log.param_name("BARO_FLTR_RNG", "GND_FLTR_RNG")) in log.params or not log.params
            else ""
        ),
        time_start_s=min(first, *(f[2] for f in found)),
        time_end_s=max(f[2] for f in found) + JUMP_WITHIN_S,
        message_types=["BARO", "CTUN", lane_type] if said else ["BARO"],
        samples={
            "barometer": inst,
            "jump_m": round(by, 1),
            "jump_at_s": round(at, 1),
            "jumps": len(found),
        },
    )


def _rangefinder_zero_finding(log: FlightLog) -> Finding | None:
    """The rangefinder reports 0 m, and calls that good, with the craft well off the ground."""
    from .attitude import height_over_takeoff

    for number, t, dist, status in _rangefinder_readings(log):
        flying = log.flying_mask(t)
        up = height_over_takeoff(log, t) if t.size else None
        if flying is None or up is None:
            continue
        zero = flying & (dist == 0) & (status == RFND_GOOD) & (up > RFND_UP_M)
        runs = intervals_above(t, zero.astype(float), 0.5, RFND_ZERO_S)
        if not runs:
            continue
        run = max(runs, key=lambda r: r.duration_s)
        low = log.param_name(f"RNGFND{number}_MIN")
        zero_low = log.params.get(low) == 0
        use = log.param_name("WP_RFND_USE", "WPNAV_RFND_USE")  # renamed in 4.7
        tc, target = log.series("CTUN", "DAlt")
        inside = (tc >= run.start_s) & (tc <= run.end_s) & log.mode_mask(tc, RFND_TARGET_MODES)
        rose = float(target[inside].max() - target[inside][0]) if inside.any() else 0.0
        used = log.meta.vehicle_kind == "copter" and log.params.get(use, 1.0) != 0 and rose >= RFND_CLIMB_M
        high = float(up[(t >= run.start_s) & (t <= run.end_s)].max())
        return make_finding(
            SensorsCheck.id,
            Severity.WARN if used else Severity.INFO,
            "Rangefinder reads zero in flight and calls it good" + (f" ({low} is 0)" if zero_low else ""),
            f"From t={run.start_s:.1f}s the rangefinder reported 0 m for {run.duration_s:.0f} s with status 4 (good), while the "
            f"barometer had the craft up to {high:.0f} m above its takeoff point."
            + (
                f" The firmware calls a reading too low when it is under {low}. With 0 there nothing is under it, so what many "
                "sensors send when they see nothing passes for the distance to the ground."
                if zero_low
                else ""
            )
            + (
                f" In that time the height target of the automatic flight rose by {rose:.0f} m: a target above terrain is "
                "added to the height minus the rangefinder's distance, and with a distance of 0 that ground rises with the craft."
                if used
                else ""
            ),
            recommendation=(
                f"Set {low} to the shortest distance in the sensor's data sheet (0.2 m by default)"
                if zero_low
                else "Check the sensor's view, its power and its settings"
            )
            + f", and RNGFND{number}_MAX or RNGFND{number}_MAX_CM to what it reaches outdoors."
            + (f" Until then set {use} to 0." if log.meta.vehicle_kind in ("copter", "heli", "sub") else ""),
            time_start_s=run.start_s,
            time_end_s=run.end_s,
            message_types=["RFND", "BARO"] + (["CTUN"] if used else []),
            samples={"rangefinder": number, "zero_s": round(run.duration_s, 1), "height_m": round(high, 1)}
            | ({"target_rose_m": round(rose, 1)} if used else {}),
        )
    return None


def _rangefinder_too_low_finding(log: FlightLog) -> Finding | None:
    """Optical flow is the speed source, and its rangefinder never read more than the shortest distance it may report."""
    if log.params.get("EK3_SRC1_VELXY") != SRC_OPTFLOW or not log.has("RFND"):
        return None
    from .attitude import height_over_takeoff

    down = [i for i in log.instances("RFND") if (log.series("RFND", "Orient", i)[1] == RFND_DOWN).any()]
    inst = min(down or ([] if "Orient" in log.fields("RFND") else log.instances("RFND")), default=None)
    if inst is None and "Orient" in log.fields("RFND"):
        return None
    t, (dist, status) = log.series_many("RFND", ["Dist", "Stat"], inst)
    armed = log.armed_mask(t)
    if (
        armed is None
        or not armed.any()
        or np.ptp(t[armed]) < RFND_LOW_S
        or (status[armed] != RFND_TOO_LOW).any()
    ):
        return None
    number = (inst or 0) + 1
    low, least = log.param_name(f"RNGFND{number}_MIN"), log.param(f"RNGFND{number}_MIN") or 0.0
    most = float(dist[armed].max())
    up = height_over_takeoff(log, t[armed])
    flew = up is not None and float(np.max(up)) > least + 1.0
    return make_finding(
        SensorsCheck.id,
        Severity.WARN,
        (
            f"Rangefinder reads under its minimum in flight ({low})"
            if flew
            else f"Rangefinder too close to the ground for its minimum ({low})"
        )
        + ": optical flow has no height to work with",
        f"Optical flow is the EKF's speed source (EK3_SRC1_VELXY 5), and it needs the distance to the ground to turn the flow into a "
        f"speed. All the time the craft was armed the rangefinder read {most:.2f} m or less, under the {least:.2f} m of {low}, so the firmware "
        "marked every reading as too low and used none."
        + (
            f" The barometer rose by up to {float(np.max(up)):.1f} m meanwhile, so the sensor did not see the ground."
            if flew and up is not None
            else ""
        ),
        recommendation="Check what blocks the sensor's view, its cable and its type: in flight it has to read the height."
        if flew
        else f"Set {low} to the shortest distance in the sensor's data sheet, and mount the sensor so that it sits higher than "
        "that above the ground when the craft stands.",
        time_start_s=float(t[armed][0]),
        time_end_s=float(t[armed][-1]),
        message_types=["RFND"],
        samples={"highest_reading_m": round(most, 2), "minimum_m": round(least, 2)},
    )


def _rangefinder_readings(log: FlightLog) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """(number, times, distance, status) of each rangefinder that looks down; up to 4.0 one record held two of them."""
    fields, out = log.fields("RFND"), []
    if "Dist" in fields:
        instances: list[int | None] = [*log.instances("RFND")] or [None]
        for inst in instances:
            t, (dist, status) = log.series_many("RFND", ["Dist", "Stat"], inst)
            if "Orient" not in fields or (log.series("RFND", "Orient", inst)[1] == RFND_DOWN).any():
                out.append(((inst or 0) + 1, t, dist, status))
        return out
    for n in (1, 2):
        if f"Stat{n}" in fields and (log.series("RFND", f"Orient{n}")[1] == RFND_DOWN).any():
            t, (dist, status) = log.series_many("RFND", [f"Dist{n}", f"Stat{n}"])
            out.append((n, t, dist, status))
    return out


def _rangefinder_unfollowing_finding(log: FlightLog) -> Finding | None:
    """The distance to the ground does not change as the height does while the craft climbs or sinks over one spot."""
    from .attitude import height_over_takeoff
    from .param_audit import HEIGHT_SRC_RANGEFINDER, _rangefinder_far_too_low

    if log.params.get("EK3_SRC1_POSZ") == HEIGHT_SRC_RANGEFINDER and _rangefinder_far_too_low(log):
        return None  # the finding on that setting says it
    tg, (level, speed, fix) = log.series_many(
        "GPS", ["Alt", "Spd", "Status"], min(log.instances("GPS"), default=None)
    )
    tg, level, speed = tg[fix >= 3], level[fix >= 3], speed[fix >= 3]
    if tg.size < 2:
        return None
    for number, t, dist, status in _rangefinder_readings(log):
        flying, up = log.flying_mask(t), height_over_takeoff(log, t) if t.size else None
        if flying is None or up is None:
            continue
        prefix = f"RNGFND{number}" if f"RNGFND{number}_TYPE" in log.params or number > 1 else "RNGFND"
        most = log.param(f"RNGFND{number}_MAX")
        most = np.inf if most is None else most
        steady = (
            flying
            & (status == RFND_GOOD)
            & (dist > 0)
            & (up <= most)
            & (np.interp(t, tg, speed) < RFND_FOLLOW_MS)
        )
        lost = np.concatenate([[0], np.cumsum(~steady)])
        starts = np.arange(t[0], t[-1] - RFND_FOLLOW_S, RFND_FOLLOW_STEP_S)
        a, b = np.searchsorted(t, starts), np.searchsorted(t, starts + RFND_FOLLOW_S) - 1
        whole = (b > a) & (lost[b + 1] == lost[a])
        a, b = a[whole], b[whole]
        rose, gps = up[b] - up[a], np.interp(t[b], tg, level) - np.interp(t[a], tg, level)
        moved = (np.abs(rose) >= RFND_FOLLOW_M) & (gps * np.sign(rose) > np.abs(rose) / 2)
        a, b, rose = a[moved], b[moved], rose[moved]
        if rose.size < RFND_FOLLOW_MIN:
            continue
        ratio = (dist[b] - dist[a]) / rose
        off = (ratio < 0.5) | (ratio > 2.0)
        if float(off.mean()) < RFND_FOLLOW_SHARE:
            continue
        i = int(np.argmax(np.where(off, np.abs(dist[b] - dist[a] - rose), 0.0)))
        copter = log.meta.vehicle_kind == "copter"
        use = log.param_name("WP_RFND_USE", "WPNAV_RFND_USE")
        return make_finding(
            SensorsCheck.id,
            Severity.WARN if copter else Severity.INFO,
            RFND_FOLLOW_TITLE,
            f"In {off.mean():.0%} of the {rose.size} stretches of {RFND_FOLLOW_S:.0f} s in which the craft climbed or sank by "
            f"{RFND_FOLLOW_M:.0f} m or more over one spot, by the barometer and the GPS, rangefinder {number} changed by less than half or "
            f"more than twice as much, with status 4 (good) all the time. At t={t[a[i]]:.1f}s, for example, the height changed by "
            f"{rose[i]:+.1f} m and the distance by {dist[b[i]] - dist[a[i]]:+.1f} m (from {dist[a[i]]:.1f} m to {dist[b[i]]:.1f} m). So it does not "
            "measure the distance to the ground."
            + (
                " Copter trusts a good reading: Land and RTL slow down for the ground by it (below LAND_ALT_LOW), so a distance that is too "
                "long means a hard landing, and AltHold, Loiter, PosHold and missions above terrain move their height target with it, so "
                "the copter climbs and sinks by itself."
                if copter
                else ""
            ),
            recommendation=f"Check {prefix}_TYPE and {prefix}_SCALING against the sensor, its cable, and what stands in its view (a leg, the "
            "frame, dirt or light on the lens). On the bench, lift the craft and compare the reading with a tape measure. "
            + (
                f"Until it is right, set {prefix}_TYPE to 0 ({use} 0 alone does not keep Land from using it)."
                if copter
                else f"Until it is right, set {prefix}_TYPE to 0."
            ),
            # A fault of the installation: it holds in every flight, so it carries no time.
            message_types=["RFND", "BARO", "GPS"],
            samples={
                "rangefinder": number,
                "stretches": int(rose.size),
                "stretches_off_pct": round(100 * float(off.mean())),
                "height_changed_m": round(float(rose[i]), 1),
                "distance_changed_m": round(float(dist[b[i]] - dist[a[i]]), 1),
            },
        )
    return None


def _airspeed_jump_finding(log: FlightLog) -> Finding | None:
    """Plane: the airspeed jumps again and again on the wing while the GPS speed stays."""
    from .attitude import PLANE_Q_MODES, vtol_motors_on

    if log.meta.vehicle_kind != "plane" or not log.has("ARSP"):
        return None
    tg, (ground, status) = log.series_many("GPS", ["Spd", "Status"], min(log.instances("GPS"), default=None))
    tg, ground = tg[status >= 3], ground[status >= 3]
    for inst in log.instances("ARSP"):
        t, speed = log.series("ARSP", "Airspeed", inst)
        flying = log.flying_mask(t)
        if flying is None or t.size < 10 or not tg.size:
            continue
        # The wash of lift motors reaches the tube, so only wing-borne flight counts.
        wing = flying & ~log.mode_mask(t, PLANE_Q_MODES) & ~vtol_motors_on(log, t)
        steady = np.abs(np.interp(t + 1.0, tg, ground) - np.interp(t - 1.0, tg, ground)) < ARSPD_GROUND_MS
        size, change = _jumps(t, speed)
        at = _starts(t, np.where(wing & steady, size, 0.0), ARSPD_JUMP_MS)
        if len(at) < ARSPD_JUMPS:
            continue
        big = max(at, key=lambda i: size[i])
        name = "ARSPD_USE" if not inst else f"ARSPD{inst + 1}_USE"
        used = log.params.get(name, 1.0) != 0
        return make_finding(
            SensorsCheck.id,
            Severity.WARN if used else Severity.INFO,
            AIRSPEED_JUMP_TITLE,
            f"{len(at)} times between t={t[at[0]]:.0f}s and t={t[at[-1]]:.0f}s ARSP.Airspeed jumped by {ARSPD_JUMP_MS:g} m/s or more within "
            f"{JUMP_WITHIN_S:g} s on the wing, while the GPS speed stayed. The largest: {speed[big]:.1f} to {speed[big] + change[big]:.1f} m/s at "
            f"t={t[big]:.1f}s with {np.interp(t[big], tg, ground):.1f} m/s over the ground. An aircraft cannot change its speed that fast, so the "
            "sensor, its bus or the tube gives a wrong value."
            + (
                " The autopilot uses this sensor: the travel of the surfaces is scaled with SCALING_SPEED divided by the airspeed, "
                "and in automatic throttle modes TECS sets throttle and pitch from it, so each jump goes into the controls."
                if used
                else f" {name} is 0, so the autopilot did not fly on it. Do not switch it on before this is cured."
            ),
            recommendation="Look at the cable and its length, the connector and the bus of the sensor first, then at the tube and hoses "
            f"(water, a loose fit, a tube that shakes on its mount). Until it reads steadily set {name} to 0.",
            time_start_s=float(t[at[0]]),
            time_end_s=float(t[at[-1]]),
            message_types=["ARSP", "GPS"],
            samples={"jumps": len(at), "largest_jump_ms": round(float(change[big]), 1)},
        )
    return None


def airspeed_jumps_in(log: FlightLog, start: float, end: float) -> int:
    """How often the first airspeed sensor jumped by ARSPD_JUMP_MS between two times."""
    t, speed = log.series("ARSP", "Airspeed", min(log.instances("ARSP"), default=None))
    size, _ = _jumps(t, speed)
    return len(_starts(t, np.where((t >= start) & (t <= end), size, 0.0), ARSPD_JUMP_MS))


def _airspeed_dead_finding(log: FlightLog) -> Finding | None:
    """Plane: an airspeed sensor in use reads next to nothing while the craft flies on the wing."""
    from .attitude import PLANE_Q_MODES, vtol_motors_on

    if log.meta.vehicle_kind != "plane" or not log.has("ARSP"):
        return None
    tg, (ground, status) = log.series_many("GPS", ["Spd", "Status"], min(log.instances("GPS"), default=None))
    tg, ground = tg[status >= 3], ground[status >= 3]
    for inst in log.instances("ARSP"):
        name = "ARSPD_USE" if not inst else f"ARSPD{inst + 1}_USE"
        t, speed = log.series("ARSP", "Airspeed", inst)
        flying = log.flying_mask(t)
        if not log.params.get(name) or flying is None or t.size < 10 or not tg.size:
            continue
        for field, want in (("U", 1), ("Pri", inst or 0)):  # in use, and the one the autopilot flies on
            if field in log.fields("ARSP"):
                flying = flying & (log.series("ARSP", field, inst)[1] == want)
        over = np.interp(t, tg, ground)
        wing = (
            flying & ~log.mode_mask(t, PLANE_Q_MODES) & ~vtol_motors_on(log, t) & (over >= ARSPD_DEAD_GPS_MS)
        )
        if wing.sum() * float(np.median(np.diff(t))) < ARSPD_DEAD_S:
            continue
        air, gps = float(np.median(speed[wing])), float(np.median(over[wing]))
        if air >= ARSPD_DEAD_SHARE * gps:
            continue
        _, health = log.series("ARSP", "H" if "H" in log.fields("ARSP") else "Health", inst)
        known = health.size == t.size
        sick = known and float(np.mean(health[wing])) < 0.5
        return make_finding(
            SensorsCheck.id,
            Severity.CRITICAL if known and not sick else Severity.WARN,
            AIRSPEED_DEAD_TITLE,
            f"On the wing ARSP.Airspeed read {air:.1f} m/s (median) with {gps:.1f} m/s over the ground, and {name} is on. The sensor is "
            "not connected, its tube is off or blocked, or its type or pin is set wrong. "
            + (
                "The driver called it unhealthy, so the autopilot flew on an estimate from the GPS speed and the wind instead."
                if sick
                else "The log does not say whether the driver called it healthy."
                if not known
                else "The driver called it healthy, so the autopilot believed it: it takes the aircraft for far too slow, which means full "
                "throttle and a lowered nose in the automatic throttle modes, large surface travel (SCALING_SPEED divided by the airspeed) and "
                "a bank limited against a stall."
            ),
            recommendation=f"Set {name} to 0 until the sensor works. Then check the plug, ARSPD_TYPE and the pin or bus, and blow gently at the "
            "tube on the ground: ARSP.Airspeed has to rise.",
            time_start_s=float(t[wing][0]),
            time_end_s=float(t[wing][-1]),
            message_types=["ARSP", "GPS"],
            samples={"median_airspeed_ms": round(air, 1), "median_gps_ms": round(gps, 1)},
        )
    return None


def _failed_accel_finding(log: FlightLog, shift: Finding | None) -> Finding | None:
    """One accelerometer contradicts another one of the same board for seconds in flight."""
    units = {}
    for inst in log.instances("IMU"):
        t, axes = log.series_many("IMU", ["AccX", "AccY", "AccZ"], inst)
        if t.size and np.isfinite(axes).all() and not _switched_off(log, inst + 1):
            units[inst] = (t, np.array(axes))
    if len(units) < 2:
        return None
    start = min(float(t[0]) for t, _ in units.values())
    edges = np.arange(start, max(float(t[-1]) for t, _ in units.values()) + GYRO_STEP_S, GYRO_STEP_S)
    flying = log.flying_mask(edges[:-1])
    if flying is None:
        return None
    flying = flying & (
        edges[:-1] < _lean_lost(log)
    )  # what units read in a crash says nothing about the flight
    steps = {i: _step_medians(t, xyz, edges) for i, (t, xyz) in units.items()}
    apart = []
    for a in steps:
        for b in steps:
            if a < b:
                gap = np.nan_to_num(np.linalg.norm(steps[a] - steps[b], axis=0))
                for r in intervals_above(edges[:-1], gap, ACCEL_APART_MS2, ACCEL_APART_S):
                    aloft = flying & (edges[:-1] >= r.start_s) & (edges[:-1] <= r.end_s)
                    if np.count_nonzero(aloft) * GYRO_STEP_S >= ACCEL_APART_S:
                        apart.append((r.start_s, a, b, r))
    if not apart:
        return None
    _, a, b, run = min(apart, key=lambda x: x[0])
    inside = flying & (edges[:-1] >= run.start_s) & (edges[:-1] <= run.end_s)
    reading = {i: np.nanmedian(steps[i][:, inside], axis=1) for i in (a, b)}
    # Over seconds a flight averages 1 g, so the one further from it is wrong.
    bad = max((a, b), key=lambda i: abs(float(np.linalg.norm(reading[i])) - GRAVITY))
    good = a if bad == b else b
    if shift is not None and shift.evidence.samples["imu"] == bad:
        return None  # its average says the same
    core = next((c for c in _lanes_run(log) if lane_imu(log, c) == bad), None)
    return make_finding(
        SensorsCheck.id,
        Severity.INFO if core is None else Severity.WARN,
        f"Accelerometer of IMU{bad} failed",
        f"From t={run.start_s:.1f}s the accelerometer of IMU{bad} read {', '.join(f'{v:.0f}' for v in reading[bad])} m/s^2 on X, Y and Z "
        f"for {np.count_nonzero(inside) * GYRO_STEP_S:.0f} s in flight, while IMU{good} read {', '.join(f'{v:.0f}' for v in reading[good])} m/s^2. Both are fixed to one "
        "board, so they have to agree; the firmware refuses to arm from a difference of 0.75 m/s^2 on (ARMING_ACCTHRESH). "
        + (
            f"EKF core {core} integrates this sensor, so its speed, position and lean run away from the other sensors."
            if core is not None
            else "No EKF core uses this IMU, so it did not steer the flight."
        ),
        recommendation="Do not fly on this autopilot. Compare IMU.AccX, AccY and AccZ of all units at rest after a restart and with the "
        "board warm; if they still differ, replace the board.",
        time_start_s=run.start_s,
        time_end_s=run.end_s + GYRO_STEP_S,
        message_types=["IMU"],
        samples={
            "imu": bad,
            "difference_ms2": round(run.peak, 1),
            "apart_s": round(run.duration_s + GYRO_STEP_S, 1),
        }
        | ({"ekf_core": core} if core is not None else {}),
    )


def _flow_scale_finding(log: FlightLog) -> Finding | None:
    """The optical flow sensor reads the craft's own turning too large."""
    from .attitude import height_over_takeoff

    kf = next((m for m in ("XKF1", "NKF1") if log.has(m)), None)
    t, flow = log.series_many("OF", ["Qual", "flowX", "flowY", "bodyX", "bodyY"])
    if kf is None or t.size < FLOW_MIN_SAMPLES:
        return None
    quality, flow_x, flow_y, body_x, body_y = flow
    tk, (north, east, yaw) = log.series_many(kf, ["VN", "VE", "Yaw"], min(log.instances(kf), default=None))
    height, flying = height_over_takeoff(log, t), log.flying_mask(t)
    if not tk.size or height is None or flying is None:
        return None
    heading = np.interp(t, tk, np.unwrap(np.radians(yaw)))
    north, east = np.interp(t, tk, north), np.interp(t, tk, east)
    forward = north * np.cos(heading) + east * np.sin(heading)
    right = east * np.cos(heading) - north * np.sin(heading)
    use = flying & (quality > 0) & (height > FLOW_MIN_HEIGHT_M)
    if np.count_nonzero(use) < FLOW_MIN_SAMPLES:
        return None
    scales = []
    for seen, turned, passed in ((flow_x, body_x, -right), (flow_y, body_y, forward)):
        both = np.column_stack((turned[use], passed[use] / height[use]))
        fit = np.linalg.lstsq(both, seen[use], rcond=None)[0]
        if np.std(both @ fit) == 0 or not np.corrcoef(both @ fit, seen[use])[0, 1] >= FLOW_FIT_R:
            return None
        scales.append(float(fit[0]))
    if min(scales) <= 1 + FLOW_SCALE_OFF or max(scales) > FLOW_AXES_AGREE * min(scales):
        return None
    p = log.params
    # FLOW_FXSCALER -140 multiplies the reading by 1 - 0.14.
    old = [p.get(f"FLOW_F{axis}SCALER", 0.0) for axis in "XY"]
    new = [round((1000.0 + o) / s - 1000.0) for o, s in zip(old, scales, strict=True)]
    steers = any(p.get(f"EK3_SRC{n}_VELXY") == SRC_VELXY_FLOW for n in (1, 2, 3)) or any(
        p.get(name) == EKF_GPS_TYPE_FLOW for name in ("EK2_GPS_TYPE", "EK3_GPS_TYPE")
    )
    return make_finding(
        "sensors",
        Severity.WARN if steers else Severity.INFO,
        "Optical flow scale too large (FLOW_FXSCALER, FLOW_FYSCALER)",
        "When the craft rolls or pitches, the picture under it turns at the same rate, and the EKF takes that part out with the gyro. Here "
        f"the flow sensor showed {scales[0]:.2f} times (OF.flowX against OF.bodyX) and {scales[1]:.2f} times (flowY against bodyY) that rate, with the "
        "speed over ground already allowed for. What is left over looks like a movement to the EKF, and the more so the higher the craft flies"
        + (
            ". While optical flow is its source of speed, position hold swings or wanders."
            if steers
            else ". The EKF is not set to use the sensor, so this flight did not depend on it."
        ),
        recommendation=f"Calibrate the sensor: turn the craft by hand or in flight with the optical flow calibration (RCx_OPTION 158 in newer "
        f"firmware), or set FLOW_FXSCALER {new[0]} and FLOW_FYSCALER {new[1]} (now {old[0]:.0f} and {old[1]:.0f}), and compare the two rates again.",
        message_types=["OF", kf],
        samples={"scale_x": round(scales[0], 2), "scale_y": round(scales[1], 2)},
    )
