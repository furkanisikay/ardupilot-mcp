# SPDX-License-Identifier: AGPL-3.0-only
"""Sensor calibration check.

Inspects *parameters* (not time-series) to judge whether the magnetometers and
accelerometer were calibrated sensibly. This is a configuration/setup check, so
it always runs (``requires`` is empty) and guards each param family internally,
returning ``[]`` when none of the relevant params are present.

Compass offsets
---------------
For each compass instance the hard-iron offset vector COMPASS_OFS{n}_X/Y/Z is the
correction the calibration solved for. Its magnitude ``sqrt(x^2+y^2+z^2)`` (in
milligauss) is a direct quality signal:

* A well-sited, well-calibrated compass lands at roughly < 300 mGauss. Magnitudes
  above :data:`LARGE_OFFSET_MGAUSS` (600) mean either a poor calibration or strong
  onboard magnetic interference (power wiring / ferrous structure near the mag),
  and the EKF yaw estimate suffers — flagged WARN.
* A compass whose three offsets are *all exactly 0.0* was never calibrated. We
  only flag that for the **primary** compass (instance 1) and only when its
  device is actually present (``COMPASS_DEV_ID != 0``): secondary internal mags
  are routinely carried with default (zero) offsets and ``COMPASS_USE{n} == 1``
  by firmware default, so flagging them produces constant false positives.

A compass instance ``n`` is only considered when at least one of its OFS params
is present in the log and neither ``COMPASS_USE{n}`` nor ``COMPASS_ENABLE`` is 0.

Radio stick centres (Copter, heli)
----------------------------------
A stick the pilot is not touching rests at its centre. ArduPilot reads no input while the stick
is within RCn_TRIM +/- RCn_DZ (``RC_Channel::pwm_to_angle_dz_trim``); outside it, the stick
commands roll, pitch or yaw. A centre outside that band (a radio calibrated with its trims
elsewhere, or trims moved on the transmitter later) is a constant input: Loiter drifts, the
nose turns away during Auto legs. Flagged WARN, see :data:`STICK_REST_SHARE`.

Accelerometer (INFO only)
-------------------------
If INS_ACCSCAL_X/Y/Z are all exactly 1.0 and INS_ACCOFFS_X/Y/Z are all exactly
0.0, the accelerometer is sitting at factory defaults — it was never calibrated.
Informational, because the vehicle can still fly; just worth noting.
"""

from __future__ import annotations

import math

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import make_finding

# Hard-iron offset magnitude (mGauss) above which calibration is "large": poor
# calibration or strong onboard magnetic interference. A healthy compass is < ~300.
LARGE_OFFSET_MGAUSS = 600.0

# Accelerometer factory-default sentinels: scale exactly 1.0, offset exactly 0.0.
ACC_DEFAULT_SCALE = 1.0
ACC_DEFAULT_OFFSET = 0.0

# Copter's default RCn_DZ for the roll, pitch and yaw channels (Copter::default_dead_zones,
# ArduCopter/radio.cpp, Copter-4.6.3); a helicopter's yaw default is 15.
STICK_DZ_DEFAULT = {"roll": 20, "pitch": 20, "yaw": 20}
HELI_YAW_DZ_DEFAULT = 15
# Design choice: the stick is "at rest" within this many microseconds of its most common armed
# value (receiver jitter); a rest more than STICK_REST_MAX_OFFSET_US from the trim is a held
# deflection, not a centre.
STICK_REST_JITTER_US = 5
STICK_REST_MAX_OFFSET_US = 150
# Design choice: the stick rested outside TRIM +/- DZ for at least this share of the armed time.
# On the 84 benchmark and pool logs every non-zero share is a rest off its trim: the four logs
# labelled with a trim/centre mismatch (143210_0, 145232_0, 145429_0, 145429_1) score 0.046-0.86
# on the labelled channel (143210_0's roll stick is the lowest), forum log 143010_0 0.53; every
# other log 0.
STICK_REST_SHARE = 0.02
# Plane attitude against GPS motion. In a coordinated turn a plane banks into the turn, so the
# sign of ATT.Roll matches the sign of the GPS course's rate of change; and its pitch follows the
# flight path angle atan(-GPS.VZ / GPS.Spd). An attitude estimate that contradicts both, all
# flight, comes from a board whose AHRS_ORIENTATION does not match how it is mounted. Design
# choices: GPS 3D fix, ground speed above ORIENT_MIN_SPEED_MS, bank beyond ORIENT_MIN_BANK_DEG,
# course turning faster than ORIENT_MIN_TURN_DPS; at least ORIENT_MIN_SAMPLES such samples, of
# which ORIENT_WRONG_SHARE bank against the turn, and a negative pitch/flight-path correlation.
# Benchmark and 4 forum pools (29 plane logs): forum 33501 (an expert named the orientation)
# banks against the turn in 1596 of 1596 samples, correlation -0.90; of the 12 other logs with
# 100 samples or more, the highest share is 0.64 (correlation +0.72), the rest 0.10 or less.
ORIENT_MIN_SPEED_MS = 12.0
ORIENT_MIN_BANK_DEG = 20.0
ORIENT_MIN_TURN_DPS = 5.0
ORIENT_MIN_SAMPLES = 100
ORIENT_WRONG_SHARE = 0.9
_STICKS = (("roll", "RCMAP_ROLL", 1), ("pitch", "RCMAP_PITCH", 2), ("yaw", "RCMAP_YAW", 4))

# The three compass instances and the param suffix that distinguishes them.
# (instance number, OFS prefix, USE param, DEV_ID param)
_COMPASS_INSTANCES = (
    (1, "COMPASS_OFS_", "COMPASS_USE", "COMPASS_DEV_ID"),
    (2, "COMPASS_OFS2_", "COMPASS_USE2", "COMPASS_DEV_ID2"),
    (3, "COMPASS_OFS3_", "COMPASS_USE3", "COMPASS_DEV_ID3"),
)


@register_check
class CalibrationCheck(Check):
    id = "calibration"
    title = "Sensor calibration"
    category = "calibration"
    requires: set[str] = set()  # always runs; reads params, guarded internally
    description = (
        "Compass offset magnitudes and accelerometer calibration from parameters; radio stick centres; a plane "
        "attitude mirrored against the GPS motion (board orientation)."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._compass_findings(log))
        findings.extend(self._accel_findings(log))
        for extra in (_stick_rest_finding(log), _plane_orientation_finding(log)):
            if extra is not None:
                findings.append(extra)
        return findings

    # -- compass offsets -----------------------------------------------------

    def _compass_findings(self, log: FlightLog) -> list[Finding]:
        out: list[Finding] = []
        params = log.params
        for n, ofs_prefix, use_key, devid_key in _COMPASS_INSTANCES:
            comps = [params.get(ofs_prefix + a) for a in ("X", "Y", "Z")]
            # Only consider this compass if at least one OFS param is present, and not
            # when it is switched off: the EKF never reads an unused compass.
            if all(c is None for c in comps) or self._is_disabled(params, use_key):
                continue
            # Treat missing axes as 0.0 so a partial set still yields a magnitude.
            ox, oy, oz = (float(c) if c is not None else 0.0 for c in comps)
            mag = math.sqrt(ox * ox + oy * oy + oz * oz)

            if mag > LARGE_OFFSET_MGAUSS:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"Compass {n} offsets are large ({mag:.0f} mGauss)",
                        f"Compass {n} hard-iron offsets are large: magnitude {mag:.0f} mGauss "
                        f"({ofs_prefix}X/Y/Z = {ox:.0f}/{oy:.0f}/{oz:.0f}), above the "
                        f"{LARGE_OFFSET_MGAUSS:.0f} mGauss threshold. A healthy compass calibrates "
                        "to roughly under 300 mGauss; offsets this large indicate a poor calibration "
                        "or strong onboard magnetic interference, which degrades the EKF yaw estimate.",
                        recommendation="Re-run compass calibration and/or relocate the compass away from "
                        "power wiring and ferrous structure; an external compass usually helps.",
                        message_types=[],
                        samples={
                            f"compass{n}_offset_mag": round(mag, 1),
                            f"compass{n}_ofs_x": round(ox, 1),
                            f"compass{n}_ofs_y": round(oy, 1),
                            f"compass{n}_ofs_z": round(oz, 1),
                        },
                    )
                )
                continue

            # "Enabled but never calibrated": all three offsets exactly zero.
            # Restricted to the primary compass with a present device to avoid the
            # very common false positive of defaulted, unused secondary mags.
            if (
                n == 1
                and ox == 0.0
                and oy == 0.0
                and oz == 0.0
                and self._is_enabled(params, use_key)
                and self._device_present(params, devid_key)
            ):
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"Compass {n} enabled but never calibrated (offsets are zero)",
                        f"Compass {n} is enabled ({use_key} = 1) but its hard-iron offsets are all "
                        f"exactly zero ({ofs_prefix}X/Y/Z = 0/0/0), meaning it was never calibrated. "
                        "An uncalibrated compass that is in use feeds biased heading data to the EKF "
                        "and can cause yaw errors (toilet-bowling, fly-aways).",
                        recommendation="Run the compass calibration before flying; an enabled compass "
                        "should never have all-zero offsets.",
                        message_types=[],
                        samples={f"compass{n}_offset_mag": 0.0},
                    )
                )
        return out

    @staticmethod
    def _is_disabled(params: dict, use_key: str) -> bool:
        """The log says this compass is off (COMPASS_USE{n} = 0 or COMPASS_ENABLE = 0)."""
        for key in (use_key, "COMPASS_ENABLE"):
            value = params.get(key)
            if value is not None and int(round(float(value))) == 0:
                return True
        return False

    @staticmethod
    def _is_enabled(params: dict, use_key: str) -> bool:
        """A compass is enabled when USE==1 and (if present) COMPASS_ENABLE != 0."""
        use = params.get(use_key)
        if use is None or int(round(float(use))) != 1:
            return False
        enable = params.get("COMPASS_ENABLE")
        if enable is not None and int(round(float(enable))) == 0:
            return False
        return True

    @staticmethod
    def _device_present(params: dict, devid_key: str) -> bool:
        """A compass slot holds a real device when its DEV_ID is non-zero.

        When DEV_ID is absent we cannot tell, so default to ``True`` (present) so a
        log that simply doesn't record DEV_IDs still gets the primary check.
        """
        devid = params.get(devid_key)
        if devid is None:
            return True
        return float(devid) != 0.0

    # -- accelerometer -------------------------------------------------------

    def _accel_findings(self, log: FlightLog) -> list[Finding]:
        params = log.params
        scale = [params.get("INS_ACCSCAL_" + a) for a in ("X", "Y", "Z")]
        offset = [params.get("INS_ACCOFFS_" + a) for a in ("X", "Y", "Z")]
        # Only evaluate when all six params exist.
        if any(v is None for v in scale) or any(v is None for v in offset):
            return []
        scale_default = all(float(v) == ACC_DEFAULT_SCALE for v in scale)  # type: ignore[arg-type]
        offset_default = all(float(v) == ACC_DEFAULT_OFFSET for v in offset)  # type: ignore[arg-type]
        if not (scale_default and offset_default):
            return []
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Accelerometer appears uncalibrated (default scale/offset)",
                "The accelerometer is at factory defaults: INS_ACCSCAL_X/Y/Z are all exactly 1.0 and "
                "INS_ACCOFFS_X/Y/Z are all exactly 0.0, which means accelerometer calibration was never "
                "run. The vehicle can still fly, but an uncalibrated accelerometer can bias the level "
                "reference and the EKF.",
                recommendation="Run the accelerometer (3-axis level) calibration in the ground station.",
                message_types=[],
                samples={"acc_scale_x": 1.0, "acc_offset_x": 0.0},
            )
        ]


def _stick_rest_finding(log: FlightLog) -> Finding | None:
    """A Copter or heli whose roll, pitch or yaw stick rested outside RCn_TRIM +/- RCn_DZ."""
    kind = log.meta.vehicle_kind
    if kind not in ("copter", "heli") or not log.has("RCIN"):
        return None
    p = log.params
    off: list[str] = []
    samples: dict[str, float] = {}
    first: float | None = None
    for axis, rcmap, default_ch in _STICKS:
        ch = int(p.get(rcmap, default_ch))
        trim = p.get(f"RC{ch}_TRIM")
        t, v = log.series("RCIN", f"C{ch}")
        armed = log.armed_mask(t) if t.size else None
        if trim is None or armed is None or not armed.any():
            continue
        t, v = t[armed], v[armed]
        default_dz = HELI_YAW_DZ_DEFAULT if kind == "heli" and axis == "yaw" else STICK_DZ_DEFAULT[axis]
        dz = p.get(f"RC{ch}_DZ", default_dz)
        values, counts = np.unique(np.round(v), return_counts=True)
        rest = float(values[np.argmax(counts)])
        if abs(rest - trim) > STICK_REST_MAX_OFFSET_US:
            continue
        outside = (np.abs(v - rest) <= STICK_REST_JITTER_US) & ((v < trim - dz) | (v > trim + dz))
        share = float(np.mean(outside))
        if share < STICK_REST_SHARE:
            continue
        off.append(
            f"{axis} (RC{ch}: rests at {rest:.0f} us, RC{ch}_TRIM {trim:.0f} +/- RC{ch}_DZ {dz:.0f}, "
            f"{share * 100:.0f}% of the armed time)"
        )
        samples[f"{axis}_rest_us"] = rest
        samples[f"{axis}_trim_us"] = float(trim)
        samples[f"{axis}_rest_outside_share"] = round(share, 2)
        t0 = float(t[np.argmax(outside)])
        first = t0 if first is None else min(first, t0)
    if not off:
        return None
    axes = ", ".join(o.split(" ")[0] for o in off)
    return make_finding(
        "calibration",
        Severity.WARN,
        f"Stick rests outside its trim deadzone ({axes})",
        "With the stick released, ArduPilot reads no input only within RCn_TRIM +/- RCn_DZ. "
        + "; ".join(o[0].upper() + o[1:] for o in off)
        + ". Outside that band the resting stick is a constant input: the vehicle drifts or turns "
        "in modes that take stick input, and Auto takes yaw from it.",
        recommendation="Recalibrate the radio (with the transmitter trims centred) so RCn_TRIM matches where "
        "each stick rests, or centre the transmitter trims.",
        time_start_s=first,
        message_types=["RCIN", "PARM"],
        samples=samples,
    )


def _plane_orientation_finding(log: FlightLog) -> Finding | None:
    """Plane: an attitude that banks against every GPS turn and pitches against the flight path."""
    if log.meta.vehicle_kind != "plane" or not log.has("GPS") or not log.has("ATT"):
        return None
    insts = log.instances("GPS")
    tg, (status, speed, course, vz) = log.series_many(
        "GPS", ["Status", "Spd", "GCrs", "VZ"], insts[0] if len(insts) > 1 else None
    )
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if tg.size < ORIENT_MIN_SAMPLES or ta.size < 2:
        return None
    turn = np.degrees(np.gradient(np.unwrap(np.radians(course)), tg))
    bank = np.interp(tg, ta, roll)
    nose = np.interp(tg, ta, pitch)
    flying = log.flying_mask(tg)
    moving = (status >= 3) & (speed > ORIENT_MIN_SPEED_MS)
    if flying is not None:
        moving &= flying
    turning = moving & (np.abs(bank) > ORIENT_MIN_BANK_DEG) & (np.abs(turn) > ORIENT_MIN_TURN_DPS)
    if int(turning.sum()) < ORIENT_MIN_SAMPLES:
        return None
    against = np.sign(bank[turning]) != np.sign(turn[turning])
    share = float(np.mean(against))
    path = np.degrees(np.arctan2(-vz[moving], speed[moving]))
    if share < ORIENT_WRONG_SHARE or np.std(path) == 0 or np.std(nose[moving]) == 0:
        return None
    corr = float(np.corrcoef(nose[moving], path)[0, 1])
    if not corr < 0:
        return None
    orient = log.params.get("AHRS_ORIENTATION")
    orient_txt = f" (AHRS_ORIENTATION {orient:.0f})" if orient is not None else ""
    return make_finding(
        "calibration",
        Severity.CRITICAL,
        "Attitude estimate mirrored against the GPS motion",
        f"In {share * 100:.0f}% of {int(turning.sum())} samples of banked, turning flight the attitude "
        "(ATT.Roll) banked away from the turn the GPS course showed, and the pitch moved against the "
        f"climb and descent of the GPS flight path (correlation {corr:.2f}). A plane banks into its turns "
        "and pitches with its flight path, so the autopilot's attitude was mirrored: the board is "
        f"mounted differently from its orientation setting{orient_txt}, and every stabilized mode "
        "corrects the wrong way.",
        recommendation=(
            "Before flying again, check AHRS_ORIENTATION against how the board is mounted: tilt the plane "
            "on the ground and confirm the artificial horizon moves the same way, then redo the "
            "accelerometer calibration in that orientation."
        ),
        time_start_s=float(tg[turning][0]),
        time_end_s=float(tg[turning][-1]),
        message_types=["ATT", "GPS"],
        samples={
            "bank_against_turn_share": round(share, 2),
            "turn_samples": float(int(turning.sum())),
            "pitch_path_correlation": round(corr, 2),
        },
    )
