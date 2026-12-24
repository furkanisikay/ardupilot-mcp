# SPDX-License-Identifier: AGPL-3.0-only
"""Compass / magnetometer check.

Reads the ``MAG`` message: per-axis magnetic field (MagX/Y/Z, milligauss). A
healthy magnetometer sees a roughly constant total field magnitude regardless of
throttle/heading, because the Earth's field is what dominates. When motor wiring
or current draw bleeds into the compass, the measured magnitude swings with
throttle — the classic "compass interference" failure that corrupts the EKF's
yaw estimate and causes toilet-bowling / fly-aways. The interference itself is fitted as a body-fixed
vector per ampere, with the craft's own rotation taken out by the gyro.

We quantify that swing with the magnitude of ``mag = sqrt(MagX^2+MagY^2+MagZ^2)``:
its coefficient of variation (std/mean) grades the field; the peak-to-peak spread
relative to the mean is reported as evidence only (one glitched sample sets it). We also flag implausibly large
hard-iron offsets from COMPASS_OFS_X/Y/Z when those params are present.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import make_finding, safe_max, safe_min, throttle_shares

# Coefficient of variation (std/mean) of field magnitude. A clean compass sits
# well under 0.1; sustained interference pushes it up.
WARN_CV = 0.30
CRIT_CV = 0.60
# At most LONE_MAX readings in a row more than LONE_SHARE off the median field are single wrong readings. When the field varies by no
# more than GLITCH_REST_CV without them, they alone made it look unstable: 0.04 in forum log 47031_0; in the 1036 logs every other
# compass past WARN_CV still varies by 0.24 or more without them.
LONE_MAX, LONE_SHARE, GLITCH_REST_CV = 2, 0.5, 0.1
# Peak-to-peak spread (max-min)/mean is reported as evidence only. It is not a trigger:
# one glitched sample sets it, and on 154 compass instances from 100 forum logs it
# exceeded 0.60 on 55 (36 %) while CV > 0.30 did so on 10 (6 %); none of the labelled
# flights among the 55 was a compass fault (bench/real_crashes.json).
# Design choice: the swing is a missing calibration, not the motors, when one constant offset taken out of the field leaves a strength
# steady to FIXED_OFFSET_CV and within the 185-875 mGauss the firmware arms with. The fit needs a craft that banked: the field spread
# over FIXED_OFFSET_SPREAD of that strength in its narrowest direction too. Four forum logs, all of wings (0.16 to 0.37), leave
# 0.010 to 0.017; the next one that banked as much leaves 0.058. Copters that stay near level reach 0.07 at most with a good fit.
FIXED_OFFSET_CV, FIXED_OFFSET_SPREAD = 0.04, 0.1
FIELD_MIN_MGAUSS, FIELD_MAX_MGAUSS = 185.0, 875.0
# Need a meaningful number of samples before the statistics mean anything.
MIN_SAMPLES = 10

# The compass the EKF fuses: EKF3 announces it as "EKF3 IMU%u MAG%u initial/in-flight yaw alignment
# complete" and "EKF3 IMU%u switching to compass %u" (magSelectIndex, the compass instance; Copter-4.6.3
# libraries/AP_NavEKF3/AP_NavEKF3_MagFusion.cpp, AP_NavEKF3_Measurements.cpp). XKFS.MI logs the same index
# all flight ("compass selection index", AP_NavEKF3/LogStructure.h), so it counts when no message was sent.
EKF_MAG_RE = re.compile(r"EKF3 IMU\d+ (?:MAG(\d+) \S+ yaw alignment complete|switching to compass (\d+))")
# CompassMot interference bands (% field change at full throttle): <30 acceptable,
# 30-60 grey zone, >60 unacceptable.
# https://ardupilot.org/copter/docs/common-compass-setup-advanced.html
INTERFERENCE_GREY_PCT = 30.0
INTERFERENCE_BAD_PCT = 60.0
INTERFERENCE_TITLE = "Compass interference from motors/current"
# Design choices for the fit: changes over 1 s in which the craft turned less than 0.35 rad (20 deg), at least
# 50 of them, a load that spans 5 A or 0.15 of the throttle, and a load that explains half of what is left once
# the turn is out. In the forum logs 12 of the 16 flights with a compass in use past 60% had the EKF reject it,
# 33 of the 120 others did.
INTERFERENCE_STEP_S, INTERFERENCE_MAX_TURN_RAD, INTERFERENCE_MIN_PAIRS = 1.0, 0.35, 50
INTERFERENCE_MIN_R2 = 0.5
MIN_CURRENT_SPAN_A, MIN_THROTTLE_SPAN = 5.0, 0.15
# Heading against the way the craft really moves. A copter speeds up where it leans, by g * tan(lean) (the same model as
# AC_PosControl::accel_to_lean_angles), less the drag of its speed through the wind. Over HEADING_WINDOW_S the GPS
# acceleration is fitted as c * (lean turned by ATT.Yaw) + d * (GPS velocity) + wind, all as north + i * east, and the angle of
# c is the heading error. Design choices: a window counts when the lean explains HEADING_MIN_R2 of what speed and wind leave,
# with c between HEADING_GAIN; the finding needs HEADING_SHARE of the windows past HEADING_OFF_DEG, where half of every push
# goes sideways (firmware refuses to arm when two estimators differ by 20 deg, ATTITUDE_CHECK_THRESH_YAW_RAD, AP_AHRS.cpp,
# Copter-4.6.3). Of 196 forum copters and helicopters with such a window the median error of a flight is 3 deg on half of
# them, 13 or less on 90%, and 36 to 104 on the five that fire (88482_0, 116663_1, 119470_0, 124767_0, 139371_0); the next is at 24.
HEADING_WINDOW_S, HEADING_STEP_S, HEADING_LAG_S, HEADING_MIN_FLOWN_S = 40.0, 0.2, 0.1, 20.0
HEADING_MIN_R2, HEADING_GAIN, HEADING_SHARE, HEADING_OFF_DEG = 0.6, (0.5, 1.6), 0.5, 30.0
HEADING_MAX_LEAN_DEG = 35.0
# Design choice: in a faster turn than this the unknown part of the GPS delay (0.1 to 0.2 s) turns the measured direction too far.
HEADING_MAX_TURN_DPS = 90.0
GRAVITY = 9.80665
_COMPASS_USE = ("COMPASS_USE", "COMPASS_USE2", "COMPASS_USE3")


@register_check
class CompassCheck(Check):
    id = "compass"
    title = "Compass / magnetometer"
    category = "compass"
    requires = {"MAG"}
    description = (
        "Per-compass field-strength stability from MAG, and the field the motor current adds from MAG + IMU + BAT/CTUN "
        "(offsets are covered by the calibration check); on a copter or helicopter also a heading that does not fit the way it "
        "moves when it leans."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        # Each compass has its own field magnitude (an external mag far from the
        # wiring reads differently to the internal one), so interleaving them would
        # turn two perfectly stable compasses into a fake "unstable field".
        insts = log.instances("MAG")
        used = _ekf_compasses(log) if len(insts) > 1 else None
        findings: list[Finding] = []
        for inst in insts:
            off = inst < len(_COMPASS_USE) and log.params.get(_COMPASS_USE[inst]) == 0
            for f in self._stability_findings(log, inst) + self._interference_findings(log, inst):
                if len(insts) > 1:
                    f.title += f" (compass {inst + 1}{', switched off' if off else ''})"
                    f.explanation = f"Compass {inst + 1}: " + f.explanation
                    f.evidence.samples["compass_instance"] = inst
                if off:
                    f.severity = Severity.INFO
                    f.evidence.time_start_s = None  # so it does not lead the notes
                    f.evidence.samples["ekf_unused"] = 1.0
                    f.explanation += (
                        f" {_COMPASS_USE[inst]} is 0, so the autopilot does not use this compass."
                    )
                elif used and inst not in used:
                    # A backup the EKF never selected did not steer the heading in this flight.
                    f.evidence.samples["ekf_unused"] = 1.0
                    f.evidence.time_start_s = None  # so it does not lead the report
                    measured = f.evidence.samples.get("interference_pct", 100.0) > INTERFERENCE_BAD_PCT
                    f.severity = min(
                        f.severity, Severity.WARN if measured else Severity.INFO, key=lambda s: s.rank
                    )
                    in_use = ", ".join(str(i + 1) for i in sorted(used))
                    f.explanation += (
                        f" The EKF never used this compass in this log: it selected only compass {in_use} (MI in XKFS, XKF2 or NKF2, MSG). "
                        "It is a backup that would corrupt the heading if the EKF switched to it."
                    )
                elif f.title.startswith(INTERFERENCE_TITLE):
                    f.explanation += " The heading the EKF takes from this compass swings with the throttle."
                findings.append(f)
        if (heading := _heading_error_finding(log)) is not None:
            findings.append(heading)
        return findings

    def _interference_findings(self, log: FlightLog, inst: int = 0) -> list[Finding]:
        """The field the motor current adds to this compass, as a vector fixed in the body.

        Over INTERFERENCE_STEP_S the earth's field only turns with the craft, and the gyro says by how
        much. What the reading changed beyond that turn is fitted as ``k * change in current``. No
        heading is needed, so interference that has already pulled the heading off still shows, and so
        does a horizontal field that leaves the magnitude unchanged. |k| * current / field is the figure
        CompassMot reports.
        """
        imus = log.instances("IMU")
        tm, field = log.series_many("MAG", ["MagX", "MagY", "MagZ"], inst)
        tg, gyro = log.series_many("IMU", ["GyrX", "GyrY", "GyrZ"], imus[0] if imus else None)
        load = _motor_load(log)
        armed = log.armed_mask(tm)
        if load is None or min(tm.size, tg.size) < INTERFERENCE_MIN_PAIRS:
            return []
        source, unit, tl, level = load
        b, g = np.vstack(field), np.vstack(gyro)
        turned = np.zeros_like(g)
        turned[:, 1:] = np.cumsum((g[:, 1:] + g[:, :-1]) / 2.0 * np.diff(tg), axis=1)
        end = np.searchsorted(tm, tm + INTERFERENCE_STEP_S)
        start = np.flatnonzero(end < tm.size)
        end = end[start]
        ok = (tm[end] - tm[start] < 1.5 * INTERFERENCE_STEP_S) & (tm[start] >= tg[0]) & (tm[end] <= tg[-1])
        if armed is not None:
            ok &= armed[start] & armed[end]
        start, end = start[ok], end[ok]
        angle = np.vstack([np.interp(tm[end], tg, a) - np.interp(tm[start], tg, a) for a in turned])
        ok = np.linalg.norm(angle, axis=0) < INTERFERENCE_MAX_TURN_RAD
        start, end, angle = start[ok], end[ok], angle[:, ok]
        if start.size < INTERFERENCE_MIN_PAIRS:
            return []
        at = np.interp(tm, tl, level)
        step = at[end] - at[start]
        added = b[:, end] - _turn_back(b[:, start], angle)
        power, total = float(step @ step), float((added**2).sum())
        if power == 0.0 or total == 0.0:
            return []
        k = added @ step / power
        r2 = 1.0 - float(((added - np.outer(k, step)) ** 2).sum()) / total
        used = at if armed is None else at[armed]
        full = float(np.percentile(used, 99) - np.percentile(used, 1))
        strength = float(np.median(np.linalg.norm(b, axis=0)))
        if r2 < INTERFERENCE_MIN_R2 or strength <= 0.0:
            return []
        pct = 100.0 * float(np.linalg.norm(k)) * full / strength
        if pct <= INTERFERENCE_GREY_PCT:
            return []
        # CompassMot gives its percentage for full throttle, whatever throttle the test reached (compassmot.cpp).
        at_full = pct / full if unit == "of full throttle" else pct
        return [
            make_finding(
                self.id,
                Severity.WARN if at_full > INTERFERENCE_BAD_PCT else Severity.INFO,
                INTERFERENCE_TITLE,
                f"Each time the motors drew more, the compass reading moved by the same body-fixed vector: "
                f"{pct:.0f}% of the measured field ({strength:.0f} mGauss) over this flight's range of {full:.3g} {unit} "
                f"({source}). The craft's own rotation, from the gyro, is taken out first; the load explains {r2 * 100:.0f}% "
                f"of what is left. ArduPilot's CompassMot guidance: under {INTERFERENCE_GREY_PCT:.0f}% is acceptable, "
                f"{INTERFERENCE_GREY_PCT:.0f}-{INTERFERENCE_BAD_PCT:.0f}% is a grey zone, above "
                f"{INTERFERENCE_BAD_PCT:.0f}% is unacceptable."
                + (
                    f" CompassMot counts to full throttle, which makes it {at_full:.0f}%."
                    if at_full > pct * 1.1
                    else ""
                ),
                recommendation=(
                    "Move the compass away from the battery, power wiring and ESCs (an external GPS/compass mast helps), "
                    "twist the battery leads, and then run the CompassMot calibration with a current sensor."
                ),
                # A whole-log statistic, not an event: no time, so it does not lead the report.
                message_types=["MAG", "IMU", source.split(".")[0]],
                samples={
                    "interference_pct": round(pct, 1),
                    "interference_full_pct": round(at_full, 1),
                    "interference_r2": round(r2, 2),
                    "field_mgauss": round(strength, 1),
                    "load_span": round(full, 3),
                },
            )
        ]

    def _stability_findings(self, log: FlightLog, inst: int = 0) -> list[Finding]:
        times, (mx, my, mz) = log.series_many("MAG", ["MagX", "MagY", "MagZ"], inst)
        if times.size < MIN_SAMPLES:
            return []

        mag = np.sqrt(mx * mx + my * my + mz * mz)
        # In flight only: on the ground the craft is carried, set down next to cars and
        # metal, or powered up; none of that is in-flight compass behaviour.
        flying = log.flying_mask(times)
        if flying is not None:
            times, mag, mx, my, mz = times[flying], mag[flying], mx[flying], my[flying], mz[flying]
            if mag.size < MIN_SAMPLES:
                return []
        mean = float(np.mean(mag))
        if mean <= 0.0:
            # Degenerate (all-zero / no field): can't form a ratio. Nothing to say.
            return []
        std = float(np.std(mag))
        vmin = safe_min(mag) or 0.0
        vmax = safe_max(mag) or 0.0
        cv = std / mean
        range_ratio = (vmax - vmin) / mean

        if not cv > WARN_CV:  # NaN too
            return []

        lone = _lone_readings(mag)
        rest = mag[~lone]
        glitches = bool(lone.any()) and float(np.std(rest) / np.mean(rest)) <= GLITCH_REST_CV
        if glitches:
            sev = Severity.CRITICAL if cv > CRIT_CV else Severity.WARN
            when = ", ".join(f"{t:.1f}" for t in times[lone][:3])
            msg = (
                f"{int(lone.sum())} single reading(s) of {mag.size} are far off (t={when} s, up to {vmax:.0f} mGauss), while "
                f"the field between them is steady: a mean of {float(np.mean(rest)):.0f} mGauss, varying by "
                f"{float(np.std(rest) / np.mean(rest)) * 100:.0f}%. Motor current moves a field for as long as it flows; one "
                "wrong value between two right ones is a reading that went wrong on its way, from a compass, a cable or a bus "
                "that fails. A single one can make the EKF turn its heading to it."
            )
            rec = (
                "Check the compass cable and its connectors, keep an I2C cable short, and replace the compass module if "
                "it goes on; until then fly on another compass."
            )
        elif cv > CRIT_CV:
            sev = Severity.CRITICAL
            msg = (
                f"Magnetic field magnitude is very unstable: coefficient of variation "
                f"{cv:.2f} (>{CRIT_CV:.2f}), swinging between {vmin:.0f} and {vmax:.0f} mGauss "
                f"around a mean of {mean:.0f}. A field that varies this much almost always means "
                "motor/current interference is coupling into the compass, which corrupts the EKF "
                "yaw estimate (toilet-bowling, fly-aways)."
            )
            rec = (
                "Re-site or re-calibrate the compass away from power wiring/ESCs; "
                "enable COMPASS_MOT current compensation, or prefer an external compass."
            )
        else:
            sev = Severity.WARN
            msg = (
                f"Magnetic field magnitude varies a lot: coefficient of variation {cv:.2f} "
                f"(>{WARN_CV:.2f}), peak-to-peak {(vmax - vmin):.0f} mGauss "
                f"({range_ratio * 100:.0f}% of the {mean:.0f} mGauss mean), range {vmin:.0f}-{vmax:.0f}. "
                "This is consistent with motor/current interference bleeding into the compass."
            )
            rec = (
                "Check compass placement relative to power wiring; consider COMPASS_MOT "
                "calibration or an external compass."
            )

        samples: dict[str, float] = {}
        fixed = None if glitches else _fixed_offset(np.column_stack([mx, my, mz]))
        if fixed is not None:
            offset, left = fixed
            samples = {"fixed_offset_mgauss": round(offset, 1), "cv_without_offset": round(left, 3)}
            msg = (
                f"Magnetic field magnitude swings between {vmin:.0f} and {vmax:.0f} mGauss (coefficient of variation {cv:.2f}) as "
                f"the craft turns and leans. One constant offset of {offset:.0f} mGauss explains it: without it the variation is "
                f"{left:.2f}. A magnet, steel part or steady current near the compass does that, or a missing calibration; "
                "the changing motor current does not."
            )
            rec = (
                "Calibrate the compass on the finished craft, away from metal. If the offset comes back too large, move the "
                "compass away from the battery wiring, magnets and steel parts."
            )
        t0 = float(times[0]) if times.size else None
        t1 = float(times[-1]) if times.size else None
        return [
            make_finding(
                self.id,
                sev,
                "Unstable compass field strength",
                msg,
                recommendation=rec,
                time_start_s=t0,
                time_end_s=t1,
                message_types=["MAG"],
                samples={
                    "mean_mag": round(mean, 1),
                    "std_mag": round(std, 1),
                    "cv": round(cv, 3),
                    "min_mag": round(vmin, 1),
                    "max_mag": round(vmax, 1),
                    "range_ratio": round(range_ratio, 3),
                    **({"lone_readings": int(lone.sum())} if glitches else {}),
                    **samples,
                },
            )
        ]


def _lone_readings(mag: np.ndarray) -> np.ndarray:
    """Which readings stand LONE_SHARE off the median field in runs of LONE_MAX at most."""
    middle = float(np.median(mag))
    off = np.abs(mag - middle) > LONE_SHARE * middle
    edges = np.flatnonzero(np.diff(off.astype(int), prepend=0, append=0))
    for start, end in edges.reshape(-1, 2):
        if end - start > LONE_MAX:
            off[start:end] = False
    return off


def _fixed_offset(field: np.ndarray) -> tuple[float, float] | None:
    """(length of the constant offset in the field, variation of its strength without it) when that offset explains the swing."""
    # A sphere: |field|^2 = 2 * field . offset + const.
    fit = np.linalg.lstsq(
        np.column_stack([2 * field, np.ones(len(field))]), (field**2).sum(axis=1), rcond=None
    )[0]
    strength = np.linalg.norm(field - fit[:3], axis=1)
    mean, left = float(strength.mean()), float(strength.std() / strength.mean())
    spread = float(np.linalg.svd(field - field.mean(axis=0), compute_uv=False)[2]) / len(field) ** 0.5
    if (
        left > FIXED_OFFSET_CV
        or not FIELD_MIN_MGAUSS <= mean <= FIELD_MAX_MGAUSS
        or spread < FIXED_OFFSET_SPREAD * mean
    ):
        return None
    return float(np.linalg.norm(fit[:3])), left


def heading_errors(log: FlightLog) -> list[tuple[float, float]]:
    """(start, heading error in degrees, positive when the craft really points further clockwise) of each window that tells."""
    from .attitude import height_over_takeoff

    ta, (roll, pitch, yaw) = log.series_many("ATT", ["Roll", "Pitch", "Yaw"])
    tg, (status, speed, course) = log.series_many(
        "GPS", ["Status", "Spd", "GCrs"], min(log.instances("GPS"), default=None)
    )
    fix = (status >= 3) & np.isfinite(speed) & np.isfinite(course)
    tg, speed, course = tg[fix], speed[fix], course[fix]
    if ta.size < 2 or tg.size < 2 or tg[-1] - tg[0] < HEADING_MIN_FLOWN_S:
        return []
    velocity = speed * np.exp(1j * np.radians(course))
    lean = np.clip(np.radians([roll, pitch]), -1.2, 1.2)
    push = GRAVITY * (-np.tan(lean[1]) + 1j * np.tan(lean[0])) * np.exp(1j * np.radians(yaw))
    pushed = np.concatenate([[0.0], np.cumsum((push[1:] + push[:-1]) / 2 * np.diff(ta))])
    t = np.arange(tg[0] + 1.0, tg[-1] - 1.0, HEADING_STEP_S)
    flying, height = log.flying_mask(t), height_over_takeoff(log, t)
    if flying is None:
        return []
    use = flying & (np.interp(t, tg[1:], np.diff(tg)) < 0.5)
    use &= np.degrees(np.hypot(*(np.interp(t, ta, a) for a in lean))) < HEADING_MAX_LEAN_DEG
    turned = np.interp(t, ta, np.degrees(np.unwrap(np.radians(yaw))))
    use &= np.abs(np.gradient(turned, HEADING_STEP_S)) < HEADING_MAX_TURN_DPS
    if height is not None:
        use &= height > 1.5
    t = t[use]
    # Both sides are the change over 1 s; the GPS velocity comes HEADING_LAG_S late.
    gained = np.interp(t + 0.5, tg, velocity) - np.interp(t - 0.5, tg, velocity)
    due = np.interp(t + 0.5 - HEADING_LAG_S, ta, pushed) - np.interp(t - 0.5 - HEADING_LAG_S, ta, pushed)
    other = np.column_stack([np.interp(t, tg, velocity), np.ones(t.size)])
    out = []
    for start in np.arange(t[0], t[-1], HEADING_WINDOW_S) if t.size else []:
        w = (t >= start) & (t < start + HEADING_WINDOW_S)
        if np.count_nonzero(w) * HEADING_STEP_S < HEADING_MIN_FLOWN_S:
            continue
        # What speed and wind explain comes out of both sides first; the rest is the plain fit of one on the other.
        a, b = (y[w] - other[w] @ np.linalg.lstsq(other[w], y[w], rcond=None)[0] for y in (gained, due))
        aa, bb, ba = (float(np.vdot(a, a).real), float(np.vdot(b, b).real), np.vdot(b, a))
        if min(aa, bb) <= 0 or abs(ba) ** 2 / (aa * bb) < HEADING_MIN_R2:
            continue
        if HEADING_GAIN[0] <= abs(ba) / bb <= HEADING_GAIN[1]:
            out.append((float(start), float(np.degrees(np.angle(ba)))))
    return out


HEADING_TITLE = "Heading is about"


def _heading_error_finding(log: FlightLog) -> Finding | None:
    """Copter, heli: leaning one way moves the craft another way, so its heading is wrong."""
    if log.meta.vehicle_kind not in ("copter", "heli"):
        return None
    errors = heading_errors(log)
    off = [(t, e) for t, e in errors if abs(e) >= HEADING_OFF_DEG]
    if not off or len(off) < HEADING_SHARE * len(errors):
        return None
    worst = max((e for _, e in off), key=abs)
    typical = float(np.median([abs(e) for _, e in off]))
    return make_finding(
        CompassCheck.id,
        Severity.WARN,
        f"{HEADING_TITLE} {typical:.0f} deg wrong in flight",
        f"When the craft leans, it speeds up in a direction {typical:.0f} deg away from the one its heading (ATT.Yaw) gives, in "
        f"{len(off)} of the {len(errors)} stretches of {HEADING_WINDOW_S:.0f} s that tell (the worst {abs(worst):.0f} deg: it really "
        f"points further {'clockwise' if worst > 0 else 'counter-clockwise'} than it believes). Measured from the GPS velocity, with "
        "the drag and a steady wind taken out. With the heading this far off every correction in Loiter, Auto, RTL and Guided "
        "goes partly sideways, so the craft circles or runs away. A line or tether that pulls on the craft looks the same.",
        recommendation="Do not fly GPS modes before the heading is right. Compare ATT.Yaw with the real direction on the ground, away "
        "from metal; check the compass orientation (COMPASS_ORIENT), move the compass away from the battery wires and motors, "
        "calibrate it again outdoors, and then fly a short leg forward in Stabilize or AltHold first. With a GPS heading "
        "(EK3_SRC1_YAW 2 or 3) check the antenna positions instead.",
        # One stretch alone, which a gust or a line can bend, does not lead the report.
        time_start_s=off[0][0] if len(off) > 1 else None,
        time_end_s=off[-1][0] + HEADING_WINDOW_S if len(off) > 1 else None,
        message_types=["ATT", "GPS"],
        samples={
            "heading_error_deg": round(worst, 0),
            "stretches_off": len(off),
            "stretches": len(errors),
            "off_from_s": round(off[0][0], 1),
            "off_to_s": round(off[-1][0] + HEADING_WINDOW_S, 1),
        },
    )


def _motor_load(log: FlightLog) -> tuple[str, str, np.ndarray, np.ndarray] | None:
    """(source, unit, times, level): the battery current that varied most, else the throttle output."""
    best = None
    src = "BAT" if log.has("BAT") else "CURR"  # CURR up to Copter 3.5
    insts: list[int | None] = [*log.instances(src)]
    for inst in insts or [None]:
        t, amps = log.series(src, "Curr", inst)
        if t.size > 1 and np.ptp(amps) >= max(MIN_CURRENT_SPAN_A, np.ptp(best[3]) if best else 0.0):
            best = (f"{src}.Curr", "A", t, amps)
    if best is not None:
        return best
    for source, t, share in throttle_shares(log):
        if np.ptp(share) >= MIN_THROTTLE_SPAN:
            return source, "of full throttle", t, share
    return None


def _turn_back(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Earth-fixed vectors ``v`` (3, n) as the body sees them after turning by ``angle`` (rotation vectors)."""
    size = np.linalg.norm(angle, axis=0)
    axis = angle / np.maximum(size, 1e-12)
    cos, sin = np.cos(size), np.sin(size)
    along = np.sum(axis * v, axis=0)
    return np.asarray(v * cos - np.cross(axis, v, axis=0) * sin + axis * along * (1.0 - cos))


def _ekf_compasses(log: FlightLog) -> set[int]:
    """Compass instances (0-based) the EKF selected in flight or announced it fused; empty when unknown."""
    # XKFS since Copter 4.1; before, and in EKF2, MI is a field of the EKF's second record (LogStructure.h, Copter-4.0.7).
    ekf3 = ("XKFS", "XKF2")
    sources = ("NKF2", *ekf3) if log.params.get("AHRS_EKF_TYPE") == 2 else (*ekf3, "NKF2")
    times, selected = log.series(next((s for s in sources if "MI" in log.fields(s)), "XKFS"), "MI")
    flying = log.flying_mask(times)
    used = {int(i) for i in np.unique(selected if flying is None else selected[flying])}
    for rec in log.get("MSG"):
        text = rec.get("Message")
        m = EKF_MAG_RE.search(text) if isinstance(text, str) else None
        if m:
            used.add(int(m.group(1) or m.group(2)))
    return used
