# SPDX-License-Identifier: AGPL-3.0-only
"""Barometer that follows the throttle (multirotor) or the airspeed (plane).

Prop wash or duct airflow over the barometer changes the pressure it reads with the thrust,
so its altitude rises and falls with the throttle while the vehicle's real height does not.
The EKF's height then follows the throttle, which the altitude controller answers with more
throttle: altitude-hold surges and bounces. Firmware 4.7 can subtract a thrust-proportional
pressure, ``BARO1_THST_SCALE`` ("This value scaled by the normalized thrust is subtracted from
the barometer pressure ... for local pressure difference induced by the props",
libraries/AP_Baro/AP_Baro.cpp, Copter-4.7.1, on boards built with AP_BARO_THST_COMP_ENABLED).

The check compares the barometer's altitude with the GPS altitude, an independent height,
removes their slow drift apart (a 30 s running median: weather, baro temperature, GPS bias),
and asks whether what is left follows the throttle (CTUN.ThO).

On a plane the air moving past the fuselage does the same: the pressure at the barometer differs from the
still-air pressure by a share of the dynamic pressure, which grows with the square of the speed. The firmware
models it as BARO1_WCF_FWD, "the ratio of static pressure error to dynamic pressure" (AP_Baro_Wind.cpp,
Plane-4.6.3). A share k moves the altitude by k * v^2 / 2g: 20 m at 20 m/s for k = 1. The plane check takes that
step where the plane speeds up from a hover or a standstill to flying speed.

On a copter the same air shows at take-off, however short the flight: the barometer moves by metres as the propellers
spin up while the GPS altitude stays where it was.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import make_finding

FIX_3D = 3
# Design choice: the slow drift between barometer and GPS altitude is the running median
# over this window; what is left is the fast, thrust-driven part.
DRIFT_WINDOW_S = 30.0
# Design choice: the residual follows the throttle when they correlate at least this well...
MIN_CORRELATION = 0.6
# ...and the barometer moves at least this much (m) between zero and full throttle...
MIN_SLOPE_M = 5.0
# ...over a flight whose throttle varied enough to tell (standard deviation of CTUN.ThO).
MIN_THROTTLE_STD = 0.03
MIN_SAMPLES = 100
# Validation: on the 48 benchmark logs the two flights of the cinewhoop whose thread found
# thrust-dependent barometer errors (145480) correlate 0.79 and 0.83 with the climb rate held
# out; every other copter log is at most 0.47.

# Plane: the step in baro minus GPS altitude from below SLOW_MS to above FLYING_MS, medians within STEP_WINDOW_S
# before and after, at least STEP_MIN_S of each; the flying part only while climbing or sinking slower than
# LEVEL_CLIMB_MS, because the GPS altitude lags. Design choices: MIN_SPEED_STEP_M and MIN_PRESSURE_RATIO. On the
# 65 forum plane logs with such a step the five past both are 145846_0 (17 m, 0.74; the thread named it as the
# cause of the crash), 140099_0 (19 m, 0.59), 145765_0 (14 m, 0.42), 30619_0 (13 m, 0.43) and 142129_1 (-12 m,
# -0.46), and in each the error goes away again when the plane slows down; the next is 9.5 m with 0.26.
SLOW_MS, FLYING_MS, LEVEL_CLIMB_MS = 5.0, 12.0, 3.0
STEP_WINDOW_S, STEP_MIN_S = 30.0, 3.0
MIN_SPEED_STEP_M, MIN_PRESSURE_RATIO = 10.0, 0.4
CLIMB_SMOOTH_S = 2.0

# Copter: from SPIN_UP_BEFORE_S (start, end) before take-off to SPIN_UP_AFTER_S after it the barometer moves at least
# SPIN_UP_STEP_M against the GPS altitude for SPIN_UP_HOLD_S, and more than twice as far as the GPS altitude itself, which
# lay within SPIN_UP_GROUND_M on the ground. Design choices. EKF3 ignores a fall of up to 4 m in the ground effect
# (EK3_GND_EFF_DZ, AP_NavEKF3.cpp, Copter-4.6.3). On 524 real logs five pass, 7.8 m to 13.2 m (142695_2, 142695_3,
# 133889_0, 133891_1, 133248_0); then come the two logs of the ducted 145480, 5.7 m and 4.8 m, and the rest are at 4.4 m or less.
SPIN_UP_BEFORE_S, SPIN_UP_AFTER_S, SPIN_UP_HOLD_S = (7.0, 1.0), 8.0, 1.0
SPIN_UP_STEP_M, SPIN_UP_GROUND_M = 6.0, 3.0
SPIN_UP_GROUND_S = 2.0  # the log must show at least this much of the ground before the take-off
# The height the copter flies on (CTUN.Alt) followed when it left the GPS altitude by half of that, up to 4 s later.
SPIN_UP_FOLLOW_S = 4.0
# Design choice: how far the GPS altitude may lag behind the barometer in a climb.
SPIN_UP_LAGS_S = (0.5, 1.0, 1.5)
SPIN_UP_TITLE = "Barometer altitude jumped as the propellers spun up"
# Copter, without a GPS too: as the motors stop, a craft that stood level and still (CTUN.CRt) cannot rise, so a barometer that does was
# held down by the propellers' air. The firmware expects up to 4 m of that near the ground (EK3_GND_EFF_DZ, AP_NavEKF3.cpp, Copter-4.6.3).
# Design choices: the medians over STOP_BEFORE_S and STOP_AFTER_S around the stop, and a warning from SPIN_UP_STEP_M on. Of 459 forum copters
# with such a stop three pass: 121399_0 (9.1 m and 6.0 m), 96204_0 (5.1 m) and 118420_6 (4.6 m); the next is at 3.0 m.
STOP_STEP_M, STOP_BEFORE_S, STOP_AFTER_S = 4.0, (1.2, 0.2), (0.8, 1.8)
STOP_CLIMB_MS, STOP_LEAN_DEG, STOP_RAN_S, MOTORS_OFF_US = 1.0, 15.0, 3.0, 30.0
STOP_TITLE = "Barometer altitude rose as the motors stopped"
GRAVITY = 9.80665
# An MS5607 sold in place of the MS5611 reads half the real pressure when it is taken for one: its two pressure coefficients
# are scaled by twice as much (_calculate_5607 and _calculate_5611, AP_Baro_MS5611.cpp). What the firmware makes of it depends on the
# version: Copter scales its thrust with the air density from 3.3 on. From 4.6 on, boards with a double-precision EKF take the density
# from the height and not from the pressure, and that model's height is 12% short at half the pressure (get_EAS2TAS_extended and
# get_altitude_from_pressure, AP_Baro_atmosphere.cpp, AP_BARO_1976_STANDARD_ATMOSPHERE_ENABLED, Copter-4.6.3). Design choice: the first readings lie within HALF_SHARE
# of the standard atmosphere's pressure at the GPS altitude; without a fix at sea level and up to about 1000 m. Of 995 forum logs 50 pass,
# at 0.47 to 0.51, and between 0.52 and 0.69 there is none.
HALF_SHARE, HALF_SHARE_NO_FIX = (0.47, 0.53), (0.44, 0.53)
HALF_SAMPLES = 50
SEA_LEVEL_PA, STANDARD_TO_M = 101325.0, 11000.0  # the pressure formula holds up to there
HALF_TITLE = "Barometer reads half the real air pressure"
SPEED_TITLE = "Barometer altitude changes with the airspeed"


@register_check
class BaroThrustCheck(Check):
    id = "baro"
    title = "Barometer disturbed by airflow"
    category = "sensors"
    requires = {"BARO"}  # without GPS the step at the motor stop and the half pressure remain
    vehicles = {"copter", "plane"}
    description = (
        "Barometer altitude that follows the throttle or jumps at take-off (Copter), or steps with the airspeed (Plane), against "
        "the GPS altitude, or rises as the motors stop: prop wash, duct airflow or the slipstream on the barometer."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        half = _half_pressure(log)
        if log.meta.vehicle_kind == "plane":
            return _airspeed_findings(log) + half
        return (self._throttle_findings(log) or _spin_up_findings(log) or _motor_stop_findings(log)) + half

    def _throttle_findings(self, log: FlightLog) -> list[Finding]:
        tg, (galt, status) = log.series_many("GPS", ["Alt", "Status"], _first(log, "GPS"))
        tb, balt = log.series("BARO", "Alt", _first(log, "BARO"))
        tc, tho = log.series("CTUN", "ThO")
        if tg.size < MIN_SAMPLES or tb.size < MIN_SAMPLES or tc.size < MIN_SAMPLES:
            return []
        keep = (status >= FIX_3D) & np.isfinite(galt)
        flying = log.flying_mask(tg)
        if flying is not None:
            keep &= flying
        t, g = tg[keep], galt[keep]
        if t.size < MIN_SAMPLES:
            return []
        okb, okc = np.isfinite(balt), np.isfinite(tho)
        diff = np.interp(t, tb[okb], balt[okb]) - g
        throttle = np.interp(t, tc[okc], tho[okc])
        dt = float(np.median(np.diff(t)))
        win = max(3, int(round(DRIFT_WINDOW_S / dt))) if dt > 0 else 3
        if diff.size < win + 2:
            return []
        residual = diff - _running_median(diff, win)
        if float(np.std(throttle)) < MIN_THROTTLE_STD or float(np.std(residual)) <= 0:
            return []
        # GPS altitude lags the barometer in a hard climb or descent, and climbing takes
        # throttle, so a lag alone would make the difference follow the throttle. Judge the
        # throttle with the climb rate held out: the partial correlation, and the throttle's
        # coefficient in a fit on both.
        with np.errstate(divide="ignore", invalid="ignore"):
            climb = np.gradient(np.interp(t, tb[okb], balt[okb]), t)
        ok = np.isfinite(climb)  # no rate where a damaged log repeats a time
        t, throttle, residual, climb = t[ok], throttle[ok], residual[ok], climb[ok]
        design = np.column_stack([throttle, climb, np.ones_like(t)])
        coef = np.linalg.lstsq(design, residual, rcond=None)[0]
        slope = float(coef[0])
        corr = _partial_corr(residual, throttle, climb)
        if not np.isfinite(corr) or abs(corr) < MIN_CORRELATION or abs(slope) < MIN_SLOPE_M:
            return []
        way = "higher" if slope > 0 else "lower"
        return [
            make_finding(
                self.id,
                Severity.WARN,
                "Barometer altitude follows the throttle",
                f"Against the GPS altitude, the barometer read {abs(slope):.0f} m {way} at full throttle than at "
                f"zero: once their slow drift apart and the climb rate are taken out, the difference correlates "
                f"{corr:.2f} with the throttle (CTUN.ThO). Prop wash or duct airflow over the barometer changes the pressure it reads "
                "with thrust, so the height estimate follows the throttle and altitude hold surges or bounces.",
                recommendation=(
                    "Shield the barometer from the airflow (open-cell foam, a closed enclosure, away from props and "
                    "ducts). On firmware and boards that have BARO1_THST_SCALE, it subtracts a pressure "
                    "proportional to thrust."
                ),
                time_start_s=float(t[0]),
                time_end_s=float(t[-1]),
                message_types=["BARO", "GPS", "CTUN"],
                samples={
                    "correlation": round(corr, 2),
                    "metres_per_full_throttle": round(slope, 1),
                },
            )
        ]


def _spin_up_findings(log: FlightLog) -> list[Finding]:
    """Copter: the barometer jumps at take-off while the GPS altitude stays; the largest jump of the log."""
    tg, (alt, status) = log.series_many("GPS", ["Alt", "Status"], _first(log, "GPS"))
    tb, balt = log.series("BARO", "Alt", _first(log, "BARO"))
    te, ekf = log.series("CTUN", "Alt")
    flying = log.flying_mask(tg)
    if flying is None or tb.size < 2 or te.size < 2:
        return []
    baro = np.interp(tg, tb, balt)
    apart = baro - alt
    best: tuple[float, float, float, float, float] | None = None
    for t0 in tg[1:][flying[1:] & ~flying[:-1]]:
        before = (tg > t0 - SPIN_UP_BEFORE_S[0]) & (tg < t0 - SPIN_UP_BEFORE_S[1])
        after = (tg > t0 - SPIN_UP_BEFORE_S[1]) & (tg < t0 + SPIN_UP_AFTER_S)
        if after.sum() < 8 or not before.any() or np.ptp(tg[before]) < SPIN_UP_GROUND_S:
            continue
        if not (status[before | after] >= FIX_3D).all():
            continue
        if np.ptp(alt[before]) > SPIN_UP_GROUND_M:
            continue
        hold = max(2, int(round(SPIN_UP_HOLD_S / float(np.median(np.diff(tg[after]))))))
        if after.sum() <= hold:
            continue
        runs = np.lib.stride_tricks.sliding_window_view(apart[after] - np.median(apart[before]), hold)
        steps = np.maximum(runs.min(axis=1), (-runs).min(axis=1))  # held on one side for the whole run
        j = int(np.argmax(steps))
        moved, climbed = (
            float(np.median(x[after][j : j + hold]) - np.median(x[before])) for x in (baro, alt)
        )
        if steps[j] < SPIN_UP_STEP_M or abs(moved) <= 2 * abs(climbed) or (best and steps[j] <= best[0]):
            continue
        # A GPS altitude that shows the same move a little later only lags behind a fast climb.
        late = [np.interp(tg[after] + lag, tg, alt) - np.median(alt[before]) for lag in SPIN_UP_LAGS_S]
        rose = baro[after] - np.median(baro[before])
        if min(float(np.max(np.abs(rose - x)[j : j + hold])) for x in late) < SPIN_UP_STEP_M / 2:
            continue
        ground = (te > t0 - SPIN_UP_BEFORE_S[0]) & (te < t0 - SPIN_UP_BEFORE_S[1])
        up = (te >= t0) & (te < t0 + SPIN_UP_AFTER_S + SPIN_UP_FOLLOW_S)
        if not ground.any() or not up.any():
            continue
        off = ekf[up] - np.median(ekf[ground]) - (np.interp(te[up], tg, alt) - np.median(alt[before]))
        best = float(steps[j]), float(t0), moved, climbed, float(np.max(np.abs(off)))
    if best is None:
        return []
    step, t0, moved, climbed, followed = best
    felt = followed >= SPIN_UP_STEP_M / 2
    return [
        make_finding(
            "baro",
            Severity.WARN if felt else Severity.INFO,
            SPIN_UP_TITLE,
            f"At the take-off at t={t0:.1f}s the barometer altitude moved {moved:+.1f} m while the GPS altitude moved "
            f"{climbed:+.1f} m. The air the propellers push onto the barometer, or under the craft near the ground, changes the pressure "
            "it reads. "
            + (
                f"The height the autopilot flew on (CTUN.Alt) went up to {followed:.1f} m away from the GPS altitude, so a mode that "
                "holds the height climbs, sinks or jumps after take-off."
                if felt
                else f"The height the autopilot flew on (CTUN.Alt) stayed within {followed:.1f} m of the GPS altitude, so the flight did "
                "not feel it."
            ),
            recommendation=(
                "Shield the barometer from the airflow: open-cell foam over it, and a body closed towards the propellers. On firmware "
                "and boards that have BARO1_THST_SCALE, it subtracts a pressure proportional to thrust."
            ),
            time_start_s=t0,
            time_end_s=t0 + SPIN_UP_AFTER_S,
            message_types=["BARO", "GPS", "CTUN"],
            samples={
                "barometer_moved_m": round(moved, 1),
                "gps_moved_m": round(climbed, 1),
                "height_error_m": round(followed, 1),
            },
        )
    ]


def _motor_stop_findings(log: FlightLog) -> list[Finding]:
    """Copter: the barometer rises by metres as the motors stop under a craft that stands still; the largest rise of the log."""
    from .motors import MotorsCheck  # late: importing it here would register it ahead of its place

    outputs = [c for c in MotorsCheck._motor_channels(log)[0] if c in log.fields("RCOU")]
    tb, alt = log.series("BARO", "Alt", _first(log, "BARO"))
    tc, climb = log.series("CTUN", "CRt")
    ta, lean = log.series_many("ATT", ["Roll", "Pitch"])
    if not outputs or tb.size < 2 or tc.size < 2 or ta.size < 2:
        return []
    t, pwm = log.series_many("RCOU", outputs)
    if t.size < 2:
        return []
    out = np.mean(pwm, axis=0)
    on = out > out.min() + MOTORS_OFF_US
    rises: list[tuple[float, float]] = []
    for at in t[1:][on[:-1] & ~on[1:]]:
        ran, off = on[(t >= at - STOP_RAN_S) & (t < at)], on[(t >= at) & (t <= at + STOP_AFTER_S[1])]
        before = alt[(tb >= at - STOP_BEFORE_S[0]) & (tb <= at - STOP_BEFORE_S[1])]
        after = alt[(tb >= at + STOP_AFTER_S[0]) & (tb <= at + STOP_AFTER_S[1])]
        moving = climb[(tc >= at - STOP_BEFORE_S[0]) & (tc <= at)]
        tilt = np.abs([a[(ta >= at - STOP_BEFORE_S[0]) & (ta <= at + STOP_AFTER_S[1])] for a in lean])
        if min(before.size, after.size) < 3 or not ran.all() or off.any() or not moving.size or not tilt.size:
            continue
        if np.max(np.abs(moving)) <= STOP_CLIMB_MS and np.max(tilt) <= STOP_LEAN_DEG:
            rises.append((float(np.median(after) - np.median(before)), float(at)))
    seen = [r for r in rises if r[0] >= STOP_STEP_M]
    if not seen:
        return []
    rise, at = max(seen)
    return [
        make_finding(
            BaroThrustCheck.id,
            Severity.WARN if rise >= SPIN_UP_STEP_M else Severity.INFO,
            STOP_TITLE,
            f"As the motors stopped at t={at:.1f}s the barometer altitude (BARO.Alt) rose by {rise:.1f} m within {STOP_AFTER_S[1]:g} s"
            + (f", and {len(seen) - 1} more time(s) in this log" if len(seen) > 1 else "")
            + ", while the craft stood level and did not climb. So the running propellers' air held the reading that much too low, near the ground "
            "at least: a height mode climbs or drops with the throttle, and the heights this log gives for the flight can be too low by as much.",
            recommendation="Shield the barometer from the airflow: open-cell foam over it, and a body closed towards the propellers. On "
            "firmware and boards that have BARO1_THST_SCALE, it subtracts a pressure proportional to thrust. Fly in Stabilize until then.",
            time_start_s=at,
            time_end_s=at + STOP_AFTER_S[1],
            message_types=["BARO", "RCOU", "CTUN", "ATT"],
            samples={"barometer_rose_m": round(rise, 1), "stops": len(seen)},
        )
    ]


def _half_pressure(log: FlightLog) -> list[Finding]:
    """A barometer chip taken for its sister type: half the pressure, so the autopilot believes in air half as dense."""
    _, press = log.series("BARO", "Press", _first(log, "BARO"))
    _, (alt, status) = log.series_many("GPS", ["Alt", "Status"], _first(log, "GPS"))
    if press.size < HALF_SAMPLES:
        return []
    fix = alt[(status >= FIX_3D) & (np.abs(alt) < STANDARD_TO_M)][:HALF_SAMPLES]
    ground = float(np.median(fix)) if fix.size else None
    standard = SEA_LEVEL_PA * (1 - 2.25577e-5 * (ground or 0.0)) ** 5.25588
    read = float(np.median(press[:HALF_SAMPLES]))
    low, high = HALF_SHARE if ground is not None else HALF_SHARE_NO_FIX
    if not low <= read / standard <= high:
        return []
    copter = log.meta.vehicle_kind != "plane"
    version = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    release = (int(version[1]), int(version[2])) if version else (4, 5)  # unknown: the usual behaviour
    thin = (
        "Copter makes up for thin air and doubles the thrust it asks for, so the hover throttle and the gains act as if they were "
        "twice as high."
        if copter
        else "Plane then takes its true airspeed for about 40% higher than it is."
    )
    right = "The height above the ground stays right, because it comes from the ratio of two readings"
    if release >= (4, 6):
        effect = (
            f"From 4.6 on the board decides what follows. Where the firmware reads the air density from the pressure (boards such as F4): {right[0].lower()}{right[1:]}, "
            f"but the air seems half as dense. {thin} On boards with a double-precision EKF (most H7 and F767 boards) the density is right, but "
            "the height reads about 12% too small."
        )
    elif copter and release < (3, 3):
        effect = f"{right}, and this version does not scale its thrust with the air density."
        thin = ""
    else:
        effect = f"{right}, but the air seems half as dense. {thin}"
    where = f"at the GPS altitude of {ground:.0f} m" if ground is not None else "near sea level"
    return [
        make_finding(
            BaroThrustCheck.id,
            Severity.INFO,
            HALF_TITLE,
            f"At the start the barometer read {read / 100:.0f} hPa, where the standard atmosphere {where} has {standard / 100:.0f} hPa. "
            "That is what an MS5607 gives when the firmware takes it for an MS5611, a swap known from Pixhawk clones. "
            + effect,
            recommendation=(
                "Set BARO_OPTIONS to 1 and restart"
                if "BARO_OPTIONS" in log.params
                else "Set BARO_OPTIONS to 1 and restart (this log does not have the parameter; firmware 4.3.2 and later does)"
            )
            + "; the barometer then reads the real pressure."
            + (
                " Gains and a hover throttle that were found with the doubled output no longer fit then, so tune again from the start "
                "and make the first hover a careful one."
                if copter and thin
                else ""
            ),
            message_types=["BARO", "GPS"],
            samples={"pressure_hpa": round(read / 100, 1), "standard_hpa": round(standard / 100, 1)},
        )
    ]


def _airspeed_findings(log: FlightLog) -> list[Finding]:
    """Plane: the barometer steps away from the GPS altitude as the plane reaches flying speed."""
    t, (galt, speed, status) = log.series_many("GPS", ["Alt", "Spd", "Status"], _first(log, "GPS"))
    tb, balt = log.series("BARO", "Alt", _first(log, "BARO"))
    keep = (status >= FIX_3D) & np.isfinite(galt) & np.isfinite(speed)
    armed = log.armed_mask(t)
    if armed is not None:
        keep &= armed
    t, galt, speed = t[keep], galt[keep], speed[keep]
    known = np.isfinite(balt)
    if t.size < MIN_SAMPLES or known.sum() < MIN_SAMPLES:
        return []
    height = np.interp(t, tb[known], balt[known])
    error = height - galt
    half = CLIMB_SMOOTH_S / 2.0
    climb = (np.interp(t + half, t, height) - np.interp(t - half, t, height)) / CLIMB_SMOOTH_S
    slow, flying = speed < SLOW_MS, (speed > FLYING_MS) & (np.abs(climb) < LEVEL_CLIMB_MS)
    dt = float(np.median(np.diff(t)))
    ta, air = log.series("ARSP", "Airspeed", _first(log, "ARSP"))
    steps: list[tuple[float, float, float, float]] = []
    for k in np.flatnonzero(np.diff((speed > FLYING_MS).astype(int)) == 1):
        before = slow & (t > t[k] - STEP_WINDOW_S) & (t <= t[k])
        after = flying & (t > t[k]) & (t < t[k] + STEP_WINDOW_S)
        if steps and not (slow & (t > steps[-1][3]) & (t <= t[k])).any():
            continue  # still the same take-off: the speed only passed the line again
        if min(before.sum(), after.sum()) * dt < STEP_MIN_S:
            continue
        step, v = float(np.median(error[after]) - np.median(error[before])), float(np.median(speed[after]))
        # Wind changes the pressure, not the ground speed: the airspeed sensor knows, where there is one.
        moving = air[(ta > t[k]) & (ta < t[k] + STEP_WINDOW_S)]
        wind = (
            float(np.median(moving)) if moving.size and np.median(moving) > v / 2 else v
        )  # less: a blocked tube
        steps.append((step, step * 2.0 * GRAVITY / wind**2, v, float(t[k])))
    if not steps:
        return []
    step, ratio, v = (float(np.median([s[i] for s in steps])) for i in range(3))
    if abs(step) < MIN_SPEED_STEP_M or abs(ratio) < MIN_PRESSURE_RATIO:
        return []
    way, risk = (
        ("higher", "it flies that much lower than it believes and can meet the ground on an approach")
        if step > 0
        else ("lower", "it flies that much higher than it believes")
    )
    return [
        make_finding(
            "baro",
            Severity.WARN,
            SPEED_TITLE,
            f"As the plane went from under {SLOW_MS:.0f} m/s to {v:.0f} m/s, the barometer moved to read {abs(step):.0f} m {way} "
            f"against the GPS altitude ({len(steps)} time(s), first at {steps[0][3]:.0f} s; BARO.Alt less GPS.Alt). The air moving past the barometer changes "
            f"the pressure it reads, here by {abs(ratio):.2f} of the dynamic pressure. The autopilot takes its height "
            f"from the barometer (unless {log.param_name('EK3_SRC1_POSZ', 'EK3_ALT_SOURCE', 'EK2_ALT_SOURCE')} names another source), so in forward flight {risk}; the error goes again as it slows down, in the middle of "
            "a landing or a transition to hover.",
            recommendation="Give the barometer still air: close the gaps around the flight controller bay, cover the barometer "
            "with open-cell foam, or fit one with a static port. On boards that have them, BARO1_WCF_ENABLE 1 and "
            "BARO1_WCF_FWD "
            + (
                f"(about {-ratio:+.1f} here, to be checked"
                if air.size and abs(ratio) <= 1.0
                else "(negative if it reads high in flight, checked"
            )
            + " against the GPS altitude on a test flight) correct what remains. A rangefinder "
            "protects the landing.",
            message_types=[
                "BARO",
                "GPS",
            ],  # undated, like other faults of the installation: it holds in every flight
            samples={
                "altitude_step_m": round(step, 1),
                "pressure_ratio": round(ratio, 2),
                "speed_mps": round(v, 1),
            },
        )
    ]


def _partial_corr(y: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    """Correlation of ``y`` and ``x`` once each is cleared of a linear dependence on ``z``."""
    zc = np.column_stack([z, np.ones_like(z)])
    ry = y - zc @ np.linalg.lstsq(zc, y, rcond=None)[0]
    rx = x - zc @ np.linalg.lstsq(zc, x, rcond=None)[0]
    if float(np.std(ry)) <= 0 or float(np.std(rx)) <= 0:
        return 0.0
    return float(np.corrcoef(ry, rx)[0, 1])


def _first(log: FlightLog, mtype: str) -> int | None:
    insts = log.instances(mtype)
    return insts[0] if insts else None


def _running_median(x: np.ndarray, win: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view

    padded = np.pad(x, (win // 2, win - win // 2 - 1), mode="edge")
    return np.median(sliding_window_view(padded, win), axis=1)
