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
"""

from __future__ import annotations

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
GRAVITY = 9.80665
SPEED_TITLE = "Barometer altitude changes with the airspeed"


@register_check
class BaroThrustCheck(Check):
    id = "baro"
    title = "Barometer disturbed by airflow"
    category = "sensors"
    requires = {"BARO", "GPS", "CTUN"}
    vehicles = {"copter", "plane"}
    description = (
        "Barometer altitude that rises and falls with the throttle (Copter) or steps with the airspeed (Plane) against "
        "the GPS altitude: prop wash, duct airflow or the slipstream on the barometer."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        if log.meta.vehicle_kind == "plane":
            return _airspeed_findings(log)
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
    steps = []
    for k in np.flatnonzero(np.diff((speed > FLYING_MS).astype(int)) == 1):
        before = slow & (t > t[k] - STEP_WINDOW_S) & (t <= t[k])
        after = flying & (t > t[k]) & (t < t[k] + STEP_WINDOW_S)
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
