# SPDX-License-Identifier: AGPL-3.0-only
"""Vibration check.

Reads the ``VIBE`` message: per-axis vibration (VibeX/Y/Z, m/s^2) and the
cumulative accelerometer-clip counter(s). Modern firmware (4.x) logs one VIBE
stream per IMU, distinguished by the ``IMU`` instance field, each with a single
``Clip`` counter ("TimeUS,IMU,VibeX,VibeY,VibeZ,Clip" in Copter-4.6.3
libraries/AP_InertialSensor/LogStructure.h). Older firmware logged one stream with
``Clip0/1/2`` (one counter per IMU). Both layouts are handled, per IMU. Per ArduPilot's vibration
guidance, sustained vibration below ~30 m/s^2 is generally acceptable, 30-60 may
cause problems, and >60 nearly always degrades position/altitude hold. Ideal
clipping is zero; a small count (<~100) is likely ok (especially around hard
landings), but a steadily increasing count means the IMU is railing — a serious
vibration problem. Accordingly a count under 100 is noted, a count of 100 or more is a
warning, and critical once it keeps rising (in separate episodes, or for longer than a crash
lasts). Vibration levels are
judged in flight only, and as sustained levels, not single peaks.

Source: https://ardupilot.org/copter/docs/common-measuring-vibration.html
"""

from __future__ import annotations

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import fraction_above, intervals_above, longest_run_above, make_finding, runs_above, vertical_gains

WARN_MS2 = 30.0
# "normal levels which are below 15m/s/s but occasionally peak to 30m/s/s" (same page). A median above it raises no
# finding of its own: of the 12 forum logs that have one and never pass 30, four have a label that names vibration.
VIBE_NORMAL_MS2 = 15.0
# Design choice (docs/SOURCES.md): vertical vibration grows with the speed when its median above FAST_SPEED_MS is FAST_VIBE_MS2 or more and
# FAST_TIMES the median below HOVER_SPEED_MS, over FAST_MIN_SAMPLES records of each (3 s at the usual 10 Hz).
HOVER_SPEED_MS, FAST_SPEED_MS, FAST_VIBE_MS2, FAST_TIMES, FAST_MIN_SAMPLES = 2.0, 8.0, 20.0, 2.0, 30
CRIT_MS2 = 60.0
# Fraction of the flight above WARN that turns a marginal note into a warning, and above
# CRIT that makes it critical.
SUSTAINED_FRACTION = 0.10
# Design choice: the wiki's levels are sustained levels ("levels above 60m/s/s nearly
# always have problems"), not peaks. A run above CRIT this long, while flying, is a level;
# a shorter one is a spike (a hard manoeuvre, touchdown or the impact itself). On the 48
# benchmark crash logs no run above 60 m/s^2 before the impact lasted longer than 0.6 s,
# and none of those crashes was caused by vibration.
CRIT_MIN_DURATION_S = 2.0
# Clip count at which clipping is serious: the wiki's "less than ~100 is likely ok".
CLIP_CRIT_COUNT = 100
# Design choice: the wiki calls a *steadily increasing* clip count serious and a few clips
# around a hard landing normal. Clips closer together than this belong to one episode
# (one impact, one violent manoeuvre)...
CLIP_EPISODE_GAP_S = 5.0
# ...and clipping in at least this many separate episodes, or one episode lasting at least
# CLIP_STEADY_SPAN_S, is the steady rise of a vibration problem. Anything shorter, however
# many clips it holds, is an event. On the 48 benchmark crash logs every count of 100+ came
# from one or two bursts of at most 4.6 s, at the loss of control or a hard landing (a crash
# is detected after 2 s of lost attitude control, crash_check.cpp).
CLIP_STEADY_EPISODES = 3
CLIP_STEADY_SPAN_S = 8.0
# ...unless it is thin: what the same page calls serious is "a regularly increasing number through the log". Design choice: a rise
# is thin when less than this share of the seconds in flight clipped, and no CLIP_DENSE_S holds clips in half of its seconds (a
# part that came loose late in a long flight). The five benchmark logs with a CRITICAL count and a label that names something
# else have clips in 0.6 to 3.6% of their seconds, the 21 whose label names the vibration in 9.6% or more.
CLIP_THIN_FRACTION = 0.05
CLIP_DENSE_S = 20.0
# Design choice: only clips in flight can be that rise. One while the vehicle stands or lies on the ground, or within this
# long of its landing, is the "hard landing" the wiki allows for.
CLIP_LANDING_S = 1.0
# Design choice: so is an episode of at most CLIP_EPISODE_GAP_S that ends within this long of the motors' stop, a hard landing or
# the crash that ended the flight: it does not count towards the rise. Of the forum logs with a CRITICAL count this takes only
# 131885_0 (labelled hard landings) below it: three such bursts at the end of three flights and nothing else.
CLIP_FLIGHT_END_S = 3.0

# Without VIBE (before Copter 3.3, or not logged) the same page reads the accelerometers themselves: "AccX and AccY are between -3
# and +3. For AccZ the acceptable range is -15 to -5", in m/s^2. Design choice: outside it in SUSTAINED_FRACTION of the flight, on
# a copter or helicopter, which fly level. Of the six such forum copters 17266_0 (AccY, 55%) and 36836_0 (AccX, 66%) pass, both
# labelled with vibration, and 6812_1 (AccX, 28%), which has no label; 44767_0 has 7% at most and 37003_0 5%.
ACCEL_RANGE = {"AccX": (-3.0, 3.0), "AccY": (-3.0, 3.0), "AccZ": (-15.0, -5.0)}

LEVEL_ADVICE = (
    "Tighten the arms, motors and frame, balance the props and free the flight controller of wires that pull on it; "
    "then improve its damping. The harmonic notch filter does not lower this: it filters the gyros, not the accelerometers."
)
# Where to look first for each axis: https://ardupilot.org/copter/docs/common-measuring-vibration.html
AXIS_HINTS = {
    "Z": "Vibration along the vertical points to a propeller or rotor blade that is bent or runs out of track, or to vertical "
    "play in a motor.",
    "XY": "High on both horizontal axes, it points to a motor bearing or the balance of the propellers, or to too little damping "
    "under the autopilot.",
    "X or Y": "High on one horizontal axis only, it points to the autopilot's mounting, such as a cable that touches or pulls it.",
}

# A helicopter that holds its height with a collective running from one end of its travel to the other and back. Design
# choice: the 10th to 90th percentile of CTUN.ThO spans COLLECTIVE_SWING of the travel over COLLECTIVE_WINDOW_S while it
# crosses the middle COLLECTIVE_CROSSINGS times, for COLLECTIVE_FOR_S, in a mode that holds the height. Of the four forum helicopters with such a flight 145101_0 (a failed bearing in the rotor head)
# spans 0.8-1.0 with 14-21 crossings from 13 s before the crash; the others move 0.03-0.04 as a rule and up to 0.67 in
# a climb or a descent, which crosses the middle once.
COLLECTIVE_SWING, COLLECTIVE_WINDOW_S, COLLECTIVE_CROSSINGS, COLLECTIVE_FOR_S = 0.5, 3.0, 6, 3.0
COLLECTIVE_BEFORE_S = 10.0
COLLECTIVE_SWING_TITLE = "Collective swings end to end while holding height"

# A helicopter whose body turns to and fro at one fast frequency while the rate controller leaves it alone: a gain would show in
# the output, so a part that turns is the first suspect. Design choice: ROTOR_SHAKE_HZ or faster by ROTOR_SHAKE_DPS rms with
# ROTOR_SHAKE_SHARE of the motion and under ROTOR_SHAKE_OUTPUT of full output, in half of the ROTOR_SHAKE_WIN_S windows of the
# flight and ROTOR_SHAKE_WINDOWS of them. Only in a RATE record of ROTOR_TRUE_HZ or more, which cannot fold a faster shake down.
ROTOR_SHAKE_HZ, ROTOR_SHAKE_DPS, ROTOR_SHAKE_SHARE, ROTOR_SHAKE_OUTPUT = 15.0, 10.0, 0.5, 0.01
ROTOR_SHAKE_WIN_S, ROTOR_SHAKE_WINDOWS = 5.0, 5
ROTOR_SHAKE_TITLE = "Fast shaking at one frequency that the rate controller does not make"

# Shaken accelerometers put the EKF's climb rate off, and every mode that holds height follows it
# (https://ardupilot.org/copter/docs/vibration-failsafe.html). Design choice: the climb rate of the lane flying the vehicle
# differs from the barometer's by UPSET_CLIMB_MS for UPSET_FOR_S while its IMU shakes above WARN_MS2. Of the 12 forum copters
# and helicopters with such a stretch ten are labelled with vibration. From 15 m/s^2 on it is 11 of 16.
UPSET_CLIMB_MS, UPSET_FOR_S = 1.5, 3.0
# Design choice: both climb rates are compared as means over UPSET_MEAN_S, on a grid of UPSET_STEP_S. The first UPSET_FOR_S
# of the flight do not count, when the ground effect moves the barometer.
UPSET_STEP_S, UPSET_MEAN_S = 0.2, 2.0


def _collective_swing_finding(log: FlightLog) -> Finding | None:
    """Helicopter: the collective runs from end to end in a mode that holds the height."""
    from .attitude import ALTITUDE_MODES

    if log.meta.vehicle_kind != "heli" or "ThO" not in log.fields("CTUN"):
        return None
    t, out = log.series("CTUN", "ThO")
    flying = log.flying_mask(t)
    if not t.size or flying is None:
        return None
    use = flying & log.mode_mask(t, ALTITUDE_MODES) & np.isfinite(out)
    t, out = t[use], out[use]
    windows = []
    for a in np.arange(t[0], t[-1] - COLLECTIVE_WINDOW_S, 1.0) if t.size else []:
        part = out[(t >= a) & (t < a + COLLECTIVE_WINDOW_S)]
        if part.size < 3 * COLLECTIVE_CROSSINGS:
            continue
        low, high = np.percentile(part, [10, 90])
        crossings = np.count_nonzero(np.diff(part > (low + high) / 2))
        windows.append((a, high - low >= COLLECTIVE_SWING and crossings >= COLLECTIVE_CROSSINGS))
    if not windows:
        return None
    starts, swings = (np.array(x, dtype=float) for x in zip(*windows, strict=True))
    run = next(iter(intervals_above(starts, swings, 0.5, COLLECTIVE_FOR_S)), None)
    if run is None:
        return None
    a, b = float(run.start_s), float(run.end_s) + COLLECTIVE_WINDOW_S
    during = out[(t >= a) & (t <= b)]
    # The first window reaches into the calm before: begin where the collective first leaves the middle of its swing.
    middle = (during.min() + during.max()) / 2
    a = float(t[(t >= a) & (np.abs(out - middle) >= 0.9 * COLLECTIVE_SWING / 2)][0])
    tv, vibe = log.series("VIBE", "VibeZ", primary_imu(log, log.instances("VIBE")))
    tv, vibe = tv[np.isfinite(vibe)], vibe[np.isfinite(vibe)]
    before, now = vibe[(tv >= a - COLLECTIVE_BEFORE_S) & (tv < a)], vibe[(tv >= a) & (tv <= b)]
    samples = {
        "collective_low": round(float(during.min()), 2),
        "collective_high": round(float(during.max()), 2),
    }
    rise = ""
    if before.size and now.size:
        z0, z1 = float(np.median(before)), float(np.median(now))
        samples |= {"vibe_z_before": round(z0, 1), "vibe_z_during": round(z1, 1)}
        rise = f" The vertical vibration was {z0:.0f} m/s^2 in the {COLLECTIVE_BEFORE_S:.0f} s before and {z1:.0f} m/s^2 during it."
    return make_finding(
        "vibration",
        Severity.CRITICAL,
        COLLECTIVE_SWING_TITLE,
        f"From t={a:.1f}s to t={b:.1f}s the height controller drove the collective between {during.min():.2f} and "
        f"{during.max():.2f} of its travel and back, over and over (CTUN.ThO), in a mode that holds the height."
        + rise
        + " "
        "The controller answers the vertical acceleration it measures, so either the rotor head shakes the helicopter up "
        "and down or the vertical gains are too high. Gains do not change in flight: if it flew calmly before this moment, "
        "something in the rotor head or the collective linkage has come loose or broken.",
        recommendation="Do not fly it again before the rotor head is taken apart: check the bearings (main shaft, feathering "
        "spindle, thrust bearings), dampers, blade grips, swashplate, links and servos for play or damage, and the blade "
        "tracking. If all of it is sound, lower " + " and ".join(vertical_gains(log)[:2]) + ".",
        time_start_s=a,
        time_end_s=b,
        message_types=["CTUN", "VIBE"],
        samples=samples,
    )


def _rotor_shake_finding(log: FlightLog) -> Finding | None:
    """Helicopter: roll or pitch rate shakes at one fast frequency that the rate controller does not make (ROTOR_SHAKE_*)."""
    from .attitude import ROTOR_TRUE_HZ, _tone, _twitched

    if log.meta.vehicle_kind != "heli":
        return None
    t, (roll, roll_out, pitch, pitch_out) = log.series_many("RATE", ["R", "ROut", "P", "POut"])
    flying = log.flying_mask(t)
    if flying is None or t.size < 2 or float(np.median(np.diff(t))) * ROTOR_TRUE_HZ > 1:
        return None
    flying = flying & ~_twitched(log, t)
    wins = [
        slice(*np.searchsorted(t, [a, a + ROTOR_SHAKE_WIN_S]))
        for a in np.arange(t[0], t[-1] - ROTOR_SHAKE_WIN_S, ROTOR_SHAKE_WIN_S)
    ]
    wins = [w for w in wins if w.stop > w.start and flying[w].all()]
    best: tuple[str, list[tuple[float, float, float]]] = ("", [])
    for axis, rate, out in (("roll", roll, roll_out), ("pitch", pitch, pitch_out)):
        found = []
        for w in wins:
            tone = _tone(t[w], rate[w], floor=0.5)
            if (
                tone is None
                or tone[0] < ROTOR_SHAKE_HZ
                or tone[1] < ROTOR_SHAKE_DPS
                or tone[2] < ROTOR_SHAKE_SHARE
            ):
                continue
            drive = _tone(t[w], out[w], tone[0])
            if drive is not None and drive[1] < ROTOR_SHAKE_OUTPUT:
                found.append((float(t[w][0]), tone[0], tone[1]))
        if len(found) > len(best[1]):
            best = (axis, found)
    axis, found = best
    if len(found) < max(ROTOR_SHAKE_WINDOWS, len(wins) / 2):
        return None
    hz, size = (float(np.median([f[i] for f in found])) for i in (1, 2))
    return make_finding(
        "vibration",
        Severity.WARN,
        f"{ROTOR_SHAKE_TITLE} ({axis})",
        f"In {len(found) / len(wins):.0%} of the flight the {axis} rate shook at {hz:.0f} Hz by {size:.0f} deg/s rms (RATE.{axis[0].upper()}), "
        f"while the rate controller moved by less than {ROTOR_SHAKE_OUTPUT:.0%} of its output at that frequency. A gain set "
        f"too high would show there, so a part that turns is the first suspect. {hz:.0f} Hz is one shake per turn at {60 * hz:.0f} rpm, or two per turn at {30 * hz:.0f} rpm; compare it with the "
        "speed of the rotor and of the motor.",
        recommendation="Balance the rotor blades and check their tracking, the spindle, the main shaft and the head dampers before the next flight. "
        "Tune the gains only after that: a shaken frame makes a good tune look bad.",
        time_start_s=found[0][0],
        time_end_s=found[-1][0] + ROTOR_SHAKE_WIN_S,
        message_types=["RATE"],
        samples={
            f"{axis}_shake_hz": round(hz, 1),
            f"{axis}_shake_dps": round(size, 1),
            "shake_flight_share": round(len(found) / len(wins), 2),
        },
    )


def _smooth(values: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(np.pad(values, n // 2, "edge"), np.ones(n) / n, "valid")


def _note_upset_estimate(log: FlightLog, findings: list[Finding]) -> None:
    """Copter, heli: say in the finding of the IMU that flew the vehicle that the EKF's climb rate went wrong while it shook.

    That makes it CRITICAL, unless another vibration finding already is.
    """
    from .sensors import _lean_lost  # it reads lane_imu from here

    state, lanes = ("NKF1", "NKF4") if flies_on_ekf2(log) else ("XKF1", "XKF4")
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    tb, alt = tb[np.isfinite(alt)], alt[np.isfinite(alt)]
    tl, lane = log.series(lanes, "PI", min(log.instances(lanes), default=None))
    if log.meta.vehicle_kind not in ("copter", "heli") or not findings or tb.size < 2 or not tl.size:
        return
    n = round(UPSET_MEAN_S / UPSET_STEP_S)
    t = np.arange(tb[0], tb[-1], UPSET_STEP_S)
    flying = log.flying_mask(t)
    if t.size <= 2 * n or flying is None or not flying.any():
        return
    use = flying & (t > t[flying][0] + UPSET_FOR_S) & (t < _lean_lost(log) - 1.0)
    height = _smooth(np.interp(t, tb, alt), n // 2)
    climb = np.zeros(t.size)
    climb[n // 2 : -(n // 2)] = (height[n:] - height[:-n]) / UPSET_MEAN_S
    imus = log.instances("VIBE")
    flown = np.nan_to_num(lane[np.maximum(np.searchsorted(tl, t) - 1, 0)]).astype(int)
    spells: dict[int, list[tuple[float, float, float, float]]] = {}
    for core in log.instances(state) or [0]:
        tv, down = log.series(state, "VD", core if log.instances(state) else None)
        imu = lane_imu(log, core)
        imu = imu if imu in imus else primary_imu(log, imus)
        ts, (vx, vy, vz) = log.series_many("VIBE", ["VibeX", "VibeY", "VibeZ"], imu)
        if tv.size < 2 or not ts.size:
            continue
        shake = np.interp(t, ts, np.fmax(np.fmax(vx, vy), vz))
        off = np.where(use & (flown == core), climb + _smooth(np.interp(t, tv, down), n + 1), 0.0)
        for sign in (1.0, -1.0):
            for run in intervals_above(t, sign * off, UPSET_CLIMB_MS, UPSET_FOR_S):
                during = (t >= run.start_s) & (t <= run.end_s)
                level = float(np.median(shake[during]))
                if level >= WARN_MS2:
                    spells.setdefault(imu, []).append((run.start_s, run.end_s, sign * run.peak, level))
    if not spells:
        return
    imu = max(spells, key=lambda i: sum(b - a for a, b, _, _ in spells[i]))
    shaken = [f for f in findings if f.evidence.samples.get("imu") == imu]
    if not shaken:
        return
    # Among equals the vertical axis is named.
    f = max(shaken, key=lambda v: (v.severity.rank, "VibeZ" in v.title))
    a, b, peak, level = max(spells[imu], key=lambda x: x[1] - x[0])
    f.explanation = f.explanation.replace(SECONDARY_NOTE, "") + (
        f" It upset the navigation: from t={a:.1f}s to t={b:.1f}s, at {level:.0f} m/s^2, the EKF lane flying the vehicle had its "
        f"climb rate up to {abs(peak):.1f} m/s {'below' if peak > 0 else 'above'} the barometer's ({state}.VD against BARO.Alt; "
        f"{len(spells[imu])} such stretch(es) in the flight). In a mode that holds height the controller follows the EKF, so "
        f"the vehicle can {'climb' if peak > 0 else 'sink'} without being asked to."
    )
    f.evidence.samples |= {"climb_rate_off_ms": round(peak, 1), "climb_rate_off_s": round(b - a, 1)}
    f.evidence.message_types += [state, "BARO"]
    if all(v.severity != Severity.CRITICAL for v in findings):
        f.severity = Severity.CRITICAL
        f.recommendation = "Do not fly it in a mode that holds height until the vibration is down. " + (
            f.recommendation or ""
        )


def _judges_accelerometers(log: FlightLog) -> bool:
    onboard = log.meta.source == "dataflash" and log.meta.vehicle_kind in ("copter", "heli")
    return onboard and not log.has("VIBE") and log.has("IMU")


def _accel_range_findings(log: FlightLog) -> list[Finding]:
    """Copter, heli without VIBE: the raw accelerometer readings against the range the wiki gives for them."""
    if not _judges_accelerometers(log):
        return []
    imu = min(log.instances("IMU"), default=None)
    t, values = log.series_many("IMU", list(ACCEL_RANGE), imu)
    flying = log.flying_mask(t)
    if flying is None or not flying.any():
        return []
    outside = {
        axis: flying & ((v < low) | (v > high))
        for (axis, (low, high)), v in zip(ACCEL_RANGE.items(), values, strict=True)
    }
    shares = {axis: float(out[flying].mean()) for axis, out in outside.items()}
    high = [axis for axis, share in shares.items() if share >= SUSTAINED_FRACTION]
    if not high:
        return []
    found = t[outside[max(high, key=lambda axis: shares[axis])]]
    said = ", ".join(
        f"{axis} {shares[axis]:.0%} (outside {ACCEL_RANGE[axis][0]:g} to {ACCEL_RANGE[axis][1]:g})"
        for axis in high
    )
    return [
        make_finding(
            "vibration",
            Severity.WARN,
            f"High vibration in the accelerometer readings ({', '.join(high)})",
            "This log has no VIBE messages, so the accelerometers themselves are judged (IMU). ArduPilot's guidance calls AccX and AccY "
            "between -3 and +3 m/s^2 and AccZ between -15 and -5 acceptable in a hover. Share of the flight outside that range: "
            f"{said}. The EKF or the inertial navigation takes its climb rate from these readings, so with vibration like this AltHold, "
            "Loiter and Auto can climb or sink by themselves.",
            recommendation="Fly in Stabilize until it is lower. Tighten the arms, motors and frame, balance the props, free the flight "
            "controller of wires that pull on it and improve its damping. Newer firmware logs VIBE and counts clipping.",
            time_start_s=float(found[0]),
            time_end_s=float(found[-1]),
            message_types=["IMU"],
            samples={f"{axis}_outside_pct": round(100 * share, 1) for axis, share in shares.items()},
        )
    ]


@register_check
class VibrationCheck(Check):
    id = "vibration"
    title = "Vibration levels"
    category = "vibration"
    requires = {"VIBE"}
    description = "Per-axis vibration magnitude and accelerometer clipping from VIBE (without it, the accelerometers' own range), an accelerometer whose average vibration shifts, a helicopter collective that swings end to end, and a helicopter that shakes at one fast frequency its rate controller does not make (RATE)."

    def applicable(self, log: FlightLog) -> tuple[bool, str | None]:
        ok, reason = super().applicable(log)
        if not ok and _judges_accelerometers(log):
            return True, None
        return ok, reason

    def run(self, log: FlightLog) -> list[Finding]:
        if not log.has("VIBE"):
            return _accel_range_findings(log)
        findings: list[Finding] = []
        findings.extend(self._axis_findings(log))
        findings.extend(self._clip_findings(log))
        _note_upset_estimate(log, findings)
        if (swing := _collective_swing_finding(log)) is not None:
            findings.append(swing)
        if (shake := _rotor_shake_finding(log)) is not None:
            findings.append(shake)
        from .sensors import accel_shift_finding  # it reads lane_imu from here

        if (shift := accel_shift_finding(log)) is not None and shift.check_id == self.id:
            findings.append(shift)
        return findings

    def _axis_findings(self, log: FlightLog) -> list[Finding]:
        out: list[Finding] = []
        imus = log.instances("VIBE")
        primary = primary_imu(log, imus)
        for axis in ("VibeX", "VibeY", "VibeZ"):
            # Judge each IMU on its own samples: interleaving IMUs would mix a quiet,
            # isolated IMU with a noisy one.
            main = self._axis_finding(log, axis, primary, multi=len(imus) > 1)
            # Worst secondary IMU, one severity lower (see primary_imu): reported
            # only when it adds something beyond the primary's own finding.
            side: Finding | None = None
            for imu in imus:
                if imu == primary:
                    continue
                f = self._axis_finding(log, axis, imu, multi=True)
                if f is not None and (
                    side is None or f.evidence.samples[f"max_{axis}"] > side.evidence.samples[f"max_{axis}"]
                ):
                    side = f
            if main is not None:
                out.append(main)
            if (
                side is not None
                and demote(side)
                and (main is None or side.severity.rank > main.severity.rank)
            ):
                out.append(side)
        self._raise_shared_level(log, primary, [f for f in out if f.evidence.samples["imu"] == primary])
        # Design choice: a helicopter that shakes only sideways and never over CRIT_MS2 gets a note. Of the five forum helicopters
        # that do (129104_0, 14128_0, 145022_0, 145269_0, 58380_0) none is labelled with vibration, two are healthy flights.
        shaking = [f for f in out if f.severity != Severity.INFO]
        if log.meta.vehicle_kind == "heli" and not any("VibeZ" in f.title for f in shaking):
            peaks = [v for f in shaking for k, v in f.evidence.samples.items() if k.startswith("max_Vibe")]
            for f in shaking if max(peaks, default=0.0) <= CRIT_MS2 else []:
                f.severity = Severity.INFO
                f.explanation += (
                    f" Only the sideways axes passed {WARN_MS2:.0f} m/s^2 for long and none passed {CRIT_MS2:.0f}: healthy helicopters in the "
                    "forum logs do that too."
                )
        # Those above the normal level; a passing peak carries no advice.
        raised = [f for f in out if f.recommendation]
        high = {a for a in "XYZ" for f in raised if f"Vibe{a}" in f.title}
        # The page is about propellers that turn level: a plane's thrust line lies on another axis.
        for f in raised if log.meta.vehicle_kind != "plane" else []:
            key = "Z" if "VibeZ" in f.title else "XY" if {"X", "Y"} <= high else "X or Y"
            f.recommendation = f"{f.recommendation} {AXIS_HINTS[key]}"
        return out

    def _raise_shared_level(self, log: FlightLog, imu: int, notes: list[Finding]) -> None:
        """A craft that shakes on several axes in turn: the share of the flight above WARN_MS2 counts whichever axis it is on."""
        if not notes or any(f.severity != Severity.INFO for f in notes):
            return
        times, axes = log.series_many("VIBE", ["VibeX", "VibeY", "VibeZ"], imu)
        flying = log.flying_mask(times)
        above = np.any(np.array(axes) > WARN_MS2, axis=0)
        share = float((above if flying is None else above[flying]).mean())
        if share < SUSTAINED_FRACTION:
            return
        worst = max(notes, key=lambda f: f.evidence.samples[f"frac_above_{int(WARN_MS2)}"])
        worst.severity = Severity.WARN
        worst.explanation = (
            f"One axis or another was above {WARN_MS2:.0f} m/s^2 for {share:.0%} of the flight, though no single axis was for "
            f"{SUSTAINED_FRACTION:.0%} of it. {worst.explanation}"
        )
        worst.recommendation = LEVEL_ADVICE
        worst.evidence.samples["any_axis_above_30"] = round(share, 3)

    def _axis_finding(self, log: FlightLog, axis: str, imu: int, *, multi: bool) -> Finding | None:
        times, vals = log.series("VIBE", axis, imu)
        ok = np.isfinite(vals) & np.isfinite(times)
        times, vals = times[ok], vals[ok]
        # Judge flight only: on the ground (before arming, after landing, the airframe lying
        # after a crash) the readings are handling and impacts, not flight vibration.
        mask = log.flying_mask(times)
        if mask is not None:
            times, vals = times[mask], vals[mask]
        if vals.size == 0:
            return None
        vmax = float(np.max(vals))
        typical = float(np.median(vals))
        if vmax <= WARN_MS2:
            return None
        frac_warn = fraction_above(vals, WARN_MS2)
        frac_crit = fraction_above(vals, CRIT_MS2)
        # Runs break where time jumps (the ground time between two flights is masked out),
        # so a spike before one landing and one after the next take-off are not one run.
        longest_crit = longest_run_above(times, vals, CRIT_MS2)
        where = f" on IMU{imu}" if multi else ""
        # A share of a flight of a few seconds is a spike too: the share needs CRIT_MIN_DURATION_S above CRIT.
        if longest_crit >= CRIT_MIN_DURATION_S or (
            frac_crit >= SUSTAINED_FRACTION and _time_above(times, vals, CRIT_MS2) >= CRIT_MIN_DURATION_S
        ):
            sev = Severity.CRITICAL
            msg = (
                f"{axis} vibration{where} stayed above {CRIT_MS2:.0f} m/s^2 for up to {longest_crit:.1f} s "
                f"(peak {vmax:.0f} m/s^2; {frac_crit * 100:.0f}% of the flight above {CRIT_MS2:.0f}). "
                "Vibration this high corrupts the accelerometers and can trigger EKF failures."
            )
            rec: str | None = (
                "Find what shakes before flying again: a loose arm, motor or frame screw, a damaged or unbalanced prop, a worn "
                "motor bearing, a wire that pulls on the flight controller or a part that touches it. Then improve its damping."
            )
        elif frac_warn >= SUSTAINED_FRACTION:
            sev = Severity.WARN
            msg = (
                f"{axis} vibration{where} is elevated: peak {vmax:.0f} m/s^2, "
                f"{frac_warn * 100:.0f}% of the flight above {WARN_MS2:.0f} m/s^2."
            )
            rec = LEVEL_ADVICE
        elif typical > VIBE_NORMAL_MS2:
            sev = Severity.INFO
            msg = (
                f"{axis} vibration{where} is above the normal level for most of the flight: median {typical:.0f} m/s^2, peak "
                f"{vmax:.0f} (normal is below {VIBE_NORMAL_MS2:.0f} with peaks to {WARN_MS2:.0f}). A level below "
                f"{WARN_MS2:.0f} is normally acceptable."
            )
            rec = "If the height hold is poor or the EKF changes lanes, reduce this vibration first."
        else:
            sev = Severity.INFO
            spike = (
                f"; the longest run above {CRIT_MS2:.0f} m/s^2 lasted {longest_crit:.1f} s, a spike "
                "(a hard manoeuvre, touchdown or impact) rather than a vibration level"
                if vmax > CRIT_MS2
                else ""
            )
            msg = (
                f"{axis} vibration{where} is mostly fine but peaks at {vmax:.0f} m/s^2 "
                f"(brief excursions above {WARN_MS2:.0f} m/s^2{spike})."
            )
            rec = None
        speeds = _with_speed(log, times, vals) if axis == "VibeZ" else None
        if speeds is not None:
            slow, fast = speeds
            if sev == Severity.INFO and fast > WARN_MS2:
                sev, rec = Severity.WARN, LEVEL_ADVICE
                msg = f"{axis} vibration{where} is too high in fast flight: peak {vmax:.0f} m/s^2."
            msg += (
                f" It grows with the speed: the median is {slow:.0f} m/s^2 below {HOVER_SPEED_MS:.0f} m/s and {fast:.0f} above {FAST_SPEED_MS:.0f} m/s "
                "(GPS.Spd). In fast flight a blade meets faster air on one side of its circle than on the other, so its lift pulses. "
                "Judge a repair at that speed, not in the hover."
            )
        ivs = intervals_above(times, vals, WARN_MS2)
        samples = {
            f"max_{axis}": round(vmax, 1),
            f"median_{axis}": round(typical, 1),
            f"frac_above_{int(WARN_MS2)}": round(frac_warn, 3),
            f"longest_above_{int(CRIT_MS2)}_s": round(longest_crit, 2),
            "imu": imu,
        }
        if sev == Severity.CRITICAL and frac_warn < SUSTAINED_FRACTION:
            # Little else is above the normal level: the orchestrator asks whether the first stretch that alone makes it
            # critical came before the impact. A longer one after it, of the wreck, does not take that back.
            samples["critical_from_s"] = round(
                next(at for at, s in runs_above(times, vals, CRIT_MS2) if s >= CRIT_MIN_DURATION_S), 2
            )
        return make_finding(
            self.id,
            sev,
            f"Elevated {axis} vibration" + (f" (IMU{imu})" if multi else ""),
            msg,
            recommendation=rec,
            time_start_s=ivs[0].start_s if ivs else None,
            time_end_s=ivs[-1].end_s if ivs else None,
            message_types=["VIBE"],
            samples=samples,
        )

    @staticmethod
    def _clip_streams(log: FlightLog) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """(imu, times, cumulative clip counter) for every IMU, in either log layout."""
        streams: list[tuple[int, np.ndarray, np.ndarray]] = []
        for imu in log.instances("VIBE"):
            times, vals = log.series("VIBE", "Clip", imu)
            if vals.size:
                streams.append((imu, times, vals))
        if streams:
            return streams
        for imu, clip in enumerate(("Clip0", "Clip1", "Clip2")):  # pre-4.0 layout
            times, vals = log.series("VIBE", clip)
            if vals.size:
                streams.append((imu, times, vals))
        return streams

    def _clip_findings(self, log: FlightLog) -> list[Finding]:
        out: list[Finding] = []
        streams = self._clip_streams(log)
        primary = primary_imu(log, [imu for imu, _, _ in streams])
        for imu, times, vals in streams:
            # Counters are cumulative. Sum only the increments so a counter reset
            # (reboot mid-log) is not read as a negative or a huge jump.
            steps = np.diff(vals)
            total = float(np.sum(steps[steps > 0])) if steps.size else 0.0
            if total <= 0:
                continue
            first = int(np.flatnonzero(steps > 0)[0]) + 1
            onset = float(times[first]) if first < times.size else None
            clip_times = times[1:][steps > 0]
            flown = steps[steps > 0]
            flying = log.flying_mask(np.concatenate([clip_times, clip_times + CLIP_LANDING_S]))
            if flying is not None:
                aloft = flying[: clip_times.size] & flying[clip_times.size :]
                clip_times, flown = clip_times[aloft], flown[aloft]
            breaks = np.flatnonzero(np.diff(clip_times) > CLIP_EPISODE_GAP_S)
            episodes = 1 + int(breaks.size) if clip_times.size else 0
            bounds = np.concatenate(([0], breaks + 1, [clip_times.size])) if episodes else np.zeros(1, int)
            spans = [
                (float(clip_times[a]), float(clip_times[b - 1]))
                for a, b in zip(bounds[:-1], bounds[1:], strict=True)
            ]
            longest_span = max((b - a for a, b in spans), default=0.0)
            rising = sum(not _ends_flight(log, a, b) for a, b in spans)
            thin = _thin(log, times, clip_times)
            # The wiki: "a small count (less than ~100) is likely ok, especially around a
            # hard landing"; a large, steadily rising count is a serious problem.
            if total < CLIP_CRIT_COUNT:
                sev = Severity.INFO
                meaning = (
                    f"Fewer than {CLIP_CRIT_COUNT} clips is usually fine (a hard landing or touchdown "
                    "produces a few); watch whether the count grows from flight to flight."
                )
            elif (
                float(flown.sum()) >= CLIP_CRIT_COUNT
                and (rising >= CLIP_STEADY_EPISODES or longest_span >= CLIP_STEADY_SPAN_S)
                and thin is None
            ):
                sev = Severity.CRITICAL
                meaning = (
                    f"The count kept rising ({episodes} episode(s), the longest {longest_span:.1f} s). Clipping "
                    "means the IMU saturated (railed); its data is unusable while clipped, which is a serious "
                    "vibration problem."
                )
            else:
                sev = Severity.WARN
                short = (
                    f"fewer than {CLIP_CRIT_COUNT}"
                    if flown.sum() < CLIP_CRIT_COUNT
                    else f"in {thin:.1%} of the seconds in flight, not as a steady rise"
                    if thin is not None
                    else "not as a steady rise"
                )
                meaning = (
                    (
                        f"{int(flown.sum())} of them came in flight, in {episodes} burst(s) (the longest "
                        f"{longest_span:.1f} s), {short}: the IMU"
                        if episodes
                        else "They came with the landing or on the ground, not in flight: the IMU"
                    )
                    + " railed during a violent event, which is usually the loss of control, a hard "
                    "landing or the impact itself rather than its cause. Check what happened just before."
                )
            out.append(
                make_finding(
                    self.id,
                    sev,
                    f"Accelerometer clipping (IMU{imu})",
                    f"IMU{imu} recorded {int(total)} accelerometer clipping event(s). " + meaning,
                    recommendation="Reduce vibration at the source before the next flight: tighten the arms, motors and "
                    "frame, balance the props, keep wires and parts from pulling on or touching the flight controller, and soft-mount it."
                    if sev == Severity.CRITICAL
                    else "Look at what happened just before the clips; balance the props and check the mounting if they come "
                    "back in calm flight.",
                    time_start_s=onset,
                    time_end_s=float(times[-1]) if times.size else None,
                    message_types=["VIBE"],
                    samples={
                        "total_clips": int(total),
                        # A handful of clips seconds apart is no episode of that length (76576_0: 6 clips, "9.6 s").
                        **(
                            {"clip_episodes": episodes, "longest_clip_episode_s": round(longest_span, 1)}
                            if sev != Severity.INFO
                            else {}
                        ),
                        "imu": imu,
                        "crit_threshold": CLIP_CRIT_COUNT,
                    },
                )
            )
            if imu != primary and len(streams) > 1:
                demote(out[-1])
        return out


def _with_speed(log: FlightLog, times: np.ndarray, vals: np.ndarray) -> tuple[float, float] | None:
    """Copter: the median vibration in the hover and in fast flight, when the fast one is far higher (FAST_*)."""
    if log.meta.vehicle_kind != "copter":
        return None
    at, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    if not at.size:
        return None
    speeds = np.interp(times, at, speed)
    slow, fast = vals[speeds < HOVER_SPEED_MS], vals[speeds > FAST_SPEED_MS]
    if min(slow.size, fast.size) < FAST_MIN_SAMPLES:
        return None
    before, after = float(np.median(slow)), float(np.median(fast))
    return (before, after) if after >= max(FAST_VIBE_MS2, FAST_TIMES * before) else None


def primary_imu(log: FlightLog, imus: list[int]) -> int:
    """The IMU whose readings decide severity.

    Design choice: ArduPilot does not log which IMU is primary, so we take the first
    IMU that is in use (INS_USE / INS_USE2 / INS_USE3 != 0, default in use), i.e.
    normally IMU0. Secondary IMUs are still reported, one severity lower: some boards
    deliberately leave one IMU unisolated (the Cube's third IMU), so its higher
    vibration is expected and must not drive a CRITICAL on its own.
    """
    for imu in sorted(imus):
        use = log.params.get("INS_USE" if imu == 0 else f"INS_USE{imu + 1}")
        if use is None or use != 0:
            return imu
    return min(imus) if imus else 0


SECONDARY_NOTE = " (Secondary IMU: reported one level lower; the primary IMU decides severity.)"


def _ends_flight(log: FlightLog, start: float, end: float) -> bool:
    """Whether a short burst of clips is the hard landing or the crash a flight ended with."""
    return end - start <= CLIP_EPISODE_GAP_S and any(
        a <= start and -CLIP_LANDING_S <= stop - end <= CLIP_FLIGHT_END_S for a, stop in log.armed_intervals()
    )


def _thin(log: FlightLog, times: np.ndarray, clip_times: np.ndarray) -> float | None:
    """The share of the seconds in flight that clipped, when it is too small for a steady rise, else None."""
    flying = log.flying_mask(times)
    if flying is None or not flying.any() or not clip_times.size:
        return None
    clipped = np.unique(np.floor(clip_times))
    share = clipped.size / np.unique(np.floor(times[flying])).size
    within = np.searchsorted(clipped, clipped + CLIP_DENSE_S) - np.arange(clipped.size)
    return None if share >= CLIP_THIN_FRACTION or within.max() >= CLIP_DENSE_S / 2 else share


def demote(f: Finding) -> bool:
    """Lower a secondary IMU's finding one severity level; False if it drops below INFO."""
    if f.severity == Severity.INFO:
        return False
    f.severity = Severity.WARN if f.severity == Severity.CRITICAL else Severity.INFO
    f.explanation += SECONDARY_NOTE
    return True


# Design choice: the vibration behind a vibration-compensation trigger is read over this
# window before it (the firmware needs its condition for 1 s, ekf_check.cpp check_vibration).
TRIGGER_LOOKBACK_S = 3.0
NOT_VIBRATION = "vibration did not trigger it"


# Design choice: high vibration caused such a trigger, rather than the crash or fall that shook the airframe,
# when it was already high in the window before that one too and the vehicle flew on for this long.
TRIGGER_FLEW_ON_S = 10.0


def flies_on_ekf2(log: FlightLog) -> bool:
    """Whether the vehicle flies on EKF2: AHRS_EKF_TYPE says so, or the log holds no lane of EKF3."""
    return log.has("NKF4") and (log.params.get("AHRS_EKF_TYPE") == 2 or not log.has("XKF4"))


def lane_imu(log: FlightLog, core: int) -> int:
    """The IMU an EKF lane integrates: lanes take the set bits of EK3_IMU_MASK (EK2_IMU_MASK) in order.

    Source: NavEKF3::InitialiseFilter, coreImuIndex (Copter-4.6.3 libraries/AP_NavEKF3/AP_NavEKF3.cpp; NavEKF2 does the same).
    """
    mask = int(log.params.get("EK2_IMU_MASK" if flies_on_ekf2(log) else "EK3_IMU_MASK", 0) or 0)
    imus = [i for i in range(8) if mask >> i & 1]
    return imus[core] if core < len(imus) else core


def _flying_imu(log: FlightLog, imus: list[int], t: float) -> int:
    """The IMU of the EKF lane that flew the vehicle at ``t`` (XKF4.PI, NKF4.PI), else the primary IMU."""
    times, lane = log.series("NKF4" if flies_on_ekf2(log) else "XKF4", "PI")
    i = int(np.searchsorted(times, t)) - 1
    if i >= 0 and np.isfinite(lane[i]) and (imu := lane_imu(log, int(lane[i]))) in imus:
        return imu
    return primary_imu(log, imus)


def vibration_before(log: FlightLog, t: float) -> tuple[float, float, int] | None:
    """(peak VibeZ, peak VibeX/Y, clips) over the window before ``t``, on the IMU flying the vehicle."""
    if not log.has("VIBE"):
        return None
    imus = log.instances("VIBE")
    imu = _flying_imu(log, imus, t) if imus else None
    clip_field = "Clip" if "Clip" in log.fields("VIBE") else "Clip0"
    times, (vx, vy, vz, clip) = log.series_many("VIBE", ["VibeX", "VibeY", "VibeZ", clip_field], imu)
    win = (times >= t - TRIGGER_LOOKBACK_S) & (times <= t + 0.5)
    if not win.any():
        return None
    z_peak = float(np.nanmax(vz[win]))
    xy_peak = float(np.nanmax(np.concatenate([vx[win], vy[win]])))
    clips = clip[win][np.isfinite(clip[win])]
    return z_peak, xy_peak, int(clips.max() - clips.min()) if clips.size else 0


def vibration_triggers(log: FlightLog) -> list[tuple[float, float, int]]:
    """(time, end of that flight, IMU) of each vibration-compensation trigger that vibration caused.

    The firmware's test (ekf_check.cpp check_vibration) is that the EKF's vertical velocity and height both
    read above their sensors with the velocity variance over 1 for 1 s, on the lane flying the vehicle. It
    counts here when that lane's IMU shook above WARN_MS2 or clipped in both TRIGGER_LOOKBACK_S windows
    before it, and the vehicle flew on for TRIGGER_FLEW_ON_S.
    """
    out: list[tuple[float, float, int]] = []
    imus = log.instances("VIBE")
    if not imus or "Clip" not in log.fields("VIBE"):
        return out
    for rec in log.get("MSG"):
        if not str(rec.get("Message", "")).startswith("Vibration compensation ON"):
            continue
        t = float(rec.get("timestamp", np.nan))
        end = next((b for a, b in log.armed_intervals() if a <= t <= b - TRIGGER_FLEW_ON_S), None)
        if end is None:
            continue
        imu = _flying_imu(log, imus, t)
        times, (vx, vy, vz, clip) = log.series_many("VIBE", ["VibeX", "VibeY", "VibeZ", "Clip"], imu)
        high = np.fmax(np.fmax(vx, vy), vz) > WARN_MS2
        high[1:] |= np.diff(clip) > 0
        bad = times[high]
        if all(np.any((bad > e - TRIGGER_LOOKBACK_S) & (bad <= e)) for e in (t, t - TRIGGER_LOOKBACK_S)):
            out.append((t, end, imu))
    return out


def trigger_note(log: FlightLog, t: float | None) -> str:
    """What the measured vibration says about a vibration-compensation trigger at ``t``."""
    if t is None:
        return ""
    found = vibration_before(log, t)
    if found is None:
        return ""
    z_peak, xy_peak, clips = found
    if z_peak == xy_peak == 0.0:  # get_vibration_levels: boards with less memory measure the first IMU only
        return (
            " VIBE is zero for the IMU the EKF flew on, because this board measures the vibration of its first IMU only, so "
            "the log does not say how strongly that one was shaken. Look at its AccZ in the IMU message."
        )
    # The trigger is the EKF's vertical velocity and position innovations (ekf_check.cpp), so
    # the vertical axis decides; clipping on any axis corrupts the vertical estimate too.
    if z_peak < WARN_MS2 and clips == 0:
        changed = [f"{k} {v:g} (default {d:g})" for k, (v, d) in sorted(log.changed_params("PSC_").items())]
        return (
            f" The measured vertical vibration in the {TRIGGER_LOOKBACK_S:.0f} s before was low (VibeZ peak "
            f"{z_peak:.0f} m/s^2, X/Y {xy_peak:.0f}, no clipping; the wiki's acceptable level is under "
            f"{WARN_MS2:.0f} m/s^2), so {NOT_VIBRATION}: the EKF's "
            "height disagreed with the accelerometers for another reason. Look at the height source (a GPS "
            "glitch or poor GPS accuracy when GPS is the height source, prop wash on the barometer) and at an "
            "oscillating altitude controller (PSC_* parameters)."
            + (f" Set away from the firmware default: {', '.join(changed)}." if changed else "")
        )
    return (
        f" Vibration was high in the {TRIGGER_LOOKBACK_S:.0f} s before (VibeZ peak {z_peak:.0f} m/s^2, X/Y "
        f"{xy_peak:.0f}, {clips} clip(s))."
    )


def _time_above(times: np.ndarray, vals: np.ndarray, level: float) -> float:
    """Seconds spent above ``level``: each sample counts until the next (gaps over 1 s count 1 s)."""
    if times.size < 2:
        return 0.0
    dt = np.minimum(np.diff(times, append=times[-1] + np.median(np.diff(times))), 1.0)
    return float(dt[vals > level].sum())
