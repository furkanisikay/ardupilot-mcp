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
from .util import fraction_above, intervals_above, longest_run_above, make_finding

WARN_MS2 = 30.0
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
# Design choice: only clips in flight can be that rise. One while the vehicle stands or lies on the ground, or within this
# long of its landing, is the "hard landing" the wiki allows for.
CLIP_LANDING_S = 1.0

# A helicopter that holds its height with a collective running from one end of its travel to the other and back. Design
# choice: the 10th to 90th percentile of CTUN.ThO spans COLLECTIVE_SWING of the travel over COLLECTIVE_WINDOW_S while it
# crosses the middle COLLECTIVE_CROSSINGS times, for COLLECTIVE_FOR_S, in a mode that holds the height. Of the four forum helicopters with such a flight 145101_0 (a failed bearing in the rotor head)
# spans 0.8-1.0 with 14-21 crossings from 13 s before the crash; the others move 0.03-0.04 as a rule and up to 0.67 in
# a climb or a descent, which crosses the middle once.
COLLECTIVE_SWING, COLLECTIVE_WINDOW_S, COLLECTIVE_CROSSINGS, COLLECTIVE_FOR_S = 0.5, 3.0, 6, 3.0
COLLECTIVE_BEFORE_S = 10.0
COLLECTIVE_SWING_TITLE = "Collective swings end to end while holding height"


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
        "tracking. If all of it is sound, lower "
        f"{log.param_name('PSC_D_ACC_P', 'PSC_ACCZ_P')} and {log.param_name('PSC_D_ACC_I', 'PSC_ACCZ_I')}.",
        time_start_s=a,
        time_end_s=b,
        message_types=["CTUN", "VIBE"],
        samples=samples,
    )


@register_check
class VibrationCheck(Check):
    id = "vibration"
    title = "Vibration levels"
    category = "vibration"
    requires = {"VIBE"}
    description = "Per-axis vibration magnitude and accelerometer clipping from VIBE, an accelerometer whose average vibration shifts, and a helicopter collective that swings end to end."

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._axis_findings(log))
        findings.extend(self._clip_findings(log))
        if (swing := _collective_swing_finding(log)) is not None:
            findings.append(swing)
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
        return out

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
                "Improve flight-controller isolation/balance; check prop/motor condition before flying again."
            )
        elif frac_warn >= SUSTAINED_FRACTION:
            sev = Severity.WARN
            msg = (
                f"{axis} vibration{where} is elevated: peak {vmax:.0f} m/s^2, "
                f"{frac_warn * 100:.0f}% of the flight above {WARN_MS2:.0f} m/s^2."
            )
            rec = "Inspect mounting/balance; consider the harmonic notch filter (see recommend_tuning)."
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
        ivs = intervals_above(times, vals, WARN_MS2)
        return make_finding(
            self.id,
            sev,
            f"Elevated {axis} vibration" + (f" (IMU{imu})" if multi else ""),
            msg,
            recommendation=rec,
            time_start_s=ivs[0].start_s if ivs else None,
            time_end_s=ivs[-1].end_s if ivs else None,
            message_types=["VIBE"],
            samples={
                f"max_{axis}": round(vmax, 1),
                f"frac_above_{int(WARN_MS2)}": round(frac_warn, 3),
                f"longest_above_{int(CRIT_MS2)}_s": round(longest_crit, 2),
                "imu": imu,
            },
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
            longest_span = max(
                (
                    float(clip_times[b - 1] - clip_times[a])
                    for a, b in zip(bounds[:-1], bounds[1:], strict=True)
                ),
                default=0.0,
            )
            # The wiki: "a small count (less than ~100) is likely ok, especially around a
            # hard landing"; a large, steadily rising count is a serious problem.
            if total < CLIP_CRIT_COUNT:
                sev = Severity.INFO
                meaning = (
                    f"Fewer than {CLIP_CRIT_COUNT} clips is usually fine (a hard landing or touchdown "
                    "produces a few); watch whether the count grows from flight to flight."
                )
            elif float(flown.sum()) >= CLIP_CRIT_COUNT and (
                episodes >= CLIP_STEADY_EPISODES or longest_span >= CLIP_STEADY_SPAN_S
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
                    recommendation="Reduce vibration at the source (balance props, soft-mount the FC) before the next flight."
                    if sev == Severity.CRITICAL
                    else "Look at what happened just before the clips; balance the props and check the mounting if they come "
                    "back in calm flight.",
                    time_start_s=onset,
                    time_end_s=float(times[-1]) if times.size else None,
                    message_types=["VIBE"],
                    samples={
                        "total_clips": int(total),
                        "clip_episodes": episodes,
                        "longest_clip_episode_s": round(longest_span, 1),
                        "imu": imu,
                        "crit_threshold": CLIP_CRIT_COUNT,
                    },
                )
            )
            if imu != primary and len(streams) > 1:
                demote(out[-1])
        return out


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
