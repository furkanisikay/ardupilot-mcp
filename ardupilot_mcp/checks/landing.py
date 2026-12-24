# SPDX-License-Identifier: AGPL-3.0-only
"""Plane: a landing approach that was too steep, and a flare that did not slow the descent before touchdown.
Copter: a landing that the firmware did not notice, because the craft shook on the ground.

The flare is the last stage of an automatic landing: the autopilot cuts the throttle and
raises the pitch so the aircraft sinks onto the ground at TECS_LAND_SINK. It starts when the
aircraft is within LAND_FLARE_ALT of the ground, or within LAND_FLARE_SEC of it at the sink
rate it has, and the firmware announces it as "Flare %.1fm sink=%.2f speed=%.1f dist=%.1f"
(AP_Landing_Slope::verify_land, libraries/AP_Landing/AP_Landing_Slope.cpp, Plane-4.6.3). The
right time to flare depends on the aircraft and is set by those two parameters (wiki,
Automatic Landing, "Flare").

For each announced flare the check follows the climb rate TECS logs (TECS.dh) to the moment
the descent stops, which is the touchdown, and compares the sink rate just before it with the
one at the flare. A flare that left most of the sink in place put the aircraft on the ground
at nearly its approach sink rate: a hard landing.

The approach before it follows a straight line from the last waypoint to the landing point, and the firmware
announces its angle as "Landing glide slope %.1f degrees" (AP_Landing_Slope::setup_landing_glide_slope). See
STEEP_SLOPE_DEG.
"""

from __future__ import annotations

import math
import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import intervals_above, make_finding

FLARE_RE = re.compile(r"^Flare (-?[\d.]+)m sink=(-?[\d.]+)")
# Design choice: the touchdown is looked for this long after the flare starts.
TOUCHDOWN_WINDOW_S = 10.0
# Design choice: a flare is judged only when it began with a real descent (m/s).
MIN_FLARE_SINK = 0.5
# Design choice: the flare did not slow the descent when the aircraft still sank at this
# share of the flare's starting sink rate when it reached the ground. Validation: 26 flares
# with a found touchdown in 23 Plane logs (the benchmark's 142129 and 21 forum logs). The 12
# with a touchdown jolt of 11 m/s^2 or less kept at most 0.31 of the sink; the 8 that kept 0.5
# or more all met the ground at 26-81 m/s^2. Four hard touchdowns (32-78 m/s^2) kept less than
# 0.5 and are missed: the rule sees only a sink rate the flare left in place.
SINK_KEPT_RATIO = 0.5
# The first moment without sink is the touchdown only when the plane stays there. Design choice: it was a balloon when there was no
# jolt then (under BALLOON_JOLT), the plane went BALLOON_DROP_M lower within the window and met the ground (the largest jolt after it,
# DROP_JOLT or more, where the hard touchdowns above begin) at SINK_KEPT_RATIO of the flare's starting sink or more. Of 23 flares in the
# forum logs five do: 99973_0 and 82633_0 (both labelled with their landing), 13784_0 and two landings of 80437_1.
BALLOON_JOLT, BALLOON_DROP_M, DROP_JOLT, DROP_SINK_S = 15.0, 2.0, 26.0, 0.5
DROPPED_TITLE = "Flare ballooned: the sink stopped above the ground and came back"
# A plane whose height already swings on the approach flares at a chance point of a swing. Design choice: in the SWUNG_BEFORE_S before the
# flare the climb rate passes its target by SWUNG_MS to alternating sides SWUNG_TIMES times or more. Of the four forum logs with a
# ballooned flare 13784_0 has 7 (labelled with its TECS settings), the others 1 to 3.
SWUNG_BEFORE_S, SWUNG_MS, SWUNG_TIMES = 15.0, 2.0, 5
SWUNG_TITLE = "Height swung up and down on the approach, and the flare ballooned out of it"
LAND_DISTANCE_RE = re.compile(r"Distance from LAND point=([\d.]+)m")
TECS_LAND_SINK_DEFAULT = 0.25  # AP_TECS.cpp LAND_SINK default (m/s)
GRAVITY = 9.80665

SLOPE_RE = re.compile(r"^Landing glide slope ([\d.]+) degrees")
# The wiki (Automatic Landing, "Controlling the glide slope") advises a slope of at most 10%, 5.7 deg: steeper, the
# plane cannot flare in time and gains speed the throttle can no longer take away. Design choice: reported from
# 10 deg on, well past that advice. The forum landings split there: 4.6-7.1 deg (142129_0, 142129_1, 108252_0,
# 101251_0's first) and 16.6-36.1 deg (82633_0, whose steep approach was named as the cause of its crash, 82633_1,
# 104947_0, 101251_0's later ones).
STEEP_SLOPE_DEG = 10.0
ADVISED_SLOPE_PCT = 10.0
# Design choice: a slope belongs to the flare that follows it within this time (the firmware recomputes it on the way).
APPROACH_MAX_S = 120.0
# Copter reports a landing after LAND_DETECTOR_TRIGGER_SEC (1 s) without a break in which the throttle is at its lower limit, the
# vertical speed under 1 m/s, the acceleration without gravity under 1 m/s^2 (low-passed at LAND_DETECTOR_ACCEL_LPF_CUTOFF, 1 Hz) and
# the throttle mix at its minimum; a single acceleration over LAND_CHECK_ACCEL_MOVING (3 m/s^2) raises that mix again
# (update_land_detector, update_throttle_mix, ArduCopter/land_detector.cpp, config.h, Copter-3.5.7 and 3.6.12). Copter 4.0.7 to 4.6.3
# weigh the low-passed acceleration there too, so a jolt no longer starts the second again, and are not judged. Design choice: a mode
# that lands by itself asks for a descent, the output is LANDED_THROTTLE or less and the craft does not sink, for LANDED_WAIT_S.
LAND_TRIGGER_S, LAND_MOVING_MSS, LAND_SINK_MS = 1.0, 3.0, 1.0
LANDED_THROTTLE, LANDED_WAIT_S, LANDED_STILL_M = 0.05, 5.0, 1.0
# A craft that leans more has crashed (CRASH_CHECK_ANGLE_MIN_DEG, ArduCopter/crash_check.cpp, does not judge under it).
LANDED_LEAN_DEG = 15.0
JOLT_RESETS_RE = re.compile(r"V3\.[56]\b")
SELF_LANDING_MODES = {3, 6, 9, 21, 27}  # AUTO, RTL, LAND, SMART_RTL, AUTO_RTL (ArduCopter/mode.h)
EV_NOT_LANDED = 28  # LogEvent::NOT_LANDED (AP_Logger.h)
NOT_NOTICED_TITLE = "Landing not detected: shaking on the ground kept the motors running"


@register_check
class FlareCheck(Check):
    id = "landing"
    title = "Landing"
    category = "landing"
    requires = {"MSG"}
    vehicles = {"plane", "copter"}
    description = (
        "Automatic landings: an approach steeper than the plane can flare out of, and flares (the firmware's Flare message) that left most of the sink rate in place, "
        "so the aircraft met the ground at nearly its approach descent rate. Copter: a landing the firmware did not notice because the craft shook."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        if log.meta.vehicle_kind == "copter":
            shaking = _landing_not_noticed(log)
            return [shaking] if shaking is not None else []
        flares = _flares(log)
        steep = _steep_approach_finding(log, [f[0] for f in flares])
        findings = [steep] if steep is not None else []
        t, dh = log.series("TECS", "dh")
        if t.size < 2:
            return findings
        last = max((f[0] for f in flares), default=None)
        for t_flare, height, sink in flares:
            if sink < MIN_FLARE_SINK:
                continue
            after = np.flatnonzero((t > t_flare) & (t <= t_flare + TOUCHDOWN_WINDOW_S))
            stop = next((int(k) for k in after if dh[k] >= 0), None)
            if stop is None or stop == 0:
                continue
            touchdown = float(t[stop])
            dropped = _dropped_after_balloon(log, t_flare, touchdown, height, sink)
            if dropped is not None:
                if t_flare == last:
                    dropped.evidence.samples["final_touchdown_s"] = dropped.evidence.samples["touchdown_s"]
                findings.append(dropped)
                continue
            sink_td = -float(dh[stop - 1])
            ratio = sink_td / sink
            if ratio < SINK_KEPT_RATIO:
                continue
            f = self._finding(log, t_flare, height, sink, touchdown, sink_td, ratio)
            if t_flare == last:
                # The last landing in the log: the timeline takes its touchdown as the impact.
                f.evidence.samples["final_touchdown_s"] = round(touchdown, 2)
            findings.append(f)
        return findings

    def _finding(
        self,
        log: FlightLog,
        t_flare: float,
        height: float,
        sink: float,
        touchdown: float,
        sink_td: float,
        ratio: float,
    ) -> Finding:
        p = log.params
        land_sink = p.get("TECS_LAND_SINK", TECS_LAND_SINK_DEFAULT)
        flare_alt, flare_sec = p.get("LAND_FLARE_ALT"), p.get("LAND_FLARE_SEC")
        jolt = _touchdown_jolt(log, touchdown)
        settings = ", ".join(
            f"{name} {value:g}"
            for name, value in (("LAND_FLARE_ALT", flare_alt), ("LAND_FLARE_SEC", flare_sec))
            if value is not None
        )
        msg = (
            f"The flare began {height:.1f} m above the ground sinking {sink:.2f} m/s, {height / sink:.1f} s from it at that "
            f"rate{f' ({settings})' if settings else ''}. The aircraft reached the ground {touchdown - t_flare:.1f} s later still "
            f"sinking {sink_td:.2f} m/s, {ratio * 100:.0f}% of that rate, where the flare aims for TECS_LAND_SINK "
            f"{land_sink:g} m/s (TECS.dh)."
        )
        samples: dict[str, float] = {
            "flare_height_m": round(height, 1),
            "flare_sink_ms": round(sink, 2),
            "touchdown_s": round(touchdown, 2),
            "touchdown_sink_ms": round(sink_td, 2),
            "sink_kept_ratio": round(ratio, 2),
        }
        if jolt is not None:
            msg += f" The touchdown jolt was {jolt:.0f} m/s^2 ({jolt / GRAVITY:.1f} g, IMU.AccZ)."
            samples["touchdown_jolt_ms2"] = round(jolt, 1)
        return make_finding(
            self.id,
            Severity.WARN,
            "Flare did not slow the descent",
            msg,
            recommendation=(
                "The flare starts at LAND_FLARE_ALT, or LAND_FLARE_SEC before the ground at the current sink rate, and the "
                "right time depends on the aircraft: start it earlier (raise LAND_FLARE_ALT and LAND_FLARE_SEC together, "
                "keeping LAND_FLARE_ALT close to the height LAND_FLARE_SEC gives), so the pitch has time to arrest the sink, "
                f"and check the aircraft reaches {log.param_name('LAND_PITCH_DEG', 'LAND_PITCH_CD')} in the flare."  # renamed in 4.5
            ),
            time_start_s=t_flare,
            time_end_s=touchdown,
            message_types=["MSG", "TECS"],
            samples=samples,
        )


def _landing_not_noticed(log: FlightLog) -> Finding | None:
    """Copter: it stood on the ground at idle in a landing mode, and shook too much for the land detector's quiet second."""
    if not JOLT_RESETS_RE.search(log.meta.firmware_version or ""):
        return None
    if not any(e.get("Id") == EV_NOT_LANDED for e in log.get("EV")):
        return None
    t, (out, climb, wanted, alt) = log.series_many("CTUN", ["ThO", "CRt", "DCRt", "Alt"])
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    ti, body = log.series_many("IMU", ["AccX", "AccY", "AccZ"])
    flying = log.flying_mask(t)
    if min(t.size, ta.size, ti.size) < 2 or flying is None:
        return None
    down = flying & log.mode_mask(t, SELF_LANDING_MODES) & (out <= LANDED_THROTTLE)
    down &= (np.abs(climb) < LAND_SINK_MS) & (wanted < 0)
    r, p = (np.radians(np.interp(ti, ta, a)) for a in (roll, pitch))
    x, y, z = body
    level = y * np.sin(r) + z * np.cos(r)
    moving = np.vstack(
        (
            x * np.cos(p) + level * np.sin(p),
            y * np.cos(r) - z * np.sin(r),
            level * np.cos(p) - x * np.sin(p) + GRAVITY,
        )
    )
    felt = np.sqrt((moving**2).sum(axis=0))
    for iv in intervals_above(t, down.astype(float), 0.5, LANDED_WAIT_S):
        during = (ti >= iv.start_s) & (ti <= iv.end_s)
        lean = np.hypot(roll, pitch)[(ta >= iv.start_s) & (ta <= iv.end_s)]
        if lean.max(initial=LANDED_LEAN_DEG) > LANDED_LEAN_DEG:
            continue  # it lies on its side: a crash, not a landing
        if during.sum() < 2 or np.ptp(alt[(t >= iv.start_s) & (t <= iv.end_s)]) > LANDED_STILL_M:
            continue
        shakes = ti[during][felt[during] > LAND_MOVING_MSS]
        quiet = float(np.diff(np.concatenate(([iv.start_s], shakes, [iv.end_s]))).max())
        if quiet >= LAND_TRIGGER_S:
            continue
        return make_finding(
            "landing",
            Severity.WARN,
            NOT_NOTICED_TITLE,
            f"From t={iv.start_s:.1f}s the copter stood on the ground for {iv.duration_s:.1f} s with the throttle at idle, but its motors ran on, because "
            f"the firmware did not notice the landing. This release needs {LAND_TRIGGER_S:.0f} s without a break in which nothing moves, and an acceleration over "
            f"{LAND_MOVING_MSS:.0f} m/s^2 can start that again: the IMU felt up to {float(felt[during].max()):.0f} m/s^2 on the ground, and the longest pause "
            f"between two such jolts was {quiet:.1f} s. Meanwhile the attitude controller worked against the ground with the motors, which "
            "keeps the shaking going and can tip the craft over.",
            recommendation="Look for what shakes on the ground: springy or loose landing gear, long soft legs, propellers out of balance, rate gains too "
            "high for a craft that stands on its legs (ground resonance). Until it is cured, disarm by hand as soon as the copter stands.",
            time_start_s=iv.start_s,
            time_end_s=iv.end_s,
            message_types=["CTUN", "IMU", "EV"],
            samples={
                "on_ground_s": round(iv.duration_s, 1),
                "peak_accel_mss": round(float(felt[during].max()), 1),
                "longest_quiet_s": round(quiet, 2),
            },
        )
    return None


def _swings_before(log: FlightLog, t_flare: float) -> tuple[int, float, float, float] | None:
    """(half swings, start s, the lowest and the highest climb rate) of a height that swung before the flare (SWUNG_*)."""
    t, (dh, wanted) = log.series_many("TECS", ["dh", "dhdem"])
    before = (t >= t_flare - SWUNG_BEFORE_S) & (t < t_flare)
    t, dh, off = t[before], dh[before], (dh - wanted)[before]
    side = np.sign(off[np.abs(off) > SWUNG_MS])
    turns = int(np.count_nonzero(np.diff(side))) + 1 if side.size else 0
    if turns < SWUNG_TIMES:
        return None
    return turns, float(t[np.abs(off) > SWUNG_MS][0]), float(dh.min()), float(dh.max())


def _dropped_after_balloon(
    log: FlightLog, t_flare: float, level: float, height: float, sink: float
) -> Finding | None:
    """A flare that stopped the sink above the ground, after which the plane dropped (BALLOON_*); ``level`` is when the sink stopped."""
    t, (h, dh) = log.series_many("TECS", ["h", "dh"])
    inst = log.instances("IMU")
    ti, az = log.series("IMU", "AccZ", inst[0] if inst else None)
    later = (t > level) & (t <= t_flare + TOUCHDOWN_WINDOW_S)
    after = (ti > level) & (ti <= t_flare + TOUCHDOWN_WINDOW_S)
    if not later.any() or not after.any() or (_touchdown_jolt(log, level) or 0.0) >= BALLOON_JOLT:
        return None
    dev = np.abs(az[after] + GRAVITY)
    touchdown, jolt = float(ti[after][int(np.argmax(dev))]), float(dev.max())
    before = (t >= touchdown - DROP_SINK_S) & (t < touchdown)
    lost = float(np.interp(level, t, h) - h[later].min())
    if lost < BALLOON_DROP_M or jolt < DROP_JOLT or not before.any():
        return None
    sink_td = -float(dh[before].min())
    if sink_td < SINK_KEPT_RATIO * sink:
        return None
    tg, ground = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    slowed = [float(v) for v in np.interp([t_flare, touchdown], tg, ground)] if tg.size else []
    short = next(
        (
            float(m[1])
            for r in log.get("MSG")
            if float(r.get("timestamp", 0.0)) > touchdown
            and (m := LAND_DISTANCE_RE.search(str(r.get("Message", ""))))
        ),
        None,
    )
    swung = _swings_before(log, t_flare)
    damp = log.params.get("TECS_PTCH_DAMP")
    return make_finding(
        "landing",
        Severity.WARN,
        SWUNG_TITLE if swung else DROPPED_TITLE,
        (
            f"From t={swung[1]:.1f}s, before the flare, the plane rose and sank by turns: the climb rate went from {swung[2]:.1f} to "
            f"{swung[3]:.1f} m/s and passed its target by over {SWUNG_MS:g} m/s to alternating sides {swung[0]} times (TECS.dh, dhdem). The "
            f"height controller (TECS) and the pitch loop under it kept the swing going, so the flare met it at a chance point: TECS.dh read "
            f"{float(np.interp(t_flare, t, dh)):.1f} m/s as it began. "
            if swung
            else ""
        )
        + f"The flare began {height:.1f} m above the ground sinking {sink:.2f} m/s (the firmware's message), and {level - t_flare:.1f} s later the sink had stopped "
        f"(TECS.dh) with the plane still in the air: there was no touchdown jolt. It then sank again, to {sink_td:.1f} m/s, and met the ground "
        f"{touchdown - t_flare:.1f} s after the flare began with a jolt of {jolt:.0f} m/s^2 ({jolt / GRAVITY:.1f} g, IMU.AccZ)."
        + (
            f" The throttle is closed in the flare: the ground speed went from {slowed[0]:.0f} to {slowed[1]:.0f} m/s meanwhile."
            if slowed and slowed[1] < slowed[0]
            else ""
        )
        + (
            f" The firmware gave the distance to the landing point as {short:.0f} m."
            if short is not None
            else ""
        ),
        recommendation=(
            "Cure the swing first, high up in a mode that holds the height. Check that ATT.Pitch follows DesPitch without delay and tune the "
            "pitch loop if it does not; then raise TECS_PTCH_DAMP"
            + (f" (now {damp:.2g})" if damp is not None else "")
            + " in small steps, and set TECS_SPDWEIGHT for the airspeed sensor the plane has or lacks. Tune the flare after that."
            if swung
            else "The flare took more height or speed than the plane had to spend. Start it lower (LAND_FLARE_ALT and LAND_FLARE_SEC together), "
            f"ask for less nose-up in it ({log.param_name('LAND_PITCH_DEG', 'LAND_PITCH_CD')}), and check that the pitch follows its target in the flare. A "
            "rangefinder keeps the flare height right where the ground is higher or lower than home."
        ),
        time_start_s=swung[1] if swung else t_flare,
        time_end_s=touchdown,
        message_types=["MSG", "TECS", "IMU"],
        samples={
            **({"height_half_swings": swung[0]} if swung else {}),
            "flare_height_m": round(height, 1),
            "flare_sink_ms": round(sink, 2),
            "touchdown_s": round(touchdown, 2),
            "touchdown_sink_ms": round(sink_td, 2),
            "touchdown_jolt_ms2": round(jolt, 1),
            **({"land_point_distance_m": round(short)} if short is not None else {}),
        },
    )


def _steep_approach_finding(log: FlightLog, flares: list[float]) -> Finding | None:
    """The steepest approach flown down to its flare, when it was steeper than STEEP_SLOPE_DEG."""
    slopes = []
    for rec in log.get("MSG"):
        text, ts = rec.get("Message"), rec.get("timestamp")
        m = SLOPE_RE.match(text.strip()) if isinstance(text, str) else None
        if m and ts is not None:
            slopes.append((float(ts), float(m.group(1))))
    flown = []
    for flare in flares:
        before = [s for s in slopes if flare - APPROACH_MAX_S <= s[0] < flare]
        if before:
            flown.append((before[-1][1], before[-1][0], flare))  # the slope in force at the flare
    if not flown or max(flown)[0] < STEEP_SLOPE_DEG:
        return None
    slope, start, flare = max(flown)
    pct = math.tan(math.radians(slope)) * 100.0
    return make_finding(
        "landing",
        Severity.WARN,
        "Landing approach too steep",
        f"The automatic landing came down a {slope:.1f} deg glide slope ({pct:.0f}%), against the {ADVISED_SLOPE_PCT:.0f}% "
        f"ArduPilot advises to start with. On it the plane must lose {pct / 10.0:.1f} m of height each second for every "
        "10 m/s of ground speed: it picks up speed even with the throttle closed, or cannot stay on the slope, and the "
        "flare has more sink to stop, so it hits hard, or balloons and drops when the speed is gone.",
        recommendation="Make the approach flatter: move the last waypoint before the landing point further out or lower "
        f"(for {ADVISED_SLOPE_PCT:.0f}%, 100 m of distance for each 10 m of height). If obstacles need a steep approach, "
        "use flaps or reverse thrust to hold the speed.",
        time_start_s=start,
        time_end_s=flare,
        message_types=["MSG"],
        samples={"glide_slope_deg": slope, "glide_slope_pct": round(pct)},
    )


def _flares(log: FlightLog) -> list[tuple[float, float, float]]:
    """(time, height, sink rate) of each "Flare ..." announcement."""
    out = []
    for rec in log.get("MSG"):
        text, ts = rec.get("Message"), rec.get("timestamp")
        if not isinstance(text, str) or ts is None:
            continue
        m = FLARE_RE.match(text.strip())
        if m:
            out.append((float(ts), float(m.group(1)), float(m.group(2))))
    return out


def _touchdown_jolt(log: FlightLog, touchdown: float) -> float | None:
    """Largest vertical acceleration away from 1 g around the touchdown (first IMU)."""
    if not log.has("IMU"):
        return None
    inst = log.instances("IMU")
    ti, az = log.series("IMU", "AccZ", inst[0] if inst else None)
    w = (ti >= touchdown - 0.3) & (ti <= touchdown + 0.5) & np.isfinite(az)
    if not w.any():
        return None
    return float(np.max(np.abs(az[w] + GRAVITY)))
