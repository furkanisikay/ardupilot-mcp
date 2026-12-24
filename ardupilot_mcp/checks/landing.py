# SPDX-License-Identifier: AGPL-3.0-only
"""Plane: a landing approach that was too steep, and a flare that did not slow the descent before touchdown.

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
from .util import make_finding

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


@register_check
class FlareCheck(Check):
    id = "landing"
    title = "Landing flare"
    category = "landing"
    requires = {"MSG"}
    vehicles = {"plane"}
    description = (
        "Automatic landings: an approach steeper than the plane can flare out of, and flares (the firmware's Flare message) that left most of the sink rate in place, "
        "so the aircraft met the ground at nearly its approach descent rate."
    )

    def run(self, log: FlightLog) -> list[Finding]:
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
    return make_finding(
        "landing",
        Severity.WARN,
        DROPPED_TITLE,
        f"The flare began {height:.1f} m above the ground sinking {sink:.2f} m/s, and {level - t_flare:.1f} s later the sink had stopped "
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
        recommendation="The flare took more height or speed than the plane had to spend. Start it lower (LAND_FLARE_ALT and LAND_FLARE_SEC together), "
        f"ask for less nose-up in it ({log.param_name('LAND_PITCH_DEG', 'LAND_PITCH_CD')}), and check that the pitch follows its target in the flare. A "
        "rangefinder keeps the flare height right where the ground is higher or lower than home.",
        time_start_s=t_flare,
        time_end_s=touchdown,
        message_types=["MSG", "TECS", "IMU"],
        samples={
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
