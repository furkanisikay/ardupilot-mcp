# SPDX-License-Identifier: AGPL-3.0-only
"""How each armed stretch of a log went: how long, how high and how it ended."""

from __future__ import annotations

import re

import numpy as np

from .checks.attitude import TAILSITTER_FRAME_CLASS, no_lift_spans
from .checks.events import inflight_disarms, set_down
from .checks.limits import _stick
from .flight_log import FIX_3D, FLEW_M, NEVER_FLEW_MS, FlightLog
from .model import Flight
from .timeline import (
    DISARM_FALL_LABEL,
    END_ARMED_LABEL,
    END_DIVE_LABEL,
    END_FALL_LABEL,
    ERR_CRASH_CHECK,
    ERR_CRASH_CODE_CRASH,
    FELL_OVER_DEG,
    STOP_FROM_MS,
    STOP_JOLT_MS2,
    STOP_SINK_MS,
    _flight_ending_hits,
    _jolts,
    flew_again,
    recording_cut,
    stood_at_end,
)

# Design choice (docs/SOURCES.md): a disarm came in the air when it then fell another DROP_M within DROP_S or was sinking at
# STOP_SINK_MS.
HIT_LAG_S = 0.5  # design choice: a craft that hit a tree has fallen another 1.2 m by then
HIT_ABOVE_M = 5.0  # design choice: both the barometer and the GPS put the hit this high
LOW_BEFORE_S = (
    5.0  # design choice: at one height for this long before the hit and still there after it, it did not fall
)
DROP_M, DROP_S = 2.0, 5.0
IN_THE_AIR = "disarmed in the air and fell"
# A landing was hard when a jolt of STOP_JOLT_MS2 in the TOUCHDOWN_S before the land detector's verdict came out of a GPS sink of
# HARD_LANDING_MS, the fastest LAND_SPEED that Copter's documentation allows (range 0.3-2 m/s; the default is 0.5).
# https://ardupilot.org/copter/docs/parameters.html#land-speed
HARD_LANDING_MS, TOUCHDOWN_S = 2.0, 8.0
STANDING_THROTTLE = (
    0.1  # design choice: a throttle output over this is worth naming when a recording stops on the ground
)
# LogEvent (AP_Logger.h), RC_Channel::AUX_FUNC::MOTOR_INTERLOCK; ArduCopter/motors.cpp (motors_output), Copter-3.6.12 to 4.6.3.
EV_ARMED = 10
EV_STOPPED, EV_STOP_CLEARED, EV_MOTORS_ON, MOTOR_INTERLOCK_AUX, MOTOR_STOP_AUX = 54, 55, 57, 32, 31
ARMING_SETTLE_S = 4.0  # design choice: twice the arming delay of 2 s (ARMING_DELAY_SEC, ArduCopter/config.h)
# Modes where a climb begins THR_DZ above the middle of the throttle stick (AltHold, Loiter, PosHold: get_pilot_desired_climb_rate,
# ArduCopter/Attitude.cpp).
STICK_CLIMB = {2, 5, 16}


def flight_of_impact(stretches: list[Flight], impact_s: float | None) -> int:
    """Which of the stretches the impact ended, else the last one."""
    last = len(stretches) - 1
    if impact_s is None:
        return last
    return next(
        (n for n, x in enumerate(stretches) if x.armed_s - 0.1 <= impact_s <= x.disarmed_s + DROP_S), last
    )


def _where(off: float | None) -> str:
    if off is None:
        return ""
    return (
        ", at the height where it armed"
        if abs(off) < 0.5
        else f", {abs(off):.0f} m {'above' if off > 0 else 'below'} where it armed"
    )


def _hit(
    at: float | None,
    tb: np.ndarray,
    alt: np.ndarray,
    tg: np.ndarray,
    gps_alt: np.ndarray,
    armed: float,
    went_over: bool,
) -> str:
    """How a hit reads. The barometer lags in a fall, so only what the GPS confirms is said to be above the takeoff."""
    if at is None or not tb.size or not tg.size:
        return f"hit the ground at {at or 0.0:.1f} s"
    # Both sensors lag in a fast fall, by up to half a second: what they read just after the hit counts too (87096_0).
    near = at + np.arange(-0.3, HIT_LAG_S + 0.05, 0.1)
    above = min(
        float(np.interp(near, t, h).min() - np.interp(armed + 1.0, t, h))
        for t, h in ((tb, alt), (tg, gps_alt))
    )
    if above < HIT_ABOVE_M:
        before, rest = (
            alt[(tb >= at - LOW_BEFORE_S) & (tb <= at - 0.3)],
            alt[(tb >= at + 2.0) & (tb <= at + 6.0)],
        )
        if (
            went_over
            and at - armed > LOW_BEFORE_S
            and before.size
            and rest.size
            and 0.0 < float(np.subtract(*np.percentile(before, [95, 5]))) < FLEW_M
            and abs(float(np.median(before) - np.median(rest))) < FLEW_M
        ):
            return f"went over on or close to the ground at {at:.1f} s"  # no fall came before it (46056_0)
        return f"hit the ground at {at:.1f} s"
    return f"hit an obstacle or higher ground at {at:.1f} s, about {above:.0f} m above where it armed"


def _hard_touchdown(log: FlightLog, landed: float, start: float) -> tuple[float, float] | None:
    """(time, GPS sink in m/s) of a hard touchdown shortly before the land detector's ``landed``."""
    t, jolt, _ = _jolts(log)
    near = (t >= max(landed - TOUCHDOWN_S, start)) & (t <= landed + 0.5)
    if not near.any() or float(np.max(jolt[near])) < STOP_JOLT_MS2:
        return None
    at = float(t[near][int(np.argmax(jolt[near]))])
    gps = log.instances("GPS")
    tg, (sink, fix) = log.series_many("GPS", ["VZ", "Status"], gps[0] if gps else None)
    # The last records only: a second before, a craft that flares still sinks faster (80380_0).
    before = (tg >= at - 0.5) & (tg <= at) & (fix >= FIX_3D)
    pace = float(np.median(sink[before])) if before.any() else 0.0
    return (at, pace) if pace >= HARD_LANDING_MS else None


def _throttle_at(log: FlightLog, end: float) -> str:
    """ ", the throttle at 74%" when the last second before ``end`` logged one that drives the craft."""
    t, out = log.series("CTUN", "ThO")
    last = out[(t >= end - 1.0) & (t <= end)]
    if not last.size:
        return ""
    share = float(last[-1]) / (100.0 if float(np.max(out)) > 1.5 else 1.0)  # Plane before 4.0 logs percent
    return f", the throttle at {share:.0%}" if share >= STANDING_THROTTLE else ""


def held_off(log: FlightLog, start: float, end: float) -> tuple[str, int, str] | None:
    """(switch, its aux function, the parameter that sets it or "") of what kept a copter's motors off all through an armed stretch."""
    ev = [(float(r["timestamp"]), r.get("Id")) for r in log.get("EV") if "timestamp" in r]
    # Copter's motors_output writes INTERLOCK_ENABLED once per arming, when the arming delay is over and no switch holds the motors.
    if (
        end - start < ARMING_SETTLE_S
        or not any(abs(t - start) <= 1.0 and i == EV_ARMED for t, i in ev)  # events are logged
        or any(start <= t <= end and i == EV_MOTORS_ON for t, i in ev)
    ):
        return None

    def option(function: int) -> str:
        """The channel option with this function: RCn_OPTION, CHn_OPT up to 3.6."""
        named = (
            k for k, v in log.params.items() if v == function and re.fullmatch(r"RC\d+_OPTION|CH\d+_OPT", k)
        )
        return next(named, "")

    stop = [i for t, i in ev if t <= end and i in (EV_STOPPED, EV_STOP_CLEARED)]
    if stop and stop[-1] == EV_STOPPED:
        return "emergency stop switch", MOTOR_STOP_AUX, option(MOTOR_STOP_AUX)
    lock = option(MOTOR_INTERLOCK_AUX)
    return ("motor interlock", MOTOR_INTERLOCK_AUX, lock) if lock or log.meta.vehicle_kind == "heli" else None


def _kept_down(log: FlightLog, start: float, end: float) -> str:
    """ "; the ..." when the log shows why a copter that armed did not climb: motors held off, or the throttle stick too low."""
    if log.meta.vehicle_kind not in ("copter", "heli") or end - start < ARMING_SETTLE_S:
        return ""
    if (held := held_off(log, start, end)) is not None:
        if held[1] == MOTOR_STOP_AUX:
            return "; the emergency stop switch held the motors off"
        return "; the motor interlock stayed off, so the motors never got a throttle"
    if log.meta.vehicle_kind == "heli":
        return ""
    if any(
        str(r.get("Message") or "").startswith("Takeoff blocked")
        and start <= float(r.get("timestamp") or -1.0) <= end
        for r in log.get("MSG")
    ):
        return ""  # the firmware gave its own reason, and the prearm check tells it
    t = log.times("RCIN")
    at = t[(t >= start) & (t <= end)]
    stick = _stick(log, at, "RCMAP_THROTTLE", 3) if at.size > 1 else None
    if stick is None or not log.mode_mask(at, STICK_CLIMB).all():
        return ""  # by hand (Stabilize, Acro) no one stick position is the takeoff: a light craft tips over below the middle
    share, climbs = stick[0], 0.5 + float(log.params.get("THR_DZ", 100.0)) / 1000.0
    if share.max() > climbs:
        return ""
    return f"; the throttle stick never went past {climbs:.0%}, where a climb begins in this mode (at most {share.max():.0%})"


def flights(log: FlightLog, impact_s: float | None, impact_basis: str | None) -> list[Flight]:
    """One record per armed stretch, in order."""
    baro = log.instances("BARO")
    tb, alt = log.series("BARO", "Alt", baro[0] if baro else None)
    gps = log.instances("GPS")
    tg, (speed, sink, fix) = log.series_many("GPS", ["Spd", "VZ", "Status"], gps[0] if gps else None)
    speed, sink = np.where(fix >= FIX_3D, speed, np.nan), np.where(fix >= FIX_3D, sink, np.nan)
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    lean = np.degrees(np.arccos(np.clip(np.cos(np.radians(roll)) * np.cos(np.radians(pitch)), -1.0, 1.0)))
    if log.params.get("Q_TAILSIT_ENABLE") or log.params.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS:
        lean = np.zeros(ta.size)  # it stands on its tail
    again = flew_again(log, impact_s) if impact_s is not None else None
    hits = _flight_ending_hits(log)
    stood = no_lift_spans(log)
    grounded = {start for start, _ in log.on_the_ground()}
    checked = [
        float(r["timestamp"])
        for r in log.get("ERR")
        if (r.get("Subsys"), r.get("ECode")) == (ERR_CRASH_CHECK, ERR_CRASH_CODE_CRASH) and "timestamp" in r
    ]
    ts, (gps_alt, alt_fix) = log.series_many("GPS", ["Alt", "Status"], gps[0] if gps else None)
    ts, gps_alt = ts[alt_fix >= FIX_3D], gps_alt[alt_fix >= FIX_3D]
    aloft = [t for t, _ in inflight_disarms(log)]  # what the finding on a disarm in flight is about
    out = []
    for start, end in log.armed_intervals():
        up = tb[(tb >= start) & (tb <= end)]
        height = alt[(tb >= start) & (tb <= end)]
        top = log.climb(start, end)
        moved = speed[(tg >= start) & (tg <= end)]
        fast = bool(np.nanmax(moved, initial=0.0) >= NEVER_FLEW_MS)
        seconds = np.arange(start, end, 1.0)
        mask = log.flying_mask(seconds)
        air = seconds[mask] if mask is not None else np.empty(0)
        flew: bool | None = fast or (top or 0.0) >= FLEW_M
        low = False
        if start in grounded:
            flew, top = False, 0.0  # what the barometer drifted meanwhile is no height
        elif (
            log.meta.vehicle_kind in ("copter", "heli", "plane")
            and not flew
            and air.size
            and ta.size
            and (top is not None or log.flight_state_logged)
        ):
            flew = low = True  # it moved, under FLEW_M or at a height nothing tells
        elif top is None and not flew:
            flew = None
        landed = float(air[-1]) + 1.0 if air.size and air[-1] < end - 2.0 else None
        after = alt[(tb > end) & (tb <= end + DROP_S)]
        last = height[up >= end - 0.5]
        off = log.height_at_end(start, end)
        pace = float(np.nanmax(speed[(tg >= end - 0.5) & (tg <= end + 0.3)], initial=0.0))
        # The barometer jumps when the props stop and Plane zeroes it at the disarm, so the GPS decides where it had a fix.
        then = sink[(tg >= end - 0.5) & (tg <= end + DROP_S)]
        fell = not set_down(log, end) and (
            bool(np.nanmax(then) >= STOP_SINK_MS)
            if np.isfinite(then).any()
            else (top is not None and after.size and last.size and last[-1] - np.nanmin(after) >= DROP_M)
        )
        cut = recording_cut(log, end)
        if cut and landed is None:
            landed = stood_at_end(log)
        hit = impact_s is not None and start <= impact_s <= end + DROP_S
        own = next(
            (
                h
                for h in hits
                if start <= h <= end + DROP_S and ((up_again := flew_again(log, h)) is None or up_again > end)
            ),
            None,
        )
        # Where it came to rest after the disarm; one that was armed lying over is a wreck or a craft on the bench.
        rest = (ta > end + 1.0) & (ta <= end + 3.0)
        rest = rest if rest.any() else (ta >= end - 0.5) & (ta <= end + 1.0)
        lay, lay_first = (
            float(np.median(lean[w])) if w.any() else 0.0 for w in (rest, (ta >= start) & (ta <= start + 1.0))
        )
        if landed is not None and air.size and _hard_touchdown(log, landed, start) is None:
            # As the land detector had it down it may have lain on its side, to be set upright before the end (14218_0).
            down = np.abs(ta - float(air[-1])) <= 0.5
            lay = max(lay, float(np.median(lean[down])) if down.any() else 0.0)
        went_over = log.meta.vehicle_kind == "copter" and lay >= FELL_OVER_DEG
        falling = hit and impact_basis in (END_DIVE_LABEL, END_FALL_LABEL)
        bad = True
        if falling:
            ended = "the recording stops in a fast descent" + _where(off)
        elif hit and str(impact_basis).startswith(
            ("firmware ", "ERR ")
        ):  # a crash check without a jolt before it
            ended = f"the crash check disarmed it at {impact_s:.1f} s" + (
                _where(off) if (off or 0.0) >= FLEW_M else ""
            )
        elif hit and impact_basis not in (END_ARMED_LABEL, DISARM_FALL_LABEL):
            ended = _hit(impact_s, up, height, ts, gps_alt, start, went_over)
            if again is not None and again < end:
                ended += f" and took off again at about {again:.0f} s"
        elif own is not None and not hit:
            ended = _hit(own, up, height, ts, gps_alt, start, went_over)
        elif (low or flew is False) and lay_first >= FELL_OVER_DEG:
            ended, bad = f"armed while it lay over (lean {lay_first:.0f} deg)", False
        elif (
            lay >= FELL_OVER_DEG
            and (flew is False or landed is not None or not fell)
            # The recording stops in a roll.
            and not (cut and (pace >= STOP_FROM_MS or (off or 0.0) >= FLEW_M))
        ):
            ended = "tipped over on the ground" if low or flew is False else "came down and lay over"
            ended += f" (lean {lay:.0f} deg)"
        elif flew is False:
            ended, bad = "never left the ground", False
            if (stopped := next((t for t in checked if start <= t <= end + 0.5), None)) is not None:
                ended += f"; the crash check disarmed it at {stopped:.1f} s"
            elif not any(start <= iv.start_s <= end for iv in stood):
                ended += _kept_down(log, start, end)
            if cut:
                ended += "; the recording stops armed" + _throttle_at(log, end)
        elif cut:
            bad = hit or (landed is None and (off or 0.0) >= FLEW_M)
            ended = (
                f"landed at about {landed:.0f} s; the recording stops armed"
                if landed
                else "the recording stops" + _where(off)
            )
        elif (hit_check := next((t for t in checked if start <= t <= end + 0.5), None)) is not None:
            ended = f"the crash check disarmed it at {hit_check:.1f} s"
        elif landed is None and (fell or pace >= STOP_FROM_MS):
            ended = (f"disarmed at {pace:.0f} m/s" if pace >= STOP_FROM_MS else IN_THE_AIR) + _where(off)
        elif low:
            ended, bad = f"stayed below {FLEW_M:g} m and was disarmed", False
            if top is None:
                ended = "disarmed; nothing in the log tells how high it was"
        elif log.flight_state_logged and not air.size and not fast:
            ended, bad = "never left the ground", False
        elif flew is None and not log.flight_state_logged:
            ended, bad = "disarmed; the log does not show whether it flew", False
        elif landed is None and any(abs(t - end) <= 0.5 for t in aloft):
            ended, bad = "disarmed before the land detector saw it land" + _where(off), False
        else:
            ended, bad = "landed" + (f" at about {landed:.0f} s" if landed else "") + " and disarmed", False
        if landed and ended.startswith("landed at") and (hard := _hard_touchdown(log, landed, start)):
            crashed = hard[1] >= STOP_SINK_MS
            bad = bad or crashed
            ended = (
                f"hit the ground at {hard[0]:.0f} s, sinking at {hard[1]:.1f} m/s"
                if crashed
                else f"came down hard at {hard[0]:.0f} s, still sinking at {hard[1]:.1f} m/s, then {ended}"
            )
        out.append(
            Flight(
                armed_s=round(start, 1),
                disarmed_s=round(end, 1),
                in_the_air_s=round(float(air.size), 0) if flew else 0.0,
                max_height_m=None if top is None else round(top, 1),
                ended=ended,
                ended_badly=bad,
            )
        )
    return out
