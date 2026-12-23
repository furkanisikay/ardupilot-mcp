# SPDX-License-Identifier: AGPL-3.0-only
"""How each armed stretch of a log went: how long, how high and how it ended."""

from __future__ import annotations

import numpy as np

from .checks.attitude import TAILSITTER_FRAME_CLASS
from .flight_log import FlightLog
from .model import Flight
from .timeline import (
    END_ARMED_LABEL,
    END_DIVE_LABEL,
    END_FALL_LABEL,
    FELL_OVER_DEG,
    FIX_3D,
    STOP_FROM_MS,
    STOP_SINK_MS,
    flew_again,
)

# Design choices (docs/SOURCES.md): the craft flew when it rose FLEW_M or, for one that takes off rolling, moved at FLEW_MS;
# a disarm came in the air when it then fell another DROP_M within DROP_S or was sinking at STOP_SINK_MS.
FLEW_M, FLEW_MS = 1.5, 5.0
DROP_M, DROP_S = 2.0, 5.0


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
    end_of_log = log.meta.duration_s
    again = flew_again(log, impact_s) if impact_s is not None else None
    out = []
    for start, end in log.armed_intervals():
        up = tb[(tb >= start) & (tb <= end)]
        height = alt[(tb >= start) & (tb <= end)]
        ground = float(np.median(height[up <= start + 1.0])) if (up <= start + 1.0).any() else None
        top = float(np.nanmax(height)) - ground if ground is not None else None
        moved = speed[(tg >= start) & (tg <= end)]
        fast = bool(np.nanmax(moved, initial=0.0) >= FLEW_MS)
        flew = None if top is None and not moved.size else bool((top or 0.0) >= FLEW_M or fast)
        seconds = np.arange(start, end, 1.0)
        mask = log.flying_mask(seconds)
        air = seconds[mask] if mask is not None and flew is not False else np.empty(0)
        landed = float(air[-1]) + 1.0 if air.size and air[-1] < end - 2.0 else None
        after = alt[(tb > end) & (tb <= end + DROP_S)]
        last = height[up >= end - 0.5]
        where = f"{last[-1] - ground:.0f} m above where it armed" if last.size and ground is not None else ""
        pace = float(np.nanmax(speed[(tg >= end - 0.5) & (tg <= end + 0.3)], initial=0.0))
        # The barometer jumps when the props stop and Plane zeroes it at the disarm, so the GPS decides where it had a fix.
        then = sink[(tg >= end - 0.5) & (tg <= end + DROP_S)]
        fell = (
            bool(np.nanmax(then) >= STOP_SINK_MS)
            if np.isfinite(then).any()
            else (after.size and last.size and last[-1] - np.nanmin(after) >= DROP_M)
        )
        cut = end_of_log is not None and end >= end_of_log - 0.5
        hit = impact_s is not None and start <= impact_s <= end + DROP_S
        # At the disarm and just after; one that was armed lying over is a wreck or a craft on the bench.
        lay, lay_first = (
            float(np.median(lean[w])) if w.any() else 0.0
            for w in ((ta >= end - 0.5) & (ta <= end + 1.0), (ta >= start) & (ta <= start + 1.0))
        )
        falling = hit and impact_basis in (END_DIVE_LABEL, END_FALL_LABEL)
        bad = True
        if falling:
            ended = "the recording stops in a fast descent" + (f", {where}" if where else "")
        elif hit and impact_basis != END_ARMED_LABEL:
            ended = f"hit the ground at {impact_s:.1f} s"
            if again is not None and again < end:
                ended += f" and took off again at about {again:.0f} s"
        elif flew is False and lay_first >= FELL_OVER_DEG:
            ended, bad = f"armed while it lay over (lean {lay_first:.0f} deg)", False
        elif lay >= FELL_OVER_DEG and (flew is False or landed is not None or not fell):
            ended = "tipped over on the ground" if flew is False else "came down and lay over"
            ended += f" (lean {lay:.0f} deg)"
        elif flew is False:
            ended, bad = "never left the ground", False
        elif cut:
            bad = hit
            ended = "the recording stops" + (f", {where}" if where else "")
        elif landed is None and (fell or pace >= STOP_FROM_MS):
            how = f"at {pace:.0f} m/s" if pace >= STOP_FROM_MS else "in the air and fell"
            ended = f"disarmed {how}" + (f", {where}" if where else "")
        else:
            ended, bad = "landed" + (f" at about {landed:.0f} s" if landed else "") + " and disarmed", False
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
