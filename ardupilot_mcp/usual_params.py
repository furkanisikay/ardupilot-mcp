# SPDX-License-Identifier: AGPL-3.0-only
"""Settings of a craft that few others fly with.

A wrong setting is the cause the checks miss most: each knows the few parameters its rule is about. This looks at all of them the other
way round and names the values that stand out from ``data/usual/params.json.gz``, which ``scripts/gen_usual_params.py`` made from the
logs of several hundred craft (docs/SOURCES.md). A value that stands out is not wrong for that: it is where to look, never a finding.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from functools import lru_cache
from importlib import resources

from .flight_log import FlightLog
from .model import UnusualSetting

# Design choice: a value is close to another within a factor of CLOSE, and unusual when fewer than UNUSUAL_SHARE of the craft of its kind
# have one close by.
CLOSE = 1.25
UNUSUAL_SHARE = 0.05
MAX_LISTED = 15
# Design choice: how far a code, a zero or a value of the other sign lies from the usual ones, where no ratio tells.
FAR = 5.0
# Design choice, from what the logs of flights without a settings fault are full of: wiring, switches, spare sensors, and what the craft
# does after a failsafe or at a fence are set to taste and come after the settings that steer it.
_SET_TO_TASTE = re.compile(
    r"^(RC|SERVO)\d*_|^BATT|^RNGFND[2-9A-Z]_|^FS_|^DISARM|^COMPASS_(?!USE$|ENABLE$|ORIENT$)|^EK\d_(GSF|LOG|OGN)|"
    r"^(INS_POS|FLOW|AUTOTUNE|RTL|FENCE|TUNE|BEACON|VISO|PRX|AVOID|OA|WP|FOLL|PLND|CHUTE|GPS)\d?_"
)


@lru_cache(maxsize=1)
def _usual() -> dict[str, dict[str, list]]:
    data = resources.files(__package__).joinpath("data/usual/params.json.gz").read_bytes()
    return json.loads(gzip.decompress(data))


def is_usual(value: float, ranges: list[list[float]]) -> bool:
    slack = 1e-4 * abs(value)  # parameters are logged as float32
    return any(low - slack <= value <= high + slack for low, high in ranges)


def _distance(value: float, ranges: list[list[float]]) -> float:
    """How many times above or below the nearest usual range a value lies, at most FAR."""
    found = FAR
    for low, high in ranges:
        if low != high and value * high > 0:  # the range of a code is a single value
            near, far = sorted((abs(low), abs(high)))
            found = min(found, max(near / abs(value), abs(value) / far))
    return found


def _most_telling(found: list[UnusualSetting]) -> list[UnusualSetting]:
    """The furthest from the usual first, one of each family (ATC, PSC, WPNAV, ...) before the second of any."""
    seen: Counter[str] = Counter()
    order: list[tuple[bool, int, int, UnusualSetting]] = []
    for s in sorted(found, key=lambda s: (-_distance(s.value, s.usual_ranges), s.name)):
        family = s.name.split("_")[0]
        order.append((bool(_SET_TO_TASTE.search(s.name)), seen[family], len(order), s))
        seen[family] += 1
    return [s for *_, s in sorted(order, key=lambda o: o[:3])][:MAX_LISTED]


def unusual_settings(log: FlightLog) -> list[UnusualSetting]:
    """The parameters with a value few craft of this kind have, the most telling first; one at the default of its firmware is left out."""
    table = _usual().get(log.meta.vehicle_kind or "", {})
    defaults = log.param_defaults()
    found = []
    for name, value in log.params.items():
        if (
            name not in table
            or (name == "Q_FRAME_CLASS" and value == 0)  # a quad, as 1 is: see _frame in thrust_loss.py
            or not math.isfinite(value)
            or math.isclose(value, defaults.get(name, math.nan), rel_tol=1e-6)
        ):
            continue
        common, *ranges = table[name]
        if not is_usual(value, ranges):
            found.append(
                UnusualSetting(
                    name=name, value=float(f"{value:.6g}"), most_common=common, usual_ranges=ranges
                )
            )
    return _most_telling(found)
