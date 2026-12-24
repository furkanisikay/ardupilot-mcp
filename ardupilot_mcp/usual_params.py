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
from functools import lru_cache
from importlib import resources

from .flight_log import FlightLog
from .model import UnusualSetting

# Design choice: a value is close to another within a factor of CLOSE, and unusual when fewer than UNUSUAL_SHARE of the craft of its kind
# have one close by.
CLOSE = 1.25
UNUSUAL_SHARE = 0.03


@lru_cache(maxsize=1)
def _usual() -> dict[str, dict[str, list]]:
    data = resources.files(__package__).joinpath("data/usual/params.json.gz").read_bytes()
    return json.loads(gzip.decompress(data))


def is_usual(value: float, ranges: list[list[float]]) -> bool:
    slack = 1e-4 * abs(value)  # parameters are logged as float32
    return any(low - slack <= value <= high + slack for low, high in ranges)


def unusual_settings(log: FlightLog) -> list[UnusualSetting]:
    """The parameters with a value few craft of this kind have, by name; one at the default of its firmware is left out."""
    table = _usual().get(log.meta.vehicle_kind or "", {})
    defaults = log.param_defaults()
    found = []
    for name, value in sorted(log.params.items()):
        if (
            name not in table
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
    return found
