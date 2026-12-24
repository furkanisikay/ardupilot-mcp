# SPDX-License-Identifier: AGPL-3.0-only
"""Parse a user-exported ArduPilot parameter file.

The DataFlash log already carries a near-complete PARM dump, but it is a snapshot
that a truncated/crashed log can cut short. A separate ``.param`` (Mission
Planner) or ``.params`` (QGroundControl) file is the authoritative complete
config, and lets the user compare "as-flown" against "current". Reading a local
text file keeps the server offline/safe.

Handles both common formats:
  Mission Planner ``.param``:  ``WPNAV_SPEED,500``  (comma or whitespace separated)
  QGroundControl ``.params``:  ``1\t1\tWPNAV_SPEED\t500.000000\t9``  (sysid compid NAME VALUE TYPE)
Lines starting with ``#`` or ``//`` are comments.
"""

from __future__ import annotations

import math
import re


def parse_param_file(path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    # utf-8-sig drops the byte-order mark a Windows editor may save, which would otherwise
    # glue itself to the first parameter's name.
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            parts = re.split(r"[,\s]+", line)
            if len(parts) >= 5 and parts[0].lstrip("-").isdigit() and parts[1].lstrip("-").isdigit():
                # QGC: sysid compid NAME VALUE TYPE
                name, value = parts[2], parts[3]
            elif len(parts) >= 2:
                # Mission Planner: NAME VALUE  (ignore any trailing tokens)
                name, value = parts[0], parts[1]
            else:
                continue
            try:
                v = float(value)
            except ValueError:
                continue
            # A spreadsheet's "NAME;0,15" would otherwise read as a parameter "NAME;0" of 15.
            if math.isfinite(v) and re.fullmatch(r"\w+", name):
                out[name.upper()] = v
    return out
