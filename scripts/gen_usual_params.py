# SPDX-License-Identifier: AGPL-3.0-only
"""Generate the bundled table of the values other craft fly each parameter with.

Reads the parameters of many logs (``<craft>_<n>.bin``: the logs of one craft count once) and writes
``ardupilot_mcp/data/usual/params.json.gz``: vehicle kind -> parameter -> [most common value, [low, high], ...], the ranges in which at
least UNUSUAL_SHARE of the craft have a value close by. No single log can be told from it.

    python scripts/gen_usual_params.py LOG_FOLDER [LOG_FOLDER ...]
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ardupilot_mcp import param_meta  # noqa: E402
from ardupilot_mcp.usual_params import CLOSE, UNUSUAL_SHARE, is_usual  # noqa: E402

OUT = ROOT / "ardupilot_mcp/data/usual/params.json.gz"
MIN_CRAFT = 30  # fewer craft than this say little about what is usual
MAX_SCATTER = (
    0.2  # a parameter on which more craft than this are unusual has no usual value (offsets, addresses)
)
# Identities, counters, calibrations, telemetry, payload: they differ from craft to craft or do not change how one flies.
NOT_FLOWN = re.compile(
    r"_ID\d?$|DEV_?ID|^STAT_|SYSID|^SERIAL|^SR\d|^MAV\d?_|^NTF_|^LOG_|_POS\d?_[XYZ]$|_TOTAL$|^CAM|^MNT|^OSD|^ADSB|^AVD_|TCAL|^RSSI|"
    r"^BRD_|^(RC|SERVO)\d+_(MIN|MAX|TRIM)|^RC\d+_REV|^VTX|^LGR|^SCR_|^NET_|^CAN_|^RALLY|^GPS_CAN|_NODEID|^TELEM|^RELAY|^RPM|^MSP|"
    r"^FRSKY|^BTN|^EFI|^ESC_|^GRIP|^SPRAY|^FLTMODE|^MODE\d|^BARO\d?_|^GND_|_DEC$|_NUM_RESETS|^SIMPLE|^SUPER|^CC_|^AIS|^WINCH|^GEN|"
    r"^COMPASS_(OFS|DIA|ODI|MOT|SCALE)|^SERVO_(BLH|FTW)_(?!POLES)|^SERVO_(DSHOT|VOLZ|SBUS|ROB)|^INS_(TEMP|LOG)|^INS_(ACC|GYR)\d?(OFFS|SCAL|_CAL)"
)


def read(path: str) -> tuple[str, str | None, dict[str, float]]:
    from ardupilot_mcp.parser import parse_bin

    craft = Path(path).stem.rpartition("_")[0] or Path(path).stem
    try:
        log = parse_bin(path)
    except Exception as e:  # one unreadable log must not end the run
        print(f"{path}: {e}", file=sys.stderr)
        return craft, None, {}
    return (
        craft,
        log.meta.vehicle_kind,
        {k: float(v) for k, v in log.params.items() if not NOT_FLOWN.search(k)},
    )


def codes(kind: str) -> set[str]:
    """Parameters documented as a list of codes or a bitmask, without a range: 8 is no more like 7 than like 1."""
    vehicle = param_meta.VERSIONED_VEHICLE.get(kind, "")
    found: set[str] = set()
    for version in param_meta.bundled().get(vehicle, []):
        for name, doc in param_meta._load(vehicle, version).items():
            if ("v" in doc or "b" in doc) and "r" not in doc:
                found.add(name)
    return found


def usual_ranges(values: dict[str, set[float]], close: float = CLOSE) -> list[list[float]]:
    """Ranges [low, high] of the values that lie close to one of at least UNUSUAL_SHARE of the craft."""
    need = UNUSUAL_SHARE * len(values)
    out = [[0.0, 0.0]] if sum(0.0 in v for v in values.values()) >= need else []
    for sign in (-1.0, 1.0):
        edges: list[tuple[float, int]] = []
        for v in values.values():
            own: list[list[float]] = []
            for x in sorted(x * sign for x in v if x * sign > 0):
                if own and x / close <= own[-1][1]:
                    own[-1][1] = x * close  # a craft with two values close by counts once
                else:
                    own.append([x / close, x * close])
            edges += [edge for low, high in own for edge in ((low, 0), (high, 1))]
        depth, start = 0, 0.0
        for at, closes in sorted(edges):  # at the same value one opens before another closes
            before, depth = depth, depth + (-1 if closes else 1)
            if before < need <= depth:
                start = at
            elif depth < need <= before:
                out.append(sorted(float(f"{x * sign:.5g}") for x in (start, at)))
    return out


def table(logs: list[tuple[str, str | None, dict[str, float]]]) -> dict[str, dict[str, list]]:
    seen: dict[str, dict[str, dict[str, set[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(set))
    )
    for craft, kind, params in logs:
        for name, value in params.items():
            if kind:
                seen[kind][name][craft].add(value)
    out: dict[str, dict[str, list]] = {}
    for kind, names in sorted(seen.items()):
        coded = codes(kind)
        for name, values in sorted(names.items()):
            if len(values) < MIN_CRAFT:
                continue
            ranges = usual_ranges(values, 1.0 if name in coded else CLOSE)
            odd = sum(any(not is_usual(x, ranges) for x in v) for v in values.values())
            if odd <= MAX_SCATTER * len(values):
                common = Counter(float(f"{x:.4g}") for v in values.values() for x in v).most_common(1)[0][0]
                out.setdefault(kind, {})[name] = [common, *ranges]
    return out


def main() -> None:
    paths = sorted({p.name: str(p) for folder in sys.argv[1:] for p in Path(folder).glob("*.bin")}.values())
    with Pool(3) as pool:
        logs = pool.map(read, paths, chunksize=4)
    data = table(logs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"), sort_keys=True)
    OUT.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(len(paths), {k: len(v) for k, v in data.items()}, OUT.stat().st_size)


if __name__ == "__main__":
    main()
