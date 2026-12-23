# SPDX-License-Identifier: AGPL-3.0-only
"""One moment of a flight as a table: what was asked, what the craft did, what every output and the battery did.

The question behind every crash is the same: in the seconds before it, did the craft follow what it was told, and if
not, which output was already at its limit? The answer lies in eight or more messages with clocks of their own.
"""

from __future__ import annotations

import numpy as np

from .ardupilot_meta import mode_name, motor_count_for_frame
from .flight_log import FlightLog
from .model import MomentTable

ROWS = 20  # design choice: 20 rows show an 8 s window at 0.4 s, and fit on a page
HOLD_S = 1.0  # design choice: a value logged slower than the rows is repeated for this long, then left empty
GRAVITY = 9.80665

# SRV_Channel::Function (SRV_Channel.h, Copter-4.7.1): the outputs that move or drive the craft.
OUTPUTS: dict[int, str] = {
    4: "aileron",
    19: "elevator",
    21: "rudder",
    24: "flaperon_left",
    25: "flaperon_right",
    31: "rotor_speed",
    **{32 + n: f"motor{n}" for n in range(1, 9)},
    41: "motor_tilt",
    45: "tilt_rear",
    46: "tilt_rear_left",
    47: "tilt_rear_right",
    70: "throttle_out",
    73: "throttle_left",
    74: "throttle_right",
    75: "tilt_left",
    76: "tilt_right",
    77: "elevon_left",
    78: "elevon_right",
    79: "vtail_left",
    80: "vtail_right",
    **{73 + n: f"motor{n}" for n in range(9, 13)},
}


def output_channels(log: FlightLog) -> dict[str, str]:
    """{what an output drives: its RCOU channel}, by SERVOn_FUNCTION (RCn_FUNCTION on old firmware), motors first."""
    found: dict[str, str] = {}
    for n in range(1, 33):
        what = OUTPUTS.get(int(log.param(f"SERVO{n}_FUNCTION", f"RC{n}_FUNCTION") or 0))
        if what:
            found[what if what not in found else f"{what}_c{n}"] = f"C{n}"
    if not any(w.startswith("motor") for w in found) and log.meta.vehicle_kind == "copter":
        # Copter before 3.5 has no function for a motor: output n drives motor n.
        found |= {f"motor{n}": f"C{n}" for n in range(1, (motor_count_for_frame(log.frame()[0]) or 0) + 1)}
    return dict(sorted(found.items(), key=lambda kv: (not kv[0].startswith("motor"), int(kv[1][1:]))))


def motor_places(log: FlightLog) -> dict[str, str]:
    """Where each lift motor sits ("front left"), for the frames whose geometry is known."""
    from .checks.thrust_loss import frame_geometry

    # AP_MotorsMatrix::add_motor: the pitch factor is positive in front, the roll factor on the left.
    return {
        f"motor{n}": " ".join(
            word
            for word, off in (
                ("front" if pitch > 0 else "rear", abs(pitch) > 0.1),
                ("left" if roll > 0 else "right", abs(roll) > 0.1),
            )
            if off
        )
        for n, (roll, pitch) in enumerate(frame_geometry(log) or (), 1)
    }


def moment(log: FlightLog, time_s: float, before_s: float, after_s: float) -> MomentTable:
    """The table of [time_s - before_s, time_s + after_s]."""
    edges = np.linspace(time_s - before_s, time_s + after_s, ROWS + 1)
    first: dict[str, int] = {
        m: log.instances(m)[0]
        for m in ("BARO", "GPS", "BAT", "CURR", "ARSP", "IMU")
        if log.instance_field(m) is not None
    }
    columns: dict[str, list[float | str | None]] = {"t_s": [round(float(t), 2) for t in edges[:-1]]}
    sources: dict[str, str] = {}

    def add(
        name: str, choices: list[tuple[str, str]], unit: str, digits: int = 1, scale: float = 1.0
    ) -> None:
        for mtype, field in choices:
            t, v = log.series(mtype, field, first.get(mtype))
            cells = _cells(t, v * scale, edges)
            if any(c is not None for c in cells):
                columns[name] = [None if c is None else round(c, digits) for c in cells]
                sources[name] = f"{mtype}.{field}{f' ({unit})' if unit else ''}"
                return

    modes = [
        (float(r["timestamp"]), r.get("ModeNum", r.get("Mode"))) for r in log.get("MODE") if "timestamp" in r
    ]
    if modes:
        now = [next((m for t, m in reversed(modes) if t < end), None) for end in edges[1:]]
        columns["mode"] = [
            None if m is None else mode_name(m if isinstance(m, str) else int(m), log.meta.vehicle_kind)
            for m in now
        ]
        sources["mode"] = "MODE"
    add("baro_alt", [("BARO", "Alt")], "m")
    add("ekf_alt", [("CTUN", "Alt"), ("QTUN", "Alt"), ("POS", "RelHomeAlt")], "m")
    add("asked_alt", [("CTUN", "DAlt"), ("QTUN", "DAlt"), ("TECS", "hdem")], "m")
    add("sink", [("GPS", "VZ")], "m/s, down positive")
    add("ground_speed", [("GPS", "Spd")], "m/s")
    add("airspeed", [("ARSP", "Airspeed"), ("CTUN", "As")], "m/s")
    for axis in ("Roll", "Pitch", "Yaw"):
        add(f"asked_{axis.lower()}", [("ATT", f"Des{axis}")], "deg", 0)
        add(axis.lower(), [("ATT", axis)], "deg", 0)
    for axis, default in (("roll", 1), ("pitch", 2), ("throttle", 3), ("yaw", 4)):
        stick = int(log.params.get(f"RCMAP_{axis.upper()}", default))
        add(f"stick_{axis}", [("RCIN", f"C{stick}")], "us", 0)
    add("throttle", [("CTUN", "ThO"), ("QTUN", "ThO")], "as logged", 2)
    places = motor_places(log)
    for what, channel in output_channels(log).items():
        add(what, [("RCOU", channel)], f"us, {places[what]}" if places.get(what) else "us", 0)
    add("volts", [("BAT", "Volt"), ("CURR", "Volt")], "V", 2)
    add("amps", [("BAT", "Curr"), ("CURR", "Curr")], "A")
    t, axes = log.series_many("IMU", ["AccX", "AccY", "AccZ"], first.get("IMU"))
    if t.size:
        off = np.abs(np.linalg.norm(axes, axis=0) - GRAVITY)
        cells = _cells(t, off, edges, peak=True)
        if any(c is not None for c in cells):
            columns["shake"] = [None if c is None else round(c, 1) for c in cells]
            sources["shake"] = "IMU: largest distance of the acceleration from 1 g in the row (m/s^2)"
    names = list(columns)
    return MomentTable(
        path=log.path,
        time_s=round(time_s, 2),
        columns=names,
        rows=[[columns[n][i] for n in names] for i in range(ROWS)],
        sources=sources,
    )


def _cells(t: np.ndarray, v: np.ndarray, edges: np.ndarray, peak: bool = False) -> list[float | None]:
    """One value per row: the median (or the peak) of the samples in it, else the last one if HOLD_S old at most."""
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    at = np.searchsorted(t, edges)
    out: list[float | None] = []
    for i, (a, b) in enumerate(zip(at[:-1], at[1:], strict=True)):
        if b > a:
            out.append(float(np.max(v[a:b]) if peak else np.median(v[a:b])))
        else:
            out.append(float(v[a - 1]) if not peak and a and edges[i] - t[a - 1] <= HOLD_S else None)
    return out
