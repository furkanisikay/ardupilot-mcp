# SPDX-License-Identifier: AGPL-3.0-only
"""One moment of a flight as a table: what was asked, what the craft did, what every output and the battery did.

The question behind every crash is the same: in the seconds before it, did the craft follow what it was told, and if
not, which output was already at its limit? The answer lies in eight or more messages with clocks of their own.
"""

from __future__ import annotations

import re

import numpy as np

from .ardupilot_meta import mode_name, motor_count_for_frame
from .flight_log import FlightLog
from .model import MomentTable

ROWS = 20  # design choice: 20 rows show an 8 s window at 0.4 s, and fit on a page
HOLD_S = 1.0  # design choice: a value logged slower than the rows is repeated for this long, then left empty
GRAVITY = 9.80665

# {column: modes that set no such target}: what is logged there is left from the mode before. Plane's MANUAL copies the attitude
# into it on current firmware and left the old one in it before (mode_manual.cpp); QSTABILIZE and QACRO run no height controller.
# Copter logs 0 where a mode has no height target (Log_Write_Control_Tuning), which needs no entry.
NO_TARGET: dict[str, set[int]] = {
    "asked_roll": {0}, "asked_pitch": {0}, "asked_alt": {0}, "vtol_asked_alt": {17, 23},
}  # fmt: skip

# SRV_Channel::Function (SRV_Channel.h, Copter-4.7.1): the outputs that move or drive the craft.
OUTPUTS: dict[int, str] = {
    4: "aileron",
    19: "elevator",
    21: "rudder",
    24: "flaperon_left",
    25: "flaperon_right",
    26: "ground_steering",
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
    from .checks.thrust_loss import _frame

    found: dict[str, str] = {}
    for n in range(1, 33):
        what = OUTPUTS.get(int(log.param(f"SERVO{n}_FUNCTION", f"RC{n}_FUNCTION") or 0))
        if what:
            found[what if what not in found else f"{what}_c{n}"] = f"C{n}"
    # A quad with outputs 5 to 8 still set to motors 5 to 8 (132001_0) drives nothing there. Tri and vane frames number otherwise.
    count = motor_count_for_frame(_frame(log)[0]) or 0
    if count >= 4 and "motor1" in found:
        found = {
            w: c for w, c in found.items() if not (m := re.match(r"motor(\d+)", w)) or int(m[1]) <= count
        }
    if log.meta.vehicle_kind == "heli" and log.frame()[0] in (None, 6):
        # AP_MotorsHeli_Single: k_motor1 to 3 (and 5) tilt the swashplate, k_motor4 is the tail.
        servo = {
            "motor1": "swash1",
            "motor2": "swash2",
            "motor3": "swash3",
            "motor5": "swash4",
            "motor4": "tail",
        }
        found = {servo.get(w, w): c for w, c in found.items()}
    if "motor7" in found and _frame(log)[0] == 7:
        found["tail_servo"] = found.pop("motor7")  # AP_MotorsTri: AP_MOTORS_CH_TRI_YAW is k_motor7
    if log.meta.vehicle_kind == "plane" and "SERVO1_FUNCTION" not in log.params:
        # Plane before 3.8 drives the surfaces on the stick channels, without a function parameter.
        mixed = log.params.get("ELEVON_MIXING") or log.params.get("ELEVON_OUTPUT")
        tail = log.params.get("VTAIL_OUTPUT")
        old = {
            "ROLL": "elevon_1" if mixed else "aileron",
            "PITCH": "elevon_2" if mixed else "vtail_1" if tail else "elevator",
            "THROTTLE": "throttle_out",
            "YAW": "vtail_2" if tail else "rudder",
        }
        for n, (axis, what) in enumerate(old.items(), 1):
            found.setdefault(what, f"C{int(log.params.get(f'RCMAP_{axis}', n))}")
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
    end = log.meta.duration_s
    # No row after the last record: a held value or the mode there would look like flight.
    stop = time_s + after_s if end is None else min(time_s + after_s, end + 0.001)
    edges = np.linspace(time_s - before_s, stop, ROWS + 1)
    first: dict[str, int] = {
        m: log.instances(m)[0] for m in ("BARO", "GPS", "ARSP", "IMU") if log.instance_field(m) is not None
    }
    columns: dict[str, list[float | str | None]] = {"t_s": [round(float(t), 2) for t in edges[:-1]]}
    sources: dict[str, str] = {}

    modes = [
        (float(r["timestamp"]), r.get("ModeNum", r.get("Mode"))) for r in log.get("MODE") if "timestamp" in r
    ]
    now = [next((m for t, m in reversed(modes) if t < end), None) for end in edges[1:]]
    kind = log.meta.vehicle_kind or ""

    def add(
        name: str,
        choices: list[tuple[str, str]],
        unit: str,
        digits: int = 1,
        angle: bool = False,
        unset: bool = False,
        inst: int | None = None,
    ) -> None:
        for mtype, field in choices:
            t, v = log.series(mtype, field, first.get(mtype) if inst is None else inst)
            in_use = False
            if mtype == "GPS" and "U" in log.fields("GPS"):
                t_used, (v_used, used) = log.series_many("GPS", [field, "U"])
                flown = (used == 1) & (t_used >= edges[0] - HOLD_S) & (t_used < edges[-1])
                if flown.any():  # the receiver the autopilot flew on, not the first one
                    t, v, in_use = t_used[flown], v_used[flown], True
            if unset:  # the firmware writes 0 where the mode asks for nothing
                v = np.where(v == 0, np.nan, v)
            cells = [None if c is None or np.isnan(c) else c for c in _cells(t, v, edges, angle=angle)]
            if angle and field.endswith("Yaw"):
                cells = [None if c is None else c % 360 for c in cells]
            none_in = NO_TARGET.get(name, set()) if kind == "plane" else set()
            blank = [c is not None and m in none_in for c, m in zip(cells, now, strict=True)]
            cells = [None if b else c for c, b in zip(cells, blank, strict=True)]
            if any(c is not None for c in cells):
                columns[name] = [None if c is None else round(c, digits) for c in cells]
                sources[name] = f"{mtype}.{field}{f' ({unit})' if unit else ''}"
                if any(blank):
                    of = sorted(
                        {
                            mode_name(int(m), kind)
                            for m, b in zip(now, blank, strict=True)
                            if b and m is not None
                        }
                    )
                    sources[name] += f", empty in {' and '.join(of)}: that mode sets no such target"
                near = t[(t >= edges[0] - HOLD_S) & (t < edges[-1])]
                if near.size > 1 and (step := float(np.median(np.diff(near)))) > max(
                    0.5, 1.5 * (edges[1] - edges[0])
                ):
                    sources[name] += (
                        f", logged every {step:.1f} s and repeated in between: up to that much older than its row"
                    )
                if mtype == "GPS" and len(log.instances("GPS")) > 1:
                    sources[name] += ", receiver in use" if in_use else f", receiver {first['GPS'] + 1}"
                return

    if modes:
        columns["mode"] = [
            None if m is None else mode_name(m if isinstance(m, str) else int(m), log.meta.vehicle_kind)
            for m in now
        ]
        sources["mode"] = "MODE"
    add("baro_alt", [("BARO", "Alt")], "m")
    add("ekf_alt", [("CTUN", "Alt"), ("POS", "RelHomeAlt")], "m")
    add("asked_alt", [("CTUN", "DAlt"), ("TECS", "hdem")], "m", unset=True)
    # The VTOL controllers' own heights, from the EKF origin, not from home: 13 m apart in 107073_0.
    add("vtol_alt", [("QTUN", "Alt")], "m above the EKF origin")
    add("vtol_asked_alt", [("QTUN", "DAlt")], "m above the EKF origin", unset=True)
    add("sink", [("GPS", "VZ")], "m/s, down positive")
    add("ground_speed", [("GPS", "Spd")], "m/s")
    # A sensor the autopilot does not fly on (ARSPD_USE 0) can read anything: 2-7 m/s at 18-26 m/s over the ground in 109568_0.
    unused = log.params.get("ARSPD_USE") == 0 and log.has("ARSP")
    speeds = [("ARSP", "Airspeed"), ("CTUN", "As")]
    add("airspeed", speeds[::-1] if unused else speeds, "m/s")
    if unused and "airspeed" in sources:
        sources["airspeed"] += (
            ", from a sensor the autopilot does not use (ARSPD_USE 0)"
            if sources["airspeed"].startswith("ARSP")
            else ", the autopilot's estimate: ARSPD_USE is 0, so it does not use the sensor"
        )
    for axis in ("Roll", "Pitch", "Yaw"):
        # Log.cpp of ArduPlane: "Plane does not have the concept of navyaw. This is a placeholder."
        none = axis == "Yaw" and log.meta.vehicle_kind in ("plane", "rover")
        add(f"asked_{axis.lower()}", [("ATT", f"Des{axis}")], "deg", 0, angle=True, unset=none)
        add(axis.lower(), [("ATT", axis)], "deg", 0, angle=True)
    for name in ("asked_roll", "asked_pitch"):
        if kind == "plane" and 2 in now and name in sources:
            sources[name] += (
                ", 0 in STABILIZE whatever the pilot does: the stick is added to the surfaces"  # mode_stabilize.cpp
            )
    firmware = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    if "asked_yaw" in sources and firmware and (int(firmware[1]), int(firmware[2])) >= (3, 6):
        # AC_AttitudeControl::thrust_heading_rotation_angles limits the yaw error by moving the target.
        sources["asked_yaw"] += (
            ", kept near yaw by the firmware: when the craft cannot turn, or turns by itself, this goes along"
        )
    if any(isinstance(a, float) and a < 0 for a in columns.get("asked_alt", [])) and kind == "plane":
        sources["asked_alt"] += (
            ", which runs on below the ground in a landing flare, after the touchdown too"  # AP_TECS::_update_height_demand
        )
    for axis, default in (("roll", 1), ("pitch", 2), ("throttle", 3), ("yaw", 4)):
        stick = int(log.params.get(f"RCMAP_{axis.upper()}", default))
        add(f"stick_{axis}", [("RCIN", f"C{stick}")], "us", 0)
    unit = {"plane": "forward motor, percent", "heli": "collective, 0 to 1"}.get(
        log.meta.vehicle_kind or "", "0 to 1"
    )
    add("throttle", [("CTUN", "ThO")], unit, 2)
    add("vtol_throttle", [("QTUN", "ThO")], "lift motors, 0 to 1", 2)
    places = motor_places(log)
    for what, channel in output_channels(log).items():
        add(what, [("RCOU", channel)], f"us, {places[what]}" if places.get(what) else "us", 0)
    pack = "BAT" if log.has("BAT") else "CURR"
    for i, inst in enumerate(log.instances(pack)):
        add(f"volts{i + 1 if i else ''}", [(pack, "Volt")], f"V, battery {inst + 1}", 2, inst=inst)
        add(f"amps{i + 1 if i else ''}", [(pack, "Curr")], f"A, battery {inst + 1}", inst=inst)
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


def _cells(
    t: np.ndarray, v: np.ndarray, edges: np.ndarray, peak: bool = False, angle: bool = False
) -> list[float | None]:
    """One value per row: the median (or the peak) of the samples in it, else the last one if HOLD_S old at most."""
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    at = np.searchsorted(t, edges)
    out: list[float | None] = []
    for i, (a, b) in enumerate(zip(at[:-1], at[1:], strict=True)):
        if b > a:
            # 359 and 1 deg are 2 apart: their plain median, 180, points the other way.
            row = np.unwrap(v[a:b], period=360.0) if angle else v[a:b]
            mid = float(np.max(row) if peak else np.median(row))
            out.append((mid + 180.0) % 360.0 - 180.0 if angle else mid)
        else:
            out.append(float(v[a - 1]) if not peak and a and edges[i] - t[a - 1] <= HOLD_S else None)
    return out
