# SPDX-License-Identifier: AGPL-3.0-only
"""Infer the aircraft's physical / architecture profile from a log.

Gives the LLM concrete configuration to reason about — and to combine with
real-world dimensions the user supplies (weight, prop diameter, motor KV). The
headline physical insight is the **power margin**: how much throttle headroom
there is above hover, which is what underpowered/overweight crashes come down to.
"""

from __future__ import annotations

import math

import numpy as np

from . import ardupilot_docs as docs
from . import ardupilot_meta as meta
from .flight_log import FlightLog
from .model import VehicleProfile
from .snapshot import motor_places, output_channels
from .usual_params import unusual_settings

PLAUSIBLE_MIN_V = 4.0
PLAUSIBLE_MAX_V = 70.0
# Multirotor hover-throttle interpretation (fraction 0..1).
HOVER_UNDERPOWERED = 0.62  # >= this: little headroom for climb/wind/maneuver
HOVER_OVERPOWERED = 0.30  # <= this: very overpowered


# MOT_THST_HOVER as the firmware ships it (AP_MOTORS_THST_HOVER_DEFAULT, AP_MotorsMulticopter.h): exactly this was never learned.
THST_HOVER_DEFAULT = 0.35
# BATT_CAPACITY as the firmware ships it (AP_BATT_MONITOR_BATTERY_CAPACITY, AP_BattMonitor_Params.cpp).
BATT_CAPACITY_DEFAULT = 3300.0
# Design choice: a motor at its maximum for this share of the flight has no headroom left, whatever the average of them all says. Of the
# 198 forum copters that hover at 30-62% 25 reach it; 14 are labelled with thrust, power or a twisted frame, none as healthy.
NO_HEADROOM_SHARE = 0.1


def _battery_source(log: FlightLog) -> str | None:
    for name in ("BAT", "CURR"):
        if log.has(name):
            return name
    return None


def _max_voltage(log: FlightLog) -> float | None:
    src = _battery_source(log)
    if not src:
        return None
    # The main pack (first battery monitor): a second pack must not set the cell count.
    _, v = log.series(src, "Volt", log.instances(src)[0])
    if v.size == 0:
        return None
    mx = float(np.max(v))
    return mx if PLAUSIBLE_MIN_V <= mx <= PLAUSIBLE_MAX_V else None


def _lowest_in_flight(log: FlightLog) -> float | None:
    source = _battery_source(log)
    if source is None:
        return None
    t, volts = log.series(source, "Volt", min(log.instances(source), default=None))
    flying = log.flying_mask(t) if t.size else None
    if flying is None:
        return None
    volts = volts[flying & (volts > PLAUSIBLE_MIN_V) & (volts < PLAUSIBLE_MAX_V)]
    return float(volts.min()) if volts.size else None


def _hover_throttle(log: FlightLog) -> tuple[float | None, bool]:
    """(hover throttle 0..1, estimated?). Prefers the learned MOT_THST_HOVER."""
    # Only a multirotor hovers on its throttle: a helicopter's output is collective pitch, a submarine's 0.5 is standing
    # still, and a plane's cruise throttle is no hover throttle.
    if log.meta.vehicle_kind not in ("copter", None):
        return None, False
    h = log.params.get("MOT_THST_HOVER")
    # AP_MOTORS_THST_HOVER_MIN (AP_MotorsMulticopter.h): the firmware uses no less, a lower value was typed in.
    if h is not None and 0.125 <= float(h) <= 1.0 and not math.isclose(h, THST_HOVER_DEFAULT, rel_tol=1e-6):
        return float(h), False
    # Fallback: median throttle-out while clearly flying (rough).
    if log.has("CTUN"):
        t, tho = log.series("CTUN", "ThO")
        if tho.size:
            up = log.flying_mask(t)
            flying = tho[(tho > 0.1) & (tho < 0.95) & (True if up is None else up)]
            if flying.size > 20:
                return float(np.median(flying)), True
    return None, False


def build_profile(log: FlightLog) -> VehicleProfile:
    params = log.params
    kind = log.meta.vehicle_kind
    from .checks.thrust_loss import _frame

    fc, ft = _frame(log)  # a QuadPlane's is in Q_FRAME_CLASS

    max_v = _max_voltage(log)
    cells = meta.estimate_cells(max_v, params)
    capacity = params.get("BATT_CAPACITY")
    from .checks.attitude import no_lift_spans
    from .checks.motors import HOVER_TWO_NUMBERS, hover_thrust, measured_hover, yaw_output
    from .checks.power import PER_CELL_CRIT_V
    from .setup_lines import motor_at_maximum
    from .timeline import build_timeline

    outputs = hover_thrust(log)
    measured = outputs or measured_hover(log)
    hover, guessed = (measured[0], False) if measured else _hover_throttle(log)
    # It did not even lift off at full throttle, so a hover throttle learned or typed in before says nothing about it now.
    stuck = measured is None and bool(no_lift_spans(log))
    if (
        stuck or guessed
    ):  # a median throttle without a level hover says nothing of the weight (0.10 to 0.69 on 19 forum logs)
        hover = None
    power_margin = (1.0 - hover) * 100.0 if hover is not None else None
    t2w = (1.0 / hover) if (hover and hover > 0) else None
    if (
        kind == "rover"
    ):  # its FRAME_CLASS counts vehicles, not motors, and its FRAME_TYPE the wheels of an omni rover
        motor_count, fcn, ftn = None, meta.ROVER_FRAME_CLASSES.get(int(fc or 0)), None
    else:
        motor_count, fcn = meta.motor_count_for_frame(fc), meta.frame_class_name(fc)
        # A helicopter and a tricopter have no X or plus layout.
        ftn = meta.frame_type_name(ft) if motor_count and motor_count > 3 else None
    yaw = yaw_output(log)
    nominal_v = cells * 3.7 if cells else None
    places = motor_places(log)
    lowest = _lowest_in_flight(log)
    empty = bool(cells and lowest is not None and lowest / cells < PER_CELL_CRIT_V)

    assessment: list[str] = []
    notes: list[str] = []

    if fcn:
        desc = fcn + (f" ({ftn})" if ftn else "")
        if motor_count:
            desc += f", {motor_count} motors"
        assessment.append(f"Airframe: {desc}.")
    if cells:
        monitors = log.instances(_battery_source(log) or "BAT")
        which = f"Battery {monitors[0] + 1} of {len(monitors)}: " if len(monitors) > 1 else ""
        bat = f"{which}{cells}S battery (~{nominal_v:.1f} V nominal, peak {max_v:.1f} V)"
        if capacity:
            bat += f", {float(capacity):.0f} mAh"
            if float(capacity) == BATT_CAPACITY_DEFAULT:
                bat += " in BATT_CAPACITY, the firmware's default: the pack's real capacity may never have been entered"
        assessment.append(bat + ".")

    if hover is not None and kind == "copter":
        pct = hover * 100.0
        of = "of its thrust" if outputs else "throttle"
        asked = measured_hover(log) if outputs else None
        src = (
            " (measured in level hover: the motor outputs, RCOU, through the firmware's thrust curve"
            + (
                f"; CTUN.ThO, what is asked for before the firmware corrects for battery voltage and air density, is {asked[0] * 100:.0f}%)"
                if asked and hover >= HOVER_TWO_NUMBERS * asked[0]
                else ")"
            )
            if outputs
            else " (measured in level hover: CTUN.ThO, the throttle asked for)"
            if measured
            else " (MOT_THST_HOVER as stored, a throttle asked for; this log has no steady level hover above 1.5 m to check it)"
        )
        most = motor_at_maximum(log, build_timeline(log, []).impact_s)  # the wreck's outputs say nothing
        pinned = most is not None and most[0] >= NO_HEADROOM_SHARE
        if hover >= HOVER_UNDERPOWERED:
            assessment.append(
                f"Underpowered/heavy: hovers at {pct:.0f}% {of}{src} — only {power_margin:.0f}% "
                f"headroom for climb, wind and maneuvers (rough thrust-to-weight ~{t2w:.1f}). Low "
                "headroom means the craft can run out of authority and lose attitude in a gust or hard turn."
            )
        elif hover <= HOVER_OVERPOWERED and not pinned:
            assessment.append(
                f"Very overpowered: hovers at only {pct:.0f}% {of}{src} (rough thrust-to-weight "
                f"~{t2w:.1f}); plenty of authority but watch for twitchy/over-tuned response."
            )
        else:
            head = (
                "Power margin on average only"
                if pinned
                else "Power margin by throttle only"
                if empty
                else "Healthy power margin"
                if measured
                else "Power margin by the stored hover throttle only"
            )
            assessment.append(
                f"{head}: hovers at {pct:.0f}% {of}{src} (~{power_margin:.0f}% "
                f"headroom, rough thrust-to-weight ~{t2w:.1f})"
                + (
                    f", but a motor stood at its maximum for {most[0]:.0%} of the flight, the longest {most[2]:.0f} s from "
                    f"{most[1]:.0f} s, with nothing left to give."
                    if most is not None and pinned
                    else "."
                )
            )
        if cells and lowest is not None and empty and hover < HOVER_UNDERPOWERED:
            assessment.append(
                f"The throttle says nothing about the battery: it was down to {lowest:.1f} V ({lowest / cells:.1f} V a cell) in "
                "flight, and the motors lose thrust with the voltage."
            )
    elif hover is None and kind == "copter":
        notes.append(
            "No power margin: the copter did not lift off at full throttle in this log."
            if stuck
            else "Hover throttle unknown: MOT_THST_HOVER is missing or still the firmware's default, and this log has no steady "
            "level hover above 1.5 m to measure."
        )

    if max_v is None and _battery_source(log) is None:
        notes.append("No battery monitor in this log; voltage/cell/power figures unavailable.")

    return VehicleProfile(
        path=log.path,
        vehicle_type=log.meta.vehicle_type,
        vehicle_kind=kind,
        firmware_version=log.meta.firmware_version,
        frame_class=int(fc) if fc is not None else None,
        frame_class_name=fcn,
        frame_type=int(ft) if ft is not None else None,
        frame_type_name=ftn,
        motor_count=motor_count,
        outputs={
            what + (f" ({places[what]})" if places.get(what) else ""): f"RCOU.{channel}"
            for what, channel in output_channels(log).items()
        },
        battery_cells=cells,
        battery_capacity_mah=float(capacity) if capacity else None,
        nominal_voltage_v=nominal_v,
        max_voltage_v=max_v,
        # Params are logged as float32 (0.55 -> 0.550000011920929); round for readability.
        hover_throttle=round(hover, 3) if hover is not None else None,
        power_margin_pct=round(power_margin, 1) if power_margin is not None else None,
        thrust_to_weight_estimate=round(t2w, 2) if t2w is not None else None,
        yaw_output_median=round(float(np.median(yaw[1])), 3) if yaw else None,
        assessment=assessment,
        unusual_settings=unusual_settings(log),
        notes=notes,
        references=docs.baseline_references(kind),
    )
