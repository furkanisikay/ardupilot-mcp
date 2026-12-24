# SPDX-License-Identifier: AGPL-3.0-only
"""How the craft is set up, in a few lines of the first answer.

A wrong setting is the cause the findings miss most, and a reader who has to ask for the settings often does not. These lines say what
the estimator takes its height and heading from and which settings few other craft have. They state the parameters and judge nothing.
"""

from __future__ import annotations

import re

import numpy as np

from .checks.param_audit import YAW_SOURCE_NAMES
from .checks.thrust_loss import SATURATED_MARGIN, SPIN_MAX_DEFAULT, pwm_range
from .flight_log import FlightLog
from .flights import FIX_3D
from .profile import PLAUSIBLE_MIN_V
from .snapshot import output_channels
from .usual_params import unusual_settings

# AP_NavEKF_Source.h, SourceZ (4.1 and later); EKx_ALT_SOURCE of NavEKF2 and of NavEKF3 before that.
HEIGHT_SOURCES = {0: "nothing", 1: "barometer", 2: "rangefinder", 3: "GPS", 4: "beacon", 6: "ExternalNav"}
OLD_HEIGHT_SOURCES = {0: "barometer", 1: "rangefinder", 2: "GPS", 3: "beacon"}
# EK3_MAG_CAL before 4.1 (AP_NavEKF3 MagCal): 5 is an external yaw sensor such as a GPS pair, 6 the same with the compass as fallback.
OLD_YAW_SOURCES = {5: "GPS or another external yaw sensor", 6: "external yaw sensor, compass as fallback"}
# What an output drives and which switch does what: chosen anew on every craft, so an unusual one says little. They close the list.
ASSIGNMENTS = re.compile(r"^(SERVO\d+_|RC\d+_|CH\d+_OPT|TUNE|RELAY|SRTL_|SERIAL|LOG_|EK\d_LOG_)|_PIN\d?$")
# The gains of the attitude controller: Copter since 3.4 and before, the lift motors of a QuadPlane, the surfaces of a plane.
AXES = ("RLL", "PIT", "YAW")
ANGLE_GAINS = ("ATC_ANG_", "STB_", "Q_A_ANG_")
RATE_GAINS = (
    *(f"{before}{axis}" for before in ("ATC_RAT_", "RATE_", "Q_A_RAT_") for axis in ("RLL", "PIT", "YAW")),
    *("RLL2SRV", "PTCH2SRV", "RLL_RATE", "PTCH_RATE"),
)
SPEEDS = ("WP_SPD", "WPNAV_SPEED", "ATC_THR_MIX_MAX", "THR_MIX_MAX")
# Design choice: a surface held a quarter of its usual 400 us throw away from the trim for the median of the flight is worth telling.
OFF_TRIM_US = 100.0
# Design choice: a motor that touches its maximum for less than this has answered a gust or a stick.
AT_MAXIMUM_S = 1.0
SURFACES = ("aileron", "elevator", "elevon", "rudder", "vtail")
# Design choice: fewer samples than this in the air are no flight to take an extreme from.
MIN_SAMPLES = 10
# Design choice: a monitor that reads less than this for half of the flight measures no motor current.
MIN_AMPS = 0.5


def _suffix(n: int) -> str:
    return "" if n == 1 else str(n)


def _compasses(p: dict[str, float]) -> list[str]:
    """Each compass by its COMPASS_USE number.

    COMPASS_USEn goes by priority, COMPASS_EXTERNn and COMPASS_ORIENTn by the slot of COMPASS_DEV_IDn (AP_Compass, 4.1 and later).
    """
    slots = {n: p.get(f"COMPASS_DEV_ID{_suffix(n)}", 0.0) for n in (1, 2, 3)}
    ranked = [p.get(f"COMPASS_PRIO{n}_ID", 0.0) for n in (1, 2, 3)]
    said = []
    for n in (1, 2, 3):
        slot = next((s for s, dev in slots.items() if dev and dev == ranked[n - 1]), 0) if any(ranked) else n
        use = p.get(f"COMPASS_USE{_suffix(n)}")
        if not slots.get(slot) or use is None:
            continue
        external = p.get("COMPASS_EXTERNAL" if slot == 1 else f"COMPASS_EXTERN{slot}")
        turned = f"COMPASS_ORIENT{_suffix(slot)}"
        words = [str(n)]
        if external is not None:
            words.append("external" if external else "internal")
        if external and p.get(turned):
            words.append(f"({turned} {p[turned]:g})")
        if not use:
            words.append(f"switched off (COMPASS_USE{_suffix(n)} 0)")
        said.append(" ".join(words))
    for switch in ("COMPASS_ENABLE", "MAG_ENABLE"):  # MAG_ENABLE: Copter up to 3.6
        if p.get(switch) == 0:
            return [f"all switched off ({switch} 0)"]
    return said


def _compass_or_off(p: dict[str, float]) -> str:
    compasses = _compasses(p)
    if compasses and all("switched off" in c for c in compasses):
        return "set to come from the compass, but none is in use"
    return "from compass"


def _estimator(p: dict[str, float]) -> str | None:
    """What the flying EKF takes its height and its heading from, by the parameters."""
    ekf = p.get("AHRS_EKF_TYPE")
    if ekf not in (2, 3):
        return None  # DCM or an external AHRS, or a firmware older than the choice
    said = []
    height, yaw, mag_cal = p.get("EK3_SRC1_POSZ"), p.get("EK3_SRC1_YAW"), p.get("EK3_MAG_CAL", 0.0)
    if ekf == 3 and height is not None:
        said.append(f"height from {HEIGHT_SOURCES.get(int(height), 'source')} (EK3_SRC1_POSZ {height:g})")
    elif (old := p.get(f"EK{ekf:.0f}_ALT_SOURCE")) is not None:
        said.append(
            f"height from {OLD_HEIGHT_SOURCES.get(int(old), 'source')} (EK{ekf:.0f}_ALT_SOURCE {old:g})"
        )
    if ekf == 3 and yaw is not None:
        name = YAW_SOURCE_NAMES.get(int(yaw), "source")
        said.append(f"heading {_compass_or_off(p) if yaw == 1 else f'from {name}'} (EK3_SRC1_YAW {yaw:g})")
    elif ekf == 3 and "EK3_MAG_CAL" in p:
        other = OLD_YAW_SOURCES.get(int(mag_cal))
        said.append(f"heading {f'from {other}' if other else _compass_or_off(p)} (EK3_MAG_CAL {mag_cal:g})")
    return f"EKF{ekf:.0f}: " + ", ".join(said) if said else None


def _short(value: float) -> str:
    """Three digits, and a large value to the unit instead of 1.4e+03."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _gains(p: dict[str, float]) -> str | None:
    """The attitude controller's gains, which AutoTune sets too high too often to look unusual, and the mission speed."""
    said = [f"{name} {_short(p[name])}" for name in SPEEDS if p.get(name)]
    for before in ANGLE_GAINS:
        said += [f"{name} {_short(p[name])}" for axis in AXES if p.get(name := f"{before}{axis}_P")]
    for name in RATE_GAINS:
        ahead = p.get(f"{name}_FF")  # the main term of a plane and of a helicopter
        if p.get(f"{name}_P") or ahead:
            said.append(
                f"{name} P/I/D "
                + "/".join(_short(p.get(f"{name}_{k}", 0.0)) for k in "PID")
                + (f" FF {_short(ahead)}" if ahead else "")
            )
    return "Speed and gains: " + ", ".join(said) + "." if said else None


def _runs(on: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """(start, length) of the longest time ``on`` stays true, in the samples at ``t``."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(int), [0]))))
    # By the samples, not the clock: the time between two flights is not in ``t``.
    step = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    spans = [(float(t[a]), (b - a) * step) for a, b in zip(edges[::2], edges[1::2], strict=True)]
    return max(spans, key=lambda s: s[1])


def _in_the_air(
    log: FlightLog, until_s: float | None, mtype: str, *fields: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    t, columns = log.series_many(mtype, list(fields), next(iter(log.instances(mtype)), None))
    flying = log.flying_mask(t) if t.size else None
    if flying is None or not flying.any():
        return np.empty(0), []
    flying &= t < (until_s if until_s is not None else np.inf)
    return t[flying], [c[flying] for c in columns]


def motor_at_maximum(log: FlightLog, until_s: float | None = None) -> tuple[float, float, float] | None:
    """(share of the flight with a motor at its maximum, start and length of the longest time), None for a passing touch."""
    motors = [c for what, c in output_channels(log).items() if what.startswith("motor")]
    t, got = _in_the_air(log, until_s, "RCOU", *motors) if motors else (np.empty(0), [])
    top = log.params.get("MOT_SPIN_MAX", SPIN_MAX_DEFAULT) - SATURATED_MARGIN
    full = np.zeros(t.size, bool)
    for channel, pwm in zip(motors, got, strict=False):
        low, high = pwm_range(log, channel)
        full |= (pwm - low) / (high - low) >= top
    if not full.any():
        return None
    start, length = _runs(full, t)
    return (float(full.mean()), start, length) if length >= AT_MAXIMUM_S else None


def extremes(log: FlightLog, until_s: float | None = None) -> str | None:
    """The largest speed, lean, current... in the air before the impact, each with its time and its median.

    A flight with no finding still has a moment that stands out from the rest of it.
    """

    def in_the_air(mtype: str, *fields: str) -> tuple[np.ndarray, list[np.ndarray]]:
        return _in_the_air(log, until_s, mtype, *fields)

    said = []

    def add(what: str, unit: str, t: np.ndarray, v: np.ndarray, lowest: bool = False) -> None:
        if v.size < MIN_SAMPLES:
            return
        k = int(np.argmin(v) if lowest else np.argmax(v))
        said.append(f"{what} {_short(v[k])} {unit} at {t[k]:.1f} s ({_short(np.median(v))})")

    t, got = in_the_air("GPS", "Spd", "Status")
    if got:
        add("speed", "m/s", t[got[1] >= FIX_3D], got[0][got[1] >= FIX_3D])
    t, got = in_the_air("ATT", "Roll", "Pitch")
    if got:
        add("lean", "deg", t, np.maximum(*np.abs(got)))
    pack = "BAT" if log.has("BAT") else "CURR"
    t, got = in_the_air(pack, "Curr")
    if got and np.median(got[0]) >= MIN_AMPS:
        add("current", "A", t, got[0])
    t, got = in_the_air(pack, "Volt")
    if got and np.median(got[0]) > PLAUSIBLE_MIN_V:
        add("lowest voltage", "V", t, got[0], lowest=True)
    if log.meta.vehicle_kind == "copter":
        if (most := motor_at_maximum(log, until_s)) is not None:
            share, start, length = most
            said.append(
                f"a motor at its maximum {_short(100 * share)}% of the time, longest {length:.1f} s from {start:.1f} s"
            )
    if log.meta.vehicle_kind == "plane":
        # A surface that sits far from its trim for half of the flight is what a badly trimmed plane shows.
        for what, channel in output_channels(log).items():
            trim = log.param(f"SERVO{channel[1:]}_TRIM", f"RC{channel[1:]}_TRIM")
            if what.split("_")[0] not in SURFACES or trim is None:
                continue
            t, got = in_the_air("RCOU", channel)
            if t.size >= MIN_SAMPLES and abs(rest := float(np.median(got[0])) - trim) >= OFF_TRIM_US:
                said.append(f"{what} output {rest:+.0f} us from its trim at the median")
    if not said:
        return None
    return "Extremes while armed, with the median in brackets: " + "; ".join(said) + "."


def setup_lines(log: FlightLog, impact_s: float | None = None) -> list[str]:
    """The estimator's sources with the compasses, the gains, the settings few craft of this kind fly with and the extremes."""
    lines = []
    params = {name: value for name, value in log.params.items() if np.isfinite(value)}
    compasses = "; ".join(_compasses(params))
    sources = [_estimator(params), f"Compasses: {compasses}" if compasses else None]
    if told := ". ".join(filter(None, sources)):
        lines.append(told + ".")
    if gains := _gains(params):
        lines.append(gains)
    unusual = unusual_settings(log)
    shown = [
        f"{u.name} {u.value:g} (most {u.most_common:g})" for u in unusual if not ASSIGNMENTS.search(u.name)
    ]
    if shown:
        rest = len(unusual) - len(shown)
        more = f"; {rest} output, switch or port settings in vehicle_profile" if rest else ""
        lines.append(
            "Settings few other craft of this kind have, right or wrong: " + ", ".join(shown) + more + "."
        )
    if high := extremes(log, impact_s):
        lines.append(high)
    return lines
