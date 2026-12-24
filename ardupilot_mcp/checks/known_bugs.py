# SPDX-License-Identifier: AGPL-3.0-only
"""ArduPilot bugs that were fixed later and could cost the flight, matched against the log (findings of the ``firmware`` check).

``KNOWN_BUGS`` is flat data: one record per bug. A record speaks only when the release is in its range *and* the craft was set up
or flown so that the bug could act; with the bug's own trace in the log it is a warning, without it a note. A release alone says
nothing. The first affected release and the fix were read in the source of the release tags (see ``source``), so a bug whose first
release could not be found is not here.

Three older rules measure the effect of a bug directly and stay with their check: ``limits.LANDED_SPEED_FIXED``,
``plane_settings.SLEW_FIXED`` and ``plane_settings.Q_SPEED_WHOLE``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .util import make_finding

CHECK_ID = "firmware"
Version = tuple[int, int, int]
Releases = dict[str, tuple[Version, Version]]  # vehicle kind: first affected release, fixed release
# (parameters, lowest, highest): at least one of the parameters is in the log with a value in the range
Setting = tuple[tuple[str, ...], float, float]

_RELEASE = re.compile(r"(?:Ardu|APM:)\w+ V?(\d+)\.(\d+)\.(\d+)(.*)")
AUTO = 10  # ArduPlane/mode.h
AP = "https://github.com/ArduPilot/ardupilot/commit/"


@dataclass(frozen=True)
class KnownBug:
    """One fixed bug. ``sign`` names the function in SIGNS that looks for the situation and its trace."""

    releases: Releases
    settings: tuple[Setting, ...]
    text: str  # a message the log must hold (regular expression), "" for none
    sign: str
    bug: str  # what the bug is, for the title: "<firmware> has a known bug: <bug>"
    seen: str  # title once the trace is in the log; {fw} is the release
    explanation: str
    until_updated: str  # what helps without the update
    source: str
    note: bool = True  # False: without the trace say nothing, because too many healthy logs share the setup


KNOWN_BUGS: tuple[KnownBug, ...] = (
    KnownBug(
        releases=dict.fromkeys(("copter", "heli", "plane", "rover"), ((4, 5, 0), (4, 5, 1))),
        settings=(),
        text=r"RC Protocol: CRSF|RCInput: decoding CRSF",
        sign="crsf_stop",
        bug="a damaged CRSF receiver frame can stop the autopilot",
        seen="Autopilot stopped in the air, and {fw} has a CRSF receiver bug that stops it",
        explanation="When a CRSF (Crossfire, ELRS) frame arrives damaged and short, this release calculates its checksum over a "
        "length below zero, reads far outside its memory and the processor faults; the watchdog then restarts it.",
        until_updated="Until then do not fly with a CRSF receiver on this release.",
        source=AP + "253e51a5c6",
    ),
    KnownBug(
        releases=dict.fromkeys(("copter", "heli", "plane"), ((4, 2, 0), (4, 2, 2))),
        settings=(),
        text=r"RC Protocol: CRSF|RCInput: decoding CRSF",
        sign="crsf_stop",
        bug="a damaged CRSF receiver frame can stop the autopilot",
        seen="Autopilot stopped in the air, and {fw} has a CRSF receiver bug that stops it",
        explanation="This release unpacks the channels of a CRSF (Crossfire, ELRS) frame without checking how many there are, so a "
        "damaged frame writes past the end of its memory and can stop or restart the autopilot.",
        until_updated="Until then do not fly with a CRSF receiver on this release.",
        source=AP + "159b50c41a",
    ),
    KnownBug(
        releases={
            "copter": ((3, 6, 0), (3, 6, 11)),
            "heli": ((3, 6, 0), (3, 6, 11)),
            "plane": ((3, 9, 0), (3, 9, 11)),
        },
        settings=(),
        text=r"ChibiOS: ",
        sign="i2c_stop",
        bug="an interrupt storm on the I2C bus can stop the autopilot",
        seen="Autopilot stopped, and {fw} has an I2C bus bug that stops it",
        explanation="On boards with an STM32F4 processor this release can leave an I2C transfer (an external compass, an airspeed "
        "sensor) unfinished; its interrupt then fires without end and nothing else runs until the watchdog restarts the board.",
        until_updated="Until then keep the I2C leads short and take off what is not needed on that bus.",
        source="https://github.com/ArduPilot/ChibiOS/commit/ab2f8d8db4e64a5d2b274e703909e0e00275e35b",
        note=False,
    ),
    KnownBug(
        releases={
            "copter": ((4, 1, 0), (4, 3, 6)),
            "heli": ((4, 1, 0), (4, 3, 6)),
            "plane": ((4, 1, 0), (4, 3, 5)),
        },
        settings=((("SERVO_BLH_BDMASK",), 1.0, np.inf),),
        text="",
        sign="dshot_wrap",
        bug="bidirectional DShot can stop a motor 71.6 minutes after power-up",
        seen="ESC RPM fell to zero 71.6 minutes after power-up, where {fw} can stop a bidirectional DShot output",
        explanation="This release times bidirectional DShot with a 32-bit microsecond counter that starts again every 71.6 minutes "
        "after power-up. A pulse sent at that moment can be left hanging, and the motors on that timer stop.",
        until_updated="Until then restart the autopilot before each flight, or set SERVO_BLH_BDMASK to 0.",
        source=AP + "eb49e2ef17",
    ),
    KnownBug(
        releases={"plane": ((3, 8, 0), (3, 8, 4))},
        settings=((("ARSPD_TYPE",), 3.0, 5.0),),
        text="",
        sign="airspeed_jumps",
        bug="the MS5525 airspeed driver gives wrong readings",
        seen="Airspeed jumps, and the MS5525 driver of {fw} gives wrong readings",
        explanation="In this release the driver of the MS5525 airspeed sensor (ARSPD_TYPE 3 to 5) lets damaged readings through, so "
        "the airspeed leaps although the sensor is sound, and the throttle and the surfaces follow it.",
        until_updated="Until then set ARSPD_USE to 0.",
        source=AP + "53180f2ba3",
    ),
    KnownBug(
        releases={"plane": ((3, 2, 0), (4, 1, 5))},
        settings=((("GROUND_STEER_ALT",), 0.01, np.inf),),
        text="",
        sign="old_course",
        bug="ground steering in the landing holds the course of the takeoff",
        seen="Hard rudder in the landing with the stick centred: {fw} steers back to the course of the takeoff",
        explanation="Below GROUND_STEER_ALT the rudder holds a locked course. This release keeps the one locked at the takeoff, so a "
        "landing in another direction gets hard rudder just above the ground.",
        until_updated="Until then set GROUND_STEER_ALT to 0.",
        source=AP + "e342ce0da4",
    ),
    KnownBug(
        releases={"plane": ((3, 6, 0), (4, 4, 0))},
        settings=((("Q_ENABLE",), 1.0, np.inf),),
        text="",
        sign="stale_height",
        bug="after DO_VTOL_TRANSITION the plane flies on an old height demand",
        seen="Height controller far off after DO_VTOL_TRANSITION, a known bug of {fw}",
        explanation="While the QuadPlane hovers in a mission between DO_VTOL_TRANSITION items, this release keeps the forward-flight "
        "height controller (TECS) running although it does not fly the craft. When it takes over again its height demand and its "
        "integrators belong to an earlier part of the flight, and the plane can lose or gain a lot of height.",
        until_updated="Until then do not change height in the hover between two DO_VTOL_TRANSITION items, and make the transition high up.",
        source=AP + "8395e38974",
    ),
    KnownBug(
        releases={"copter": ((4, 1, 0), (4, 7, 2)), "heli": ((4, 1, 0), (4, 7, 2))},
        settings=((("EK3_SRC1_YAW",), 2.0, 2.0), (("EK3_DRAG_BCOEF_X",), 0.01, np.inf)),
        text="",
        sign="no_wind",
        bug="with GPS yaw the EKF never estimates the wind, so it cannot fly on without GPS",
        seen="No dead reckoning when the GPS went: with GPS yaw {fw} never estimates the wind",
        explanation="With the heading from the GPS (EK3_SRC1_YAW 2) this release marks the heading as aligned on the ground only, and "
        "without that the EKF does not estimate the wind, although the drag settings (EK3_DRAG_BCOEF_X/Y) ask for it. When the GPS "
        "goes, the copter loses its position at once and the dead reckoning failsafe (FS_DR_ENABLE) does not act.",
        until_updated="Until then do not count on dead reckoning with this heading source.",
        source=AP + "e2783a5e11",
    ),
    KnownBug(
        releases={"copter": ((4, 2, 0), (4, 5, 0)), "heli": ((4, 2, 0), (4, 5, 0))},
        settings=((("WPNAV_SPEED",), 0.01, np.inf),),
        text="",
        sign="takeoff_speed",
        bug="a speed command right after the takeoff is ignored in a mission",
        seen="The mission's speed command was ignored, a known bug of {fw}: it flew at WPNAV_SPEED",
        explanation="This release starts the waypoint controller anew at the first waypoint after a takeoff item, and that sets the speed "
        "back to WPNAV_SPEED. A DO_CHANGE_SPEED between the two is lost.",
        until_updated="Until then set WPNAV_SPEED to the speed of the mission, or put the speed command after the first waypoint.",
        source="https://github.com/ArduPilot/ardupilot/blob/Copter-4.5.0/ArduCopter/mode_auto.cpp, desired_speed_override",
    ),
)

# --- the situation and the trace of each bug -------------------------------------------------------------------------------------
# A sign returns None when the flight never met the situation, else (time, what was measured), "" for no trace.
Sign = tuple[float | None, str]

# Design choice: past the drift of a barometer in one flight, so the craft was not on the ground.
STOPPED_ABOVE_M = 5.0
TUMBLE_LEAN_DEG = 60.0  # integrity.TUMBLE_LEAN_DEG
_F7_BOARD = re.compile(r"F7|fmuv5|CUAVv5|Pixhawk4")  # I2C driver v2, which never had the bug
WRAP_S = 2**32 / 1e6  # the 32-bit microsecond counter of RCOutput.cpp
WRAP_WITHIN_S = 3.0  # design choice: the RPM telemetry comes several times a second
# Design choices for the old course: the heading turned this far since the takeoff, the rudder at this share of its travel from the
# trim, the rudder stick this near its centre. 71030_0: 161 deg, from 0.1 to 0.7 the moment it sinks below GROUND_STEER_ALT.
OLD_COURSE_DEG, HARD_RUDDER_SHARE, STICK_CENTRED_US = 45.0, 0.5, 30.0
FIXED_WING_STATE = 4  # MAV_VTOL_STATE_FW
DO_VTOL_TRANSITION, NAV_LAND = 3000, 21
# TECS follows its own height within a few metres. Seconds 3 to 10 after the item: 66 to 93 m apart in the two 4.3.5 flights
# (103142_0, 102781_1), 6 m at most in the two with 4.4.4 (135787_0, 145765_0). Design choice: 20 m.
STALE_HEIGHT_M, STALE_FROM_S, STALE_TO_S = 20.0, 3.0, 10.0
AUTO_COPTER, NAV_TAKEOFF, DO_CHANGE_SPEED = 3, 22, 178
# Design choice: the speed asked for by the controller passes the command by this much. 90119_0 flew 8.2 m/s on a command of 2,
# 97012_0 10 on 5, 115945_2 10 on 4.5; the logs whose command equals WPNAV_SPEED stay at 1.0.
OVER_COMMANDED = 1.25
WIND_FLIGHT_S = 60.0  # design choice: a flight this long shows whether the EKF estimates the wind


def _texts(log: FlightLog) -> list[str]:
    return [str(r.get("Message", "")) for r in log.get("MSG")]


def _stop(log: FlightLog) -> Sign:
    """Told without a time: a finding at the last moment of the recording would count as a consequence of the end itself."""
    from ..timeline import stopped_under_control  # late: the timeline reads the checks
    from .health import _WDG_TEXT, AFTER_RESET

    if log.get("WDOG") or any(m.startswith(AFTER_RESET) or _WDG_TEXT.match(m) for m in _texts(log)):
        return None, "This boot followed a watchdog reset."
    if stopped_under_control(log):
        return (
            None,
            f"The recording stops at t={log.meta.duration_s:.0f}s in the air with the craft under control.",
        )
    return None, ""


def _i2c_stop(log: FlightLog) -> Sign | None:
    return None if any(_F7_BOARD.search(m) for m in _texts(log)) else _stop(log)


def _crsf_stop(log: FlightLog) -> Sign:
    """Damaged frames that got through show as jumps of the channels, so with them any stop of the recording in the air counts."""
    from .attitude import height_over_takeoff
    from .rcin import RCInputCheck

    stopped = _stop(log)
    t, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    last = t <= (log.meta.duration_s or 0.0)  # the last sample may come after the last armed moment
    flying = log.flying_mask(t[last][-1:]) if log.flight_state_logged else None
    if stopped[1] or log.meta.end_unread or flying is None or not flying.any():
        return stopped
    height = height_over_takeoff(log, t[last][-1:])
    if (
        height is None
        or height[0] < STOPPED_ABOVE_M
        or np.hypot(roll[last], pitch[last])[-1] > TUMBLE_LEAN_DEG
    ):
        return None, ""
    if not any(f.title.startswith("RC glitches") for f in RCInputCheck().run(log)):
        return None, ""
    return None, (
        f"The recording stops at t={log.meta.duration_s:.0f}s in the air, {height[0]:.0f} m above the takeoff, and the RC channels had jumped to wrong values in "
        "this flight, so damaged frames did arrive."
    )


def _dshot_wrap(log: FlightLog) -> Sign | None:
    boot = log.meta.start_time_s
    if boot is None:
        return None
    flown = [a for a, b in log.armed_intervals() if (boot + a) // WRAP_S < (boot + b) // WRAP_S]
    if not flown:
        return None
    at = ((boot + flown[0]) // WRAP_S + 1) * WRAP_S - boot
    for i in log.instances("ESC"):
        t, rpm = log.series("ESC", "RPM", i)
        before, after = rpm[(t > at - WRAP_WITHIN_S) & (t < at)], rpm[(t >= at) & (t < at + WRAP_WITHIN_S)]
        if before.size and after.size and before.min() > 0 and after.min() <= 0:
            return (
                at,
                f"ESC {i + 1} turned at {before[-1]:.0f} RPM and reports 0 within {WRAP_WITHIN_S:g} s of that moment.",
            )
    return at, ""


def _airspeed_jumps(log: FlightLog) -> Sign:
    from .sensors import _airspeed_jump_finding

    jumps = _airspeed_jump_finding(log)
    if jumps is None:
        return None, ""
    return (
        jumps.evidence.time_start_s,
        f"The airspeed jumped {jumps.evidence.samples['jumps']:.0f} times in this flight.",
    )


def _old_course(log: FlightLog) -> Sign | None:
    from .attitude import height_over_takeoff

    items = [float(r["timestamp"]) for r in log.get("CMD") if r.get("CId") == NAV_LAND and "timestamp" in r]
    t, yaw = log.series("ATT", "Yaw")
    flying, height = log.flying_mask(t), height_over_takeoff(log, t) if t.size else None
    if flying is None or height is None or not flying.any():
        return None
    landing = flying & log.mode_mask(t, {AUTO}) & (height < log.params["GROUND_STEER_ALT"])
    first = np.flatnonzero(flying)[0]
    turned = np.abs((yaw - yaw[first] + 180.0) % 360.0 - 180.0)
    # the mission lists its items as it is loaded, on the ground
    begun = [x for x in items if x > t[first] and log.mode_mask(np.array([x]), {AUTO}).any()]
    landing &= t > min(begun, default=np.inf)
    if not landing.any():
        return None
    begins = float(t[landing][0])
    ch = int(log.params.get("RCMAP_YAW", 4))
    tr, stick = log.series("RCIN", f"C{ch}")
    if tr.size:
        landing &= (
            np.abs(np.interp(t, tr, stick) - log.params.get(f"RC{ch}_TRIM", 1500.0)) <= STICK_CENTRED_US
        )
    for n in range(1, 17):
        to, pwm = log.series("RCOU", f"C{n}")
        if log.params.get(f"SERVO{n}_FUNCTION") not in (21.0, 26.0) or not to.size:  # rudder, ground steering
            continue
        low, trim, high = (
            log.params.get(f"SERVO{n}_{k}", v)
            for k, v in (("MIN", 1100.0), ("TRIM", 1500.0), ("MAX", 1900.0))
        )
        out = np.interp(t, to, pwm) - trim
        share = np.where(out < 0, -out / max(trim - low, 1.0), out / max(high - trim, 1.0))
        hard = np.flatnonzero(landing & (share >= HARD_RUDDER_SHARE) & (turned >= OLD_COURSE_DEG))
        if hard.size:
            i = hard[0]
            return float(t[i]), (
                f"At t={t[i]:.1f}s, {height[i]:.0f} m above the takeoff in the mission's landing, the rudder output (RCOU.C{n}) stood "
                f"at {share[i] * 100:.0f}% of its travel with the rudder stick centred and the heading {turned[i]:.0f} deg away from the "
                "one at the takeoff."
            )
    return begins, ""


def _stale_height(log: FlightLog) -> Sign | None:
    items = [
        float(r["timestamp"])
        for r in log.get("CMD")
        if r.get("CId") == DO_VTOL_TRANSITION and r.get("Prm1") == FIXED_WING_STATE and "timestamp" in r
    ]
    at = np.array(items)
    flying = log.flying_mask(at)
    if flying is None or not (flown := at[flying & log.mode_mask(at, {AUTO})]).size:
        return None
    t, (height, demand) = log.series_many("TECS", ["h", "hdem"])
    for x in flown:
        off = np.abs(height - demand)[(t > x + STALE_FROM_S) & (t < x + STALE_TO_S)]
        if off.size and off.min() >= STALE_HEIGHT_M:
            return float(x), (
                f"After the item at t={x:.0f}s the height demand of TECS (TECS.hdem) was {off.max():.0f} m away from the height "
                "(TECS.h) while it flew the plane."
            )
    return float(flown[0]), ""


def _no_wind(log: FlightLog) -> Sign | None:
    from .gps import gps_switched_off

    t, (north, east) = log.series_many("XKF2", ["VWN", "VWE"], min(log.instances("XKF2"), default=None))
    flying = log.flying_mask(t)
    if (
        flying is None
        or not flying.any()
        or np.ptp(t[flying]) < WIND_FLIGHT_S
        or north[flying].any()
        or east[flying].any()
    ):
        return None
    lost = np.flatnonzero(flying & gps_switched_off(log, t))
    if not lost.size:
        return float(t[flying][0]), ""
    return float(t[lost[0]]), (
        f"The wind estimate (XKF2.VWN, VWE) is exactly 0 for the whole flight, and at t={t[lost[0]]:.0f}s the GPS was switched off."
    )


def _takeoff_speed(log: FlightLog) -> Sign | None:
    """A speed command straight after a takeoff item, in the order the mission ran, and the speed the controller then asked for."""
    items = [
        (float(r["timestamp"]), r.get("CId"), r)
        for r in log.get("CMD")
        if "timestamp" in r and log.mode_mask(np.array([float(r["timestamp"])]), {AUTO_COPTER}).any()
    ]
    set_to = log.params["WPNAV_SPEED"] / 100.0
    tn, north = log.series("PSCN", "DVN")
    te, east = log.series("PSCE", "DVE")
    slow = None
    for i, (at, cid, r) in enumerate(items[1:], 1):
        speed = float(r.get("Prm2") or 0.0)
        # Prm1 2 and 3 are the climb and descent speeds (MAVLink SPEED_TYPE)
        if (cid, items[i - 1][1]) != (DO_CHANGE_SPEED, NAV_TAKEOFF) or r.get("Prm1", 0) not in (0, 1):
            continue
        if speed <= 0 or set_to < OVER_COMMANDED * speed:
            continue
        slow = slow or (at, "")
        # a speed set back by another command or by leaving AUTO is no bug
        ends = [t for t, c, _ in items[i + 1 :] if c == DO_CHANGE_SPEED]
        ends += [
            t
            for r in log.get("MODE")
            if (t := float(r["timestamp"])) > at and r.get("ModeNum") != AUTO_COPTER
        ]
        until = min(ends, default=np.inf)
        if not tn.size or not te.size:
            continue
        asked = np.hypot(north, np.interp(tn, te, east))
        over = (tn > at) & (tn < until) & log.mode_mask(tn, {AUTO_COPTER}) & (asked > OVER_COMMANDED * speed)
        if over.any():
            return float(tn[over][0]), (
                f"The mission set {speed:g} m/s at t={at:.0f}s, right after its takeoff item, and the controller then asked for up to "
                f"{asked[over].max():.1f} m/s (PSCN.DVN, PSCE.DVE); WPNAV_SPEED is {set_to:g} m/s."
            )
    return slow


SIGNS: dict[str, Callable[[FlightLog], Sign | None]] = {
    "crsf_stop": _crsf_stop,
    "i2c_stop": _i2c_stop,
    "dshot_wrap": _dshot_wrap,
    "airspeed_jumps": _airspeed_jumps,
    "old_course": _old_course,
    "stale_height": _stale_height,
    "no_wind": _no_wind,
    "takeoff_speed": _takeoff_speed,
}


def _affected(log: FlightLog, releases: Releases) -> bool:
    m = _RELEASE.match(log.meta.firmware_version or "")
    if m is None or log.meta.vehicle_kind not in releases or "dev" in m[4]:
        return False  # a development build can hold the bug, the fix, or neither
    version, (since, fixed) = (int(m[1]), int(m[2]), int(m[3])), releases[log.meta.vehicle_kind]
    # A beta of the first affected release may be older than the bug.
    return since <= version < fixed and not (version == since and re.match(r"\S", m[4]))


def _set_up(log: FlightLog, bug: KnownBug) -> bool:
    return all(
        any(low <= log.params.get(name, np.nan) <= high for name in names)
        for names, low, high in bug.settings
    ) and (not bug.text or any(re.search(bug.text, m) for m in _texts(log)))


def known_bug_findings(log: FlightLog) -> list[Finding]:
    """The records of KNOWN_BUGS that this log's release, setup and flight fit."""
    out = []
    for bug in KNOWN_BUGS:
        if (
            not _affected(log, bug.releases)
            or not _set_up(log, bug)
            or (sign := SIGNS[bug.sign](log)) is None
        ):
            continue
        at, measured = sign
        if not measured and not bug.note:
            continue
        name = (
            " ".join((log.meta.firmware_version or "").split()[:2]).replace("APM:", "Ardu").replace(" V", " ")
        )
        fixed = ".".join(map(str, bug.releases[log.meta.vehicle_kind or ""][1]))
        out.append(
            make_finding(
                CHECK_ID,
                Severity.WARN if measured else Severity.INFO,
                bug.seen.format(fw=name) if measured else f"{name} has a known bug: {bug.bug}",
                f"{bug.explanation} "
                + (
                    f"{measured} That fits the bug but does not prove it: another fault can leave the same trace."
                    if measured
                    else "This craft is set up so that the bug can act; the log does not hold its trace."
                )
                + f" Fixed in {fixed} ({bug.source}).",
                recommendation=f"Update to {fixed} or later. {bug.until_updated}",
                time_start_s=at,
                message_types=["MSG", "PARM"],
                samples={"trace_in_log": float(bool(measured))},
            )
        )
    return out
