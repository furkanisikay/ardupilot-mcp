# SPDX-License-Identifier: AGPL-3.0-only
"""Settings that hold the vehicle back, and settings far outside their documented range (part of ``param_audit``).

Each rule but the first needs the effect in the log: what the pilot or the mission asked for, and the vehicle stopped
short of it at the value the setting gives. A setting alone is a note.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from ..param_meta import ParamCatalog, catalog_for, oldest_catalog
from .util import make_finding, wrap_180

CHECK_ID = "param_audit"

# --- Settings far outside their documented range (bundled apm.pdef.xml). A Range is a recommendation: 340 of 654 forum logs
# have a flight setting outside one. Design choice: FAR_FACTOR times past an end is a slip of a unit or of a decimal
# (ATC_INPUT_TC 44 s, FENCE_ALT_MAX 90000 m, ATC_ANG_YAW_P 4500), and so is a positive range's negative value or an angle
# in centidegrees under 1 degree (LIM_ROLL_CD 35, 0.35 deg).
FAR_FACTOR = 10.0
FAR_NAMES_SHOWN = 3
CENTIDEGREE_SLIP = 100.0
FLIGHT_SETTING = re.compile(
    r"^(Q_)?(ANGLE_MAX$|(ATC|A|PSC|P|WPNAV|WP|LOIT|PILOT|ACRO|AUTOTUNE|RTL|LAND|CIRCLE|FENCE|AVOID)_)"
    r"|^(LIM_|PTCH_LIM_|ROLL_LIMIT_|RLL|PTCH|YAW|TECS_|NAVL1_|TKOFF_|AIRSPEED_|SCALING_SPEED$|Q_ASSIST_|Q_TRANS_)"
)
# The documented range is not the unit in use (VELZ_IMAX is in cm/s/s and documented as 1 to 8), or people pass it on
# purpose: a trim that turns the other way, the floor AutoTune may take the D gains to.
FAR_EXEMPT = re.compile(r"VEL._IMAX$|_TRM$|AUTOTUNE_MIN_D$")

# --- Roll limit under ROLL_LIMIT_USABLE_DEG that the demand sat at for ROLL_LIMIT_HELD_S: the plane cannot turn. Design
# choice: of 184 forum logs of planes only 18167_0 (LIM_ROLL_CD 35) has one under 12 deg.
ROLL_LIMIT_USABLE_DEG = 5.0
ROLL_LIMIT_HELD_S = 10.0

# --- Input shaping: the lean target closes on the stick with the time constant ATC_INPUT_TC (input_shaping_angle,
# AC_AttitudeControl.cpp, Copter-4.0.7), documented 0 to 1 s. The stick asks for STICK_LEAN_DEG or more for STICK_HELD_S
# and the target reaches under TARGET_SHARE of it. On 199 forum logs flown in STABILIZE or ALT_HOLD the median target
# reaches 0.88 of the stick, and 0.04 with ATC_INPUT_TC 44 (56806_0). Design choice: the numbers.
INPUT_TC_MAX_S = 1.0
STICK_LEAN_DEG, STICK_HELD_S, STICK_SETTLE_S = 5.0, 1.0, 0.6
TARGET_SHARE = 0.25
STICK_LEAN_MODES = {0, 2}  # STABILIZE, ALT_HOLD

# --- Climb stopped at a height limit. In the modes where the throttle stick asks for a climb rate, AC_Avoid::
# adjust_velocity_z (Copter-3.5.7, 4.6.3) brings it to zero at the altitude fence (FENCE_ALT_MAX - FENCE_MARGIN, with
# AVOID_ENABLE bit 0) and at the height limit of the EKF: navigating on optical flow, 0.7 x the rangefinder's maximum - 1 m
# over the ground (getHeightControlLimit, AP_NavEKF2/3_Outputs.cpp). Design choice: asked for ASKED_CLIMB_MS and more for
# STOPPED_S while the height moved less than STOPPED_M, within CEILING_NEAR_M of the limit. Of 194 forum logs with such a
# stick only the two labelled so match (71734_0, 26834_0); 133582_0 stood at 0.99 m under a limit of 1 m.
CLIMB_RATE_MODES = {2, 5, 13, 16, 22}  # ALT_HOLD, LOITER, SPORT, POSHOLD, FLOWHOLD
ASKED_CLIMB_MS, STOPPED_S, STOPPED_M, CEILING_NEAR_M = 0.5, 5.0, 1.0, 2.0
CEILING_ALOFT_M = 2.0
FENCE_TYPE_ALT_MAX = 1
AVOID_AT_FENCE = 1
FLOW_RANGE_SHARE, FLOW_RANGE_MARGIN_M = 0.7, 1.0
GPS_TYPE_NONE = 3  # EK2_GPS_TYPE, EK3_GPS_TYPE before 4.1: no GPS, use optical flow
SRC_VELXY_FLOW = 5

# --- Speed held down by the lean limit: the position controller caps its lean at PSC_ANGLE_MAX, or ANGLE_MAX when that is 0
# (get_lean_angle_max_cd, AC_PosControl.cpp, Copter-4.6.3). Design choice: target and vehicle both at the limit, SLOW_MS and
# SLOW_SHARE under the target speed, for LIMIT_HELD_S and LIMIT_HELD_SHARE of the flight in AUTO, GUIDED or RTL. Of 446
# forum logs three match: 132302_0 (labelled so) and both logs of 146624.
SPEED_MODES = {3, 4, 6}
LIMIT_NEAR, VEHICLE_NEAR = 0.03, 0.2
SLOW_MS, SLOW_SHARE = 1.0, 0.1
LIMIT_HELD_S, LIMIT_HELD_SHARE = 20.0, 0.05

# --- Mission corners: the waypoint controller turns at a waypoint with no more than WPNAV_ACCEL (AC_WPNav.cpp, Copter-4.0.7 and
# 4.6.3), so a high WPNAV_SPEED on a low WPNAV_ACCEL needs WPNAV_SPEED^2 / (2 x WPNAV_ACCEL) to stop and swings as wide at a
# corner. The defaults need 20 m. Design choice: WIDE_STOP_M or more, and OFF_PATH_M (or WPNAV_RADIUS, which allows as
# much) off every leg of the mission for OFF_PATH_S in AUTO. Of 63 forum copters with a mission in the log six need
# that much and three also left the path: 48069_1 (labelled so, 144 m) and both logs of 146624.
WIDE_STOP_M, OFF_PATH_M, OFF_PATH_S = 80.0, 15.0, 3.0
ON_PATH_M, FLOWN_MS, FIX_3D = 5.0, 1.0, 3
AUTO = {3}
NAV_POINTS = {16, 18, 19, 82}  # WAYPOINT, LOITER_TURNS, LOITER_TIME, SPLINE_WAYPOINT
M_PER_DEG = 111319.5

# --- Landing: the first stick input in LAND with LAND_REPOSITION 1 sets land_repo_active, and precision landing stays off
# until the next landing (Mode::land_run_horizontal_control, ArduCopter/mode.cpp, Copter-4.0.7; LogEvent 73).
EV_LAND_REPO_ACTIVE = 73

# --- Attitude lost at zero throttle: in STABILIZE the mixer may spend about hover x ATC_THR_MIX_MAN on roll and pitch with
# the stick down (AC_AttitudeControl_Multi::get_throttle_avg_max), and at the stick's bottom the motors only idle unless
# air mode is on (ModeStabilize::run, Copter-4.6.3). Design choice: from within LEVEL_DEG of the target to LOST_DEG off in
# LOST_WITHIN_S, the rate controller asking for UNMET_OUTPUT for UNMET_S while the throttle stays under LOW_THROTTLE and no
# motor passes LOW_MOTOR of its range, ALOFT_M up.
LEVEL_DEG, LOST_DEG, LOST_WITHIN_S = 8.0, 30.0, 2.0
UNMET_OUTPUT, UNMET_S = 0.3, 0.3
LOW_THROTTLE, LOW_MOTOR = 0.05, 0.25
ALOFT_M = 3.0
STABILIZE = {0}
# With OneShot125 the logged outputs are pulses of 125 to 250 us, an eighth of the usual width (53229_0).
ONESHOT125_MAX, ONESHOT125_DIVIDER = 500.0, 8.0

# --- Servo outputs that only work as a pair: the mixer writes both halves (tiltrotor.cpp, ArduPlane-4.0.9 and 4.6.3; elevon, V-tail
# and differential thrust in servos.cpp), and a half without a SERVOn_FUNCTION goes nowhere. None of the 184 forum planes that
# flew has one half alone; 70796_0, whose tilt servo stood still, does. Design choice: PAIR_MOVED_US counts as moving.
SERVO_PAIRS = (
    (75, 76, "tilt servo of the left motor", "tilt servo of the right motor"),
    (46, 47, "tilt servo of the rear left motor", "tilt servo of the rear right motor"),
    (77, 78, "left elevon", "right elevon"),
    (79, 80, "left V-tail", "right V-tail"),
    (73, 74, "left throttle", "right throttle"),
)
PAIR_MOVED_US = 20.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where ``mask`` is True."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))


def _in_flight(log: FlightLog, t: np.ndarray, modes: set[int]) -> np.ndarray:
    flying = log.flying_mask(t)
    return log.mode_mask(t, modes) & (flying if flying is not None else np.ones(t.shape, dtype=bool))


def _step(t: np.ndarray) -> float:
    return float(np.median(np.diff(t))) if t.size > 1 else 0.0


def _stick(log: FlightLog, t: np.ndarray, map_param: str, default: int) -> tuple[np.ndarray, float] | None:
    """(travel of a stick at each ``t``: 0 at RCn_MIN, 1 at RCn_MAX, turned round by its reversal; its RCn_TRIM likewise)."""
    n = int(log.params.get(map_param, default))
    low, high = log.params.get(f"RC{n}_MIN", 1100.0), log.params.get(f"RC{n}_MAX", 1900.0)
    tr, pwm = log.series("RCIN", f"C{n}")
    if tr.size < 2 or high <= low:
        return None
    x = np.clip((np.interp(t, tr, pwm) - low) / (high - low), 0.0, 1.0)
    trim = (log.params.get(f"RC{n}_TRIM", (low + high) / 2) - low) / (high - low)
    if log.params.get(f"RC{n}_REVERSED", 0) or log.params.get(f"RC{n}_REV", 1) == -1:
        return 1.0 - x, 1.0 - trim
    return x, trim


def _far(name: str, value: float, catalog: ParamCatalog) -> tuple[float, str] | None:
    """(how many times past the range, text) of a setting far outside its documented range."""
    doc = catalog.doc(name)
    if doc is None or not doc.range or doc.bits or doc.read_only or value in (0.0, -1.0):
        return None  # 0 and -1 switch a setting off
    low, high = doc.range
    unit = f" {doc.units}" if doc.units else ""
    text = f"{name} {value:g}{unit} (documented {low:g} to {high:g})"
    if value > 0 and high > 0 and value >= FAR_FACTOR * high:
        return value / high, text
    if value > 0 and low > 0 and value <= low / FAR_FACTOR:
        return low / value, text
    if value < 0 <= low:
        return FAR_FACTOR, text
    if doc.units == "cdeg" and high >= 10 * CENTIDEGREE_SLIP and abs(value) < CENTIDEGREE_SLIP:
        return FAR_FACTOR, f"{name} {value:g} centidegrees, which is {value / 100:.2g} degrees"
    return None


def far_outside_range(log: FlightLog, reported: str = "") -> list[Finding]:
    """One note with the flight settings furthest outside their documented range, less those named in ``reported``."""
    kind = log.meta.vehicle_kind
    catalog = catalog_for(log.meta.firmware_version, kind) or oldest_catalog(kind)
    if catalog is None:
        return []
    defaults = log.param_defaults()
    found = []
    for name, value in log.params.items():
        if name in reported or not FLIGHT_SETTING.match(name) or FAR_EXEMPT.search(name):
            continue
        if name in defaults and np.isclose(value, defaults[name], rtol=1e-5):
            continue
        far = _far(name, float(value), catalog)
        if far is not None:
            found.append((far[0], name, float(value), far[1]))
    if not found:
        return []
    found.sort(key=lambda f: (-f[0], f[1]))
    top = found[:FAR_NAMES_SHOWN]
    more = f" {len(found) - len(top)} more are as far out." if len(found) > len(top) else ""
    return [
        make_finding(
            CHECK_ID,
            Severity.INFO,
            "Setting far outside its documented range: " + ", ".join(f[1] for f in top),
            f"{'; '.join(f[3] for f in top)}.{more} The range is a recommendation and some craft need a value past it, "
            f"but {FAR_FACTOR:.0f} times past it, a negative value or an angle under one degree is most often a slip of the "
            "unit (degrees for centidegrees, metres for centimetres) or of the decimal point. This note reads the "
            f"setting only, not what it did to the flight. Ranges: {catalog.label}.",
            recommendation="Check the unit of each value named here in the parameter reference of your firmware and correct "
            "it, or keep it if you set it on purpose.",
            message_types=["PARM"],
            samples={f[1].lower(): f[2] for f in top},
        )
    ]


def roll_limit_unusable(log: FlightLog) -> list[Finding]:
    """Plane: the roll demand sat at a roll limit of a few degrees or less."""
    name = log.param_name("ROLL_LIMIT_DEG", "LIM_ROLL_CD")
    value = float(log.params.get(name, 0.0))
    limit = value / 100.0 if name == "LIM_ROLL_CD" else value
    if not 0.0 < limit < ROLL_LIMIT_USABLE_DEG:
        return []
    t, demand = log.series("ATT", "DesRoll")
    flying = log.flying_mask(t)
    if t.size < 2 or flying is None:
        return []
    held = flying & (np.abs(np.abs(demand) - limit) <= max(0.02, 0.1 * limit))
    seconds = float(held.sum()) * _step(t)
    if seconds < ROLL_LIMIT_HELD_S:
        return []
    right = "4500 (centidegrees, 45 degrees)" if name == "LIM_ROLL_CD" else "45"
    return [
        make_finding(
            CHECK_ID,
            Severity.CRITICAL,
            f"Roll limit leaves the plane unable to turn ({name} {value:g})",
            f"{name} is {value:g}, a roll limit of {limit:.2g} degrees. The roll demand sat at that limit for {seconds:.0f} s "
            "of the flight (ATT.DesRoll): the stick or the navigation asked for a bank and got no more than this. In "
            "FBWA, CRUISE, AUTO, LOITER and RTL the plane cannot turn.",
            recommendation=f"Set {name} to the bank the airframe can hold, for example {right}, and check on the ground in "
            "FBWA that full stick moves the ailerons.",
            time_start_s=float(t[held][0]),
            time_end_s=float(t[held][-1]),
            message_types=["ATT", "PARM"],
            samples={name.lower(): value, "seconds_at_limit": round(seconds, 1)},
        )
    ]


def slow_input_shaping(log: FlightLog) -> list[Finding]:
    """Copter: the lean target crawls after the stick because ATC_INPUT_TC is far too long."""
    tc = float(log.params.get("ATC_INPUT_TC", 0.0))
    if tc <= INPUT_TC_MAX_S:
        return []
    name = log.param_name("ATC_ANGLE_MAX", "ANGLE_MAX")
    lean_max = float(log.params.get(name, 0.0)) / (100.0 if name == "ANGLE_MAX" else 1.0)
    t, targets = log.series_many("ATT", ["DesRoll", "DesPitch"])
    if t.size < 2 or not lean_max:
        return []
    flown = _in_flight(log, t, STICK_LEAN_MODES)
    best: tuple[float, float, float, float, str] | None = None  # held, start, asked, got, axis
    sticks = (("roll", "RCMAP_ROLL", 1), ("pitch", "RCMAP_PITCH", 2))
    for (axis, map_param, default), target in zip(sticks, targets, strict=True):
        stick = _stick(log, t, map_param, default)
        if stick is None or not 0.0 < stick[1] < 1.0:
            continue
        x, centre = stick
        asked = np.where(x > centre, (x - centre) / (1 - centre), (x - centre) / centre) * lean_max
        for side in (1.0, -1.0):
            for i, j in _runs(flown & (side * asked >= STICK_LEAN_DEG)):
                held = float(t[j - 1] - t[i])
                settled = np.arange(i, j)[t[i:j] >= t[i] + STICK_SETTLE_S]
                if held < STICK_HELD_S or not settled.size:
                    continue
                share = float(np.median(target[settled] / asked[settled]))
                if share < TARGET_SHARE and (best is None or held > best[0]):
                    want, got = float(np.median(asked[settled])), float(np.median(target[settled]))
                    best = (held, float(t[i]), want, got, axis)
    if best is None:
        return []
    held, start, want, got, axis = best
    return [
        make_finding(
            CHECK_ID,
            Severity.CRITICAL,
            f"Hardly answers the sticks: ATC_INPUT_TC is {tc:g} s",
            f"From t={start:.1f}s the {axis} stick asked for {want:+.0f} degrees for {held:.1f} s and the {axis} target only "
            f"reached {got:+.1f} degrees (ATT against RCIN). ATC_INPUT_TC, the time constant with which the target follows the "
            f"stick, is {tc:g} s; its documented range is 0 to {INPUT_TC_MAX_S:.0f} s. The copter takes that long to come near "
            "the lean the pilot asks for, and as long to level out again.",
            recommendation="Set ATC_INPUT_TC to 0.15 (medium; 0.2 is soft), then check in a low hover in STABILIZE that the "
            "copter follows small stick movements at once.",
            time_start_s=start,
            time_end_s=start + held,
            message_types=["ATT", "RCIN", "PARM"],
            samples={"atc_input_tc": tc, "asked_deg": round(want, 1), "target_deg": round(got, 1)},
        )
    ]


def _on_optical_flow(log: FlightLog) -> bool:
    """Whether the EKF in use is set to take its horizontal velocity from optical flow."""
    p = log.params
    if not (p.get("FLOW_TYPE") or p.get("FLOW_ENABLE")):
        return False
    if p.get("AHRS_EKF_TYPE", 3) == 2:
        return p.get("EK2_GPS_TYPE") == GPS_TYPE_NONE
    return p.get("EK3_GPS_TYPE") == GPS_TYPE_NONE or any(
        p.get(f"EK3_SRC{i}_VELXY") == SRC_VELXY_FLOW for i in (1, 2, 3)
    )


def _ceiling(
    log: FlightLog, height: float, start: float, end: float
) -> tuple[str, str, str, dict[str, float]] | None:
    """(title, cause, advice, samples) of the height limit the vehicle stood at, or None."""
    p = log.params
    top, margin = float(p.get("FENCE_ALT_MAX", 0.0)), float(p.get("FENCE_MARGIN", 2.0))
    if (
        (p.get("FENCE_ENABLE") or p.get("FENCE_AUTOENABLE"))
        and int(p.get("FENCE_TYPE", 0)) & FENCE_TYPE_ALT_MAX
        and int(p.get("AVOID_ENABLE", 0)) & AVOID_AT_FENCE
        and abs(height - (top - margin)) <= CEILING_NEAR_M
    ):
        return (
            f"Climb stopped by the altitude fence (FENCE_ALT_MAX {top:g} m)",
            f"The altitude fence is on with FENCE_ALT_MAX {top:g} m and FENCE_MARGIN {margin:g} m, and AVOID_ENABLE makes the "
            f"autopilot stop short of it: at {top - margin:g} m the climb the stick asks for is cut to zero.",
            "To fly higher raise FENCE_ALT_MAX, within the height the law allows where you fly. The motors and the throttle "
            "did what they were told.",
            {"fence_alt_max": top, "fence_margin": margin},
        )
    name = log.param_name("RNGFND1_MAX", "RNGFND1_MAX_CM", "RNGFND_MAX_CM")
    reach = float(p.get(name, 0.0)) / (100.0 if name.endswith("_CM") else 1.0)
    field = next((f for f in ("Dist", "Dist1") if f in log.fields("RFND")), None)
    if not reach or field is None or not _on_optical_flow(log):
        return None
    limit = max(FLOW_RANGE_SHARE * reach - FLOW_RANGE_MARGIN_M, 1.0)
    tr, dist = log.series("RFND", field, min(log.instances("RFND"), default=None))
    here = (tr >= start) & (tr <= end)
    if not here.any() or abs(float(np.median(dist[here])) - limit) > min(CEILING_NEAR_M, limit / 2):
        return None
    return (
        f"Climb stopped by the height limit of optical flow navigation ({name})",
        "Navigating on optical flow, the EKF lets the vehicle climb only to 0.7 times the rangefinder's maximum less 1 m over "
        f"the ground: {limit:.0f} m with {name} {p[name]:g}. The rangefinder read {float(np.median(dist[here])):.1f} m.",
        "To fly higher, navigate on GPS (EK3_SRC1_POSXY and EK3_SRC1_VELXY 3; EK2_GPS_TYPE 0 on EKF2), or fit a rangefinder "
        f"with a longer reach and set {name} to it. Do not set {name} beyond what the sensor can measure.",
        {name.lower(): float(p[name]), "limit_m": round(limit, 1)},
    )


def climb_stopped_at_ceiling(log: FlightLog) -> list[Finding]:
    """Copter: the throttle stick asked for a climb and the vehicle stood still at a height limit."""
    source = "CTUN" if "Alt" in log.fields("CTUN") else "XKF1" if log.has("XKF1") else "NKF1"
    if source == "CTUN":
        t, height = log.series("CTUN", "Alt")
    else:
        t, down = log.series(source, "PD", min(log.instances(source), default=None))
        height = -down
    stick = _stick(log, t, "RCMAP_THROTTLE", 3) if t.size > 1 else None
    if stick is None:
        return []
    name = log.param_name("PILOT_SPD_UP", "PILOT_SPEED_UP", "PILOT_VELZ_MAX")
    fastest = float(log.params.get(name, 250.0)) / (
        1.0 if name in log.params and name == "PILOT_SPD_UP" else 100.0
    )
    dead = min(float(log.params.get("THR_DZ", 100.0)) / 1000.0, 0.4)  # per mille of the travel
    asked = np.clip((stick[0] - 0.5 - dead) / (0.5 - dead), 0.0, 1.0) * fastest
    up = _in_flight(log, t, CLIMB_RATE_MODES) & (asked >= ASKED_CLIMB_MS) & (height >= CEILING_ALOFT_M)
    for i, j in _runs(up):
        a = i
        while a < j and t[j - 1] - t[a] >= STOPPED_S:
            b = int(np.searchsorted(t, t[a] + STOPPED_S))
            if np.ptp(height[a : b + 1]) >= STOPPED_M:
                a += 1  # still on its way to the limit
                continue
            while b + 1 < j and abs(height[b + 1] - height[a]) < STOPPED_M:
                b += 1
            level, wanted = float(np.median(height[a : b + 1])), float(np.median(asked[a : b + 1]))
            why = _ceiling(log, level, float(t[a]), float(t[b]))
            if why is None:
                a = b + 1
                continue
            title, cause, advice, samples = why
            return [
                make_finding(
                    CHECK_ID,
                    Severity.WARN,
                    title,
                    f"From t={t[a]:.0f}s the throttle stick asked for a climb of {wanted:.1f} m/s for {t[b] - t[a]:.0f} s and "
                    f"the height stayed at {level:.1f} m. {cause}",
                    recommendation=advice,
                    time_start_s=float(t[a]),
                    time_end_s=float(t[b]),
                    message_types=["RCIN", source, "PARM"],
                    samples={
                        "height_m": round(level, 1),
                        "asked_climb_ms": round(wanted, 2),
                        "seconds": round(float(t[b] - t[a]), 1),
                        **samples,
                    },
                )
            ]
    return []


def _lean(roll: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.cos(np.radians(roll)) * np.cos(np.radians(pitch)), -1.0, 1.0)))


def speed_held_by_lean_limit(log: FlightLog) -> list[Finding]:
    """Copter, heli: in AUTO, GUIDED or RTL the vehicle leaned as far as allowed and still flew under its target speed."""
    name = "PSC_ANGLE_MAX"
    limit = float(log.params.get(name, 0.0))
    if limit <= 0.0:
        name = log.param_name("ATC_ANGLE_MAX", "ANGLE_MAX")
        limit = float(log.params.get(name, 0.0)) / (100.0 if name == "ANGLE_MAX" else 1.0)
    t, (dr, r, dp, pt) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    tn, (tvn, vn) = log.series_many("PSCN", ["TVN", "VN"])
    te, (tve, ve) = log.series_many("PSCE", ["TVE", "VE"])
    if limit <= 0.0 or min(t.size, tn.size, te.size) < 2:
        return []
    target = np.hypot(np.interp(t, tn, tvn), np.interp(t, te, tve))
    speed = np.hypot(np.interp(t, tn, vn), np.interp(t, te, ve))
    flown = _in_flight(log, t, SPEED_MODES)
    held = (
        flown
        & (np.abs(_lean(dr, dp) - limit) <= max(0.3, LIMIT_NEAR * limit))
        & (np.abs(_lean(r, pt) - limit) <= VEHICLE_NEAR * limit)
        & (target - speed > np.maximum(SLOW_MS, SLOW_SHARE * target))
    )
    seconds, total = float(held.sum()) * _step(t), float(flown.sum()) * _step(t)
    if seconds < LIMIT_HELD_S or seconds < LIMIT_HELD_SHARE * total:
        return []
    want, got = float(np.median(target[held])), float(np.median(speed[held]))
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            f"Speed held down by the lean angle limit ({name}, {limit:.0f} degrees)",
            f"For {seconds:.0f} s of the {total:.0f} s in AUTO, GUIDED or RTL the vehicle leaned as far as {name} allows "
            f"({limit:.0f} degrees) and still flew {got:.1f} m/s where the position controller asked for {want:.1f} m/s (ATT, "
            "PSCN, PSCE). The drag at that speed, or the wind, needs more lean than the limit gives, and in stronger wind "
            "the vehicle cannot hold its position either.",
            recommendation=f"Raise {name} in steps of a few degrees if the vehicle has thrust to spare (30 degrees is the "
            "default of ANGLE_MAX), or lower the mission speed to what it reaches now.",
            time_start_s=float(t[held][0]),
            time_end_s=float(t[held][-1]),
            message_types=["ATT", "PSCN", "PSCE", "PARM"],
            samples={
                "limit_deg": round(limit, 1),
                "target_speed_ms": round(want, 1),
                "speed_ms": round(got, 1),
                "seconds_at_limit": round(seconds, 1),
            },
        )
    ]


def _off_path(log: FlightLog, t: np.ndarray, lat: np.ndarray, lng: np.ndarray) -> np.ndarray | None:
    """Distance (m) to the nearest leg of the mission in the log, or None without two legs."""
    items = {int(c["CNum"]): c for c in log.get("CMD") if isinstance(c.get("CNum"), (int, float))}
    points = [
        (float(c["Lat"]), float(c["Lng"]))
        for _, c in sorted(items.items())
        if c.get("CId") in NAV_POINTS and (c.get("Lat") or c.get("Lng"))
    ]
    if len(points) < 3 or not t.size:
        return None
    scale = np.array([M_PER_DEG, M_PER_DEG * np.cos(np.radians(points[0][0]))])
    legs = (np.array(points) - points[0]) * scale
    at = (np.stack([lat, lng], axis=1) - points[0]) * scale
    nearest = np.full(t.shape, np.inf)
    for a, b in zip(legs, legs[1:], strict=False):
        leg = b - a
        length2 = float(leg @ leg)
        along = np.clip((at - a) @ leg / length2, 0.0, 1.0) if length2 > 0 else np.zeros(t.shape)
        nearest = np.minimum(nearest, np.hypot(*(at - a - along[:, None] * leg).T))
    return nearest


def wide_mission_corners(log: FlightLog) -> list[Finding]:
    """Copter, heli: left the legs of the mission with a WPNAV_ACCEL far too low for WPNAV_SPEED."""
    p = log.params
    speed_name, accel_name = log.param_name("WP_SPD", "WPNAV_SPEED"), log.param_name("WP_ACC", "WPNAV_ACCEL")
    speed = float(p.get(speed_name, 0.0)) / (1.0 if speed_name == "WP_SPD" else 100.0)
    accel = float(p.get(accel_name, 0.0)) / (1.0 if accel_name == "WP_ACC" else 100.0)
    if speed <= 0.0 or accel <= 0.0 or speed**2 / (2 * accel) < WIDE_STOP_M:
        return []
    radius_name = log.param_name("WP_RADIUS_M", "WPNAV_RADIUS")
    radius = float(p.get(radius_name, 0.0)) / (1.0 if radius_name == "WP_RADIUS_M" else 100.0)
    t, (status, lat, lng, gps_speed) = log.series_many(
        "GPS", ["Status", "Lat", "Lng", "Spd"], min(log.instances("GPS"), default=None)
    )
    off = _off_path(log, t, lat, lng)
    if off is None:
        return []
    flown = _in_flight(log, t, AUTO) & (status >= FIX_3D) & (gps_speed >= FLOWN_MS)
    joined = np.flatnonzero(flown & (off <= ON_PATH_M))
    if not joined.size:
        return []
    flown[: joined[0]] = False
    away = flown & (off > max(OFF_PATH_M, radius))
    if float(away.sum()) * _step(t) < OFF_PATH_S:
        return []
    k = int(np.argmax(np.where(away, off, 0.0)))
    stop = speed**2 / (2 * accel)
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            f"Flew up to {off[k]:.0f} m beside the mission: {accel_name} is low for {speed_name}",
            f"In AUTO the vehicle was more than {max(OFF_PATH_M, radius):.0f} m from every leg of the mission for "
            f"{float(away.sum()) * _step(t):.0f} s, {off[k]:.0f} m at t={t[k]:.0f}s at {gps_speed[k]:.0f} m/s. {speed_name} "
            f"{p[speed_name]:g} asks for {speed:.1f} m/s and {accel_name} {p[accel_name]:g} allows {accel:.2g} m/s/s to change it, so "
            f"the vehicle needs {stop:.0f} m to stop and swings as wide at a corner (20 m with the defaults of current firmware). Wind and a GPS "
            "error move the track as well.",
            recommendation=f"Raise {accel_name} (current firmware comes with 2.5 m/s/s) or lower {speed_name}, and keep obstacles further from "
            "the corners than that. Where it has to fly a corner exactly, give the waypoint a delay of a second: "
            "then it stops there.",
            time_start_s=float(t[away][0]),
            time_end_s=float(t[away][-1]),
            message_types=["GPS", "CMD", "PARM"],
            samples={
                "off_path_m": round(float(off[k]), 1),
                "stopping_distance_m": round(stop, 1),
                speed_name.lower(): float(p[speed_name]),
                accel_name.lower(): float(p[accel_name]),
            },
        )
    ]


def precision_landing_given_up(log: FlightLog) -> list[Finding]:
    """Copter: a stick input in LAND started repositioning and switched precision landing off."""
    if not log.params.get("PLND_ENABLED"):
        return []
    events = [float(e["timestamp"]) for e in log.get("EV") if e.get("Id") == EV_LAND_REPO_ACTIVE]
    at = [t for t in events if log.was_armed_at(t)]
    if not at:
        return []
    return [
        make_finding(
            CHECK_ID,
            Severity.WARN,
            "Stick input switched the precision landing off (LAND_REPOSITION)",
            f"At t={at[0]:.1f}s, while landing, the autopilot logged that the pilot moves the landing point (EV "
            f"{EV_LAND_REPO_ACTIVE}, {len(at)} time(s) in this log). With LAND_REPOSITION 1 the first roll or pitch input past "
            "the dead zone does that, also a spike of a single sample on the RC channel, and from then on the vehicle "
            "does not steer for the precision landing target until the next landing.",
            recommendation="If you did not touch the sticks, look for spikes on the roll and pitch channels (RCIN) and check the "
            "receiver's wiring. Set LAND_REPOSITION to 0 to let precision landing finish whatever the sticks do, or "
            "widen RCn_DZ on both channels.",
            time_start_s=at[0],
            message_types=["EV", "PARM"],
            samples={"times": float(len(at)), "land_reposition": float(log.params.get("LAND_REPOSITION", 1))},
        )
    ]


def attitude_lost_at_zero_throttle(log: FlightLog) -> list[Finding]:
    """Copter: tumbled in STABILIZE with the throttle stick down, where the motors have next to nothing to steer with."""
    from .attitude import height_over_takeoff
    from .thrust_loss import frame_geometry, motor_channel, on_motor_range, pwm_range

    t, (dr, r, dp, pt) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    tr, (rout, pout, thr) = log.series_many("RATE", ["ROut", "POut", "AOut"])
    chans = [motor_channel(log, k + 1) for k in range(len(frame_geometry(log) or ()))]
    if t.size < 2 or tr.size < 2 or not chans or not set(chans) <= set(log.fields("RCOU")):
        return []
    height = height_over_takeoff(log, t)
    if height is None:
        return []
    flown = _in_flight(log, t, STABILIZE)
    error = np.maximum(np.abs(wrap_180(r - dr)), np.abs(pt - dp))
    asked = np.maximum(np.abs(rout), np.abs(pout))
    to, pwm = log.series_many("RCOU", chans)
    low, high = pwm_range(log)
    if float(np.max(pwm)) < ONESHOT125_MAX:
        pwm = [v * ONESHOT125_DIVIDER for v in pwm]
    driven = np.max(
        [(on_motor_range(log, c, v) - low) / (high - low) for c, v in zip(chans, pwm, strict=True)], axis=0
    )
    for i, _ in _runs(error > LOST_DEG):
        level = np.flatnonzero((error[:i] <= LEVEL_DEG) & (t[:i] >= t[i] - LOST_WITHIN_S))
        if not level.size or not flown[level[-1]] or height[level[-1]] < ALOFT_M:
            continue
        k = int(level[-1])
        window = (tr >= t[k]) & (tr <= t[i] + UNMET_S)
        motors = (to >= t[k]) & (to <= t[i] + UNMET_S)
        if not window.any() or not motors.any() or float(thr[window].max()) > LOW_THROTTLE:
            continue
        unmet = float((asked[window] >= UNMET_OUTPUT).sum()) * _step(tr)
        if unmet < UNMET_S or float(driven[motors].max()) > LOW_MOTOR:
            continue
        mix = log.params.get("ATC_THR_MIX_MAN")
        return [
            make_finding(
                CHECK_ID,
                Severity.WARN,
                "Attitude lost at zero throttle in STABILIZE: no authority left",
                f"At t={t[k]:.1f}s, {height[k]:.0f} m up, the throttle was at {float(thr[window].max()) * 100:.0f}%. In "
                f"{t[i] - t[k]:.1f} s the copter went from {error[k]:.0f} to {error[i]:.0f} degrees off its target, while the rate "
                f"controller asked for {float(asked[window].max()) * 100:.0f}% of full roll or pitch and no motor passed "
                f"{max(float(driven[motors].max()), 0.0) * 100:.0f}% of its range. In STABILIZE the mixer keeps only a small share of the "
                "hover thrust for attitude control when the stick is down"
                + (f" (ATC_THR_MIX_MAN {mix:.2g})" if mix is not None else "")
                + ", and at the very bottom of the stick the motors only idle, so the airflow turns the copter over.",
                recommendation="Do not close the throttle in the air in STABILIZE: descend in ALT_HOLD or LOITER, and bring the "
                "throttle stick near its middle before switching to STABILIZE. If you fly with the throttle closed, give air "
                "mode a switch (RCn_OPTION 84) and raise ATC_THR_MIX_MAN to 0.5.",
                time_start_s=float(t[k]),
                time_end_s=float(t[i]),
                message_types=["ATT", "RATE", "RCOU", "PARM"],
                samples={
                    "height_m": round(float(height[k]), 1),
                    "motor_max_share": round(float(driven[motors].max()), 2),
                    **({"atc_thr_mix_man": float(mix)} if mix is not None else {}),
                },
            )
        ]
    return []


def half_a_servo_pair(log: FlightLog) -> list[Finding]:
    """Plane: one half of a servo pair has an output and the other has none."""
    functions = {
        int(name[5:-9]): int(value)
        for name, value in log.params.items()
        if name.startswith("SERVO") and name.endswith("_FUNCTION") and name[5:-9].isdigit()
    }
    out: list[Finding] = []
    for left, right, left_name, right_name in SERVO_PAIRS:
        have = [n for n, f in functions.items() if f in (left, right)]
        if len({functions[n] for n in have}) != 1:
            continue
        is_left = functions[have[0]] == left
        here, missing = (left_name, right_name) if is_left else (right_name, left_name)
        wanted = right if is_left else left
        _, pwm = log.series("RCOU", f"C{have[0]}")
        moved = float(np.ptp(pwm)) if pwm.size else 0.0
        note = (
            f" SERVO{have[0]} moved over {moved:.0f} us in this log, so the mixer was at work and its other half had no output."
            if moved >= PAIR_MOVED_US
            else ""
        )
        out.append(
            make_finding(
                CHECK_ID,
                Severity.WARN if note else Severity.INFO,
                f"No output for the {missing}: no SERVOn_FUNCTION is {wanted}",
                f"SERVO{have[0]}_FUNCTION is {functions[have[0]]} ({here}), and no output has function {wanted} ({missing}). The "
                f"two are driven as a pair, and a half without an output does not move.{note}",
                recommendation=f"Find the output the {missing} is wired to and set its SERVOn_FUNCTION to {wanted}, then check on "
                "the ground that both move the right way.",
                message_types=["PARM", "RCOU"] if note else ["PARM"],
                samples={f"servo{have[0]}_function": float(functions[have[0]]), "moved_us": moved},
            )
        )
    return out
