# SPDX-License-Identifier: AGPL-3.0-only
"""Battery & power check.

Reads the battery message: pack voltage (``Volt``, V) and current draw
(``Curr``, A). Newer firmware logs this as ``BAT``; older firmware (Copter 3.x)
logs it as ``CURR`` with the same ``Volt``/``Curr`` fields — this check accepts
either so it works across firmware generations. ArduPilot protects the battery
with two pack-level failsafe thresholds stored as parameters:
``BATT_LOW_VOLT`` (low-battery action) and ``BATT_CRT_VOLT`` (critical/land-now
action). This check compares the measured minimum voltage against those
thresholds, looks for a sudden fast voltage collapse (a connector dropout or
brown-out signature), and reports voltage sag under heavy current as an
informational note.

All conclusions cite the concrete numbers (vmin, configured thresholds, drop
magnitude, dt) so a human can verify them against the log.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .. import ardupilot_meta as meta
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import height_over_takeoff, no_lift_spans
from .base import Check, register_check
from .util import intervals_above, make_finding, runs_above, safe_max, throttle_shares

# Per-cell voltage thresholds used to derive failsafe levels when the vehicle's
# BATT_*_VOLT parameters aren't set (LiPo: ~3.5 V/cell low, ~3.3 V/cell critical).
PER_CELL_LOW_V = 3.5
PER_CELL_CRIT_V = 3.3

# At this voltage per cell or less a pack is empty whatever its chemistry (a Li-ion cell is cut off at 2.5-2.8 V, a LiPo at
# 3.0 V), so a failsafe level under it can never act in time. 83 of the 783 forum logs have
# such a level, 61 of them the default 10.5 V on four cells or more.
CELL_EMPTY_V = 2.8
# The usual cut-off of a LiPo cell; discharging it further damages it (docs/SOURCES.md).
CELL_CUTOFF_V = 3.0
# Design choice: a critical level that nobody configured is a guess from the cell count, so a pack that stays above CELL_CUTOFF_V
# is a warning. The five forum logs (13799_0, 29258_0, 53637_0, 74176_0, 145846_0) are all labelled with another cause. A lower
# voltage later in the log is told from LATER_LOWER_V on.
LATER_LOWER_V = 0.5
CELL_FULL_V = 4.2  # LiPo; docs/SOURCES.md, CELL_CUTOFF_V
LOW_VOLTAGE_TITLE = "Battery reached low-voltage threshold"
LEVEL_NEVER_READ_TITLE = "Battery failsafe voltage is above anything the pack ever read"
LEVEL_TOO_LOW_TITLE = "Battery failsafe voltage is too low for this pack"

# Battery message names across firmware generations, in preference order.
_BATTERY_SOURCES = ("BAT", "CURR")

# Sudden-drop detector: a voltage decrease larger than this, between two
# consecutive samples spaced less than DROP_MAX_DT_S apart, looks like a
# connector dropout / brown-out rather than ordinary discharge sag.
DROP_WARN_V = 2.0  # volts lost in one fast step -> WARN ("sudden voltage drop")
DROP_CRIT_V = 4.0  # an even larger fast collapse -> CRITICAL
# Without a current sensor, a drop as the throttle rises by this share of its range within a second is load
# (design choice: 107723_3, a QuadPlane's VTOL takeoff, 0 to 0.59 with a 2.65 V step on 8 cells).
DROP_THROTTLE_RISE = 0.3
# Design choice: a pack whose median voltage from this long after its lowest point is above the low level only sagged
# (116493_0: 30.4 V at 93 A, then 36.5 V for an hour).
RECOVERED_AFTER_S = 30.0
# Design choice: two packs whose voltage steps start within this long of each other fell to one load (90510_0).
TOGETHER_S = 0.2
# A pack that gives way on a tumbling vehicle did not start the upset. Design choice: roll or pitch was more than
# DROP_TILT_DEG off its target within DROP_TILT_S before the step (consequences.py also asks for the loss of control).
DROP_TILT_DEG, DROP_TILT_S = 60.0, 5.0
DROP_MAX_DT_S = 0.5  # only consider deltas across gaps shorter than this (s)
# BATT_LOW_TIMER default (AP_BattMonitor_Params.cpp), used when the log sets 0 or none.
BATT_LOW_TIMER_DEFAULT_S = 10.0
# BATT_FS_VOLTSRC 1 (Sag_Compensated): the voltage failsafe uses the resting-voltage estimate.
FS_VOLTSRC_RESTING = 1
# Design choice: a run below a threshold at the end of an armed period counts only when it
# lasts at least this long, so the last sample or two of a crash's current spike does not.
END_RUN_MIN_S = 1.0
# A telemetry log can stop in the middle of a fall, which hides that the voltage comes back (95901_0: 14.5 V on 6S
# as the link ended, 22.8 V 3 s later in the onboard log). So a run at its end does not count once the
# craft was already this far off its attitude: the firmware's own crash angle (CRASH_CHECK_ANGLE_DEVIATION_DEG, crash_check.cpp).
END_RUN_FALL_DEG = 30.0
# Design choice: where no failsafe voltage is configured and the critical level is only estimated from the cell count,
# a pack that later in the same flight stays above the low level for this long was sagging under load, not empty: a
# warning. The forum logs with an estimated critical: 82633_0 (35 s), 101251_0 (33 s) and 82633_1 (11 s) flew on for
# 138-399 s; 25581_0, 145846_0 and 30619_0 never came back.
RECOVERED_S = 10.0
# A pack that gives way outright takes the vehicle down before the failsafe's timer runs out. Design choice: below
# COLLAPSE_CELL_V per cell for COLLAPSE_S while it still delivers COLLAPSE_A, so not an unplugged or misread pack
# (57299_0: 1.6 V per cell; no other forum log but 140954_0, whose pack gave out too).
COLLAPSE_CELL_V, COLLAPSE_S, COLLAPSE_A = 2.5, 1.5, 15.0
# A pack whose load goes away rises; one whose voltage falls with its current was cut off, and what is read is the
# capacitors behind the break running down. Design choice: from FEED_CUT_LOAD_A or more, what the
# motors of a small craft draw (esc.MIN_FLIGHT_CURRENT_A; 50267_0 hovered on 8 A), to under half of it, with the voltage under
# FEED_CUT_V of what it was for the next second (or to the end of the log). On the 331 forum logs six do (54% at
# most, three of them in the impact); the next highest keeps 95%.
FEED_CUT_V, FEED_CUT_A, FEED_CUT_LOAD_A = 0.75, 0.5, 3.0
# A second later the current is gone: what capacitors give is over by then, a collapsing pack still delivers.
FEED_CUT_LEFT_A, FEED_CUT_LEFT = 5.0, 0.25
# Without power a copter falls 40 m in 3 s. One that is still CARRIED_ON_M up then and sank slower than CARRIED_ON_MS on the
# way flew on.
CARRIED_ON_S, CARRIED_ON_M, CARRIED_ON_MS = 3.0, 2.0, 10.0
BEFORE_CUT_S = 3.0  # a connection that is opening drags the voltage down for a moment before the cut
MOT_OPTIONS_RAW_VOLTAGE = 1  # MOT_OPTIONS bit 0, BATT_RAW_VOLTAGE (AP_MotorsMulticopter.h)
FEED_CUT_TITLE = "Sudden voltage drop: the battery feed was cut"
# POWR.Flags (AP_HAL::AnalogIn::PowerStatusFlag).
PERIPH_OVERCURRENT, HIPOWER_OVERCURRENT, POWER_CHANGED = 8, 16, 32
# AP_MotorsMulticopter::get_current_limit_max_throttle: with MOT_BAT_CURR_MAX set, no more throttle than hover + (1 - hover) * MOTB.ThLimit
# reaches the motors. Design choice: reported when the throttle asked for was CAPPED_BY above that for CAPPED_S of the flight, and
# critical when the craft sank through CAPPED_RUN_S of it without a break. Two of the forum logs pass (6.3 and 7.6 s), the next has 0.7 s.
CAPPED_BY, CAPPED_S, CAPPED_RUN_S = 0.02, 2.0, 3.0
CAPPED_TITLE = "Battery current limiter held the throttle down in flight"
OVERLOAD_TITLE = "Supply of the peripheral ports overloaded in flight"

# Current (A) at or above which the pack counts as loaded.
HIGH_CURRENT_A = 20.0
# Only surface a sag INFO if the voltage falls by at least this much, and by this share, as the load comes on (design choice:
# 0.3 V of a full cell's 4.2 V; a volt is nothing on twelve cells).
SAG_MIN_V, SAG_MIN_SHARE = 1.0, 0.07
# Design choice: the load comes on when the current at least doubles within this long. The voltage of a loaded pack also falls
# all flight as it empties: over the whole flight that discharge, not the load, made up the spread.
SAG_WITHIN_S = 5.0

# Flight-controller 5 V rail (POWR.Vcc). ArduPilot's LogAnalyzer TestVCC flagged a
# minimum below 4.6 V (FAIL) and a spread above 0.3 V (WARN); the wiki says 0.10-0.15 V
# variation is normal. Evaluated over the armed window only (USB/bench power before
# arming is irrelevant).
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.0.7/Tools/LogAnalyzer/tests/TestVCC.py
# https://ardupilot.org/copter/docs/common-diagnosing-problems-using-logs.html
VCC_MIN_V = 4.6
VCC_MAX_SPREAD_V = 0.3
# Design choice: a brown-out is a rail low for at least this share of the armed time before
# the log stops armed (144427_0: 56%); a single dip as a vehicle hits the ground is not
# (145881_0: 1%, the motors cut by an RC glitch and the log ending on impact).
VCC_BROWNOUT_LOW_SHARE = 0.10
# Design choice: a rail that was healthy until then and is low in the last sample of the recording, this close to its end
# and in recorded flight, is the supply going away. POWR is logged at 10 Hz.
VCC_CUT_S = 0.5
VCC_AFTER_HIT_S = 2.0  # a hard hit this shortly before the end cut the supply
# Past 30 deg of attitude error (Copter's CRASH_CHECK_ANGLE_DEVIATION_DEG) within the last 3 s, the log ended in the
# impact and says nothing about the supply (114819_0 tumbled first; 144427_0 stopped level).
TUMBLE_LEAN_DEG, TUMBLE_S = 30.0, 3.0
# Design choice: a median outside this is not a 5 V rail reading, so skip.
VCC_PLAUSIBLE_MIN_V = 3.0
VCC_PLAUSIBLE_MAX_V = 6.0
# A reading that never moved by this much is no measurement: every rail moves with its load. Of the 52 forum logs under 4.6 V with a
# plausible reading 51 moved by 0.044 V or more in flight; 71963_0 read 3.295-3.297 V through 23 minutes (13750 samples).
VCC_FLAT_V, VCC_FLAT_SAMPLES = 0.02, 100
VCC_CORRUPT_V = (
    10.0  # design choice: of 815 forum logs one has a reading past 7 V, 655 V in a single corrupt record
)

# The servo rail (POWR.VServo) of a plane or helicopter in flight. Design choices: it gives way when it stands more than a
# quarter under its median for at least 1% of the flight, two dips or more. Of 166 forum logs of planes and helis with such a rail two do, 107073_0 (61%
# of the median, no label) and 117790_0 (70%, labelled so); the next stand at 82% (58380_0, 108942_1). A median under 4 V
# is not a servo supply that gives way but one that is not there (46015_0, 48108_0: 3.1 and 3.3 V, wandering); under 1 V nothing
# feeds the rail (29310_0, 143710_0), which is a switch or a plug and not a load.
SERVO_RAIL_MIN_V, SERVO_RAIL_OFF_V = 4.0, 1.0
SERVO_RAIL_LOW_RATIO, SERVO_RAIL_LOW_PCT = 0.75, 1.0
SERVO_RAIL_TITLE = "Servo rail voltage (VServo) dips far under its usual level in flight"

# Plausible pack-voltage range (V). Outside this the log has no real battery
# monitor or an odd scale (e.g. raw ADC reading thousands), and any "drop" is
# noise — skip power analysis rather than emit nonsense.
PLAUSIBLE_MIN_V = 4.0
PLAUSIBLE_MAX_V = 70.0

# BATT_MONITOR types that measure the pack's voltage, and of those the ones that also
# measure its current (AP_BattMonitor_Params.cpp @Values, Copter-4.6.3): 3 analog voltage
# only, 4 analog voltage and current, 5 Solo, 6 Bebop, 7/13/14/16 SMBus, 8 DroneCAN, 9 ESC
# telemetry, 15 NeoDesign, 19 Rotoye, 21 INA2XX, 22 LTC2946, 26 INA239, 28 AD7091R5. Fuel,
# generator, solar, Torqeedo, synthetic-current and scripting monitors are not judged.
VOLTAGE_MONITORS = {3, 4, 5, 6, 7, 8, 9, 13, 14, 15, 16, 19, 21, 22, 26, 28}
CURRENT_MONITORS = VOLTAGE_MONITORS - {3}
# Which of these exist depends on the monitor: pins and scales on analog ones, CURR_MULT on DroneCAN, none on
# SMBus (AP_BattMonitor_Analog.cpp, _DroneCAN.cpp). AMP_PERVLT was AMP_PERVOLT before 3.6.
VOLT_PARAMS = ("VOLT_PIN", "VOLT_MULT")
# An analog monitor's voltage is the pin's times VOLT_MULT (AP_BattMonitor_Analog::read). Design choice: from 1000 on a
# millivolt of noise reads as a volt and the pin has nothing to do with a pack. 106024_0 has 9671 and "rises" from 20 to
# 35 V whenever the motors run; the other 313 analog monitors of the forum logs have 139 or less.
ANALOG_MONITORS = {3, 4}
VOLT_MULT_NOISE = 1000.0
# A pack's voltage falls under load. Design choice: the reading is wrong when it is this much higher in flight than before the take-off, with
# this much more current, and follows the current this closely (two of 945 forum logs; 100269_0 follows it with a current that does not change).
RISE_SHARE, RISE_V, RISE_A, RISE_CORRELATION = 0.03, 0.4, 3.0, 0.8
RISE_MIN_SAMPLES = 20
RISING_VOLTAGE_TITLE = "Battery voltage rises with the current: the reading is wrong"
CURR_PARAMS = ("CURR_PIN", "AMP_PERVLT", "AMP_PERVOLT", "AMP_OFFSET", "CURR_MULT")
# Design choice: an electric multirotor cannot fly on this little current; on the 48
# benchmark logs every copter whose monitor works peaked at 6.9 A or more in flight.
DEAD_CURRENT_A = 1.0
FLIGHT_CURRENT_A = 6.9  # the least peak of those working monitors
# Design choice: the motors of a flying multirotor add more than this to the current it drew on the ground. Of the 415 battery
# monitors of the forum copters, 69 add 0.49 A or less (dead, stuck or reversed sensors) and the next adds 0.99 A.
CURRENT_RISE_A = 0.5
# Design choice: a disarmed vehicle whose current stays past this for 5 s has a current sensor that reads wrong; the
# electronics alone draw 1-2 A. Forum log 143210_0 reads 50 A before arming, every other log 2.2 A or less.
IDLE_CURRENT_A, IDLE_CURRENT_S = 5.0, 5.0
# ...judged over at least this much flight, so a hop off the ground is not enough.
DEAD_MONITOR_MIN_FLIGHT_S = 10.0
DEAD_MONITOR_HEIGHT_M = 0.5
VCC_LOW_TITLE = f"Flight-controller board voltage (Vcc) below {VCC_MIN_V:.1f} V"
VCC_UNSTABLE_TITLE = "Flight-controller board voltage (Vcc) unstable"
NO_VOLTAGE_TITLE = "Battery monitor reads no pack voltage in flight"
USED_MIN_MAH = 100.0  # design choice: a count under this is a current sensor that is not there


def _flight_current_elsewhere(log: FlightLog, src: str, inst: int) -> tuple[int, float] | None:
    """(instance, its highest current in flight) of another battery monitor that measured what a flying multirotor draws."""
    best = None
    for other in log.instances(src):
        t, curr = log.series(src, "Curr", other)
        flying = log.flying_mask(t)
        if other == inst or flying is None or not flying.any():
            continue
        most = float(np.nanmax(curr[flying], initial=0.0))
        if most >= FLIGHT_CURRENT_A and (best is None or most > best[1]):
            best = other, most
    return best


def _and_params(log: FlightLog, prefix: str, *names: str) -> str:
    """`` and BATT_VOLT_PIN / BATT_VOLT_MULT``: those of ``names`` this log's monitor has, or nothing."""
    have = [prefix + n for n in names if prefix + n in log.params]
    return f" and {' / '.join(have)}" if have else ""


def _used_of_pack(log: FlightLog, src: str, inst: int, t: float) -> str:
    """ " The monitor had counted 3660 of the 5000 mAh ..." when a current monitor ran, else nothing."""
    from ..profile import BATT_CAPACITY_DEFAULT  # late: profile imports the checks

    tc, used = log.series(src, "CurrTot", inst)
    before = used[tc <= t]
    if not before.size or before[-1] < USED_MIN_MAH:
        return ""
    name = f"BATT{'' if inst == 0 else inst + 1}_CAPACITY"
    pack = log.params.get(name)
    of = f" of the {pack:.0f}" if pack and pack != BATT_CAPACITY_DEFAULT else ""
    return f" The monitor had counted {before[-1]:.0f}{of} mAh by then" + (f" ({name})." if of else ".")


def _current_rise(log: FlightLog, src: str, inst: int) -> tuple[float, float] | None:
    """(median on the ground, 95th percentile in the air) of a monitor's current, None when either is not logged."""
    t, amps = log.series(src, "Curr", inst)
    flying = log.flying_mask(t)
    if flying is None or not np.isfinite(amps[flying]).any() or not np.isfinite(amps[~flying]).any():
        return None
    return float(np.nanmedian(amps[~flying])), float(np.nanpercentile(amps[flying], 95))


def _last_under(log: FlightLog, t: np.ndarray, v: np.ndarray, level: float, since: float) -> float:
    """The last sample in flight at or below ``level`` in the armed interval of ``since``, before the supply was back above it
    for RECOVERED_S: when a low supply was over."""
    stop = next((b for a, b in log.armed_intervals() if a <= since <= b), since)
    under = (t >= since) & (t <= stop) & (v <= level)
    if (flying := log.flying_mask(t)) is not None:
        under &= flying
    low = np.array([since, *t[under]])
    back = np.flatnonzero(np.diff(low) > RECOVERED_S)
    return float(low[back[0]] if back.size else low[-1])


@register_check
class PowerCheck(Check):
    id = "power"
    title = "Battery & power"
    category = "power"
    requires = set()  # resolved dynamically in applicable() (BAT/CURR and/or POWR)
    description = (
        "Per-battery voltage vs failsafe thresholds, sudden brown-out drops and sag under load (BAT/CURR), "
        "plus flight-controller board voltage (POWR.Vcc)."
    )

    def _source(self, log: FlightLog) -> str | None:
        """The battery message present in this log (BAT preferred, else CURR)."""
        for name in _BATTERY_SOURCES:
            if log.has(name):
                return name
        return None

    def applicable(self, log: FlightLog) -> tuple[bool, str | None]:
        if self._source(log) is None and not log.has("POWR"):
            return False, "no battery (BAT/CURR) or board power (POWR) message logged"
        return True, None

    def run(self, log: FlightLog) -> list[Finding]:
        from .motors import no_lift_finding, pack_gives_way

        no_lift = no_lift_finding(log, self.id) if pack_gives_way(log) else None
        findings: list[Finding] = [no_lift] if no_lift else []
        src = self._source(log)
        if src is not None:
            # Every battery monitor is its own pack with its own failsafe params
            # (BATT_* for the first, BATT2_* for the second, ...): judging a 2S
            # payload battery against the 4S main pack's thresholds is meaningless.
            insts = log.instances(src)
            for inst in insts:
                found = self._dead_monitor_findings(log, src, inst) + self._idle_current_findings(
                    log, src, inst
                )
                # Guard against monitors with no real sensor / an odd voltage scale.
                _, volts = log.series(src, "Volt", inst)
                med = float(np.median(volts)) if volts.size else None
                plausible = med is None or PLAUSIBLE_MIN_V <= med <= PLAUSIBLE_MAX_V
                noise = self._noise_voltage_finding(log, src, inst) or self._rising_voltage_finding(
                    log, src, inst
                )
                if noise is not None:
                    found.append(noise)
                elif plausible and not any(f.title == NO_VOLTAGE_TITLE for f in found):
                    found += (
                        self._min_voltage_findings(log, src, inst)
                        + self._sudden_drop_findings(log, src, inst)
                        + self._sag_findings(log, src, inst)
                    )
                for f in found:
                    if inst:  # the texts name the first monitor's settings
                        own = f"BATT{inst + 1}_"
                        f.explanation = re.sub(r"\bBATT_", own, f.explanation)
                        f.recommendation = f.recommendation and re.sub(r"\bBATT_", own, f.recommendation)
                    if len(insts) > 1:
                        f.title += f" (battery {inst + 1})"
                        f.evidence.samples["battery_instance"] = inst
                    findings.append(f)
        _packs_fell_together(findings)
        notes = [f for f in findings if f.title.startswith(LEVEL_TOO_LOW_TITLE)]
        for f in notes[1:]:
            findings.remove(f)
        if notes[1:]:
            others = ", ".join(str(int(f.evidence.samples["battery_instance"]) + 1) for f in notes[1:])
            notes[0].explanation += f" The same goes for battery {others}."
        findings.extend(self._vcc_findings(log))
        findings.extend(_servo_rail_findings(log))
        findings.extend(_capped_findings(log))
        # Behind an opened feed the board itself runs down, and its flags with it (97012_0).
        if not any(f.title.startswith(FEED_CUT_TITLE) for f in findings):
            findings.extend(_overload_findings(log))
        return findings

    # -- a monitor that does not read the flight pack --------------------------

    def _dead_monitor_findings(self, log: FlightLog, src: str, inst: int) -> list[Finding]:
        """A configured battery monitor reading no voltage or no current while a multirotor flew."""
        if log.meta.vehicle_kind != "copter":
            return []  # a plane glides, a heli may run on fuel: low current proves nothing
        prefix = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
        kind = log.params.get(prefix + "MONITOR")
        if kind is None or int(kind) not in VOLTAGE_MONITORS:
            return []
        t, (volts, curr) = log.series_many(src, ["Volt", "Curr"], inst)
        flying = log.flying_mask(t)
        if flying is None or t.size < 2:
            return []
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0 or flying.sum() * dt < DEAD_MONITOR_MIN_FLIGHT_S:
            return []
        # On the ground idling motors draw next to nothing, and ones that do not start at full throttle draw nothing.
        height = height_over_takeoff(log, t)
        if (height is not None and float(height.max()) < DEAD_MONITOR_HEIGHT_M) or no_lift_spans(log):
            return []
        v, c = volts[flying], curr[flying]
        label = f"{prefix}MONITOR={int(kind)}"
        span = (float(t[flying][0]), float(t[flying][-1]))
        if np.isfinite(v).any() and float(np.nanpercentile(v, 95)) < PLAUSIBLE_MIN_V:
            vmax = float(np.nanmax(v))
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    NO_VOLTAGE_TITLE,
                    f"While the vehicle flew ({flying.sum() * dt:.0f} s) the battery monitor ({label}) read at most "
                    f"{vmax:.2f} V, which no flying pack gives: it is not measuring the flight battery. The voltage "
                    "failsafe and the voltage compensation of the motor output have nothing to work with.",
                    recommendation=(
                        f"Check the power module's wiring{_and_params(log, prefix, *VOLT_PARAMS)}, then compare "
                        "the reading with a multimeter on the pack."
                    ),
                    time_start_s=span[0],
                    time_end_s=span[1],
                    message_types=[src],
                    samples={"max_volt": round(vmax, 2)},
                )
            ]
        if (
            int(kind) in CURRENT_MONITORS
            and np.isfinite(c).any()
            and float(np.nanmax(np.abs(c))) < DEAD_CURRENT_A
        ):
            cmax = float(np.nanmax(c))
            measured = _flight_current_elsewhere(log, src, inst)
            if measured is not None:
                other, amps = measured
                own = ", ".join(n for n in (f"{prefix}LOW_MAH", f"{prefix}CRT_MAH") if n in log.params)
                return [
                    make_finding(
                        self.id,
                        Severity.INFO,
                        "Battery monitor reads no current in flight",
                        f"While the vehicle flew ({flying.sum() * dt:.0f} s) this monitor ({label}) never showed more than "
                        f"{cmax:.2f} A. Battery {other + 1} measured the flight current, up to {amps:.0f} A, so the current is on "
                        f"record; only what counts on this monitor alone {f'({own}) ' if own else ''}has nothing to work with.",
                        recommendation="Nothing to do if no motor draws its current through this monitor; otherwise check its current "
                        f"wiring{_and_params(log, prefix, *CURR_PARAMS)}.",
                        time_start_s=span[0],
                        time_end_s=span[1],
                        message_types=[src],
                        samples={"max_curr": round(cmax, 3), "other_max_curr": round(amps, 1)},
                    )
                ]
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    "Battery monitor reads no current in flight",
                    f"While the vehicle flew ({flying.sum() * dt:.0f} s) the battery current ({src}.Curr, {label}) never "
                    f"exceeded {cmax:.2f} A. A flying multirotor draws several amps, so the current sensor is not "
                    "measuring the flight current: consumed mAh and the capacity failsafe (BATT_LOW_MAH / "
                    "BATT_CRT_MAH), current-based compass compensation (COMPASS_MOTCT=2) and the MOT_BAT_CURR_MAX "
                    "limit all work from a wrong number.",
                    recommendation=(
                        f"Check the power module's current wiring{_and_params(log, prefix, *CURR_PARAMS)}, then "
                        "calibrate the current against a known load."
                    ),
                    time_start_s=span[0],
                    time_end_s=span[1],
                    message_types=[src],
                    samples={"max_curr": round(cmax, 3)},
                )
            ]
        if int(kind) not in CURRENT_MONITORS or self._idle_current_findings(log, src, inst):
            return []
        # 145200_2: armed five times without a landed flag, and the motors never got any throttle.
        if (shares := throttle_shares(log)) and max(float(np.nanmax(s)) for _, _, s in shares) <= 0.0:
            return []
        rises = {i: _current_rise(log, src, i) for i in log.instances(src)}
        # Another pack or monitor may carry the motors, and this one only the electronics.
        if any(r is None or r[1] - r[0] >= CURRENT_RISE_A for r in rises.values()):
            return []
        rise = rises[inst]
        assert rise is not None
        used = [n for n in (prefix + "LOW_MAH", prefix + "CRT_MAH", "MOT_BAT_CURR_MAX") if log.params.get(n)]
        if log.params.get("COMPASS_MOTCT") == 2:
            used.append("COMPASS_MOTCT")
        return [
            make_finding(
                self.id,
                Severity.WARN if used else Severity.INFO,
                # Not "Battery ...": dedupe would merge it with a battery failsafe and make it critical.
                "Current sensor does not follow the motors in flight",
                f"On the ground the battery current ({src}.Curr, {label}) stood at {rise[0]:.1f} A, and for 95% of the "
                f"{flying.sum() * dt:.0f} s in the air it was {rise[1]:.1f} A or less (median {np.nanmedian(c):.1f} A). Motors "
                "that carry a multirotor draw several amps more than standing ones, so the sensor is not measuring their "
                "current and the consumed mAh are wrong. "
                + (
                    f"This vehicle acts on that number: {', '.join(used)} cannot work as set."
                    if used
                    else "Nothing on this vehicle acts on it; a capacity failsafe (BATT_LOW_MAH) would not work."
                ),
                recommendation=(
                    f"Check the power module's current wiring{_and_params(log, prefix, *CURR_PARAMS)}, then "
                    "calibrate the current against a known load."
                ),
                time_start_s=span[0],
                time_end_s=span[1],
                message_types=[src],
                samples={
                    "ground_curr": round(rise[0], 2),
                    "flight_curr_p95": round(rise[1], 2),
                    "flight_curr_median": round(float(np.nanmedian(c)), 2),
                },
            )
        ]

    def _noise_voltage_finding(self, log: FlightLog, src: str, inst: int) -> Finding | None:
        """An analog monitor scaled up so far that its voltage is noise."""
        name = ("BATT_" if inst == 0 else f"BATT{inst + 1}_") + "VOLT_MULT"
        mult = log.params.get(name)
        if log.params.get(name.replace("VOLT_MULT", "MONITOR")) not in ANALOG_MONITORS:
            return None
        if mult is None or abs(mult) < VOLT_MULT_NOISE:
            return None
        return make_finding(
            self.id,
            Severity.WARN,
            "Battery voltage is not a measurement: the scale is far too large",
            f"{name} is {mult:.0f}; ArduPilot's documentation gives 10.1 and 12.02 for common power modules. One millivolt of noise on the pin then reads as "
            f"{abs(mult) / 1000:.1f} V, so the logged voltage ({src}.Volt) says nothing about the pack and is not judged here. "
            "The voltage failsafe and the voltage compensation of the motor output work from the same number.",
            recommendation=f"Set {name} and {name.replace('MULT', 'PIN')} for your power module, then compare the reading with a "
            "multimeter on the pack.",
            # A property of the sensor, not an event: no time.
            message_types=[src, "PARM"],
            samples={"volt_mult": round(mult, 1)},
        )

    def _rising_voltage_finding(self, log: FlightLog, src: str, inst: int) -> Finding | None:
        """A voltage that goes up when the motors draw current: the two readings disturb each other."""
        t, (volts, curr) = log.series_many(src, ["Volt", "Curr"], inst)
        flying = log.flying_mask(t)
        if flying is None or not flying.any():
            return None
        ok = np.isfinite(volts) & np.isfinite(curr)
        before = ok & (t < t[flying][0])
        flight = ok & flying
        if min(before.sum(), flight.sum()) < RISE_MIN_SAMPLES:
            return None
        rest, load = float(np.median(volts[before])), float(np.median(volts[flight]))
        idle, drawn = float(np.median(curr[before])), float(np.median(curr[flight]))
        if load - rest < max(RISE_V, RISE_SHARE * rest) or rest < PLAUSIBLE_MIN_V:
            return None
        both = before | flight
        # A current that does not answer to the motors is dead too: their outputs tell the load then (32115_0).
        dead = drawn - idle < RISE_A
        drive = curr
        if dead:
            from .motors import MotorsCheck

            motors, _ = MotorsCheck._motor_channels(log)
            to, outputs = log.series_many("RCOU", [m for m in motors if m in log.fields("RCOU")])
            if to.size < 2 or float(np.max(curr[both])) >= FLIGHT_CURRENT_A:
                return None
            drive = np.interp(t, to, np.mean(outputs, axis=0))
        if np.ptp(drive[both]) <= 0 or np.corrcoef(volts[both], drive[both])[0, 1] < RISE_CORRELATION:
            return None
        prefix = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
        return make_finding(
            self.id,
            Severity.WARN,
            RISING_VOLTAGE_TITLE.replace("current", "motor outputs") if dead else RISING_VOLTAGE_TITLE,
            f"Before the take-off the battery read {rest:.1f} V at {idle:.1f} A, in flight {load:.1f} V at {drawn:.1f} A"
            + (", and it went up and down with the motor outputs" if dead else "")
            + ". A pack's voltage falls when current is drawn, it never rises, so "
            + (
                "the voltage input does not measure the pack; swapped voltage and current wires or pins do this."
                if dead
                else "the power module's voltage and current signals disturb each other or its ground is poor."
            )
            + f" The logged voltage ({src}.Volt) says nothing about the pack and is not judged here; the voltage failsafe and the voltage "
            "compensation of the motor output work from the same number.",
            recommendation=f"Replace the power module or its cable and check the ground connection{_and_params(log, prefix, *VOLT_PARAMS)}, then compare "
            "the reading with a multimeter on the pack, standing and with the motors running.",
            # A property of the sensor, not an event: no time.
            message_types=[src],
            samples={
                "volt_before": round(rest, 2),
                "volt_in_flight": round(load, 2),
                "curr_before": round(idle, 1),
                "curr_in_flight": round(drawn, 1),
            },
        )

    def _idle_current_findings(self, log: FlightLog, src: str, inst: int) -> list[Finding]:
        """A current sensor that reads a load while the vehicle is disarmed."""
        prefix = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
        if int(log.params.get(prefix + "MONITOR") or 0) not in CURRENT_MONITORS:
            return []
        t, curr = log.series(src, "Curr", inst)
        armed = log.armed_mask(t)
        if armed is None or t.size < 2 or not log.has("RCOU"):
            return []
        idle = curr[~armed]
        if idle.size * float(np.median(np.diff(t))) < IDLE_CURRENT_S:
            return []
        low, typical = float(np.nanpercentile(idle, 10)), float(np.nanmedian(idle))
        if low < IDLE_CURRENT_A:
            return []
        return [
            make_finding(
                self.id,
                Severity.WARN,
                f"Battery monitor reads {typical:.0f} A while disarmed",
                f"With the motors stopped the battery current ({src}.Curr, {prefix}MONITOR) stood at {typical:.1f} A; the "
                "electronics alone draw an amp or two. The current sensor reads wrong, so the consumed mAh and the "
                "capacity failsafe built on them are wrong too, and so is anything scaled by current.",
                recommendation=(
                    f"Check the current sensor's wiring{_and_params(log, prefix, *CURR_PARAMS)}: disarmed the reading "
                    "must be near zero. Then calibrate against a known load."
                ),
                # A property of the sensor, not an event: no time.
                message_types=[src],
                samples={"idle_curr": round(typical, 1)},
            )
        ]

    # -- flight-controller board voltage (POWR.Vcc) ---------------------------

    def _vcc_findings(self, log: FlightLog) -> list[Finding]:
        times, vcc = log.series("POWR", "Vcc")
        armed = log.armed_mask(times)
        if armed is not None:
            times, vcc = times[armed], vcc[armed]
        # No 5 V rail reads that high and the board lives on: a corrupt record (forum log 11283_0: one of 655 V).
        times, vcc = times[vcc <= VCC_CORRUPT_V], vcc[vcc <= VCC_CORRUPT_V]
        if vcc.size < 2:
            return []
        med = float(np.median(vcc))
        if not VCC_PLAUSIBLE_MIN_V <= med <= VCC_PLAUSIBLE_MAX_V:
            return []  # not a 5 V rail reading (unpowered sensor / other scale)
        vmin, vmax = float(np.min(vcc)), float(np.max(vcc))
        spread = vmax - vmin
        if spread < VCC_FLAT_V and vcc.size >= VCC_FLAT_SAMPLES:
            return []  # the board does not measure its supply
        t_min = float(times[int(np.argmin(vcc))])
        samples = {"min_vcc": round(vmin, 3), "max_vcc": round(vmax, 3), "spread_v": round(spread, 3)}
        if vmin < VCC_MIN_V:
            # LogAnalyzer's FAIL level, which this project reports as WARN (as for PM long loops).
            # A low rail and a recording that then stops while armed is the brown-out itself: the
            # autopilot lost its supply in flight.
            from ..timeline import (
                ended_after_landing,
                hard_hits,
                log_ended_armed,
            )  # local: timeline imports the checks package

            low_share = float(np.mean(vcc < VCC_MIN_V))
            browned_out = (
                log_ended_armed(log)
                and low_share >= VCC_BROWNOUT_LOW_SHARE
                and not _ended_tumbling(log)
                and not ended_after_landing(log)
            )
            flying = log.flying_mask(times[-1:])
            # A log without arming records cannot say how it ended, but the falling rail can.
            cut_off = (
                med >= VCC_MIN_V > float(vcc[-1])
                and (log.meta.duration_s or np.inf) - float(times[-1]) <= VCC_CUT_S
                and log.flight_state_logged
                and flying is not None
                and bool(flying[-1])
                and not any(hit > float(times[-1]) - VCC_AFTER_HIT_S for hit in hard_hits(log))
                and not _ended_tumbling(log)
                and not ended_after_landing(log)
            )
            if cut_off:
                healthy = np.flatnonzero(vcc >= VCC_MIN_V)
                t_min = min(t_min, float(times[healthy[-1] + 1]))
            return [
                make_finding(
                    self.id,
                    Severity.CRITICAL if browned_out or cut_off else Severity.WARN,
                    "Flight-controller board voltage (Vcc) low, then the log stopped in flight"
                    if browned_out or cut_off
                    else VCC_LOW_TITLE,
                    f"The flight controller's board supply (POWR.Vcc) fell to {vmin:.2f} V while armed "
                    f"(median {med:.2f} V), below the {VCC_MIN_V:.1f} V minimum ArduPilot's LogAnalyzer "
                    "applied."
                    + (
                        f" The rail sat below {VCC_MIN_V:.1f} V for {low_share * 100:.0f}% of the armed time and the "
                        "recording then stopped while still armed: the signature of the autopilot browning "
                        "out (losing its supply) in flight."
                        if browned_out
                        else f" It stood at {float(vcc[-1]):.2f} V in the last sample of the recording, which "
                        "ended with the vehicle in the air and not tumbling: the autopilot lost its supply in flight."
                        if cut_off
                        else " A 5 V rail running this low leaves little margin before the autopilot or "
                        "its sensors brown out."
                    ),
                    recommendation=(
                        "Check the power module / BEC feeding the autopilot and the servo rail; avoid powering "
                        "servos or peripherals from the same regulator."
                    ),
                    time_start_s=t_min,
                    time_end_s=float(times[-1])
                    if cut_off
                    else _last_under(log, times, vcc, VCC_MIN_V, t_min),
                    message_types=["POWR"],
                    samples={**samples, "min_threshold_v": VCC_MIN_V, "low_share": round(low_share, 2)},
                )
            ]
        if spread > VCC_MAX_SPREAD_V:

            def first_moved(v: np.ndarray) -> int:
                return int(np.argmax(np.maximum.accumulate(v) - np.minimum.accumulate(v) > VCC_MAX_SPREAD_V))

            moved = (float(times[first_moved(vcc)]), float(times[-1 - first_moved(vcc[::-1])]))
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    VCC_UNSTABLE_TITLE,
                    f"The board supply (POWR.Vcc) varied by {spread:.2f} V while armed ({vmin:.2f}-{vmax:.2f} V), "
                    f"more than {VCC_MAX_SPREAD_V:.1f} V. Variations of 0.10-0.15 V are normal; larger ripple "
                    "suggests other devices sharing the autopilot's supply are dragging it down. "
                    f"The lowest point came at t={t_min:.1f}s.",
                    recommendation="Give the autopilot a dedicated, adequately rated 5 V supply (power module/BEC).",
                    # From when the rail had moved that far to when it last did.
                    time_start_s=min(moved),
                    time_end_s=max(moved),
                    message_types=["POWR"],
                    samples={**samples, "spread_threshold_v": VCC_MAX_SPREAD_V},
                )
            ]
        return []

    # -- minimum voltage vs configured failsafe thresholds -------------------

    def _min_voltage_findings(self, log: FlightLog, src: str, inst: int = 0) -> list[Finding]:
        times, volts = log.series(src, "Volt", inst)
        all_volts = volts  # the resting peak, for the cell-count estimate
        if volts.size == 0:
            return []
        crt, low, source = self._thresholds(log, all_volts, inst)
        floor = _compensation_floor(log, safe_max(all_volts), inst)
        timer = float(log.params.get("BATT_LOW_TIMER" if inst == 0 else f"BATT{inst + 1}_LOW_TIMER", 0.0))
        if timer <= 0.0:
            # 0 turns the firmware's voltage failsafe off; still require the default hold.
            timer = BATT_LOW_TIMER_DEFAULT_S

        # Each armed period on its own: a monitor reads 0 V before the pack is connected,
        # the failsafe acts on flight, and a run must not span a disarmed gap.
        if log.never_armed:
            return []
        segments = log.armed_intervals() or [(-np.inf, np.inf)]
        # While a pack is cut off (_feed_cuts) it reads empty, whatever charge it holds.
        cut_at = {cut - 1e-6 for cut, _ in _feed_cuts(log, src, inst)}
        for cut, back in _feed_cuts(log, src, inst):
            segments = [
                (a, b) for s, e in segments for a, b in ((s, min(e, cut - 1e-6)), (max(s, back), e)) if a < b
            ]
        # The firmware's load-compensated resting voltage, when logged.
        # The failsafe uses MAX(Volt, VoltR) (voltage_resting_estimate()); 4.1+ logs the raw estimate,
        # which stays 0 without a current sensor.
        t_rest, v_rest = None, None
        if "VoltR" in log.fields(src):
            t_rest, (v_raw, v_r) = log.series_many(src, ["Volt", "VoltR"], inst)
            v_rest = np.fmax(v_raw, v_r)

        # BATT_FS_VOLTSRC 1: the failsafe judges the sag-compensated resting voltage, not the raw one
        # (AP_BattMonitor_Backend::update_failsafes).
        volt_src = log.params.get("BATT_FS_VOLTSRC" if inst == 0 else f"BATT{inst + 1}_FS_VOLTSRC")
        what = "Pack voltage"
        if (
            volt_src is not None
            and int(volt_src) == FS_VOLTSRC_RESTING
            and t_rest is not None
            and v_rest is not None
        ):
            times, volts = t_rest, v_rest
            what = (
                f"The resting voltage the failsafe judges (BATT_FS_VOLTSRC {FS_VOLTSRC_RESTING}, BAT.VoltR)"
            )

        def rested_below(start: float, end: float, level: float) -> bool:
            """Whether the resting voltage also reached ``level`` in the run (True when not logged)."""
            if t_rest is None or v_rest is None:
                return True
            m = (t_rest >= start) & (t_rest <= end) & np.isfinite(v_rest)
            return not m.any() or float(np.min(v_rest[m])) <= level

        def held_run(
            level: float, times: np.ndarray = times, volts: np.ndarray = volts
        ) -> tuple[float, float, float] | None:
            """(start, time of the minimum, minimum) of the first run the failsafe would act on.

            AP_BattMonitor triggers when the voltage stays at or below a threshold for
            BATT_LOW_TIMER seconds (AP_BattMonitor_Backend::update_failsafes), so a sag under
            load that recovers sooner does not count. A run of at least END_RUN_MIN_S that is
            still below the threshold when the armed period ends counts too: the pack gave
            out before the timer could expire. That run needs the resting voltage (VoltR)
            below the threshold as well when it is logged; otherwise it is a sag under load
            cut short by the end of the log.
            """
            for a, b in segments:
                inside = (times >= a) & (times <= b)
                t, v = times[inside], volts[inside]
                if t.size == 0:
                    continue
                in_flight = log.flying_mask(t)
                for run in intervals_above(t, -v, -level - 1e-9):
                    in_run = (t >= run.start_s) & (t <= run.end_s)
                    if in_flight is not None:
                        in_run &= in_flight
                    # A reading that was low only on the ground, before the take-off or after the landing, cost no flight.
                    if not in_run.any():
                        continue
                    held = run.duration_s >= timer
                    at_end = (
                        float(t[-1]) - run.end_s < 1.0
                        and run.duration_s >= (BEFORE_CUT_S if b in cut_at else END_RUN_MIN_S)
                        and rested_below(run.start_s, run.end_s, level)
                        and not (log.is_telemetry and lean_error_before(log, run.start_s) > END_RUN_FALL_DEG)
                    )
                    if held or at_end:
                        i = int(np.argmin(np.where(in_run, v, np.inf)))
                        return float(t[in_run][0]), float(t[i]), float(v[i])
            return None

        def collapsed_run() -> tuple[float, float, float] | None:
            """The first run in which the pack collapsed under load, however short of the failsafe's timer."""
            cells = meta.estimate_cells(safe_max(all_volts), log.params)
            if cells is None or "Curr" not in log.fields(src):
                return None
            t, (v, amps) = log.series_many(src, ["Volt", "Curr"], inst)
            armed = log.armed_mask(t)
            down = (
                (v < cells * COLLAPSE_CELL_V) & (amps >= COLLAPSE_A) & (armed if armed is not None else True)
            )
            for run in intervals_above(t, down.astype(float), 0.5, min_duration_s=COLLAPSE_S):
                i = int(np.argmin(np.where((t >= run.start_s) & (t <= run.end_s), v, np.inf)))
                return run.start_s, float(t[i]), float(v[i])
            return None

        crt_run = (held_run(float(crt)) or collapsed_run()) if crt is not None else None
        still_under: float | None = None
        came_back = False
        # The mixer judges the resting estimate, unless MOT_OPTIONS asks for the raw voltage (AP_Motors_Thrust_Linearization.cpp).
        raw = int(log.param("MOT_OPTIONS", "Q_M_OPTIONS") or 0) & MOT_OPTIONS_RAW_VOLTAGE
        judged = (times, volts) if t_rest is None or v_rest is None or raw else (t_rest, v_rest)
        if (
            crt_run is None
            and floor is not None
            and (crt is None or crt < floor)
            and (run := held_run(floor, *judged))
        ):
            # It stayed down there, with short rises as the throttle eased, to the last sample under the level.
            tj, vj = judged
            flown = log.flying_mask(tj)
            flown = np.ones(tj.size, dtype=bool) if flown is None else flown
            for cut, back in _feed_cuts(log, src, inst):
                flown = flown & ~((tj >= cut) & (tj < back))
            under = tj[(vj <= floor) & flown]
            crt_run, still_under = run, float(under[-1]) if under.size else run[1]
            if judged[0] is t_rest:
                what = "The resting voltage (BAT.VoltR)"
            t_c, amps = log.series(src, "Curr", inst)
            if t_c.size and flown.any():  # a pack rests with the motors stopped, as in a wreck
                amps = np.interp(tj, t_c, amps)
                flown = flown & (amps >= 0.5 * float(np.median(amps[flown])))
            last = vj[flown & (tj > (tj[flown][-1] if flown.any() else 0.0) - RECOVERED_S)]
            came_back = last.size > 0 and float(np.median(last)) > floor
            crt, source = (
                floor,
                (
                    f"{log.param_name('MOT_BAT_VOLT_MIN', 'Q_M_BAT_VOLT_MIN')}: below it the firmware no longer makes up for "
                    "the falling voltage, so every motor gives less than it is asked for; the battery failsafe is set lower"
                ),
            )
        low_run = held_run(float(low)) if low is not None and crt_run is None else None
        held = crt_run or low_run
        peak = safe_max(all_volts)
        # The fewest cells that fit the pack: with more, each would be lower still.
        fewest = math.ceil(peak / meta.CELL_V_MAX) if peak and meta.estimate_cells(peak) else 0
        if held is None:
            level = max(crt or 0.0, low or 0.0)
            if not source.startswith("configured") or level >= fewest * CELL_EMPTY_V:
                return []
            return [
                self._low_level_finding(
                    log, src, inst, level, fewest, held_run(fewest * CELL_CUTOFF_V), times, volts
                )
            ]
        t_start, t_at_min, vmin = held
        level = float((crt if crt_run is not None else low) or 0.0)
        if peak and fewest and level > fewest * meta.CELL_V_MAX:
            prefix = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
            return [
                make_finding(
                    self.id,
                    Severity.WARN,
                    LEVEL_NEVER_READ_TITLE,
                    f"The voltage stood below {level:.1f} V ({source}) from t={t_start:.1f}s, but it never read more than "
                    f"{peak:.1f} V in the whole log, on the ground included. A full pack of the {fewest} cells that fit this "
                    f"reading has {fewest * CELL_FULL_V:.1f} V. So the level does not tell whether the pack was empty: either the "
                    "voltage scale is wrong, or the settings are for a pack with more cells. The voltage failsafe is due from the "
                    "first seconds, and the voltage compensation of the motors works from the same number.",
                    recommendation=f"Measure the pack with a multimeter. If it differs from {src}.Volt, correct {prefix}VOLT_MULT "
                    f"(and {prefix}VOLT_PIN); if it agrees, set {prefix}LOW_VOLT, {prefix}CRT_VOLT, MOT_BAT_VOLT_MAX and "
                    "MOT_BAT_VOLT_MIN for this pack's cell count.",
                    time_start_s=t_start,
                    time_end_s=_last_under(log, times, volts, level, t_at_min),
                    message_types=[src, "PARM"],
                    samples={"max_volt": round(peak, 2), "failsafe_volt": round(level, 2)},
                )
            ]

        # Critical takes precedence over low.
        if crt_run is not None:
            assert crt is not None
            # The deepest voltage from there on, whichever run it is in.
            deepest = min(
                (
                    float(volts[m].min())
                    for a, b in segments
                    if (m := (times >= max(a, t_start)) & (times <= b)).any()
                ),
                default=vmin,
            )
            per_cell = meta.least_cell_voltage(deepest, safe_max(all_volts), log.params)
            cells = meta.estimate_cells(safe_max(all_volts), log.params)
            healthy = per_cell is not None and per_cell > PER_CELL_LOW_V
            guessed = source.startswith("derived")
            spent = not (guessed and cells and deepest / cells > CELL_CUTOFF_V)
            recovered = 0.0
            if not healthy and guessed and low is not None and held_run(float(crt)):
                for a, b in segments:
                    later = (times >= max(a, t_at_min)) & (times <= b)
                    if (flying := log.flying_mask(times)) is not None:
                        later &= flying  # a pack rests after a crash too
                    runs = intervals_above(times[later], volts[later], float(low), min_duration_s=RECOVERED_S)
                    recovered = max([recovered, *(r.duration_s for r in runs)])
                flown = times[log.flying_mask(times)] if log.flying_mask(times) is not None else times
                if (
                    flown.size
                    and float(np.median(volts[(times > flown[-1] - RECOVERED_S) & (times <= flown[-1])]))
                    <= crt
                ):
                    recovered = 0.0  # it ended the flight empty
            if recovered:
                return [
                    make_finding(
                        self.id,
                        Severity.WARN,
                        "Battery sagged below the critical voltage under load",
                        f"{what} fell to {vmin:.2f} V under load, below the critical-voltage level ({crt:.2f} V, {source}), then "
                        f"came back above {low:.2f} V and stayed there for {recovered:.0f} s. The pack was "
                        "not empty: it cannot hold its voltage at that current.",
                        recommendation="Use a pack with a higher discharge rating or more capacity, warm it before the flight, and "
                        "check the resistance of its cells and connectors."
                        + (
                            " Set BATT_LOW_VOLT and BATT_CRT_VOLT for this pack; "
                            "BATT_FS_VOLTSRC 1 makes the failsafe judge the sag-compensated voltage."
                            if "FS_BATT_VOLTAGE"
                            not in log.params  # the only level of firmware before BATT_LOW_VOLT
                            else " Set FS_BATT_VOLTAGE for this pack."
                        ),
                        time_start_s=t_start,
                        time_end_s=_last_under(log, times, volts, float(crt), t_at_min),
                        message_types=[src],
                        samples={
                            "min_volt": round(vmin, 2),
                            "crit_volt": round(float(crt), 2),
                            "recovered_s": round(recovered, 1),
                        },
                    )
                ]
            return [
                make_finding(
                    self.id,
                    Severity.WARN if healthy or came_back or not spent else Severity.CRITICAL,
                    "Battery reached critical voltage",
                    f"{what} fell to {vmin:.2f} V, at or below the critical-voltage level ({crt:.2f} V, {source}). "
                    + (f"It went down to {deepest:.2f} V later. " if vmin - deepest >= LATER_LOWER_V else "")
                    + (
                        f"The pack was not empty: it never went below {per_cell:.2f} V per cell under load, and a LiPo is "
                        f"low at about {PER_CELL_LOW_V:.1f} V. The level is set too high for this pack, so the failsafe "
                        "can fire in the middle of a good flight."
                        if healthy
                        else f"The pack was nearly empty, but it stayed above {CELL_CUTOFF_V:.1f} V per cell, the usual cut-off of a LiPo, "
                        "so it still carried the flight."
                        if not spent
                        else "At this point ArduPilot's critical battery action (typically land/RTL) is warranted; flying "
                        "below it risks an in-air power loss."
                    ),
                    recommendation="Set the critical voltage from the pack's cell count (about "
                    f"{PER_CELL_CRIT_V:.1f} V per cell), below the low level."
                    if healthy
                    else "Land at once at this voltage. Before flying again recharge the pack and check its cells, its connectors and "
                    "whether it can deliver this current."
                    + (
                        ""
                        if not cells or "configured" in source
                        else f" Set FS_BATT_VOLTAGE to about {cells * PER_CELL_LOW_V:.1f} V ({cells} cells)"
                        # At 0 the firmware only sends a message (ArduCopter 3.5 events.cpp failsafe_battery_event).
                        + (
                            ", and FS_BATT_ENABLE to 1 (land) or 2 (RTL)."
                            if log.params.get("FS_BATT_ENABLE") == 0
                            else "."
                        )
                        if "FS_BATT_VOLTAGE" in log.params  # firmware before BATT_LOW_VOLT
                        else f" Set BATT_LOW_VOLT and BATT_CRT_VOLT to about {cells * PER_CELL_LOW_V:.1f} and {cells * PER_CELL_CRIT_V:.1f} V "
                        f"({cells} cells), with an action for each (BATT_FS_LOW_ACT, BATT_FS_CRT_ACT)."
                    ),
                    # From the first sample at the threshold (what the failsafe timer counts
                    # from) to the lowest voltage.
                    time_start_s=t_start,
                    time_end_s=still_under or _last_under(log, times, volts, float(crt), t_at_min),
                    message_types=[src],
                    samples={
                        "min_volt": round(min(vmin, deepest), 2),
                        "crit_volt": round(float(crt), 2),
                        **({"min_cell_volt": round(min(vmin, deepest) / cells, 2)} if cells else {}),
                    },
                )
            ]
        if low_run is not None:
            assert low is not None
            rest = (times > t_at_min) & (times >= t_at_min + RECOVERED_AFTER_S)
            if (flying := log.flying_mask(times)) is not None:
                rest &= flying  # unloaded after the landing, every pack comes back
            later = volts[rest]
            recovered = later.size > 0 and float(np.median(later)) > low
            guessed = source.startswith("derived")
            return [
                make_finding(
                    self.id,
                    Severity.INFO if recovered and guessed else Severity.WARN,
                    LOW_VOLTAGE_TITLE,
                    f"{what} fell to {vmin:.2f} V, at or below the low-voltage level "
                    f"({low:.2f} V, {source}). "
                    + (
                        f"It came back: from {RECOVERED_AFTER_S:.0f} s later on the median was {float(np.median(later)):.2f} V, "
                        "so this was a sag under load and not an empty pack."
                        if recovered
                        else "This is the low-battery warning point." + _used_of_pack(log, src, inst, t_start)
                    ),
                    recommendation="Check the pack's internal resistance and connectors if it sags this far at an ordinary load."
                    if recovered
                    else "Shorten flights or land sooner; verify pack capacity/health and the BATT_LOW_VOLT setting.",
                    time_start_s=t_start,
                    time_end_s=_last_under(log, times, volts, float(low), t_at_min),
                    message_types=[src],
                    samples={"min_volt": round(vmin, 2), "low_volt": round(float(low), 2)},
                )
            ]
        return []

    def _low_level_finding(
        self,
        log: FlightLog,
        src: str,
        inst: int,
        level: float,
        cells: int,
        sagged: tuple[float, float, float] | None,
        times: np.ndarray,
        volts: np.ndarray,
    ) -> Finding:
        """A voltage failsafe too low for the pack: a warning when it was drained below its cut-off meanwhile."""
        prefix = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
        cutoff = cells * CELL_CUTOFF_V
        setting = (
            f"The highest battery failsafe level ({prefix}LOW_VOLT / {prefix}CRT_VOLT) is {level:.1f} V, which is "
            f"{level / cells:.2f} V per cell on this pack of {cells} cells or more. At {CELL_EMPTY_V:.1f} V per cell any pack "
            "is empty, so the voltage failsafe cannot act while there is still charge to land on. The default of 10.5 V is for 3 cells."
        )
        advice = (
            f"Set {prefix}LOW_VOLT and {prefix}CRT_VOLT for the pack's cell count, about {PER_CELL_LOW_V:.1f} and "
            f"{PER_CELL_CRIT_V:.1f} V per cell ({cells * PER_CELL_LOW_V:.1f} and {cells * PER_CELL_CRIT_V:.1f} V for {cells} "
            "cells), with an action for each. If the pack has fewer cells than that, the voltage scale is wrong instead."
        )
        samples = {"failsafe_volt": round(level, 2), "failsafe_cell_volt": round(level / cells, 2)}
        if sagged is None:
            return make_finding(
                self.id,
                Severity.INFO,
                LEVEL_TOO_LOW_TITLE,
                setting,
                recommendation=advice,
                message_types=[src, "PARM"],
                samples=samples,
            )
        start, at_min, vmin = sagged
        return make_finding(
            self.id,
            Severity.WARN,
            f"Battery below {CELL_CUTOFF_V:.1f} V per cell in flight, and the failsafe is set too low",
            f"From t={start:.1f}s the pack stayed at or below {cutoff:.1f} V, {CELL_CUTOFF_V:.1f} V per cell, and fell to "
            f"{vmin:.2f} V ({vmin / cells:.2f} V per cell). Discharging a LiPo that far damages it, and the lower the "
            f"voltage, the less thrust the motors have left. {setting}",
            recommendation=f"{advice} Check the pack before using it again: cells drained this far may be damaged.",
            time_start_s=start,
            time_end_s=_last_under(log, times, volts, cutoff, at_min),
            message_types=[src, "PARM"],
            samples={**samples, "min_volt": round(vmin, 2), "min_cell_volt": round(vmin / cells, 2)},
        )

    def _thresholds(self, log: FlightLog, volts, inst: int = 0) -> tuple[float | None, float | None, str]:
        """Resolve (critical, low) voltage thresholds and a human description.

        Prefers the vehicle's configured BATT_CRT_VOLT / BATT_LOW_VOLT; when those
        aren't set, derives them from the estimated battery cell count so the check
        still works on logs without a configured failsafe.
        """
        prefix = "BATT_" if inst == 0 else f"BATT{inst + 1}_"
        crt = log.params.get(prefix + "CRT_VOLT")
        low = log.params.get(prefix + "LOW_VOLT")
        crt = crt if (crt and crt > 0.0) else None
        low = low if (low and low > 0.0) else None
        if crt is not None or low is not None:
            return crt, low, f"configured {prefix}*_VOLT failsafe"
        cells = meta.estimate_cells(safe_max(volts), log.params)
        if cells:
            return (
                cells * PER_CELL_CRIT_V,
                cells * PER_CELL_LOW_V,
                f"derived from an estimated {cells}S battery at {PER_CELL_CRIT_V}/{PER_CELL_LOW_V} V per cell",
            )
        return None, None, "no threshold available"

    # -- sudden fast voltage drop (connector dropout / brown-out) ------------

    def _sudden_drop_findings(self, log: FlightLog, src: str, inst: int = 0) -> list[Finding]:
        # BAT.VoltR is the firmware's resting-voltage estimate, the terminal voltage plus
        # current x the pack's estimated resistance (AP_BattMonitor "estimated resting
        # voltage"). A sag under a current spike leaves it flat; a disconnect or a failing
        # cell does not. Steps are found on the terminal voltage; when VoltR is logged, a step
        # it does not share is load, not a fault. VoltR is compared as the median of the half
        # second either side: single samples swing with current x resistance.
        if cuts := _feed_cuts(log, src, inst):
            # The one that took the motors' power goes before a dropout the vehicle flew through.
            worst = next((c for c in cuts if not _carried_on(log, src, inst, c[0])), cuts[0])
            return [self._feed_cut_finding(log, src, inst, *worst)]
        times, volts = log.series(src, "Volt", inst)
        rest: np.ndarray | None = None
        if src == "BAT" and "VoltR" in log.fields(src):
            t_r, (v_r, r_r) = log.series_many(src, ["Volt", "VoltR"], inst)
            if r_r.size and np.all(np.isfinite(r_r)) and float(np.min(r_r)) > 0.0:
                times, volts, rest = t_r, v_r, r_r
        armed = log.armed_mask(times)
        if armed is not None:
            times, volts = times[armed], volts[armed]
            if rest is not None:
                rest = rest[armed]
        if volts.size < 2:
            return []
        # Fast steps: a voltage fall larger than DROP_WARN_V between samples closer than
        # DROP_MAX_DT_S apart.
        dts = np.diff(times)
        drops = volts[:-1] - volts[1:]  # >0 means voltage fell
        steps = np.flatnonzero((dts > 0.0) & (dts < DROP_MAX_DT_S) & (drops > DROP_WARN_V)) + 1

        # Require the drop to PERSIST: a real brown-out stays depressed, whereas a
        # single-sample sensor glitch snaps back. If voltage recovers to near the
        # pre-drop level within ~1 s, it is noise. The largest step that persists is
        # reported, so a bigger glitch elsewhere does not hide a real drop.
        # The second after each step: times are sorted, so one searchsorted per edge.
        post_lo = np.searchsorted(times, times, side="right")
        post_hi = np.searchsorted(times, times + 1.0, side="right")
        worst_i = -1
        # The first step past DROP_CRIT_V goes before a larger one later: that one may come from the crash it caused.
        order = [int(j) for j in steps if drops[j - 1] > DROP_CRIT_V]
        order += sorted((int(j) for j in steps), key=lambda j: float(drops[j - 1]), reverse=True)
        for i in order:
            lo, hi = int(post_lo[i]), int(post_hi[i])
            if hi > lo and float(np.max(volts[lo:hi])) >= float(volts[i - 1]) - drops[i - 1] / 2.0:
                continue
            earlier = volts[(times >= times[i] - 1.0) & (times < times[i])]
            if float(np.median(earlier)) - volts[i] <= DROP_WARN_V:
                continue  # the end of a spike: the voltage is back where it was before it
            if rest is not None and _resting_drop(times, rest, int(i)) < DROP_WARN_V / 2.0:
                continue  # the resting voltage held: sag under load
            if rest is None and _throttle_rise(log, float(times[i])) >= DROP_THROTTLE_RISE:
                continue  # no current sensor to compensate with, but the motors were just loaded
            worst_i = int(i)
            break
        if worst_i < 1:
            return []
        worst_drop = float(drops[worst_i - 1])
        worst_t0 = float(times[worst_i - 1])
        worst_t1 = float(times[worst_i])
        worst_dt = float(dts[worst_i - 1])

        sev = Severity.CRITICAL if worst_drop > DROP_CRIT_V else Severity.WARN
        dt_txt = f"{worst_dt * 1000:.0f} ms"
        return [
            make_finding(
                self.id,
                sev,
                "Sudden voltage drop",
                f"Pack voltage dropped {worst_drop:.2f} V in {dt_txt} (a step larger than the "
                f"{DROP_WARN_V:.1f} V/{DROP_MAX_DT_S:.1f} s threshold)"
                + (
                    f", and the firmware's load-compensated resting voltage ({src}.VoltR) fell with it"
                    if rest is not None
                    else ""
                )
                + ". A collapse this fast is not normal discharge sag; it points to a loose battery "
                "connector, a failing cell, or a momentary brown-out of the power system.",
                recommendation="Inspect the battery connector/leads and pack health; a brown-out can reset peripherals or the flight controller.",
                time_start_s=worst_t0,
                time_end_s=worst_t1,
                message_types=[src],
                samples={
                    "drop_volt": round(worst_drop, 2),
                    **_load_step(log, src, inst, worst_t0),
                    "lean_error_before_deg": round(lean_error_before(log, worst_t0)),
                    "drop_dt_s": round(worst_dt, 4),
                    "drop_threshold_volt": DROP_WARN_V,
                    "load_compensated": 1.0 if rest is not None else 0.0,
                },
            )
        ]

    def _feed_cut_finding(self, log: FlightLog, src: str, inst: int, cut: float, back: float) -> Finding:
        t, (volts, amps) = log.series_many(src, ["Volt", "Curr"], inst)
        before, after = (t >= cut - 3.0) & (t < cut - 0.5), (t >= cut) & (t <= cut + 1.0)
        v0, a0 = float(np.median(volts[before])), float(np.median(amps[before]))
        v1, a1 = float(volts[after].min()), float(np.median(amps[after]))
        on = _carried_on(log, src, inst, cut)
        return make_finding(
            self.id,
            Severity.WARN if on else Severity.CRITICAL,
            FEED_CUT_TITLE,
            f"Within a second of t={cut:.1f}s the pack voltage fell from {v0:.1f} to {v1:.1f} V while the current fell from "
            f"{a0:.0f} to {max(a1, 0.0):.0f} A. A pack recovers when its load goes, however empty it is; voltage and current "
            "that go together mean the connection between the pack and the power module opened, and the reading is the "
            "capacitors behind it running down. "
            + (
                "The vehicle flew on, so its motors still had power: only the monitor's own cable came loose, or another pack "
                "or generator carried the load."
                if on
                else "What this pack fed lost its power at that moment."
            ),
            recommendation="Inspect everything between the cells and the power module: the plug and its solder joints, a power "
            "switch or fuse, and a smart battery's own protection, which cuts the output when the pack is empty, hot or overloaded.",
            time_start_s=cut,
            time_end_s=min(back, float(t[-1])),
            message_types=[src],
            samples={
                "drop_volt": round(v0 - v1, 2),
                "current_before_a": round(a0, 1),
                "current_after_a": round(a1, 1),
                "lean_error_before_deg": round(lean_error_before(log, cut)),
            },
        )

    # -- voltage sag under load (informational) ------------------------------

    def _sag_findings(self, log: FlightLog, src: str, inst: int = 0) -> list[Finding]:
        # Need both voltage and current to talk about sag "under load".
        if not log.has(src):
            return []
        t, (v, c) = log.series_many(src, ["Volt", "Curr"], inst)
        ok = np.isfinite(v) & np.isfinite(c)
        t, v, c = t[ok], v[ok], c[ok]
        if v.size == 0:
            return []
        # The largest fall from a sample to a later one within SAG_WITHIN_S at twice its current or more.
        sag, lo, hi = 0.0, 0, 0
        for k in range(1, v.size):
            later = t[k:] - t[:-k]
            near = (later >= 0.0) & (later <= SAG_WITHIN_S)
            if not near.any():
                break
            fell = np.where(near & (c[k:] >= HIGH_CURRENT_A) & (c[k:] >= 2.0 * c[:-k]), v[:-k] - v[k:], 0.0)
            i = int(np.argmax(fell))
            if fell[i] > sag:
                sag, lo, hi = float(fell[i]), i, i + k
        if sag < max(SAG_MIN_V, SAG_MIN_SHARE * float(v[lo])):
            return []
        ohm = sag / float(c[hi] - c[lo])
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Voltage sag under load",
                f"The pack voltage fell {sag:.2f} V, from {v[lo]:.2f} to {v[hi]:.2f} V, as the current rose from "
                f"{max(float(c[lo]), 0.0):.0f} to {c[hi]:.0f} A within {t[hi] - t[lo]:.1f} s: about {ohm * 1000:.0f} milliohm in the pack, its "
                "plug and its leads together. Some sag under load is expected; an aging pack or a poor connection adds "
                "resistance.",
                recommendation=None,
                time_start_s=float(t[lo]),
                time_end_s=float(t[hi]),
                message_types=[src],
                samples={
                    "sag_volt": round(sag, 2),
                    "current_before_a": round(float(c[lo]), 1),
                    "current_after_a": round(float(c[hi]), 1),
                    "resistance_ohm": round(ohm, 4),
                },
            )
        ]


def _servo_rail_findings(log: FlightLog) -> list[Finding]:
    """Plane, heli: the supply of the servos gives way again and again in flight."""
    if log.meta.vehicle_kind not in ("plane", "heli"):
        return []
    t, rail = log.series("POWR", "VServo")
    flying = log.flying_mask(t)
    if flying is None:
        return []
    fed = flying & (rail > SERVO_RAIL_OFF_V)
    t, rail = t[fed], rail[fed]
    if t.size < 100:
        return []
    usual, least = float(np.median(rail)), float(np.percentile(rail, SERVO_RAIL_LOW_PCT))
    low = rail < SERVO_RAIL_LOW_RATIO * usual
    dips = int(np.count_nonzero(np.diff(low.astype(int), prepend=0) == 1))
    if usual < SERVO_RAIL_MIN_V or least >= SERVO_RAIL_LOW_RATIO * usual or dips < 2:
        return []
    return [
        make_finding(
            "power",
            Severity.WARN,
            SERVO_RAIL_TITLE,
            f"The supply of the servos (POWR.VServo) stands at {usual:.1f} V in flight and fell more than "
            f"{(1 - SERVO_RAIL_LOW_RATIO) * 100:.0f}% under that {dips} times, to {rail.min():.1f} V at the lowest and under "
            f"{least:.1f} V for {SERVO_RAIL_LOW_PCT:.0f}% of the flight. A servo loses force and speed with its "
            "supply, so the control surface or the swashplate may lag or not hold. Servos that draw more than their regulator gives "
            "do this; so does a loose plug.",
            recommendation="Feed the servos from a regulator (BEC) rated for the stall current of all of them together, with short, thick "
            "wires and a capacitor at the rail; look for a servo that binds and draws too much. Then watch POWR.VServo on the ground "
            "while you move all sticks at once.",
            time_start_s=float(t[low][0]),
            time_end_s=float(t[low][-1]),
            message_types=["POWR"],
            samples={
                "median_vservo": round(usual, 2),
                "min_vservo": round(float(rail.min()), 2),
                "low_vservo": round(least, 2),
                "dips": dips,
            },
        )
    ]


def _capped_findings(log: FlightLog) -> list[Finding]:
    """The battery current limiter (MOT_BAT_CURR_MAX, MOT_BAT_VOLT_MIN) kept back throttle that was asked for."""
    prefix = "Q_M_" if log.meta.vehicle_kind == "plane" else "MOT_"
    most, least = (log.params.get(prefix + name, 0.0) for name in ("BAT_CURR_MAX", "BAT_VOLT_MIN"))
    src = next((name for name in _BATTERY_SOURCES if log.has(name)), None)
    ctun = "QTUN" if log.meta.vehicle_kind == "plane" else "CTUN"
    if most <= 0 or not src or not log.has_all("MOTB", ctun) or "ThLimit" not in log.fields("MOTB"):
        return []
    if not {"ThO", "ThH", "CRt"} <= set(log.fields(ctun)) or not {"Volt", "Curr"} <= set(log.fields(src)):
        return []
    t, limit = log.series("MOTB", "ThLimit")
    tc, (asked, hover, climb) = log.series_many(ctun, ["ThO", "ThH", "CRt"])
    idx = int(log.params.get(prefix + "BAT_IDX", 0))
    tb, (volts, amps) = log.series_many(src, ["Volt", "Curr"], idx if idx in log.instances(src) else None)
    flying = log.flying_mask(t)
    if flying is None or min(t.size, tc.size, tb.size) < 2:
        return []
    hover = np.interp(t, tc, hover)
    cap = hover + (1 - hover) * limit
    held = flying & (np.interp(t, tc, asked) > cap + CAPPED_BY)
    runs = runs_above(t, held.astype(float), 0.5)
    total = sum(s for _, s in runs)
    if total < CAPPED_S:
        return []
    start, longest = max(runs, key=lambda r: r[1])
    sank = float(np.median(np.interp(t[(t >= start) & (t < start + longest)], tc, climb)))
    falls = np.flatnonzero(flying[1:] & (np.diff(limit) < 0) & (t[1:] <= runs[-1][0] + runs[-1][1])) + 1
    volts, amps = np.interp(t, tb, volts), np.interp(t, tb, amps)
    by_volts = np.count_nonzero(volts[falls] < least) > np.count_nonzero(amps[falls] > most)
    fell = longest >= CAPPED_RUN_S and sank < 0
    names = f"{prefix}BAT_VOLT_MIN", f"{prefix}BAT_CURR_MAX"
    return [
        make_finding(
            "power",
            Severity.CRITICAL if fell else Severity.WARN,
            CAPPED_TITLE,
            f"For {total:.0f} s of the flight, first at t={runs[0][0]:.1f}s, more throttle was asked for than the firmware let through to "
            f"the motors ({ctun}.ThO against MOTB.ThLimit), at the lowest {100 * float(cap[held].min()):.0f}%. "
            + (
                f"The pack was under {names[0]} ({least:.1f} V; it read {float(volts[flying].min()):.1f} V at the lowest)"
                if by_volts
                else f"The current was above {names[1]} ({most:.0f} A; it read {float(amps[flying].max()):.0f} A at the most)"
            )
            + f", and with {names[1]} set the firmware then takes throttle away until {'the voltage' if by_volts else 'the current'} is back, "
            "down to a fifth of the way from hover to full."
            + (
                f" From t={start:.1f}s the craft sank for {longest:.0f} s, {-sank:.1f} m/s at the median, with no way to stop it."
                if fell
                else ""
            ),
            recommendation=(
                f"Land before the pack is that empty: set the battery failsafe above {names[0]}, and {names[0]} to 3.3 V x cells or lower. "
                if by_volts
                else f"Set {names[1]} to what the battery and the ESCs can really give. "
            )
            + f"{names[1]} = 0 turns this limiter off.",
            time_start_s=runs[0][0],
            time_end_s=runs[-1][0] + runs[-1][1],
            message_types=["MOTB", ctun, src],
            samples={"held_back_s": round(total, 1), "lowest_cap": round(float(cap[held].min()), 2)},
        )
    ]


def _overload_findings(log: FlightLog) -> list[Finding]:
    """The supply of the peripheral ports goes into overcurrent in flight (POWR.Flags)."""
    t, flags = log.series("POWR", "Flags")
    flying = log.flying_mask(t)
    known = (flags >= 0) & (flags < 2 * POWER_CHANGED)  # 11283_0 has one record of 65535
    from ..logging_advice import logging_disabled

    wanted = log.params.get("GPS_TYPE", log.params.get("GPS1_TYPE", 0))
    if known.any() and np.all(flags[known].astype(int) & PERIPH_OVERCURRENT) and wanted:
        if not (log.has("GPS") or log.has("MAG") or logging_disabled(log, "GPS")):
            return [
                make_finding(
                    "power",
                    Severity.WARN,
                    "Supply of the peripheral ports overloaded: GPS and compass silent",
                    "In every record the flight controller reported an overcurrent on the 5 V supply of its peripheral ports (POWR.Flags), and neither "
                    "the GPS nor a compass gave any data. So a device or a cable on those ports draws more than the port gives, or is shorted, and "
                    "takes the supply from everything on it.",
                    recommendation="Unplug the devices from those ports one at a time, telemetry radio included, until the GPS and the compass come back. "
                    "Then replace the cable or the device that you unplugged last.",
                    time_start_s=float(t[0]),
                    message_types=["POWR"],
                )
            ]
    if flying is None:
        return []
    t, bits, flying = t[known], flags[known].astype(int), flying[known]
    over = (bits & (PERIPH_OVERCURRENT | HIPOWER_OVERCURRENT)) > 0
    # Set from the first record on, it is a pin that the board does not use or reads upside down.
    rises = np.flatnonzero(over[1:] & ~over[:-1] & flying[1:]) + 1
    if not rises.size:
        return []
    first = float(t[rises[0]])
    hipower = not (bits[rises] & PERIPH_OVERCURRENT).any()
    times = f"{rises.size} times in flight, first at" if rises.size > 1 else "in flight, at"
    return [
        make_finding(
            "power",
            Severity.WARN,
            OVERLOAD_TITLE,
            f"The flight controller reported an overcurrent on the 5 V supply of its {'high-power ' if hipower else ''}peripheral ports "
            f"{times} t={first:.1f}s (POWR.Flags). A device or a cable on those ports drew more than the port gives, or was shorted for a "
            "moment. While that lasts the supply breaks down for everything on it, such as the GPS, the compass, a rangefinder or telemetry.",
            recommendation="Look for a crushed cable, a loose plug or water at the devices on those ports, and move each cable while you watch "
            "whether the GPS and the compass stay. Give a device that draws much its own 5 V regulator.",
            time_start_s=first,
            time_end_s=float(t[np.flatnonzero(over & flying)[-1]]),
            message_types=["POWR"],
            samples={"overcurrents": float(rises.size)},
        )
    ]


def _feed_cuts(log: FlightLog, src: str, inst: int) -> list[tuple[float, float]]:
    """(start, voltage back or end of the log) of each time the voltage and the current of a loaded pack fell together."""
    if not {"Volt", "Curr"} <= set(log.fields(src)):
        return []
    t, (volts, amps) = log.series_many(src, ["Volt", "Curr"], inst)
    armed = log.armed_mask(t)
    if armed is None or not armed.any():
        return []
    cuts: list[tuple[float, float]] = []
    for i in np.flatnonzero(armed & (volts < FEED_CUT_V * volts[armed].max())):
        if cuts and t[i] < cuts[-1][1]:
            continue
        before = slice(np.searchsorted(t, t[i] - 3.0), np.searchsorted(t, t[i] - 0.5))
        after = slice(i, np.searchsorted(t, t[i] + 1.0, side="right"))
        if before.stop - before.start < 3 or after.stop - after.start < 2:
            continue
        v0, a0 = np.median(volts[before]), np.median(amps[before])
        if (
            v0 >= PLAUSIBLE_MIN_V
            and a0 >= FEED_CUT_LOAD_A
            and volts[after].max() < FEED_CUT_V * v0
            and amps[after].max() < FEED_CUT_A * a0
            and amps[after][-1] < max(FEED_CUT_LEFT_A, FEED_CUT_LEFT * a0)
        ):
            up = np.flatnonzero((t > t[i]) & (volts >= FEED_CUT_V * v0))
            cuts.append((float(t[i]), float(t[up[0]]) if up.size else float(t[-1]) + 1.0))
    return cuts


def _carried_on(log: FlightLog, src: str, inst: int, cut: float) -> bool:
    """Whether a copter was still up CARRIED_ON_S after its pack read as cut off, or another pack took the load."""
    t, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    flying = log.flying_mask(np.array([cut + CARRIED_ON_S]))
    if not t.size or t[-1] < cut + CARRIED_ON_S or flying is None or not flying[0]:
        return False
    armed_at = max((a for a, _ in log.armed_intervals() if a <= cut), default=float(t[0]))
    was, now, ground = np.interp([cut, cut + CARRIED_ON_S, armed_at], t, alt)
    if now - ground <= CARRIED_ON_M or now <= was - 0.5 * CARRIED_ON_S * CARRIED_ON_MS:
        return False
    if log.meta.vehicle_kind in ("copter", "heli"):
        return True
    for other in log.instances(src):
        to, amps = log.series(src, "Curr", other)
        later = (to >= cut + 1.0) & (to <= cut + CARRIED_ON_S)
        if other != inst and later.any() and float(np.median(amps[later])) >= COLLAPSE_A:
            return True
    up = log.flying_mask(t)
    after = alt[(t > cut + CARRIED_ON_S) & (True if up is None else up)]
    return bool(after.size and after.max() > was + 10.0)  # a plane without power only comes down


def _compensation_floor(log: FlightLog, peak: float | None, inst: int) -> float | None:
    """MOT_BAT_VOLT_MIN when it is the level at which this pack's cells are empty, else None.

    The mixer's voltage compensation is clamped there and is off unless MOT_BAT_VOLT_MAX is above it
    (AP_Motors_Thrust_Linearization.cpp). A value left from another pack or set for a chemistry that goes lower says
    nothing about this one.
    """
    floor = log.param("MOT_BAT_VOLT_MIN", "Q_M_BAT_VOLT_MIN") or 0.0
    cells = meta.estimate_cells(peak, log.params)
    top = log.param("MOT_BAT_VOLT_MAX", "Q_M_BAT_VOLT_MAX") or 0.0
    on = top > floor
    # The cell count must not come from the same parameter alone: it may be left from another pack. A full-charge and an empty
    # level that state the same count, on a pack that started above its storage charge with it, are a second witness.
    if meta.estimate_cells(peak) != cells and not (
        cells and peak and peak / cells >= 3.7 and 4.1 <= top / cells <= 4.4 and floor / cells >= 3.0
    ):
        return None
    if not on or inst != int(log.param("MOT_BAT_IDX", "Q_M_BAT_IDX") or 0) or not cells:
        return None
    return floor if 0.0 < floor / cells <= PER_CELL_CRIT_V + 0.01 else None


def _throttle_rise(log: FlightLog, t: float) -> float:
    """The largest rise of the throttle output (0..1) from the second before ``t`` to ``t``."""
    rises = [0.0]
    for _, times, share in throttle_shares(log):
        near = share[(times >= t - 1.0) & (times <= t + 0.1)]
        if near.size:
            rises.append(float(np.max(near) - near[0]))
    return max(rises)


def _resting_drop(times: np.ndarray, rest: np.ndarray, i: int) -> float:
    """Fall of the median resting voltage from the half second before step ``i`` to the one after."""
    t = float(times[i])
    before = rest[(times >= t - 0.5) & (times < t)]
    after = rest[(times >= t) & (times <= t + 0.5)]
    if before.size == 0 or after.size == 0:
        return float("inf")  # nothing to compare: keep the step
    return float(np.median(before) - np.median(after))


def _ended_tumbling(log: FlightLog) -> bool:
    """The attitude was already lost in the last seconds of the log: it ended in the impact, not in a power cut."""
    t, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    last = t > (t[-1] - TUMBLE_S if t.size else 0.0)
    lean_err = np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp)[last]
    return bool((lean_err > TUMBLE_LEAN_DEG).any())


def _load_step(log: FlightLog, src: str, inst: int, t0: float) -> dict[str, float]:
    """Median current in the second before the step at ``t0`` and the highest in the half second after it."""
    t, amps = log.series(src, "Curr", inst)
    before, after = amps[(t > t0 - 1.0) & (t <= t0)], amps[(t > t0) & (t <= t0 + 0.5)]
    if not before.size or not after.size:
        return {}
    return {
        "current_before_a": round(float(np.median(before)), 1),
        "current_after_a": round(float(after.max()), 1),
    }


def _packs_fell_together(findings: list[Finding]) -> None:
    """Two separate packs that step down at once while their currents double carry a load; no connector does that."""
    drops = [
        f
        for f in findings
        if f.title.startswith("Sudden voltage drop")
        and f.evidence.samples.get("current_after_a", 0.0)
        >= max(2.0 * f.evidence.samples.get("current_before_a", 0.0), HIGH_CURRENT_A)
    ]
    starts = [f.evidence.time_start_s or 0.0 for f in drops]
    if len(drops) < 2 or max(starts) - min(starts) > TOGETHER_S:
        return
    for f in drops:
        f.severity = Severity.WARN
        f.explanation += (
            f" The other pack fell in the same instant and both currents rose (this one from "
            f"{f.evidence.samples['current_before_a']:.0f} to {f.evidence.samples['current_after_a']:.0f} A): two packs do "
            "not lose a connector or a cell at once, so a sudden load, such as motors at full output or a stalled one, did it."
        )


def lean_error_before(log: FlightLog, t0: float) -> float:
    """The largest roll or pitch error (deg) in the DROP_TILT_S before ``t0``; 0 when not logged."""
    if not log.has("ATT"):
        return 0.0
    t, cols = log.series_many("ATT", ["Roll", "DesRoll", "Pitch", "DesPitch"])
    near = (t > t0 - DROP_TILT_S) & (t <= t0)
    if not near.any():
        return 0.0
    roll, des_roll, pitch, des_pitch = (c[near] for c in cols)
    off = np.concatenate((np.abs((roll - des_roll + 180) % 360 - 180), np.abs(pitch - des_pitch)))
    return float(np.fmax(off, 0.0).max())  # telemetry misses the demand at some samples
