# SPDX-License-Identifier: AGPL-3.0-only
"""ESC power and temperature check.

Three things the forum's crash threads keep finding and the other checks do not:

* **The motors lost their power while the autopilot still commanded them.** The battery
  current collapses to almost nothing in flight, the motor outputs (RCOU) still ask for
  thrust, the pack voltage holds (it even rises once the load is gone) and the log keeps
  running, so the battery and the flight controller stayed powered. Only the ESCs stopped
  drawing current: an ESC shut down (thermal or other protection, a desync it did not
  recover from) or the ESCs' power feed failed. A battery or FC power loss looks different:
  the voltage collapses or the log stops (the power and integrity checks).
* **A plane's forward motor stopped pulling while the throttle was open.** The same picture on
  a fixed wing, which glides on for minutes: the current falls to a fraction of what the same
  throttle drew earlier in the flight, the voltage holds, and the plane loses height and speed.
* **ESC temperature** from ESC telemetry (``ESC.Temp``). BLHeli_S limits motor power once
  the MCU passes its thermal-protection threshold, which is programmable between 80 and
  140 degC, in four steps down to 0% (BLHeli_S manual Rev16.x, "Thermal protection");
  BLHeli_32 limits it from its programmable threshold down to 25% (BLHeli_32 manual
  Rev32.x). An ESC held above 80 degC may therefore have been limiting power, one above
  140 degC was beyond every threshold BLHeli_S allows.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import intervals_above, longest_run_above, make_finding

# --- power cut -----------------------------------------------------------------
# Design choice: the current before the cut is the median of this window...
BASELINE_WINDOW_S = 3.0
# ...and must show the motors were really drawing power (a few amps for the smallest craft).
MIN_FLIGHT_CURRENT_A = 3.0
# The cut: current at or below this share of the baseline, and below CUT_FLOOR_A or, on a big
# craft whose electronics alone draw more, CUT_FLOOR_SHARE of the baseline...
CUT_SHARE = 0.15
CUT_FLOOR_A = 1.0
CUT_FLOOR_SHARE = 0.05
# ...for at least this long while commanded (a single low sample is a sensor glitch).
CUT_MIN_DURATION_S = 1.0
# Design choice: when the recording ends first, a cut that lasts to its last sample counts from CUT_AT_END_S and CUT_AT_END_SAMPLES
# on (29310_0: five samples in 0.4 s while the outputs asked for 1950 us and the pack rose by 0.8 V).
CUT_AT_END_S, CUT_AT_END_SAMPLES = 0.3, 4
# The motors were commanded to spin: mean output from the cut on at least MOT_SPIN_MIN
# plus this share of the output range (MOT_SPIN_MIN default 0.15, AP_MotorsMulticopter).
COMMAND_MARGIN = 0.10
MOT_SPIN_MIN_DEFAULT = 0.15
# The battery stayed connected: the voltage in the cut window at least this share of the
# voltage before it (a disconnected pack falls to nothing, a loaded one only sags).
VOLTAGE_HELD_SHARE = 0.90
# A craft whose first second without current has a median rotation under this was already lying on
# the ground (a crash the firmware had not disarmed yet); one that falls without motors tumbles.
LYING_GYRO_RADS = 0.1
# A craft without motor power falls: 1 m/s after 0.1 s. Design choice: one that never sinks at FALL_MS within FALL_S
# was still carried by its motors, so the battery monitor did not see all of the current. On 125755_0 a fuel cell
# carried the load and the battery idled at 0-8 A in a hover (sinking at 0.5 m/s at most); on the other 13 forum
# logs with a cut the sink rate passes 1.2 m/s within the two seconds.
FALL_MS, FALL_S = 1.0, 2.0
# Nor can a craft without motor power still be in the air this long after. Design choice: it is when it then stands
# STILL_ALOFT_M or more above where that flight ended and does not fall (FALL_MS). Of the 30 forum logs with a cut 28
# are on the ground (0.3 m at most) or their flight has ended by then; 91678_1 (4.4 m) flew a hover for 138 s more (its
# monitor reads 0 A at a low throttle) and 20763_0 (38 m) hovered down for 60 s on lift motors that its monitor does not see.
STILL_ALOFT_S, STILL_ALOFT_M = 30.0, 2.0
# A helicopter's rotor carries it on its stored energy at first: 143932_0 sank at 1 m/s 2.2 s after its motor stopped.
HELI_FALL_S = 5.0
HELI_RSC = 31  # SRV_Channel::k_heli_rsc, the main rotor's speed output
# Design choice: throttle held at NO_LIFT_THROTTLE for NO_LIFT_S lifts any craft that can fly (0.2-0.6 is the usual
# hover range); one that stays within NO_LIFT_CLIMB_M of where it armed and draws under NO_LIFT_CURRENT_A has motors
# that do not take the load. Of the 452 forum logs 139328_0 (2.3 A) is the only one; 57299_0 drew 35 A.
# It moved by about 0.5 m on the barometer, the next such log (134167_1) by 1.5 m or more: the limit lies in the middle.
NO_LIFT_THROTTLE, NO_LIFT_S, NO_LIFT_CLIMB_M, NO_LIFT_CURRENT_A = 0.6, 0.7, 0.9, 10.0
# An accelerometer reads what the propellers carry, at any tilt: 1 g in a hover, nothing in free fall. Design choice: under
# FREE_FALL_G for FREE_FALL_S, with the outputs asking for at least as much as in the CARRIED_G flight before, is the loss
# of all motors. One motor that stops takes its yaw torque with it and the craft spins (139836_0: 0.2 g at 150 deg/s), so
# only a fall that turns slower than FREE_FALL_YAW_DPS counts.
G_MS2, FREE_FALL_G, FREE_FALL_S, CARRIED_G, FREE_FALL_YAW_DPS = 9.80665, 0.3, 0.3, 0.7, 60.0
# Past this tilt error the craft had tipped over before the current went: broken or stopped props, a pack thrown out
# of its plug or an ESC giving up in the tumble. On 11 of the 14 logs the cut came first, or without a tumble.
TUMBLED_DEG, TUMBLED_LOOKBACK_S, TUMBLING_S = 50.0, 5.0, 1.0
# Several ESCs whose telemetry stops at one moment (within SILENT_TOGETHER_S) in flight, for good, no more than
# SILENT_LEAD_S before the current goes, stopped together, and a tumble that starts after that is the effect. Design
# choice: of the 68 forum logs with telemetry from two or more ESCs only 135782_0 has it stop in flight while the log
# goes on; the longest common gap in the others is 1.3 s.
SILENT_TOGETHER_S, SILENT_LEAD_S, SILENT_S = 0.1, 2.0, 2.0

# --- a plane's forward motor ---------------------------------------------------------
# Design choice: from a throttle (CTUN.ThO, percent) of FORWARD_THROTTLE or more on, the current stayed
# at or below FORWARD_CUT_SHARE of the median it drew earlier in the flight within FORWARD_SAME_THROTTLE points of the
# same throttle, for FORWARD_CUT_S. That much is left because the current also feeds the electronics and servos. In
# the 51 forum plane logs (41 with a current sensor) 99302_0 held it for 152 s, 4.7 A against 56 A, and no other for
# longer than 1.5 s, the same at a share of 0.2 or 0.4. FORWARD_REFERENCE_S of earlier flight at that throttle and
# MIN_FLIGHT_CURRENT_A there keep out a current sensor that never read. A throttle cut is not commanded, a failing
# battery loses its voltage too (VOLTAGE_HELD_SHARE), and a sensor that died alone costs the plane no energy: height
# plus speed^2/2g must have fallen by FORWARD_ENERGY_LOST_M (99302_0: 260 m).
FORWARD_THROTTLE = 50.0
FORWARD_CUT_SHARE = 0.3
FORWARD_SAME_THROTTLE = 10.0
FORWARD_CUT_S = 5.0
FORWARD_REFERENCE_S = 5.0
FORWARD_ENERGY_LOST_M = 5.0
FORWARD_GRID_S = 0.5
# Design choice: a current that came back later and had fallen as the throttle came down by more than FORWARD_SAME_THROTTLE from
# its highest in the FORWARD_EASED_S before is taken for a propeller that the air turns. 109650_0, 42576_0 and 98734_0 do (28, 11
# and 26 points), none labelled with the motor. The throttle alone does not tell: it had come down 14 points in 140979_1 too, whose
# motor did cut out. That one stays critical because its current did not come back for long.
FORWARD_EASED_S = 5.0
# Without a current sensor the energy alone shows it. Design choice: over GLIDE_S with the throttle at GLIDE_THROTTLE or
# more on average, asked to hold or raise the nose and never banked past GLIDE_BANK_DEG, the plane lost height plus
# speed^2/2g at GLIDE_LOSS_MS or more, by the ground speed and by the airspeed, though GLIDE_REFERENCE_S of windows with
# no more throttle had gained GLIDE_GAIN_MS before, and no later window gained GLIDE_REGAIN_MS again. Of the forum plane
# logs only 121573_0 (first window -1.2, before +3.8 m/s) does that, also at half these limits. Without the last condition a healthy
# plane that slows down in a hard turn passes (145690_12), without the nose and bank limits a tumble (116493_0).
GLIDE_S, GLIDE_THROTTLE, GLIDE_BANK_DEG, GLIDE_REFERENCE_S = 10.0, 70.0, 60.0, 5.0
GLIDE_LOSS_MS, GLIDE_GAIN_MS, GLIDE_REGAIN_MS = 1.0, 2.0, 0.5
GLIDE_FAST = (
    1.15  # design choice: a window that begins this much faster than the plane flew in those shows its drag
)
FORWARD_POWER_LOSS_TITLE = "Forward motor lost power while still commanded"
FORWARD_UNLOADED_TITLE = "Forward motor drew little current for a while"  # and nothing says that it failed

# --- temperature -----------------------------------------------------------------
# BLHeli_S thermal protection threshold range (BLHeli_S manual Rev16.x).
ESC_TEMP_PROTECT_MIN_C = 80.0
ESC_TEMP_PROTECT_MAX_C = 140.0
ESC_TEMP_FULL_BYTE, ESC_TEMP_FULL_SHARE = 255.0, 0.01
# Design choice: a temperature counts when it is held this long (telemetry can glitch).
TEMP_MIN_DURATION_S = 5.0


SILENT_ESC_TITLE = "Some motors send no speed over bidirectional DShot"
NOTCH_BY_ESC = 3  # INS_HNTCH_MODE: ESC telemetry (HarmonicNotchDynamicMode::UpdateBLHeli)
POWER_LOSS_TITLE = "Motors lost power while still commanded"


@register_check
class EscCheck(Check):
    id = "esc"
    title = "ESC power & temperature"
    category = "motors"
    requires: set[str] = set()  # BAT+RCOU for the power cut, ESC for temperature
    # Plane: the forward motor, and a QuadPlane's VTOL motors (Q_ENABLE); heli: the rotor's drive.
    vehicles = {"copter", "plane", "heli"}
    description = (
        "Motors losing power while still commanded (battery current collapses, voltage holds, the log "
        "continues), a plane's forward motor included, and ESC temperatures against the ESC firmware's thermal-protection range."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        cut = self.power_cut(log)
        if cut is not None:
            findings.append(cut)
        if log.meta.vehicle_kind == "copter":
            findings.extend(_no_lift(log))
        if log.meta.vehicle_kind == "plane":
            forward = _forward_motor_cut(log) or _forward_motor_glide(log)
            if forward is not None:
                findings.append(forward)
        findings.extend(self._temperatures(log))
        findings.extend(_silent_escs(log))
        return findings

    # -- the motors lost power while commanded ---------------------------------

    def power_cut(self, log: FlightLog) -> Finding | None:
        """The motors' power went: seen in the battery current, else in the accelerometer."""
        return self._current_cut(log) or _free_fall(log)

    def _current_cut(self, log: FlightLog) -> Finding | None:
        src = "BAT" if log.has("BAT") else ("CURR" if log.has("CURR") else None)
        if src is None or not log.has("RCOU"):
            return None
        times, (volt, curr) = log.series_many(src, ["Volt", "Curr"], _by_peak_current(log, src)[0])
        ok = np.isfinite(times) & np.isfinite(volt) & np.isfinite(curr)
        times, volt, curr = times[ok], volt[ok], curr[ok]
        if times.size < 10 or float(np.max(curr)) < MIN_FLIGHT_CURRENT_A:
            return None  # no current sensor, or nothing ever drew current
        armed = log.armed_mask(times)
        if armed is None:
            armed = np.ones(times.shape, dtype=bool)

        from .thrust_loss import airborne_mask, on_motor_range

        setup = _motor_setup(log)
        if setup is None:
            return None
        channels, pmin, pmax, spin_min = setup
        commanded_pwm = pmin + (spin_min + COMMAND_MARGIN) * (pmax - pmin)

        per_channel = [log.series("RCOU", ch) for ch in channels]
        if log.meta.vehicle_kind != "heli":
            per_channel = [
                (rt, on_motor_range(log, ch, rv)) for ch, (rt, rv) in zip(channels, per_channel, strict=True)
            ]
        per_channel = [(rt, rv) for rt, rv in per_channel if rt.size]
        if not per_channel:
            return None
        out_t = per_channel[0][0]
        out_mean = np.mean([np.interp(out_t, rt, rv) for rt, rv in per_channel], axis=0)
        aloft, asked = airborne_mask(log, times), np.interp(times, out_t, out_mean)

        low = np.flatnonzero(armed & (curr <= max(CUT_FLOOR_A, CUT_FLOOR_SHARE * float(np.max(curr)))))
        checked_until = -np.inf
        for i in (int(k) for k in low):
            t = float(times[i])
            if t < checked_until:
                continue
            before = (times >= t - BASELINE_WINDOW_S) & (times < t) & armed
            if not np.any(before):
                continue
            base_i = float(np.median(curr[before]))
            floor = max(CUT_FLOOR_A, CUT_FLOOR_SHARE * base_i)
            if base_i < MIN_FLIGHT_CURRENT_A or float(curr[i]) > min(floor, CUT_SHARE * base_i):
                continue
            # How long it stayed cut, armed throughout.
            j = i
            while j + 1 < times.size and armed[j + 1] and curr[j + 1] <= max(CUT_FLOOR_A, CUT_SHARE * base_i):
                j += 1
            t_end = float(times[j])
            checked_until = t_end
            # Judged only until the throttle was cut: the craft may lie armed at idle after the fall.
            idle = out_t[(out_t >= t) & (out_t <= t_end) & (out_mean < commanded_pwm)]
            if idle.size:
                t_end = float(idle[0])
            to_the_end = j == times.size - 1 and not idle.size and j - i + 1 >= CUT_AT_END_SAMPLES
            if t_end - t < (CUT_AT_END_S if to_the_end else CUT_MIN_DURATION_S):
                continue
            win = (times >= t) & (times <= t_end)
            v_before, v_after = float(np.median(volt[before])), float(np.median(volt[win]))
            if v_before <= 0 or v_after < VOLTAGE_HELD_SHARE * v_before:
                continue  # the pack itself went away: the power check's territory
            commanded = (out_t >= t) & (out_t < t_end) & (out_mean >= commanded_pwm)
            if not commanded.any() or _lying_still(log, t):
                continue
            if _held_up(log, t) or _still_aloft(log, t):
                return None  # the monitor does not see the motors' current, so it cannot show a cut either
            outs = out_mean[commanded].tolist()
            # Nor does one that had read as little before, at the same outputs, while the craft flew on (69850_0).
            unseen = (times < t) & (curr <= floor) & (asked >= np.mean(outs))
            if aloft is not None and float(np.diff(times)[(unseen & aloft)[:-1]].sum()) >= CUT_MIN_DURATION_S:
                return None
            return self._cut_finding(
                log,
                src,
                t,
                checked_until,
                base_i,
                float(np.median(curr[win])),
                v_before,
                v_after,
                outs,
                commanded_pwm,
            )
        return None

    def _cut_finding(
        self,
        log: FlightLog,
        src: str,
        t0: float,
        t1: float,
        base_i: float,
        cut_i: float,
        v_before: float,
        v_after: float,
        outs: list[float],
        commanded_pwm: float,
    ) -> Finding:
        temps = self._max_temps(log, t0)
        temp_txt = (
            f" ESC telemetry just before it read up to {max(temps.values()):.0f} degC "
            f"(BLHeli_S thermal protection starts limiting power at a threshold set between "
            f"{ESC_TEMP_PROTECT_MIN_C:.0f} and {ESC_TEMP_PROTECT_MAX_C:.0f} degC)."
            if temps
            else ""
        )
        samples: dict[str, float] = {
            "current_before_a": round(base_i, 1),
            "current_after_a": round(cut_i, 2),
            "volt_before": round(v_before, 2),
            "volt_after": round(v_after, 2),
            "mean_motor_output_pwm": round(float(np.mean(outs)), 0),
            "commanded_threshold_pwm": round(commanded_pwm, 0),
            "cut_duration_s": round(t1 - t0, 1),
        }
        if temps:
            samples["max_esc_temp_c"] = max(temps.values())
        tumbled = _tumbled_at(log, t0)
        silent = _telemetry_stopped(log, t0)
        after = ""
        if silent is not None and (tumbled is None or silent <= tumbled):
            samples["telemetry_stopped_s"] = round(silent, 2)
            after = (
                f" The telemetry of all {len(log.instances('ESC'))} ESCs had stopped at t={silent:.2f}s and never came back"
                + (", before the craft tipped over" if tumbled is not None else "")
                + ": the ESCs failed together, which points at what they share (a 4-in-1 board, its supply or ground) and "
                "not at one motor."
            )
            tumbled = None
        if tumbled is not None:
            samples["tumbled_at_s"] = round(tumbled, 2)
            after = (
                f" The craft had already tipped more than {TUMBLED_DEG:.0f} deg away from its demand {t0 - tumbled:.1f} s "
                "earlier, so this came with the tumble and did not start it."
            )
        return make_finding(
            self.id,
            Severity.CRITICAL if tumbled is None else Severity.WARN,
            POWER_LOSS_TITLE,
            f"At t={t0:.1f}s the battery current fell from {base_i:.1f} A to {cut_i:.1f} A and stayed there "
            f"for {t1 - t0:.1f} s{', to the end of the recording,' if t1 - t0 < CUT_MIN_DURATION_S else ''} while the motor outputs still asked for thrust (mean "
            f"{np.mean(outs):.0f} us). The pack voltage held ({v_before:.1f} V before, {v_after:.1f} V after) "
            f"and the log {'still ran' if t1 - t0 < CUT_MIN_DURATION_S else 'kept running'}, so the battery and the flight controller "
            f"{'still had power' if t1 - t0 < CUT_MIN_DURATION_S else 'stayed powered'}: the ESCs "
            "stopped driving the motors. That is an ESC shutting down (thermal or another protection, a "
            "desync it did not recover from) or the ESCs' power feed failing."
            + (
                " The main rotor then ran down on its stored energy."
                if log.meta.vehicle_kind == "heli"
                else ""
            )
            + temp_txt
            + after,
            recommendation=(
                "Read the ESCs' own log or telemetry for the reason (temperature, current or voltage limit). Check their power "
                "leads and connectors, their protection settings and cooling, and whether they are rated for the current this "
                "craft draws. If none of these explains the cut, replace the ESC before flying again."
            ),
            time_start_s=samples.get("telemetry_stopped_s", t0),
            time_end_s=t1,
            message_types=[src, "RCOU"] + (["ESC"] if temps or "telemetry_stopped_s" in samples else []),
            samples=samples,
        )

    @staticmethod
    def _max_temps(log: FlightLog, before_t: float) -> dict[int, float]:
        """Highest ESC.Temp per ESC in the 30 s before ``before_t`` (0 = not reported)."""
        out: dict[int, float] = {}
        if not log.has("ESC") or "Temp" not in log.fields("ESC"):
            return out
        for inst in log.instances("ESC"):
            t, temp = log.series("ESC", "Temp", inst)
            sel = (t >= before_t - 30.0) & (t <= before_t) & np.isfinite(temp)
            if np.any(sel) and float(np.max(temp[sel])) > 0:
                out[inst] = float(np.max(temp[sel]))
        return out

    # -- ESC temperature ----------------------------------------------------------

    def _temperatures(self, log: FlightLog) -> list[Finding]:
        if not log.has("ESC") or "Temp" not in log.fields("ESC"):
            return []
        # 255 is the full byte of the telemetry frame and no temperature: with many of them the line is misread, so no ESC on it is
        # judged (124711_0); a stray one is left out.
        full = [
            float(np.mean(log.series("ESC", "Temp", i)[1] == ESC_TEMP_FULL_BYTE))
            for i in log.instances("ESC")
        ]
        if max(full, default=0.0) > ESC_TEMP_FULL_SHARE:
            return []
        hot: list[tuple[int, float, float, float]] = []  # (esc, held max, over-80 s, over-140 s)
        start_hot: list[tuple[int, float]] = []
        t_first: float | None = None
        for inst in log.instances("ESC"):
            t, (temp, rpm) = log.series_many("ESC", ["Temp", "RPM"], inst)
            ok = np.isfinite(temp) & (temp != ESC_TEMP_FULL_BYTE)
            if not np.any(ok):
                continue
            t, temp, rpm = t[ok], temp[ok], rpm[ok]
            ok = ok[ok]
            # A reading already at the protection range on the log's first sample, with the
            # motor stopped, is no temperature the flight produced: an ESC heats up under load.
            # Such a reading (one log reads 140-160 degC from power-on and never rises) is
            # left unjudged and named.
            first = int(np.argmax(ok))
            if temp[first] >= ESC_TEMP_PROTECT_MIN_C and not (np.isfinite(rpm[first]) and rpm[first] > 0):
                start_hot.append((inst, float(temp[first])))
                continue
            armed = log.armed_mask(t)
            if armed is not None:
                t, temp = t[armed], temp[armed]
            ok = np.isfinite(temp)
            t, temp = t[ok], temp[ok]
            if temp.size == 0:
                continue
            over_lo = longest_run_above(t, temp, ESC_TEMP_PROTECT_MIN_C - 1e-9)
            if over_lo < TEMP_MIN_DURATION_S:
                continue
            over_hi = longest_run_above(t, temp, ESC_TEMP_PROTECT_MAX_C - 1e-9)
            # The highest temperature held for TEMP_MIN_DURATION_S, not a one-sample spike.
            held = _held_max(t, temp, TEMP_MIN_DURATION_S)
            hot.append((inst, held, over_lo, over_hi))
            first = t[np.argmax(temp >= ESC_TEMP_PROTECT_MIN_C)]
            t_first = float(first) if t_first is None else min(t_first, float(first))
        out: list[Finding] = []
        if start_hot:
            listing = ", ".join(f"ESC{inst} {temp:.0f} degC" for inst, temp in sorted(start_hot))
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO,
                    "ESC temperature telemetry not judged",
                    f"{len(start_hot)} ESC(s) already read {ESC_TEMP_PROTECT_MIN_C:.0f} degC or more on the "
                    f"log's first sample with the motor stopped ({listing}). An ESC heats up under load, so "
                    "this reading is probably not the ESC's temperature (or the log began right after a "
                    "flight); those ESCs are left out of the temperature check.",
                    message_types=["ESC"],
                    samples={"escs_not_judged": float(len(start_hot))},
                )
            )
        if not hot:
            return out
        hottest = max(hot, key=lambda h: h[1])
        beyond = [h for h in hot if h[3] >= TEMP_MIN_DURATION_S]
        sev = Severity.WARN if beyond else Severity.INFO
        listing = ", ".join(f"ESC{inst} {held:.0f} degC" for inst, held, _, _ in sorted(hot))
        msg = (
            f"While armed, {len(hot)} ESC(s) stayed at or above {ESC_TEMP_PROTECT_MIN_C:.0f} degC for "
            f"{TEMP_MIN_DURATION_S:.0f} s or more ({listing}). BLHeli_S starts limiting motor power at a "
            f"thermal-protection threshold set between {ESC_TEMP_PROTECT_MIN_C:.0f} and "
            f"{ESC_TEMP_PROTECT_MAX_C:.0f} degC, so these ESCs may have been limiting power"
        )
        msg += (
            f"; {len(beyond)} stayed above {ESC_TEMP_PROTECT_MAX_C:.0f} degC, beyond every threshold "
            "BLHeli_S allows."
            if beyond
            else "."
        )
        return out + [
            make_finding(
                self.id,
                sev,
                "Hot ESCs",
                msg,
                recommendation=(
                    "Check the ESCs' rating and cooling against the current drawn, and their thermal-"
                    "protection setting; a hot ESC that limits or cuts power drops the motor it drives."
                ),
                time_start_s=t_first,
                message_types=["ESC"],
                samples={
                    "hottest_esc": float(hottest[0]),
                    "hottest_held_temp_c": round(hottest[1], 0),
                    "escs_over_80c": float(len(hot)),
                    "escs_over_140c": float(len(beyond)),
                },
            )
        ]


def _by_peak_current(log: FlightLog, src: str) -> list[int | None]:
    """The battery monitors, the one with the highest current held for a second first: it feeds the (lift) motors."""
    peaks = {}
    for i in log.instances(src):
        t, curr = log.series(src, "Curr", i)
        second = np.floor(t)
        held = [float(np.median(curr[second == s])) for s in np.unique(second)]
        peaks[i] = max(held) if held and np.ptp(curr) > 0 else 0.0  # one that never moves reads no load
    return [*sorted(peaks, key=lambda i: -peaks[i])] or [None]


def _lying_still(log: FlightLog, t: float) -> bool:
    """Whether the first IMU measured no rotation in the second after ``t``."""
    imu = log.instances("IMU")
    ti, gyr = log.series_many("IMU", ["GyrX", "GyrY", "GyrZ"], imu[0] if imu else None)
    win = (ti >= t) & (ti <= t + 1.0)
    return bool(win.any()) and float(np.median(np.sqrt(sum(g[win] ** 2 for g in gyr)))) < LYING_GYRO_RADS


def _held_up(log: FlightLog, t: float) -> bool:
    """Whether the vehicle never fell in the FALL_S (HELI_FALL_S) after ``t`` (False when no climb rate is logged)."""
    tc, climb = log.series("QTUN" if log.meta.vehicle_kind == "plane" else "CTUN", "CRt")
    window = HELI_FALL_S if log.meta.vehicle_kind == "heli" else FALL_S
    after = climb[(tc >= t) & (tc <= t + window)]
    return after.size > 0 and float(after.min()) > -FALL_MS


def _still_aloft(log: FlightLog, t: float) -> bool:
    """Whether the vehicle was still in the air, and not falling, STILL_ALOFT_S after ``t``."""
    later = t + STILL_ALOFT_S
    over = next((b for a, b in log.armed_intervals() if a <= t <= b), t)
    baro = log.instances("BARO")
    tb, alt = log.series("BARO", "Alt", baro[0] if baro else None)
    then, last = alt[(tb >= later) & (tb < later + 1.0)], alt[(tb > over - 1.0) & (tb <= over)]
    if later > over - 1.0 or not then.size or not last.size:
        return False
    return float(np.nanmedian(then) - np.nanmedian(last)) >= STILL_ALOFT_M and _held_up(log, later)


def _free_fall(log: FlightLog) -> Finding | None:
    """Copter: the accelerometer shows free fall, without a yaw spin, while the outputs ask for thrust."""
    from .thrust_loss import on_motor_range

    setup = (
        _motor_setup(log)
        if log.meta.vehicle_kind == "copter" and log.has_all("IMU", "RCOU", "RATE")
        else None
    )
    if setup is None:
        return None
    channels, pmin, pmax, spin_min = setup
    channels = [c for c in channels if c in log.fields("RCOU")]
    tr, pwm = log.series_many("RCOU", channels)
    pwm = [on_motor_range(log, c, v) for c, v in zip(channels, pwm, strict=True)]
    ids: list[int | None] = [*log.instances("IMU")] or [None]
    imus = [log.series_many("IMU", ["AccX", "AccY", "AccZ"], i) for i in ids]
    t = max((ti for ti, _ in imus), key=lambda ti: ti.size)
    flying = log.flying_mask(t)
    if not len(pwm) or tr.size < 2 or t.size < 2 or flying is None:
        return None
    felt = []
    for ti, acc in imus:
        if ti.size > 1:
            stuck = np.append(
                np.all(np.diff(acc, axis=1) == 0, axis=0), False
            )  # a dead sensor, at 0 g or anywhere
            g = np.where(stuck, np.nan, np.sqrt(np.sum(np.square(acc), axis=0)) / G_MS2)
            felt.append(np.interp(t, ti, g, left=np.nan, right=np.nan))
    live = ~np.all(np.isnan(felt), axis=0)
    lift = np.full(t.shape, np.nan)
    lift[live] = np.nanmedian(np.array(felt)[:, live], axis=0)
    tc, climb = log.series("CTUN", "CRt")
    out = np.interp(t, tr, np.mean(pwm, axis=0))
    commanded_pwm = pmin + (spin_min + COMMAND_MARGIN) * (pmax - pmin)
    ty, yaw_rate = log.series("RATE", "Y")
    for run in intervals_above(t, (flying & (lift < FREE_FALL_G)).astype(float), 0.5, FREE_FALL_S):
        a, b = float(run.start_s), float(run.end_s)
        before = (t >= a - BASELINE_WINDOW_S) & (t < a - FREE_FALL_S)
        during = (t >= a) & (t <= b)
        if (
            not before.any()
            or not flying[before].all()
            or _held_up(log, a)
            or _tumbled_at(log, a) is not None
        ):
            continue
        after = climb[(tc >= a) & (tc <= a + FALL_S)]
        if after.size and float(after.min()) > float(np.interp(a, tc, climb)) - FALL_MS:
            continue  # it sank no faster than before: nothing fell
        turning = np.abs(yaw_rate[(ty >= a - FREE_FALL_S) & (ty <= a + FREE_FALL_S)])
        if not turning.size or float(turning.max()) >= FREE_FALL_YAW_DPS:
            continue
        carried, asked, now = float(np.nanmedian(lift[before])), float(np.median(out[before])), out[during]
        if carried < CARRIED_G or asked < commanded_pwm or float(now.min()) < asked:
            continue
        return make_finding(
            "esc",
            Severity.CRITICAL,
            POWER_LOSS_TITLE,
            f"From t={a:.1f}s the accelerometer read {float(np.median(lift[during])):.2f} g for {b - a:.1f} s, against "
            f"{carried:.2f} g before: free fall, while the motor outputs asked for more than in the hover before (mean "
            f"{float(np.mean(now)):.0f} us against {asked:.0f} us). An accelerometer reads what the propellers carry, so they "
            "carried almost nothing, and the craft did not start to spin as it does when a single motor stops: all motors "
            "had stopped lifting together. "
            "The log kept running, so the flight controller had power: the ESCs stopped driving the motors (thermal or "
            "another protection), or their common power feed or ground opened. A tilt toward one motor came after it and "
            "does not single that motor out.",
            recommendation="Check the ESC temperature and protection settings (a 4-in-1 ESC shuts all motors down at once), "
            "its cooling, and the battery and ESC power leads.",
            time_start_s=a,
            time_end_s=b,
            message_types=["IMU", "RCOU"],
            samples={
                "lift_g": round(float(np.median(lift[during])), 2),
                "lift_before_g": round(carried, 2),
                "mean_motor_output_pwm": round(float(np.mean(now))),
                "output_before_pwm": round(asked),
            },
        )
    return None


def _tumbled_at(log: FlightLog, t: float) -> float | None:
    """When the attitude error first passed TUMBLED_DEG in flight, within TUMBLED_LOOKBACK_S before ``t``."""
    ta, (dr, r, dp, p) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    over = (np.hypot((r - dr + 180.0) % 360.0 - 180.0, p - dp) > TUMBLED_DEG) & (ta < t)
    flying = log.flying_mask(ta)
    if flying is not None:
        over &= flying
    past = ta[over & (ta >= t - TUMBLED_LOOKBACK_S)]
    # A lean it had recovered from (a flip, a gust) is another event.
    return float(past[0]) if past.size and past[-1] >= t - TUMBLING_S else None


def _telemetry_stopped(log: FlightLog, t: float) -> float | None:
    """The latest moment the telemetry of every ESC (two or more) can have stopped for good, just before ``t``.

    None when one motor had stopped before the telemetry did: the failure began there.
    """
    last, step, speeds = [], 0.0, []
    for i in log.instances("ESC"):
        times, rpm = log.series("ESC", "RPM", i)
        if times.size:
            last.append(float(times[-1]))
            step = max(step, float(np.median(np.diff(times[-50:])))) if times.size > 1 else step
            speeds.append((float(rpm[-1]), float(np.max(rpm))))
    if any(now == 0 < top for now, top in speeds) and any(now > 0 for now, _ in speeds):
        return None
    if len(last) < 2 or max(last) - min(last) > SILENT_TOGETHER_S or not t - SILENT_LEAD_S <= max(last) <= t:
        return None
    end = max((float(x[-1]) for m in ("ATT", "RCOU") if (x := log.times(m)).size), default=t)
    return min(max(last) + step, t) if end - max(last) >= SILENT_S else None


def _no_lift(log: FlightLog) -> list[Finding]:
    """Copter: the throttle was opened wide, the craft stayed on the ground and the motors drew almost nothing."""
    src = "BAT" if log.has("BAT") else "CURR"
    monitors = [log.series(src, "Curr", i) for i in _by_peak_current(log, src)]
    monitors = [(tb, curr) for tb, curr in monitors if tb.size and np.nanmax(curr) > 0]
    t, (thr, alt) = log.series_many("CTUN", ["ThO", "Alt"])
    if not monitors or not t.size:
        return []  # no current sensor
    for a, b in log.armed_intervals():
        armed = (t >= a) & (t <= b)
        if not armed.any() or np.ptp(alt[armed]) >= NO_LIFT_CLIMB_M:
            continue
        for iv in intervals_above(t[armed], thr[armed], NO_LIFT_THROTTLE, NO_LIFT_S):
            drawn = []
            for tb, curr in monitors:
                now, idle = curr[(tb >= iv.start_s) & (tb <= iv.end_s)], curr[(tb >= a) & (tb < iv.start_s)]
                # What another load draws all the time says nothing about the motors.
                other = float(np.median(idle)) if idle.size else 0.0
                if now.size:
                    drawn.append(float(np.max(now)) - (other if other >= NO_LIFT_CURRENT_A else 0.0))
            if not drawn or max(drawn) >= NO_LIFT_CURRENT_A:
                continue
            peak = float(np.max(thr[(t >= iv.start_s) & (t <= iv.end_s)]))
            # The analog scale (AMP_PERVOLT before 3.6), or DroneCAN's; other monitors have none.
            names = ("BATT_AMP_PERVLT", "BATT_AMP_PERVOLT", "BATT_CURR_MULT")
            scale = next((f" ({n})" for n in names if n in log.params), "")
            return [
                make_finding(
                    "esc",
                    Severity.WARN,
                    "No lift-off at high throttle: the motors drew almost no current",
                    f"From t={iv.start_s:.1f}s the throttle output stayed above {NO_LIFT_THROTTLE:.0%} for "
                    f"{iv.end_s - iv.start_s:.1f} s and reached {peak:.0%} (CTUN.ThO), yet the copter never left the "
                    f"ground and the battery gave them {max(drawn):.1f} A at most. Motors that turn their propellers at "
                    "that throttle draw far more, so they were not spinning up: an ESC setting that limits power "
                    "(low-RPM power protection on low-kV motors, a power or current limit), an ESC protocol or "
                    f"endpoint mismatch, or no propellers fitted. A wrong current scale{scale} would hide a "
                    "real load.",
                    recommendation=(
                        "Compare the ESC settings with the motors (low-RPM power protection, current limit, protocol, "
                        "throttle calibration) and run a motor test with the propellers off."
                    ),
                    time_start_s=iv.start_s,
                    time_end_s=iv.end_s,
                    message_types=["CTUN", src],
                    samples={
                        "throttle_peak": round(peak, 2),
                        "current_max_a": round(float(np.max(drawn)), 1),
                    },
                )
            ]
    return []


def _motor_setup(log: FlightLog) -> tuple[list[str], float, float, float] | None:
    """(motor RCOU channels, PWM min, PWM max, spin-min share) for a copter or a QuadPlane.

    A QuadPlane's VTOL motors run the same AP_MotorsMulticopter with Q_-prefixed parameters
    (Q_M_SPIN_MIN, Q_M_PWM_MIN/MAX), on the outputs whose SERVOn_FUNCTION is a motor; a plane
    without Q_ENABLE has no multicopter motors to judge.
    """
    from .motors import MOTOR_FUNCTIONS, MotorsCheck
    from .thrust_loss import pwm_range

    if log.meta.vehicle_kind == "heli":
        n = next((n for n in range(1, 33) if int(log.params.get(f"SERVO{n}_FUNCTION", -1)) == HELI_RSC), None)
        if n is None or log.params.get(f"SERVO{n}_REVERSED"):
            return None
        low, high = (float(log.params.get(f"SERVO{n}_{k}", v)) for k, v in (("MIN", 1100.0), ("MAX", 1900.0)))
        return (
            ([f"C{n}"], low, high, float(log.params.get("H_RSC_IDLE", 0.0)) / 100.0) if low < high else None
        )
    channels, by_config = MotorsCheck._motor_channels(log)
    if log.meta.vehicle_kind != "plane":
        pmin, pmax = pwm_range(log)
        return channels, pmin, pmax, float(log.params.get("MOT_SPIN_MIN", MOT_SPIN_MIN_DEFAULT))
    if (
        not log.params.get("Q_ENABLE")
        or not by_config
        or not any(
            log.param(f"SERVO{n}_FUNCTION", f"RC{n}_FUNCTION") in MOTOR_FUNCTIONS for n in range(1, 33)
        )
    ):
        return None
    pmin, pmax = pwm_range(log)
    return channels, pmin, pmax, float(log.params.get("Q_M_SPIN_MIN", MOT_SPIN_MIN_DEFAULT))


def _held_max(times: np.ndarray, vals: np.ndarray, hold_s: float) -> float:
    """Highest level ``vals`` stayed at or above for ``hold_s`` (the max of rolling minima)."""
    best = float("-inf")
    j = 0
    for i in range(times.size):
        while times[i] - times[j] > hold_s:
            j += 1
        if times[i] - times[j] >= hold_s * 0.9:
            best = max(best, float(np.min(vals[j : i + 1])))
    return best if np.isfinite(best) else float(np.max(vals))


def _forward_motor_cut(log: FlightLog) -> Finding | None:
    """Plane: the throttle stayed open while the current collapsed against the same throttle earlier."""
    from .attitude import PLANE_Q_MODES, vtol_motors_on

    src = next((m for m in ("BAT", "CURR") if "Curr" in log.fields(m)), None)
    field = next((f for f in ("ThO", "ThrOut") if f in log.fields("CTUN")), None)  # ThrOut before 4.0
    if src is None or field is None or not log.has_all("BARO", "GPS"):
        return None
    bt, (volt, curr) = log.series_many(src, ["Volt", "Curr"], min(log.instances(src), default=None))
    ct, thr = log.series("CTUN", field)
    if not bt.size or not ct.size or not np.nanmax(curr) >= MIN_FLIGHT_CURRENT_A:
        return None
    t = np.arange(max(bt[0], ct[0]), min(bt[-1], ct[-1]), FORWARD_GRID_S)
    volt, curr, thr = np.interp(t, bt, volt), np.interp(t, bt, curr), np.interp(t, ct, thr)
    lifted, fly = vtol_motors_on(log, t), ~log.mode_mask(t, PLANE_Q_MODES)
    flying = log.flying_mask(t)
    if flying is not None:
        fly &= flying
        lifted &= flying
    # Lift motors that hold the craft up on next to no current are not on this sensor: it reads the forward motor alone (141495_1).
    hover = curr[lifted & (thr <= 0)]
    apart = hover.size * FORWARD_GRID_S >= FORWARD_REFERENCE_S and np.median(hover) < MIN_FLIGHT_CURRENT_A
    if not apart:
        fly &= ~lifted
    is_open = fly & (thr >= FORWARD_THROTTLE)

    def usual(start: int, i: int) -> float:
        """Median current before ``start`` at the throttle of ``i``."""
        same = curr[:start][fly[:start] & (np.abs(thr[:start] - thr[i]) <= FORWARD_SAME_THROTTLE)]
        return float(np.median(same)) if same.size * FORWARD_GRID_S >= FORWARD_REFERENCE_S else 0.0

    recovered: Finding | None = None  # reported only when no later cut was the last one
    i = 0
    while i < t.size:
        start, reference = i, usual(i, i) if is_open[i] else 0.0
        while (
            i < t.size
            and fly[i]
            and reference >= MIN_FLIGHT_CURRENT_A
            and curr[i] <= FORWARD_CUT_SHARE * reference
        ):
            i += 1
            if i < t.size:
                # Under half throttle only where the motor had drawn a current that would show.
                reference = usual(start, i) or (reference if is_open[i] else 0.0)
        run = slice(start, i)
        i = max(i, start + 1)
        if (run.stop - start) * FORWARD_GRID_S < FORWARD_CUT_S:
            continue
        t0, t1 = float(t[start]), float(t[run.stop - 1])
        v_before, v_after = float(np.median(volt[max(0, start - 20) : start])), float(np.median(volt[run]))
        ends = np.array([t0, t1])
        alt = np.interp(ends, *log.series("BARO", "Alt", min(log.instances("BARO"), default=None)))
        spd = np.interp(ends, *log.series("GPS", "Spd", min(log.instances("GPS"), default=None)))
        energy = alt + spd**2 / (2 * 9.80665)
        if v_after < VOLTAGE_HELD_SHARE * v_before or energy[0] - energy[1] < FORWARD_ENERGY_LOST_M:
            continue
        drew, now = usual(start, run.stop - 1) or usual(start, start), float(np.median(curr[run]))
        # A motor that later drew its current again at a throttle of the cut, on the wing in the same flight, had not failed. Flying
        # speed keeps out a run on the ground after the landing (140979_1).
        landing = next((b for a, b in log.armed_intervals() if a <= t1 <= b), float(t[-1]))
        low, high = thr[run].min() - FORWARD_SAME_THROTTLE, thr[run].max() + FORWARD_SAME_THROTTLE
        speed = np.interp(t, *log.series("GPS", "Spd", min(log.instances("GPS"), default=None)))
        later = (t > t1) & (t <= landing) & fly & (thr >= low) & (thr <= high) & (speed >= spd[0] / 2)
        back = later & (curr > FORWARD_CUT_SHARE * drew)
        came_back = np.count_nonzero(back) * FORWARD_GRID_S >= FORWARD_REFERENCE_S
        before = thr[max(0, start - round(FORWARD_EASED_S / FORWARD_GRID_S)) : start + 1]
        eased = came_back and float(before.max() - np.median(thr[run])) > FORWARD_SAME_THROTTLE
        finding = make_finding(
            "esc",
            Severity.INFO if eased else Severity.WARN if came_back else Severity.CRITICAL,
            FORWARD_UNLOADED_TITLE if eased else FORWARD_POWER_LOSS_TITLE,
            f"From {t0:.1f} s, for {t1 - t0:.0f} s, the throttle was at {np.median(thr[run]):.0f}% but the battery gave only "
            f"{now:.1f} A; the same throttle had drawn {drew:.0f} A earlier in this flight. The voltage held ({v_before:.1f} V "
            f"before, {v_after:.1f} V after), so the battery was still there"
            + (". " if eased else ": the motor had stopped pulling. ")
            + f"The plane went "
            f"from {alt[0]:.0f} m and {spd[0]:.0f} m/s to {alt[1]:.0f} m and {spd[1]:.0f} m/s. "
            + (
                f"This sensor reads the forward motor alone: {np.median(hover):.1f} A while the lift motors held the craft up. "
                if apart
                else ""
            )
            + (
                "Later in the same flight the motor drew its current again at that throttle, so it had not failed for good. "
                + (
                    "The throttle had just come down here, and a propeller that the air still turns draws as little, so this is "
                    "most likely no fault; a contact or an ESC that cuts out for a moment looks the same."
                    if eased
                    else "A propeller that turns with little load (the throttle just closed, or a dive) draws as little; a "
                    "contact or an ESC that cuts out for a moment does too."
                )
                if came_back
                else "That is an ESC that shut down or limited itself (heat, low-voltage or another protection, a desync), its "
                "power lead or signal, or the motor."
            ),
            recommendation="Nothing to do unless it comes back while the throttle stays up."
            if eased
            else "Check the ESC's rating, cooling and protection settings (thermal and low-voltage cut-off), its "
            "power and signal connections, and the motor. Run full throttle on the bench for as long as the climb lasted "
            "and watch the current and the ESC's temperature.",
            time_start_s=t0,
            time_end_s=t1,
            message_types=[src, "CTUN", "BARO", "GPS"],
            samples={
                "current_a": round(now, 1),
                "current_same_throttle_earlier_a": round(drew, 1),
                "throttle_pct": round(float(np.median(thr[run])), 0),
                "volt_before": round(v_before, 2),
                "volt_after": round(v_after, 2),
                "energy_height_lost_m": round(float(energy[0] - energy[1]), 0),
            },
        )
        if not came_back:
            return finding
        recovered = recovered or finding
    return recovered


def _forward_motor_glide(log: FlightLog) -> Finding | None:
    """Plane without a current sensor: it glides down with the throttle open, where it had climbed before."""
    from .attitude import PLANE_Q_MODES, vtol_motors_on

    if any(np.nanmax(log.series(m, "Curr")[1], initial=0.0) >= MIN_FLIGHT_CURRENT_A for m in ("BAT", "CURR")):
        return None  # the current tells (_forward_motor_cut)
    field = next((f for f in ("ThO", "ThrOut") if f in log.fields("CTUN")), None)
    if field is None or not log.has_all("BARO", "GPS", "ATT"):
        return None
    ct, thr = log.series("CTUN", field)
    bt, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    gt, ground = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    ta, (roll, des_pitch) = log.series_many("ATT", ["Roll", "DesPitch"])
    if min(ct.size, bt.size, gt.size, ta.size) < 2:
        return None
    if np.nanmax(np.abs(thr)) <= 1.5:
        thr = thr * 100.0  # a telemetry log: a fraction
    t = np.arange(max(ct[0], bt[0], gt[0], ta[0]), min(ct[-1], bt[-1], gt[-1], ta[-1]), FORWARD_GRID_S)
    n = round(GLIDE_S / FORWARD_GRID_S)
    if t.size <= n:
        return None
    thr, alt = np.interp(t, ct, thr), np.interp(t, bt, alt)
    speeds = [np.interp(t, gt, ground)]
    if "As" in log.fields("CTUN"):
        speeds.append(np.interp(t, *log.series("CTUN", "As")))
    fly = ~log.mode_mask(t, PLANE_Q_MODES) & ~vtol_motors_on(log, t)
    flying = log.flying_mask(t)
    if flying is not None:
        fly &= flying

    def mean(x: np.ndarray) -> np.ndarray:
        total = np.concatenate(([0.0], np.cumsum(x)))
        return (total[n:] - total[:-n]) / n

    # Window k covers the grid from k to k + n - 1.
    opened, flown = mean(thr), mean(fly) == 1.0
    energy = [alt + v**2 / (2 * G_MS2) for v in speeds]
    rates = np.array([(e[n - 1 :] - e[: t.size - n + 1]) / GLIDE_S for e in energy])
    level = (mean(np.abs(np.interp(t, ta, roll)) > GLIDE_BANK_DEG) == 0) & (
        mean(np.interp(t, ta, des_pitch)) >= 0
    )
    down = flown & level & (opened >= GLIDE_THROTTLE) & (rates.max(axis=0) <= -GLIDE_LOSS_MS)
    for k in np.flatnonzero(down).tolist():
        earlier = np.flatnonzero(flown[: max(k - n, 0)] & (opened[: max(k - n, 0)] <= opened[k]))
        # The windows with the most throttle of those compare best.
        best = earlier[opened[earlier] >= opened[k] - FORWARD_SAME_THROTTLE]
        if best.size * FORWARD_GRID_S < GLIDE_REFERENCE_S:
            continue
        if speeds[-1][k] > GLIDE_FAST * float(np.median(mean(speeds[-1])[best])):
            continue  # it came out of a dive: drag eats the extra speed at any throttle
        gained = float(np.median(rates.min(axis=0)[best]))
        if gained < GLIDE_GAIN_MS:
            continue
        # A stopped motor stays stopped: no later window gains energy again.
        if np.any(flown[k:] & (rates.min(axis=0)[k:] >= GLIDE_REGAIN_MS)):
            continue
        a, b = k, int(np.flatnonzero(down)[-1]) + n - 1
        lost = min(float(e[a] - e[b]) for e in energy) / float(t[b] - t[a])
        return make_finding(
            "esc",
            Severity.CRITICAL,
            FORWARD_POWER_LOSS_TITLE,
            f"From {t[a]:.0f} s to {t[b]:.0f} s the throttle was at {np.mean(thr[a : b + 1]):.0f}% on average and the plane was "
            f"asked to hold its nose up, yet it sank from {alt[a]:.0f} m to {alt[b]:.0f} m and lost height and speed together "
            f"(energy height, alt + v^2/2g) at {lost:.1f} m/s. With no more throttle it had gained {gained:.1f} m/s earlier in "
            "this flight. That is a glide: the motor gave little or no thrust. This log has no motor current to confirm it. An ESC "
            "that shut down or limited itself (heat, low-voltage or another protection, a desync), an empty battery, a lost "
            "propeller or the motor itself do this; a plane held in a deep stall loses energy too.",
            recommendation="Check the ESC, its power and signal connections and its low-voltage and thermal cut-off, the "
            "battery, the propeller and the motor. Run full throttle on the bench for as long as the flight lasted, and "
            "fit a battery monitor with a current sensor.",
            time_start_s=float(t[a]),
            time_end_s=float(t[b]),
            message_types=["CTUN", "BARO", "GPS", "ATT"],
            samples={
                "throttle_pct": round(float(np.mean(thr[a : b + 1]))),
                "energy_height_loss_ms": round(lost, 1),
                "energy_height_gain_earlier_ms": round(gained, 1),
            },
        )
    return None


def _silent_escs(log: FlightLog) -> list[Finding]:
    """Motors that bidirectional DShot is asked of and that never sent their speed, while others do."""
    from ..snapshot import output_channels  # late: the snapshot reads the checks

    asked = int(log.params.get("SERVO_BLH_BDMASK", 0))
    speaking = set(log.instances("ESC"))
    motors = {
        what: int(ch[1:])
        for what, ch in output_channels(log).items()
        if re.fullmatch(r"motor\d+(_c\d+)?", what)
    }
    wanted = {what: out for what, out in motors.items() if asked >> (out - 1) & 1}
    # An ESC record carries its output's number. Older builds and boards count from their second group of outputs: none matches then.
    silent = {what: out for what, out in wanted.items() if out - 1 not in speaking}
    if not silent or len(silent) == len(wanted):
        return []
    names = ", ".join(f"{re.sub('_.*', '', what)} (output {out})" for what, out in silent.items())
    notch = [
        p
        for p in ("INS_HNTCH", "INS_HNTC2")
        if log.params.get(f"{p}_ENABLE") and log.params.get(f"{p}_MODE") == NOTCH_BY_ESC
    ]
    return [
        make_finding(
            EscCheck.id,
            Severity.WARN if notch else Severity.INFO,
            SILENT_ESC_TITLE,
            f"SERVO_BLH_BDMASK {asked} asks for bidirectional DShot on {len(wanted)} motor outputs, and {names} never sent a speed in this log, while the "
            "others did. On many boards only some of the outputs can read the answer of the ESC back; else the ESC or its firmware does not send it."
            + (
                f" {' and '.join(p + '_MODE' for p in notch)} 3 sets the notch by these speeds, so the noise of the silent motors is not filtered."
                if notch
                else ""
            ),
            recommendation="Look up in the board's documentation which outputs do bidirectional DShot, and put the motors on those (SERVOn_FUNCTION). If the "
            "output can, check the firmware of that ESC. "
            + ("Until all motors report, let the notch follow the throttle (mode 1)." if notch else ""),
            # A property of the setup, not an event: no time.
            message_types=["ESC", "PARM"],
            samples={"motors_asked": len(wanted), "motors_silent": len(silent)},
        )
    ]
