# SPDX-License-Identifier: AGPL-3.0-only
"""Plane: a launch thrown so steeply, or so slowly, that the aircraft could not gain flying speed.

A hand or bungee launch shows in the log as one hard forward acceleration (IMU.AccX) from a
standstill. A wing thrown near the vertical spends that push and its thrust on climbing: it
stops, stalls and comes back down within seconds, whatever the autopilot commands. The wiki
asks for a throw at 0 to 5 degrees of pitch (Automatic Takeoff, "Hand Launching"), and the
firmware refuses to start the motor at 45 degrees or more ("Bad launch AUTO"), but it tests
that only when the acceleration arrives, not when the aircraft leaves the hand.

The check takes the first such jolt of each armed period, while the aircraft had neither moved
nor climbed before it, and reads the pitch just before it. It reports only a steep throw after
which the aircraft was back at its launch height within seconds: one that flew away was strong
enough to climb like that.

A launch that was not steep can still be too slow: the aircraft leaves the hand, turns away from the attitude it is
told to hold and is down again without ever having reached AIRSPEED_MIN. Below that speed the wing carries too
little and the surfaces cannot hold the aircraft against the motor's torque.
"""

from __future__ import annotations

import re

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import CRIT_DEG, PLANE_NO_TARGET_MODES, _plane_speed
from .base import Check, register_check
from .util import make_finding, wrap_180

# The firmware's own limit for a launch (Plane::auto_takeoff_check, ArduPlane/takeoff.cpp,
# Plane-4.6.3: pitch_sensor >= 4500 is "Bad launch AUTO").
STEEP_PITCH_DEG = 45.0
# Design choice: the throw is the first forward jolt this hard. In the fixed-wing forum logs a
# hand or bungee launch peaks at 32-129 m/s^2 and a take-off roll stays under 10.
THROW_ACC_MS2 = 25.0
# The pitch is read this long before the jolt's peak: the throw itself rotates the aircraft.
PITCH_LEAD_S = 0.2
# Before the throw the aircraft is held still: no more ground speed or climb than this.
STILL_SPEED_MS = 3.0
STILL_CLIMB_M = 3.0
# The throw is the jolt that lifted the aircraft CLIMBED_M within CLIMB_WITHIN_S; its peak is
# read over JOLT_S. "Came straight back down" is at the launch height again within BACK_DOWN_S.
CLIMBED_M = 2.0
CLIMB_WITHIN_S = 2.0
JOLT_S = 0.3
BACK_DOWN_S = 10.0
# A slow launch. Design choice: the aircraft leaves the hand when the GPS speed first passes STILL_SPEED_MS with a
# forward push of PUSH_ACC_MS2 within PUSH_S of it (a take-off roll stays under 10), and it is more than CRIT_DEG off
# its demanded roll or pitch for LOST_FOR_S within LOST_WITHIN_S, at no time having reached AIRSPEED_MIN.
PUSH_ACC_MS2 = 18.0
PUSH_S = 1.0
LOST_WITHIN_S = 3.0
LOST_FOR_S = 0.4
# Down is down for good: the ground speed falls under STILL_SPEED_MS and stays there for STOPPED_FOR_S.
STOPPED_FOR_S = 3.0
# Design choice: with the throttle at half or more, a motor that draws less than a tenth of the most it drew did not run.
MOTOR_THROTTLE, MOTOR_SHARE, MOTOR_WORKS_A = 50.0, 0.1, 5.0
# Plane::auto_takeoff_check (ArduPlane/takeoff.cpp, 3.8.5 to 4.6.3): the forward acceleration passes TKOFF_THR_MINACC, the firmware waits
# TKOFF_THR_DELAY and starts the motor if the GPS speed is over TKOFF_THR_MINSPD then or within 100 ms after it; else it starts over.
LAUNCH_SEEN = re.compile(r"Armed AUTO, xaccel = ([\d.]+) m/s/s, waiting ([\d.]+) sec")
LAUNCH_TAKEN, LAUNCH_BAD = "Triggered AUTO", "Bad launch AUTO"
LAUNCH_WINDOW_S = 0.1
# Design choice: thrown, not shaken, when the GPS speed passes this within CLIMB_WITHIN_S.
THROWN_MS = 5.0
NOT_TAKEN_TITLE = "The motor never started: the throw did not meet the automatic take-off's conditions"
STEEP_TITLE = "Launched too steeply to fly"
SLOW_TITLE = "Launched too slowly to fly"


def _stops(tg: np.ndarray, ground: np.ndarray, after: float) -> float | None:
    """When the ground speed is under STILL_SPEED_MS to stay, within BACK_DOWN_S after ``after``; None when it flew on."""
    for i in np.flatnonzero((tg >= after) & (tg <= after + BACK_DOWN_S)):
        if (ground[(tg >= tg[i]) & (tg <= tg[i] + STOPPED_FOR_S)] < STILL_SPEED_MS).all():
            return float(tg[i])
    # The recording may end with the impact.
    return after if not tg.size or tg[-1] < after + STOPPED_FOR_S else None


def _on_ground_until(
    tg: np.ndarray, ground: np.ndarray, tb: np.ndarray, alt: np.ndarray, down: float, launch_alt: float
) -> float:
    """When the aircraft that came down at ``down`` next climbed or moved, else the end of the log."""
    stopped = _stops(tg, ground, down)
    after = down if stopped is None else stopped
    moves = [
        *tb[(tb > down) & (alt >= launch_alt + STILL_CLIMB_M)][:1],
        *tg[(tg > after) & (ground > STILL_SPEED_MS)][:1],
    ]
    return float(min(moves, default=tb[-1]))


def _throttle_and_current(log: FlightLog) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """(times, (throttle in percent, battery current)) at the battery samples; empty without both."""
    src = "BAT" if log.has("BAT") else "CURR"  # CURR up to Plane 3.8
    t, amps = log.series(src, "Curr", min(log.instances(src), default=None))
    tc, throttle = log.series("CTUN", "ThO")
    if not t.size or not tc.size:
        return np.array([]), (np.array([]), np.array([]))
    return t, (np.interp(t, tc, throttle), amps)


@register_check
class LaunchCheck(Check):
    id = "launch"
    title = "Launch angle"
    category = "launch"
    requires = {"IMU", "ATT", "BARO"}
    vehicles = {"plane"}
    description = (
        "A hand or bungee launch so nose-high or so slow that the plane never gained flying speed and came straight "
        "back down."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        ti, acc = log.series("IMU", "AccX", min(log.instances("IMU"), default=None))
        tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
        tp, pitch = log.series("ATT", "Pitch")
        if not (ti.size and tb.size and tp.size):
            return []
        tg, speed = (
            log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
            if log.has("GPS")
            else (np.array([]), np.array([]))
        )
        out: list[Finding] = []
        slow = [f for a, b in log.armed_intervals() if (f := self._slow_launch(log, a, b)) is not None]
        for a, b in log.armed_intervals():
            throw = self._throw(ti, acc, tb, alt, a, b)
            if throw is None:
                continue
            t0, peak = throw
            held = alt[(tb >= a) & (tb < t0)]
            if np.any((tg >= a) & (tg < t0) & (speed > STILL_SPEED_MS)) or np.ptp(held) > STILL_CLIMB_M:
                continue  # already flying (or carried about): a later jolt is not the launch
            angle = float(np.interp(t0 - PITCH_LEAD_S, tp, pitch))
            if angle < STEEP_PITCH_DEG:
                continue
            ground = float(np.interp(t0, tb, alt))
            after = np.flatnonzero((tb > t0) & (tb <= min(b, t0 + BACK_DOWN_S)))
            up = int(after[int(np.argmax(alt[after]))])
            down = next((int(k) for k in after if k > up and alt[k] <= ground), None)
            if down is None or (tg.size and _stops(tg, speed, float(tb[down])) is None):
                continue
            t_down = float(tb[down])
            top = float(alt[up] - ground)
            until = _on_ground_until(tg, speed, tb, alt, t_down, ground)
            out.append(
                make_finding(
                    self.id,
                    Severity.CRITICAL,
                    STEEP_TITLE,
                    f"The aircraft was thrown at t={t0:.1f}s (IMU.AccX {peak:.0f} m/s^2) while pointing "
                    f"{angle:.0f} deg nose-up. It rose {top:.0f} m and was back at its launch height "
                    f"{t_down - t0:.1f} s later: that close to the vertical the throw and the thrust are spent on "
                    "climbing, so the wing never reached flying speed and stalled.",
                    recommendation=(
                        "Throw the aircraft level or only slightly nose-up, into the wind, and let the autopilot raise "
                        "the nose. If the motor pulls it out of the hand nose-high, delay the throttle "
                        "(TKOFF_THR_DELAY, TKOFF_THR_MINACC) until after the throw."
                    ),
                    time_start_s=t0,
                    time_end_s=t_down,
                    message_types=["IMU", "ATT", "BARO"],
                    samples={
                        "launch_pitch_deg": round(angle, 1),
                        "launch_acc_ms2": round(peak, 1),
                        "height_gained_m": round(top, 1),
                        "on_ground_until_s": round(until, 1),
                    },
                )
            )
        missed = self._not_taken(log)
        out += missed
        steep = [(f.evidence.time_start_s or 0.0, f.evidence.time_end_s or 0.0) for f in out]
        near = PUSH_S + CLIMB_WITHIN_S
        return out + [
            f
            for f in slow
            if not any(t0 - near <= (f.evidence.time_start_s or 0.0) <= t1 + near for t0, t1 in steep)
        ]

    def _not_taken(self, log: FlightLog) -> list[Finding]:
        """Throws the firmware noticed and yet did not start the motor for."""
        said = [
            (float(m["timestamp"]), str(m.get("Message") or ""))
            for m in log.get("MSG")
            if isinstance(m.get("timestamp"), (int, float))
        ]
        tg, ground = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
        found = []
        for t0, text in said:
            seen = LAUNCH_SEEN.match(text)
            if seen is None:
                continue
            wait = float(seen[2])
            # On wheels the plane keeps rolling until the speed is there, and the motor starts then.
            after = [m for t, m in said if t0 <= t <= t0 + wait + BACK_DOWN_S]
            before = ground[(tg >= t0 - 2 * PUSH_S) & (tg <= t0 - PUSH_S)]
            after_speed = ground[(tg >= t0) & (tg <= t0 + CLIMB_WITHIN_S)]
            if (
                any(m.startswith(LAUNCH_TAKEN) for m in after)
                or (before > STILL_SPEED_MS).any()  # it was flying already
                or not after_speed.size
                or after_speed.max() < THROWN_MS
            ):
                continue
            asked = tg[(tg <= t0 + wait + LAUNCH_WINDOW_S)]
            speed = float(ground[asked.size - 1]) if asked.size else 0.0
            found.append((t0, float(seen[1]), wait, speed, any(m.startswith(LAUNCH_BAD) for m in after)))
        if not found:
            return []
        t0, push, wait, speed, bad = found[-1]
        need = float(log.params.get("TKOFF_THR_MINSPD", 0.0))
        if bad:
            why = 'the plane was pitched or rolled too far at that moment ("Bad launch AUTO": nose 45 deg up or 30 deg down, or 30 deg of roll). '
        elif need and speed <= need:
            why = (
                f"the GPS speed was {speed:.1f} m/s then, and TKOFF_THR_MINSPD asks for more than {need:g}. The GPS speed comes late, so a "
                "hand launch rarely has both the push and the speed in that short time. "
            )
        else:
            return []  # neither condition explains it
        return [
            make_finding(
                self.id,
                Severity.WARN
                if any(t > t0 and m.startswith(LAUNCH_TAKEN) for t, m in said)
                else Severity.CRITICAL,
                NOT_TAKEN_TITLE,
                f"At t={t0:.1f}s the firmware noticed the throw (forward acceleration {push:g} m/s^2, TKOFF_THR_MINACC), waited {wait:g} s "
                f'(TKOFF_THR_DELAY) and then had {LAUNCH_WINDOW_S:g} s to start the motor, but it never announced "{LAUNCH_TAKEN}": '
                + why
                + "Without that the throttle stays at zero and the plane glides to the ground."
                + (f" The same happened {len(found)} times in this log." if len(found) > 1 else ""),
                recommendation="Throw again with the plane level."
                if bad
                else "For a hand launch set TKOFF_THR_MINSPD to 0 and let TKOFF_THR_MINACC and TKOFF_THR_DELAY decide, with the propeller clear of the "
                "hand; for a catapult raise TKOFF_THR_DELAY until the plane has that speed.",
                time_start_s=t0 - PUSH_S,
                time_end_s=t0 + wait + LAUNCH_WINDOW_S,
                message_types=["MSG", "GPS"],
                samples={
                    "speed_then_mps": round(speed, 1),
                    "speed_asked_mps": need,
                    "launches_missed": len(found),
                },
            )
        ]

    def _slow_launch(self, log: FlightLog, a: float, b: float) -> Finding | None:
        """The launch of the armed period [a, b], when control was lost before it reached AIRSPEED_MIN."""
        name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")  # renamed in Plane 4.5
        slowest = log.params.get(name)
        if not slowest or log.params.get("Q_ENABLE") or not log.has("GPS"):
            return None
        tt, (roll, pitch, want_roll, want_pitch) = log.series_many(
            "ATT", ["Roll", "Pitch", "DesRoll", "DesPitch"]
        )
        error = np.maximum(np.abs(wrap_180(roll - want_roll)), np.abs(pitch - want_pitch))
        tg, (ground, status) = log.series_many(
            "GPS", ["Spd", "Status"], min(log.instances("GPS"), default=None)
        )
        ti, acc = log.series("IMU", "AccX", min(log.instances("IMU"), default=None))
        tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
        speed, source, types = _plane_speed(log, tg)
        inside = (tg >= a) & (tg <= b)
        # The ground speed counts too: a dead sensor reads nothing.
        fast = np.flatnonzero(inside & ((speed >= slowest) | (ground >= slowest)))
        leaves = np.flatnonzero(
            inside[1:] & inside[:-1] & (ground[:-1] <= STILL_SPEED_MS) & (ground[1:] > STILL_SPEED_MS)
        )
        for g in leaves + 1:
            t0 = float(tg[g])
            push = acc[(ti >= t0 - PUSH_S) & (ti <= t0 + PUSH_S)]
            if not push.size or push.max() < PUSH_ACC_MS2:
                continue
            soon = np.flatnonzero((tt >= t0) & (tt <= min(b, t0 + LOST_WITHIN_S)) & (error > CRIT_DEG))
            k = next(
                (
                    int(i)
                    for i in soon
                    if (error[(tt >= tt[i]) & (tt <= tt[i] + LOST_FOR_S)] > CRIT_DEG).all()
                ),
                None,
            )
            if k is None:
                continue
            t_lost = float(tt[k])
            if fast.size and tg[fast[0]] <= t_lost:
                return None  # it flew
            if "ARSP" not in types and not (status[(tg >= t0 - PUSH_S) & (tg <= t_lost)] >= 3).all():
                continue
            ground_alt = float(np.interp(t0 - PUSH_S, tb, alt))
            down = tb[(tb > t_lost) & (tb <= min(b, t_lost + BACK_DOWN_S)) & (alt <= ground_alt)]
            known = np.isfinite(speed[(tg >= t0) & (tg <= t_lost)]).any()
            stopped = _stops(tg, ground, float(down[0])) if down.size else None
            if known and stopped is not None and not log.mode_mask(tt[k : k + 1], PLANE_NO_TARGET_MODES)[0]:
                break
        else:
            return None
        until_lost = (tg >= t0 - PUSH_S) & (tg <= t_lost)
        reached = float(np.nanmax(speed[until_lost]))
        if reached < STILL_SPEED_MS:  # the aircraft moved, so the sensor is dead
            reached, source, types = float(ground[until_lost].max()), "the GPS ground speed", ["GPS"]
        t_down = float(down[0])
        until = _on_ground_until(tg, ground, tb, alt, t_down, ground_alt)
        still_air = source.startswith("the GPS ground speed (") or types == ["GPS"]
        tc, (throttle, amps) = _throttle_and_current(log)
        near = (tc >= t0) & (tc <= t_lost)
        dead_motor = (
            near.any()
            and throttle[near].min() >= MOTOR_THROTTLE
            and amps.max() >= MOTOR_WORKS_A
            and amps[near].max() < MOTOR_SHARE * amps.max()
        )
        axis = "roll" if abs(wrap_180(roll - want_roll)[k]) >= abs(pitch - want_pitch)[k] else "pitch"
        return make_finding(
            self.id,
            Severity.WARN if still_air else Severity.CRITICAL,  # a headwind may have carried it
            SLOW_TITLE,
            f"The aircraft was launched at t={t0:.1f}s (IMU.AccX {push.max():.0f} m/s^2) and at t={t_lost:.1f}s it was "
            f"{error[k]:.0f} deg off its demanded {axis} and stayed off. Until then it had reached {reached:.1f} m/s, and {name} is {slowest:.0f} m/s; it "
            f"was back at its launch height at t={t_down:.1f}s. {name} belongs 20% above the stall speed. Close to the stall the wing carries too little, and "
            "ailerons and elevator are too weak to hold the aircraft, also against the torque of its motor. "
            f"The speed is {source}"
            + (
                "; a headwind it does not contain would add to it, so in wind this launch may have been fast enough."
                if still_air
                else "."
            )
            + (
                f" The motor did not run: the throttle was at {throttle[near].min():.0f}% and the battery gave "
                f"{amps[near].max():.1f} A, against {amps.max():.0f} A at another time in this log."
                if dead_motor
                else ""
            ),
            recommendation=(
                "Find out first why the motor did not run (ESC, its signal, arming). " if dead_motor else ""
            )
            + (
                "Throw harder and level, into the wind, or use a bungee or a runway. Start the motor after the throw "
                "and not in the hand (TKOFF_THR_MINACC, TKOFF_THR_DELAY), so its torque does not turn a slow aircraft. "
                "If the throw was a strong one, check the direction of the control surfaces, the centre of gravity and "
                "the thrust before the next launch."
            ),
            time_start_s=min(t0, t_lost - 0.1),
            time_end_s=t_down,
            message_types=["GPS", "IMU", "ATT", "BARO", *(m for m in types if m != "GPS")],
            samples={
                "fastest_mps": round(reached, 1),
                "slowest_allowed_mps": round(float(slowest), 1),
                "launch_acc_ms2": round(float(push.max()), 1),
                "on_ground_until_s": round(until, 1),
            },
        )

    @staticmethod
    def _throw(
        ti: np.ndarray, acc: np.ndarray, tb: np.ndarray, alt: np.ndarray, a: float, b: float
    ) -> tuple[float, float] | None:
        """(time, forward acceleration) of the first jolt in [a, b] the aircraft left the ground with.

        A shake while it is still held (some pilots arm the launch detector that way) lifts nothing.
        """
        for k in np.flatnonzero((ti >= a) & (ti <= b) & (acc >= THROW_ACC_MS2)):
            t0 = float(ti[k])
            soon = alt[(tb > t0) & (tb <= t0 + CLIMB_WITHIN_S)]
            if np.any((tb >= a) & (tb < t0)) and np.any(soon >= np.interp(t0, tb, alt) + CLIMBED_M):
                return t0, float(acc[(ti >= t0) & (ti <= t0 + JOLT_S)].max())
        return None
