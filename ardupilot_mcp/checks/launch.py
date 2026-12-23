# SPDX-License-Identifier: AGPL-3.0-only
"""Plane: a launch thrown so steeply that the aircraft could not gain flying speed.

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
"""

from __future__ import annotations

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import make_finding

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


@register_check
class LaunchCheck(Check):
    id = "launch"
    title = "Launch angle"
    category = "launch"
    requires = {"IMU", "ATT", "BARO"}
    vehicles = {"plane"}
    description = (
        "A hand or bungee launch thrown so nose-high that the plane never gained flying speed and came straight "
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
            if down is None:
                continue
            t_down = float(tb[down])
            top = float(alt[up] - ground)
            again = tb[(tb > t_down) & (alt >= ground + STILL_CLIMB_M)]
            out.append(
                make_finding(
                    self.id,
                    Severity.CRITICAL,
                    "Launched too steeply to fly",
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
                        "on_ground_until_s": round(float(again[0]) if again.size else float(tb[-1]), 1),
                    },
                )
            )
        return out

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
