# SPDX-License-Identifier: AGPL-3.0-only
"""Scheduler timing & log gaps check.

Two independent signals about whether the autopilot's main loop kept up and
whether the log itself is continuous:

* **Logging gaps** — pick the highest-rate message the log actually has among
  ("IMU", "ATT", "VIBE") and look at the spacing between consecutive
  timestamps. The expected spacing is the *median* dt (robust to outliers); any
  jump far larger than that is either a dropped logging window or a stalled
  main loop. Either way the log is not telling the whole story for that window,
  which matters for every other check.

* **Scheduler overruns** — ArduPilot's ``PM`` (performance monitoring) message
  records, per reporting window, how many main loops ran (``NL``/``NLoop``) and
  how many overran their budget (``NLon``). A high long-loop *percentage* means
  the flight controller was CPU-starved (a handful per window is normal).

This check never *requires* a specific message (``requires=set()``); it guards
each signal internally and returns ``[]`` when none of the relevant messages
are present.
"""

from __future__ import annotations

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .util import make_finding

# Message types that carry a regular high-rate timestamp, in descending order of
# typical logging rate. We use the first one the log actually has for gap analysis.
GAP_SOURCES = ("IMU", "ATT", "VIBE")

# A gap counts as anomalous only if it exceeds BOTH an absolute floor and a
# relative multiple of the nominal (median) sample spacing. The absolute floor
# stops us flagging slow-logged messages; the relative factor catches stalls in
# fast streams.
GAP_ABS_FLOOR_S = 0.5  # never flag a gap smaller than half a second
GAP_REL_FACTOR = 10.0  # ...or smaller than 10x the nominal sample spacing

# Cap how many gap findings we emit so a badly fragmented log does not flood the
# report; we report the largest gaps first.
MAX_GAP_FINDINGS = 3

# PM scheduler counters: "NLon" = long loops and "NL" (4.x; "NLoop" in older logs)
# = loops measured in the reporting window (Copter-4.6.3 AP_Logger/LogStructure.h).
# A few long loops per window are normal: ArduPilot's LogAnalyzer TestPerformance called a window "slow" above 6 %. A note only:
# 53 forum logs cross that line, nine of them healthy flights, and no label blames the long loops.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.0.7/Tools/LogAnalyzer/tests/TestPerformance.py
PM_LONG_LOOP_FIELD = "NLon"
PM_LOOP_FIELDS = ("NL", "NLoop")
PM_SLOW_PCT = 6.0
# The rate the main loop really ran at: the loops of a PM window over the time since the one before. Design choice: SLOW_LOOP_SHARE
# of SCHED_LOOP_RATE. Of 933 forum logs 28 run up to 8 % slower than set, nine of them labelled as healthy, and only the label of 121991_0
# (4.5 %) blames the processor; 122250_0 alone runs far slower, at 40 %. One window alone can be the arming itself.
SLOW_LOOP_SHARE = 0.9
USUAL_LOOP_SHARE = 0.96
LOST_RECORD_FIT = 0.05
LOG_DOWNLOAD = "Log download in progress"
LOG_DOWNLOAD_ASK_S = 30.0  # design choice: the ground station of forum log 44928_0 asked again every 26 s while a log came down
SLOW_LOOP_TITLE = "Main loop far slower than SCHED_LOOP_RATE"


@register_check
class TimingCheck(Check):
    id = "timing"
    title = "Scheduler timing & log gaps"
    category = "performance"
    requires: set[str] = set()  # multi-source; guarded inside run()
    # Gaps in a telemetry log are radio dropouts, not the flight controller stalling.
    sources = frozenset({"dataflash"})
    description = "Logging gaps / main-loop stalls (IMU/ATT/VIBE timing) and PM scheduler long-loop overruns."

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._gap_findings(log))
        findings.extend(self._pm_findings(log))
        return findings

    # -- logging gaps --------------------------------------------------------

    def _gap_findings(self, log: FlightLog) -> list[Finding]:
        mtype = next((m for m in GAP_SOURCES if log.has(m)), None)
        if mtype is None:
            return []
        # One instance's stream: interleaved IMUs would hide one sensor's logging stopping.
        times = log.times(mtype, log.instances(mtype)[0])
        if times.size < 3:
            # Need a few samples to establish a nominal spacing.
            return []

        dt = np.diff(times)
        # Only positive spacings define the nominal cadence (defensive against
        # any non-monotonic timestamps).
        positive = dt[dt > 0.0]
        if positive.size == 0:
            return []
        median_dt = float(np.median(positive))
        if median_dt <= 0.0:
            return []

        threshold = max(GAP_ABS_FLOOR_S, GAP_REL_FACTOR * median_dt)

        # Collect every anomalous gap with the timestamp it starts at. With
        # LOG_DISARMED=0 logging pauses at disarm and resumes at the next arm in the
        # same file, so a gap that starts while disarmed is expected, not a stall.
        armed = log.armed_intervals()
        # An arm recorded inside a gap means the vehicle was disarmed during it, so logging
        # had paused: Copter 3.x logged only while armed and wrote no disarm record. Records
        # without a time field are timed by the record before them, i.e. the gap's start.
        arms = [float(r["timestamp"]) for r in log.get("EV") if r.get("Id") == 10 and "timestamp" in r]
        arms += [float(r["timestamp"]) for r in log.get("ARM") if r.get("ArmState") == 1 and "timestamp" in r]
        # The logger writes nothing while a ground station downloads a log (DataFlash_Class::should_log, in_log_download).
        asked = [
            float(r["timestamp"])
            for r in log.get("MSG")
            if r.get("Message") == LOG_DOWNLOAD and "timestamp" in r
        ]
        gaps: list[tuple[float, float, float]] = []  # (gap_s, start_s, end_s)
        for i in range(dt.size):
            if dt[i] > threshold:
                start = float(times[i])
                if armed and not any(a <= start < b for a, b in armed):
                    continue
                if any(start - median_dt <= t <= float(times[i + 1]) for t in arms):
                    continue
                if asked and asked[0] <= float(times[i + 1]) and start <= asked[-1] + LOG_DOWNLOAD_ASK_S:
                    continue
                gaps.append((float(dt[i]), start, float(times[i + 1])))
        if not gaps:
            return []

        # Largest gaps first, then cap.
        gaps.sort(key=lambda g: g[0], reverse=True)

        dsf_t, dsf_dp = log.series("DSF", "Dp")
        pm_t, pm_max = log.series("PM", "MaxT")
        out: list[Finding] = []
        for gap_s, start_s, end_s in gaps[:MAX_GAP_FINDINGS]:
            # DSF.Dp counts the messages the logger dropped (AP_Logger_Backend::Write_DSF): a rise
            # across the gap means the log device fell behind while the vehicle ran on.
            before, after = dsf_dp[dsf_t <= start_s], dsf_dp[dsf_t >= end_s]
            dropped = int(after[0] - before[-1]) if before.size and after.size else 0
            # PM.MaxT is the longest loop (us) of the window the next record closes: a loop about as
            # long as the gap means the main loop stalled too.
            longest = pm_max[pm_t >= end_s]
            if longest.size and longest[0] * 1e-6 >= gap_s / 2:
                dropped = 0
            drop_txt = (
                f" The logger counted {dropped} dropped messages over it (DSF.Dp): the log device fell "
                "behind and the writes were discarded, so the vehicle kept running; only the record is missing."
                if dropped > 0
                else ""
            )
            out.append(
                make_finding(
                    self.id,
                    Severity.INFO if dropped > 0 else Severity.WARN,
                    "Logging gap / possible main-loop stall",
                    (
                        f"A {gap_s:.2f} s gap in {mtype} logging starts at t={start_s:.2f} s "
                        f"(resumes at t={end_s:.2f} s). The nominal {mtype} spacing is "
                        f"{median_dt * 1000:.1f} ms, so this gap is {gap_s / median_dt:.0f}x the "
                        f"expected interval (threshold {threshold:.2f} s). This means logging was "
                        "interrupted or the main loop stalled; data in that window is missing." + drop_txt
                    ),
                    recommendation=(
                        "Check SD-card write performance and CPU load (PM message); a stalled main "
                        "loop can also indicate an overloaded scheduler or a failing log device."
                    ),
                    time_start_s=start_s,
                    time_end_s=end_s,
                    message_types=[mtype],
                    samples={
                        "gap_s": round(gap_s, 3),
                        "gap_start_s": round(start_s, 3),
                        "nominal_dt_s": round(median_dt, 4),
                        "threshold_s": round(threshold, 3),
                        **({"dropped_messages": dropped} if dropped > 0 else {}),
                    },
                )
            )
        return out

    # -- PM scheduler overruns ----------------------------------------------

    def _pm_findings(self, log: FlightLog) -> list[Finding]:
        if not log.has("PM"):
            return []
        loops_field = next((f for f in PM_LOOP_FIELDS if self._pm_has_field(log, f)), None)
        if loops_field is None or not self._pm_has_field(log, PM_LONG_LOOP_FIELD):
            return []
        times, nlon = log.series("PM", PM_LONG_LOOP_FIELD)
        _, nloop = log.series("PM", loops_field)
        n = min(nlon.size, nloop.size)
        if n == 0:
            return []
        times, nlon, nloop = times[:n], nlon[:n], nloop[:n]
        valid = nloop > 0
        if not np.any(valid):
            return []
        pct = np.zeros(n)
        pct[valid] = 100.0 * nlon[valid] / nloop[valid]
        max_pct = float(np.max(pct))
        slow_records = int(np.count_nonzero(pct > PM_SLOW_PCT))
        set_hz = log.params.get("SCHED_LOOP_RATE", 0.0)
        at, rate = self._loop_rate(log, times, nloop)
        slow, slow_hz = at[rate < SLOW_LOOP_SHARE * set_hz], rate[rate < SLOW_LOOP_SHARE * set_hz]
        overloaded = slow.size > 1
        if max_pct <= PM_SLOW_PCT and not overloaded:
            return []  # a few long loops per reporting window are normal
        first_slow = int(np.argmax(pct > PM_SLOW_PCT))
        median_hz = float(np.median(rate)) if rate.size else 0.0
        rate_txt = ""
        if set_hz and rate.size and median_hz < USUAL_LOOP_SHARE * set_hz:
            rate_txt = f" The main loop ran at {median_hz:.0f} Hz while armed (median), SCHED_LOOP_RATE asks for {set_hz:.0f}."
        elif overloaded:
            hz = " to ".join(dict.fromkeys(f"{h:.0f}" for h in (slow_hz.min(), slow_hz.max())))
            rate_txt = (
                f" In {slow.size} PM windows while armed the main loop ran at {hz} Hz, "
                f"SCHED_LOOP_RATE asks for {set_hz:.0f}."
            )
        _, extra = log.series("PM", "Ex")
        max_ex = float(np.max(extra)) if extra.size else 0.0
        ex_txt = (
            f" The scheduler was also adding up to {max_ex:.0f} us to each loop to absorb overruns (PM.Ex)."
            if max_ex > 0
            else ""
        )
        samples: dict[str, float] = {
            "max_long_loop_pct": round(max_pct, 1),
            "slow_records": slow_records,
            "pm_records": n,
            "long_loops_total": int(np.sum(nlon)),
        }
        if extra.size:
            samples["max_extra_loop_us"] = max_ex
        if overloaded:
            samples["slow_loop_records"] = int(slow.size)
        if rate_txt:
            samples["loop_rate_hz"] = round(median_hz)
        return [
            make_finding(
                self.id,
                Severity.WARN if overloaded else Severity.INFO,
                SLOW_LOOP_TITLE if overloaded else "Scheduler recorded long loops",
                (
                    f"Up to {max_pct:.1f}% of main loops ran over their time budget in one PM window "
                    f"(PM.NLon/PM.{loops_field}); {slow_records} of {n} windows exceeded {PM_SLOW_PCT:.0f}%. "
                    + (
                        "A loop that much slower than set delays the control outputs, and the filters are tuned for the rate set."
                        if overloaded
                        else "A share of this size is common in flights without a problem."
                    )
                    + rate_txt
                    + ex_txt
                ),
                recommendation=(
                    "Reduce CPU load: log less, run fewer notches and EKF lanes (EK3_IMU_MASK) or disable unused features; "
                    "check for a fast loop rate set too high for the board."
                ),
                time_start_s=float(slow[0]) if overloaded else float(times[first_slow]),
                time_end_s=float(slow[-1]) if overloaded else float(times[-1]),
                message_types=["PM"],
                samples=samples,
            )
        ]

    @staticmethod
    def _loop_rate(log: FlightLog, times: np.ndarray, loops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(end, main loops a second) of each PM window inside an armed stretch; a window made longer by a lost record is left out."""
        if times.size < 3:
            return times[:0], loops[:0]
        spans = np.diff(times)
        flown = np.zeros(spans.size, dtype=bool)
        for a, b in log.armed_intervals():
            flown |= (times[:-1] > a) & (times[1:] < b)
        # Without the record between them two windows are one of twice the usual length; an overload seldom hits that exactly.
        ratio = spans / float(np.median(spans)) if np.median(spans) > 0 else spans
        lost = (ratio > 1.5) & (np.abs(ratio - np.round(ratio)) < LOST_RECORD_FIT)
        flown &= (spans > 0) & ~lost
        return times[1:][flown], loops[1:][flown] / spans[flown]

    @staticmethod
    def _pm_has_field(log: FlightLog, name: str) -> bool:
        return any(name in r for r in log.get("PM"))
