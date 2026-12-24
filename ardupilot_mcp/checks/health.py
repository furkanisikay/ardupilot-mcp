# SPDX-License-Identifier: AGPL-3.0-only
"""Flight controller health: watchdog resets, a stalled main loop, internal errors.

The autopilot records its own software and processor failures:

* ``WDOG`` is written once a second, for the whole boot, when *this* boot followed a
  watchdog reset (libraries/AP_HAL_ChibiOS/Scheduler.cpp, ``was_watchdog_reset()``), so
  its presence means the previous boot ended with the processor being reset. The
  vehicle also sends a ``WDG: ...`` text (AP_Vehicle::send_watchdog_reset_statustext),
  the only trace in a telemetry log. ``FT`` is the fault type (1 Reset, 2 NMI, 3 Hard
  Fault, 4 MemManage, 5 BusFault, 6 UsageFault; hwdef/common/stm32_util.h). The wiki:
  "A 'HARD FAULT' is extremely serious ... The vehicle is probably not safe to fly until
  the cause is resolved" (Independent Watchdog and Crash Dump).
* ``MON`` is written while the main loop has been stuck for at least 200 ms (``Dly``,
  ms); at 500 ms, outside an expected delay, the firmware raises the ``main_loop_stuck``
  internal error (Scheduler.cpp, the monitor thread).
* ``PM.InE`` (``IntE`` before 4.5) is the internal-error bitmask; any bit set stops
  arming ("PreArm: Internal errors 0x.. l:.. <names>", AP_Arming::system_checks). Bit
  names from libraries/AP_InternalError/AP_InternalError.h.

Sources: Copter-4.6.3.
"""

from __future__ import annotations

import re

import numpy as np

from ..ardupilot_meta import FLIGHT_MAV_COMMANDS, mav_command_name
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .esc import _lying_still
from .motors import VANE_FRAME_CLASSES
from .thrust_loss import (
    SPIN_MAX_DEFAULT,
    SPIN_MIN_DEFAULT,
    motor_channel,
    motor_prefix,
    on_motor_range,
    pwm_range,
)
from .util import make_finding

# AP_InternalError::error_t bit -> name (AP_InternalError.h, Copter-4.6.3).
INTERNAL_ERRORS: dict[int, str] = {
    0: "logger_mapfailure",
    1: "logger_missing_logstructure",
    2: "logger_logwrite_missingfmt",
    3: "logger_too_many_deletions",
    4: "logger_bad_getfilename",
    5: "panic",
    6: "logger_flushing_without_sem",
    7: "logger_bad_current_block",
    8: "logger_blockcount_mismatch",
    9: "logger_dequeue_failure",
    10: "constraining_nan",
    11: "watchdog_reset",
    12: "iomcu_reset",
    13: "iomcu_fail",
    14: "spi_fail",
    15: "main_loop_stuck",
    16: "gcs_bad_missionprotocol_link",
    17: "bitmask_range",
    18: "gcs_offset",
    19: "i2c_isr",
    20: "flow_of_control",
    21: "switch_full_sector_recursion",
    22: "bad_rotation",
    23: "stack_overflow",
    24: "imu_reset",
    25: "gpio_isr",
    26: "mem_guard",
    27: "dma_fail",
    28: "params_restored",
    29: "invalid_arg_or_result",
}
WATCHDOG_BIT = 11
# constrain_value() and its kin return the middle of the range for a NaN and raise it (AP_Math.cpp, Copter-4.6.3).
NAN_BIT = 10
ERR_INTERNAL = 30  # LogErrorSubsystem::INTERNAL_ERROR
# Design choice: a command this shortly before the first NaN is named beside it (115598_0: 8 ms).
NAN_AFTER_COMMAND_S = 1.0


def _command_before(log: FlightLog, first: float | None) -> str:
    """The last MAVLink command that changed the flight, when it came just before the NaN."""
    near = [
        r
        for r in log.get("MAVC")
        if r.get("Cmd") in FLIGHT_MAV_COMMANDS
        and first is not None
        and 0.0 <= first - float(r["timestamp"]) <= NAN_AFTER_COMMAND_S
    ]
    if not near or first is None:
        return ""
    ms = 1000 * (first - float(near[-1]["timestamp"]))
    return f' It came {ms:.0f} ms after the MAVLink command "{mav_command_name(near[-1], log.meta.vehicle_kind)}".'


def _nan_line(log: FlightLog) -> str:
    lines = [int(r["ErrL"]) for r in log.get("PM") if r.get("ErrL")]
    return (
        f" (source line {lines[0]} raised it: give the developers that number with the log)" if lines else ""
    )


# FaultType (hwdef/common/stm32_util.h); 0 = no fault recorded (a plain hang).
FAULT_TYPES: dict[int, str] = {
    1: "Reset",
    2: "NMI",
    3: "Hard Fault",
    4: "MemManage fault",
    5: "Bus fault",
    6: "Usage fault",
}
# The wiki's "extremely serious" class: the processor faulted, not only stalled.
PROCESSOR_FAULTS = {2, 3, 4, 5, 6}

# Texts the firmware sends on the boot after a watchdog reset when, at the reset, the
# vehicle was armed (AP_Logger.cpp, was_watchdog_armed) or its safety switch was off
# (AP_BoardConfig/board_drivers.cpp, was_watchdog_safety_off).
ARMED_AT_RESET = "Forcing logging for watchdog reset"
SAFETY_OFF_AT_RESET = "Forcing safety off for watchdog"
# Plane 3.9.8 and other firmware from before WDOG and "WDG:" say it only with these and with the home and attitude they
# carry over; each is sent only when was_watchdog_reset() or one of its armed and safety variants holds
# (AP_AHRS_DCM.cpp, DataFlash.cpp and board_drivers.cpp, ArduPlane-3.9.8).
AFTER_RESET = ("Restored watchdog ", ARMED_AT_RESET, SAFETY_OFF_AT_RESET)

# MON.Dly (ms): the firmware logs MON from 200 ms and declares main_loop_stuck at 500 ms.
MAIN_LOOP_STUCK_MS = 500.0

# RCOU reads outputs 1-8 back from the IO processor (IOMCU) on boards that have one (RCOutput::read), so a processor
# that stopped or restarted leaves them frozen; the firmware then raises iomcu_reset or iomcu_fail. Design choice: a
# flying multirotor never repeats all four outputs for FROZEN_S: the forum copter logs hold them for 0.4 s at most
# (four equal outputs, an ESC calibration or test, aside), 143216_0 for 10.5 s after the reset that brought it down.
# A wreck lying still holds its outputs too (132194_0): without rotation there is nothing to correct.
FROZEN_S = 1.0
FROZEN_RECORDS = 5  # design choice: one repeated record at a low logging rate is no standstill
IOMCU_BITS = (1 << 12) | (1 << 13)
FROZEN_TITLE = "Motor outputs froze in flight"

_WDG_TEXT = re.compile(r"WDG: T(-?\d+).*?\bFL(\d+) FT(\d+)")
_INTERNAL_TEXT = re.compile(r"Internal errors? \(?(?:0x)?([0-9a-f]+)\b\)?", re.IGNORECASE)


# The logger copies the dump into the log at every arm while the flash holds one, and tells of nothing when it is empty
# (AP_Logger.cpp, log_file_content and check_crash_dump_save).
_CRASH_DUMP_TEXT = re.compile(r"crash_dump\.bin|CrashDump data|Crash Dump incomplete")
CRASH_DUMP_TITLE = "Crash dump on the board: this firmware failed in an earlier boot"


def health_owns(text: str) -> bool:
    """True for a MSG line this check reports (so the startup-message check skips it)."""
    t = text.strip()
    return bool(_WDG_TEXT.match(t)) or "internal error" in t.lower() or bool(_CRASH_DUMP_TEXT.search(t))


@register_check
class HealthCheck(Check):
    id = "health"
    title = "Flight controller health"
    category = "integrity"
    requires: set[str] = set()  # WDOG, MON, PM and MSG are each guarded inside run()
    description = (
        "The autopilot's own record of a watchdog reset (WDOG / WDG:), a stalled main loop (MON) and "
        "internal errors (PM.InE, 'Internal errors 0x..'); motor outputs that froze in flight."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        texts: list[tuple[str, float | None]] = [
            (
                str(r["Message"]).strip(),
                float(ts) if isinstance(ts := r.get("timestamp"), (int, float)) else None,
            )
            for r in log.get("MSG")
            if isinstance(r.get("Message"), str)
        ]
        watchdog = self._watchdog(log, texts)
        out = [watchdog] if watchdog is not None else []
        out += self._main_loop(log)
        internal = self._internal_errors(log, texts, skip_watchdog=watchdog is not None)
        if internal is not None:
            out.append(internal)
        frozen = _outputs_frozen(
            log, int(internal.evidence.samples["internal_error_mask"]) if internal else 0
        )
        if frozen is not None:
            out.append(frozen)
        dumped = next(((m, ts) for m, ts in texts if _CRASH_DUMP_TEXT.search(m)), None)
        if dumped is not None:
            out.append(
                make_finding(
                    self.id,
                    Severity.WARN,
                    CRASH_DUMP_TITLE,
                    f'The firmware logged "{dumped[0]}": its flash holds the dump of a critical software failure that made the '
                    "autopilot reboot at once, in this boot's past and not in this log. ArduPilot calls such a vehicle likely "
                    "unsafe to fly, and newer versions refuse to arm over it (ARMING_CRSDP_IGN).",
                    recommendation="Save APM/crash_dump.bin from the SD card and report it as an issue on ArduPilot's GitHub with this log. Then "
                    "load the latest stable firmware, which clears the dump, and see whether a new one appears.",
                    message_types=["MSG"],
                )
            )
        return out

    def _watchdog(self, log: FlightLog, texts: list[tuple[str, float | None]]) -> Finding | None:
        wdog = log.get("WDOG")
        wdg_texts = [(m, ts) for m, ts in texts if _WDG_TEXT.match(m)]
        if not wdog and not wdg_texts and not any(m.startswith(AFTER_RESET) for m, _ in texts):
            return None
        task = line = ftype = None
        name = ""
        if wdog:
            rec = wdog[0]
            task, line, ftype = rec.get("Tsk"), rec.get("FL"), rec.get("FT")
            name = str(rec.get("TN") or "").strip("\x00 ")
        elif wdg_texts:
            m = _WDG_TEXT.match(wdg_texts[0][0])
            if m:
                task, line, ftype = int(m.group(1)), int(m.group(2)), int(m.group(3))
        ft = int(ftype) if isinstance(ftype, (int, float)) else 0
        messages = {m for m, _ in texts}
        armed = any(m.startswith(ARMED_AT_RESET) for m in messages)
        safety_off = any(m.startswith(SAFETY_OFF_AT_RESET) for m in messages)
        fault = FAULT_TYPES.get(ft)
        state = (
            "The vehicle was armed when it reset (the firmware forced logging on for that reason)."
            if armed
            else "The safety switch was off when it reset (the firmware forced it off again)."
            if safety_off
            else "Nothing in this log says whether it was armed at the time."
        )
        what = (
            f"the processor hit a {fault} (FT={ft}) at source line {line}"
            if fault
            else "this firmware does not say whether the main loop hung or the processor faulted"
            if ftype is None
            else f"the main loop hung until the watchdog reset the processor (no fault recorded, FT={ft})"
        )
        where = (
            f" in scheduler task {task}" + (f", thread '{name}'" if name else "") if task is not None else ""
        )
        severity = Severity.CRITICAL if ft in PROCESSOR_FAULTS or armed or safety_off else Severity.WARN
        # The reset happened before this log began; anchor the finding at the first trace of it
        # (the recovery texts come out at boot, before the first WDOG record).
        times = [float(r["timestamp"]) for r in wdog if isinstance(r.get("timestamp"), (int, float))]
        times += [
            float(ts)
            for m, ts in texts
            if isinstance(ts, (int, float)) and (_WDG_TEXT.match(m) or "watchdog" in m.lower())
        ]
        samples: dict[str, float] = {"armed_at_reset": int(armed)}
        if ftype is not None:
            samples["fault_type"] = ft
        if isinstance(task, (int, float)):
            samples["scheduler_task"] = int(task)
        if isinstance(line, (int, float)):
            samples["fault_line"] = int(line)
        return make_finding(
            self.id,
            severity,
            "Flight controller was reset by its watchdog",
            f"This boot followed a watchdog reset: {what}{where}. The firmware says so only on the boot "
            f"after the processor was reset for hanging or faulting, so the previous flight or session ended "
            f"with the autopilot restarting. {state}"
            + (
                " The wiki calls a hard fault extremely serious: the vehicle is probably not safe to fly until the "
                "cause is resolved."
                if ft in PROCESSOR_FAULTS
                else ""
            ),
            recommendation=(
                "Open an issue on ArduPilot's GitHub with 'watchdog' in the title and the board's name: attach this log, the log of the "
                "session that ended in the reset and the crash_dump.bin file from the @SYS folder, and give the "
                "firmware's git hash. Do not fly until the cause is resolved."
            ),
            time_start_s=min(times) if times else None,
            message_types=["WDOG"] if wdog else ["MSG"],
            samples=samples,
        )

    def _main_loop(self, log: FlightLog) -> list[Finding]:
        if not log.has("MON"):
            return []
        t, delay = log.series("MON", "Dly")
        ok = np.isfinite(t) & np.isfinite(delay)
        armed = log.armed_mask(t)
        if armed is not None:
            ok &= armed
        if not ok.any():
            return []
        t, delay = t[ok], delay[ok]
        worst = float(np.max(delay))
        stuck = worst >= MAIN_LOOP_STUCK_MS
        return [
            make_finding(
                self.id,
                Severity.WARN if stuck else Severity.INFO,
                "Main loop stalled while armed",
                f"While armed the main loop stopped for up to {worst:.0f} ms (MON.Dly, {t.size} record(s), first at "
                f"t={t[0]:.1f}s). The firmware logs MON once the loop has been stuck for 200 ms"
                + (
                    "; at 500 ms it declares the main_loop_stuck internal error. For that long the main loop, "
                    "which runs the attitude controllers, did not run."
                    if stuck
                    else "."
                ),
                recommendation=(
                    "MON.Tsk names the scheduler task that was running and MON.SmLn the semaphore it waited on; "
                    "report them with the log if the stall repeats."
                ),
                time_start_s=float(t[0]),
                time_end_s=float(t[-1]),
                message_types=["MON"],
                samples={"max_delay_ms": round(worst), "records": int(t.size)},
            )
        ]

    def _internal_errors(
        self, log: FlightLog, texts: list[tuple[str, float | None]], *, skip_watchdog: bool
    ) -> Finding | None:
        mask, first = 0, None
        for field in ("InE", "IntE"):
            if log.has("PM") and field in log.fields("PM"):
                t, vals = log.series("PM", field)
                ok = np.isfinite(vals) & (vals != 0)
                for v in vals[ok]:
                    mask |= int(v)
                if ok.any():
                    first = float(t[ok][0])
                break
        # PM is written every 10 s (Plane: 5 s), the ERR record at once.
        raised = [
            float(r["timestamp"])
            for r in log.get("ERR")
            if r.get("Subsys") == ERR_INTERNAL and r.get("ECode")
        ]
        if mask and raised and (first is None or raised[0] < first):
            first = raised[0]
        source = "PM.InE"
        if mask == 0:
            for m, ts in texts:
                hit = _INTERNAL_TEXT.search(m)
                if hit:
                    mask |= int(hit.group(1), 16)
                    if first is None and isinstance(ts, (int, float)):
                        first = float(ts)
            source = "the firmware's 'Internal errors' message"
        if skip_watchdog:
            mask &= ~(1 << WATCHDOG_BIT)  # already the watchdog finding
        if mask == 0:
            return None
        names = [INTERNAL_ERRORS.get(b, f"bit {b}") for b in range(32) if mask >> b & 1]
        nan = mask == 1 << NAN_BIT
        return make_finding(
            self.id,
            Severity.WARN,
            "Autopilot raised internal errors",
            f"The internal-error mask was 0x{mask:x} ({', '.join(names)}), from {source}"
            + (f", first at t={first:.1f}s" if first is not None else "")
            + (
                ". A calculation was handed a value that is not a number (NaN), and the firmware put the middle of the allowed range in its "
                "place: wrong arithmetic or input in the control code, not a bus or a sensor that failed."
                + _command_before(log, first)
                + " The pre-arm checks refuse to arm until a reboot."
                if nan
                else ". These are faults the firmware detected in itself (a bus, a driver, the scheduler, the logger), "
                "and the pre-arm checks refuse to arm while any is set."
            ),
            recommendation=(
                "Look at what the vehicle did right after it. Then find what fed it the NaN: a target sent by a companion computer or a "
                "script, a setting, or a bug in this firmware version"
                + _nan_line(log)
                + ". A reboot clears the error, not its cause."
                if nan
                else "Look up each name in AP_InternalError.h; a reboot clears the mask, so find what raised it (a "
                "sensor on a failing bus, a recent firmware or peripheral change) before flying."
            ),
            time_start_s=first,
            message_types=["PM"] if source == "PM.InE" else ["MSG"],
            samples={"internal_error_mask": mask},
        )


def _outputs_frozen(log: FlightLog, mask: int) -> Finding | None:
    """Copter: all four first outputs held one unequal set of values in flight, which no control loop does."""
    if log.params.get("FRAME_CLASS") in VANE_FRAME_CLASSES:
        return None  # motors 1 to 4 are the vanes, which the firmware centres as the throttle closes (AP_MotorsSingle.cpp)
    motors = [motor_channel(log, m) for m in (1, 2, 3, 4)]
    if log.meta.vehicle_kind != "copter" or not set(motors) <= set(log.fields("RCOU")):
        return None
    t, outputs = log.series_many("RCOU", motors)
    flying = log.flying_mask(t)
    if t.size < 2 or flying is None:
        return None
    pwm = np.stack([on_motor_range(log, c, v) for c, v in zip(motors, outputs, strict=True)])
    held = flying & (pwm.min(axis=0) > 0) & (np.ptp(pwm, axis=0) > 0)
    for start, end in log.motor_stops():
        held &= (t < start) | (t >= end)
    same = held[1:] & held[:-1] & np.all(np.diff(pwm, axis=1) == 0, axis=0)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], same.astype(int), [0]))))
    runs = [(float(t[a]), float(t[b]), a) for a, b in zip(edges[::2], edges[1::2], strict=True)]
    t0, t1, at = max(runs, key=lambda r: r[1] - r[0], default=(0.0, 0.0, 0))
    names = [INTERNAL_ERRORS[b] for b in (12, 13) if mask >> b & 1]
    if t1 - t0 < FROZEN_S or np.count_nonzero((t >= t0) & (t <= t1)) < FROZEN_RECORDS:
        return None
    # Full correction pins the outputs at the ends of their range, and they stand still for that reason.
    low, high = pwm_range(log)
    spin_min, spin_max = (
        log.params.get(motor_prefix(log) + f"SPIN_{end}", default)
        for end, default in (("MIN", SPIN_MIN_DEFAULT), ("MAX", SPIN_MAX_DEFAULT))
    )
    pinned = (pwm[:, at] >= low + spin_max * (high - low) - 5) | (
        pwm[:, at] <= low + spin_min * (high - low) + 5
    )
    if not names and all(_lying_still(log, float(s)) for s in np.arange(t0, t1, 1.0)):
        return None  # nothing left to correct: a wreck on the ground (132194_0)
    if pinned.sum() > 1 and not names:  # one motor at its limit does not hold the other three
        return None
    return make_finding(
        HealthCheck.id,
        Severity.CRITICAL,
        FROZEN_TITLE,
        f"From t={t0:.1f}s the outputs of motors 1-4 stood still at {', '.join(f'{v:.0f}' for v in pwm[:, at])} us for {t1 - t0:.1f} s "
        "(RCOU) while the copter was flying. The rate loops change them many times a second, so the motors no longer "
        "followed the flight controller. "
        + (
            f"The firmware raised {' and '.join(names)}: the board's IO processor, which drives these outputs and reads "
            "the RC receiver, restarted or stopped answering."
            if names
            else "On boards with an IO processor (IOMCU) the log reads these outputs back from it, so it had stopped "
            "answering; on others the output driver or the log stood still."
        ),
        recommendation="Do not fly this board again before the cause is found. Check the supply of the board and of the "
        "servo rail (a short or a surge there restarts the IO processor), look for damage and moisture, and update the "
        "firmware. If it comes back on the bench, replace the board.",
        time_start_s=t0,
        time_end_s=t1,
        message_types=["RCOU", "MSG"],
        samples={"frozen_s": round(t1 - t0, 1)},
    )
