# SPDX-License-Identifier: AGPL-3.0-only
"""Steps of the setup that forum helpers most often find skipped or half done (findings of the ``param_audit`` check).

Picked by counting what experienced helpers named in 1365 forum threads: the vertical acceleration gains, a harmonic notch that is
missing or stands still, and an internal compass in front of the external one.
"""

from __future__ import annotations

import re

from ..flight_log import FlightLog
from ..model import Finding, Severity
from ..notch import _motor_speed, from_batches, from_imu
from .attitude import _output_noise_finding, _throttle_noise_finding
from .motors import OVERPOWERED_HOVER, measured_hover
from .util import make_finding

HMNCS_DEFAULT = 3  # INS_HNTCH_HMNCS: the first and the second harmonic
# The initial tuning flight sets PSC_ACCZ_P to MOT_THST_HOVER (tuning-process-instructions). Design choice: named from twice the
# hover throttle on, and only while a rate output oscillates: 17 of 474 forum copters with a hover, against 124 with the gain alone.
# On 5 of the 17 the thread blames the tune or the basic motor setup and on 12 something else, so it is a note.
VERTICAL_GAIN_FAR = 2.0
NOTCH_MODE_FFT = 4  # HarmonicNotchDynamicMode::UpdateGyroFFT
# INS_LOG_BAT_OPT bit 2, BATCH_OPT_PRE_POST_FILTER (AP_InertialSensor.h): in Plane-4.3.0 and Copter-4.3.8, not in 4.0.7 to 4.2.2.
BATCH_POST = 2  # BATCH_OPT_POST_FILTER, since 4.0
BATCH_PRE_POST, BATCH_PRE_POST_SINCE = 4, (4, 3)


def _standing_notch(log: FlightLog) -> Finding | None:
    """Copter: a harmonic notch set to follow the motors that stays at FREQ because its REF is 0.

    AP_Vehicle::update_dynamic_notch (Copter-4.6.3; Copter::update_dynamic_notch in 4.0.7) returns with FREQ before it looks at MODE
    when REF is 0. Only the first notch: 4.2 to 4.7 turn a static INS_NOTCH_* into a second one on their own. A static notch is allowed
    (the REF documentation says so), so it is a warning only when the log shows the noise outside it.
    """
    p = log.params
    freq, mode = p.get("INS_HNTCH_FREQ"), p.get("INS_HNTCH_MODE")
    if not p.get("INS_HNTCH_ENABLE") or not freq or not mode or p.get("INS_HNTCH_REF", 1.0) != 0:
        return None
    half = (p.get("INS_HNTCH_BW") or freq / 2) / 2
    harmonics = int(p.get("INS_HNTCH_HMNCS") or HMNCS_DEFAULT)
    speed = _motor_speed(log)
    # Not from_imu: at its low rate the motor noise folds down.
    line = from_batches(log) if speed is None else None
    hz = speed.median if speed is not None else line.hz if line is not None else None
    missed = hz is not None and not any(
        n * (freq - half) <= hz <= n * (freq + half)
        for n in range(1, harmonics.bit_length() + 1)
        if harmonics >> (n - 1) & 1
    )
    samples = {"notch_hz": round(freq, 1)}
    seen = ""
    if missed and hz is not None:
        samples["noise_hz"] = round(hz, 1)
        what = (
            "ESC telemetry shows the motors"
            if speed is not None
            else "The raw gyro spectrum has its strongest line"
        )
        seen = f" {what} at {hz:.0f} Hz in flight, outside the band of the notch and of its harmonics."
    return make_finding(
        "param_audit",
        Severity.WARN if missed else Severity.INFO,
        f"Harmonic notch stands still at {freq:.0f} Hz: INS_HNTCH_REF is 0",
        f"INS_HNTCH_MODE is {mode:.0f}, but with INS_HNTCH_REF 0 the firmware ignores the mode and leaves the notch at INS_HNTCH_FREQ, "
        f"while the motor noise moves with the motor speed.{seen}",
        recommendation="With a throttle notch (INS_HNTCH_MODE 1) set INS_HNTCH_REF to the hover throttle and INS_HNTCH_FREQ to the "
        "noise frequency measured in the hover; with ESC telemetry use INS_HNTCH_MODE 3 and INS_HNTCH_REF 1 (see recommend_tuning). A "
        "notch meant for a fixed frequency can stay as it is.",
        message_types=["PARM", *(["ESC"] if speed is not None else ["ISBH", "ISBD"])] if missed else ["PARM"],
        samples=samples,
    )


def _notch_without_fft(log: FlightLog) -> Finding | None:
    """A harmonic notch that is to follow the in-flight FFT while the FFT is off.

    AP_GyroFFT::get_weighted_noise_center_freq_hz answers FFT_MINHZ as long as the analysis is off (AP_GyroFFT.cpp, Copter-4.6.3).
    INS_HNTCH_REF 0 leaves the notch at INS_HNTCH_FREQ whatever the mode; _standing_notch tells that on a copter.
    """
    p = log.params
    if (
        not p.get("INS_HNTCH_ENABLE")
        or p.get("INS_HNTCH_MODE") != NOTCH_MODE_FFT
        or p.get("FFT_ENABLE") != 0
        or (log.meta.vehicle_kind == "copter" and p.get("INS_HNTCH_REF") == 0)
    ):
        return None
    return make_finding(
        "param_audit",
        Severity.INFO,
        "Harmonic notch follows an FFT that is switched off",
        "INS_HNTCH_MODE 4 takes the notch frequency from the in-flight FFT, but FFT_ENABLE is 0. Nothing measures the noise, so the "
        "notch does not follow the motors.",
        recommendation="Set FFT_ENABLE to 1 and restart, or choose a source this vehicle has: INS_HNTCH_MODE 3 with ESC telemetry, 1 for "
        "the throttle (see recommend_tuning).",
        message_types=["PARM"],
        samples={"FFT_ENABLE": 0.0},
    )


def _batch_option_unknown(log: FlightLog) -> Finding | None:
    """The batch sampler asked for the filters' input and output side by side, on a firmware that cannot do it."""
    options = int(log.params.get("INS_LOG_BAT_OPT") or 0)
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    if (
        not log.params.get("INS_LOG_BAT_MASK")
        or not options & BATCH_PRE_POST
        or m is None
        or (int(m[1]), int(m[2])) >= BATCH_PRE_POST_SINCE
    ):
        return None
    return make_finding(
        "param_audit",
        Severity.INFO,
        f"INS_LOG_BAT_OPT {options} asks for something this firmware cannot do",
        f"The value {BATCH_PRE_POST} in INS_LOG_BAT_OPT logs the gyro before and after the filters together. That came with firmware 4.3; "
        f"{m[1]}.{m[2]} ignores it, so this log cannot show what the filters do.",
        recommendation="Update the firmware"
        + (
            ", or make two flights: INS_LOG_BAT_OPT 0 for the gyro before the filters and 2 for after them."
            if int(m[1]) >= 4  # the option to log after the filters is new in 4.0
            else "."
        ),
        message_types=["PARM"],
        samples={"INS_LOG_BAT_OPT": float(options)},
    )


def _batch_before_filters_only(log: FlightLog) -> Finding | None:
    """A notch is on and the batch sampler logs the gyro before the filters, so the notch cannot be seen at work in this log."""
    p = log.params
    options = int(p.get("INS_LOG_BAT_OPT") or 0)
    m = re.search(r"V(\d+)\.(\d+)", log.meta.firmware_version or "")
    if (
        not p.get("INS_LOG_BAT_MASK")
        or not any(p.get(k) for k in ("INS_HNTCH_ENABLE", "INS_HNTC2_ENABLE", "INS_NOTCH_ENABLE"))
        or options & (BATCH_POST | BATCH_PRE_POST)
        or m is None
        or int(m[1]) < 4  # the option to log after the filters is new in 4.0
        or not any(b.post_filter is False for b in log.batches)
    ):
        return None
    both = (int(m[1]), int(m[2])) >= BATCH_PRE_POST_SINCE
    return make_finding(
        "param_audit",
        Severity.INFO,
        "The noise spectrum of this log shows the gyro before the notch, not after it",
        f"INS_LOG_BAT_OPT is {options}, so the batch sampler takes the gyro before the filters. A spectrum made from it looks the same with "
        "the notch on and off, and does not tell whether the notch works.",
        recommendation=(
            f"Set INS_LOG_BAT_OPT to {BATCH_PRE_POST}, which logs the gyro before and after the filters, and fly a hover again."
            if both
            else f"Set INS_LOG_BAT_OPT to {BATCH_POST} for a second hover, which logs the gyro after the filters, and compare the two logs."
        ),
        message_types=["PARM", "ISBH"],
        samples={"INS_LOG_BAT_OPT": float(options)},
    )


def _no_notch(log: FlightLog) -> Finding | None:
    """Copter: a line in the raw gyro spectrum and no filter set up against it."""
    p = log.params
    if p.get("INS_HNTCH_ENABLE", 1.0) or p.get("INS_NOTCH_ENABLE") or p.get("INS_HNTC2_ENABLE"):
        return None
    peak = from_batches(log) or from_imu(log)
    if peak is None:
        return None
    return make_finding(
        "param_audit",
        Severity.INFO,
        f"Gyro noise line at {peak.hz:.0f} Hz and no harmonic notch set up",
        f"The gyro spectrum has a clear line at {peak.hz:.0f} Hz in flight, and INS_HNTCH_ENABLE is 0, so it reaches the rate "
        f"controllers. {peak.detail}",
        recommendation="Set up the harmonic notch before tuning the gains further; recommend_tuning gives its settings from this log.",
        message_types=["ISBH", "ISBD"] if peak.source == "batch sampler" else ["IMU"],
        samples={"peak_hz": round(peak.hz, 1)},
    )


def _vertical_gain(log: FlightLog) -> Finding | None:
    """Copter: the vertical acceleration gain far above the hover throttle while a rate output oscillates."""
    hover = measured_hover(log)
    if hover is None or hover[0] <= OVERPOWERED_HOVER:  # there the overpowered finding names the gain
        return None
    p_name = log.param_name("PSC_D_ACC_P", "PSC_ACCZ_P")
    i_name = p_name[:-1] + "I"
    unit = 0.1 if p_name == "PSC_D_ACC_P" else 1.0  # 4.7 counts these gains in tenths
    gain, level = log.params.get(p_name), hover[0]
    if gain is None or gain < VERTICAL_GAIN_FAR * level * unit:
        return None
    # An oscillating throttle has a finding of its own, which names these gains.
    if _throttle_noise_finding(log, "") is not None or _output_noise_finding(log, "") is None:
        return None
    return make_finding(
        "param_audit",
        Severity.INFO,
        f"Vertical acceleration gain {gain / level / unit:.1f} times the hover throttle: {p_name} is {gain:.2g}",
        f"The copter hovers at {level * 100:.0f}% throttle (CTUN.ThO), and the initial setup sets {p_name} to the hover throttle"
        f"{' (in tenths from 4.7 on)' if unit < 1 else ''} and {i_name} to twice that. Far above it the height controller answers every "
        "jolt with a jump of all motors. The rate controller output oscillates in this log as well.",
        recommendation=f"Set {p_name} to {level * unit:.2g} and {i_name} to {2 * level * unit:.2g}, then tune the rate gains.",
        time_start_s=hover[1],
        time_end_s=hover[2],
        message_types=["PARM", "CTUN", "RATE"],
        samples={"hover_throttle": round(level, 3), p_name: round(gain, 4)},
    )


def _compass_order(p: dict[str, float]) -> list[tuple[int, bool, bool]]:
    """(number in COMPASS_DEV_ID, external, used) of each compass, the one the EKF takes first in front."""
    dev = {n: p.get(f"COMPASS_DEV_ID{'' if n == 1 else n}", 0.0) for n in (1, 2, 3)}
    outside = {1: p.get("COMPASS_EXTERNAL"), 2: p.get("COMPASS_EXTERN2"), 3: p.get("COMPASS_EXTERN3")}

    def used(slot: int) -> bool:
        return bool(p.get(f"COMPASS_USE{'' if slot == 1 else slot}", 1.0))

    if "COMPASS_PRIO1_ID" in p:  # some of 4.0 and all later; COMPASS_USEn goes with the place in this list
        ranked = [(slot, p.get(f"COMPASS_PRIO{slot}_ID", 0.0)) for slot in (1, 2, 3)]
        found = [(slot, next((n for n in dev if d and dev[n] == d), None)) for slot, d in ranked]
        return [(n, bool(outside[n]), used(slot)) for slot, n in found if n is not None]
    first = int(p.get("COMPASS_PRIMARY", 0.0)) + 1
    return [(n, bool(outside[n]), used(n)) for n in sorted(dev, key=lambda n: n != first) if dev[n]]


def _internal_compass_first(log: FlightLog) -> Finding | None:
    """The autopilot's own compass is the first in use although an external one is connected."""
    order = _compass_order(log.params)
    first = next((c for c in order if c[2]), None)
    external = next((c for c in order if c[1]), None)
    if first is None or first[1] or external is None or not log.armed_intervals():
        return None
    return make_finding(
        "param_audit",
        Severity.INFO,
        f"Internal compass used before the external one (compass {first[0]} before compass {external[0]})",
        f"Compass {first[0]} sits inside the autopilot and is the first in use, so the EKF starts with it where the heading comes from a compass; compass "
        f"{external[0]} is external and {'only the reserve' if external[2] else 'switched off'}. Inside, next to the wiring and the "
        "power, a compass reads the motor current along with the earth's field.",
        recommendation=f"Put the external compass first ({'COMPASS_PRIO1_ID' if 'COMPASS_PRIO1_ID' in log.params else 'COMPASS_PRIMARY'}), "
        "calibrate it, and switch the internal one off if the two disagree.",
        message_types=["PARM", "MAG"],
        samples={"first_compass": float(first[0]), "external_compass": float(external[0])},
    )


def setup_steps(log: FlightLog) -> list[Finding]:
    found = [_internal_compass_first(log), _batch_option_unknown(log), _batch_before_filters_only(log)]
    if log.meta.vehicle_kind in ("copter", "plane"):
        found.append(_notch_without_fft(log))
    if log.meta.vehicle_kind == "copter":
        found += [_standing_notch(log), _no_notch(log), _vertical_gain(log)]
    return [f for f in found if f is not None]
