# SPDX-License-Identifier: AGPL-3.0-only
"""Shared numeric helpers for checks.

Small, pure, independently tested. Checks compose these instead of re-deriving
threshold/interval logic, which keeps each check short and consistent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..flight_log import FlightLog
from ..model import Evidence, Finding, Severity


def vertical_gains(log: FlightLog) -> tuple[str, str, float]:
    """(P, I, unit) of Copter's vertical acceleration loop: this firmware's names, and how it counts them (4.7: in tenths).

    The earlier names are those in the parameter lists of the forum logs: 3.6 to 4.6, 3.3 to 3.5 (11018_0), 3.2 (17266_0).
    """
    names = ("PSC_D_ACC_", "PSC_ACCZ_", "ACCEL_Z_", "THR_ACCEL_")
    p, i = (log.param_name(*(n + gain for n in names)) for gain in "PI")
    return p, i, 0.1 if p == "PSC_D_ACC_P" else 1.0


COMPASS_USES = ("COMPASS_USE", "COMPASS_USE2", "COMPASS_USE3")
COMPASS_IDS = ("COMPASS_DEV_ID", "COMPASS_DEV_ID2", "COMPASS_DEV_ID3")
NO_COMPASS_WIRING = (
    "Check the compass and its two I2C wires (SDA and SCL, often crossed or missing in the cable of the GPS module), then see that "
    "COMPASS_DEV_ID is not 0 any more. To fly without a compass on purpose, set COMPASS_USE 0 and choose another EK3_SRC1_YAW."
)


def no_compass_found(log: FlightLog) -> bool:
    """Whether the autopilot detected no compass when it started.

    Compass::init sets COMPASS_DEV_IDn to 0 for each one it did not detect (AP_Compass.cpp, Copter-3.6.12 to 4.6.3), unless
    the whole library is off (COMPASS_ENABLE 0), and MAG holds a line for each it did.
    """
    ids = [log.params[k] for k in COMPASS_IDS if k in log.params]
    return bool(ids) and not any(ids) and not log.has("MAG") and log.param("COMPASS_ENABLE") != 0


def no_compass_why(log: FlightLog) -> str | None:
    """Why the EKF has no compass to take a heading from, None where it has one or the log does not tell."""
    switch = log.param_name("COMPASS_ENABLE")
    if log.params.get(switch) == 0:
        return f"{switch} is 0"
    uses = [k for k in COMPASS_USES if k in log.params]
    if uses and not any(log.params[k] for k in uses):
        return " and ".join(filter(None, [", ".join(uses[:-1]), uses[-1]])) + (
            " are 0" if uses[1:] else " is 0"
        )
    return (
        "none was found when the autopilot started (every COMPASS_DEV_ID is 0)"
        if no_compass_found(log)
        else None
    )


@dataclass
class Interval:
    start_s: float
    end_s: float
    peak: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


def intervals_above(
    times: np.ndarray,
    values: np.ndarray,
    threshold: float,
    min_duration_s: float = 0.0,
) -> list[Interval]:
    """Contiguous windows where ``values`` exceed ``threshold``.

    Times and values must be aligned and the same length. Returns intervals whose
    duration is at least ``min_duration_s``. A single sample above threshold yields
    a zero-duration interval (kept only if ``min_duration_s == 0``).
    """
    if times.size == 0 or values.size == 0 or times.size != values.size:
        return []
    mask = values > threshold
    out: list[Interval] = []
    i = 0
    n = mask.size
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        peak = values[i]
        while j + 1 < n and mask[j + 1]:
            j += 1
            peak = max(peak, values[j])
        start_t = float(times[i])
        end_t = float(times[j])
        iv = Interval(start_s=start_t, end_s=end_t, peak=float(peak))
        if iv.duration_s >= min_duration_s:
            out.append(iv)
        i = j + 1
    return out


def runs_above(times: np.ndarray, vals: np.ndarray, threshold: float) -> list[tuple[float, float]]:
    """(start, how long) of each time ``vals`` stayed above ``threshold``, counting each sample as one period.

    A run of n samples spans n sample periods (10 checks at 10 Hz is the firmware's 1 s), so
    one median sample spacing is added to the first-to-last-sample time. Samples dropped by a
    mask (on the ground, another core primary) end a run rather than join two.
    """
    dt = float(np.median(np.diff(times))) if times.size > 1 else 0.0
    idx = np.flatnonzero(vals > threshold)
    if idx.size == 0:
        return []
    t = times[idx]
    # A run breaks where a sample in between was not above, or where time jumps.
    breaks = np.flatnonzero((np.diff(idx) > 1) | (np.diff(t) > 3 * dt)) + 1
    bounds = np.concatenate(([0], breaks, [idx.size]))
    # 5 samples at 5 Hz is 1.0 s, not 0.9999999
    return [
        (float(t[a]), round(float(t[b - 1] - t[a]) + dt, 6))
        for a, b in zip(bounds[:-1], bounds[1:], strict=True)
    ]


def longest_run_above(times: np.ndarray, vals: np.ndarray, threshold: float) -> float:
    """Longest of the :func:`runs_above`, in seconds."""
    return max((length for _, length in runs_above(times, vals, threshold)), default=0.0)


def fraction_at_or_above(values: np.ndarray, threshold: float) -> float:
    """Fraction of samples at or above threshold (0..1)."""
    if values.size == 0:
        return 0.0
    return float(np.count_nonzero(values >= threshold)) / float(values.size)


def fraction_above(values: np.ndarray, threshold: float) -> float:
    """Fraction of samples strictly above threshold (0..1)."""
    if values.size == 0:
        return 0.0
    return float(np.count_nonzero(values > threshold)) / float(values.size)


def wrap_180(deg: np.ndarray) -> np.ndarray:
    """An angle difference in [-180, 180): ATT logs roll and yaw on a circle."""
    out: np.ndarray = (deg + 180.0) % 360.0 - 180.0
    return out


def safe_max(values: np.ndarray) -> float | None:
    return float(np.max(values)) if values.size else None


def safe_min(values: np.ndarray) -> float | None:
    return float(np.min(values)) if values.size else None


def percentile(values: np.ndarray, q: float) -> float | None:
    return float(np.percentile(values, q)) if values.size else None


def make_finding(
    check_id: str,
    severity: Severity,
    title: str,
    explanation: str,
    *,
    recommendation: str | None = None,
    time_start_s: float | None = None,
    time_end_s: float | None = None,
    message_types: list[str] | None = None,
    samples: dict[str, float] | None = None,
    detail: str | None = None,
) -> Finding:
    """Construct a Finding with its Evidence in one call."""
    return Finding(
        check_id=check_id,
        severity=severity,
        title=title,
        explanation=explanation,
        recommendation=recommendation,
        evidence=Evidence(
            time_start_s=time_start_s,
            time_end_s=time_end_s,
            message_types=message_types or [],
            samples=samples or {},
            detail=detail,
        ),
    )


def throttle_shares(log: FlightLog) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(source, times, throttle output as a share of full) from the VTOL motors and the main throttle.

    ArduPlane logs CTUN.ThO in percent (ArduPlane/Log.cpp), Copter and Heli as a fraction; a telemetry log
    is a fraction for every vehicle.
    """
    out = []
    for msg in ("QTUN", "CTUN"):
        t, tho = log.series(msg, "ThO")
        if t.size:
            percent = log.meta.vehicle_kind == "plane" and msg == "CTUN" and float(np.max(np.abs(tho))) > 1.5
            out.append((f"{msg}.ThO", t, tho / 100.0 if percent else tho))
    return out


def flown_after(log: FlightLog, end: float, until: float | None = None) -> float:
    """Seconds the vehicle stayed in the air from ``end`` to its first landing, its disarm or ``until``."""
    stop = next((b for a, b in log.armed_intervals() if a <= end <= b), end)
    rest = np.arange(end, stop if until is None else min(stop, until), 1.0)
    flying = log.flying_mask(rest) if rest.size else None
    if flying is None:
        return 0.0
    ground = np.flatnonzero(~flying)
    return float(ground[0] if ground.size else rest.size)
