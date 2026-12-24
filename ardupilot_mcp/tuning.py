# SPDX-License-Identifier: AGPL-3.0-only
"""Tuning recommendations (advisory only — never writes parameters).

This module is *not* a Check: it does not subclass :class:`Check` and is not
registered with the check engine. It is consumed directly by the
``recommend_tuning`` MCP tool, which wraps the returned list in a
``TuningReport``.

Three independent analyses, each gated by ``area``:

* **notch** — finds the motor-noise frequency in the batch sampler, a high-rate
  IMU, the in-flight FFT or ESC RPM telemetry and suggests harmonic-notch
  (``INS_HNTCH_*``) parameters (see :mod:`ardupilot_mcp.notch`).
* **pid** — measures RMS attitude-tracking error (actual vs desired) on roll and
  pitch from ``ATT`` and, when tracking is poor, advises reviewing the rate PIDs.
* **autotune** — reports that autotune ran (``ATUN`` messages or an AUTOTUNE flight
  mode) so a human knows what to inspect.

Everything is deterministic and grounded: every recommendation cites the
concrete numbers (frequencies, RMS errors, sample counts) that produced it.
"""

from __future__ import annotations

import re

import numpy as np

from .ardupilot_meta import names_in_log
from .checks.util import wrap_180
from .flight_log import FlightLog
from .model import Evidence, Finding, Severity, TuningArea, TuningRecommendation
from .notch import NOTCH_MIN_FS_HZ, analyze_notch, batch_sampler, raw_gyro_flight

# --- PID (attitude tracking) -------------------------------------------------
# RMS attitude tracking error (deg) above which tracking is considered poor
# enough to advise a rate-PID review. Conservative; this is advisory only.
PID_RMS_WARN_DEG = 5.0
# Design choice: less flying data than this says nothing about a tune.
PID_MIN_DATA_S = 10.0
# Design choice: tracking is judged up to this long before the first loss of control, so the
# departure itself does not count as poor tuning.
PID_LOSS_MARGIN_S = 1.0
# Findings that say the gains are too high, or that a loop swings: more gain is the wrong advice.
_TOO_MUCH_GAIN = ("oscillat", "unusually high", "overpowered", "swinging the lean target")
_OTHER_AXIS = re.compile("roll|pitch|yaw|throttle", re.IGNORECASE)

# Rate-PID parameter families per vehicle, as the firmware names them (bundled parameter
# metadata, data/params): Copter and Heli ATC_RAT_RLL/PIT_*; Plane's fixed-wing rate loops
# RLL_RATE_* / PTCH_RATE_* (its VTOL modes use Q_A_RAT_*). Rover and Sub have no roll/pitch
# attitude demand to track, so no PID advice is given for them.
_PID_FAMILIES: dict[str, tuple[str, str]] = {
    "copter": ("ATC_RAT_RLL", "ATC_RAT_PIT"),
    "heli": ("ATC_RAT_RLL", "ATC_RAT_PIT"),
    "plane": ("RLL_RATE", "PTCH_RATE"),
}


def analyze_tuning(
    log: FlightLog,
    area: str | None = None,
    findings: list[Finding] | None = None,
    notes: list[str] | None = None,
) -> list[TuningRecommendation]:
    """Produce advisory tuning recommendations for ``log``.

    ``area`` filters which analyses run: ``None`` runs all; otherwise one of
    ``"notch"``, ``"pid"``, ``"autotune"``. ``findings`` is the log's diagnosis: the PID
    advice leaves out the loss of control it reports and does not contradict it. ``notes`` gets one
    line for each analysis that had nothing to recommend, with the reason. Returns a (possibly empty) list of
    :class:`TuningRecommendation`. Never mutates the log and never applies any
    parameter — these are recommendations only.
    """
    want = None if area is None else str(area).strip().lower()
    out: list[TuningRecommendation] = []
    why = notes if notes is not None else []
    if want in (None, "notch"):
        rec = analyze_notch(log)
        if rec is not None:
            out.append(rec)
        else:
            why.append(f"notch: {_no_notch(log)}")
    if want in (None, "pid"):
        out.extend(_analyze_pid(log, findings or [], why))
    if want in (None, "autotune"):
        rec = _analyze_autotune(log)
        if rec is not None:
            out.append(rec)
        else:
            why.append("autotune: none was flown in this log.")
    for rec in out:
        rec.explanation = names_in_log(rec.explanation, log.params)
    return out


def _losses(findings: list[Finding]) -> list[float]:
    """When control was lost, or the crash itself came: tracking after it says nothing about the tune."""
    # Imported here: the checks read this package's modules at import.
    from .consequences import _loss_of_control

    starts = [a for a, *_ in _loss_of_control(findings)]
    starts += [
        f.evidence.time_start_s
        for f in findings
        if f.evidence.time_start_s is not None
        and (f.after_impact or (f.severity == Severity.CRITICAL and f.check_id in ("thrust_loss", "motors")))
    ]
    return starts


def _before_losses(log: FlightLog, t: np.ndarray, starts: list[float]) -> np.ndarray:
    """Samples not in the rest of a flight (arming) that a loss in ``starts`` ended."""
    keep = np.ones(t.shape, dtype=bool)
    for start in starts:
        end = next((b for a, b in log.armed_intervals() if a <= start <= b), np.inf)
        keep &= (t < start - PID_LOSS_MARGIN_S) | (t > end)
    return keep


def _no_notch(log: FlightLog) -> str:
    """Why there is no notch advice: nothing in the log shows the motor noise, or what there is has no peak."""
    t = log.times("IMU")
    rate = 1.0 / float(np.median(np.diff(t))) if t.size > 1 and np.median(np.diff(t)) > 0 else 0.0
    if log.batches or rate >= NOTCH_MIN_FS_HZ or log.has("FTN1") or log.has("ESC"):
        return "the gyro, FFT or ESC records show no clear motor noise peak in flight, or hold too little flight to tell."
    return (
        "this log cannot show the motor noise: no gyro batches, no in-flight FFT, no ESC RPM, and the IMU record is too slow. "
        f"{raw_gyro_flight(log)} once with {batch_sampler(log)}."
    )


def _analyze_pid(log: FlightLog, findings: list[Finding], notes: list[str]) -> list[TuningRecommendation]:
    """Advise on rate-PID review when attitude tracking error is high."""
    # An unknown vehicle kind is judged as before (copter families), as the checks run
    # when the kind cannot be told.
    kind = log.meta.vehicle_kind or "copter"
    if not log.has("ATT") or kind not in _PID_FAMILIES:
        notes.append(
            "pid: not judged, "
            + ("no ATT record." if kind in _PID_FAMILIES else f"a {kind} has no roll/pitch target.")
        )
        return []
    out: list[TuningRecommendation] = []
    from .checks.attitude import GUST_MAX_DEG, AttitudeTrackingCheck

    roll_fam, pitch_fam = (log.param_name(f"{fam}_P").removesuffix("_P") for fam in _PID_FAMILIES[kind])
    losses = _losses(findings)
    swings = [f.title for f in findings if any(k in f.title.lower() for k in _TOO_MUCH_GAIN)]
    # (actual field, desired field, axis label, rate-PID param family)
    axes = (
        ("Roll", "DesRoll", "roll", roll_fam),
        ("Pitch", "DesPitch", "pitch", pitch_fam),
    )
    for actual_f, des_f, label, fam in axes:
        too_much = next((s for s in swings if label in s.lower() or not _OTHER_AXIS.search(s)), None)
        t_act, (act, des) = log.series_many("ATT", [actual_f, des_f])
        n = act.size
        if n == 0:
            continue
        err = wrap_180(act - des)
        keep = log.flying_mask(t_act)  # ground time is not tracking performance
        if keep is None:
            keep = np.ones(t_act.shape, dtype=bool)
        keep &= _before_losses(log, t_act, losses)
        # Only what the attitude check judges too (no target in some Plane modes, a QuadPlane still
        # standing, stopped motors), and nothing from a tumble on, whatever the diagnosis called it.
        size = np.abs(err)
        keep &= (size == 0.0) | (AttitudeTrackingCheck()._in_flight(log, t_act, size) > 0.0)
        while (tumbled := t_act[keep & (size > GUST_MAX_DEG)]).size:
            keep &= _before_losses(log, t_act, [float(tumbled[0])])
        err = err[keep]
        t_kept = t_act[keep]
        n = int(err.size)  # the samples the RMS is computed over, not the whole log
        if n == 0 or n * float(np.median(np.diff(t_act))) < PID_MIN_DATA_S:
            notes.append(
                f"pid, {label}: under {PID_MIN_DATA_S:.0f} s of controlled flight, too little to judge a tune."
            )
            continue
        rms = float(np.sqrt(np.mean(err**2)))
        peak = float(np.max(np.abs(err)))
        if rms <= PID_RMS_WARN_DEG:
            notes.append(
                f"pid, {label}: the tracking error is {rms:.1f} deg RMS (peak {peak:.1f}), under the {PID_RMS_WARN_DEG:.0f} deg that "
                "call for a review; "
                + (
                    f"but analyze_log reports '{too_much}', which this number does not show: follow that finding."
                    if too_much
                    else "an oscillation or a short loss is analyze_log's to report."
                )
            )
            continue
        t0, t1 = float(t_kept[0]), float(t_kept[-1])
        explanation = (
            f"The {label} axis tracks its target poorly: RMS error {rms:.1f} deg "
            f"(peak {peak:.1f} deg) between desired and actual over {n} samples. "
            + (
                f"The diagnosis reports '{too_much}', so do not simply raise the gains: act on "
                "that finding first, then look at the tracking again. "
                if too_much
                else "Sustained lag like this usually means the rate loop is under-tuned "
                "(sluggish tracking) — review "
                + (
                    f"{fam}_FF and {fam}_P (Q_A_RAT_* in VTOL modes)"
                    if kind == "plane"
                    else f"{fam}_P and {fam}_D"
                )
                + ", or run autotune. "
            )
            + "This is advisory: confirm against vibration, motor saturation (RCOU) "
            "and power before changing gains."
        )
        evidence = Evidence(
            time_start_s=t0,
            time_end_s=t1,
            message_types=["ATT"],
            samples={
                "rms_error_deg": round(rms, 2),
                "peak_error_deg": round(peak, 2),
                "samples": float(n),
            },
            detail=f"{label} desired-vs-actual tracking error.",
        )
        out.append(
            TuningRecommendation(
                area=TuningArea.PID,
                title=f"Poor {label} tracking ({rms:.1f} deg RMS)",
                explanation=explanation,
                suggested_params={},  # qualitative advice only
                evidence=evidence,
                confidence="low",
            )
        )
    return out


def _analyze_autotune(log: FlightLog) -> TuningRecommendation | None:
    """Report presence of autotune data so a human knows what to inspect."""
    # Every firmware with autotune built in logs AUTOTUNE_* parameters, so they show nothing by themselves.
    has_atun = log.has("ATUN")
    modes = [m for m in log.meta.flight_modes if "AUTOTUNE" in m.upper()]
    if not modes and not has_atun:
        return None

    parts: list[str] = []
    samples: dict[str, float] = {}
    if has_atun:
        n = log.count("ATUN")
        parts.append(f"{n} ATUN message(s)")
        samples["atun_messages"] = float(n)
    if modes:
        parts.append(f"flight mode {', '.join(modes)}")
    present = " and ".join(parts)

    explanation = (
        f"This log contains autotune data ({present}). Autotune derives rate-PID "
        f"gains in flight; inspect the resulting {_autotune_gains(log)} "
        "values for plausibility, confirm the run completed without an aborting "
        "twitch, and verify the new gains were saved. No action is recommended "
        "here — this is an informational pointer to data worth reviewing."
    )
    evidence = Evidence(
        message_types=(["ATUN"] if has_atun else []) + (["MODE"] if modes else []),
        samples=samples,
        detail=f"Autotune was used: {present}.",
    )
    return TuningRecommendation(
        area=TuningArea.AUTOTUNE,
        title="Autotune data present",
        explanation=explanation,
        suggested_params={},
        evidence=evidence,
        confidence="medium",
    )


def _autotune_gains(log: FlightLog) -> str:
    """The rate gains autotune sets, named as the vehicle's firmware names them."""
    if log.meta.vehicle_kind == "plane":
        # Up to Plane 4.0 it set P, I and D of RLL2SRV and PTCH2SRV (AP_AutoTune.cpp).
        gains = "RLL2SRV_P/PTCH2SRV_P" if "RLL2SRV_P" in log.params else "RLL_RATE_FF/PTCH_RATE_FF, _P"
        return f"{gains}, _I and _D (Q_A_RAT_* for a QuadPlane's VTOL autotune)"
    return f"{log.param_name('ATC_RAT_RLL_P').removesuffix('_P')}/PIT/YAW_P, _I and _D"
