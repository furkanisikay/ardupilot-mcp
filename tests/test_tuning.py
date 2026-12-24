"""Tests for the advisory tuning analyser (ardupilot_mcp.tuning).

Not a check: ``analyze_tuning`` is a plain function returning a list of
``TuningRecommendation``. These tests build synthetic IMU/ATT logs with
``make_flight_log`` / ``build_series`` and assert on the area, confidence and a
key evidence sample for each path.
"""

from __future__ import annotations

import math

import numpy as np

from ardupilot_mcp.model import Evidence, Finding, Severity, TuningArea
from ardupilot_mcp.tuning import analyze_tuning
from tests.helpers import build_series, make_flight_log

# --- builders ----------------------------------------------------------------


def _gyro_imu_records(rate_hz: float, n: int, *, tone_hz: float | None, amp: float = 30.0):
    """N IMU records at rate_hz. GyrX carries a tone (if given) on top of noise.

    The tone goes on GyrX; GyrY/GyrZ stay quiet so GyrX is the dominant axis.
    With ``tone_hz=None`` the gyro is a flat constant (no AC content) — a clean,
    peak-free spectrum that must not trigger a notch recommendation.
    """
    t = np.arange(n) / rate_hz
    rng = np.random.default_rng(1234)  # deterministic noise
    if tone_hz is not None:
        noise = rng.standard_normal(n) * 0.5
        gyrx = amp * np.sin(2.0 * math.pi * tone_hz * t) + noise
        gyry = list(rng.standard_normal(n) * 0.2)
        gyrz = list(rng.standard_normal(n) * 0.2)
    else:
        # Flat constant signal -> zero AC energy -> no in-band peak.
        gyrx = np.full(n, 0.5)
        gyry = [0.1] * n
        gyrz = [0.1] * n
    return build_series(
        0.0,
        rate_hz,
        GyrX=list(gyrx),
        GyrY=list(gyry),
        GyrZ=list(gyrz),
    )


def _att_records(rate_hz: float, n: int, *, roll_err_deg: float):
    """ATT records where actual roll lags desired by a constant offset (deg)."""
    des_roll = [10.0] * n
    act_roll = [10.0 - roll_err_deg] * n  # constant tracking error
    return build_series(
        0.0,
        rate_hz,
        DesRoll=des_roll,
        Roll=act_roll,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
        DesYaw=[0.0] * n,
        Yaw=[0.0] * n,
    )


# --- NOTCH -------------------------------------------------------------------


def test_notch_detects_80hz_tone():
    recs = _gyro_imu_records(1000.0, 2048, tone_hz=80.0, amp=30.0)
    log = make_flight_log({"IMU": recs})
    recs_out = analyze_tuning(log, area="notch")
    notch = [r for r in recs_out if r.area == TuningArea.NOTCH]
    assert notch, "expected a NOTCH recommendation for the 80 Hz tone"
    rec = notch[0]
    freq = rec.suggested_params["INS_HNTCH_FREQ"]
    assert abs(freq - 80.0) <= 5.0, f"INS_HNTCH_FREQ {freq} not within 5 Hz of 80"
    # Bandwidth is half the detected frequency.
    assert abs(rec.suggested_params["INS_HNTCH_BW"] - round(freq / 2.0, 0)) < 1e-6
    assert rec.suggested_params["INS_HNTCH_ENABLE"] == 1.0
    # Copter without ESC RPM -> throttle-based notch. No hover throttle is known here,
    # so REF is left for the user to set rather than guessed.
    assert rec.suggested_params["INS_HNTCH_MODE"] == 1.0
    assert "INS_HNTCH_REF" not in rec.suggested_params
    assert rec.confidence == "medium"
    assert abs(rec.evidence.samples["peak_hz"] - 80.0) <= 5.0


def test_notch_skipped_without_imu():
    log = make_flight_log({})
    assert analyze_tuning(log, area="notch") == []


def test_notch_skipped_when_sample_rate_too_low():
    # 50 Hz IMU is below NOTCH_MIN_FS_HZ -> skip even with a tone.
    recs = _gyro_imu_records(50.0, 256, tone_hz=15.0, amp=30.0)
    log = make_flight_log({"IMU": recs})
    notch = [r for r in analyze_tuning(log, area="notch") if r.area == TuningArea.NOTCH]
    assert notch == []


def test_notch_no_recommendation_for_quiet_gyro():
    # Broadband low noise, no dominant tone -> no clear peak -> no recommendation.
    recs = _gyro_imu_records(1000.0, 2048, tone_hz=None)
    log = make_flight_log({"IMU": recs})
    notch = [r for r in analyze_tuning(log, area="notch") if r.area == TuningArea.NOTCH]
    assert notch == []


# --- PID ---------------------------------------------------------------------


def test_pid_flags_high_rms_tracking_error():
    # Constant 8 deg roll error -> RMS 8 deg > 5 deg threshold.
    recs = _att_records(50.0, 600, roll_err_deg=8.0)
    log = make_flight_log({"ATT": recs})
    pid = [r for r in analyze_tuning(log, area="pid") if r.area == TuningArea.PID]
    assert pid, "expected a PID recommendation for high RMS tracking error"
    rec = pid[0]
    assert "roll" in rec.title.lower()
    assert rec.confidence == "low"
    assert rec.suggested_params == {}  # qualitative advice only
    assert abs(rec.evidence.samples["rms_error_deg"] - 8.0) < 0.5


def test_pid_clean_tracking_no_recommendation():
    # 1 deg error -> below 5 deg threshold -> no recommendation.
    recs = _att_records(50.0, 600, roll_err_deg=1.0)
    log = make_flight_log({"ATT": recs})
    pid = [r for r in analyze_tuning(log, area="pid") if r.area == TuningArea.PID]
    assert pid == []


def test_pid_skipped_without_att():
    log = make_flight_log({})
    assert analyze_tuning(log, area="pid") == []


# --- AUTOTUNE ----------------------------------------------------------------


def test_autotune_parameters_alone_are_no_autotune_data():
    # Every firmware with autotune built in has them; only a run is worth a pointer.
    log = make_flight_log({}, params={"AUTOTUNE_AGGR": 0.1, "AUTOTUNE_AXES": 7.0}, flight_modes=["LOITER"])
    assert analyze_tuning(log, area="autotune") == []


def test_autotune_from_the_flight_mode():
    log = make_flight_log({}, flight_modes=["LOITER", "AUTOTUNE"])
    (rec,) = analyze_tuning(log, area="autotune")
    assert rec.area == TuningArea.AUTOTUNE and "AUTOTUNE" in rec.explanation


def test_autotune_from_atun_message():
    recs = build_series(0.0, 1.0, RP=[0.1, 0.12], RD=[0.005, 0.006])
    log = make_flight_log({"ATUN": recs})
    auto = [r for r in analyze_tuning(log, area="autotune") if r.area == TuningArea.AUTOTUNE]
    assert auto, "expected an AUTOTUNE recommendation when an ATUN message exists"
    assert auto[0].evidence.samples["atun_messages"] == 2.0


def test_autotune_names_the_gains_of_the_planes_firmware():
    def text(**params):
        log = make_flight_log({}, vehicle_kind="plane", flight_modes=["AUTOTUNE"], params=params)
        return analyze_tuning(log, area="autotune")[0].explanation

    assert "RLL_RATE_FF/PTCH_RATE_FF, _P, _I and _D" in text(RLL_RATE_P=0.1)
    assert "RLL2SRV_P/PTCH2SRV_P, _I and _D" in text(RLL2SRV_P=0.9)  # up to Plane 4.0


def test_autotune_skipped_when_absent():
    log = make_flight_log({})
    assert analyze_tuning(log, area="autotune") == []


# --- area filter / combined --------------------------------------------------


def test_area_none_runs_all_analyses():
    imu = _gyro_imu_records(1000.0, 2048, tone_hz=80.0, amp=30.0)
    att = _att_records(50.0, 600, roll_err_deg=8.0)
    log = make_flight_log(
        {"IMU": imu, "ATT": att},
        flight_modes=["AUTOTUNE"],
    )
    recs = analyze_tuning(log, area=None)
    areas = {r.area for r in recs}
    assert TuningArea.NOTCH in areas
    assert TuningArea.PID in areas
    assert TuningArea.AUTOTUNE in areas


def test_empty_log_returns_no_recommendations():
    log = make_flight_log({})
    assert analyze_tuning(log) == []


def test_area_filter_isolates_single_analysis():
    imu = _gyro_imu_records(1000.0, 2048, tone_hz=80.0, amp=30.0)
    att = _att_records(50.0, 600, roll_err_deg=8.0)
    log = make_flight_log({"IMU": imu, "ATT": att})
    # Only notch requested -> no PID even though ATT error is high.
    recs = analyze_tuning(log, area="notch")
    assert all(r.area == TuningArea.NOTCH for r in recs)
    assert recs, "expected the notch recommendation"


def test_pid_advice_ignores_a_missing_demand_sample():
    n = 600
    roll = [30.0 if (i // 5) % 2 == 0 else -30.0 for i in range(n)]
    des = list(roll)
    des[40] = float("nan")
    att = build_series(0.0, 50.0, Roll=roll, DesRoll=des, Pitch=[0.0] * n, DesPitch=[0.0] * n)
    assert analyze_tuning(make_flight_log({"ATT": att}), area="pid") == []


def test_pid_advice_names_the_vehicles_own_parameters():
    recs = _att_records(50.0, 600, roll_err_deg=8.0)
    copter = analyze_tuning(make_flight_log({"ATT": recs}, vehicle_kind="copter"), area="pid")
    plane = analyze_tuning(
        make_flight_log({"ATT": recs}, vehicle_type="ArduPlane", vehicle_kind="plane"), area="pid"
    )
    assert "ATC_RAT_RLL_P" in copter[0].explanation
    old = make_flight_log({"ATT": recs}, vehicle_kind="copter", params={"RATE_RLL_P": 0.15})  # Copter 3.3
    explanation = analyze_tuning(old, area="pid")[0].explanation
    assert "RATE_RLL_P" in explanation and "ATC_RAT" not in explanation
    assert "RLL_RATE_FF and RLL_RATE_P" in plane[0].explanation and "ATC_RAT" not in plane[0].explanation
    before_4_1 = make_flight_log(  # 13784_0
        {"ATT": recs}, vehicle_kind="plane", params={"RLL2SRV_P": 0.9, "RLL2SRV_D": 0.1}
    )
    explanation = analyze_tuning(before_4_1, area="pid")[0].explanation
    assert "RLL2SRV_P and RLL2SRV_D" in explanation and "RLL_RATE" not in explanation


def test_no_pid_advice_for_rover_or_sub():
    # A rover's roll follows the terrain against a 0 demand; Rover and Sub have no
    # ATC_RAT_RLL_P to review (bundled parameter metadata).
    recs = _att_records(50.0, 600, roll_err_deg=8.0)
    for kind in ("rover", "sub"):
        assert analyze_tuning(make_flight_log({"ATT": recs}, vehicle_kind=kind), area="pid") == []


def test_plane_stabilize_is_not_tuning_evidence():
    # In STABILIZE, Plane logs a 0 roll target while the pilot banks (mode_stabilize.cpp).
    recs = _att_records(50.0, 600, roll_err_deg=8.0)
    mode = [{"TimeUS": 0, "Mode": 2, "ModeNum": 2, "Rsn": 1}]
    log = make_flight_log({"ATT": recs, "MODE": mode}, vehicle_type="ArduPlane", vehicle_kind="plane")
    assert analyze_tuning(log, area="pid") == []


def test_pid_advice_counts_only_the_samples_it_judged():
    # 900 samples in MANUAL (no target) and 600 in FBWA: the RMS uses 600 and must say so.
    recs = _att_records(50.0, 1500, roll_err_deg=8.0)
    mode = [
        {"TimeUS": 0, "Mode": 0, "ModeNum": 0, "Rsn": 1},
        {"TimeUS": 18_000_000, "Mode": 5, "ModeNum": 5, "Rsn": 1},
    ]
    log = make_flight_log({"ATT": recs, "MODE": mode}, vehicle_type="ArduPlane", vehicle_kind="plane")
    rec = analyze_tuning(log, area="pid")
    assert rec and rec[0].evidence.samples["samples"] == 600.0
    assert "over 600 samples" in rec[0].explanation
    assert rec[0].evidence.time_start_s >= 18.0


def _finding(check_id, title, t0):
    return Finding(
        check_id=check_id,
        severity=Severity.CRITICAL,
        title=title,
        explanation="",
        evidence=Evidence(time_start_s=t0, time_end_s=t0 + 1.0),
    )


def test_the_crash_itself_is_not_poor_tuning():
    # 20 s of good tracking, then a tumble (forum log 145571_0: 0.6 deg RMS before the loss).
    n, lost = 1100, 100
    att = build_series(
        0.0,
        50.0,
        DesRoll=[0.0] * n,
        Roll=[0.5] * (n - lost) + [120.0] * lost,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
    )
    log = make_flight_log({"ATT": att})
    assert not analyze_tuning(log, area="pid")  # past 90 deg it is a tumble even with no finding to say so


def test_pid_advice_stops_before_the_first_loss_of_control():
    n, lost = 1100, 100
    att = build_series(
        0.0,
        50.0,
        DesRoll=[0.0] * n,
        Roll=[0.5] * (n - lost) + [60.0] * lost,
        DesPitch=[0.0] * n,
        Pitch=[0.0] * n,
    )
    log = make_flight_log({"ATT": att})
    assert analyze_tuning(log, area="pid")
    assert not analyze_tuning(log, "pid", [_finding("attitude", "Attitude tracking failure (roll)", 20.0)])


def test_pid_advice_judges_the_flight_after_a_crash():
    ev = [{"TimeUS": int(t * 1e6), "Id": i} for t, i in ((0, 10), (5, 11), (6, 10))]
    log = make_flight_log(
        {"ATT": _att_records(50.0, 1000, roll_err_deg=8.0), "EV": ev}, vehicle_kind="copter"
    )
    lost = _finding("attitude", "Attitude tracking failure (roll)", 4.0)
    assert analyze_tuning(log, "pid", [lost])  # the 14 s of the second flight
    lost.evidence.time_start_s = 7.0
    assert not analyze_tuning(log, "pid", [lost])


def test_pid_advice_needs_ten_seconds_of_flight():
    assert not analyze_tuning(make_flight_log({"ATT": _att_records(50.0, 400, roll_err_deg=8.0)}), area="pid")


def test_pid_advice_wraps_the_roll_error():
    n = 600
    att = build_series(0.0, 50.0, DesRoll=[179.0] * n, Roll=[-179.0] * n, DesPitch=[0.0] * n, Pitch=[0.0] * n)
    assert not analyze_tuning(make_flight_log({"ATT": att}), area="pid")


def test_pid_advice_never_asks_for_gain_against_an_oscillation():
    log = make_flight_log({"ATT": _att_records(50.0, 600, roll_err_deg=8.0)})
    title = "Rate controller output oscillates (roll)"
    (rec,) = analyze_tuning(log, "pid", [_finding("vibration", title, 1.0)])
    assert "under-tuned" not in rec.explanation and title in rec.explanation
    # Forum log 91334_4: 0.9 deg of error beside 150 deg/s of roll oscillation read as nothing to review.
    notes: list[str] = []
    steady = make_flight_log({"ATT": _att_records(50.0, 600, roll_err_deg=1.0)})
    analyze_tuning(steady, "pid", [_finding("attitude", "Uncommanded roll oscillation", 12.0)], notes)
    assert "analyze_log reports 'Uncommanded roll oscillation'" in notes[0]
    assert "reports" not in notes[1]  # the pitch axis


def test_an_empty_answer_says_why():
    # Forum logs 127804_0 and 99897_0 came back without a recommendation and without a word.
    notes: list[str] = []
    analyze_tuning(make_flight_log({"ATT": _att_records(50.0, 600, roll_err_deg=1.0)}), notes=notes)
    assert [n.split(":")[0] for n in notes] == ["notch", "pid, roll", "pid, pitch", "autotune"]
    assert "1.0 deg RMS" in notes[1] and "INS_LOG_BAT_MASK" in notes[0]
    notes.clear()
    analyze_tuning(make_flight_log({"ATT": _att_records(50.0, 600, roll_err_deg=8.0)}), "pid", notes=notes)
    assert [n.split(":")[0] for n in notes] == ["pid, pitch"]  # roll got its recommendation
    notes.clear()
    analyze_tuning(
        make_flight_log({"IMU": _gyro_imu_records(1000.0, 2048, tone_hz=None)}), "notch", notes=notes
    )
    assert "no clear motor noise peak" in notes[0]


def test_a_plane_without_lift_motors_is_not_told_to_hover():
    def note(kind, **params):
        notes: list[str] = []
        log = make_flight_log(
            {"ATT": _att_records(50.0, 600, roll_err_deg=1.0)}, params=params, vehicle_kind=kind
        )
        analyze_tuning(log, "notch", notes=notes)
        return notes[0]

    assert "Fly level once" in note("plane") and "Hover" not in note("plane")  # forum log 67240_0
    assert "Hover once" in note("plane", Q_ENABLE=1) and "Hover once" in note("copter")
