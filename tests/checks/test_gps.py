"""Tests for the GPS quality check."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.gps import PAIR_TITLE, GpsCheck
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from tests.helpers import build_series, interleave_instances, make_flight_log


def _log(gps_records):
    return make_flight_log({"GPS": gps_records})


def _clean_records(n=50):
    """A healthy GPS series: solid 3D fix, plenty of sats, low HDOP."""
    return build_series(
        0.0,
        5.0,
        Status=[3] * n,
        NSats=[12] * n,
        HDop=[0.8] * n,
    )


def test_skipped_when_no_gps():
    log = make_flight_log({})
    result = GpsCheck().execute(log)
    assert result.status == CheckStatus.SKIPPED
    assert "GPS" in (result.skipped_reason or "")


def test_clean_flight_no_findings():
    findings = GpsCheck().run(_log(_clean_records()))
    assert findings == []


def test_critical_fix_loss_mid_flight():
    # Status goes 3 -> 1 mid-log (fix achieved, then lost).
    status = [3] * 20 + [1] * 10 + [3] * 20
    recs = build_series(
        0.0,
        5.0,
        Status=status,
        NSats=[12] * 50,
        HDop=[0.8] * 50,
    )
    findings = GpsCheck().run(_log(recs))
    fix = [f for f in findings if "lost 3d fix" in f.title.lower()]
    assert fix, "expected a fix-loss finding"
    assert fix[0].severity == Severity.CRITICAL
    assert fix[0].evidence.samples["min_Status_after_fix"] == 1
    assert fix[0].evidence.samples["loss_windows"] == 1
    # The loss window should start after the first-fix block (t = 20/5 = 4.0s).
    assert fix[0].evidence.time_start_s is not None
    assert fix[0].evidence.time_start_s >= 4.0


def test_warn_never_achieved_3d_fix():
    # Status never reaches 3.
    recs = build_series(
        0.0,
        5.0,
        Status=[1] * 20 + [2] * 20,
        NSats=[8] * 40,
        HDop=[1.0] * 40,
    )
    findings = GpsCheck().run(_log(recs))
    fix = [f for f in findings if "never achieved" in f.title.lower()]
    assert fix, "expected a never-3D-fix finding"
    assert fix[0].severity == Severity.WARN
    assert fix[0].evidence.samples["max_Status"] == 2


def test_no_fix_finding_when_fix_held():
    # Status starts at 2 then climbs to 3 and stays — fix acquired, never lost.
    status = [2] * 5 + [3] * 45
    recs = build_series(
        0.0,
        5.0,
        Status=status,
        NSats=[11] * 50,
        HDop=[0.9] * 50,
    )
    findings = GpsCheck().run(_log(recs))
    assert not [f for f in findings if "fix" in f.title.lower()]


def test_warn_low_satellites():
    # Min NSats = 5 -> WARN (below 6, at/above 4).
    nsats = [12] * 30 + [5] * 5 + [12] * 15
    recs = build_series(
        0.0,
        5.0,
        Status=[3] * 50,
        NSats=nsats,
        HDop=[0.8] * 50,
    )
    findings = GpsCheck().run(_log(recs))
    sats = [f for f in findings if "satellite" in f.title.lower()]
    assert sats, "expected a low-satellite finding"
    assert sats[0].severity == Severity.WARN
    assert sats[0].evidence.samples["min_NSats"] == 5


def test_critical_low_satellites():
    # Min NSats = 3 -> CRITICAL (below 4).
    nsats = [12] * 30 + [3] * 5 + [12] * 15
    recs = build_series(
        0.0,
        5.0,
        Status=[3] * 50,
        NSats=nsats,
        HDop=[0.8] * 50,
    )
    findings = GpsCheck().run(_log(recs))
    sats = [f for f in findings if "satellite" in f.title.lower()]
    assert sats, "expected a low-satellite finding"
    assert sats[0].severity == Severity.CRITICAL
    assert sats[0].evidence.samples["min_NSats"] == 3


def test_warn_high_hdop():
    # HDop peaks at 3.0 -> WARN (above 2.0, at/below 5.0).
    hdop = [0.8] * 40 + [3.0] * 5 + [0.8] * 5
    recs = build_series(
        0.0,
        5.0,
        Status=[3] * 50,
        NSats=[12] * 50,
        HDop=hdop,
    )
    findings = GpsCheck().run(_log(recs))
    hd = [f for f in findings if "hdop" in f.title.lower()]
    assert hd, "expected an HDOP finding"
    assert hd[0].severity == Severity.WARN
    assert hd[0].evidence.samples["max_HDop"] == 3.0


def test_critical_high_hdop():
    # HDop peaks at 7.5 -> CRITICAL (above 5.0).
    hdop = [0.8] * 40 + [7.5] * 5 + [0.8] * 5
    recs = build_series(
        0.0,
        5.0,
        Status=[3] * 50,
        NSats=[12] * 50,
        HDop=hdop,
    )
    findings = GpsCheck().run(_log(recs))
    hd = [f for f in findings if "hdop" in f.title.lower()]
    assert hd, "expected an HDOP finding"
    assert hd[0].severity == Severity.CRITICAL
    assert hd[0].evidence.samples["max_HDop"] == 7.5


def test_one_finding_per_concern():
    # All three concerns present: a mid-flight fix loss + low sats during it,
    # and (separately) high HDOP while a valid 3D fix is held at the end — HDOP
    # only counts during a fix (no-fix HDOP is a sentinel, not dilution).
    status = [3] * 20 + [1] * 10 + [3] * 20
    nsats = [12] * 20 + [3] * 10 + [12] * 20
    hdop = [0.8] * 40 + [6.0] * 10  # high HDOP at the end, while Status == 3
    recs = build_series(
        0.0,
        5.0,
        Status=status,
        NSats=nsats,
        HDop=hdop,
    )
    findings = GpsCheck().run(_log(recs))
    # Exactly three findings: one fix, one sats, one hdop.
    assert len(findings) == 3
    titles = " | ".join(f.title.lower() for f in findings)
    assert "fix" in titles
    assert "satellite" in titles
    assert "hdop" in titles
    assert all(f.severity == Severity.CRITICAL for f in findings)


def test_pre_arm_acquisition_ignored():
    # Sats climb 0 -> 12 during pre-arm acquisition, then stay healthy after the
    # ARMED event. The pre-arm zeros must NOT be flagged as an in-flight failure.
    nsats = [0] * 20 + [12] * 30  # 0..2s = pre-arm, 2..5s = armed & healthy
    status = [1] * 20 + [3] * 30
    recs = build_series(0.0, 10.0, Status=status, NSats=nsats, HDop=[0.8] * 50)
    ev = [{"TimeUS": 2_000_000, "Id": 10}]  # ARMED at t=2s
    log = make_flight_log({"GPS": recs, "EV": ev})
    findings = GpsCheck().run(log)
    assert findings == [], f"pre-arm acquisition should be ignored, got {[f.title for f in findings]}"


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("gps") is not None


# ---- dual receivers (modern layout: one GPS stream, instance field "I") ----


def _dual(gps1: dict, gps2: dict, n: int = 100) -> list[dict]:
    base = {"Status": [3] * n, "NSats": [14] * n, "HDop": [0.8] * n}
    return interleave_instances(
        "I",
        {0: build_series(0.0, 5.0, **{**base, **gps1}), 1: build_series(0.0, 5.0, **{**base, **gps2})},
    )


def test_secondary_never_fixing_is_warn_not_critical():
    recs = _dual({}, {"Status": [1] * 100, "NSats": [3] * 100, "HDop": [99.99] * 100})
    findings = GpsCheck().run(make_flight_log({"GPS": recs}))
    assert findings, "a dead second receiver is still worth reporting"
    assert all(f.severity != Severity.CRITICAL for f in findings)
    assert any(f.title == "GPS2 never achieved a 3D fix" for f in findings)
    assert all(f.evidence.samples["gps_instance"] == 1 for f in findings)


def test_primary_loss_covered_by_secondary_is_downgraded():
    status = [3] * 40 + [1] * 20 + [3] * 40
    recs = _dual({"Status": status}, {})
    loss = [f for f in GpsCheck().run(make_flight_log({"GPS": recs})) if "lost 3D fix" in f.title]
    assert loss and loss[0].title == "GPS1 lost 3D fix during the flight"
    assert loss[0].severity == Severity.WARN
    assert "GPS2 kept a 3D fix" in loss[0].explanation


def test_both_receivers_losing_fix_stays_critical():
    status = [3] * 40 + [1] * 20 + [3] * 40
    recs = _dual({"Status": status}, {"Status": status})
    loss = [f for f in GpsCheck().run(make_flight_log({"GPS": recs})) if "lost 3D fix" in f.title]
    assert len(loss) == 2
    assert all(f.severity == Severity.CRITICAL for f in loss)


def test_a_receiver_that_goes_silent_points_at_its_wiring():
    # Forum logs 113381_0, 49427_0: Status 0 is "No GPS connected/detected", 1 is messages without a fix.
    def lost(status):
        recs = build_series(0.0, 10.0, Status=[3] * 40 + [status] * 20 + [3] * 40, NSats=[12] * 100)
        (f,) = [f for f in GpsCheck().run(make_flight_log({"GPS": recs})) if "lost 3D fix" in f.title]
        assert "check the receiver's cable, connector and supply" in f.recommendation
        return "no GPS messages" in f.explanation

    assert lost(0) and not lost(1)


def test_primary_loss_stays_critical_when_auto_switch_disabled():
    status = [3] * 40 + [1] * 20 + [3] * 40
    recs = _dual({"Status": status}, {})
    log = make_flight_log({"GPS": recs}, params={"GPS_AUTO_SWITCH": 0})
    loss = [f for f in GpsCheck().run(log) if "lost 3D fix" in f.title]
    assert loss and loss[0].severity == Severity.CRITICAL


def test_single_sample_dropout_is_a_warning():
    # One 0.2 s sample with no fix and 3 satellites: a dropout the EKF rides through, not a loss.
    status = [3] * 25 + [1] + [3] * 24
    nsats = [12] * 25 + [3] + [12] * 24
    recs = build_series(0.0, 5.0, Status=status, NSats=nsats, HDop=[0.8] * 50)
    findings = GpsCheck().run(_log(recs))
    assert findings and all(f.severity == Severity.WARN for f in findings)
    assert any("dropped out briefly" in f.title for f in findings)


def test_a_receiver_that_went_silent_is_not_a_short_dip_of_its_satellite_count():
    # Forum log 18553_0: no frame for 4 s, one record with no satellites, then nothing to the end of the log.
    recs = build_series(0.0, 5.0, Status=[3] * 50, NSats=[15] * 50, HDop=[0.8] * 50)
    recs += build_series(13.8, 5.0, Status=[0], NSats=[0], HDop=[99.99])
    (f,) = [f for f in GpsCheck().run(_log(recs)) if "satellite count" in f.title]
    assert f.severity == Severity.WARN and "dropout" not in f.explanation
    assert "had stopped sending: its last frame came at t=9.8s" in f.explanation
    assert f.evidence.time_start_s == pytest.approx(9.8)


def test_a_low_satellite_count_starts_where_it_first_was_as_low_as_the_text_says():
    # 25640_0, 11778_1: five satellites at the take-off, none much later; the finding carried the time of the take-off.
    nsats = [5] * 10 + [12] * 30 + [2] * 10 + [5] * 5 + [12] * 5
    recs = build_series(0.0, 5.0, Status=[3] * 60, NSats=nsats, HDop=[0.8] * 60)
    (f,) = [f for f in GpsCheck().run(_log(recs)) if "satellite count" in f.title]
    assert (f.evidence.time_start_s, f.evidence.time_end_s) == pytest.approx((8.0, 10.8))


def test_no_fix_ever_reports_the_fix_not_the_satellite_count():
    # Indoors: 0 satellites and no fix for the whole flight. "Never achieved a 3D fix" says
    # it; a separate critical "0 satellites" finding would only repeat it louder.
    recs = build_series(0.0, 5.0, Status=[1] * 50, NSats=[0] * 50, HDop=[99.99] * 50)
    findings = GpsCheck().run(_log(recs))
    assert [f.title for f in findings] == ["GPS never achieved a 3D fix"]
    assert findings[0].severity == Severity.WARN


def test_ground_time_between_two_flights_is_not_judged():
    # Two flights; the GPS loses its fix only while disarmed between them.
    status = [3] * 20 + [1] * 20 + [3] * 20
    nsats = [12] * 20 + [2] * 20 + [12] * 20
    recs = build_series(0.0, 5.0, Status=status, NSats=nsats, HDop=[0.8] * 60)
    ev = [
        {"TimeUS": 0, "Id": 10},
        {"TimeUS": 3_800_000, "Id": 11},
        {"TimeUS": 8_200_000, "Id": 10},
        {"TimeUS": 11_800_000, "Id": 11},
    ]
    log = make_flight_log({"GPS": recs, "EV": ev})
    assert GpsCheck().run(log) == []


def _rate_log(deltas):
    from tests.helpers import build_series, make_flight_log

    n = len(deltas)
    gps = build_series(0.0, 5.0, Status=[3] * n, NSats=[12] * n, HDop=[0.8] * n)
    gpa = build_series(0.0, 5.0, Delta=deltas)
    return make_flight_log({"GPS": gps, "GPA": gpa, "EV": [{"TimeUS": 0, "Id": 10}]})


def test_a_1hz_receiver_is_unhealthy_by_the_firmware_rule():
    # Benchmark log 138886_0: two NMEA receivers at 1 Hz (GPA.Delta 1000 ms).
    from ardupilot_mcp.checks.gps import GpsCheck

    findings = GpsCheck().run(_rate_log([1000.0] * 60))
    assert [(f.title, f.severity) for f in findings] == [
        ("GPS updates too slowly for the autopilot", Severity.WARN)
    ]
    assert findings[0].evidence.samples == {"median_delta_ms": 1000, "unhealthy_share": 1.0}
    assert findings[0].evidence.time_start_s is None  # a share of the armed time, not an event


def test_a_5hz_receiver_with_an_odd_late_frame_is_healthy():
    from ardupilot_mcp.checks.gps import GpsCheck

    deltas = [200.0] * 30 + [260.0] + [200.0] * 29
    assert GpsCheck().run(_rate_log(deltas)) == []


def test_late_frames_on_a_receiver_at_the_edge_of_5hz_fail_the_firmware_rule():
    # Forum log 142202_0: an Emlid receiver at 202 ms; two 610 ms gaps lift the firmware's
    # running average past 215 ms, so it flags the GPS unhealthy for a moment.
    findings = GpsCheck().run(_rate_log([202.0] * 30 + [610.0] + [202.0] * 5 + [610.0] + [202.0] * 300))
    assert [(f.title, f.severity) for f in findings] == [
        ("GPS update rate dropped below the autopilot's health limit", Severity.WARN)
    ]
    f = findings[0]
    assert f.evidence.time_start_s is not None and abs(f.evidence.time_start_s - 7.2) < 1e-6
    assert f.evidence.samples["late_frames"] == 2
    assert f.evidence.samples["late_frames_before_ekf_rejection"] == 0


def test_late_frames_each_followed_by_an_ekf_position_rejection():
    # Forum log 142202_1: every rise of XKF4.SP came 0.1 s after a late frame of the GPS in use.
    deltas = [200.0] * 100
    late_at = (20, 50, 80)
    for i in late_at:
        deltas[i] = 400.0
    log = _rate_log(deltas)
    sp = [0.1] * 200
    for i in late_at:
        sp[2 * i + 1] = sp[2 * i + 2] = 1.5  # GPA every 0.2 s, XKF4 every 0.1 s
    log = make_flight_log(
        {
            "GPS": log.get("GPS"),
            "GPA": log.get("GPA"),
            "XKF4": build_series(0.0, 10.0, SP=sp),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
    )
    (f,) = GpsCheck().run(log)
    assert f.title == "GPS update rate dropped below the autopilot's health limit"
    assert f.evidence.samples["late_frames_before_ekf_rejection"] == 3
    assert abs(f.evidence.time_start_s - 4.0) < 1e-6
    # A single coincidence is not enough.
    sp = [0.1] * 200
    sp[41] = 1.5
    log = make_flight_log(
        {
            "GPS": log.get("GPS"),
            "GPA": log.get("GPA"),
            "XKF4": build_series(0.0, 10.0, SP=sp),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
    )
    assert GpsCheck().run(log) == []


def test_plane_armed_from_boot_is_not_judged_while_on_the_ground():
    # Forum log 145430_0: ARMING_REQUIRE=0, so the plane is armed from boot; the GPS has no
    # satellites for the first 30 s on the ground (STAT.isFlying 0), then a good fix.
    gps = build_series(
        0.0, 2.0, Status=[1] * 60 + [3] * 40, NSats=[0] * 60 + [14] * 40, HDop=[99.0] * 60 + [0.7] * 40
    )
    stat = [{"TimeUS": 0, "isFlying": 0}, {"TimeUS": 32_000_000, "isFlying": 1}]
    log = make_flight_log({"GPS": gps, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind="plane")
    assert GpsCheck().run(log) == []


def _hacc_log(hacc, params=None):
    n = len(hacc)
    gps = build_series(0.0, 5.0, Status=[3] * n, NSats=[12] * n, HDop=[0.8] * n)
    gpa = build_series(0.0, 5.0, Delta=[200.0] * n, HAcc=hacc)
    return make_flight_log({"GPS": gps, "GPA": gpa, "EV": [{"TimeUS": 0, "Id": 10}]}, params=params)


def test_accuracy_outside_the_ekf_limit_for_long_is_a_warning():
    # Benchmark log 141345_0: HAcc beyond 6.5 m for 30 s around the GPS glitch.
    findings = GpsCheck().run(_hacc_log([1.0] * 50 + [40.0] * 100 + [1.0] * 50))
    assert [(f.title, f.severity) for f in findings] == [
        ("GPS reported poor accuracy in flight", Severity.WARN)
    ]
    assert findings[0].evidence.samples["limit_m"] == 6.5


def test_accuracy_limit_follows_ek3_check_scale_and_ignores_brief_or_unreported():
    hacc = [1.0] * 50 + [8.0] * 100 + [1.0] * 50
    assert GpsCheck().run(_hacc_log(hacc, {"EK3_CHECK_SCALE": 150})) == []  # limit 9.75 m
    assert GpsCheck().run(_hacc_log([1.0] * 50 + [40.0] * 30 + [1.0] * 120)) == []  # 6 s
    assert GpsCheck().run(_hacc_log([655.35] * 200)) == []  # receiver does not report it


def _vz_log(lag_s=0.0, rate_hz=10.0, duration_s=60.0, amplitude_m=2.0, params=None, in_step_after_s=None):
    """A receiver climbing and sinking on a 6 s cycle, its VZ lagging its altitude by ``lag_s``."""
    n = int(duration_s * rate_hz)
    t = np.arange(n) / rate_hz
    w = 2 * np.pi / 6.0
    alt = 100.0 + amplitude_m * np.sin(w * t)
    lag = np.where(t < in_step_after_s, lag_s, 0.0) if in_step_after_s is not None else lag_s
    vz = -amplitude_m * w * np.cos(w * (t - lag))  # NED: positive down
    gps = build_series(
        0.0, rate_hz, Status=[3] * n, NSats=[14] * n, HDop=[0.7] * n, Alt=alt.tolist(), VZ=vz.tolist()
    )
    return make_flight_log({"GPS": gps}, params=params)


def _lag_findings(log):
    return [f for f in GpsCheck().run(log) if "lags" in f.title]


def test_vertical_velocity_lagging_the_altitude_is_a_warning():
    # Benchmark log 145422_0: GPS2 behind a RemoteID module, VZ 0.40 s behind its altitude.
    [f] = _lag_findings(_vz_log(lag_s=0.5, params={"EK3_SRC1_VELZ": 3}))
    assert f.severity == Severity.WARN
    assert f.title == "GPS vertical velocity lags its altitude by 0.5 s"
    assert f.evidence.samples["median_lag_s"] == 0.5
    assert f.evidence.samples["windows"] == 5
    assert f.evidence.time_start_s is None  # a property of the receiver, not an event
    assert "EK3_SRC1_VELZ is 3" in f.explanation


def test_vertical_velocity_in_step_with_the_altitude_is_clean():
    assert _lag_findings(_vz_log(lag_s=0.0)) == []
    assert _lag_findings(_vz_log(lag_s=0.2)) == []  # below the 0.3 s threshold


def test_vertical_velocity_lag_needs_motion_windows_and_rate():
    assert _lag_findings(_vz_log(lag_s=0.5, amplitude_m=0.05)) == []  # hover: nothing to align
    assert _lag_findings(_vz_log(lag_s=0.5, duration_s=25.0)) == []  # two windows only
    assert _lag_findings(_vz_log(lag_s=0.5, rate_hz=2.0)) == []  # too slow to resolve 0.5 s


def test_vertical_velocity_lag_must_show_in_every_window():
    # Four windows lag 0.5 s, the fifth is in step: a constant device lag would show in all.
    assert len(_lag_findings(_vz_log(lag_s=0.5))) == 1
    assert _lag_findings(_vz_log(lag_s=0.5, in_step_after_s=40.0)) == []


def test_vertical_velocity_lag_is_judged_per_receiver():
    good, late = _vz_log(lag_s=0.0), _vz_log(lag_s=0.6)
    gps = interleave_instances("I", {0: good.get("GPS"), 1: late.get("GPS")})
    # GPS.U: GPS1 is the receiver in use, so the late GPS2 is not what the EKF fused.
    gps = [{**{k: v for k, v in r.items() if k != "timestamp"}, "U": int(r["I"] == 0)} for r in gps]
    [f] = _lag_findings(make_flight_log({"GPS": gps}))
    assert f.title == "GPS2 vertical velocity lags its altitude by 0.6 s"
    assert f.evidence.samples["in_use_share"] == 0.0
    assert "GPS2 was the receiver in use (GPS.U) for 0% of the flight" in f.explanation


def _switched_log(msgs, status):
    n = len(status)
    recs = build_series(0.0, 5.0, Status=status, NSats=[12] * n, HDop=[0.8] * n)
    return make_flight_log({"GPS": recs, "MSG": [{"TimeUS": int(t * 1e6), "Message": m} for t, m in msgs]})


def test_gps_switched_off_by_the_pilot_is_not_a_fix_loss():
    # GPS Disable aux switch HIGH at 4.0 s, LOW at 6.0 s; the firmware logs NO_FIX meanwhile.
    log = _switched_log(
        [(4.0, "RC14: GPSDisable HIGH"), (6.0, "RC14: GPSDisable LOW")], [3] * 20 + [1] * 10 + [3] * 20
    )
    findings = GpsCheck().run(log)
    assert [f.severity for f in findings] == [Severity.INFO]
    assert "switched off by the pilot" in findings[0].title
    assert findings[0].evidence.time_start_s == 4.0
    assert findings[0].evidence.samples["switched_off_s"] == 1.8  # samples 4.0 .. 5.8 s


def test_a_fix_loss_outside_the_switch_window_stays_critical():
    # Switched off 4-6 s, then a real loss 8-10 s with the switch LOW.
    log = _switched_log(
        [(4.0, "RC14: GPSDisable HIGH"), (6.0, "RC14: GPSDisable LOW")],
        [3] * 20 + [1] * 10 + [3] * 10 + [1] * 10 + [3] * 10,
    )
    fix = [f for f in GpsCheck().run(log) if "lost 3D fix" in f.title]
    assert fix and fix[0].severity == Severity.CRITICAL
    assert fix[0].evidence.time_start_s == 8.0
    assert "GPS Disable switch" in fix[0].explanation


def test_no_fix_matters_only_to_a_mode_that_uses_a_position():
    # Forum log 79441_0 flew in Stabilize with no fix; 145616_0 flew in Loiter.
    recs = build_series(0.0, 5.0, Status=[1] * 50, NSats=[0] * 50, HDop=[99.99] * 50)
    for kind, mode, severity in (
        ("copter", 0, Severity.INFO),
        ("copter", 5, Severity.WARN),
        ("plane", 0, Severity.WARN),
    ):
        msgs = {
            "GPS": recs,
            "MODE": [{"TimeUS": 0, "Mode": 0, "ModeNum": 0}, {"TimeUS": 5_000_000, "ModeNum": mode}],
        }
        (f,) = GpsCheck().run(make_flight_log(msgs, vehicle_kind=kind))
        assert f.title == "GPS never achieved a 3D fix" and f.severity == severity
    # 143837_0: in AltHold, but the battery failsafe wanted SmartRTL and had to land instead.
    msgs["MODE"] = [{"TimeUS": 0, "ModeNum": 2}]
    msgs["ERR"] = [{"TimeUS": 6_000_000, "Subsys": 6, "ECode": 1}]
    (f,) = GpsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
    assert f.severity == Severity.WARN


def test_no_fix_on_a_vehicle_navigating_on_optical_flow_is_info():
    # Indoors on optical flow: the EKF said it fused flow, so the absent GPS fix was not the
    # position source the flight relied on.
    recs = build_series(0.0, 5.0, Status=[1] * 50, NSats=[0] * 50, HDop=[99.99] * 50)
    msg = [{"TimeUS": 1_000_000, "Message": "EKF3 IMU0 fusing optical flow"}]
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "MSG": msg}))
    assert [f.title for f in findings] == ["GPS never achieved a 3D fix"]
    assert findings[0].severity == Severity.INFO
    assert "optical flow" in findings[0].explanation


def test_satellite_loss_on_a_vehicle_navigating_on_optical_flow_is_info():
    # The EKF fused flow and never announced the GPS: a satellite drop is not a navigation fault.
    recs = build_series(0.0, 5.0, Status=[3] * 25 + [1] * 25, NSats=[10] * 25 + [0] * 25, HDop=[1.0] * 50)
    msg = [{"TimeUS": 1_000_000, "Message": "EKF3 IMU0 fusing optical flow"}]
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "MSG": msg}))
    assert findings and all(f.severity == Severity.INFO for f in findings)
    # Once the EKF also said it used the GPS, the same loss is judged as before.
    msg.append({"TimeUS": 2_000_000, "Message": "EKF3 IMU0 is using GPS"})
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "MSG": msg}))
    assert any(f.severity == Severity.CRITICAL for f in findings)


FLOW_NAV = (1 << 3) | (1 << 10) | (1 << 16)  # relative position, optical-flow takeoff, initialised


def test_no_fix_while_the_ekf_status_shows_optical_flow_navigation_is_info():
    # No aiding lines in MSG (aiding began before logging); XKF4.SS has a relative position (bit
    # 3) with the optical-flow takeoff flag (10), never an absolute one (4) or the GPS (13).
    recs = build_series(0.0, 5.0, Status=[1] * 50, NSats=[0] * 50, HDop=[99.99] * 50)
    flow = build_series(0.0, 5.0, C=[0] * 50, SS=[FLOW_NAV] * 50)
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "XKF4": flow}))
    assert [f.severity for f in findings] == [Severity.INFO]
    assert "optical flow" in findings[0].explanation
    # One status word with the using-GPS bit and the absent fix counts again.
    gps = build_series(0.0, 5.0, C=[0] * 50, SS=[FLOW_NAV] * 49 + [FLOW_NAV | (1 << 13)])
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "XKF4": gps}))
    assert [f.severity for f in findings] == [Severity.WARN]


def test_a_relative_position_without_the_flow_flag_keeps_the_gps_finding():
    # Airspeed (wind-relative) navigation also sets the relative-position bit; without the
    # optical-flow takeoff flag nothing shows the vehicle navigated on flow.
    recs = build_series(0.0, 5.0, Status=[1] * 50, NSats=[0] * 50, HDop=[99.99] * 50)
    wind = build_series(0.0, 5.0, C=[0] * 50, SS=[(1 << 3) | (1 << 16)] * 50)
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "XKF4": wind}))
    assert [f.severity for f in findings] == [Severity.WARN]
    # Nor do the two flags in different status words: they must hold together.
    apart = build_series(0.0, 5.0, C=[0] * 50, SS=[(1 << 3) | (1 << 16)] * 25 + [(1 << 10) | (1 << 16)] * 25)
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "XKF4": apart}))
    assert [f.severity for f in findings] == [Severity.WARN]
    # Nor does flow next to an absolute position.
    both = build_series(0.0, 5.0, C=[0] * 50, SS=[FLOW_NAV | (1 << 4)] * 50)
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "XKF4": both}))
    assert [f.severity for f in findings] == [Severity.WARN]


def test_started_relative_aiding_names_a_non_gps_source():
    recs = build_series(0.0, 5.0, Status=[1] * 50, NSats=[0] * 50, HDop=[99.99] * 50)
    msg = [{"TimeUS": 1_000_000, "Message": "EKF3 IMU0 started relative aiding"}]
    findings = GpsCheck().run(make_flight_log({"GPS": recs, "MSG": msg}))
    assert [f.severity for f in findings] == [Severity.INFO]
    assert "optical flow or odometry" in findings[0].explanation


def test_one_slow_frame_where_the_log_starts_does_not_make_the_gps_unhealthy():
    from ardupilot_mcp.checks.gps import _timing_unhealthy

    # A log opened at arming: the firmware's average had settled at 200 ms long before.
    assert not _timing_unhealthy(np.array([600.0] + [200.0] * 300)).any()
    # A receiver that really slowed down still fails the average test.
    assert _timing_unhealthy(np.array([200.0] * 50 + [230.0] * 200)).any()


def test_a_gps_altitude_that_leaves_the_barometer():
    # Forum log 141345_0: a 3D fix all along, the altitude falling hundreds of metres in a hover.
    n = 300
    alt = [100.0] * 200 + [100.0 - 2.0 * i for i in range(100)]

    def run(second=None, **params):
        kw = {"Status": [3] * n, "NSats": [12] * n, "HDop": [0.8] * n}
        gps = build_series(0.0, 5.0, Alt=alt, **kw)
        if second is not None:
            gps = interleave_instances("I", {0: gps, 1: build_series(0.0, 5.0, Alt=second, **kw)})
        baro = build_series(0.0, 5.0, Alt=[20.0] * n)
        acc = build_series(0.0, 5.0, SAcc=[0.2] * 190 + [2.0] * 110)
        log = make_flight_log({"GPS": gps, "BARO": baro, "GPA": acc}, params=params)
        return [f for f in GpsCheck().run(log) if "ran away" in f.title]

    (warn,) = run(EK3_SRC1_POSZ=1.0)
    assert warn.severity == Severity.WARN
    (crit,) = run(EK3_SRC1_POSZ=3.0)
    assert crit.severity == Severity.CRITICAL
    assert 37.5 < crit.evidence.time_start_s < 38.5  # where its own accuracy went bad
    assert run(second=alt, EK3_SRC1_POSZ=3.0) == []  # both receivers agree: the barometer is wrong


def _unit(mag_stop, external=1.0):
    """GPS silent from 20 s (one empty record at 24 s, back at 28 s); compass 1 unhealthy from mag_stop to 28 s."""
    sec = [i / 5 for i in range(200) if i / 5 <= 20 or i / 5 >= 28]
    gps = [{"TimeUS": int(t * 1e6), "Status": 3, "NSats": 14, "HDop": 0.8} for t in sec]
    gps.append({"TimeUS": 24_000_000, "Status": 1, "NSats": 0, "HDop": 0.8})
    mag = [{"TimeUS": i * 100_000, "Health": int(not mag_stop <= i / 10 < 28)} for i in range(400)]
    msgs = {
        "GPS": interleave_instances("I", {0: sorted(gps, key=lambda r: r["TimeUS"])}),
        "MAG": interleave_instances("I", {0: mag}),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "MSG": [
            {"TimeUS": 100, "Message": "GPS 1: specified as DroneCAN1-125"},
            {"TimeUS": 26_000_000, "Message": "EKF variance"},
        ],
    }
    params = {"COMPASS_DEV_ID": 97539.0, "COMPASS_EXTERNAL": external}
    return diagnose(make_flight_log(msgs, params=params, vehicle_kind="copter")).findings


def test_gps_and_compass_that_stop_together_point_to_their_unit():
    # Forum log 91009_0: broken CAN cable to a combined GPS and compass unit.
    findings = _unit(20.6)
    assert (
        findings[0].title == "GPS and compass stopped together" and findings[0].severity == Severity.CRITICAL
    )
    assert findings[0].evidence.samples["can_node"] == 125
    variance = next(f for f in findings if f.title == "Firmware reported EKF variance")
    assert variance.explained_by == [findings[0].title]


def test_a_compass_that_stops_at_another_time_or_is_internal_is_not_the_gps_unit():
    for findings in (_unit(23.0), _unit(20.6, external=0.0)):
        assert not [f for f in findings if "stopped together" in f.title]


def test_a_silent_receiver_is_out_until_its_next_frame():
    # 58812_0: frames up to 1154.6 s, one NO_FIX record 4 s later, frames again from 1166.0 s.
    def fix(gap):
        t = [i * 0.2 for i in range(100)] + [19.8 + gap] + [31.2 + i * 0.2 for i in range(50)]
        recs = [
            {
                "TimeUS": int(s * 1e6),
                "Status": 0 if i == 100 else 4,
                "NSats": 0 if i == 100 else 18,
                "HDop": 0.6,
            }
            for i, s in enumerate(t)
        ]
        return next(f for f in GpsCheck().run(_log(recs)) if "3D fix" in f.title)

    f = fix(4.0)
    assert f.severity == Severity.CRITICAL and "sent nothing at all from t=19.8s to t=31.2s" in f.explanation
    assert "sent nothing" not in fix(0.2).explanation  # the receiver itself reported the lost fix


def test_a_receiver_that_never_gives_the_week_has_no_date():
    def dated(week, tow=1000):
        recs = build_series(
            0.0, 5.0, Status=[3] * 50, NSats=[15] * 50, HDop=[0.6] * 50, GWk=[week] * 50, GMS=[tow] * 50
        )
        return [f for f in GpsCheck().run(_log(recs)) if "no date" in f.title]

    assert [f.severity for f in dated(0)] == [Severity.WARN]
    assert dated(2400) == [] and dated(0, tow=0) == []  # no time of week either: not a satellite receiver


def test_an_outage_that_never_ends_and_a_gap_in_the_log():
    def fix(times, bad, att=None):
        recs = [
            {
                "TimeUS": int(t * 1e6),
                "Status": 0 if t in bad else 4,
                "NSats": 0 if t in bad else 18,
                "HDop": 0.6,
            }
            for t in times
        ]
        msgs = {"GPS": recs, "EV": [{"TimeUS": 0, "Id": 10}, {"TimeUS": 69_000_000, "Id": 11}]}
        if att is not None:
            msgs["ATT"] = [{"TimeUS": int(t * 1e6), "Roll": 0.0} for t in att]
        return next(f for f in GpsCheck().run(make_flight_log(msgs)) if "3D fix" in f.title)

    good = [i * 0.2 for i in range(301)]
    f = fix([*good, 64.0, 68.0], {64.0, 68.0})
    assert f.severity == Severity.CRITICAL and "longest 8.8 s" in f.explanation
    gap = [t for t in good if t < 40 or t > 55]
    f = fix(sorted([*gap, 55.1]), {55.1}, att=[t for t in good if t < 40 or t > 55])
    assert (
        f.severity == Severity.WARN and "sent nothing" not in f.explanation
    )  # nothing at all was logged then


def test_the_rate_advice_names_the_parameter_of_this_receiver_and_firmware():
    from ardupilot_mcp.checks.gps import GpsCheck

    log = _rate_log([1000.0] * 60)
    assert "GPS1_GNSS_MODE" in GpsCheck().run(log)[0].recommendation  # 4.6 and later
    log.params.update(GPS_GNSS_MODE=0.0, GPS_GNSS_MODE2=0.0, GPS_RATE_MS=200.0)
    text = GpsCheck().run(log)[0].recommendation
    assert "(GPS_GNSS_MODE)" in text and "(GPS_RATE_MS," in text and "GPS1_" not in text
    assert GpsCheck._receiver_param(log, 1, "GNSS_MODE") == "GPS_GNSS_MODE2"


def test_an_rtk_receiver_that_stayed_at_float_is_information():
    def found(status):
        msgs = {
            "GPS": build_series(0.0, 5.0, Status=status, NSats=[20] * 100, HDop=[0.6] * 100, Spd=[1.0] * 100),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, vehicle_kind="copter")
        return [(f.title, f.severity) for f in GpsCheck().run(log) if "RTK" in f.title]

    assert found([5] * 60 + [6] * 40) == [("GPS RTK stayed at float for 60% of the flight", Severity.INFO)]
    assert found([5] * 30 + [6] * 70) == [] and found([4] * 100) == [] and found([3] * 100) == []


def test_a_fix_that_came_back_a_minute_before_the_end_did_not_end_the_flight():
    """Forum log 129644_0: no fix for 1.6 s, then 104 s more flight."""

    def found(after_s, reason=1):
        good = after_s * 5
        status = [3] * 100 + [1] * 10 + [3] * good
        n = len(status)
        msgs = {
            "GPS": build_series(
                0.0,
                5.0,
                Status=status,
                NSats=[15 if s == 3 else 0 for s in status],
                HDop=[0.7] * n,
                Spd=[1.0] * n,
            ),
            "ATT": build_series(0.0, 10.0, Roll=[0.0] * 2 * n),
            "MODE": [
                {"TimeUS": 0, "ModeNum": 5, "Rsn": 1},
                {"TimeUS": 23_000_000, "ModeNum": 9, "Rsn": reason},
            ],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        got = GpsCheck().run(make_flight_log(msgs, vehicle_kind="copter"))
        return {f.severity for f in got if "lost 3D fix" in f.title or "satellite count" in f.title}

    assert found(100) == {Severity.WARN}
    assert found(30) == {Severity.CRITICAL}
    assert found(100, reason=6) == {Severity.CRITICAL}  # the EKF failsafe landed it


def _lost_fix(mode, *, err_s=None, back=False, kind="copter", reason=1, params=None):
    """60 s in the air; the fix and the satellites are gone from 20 s on (forum log 144835_1)."""
    msgs = {
        "EV": [{"TimeUS": 0, "Id": 10}],
        "MODE": [{"TimeUS": 0, "ModeNum": 5}, {"TimeUS": 10_000_000, "ModeNum": mode, "Rsn": reason}],
        "GPS": build_series(
            0.0, 5.0, Status=[3] * 100 + [0] * 200, NSats=[12] * 100 + [0] * 200, HDop=[0.8] * 300
        ),
    }
    if back:
        msgs["MODE"] = [{"TimeUS": 0, "ModeNum": mode}, {"TimeUS": 40_000_000, "ModeNum": 5}]
    if err_s is not None:
        msgs["ERR"] = [{"TimeUS": int(err_s * 1e6), "Subsys": 17, "ECode": 1}]
    log = make_flight_log(msgs, vehicle_kind=kind, params=params)
    return {
        f.severity for f in GpsCheck().run(log) if "lost 3D fix" in f.title or "satellite count" in f.title
    }


def test_a_lost_fix_in_modes_that_use_no_position_is_a_warning():
    for mode in (0, 1, 2):  # STABILIZE, ACRO, ALT_HOLD
        assert _lost_fix(mode) == {Severity.WARN}, mode


def test_a_lost_fix_the_flight_depended_on_stays_critical():
    assert _lost_fix(5) == {Severity.CRITICAL}  # LOITER
    assert _lost_fix(2, params={"EK3_SRC1_POSZ": 3}) == {Severity.CRITICAL}  # AltHold on the GPS height
    assert _lost_fix(2, params={"EK2_ALT_SOURCE": 2}) == {Severity.CRITICAL}
    assert _lost_fix(2, params={"EK3_SRC1_POSZ": 1}) == {Severity.WARN}
    assert _lost_fix(9) == {Severity.CRITICAL}  # LAND holds its place when it has one
    assert _lost_fix(2, back=True) == {Severity.CRITICAL}  # part of the loss was flown in LOITER
    assert _lost_fix(2, err_s=22.0) == {Severity.CRITICAL}  # 113381_0: the EKF failsafe acted
    assert _lost_fix(2, err_s=18.0) == {Severity.CRITICAL}  # it acted just before the fix went
    assert _lost_fix(2, reason=6) == {Severity.CRITICAL}  # and chose the mode the loss was flown in


def _apart(sacc, *, gps_step=0.0, baro_step=0.0, jump_deg=0.0, params=None):
    """60 s of flight in which one altitude climbs away between 20 s and 28 s."""
    n = 300
    ramp = np.clip((np.arange(n) / 5.0 - 20.0) / 8.0, 0.0, 1.0)
    gps = build_series(
        0.0, 5.0, Status=[3] * n, NSats=[12] * n, HDop=[0.8] * n, Alt=list(100 + gps_step * ramp)
    )
    for r, lat in zip(gps, 40 + jump_deg * (ramp > 0.5), strict=True):
        r.update(Lat=float(lat), Lng=30.0, Spd=0.0, GCrs=0.0)
    baro = build_series(0.0, 5.0, Alt=list(baro_step * ramp))
    msgs = {"GPS": gps, "BARO": baro, "EV": [{"TimeUS": 0, "Id": 10}]}
    if sacc is not None:
        msgs["GPA"] = build_series(
            0.0, 5.0, Delta=[200.0] * n, SAcc=list(np.where(ramp > 0.1, sacc, min(sacc, 0.3)))
        )
    findings = GpsCheck().run(make_flight_log(msgs, params=params))
    return [f for f in findings if "the barometer" in f.title]


def test_a_receiver_that_doubted_itself_is_named_for_an_altitude_that_ran_away():
    [f] = _apart(5.0, gps_step=80.0)
    assert (f.severity, f.title) == (Severity.WARN, "GPS altitude ran away from the barometer")
    assert "its own speed accuracy at 5.0 m/s" in f.explanation
    assert _apart(5.0, gps_step=80.0, params={"EK3_SRC1_POSZ": 3})[0].severity == Severity.CRITICAL
    assert _apart(5.0, gps_step=20.0) == []


def test_a_receiver_that_jumps_is_named_even_when_it_rates_itself_good():
    [f] = _apart(0.4, gps_step=80.0, jump_deg=3e-3, params={"EK3_SRC1_POSZ": 3})
    assert (f.severity, f.title) == (Severity.CRITICAL, "GPS altitude ran away from the barometer")
    assert "its position stepped" in f.explanation and f.evidence.samples["position_step_m"] > 300


def test_a_barometer_that_moves_away_from_a_good_receiver_does_not_blame_the_gps():
    # Forum logs 85880_0 (barometer under tape, SAcc 1.2 at worst) and 134825_0 (0.4).
    [f] = _apart(1.2, baro_step=80.0, params={"EK3_SRC1_POSZ": 3})
    assert (f.severity, f.title) == (Severity.WARN, "GPS altitude and the barometer moved apart")
    assert "does not say which" in f.explanation and "Check the barometer" in f.recommendation
    assert "receiver:" not in f.recommendation
    for unknown in (None, 0.0):  # no GPA, or zeros as old builds log it (33955_0)
        [f] = _apart(unknown, baro_step=80.0)
        assert f.title.endswith("moved apart") and "no accuracy from the receiver" in f.explanation
        [f] = _apart(unknown, gps_step=80.0, jump_deg=1e-4)
        assert f.title.endswith("ran away from the barometer") and "stepped 11 m" in f.explanation


def test_no_fix_is_reported_without_a_flight_when_arming_waits_for_it():
    # Forum log 65521_0, tested indoors.
    def run(message="PreArm: EKF2 Yaw inconsistent by 85 deg", status=1, seconds=40):
        gps = build_series(
            0.0, 5.0, Status=[status] * seconds * 5, NSats=[0] * seconds * 5, HDop=[99.99] * seconds * 5
        )
        msg = [{"TimeUS": 5_000_000, "Message": message}]
        log = make_flight_log(
            {"GPS": gps, "MSG": msg}, params={"LOG_DISARMED": 1}, firmware_version="ArduPlane V4.0.7"
        )
        return [f for f in GpsCheck().run(log) if "3D fix" in f.title]

    (f,) = run()
    assert (f.severity, f.title) == (Severity.WARN, "GPS never achieved a 3D fix")
    assert "no satellites in view" in f.explanation and "85 deg" in f.explanation
    assert run("PreArm: Compass not calibrated") == [] and run(status=3) == [] and run(seconds=10) == []


def test_a_gps_height_that_left_the_origin_before_takeoff():
    from ardupilot_mcp.checks.gps import ORIGIN_TITLE

    def found(alt, baro=3.0, source=3.0, origin=148.0, home=-56.0):
        log = make_flight_log(
            {
                "GPS": build_series(
                    0.0, 5.0, Status=[6] * 200, NSats=[25] * 200, HDop=[0.6] * 200, Alt=[alt] * 200
                ),
                "BARO": build_series(0.0, 10.0, Alt=[baro] * 400),
                "POS": build_series(0.0, 10.0, RelHomeAlt=[home] * 400),
                "ORGN": [
                    {"TimeUS": 200_000, "Type": 0, "Alt": origin},
                    {"TimeUS": 200_004, "Type": 1, "Alt": 0.0},
                ],
                "EV": [{"TimeUS": 10_000_000, "Id": 10}, {"TimeUS": 35_000_000, "Id": 11}],
            },
            params={"EK3_SRC1_POSZ": source},
        )
        return [f for f in GpsCheck().run(log) if f.title == ORIGIN_TITLE]

    (f,) = found(92.0)  # 142294_0: the RTK base sent a wrong height
    assert "too high" in f.explanation and f.evidence.samples["height_error_m"] == -59.0
    assert found(145.0) == []
    assert (
        found(92.0, home=0.0) == []
    )  # 128873_2: home moved to the vehicle as it was armed, so heights above it are right
    assert found(92.0, source=1.0) == []  # the barometer has the height, whatever the receiver says
    assert found(178.0, baro=30.0) == []  # armed on a roof: both say so


def test_one_of_two_receivers_far_less_accurate_than_the_other():
    def found(poor=1.11, good=0.3, fix=3, both=True, **params):
        n = 100
        gps = [build_series(0.0, 5.0, Status=[st] * n, NSats=[12] * n, HDop=[0.8] * n) for st in (fix, 3)]
        gpa = [build_series(0.0, 5.0, SAcc=[v] * n, HAcc=[4 * v] * n) for v in (poor, good)]
        log = make_flight_log(
            {
                "GPS": interleave_instances("I", dict(enumerate(gps))),
                "GPA": interleave_instances("I", dict(enumerate(gpa if both else gpa[:1]))),
            },
            params=params,
        )
        return [f for f in GpsCheck().run(log) if PAIR_TITLE in f.title]

    (f,) = found()  # 107842_0
    assert f.severity == Severity.WARN and f.title == "GPS1 is far less accurate than GPS2"
    assert f.evidence.time_start_s is None and f.evidence.samples["gps_instance"] == 0
    assert found(poor=0.3, good=1.11)[0].title == "GPS2 is far less accurate than GPS1"
    assert "GPS_AUTO_SWITCH, GPS_PRIMARY" in found(GPS_PRIMARY=0.0)[0].recommendation
    assert "0, always the first receiver" in found(poor=0.3, good=1.11)[0].recommendation  # before 4.1
    assert "worse than 1 m/s" in f.explanation
    assert not found(poor=1.2, EK3_CHECK_SCALE=150.0)  # Plane's default: the EKF starts on up to 1.5 m/s
    assert "worse than 1.5 m/s" in found(poor=1.7, EK3_CHECK_SCALE=150.0)[0].explanation
    assert (
        "does not start" not in found(EK3_GPS_CHECK=27.0)[0].explanation
    )  # without its speed accuracy check
    assert not found(poor=0.51, good=0.22)  # 111144_0: both good enough for the EKF
    assert not found(poor=1.4, good=1.1)  # the sky, not a receiver
    assert not found(poor=6.6, good=1.12)  # 102616_0: neither is good
    assert not found(good=0.0)  # reports no accuracy
    assert not found(fix=1)  # told by the fix finding
    assert not found(both=False)


def test_a_receiver_without_a_fix_does_not_quote_a_refusal_about_the_other_one():
    # Forum log 86479_0: the finding on GPS 2 quoted "PreArm: GPS 1: Bad fix".
    def quoted(message):
        recs = _dual(
            {k: [v] * 400 for k, v in {"Status": 1, "NSats": 2, "HDop": 99.99}.items()},
            {k: [v] * 400 for k, v in {"Status": 1, "NSats": 0, "HDop": 99.99}.items()},
        )
        log = make_flight_log(
            {"GPS": recs, "MSG": [{"TimeUS": 5_000_000, "Message": message}]}, params={"LOG_DISARMED": 1}
        )
        (f,) = [f for f in GpsCheck().run(log) if f.title == "GPS2 never achieved a 3D fix"]
        return message in f.explanation

    assert quoted("PreArm: GPS 2: Bad fix") and quoted("PreArm: Fence requires position")
    assert not quoted("PreArm: GPS 1: Bad fix")


def test_two_receivers_that_stop_together_without_the_compass():
    # Forum log 18553_0: both receivers, then the compass and the telemetry, all on one 5 V rail with a 1 A limit.
    def run(second_stops=20.0, mag_stops=None, back=None):
        def receiver(stop):
            t = [i / 5 for i in range(200) if i / 5 <= stop or (back is not None and i / 5 >= back)]
            rows = [{"TimeUS": int(x * 1e6), "Status": 3, "NSats": 14, "HDop": 0.8} for x in t]
            return [*rows, {"TimeUS": int((stop + 4) * 1e6), "Status": 0, "NSats": 0, "HDop": 0.8}]

        gps = interleave_instances("I", {0: receiver(20.0), 1: receiver(second_stops)})
        msgs = {"GPS": sorted(gps, key=lambda r: r["TimeUS"]), "EV": [{"TimeUS": 0, "Id": 10}]}
        if mag_stops is not None:
            msgs["MAG"] = interleave_instances(
                "I", {0: [{"TimeUS": i * 100_000, "Health": int(i / 10 < mag_stops)} for i in range(400)]}
            )
        params = {"COMPASS_DEV_ID": 97283.0, "COMPASS_EXTERNAL": 1.0}
        found = GpsCheck().run(make_flight_log(msgs, params=params, vehicle_kind="copter"))
        return [f for f in found if "stopped together" in f.title]

    (f,) = run()
    assert (f.title, f.severity) == ("GPS1 and GPS2 stopped together", Severity.CRITICAL)
    (f,) = run(mag_stops=23.0)
    assert "Compass 1 fell silent" in f.explanation
    (f,) = run(back=30.0)
    assert "both were back at t=30.0s" in f.explanation and f.evidence.time_end_s == 30.0
    assert not run(second_stops=10.0)


def test_two_receivers_and_a_compass_that_stop_together_share_more_than_one_unit():
    # Forum log 79582_0 (Copter 4.0: no MAG record while the compass is unhealthy, only the ERR record): a faulty supply wire.
    def run(second_stops=20.0, err_at=20.7):
        def receiver(stop):
            t = [i / 5 for i in range(200) if i / 5 <= stop or i / 5 >= 28]
            rows = [{"TimeUS": int(x * 1e6), "Status": 3, "NSats": 14, "HDop": 0.8} for x in t]
            rows.append({"TimeUS": int((stop + 4) * 1e6), "Status": 0, "NSats": 0, "HDop": 0.8})
            return sorted(rows, key=lambda r: r["TimeUS"])

        mag = [{"TimeUS": i * 100_000, "Health": 1} for i in range(400) if not 20.7 < i / 10 < 25.7]
        msgs = {
            "GPS": interleave_instances("I", {0: receiver(20.0), 1: receiver(second_stops)}),
            "MAG": interleave_instances("I", {0: mag}),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "ERR": [{"TimeUS": int(err_at * 1e6), "Subsys": 3, "ECode": 4}],
        }
        params = {"COMPASS_DEV_ID": 97283.0, "COMPASS_EXTERNAL": 1.0}
        return diagnose(make_flight_log(msgs, params=params, vehicle_kind="copter")).findings

    findings = run()
    (unit,) = [f for f in findings if "stopped together" in f.title]
    assert unit.title == "GPS1, GPS2 and compass stopped together" and unit.severity == Severity.CRITICAL
    assert "supply, the hub or the bus" in unit.explanation
    for title in (
        "GPS1 lost 3D fix during the flight",
        "GPS2 lost 3D fix during the flight",
        "Error: COMPASS (ECode 4)",
    ):
        assert next(f for f in findings if f.title == title).explained_by == [unit.title]
    (one,) = [f for f in run(second_stops=10.0) if "stopped together" in f.title]
    assert one.title == "GPS1 and compass stopped together"
    assert not [f for f in run(err_at=30.0) if "compass stopped together" in f.title]


def test_a_gps_in_use_that_changes_to_and_fro_is_counted():
    # Forum log 84593_0: 12 changes in flight between two receivers with a fix.
    def run(every):
        t = range(300)
        rows = [
            {
                i: [
                    {
                        "TimeUS": k * 200_000,
                        "Status": 3,
                        "Lat": 40.0 + i * 1e-5,
                        "Lng": 29.0,
                        "U": int((k // every) % 2 == i),
                    }
                    for k in t
                ]
            }
            for i in (0, 1)
        ]
        gps = interleave_instances("I", rows[0] | rows[1])
        log = make_flight_log({"GPS": gps, "EV": [{"TimeUS": 0, "Id": 10}]}, vehicle_kind="copter")
        return [f for f in GpsCheck().run(log) if f.title.startswith("The GPS in use changed")]

    (f,) = run(40)
    assert f.title == "The GPS in use changed 7 times in flight" and f.severity == Severity.INFO
    assert f.evidence.samples["largest_step_m"] == 1.1
    assert "GPS_AUTO_SWITCH" not in f.explanation + (
        f.recommendation or ""
    )  # the log does not hold the setting
    assert not run(100)  # twice: a fix lost and found again


def test_a_position_that_drifts_while_the_speed_stands_still():
    # Forum log 58282_0: in Loiter the position moved 6 m in 8 s at a GPS speed of zero, its accuracy went from 1.0 to 2.6 m,
    # and the craft followed.
    def run(speed=0.0, mode=5, worse=2.6):
        t = np.arange(0.0, 60.0, 0.2)
        east = np.interp(t, [30.0, 35.0], [0.0, 7.0])
        gps = [
            {
                "TimeUS": int(x * 1e6),
                "Status": 4,
                "Lat": 0.001,
                "Lng": e / 111_320.0,
                "U": 1,
                "I": 0,
                "NSats": 18,
                "HDop": 0.7,
            }
            | {"Spd": speed if 30 <= x < 35 else 0.0, "GCrs": 90.0}
            for x, e in zip(t, east, strict=True)
        ]
        gpa = [{"TimeUS": int(x * 1e6), "I": 0, "HAcc": worse if 30 <= x < 36 else 1.0} for x in t]
        rows = {
            "GPS": gps,
            "GPA": gpa,
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": 0, "Mode": mode, "ModeNum": mode}],
        }
        return [
            f
            for f in GpsCheck().run(make_flight_log(rows, vehicle_kind="copter"))
            if "drifted while" in f.title
        ]

    (f,) = run()
    assert f.severity == Severity.WARN and f.evidence.samples["drift_m"] == 7.0
    (f,) = run(worse=1.1)
    assert f.severity == Severity.INFO
    assert not run(speed=1.4)  # it really flew there
    assert not run(mode=2)  # AltHold follows no position


def test_a_heading_from_the_gps_that_stops_while_armed():
    def run(source, gap, *, kind="copter", said=(), own=None, more=None, **params):
        # 60 s armed at 5 Hz, and no heading from t=20 on for ``gap`` seconds.
        yaw = [0.0 if 20 <= i / 5 < 20 + gap else 90.0 for i in range(300)]
        gps = build_series(
            0.0, 5.0, I=[0] * 300, Status=[6] * 300, NSats=[20] * 300, HDop=[0.6] * 300, Yaw=yaw
        )
        messages = {
            "GPS": gps,
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MSG": [{"TimeUS": int(t * 1e6), "Message": m} for t, m in said],
            "ATT": build_series(0.0, 5.0, Yaw=[own] * 300) if own is not None else [],
            **(more or {}),
        }
        log = make_flight_log(messages, params={"EK3_SRC1_YAW": source, **params}, vehicle_kind=kind)
        return [f for f in GpsCheck().run(log) if "no heading while armed" in f.title]

    (f,) = run(2, 13)  # forum log 74197_0
    assert f.severity == Severity.WARN and "no other source" in f.explanation
    assert f.evidence.samples["no_heading_s"] == 13.2
    assert not run(2, 8) and not run(1, 13)
    assert run(3, 25)[0].severity == Severity.WARN
    (f,) = run(3, 25, said=[(30.1, "EKF3 IMU0 yaw fallback active")])
    assert f.severity == Severity.INFO and "went over to the compass" in f.explanation
    assert run(3, 25, kind="plane")[0].severity == Severity.INFO
    # Forum log 71308_0: the gyro held the heading until the GPS gave one again.
    (f,) = run(2, 13, own=91.0)
    assert (
        f.severity == Severity.INFO
        and "at most 1 deg away" in f.explanation
        and "drifts" not in f.explanation
    )
    assert run(2, 13, own=130.0)[0].severity == Severity.WARN
    assert run(2, 45, own=91.0)[0].severity == Severity.WARN  # it never came back
    assert not run(2, 13, AHRS_EKF_TYPE=2)
    second = {"XKFS": build_series(0.0, 5.0, SS=[1] * 300)}
    assert not run(2, 13, more=second, EK3_SRC2_YAW=1)
    assert "EK3_SRC2_YAW is 2" in run(1, 13, more=second, EK3_SRC2_YAW=2)[0].explanation
