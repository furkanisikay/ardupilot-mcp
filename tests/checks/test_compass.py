"""Tests for the compass check."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.compass import CompassCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, interleave_instances, make_flight_log


def _log(mag_records, *, params=None):
    return make_flight_log({"MAG": mag_records}, params=params)


def test_skipped_when_no_mag():
    log = make_flight_log({})
    result = CompassCheck().execute(log)
    assert result.status == CheckStatus.SKIPPED
    assert "MAG" in (result.skipped_reason or "")


def test_too_few_samples_no_findings():
    # Below MIN_SAMPLES: statistics are not trustworthy, so emit nothing even
    # though the few points vary wildly.
    recs = build_series(
        0.0,
        5.0,
        MagX=[100.0, 900.0, 100.0],
        MagY=[0.0, 0.0, 0.0],
        MagZ=[0.0, 0.0, 0.0],
    )
    assert CompassCheck().run(_log(recs)) == []


def test_clean_steady_field_no_findings():
    # Steady ~500 mGauss magnitude (300/400/0 -> 500) with tiny jitter.
    n = 50
    mx = [300.0] * n
    my = [400.0] * n
    mz = [0.0] * n
    recs = build_series(0.0, 10.0, MagX=mx, MagY=my, MagZ=mz)
    assert CompassCheck().run(_log(recs)) == []


def test_warn_moderate_variation():
    # Magnitude alternates 400 <-> 800 along X only: cv 0.33, in the WARN band.
    n = 50
    # Alternate to keep std moderate (cv stays between WARN_CV and CRIT_CV is
    # hard with a pure two-level signal, so design for cv in [0.30, 0.60)).
    mx = []
    for i in range(n):
        mx.append(400.0 if i % 2 == 0 else 800.0)
    recs = build_series(0.0, 10.0, MagX=mx, MagY=[0.0] * n, MagZ=[0.0] * n)
    findings = CompassCheck().run(_log(recs))
    assert findings, "expected an instability finding"
    f = findings[0]
    assert f.severity == Severity.WARN
    assert f.title == "Unstable compass field strength"
    # mean of {400,800} = 600; cv = 200/600 = 0.333 -> WARN band.
    assert 0.30 < f.evidence.samples["cv"] <= 0.60
    assert f.evidence.samples["min_mag"] == 400.0
    assert f.evidence.samples["max_mag"] == 800.0
    assert f.evidence.time_start_s == 0.0


def test_a_constant_offset_is_a_missing_calibration_and_not_the_motors():
    # Forum logs 108827_0 and 109650_0: 550 mGauss of offset; without it the field is steady while the plane banks.
    def found(noise):
        angle = np.linspace(0.0, 6 * np.pi, 200)
        recs = build_series(
            0.0,
            10.0,
            MagX=list(np.sqrt(500**2 - (200 * np.sin(angle / 2)) ** 2) * np.cos(angle) + 500),
            MagY=list(
                np.sqrt(500**2 - (200 * np.sin(angle / 2)) ** 2) * np.sin(angle) + noise * np.sin(7 * angle)
            ),
            MagZ=list(200 * np.sin(angle / 2) + 100),
        )
        (f,) = CompassCheck().run(_log(recs))
        return f

    f = found(0.0)
    assert f.severity == Severity.WARN and "One constant offset" in f.explanation
    assert abs(f.evidence.samples["fixed_offset_mgauss"] - (500**2 + 100**2) ** 0.5) < 1.0
    assert "motor/current" not in f.explanation and "Calibrate" in f.recommendation
    f = found(300.0)  # what is left still swings
    assert "motor/current" in f.explanation and "fixed_offset_mgauss" not in f.evidence.samples


def test_critical_large_variation():
    # Magnitude swings 200 <-> 1000 -> very high CV (>0.60).
    n = 50
    mx = [200.0 if i % 2 == 0 else 1000.0 for i in range(n)]
    recs = build_series(0.0, 10.0, MagX=mx, MagY=[0.0] * n, MagZ=[0.0] * n)
    findings = CompassCheck().run(_log(recs))
    crit = [f for f in findings if f.severity == Severity.CRITICAL]
    assert crit, "expected a critical instability finding"
    f = crit[0]
    # mean 600, std 400 -> cv ~0.667 > CRIT_CV.
    assert f.evidence.samples["cv"] > 0.60
    assert f.evidence.samples["max_mag"] == 1000.0
    assert f.evidence.message_types == ["MAG"]


def test_swing_400_to_900_flags():
    # Assignment's explicit scenario: magnitude swinging from 400 to 900.
    n = 60
    mx = [400.0 if i % 2 == 0 else 900.0 for i in range(n)]
    recs = build_series(0.0, 10.0, MagX=mx, MagY=[0.0] * n, MagZ=[0.0] * n)
    findings = CompassCheck().run(_log(recs))
    assert findings, "expected a finding for a 400->900 swing"
    assert findings[0].severity in (Severity.WARN, Severity.CRITICAL)
    assert findings[0].evidence.samples["min_mag"] == 400.0
    assert findings[0].evidence.samples["max_mag"] == 900.0


# Compass hard-iron offsets are now owned by the 'calibration' check (see
# tests/checks/test_calibration.py); the compass check focuses on field stability.


def test_small_offset_no_info_finding():
    # Steady field + small offsets -> no offset finding at all.
    n = 30
    recs = build_series(0.0, 10.0, MagX=[300.0] * n, MagY=[400.0] * n, MagZ=[0.0] * n)
    params = {"COMPASS_OFS_X": 50.0, "COMPASS_OFS_Y": 40.0, "COMPASS_OFS_Z": 10.0}
    assert CompassCheck().run(_log(recs, params=params)) == []


def test_missing_offset_params_skips_offset_check():
    # Only one of the three offset params present -> offset check stays silent.
    n = 30
    recs = build_series(0.0, 10.0, MagX=[300.0] * n, MagY=[400.0] * n, MagZ=[0.0] * n)
    params = {"COMPASS_OFS_X": 5000.0}
    assert CompassCheck().run(_log(recs, params=params)) == []


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("compass") is not None


def test_single_glitch_sample_is_not_instability():
    # A steady 500 mGauss field with one 900 mGauss read: peak-to-peak is 80 % of the
    # mean, but the field is stable (CV ~0.11). One glitch is not interference.
    n = 60
    mx = [500.0] * n
    mx[30] = 900.0
    recs = build_series(0.0, 10.0, MagX=mx, MagY=[0.0] * n, MagZ=[0.0] * n)
    assert CompassCheck().run(_log(recs)) == []


def test_single_wrong_readings_are_told_from_interference():
    # Forum log 47031_0: two readings of 124 at 4754 and 855 mGauss in a field that is steady at 287.
    def finding(run):
        mx = [287.0 + 10.0 * (i % 2) for i in range(124)]
        mx[20 : 20 + run] = [4754.0] * run
        mx[80] = 855.0
        recs = build_series(0.0, 10.0, MagX=mx, MagY=[0.0] * 124, MagZ=[0.0] * 124)
        (f,) = CompassCheck().run(_log(recs))
        return f

    f = finding(1)
    assert f.severity == Severity.CRITICAL and "2 single reading(s) of 124" in f.explanation
    assert "t=2.0, 8.0 s" in f.explanation and "cable" in f.recommendation
    assert "motor/current interference" in finding(10).explanation  # a second long: no single reading


def _turning_craft(added_mgauss, *, kind="copter", current=True, params=None, reach=1.0, backup=False):
    """60 s of yawing in a 300 / 400 mGauss field; ``added_mgauss`` is the body-fixed field at full load."""
    t = np.arange(0.0, 60.0, 0.1)
    heading = 0.6 * np.sin(0.4 * t)
    load = 0.5 + 0.5 * np.sin(1.7 * t)
    # An earth-fixed vector turns by -heading in the body.
    x, y = 300.0 * np.cos(heading), -300.0 * np.sin(heading)
    ax, ay, az = added_mgauss
    msgs = {
        "MAG": build_series(0.0, 10.0, MagX=x + ax * load, MagY=y + ay * load, MagZ=400.0 + az * load),
        "IMU": build_series(0.0, 10.0, GyrX=0 * t, GyrY=0 * t, GyrZ=0.24 * np.cos(0.4 * t)),
    }
    if current:
        msgs["BAT"] = build_series(0.0, 10.0, Curr=5.0 + 40.0 * load)
    else:
        msgs["CTUN"] = build_series(0.0, 10.0, ThO=100.0 * load if kind == "plane" else reach * load)
    if backup:  # the EKF flies on a clean compass 1 all the while
        clean = build_series(0.0, 10.0, MagX=x, MagY=y, MagZ=400.0 + 0 * t)
        msgs["MAG"] = interleave_instances("I", {0: clean, 1: msgs["MAG"]})
        msgs["XKFS"] = build_series(0.0, 10.0, C=0 * t, MI=0 * t)
    log = make_flight_log(msgs, vehicle_kind=kind, params=params)
    return [f for f in CompassCheck().run(log) if f.title.startswith("Compass interference")]


@pytest.mark.parametrize(
    ("kind", "current"), [("copter", True), ("copter", False), ("plane", True), ("plane", False)]
)
def test_motor_interference_is_measured_as_a_body_vector(kind, current):
    # 350 mGauss sideways in a 500 mGauss field.
    (f,) = _turning_craft((0.0, 350.0, 0.0), kind=kind, current=current)
    assert f.severity == Severity.WARN
    assert f.evidence.samples["interference_pct"] == pytest.approx(65.0, abs=8.0)
    # A whole-flight statistic has no time.
    assert f.evidence.time_start_s is None and f.evidence.time_end_s is None


def test_interference_between_the_compassmot_limits_is_a_note():
    (f,) = _turning_craft((0.0, 0.0, 220.0))
    assert f.severity == Severity.INFO


def test_interference_counts_to_full_throttle_as_compassmot_does():
    # Forum log 81923_0: 39% over a third of the throttle range, and the EKF failed in position hold.
    (f,) = _turning_craft((0.0, 0.0, 220.0), current=False, reach=0.34)
    assert f.severity == Severity.WARN and "CompassMot counts to full throttle" in f.explanation
    assert f.evidence.samples["interference_full_pct"] > 100 > 60 > f.evidence.samples["interference_pct"]
    # 79441_0: 19% over a quarter of the range is as far past the limit, 74% at full throttle.
    (f,) = _turning_craft((0.0, 0.0, 130.0), current=False, reach=0.26)
    assert f.evidence.samples["interference_pct"] < 30 and f.severity == Severity.WARN
    # 121404_0: on a compass the EKF never used that is a note, whatever its size (11524_1: 84%).
    (f,) = _turning_craft((0.0, 0.0, 220.0), current=False, reach=0.34, backup=True)
    assert f.severity == Severity.INFO and "never used this compass" in f.explanation
    (f,) = _turning_craft((0.0, 350.0, 0.0), current=False, backup=True)
    assert f.severity == Severity.INFO


def test_a_turning_craft_without_interference_is_clean():
    assert _turning_craft((0.0, 0.0, 0.0)) == []


def test_interference_on_a_compass_switched_off_is_a_note():
    (f,) = _turning_craft((0.0, 350.0, 0.0), params={"COMPASS_USE": 0.0})
    assert f.severity == Severity.INFO and "COMPASS_USE is 0" in f.explanation
    assert "heading the EKF takes" not in f.explanation  # it takes none from it


def _two_compasses(msgs):
    """Compass 1 steady; compass 2 swinging 200 <-> 1000 mGauss (very unstable)."""
    n = 50
    good = build_series(0.0, 10.0, MagX=[500.0] * n, MagY=[0.0] * n, MagZ=[0.0] * n)
    bad = build_series(
        0.0, 10.0, MagX=[200.0 if i % 2 == 0 else 1000.0 for i in range(n)], MagY=[0.0] * n, MagZ=[0.0] * n
    )
    msg = [{"TimeUS": 1_000_000, "Message": m} for m in msgs]
    return make_flight_log({"MAG": interleave_instances("I", {0: good, 1: bad}), "MSG": msg})


def test_an_unstable_backup_compass_the_ekf_never_used_is_a_note():
    log = _two_compasses(["EKF3 IMU0 MAG0 in-flight yaw alignment complete"])
    f = [x for x in CompassCheck().run(log) if "compass 2" in x.title]
    assert [x.severity for x in f] == [Severity.INFO]
    assert "never used this compass" in f[0].explanation


def test_interference_on_an_unused_compass_explains_no_rejection():
    from ardupilot_mcp.checks.util import make_finding
    from ardupilot_mcp.consequences import link_compass_rejection_to_interference

    # Forum log 47031_0: the internal compass is switched off, and the EKF rejects the other one.
    def names_it(params):
        (field,) = _turning_craft((0.0, 350.0, 0.0), params=params)
        reject = make_finding(
            "ekf", Severity.CRITICAL, "EKF magnetometer variance (SM)", "x", time_start_s=10.0
        )
        link_compass_rejection_to_interference([field, reject])
        return field.title in reject.explained_by

    assert names_it({}) and not names_it({"COMPASS_USE": 0.0})


def test_an_unstable_compass_the_ekf_switched_to_stays_critical():
    log = _two_compasses(
        ["EKF3 IMU0 MAG0 in-flight yaw alignment complete", "EKF3 IMU0 switching to compass 1"]
    )
    f = [x for x in CompassCheck().run(log) if "compass 2" in x.title]
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_without_ekf_compass_messages_an_unstable_compass_stays_critical():
    f = [x for x in CompassCheck().run(_two_compasses([])) if "compass 2" in x.title]
    assert [x.severity for x in f] == [Severity.CRITICAL]


def test_an_unstable_compass_xkfs_never_selected_is_a_note():
    # Forum log 142017: no MSG names the compass, XKFS.MI stays on the first one all flight.
    for selected, severity in ((0, Severity.INFO), (1, Severity.CRITICAL)):
        log = _two_compasses([])
        log = make_flight_log(
            {
                "MAG": log.get("MAG"),
                "XKFS": build_series(0.0, 10.0, C=[0] * 50, MI=[0] * 40 + [selected] * 10),
            }
        )
        f = [x for x in CompassCheck().run(log) if "compass 2" in x.title]
        assert [x.severity for x in f] == [severity]
        assert (f[0].evidence.time_start_s is None) == (selected == 0)  # a backup does not lead the report


def test_before_xkfs_the_ekf_record_names_the_compass_in_use():
    for ekf_type, severity in ((2.0, Severity.INFO), (3.0, Severity.CRITICAL)):
        ekf2 = build_series(0.0, 10.0, C=[0] * 50, MI=[0] * 50)
        ekf3 = build_series(0.0, 10.0, C=[0] * 50, MI=[1] * 50)  # both ran, one steered
        log = make_flight_log(
            {"MAG": _two_compasses([]).get("MAG"), "NKF2": ekf2, "XKF2": ekf3},
            params={"AHRS_EKF_TYPE": ekf_type},
        )
        f = [x for x in CompassCheck().run(log) if "compass 2" in x.title]
        assert [x.severity for x in f] == [severity]


def test_the_motor_current_is_also_read_from_the_older_battery_record():
    from ardupilot_mcp.checks.compass import _motor_load

    log = make_flight_log({"CURR": build_series(0.0, 10.0, Curr=[1.0] * 25 + [40.0] * 25)})
    load = _motor_load(log)
    assert load is not None and load[:2] == ("CURR.Curr", "A")


def _leaning_flight(error_deg=0.0, wind=0.0, seconds=60, kind="copter", turn=0.0, delay=0.1):
    """Leans north and east in turn; ATT.Yaw reads ``error_deg`` less than the craft's heading of 70 deg."""
    n, dt = seconds * 25, 0.04
    t = np.arange(n) * dt
    pitch, roll = 8.0 * np.sin(t * 0.9), 8.0 * np.sin(t * 0.6 + 1.0)
    push = (
        9.80665
        * (-np.tan(np.radians(pitch)) + 1j * np.tan(np.radians(roll)))
        * np.exp(1j * np.radians(70.0 + turn * t))
    )
    v = np.zeros(n, complex)
    for i in range(1, n):
        v[i] = v[i - 1] + (push[i - 1] - 0.3 * (v[i - 1] - wind)) * dt
    late = np.interp(t[::5] - delay, t, v)
    msgs = {
        "ATT": build_series(
            0.0, 25.0, Roll=list(roll), Pitch=list(pitch), Yaw=list((70.0 - error_deg + turn * t) % 360)
        ),
        "GPS": build_series(
            0.0,
            5.0,
            Status=[3] * len(late),
            Spd=list(np.abs(late)),
            GCrs=list(np.degrees(np.angle(late)) % 360),
        ),
        "MAG": build_series(0.0, 10.0, MagX=[200.0] * 50, MagY=[0.0] * 50, MagZ=[400.0] * 50),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [20.0] * (seconds * 10 - 10)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    log = make_flight_log(msgs, vehicle_kind=kind)
    return [f for f in CompassCheck().run(log) if f.title.startswith("Heading is")]


def test_a_craft_that_moves_beside_its_lean_has_a_wrong_heading():
    (f,) = _leaning_flight(
        error_deg=50.0, wind=4.0
    )  # forum logs 124767_0, 116663_1, 119470_0, 139371_0, 88482_0
    assert f.severity == Severity.WARN and abs(f.evidence.samples["heading_error_deg"] - 50) < 3
    assert "further clockwise" in f.explanation
    (f,) = _leaning_flight(error_deg=-50.0)
    assert "counter-clockwise" in f.explanation
    assert not _leaning_flight(
        wind=8.0
    )  # a wind pushes it sideways too, but it does not turn the acceleration
    assert not _leaning_flight(error_deg=20.0)
    assert not _leaning_flight(
        turn=250.0, delay=0.3
    )  # in a fast turn the GPS delay looks like a wrong heading
    assert not _leaning_flight(error_deg=50.0, seconds=15)
    assert not _leaning_flight(error_deg=50.0, kind="plane")


def test_a_compass_switched_off_beside_one_in_use_says_so_in_its_title():
    # Forum log 145667_1: "212% of the measured field" on a compass with COMPASS_USE2 0 led the report.
    log = _two_compasses([])
    assert [f for f in CompassCheck().run(log) if "compass 2" in f.title]
    log.params["COMPASS_USE2"] = 0.0
    (f,) = [f for f in CompassCheck().run(log) if "compass 2" in f.title]
    assert f.title.endswith("(compass 2, switched off)") and f.severity == Severity.INFO
    assert f.evidence.time_start_s is None
