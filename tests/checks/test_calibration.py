"""Tests for the sensor-calibration check."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks.calibration import (
    LARGE_OFFSET_MGAUSS,
    NOSE_FALLS_TITLE,
    NOSE_RISES_TITLE,
    ROLLS_AGAINST_TITLE,
    RUDDER_REVERSED_TITLE,
    SURFACE_TITLES,
    UNANSWERED_TITLE,
    CalibrationCheck,
)
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, interleave_instances, make_flight_log


def _run(params):
    return CalibrationCheck().run(make_flight_log({}, params=params))


def _titles(findings):
    return [f.title for f in findings]


# -- always runs / empty -------------------------------------------------------


def test_runs_even_with_no_params():
    # requires is empty -> never skipped, even with an otherwise empty log.
    result = CalibrationCheck().execute(make_flight_log({}))
    assert result.status == CheckStatus.RAN
    assert result.findings == []


def test_no_compass_params_no_findings():
    assert _run({}) == []


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("calibration") is not None


# -- compass: large offsets (WARN) ---------------------------------------------


def test_large_primary_offset_warns():
    # magnitude ~800 (480^2+480^2+480^2 = 691200 -> 831).
    findings = _run(
        {
            "COMPASS_OFS_X": 480.0,
            "COMPASS_OFS_Y": 480.0,
            "COMPASS_OFS_Z": 480.0,
            "COMPASS_USE": 1.0,
            "COMPASS_DEV_ID": 12345.0,
        }
    )
    warns = [f for f in findings if f.severity == Severity.WARN]
    assert warns, "expected a WARN for large offsets"
    f = warns[0]
    assert "Compass 1 offsets are large" in f.title
    assert f.evidence.samples["compass1_offset_mag"] > LARGE_OFFSET_MGAUSS


def test_offsets_the_firmware_arms_with_are_a_note():
    # Forum log 116994_0: 682 mGauss under COMPASS_OFFS_MAX 1800. Forum log 133248_0: 2923 mGauss is over it.
    def severity(ofs, limit):
        (f,) = _run(
            {"COMPASS_OFS_X": ofs, "COMPASS_OFS_Y": 0.0, "COMPASS_OFS_Z": 0.0, "COMPASS_OFFS_MAX": limit}
        )
        assert "offsets are large" in f.title
        return f.severity

    assert severity(682.0, 1800.0) == Severity.INFO
    assert severity(2923.0, 1800.0) == Severity.WARN
    assert severity(1092.0, 850.0) == Severity.WARN  # 88482_0
    assert severity(2500.0, 3000.0) == Severity.WARN  # a limit raised by hand


def test_very_large_offset_stays_warn():
    # magnitude > 900 -> still WARN (no separate critical band).
    findings = _run(
        {
            "COMPASS_OFS_X": 600.0,
            "COMPASS_OFS_Y": 600.0,
            "COMPASS_OFS_Z": 600.0,
            "COMPASS_USE": 1.0,
        }
    )
    sev = {f.title: f.severity for f in findings}
    assert any(s == Severity.WARN for s in sev.values())
    assert all(s != Severity.CRITICAL for s in sev.values())


def test_negative_compass_scale_factors_turn_the_field_round():
    # Forum logs 27480_0 (heading 158 deg wrong in flight) and 26675_0.
    ofs = {"COMPASS_OFS_X": 159.0, "COMPASS_OFS_Y": 172.0, "COMPASS_OFS_Z": -179.0}
    dia = {"COMPASS_DIA_X": -0.94, "COMPASS_DIA_Y": -1.17, "COMPASS_DIA_Z": -0.86}
    (f,) = _run({**ofs, **dia})
    assert f.severity == Severity.WARN and "COMPASS_DIA_X/Y/Z are negative" in f.title
    assert "-0.94/-1.17/-0.86" in f.explanation
    assert _run({**ofs, **dia, "COMPASS_USE": 0.0}) == []  # switched off
    assert _run({**ofs, **dia, "COMPASS_DIA_X": 0.94}) == []


def test_large_secondary_offset_warns():
    findings = _run(
        {
            "COMPASS_OFS2_X": 700.0,
            "COMPASS_OFS2_Y": 0.0,
            "COMPASS_OFS2_Z": 0.0,
            "COMPASS_USE2": 1.0,
            "COMPASS_DEV_ID2": 99.0,
        }
    )
    titles = _titles(findings)
    assert any("Compass 2 offsets are large" in t for t in titles)


# -- compass: small offsets -> nothing -----------------------------------------


def test_small_offset_no_finding():
    # magnitude ~150 -> no finding.
    findings = _run(
        {
            "COMPASS_OFS_X": 86.6,
            "COMPASS_OFS_Y": 86.6,
            "COMPASS_OFS_Z": 86.6,
            "COMPASS_USE": 1.0,
            "COMPASS_DEV_ID": 12345.0,
        }
    )
    assert findings == []


# -- compass: enabled but never calibrated (zero offsets) -> WARN --------------


def test_primary_zero_offsets_enabled_warns():
    findings = _run(
        {
            "COMPASS_OFS_X": 0.0,
            "COMPASS_OFS_Y": 0.0,
            "COMPASS_OFS_Z": 0.0,
            "COMPASS_USE": 1.0,
            "COMPASS_DEV_ID": 12345.0,
        }
    )
    warns = [f for f in findings if f.severity == Severity.WARN]
    assert warns, "expected a WARN for an enabled-but-uncalibrated compass"
    assert "never calibrated" in warns[0].title


def test_primary_zero_offsets_without_devid_still_warns():
    # No DEV_ID logged -> we cannot tell the device is absent, so still flag.
    findings = _run(
        {
            "COMPASS_OFS_X": 0.0,
            "COMPASS_OFS_Y": 0.0,
            "COMPASS_OFS_Z": 0.0,
            "COMPASS_USE": 1.0,
        }
    )
    assert any("never calibrated" in t for t in _titles(findings))


def test_zero_offsets_but_use_zero_no_finding():
    # COMPASS_USE == 0 -> not enabled -> no "uncalibrated" finding.
    findings = _run(
        {
            "COMPASS_OFS_X": 0.0,
            "COMPASS_OFS_Y": 0.0,
            "COMPASS_OFS_Z": 0.0,
            "COMPASS_USE": 0.0,
            "COMPASS_DEV_ID": 12345.0,
        }
    )
    assert findings == []


@pytest.mark.parametrize("switch", ["COMPASS_ENABLE", "MAG_ENABLE"])  # MAG_ENABLE: Copter up to 3.6
def test_zero_offsets_but_compass_disabled_no_finding(switch):
    # COMPASS_ENABLE == 0 overrides USE -> not enabled.
    findings = _run(
        {
            "COMPASS_OFS_X": 0.0,
            "COMPASS_OFS_Y": 0.0,
            "COMPASS_OFS_Z": 0.0,
            "COMPASS_USE": 1.0,
            switch: 0.0,
            "COMPASS_DEV_ID": 12345.0,
        }
    )
    assert findings == []


def test_zero_offsets_absent_primary_device_no_finding():
    # DEV_ID == 0 -> no physical device -> defaulted offsets are not a problem.
    findings = _run(
        {
            "COMPASS_OFS_X": 0.0,
            "COMPASS_OFS_Y": 0.0,
            "COMPASS_OFS_Z": 0.0,
            "COMPASS_USE": 1.0,
            "COMPASS_DEV_ID": 0.0,
        }
    )
    assert findings == []


def test_secondary_zero_offsets_not_flagged():
    # A present-but-uncalibrated SECONDARY compass (very common) must NOT flag,
    # to avoid false positives like real-log hl05 compass 2.
    findings = _run(
        {
            "COMPASS_OFS_X": 100.0,
            "COMPASS_OFS_Y": 0.0,
            "COMPASS_OFS_Z": 0.0,
            "COMPASS_USE": 1.0,
            "COMPASS_DEV_ID": 12345.0,
            "COMPASS_OFS2_X": 0.0,
            "COMPASS_OFS2_Y": 0.0,
            "COMPASS_OFS2_Z": 0.0,
            "COMPASS_USE2": 1.0,
            "COMPASS_DEV_ID2": 67890.0,
        }
    )
    assert findings == []


# -- accelerometer (INFO) ------------------------------------------------------


def test_accel_factory_defaults_info():
    findings = _run(
        {
            "INS_ACCSCAL_X": 1.0,
            "INS_ACCSCAL_Y": 1.0,
            "INS_ACCSCAL_Z": 1.0,
            "INS_ACCOFFS_X": 0.0,
            "INS_ACCOFFS_Y": 0.0,
            "INS_ACCOFFS_Z": 0.0,
        }
    )
    infos = [f for f in findings if f.severity == Severity.INFO]
    assert infos, "expected an INFO for an uncalibrated accelerometer"
    assert "Accelerometer appears uncalibrated" in infos[0].title


def test_accel_calibrated_no_finding():
    findings = _run(
        {
            "INS_ACCSCAL_X": 1.006,
            "INS_ACCSCAL_Y": 0.996,
            "INS_ACCSCAL_Z": 0.994,
            "INS_ACCOFFS_X": -0.02,
            "INS_ACCOFFS_Y": -0.21,
            "INS_ACCOFFS_Z": 0.25,
        }
    )
    assert findings == []


def test_accel_partial_params_no_finding():
    # Missing one offset param -> cannot evaluate -> nothing.
    findings = _run(
        {
            "INS_ACCSCAL_X": 1.0,
            "INS_ACCSCAL_Y": 1.0,
            "INS_ACCSCAL_Z": 1.0,
            "INS_ACCOFFS_X": 0.0,
            "INS_ACCOFFS_Y": 0.0,
        }
    )
    assert findings == []


def test_an_unused_compass_is_not_judged():
    findings = _run(
        {
            "COMPASS_USE": 1,
            "COMPASS_OFS_X": 10.0,
            "COMPASS_OFS_Y": 10.0,
            "COMPASS_OFS_Z": 10.0,
            "COMPASS_USE2": 0,
            "COMPASS_OFS2_X": 900.0,
            "COMPASS_OFS2_Y": 0.0,
            "COMPASS_OFS2_Z": 0.0,
        }
    )
    assert findings == []


def _sticks(roll, yaw, params, kind="copter"):
    from tests.helpers import build_series

    n = len(roll)
    rcin = build_series(0.0, 10.0, C1=roll, C2=[1500.0] * n, C3=[1300.0] * n, C4=yaw)
    return make_flight_log(
        {"RCIN": rcin, "EV": [{"TimeUS": 0, "Id": 10}]},
        params=params,
        vehicle_type="ArduCopter",
        vehicle_kind=kind,
    )


_TRIMS = {"RC1_TRIM": 1500.0, "RC2_TRIM": 1500.0, "RC4_TRIM": 1500.0}


def test_a_stick_resting_outside_its_trim_deadzone_is_a_warning():
    roll = [1470.0] * 80 + [1300.0] * 20  # rests 30 us below the trim, beyond RC1_DZ 20
    f = [x for x in CalibrationCheck().run(_sticks(roll, [1500.0] * 100, _TRIMS)) if "Stick" in x.title]
    assert [x.title for x in f] == ["Stick rests outside its trim deadzone (roll)"]
    assert f[0].severity == Severity.WARN
    assert f[0].evidence.samples["roll_rest_us"] == 1470.0
    assert f[0].evidence.samples["roll_rest_outside_share"] == 0.8


def test_a_pitch_stick_trimmed_on_the_transmitter_is_a_note_on_a_plane_or_helicopter():
    def severity(kind, **off):
        cols = {c: [off.get(c, 1500.0)] * 100 for c in ("C1", "C2", "C3", "C4")}
        log = make_flight_log(
            {"RCIN": build_series(0.0, 10.0, **cols), "EV": [{"TimeUS": 0, "Id": 10}]},
            params=_TRIMS,
            vehicle_kind=kind,
        )
        return [f.severity for f in CalibrationCheck().run(log) if "Stick rests" in f.title]

    assert severity("heli", C2=1440.0) == [Severity.INFO]  # 80211_0, a good flight
    assert severity("plane", C2=1400.0) == [Severity.INFO]  # 80380_0, another
    assert severity("copter", C2=1440.0) == [Severity.WARN]
    assert severity("heli", C4=1440.0) == [Severity.WARN]  # 46004_0: the tail turned by itself
    assert severity("plane", C1=1600.0, C2=1590.0) == [Severity.WARN]  # 70227_0 flew off its course


def test_a_resting_stick_that_autotune_takes_for_the_pilot():
    # 66109_0: yaw rests 42 us off its trim, and AutoTune says "pilot overrides active" every second.
    def title(yaw, said):
        log = make_flight_log(
            {
                "RCIN": build_series(
                    0.0, 10.0, C1=[1500.0] * 200, C2=[1500.0] * 200, C3=[1494.0] * 200, C4=yaw
                ),
                "EV": [{"TimeUS": 0, "Id": 10}],
                "MSG": [
                    {"TimeUS": int(t * 1e6), "Message": "AUTOTUNE: pilot overrides active"} for t in said
                ],
            },
            params=_TRIMS,
            vehicle_kind="copter",
        )
        return [f.title for f in CalibrationCheck().run(log) if "Stick rests" in f.title]

    plain = "Stick rests outside its trim deadzone (yaw)"
    assert title([1458.0] * 200, (5, 6, 7, 8)) == [plain + ": AutoTune takes it for the pilot's input"]
    assert title([1458.0] * 200, (5,)) == [plain]
    assert title([1458.0] * 100 + [1500.0] * 100, (12, 13, 14, 15)) == [plain]  # another input did it


def test_a_short_rest_off_the_trim_counts_from_two_percent():
    # The pilot flew around the centre most of the time; the released stick sat 112 us off the
    # trim for 3% of the samples (143210_0's roll stick: 4.6%).
    flown = [1450.0 + i for i in range(97)]  # each value seen once
    f = [
        x
        for x in CalibrationCheck().run(_sticks([1388.0] * 3 + flown, [1500.0] * 100, _TRIMS))
        if "Stick" in x.title
    ]
    assert f and f[0].evidence.samples["roll_rest_outside_share"] == 0.03
    once = [1388.0] + flown + [1600.0, 1601.0]  # a single sample is not a rest
    assert not [
        x for x in CalibrationCheck().run(_sticks(once, [1500.0] * 100, _TRIMS)) if "Stick" in x.title
    ]


def test_a_stick_resting_inside_its_deadzone_is_clean():
    roll = [1485.0] * 100  # 15 us off, inside RC1_DZ 20
    assert not [
        x for x in CalibrationCheck().run(_sticks(roll, [1500.0] * 100, _TRIMS)) if "Stick" in x.title
    ]


def test_a_rest_on_the_trim_is_clean_whatever_the_deadzone():
    roll = [1490.0] * 60 + [1491.0] * 20 + [1489.0] * 20  # 94127_0: RC1_TRIM 1490, RC1_DZ 0
    params = {**_TRIMS, "RC1_TRIM": 1490.0, "RC1_DZ": 0.0}
    assert not [
        x for x in CalibrationCheck().run(_sticks(roll, [1500.0] * 100, params)) if "Stick" in x.title
    ]


def test_a_yaw_stick_at_the_edge_of_its_deadzone_counts():
    # 145232_0: RC4 rests at 1510, 19 us off its trim with RC4_DZ 20, and a quarter of the samples read 1508.
    # The expert named it: in Auto any yaw input takes the heading over. The same rest on roll does nothing.
    stick, params = (
        [1510.0] * 75 + [1508.0] * 25,
        {"RC1_TRIM": 1529.0, "RC2_TRIM": 1500.0, "RC4_TRIM": 1529.0},
    )
    (f,) = [x for x in CalibrationCheck().run(_sticks(stick, stick, params)) if "Stick" in x.title]
    assert f.title.endswith("(yaw)") and "at the edge of the band" in f.explanation


def test_a_set_deadzone_param_is_used():
    roll = [1470.0] * 100
    params = {**_TRIMS, "RC1_DZ": 40.0}
    assert not [
        x for x in CalibrationCheck().run(_sticks(roll, [1500.0] * 100, params)) if "Stick" in x.title
    ]


def test_a_held_full_deflection_is_not_a_centre():
    roll = [1900.0] * 100  # 400 us from the trim: a held stick, not a centre
    assert not [
        x for x in CalibrationCheck().run(_sticks(roll, [1500.0] * 100, _TRIMS)) if "Stick" in x.title
    ]


def test_planes_are_not_judged_for_stick_centres():
    roll = [1470.0] * 100
    log = _sticks(roll, [1500.0] * 100, _TRIMS, kind="plane")
    assert not [x for x in CalibrationCheck().run(log) if "Stick" in x.title]


def _turning_plane(mirrored, right=0):
    # Forum log 33501: a plane whose attitude banked away from every GPS turn and pitched against
    # the flight path (AHRS_ORIENTATION not matching the board).
    import math

    from tests.helpers import build_series

    n = 300  # 60 s at 5 Hz, turning right at 10 deg/s, climbing and descending
    crs = [(i * 2.0) % 360 for i in range(n)]
    vz = [-3.0 * math.sin(i / 15.0) for i in range(n)]
    path = [math.degrees(math.atan2(-v, 20.0)) for v in vz]
    sign = -1.0 if mirrored else 1.0
    gps = build_series(0.0, 5.0, Status=[3] * n, Spd=[20.0] * n, GCrs=crs, VZ=vz)
    att = build_series(
        0.0, 5.0, Roll=[30.0] * right + [sign * 30.0] * (n - right), Pitch=[sign * p for p in path]
    )
    stat = build_series(0.0, 5.0, isFlying=[1] * n)
    log = make_flight_log(
        {"GPS": gps, "ATT": att, "STAT": stat, "EV": [{"TimeUS": 0, "Id": 10}]},
        params={"AHRS_ORIENTATION": 4},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )
    return [f for f in CalibrationCheck().run(log) if "mirrored" in f.title]


def test_a_plane_attitude_mirrored_against_gps_turns_is_critical():
    (f,) = _turning_plane(mirrored=True)
    assert f.severity == Severity.CRITICAL
    assert f.evidence.samples["bank_against_turn_share"] == 1.0
    assert f.evidence.samples["pitch_path_correlation"] < -0.9
    assert "AHRS_ORIENTATION 4" in f.explanation
    assert _turning_plane(mirrored=False) == []
    # Some turns the other way are left (a gust, the roll into a turn): 85% still says mirrored, 70% does not.
    assert len(_turning_plane(mirrored=True, right=45)) == 1
    assert _turning_plane(mirrored=True, right=90) == []


# -- compass orientation ---------------------------------------------------------


def _two_compasses(error_deg, use2=1.0, spread=0.0):
    """20 s disarmed then 40 s flying with tilt; compass 2 logs the field turned by -error_deg."""
    n, rng = 600, np.random.default_rng(1)
    t = np.arange(n) / 10.0
    roll = np.where(t > 20, 20 * np.sin(t), 0.0)
    pitch = np.where(t > 20, 15 * np.cos(0.7 * t), 0.0)
    r, p = np.radians(roll), np.radians(pitch)
    north, down = 220.0, 420.0  # level heading north
    x = north * np.cos(p) - down * np.sin(p)
    y = north * np.sin(p) * np.sin(r) + down * np.cos(p) * np.sin(r)
    z = north * np.sin(p) * np.cos(r) + down * np.cos(p) * np.cos(r)
    a = np.radians(-error_deg + spread * rng.standard_normal(n))
    streams = {
        0: build_series(0.0, 10.0, MagX=x, MagY=y, MagZ=z),
        1: build_series(
            0.0, 10.0, MagX=np.cos(a) * x - np.sin(a) * y, MagY=np.sin(a) * x + np.cos(a) * y, MagZ=z
        ),
    }
    msgs = {
        "MAG": interleave_instances("I", streams),
        "ATT": build_series(0.0, 10.0, Roll=roll, Pitch=pitch),
        "ARM": [{"TimeUS": 20_000_000, "ArmState": 1}],
        "EV": [{"TimeUS": 20_000_000, "Id": 10}],
    }
    return make_flight_log(msgs, params={"COMPASS_USE": 1.0, "COMPASS_USE2": use2}, vehicle_kind="copter")


def test_a_compass_mounted_270_degrees_off_is_named():
    # Forum log 135496_0: COMPASS_ORIENT2 0 on a compass mounted for Yaw 270.
    (f,) = [f for f in CalibrationCheck().run(_two_compasses(270)) if "orientation" in f.title]
    assert f.severity == Severity.CRITICAL
    assert f.title == "Compass orientation: compasses 1 and 2 point 90 deg apart"
    assert "Compass 2 is the one set wrong" in f.explanation and "a further 270 deg" in f.explanation


@pytest.mark.parametrize(
    "log",
    [
        _two_compasses(0),
        _two_compasses(45),  # inside the firmware's 60 deg limit
        _two_compasses(270, use2=0.0),  # switched off: the EKF never reads it
        _two_compasses(270, spread=30.0),  # not steady: interference or a moving craft
    ],
)
def test_compasses_that_agree_or_are_unused_or_unsteady_are_not_an_orientation_error(log):
    assert not [f for f in CalibrationCheck().run(log) if "orientation" in f.title]


# -- rudder direction --------------------------------------------------------------


def _plane_with_rudder(effect, *, seconds=100, function=21.0, adverse=0.0, own=60):
    """Yaw acceleration = effect x rudder demand + adverse x aileron demand - damping."""
    n, rng = seconds * 50, np.random.default_rng(2)
    smooth = np.ones(10) / 10
    ail = np.convolve(rng.standard_normal(n) * 60, smooth, "same")
    rudd = 0.5 * ail + np.convolve(rng.standard_normal(n) * own, smooth, "same")
    rate = np.zeros(n)
    for i in range(1, n):
        rate[i] = rate[i - 1] + 0.02 * (effect * rudd[i - 1] + adverse * ail[i - 1] - 2 * rate[i - 1])
    msgs = {
        "AETR": build_series(0.0, 50.0, Ail=ail, Elev=np.zeros(n), Rudd=rudd),
        "IMU": build_series(0.0, 50.0, GyrZ=rate),
        "GPS": build_series(0.0, 5.0, Spd=[15.0] * (seconds * 5), Status=[3] * (seconds * 5)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    return make_flight_log(msgs, params={"SERVO4_FUNCTION": function}, vehicle_kind="plane")


def test_a_rudder_that_yaws_the_plane_the_wrong_way_is_critical():
    # Forum log 107732_0: SERVO4_REVERSED set on a V-tail; 806 s of flight before the crash.
    (f,) = CalibrationCheck().run(_plane_with_rudder(-0.05))
    assert (f.title, f.severity) == (RUDDER_REVERSED_TITLE, Severity.CRITICAL)
    assert f.evidence.samples["rudder_yaw_correlation"] < -0.2


@pytest.mark.parametrize(
    "log",
    [
        _plane_with_rudder(0.05),
        _plane_with_rudder(-0.05, seconds=40),  # too little flight to judge
        _plane_with_rudder(-0.05, function=4.0),  # no rudder output
        _plane_with_rudder(0.0, adverse=-0.05),  # adverse yaw from the ailerons the rudder is mixed with
        # 107914_0: the rudder is KFF_RDDRMIX times the aileron and nothing else, so adverse yaw looks like it
        _plane_with_rudder(0.0, adverse=-0.05, own=0.01),
    ],
)
def test_a_working_or_absent_rudder_is_not_reversed(log):
    assert CalibrationCheck().run(log) == []


# -- aileron and elevator direction ------------------------------------------------


def _stabilised_plane(effect, *, kick=0.0, seconds=14):
    """A plane with ``effect`` deg/s2 of roll acceleration per full travel, on autopilot for its last 4 s.

    Before that the pilot flies it in MANUAL and steers the right way whatever the output's direction.
    """
    n, dt, rng = seconds * 50, 0.02, np.random.default_rng(3)
    roll, rate = np.zeros(n), np.zeros(n)
    ail = np.zeros(n)
    for i in range(1, n):
        side = 1 if i * dt > seconds - 4 else np.sign(effect)
        ail[i] = np.clip(-side * (0.03 * roll[i - 1] + 0.005 * rate[i - 1]), -1, 1)
        gust = rng.standard_normal() * 40 + (kick if i * dt > seconds - 1 else 0.0)
        rate[i] = rate[i - 1] + dt * (effect * ail[i - 1] - 3 * rate[i - 1] + gust)
        roll[i] = np.clip(roll[i - 1] + dt * rate[i], -170, 170)
    zero = np.zeros(n)
    msgs = {
        "AETR": build_series(0.0, 50.0, Ail=4500 * ail, Elev=zero, Rudd=zero),
        "IMU": build_series(0.0, 50.0, GyrX=np.radians(rate), GyrY=zero, GyrZ=zero),
        "ATT": build_series(0.0, 50.0, Roll=roll, DesRoll=zero, Pitch=zero, DesPitch=zero),
        "GPS": build_series(0.0, 5.0, Spd=[15.0] * (seconds * 5), Status=[3] * (seconds * 5)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    return [f.title for f in CalibrationCheck().run(make_flight_log(msgs, vehicle_kind="plane"))]


def test_reversed_ailerons_that_roll_the_plane_over_are_critical():
    # Forum log 34453_0 (elevator): lost within seconds of the first stabilised mode.
    assert _stabilised_plane(-300.0) == [SURFACE_TITLES["roll"]]


def test_a_plane_rolled_over_with_working_ailerons_is_not_reversed():
    # A stalled wing drops against full opposite aileron too.
    assert _stabilised_plane(300.0, kick=-1500.0) == []


def test_a_helicopter_that_climbs_on_less_collective_has_it_reversed():
    # Forum log 94127_0: 0.59 on the ground, 0.39 while it climbed.
    def titles(ground, climb, kind="heli", mode=0, pull=None):
        alt = [0.0] * 200 + [i * 0.2 for i in range(200)]  # 10 Hz: 20 s on the ground, then up at 2 m/s
        msgs = {
            "CTUN": build_series(0.0, 10.0, ThO=[ground] * 100 + [pull or ground] * 100 + [climb] * 200),
            "BARO": build_series(0.0, 10.0, Alt=alt),
            "MODE": [{"TimeUS": 0, "ModeNum": 0}, {"TimeUS": 20e6, "ModeNum": mode}],
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={"H_SW_COL_DIR": 1.0}, vehicle_kind=kind)
        return [(f.title, f.severity) for f in CalibrationCheck().run(log) if "Collective" in f.title]

    assert titles(0.59, 0.39) == [("Collective works backwards", Severity.CRITICAL)]
    assert titles(0.2, 0.6) == [] and titles(0.45, 0.4) == [] and titles(0.59, 0.39, "copter") == []
    # Forum log 68137_0: in Loiter CTUN.ThO is what the controller asks for, not what the landing floor leaves of it.
    assert titles(0.59, 0.0, mode=5) == []
    # Forum log 132302_0: the collective was pulled up for the lift-off, then lowered to climb on.
    assert titles(0.3, 0.6, pull=0.8) == []


# -- a nose that rises against the elevator ------------------------------------------


def _transition(rate_end, *, elevator=-4500, lift=0.0, quad=1):
    """A QuadPlane that flies level for 10 s, then pitches up for 1 s at 20 to ``rate_end`` deg/s."""
    n, k = 600, 50
    rate = np.concatenate([np.zeros(500), np.linspace(20, rate_end, k), np.zeros(n - 500 - k)])
    elev = np.where(rate > 0, elevator, 0)
    zero = np.zeros(n)
    msgs = {
        "AETR": build_series(0.0, 50.0, Ail=zero, Elev=elev, Rudd=zero),
        "IMU": build_series(0.0, 50.0, GyrX=zero, GyrY=np.radians(rate), GyrZ=zero),
        "ATT": build_series(0.0, 50.0, Roll=zero, DesRoll=zero, Pitch=np.cumsum(rate) / 50, DesPitch=zero),
        "QTUN": build_series(0.0, 50.0, ThO=[0.4] * 480 + [lift] * (n - 480)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    log = make_flight_log(msgs, params={"Q_ENABLE": quad}, vehicle_kind="plane")
    return [f for f in CalibrationCheck().run(log) if f.title == NOSE_RISES_TITLE]


def test_a_nose_that_rises_faster_against_full_down_elevator_is_critical():
    [f] = _transition(120)  # forum logs 65883_0 and 31535_1
    assert f.severity == Severity.CRITICAL
    assert f.evidence.samples["nose_rate_end_dps"] > f.evidence.samples["nose_rate_start_dps"] + 20


def test_a_nose_the_elevator_slows_or_the_lift_motors_move_is_not_a_reversed_elevator():
    assert _transition(22) == []  # the rate does not grow
    assert _transition(120, elevator=4500) == []  # the elevator asks for it
    assert _transition(120, lift=0.6) == []  # the lift motors run: a failed motor does this (100406_0)


def test_a_plane_without_lift_motors_can_be_tail_heavy_too():
    [f] = _transition(
        120, quad=0
    )  # 89643_0: centre of gravity too far back, the elevator held down for minutes
    assert "QTUN" not in f.evidence.message_types and "QHOVER" not in (f.recommendation or "")
    assert "hover" not in f.explanation
    assert _transition(22, quad=0) == [] and _transition(120, quad=0, elevator=4500) == []


# -- a nose that falls against the elevator ------------------------------------------


def _dive(
    *, elevator=4500, speed=30.0, rate=-20.0, demand=10.0, lift=None, wind=-1.0, mode=5, vmin=12.0, load=1.0
):
    """A plane that flies level for 10 s, then drops its nose for 1.5 s at ``rate`` deg/s with the elevator up."""
    n, k = 600, 75
    q = np.concatenate([np.zeros(500), np.full(k, rate), np.zeros(n - 500 - k)])
    zero = np.zeros(n)
    msgs = {
        "AETR": build_series(0.0, 50.0, Ail=zero, Elev=np.where(q != 0, elevator, 0), Rudd=zero),
        "IMU": build_series(0.0, 50.0, GyrX=zero, GyrY=np.radians(q), GyrZ=zero, AccZ=zero - 9.8 * load),
        "ATT": build_series(
            0.0, 50.0, Roll=zero, DesRoll=zero, Pitch=np.cumsum(q) / 50, DesPitch=zero + demand
        ),
        "GPS": build_series(0.0, 50.0, Spd=[speed] * n, GCrs=zero),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
    }
    if wind is not None:
        msgs["XKF2"] = build_series(0.0, 50.0, VWN=[wind] * n, VWE=zero)
    if lift is not None:
        msgs["QTUN"] = build_series(0.0, 50.0, ThO=[lift] * n)
    log = make_flight_log(msgs, params={"AIRSPEED_MIN": vmin}, vehicle_kind="plane")
    return [f for f in CalibrationCheck().run(log) if f.title == NOSE_FALLS_TITLE]


def test_a_nose_that_falls_against_the_elevator_far_above_the_stall_is_critical():
    [f] = _dive()  # 120353_0: 31 m/s, the elevator fully up, -19 to -57 deg
    assert f.severity == Severity.CRITICAL and "far too fast for a stall" in f.explanation
    assert len(_dive(speed=18.5)) == 1  # 103447_1: 1.6 times the least airspeed, a loose servo plug
    [f] = _dive(wind=None)
    assert f.severity == Severity.WARN and "tailwind" in f.explanation


def test_a_stall_speed_that_is_a_guess_or_a_hard_pull_leaves_the_stall_open():
    [f] = _dive(vmin=9.0, speed=15.0)  # the firmware's own AIRSPEED_MIN
    assert f.severity == Severity.WARN and "not one measured on this plane" in f.explanation
    [f] = _dive(vmin=9.0)  # 91481_0, 120353_0: more than three times as fast all the same
    assert f.severity == Severity.CRITICAL
    [f] = _dive(speed=19.0, load=3.5)
    assert f.severity == Severity.WARN and "may have stalled in the pull-up" in f.explanation


def test_a_stall_or_a_nose_that_was_told_to_drop_is_no_elevator_fault():
    assert _dive(speed=15.0) == []  # 106039_0, 73868_0: at the edge of the stall
    assert _dive(elevator=-4500) == []  # the elevator asks for it
    assert _dive(demand=-40.0) == []  # so does the pitch target
    assert _dive(rate=-6.0) == []  # 135787_0: a few degrees in a gust
    assert _dive(lift=0.4) == [] and _dive(mode=0) == []


# -- ailerons the roll does not answer ------------------------------------------------


def _unanswered(
    rate,
    *,
    aileron=1.0,
    speed=30.0,
    sensor=True,
    load=1.0,
    want=0.0,
    mode=5,
    seconds=4.0,
    scaler=1.0,
    lift=None,
    ground=None,
    wind=-1.0,
    vmin=12.0,
    then=0.0,
    bank=30.0,
):
    """Banked 30 deg for 10 s, then the ailerons go left at once and the bank changes at ``rate`` deg/s, ``then`` in the second half."""
    n, k = 750, round(seconds * 50)
    p = np.concatenate([np.zeros(500), np.full(k, rate), np.zeros(n - 500 - k)])
    p[500 + k // 2 : 500 + k] = then or rate
    held = np.concatenate([np.zeros(500), np.ones(k), np.zeros(n - 500 - k)])
    zero = np.zeros(n)
    roll = (bank + np.cumsum(p) / 50 + 180.0) % 360.0 - 180.0
    msgs = {
        "AETR": build_series(0.0, 50.0, Ail=-4500 * aileron * held, Elev=zero, Rudd=zero, SS=zero + scaler),
        "IMU": build_series(0.0, 50.0, GyrX=np.radians(p), GyrY=zero, GyrZ=zero, AccZ=zero - 9.8 * load),
        "ATT": build_series(0.0, 50.0, Roll=roll, DesRoll=np.where(held > 0, want, 30.0), Pitch=zero),
        "GPS": build_series(0.0, 50.0, Spd=[ground or speed] * n, GCrs=zero),
        "ARSP": build_series(0.0, 50.0, Airspeed=[speed] * n),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "MODE": [{"TimeUS": 0, "ModeNum": mode}],
    }
    if lift is not None:
        msgs["QTUN"] = build_series(0.0, 50.0, ThO=[lift] * n)
    if wind is not None:
        msgs["XKF2"] = build_series(0.0, 50.0, VWN=[wind] * n, VWE=zero)
    params = {"AIRSPEED_MIN": vmin, "ARSPD_TYPE": 1.0, "ARSPD_USE": float(sensor)}
    log = make_flight_log(msgs, params=params, vehicle_kind="plane")
    return [f for f in CalibrationCheck().run(log) if f.title == UNANSWERED_TITLE]


def test_a_roll_that_goes_on_against_held_ailerons_far_above_the_stall_is_critical():
    [f] = _unanswered(25.0)  # 33873_0a: 34 m/s, over on its back at a steady 25 deg/s
    assert f.severity == Severity.CRITICAL and "it had not stalled" in f.explanation
    assert "deg the other way" in f.explanation and f.evidence.samples["bank_start_deg"] == 30
    # Half the travel is all the scaler gives there.
    assert len(_unanswered(25.0, aileron=0.5, scaler=0.4)) == 1
    assert _unanswered(25.0, bank=150.0) == []  # 37840_0 lay on its back after the crash
    assert _unanswered(25.0, aileron=0.5) == []


def test_a_stall_is_named_where_the_speed_does_not_rule_it_out():
    for doubt in (
        {"speed": 13.0},
        {"load": 7.0},
        {"ground": 9.0},  # a blocked tube reads fast in a stall
        {"wind": None},  # no wind estimate: nothing backs the sensor
        {"vmin": 9.0, "speed": 20.0},  # the firmware's own AIRSPEED_MIN: this plane may stall far above it
        {"sensor": False, "wind": None},
    ):
        [f] = _unanswered(25.0, **doubt)
        assert f.severity == Severity.WARN and "a wing that stalled" in f.explanation
    assert "tailwind" in f.explanation
    [f] = _unanswered(25.0, sensor=False)  # an estimated wind rules it out, but is no ground for a CRITICAL
    assert f.severity == Severity.WARN and "it had not stalled" in f.explanation
    assert _unanswered(25.0, speed=10.0) == []  # below AIRSPEED_MIN


def test_a_bank_that_stays_where_it_is_is_a_warning_and_one_that_comes_back_is_none():
    [f] = _unanswered(-1.0)  # 20763_0: elevons hard over for 4 s, 2 deg/s
    assert f.severity == Severity.WARN and "rolled only 4 deg the way they ask" in f.explanation
    [f] = _unanswered(14.0, then=-14.0)  # 145765_0: turned over against them, then brought back
    assert "deg against them, to +58 deg" in f.explanation and "after all" not in f.explanation
    assert _unanswered(-15.0) == []
    assert _unanswered(-1.0, seconds=1.0) == []
    assert _unanswered(-1.0, want=25.0) == []  # it is where it was asked to be
    assert _unanswered(-1.0, mode=0) == [] and _unanswered(-1.0, lift=0.4) == []


# -- the airspeed sensor against GPS -------------------------------------------------


def _circles(
    factor: float | np.ndarray = 1.0, *, wind=(4.0, -3.0), seconds=240, turning=True, density=1.0, **params
):
    """A plane that circles at 18 m/s in a steady wind, with a sensor that reads ``factor`` times its speed."""
    n = seconds * 5
    yaw = np.arange(n) * (0.06 if turning else 0.0)
    north, east = 18 * np.cos(yaw) + wind[0], 18 * np.sin(yaw) + wind[1]
    zero = np.zeros(n)
    msgs = {
        "ARSP": build_series(0.0, 5.0, Airspeed=np.full(n, 18.0 * factor / density)),
        "CTUN": build_series(0.0, 5.0, E2T=np.full(n, density)),
        "GPS": build_series(
            0.0, 5.0, Spd=np.hypot(north, east), GCrs=np.degrees(np.arctan2(east, north)) % 360
        ),
        "ATT": build_series(0.0, 5.0, Roll=zero, DesRoll=zero, Pitch=zero, Yaw=np.degrees(yaw) % 360),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 1.0, isFlying=[1] * seconds, Armed=[1] * seconds),
    }
    log = make_flight_log(msgs, params={"ARSPD_RATIO": 2.0, **params}, vehicle_kind="plane")
    return [f for f in CalibrationCheck().run(log) if f.title.startswith("Airspeed sensor")]


def test_an_airspeed_sensor_off_by_a_constant_factor_is_a_warning():
    [f] = _circles(0.85)  # 120562_0
    assert f.severity == Severity.WARN and f.title == "Airspeed sensor 1 reads about 15% too low"
    assert (
        "asks for about 2.77" in (f.recommendation or "")
        and "not the airspeed the autopilot flew by" in f.explanation
    )
    [f] = _circles(1.25, ARSPD_USE=1.0)  # 139620_0
    assert f.title.endswith("25% too high") and "flew by this reading" in f.explanation


def test_an_airspeed_sensor_that_changes_in_flight_is_not_a_wrong_ratio():
    # Forum log 63860_0: the reading sank from 10 to 1.5 m/s in a steady cruise.
    half = np.arange(240 * 5) >= 120 * 5
    [f] = _circles(np.where(half, 0.6, 0.85))
    assert f.severity == Severity.WARN and f.title == "Airspeed sensor 1 changed its reading in flight"
    assert (f.recommendation or "").startswith("Leave ARSPD_RATIO alone")
    [f] = _circles(np.where(half, 0.84, 0.86))  # the scatter of a sensor that is off by one factor
    assert "reads about 15% too low" in f.title


def test_an_airspeed_ratio_outside_the_normal_range_sends_to_the_tube_first():
    # Forum log 101680_0: ratio 4.0, "a sure sign of an extremely bad airspeed setup".
    [f] = _circles(0.85, ARSPD_RATIO=4.0)
    assert f.recommendation.startswith("An ARSPD_RATIO is normally between 1.5 and 3")
    [f] = _circles(0.85, ARSPD_RATIO=1.4)  # 77959_1: the setting is off, the 1.94 asked for is not
    assert f.recommendation.startswith("Calibrate the sensor before relying on it")
    [f] = _circles(0.85)  # 2.0 now, 2.77 asked for
    assert f.recommendation.startswith("Calibrate the sensor before relying on it")


def test_wind_height_or_a_flight_one_way_say_nothing_about_the_airspeed_sensor():
    assert _circles(1.0, wind=(9.0, 6.0)) == []
    assert _circles(1.0, density=1.15) == []  # thin air: the indicated airspeed is lower by right
    assert _circles(0.95) == []
    assert _circles(0.8, turning=False) == []  # a headwind would look the same
    assert _circles(0.8, seconds=100) == []


def test_a_trim_at_the_end_of_the_stick_travel_is_a_warning():
    def found(kind="copter", stick=1500.0, **params):
        n = 100
        p = {f"RC{c}_{k}": v for c in (1, 2, 4) for k, v in (("MIN", 1000), ("TRIM", 1500), ("MAX", 2000))}
        msgs = {
            "RCIN": build_series(
                0.0, 10.0, C1=[1500.0] * n, C2=[stick] * n, C3=[1000.0] * n, C4=[1500.0] * n
            ),
            "ATT": build_series(0.0, 10.0, DesRoll=[0.0] * n, DesPitch=[-31.0] * n),
            "EV": [{"TimeUS": 0, "Id": 10}],
        }
        log = make_flight_log(msgs, params={**p, **params}, vehicle_kind=kind)
        return [f for f in CalibrationCheck().run(log) if f.title.startswith("Stick centre")]

    (f,) = found(RC2_TRIM=1000)  # forum log 116994_0
    assert f.title.endswith("(pitch)") and f.severity == Severity.WARN
    assert f.evidence.samples["pitch_rest_input"] == 0.5 and "-31 deg of pitch" in f.explanation
    assert len(found(RC2_TRIM=1990)) == 1
    assert found() == [] and found(RC2_TRIM=1040) == []
    assert found(RC2_TRIM=1000, stick=1005.0) == []  # the stick does rest there
    assert found(RC2_TRIM=1000, stick=0.0) == []  # no receiver
    assert (
        "the plane banks or pitches that way" in found(kind="plane", RC2_TRIM=1000)[0].explanation
    )  # 119353_0
    assert found(kind="rover", RC2_TRIM=1000) == []
    assert found(RC2_TRIM=1000, RC2_MIN=1000, RC2_MAX=1000) == []  # never calibrated: no range


def test_a_steady_elevator_in_level_flight_is_an_offset():
    def found(elev, pitch=2.0, seconds=60, qtun=None, kind="plane", sink=0.0):
        n = seconds * 10
        msgs = {
            "AETR": build_series(0.0, 10.0, Elev=[elev(i) for i in range(n)]),
            "ATT": build_series(0.0, 10.0, Roll=[0.0] * n, Pitch=[pitch] * n, DesPitch=[2.0] * n),
            "GPS": build_series(0.0, 5.0, Spd=[18.0] * (n // 2), Status=[3] * (n // 2), VZ=[sink] * (n // 2)),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "STAT": build_series(0.0, 1.0, isFlying=[1] * seconds, Armed=[1] * seconds),
        }
        if qtun is not None:
            msgs["QTUN"] = build_series(0.0, 10.0, ThO=[qtun] * n)
        log = make_flight_log(msgs, vehicle_kind=kind)
        return [f.title for f in CalibrationCheck().run(log) if "Elevator held" in f.title]

    assert found(lambda i: 2700.0) == ["Elevator held 60% up in level flight: pitch neutral is off"]
    assert found(lambda i: -2700.0) == ["Elevator held 60% down in level flight: pitch neutral is off"]
    assert len(found(lambda i: 2115.0)) == 1  # 47%, a milder case than forum log 135787_0
    assert found(lambda i: 1900.0) == [] and found(lambda i: 1500.0) == []
    assert found(lambda i: 2700.0 if i % 2 else 1900.0) == []  # working, not held
    assert found(lambda i: 2700.0, pitch=9.0) == []  # still off its pitch demand
    assert found(lambda i: 2700.0, seconds=20) == []
    assert found(lambda i: 2700.0, sink=1.5) == []  # a glide
    assert found(lambda i: 2700.0, qtun=0.4) == []  # the lift motors carry it
    assert found(lambda i: float("nan")) == []


# -- a roll that runs away against the ailerons ---------------------------------------


def _runaway(
    rate_end,
    *,
    aileron=4500,
    speed=15.0,
    scaler=None,
    bank=-20.0,
    lift=None,
    wind=-1.0,
    recovers=False,
    mode=None,
    after_s=2,
):
    """A plane that flies level for 10 s, then rolls left for 1 s at 20 to ``rate_end`` deg/s as the ailerons go right."""
    n, k = 600, 50
    rate = np.concatenate([np.zeros(500), -np.linspace(20, rate_end, k), np.zeros(n - 500 - k)])
    ail = np.concatenate([np.zeros(500), np.linspace(0.05, 1.0, k) * aileron, np.zeros(n - 500 - k)])
    zero = np.zeros(n)
    msgs = {
        "AETR": build_series(0.0, 50.0, Ail=ail, Elev=zero, Rudd=zero),
        "IMU": build_series(0.0, 50.0, GyrX=np.radians(rate), GyrY=zero, GyrZ=zero),
        "ATT": build_series(
            0.0, 50.0, Roll=np.where(rate < 0, bank, 0) + np.cumsum(rate) / 50, DesRoll=zero, Pitch=zero
        ),
        "GPS": build_series(0.0, 50.0, Spd=[speed] * n, GCrs=zero),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    if scaler is not None:
        for r in msgs["AETR"]:
            r["SS"] = scaler
    if recovers:
        for k, r in enumerate(msgs["ATT"][560:]):
            r["Roll"] = min(r["Roll"] + 4.0 * k, 0.0)
        tail = msgs["ATT"][-100:]
        msgs["ATT"] += [
            r | {"TimeUS": r["TimeUS"] + s * 1_000_000, "Roll": 0.0}
            for s in range(2, after_s + 1, 2)
            for r in tail
        ]
    if mode is not None:
        msgs["MODE"] = [{"TimeUS": 0, "ModeNum": 5}, {"TimeUS": 11_100_000, "ModeNum": mode}]
    if wind is not None:
        msgs["XKF2"] = build_series(0.0, 50.0, VWN=[wind] * n, VWE=zero)
    if lift is not None:
        msgs["QTUN"] = build_series(0.0, 50.0, ThO=[lift] * n)
    log = make_flight_log(
        msgs, params={"AIRSPEED_MIN": 12.0, "Q_ENABLE": float(lift is not None)}, vehicle_kind="plane"
    )
    return [f for f in CalibrationCheck().run(log) if f.title == ROLLS_AGAINST_TITLE]


def test_a_roll_that_grows_with_the_ailerons_held_against_it_is_critical():
    [f] = _runaway(110)  # forum logs 122289_0 (soft elevons, 0 to 98 deg/s) and 123223_0 (ailerons reversed)
    assert f.severity == Severity.CRITICAL and "AIRSPEED_MIN is 12 m/s" in f.explanation
    assert f.evidence.samples["roll_rate_end_dps"] > f.evidence.samples["roll_rate_start_dps"] + 20
    assert len(_runaway(110, lift=0.0)) == 1


def test_small_ailerons_at_speed_are_all_the_autopilot_may_give():
    [f] = _runaway(110, aileron=1500, speed=35.0, scaler=0.36)  # 122950_0: 30% of the travel at 37 m/s
    assert "2.8 times SCALING_SPEED by AETR.SS, the same travel gives 8 times the force" in f.explanation
    assert _runaway(110, aileron=1500, scaler=1.0) == []
    assert _runaway(110, aileron=1500) == []  # no scaler logged
    # 122289_0, 123223_0: at a scaler of 0.1 the first tenth is all they may give, before the roll has grown.
    assert len(_runaway(110, scaler=0.1)) == 1
    assert _runaway(22, aileron=1500, speed=35.0, scaler=0.36) == []


def test_a_roll_the_ailerons_slow_or_ask_for_or_a_slow_plane_is_no_runaway():
    assert _runaway(22) == []  # the rate does not grow
    assert _runaway(110, aileron=-4500) == []  # the ailerons ask for it
    assert _runaway(110, speed=10.0) == []  # below AIRSPEED_MIN the wing may have stalled
    assert _runaway(110, bank=30.0) == []  # it rolls back to level: a turn being ended (82892_0)
    assert _runaway(110, lift=0.4) == []  # the lift motors run


def test_a_roll_against_the_ailerons_that_is_over_in_seconds_or_only_fast_over_ground():
    # A wake turns the plane faster than full ailerons for a second; then they bring it back.
    assert _runaway(110, recovers=True) == []
    # In MANUAL and ACRO the target is the roll itself, so being on it says nothing about the ailerons.
    assert len(_runaway(110, recovers=True, mode=0)) == len(_runaway(110, recovers=True, mode=4)) == 1
    # Reversed ailerons do not fly on for long, but in MANUAL a stick reversed as well flies them home.
    assert _runaway(110, recovers=True, mode=4, after_s=30) == []
    assert len(_runaway(110, recovers=True, mode=0, after_s=30)) == 1
    [f] = _runaway(110, wind=None)
    assert f.severity == Severity.WARN and "with a tailwind the wing may simply have stalled" in f.explanation


def test_a_plane_whose_sticks_rest_well_off_their_trims():
    def found(rest, params=()):
        ends = {f"RC{ch}_{end}": v for ch in (1, 2, 4) for end, v in (("MIN", 982.0), ("MAX", 2006.0))}
        log = _sticks([rest] * 80 + [1300.0] * 20, [1500.0] * 100, _TRIMS | ends | dict(params), kind="plane")
        return [f for f in CalibrationCheck().run(log) if f.title.startswith("Stick rests")]

    (f,) = found(1622.0)  # 70227_0: a fifth of the full input, with the default deadzone of 30
    assert f.severity == Severity.WARN and "FBWA" in f.explanation and "RC1_DZ 30" in f.explanation
    assert not found(1537.0)  # 100406_0: outside the deadzone, but worth 2 % of the input
    assert not found(1537.0, {"RC1_DZ": 5.0})
    assert not found(1700.0)  # a held stick


def test_a_helicopter_that_hovers_off_its_target_angle():
    def found(offset=-5.0, sway=0.0, speed=0.5, height=5.0, seconds=60, kind="heli", axis="Pitch", **params):
        n = seconds * 10
        angles = {k: [0.0] * n for k in ("DesRoll", "Roll", "DesPitch", "Pitch")}
        angles[axis] = [-offset + (sway if i // 10 % 2 else -sway) for i in range(n)]
        log = make_flight_log(
            {
                "ATT": build_series(0.0, 10.0, **angles),
                "GPS": build_series(0.0, 5.0, Spd=[speed] * (n // 2), Status=[3] * (n // 2)),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [height] * (n - 10)),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            params={"ATC_RAT_PIT_ILMI": 0.05} | params,
            vehicle_kind=kind,
        )
        return [f for f in CalibrationCheck().run(log) if f.title.startswith("Constant ")]

    (f,) = found()  # forum log 100626_0: the swashplate was out of level
    assert f.severity == Severity.WARN and f.title == "Constant pitch offset in hover (5 deg off the target)"
    assert "nose higher" in f.explanation and "ATC_RAT_PIT_ILMI (0.05 here)" in f.explanation
    assert "further left" in found(offset=6.0, axis="Roll")[0].explanation
    assert "ATC_RAT_PIT_ILMI" not in found(H_OPTIONS=0.0)[0].explanation  # that integrator does not leak
    assert not found(offset=-3.0)
    assert not found(sway=9.0)  # it swings about the target
    assert not found(speed=8.0)  # forward flight
    assert not found(height=0.2) and not found(seconds=15)
    assert not found(kind="copter")
    # Forum log 81252_0: without any integrator it stands off its target in forward flight too.
    (f,) = found(offset=6.0, axis="Roll", speed=8.0, ATC_RAT_RLL_I=0.0, ATC_RAT_RLL_ILMI=0.0)
    assert f.title == "Constant roll offset in flight (6 deg off the target)"
    assert "ATC_RAT_RLL_I and ATC_RAT_RLL_ILMI both 0" in f.explanation
    assert not found(offset=6.0, axis="Roll", speed=8.0, ATC_RAT_RLL_I=0.1, ATC_RAT_RLL_ILMI=0.0)


# -- faults these rules must not make up ----------------------------------------------


def test_a_nose_lifted_by_hand_on_the_ground_is_no_reversed_elevator():
    def found(alt, mode=5):
        q = np.concatenate([np.zeros(500), np.linspace(20, 60, 45), np.linspace(60, 0, 55)])
        n, zero = q.size, np.zeros(q.size)
        elev = np.where((q > 0) & (np.arange(n) < 548), -4500, 0)
        msgs = {
            "AETR": build_series(0.0, 50.0, Ail=zero, Elev=elev, Rudd=zero),
            "IMU": build_series(0.0, 50.0, GyrX=zero, GyrY=np.radians(q), GyrZ=zero),
            "ATT": build_series(0.0, 50.0, Roll=zero, DesRoll=zero, Pitch=np.cumsum(q) / 50, DesPitch=zero),
            "BARO": build_series(
                0.0, 10.0, Alt=[0.0] * 10 + [alt + 0.1 * (i % 2) for i in range(n // 5 - 10)]
            ),
            "GPS": build_series(0.0, 5.0, Spd=[0.1 if alt < 1 else 15.0] * (n // 10)),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": 0, "ModeNum": mode}],
        }
        log = make_flight_log(msgs, vehicle_kind="plane")
        return [f for f in CalibrationCheck().run(log) if f.title == NOSE_RISES_TITLE]

    assert found(0.0) == []  # the ground test the finding itself asks for
    (f,) = found(50.0, mode=0)
    assert "autopilot held" not in f.explanation  # in MANUAL the pilot holds it


def test_an_airspeed_tube_that_reads_fast_does_not_turn_a_stall_into_an_elevator_fault():
    def found(ground, wind=-1.0):
        q = np.concatenate([np.zeros(500), np.full(75, -20.0), np.zeros(25)])
        n, zero = q.size, np.zeros(q.size)
        msgs = {
            "AETR": build_series(0.0, 50.0, Ail=zero, Elev=np.where(q != 0, 4500, 0), Rudd=zero),
            "IMU": build_series(0.0, 50.0, GyrX=zero, GyrY=np.radians(q), GyrZ=zero),
            "ATT": build_series(
                0.0, 50.0, Roll=zero, DesRoll=zero, Pitch=np.cumsum(q) / 50, DesPitch=zero + 10
            ),
            "GPS": build_series(0.0, 5.0, Spd=[ground] * (n // 10), GCrs=[0.0] * (n // 10)),
            "ARSP": build_series(0.0, 10.0, Airspeed=[30.0] * (n // 5)),
            "XKF2": build_series(0.0, 10.0, VWN=[wind] * (n // 5), VWE=[0.0] * (n // 5)),
            "EV": [{"TimeUS": 0, "Id": 10}],
            "MODE": [{"TimeUS": 0, "ModeNum": 5}],
        }
        params = {"AIRSPEED_MIN": 12.0, "ARSPD_TYPE": 1, "ARSPD_USE": 1}
        log = make_flight_log(msgs, params=params, vehicle_kind="plane")
        return [f.severity for f in CalibrationCheck().run(log) if f.title == NOSE_FALLS_TITLE]

    assert found(9.0) == []  # 10 m/s through the air: a stall
    assert found(29.0) == [Severity.CRITICAL]
    assert found(29.0, wind=0.0) == []  # no wind estimate: nothing backs the sensor


def _airspeed_log(factor, *, baro=None, second=None, **params):
    """Circles at 18 m/s without CTUN.E2T (before Plane 4.1); ``second`` is the factor of a second sensor."""
    n = 240 * 5
    yaw = np.arange(n) * 0.06
    north, east = 18 * np.cos(yaw) + 4, 18 * np.sin(yaw) - 3
    zero = np.zeros(n)
    arsp = build_series(0.0, 5.0, Airspeed=np.full(n, 18.0 * factor))
    if second is not None:
        other = build_series(0.0, 5.0, Airspeed=np.full(n, 18.0 * second))
        pairs = zip(arsp, other, strict=True)
        arsp = [{**r, "I": i, "Pri": params.get("ARSPD_PRIMARY", 0)} for p in pairs for i, r in enumerate(p)]
    msgs = {
        "ARSP": arsp,
        "GPS": build_series(
            0.0,
            5.0,
            Spd=np.hypot(north, east),
            GCrs=np.degrees(np.arctan2(east, north)) % 360,
            Status=zero + 3,
        ),
        "ATT": build_series(0.0, 5.0, Roll=zero, DesRoll=zero, Pitch=zero, Yaw=np.degrees(yaw) % 360),
        "EV": [{"TimeUS": 0, "Id": 10}],
        "STAT": build_series(0.0, 1.0, isFlying=[1] * 240, Armed=[1] * 240),
    }
    if baro:
        press, temp = baro
        msgs["BARO"] = build_series(0.0, 5.0, Alt=zero, Press=zero + press, GndTemp=zero + temp)
    log = make_flight_log(msgs, params={"ARSPD_RATIO": 2.0, **params}, vehicle_kind="plane")
    return [f for f in CalibrationCheck().run(log) if f.title.startswith("Airspeed sensor")]


def test_thin_air_is_taken_from_the_barometer_when_the_log_has_no_density_ratio():
    # 75000 Pa and 25 deg C: true airspeed is 1.183 times the indicated one.
    assert _airspeed_log(1 / 1.183, baro=(75000.0, 25.0)) == []
    assert _airspeed_log(1 / 1.183) == []  # neither ratio nor barometer: nothing to judge by
    (f,) = _airspeed_log(0.8, baro=(101325.0, 15.0))
    assert f.title == "Airspeed sensor 1 reads about 20% too low"


def test_only_the_primary_airspeed_sensor_in_use_was_flown_by():
    sea = (101325.0, 15.0)
    both = {"ARSPD_USE": 1, "ARSPD2_USE": 1}
    (f,) = _airspeed_log(1.0, second=0.8, baro=sea, **both)
    assert f.title.startswith("Airspeed sensor 2") and "flew by this reading" not in f.explanation
    (f,) = _airspeed_log(1.0, second=0.8, baro=sea, ARSPD_PRIMARY=1, **both)
    assert "flew by this reading" in f.explanation
    (f,) = _airspeed_log(0.8, baro=sea, ARSPD_USE=2)  # only used at zero throttle
    assert "flew by this reading" not in f.explanation


def test_a_helicopter_without_a_speed_is_not_known_to_hover():
    n = 600
    zero = np.zeros(n)
    msgs = {
        "ATT": build_series(0.0, 10.0, DesRoll=zero, Roll=zero, DesPitch=zero - 15, Pitch=zero - 10),
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [10.0] * (n - 10)),
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    log = make_flight_log(msgs, vehicle_kind="heli")
    assert not [f for f in CalibrationCheck().run(log) if f.title.startswith("Constant ")]


def _accel_offsets(armed=True, **offsets):
    params = {f"INS_ACC{n}OFFS_{a}": 0.2 for n in ("", "2") for a in "XYZ"}
    params |= {f"INS_ACC{n}SCAL_{a}": 1.0 for n in ("", "2") for a in "XYZ"}
    arm = {"ARM": [{"TimeUS": 1_000_000, "ArmState": 1}, {"TimeUS": 9_000_000, "ArmState": 0}]}
    log = make_flight_log(arm if armed else {}, params=params | offsets, vehicle_kind="copter")
    return [f for f in CalibrationCheck().run(log) if "hides" in f.title]


def test_accelerometer_calibration_that_hides_a_turned_board():
    # 83493_0: AHRS_ORIENTATION 0 on a board mounted upside down, INS_ACCOFFS_Z 19.5
    turned = {"INS_ACCOFFS_Z": 19.5, "INS_ACC2OFFS_Z": 19.7}
    [f] = _accel_offsets(**turned)
    assert f.severity is Severity.CRITICAL and "AHRS_ORIENTATION 0" in f.title and "2.0 g" in f.title
    assert f.evidence.samples["turned_deg"] > 160
    assert _accel_offsets(armed=False, **turned)[0].severity is Severity.WARN
    assert "wrong sign" in f.explanation
    # an axis mounted 90 deg off leaves 1 g on two axes
    [f] = _accel_offsets(INS_ACCOFFS_X=9.8, INS_ACCOFFS_Z=9.8, INS_ACC2OFFS_X=9.8, INS_ACC2OFFS_Z=9.8)
    assert "wrong sign" not in f.explanation and "turned by that angle" in f.explanation
    # 83493_0 has zeros for sensors the board lacks; the simple calibration writes every sensor the board has
    none = {f"INS_ACC2OFFS_{a}": 0.0 for a in "XYZ"}
    assert _accel_offsets(INS_ACCOFFS_Z=19.5, **none)
    assert _accel_offsets(INS_ACCOFFS_Z=19.5, INS_ACC2_ID=2753028, **none) == []


def test_an_accelerometer_that_is_not_used_does_not_count():
    # 102986_0: the first sensor lies turned and INS_USE is 0
    assert _accel_offsets(INS_ACCOFFS_Z=21.2, INS_USE=0) == _accel_offsets(INS_ACCOFFS_Z=21.2) == []
    assert _accel_offsets(INS_ACCOFFS_Z=21.2, INS_USE2=0)


def test_large_but_real_accelerometer_offsets_are_left_alone():
    assert _accel_offsets(INS_ACCOFFS_Z=-2.96) == []
