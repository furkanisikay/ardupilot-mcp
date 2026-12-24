# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the setup steps forum helpers most often find skipped (param_audit check)."""

from __future__ import annotations

import math

import numpy as np

from ardupilot_mcp.checks import setup_steps as steps
from ardupilot_mcp.checks.setup_steps import setup_steps
from ardupilot_mcp.flight_log import ImuBatch
from ardupilot_mcp.model import Severity
from ardupilot_mcp.notch import NoisePeak
from tests.helpers import build_series, make_flight_log

N = 600  # 60 s at 10 Hz


def _log(params, *, swing=0.0, throttle=0.2, rpm=None, tone=None, kind="copter"):
    messages = {
        "EV": [{"TimeUS": 1_000_000, "Id": 10}, {"TimeUS": 59_000_000, "Id": 11}],
        "BARO": build_series(0.0, 10.0, Alt=[0.0] * 30 + [10.0] * (N - 60) + [0.0] * 30),
        "CTUN": build_series(0.0, 10.0, ThO=[0.0] * 30 + [throttle] * (N - 60) + [0.0] * 30, CRt=[0.0] * N),
        "RATE": build_series(0.0, 10.0, ROut=[swing * (-1) ** i for i in range(N)], POut=[0.0] * N),
    }
    if rpm is not None:
        messages["ESC"] = build_series(0.0, 10.0, RPM=[rpm] * N, Instance=[0] * N)
    if tone is not None:
        wave = [0.1 * math.sin(2 * math.pi * tone * i / 400) for i in range(60 * 400)]
        messages["IMU"] = build_series(0.0, 400.0, GyrX=wave, GyrY=wave, GyrZ=wave)
    return make_flight_log(messages, params=params, vehicle_kind=kind)


STILL = {
    "INS_HNTCH_ENABLE": 1,
    "INS_HNTCH_MODE": 1,
    "INS_HNTCH_REF": 0,
    "INS_HNTCH_FREQ": 80,
    "INS_HNTCH_BW": 40,
}


def test_a_notch_that_stands_still_because_its_reference_is_zero():
    # Forum 127602_0 ("unreferenced notch"); 95268_0 flies well with one, so alone it is a note.
    (f,) = setup_steps(_log(STILL))
    assert (
        f.title == "Harmonic notch stands still at 80 Hz: INS_HNTCH_REF is 0" and f.severity == Severity.INFO
    )
    (f,) = setup_steps(_log(STILL, swing=0.2))  # an oscillation says nothing about where the noise is
    assert f.severity == Severity.INFO
    # 128529_0: ESC telemetry at 323 Hz. 161 Hz is inside the second harmonic, unless only the first is filtered.
    (f,) = setup_steps(_log(STILL, rpm=323 * 60))
    assert f.severity == Severity.WARN and f.evidence.samples["noise_hz"] == 323
    assert setup_steps(_log(STILL, rpm=161 * 60))[0].severity == Severity.INFO
    assert setup_steps(_log({**STILL, "INS_HNTCH_HMNCS": 1}, rpm=161 * 60))[0].severity == Severity.WARN


def test_a_standing_notch_beside_the_strongest_gyro_line(monkeypatch):
    # Forum 98578_1 (FREQ 80, line at 106 Hz) and 78506_1 (line at 76 Hz).
    for hz, severity in ((106.0, Severity.WARN), (76.0, Severity.INFO)):
        monkeypatch.setattr(steps, "from_batches", lambda log, hz=hz: NoisePeak(hz, "batch sampler"))
        (f,) = setup_steps(_log(STILL))
        assert f.severity == severity and ("106 Hz" in f.explanation) == (hz == 106.0)


def test_a_notch_that_moves_or_was_meant_to_stand_is_left_alone():
    assert setup_steps(_log({**STILL, "INS_HNTCH_REF": 0.2}, swing=0.2)) == []
    assert setup_steps(_log({**STILL, "INS_HNTCH_MODE": 0}, swing=0.2)) == []  # Fixed
    assert setup_steps(_log({**STILL, "INS_HNTCH_ENABLE": 0})) == []
    assert (
        setup_steps(_log({k.replace("HNTCH", "HNTC2"): v for k, v in STILL.items()})) == []
    )  # a converted INS_NOTCH_*
    assert setup_steps(_log(STILL, kind="heli")) == []  # the rotor speed is governed


def test_a_noise_line_without_a_notch():
    (f,) = setup_steps(_log({"INS_HNTCH_ENABLE": 0}, tone=90))
    assert (
        f.severity == Severity.INFO and f.title.startswith("Gyro noise line at 9") and "IMU" in f.explanation
    )
    assert setup_steps(_log({"INS_HNTCH_ENABLE": 0})) == []
    assert setup_steps(_log({"INS_HNTCH_ENABLE": 0, "INS_NOTCH_ENABLE": 1}, tone=90)) == []
    assert setup_steps(_log({}, tone=90)) == []  # the log does not say


def test_a_vertical_gain_far_above_the_hover_throttle():
    # Forum 143061_0: PSC_ACCZ_P 0.5 at a hover throttle of 0.17, rate outputs oscillating.
    (f,) = setup_steps(_log({"PSC_ACCZ_P": 0.5}, swing=0.2, throttle=0.17))
    assert f.severity == Severity.INFO and "2.9 times the hover throttle: PSC_ACCZ_P is 0.5" in f.title
    assert "Set PSC_ACCZ_P to 0.17 and PSC_ACCZ_I to 0.34" in f.recommendation
    (f,) = setup_steps(_log({"PSC_D_ACC_P": 0.05}, swing=0.2, throttle=0.17))  # 4.7 counts in tenths
    assert "Set PSC_D_ACC_P to 0.017 and PSC_D_ACC_I to 0.034" in f.recommendation
    assert setup_steps(_log({"PSC_ACCZ_P": 0.5}, throttle=0.17)) == []  # nothing oscillates
    assert setup_steps(_log({"PSC_ACCZ_P": 0.5}, swing=0.2, throttle=0.35)) == []
    assert (
        setup_steps(_log({"PSC_ACCZ_P": 0.5}, swing=0.2, throttle=0.08)) == []
    )  # the overpowered finding names it


TWO = {"COMPASS_DEV_ID": 11, "COMPASS_DEV_ID2": 22, "COMPASS_EXTERNAL": 0, "COMPASS_EXTERN2": 1}


def test_an_internal_compass_in_front_of_the_external_one():
    # Forum 98577_2 and 98578_0: the internal compass has the first place.
    (f,) = setup_steps(_log({**TWO, "COMPASS_PRIO1_ID": 11, "COMPASS_PRIO2_ID": 22}, kind="plane"))
    assert (
        f.severity == Severity.INFO
        and "(compass 1 before compass 2)" in f.title
        and "only the reserve" in f.explanation
    )
    (f,) = setup_steps(_log({**TWO, "COMPASS_PRIO1_ID": 22, "COMPASS_PRIO2_ID": 11, "COMPASS_USE": 0}))
    assert "switched off" in f.explanation
    assert setup_steps(_log({**TWO, "COMPASS_PRIO1_ID": 22, "COMPASS_PRIO2_ID": 11})) == []
    # COMPASS_USE goes with the place in the priority list: here the internal one is off.
    assert setup_steps(_log({**TWO, "COMPASS_PRIO1_ID": 11, "COMPASS_PRIO2_ID": 22, "COMPASS_USE": 0})) == []
    assert setup_steps(_log({"COMPASS_DEV_ID": 11, "COMPASS_EXTERNAL": 0, "COMPASS_PRIO1_ID": 11})) == []
    # Before 4.0 COMPASS_PRIMARY names the first.
    assert setup_steps(_log({**TWO, "COMPASS_PRIMARY": 1})) == []
    assert len(setup_steps(_log({**TWO, "COMPASS_PRIMARY": 0}))) == 1


def test_a_notch_that_follows_an_fft_that_is_switched_off():
    fft = {
        "INS_HNTCH_ENABLE": 1,
        "INS_HNTCH_MODE": 4,
        "INS_HNTCH_REF": 1,
        "INS_HNTCH_FREQ": 80,
        "FFT_ENABLE": 0,
    }
    for kind in ("copter", "plane"):  # 141896_0; 140907_0 and 144054_0
        (f,) = setup_steps(_log(fft, kind=kind))
        assert f.severity == Severity.INFO and "FFT that is switched off" in f.title
        assert setup_steps(_log({**fft, "FFT_ENABLE": 1}, kind=kind)) == []
        assert setup_steps(_log({**fft, "INS_HNTCH_MODE": 1}, kind=kind)) == []
    # 145407_0: with REF 0 the notch stands still whatever the mode, which one finding tells.
    (f,) = setup_steps(_log({**fft, "INS_HNTCH_REF": 0}))
    assert "stands still" in f.title


def test_a_batch_sampler_option_the_firmware_does_not_know():
    def run(options, firmware, mask=1):
        params = {"INS_LOG_BAT_MASK": mask, "INS_LOG_BAT_OPT": options}
        return setup_steps(make_flight_log(params=params, vehicle_kind="copter", firmware_version=firmware))

    (f,) = run(4, "ArduCopter V4.1.5")  # forum log 97071_0
    assert (
        f.severity == Severity.INFO
        and f.title.startswith("INS_LOG_BAT_OPT 4")
        and "4.1 ignores" in f.explanation
        and "two flights" in f.recommendation
    )
    assert run(4, "ArduCopter V3.6.12")[0].recommendation == "Update the firmware."
    assert run(4, "ArduCopter V4.3.0") == [] and run(4, None) == []
    assert run(2, "ArduCopter V4.1.5") == [] and run(4, "ArduCopter V4.1.5", mask=0) == []


def test_a_batch_log_from_before_the_filters_does_not_show_the_notch_at_work():
    def run(options, firmware="ArduCopter V4.3.0", post=False, enable=1):
        # Forum log 74340_0: the spectra before and after the notch was set up looked the same.
        params = {
            "INS_LOG_BAT_MASK": 1,
            "INS_LOG_BAT_OPT": options,
            "INS_HNTCH_ENABLE": enable,
            "INS_HNTCH_MODE": 1,
        }
        log = make_flight_log(params=params, vehicle_kind="copter", firmware_version=firmware)
        zero = np.zeros(4)
        log.batches = [ImuBatch(1.0, "gyro", 0, post, 1000.0, zero, zero, zero)]
        return [f.recommendation for f in setup_steps(log) if f.title.startswith("The noise spectrum")]

    assert "INS_LOG_BAT_OPT to 4" in run(0)[0] and "INS_LOG_BAT_OPT to 2" in run(0, "ArduCopter V4.0.7")[0]
    assert run(2, post=True) == run(4) == run(0, enable=0) == run(0, "ArduCopter V3.6.12") == []
