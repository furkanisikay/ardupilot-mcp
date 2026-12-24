"""Tests for the vibration check."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.vibration import VibrationCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, interleave_instances, make_flight_log


def _log(vibe_records):
    return make_flight_log({"VIBE": vibe_records})


def test_skipped_when_no_vibe():
    log = make_flight_log({})
    result = VibrationCheck().execute(log)
    assert result.status == CheckStatus.SKIPPED
    assert "VIBE" in (result.skipped_reason or "")


def test_clean_flight_no_findings():
    recs = build_series(
        0.0,
        10.0,
        VibeX=[8.0] * 50,
        VibeY=[7.0] * 50,
        VibeZ=[12.0] * 50,
        Clip0=[0] * 50,
        Clip1=[0] * 50,
        Clip2=[0] * 50,
    )
    findings = VibrationCheck().run(_log(recs))
    assert findings == []


def test_critical_high_vibration():
    recs = build_series(
        0.0,
        10.0,
        VibeX=[10.0] * 50,
        VibeY=[10.0] * 50,
        VibeZ=[70.0] * 50,
        Clip0=[0] * 50,
        Clip1=[0] * 50,
        Clip2=[0] * 50,
    )
    findings = VibrationCheck().run(_log(recs))
    crit = [f for f in findings if f.severity == Severity.CRITICAL and "VibeZ" in f.title]
    assert crit, "expected a critical VibeZ finding"
    assert crit[0].evidence.samples["max_VibeZ"] >= 60
    assert "loose arm" in crit[0].recommendation and "notch" not in crit[0].recommendation


def test_warn_sustained_moderate_vibration():
    # Half the flight above 30 but below 60 -> warning, not critical.
    vz = [40.0] * 30 + [10.0] * 20
    recs = build_series(
        0.0,
        10.0,
        VibeX=[5.0] * 50,
        VibeY=[5.0] * 50,
        VibeZ=vz,
        Clip0=[0] * 50,
        Clip1=[0] * 50,
        Clip2=[0] * 50,
    )
    findings = VibrationCheck().run(_log(recs))
    sev = {f.title: f.severity for f in findings}
    assert any(s == Severity.WARN for s in sev.values())
    assert not any(s == Severity.CRITICAL for s in sev.values())
    # The notch filters the gyros; VIBE measures the accelerometers (forum logs 142276, 141295).
    rec = next(f.recommendation for f in findings if f.severity == Severity.WARN)
    assert rec.startswith("Tighten the arms") and "notch filter does not lower this" in rec


def test_clipping_detected():
    # Clip0 rises steadily for 25 s -> a critical clipping finding.
    clip0 = list(range(0, 150, 3))  # 50 samples, ends at 147
    recs = build_series(
        0.0,
        2.0,
        VibeX=[10.0] * 50,
        VibeY=[10.0] * 50,
        VibeZ=[10.0] * 50,
        Clip0=clip0,
        Clip1=[0] * 50,
        Clip2=[0] * 50,
    )
    findings = VibrationCheck().run(_log(recs))
    clip = [f for f in findings if "clipping" in f.title.lower()]
    assert clip, "expected a clipping finding"
    assert clip[0].severity == Severity.CRITICAL
    assert clip[0].evidence.samples["total_clips"] > 100


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("vibration") is not None


# ---- modern (4.x) layout: one VIBE stream per IMU with a single Clip counter ----


def _modern(imu0: dict, imu1: dict, n: int = 50, rate_hz: float = 10.0) -> list[dict]:
    base = {"VibeX": [5.0] * n, "VibeY": [5.0] * n, "VibeZ": [8.0] * n, "Clip": [0] * n}
    return interleave_instances(
        "IMU",
        {
            0: build_series(0.0, rate_hz, **{**base, **imu0}),
            1: build_series(0.0, rate_hz, **{**base, **imu1}),
        },
    )


def test_modern_clip_counter_detected_per_imu():
    recs = _modern({"Clip": list(range(0, 250, 5))}, {}, rate_hz=2.0)  # rising for 25 s
    findings = VibrationCheck().run(_log(recs))
    clip = [f for f in findings if "clipping" in f.title.lower()]
    assert len(clip) == 1
    assert clip[0].title == "Accelerometer clipping (IMU0)"
    assert clip[0].severity == Severity.CRITICAL
    assert clip[0].evidence.samples["total_clips"] == 245


def test_modern_clip_counter_reset_is_not_negative():
    # A reboot resets the counter: 0..40 then 0..10 -> 50 clips, not -30.
    counts = list(range(0, 41, 2)) + list(range(0, 11)) + [10] * 18
    recs = _modern({"Clip": counts}, {})
    clip = [f for f in VibrationCheck().run(_log(recs)) if "clipping" in f.title.lower()]
    assert clip[0].evidence.samples["total_clips"] == 50
    # Fewer than ~100 clips is "likely ok" per the wiki (e.g. a hard landing).
    assert clip[0].severity == Severity.INFO
    assert "clip_episodes" not in clip[0].evidence.samples  # 76576_0: 6 clips read as an episode of 9.6 s


def test_modern_vibration_secondary_imu_is_demoted():
    # A noisy *secondary* IMU (e.g. the Cube's deliberately unisolated IMU3) alone
    # must not produce a CRITICAL; it is reported one level lower and labelled.
    recs = _modern({}, {"VibeZ": [70.0] * 50})
    findings = [f for f in VibrationCheck().run(_log(recs)) if f.title.startswith("Elevated VibeZ")]
    assert len(findings) == 1
    assert findings[0].title == "Elevated VibeZ vibration (IMU1)"
    assert findings[0].severity == Severity.WARN
    assert findings[0].evidence.samples["imu"] == 1


def test_modern_vibration_primary_imu_decides_severity():
    recs = _modern({"VibeZ": [70.0] * 50}, {})
    findings = [f for f in VibrationCheck().run(_log(recs)) if f.title.startswith("Elevated VibeZ")]
    assert [f.severity for f in findings] == [Severity.CRITICAL]
    assert findings[0].title == "Elevated VibeZ vibration (IMU0)"


def test_secondary_imu_clipping_is_demoted():
    recs = _modern({}, {"Clip": list(range(0, 250, 5))}, rate_hz=2.0)
    clip = [f for f in VibrationCheck().run(_log(recs)) if "clipping" in f.title.lower()]
    assert clip and clip[0].title == "Accelerometer clipping (IMU1)"
    assert clip[0].severity == Severity.WARN


def test_clipping_burst_is_a_warning_not_critical():
    # 245 clips within 5 s (one tumble or impact): an event, not a steady rise.
    recs = _modern({"Clip": list(range(0, 250, 5))}, {})
    clip = [f for f in VibrationCheck().run(_log(recs)) if "clipping" in f.title.lower()]
    assert [f.severity for f in clip] == [Severity.WARN]
    assert clip[0].evidence.samples["clip_episodes"] == 1
    assert "burst" in clip[0].explanation


def test_clipping_in_few_seconds_of_a_long_flight_is_a_warning_unless_it_is_dense():
    def run(seconds, n=800):  # 40 clips in each of these seconds, of a flight of 800 s
        steps = np.zeros(n)
        steps[list(seconds)] = 40
        log = make_flight_log(
            {
                "VIBE": build_series(
                    0.0,
                    1.0,
                    VibeX=[5.0] * n,
                    VibeY=[5.0] * n,
                    VibeZ=[8.0] * n,
                    Clip=list(np.cumsum(steps)),
                    IMU=[0] * n,
                ),
                "EV": [{"timestamp": 0.0, "Id": 10}, {"timestamp": float(n - 1), "Id": 11}],
            }
        )
        return next(f for f in VibrationCheck().run(log) if "clipping" in f.title)

    thin = run([100, 300, 301, 500, 700])  # forum log 71140_1
    assert thin.severity == Severity.WARN
    assert "0.6% of the seconds in flight" in thin.explanation
    assert run(range(50, 750, 10)).severity == Severity.CRITICAL  # all flight long
    assert run(range(760, 775)).severity == Severity.CRITICAL  # a part came loose near the end


def test_clipping_in_three_separate_episodes_is_critical():
    # Three bursts 10 s apart: the count keeps rising through the flight.
    counts = [0] * 10 + [40] * 100 + [80] * 100 + [120] * 40
    recs = _modern({"Clip": counts}, {}, n=250)
    clip = [f for f in VibrationCheck().run(_log(recs)) if "clipping" in f.title.lower()]
    assert [f.severity for f in clip] == [Severity.CRITICAL]
    assert clip[0].evidence.samples["clip_episodes"] == 3


def test_vibration_spike_is_info_not_critical():
    # One second above 60 m/s^2 (a hard manoeuvre, touchdown or impact) is a spike, not a level.
    vz = [12.0] * 140 + [75.0] * 10 + [12.0] * 150  # 1 s of a 30 s flight
    recs = _modern({"VibeZ": vz}, {}, n=300)
    vz_f = [f for f in VibrationCheck().run(_log(recs)) if f.title.startswith("Elevated VibeZ")]
    assert [f.severity for f in vz_f] == [Severity.INFO]
    assert "spike" in vz_f[0].explanation


def test_vibration_on_the_ground_is_ignored():
    # 70 m/s^2 before arming (handling the airframe on the bench) is not flight vibration.
    from ardupilot_mcp.flight_log import FlightLog

    recs = _modern({"VibeZ": [70.0] * 30 + [10.0] * 70}, {}, n=100)
    log = make_flight_log({"VIBE": recs, "EV": [{"TimeUS": 4_000_000, "Id": 10}]})
    assert isinstance(log, FlightLog)
    assert not [f for f in VibrationCheck().run(log) if f.title.startswith("Elevated VibeZ")]


def test_spikes_in_two_flights_are_not_joined_across_the_ground_time():
    # Two flights (0-50 s, 100-150 s), each with a 0.5 s spike at 70 m/s^2 next to the gap.
    n = 1500
    vz = [12.0] * n
    for i in range(495, 500):
        vz[i] = 70.0
    for i in range(1000, 1005):
        vz[i] = 70.0
    recs = _modern({"VibeZ": vz}, {}, n=n)
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 50_000_000, "Id": 11}, {"TimeUS": 100_000_000, "Id": 10}]
    f = [
        x
        for x in VibrationCheck().run(make_flight_log({"VIBE": recs, "EV": ev}))
        if x.title.startswith("Elevated VibeZ")
    ]
    assert [x.severity for x in f] == [Severity.INFO]
    assert f[0].evidence.samples["longest_above_60_s"] <= 1.0


def test_a_few_seconds_of_flight_need_two_seconds_above_critical():
    # Forum log 143710: a 3.5 s flight ending in a crash, 0.5 s above 60 m/s^2 in short bursts.
    vz = [35.0] * 40
    for i in (5, 12, 20, 28, 35):
        vz[i] = 70.0  # 12.5% of the flight above 60 m/s^2, but only 0.5 s of it
    recs = _modern({"VibeZ": vz}, {}, n=40)
    vz_f = [f for f in VibrationCheck().run(_log(recs)) if f.title.startswith("Elevated VibeZ")]
    assert [f.severity for f in vz_f] == [Severity.WARN]


def test_a_helicopter_collective_that_swings_end_to_end_is_critical():
    def found(collective, mode=2, kind="heli"):
        n = len(collective)
        log = make_flight_log(
            {
                "CTUN": build_series(0.0, 10.0, ThO=collective),
                "VIBE": build_series(0.0, 10.0, VibeZ=[17.0] * 150 + [30.0] * (n - 150)),
                "BARO": build_series(0.0, 10.0, Alt=[0.0] * 10 + [10.0] * (n - 10)),
                "MODE": [{"TimeUS": 0, "ModeNum": mode}],
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            vehicle_kind=kind,
        )
        return [f for f in VibrationCheck().run(log) if f.title.startswith("Collective")]

    calm = [0.55] * 150
    (f,) = found(calm + [0.05, 0.1, 0.9, 0.95] * 30)  # forum log 145101_0: a failed rotor head bearing
    assert f.severity == Severity.CRITICAL and abs(f.evidence.time_start_s - 15.0) < 0.2
    assert f.evidence.samples["vibe_z_before"] == 17.0 and f.evidence.samples["vibe_z_during"] == 30.0
    assert found(calm + [0.05, 0.1, 0.9, 0.95] * 30, mode=0) == []  # Stabilize: the pilot's own collective
    assert found(calm + [0.05, 0.1, 0.9, 0.95] * 30, kind="copter") == []
    assert found(calm + [0.1] * 60 + [0.9] * 60) == []  # a descent, then a climb
    assert found(calm + [0.05, 0.1, 0.9, 0.95] * 5 + [0.55] * 100) == []  # a two second gust
    assert found(calm + [float("nan")] * 120) == []
    assert len(found(calm + [0.25, 0.25, 0.75, 0.75] * 30)) == 1  # exactly the smallest swing that counts


def test_a_helicopter_that_shakes_at_one_frequency_without_its_rate_controller():
    def found(hz=39.0, size=17.0, out=0.0005, rate_hz=400.0, kind="heli", until=60.0):
        t = np.arange(0.0, 60.0, 1 / rate_hz)
        wave = np.sin(2 * np.pi * hz * t) * (t < until)
        zero = np.zeros(t.size)
        log = make_flight_log(
            {
                "RATE": build_series(0.0, rate_hz, R=size * wave, ROut=out * wave, P=zero, POut=zero),
                "VIBE": build_series(0.0, 10.0, VibeX=[5.0] * 600, VibeY=[5.0] * 600, VibeZ=[5.0] * 600),
                "EV": [{"TimeUS": 0, "Id": 10}],
            },
            vehicle_kind=kind,
        )
        return [f for f in VibrationCheck().run(log) if f.title.startswith("Fast shaking")]

    (f,) = found()  # forum log 59724_1: balancing the rotor cured it
    assert f.severity == Severity.WARN and "39 Hz is one shake per turn at 2340 rpm" in f.explanation
    assert found(out=0.05) == []  # the rate loop drives it: a matter of the gains
    assert found(size=9.0) == [] and found(hz=5.0) == []
    assert found(rate_hz=100.0) == []  # a slower record can fold a faster shake down
    assert found(until=20.0) == []
    assert found(kind="copter") == []


def test_clips_on_the_ground_are_not_a_rise_in_flight():
    # Forum log 73868_0: most of the clips came as the vehicle lay on the ground.
    def clip_severity(landed_s: float) -> Severity:
        counts = [0] * 100 + [5 * i for i in range(100)]  # 10 s calm, then 495 clips in 10 s
        log = make_flight_log(
            {
                "VIBE": _modern({"Clip": counts}, {}, n=200),
                "EV": [
                    {"timestamp": 0.0, "Id": 10},
                    {"timestamp": 1.0, "Id": 28},
                    {"timestamp": landed_s, "Id": 18},
                    {"timestamp": 25.0, "Id": 11},
                ],
            }
        )
        (clip,) = [f for f in VibrationCheck().run(log) if "clipping" in f.title.lower()]
        assert clip.evidence.samples["total_clips"] == 495
        return clip.severity

    assert clip_severity(24.0) == Severity.CRITICAL
    assert clip_severity(12.0) == Severity.WARN  # two seconds of it in flight
    assert clip_severity(9.0) == Severity.WARN  # none of it


def test_vibration_that_puts_the_ekf_climb_rate_off_is_critical():
    # Forum log 63746_0: the copter climbed on its own at 4 m/s while the EKF took it to hold its height.
    def found(shake=45.0, climb=4.0, ekf_climb=0.0, kind="copter", lane=0):
        n = 400
        rates = [0.0] * 200 + [climb] * 60 + [0.0] * 140
        height = [10.0]
        for r in rates[1:]:
            height.append(height[-1] + r / 10.0)
        level = [10.0] * 190 + [shake] * 80 + [10.0] * 130
        still = [5.0] * n
        ekf = [0.0] * 200 + [-ekf_climb] * 60 + [0.0] * 140
        log = make_flight_log(
            {
                "VIBE": build_series(0.0, 10.0, VibeX=still, VibeY=still, VibeZ=level),
                "BARO": build_series(0.0, 10.0, Alt=height),
                "XKF1": interleave_instances(
                    "C",
                    {0: build_series(0.0, 10.0, VD=ekf), 1: build_series(0.0, 10.0, VD=[-r for r in rates])},
                ),
                "XKF4": interleave_instances(
                    "C", {c: build_series(0.0, 10.0, PI=[lane] * n) for c in (0, 1)}
                ),
                "EV": [{"timestamp": 0.0, "Id": 10}, {"timestamp": 0.5, "Id": 28}],
            },
            vehicle_kind=kind,
        )
        return VibrationCheck().run(log)

    (f,) = found()
    assert f.severity == Severity.CRITICAL and "4.0 m/s below the barometer's" in f.explanation
    assert "can climb without being asked" in f.explanation and "holds height" in f.recommendation
    assert 5.0 <= f.evidence.samples["climb_rate_off_s"] <= 7.0 and "BARO" in f.evidence.message_types
    (f,) = found(climb=-4.0)
    assert f.severity == Severity.CRITICAL and "can sink without being asked" in f.explanation
    # The same climb, known to the EKF, or flown on a lane that knew it; the same error without the shaking.
    assert [f.severity for f in found(ekf_climb=4.0)] == [Severity.WARN]
    assert [f.severity for f in found(lane=1)] == [Severity.WARN]
    assert found(shake=20.0) == []
    assert [f.severity for f in found(climb=1.0)] == [Severity.WARN]
    assert [f.severity for f in found(kind="plane")] == [Severity.WARN]


def test_an_estimate_upset_by_vibration_raises_no_second_critical():
    # Forum log 69107_0: the clipping is critical already, the axis warnings stay warnings.
    n = 400
    log = make_flight_log(
        {
            "VIBE": build_series(
                0.0,
                10.0,
                VibeX=[40.0] * n,
                VibeY=[5.0] * n,
                VibeZ=[70.0] * n,
            ),
            "BARO": build_series(0.0, 10.0, Alt=[10.0] * 100 + [10.0 + 0.3 * i for i in range(300)]),
            "NKF1": build_series(0.0, 10.0, VD=[0.0] * n),
            "NKF4": build_series(0.0, 10.0, PI=[0] * n),
            "EV": [{"timestamp": 0.0, "Id": 10}, {"timestamp": 0.5, "Id": 28}],
        },
        vehicle_kind="copter",
    )
    found = {f.title: f for f in VibrationCheck().run(log)}
    assert found["Elevated VibeZ vibration"].severity == Severity.CRITICAL
    assert "upset the navigation" in found["Elevated VibeZ vibration"].explanation
    assert found["Elevated VibeX vibration"].severity == Severity.WARN
    assert "upset" not in found["Elevated VibeX vibration"].explanation


def test_the_advice_names_what_shakes_that_axis():
    def advice(x, y, z, kind="copter"):
        recs = build_series(0.0, 10.0, VibeX=[x] * 50, VibeY=[y] * 50, VibeZ=[z] * 50)
        log = make_flight_log({"VIBE": recs}, vehicle_kind=kind)
        return {f.title[9:14]: f.recommendation for f in VibrationCheck().run(log)}

    assert "out of track" in advice(5.0, 5.0, 40.0)["VibeZ"]
    assert "motor bearing" in advice(40.0, 40.0, 5.0)["VibeX"]
    assert "cable" in advice(5.0, 40.0, 5.0)["VibeY"]
    assert "cable" not in advice(5.0, 40.0, 5.0, kind="plane")["VibeY"]  # its propeller shakes other axes


def test_a_level_above_normal_is_not_called_mostly_fine():
    # Forum logs 146483_0 and 53734_3: a median of 16 m/s^2 or more with peaks past 30.
    def found(z):
        still = [5.0] * len(z)
        return VibrationCheck().run(_log(build_series(0.0, 10.0, VibeX=still, VibeY=still, VibeZ=z)))

    (f,) = found([18.0] * 98 + [40.0] * 2)
    assert f.severity == Severity.INFO and "median 18 m/s^2" in f.explanation
    assert "out of track" in f.recommendation
    (f,) = found([10.0] * 98 + [40.0] * 2)
    assert "mostly fine" in f.explanation and f.recommendation is None
    assert found([18.0] * 100) == []


def test_vertical_vibration_that_grows_with_the_speed_says_so():
    # Forum log 13607_0: 6 m/s^2 in the hover, 37 above 8 m/s, for 4% of the flight.
    def found(fast, speed=9.0, kind="copter"):
        level = [6.0] * 950 + [fast] * 50
        msgs = {
            "VIBE": build_series(0.0, 10.0, VibeX=[5.0] * 1000, VibeY=[5.0] * 1000, VibeZ=level),
            "GPS": build_series(0.0, 10.0, Spd=[0.5] * 950 + [speed] * 50),
        }
        return VibrationCheck().run(make_flight_log(msgs, vehicle_kind=kind))

    (f,) = found(37.0)
    assert f.severity == Severity.WARN and "6 m/s^2 below 2 m/s and 37 above 8 m/s" in f.explanation
    for other in (found(37.0, speed=5.0), found(37.0, kind="plane")):
        assert other[0].severity == Severity.INFO and "grows with the speed" not in other[0].explanation


def test_a_shake_that_moves_between_the_axes_counts_as_one():
    # Forum log 141422_1: 7% above 30 m/s^2 on X and 7% on Y, at different moments.
    def found(x, y):
        recs = build_series(0.0, 10.0, VibeX=x, VibeY=y, VibeZ=[5.0] * 100)
        return {f.title: f for f in VibrationCheck().run(_log(recs))}

    early, late = [35.0] * 7 + [20.0] * 93, [20.0] * 92 + [36.0] * 8
    apart = found(early, late)
    assert apart["Elevated VibeY vibration"].severity == Severity.WARN
    assert "15% of the flight" in apart["Elevated VibeY vibration"].explanation
    assert apart["Elevated VibeX vibration"].severity == Severity.INFO
    together = found([20.0] * 92 + [35.0] * 8, late)  # the same moments: 8% of the flight
    assert {f.severity for f in together.values()} == {Severity.INFO}


def test_without_vibe_the_accelerometers_are_judged():
    # Forum logs 17266_0 and 36836_0, Copter 3.2.1: no VIBE yet, and the copter fell out of ALT_HOLD.
    def found(x=0.0, z=-9.8, kind="copter", **more):
        swing = [(-1) ** i for i in range(400)]
        imu = build_series(
            0.0, 20.0, AccX=[x * s for s in swing], AccY=[0.5] * 400, AccZ=[z + s for s in swing]
        )
        ev = [{"timestamp": 0.0, "Id": 10}, {"timestamp": 0.1, "Id": 28}]
        log = make_flight_log({"IMU": imu, "EV": ev, **more}, vehicle_kind=kind)
        result = VibrationCheck().execute(log)
        return result.status.value, [(f.title, f.severity) for f in result.findings]

    assert found(x=5.0) == (
        "ran",
        [("High vibration in the accelerometer readings (AccX)", Severity.WARN)],
    )
    assert found(x=2.0) == ("ran", [])
    assert found(x=5.0, kind="plane")[0] == "skipped"  # it leans into its turns and climbs
    quiet = build_series(0.0, 10.0, VibeX=[5.0] * 200, VibeY=[5.0] * 200, VibeZ=[5.0] * 200)
    assert found(x=5.0, VIBE=quiet) == ("ran", [])  # VIBE decides where it is logged


def test_bursts_of_clips_that_each_end_a_flight_are_hard_landings():
    # Forum log 131885_0: three flights, each with one burst as it came down.
    def clip_severity(stop_after: float) -> Severity:
        bursts = (20.0, 50.0, 80.0)
        counts = [50 * sum(i / 10 >= b for b in bursts) for i in range(1000)]
        ev = []
        for b in bursts:
            ev += [(b - 7.0, 10), (b - 6.0, 28), (b + stop_after, 18), (b + stop_after + 0.1, 11)]
        log = make_flight_log(
            {
                "VIBE": _modern({"Clip": counts}, {}, n=1000),
                "EV": [{"timestamp": t, "Id": i} for t, i in ev],
            }
        )
        (clip,) = [f for f in VibrationCheck().run(log) if "clipping" in f.title.lower()]
        return clip.severity

    assert clip_severity(2.0) == Severity.WARN
    assert clip_severity(8.0) == Severity.CRITICAL  # it flew on each time: the count rises in flight


def test_the_stretch_that_makes_vibration_critical_is_dated():
    # Forum log 121336_0: a normal flight, and one stretch over 60 m/s^2 after the impact.
    vz = [12.0] * 1000 + [80.0] * 40 + [12.0] * 200
    (f,) = [x for x in VibrationCheck().run(_log(_modern({"VibeZ": vz}, {}, n=1240))) if "VibeZ" in x.title]
    assert f.severity == Severity.CRITICAL and f.evidence.samples["critical_from_s"] == 100.0
    # The first stretch that is critical by itself counts, not a longer one of the wreck, nor a spike before both.
    vz = [12.0] * 1000 + [80.0] * 5 + [12.0] * 95 + [80.0] * 25 + [12.0] * 775 + [80.0] * 60 + [12.0] * 1000
    (f,) = [
        x for x in VibrationCheck().run(_log(_modern({"VibeZ": vz}, {}, n=len(vz)))) if "VibeZ" in x.title
    ]
    assert f.severity == Severity.CRITICAL and f.evidence.samples["critical_from_s"] == 110.0


def test_a_collective_that_swings_end_to_end_names_the_vertical_gains():
    # Forum log 145101_0: the rotor head came loose in AltHold.
    out = [0.5] * 100 + [0.9 if i // 3 % 2 else 0.1 for i in range(200)]
    msgs = {
        "CTUN": build_series(0.0, 10.0, ThO=out),
        "VIBE": build_series(0.0, 10.0, VibeZ=[5.0] * 300),
        "MODE": [{"TimeUS": 0, "ModeNum": 2}],
        "EV": [{"TimeUS": 0, "Id": 10}],
    }
    for old in ("PSC_ACCZ_", "ACCEL_Z_"):
        log = make_flight_log(msgs, vehicle_kind="heli", params={f"{old}P": 0.3, f"{old}I": 0.6})
        (f,) = [x for x in VibrationCheck().run(log) if x.title.startswith("Collective swings")]
        assert f.recommendation.startswith("Do not fly it again before the rotor head")
        assert f.recommendation.endswith(f"If all of it is sound, lower {old}P and {old}I.")


def test_a_helicopter_that_only_shakes_sideways_gets_a_note():
    # Forum logs 145022_0 and 145269_0, two healthy helicopters: VibeY over 30 for half of the flight, 46 at most.
    def severities(kind, y, z=8.0):
        recs = build_series(0.0, 10.0, VibeX=[8.0] * 100, VibeY=[y] * 100, VibeZ=[z] * 100)
        log = make_flight_log({"VIBE": recs}, vehicle_kind=kind)
        return {f.title: f.severity for f in VibrationCheck().run(log)}

    assert severities("heli", 45.0) == {"Elevated VibeY vibration": Severity.INFO}
    assert severities("copter", 45.0) == {"Elevated VibeY vibration": Severity.WARN}
    assert severities("heli", 45.0, z=40.0)["Elevated VibeY vibration"] == Severity.WARN
    assert severities("heli", 70.0) == {"Elevated VibeY vibration": Severity.CRITICAL}
