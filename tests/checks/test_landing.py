"""Tests for the Plane landing-flare check."""

from __future__ import annotations

from ardupilot_mcp.checks.landing import FlareCheck
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import diagnose
from tests.helpers import build_series, make_flight_log


def _landing(sink_after_flare: float, *, flare_text: str = "Flare 2.0m sink=2.00 speed=15.0 dist=20.0"):
    # TECS at 10 Hz for 20 s; the flare is announced at 10 s and the descent stops at 11 s.
    dh = [-2.0] * 100 + [-sink_after_flare] * 10 + [0.5] + [0.0] * 89
    tecs = build_series(0.0, 10.0, dh=dh)
    imu = build_series(0.0, 10.0, AccZ=[-9.8] * 109 + [-60.0] * 3 + [-9.8] * 88)
    msg = [{"TimeUS": 10_000_000, "Message": flare_text}]
    return make_flight_log(
        {"TECS": tecs, "MSG": msg, "IMU": imu},
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
        params={"LAND_FLARE_ALT": 2.0, "LAND_FLARE_SEC": 1.0, "TECS_LAND_SINK": 0.25},
    )


def test_skipped_without_tecs():
    log = make_flight_log({"MSG": []}, vehicle_type="ArduPlane", vehicle_kind="plane")
    assert FlareCheck().execute(log).status == CheckStatus.SKIPPED


def test_a_flare_that_arrested_the_sink_is_clean():
    assert FlareCheck().run(_landing(0.2)) == []


def test_a_flare_that_left_the_sink_in_place_is_a_warning():
    f = FlareCheck().run(_landing(1.9))
    assert [x.severity for x in f] == [Severity.WARN]
    s = f[0].evidence.samples
    assert s["touchdown_sink_ms"] == 1.9 and s["sink_kept_ratio"] == 0.95
    assert s["touchdown_s"] == 11.0 and s["final_touchdown_s"] == 11.0
    assert s["touchdown_jolt_ms2"] > 40
    assert "TECS_LAND_SINK 0.25" in f[0].explanation and "LAND_FLARE_SEC 1" in f[0].explanation
    assert "LAND_PITCH_DEG" in f[0].recommendation


def test_a_flare_without_a_descent_is_not_judged():
    assert FlareCheck().run(_landing(1.9, flare_text="Flare 24.0m sink=-0.38 speed=15.0 dist=20.0")) == []


def test_copter_is_not_judged():
    log = _landing(1.9)
    log.meta.vehicle_kind = "copter"
    assert FlareCheck().execute(log).status == CheckStatus.SKIPPED


def test_the_final_hard_touchdown_is_the_impact():
    rep = diagnose(_landing(1.9))
    assert rep.incident is not None and rep.incident.impact_s == 11.0
    assert rep.incident.impact_basis == "hard touchdown after the flare"


def _approach(slope: float, *, flare: bool = True):
    msg = [{"TimeUS": 1_000_000, "Message": f"Landing glide slope {slope:.1f} degrees"}]
    if flare:
        msg.append({"TimeUS": 10_000_000, "Message": "Flare 3.2m sink=1.89 speed=9.0 dist=83.6"})
    return make_flight_log({"MSG": msg}, vehicle_type="ArduPlane", vehicle_kind="plane")


def test_a_steep_approach_flown_to_the_flare_is_a_warning():
    # 82633_0: 16.6 deg, named as the cause of the crash after its flare.
    f = FlareCheck().run(_approach(16.6))
    assert [(x.severity, x.title) for x in f] == [(Severity.WARN, "Landing approach too steep")]
    assert f[0].evidence.samples == {"glide_slope_deg": 16.6, "glide_slope_pct": 30}
    assert "3.0 m of height each second" in f[0].explanation


def test_a_usual_approach_or_one_not_flown_to_the_flare_is_clean():
    assert FlareCheck().run(_approach(7.1)) == []
    assert FlareCheck().run(_approach(16.6, flare=False)) == []


def _balloon(after: float, *, jolt: float = 60.0, level_jolt: float = 9.8, level: float = 1.0):
    # The flare at 10 s stops the sink at 11 s; from 11.5 s on the plane sinks at `after` m/s until 14 s.
    dh = [-2.0] * 100 + [-level] * 10 + [0.5] * 5 + [-after] * 25 + [0.0] * 60
    h = [20.0]
    for v in dh[:-1]:
        h.append(h[-1] + v / 10)
    az = [-9.8] * 109 + [-level_jolt] * 3 + [-9.8] * 27 + [-jolt] * 2 + [-9.8] * 59
    messages = [
        {"TimeUS": 10_000_000, "Message": "Flare 2.0m sink=2.00 speed=15.0 dist=20.0"},
        {"TimeUS": 16_000_000, "Message": "Distance from LAND point=129.02m"},
    ]
    return make_flight_log(
        {
            "TECS": build_series(0.0, 10.0, h=h, dh=dh),
            "MSG": messages,
            "IMU": build_series(0.0, 10.0, AccZ=az),
            "GPS": build_series(0.0, 10.0, Spd=[15.0] * 110 + [10.0] * 90),
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def test_a_flare_that_balloons_and_drops_the_plane():
    [f] = FlareCheck().run(_balloon(3.0))  # as in 99973_0
    s = f.evidence.samples
    assert f.severity == Severity.WARN and "ballooned" in f.title
    assert s["touchdown_sink_ms"] == 3.0 and s["land_point_distance_m"] == 129 and s["touchdown_s"] > 13.5
    assert diagnose(_balloon(3.0)).incident.impact_basis == "hard touchdown after the flare"


def test_a_sink_that_stops_on_the_ground_or_ends_softly_is_no_balloon():
    [f] = FlareCheck().run(_balloon(3.0, level_jolt=40.0))  # it touched down when the sink stopped
    assert "ballooned" not in f.title
    assert FlareCheck().run(_balloon(0.5, level=0.1)) == []  # floated, then settled
    assert FlareCheck().run(_balloon(3.0, level=0.1, jolt=15.0)) == []  # no hard contact
