"""Tests for the launch check (a plane thrown too steeply to fly)."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.launch import LaunchCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log


def _launch(*, pitch: float = 70.0, back_down: bool = True, gps_before: float = 0.1, shake: bool = False):
    """10 s armed in the hand, thrown at t=10 s; at its launch height again at 13 s or climbing away."""
    t = np.arange(0.0, 20.0, 0.1)
    acc = np.where((t >= 9.95) & (t < 10.2), 40.0, 5.0)
    if shake:
        acc[50] = 29.0
    since = t - 10.0
    arc = np.maximum(0.0, 9.0 - 4.0 * (since - 1.5) ** 2) if back_down else 4.0 * since
    alt = np.where(since > 0, arc, 0.0)
    pit = np.where(t < 10.0, pitch, pitch - 40.0)
    spd = np.where(t < 10.0, gps_before, 12.0)
    return make_flight_log(
        {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "IMU": build_series(0.0, 10.0, AccX=list(acc)),
            "BARO": build_series(0.0, 10.0, Alt=list(alt)),
            "ATT": build_series(0.0, 10.0, Pitch=list(pit)),
            "GPS": build_series(0.0, 10.0, Spd=list(spd)),
        },
        vehicle_type="ArduPlane",
        vehicle_kind="plane",
    )


def test_skipped_without_the_messages_and_on_other_vehicles():
    assert LaunchCheck().execute(make_flight_log({}, vehicle_kind="plane")).status == CheckStatus.SKIPPED
    assert LaunchCheck.vehicles == {"plane"}


def test_a_near_vertical_throw_that_fell_back_is_critical():
    # Forum logs 141884_0 (70 deg, down after 2.5 s) and 143223_0 (65 deg, down after 1.9 s).
    (f,) = LaunchCheck().run(_launch())
    assert f.severity == Severity.CRITICAL and "70 deg nose-up" in f.explanation
    assert f.evidence.samples["launch_acc_ms2"] == 40.0
    assert 10.0 <= f.evidence.time_start_s < 10.2 and 12.5 < f.evidence.time_end_s < 13.5


def test_a_shake_in_the_hand_is_not_the_throw():
    (f,) = LaunchCheck().run(_launch(shake=True))  # 141884_0 was shaken 6 s before the throw
    assert f.evidence.time_start_s > 9.0


def test_level_throws_and_steep_ones_that_flew_away_are_clean():
    assert LaunchCheck().run(_launch(pitch=20.0)) == []
    assert LaunchCheck().run(_launch(pitch=44.0)) == []
    assert LaunchCheck().run(_launch(back_down=False)) == []


def test_a_jolt_after_the_aircraft_was_moving_is_not_a_launch():
    assert LaunchCheck().run(_launch(gps_before=12.0)) == []
