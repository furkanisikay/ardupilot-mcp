"""MAVLink telemetry logs (ardupilot_mcp.tlog) read into a FlightLog."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pymavlink.dialects.v20 import ardupilotmega as mav

from ardupilot_mcp.checks.integrity import IntegrityCheck
from ardupilot_mcp.checks.power import PowerCheck
from ardupilot_mcp.checks.timing import TimingCheck
from ardupilot_mcp.model import CheckStatus
from ardupilot_mcp.server import analyze_log, log_summary
from ardupilot_mcp.tlog import is_tlog, parse_tlog
from tests.synth_tlog import GCS, build_tlog, heartbeat


def _flight(tmp_path, *, vibe_z: float = 15.0, name: str = "flight.tlog"):
    msgs: list[tuple[float, object]] = [
        (0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)")),
        (0.1, mav.MAVLink_param_value_message(b"BATT_LOW_VOLT", 10.5, 9, 2, 0)),
        (0.2, mav.MAVLink_param_value_message(b"FRAME_CLASS", 1, 2, 2, 1)),
        (0.5, heartbeat(0, False)),
        (0.6, heartbeat(0, False, gcs=True)),  # the ground station's own heartbeat
    ]
    source = {4: GCS}
    for i in range(40):
        t = 1.0 + i * 0.25
        armed = 2.0 <= t < 10.0
        if i % 4 == 0:
            msgs.append((t, heartbeat(5 if t >= 6.0 else 0, armed)))
        msgs.append((t, mav.MAVLink_nav_controller_output_message(10.0, -5.0, 90, 0, 0, 0, 0, 0)))
        msgs.append(
            (
                t + 0.01,
                mav.MAVLink_attitude_message(
                    int(t * 1000), math.radians(9.0), math.radians(-4.0), math.radians(91.0), 0, 0, 0
                ),
            )
        )
        msgs.append((t, mav.MAVLink_vibration_message(int(t * 1e6), 10.0, 11.0, vibe_z, 0, 0, 0)))
        msgs.append((t, mav.MAVLink_ekf_status_report_message(0, 0.2, 0.1, 0.3, 0.05, 0, 0)))
        msgs.append((t, mav.MAVLink_sys_status_message(0, 0, 0, 500, 12_400, 1_500, 80, 0, 0, 0, 0, 0, 0)))
        msgs.append((t, mav.MAVLink_gps_raw_int_message(int(t * 1e6), 3, 0, 0, 0, 80, 65535, 120, 0, 14)))
        msgs.append((t, mav.MAVLink_gps2_raw_message(int(t * 1e6), 1, 0, 0, 0, 200, 65535, 0, 0, 5, 0, 0)))
        msgs.append((t, mav.MAVLink_vfr_hud_message(0, 0, 90, 35, 5.0, 0)))
    # Another vehicle on the same link: never read.
    msgs.append((5.0, mav.MAVLink_attitude_message(5000, 1.0, 1.0, 1.0, 0, 0, 0)))
    source[len(msgs) - 1] = (2, 1)
    return build_tlog(str(tmp_path / name), msgs, source)


def test_is_tlog_by_name_and_content(tmp_path):
    path = _flight(tmp_path, name="noext")
    assert is_tlog(path)
    assert is_tlog(str(tmp_path / "x.tlog"))
    bin_path = tmp_path / "x.bin"
    bin_path.write_bytes(b"\xa3\x95\x80" + b"\x00" * 20)
    assert not is_tlog(str(bin_path))


def test_messages_map_onto_dataflash_names_and_units(tmp_path):
    log = parse_tlog(_flight(tmp_path))
    assert log.meta.source == "tlog"
    assert log.meta.vehicle_kind == "copter" and log.meta.firmware_version.startswith("ArduCopter V4.6.3")
    assert log.params["BATT_LOW_VOLT"] == 10.5
    att = log.get("ATT")[0]
    assert abs(att["Roll"] - 9.0) < 1e-3 and att["DesRoll"] == 10.0 and abs(att["Yaw"] - 91.0) < 1e-3
    assert log.get("VIBE")[0]["VibeZ"] == 15.0
    assert abs(log.get("XKF4")[0]["SV"] - 0.2) < 1e-6  # MAVLink floats are float32
    bat = log.get("BAT")[0]
    assert bat["Volt"] == 12.4 and bat["Curr"] == 15.0
    assert log.instances("GPS") == [0, 1]
    assert log.get("GPS", 0)[0]["HDop"] == 0.8 and log.get("GPS", 0)[0]["NSats"] == 14
    assert log.get("CTUN")[0]["ThO"] == 0.35
    # Only the vehicle: the ground station's heartbeat and the other system's attitude are dropped.
    assert all(abs(r["Roll"] - 9.0) < 1e-3 for r in log.get("ATT"))


def test_arming_and_modes_come_from_heartbeats(tmp_path):
    log = parse_tlog(_flight(tmp_path))
    ivs = log.armed_intervals()
    assert len(ivs) == 1
    t0, t1 = ivs[0]
    # Armed from t=2 s to t=10 s of the recording (times are rebased to the log's start).
    assert abs((t1 - t0) - 8.0) < 0.3
    assert log.meta.flight_modes == ["STABILIZE", "LOITER"]


def test_link_dependent_checks_do_not_run_on_telemetry(tmp_path):
    log = parse_tlog(_flight(tmp_path))
    for check in (IntegrityCheck(), TimingCheck()):
        assert check.execute(log).status == CheckStatus.SKIPPED


def test_the_server_diagnoses_a_tlog(tmp_path):
    path = _flight(tmp_path, vibe_z=75.0)
    report = analyze_log(path)
    assert any(f.check_id == "vibration" for f in report.findings)
    assert log_summary(path).message_counts["ATT"] == 40


def test_the_demand_is_interpolated_at_each_attitude_sample(tmp_path):
    # Demand ramps 0 -> 20 deg over 1 s (two samples); the attitude between them sees 10.
    msgs = [
        (0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)")),
        (0.0, heartbeat(0, True)),
        (1.0, mav.MAVLink_nav_controller_output_message(0.0, 0.0, 350, 0, 0, 0, 0, 0)),
        (1.5, mav.MAVLink_attitude_message(1500, math.radians(10.0), 0, math.radians(0.0), 0, 0, 0)),
        (2.0, mav.MAVLink_nav_controller_output_message(20.0, 0.0, 10, 0, 0, 0, 0, 0)),
        (4.5, mav.MAVLink_attitude_message(4500, 0, 0, 0, 0, 0, 0)),  # no demand after it
        (6.0, mav.MAVLink_nav_controller_output_message(0.0, 0.0, 0, 0, 0, 0, 0, 0)),
    ]
    log = parse_tlog(build_tlog(str(tmp_path / "demand.tlog"), msgs))
    first, second = log.get("ATT")
    assert abs(first["DesRoll"] - 10.0) < 1e-6
    assert abs(first["DesYaw"] - 0.0) < 1e-6  # 350 -> 10 interpolates across north
    assert "DesRoll" not in second  # the demand samples around it are 4 s apart


def test_a_plane_takes_roll_and_pitch_demand_only(tmp_path):
    msgs = [
        (0.0, mav.MAVLink_statustext_message(6, b"ArduPlane V4.6.3 (92b0cd78)")),
        (0.0, heartbeat(0, True)),
        (1.0, mav.MAVLink_nav_controller_output_message(5.0, 2.0, 90, 0, 0, 0, 0, 0)),
        (1.2, mav.MAVLink_attitude_message(1200, 0, 0, 0, 0, 0, 0)),
        (1.5, mav.MAVLink_nav_controller_output_message(5.0, 2.0, 90, 0, 0, 0, 0, 0)),
    ]
    rec = parse_tlog(build_tlog(str(tmp_path / "plane.tlog"), msgs)).get("ATT")[0]
    assert rec["DesRoll"] == 5.0 and rec["DesPitch"] == 2.0
    assert "DesYaw" not in rec  # nav_bearing is the course, not a yaw demand


def test_gps_before_arming_is_not_a_flight_fault(tmp_path):
    # Satellites at 0 during boot (before arming) must not raise a satellite finding.
    msgs = [(0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)"))]
    for i in range(40):
        t = i * 0.5
        armed = t >= 10.0
        msgs.append((t, heartbeat(0, armed)))
        sats, fix = (0, 0) if t < 5.0 else (14, 3)
        msgs.append((t, mav.MAVLink_gps_raw_int_message(int(t * 1e6), fix, 0, 0, 0, 80, 65535, 0, 0, sats)))
        msgs.append((t, mav.MAVLink_attitude_message(int(t * 1000), 0, 0, 0, 0, 0, 0)))
    report = analyze_log(build_tlog(str(tmp_path / "boot.tlog"), msgs))
    assert not [f for f in report.findings if f.check_id == "gps"]


def test_telemetry_that_stops_while_armed_is_not_an_impact(tmp_path):
    from ardupilot_mcp.server import incident_timeline

    msgs = [(0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)"))]
    for i in range(20):
        t = i * 0.5
        msgs.append((t, heartbeat(0, t >= 2.0)))  # armed, and the recording stops armed
        msgs.append((t, mav.MAVLink_attitude_message(int(t * 1000), 0, 0, 0, 0, 0, 0)))
    tl = incident_timeline(build_tlog(str(tmp_path / "cut.tlog"), msgs))
    assert tl.impact_s is None
    assert any("telemetry stopped" in c for c in tl.caveats)


def test_the_path_never_picks_a_transport(tmp_path):
    # pymavlink's mavlink_connection() executes a file whose path contains "/bin/" and reads
    # a *.bin name as DataFlash; the tlog is read as a file whatever its path or name.
    (tmp_path / "bin").mkdir()
    in_bin = _flight(tmp_path / "bin")
    named_bin = _flight(tmp_path, name="renamed.bin")
    assert is_tlog(named_bin)
    for path in (in_bin, named_bin):
        assert parse_tlog(path).count("ATT") == 40


def test_an_attitude_sample_on_the_first_demand_gets_it(tmp_path):
    msgs = [
        (0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)")),
        (0.0, heartbeat(0, True)),
        (1.0, mav.MAVLink_nav_controller_output_message(4.0, 0.0, 0, 0, 0, 0, 0, 0)),
        (1.0, mav.MAVLink_attitude_message(1000, 0, 0, 0, 0, 0, 0)),
        (1.5, mav.MAVLink_nav_controller_output_message(6.0, 0.0, 0, 0, 0, 0, 0, 0)),
    ]
    rec = parse_tlog(build_tlog(str(tmp_path / "edge.tlog"), msgs)).get("ATT")[0]
    assert abs(rec["DesRoll"] - 4.0) < 1e-6


def test_a_never_armed_bench_tlog_is_not_judged_as_flight(tmp_path):
    # LOG_DISARMED=0 says nothing about a telemetry log; its heartbeats say it never armed.
    msgs = [
        (0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)")),
        (0.0, mav.MAVLink_param_value_message(b"LOG_DISARMED", 0, 1, 1, 0)),
    ]
    for i in range(30):
        t = i * 0.5
        msgs.append((t, heartbeat(0, False)))
        msgs.append((t, mav.MAVLink_gps_raw_int_message(int(t * 1e6), 0, 0, 0, 0, 9999, 65535, 0, 0, 0)))
        msgs.append((t, mav.MAVLink_attitude_message(int(t * 1000), 0, 0, 0, 0, 0, 0)))
    path = build_tlog(str(tmp_path / "bench.tlog"), msgs)
    log = parse_tlog(path)
    assert log.armed_intervals() == [] and log.never_armed
    assert not [f for f in analyze_log(path).findings if f.check_id == "gps"]


def test_a_failsafe_announced_while_disarmed_is_not_a_verdict(tmp_path):
    from ardupilot_mcp.checks.firmware import FirmwareVerdictsCheck

    def run(armed: bool):
        msgs = [(0.0, mav.MAVLink_statustext_message(6, b"ArduCopter V4.6.3 (92b0cd78)"))]
        for i in range(20):
            msgs.append((i * 0.5, heartbeat(0, armed)))
            msgs.append((i * 0.5, mav.MAVLink_attitude_message(i * 500, 0, 0, 0, 0, 0, 0)))
        msgs.append((5.0, mav.MAVLink_statustext_message(4, b"Radio Failsafe - Disarming")))
        log = parse_tlog(build_tlog(str(tmp_path / f"fs{armed}.tlog"), msgs))
        return [f.title for f in FirmwareVerdictsCheck().run(log)]

    assert run(False) == []  # on the bench: changes nothing
    assert run(True) == ["Firmware triggered a radio failsafe"]


def _beats(tmp_path, *extra, seconds: int = 4, source=None, **kw):
    msgs = [(float(t), heartbeat(0, True, **kw)) for t in range(seconds)]
    return parse_tlog(build_tlog(str(tmp_path / "f.tlog"), [*msgs, *extra], source))


def test_the_heartbeat_names_vehicle_and_frame_when_nothing_else_does(tmp_path):
    """No parameter list and no firmware banner (forum log 74787: a tricopter whose tail servo was read as a motor)."""
    tri = _beats(tmp_path, kind=mav.MAV_TYPE_TRICOPTER)
    assert (tri.meta.vehicle_type, tri.meta.vehicle_kind, tri.frame()[0]) == ("ArduCopter", "copter", 7)
    assert _beats(tmp_path, kind=mav.MAV_TYPE_QUADROTOR).frame()[0] == 1
    sub = _beats(tmp_path, kind=mav.MAV_TYPE_SUBMARINE)
    assert (sub.meta.vehicle_type, sub.meta.vehicle_kind) == ("ArduSub", "sub")
    # A hexa and a Y6 send the same type: unknown, unless the firmware names the frame.
    assert _beats(tmp_path, kind=mav.MAV_TYPE_HEXAROTOR).frame()[0] is None
    said = (0.5, mav.MAVLink_statustext_message(6, b"Frame: Y6"))
    assert _beats(tmp_path, said, kind=mav.MAV_TYPE_HEXAROTOR).frame()[0] == 5
    # The parameter wins over the heartbeat.
    param = (0.5, mav.MAVLink_param_value_message(b"FRAME_CLASS", 2, 2, 2, 1))
    assert _beats(tmp_path, param).frame()[0] == 2


def test_the_tail_servo_of_a_tricopter_without_parameters_is_not_a_weak_motor(tmp_path):
    def imbalance(kind, *channels):
        msgs = [(1.0 + 0.1 * i, mav.MAVLink_servo_output_raw_message(0, 0, *channels, 0)) for i in range(300)]
        beats = [(float(t), heartbeat(0, True, kind=kind)) for t in range(32)]
        report = analyze_log(build_tlog(str(tmp_path / "f.tlog"), [*beats, *msgs]))
        return any("Motor output imbalance" in f.title for f in report.findings)

    assert not imbalance(mav.MAV_TYPE_TRICOPTER, 1600, 1600, 0, 1600, 0, 0, 1150, 0)
    assert imbalance(mav.MAV_TYPE_QUADROTOR, 1800, 1500, 1500, 1500, 0, 0, 0, 0)


def test_another_autopilot_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not from ArduPilot"):
        _beats(tmp_path, autopilot=mav.MAV_AUTOPILOT_PX4)
    # A PX4 companion on the link of an ArduPilot vehicle is only left out.
    other = [(t + 0.5, heartbeat(9, False, autopilot=mav.MAV_AUTOPILOT_PX4)) for t in range(9)]
    log = _beats(tmp_path, *other, source={4 + i: (2, 1) for i in range(9)})
    assert [r["ArmState"] for r in log.get("ARM")] == [1]


def test_an_antenna_tracker_on_the_link_is_not_the_vehicle(tmp_path):
    tracker = [
        (t / 2, heartbeat(10, False, kind=mav.MAV_TYPE_ANTENNA_TRACKER)) for t in range(20)
    ]  # it sends more heartbeats than the plane
    log = _beats(tmp_path, *tracker, kind=mav.MAV_TYPE_FIXED_WING, source={4 + i: (2, 1) for i in range(20)})
    assert log.meta.vehicle_kind == "plane"
    assert _beats(tmp_path, kind=mav.MAV_TYPE_ANTENNA_TRACKER).meta.vehicle_kind == "tracker"


def test_rc_channels_raw_is_read_only_without_rc_channels(tmp_path):
    """Copter 3.3 and older firmware sends only RC_CHANNELS_RAW (forum log 9744)."""
    raw = [(t + 0.1, mav.MAVLink_rc_channels_raw_message(0, 0, *[1500 + t] * 8, 255)) for t in range(3)]
    other_port = (3.0, mav.MAVLink_rc_channels_raw_message(0, 1, *[900] * 8, 255))
    log = _beats(tmp_path, *raw, other_port)
    assert log.series("RCIN", "C3")[1].tolist() == [1500, 1501, 1502]
    full = (3.5, mav.MAVLink_rc_channels_message(0, 16, *[1700] * 18, 255))
    assert _beats(tmp_path, *raw, full).series("RCIN", "C3")[1].tolist() == [1700]


def test_the_heartbeat_tells_flying_from_armed_on_the_ground(tmp_path):
    """Attitude after the landing or the crash is not flight (forum log 12728)."""
    states = [(3, 4), (4, 8), (5, 10), (3, 14)]  # standby, active, a failsafe in the air, standby again

    def fly(kind, states=states):
        msgs, t = [], 0
        for status, until in states:
            while t < until:
                msgs.append((float(t), heartbeat(0, True, kind=kind, status=status)))
                msgs.append((t + 0.9, mav.MAVLink_attitude_message(0, 0, 0, 0, 0, 0, 0)))
                t += 1
        log = parse_tlog(build_tlog(str(tmp_path / "f.tlog"), msgs))
        return log.flying_mask(np.arange(14) + 0.5)

    for kind in (mav.MAV_TYPE_QUADROTOR, mav.MAV_TYPE_FIXED_WING):
        assert np.flatnonzero(fly(kind)).tolist() == list(range(4, 10))
    # A failsafe from before the take-off hides it: armed is all that is known.
    assert fly(mav.MAV_TYPE_QUADROTOR, [(3, 2), (5, 14)])[2:].all()
    # A rover's status says Hold, not standing still: armed is all that is known.
    assert fly(mav.MAV_TYPE_GROUND_ROVER).all()


@pytest.mark.parametrize("rolled, severity", [(0.0, "CRITICAL"), (45.0, None)])
def test_a_pack_under_its_level_as_a_falling_craft_leaves_the_link(tmp_path, rolled, severity):
    """The voltage of a craft already falling when it dropped came back in the onboard log (95901); of one that
    held its attitude, the pack was empty."""
    msgs = [(0.0, mav.MAVLink_param_value_message(b"BATT_CRT_VOLT", 10.0, 9, 1, 0))]
    for i in range(160):
        t = 0.25 * i
        if i % 4 == 0:
            msgs.append((t, heartbeat(0, True)))
        volts = 9_100 if t >= 37 else 11_800
        roll = math.radians(rolled if t >= 36 else 0.0)
        msgs.append((t, mav.MAVLink_nav_controller_output_message(0, 0, 0, 0, 0, 0, 0, 0)))
        msgs.append((t, mav.MAVLink_attitude_message(0, roll, 0, 0, 0, 0, 0)))
        msgs.append((t, mav.MAVLink_sys_status_message(0, 0, 0, 500, volts, 1_500, 80, 0, 0, 0, 0, 0, 0)))
    result = PowerCheck().execute(parse_tlog(build_tlog(str(tmp_path / "f.tlog"), msgs)))
    found = [f.severity.name for f in result.findings if "critical voltage" in f.title]
    assert found == ([severity] if severity else [])


@pytest.mark.parametrize("rolled, known", [(170.0, True), (60.0, False)])
def test_a_tumble_while_the_demand_is_missing_is_measured_against_the_demand_around_it(
    tmp_path, rolled, known
):
    """The link dropped NAV_CONTROLLER_OUTPUT for 2.6 s as the craft rolled over (142533)."""

    def nav(t):
        return (t, mav.MAVLink_nav_controller_output_message(2.0, 0, 0, 0, 0, 0, 0, 0))

    def att(t, deg):
        return (t, mav.MAVLink_attitude_message(0, math.radians(deg), 0, 0, 0, 0, 0))

    msgs = [att(0.5, 2.0), nav(0.6), nav(1.0), att(1.4, 40.0), att(2.0, rolled), att(3.0, 40.0), nav(3.6)]
    demand = [r.get("DesRoll") for r in _beats(tmp_path, *msgs).get("ATT")]
    assert demand == ([None, *[pytest.approx(2.0)] * 3] if known else [None] * 4)


def test_a_plane_has_its_throttle_in_percent_as_onboard(tmp_path):
    # 10124: median 0.51 in the tlog, 49 in the .bin of the same flight.
    hud = [(1.0 + i, mav.MAVLink_vfr_hud_message(15, 15, 90, 51, 5.0, 0)) for i in range(5)]
    plane = _beats(tmp_path, *hud, kind=mav.MAV_TYPE_FIXED_WING)
    assert plane.get("CTUN")[0]["ThO"] == 51.0
    assert _beats(tmp_path, *hud).get("CTUN")[0]["ThO"] == 0.51


def test_the_version_message_names_the_firmware_without_a_banner(tmp_path):
    def version(number: int):
        return (
            0.5,
            mav.MAVLink_autopilot_version_message(0, number, 0, 0, 0, [0] * 8, [0] * 8, [0] * 8, 0, 0, 0),
        )

    assert _beats(tmp_path, version(0x040505FF)).meta.firmware_version == "ArduCopter V4.5.5"
    assert _beats(tmp_path, version(0x04070000)).meta.firmware_version == "ArduCopter V4.7.0-dev"
    # Copter's V4.7.4-beta1 sends 128 (ArduCopter/version.h); the number behind "beta" is only in the banner.
    assert _beats(tmp_path, version(0x04070480)).meta.firmware_version == "ArduCopter V4.7.4-beta"
    assert _beats(tmp_path, version(0x030600C0)).meta.firmware_version == "ArduCopter V3.6.0-rc"
    assert _beats(tmp_path, version(0)).meta.firmware_version is None  # 15598_0 sends no number


def test_the_log_lasts_as_long_as_its_heartbeats(tmp_path):
    # 46729_3: attitude for the first 26 s, heartbeats for 1270 s; 12242_1 has one record 12 000 years ahead.
    msgs = [(i * 0.1, mav.MAVLink_attitude_message(i * 100, 0, 0, 0, 0, 0, 0)) for i in range(20)]
    msgs += [(float(i), heartbeat(0, i > 5)) for i in range(60)]
    log = parse_tlog(build_tlog(str(tmp_path / "f.tlog"), msgs))
    assert log.meta.duration_s == 59.0
    assert log.armed_intervals() == [(6.0, 59.0)]
    log = parse_tlog(build_tlog(str(tmp_path / "g.tlog"), [*msgs, (3.8e9, heartbeat(0, True))]))
    assert log.meta.duration_s == 59.0
