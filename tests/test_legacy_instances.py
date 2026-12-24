"""Pre-4.1 per-instance messages (IMU2, MAG2, NKF6, NK11, ...) folded into their base name."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.ekf import EKFCheck
from ardupilot_mcp.checks.timing import TimingCheck
from ardupilot_mcp.parser import parse_bin
from ardupilot_mcp.profile import build_profile
from tests.helpers import build_series, make_flight_log
from tests.synth_bin import build_bin


def _imu(t0: float, gyr: float, n: int = 4) -> list[dict]:
    return build_series(t0, 10.0, GyrX=[gyr] * n, GyrY=[0.0] * n, GyrZ=[0.0] * n)


def test_secondary_imus_become_instances_in_time_order():
    log = make_flight_log({"IMU": _imu(0.0, 1.0), "IMU2": _imu(0.05, 2.0), "IMU3": _imu(0.02, 3.0)})
    assert log.merged_legacy == {"IMU": ["IMU", "IMU2", "IMU3"]}
    assert log.instance_field("IMU") == "I"
    assert log.instances("IMU") == [0, 1, 2]
    assert list(log.series("IMU", "GyrX", instance=1)[1]) == [2.0] * 4
    t, _ = log.series("IMU", "GyrX")
    assert np.all(np.diff(t) >= 0)  # interleaved by time, as 4.1+ logs them
    # The member tables stay available under their own names, counted once under the base.
    assert log.count("IMU2") == 4
    counts = log.message_counts()
    assert counts["IMU"] == 12 and "IMU2" not in counts


def test_ekf_cores_fold_from_their_numbered_messages():
    ratios = {"SV": [0.1] * 3, "SP": [0.1] * 3, "SH": [0.1] * 3, "SM": [0.1] * 3, "PI": [0] * 3}
    log = make_flight_log(
        {
            "NKF4": build_series(0.0, 10.0, **ratios),
            "NKF9": build_series(0.0, 10.0, **ratios),  # core 1
            "NK14": build_series(0.0, 10.0, **ratios),  # core 2 (4.0)
        }
    )
    assert log.instances("NKF4") == [0, 1, 2]
    assert log.instance_field("NKF4") == "C"


def test_a_modern_log_is_left_alone():
    # 4.1+ already carries the instance field; an unrelated IMU2 must not be folded in.
    imu = [{**r, "I": 0} for r in _imu(0.0, 1.0)]
    log = make_flight_log({"IMU": imu, "IMU2": _imu(0.0, 2.0)})
    assert log.merged_legacy == {}
    assert log.count("IMU") == 4


def test_a_member_with_other_fields_is_not_merged():
    other = build_series(0.0, 10.0, GyrX=[1.0] * 4, Extra=[0.0] * 4)
    log = make_flight_log({"IMU": _imu(0.0, 1.0), "IMU2": other})
    assert log.merged_legacy == {}
    assert log.instances("IMU") == [0]


def test_esc_telemetry_of_4_0_folds_and_that_of_3_6_does_not():
    def log(firmware):
        esc = {"RPM": [100.0] * 3, "Temp": [40.0] * 3}
        tables = {f"ESC{k}": build_series(0.0, 10.0, **esc) for k in (1, 2)}
        return make_flight_log(tables, vehicle_kind="copter", firmware_version=firmware)

    assert log("ArduCopter V4.0.7 (0bb18a15)").instances("ESC") == [0, 1]
    assert not log("ArduCopter V3.6.8 (2f409678)").has("ESC")  # its RPM is still the raw telemetry value


def test_a_missing_middle_member_keeps_the_instance_numbers():
    # IMU3 without IMU2: the third IMU is still instance 2.
    log = make_flight_log({"IMU": _imu(0.0, 1.0), "IMU3": _imu(0.0, 3.0)})
    assert log.instances("IMU") == [0, 2]


def test_parsed_legacy_log_feeds_the_checks_per_instance(tmp_path):
    msgs: list[tuple[str, dict]] = []
    for i in range(30):
        t = int(i * 100_000)
        msgs.append(("XKF4", {"TimeUS": t, "SV": 0.1, "SP": 0.1, "SH": 0.1, "SM": 0.1, "SVT": 0.1}))
        msgs.append(("XKF9", {"TimeUS": t, "SV": 1.5, "SP": 0.1, "SH": 0.1, "SM": 0.1, "SVT": 0.1}))
        msgs.append(("IMU", {"TimeUS": t, "GyrX": 0.0, "AccZ": -9.8}))
        msgs.append(("IMU2", {"TimeUS": t, "GyrX": 0.0, "AccZ": -9.8}))
    log = parse_bin(build_bin(str(tmp_path / "legacy.bin"), msgs, firmware="APM:Copter V3.5.7 (synthetic)"))
    assert log.instances("IMU") == [0, 1]
    assert log.instances("XKF4") == [0, 1]
    findings = EKFCheck().run(log)
    # Core 1's velocity ratio was over 1.0; it is reported for that core.
    assert any("(core 1)" in f.title and "velocity" in f.title for f in findings)


def test_a_field_that_is_float_in_one_member_is_not_truncated():
    imu = build_series(0.0, 10.0, GyrX=[1.0] * 3, T=[25, 25, 25])
    imu2 = build_series(0.05, 10.0, GyrX=[2.0] * 3, T=[25.7, 25.7, 25.7])
    log = make_flight_log({"IMU": imu, "IMU2": imu2})
    assert [r["T"] for r in log.get("IMU", 1)] == [25.7] * 3


def test_a_second_pack_does_not_set_the_cell_count():
    main = build_series(0.0, 1.0, Volt=[16.8] * 20, Curr=[5.0] * 20)  # 4S
    payload = build_series(0.0, 1.0, Volt=[25.2] * 20, Curr=[1.0] * 20)  # 6S
    log = make_flight_log({"BAT": main, "BAT2": payload})
    assert build_profile(log).battery_cells == 4


def test_a_gap_in_the_primary_imu_is_not_hidden_by_the_secondary():
    n = 100
    primary = build_series(0.0, 10.0, GyrX=[0.0] * n)
    primary = [r for r in primary if not 4_000_000 <= r["TimeUS"] < 7_000_000]  # 3 s dropout
    log = make_flight_log({"IMU": primary, "IMU2": build_series(0.0, 10.0, GyrX=[0.0] * n)})
    assert log.instances("IMU") == [0, 1]
    assert any("gap" in f.title.lower() for f in TimingCheck().run(log))


def test_a_copter_3_3_log_gets_the_later_names_and_scales():
    n = 20
    old = {
        "MSG": [{"TimeUS": 0, "Message": "Frame: QUAD"}],
        "RCOU": build_series(0.0, 10.0, Ch1=[1500] * n, Ch2=[1600] * n, Ch3=[1500] * n, Ch4=[1500] * n),
        "CTUN": build_series(0.0, 10.0, ThrIn=[550] * n, ThrOut=[440] * n),
        "RATE": build_series(
            0.0, 10.0, ROut=[-2500.0] * n, POut=[0.0] * n, YOut=[4500.0] * n, AOut=[440.0] * n
        ),
    }
    log = make_flight_log(old, params={"FRAME": 1.0})
    assert log.fields("RCOU")[1:] == ["C1", "C2", "C3", "C4"] and log.series("RCOU", "C2")[1][0] == 1600
    assert (log.series("CTUN", "ThI")[1][0], log.series("CTUN", "ThO")[1][0]) == (0.55, 0.44)
    assert [log.series("RATE", k)[1][0] for k in ("ROut", "YOut", "AOut")] == [-0.5, 1.0, 0.44]
    assert log.frame() == (1, 1)
    assert make_flight_log({}, params={"FRAME": 1.0}).frame() == (None, 1)  # no "Frame:" message: unknown


def test_a_current_log_and_a_plane_keep_their_fields():
    plane = make_flight_log({"CTUN": build_series(0.0, 10.0, ThrOut=[45.0] * 5)}, vehicle_kind="plane")
    assert plane.fields("CTUN")[1:] == ["ThrOut"]
    rate = {k: [1.2] * 5 for k in ("ROut", "POut", "YOut", "AOut")}
    log = make_flight_log(
        {"RATE": build_series(0.0, 10.0, **rate)}, params={"FRAME_CLASS": 2.0, "FRAME_TYPE": 0.0}
    )
    assert log.series("RATE", "YOut")[1][0] == 1.2 and log.frame() == (2, 0)
    rate = {k: [1.2] * 19 + [5e30] for k in rate}  # one damaged record: 145787_1
    log = make_flight_log({"RATE": build_series(0.0, 10.0, **rate)})
    assert log.series("RATE", "YOut")[1][0] == 1.2


def test_a_heli_built_before_frame_class_is_a_heli(tmp_path):
    msgs = [
        ("MSG", {"TimeUS": 0, "Message": "Frame: HELI"}),
        ("PARM", {"TimeUS": 0, "Name": "FRAME", "Value": 0.0}),
    ]
    log = parse_bin(build_bin(str(tmp_path / "heli.bin"), msgs, firmware="APM:Copter V3.4.6 (synthetic)"))
    assert log.meta.vehicle_kind == "heli"


def test_plane_4_0_and_older_throttle_and_airspeed_get_the_later_names():
    n = 5
    ctun = build_series(0.0, 10.0, NavRoll=[0.0] * n, ThrOut=[45] * n, ThrDem=[50] * n, Aspd=[18.0] * n)
    qtun = build_series(0.0, 10.0, AngBst=[0.1] * n, ThrOut=[0.4] * n)
    log = make_flight_log({"CTUN": ctun, "QTUN": qtun}, vehicle_kind="plane")
    assert [log.series("CTUN", k)[1][0] for k in ("ThO", "ThD", "As")] == [45.0, 50.0, 18.0]
    assert log.series("QTUN", "ThO")[1][0] == 0.4
    # An early QuadPlane's 0-1000 must not be read as a share.
    log = make_flight_log({"QTUN": build_series(0.0, 10.0, ThrOut=[400.0] * n)}, vehicle_kind="plane")
    assert "ThO" not in log.fields("QTUN")


def test_only_the_int16_battery_record_is_in_hundredths():
    n = 5
    solo = build_series(0.0, 10.0, Volt=[1650] * n, Curr=[97] * n, Vcc=[5000] * n)
    log = make_flight_log({"CURR": solo})
    assert (log.series("CURR", "Volt")[1][0], log.series("CURR", "Curr")[1][0]) == (16.5, 0.97)
    later = build_series(0.0, 10.0, Volt=[16.5] * n, Curr=[12.0] * n)
    log = make_flight_log({"CURR": later})
    assert (log.series("CURR", "Volt")[1][0], log.series("CURR", "Curr")[1][0]) == (16.5, 12.0)
