from __future__ import annotations

from ardupilot_mcp.usual_params import MAX_LISTED, unusual_settings
from scripts.gen_usual_params import NOT_FLOWN, table, usual_ranges
from tests.helpers import make_flight_log


def test_a_value_few_craft_have_is_listed():
    def found(kind="copter", defaults=None, **params):
        parm = [{"Name": k, "Value": v, "Default": (defaults or {}).get(k, 0.0)} for k, v in params.items()]
        log = make_flight_log({"PARM": parm}, params=params, vehicle_kind=kind)
        return {s.name: s for s in unusual_settings(log)}

    got = found(ATC_ACCEL_Y_MAX=1000.0, MOT_SPIN_MIN=0.15, COMPASS_DEV_ID=12345.0, NO_SUCH_PARAM=7.0)
    assert list(got) == ["ATC_ACCEL_Y_MAX"]  # 28273_0: far too slow a turn for the craft
    assert all(low > 1000.0 or high < 1000.0 for low, high in got["ATC_ACCEL_Y_MAX"].usual_ranges)
    assert not found(ATC_ACCEL_Y_MAX=1000.0, defaults={"ATC_ACCEL_Y_MAX": 1000.0})  # what this firmware ships
    assert not found(kind="rover", ATC_ACCEL_Y_MAX=1000.0)
    assert not found(ATC_ACCEL_Y_MAX=float("nan"))


def test_the_ranges_hold_what_enough_craft_fly():
    values = {str(n): {10.0} for n in range(60)} | {f"n{n}": {-4.0} for n in range(38)} | {"one": {500.0}}
    assert usual_ranges(values) == [[-5.0, -3.2], [8.0, 12.5]]
    assert usual_ranges({str(n): {0.0} for n in range(40)}) == [[0.0, 0.0]]
    # Two values of one craft side by side are no two craft.
    assert usual_ranges({"a": {10.0, 11.0}, **{str(n): {900.0} for n in range(50)}}) == [[720.0, 1125.0]]


def test_the_table_counts_a_craft_once_and_leaves_out_scattered_values():
    logs = [("a", "copter", {"X": 5.0})] * 200 + [
        (str(n), "copter", {"X": 1.0, "SCATTER": 3.0**n}) for n in range(40)
    ]
    assert table(logs) == {"copter": {"X": [1.0, [0.8, 1.25]]}}


def test_the_most_telling_come_first_and_the_list_is_short(monkeypatch):
    names = ["ATC_A", "ATC_B", "WPNAV_A", "RC7_OPTION", "ZERO", *(f"BATT_{n:02}" for n in range(MAX_LISTED))]
    monkeypatch.setattr(
        "ardupilot_mcp.usual_params._usual", lambda: {"copter": {n: [10.0, [8.0, 12.5]] for n in names}}
    )
    params = dict.fromkeys(names, 1000.0) | {"ATC_A": 30.0, "ATC_B": 40.0, "WPNAV_A": 4.0, "ZERO": 0.0}
    got = [s.name for s in unusual_settings(make_flight_log({}, params=params, vehicle_kind="copter"))]
    # The furthest of each family, then the second of one, then what is set to taste however far off it is.
    assert got[:5] == ["ZERO", "ATC_B", "WPNAV_A", "ATC_A", "BATT_00"]
    assert len(got) == MAX_LISTED


def test_a_code_is_no_more_like_its_neighbour_than_like_any_other():
    logs = [(str(n), "copter", {"FRAME_CLASS": 1.0, "X": 7.0}) for n in range(99)] + [
        ("odd", "copter", {"FRAME_CLASS": 7.0, "X": 6.0})
    ]
    got = table([*logs, *((f"o{n}", "copter", {"FRAME_CLASS": 8.0}) for n in range(9))])["copter"]
    assert got["FRAME_CLASS"] == [1.0, [1.0, 1.0], [8.0, 8.0]]
    assert got["X"][1][0] < 6.0  # a quantity is close to one nearby


def test_the_filters_of_the_imu_are_settings_and_its_calibration_is_not():
    assert not any(
        NOT_FLOWN.search(n)
        for n in ("INS_GYRO_FILTER", "INS_ACCEL_FILTER", "INS_GYRO_RATE", "SERVO_BLH_POLES")
    )
    assert all(
        NOT_FLOWN.search(n)
        for n in ("INS_GYROFFS_X", "INS_GYR2OFFS_Y", "INS_ACC3SCAL_Z", "INS_ACC1_CALTEMP", "INS_ACC_ID")
    )


def test_class_zero_of_a_quadplane_is_a_quad():
    log = make_flight_log({}, params={"Q_FRAME_CLASS": 0.0}, vehicle_kind="plane")  # forum log 17512_0
    assert unusual_settings(log) == []
