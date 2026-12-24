from __future__ import annotations

from ardupilot_mcp.usual_params import unusual_settings
from scripts.gen_usual_params import table, usual_ranges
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
