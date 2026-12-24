import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ardupilot_mcp import server
from ardupilot_mcp.server import event_snapshot, vehicle_profile
from ardupilot_mcp.snapshot import ROWS
from tests.helpers import build_series, make_flight_log


def _use(monkeypatch, msgs, params=None):
    log = make_flight_log(msgs, params=params or {}, vehicle_type="ArduCopter")
    entry = server._Entry((0, 0, 0), log)
    monkeypatch.setattr(server, "_entry", lambda _p: entry)
    return log


FLIGHT = {
    "ATT": build_series(0.0, 10.0, DesRoll=[0.0] * 200, Roll=[0.0] * 100 + [-60.0] * 100),
    "RCOU": build_series(0.0, 10.0, C1=[1500.0] * 200, C9=[1400.0] * 100 + [1950.0] * 100),
    "BARO": build_series(0.0, 1.0, Alt=[20.0] * 20),
    "MODE": [{"TimeUS": 0, "Mode": 5, "ModeNum": 5}, {"TimeUS": 10_000_000, "Mode": 6, "ModeNum": 6}],
}
PARAMS = {"FRAME_CLASS": 1, "FRAME_TYPE": 1, "SERVO9_FUNCTION": 35, "SERVO1_FUNCTION": 33}


def test_the_table_shows_what_was_asked_what_happened_and_which_output_was_at_its_limit(monkeypatch):
    _use(monkeypatch, FLIGHT, PARAMS)
    table = event_snapshot("x.bin", 10.0, before_s=4.0, after_s=4.0)
    assert len(table.rows) == ROWS and all(len(r) == len(table.columns) for r in table.rows)
    first, last = (dict(zip(table.columns, r, strict=True)) for r in (table.rows[0], table.rows[-1]))
    assert (first["t_s"], first["mode"], first["asked_roll"], first["roll"]) == (6.0, "LOITER", 0.0, 0.0)
    assert (last["mode"], last["roll"], last["motor3"], last["motor1"]) == ("RTL", -60.0, 1950.0, 1500.0)
    # Logged once a second, slower than the rows: the value is held.
    assert first["baro_alt"] == last["baro_alt"] == 20.0
    assert table.sources["motor3"] == "RCOU.C9 (us, front left)"
    assert "volts" not in table.columns  # not logged, so no column
    assert table.basis == "asked for" and [e.name for e in table.events] == ["Mode -> RTL"]


def test_a_value_is_not_held_for_long(monkeypatch):
    _use(monkeypatch, {**FLIGHT, "BARO": build_series(0.0, 1.0, Alt=[20.0] * 8)}, PARAMS)
    table = event_snapshot("x.bin", 10.0, 4.0, 4.0)
    alt = [r[table.columns.index("baro_alt")] for r in table.rows]
    assert alt[0] == 20.0 and alt[-1] is None


def test_without_a_time_or_a_window_it_says_what_is_missing(monkeypatch):
    _use(monkeypatch, {"BARO": build_series(0.0, 1.0, Alt=[0.0] * 5)})
    with pytest.raises(ToolError, match="pass time_s"):
        event_snapshot("x.bin")
    with pytest.raises(ToolError, match="nothing to show"):
        event_snapshot("x.bin", 1.0, 0.0, 0.0)
    with pytest.raises(ToolError, match="0 or more"):
        event_snapshot("x.bin", 1.0, -1.0, 2.0)


def test_the_profile_names_the_outputs(monkeypatch):
    _use(monkeypatch, FLIGHT, PARAMS)
    assert vehicle_profile("x.bin").outputs == {
        "motor1 (front right)": "RCOU.C1",
        "motor3 (front left)": "RCOU.C9",
    }


def _column(table, name):
    return [r[table.columns.index(name)] for r in table.rows]


def test_an_upside_down_craft_and_a_heading_past_north_are_not_averaged_the_other_way(monkeypatch):
    att = build_series(0.0, 10.0, DesRoll=[0.0] * 200, Roll=[-170.0, 170.0] * 100, Yaw=[359.0, 3.0] * 100)
    _use(monkeypatch, {**FLIGHT, "ATT": att})  # forum log 9118_3 read level when it was on its back
    table = event_snapshot("x.bin", 10.0, 4.0, 4.0)
    assert all(abs(v) >= 170.0 for v in _column(table, "roll"))
    assert all(v <= 3.0 or v >= 359.0 for v in _column(table, "yaw"))


def test_the_receiver_in_use_every_battery_and_no_zero_for_a_target_that_is_not_set(monkeypatch):
    def rows(**per_instance):
        n = 100
        return [
            {"TimeUS": int(k * 1e5) + i, "I": i, "Inst": i, **{f: v[i] for f, v in per_instance.items()}}
            for k in range(n)
            for i in (0, 1)
        ]

    msgs = {
        **FLIGHT,
        "GPS": rows(Spd=[1.8, 10.5], U=[0, 1]),  # forum log 9711_0
        "BAT": rows(Volt=[12.0, 44.5], Curr=[0.1, 13.8]),  # forum log 48108_0
        "CTUN": build_series(0.0, 10.0, Alt=[4.1] * 100, DAlt=[0.0] * 100),  # Stabilize asks for no height
    }
    _use(monkeypatch, msgs)
    table = event_snapshot("x.bin", 5.0, 2.0, 2.0)
    assert set(_column(table, "ground_speed")) == {10.5} and table.sources["ground_speed"].endswith(
        "receiver in use"
    )
    assert (_column(table, "amps")[0], _column(table, "amps2")[0]) == (0.1, 13.8)
    assert "asked_alt" not in table.columns and _column(table, "ekf_alt")[0] == 4.1


def test_no_row_after_the_last_record(monkeypatch):
    log = _use(monkeypatch, FLIGHT, PARAMS)
    end = log.meta.duration_s
    assert event_snapshot("x.bin", end, 2.0, 5.0).rows[-1][0] <= end
    with pytest.raises(ToolError, match="nothing was logged there"):
        event_snapshot("x.bin", end + 50.0, 2.0, 2.0)


def test_the_airspeed_says_when_the_autopilot_does_not_use_the_sensor(monkeypatch):
    # 109568_0: the sensor read 2-7 m/s at 18-26 m/s over the ground, with ARSPD_USE 0.
    msgs = {
        **FLIGHT,
        "ARSP": build_series(0.0, 10.0, Airspeed=[4.0] * 200),
        "CTUN": build_series(0.0, 10.0, As=[20.0] * 200),
    }

    def airspeed(messages, use):
        _use(monkeypatch, messages, {**PARAMS, "ARSPD_USE": use})
        table = event_snapshot("x.bin", 10.0)
        return table.rows[0][table.columns.index("airspeed")], table.sources["airspeed"]

    assert airspeed(msgs, 1.0) == (4.0, "ARSP.Airspeed (m/s)")
    value, source = airspeed(msgs, 0.0)
    assert value == 20.0 and source.startswith("CTUN.As") and "ARSPD_USE is 0" in source
    value, source = airspeed({k: v for k, v in msgs.items() if k != "CTUN"}, 0.0)
    assert value == 4.0 and "does not use (ARSPD_USE 0)" in source
