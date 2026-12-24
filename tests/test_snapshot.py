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


def _table(monkeypatch, msgs):
    log = make_flight_log(msgs, vehicle_kind="plane")
    entry = server._Entry((0, 0, 0), log)
    monkeypatch.setattr(server, "_entry", lambda _p: entry)
    table = event_snapshot("x.bin", 10.0, 4.0, 4.0)
    return table, lambda name: [r[table.columns.index(name)] for r in table.rows]


def test_a_mode_without_a_target_shows_none(monkeypatch):
    # Forum log 48430_0: MANUAL keeps the 45 deg of the mode before in ATT.DesRoll.
    att = build_series(0.0, 10.0, DesRoll=[45.0] * 200, Roll=[-60.0] * 200)
    modes = [{"TimeUS": 0, "Mode": 15, "ModeNum": 15}, {"TimeUS": 10_000_000, "Mode": 0, "ModeNum": 0}]
    table, column = _table(monkeypatch, {"ATT": att, "MODE": modes})
    assert (
        column("asked_roll")[0] == 45.0 and column("asked_roll")[-1] is None and column("roll")[-1] == -60.0
    )
    assert "empty in MANUAL" in table.sources["asked_roll"]


def test_a_value_logged_slower_than_the_rows_says_so(monkeypatch):
    # Forum log 25282_0: the current once a second beside a throttle that changed within it.
    bat = build_series(0.0, 1.0, Volt=[12.0] * 20, Curr=[25.0] * 20)
    msgs = {"BAT": bat, "ATT": build_series(0.0, 10.0, Roll=[0.0] * 200)}
    table, _ = _table(monkeypatch, msgs)
    assert "logged every 1.0 s" in table.sources["amps"] and "logged every" not in table.sources["roll"]


def test_query_timeseries_names_the_outputs_in_use_when_the_asked_ones_drive_nothing(monkeypatch):
    # Forum log 41928_0: a quad on outputs 11 to 14.
    rcou = build_series(0.0, 10.0, C1=[0.0] * 50, C9=[1500.0] * 50)
    log = _use(monkeypatch, {"RCOU": rcou}, {"FRAME_CLASS": 1, "FRAME_TYPE": 1, "SERVO9_FUNCTION": 33})
    assert log.has("RCOU")
    assert "motor1 C9" in server.query_timeseries("x.bin", "RCOU", ["C1"]).note
    assert server.query_timeseries("x.bin", "RCOU", ["C1", "C9"]).note is None
    # The motors' own outputs before the arming are 0 too.
    _use(monkeypatch, {"RCOU": rcou}, {"FRAME_CLASS": 1, "FRAME_TYPE": 1, "SERVO1_FUNCTION": 33})
    assert server.query_timeseries("x.bin", "RCOU", ["C1"]).note is None


def test_the_sources_say_what_a_target_does_not_show(monkeypatch):
    zero, n = [0.0] * 200, 200
    att = build_series(0.0, 10.0, DesRoll=zero, DesPitch=zero, DesYaw=[90.0] * n, Yaw=[80.0] * n)
    tecs = build_series(0.0, 10.0, hdem=[8.0 - 0.1 * k for k in range(n)])
    table, _ = _table(
        monkeypatch, {"ATT": att, "TECS": tecs, "MODE": [{"TimeUS": 0, "Mode": 2, "ModeNum": 2}]}
    )
    assert (
        "0 in STABILIZE" in table.sources["asked_roll"] and "0 in STABILIZE" in table.sources["asked_pitch"]
    )
    assert "below the ground in a landing flare" in table.sources["asked_alt"]
    assert "kept near yaw" in table.sources["asked_yaw"]


def test_an_output_set_to_a_motor_the_frame_does_not_have_drives_nothing():
    # Forum log 132001_0: a quad with outputs 5 to 8 still set to motors 5 to 8.
    from ardupilot_mcp.snapshot import output_channels

    params = {f"SERVO{n}_FUNCTION": 32.0 + n for n in range(1, 9)}
    log = make_flight_log({}, params={"FRAME_CLASS": 1} | params, vehicle_kind="copter")
    assert list(output_channels(log)) == ["motor1", "motor2", "motor3", "motor4"]
    log = make_flight_log({}, params={"FRAME_CLASS": 3} | params, vehicle_kind="copter")
    assert len(output_channels(log)) == 8
