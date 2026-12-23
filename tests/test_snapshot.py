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
