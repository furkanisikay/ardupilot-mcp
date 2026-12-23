"""Every check survives a log whose message types are missing, cut short or without readable values."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks import get_checks
from ardupilot_mcp.flight_log import FlightLog, _Table
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.parser import parse_bin
from tests.scenarios.flights import write_flight

_DAMAGE = {
    "gone": lambda n: np.arange(0),
    "one record": lambda n: np.arange(n // 2, n // 2 + 1),
    "two records": lambda n: np.array([0, n - 1]),
    "first half": lambda n: np.arange(n // 2),
    "sparse": lambda n: np.arange(0, n, max(1, n // 25)),
    "no values": np.arange,
}


@pytest.fixture(scope="module")
def flight(tmp_path_factory) -> FlightLog:
    path = str(tmp_path_factory.mktemp("damaged") / "clean.bin")
    write_flight(path, {})
    log = parse_bin(path)
    # The scenario writer logs no rate controller; several checks read it.
    times = log._tables["ATT"].cols["TimeUS"]
    fields = "R RDes ROut P PDes POut Y YDes YOut A ADes AOut".split()
    log._tables["RATE"] = _Table(
        {"TimeUS": times, **{k: np.full(times.size, 0.2) for k in fields}}, times.size
    )
    return log


@pytest.mark.parametrize("damage", _DAMAGE)
def test_no_check_raises_when_a_message_type_is_damaged(flight: FlightLog, damage: str) -> None:
    raised = []
    for mtype, table in flight._tables.items():
        if table.n < 2:
            continue
        keep = _DAMAGE[damage](table.n)
        cols = {k: v[keep] for k, v in table.cols.items() if k != "timestamp"}
        if damage == "no values":
            cols = {
                k: np.full(v.size, np.nan) if k != "TimeUS" and v.dtype.kind == "f" else v
                for k, v in cols.items()
            }
        log = FlightLog(params=flight.params, meta=flight.meta, path=flight.path)
        log._instance_fields = flight._instance_fields
        log._tables = {**flight._tables, mtype: _Table(cols, len(keep), set(table.int_cols))}
        diagnose(log)
        raised += [f"{mtype}: {c.id}: {e}" for c in get_checks() if (e := c.execute(log).error)]
    assert not raised
