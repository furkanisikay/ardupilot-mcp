"""Every check survives a log whose message types are missing, cut short or without readable values."""

from __future__ import annotations

import numpy as np
import pytest

from ardupilot_mcp.checks import get_checks
from ardupilot_mcp.flight_log import FlightLog, LogMeta, _Table
from ardupilot_mcp.model import CheckStatus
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


def test_no_check_raises_when_the_clock_stands_still(flight: FlightLog) -> None:
    columns = {
        m: {k: np.full(t.n, 5_000_000) if k == "TimeUS" else v for k, v in t.cols.items() if k != "timestamp"}
        for m, t in flight._tables.items()
    }
    report = diagnose(FlightLog(columns=columns, params=flight.params, meta=LogMeta(vehicle_kind="copter")))
    assert [r.check_id for r in report.results if r.status == CheckStatus.ERROR] == []


def test_a_number_column_that_became_text_does_not_stop_the_log_from_loading() -> None:
    # One flipped byte in an FMT record; every tool then failed on the whole log.
    n = 20
    text = np.array(["x"] * n, dtype=object)
    t = np.arange(n) * 100_000
    columns = {
        "QTUN": {"TimeUS": t, "ThrOut": text},
        "RATE": {"TimeUS": t, **dict.fromkeys("R P Y RDes PDes YDes ROut POut YOut AOut".split(), text)},
        "IMU": {"TimeUS": t, "I": text, **dict.fromkeys(("GyrX", "GyrY", "GyrZ"), text)},
    }
    log = FlightLog(columns=columns)
    assert log.instances("IMU") == [0] and log.series("RATE", "R")[0].size == 0


def test_an_instance_number_that_became_nan_counts_as_one_instance() -> None:
    t = np.arange(20) * 100_000
    log = FlightLog(columns={"IMU": {"TimeUS": t, "I": np.full(20, np.nan), "GyrX": np.zeros(20)}})
    assert log.instances("IMU") == [0]


def test_the_barometer_check_survives_a_repeated_gps_time() -> None:
    n = 300
    t = np.arange(n) * 200_000
    t[151] = t[150]
    throttle = 0.5 + 0.3 * np.sin(np.arange(n))
    log = FlightLog(
        columns={
            "GPS": {"TimeUS": t, "Alt": np.full(n, 50.0), "Status": np.full(n, 3)},
            "BARO": {"TimeUS": t, "Alt": 50 + 10 * throttle},
            "CTUN": {"TimeUS": t, "ThO": throttle},
        },
        meta=LogMeta(vehicle_kind="copter"),
    )
    (check,) = [c for c in get_checks() if c.id == "baro"]
    assert check.execute(log).error is None
