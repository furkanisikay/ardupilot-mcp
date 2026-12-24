"""Tests for the MCP tool layer (calling the tool functions directly)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ardupilot_mcp.model import (
    CheckCatalog,
    DiagnosisReport,
    EventTimeline,
    LogSummary,
    ParamResult,
    TimeseriesResult,
)
from ardupilot_mcp.orchestrator import diagnose
from ardupilot_mcp.parser import _extract_max_alt, parse_bin
from ardupilot_mcp.server import (
    analyze_log,
    get_params,
    list_checks,
    list_events,
    load_param_file,
    log_summary,
    query_timeseries,
)
from tests.helpers import build_series, make_flight_log
from tests.synth_bin import build_bin


@pytest.fixture
def sample_log(tmp_path):
    msgs = []
    for i in range(40):
        t = i * 0.05
        msgs.append(
            (
                "VIBE",
                {
                    "TimeUS": int(t * 1e6),
                    "VibeX": 10,
                    "VibeY": 10,
                    "VibeZ": 70,
                    "Clip0": i * 5,
                    "Clip1": 0,
                    "Clip2": 0,
                },
            )
        )
        msgs.append(
            (
                "GPS",
                {
                    "TimeUS": int(t * 1e6),
                    "Status": 3,
                    "NSats": 12,
                    "HDop": 0.8,
                    "Alt": 30.0,
                    "Spd": 1.0,
                    "Yaw": 0.0,
                },
            )
        )
    msgs.append(("MODE", {"TimeUS": 0, "Mode": 0, "ModeNum": 0, "Rsn": 1}))
    msgs.append(("ERR", {"TimeUS": 500_000, "Subsys": 6, "ECode": 1}))
    p = str(tmp_path / "s.bin")
    build_bin(
        p,
        msgs,
        params={"INS_HNTCH_ENABLE": 1.0, "INS_HNTCH_FREQ": 80.0, "ATC_RAT_RLL_P": 0.135},
        firmware="ArduCopter V4.5.7 (synthetic)",
    )
    return p


def test_analyze_log_returns_report_with_findings(sample_log):
    rep = analyze_log(sample_log)
    assert isinstance(rep, DiagnosisReport)
    assert rep.critical_count >= 1
    assert any(f.check_id == "vibration" for f in rep.findings)


def test_log_summary(sample_log):
    s = log_summary(sample_log)
    assert isinstance(s, LogSummary)
    assert s.vehicle_type == "ArduCopter"
    assert "VIBE" in s.available_messages


def test_list_events_and_filter(sample_log):
    tl = list_events(sample_log)
    assert isinstance(tl, EventTimeline)
    assert any(e.kind == "ERR" for e in tl.events)
    only_err = list_events(sample_log, kinds=["ERR"])
    assert only_err.events and all(e.kind == "ERR" for e in only_err.events)


def test_query_timeseries_downsamples(sample_log):
    ts = query_timeseries(sample_log, "VIBE", ["VibeZ"], max_points=10)
    assert isinstance(ts, TimeseriesResult)
    assert ts.sample_count == 40
    assert ts.downsampled is True
    assert len(ts.times_s) <= 10
    assert len(ts.series["VibeZ"]) == len(ts.times_s)


def test_a_thinned_series_keeps_its_peaks(tmp_path):
    from ardupilot_mcp.server import _envelope

    n = 4000
    volt, amp = [16.0] * n, [10.0] * n
    volt[1237], amp[2741] = 11.8, 90.0  # 142574_0: one sample at 11.8 V read as 22.5 V
    msgs = [
        ("BAT", {"TimeUS": i * 100_000, "Volt": v, "Curr": a})
        for i, (v, a) in enumerate(zip(volt, amp, strict=True))
    ]
    build_bin(str(tmp_path / "b.bin"), msgs)
    ts = query_timeseries(str(tmp_path / "b.bin"), "BAT", ["Volt", "Curr"], max_points=50)
    assert len(ts.times_s) <= 50 and ts.times_s == sorted(ts.times_s)
    assert min(ts.series["Volt"]) == pytest.approx(11.8) and max(ts.series["Curr"]) == 90.0
    assert ts.times_s[ts.series["Curr"].index(90.0)] == 274.1  # each row is one real record
    assert "do not average" in (ts.note or "")
    # Fewer points than extremes, and a column without a number.
    assert _envelope([np.arange(9.0), -np.arange(9.0)], 9, 1).tolist() == [0]
    assert _envelope([np.full(9, np.nan)], 9, 4).tolist() == [0]


def test_events_name_the_new_ekf_core_and_unknown_kinds_are_refused(tmp_path):
    msgs = [
        ("ERR", {"TimeUS": 1_000_000 * (i + 1), "Subsys": 24, "ECode": core}) for i, core in enumerate((1, 0))
    ]
    build_bin(str(tmp_path / "e.bin"), msgs)
    names = [e.name for e in list_events(str(tmp_path / "e.bin"), kinds=["err"]).events]
    assert names == [f"EKF_PRIMARY: primary EKF core changed to {core}" for core in (1, 0)]
    with pytest.raises(ToolError, match="unknown kinds .*ERROR.*ERR"):
        list_events(str(tmp_path / "e.bin"), kinds=["ERROR"])


def test_a_parameter_search_that_finds_nothing_says_how_to_search(sample_log):
    assert "'*HOVER*'" in (get_params(sample_log, "HOVER").note or "")


def test_the_highest_altitude_is_that_of_the_armed_time():
    # 83360_0: the EKF height drifted to 30 m on the ground; the flight reached 15 m above where it armed.
    arm = [{"TimeUS": 5_000_000, "ArmState": 1}, {"TimeUS": 8_000_000, "ArmState": 0}]
    pos = build_series(0.0, 10.0, RelHomeAlt=[30.0] * 40 + [0.0] * 20 + [15.0] * 40)
    assert _extract_max_alt(make_flight_log({"POS": pos, "ARM": arm})) == 15.0
    assert _extract_max_alt(make_flight_log({"POS": pos})) == 30.0  # nothing says when it was armed


def test_query_timeseries_max_points_zero_means_full_resolution(sample_log):
    ts = query_timeseries(sample_log, "VIBE", ["VibeZ"], max_points=0)
    assert ts.downsampled is False
    assert len(ts.times_s) == ts.sample_count == 40


def test_query_timeseries_missing_type(sample_log):
    ts = query_timeseries(sample_log, "NOPE", ["X"])
    assert ts.times_s == [] and "not present" in (ts.note or "")


def test_get_params_glob(sample_log):
    pr = get_params(sample_log, "INS_HNTCH_*")
    assert isinstance(pr, ParamResult)
    assert set(pr.params) == {"INS_HNTCH_ENABLE", "INS_HNTCH_FREQ"}
    assert pr.matched == 2


def test_list_checks_includes_vibration():
    cat = list_checks()
    assert isinstance(cat, CheckCatalog)
    ids = {c.check_id for c in cat.checks}
    assert "vibration" in ids
    assert cat.total >= 1


def test_a_path_that_is_no_log_says_what_is_wrong(tmp_path):
    # The SDK hides the text of any other exception, so the client only read "Error executing tool analyze_log".
    empty, text = tmp_path / "empty.bin", tmp_path / "text.bin"
    empty.touch()
    text.write_text("hello world\n" * 50)
    for path, said in [
        ("nope_does_not_exist.bin", "log file not found: .*nope_does_not_exist.bin"),
        ("", "no path given"),
        (str(tmp_path), "is a folder"),
        (os.devnull, "not a regular file|not found"),
        (str(empty), "is empty"),
        (str(text), "contains no DataFlash records"),
    ]:
        with pytest.raises(ToolError, match=said):
            analyze_log(path)
    with pytest.raises(ToolError, match="parameter file not found"):
        load_param_file("nope.param")


def test_a_file_the_server_may_not_read_says_so(sample_log, monkeypatch):
    from ardupilot_mcp import server

    def refuse(path):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(server, "_CACHE", server.OrderedDict())
    monkeypatch.setattr(server, "parse_bin", refuse)
    monkeypatch.setattr(server, "parse_param_file", refuse)
    for tool in (analyze_log, load_param_file):
        with pytest.raises(ToolError, match="Permission denied"):
            tool(sample_log)


def test_query_timeseries_never_answers_with_more_than_a_client_can_take(sample_log, monkeypatch):
    from ardupilot_mcp import server

    monkeypatch.setattr(server, "_MAX_VALUES", 20)
    for asked in (0, 1000):
        ts = query_timeseries(sample_log, "VIBE", ["VibeZ"], max_points=asked)
        assert 0 < len(ts.times_s) <= 10 and ts.downsampled and ts.sample_count == 40
        assert "narrow start_s/end_s" in (ts.note or "")


def test_query_timeseries_writes_a_sample_as_it_was_logged():
    import numpy as np

    from ardupilot_mcp.server import _json_numbers

    values = np.array([float(np.float32(0.02)), 0.1 + 0.2, float("nan"), 1e300, 1500.0, 42118208.0])
    assert _json_numbers(values) == [0.02, 0.1 + 0.2, None, 1e300, 1500.0, 42118208.0]


# ---- query_timeseries: instances and alignment (in-memory logs) ----


@pytest.fixture
def mem_log(monkeypatch):
    from ardupilot_mcp import server
    from tests.helpers import build_series, interleave_instances, make_flight_log

    vibe = interleave_instances(
        "IMU",
        {
            0: build_series(0.0, 10.0, VibeX=[1.0] * 20, Clip=[0] * 20),
            1: build_series(0.0, 10.0, VibeX=[9.0] * 20, Clip=[0] * 20),
        },
    )
    att = build_series(0.0, 10.0, Roll=list(range(10)))
    del att[3]["Roll"]  # one record without the field
    log = make_flight_log({"VIBE": vibe, "ATT": att})
    monkeypatch.setattr(server, "_load", lambda _p: log)
    return log


def test_timeseries_returns_one_instance(mem_log):
    r = query_timeseries("x.bin", "VIBE", ["VibeX"])
    assert r.available_instances == [0, 1]
    assert r.instance == 0
    assert set(r.series["VibeX"]) == {1.0}
    r1 = query_timeseries("x.bin", "VIBE", ["VibeX"], instance=1)
    assert set(r1.series["VibeX"]) == {9.0}
    assert len(r1.times_s) == 20


def test_timeseries_stays_aligned_and_windowed_with_missing_field(mem_log):
    r = query_timeseries("x.bin", "ATT", ["Roll"], start_s=0.2, end_s=0.5)
    assert r.times_s == pytest.approx([0.2, 0.3, 0.4, 0.5])
    assert r.series["Roll"] == [2.0, None, 4.0, 5.0]


def test_timeseries_reports_unknown_field(mem_log):
    r = query_timeseries("x.bin", "ATT", ["Nope"])
    assert r.note and "Nope" in r.note and "Roll" in r.note
    assert set(r.series["Nope"]) == {None}


def test_report_lists_each_finding_once(sample_log):
    rep = diagnose(parse_bin(sample_log))
    assert all(r.findings == [] for r in rep.results)
    assert sum(r.finding_count for r in rep.results) == len(rep.findings)
    # The tool leaves out the checks that ran: 4 KB that say nothing, and the cached report keeps them.
    assert analyze_log(sample_log).results == []
    assert analyze_log(sample_log).findings == rep.findings


def test_incident_timeline_reuses_the_cached_diagnosis(monkeypatch, tmp_path):
    from ardupilot_mcp import server
    from tests.helpers import build_series, make_flight_log

    path = tmp_path / "x.bin"
    path.write_bytes(b"x")
    log = make_flight_log({"ATT": build_series(0.0, 5.0, Roll=[0.0] * 10)})
    calls = []
    monkeypatch.setattr(server, "parse_bin", lambda _p: log)
    monkeypatch.setattr(server, "_CACHE", server.OrderedDict())
    real = server.diagnose
    monkeypatch.setattr(server, "diagnose", lambda lg: calls.append(1) or real(lg))
    server.analyze_log(str(path))
    server.incident_timeline(str(path))
    server.incident_timeline(str(path))
    assert len(calls) == 1


def test_version_flag_prints_the_version_without_starting_the_server(capsys):
    from ardupilot_mcp import __version__
    from ardupilot_mcp.__main__ import main

    main(["--version"])
    assert capsys.readouterr().out.strip() == f"ardupilot-mcp {__version__}"


def test_list_events_skips_a_corrupt_record(monkeypatch):
    from ardupilot_mcp import server
    from tests.helpers import make_flight_log

    log = make_flight_log(
        {
            "ERR": [
                {"TimeUS": 1_000_000, "Subsys": "x", "ECode": 1},
                {"TimeUS": 1_100_000, "Subsys": 3, "ECode": float("inf")},
                {"TimeUS": 1_200_000, "ECode": 2},
                {"TimeUS": 2_000_000, "Subsys": 3, "ECode": 2},
                {"TimeUS": 3_000_000, "Subsys": 10, "ECode": 0},
            ],
            "EV": [{"TimeUS": 1_000_000, "Id": float("nan")}],
        }
    )
    monkeypatch.setattr(server, "_load", lambda _p: log)
    names = [e.name for e in list_events("x.bin").events]
    assert names == ["COMPASS error (ECode 2: no reading)", "FLIGHT_MODE: could not switch to STABILIZE"]


def test_list_events_says_who_gave_a_command(monkeypatch):
    from ardupilot_mcp import server
    from tests.helpers import make_flight_log

    def rec(t, **fields):
        return {"TimeUS": int(t * 1e6), **fields}

    log = make_flight_log(
        {
            "ARM": [rec(1, ArmState=1, Method=2, Forced=0), rec(9, ArmState=0, Method=1, Forced=1)],
            "MODE": [rec(1.5, ModeNum=5, Rsn=1), rec(3, ModeNum=9, Rsn=2)],
            "AUXF": [
                rec(4, function=65, pos=2, source=1, result=1),
                rec(5, function=9, pos=2, source=1, result=1),
                rec(5.5, function=154, pos=0, source=1, result=1),
            ],
            "MAVC": [
                rec(6, Cmd=176, P1=1.0, P2=4.0, Res=0),
                rec(7, Cmd=512, P1=0.0, P2=0.0, Res=0),
                rec(8, Cmd=400, P1=0.0, P2=0.0, Res=4),
                rec(8.9, Cmd=400, P1=0.0, P2=21196.0, Res=0),
            ],
        },
        vehicle_kind="copter",
    )
    monkeypatch.setattr(server, "_load", lambda _p: log)
    assert [e.name for e in list_events("x.bin").events] == [
        "Armed (by RC switch)",
        "Mode -> LOITER (by pilot)",
        "Mode -> LAND (by ground station or companion computer)",
        "GPS disable HIGH (by RC switch)",
        "ArmDisarm with AirMode LOW (by RC switch)",
        "MAVLink command: mode GUIDED (done)",
        "MAVLink command: disarm (failed)",
        "MAVLink command: disarm, forced (done)",
        "Disarmed (by MAVLink command), forced",
    ]
    assert [e.kind for e in list_events("x.bin", kinds=["auxf"]).events] == ["AUXF", "AUXF"]

    # Each arming stands for itself; a command sent again and again and a switch that flutters are folded.
    msgs = {
        "ARM": [rec(t, ArmState=t % 2, Method=2, Forced=0) for t in range(1, 11)],
        "MAVC": [rec(t, Cmd=176, P1=1.0, P2=4.0, Res=0) for t in range(20, 25)],
        "AUXF": [rec(t, function=65, pos=2, source=1, result=1) for t in range(30, 35)],
    }
    log = make_flight_log(msgs, vehicle_kind="copter")
    kinds = [e.kind for e in list_events("x.bin").events]
    assert (kinds.count("ARM"), kinds.count("MAVC"), kinds.count("AUXF")) == (10, 3, 3)


def test_list_events_folds_what_repeats_and_says_what_a_code_means(monkeypatch):
    from ardupilot_mcp import server
    from tests.helpers import make_flight_log

    second = 1_000_000
    log = make_flight_log(
        {
            "ERR": [{"TimeUS": i * second, "Subsys": 9, "ECode": 3 * (i % 2)} for i in range(1, 11)],
            "MSG": [{"TimeUS": (20 + i) * second, "Message": f"AutoTune: P {i}.5"} for i in range(6)],
            "MODE": [{"TimeUS": (30 + i) * second, "Mode": 5, "ModeNum": 5} for i in range(5)],
        }
    )
    monkeypatch.setattr(server, "_load", lambda _p: log)
    found = list_events("x.bin")
    assert found.total == 21 and [e.kind for e in found.events].count("MODE") == 5
    breach = [e for e in found.events if e.name.startswith("FAILSAFE_FENCE error")]
    assert breach[0].name == "FAILSAFE_FENCE error (ECode 3: maximum altitude and circle breached)"
    assert (len(breach), breach[-1].more, breach[-1].last_s) == (3, 2, 8.0)
    tuned = list_events("x.bin", contains="autotune")
    assert (len(tuned.events), tuned.events[-1].more, tuned.total) == (3, 3, 6)
    assert [e.more for e in list_events("x.bin", ["MSG"], 22, 24).events] == [0, 0, 0]


def test_recommend_tuning_accepts_an_area_with_spaces(mem_log):
    from ardupilot_mcp.server import recommend_tuning

    report = recommend_tuning("x.bin", " notch ")
    assert not any("unknown tuning area" in n for n in report.notes)


def test_a_log_that_fails_to_parse_evicts_no_cached_log(monkeypatch, tmp_path):
    from ardupilot_mcp import server
    from tests.helpers import make_flight_log

    paths = {name: tmp_path / f"{name}.bin" for name in ("a", "b", "c")}
    for p in paths.values():
        p.write_bytes(b"x")

    def parse(path):
        if path.endswith("c.bin"):
            raise ValueError("corrupt log")
        return make_flight_log({})

    monkeypatch.setattr(server, "parse_bin", parse)
    monkeypatch.setattr(server, "_CACHE", server.OrderedDict())
    server._entry(str(paths["a"]))
    server._entry(str(paths["b"]))
    with pytest.raises(ToolError, match="corrupt log"):
        server._entry(str(paths["c"]))
    assert [os.path.basename(k) for k in server._CACHE] == ["a.bin", "b.bin"]


def test_parallel_calls_on_one_log_parse_it_once(monkeypatch, tmp_path):
    import threading
    import time

    from ardupilot_mcp import server
    from tests.helpers import make_flight_log

    path = tmp_path / "a.bin"
    path.write_bytes(b"x")
    calls = []

    def parse(_path):
        calls.append(1)
        time.sleep(0.05)
        return make_flight_log({})

    monkeypatch.setattr(server, "parse_bin", parse)
    monkeypatch.setattr(server, "_CACHE", server.OrderedDict())
    threads = [threading.Thread(target=server._entry, args=(str(path),)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == [1]


def test_query_timeseries_rejects_another_instance_of_a_single_instance_message(sample_log):
    # This VIBE layout has one instance; instance=3 used to return its data silently.
    ts = query_timeseries(sample_log, "VIBE", ["VibeZ"], instance=3)
    assert ts.times_s == [] and "single instance" in (ts.note or "")
