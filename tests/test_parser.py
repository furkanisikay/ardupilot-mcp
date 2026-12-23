"""Tests for the DataFlash binary parser, using synthetic .bin fixtures."""

from __future__ import annotations

import os

import pytest

from ardupilot_mcp.model import LogIntegrity
from ardupilot_mcp.parser import parse_bin
from tests.synth_bin import build_bin


def _basic_messages():
    msgs = []
    for i in range(20):
        t = i * 0.1
        msgs.append(
            (
                "ATT",
                {
                    "TimeUS": int(t * 1e6),
                    "DesRoll": 5.0,
                    "Roll": 5.0,
                    "DesPitch": 0,
                    "Pitch": 0,
                    "DesYaw": 10,
                    "Yaw": 10,
                },
            )
        )
        msgs.append(
            (
                "VIBE",
                {
                    "TimeUS": int(t * 1e6),
                    "VibeX": 12,
                    "VibeY": 12,
                    "VibeZ": 15,
                    "Clip0": 0,
                    "Clip1": 0,
                    "Clip2": 0,
                },
            )
        )
    msgs.append(("MODE", {"TimeUS": 0, "Mode": 0, "ModeNum": 0, "Rsn": 1}))
    msgs.append(("MODE", {"TimeUS": 1_000_000, "Mode": 5, "ModeNum": 5, "Rsn": 1}))
    msgs.append(("ERR", {"TimeUS": 500_000, "Subsys": 6, "ECode": 1}))
    return msgs


def test_parse_basic(tmp_path):
    p = str(tmp_path / "basic.bin")
    build_bin(
        p,
        _basic_messages(),
        params={"INS_HNTCH_ENABLE": 1.0, "ATC_RAT_RLL_P": 0.135},
        firmware="ArduCopter V4.5.7 (synthetic)",
    )
    log = parse_bin(p)

    assert log.meta.vehicle_type == "ArduCopter"
    assert "ArduCopter" in (log.meta.firmware_version or "")
    assert log.count("ATT") == 20
    assert log.count("VIBE") == 20
    assert log.meta.integrity == LogIntegrity.OK
    assert log.meta.flight_modes == ["STABILIZE", "LOITER"]
    assert log.params["INS_HNTCH_ENABLE"] == 1.0
    assert abs(log.params["ATC_RAT_RLL_P"] - 0.135) < 1e-4
    err = log.get("ERR")[0]
    assert err["Subsys"] == 6 and err["ECode"] == 1
    assert err["timestamp"] == 0.5


def test_parse_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        parse_bin("does_not_exist_12345.bin")


def test_truncated_log_is_flagged(tmp_path):
    p = str(tmp_path / "trunc.bin")
    # Chop bytes off the end to simulate a log that ends mid-message (as after a crash).
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7", truncate_bytes=37)
    log = parse_bin(p)
    # It should still parse the good prefix and not raise.
    assert log.count("ATT") >= 1
    # Integrity may be flagged truncated/partial depending on where the cut lands; never OK-with-crash.
    assert log.meta.integrity in (LogIntegrity.OK, LogIntegrity.TRUNCATED, LogIntegrity.PARTIAL)


def test_skips_format_messages(tmp_path):
    p = str(tmp_path / "fmt.bin")
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7")
    log = parse_bin(p)
    # FMT/FMTU are structural and must not appear as data message types.
    assert "FMT" not in log.available_messages


def test_legacy_apm_firmware_prefix(tmp_path):
    # Pre-2015 logs report firmware as "APM:Copter V3.4.3", not "ArduCopter ...".
    p = str(tmp_path / "legacy.bin")
    build_bin(p, _basic_messages(), firmware="APM:Copter V3.4.3 (e351c858)")
    log = parse_bin(p)
    assert log.meta.vehicle_type == "ArduCopter"
    assert "APM:Copter V3.4.3" in (log.meta.firmware_version or "")


def test_a_helicopter_build_of_copter_3_6_is_a_helicopter(tmp_path):
    # Forum log 45544_0: "ArduHeli V3.6.7" was an unknown vehicle, so no attitude or tuning check ran on it.
    p = str(tmp_path / "heli.bin")
    build_bin(p, _basic_messages(), firmware="ArduHeli V3.6.7 (9406dd70)", params={"FRAME_CLASS": 6.0})
    log = parse_bin(p)
    assert (log.meta.vehicle_type, log.meta.vehicle_kind) == ("ArduCopter", "heli")
    assert "ArduHeli V3.6.7" in (log.meta.firmware_version or "")


def test_a_vendor_build_of_copter_is_known_by_its_parameters(tmp_path):
    # Forum log 133123_1 prints "SimorghSoha V3.1.0".
    def kind(**params):
        p = str(tmp_path / "vendor.bin")
        build_bin(p, _basic_messages(), firmware="SimorghSoha V3.1.0 (b4b75aa6)", params=params)
        return parse_bin(p).meta.vehicle_kind

    assert kind(FRAME_CLASS=2.0, ATC_RAT_RLL_P=0.135) == "copter"
    assert kind(FRAME_CLASS=1.0, ATC_STR_RAT_P=0.2) == "unknown"  # Rover has a FRAME_CLASS too
    assert kind(FRAME_CONFIG=1.0, ATC_RAT_RLL_P=0.135) == "unknown"  # Sub


def test_a_plane_that_names_no_firmware_is_known_by_its_parameters(tmp_path):
    # Forum log 134825_0 has neither a VER message nor a boot line, so none of the plane checks ran on it.
    def kind(firmware, **params):
        p = str(tmp_path / "plane.bin")
        build_bin(p, _basic_messages(), firmware=firmware, params=params)
        return parse_bin(p).meta.vehicle_kind

    assert kind("Button 1: executing", PTCH2SRV_TCONST=0.5) == "plane"
    assert kind("Button 1: executing", ARMING_CHECK=1.0) == "unknown"  # every vehicle has it
    assert (
        kind("ArduCopter V4.5.7 (2a3dc4b7)", PTCH2SRV_TCONST=0.5) == "copter"
    )  # the firmware's own name wins


def test_garbage_tail_flagged_truncated(tmp_path):
    # A power loss / crash often leaves a zero-padded tail that DFReader reports
    # as bad headers; that must be surfaced as a truncated-integrity flag, and
    # the warnings must not leak to stderr.
    p = str(tmp_path / "garbage.bin")
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7")
    with open(p, "ab") as fh:
        fh.write(b"\x00" * 800)  # > DFReader's 528-byte tolerance
    log = parse_bin(p)
    assert log.count("ATT") >= 1  # good prefix still parsed
    assert log.meta.integrity == LogIntegrity.TRUNCATED
    assert "truncated" in (log.meta.integrity_detail or "").lower()


def _splice(path: str, at_record: int, junk: bytes) -> None:
    """Insert ``junk`` just before the ``at_record``-th ATT record of ``path``."""
    from pymavlink import DFReader

    from ardupilot_mcp.parser import _close, _open_reader

    reader = _open_reader(DFReader, path)
    ofs = reader.offsets[reader.name_to_id["ATT"]][at_record]
    _close(reader)
    data = open(path, "rb").read()
    open(path, "wb").write(data[:ofs] + junk + data[ofs:])


def test_garbage_inside_log_is_partial(tmp_path):
    # The default (compiled) pymavlink indexer prints its "bad header" warnings below
    # Python, so they cannot be captured; the gap in the record index must flag it.
    p = str(tmp_path / "mid.bin")
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7")
    junk = bytes(range(7, 207)) * 3  # 600 bytes of garbage, as a bad SD write leaves
    _splice(p, 10, junk)
    log = parse_bin(p)
    assert log.count("ATT") == 20  # every record around the garbage is still read
    assert log.meta.integrity == LogIntegrity.PARTIAL
    assert "600 byte(s) in 1 place(s)" in (log.meta.integrity_detail or "")


def test_unknown_record_type_stops_reading_and_is_flagged(tmp_path):
    # pymavlink stops indexing at a record whose type no FMT defines, so the rest of the
    # log is never read. That must not pass as a clean, shorter log.
    p = str(tmp_path / "unknown.bin")
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7")
    _splice(p, 10, b"\xa3\x95\xf0")
    log = parse_bin(p)
    assert log.count("ATT") < 20
    assert log.meta.integrity == LogIntegrity.PARTIAL
    assert "Reading stopped" in (log.meta.integrity_detail or "")


def test_clean_log_has_no_gap(tmp_path):
    p = str(tmp_path / "clean.bin")
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7")
    assert parse_bin(p).meta.integrity == LogIntegrity.OK


@pytest.mark.parametrize("content", [os.urandom(5000), b"\x00" * 4096, b"\xff" * 4096, b"\xa3\x95"])
def test_non_log_file_raises(tmp_path, content):
    # Random bytes, a zeroed/erased card image or a stray header used to give an empty
    # log with integrity OK, which analyze_log reported as "no issues detected".
    p = str(tmp_path / "notalog.bin")
    open(p, "wb").write(content)
    with pytest.raises(ValueError, match="no DataFlash records"):
        parse_bin(p)


# ---- vectorised decoder == pymavlink's own per-message decoding ----


def _legacy(path: str):
    """The same log decoded record-by-record through pymavlink (the fallback path)."""
    import contextlib
    import io

    from pymavlink import DFReader

    from ardupilot_mcp.flight_log import FlightLog
    from ardupilot_mcp.parser import _read_records

    with contextlib.redirect_stderr(io.StringIO()):
        messages, _, _ = _read_records(DFReader.DFReader_binary(path))
    return FlightLog(messages=messages)


@pytest.mark.parametrize("scenario", ["clean_flight", "fault_crash_err", "gps2_never_fixes"])
def test_fast_decoder_matches_pymavlink_field_for_field(scenario, tmp_path):
    from tests.scenarios.flights import SCENARIOS, write_flight

    s = next(x for x in SCENARIOS if x.name == scenario)
    path = str(tmp_path / "log.bin")
    write_flight(path, s.inject, duration=30.0)
    fast, ref = parse_bin(path), _legacy(path)
    assert fast.message_counts() == ref.message_counts()
    for mtype in ref.available_messages:
        for a, b in zip(fast.get(mtype), ref.get(mtype), strict=True):
            assert a.keys() == b.keys(), mtype
            for k, v in b.items():
                if isinstance(v, str):
                    assert a[k] == v, (mtype, k)
                else:
                    assert a[k] == pytest.approx(v, rel=1e-9, abs=1e-12), (mtype, k)


def test_partial_final_record_is_dropped_not_flagged(tmp_path):
    # Unplugging the battery after landing leaves half a record at EOF; that alone
    # is not a crash signature, so integrity stays OK and the record is dropped.
    from tests.scenarios.flights import write_flight

    path = tmp_path / "log.bin"
    write_flight(str(path), {}, duration=12.0)
    data = path.read_bytes()
    path.write_bytes(data[:-7])
    log = parse_bin(str(path))
    assert log.meta.integrity == LogIntegrity.OK


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="needs /proc to list memory maps")
def test_parse_releases_the_log_file(tmp_path):
    # An open map would keep the log locked on Windows until a garbage collection.
    path = build_bin(str(tmp_path / "released.bin"), _basic_messages())
    log = parse_bin(path)
    _ = log.batches

    def mapped() -> bool:
        with open("/proc/self/maps") as fh:
            return any("released.bin" in line for line in fh)

    assert not mapped()


def test_records_without_a_time_field_take_their_place_in_the_file(tmp_path, monkeypatch):
    # Copter 3.x wrote EV and ERR with no timestamp; ATT carried TimeMS (boot clock).
    from tests import synth_bin

    monkeypatch.setitem(synth_bin.FORMATS, "EV", (68, "B", ["Id"]))
    monkeypatch.setitem(synth_bin.FORMATS, "ERR", (67, "BB", ["Subsys", "ECode"]))
    msgs: list = [("ERR", {"Subsys": 12, "ECode": 1})]  # before any timed record
    for i in range(30):
        msgs.append(("ATT", {"TimeUS": 20_000_000 + i * 100_000, "Roll": 0.0}))
        if i == 12:
            msgs.append(("EV", {"Id": 10}))
    p = str(tmp_path / "untimed.bin")
    build_bin(p, msgs, firmware=None)
    log = parse_bin(p)
    assert [round(r["timestamp"], 3) for r in log.get("EV")] == [1.2]
    assert [round(r["timestamp"], 3) for r in log.get("ERR")] == [0.0]
    assert log.armed_intervals() == [(pytest.approx(1.2), pytest.approx(2.9))]


@pytest.mark.parametrize("name", ["", "Id"])
def test_events_whose_time_field_lost_its_name_take_their_place_in_the_file(tmp_path, monkeypatch, name):
    from tests import synth_bin

    monkeypatch.setitem(synth_bin.FORMATS, "EV", (68, "QB", [name, "Id"]))
    msgs: list = [("ATT", {"TimeUS": 20_000_000 + i * 100_000, "Roll": 0.0}) for i in range(30)]
    msgs.insert(13, ("EV", {name: 7, "Id": 10}))
    p = str(tmp_path / "unnamed.bin")
    build_bin(p, msgs, firmware=None)
    assert [round(r["timestamp"], 3) for r in parse_bin(p).get("EV")] == [1.2]


def test_pre_4x_gps_is_timed_by_its_boot_clock(tmp_path, monkeypatch):
    # Copter 3.2 GPS: TimeMS = GPS time of week, T = boot milliseconds.
    from tests import synth_bin

    tid = synth_bin.FORMATS["GPS"][0]
    monkeypatch.setitem(synth_bin.FORMATS, "GPS", (tid, "BIHI", ["Status", "TimeMS", "Week", "T"]))
    msgs: list = []
    for i in range(20):
        msgs.append(("ATT", {"TimeUS": 20_000_000 + i * 100_000, "Roll": 0.0}))
        if i % 5 == 0:
            msgs.append(
                ("GPS", {"Status": 3, "TimeMS": 44_336_000 + i * 100, "Week": 2150, "T": 20_000 + i * 100})
            )
    p = str(tmp_path / "gps32.bin")
    build_bin(p, msgs, firmware=None)
    log = parse_bin(p)
    assert [round(float(t), 3) for t in log.times("GPS")] == [0.0, 0.5, 1.0, 1.5]
    assert log.meta.duration_s == pytest.approx(1.9)
    assert log.get("GPS")[0]["TimeMS"] == 44_336_000  # the GPS field itself is kept


def test_a_corrupt_stretch_does_not_flood_stderr(tmp_path, capfd):
    # pymavlink's C indexer prints one "bad header" line per bad byte to fd 2 (146 MB for
    # one forum log); an MCP client writes the server's stderr to its log file.
    p = str(tmp_path / "mid.bin")
    build_bin(p, _basic_messages(), firmware="ArduCopter V4.5.7")
    _splice(p, 10, bytes(range(7, 207)) * 3)
    capfd.readouterr()
    log = parse_bin(p)
    out, err = capfd.readouterr()
    assert log.meta.integrity == LogIntegrity.PARTIAL
    assert out == "" and "bad header" not in err


def test_ekf_ratios_stored_as_whole_hundredths_are_scaled(tmp_path, monkeypatch):
    # ArduPlane V4.6.0-dev (2024-09, forum log 142285_0): XKF4 is "QBHHHHH..." where releases write "QBccccc...".
    from tests import synth_bin

    tid = synth_bin.FORMATS["XKF4"][0]
    monkeypatch.setitem(
        synth_bin.FORMATS, "XKF4", (tid, "QHHHHHH", ["TimeUS", "SV", "SP", "SH", "SM", "SVT", "FS"])
    )
    p = str(tmp_path / "ekf.bin")
    build_bin(p, [("XKF4", {"TimeUS": i * 100_000, "SV": 17, "FS": 3}) for i in range(20)])
    (first, *_) = parse_bin(p).get("XKF4")
    assert first["SV"] == pytest.approx(0.17) and first["FS"] == 3


def test_copter_climb_rates_are_read_in_metres_per_second(tmp_path, monkeypatch):
    # ArduCopter/Log.cpp: an int16 in cm/s, a float in m/s in later 4.7 builds; V4.7.0-dev logs have either.
    from tests import synth_bin

    for code, value in (("h", -150), ("f", -1.5)):
        monkeypatch.setitem(synth_bin.FORMATS, "CTUN", (201, "Q" + code, ["TimeUS", "CRt"]))
        p = str(tmp_path / f"{code}.bin")
        build_bin(p, [("CTUN", {"TimeUS": i * 100_000, "CRt": value}) for i in range(20)])
        assert parse_bin(p).get("CTUN")[0]["CRt"] == pytest.approx(-1.5)


_OLD_AXES = [f"{k}{ax}" for k in ("TP", "P", "TV", "V", "TA", "A") for ax in "XY"]


@pytest.mark.parametrize(
    ("mults", "metres"), [("FBBBBBBBBBBBB", 1.5), ("F000000000000", 150.0), (None, None)]
)
def test_psc_before_4_1_becomes_pscn_and_psce_in_metres(tmp_path, monkeypatch, mults, metres):
    # Copter 3.6 wrote centimetres, 4.0 metres, under the same names: only FMTU tells. Without it nothing is guessed.
    from tests import synth_bin

    monkeypatch.setitem(synth_bin.FORMATS, "PSC", (210, "Q" + "f" * 12, ["TimeUS", *_OLD_AXES]))
    monkeypatch.setitem(synth_bin.FORMATS, "FMTU", (211, "QBNN", ["TimeUS", "FmtType", "UnitIds", "MultIds"]))
    row = dict.fromkeys(_OLD_AXES, 0.0) | {"PX": 150.0, "TPY": -150.0}
    msgs = [("PSC", {"TimeUS": i * 100_000, **row}) for i in range(20)]
    if mults:
        msgs.insert(0, ("FMTU", {"TimeUS": 0, "FmtType": 210, "UnitIds": "smmmmnnnnoooo", "MultIds": mults}))
    p = str(tmp_path / "psc.bin")
    build_bin(p, msgs)
    log = parse_bin(p)
    if metres is None:
        assert not log.has("PSCN")
        return
    assert log.series("PSCN", "PN")[1][0] == pytest.approx(metres)
    assert log.series("PSCE", "TPE")[1][0] == pytest.approx(-metres)
    assert "DAN" not in log.fields("PSCN")


def test_copter_ntun_becomes_pscn_and_psce_but_planes_does_not(tmp_path, monkeypatch):
    from tests import synth_bin

    axes = [f"{k}{ax}" for k in ("DPos", "Pos", "DVel", "Vel", "DAcc") for ax in "XY"]
    for name, cols, has in (("copter", axes, True), ("plane", ["WpDist", "TargBrg", "XT"], False)):
        monkeypatch.setitem(synth_bin.FORMATS, "NTUN", (212, "Q" + "f" * len(cols), ["TimeUS", *cols]))
        p = str(tmp_path / f"{name}.bin")
        build_bin(p, [("NTUN", {"TimeUS": i * 100_000, **dict.fromkeys(cols, 250.0)}) for i in range(20)])
        log = parse_bin(p)
        assert log.has("PSCN") is has
        if has:
            assert log.series("PSCN", "TPN")[1][0] == log.series("PSCE", "VE")[1][0] == pytest.approx(2.5)


# ---- corrupt clocks, long runs of fill, and what pymavlink prints ----


def _stamped(times_us) -> list:
    return [("ATT", {"TimeUS": t, "Roll": i}) for i, t in enumerate(times_us)]


@pytest.mark.parametrize(
    ("damage", "dropped"),
    [
        ({50: 2**62}, 1),  # one corrupt time put a sample 146 000 years ahead
        ({50: 0}, 1),  # a zeroed one, followed by the step back to the right time
        ({i: (i - 60) * 100_000 for i in range(60, 100)}, 40),  # the end of another log
    ],
)
def test_records_off_the_clock_are_left_out(tmp_path, damage, dropped):
    times = [5_000_000 + i * 100_000 for i in range(100)]
    for i, t in damage.items():
        times[i] = t
    p = build_bin(str(tmp_path / "t.bin"), _stamped(times), firmware=None)
    log = parse_bin(p)
    rolls = log.field("ATT", "Roll")
    assert rolls.tolist() == [i for i in range(100) if i not in damage] and rolls.size == 100 - dropped
    assert log.meta.duration_s == pytest.approx(9.9 if dropped == 1 else 5.9)
    assert log.meta.integrity == LogIntegrity.PARTIAL
    assert f"{dropped} record(s) carry a time" in (log.meta.integrity_detail or "")


def test_a_block_written_twice_loses_no_record(tmp_path):
    times = [i * 100_000 for i in range(100)]
    p = build_bin(str(tmp_path / "t.bin"), _stamped(times[:60] + times[30:]), firmware=None)
    log = parse_bin(p)
    t = log.times("ATT")
    assert t.tolist() == pytest.approx([i / 10 for i in range(100)])
    assert log.meta.integrity == LogIntegrity.PARTIAL


def test_a_pause_in_the_recording_is_no_damage(tmp_path):
    p = build_bin(
        str(tmp_path / "t.bin"),
        _stamped([*range(0, 10**7, 10**5), *range(3 * 10**9, 3 * 10**9 + 10**7, 10**5)]),
    )
    log = parse_bin(p)
    assert log.count("ATT") == 200 and log.meta.integrity == LogIntegrity.OK


@pytest.mark.parametrize("fill", [0x00, 0xFF, 0xA3])
def test_long_runs_of_fill_are_skipped_without_changing_the_index(tmp_path, fill):
    from pymavlink import DFReader

    from ardupilot_mcp import parser

    p = tmp_path / "t.bin"
    build_bin(str(p), _stamped(range(0, 4 * 10**7, 10**5)))
    data = p.read_bytes()
    cut = data.rindex(b"\xa3\x95", 0, len(data) // 2) + 7  # inside a record
    p.write_bytes(data[:cut] + bytes([fill]) * 30_000 + data[cut:] + bytes([fill]) * 21_000)
    with parser._captured_output():
        ours, plain = parser._open_reader(DFReader, str(p)), DFReader.DFReader_binary(str(p))
    assert parser._without_fill(p.read_bytes()) is not None
    assert [list(o) for o in ours.offsets] == [list(o) for o in plain.offsets]
    assert ours.data_len == p.stat().st_size


def test_logs_parsed_at_once_leave_stderr_in_place(tmp_path, monkeypatch):
    # Two parses put back each other's redirection: the server lost its stderr for good.
    import sys
    import threading

    from ardupilot_mcp import parser

    paths = [build_bin(str(tmp_path / f"{i}.bin"), _basic_messages()) for i in range(2)]
    second_opens = threading.Event()
    opened = parser._open_reader

    def slow_open(reader, path):
        if path == paths[0]:
            second_opens.wait(0.3)  # leaves while the second one is still inside
        else:
            second_opens.set()
            threads[0].join(0.3)
        return opened(reader, path)

    monkeypatch.setattr(parser, "_open_reader", slow_open)
    before, fd = sys.stderr, os.fstat(2)
    threads = [threading.Thread(target=parse_bin, args=(p,)) for p in paths]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sys.stderr is before and os.path.samestat(os.fstat(2), fd)


def test_records_that_cannot_be_unpacked_are_not_printed(tmp_path, capfd):
    # pymavlink prints a line per such record: a wrong length in one FMT record filled the client's server log.
    p = tmp_path / "t.bin"
    build_bin(str(p), _stamped(range(0, 10**7, 10**5)))
    data = bytearray(p.read_bytes())
    data[data.index(b"ATT\0") - 1] += 1
    p.write_bytes(data)
    parse_bin(str(p))
    assert capfd.readouterr() == ("", "")


def test_the_end_of_a_log_that_could_not_be_read_is_not_the_end_of_the_recording(tmp_path):
    def unread(name, damage):
        p = tmp_path / name
        build_bin(str(p), _stamped(range(0, 4 * 10**7, 10**5)))
        p.write_bytes(damage(p.read_bytes()))
        return parse_bin(str(p)).meta.end_unread

    assert not unread("whole.bin", lambda b: b)
    assert not unread("cut.bin", lambda b: b[: len(b) // 2])
    assert not unread(
        "power_loss.bin", lambda b: b[: len(b) // 2] + bytes(5000)
    )  # blocks that were never written
    # A record of a type nobody defined stops the reading; 69170_0 has the rest of its flight behind one.
    stop = b"\xa3\x95\xfe" + bytes(range(7, 107)) * 6
    record = 35  # bytes of one ATT record
    assert unread("goes_on.bin", lambda b: b[: -100 * record] + stop + b[-100 * record :])
    # Old data on the card behind a power loss says nothing about this recording: noise, or another log's records.
    assert not unread("noise.bin", lambda b: b[: -100 * record] + stop * 10)
    assert not unread("old.bin", lambda b: b[: -100 * record] + stop + b[-300 * record : -200 * record])

    # Records of an earlier time at the end: the recording of the latest time did end where it ends.
    whole = [i * 100_000 for i in range(200)]
    after = build_bin(str(tmp_path / "after.bin"), _stamped(whole[100:] + whole[:60]))
    assert not parse_bin(after).meta.end_unread
