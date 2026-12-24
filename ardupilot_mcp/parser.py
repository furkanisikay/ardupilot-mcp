# SPDX-License-Identifier: AGPL-3.0-only
"""Parse an ArduPilot DataFlash ``.bin`` into a :class:`FlightLog`.

The only module that depends on ``pymavlink``. It is defensive by design:
crashed-vehicle logs are exactly the ones we must analyse, so a truncated or
corrupt tail yields a *partial* FlightLog (with an integrity flag) rather than an
exception.
"""

from __future__ import annotations

import contextlib
import functools
import io
import math
import mmap
import os
import threading
from collections.abc import Iterator

import numpy as np

from . import ardupilot_meta as meta
from .flight_log import FlightLog, ImuBatch, LogMeta
from .model import LogIntegrity

# Pure structural/metadata messages we don't keep as data rows, plus the raw
# high-rate sensor dumps (IMU batch sampler ISBH/ISBD, raw ACC/GYR) that no check
# reads: in large logs they are most of the records and would dominate memory.
_SKIP_TYPES = {"FMT", "FMTU", "UNIT", "MULT", "ISBH", "ISBD", "ACC", "GYR"}


def parse_bin(path: str) -> FlightLog:
    if not os.path.exists(path):
        raise FileNotFoundError(f"log file not found: {path}")

    from pymavlink import DFReader  # local import keeps the dependency at the edge

    integrity = LogIntegrity.OK
    integrity_detail: str | None = None
    columns: dict[str, dict[str, np.ndarray]] | None = None
    messages: dict[str, list[dict]] | None = None
    off_clock = 0

    # DFReader writes corruption warnings to stderr (it does not raise) during both
    # the initial index pass and message reads. Capture them so we can flag a
    # truncated/corrupt log instead of leaking noise to the console.
    with _captured_output() as capture:
        try:
            with _quiet_native_stderr():
                reader = _open_reader(DFReader, path)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"could not open DataFlash log {path!r}: {exc}") from exc
        records, gap_bytes, gap_runs, tail_bytes = _coverage(reader)
        if records == 0:
            _close(reader)
            raise ValueError(
                f"{path!r} contains no DataFlash records: it is not an ArduPilot .bin log, or it is "
                "empty or overwritten (a text .log export or a .tlog needs its own extension)"
            )
        try:
            # A partially written final record is dropped silently: it is what any
            # log looks like when the battery is unplugged after landing, so on its
            # own it says nothing (the integrity check judges "ended while armed").
            columns, _cut, off_clock = _decode_columns(reader)
        except Exception:  # noqa: BLE001 - unusual layout: fall back to pymavlink's own decoding
            columns = None
            reader.rewind()
            messages, integrity, integrity_detail = _read_records(reader)

    integrity, integrity_detail = _assess_integrity(capture.getvalue(), integrity, integrity_detail)
    integrity, integrity_detail = _assess_tail(path, integrity, integrity_detail)
    integrity, integrity_detail = _assess_gaps(
        gap_bytes, gap_runs, tail_bytes, os.path.getsize(path), integrity, integrity_detail
    )
    end_unread = tail_bytes > _PAD_TOLERANCE and columns is not None and _goes_on(reader, columns, tail_bytes)
    if off_clock:
        note = (
            f"{off_clock} record(s) carry a time that does not fit the records around them (corrupt data, or "
            "blocks out of order or from another log); they were left out."
        )
        integrity_detail = f"{integrity_detail} Also: {note}" if integrity_detail else note
        integrity = LogIntegrity.PARTIAL if integrity == LogIntegrity.OK else integrity

    log = FlightLog(
        messages=messages,
        columns=columns,
        meta=LogMeta(integrity=integrity, integrity_detail=integrity_detail, end_unread=end_unread),
        path=path,
        instance_fields=_extract_instance_fields(reader),
    )
    log.params = _extract_params(log, reader)
    fw, vehicle = _extract_firmware(log)
    kind = meta.vehicle_kind(vehicle, log.frame()[0])
    log.meta.vehicle_type = vehicle
    log.meta.vehicle_kind = kind
    log.meta.firmware_version = fw
    log.meta.flight_modes = _extract_modes(log, kind)
    log.meta.max_altitude_m = _extract_max_alt(log)
    sampled = any(
        f.name == "ISBH" and tid < len(reader.offsets) and len(reader.offsets[tid])
        for tid, f in reader.formats.items()
    )
    _close(reader)
    if columns is not None and sampled:
        # Decoded on first use: re-reading the file then costs one index pass, which only
        # the notch advice pays, instead of every tool holding the raw batches in memory.
        log._batch_loader = functools.partial(_load_batches, path)
    return log


# sys.stdout, sys.stderr and descriptor 2 belong to the whole process: two logs parsed at once would put back each
# other's redirection, which leaves the server without stderr and books one log's corruption on the other.
_OUTPUT_LOCK = threading.Lock()


@contextlib.contextmanager
def _captured_output() -> Iterator[io.StringIO]:
    """What pymavlink writes to stderr; what it prints (a line per record it cannot unpack) is dropped."""
    capture = io.StringIO()
    with _OUTPUT_LOCK, contextlib.redirect_stderr(capture), contextlib.redirect_stdout(io.StringIO()):
        yield capture


@contextlib.contextmanager
def _quiet_native_stderr():
    """Silence file descriptor 2 while pymavlink's compiled indexer runs.

    Its C ``dfindexer`` prints a "bad header" line per bad byte straight to fd 2, below
    Python's ``sys.stderr``: 146 MB for one 30 MB forum log with a corrupt stretch, which an
    MCP client then writes to its server log on every call. Integrity is judged from the
    index itself (``_coverage``), so nothing is lost.
    """
    try:
        saved = os.dup(2)
    except OSError:  # no usable fd 2 (a windowless process): nothing to silence
        yield
        return
    try:
        with open(os.devnull, "wb") as null:
            os.dup2(null.fileno(), 2)
            try:
                yield
            finally:
                os.dup2(saved, 2)
    finally:
        os.close(saved)


def _load_batches(path: str, log: FlightLog) -> list[ImuBatch]:
    """Re-open ``path`` and decode its batch-sampler captures for ``log``."""
    from pymavlink import DFReader

    with _captured_output():
        with _quiet_native_stderr():
            reader = _open_reader(DFReader, path)
        try:
            return _decode_batches(reader, log)
        finally:
            _close(reader)


def _close(reader) -> None:
    """Release the log's file handle and memory map now.

    pymavlink's reader sits in reference cycles, so without this the map stays open until
    a garbage collection, and on Windows the user cannot replace or delete the log while
    the server holds it. Every decoded column is a copy, so nothing still views the map;
    if something did, mmap refuses to close (BufferError) and the collector frees it later.
    """
    try:
        reader.close()
    except (BufferError, OSError, AttributeError):
        pass


_FILL_BLOCK = 4096


def _without_fill(data) -> tuple[np.ndarray, np.ndarray] | None:
    """(``data`` without its long runs of one byte, number of each block kept), None when it has none.

    A block goes only when the block before it is the same fill: no record is that long, so the indexer is
    already stepping byte by byte there and finds the same records.
    """
    buf = np.frombuffer(data, dtype=np.uint8)
    full = buf.size // _FILL_BLOCK
    blocks = buf[: full * _FILL_BLOCK].reshape(full, _FILL_BLOCK)
    fill = np.array([bool((b[:8] == b[0]).all() and (b == b[0]).all()) for b in blocks], dtype=bool)
    same = np.zeros(full, dtype=bool)
    same[1:] = fill[1:] & fill[:-1] & (blocks[1:, 0] == blocks[:-1, 0])
    if not same.any():
        return None
    kept = np.flatnonzero(~same)
    return np.concatenate([blocks[kept].reshape(-1), buf[full * _FILL_BLOCK :]]), np.append(kept, full)


def _open_reader(DFReader, path: str):
    """``DFReader_binary`` without its log-clock discovery, and quick over a file full of zeros.

    pymavlink looks for a GPS message to build a wall-clock time base; in a log with
    no GPS (indoor or optical-flow craft) that search decodes every message one by
    one, which took ~7 s on a 15 MB forum log. Our time base is TimeUS/TimeMS
    (see FlightLog), so a plain microsecond clock is all the reader needs.
    """

    class _Reader(DFReader.DFReader_binary):
        data_map: mmap.mmap | bytes
        data_len: int

        def init_clock(self) -> None:
            self.clock = DFReader.DFReaderClock_usec()

        def init_arrays_fast(self, progress_callback=None) -> None:
            # The compiled indexer prints a line for every byte that is no record: 27 s for one forum log whose
            # card was mostly zeros.
            packed = _without_fill(self.data_map)
            if packed is None:
                super().init_arrays_fast(progress_callback)
                return
            whole, size = self.data_map, self.data_len
            self.data_map, kept = packed[0].tobytes(), packed[1]
            self.data_len = len(self.data_map)
            try:
                super().init_arrays_fast(progress_callback)
            finally:
                self.data_map, self.data_len = whole, size
            for tid, found in enumerate(self.offsets):
                offs = np.asarray(found, dtype=np.int64)
                self.offsets[tid] = (kept[offs // _FILL_BLOCK] * _FILL_BLOCK + offs % _FILL_BLOCK).tolist()

    return _Reader(path)


# DataFlash format char -> numpy dtype, mirroring pymavlink's FORMAT_TO_STRUCT
# (DFReader.py). c/C/e/E are scaled by 0.01 and L by 1e-7 on read, as pymavlink does.
_NP_DTYPES = {
    "b": "i1", "B": "u1", "M": "i1", "h": "<i2", "H": "<u2", "i": "<i4", "I": "<u4",
    "f": "<f4", "d": "<f8", "q": "<i8", "Q": "<u8", "c": "<i2", "C": "<u2", "e": "<i4",
    "E": "<u4", "L": "<i4", "n": "S4", "N": "S16", "Z": "S64",
}  # fmt: skip
_NP_SCALE = {"c": 0.01, "C": 0.01, "e": 0.01, "E": 0.01, "L": 1e-7}
# Some 4.6 development firmware (ArduPlane V4.6.0-dev, 2024-09) writes the EKF test ratios as plain integers in
# hundredths ("H", with FMTU's 1e-2 multiplier), where every release writes them as "c"
# (libraries/AP_NavEKF3/LogStructure.h); pymavlink reads them 100 times too large.
_EKF_RATIOS = {(m, f) for m in ("XKF4", "NKF4") for f in ("SV", "SP", "SH", "SM", "SVT")}
# Copter's climb rates, and a QuadPlane's before 4.0, are an int16 ("h") in cm/s with a multiplier only the unit table
# knows. Later Copter 4.7 builds log a float in m/s (ArduCopter/Log.cpp), later planes a scaled "c".
_CLIMB_RATES = {(m, f) for m in ("CTUN", "QTUN") for f in ("CRt", "DCRt")}
# Before 4.1 the horizontal position controller was one record in the X (north) and Y (east) axes: NTUN of Copter 3.5
# and older, in cm (ArduCopter/Log.cpp, Copter-3.5.7), then PSC, in cm up to 3.6 and in m in 4.0 (AC_PosControl.cpp,
# Copter-3.6.12 and 4.0.7). Only PSC's FMTU multipliers tell its two scales apart. The desired velocity and acceleration
# (DV, DA) were not logged. {later field without its axis: old field without its axis}
_OLD_POSITION = {
    "NTUN": {"TP": "DPos", "P": "Pos", "TV": "DVel", "V": "Vel", "TA": "DAcc"},
    "PSC": {"TP": "TP", "P": "P", "TV": "TV", "V": "V", "TA": "TA", "A": "A"},
}
# FMTU MultIds (log_Multipliers, AP_Logger/LogStructure.h and DataFlash/LogStructure.h of the tags above).
_MULTIPLIERS = {"0": 1.0, "B": 0.01}


def _gather(buf: np.ndarray, offs: np.ndarray, length: int, dtype: np.dtype) -> np.ndarray:
    """The records of ``length`` bytes at ``offs`` (header skipped), viewed as ``dtype``."""
    size = length - 3
    # A view with one raw record at every byte of the file, so that numpy copies whole records.
    at_byte = np.ndarray((buf.size - size + 1,), dtype=f"V{size}", buffer=buf, strides=(1,))
    return at_byte[offs + 3].view(dtype)


def _decode_columns(reader) -> tuple[dict[str, dict[str, np.ndarray]], int, int]:
    """Decode every message type into numpy columns using pymavlink's own index.

    pymavlink's indexer (``reader.offsets``, built by its C ``dfindexer`` when
    available) already knows where every record starts; this gathers those bytes
    and views them through a structured dtype built from the type's FMT, instead of
    creating one Python object per record. ~10x faster and ~15x less memory on
    large logs, and field-for-field identical to ``recv_match().to_dict()`` (checked
    by tests/test_parser.py). Returns (columns, records cut off at end-of-file, records left
    out by :func:`_drop_off_clock`).
    """
    buf = np.frombuffer(reader.data_map, dtype=np.uint8)
    out: dict[str, dict[str, np.ndarray]] = {}
    positions: dict[str, np.ndarray] = {}
    cut = 0
    for tid, fmt in reader.formats.items():
        if fmt.name in _SKIP_TYPES or tid >= len(reader.offsets):
            continue
        offs = np.asarray(reader.offsets[tid], dtype=np.int64)
        if offs.size == 0:
            continue
        whole = offs + fmt.len <= buf.size
        cut += int(offs.size - np.count_nonzero(whole))
        offs = offs[whole]
        positions[fmt.name] = offs
        # A type the structured view can't express (``a`` arrays, a name twice, a format char we have
        # no dtype for such as ``g`` half-floats, or a length mismatch) is decoded by
        # pymavlink on its own, so one odd type never sends the whole log down the slow path.
        dtype = None
        named = all(fmt.columns) and len(set(fmt.columns)) == len(
            fmt.columns
        )  # not so in a damaged FMT record
        if named and len(fmt.columns) == len(fmt.format) and all(ch in _NP_DTYPES for ch in fmt.format):
            dtype = np.dtype([(c, _NP_DTYPES[ch]) for c, ch in zip(fmt.columns, fmt.format, strict=True)])
        if dtype is None or dtype.itemsize != fmt.len - 3:
            out[fmt.name] = _columns_via_pymavlink(reader, fmt, offs)
            continue
        arr = _gather(buf, offs, fmt.len, dtype)
        cols: dict[str, np.ndarray] = {}
        for col, ch in zip(fmt.columns, fmt.format, strict=True):
            v = arr[col]
            if ch in _NP_SCALE:
                v = v.astype(np.float64) * _NP_SCALE[ch]
            elif (ch == "H" and (fmt.name, col) in _EKF_RATIOS) or (
                ch == "h" and (fmt.name, col) in _CLIMB_RATES
            ):
                v = v.astype(np.float64) * 0.01
            elif ch in "nNZ":
                v = np.array([_cstr(x) for x in v], dtype=object)
            else:
                v = v.copy()  # detach from the gather buffer
            cols[col] = v
        out[fmt.name] = cols
    _gps_boot_clock(out)
    off_clock = _drop_off_clock(out, positions)
    _split_old_position(reader, out)
    _stamp_untimed(out, positions)
    return out, cut, off_clock


# Records are written in the order of their time. Design choice: a step back of more than CLOCK_BACK_S, or one ahead
# of more than CLOCK_AHEAD_S, is damage. In 522 forum logs the largest step back is 0.089 s and the longest pause
# 3377 s; the two others with a larger step have a corrupt card.
CLOCK_BACK_S, CLOCK_AHEAD_S = 0.5, 86400.0


# What lies behind the last record that was read is the rest of the recording only when it holds records that go on from
# there: a card keeps old data behind a power loss. Design choice: GOES_ON_RECORDS or more, and most of those that carry a time, within
# GOES_ON_SPAN times as long as that many bytes took before. In 69170_0 28 425 records do; in 145787_1 (5 MB of noise) none.
GOES_ON_RECORDS, GOES_ON_SPAN = 10, 3.0


def _goes_on(reader, columns: dict[str, dict[str, np.ndarray]], tail_bytes: int) -> bool:
    """Whether the ``tail_bytes`` after the last record read hold later records of the same recording."""
    times = [c["TimeUS"] for c in columns.values() if "TimeUS" in c and c["TimeUS"].size]
    if not times:
        return False
    # Not the last time of all: the last block before the damage may come from elsewhere in the flight (69170_0).
    first, last = np.percentile(np.concatenate(times).astype(np.float64), (5, 95))
    read = int(reader.data_len) - tail_bytes
    tail = np.frombuffer(reader.data_map, dtype=np.uint8)[read : read + tail_bytes]
    heads = np.flatnonzero((tail[:-1] == 0xA3) & (tail[1:] == 0x95))
    heads = heads[heads + 11 <= tail.size]
    timed = [tid for tid, f in reader.formats.items() if f.format[:1] == "Q" and f.columns[:1] == ["TimeUS"]]
    heads = heads[np.isin(tail[heads + 2], timed)]
    if heads.size < GOES_ON_RECORDS:
        return False
    t = tail[heads[:, None] + np.arange(3, 11)].copy().view("<u8").ravel().astype(np.float64)
    later = (t > last) & (t <= last + GOES_ON_SPAN * tail_bytes * (last - first) / read)
    return int(later.sum()) >= GOES_ON_RECORDS and bool(later.mean() > 0.5)


def _drop_off_clock(columns: dict[str, dict[str, np.ndarray]], positions: dict[str, np.ndarray]) -> int:
    """Leave out the records whose time does not fit the rest of the file; returns how many.

    One corrupt timestamp put a sample years ahead, and a check that steps through the flight then ran for minutes or
    asked for terabytes; blocks out of order looked like faults. The file is cut at every step of the clock, and of all
    the ways to chain the pieces forward in time the one with the most records is kept. Parameters have no use for a time.
    """
    clocks: dict[str, np.ndarray] = {}
    for name, cols in columns.items():
        # Without a boot clock a GPS record's TimeMS is GPS time of week (see _gps_boot_clock).
        field = "TimeUS" if "TimeUS" in cols or name.startswith("GPS") else "TimeMS"
        col = cols.get(field)
        if name == "PARM" or col is None or col.dtype == object or not 0 < col.size == positions[name].size:
            continue
        clocks[name] = col.astype(np.float64) / (1e6 if field == "TimeUS" else 1e3)
    if not clocks:
        return 0
    span = max(t.max() for t in clocks.values()) - min(t.min() for t in clocks.values())
    if span <= CLOCK_AHEAD_S and all(np.diff(t).min(initial=0.0) >= -CLOCK_BACK_S for t in clocks.values()):
        return 0
    at = np.concatenate([positions[n] for n in clocks])
    order = np.argsort(at, kind="stable")
    t = np.concatenate(list(clocks.values()))[order]
    # Cut at the steps ahead too: a zeroed time is followed by a step back to the right one.
    cuts = np.flatnonzero(np.abs(np.diff(t)) > CLOCK_BACK_S) + 1
    first, last = np.r_[0, cuts], np.r_[cuts, t.size] - 1
    # Heaviest chain of pieces. One that begins before the end of the piece it follows (a block written twice) joins from
    # there on, at a small cost: another log's piece, as long as this one, must not be spliced into it.
    splice = t.size // 100
    best = last - first + 1
    begin, before = first.copy(), np.full(first.size, -1)
    for i in range(1, first.size):
        ends = t[last[:i]]
        after = np.searchsorted(t[first[i] : last[i] + 1], ends, side="right")
        skip = np.where(t[first[i]] >= ends - CLOCK_BACK_S, 0, after)
        gain = best[i] - skip - np.where(skip > 0, splice, 0)
        near = t[np.minimum(first[i] + skip, last[i])] - ends <= CLOCK_AHEAD_S
        total = np.where((skip <= last[i] - first[i]) & near, best[:i] + gain, 0)
        j = int(np.argmax(total))
        if total[j] > best[i]:
            best[i], begin[i], before[i] = total[j], first[i] + skip[j], j
    kept = np.zeros(t.size, dtype=bool)
    i = int(np.argmax(best))
    while i >= 0:
        kept[begin[i] : last[i] + 1] = True
        i = int(before[i])
    keep = np.empty(t.size, dtype=bool)
    keep[order] = kept
    for name, ok in zip(
        clocks, np.split(keep, np.cumsum([c.size for c in clocks.values()])[:-1]), strict=True
    ):
        if not ok.all():
            columns[name] = {k: v[ok] for k, v in columns[name].items()}
            positions[name] = positions[name][ok]
    return int(t.size - np.count_nonzero(kept))


def _gps_boot_clock(columns: dict[str, dict[str, np.ndarray]]) -> None:
    """Time pre-4.x GPS records by their boot clock, not by GPS time of week.

    Before TimeUS, GPS and GPS2 logged ``TimeMS`` = GPS time of week (ms) and ``T`` =
    ``hal.scheduler->millis()``, the boot clock every other message used
    (libraries/DataFlash/LogFile.cpp, ArduCopter-3.2.1). ``T`` becomes their TimeUS.
    """
    for name, cols in columns.items():
        if not name.startswith("GPS") or "TimeUS" in cols:
            continue
        boot, week = cols.get("T"), cols.get("Week")
        if boot is not None and week is not None and "TimeMS" in cols and boot.dtype != object:
            cols["TimeUS"] = boot.astype(np.float64) * 1e3


# Records timed by the flight controller's boot clock, used to time records that carry no
# time field. GPS is not one: pre-2015 logs put GPS time of week in GPS.TimeMS.
_STAMP_REFERENCE = (*FlightLog._CLOCK_REFERENCE_MSGS, "RCIN")


def _stamp_untimed(columns: dict[str, dict[str, np.ndarray]], positions: dict[str, np.ndarray]) -> None:
    """Give records without TimeUS/TimeMS the time of the last boot-clock record before them.

    Copter 3.x logged EV, ERR, MODE, MSG and PM with no timestamp at all: they are written
    as they happen, so their place in the file times them. Each gets a ``TimeUS`` from the
    nearest earlier reference record (or the first one, for records before any).
    """
    ref_pos, ref_t = [], []
    for name in _STAMP_REFERENCE:
        cols = columns.get(name)
        if cols is None or name not in positions:
            continue
        for field, per_s in (("TimeUS", 1e6), ("TimeMS", 1e3)):
            col = cols.get(field)
            if col is not None and col.dtype != object:
                ref_pos.append(positions[name])
                ref_t.append(col.astype(np.float64) / per_s)
                break
    if not ref_pos:
        return
    pos = np.concatenate(ref_pos)
    t = np.concatenate(ref_t)
    order = np.argsort(pos, kind="stable")
    pos, t = pos[order], t[order]
    for name, cols in columns.items():
        if "TimeUS" in cols or "TimeMS" in cols or name not in positions:
            continue
        idx = np.clip(np.searchsorted(pos, positions[name], side="right") - 1, 0, None)
        cols["TimeUS"] = np.round(t[idx] * 1e6)


# INS_LOG_BAT_OPT bits (AP_InertialSensor.h BatchSampler): 0 sensor-rate, 1 post-filter,
# 2 pre- and post-filter. The sampler alternates pre- and post-filter passes; with pre+post,
# or post-filter at sensor rate, a post-filter batch is logged with instance + gyro count
# (Write_ISBH, AP_InertialSensor_Logging.cpp; doing_post_filter_logging, AP_InertialSensor.h).
_BAT_OPT_SENSOR_RATE, _BAT_OPT_POST, _BAT_OPT_PRE_POST = 1, 2, 4
# ISBH.type: IMU_SENSOR_TYPE_ACCEL = 0, IMU_SENSOR_TYPE_GYRO = 1 (AP_InertialSensor.h).
_BATCH_SENSOR = {0: "accel", 1: "gyro"}
_ISBD_ARRAY = ("<i2", (32,))  # ISBD x/y/z: int16[32] (LogStructure.h log_ISBD)


def _view_records(reader, buf: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(file offsets, structured records) of one type, ``a`` arrays as int16[32] sub-arrays."""
    found = [(tid, f) for tid, f in reader.formats.items() if f.name == name]
    if not found:
        return None
    tid, fmt = found[0]
    if tid >= len(reader.offsets):
        return None
    offs = np.asarray(reader.offsets[tid], dtype=np.int64)
    offs = offs[offs + fmt.len <= buf.size]
    if offs.size == 0 or len(fmt.columns) != len(fmt.format):
        return None
    fields: list[tuple] = []
    for col, ch in zip(fmt.columns, fmt.format, strict=True):
        if ch == "a":
            fields.append((col, *_ISBD_ARRAY))
        elif ch in _NP_DTYPES:
            fields.append((col, _NP_DTYPES[ch]))
        else:
            return None
    dtype = np.dtype(fields)
    if dtype.itemsize != fmt.len - 3:
        return None
    return offs, _gather(buf, offs, fmt.len, dtype)


def _decode_batches(reader, log: FlightLog) -> list[ImuBatch]:
    """Batch-sampler captures: each ISBH header joined to the ISBD blocks that follow it."""
    buf = np.frombuffer(reader.data_map, dtype=np.uint8)
    head, data = _view_records(reader, buf, "ISBH"), _view_records(reader, buf, "ISBD")
    if head is None or data is None:
        return []
    h_off, h = head
    d_off, d = data
    order = np.argsort(h_off)
    h_off, h = h_off[order], h[order]
    # Each ISBD belongs to the latest ISBH before it in the file with the same sequence
    # number (N is a uint16 and wraps on long logs).
    owner = np.searchsorted(h_off, d_off, side="right") - 1
    ok = owner >= 0
    ok[ok] = d["N"][ok] == h["N"][owner[ok]]
    if not np.any(ok):
        return []
    origin = log.meta.start_time_s or 0.0
    opt = int(log.params.get("INS_LOG_BAT_OPT", 0))
    n_imu = _imu_count(log)
    # Whether a post-filter batch carries the instance offset (see Write_ISBH).
    offset = bool(opt & _BAT_OPT_PRE_POST) or (bool(opt & _BAT_OPT_POST) and bool(opt & _BAT_OPT_SENSOR_RATE))
    seen = {(int(t), int(i)) for t, i in zip(h["type"], h["instance"], strict=True)}
    batches: list[ImuBatch] = []
    # Group the blocks by batch once (sorted by owner, then seqno) instead of masking per batch.
    d, owner = d[ok], owner[ok]
    by_batch = np.lexsort((d["seqno"], owner))
    d, owner = d[by_batch], owner[by_batch]
    keys, starts = np.unique(owner, return_index=True)
    for k, rows in zip(keys, np.split(d, starts[1:]), strict=True):
        # Keep the contiguous run of blocks from seqno 0 (a dropped block ends the batch).
        expect = np.arange(rows.size)
        run = int(np.argmax(rows["seqno"] != expect)) if np.any(rows["seqno"] != expect) else rows.size
        rows = rows[:run]
        hdr = h[k]
        sensor = _BATCH_SENSOR.get(int(hdr["type"]))
        mul = float(hdr["mul"]) or 1.0
        rate = float(hdr["smp_rate"])
        if rows.size == 0 or sensor is None or not rate > 0:
            continue
        inst = int(hdr["instance"])
        post: bool | None
        if offset and n_imu is None:
            # Without the gyro count the offset post-filter instances cannot be told apart.
            post = None
        else:
            n = n_imu or 1
            shifted = offset and inst >= n
            if shifted:
                inst -= n
            post = _batch_is_post(opt, shifted, (int(hdr["type"]), inst + n) in seen)
        batches.append(
            ImuBatch(
                time_s=float(hdr["TimeUS"]) / 1e6 - origin,
                sensor=sensor,
                instance=inst,
                post_filter=post,
                rate_hz=rate,
                x=rows["x"].reshape(-1).astype(np.float32) / mul,
                y=rows["y"].reshape(-1).astype(np.float32) / mul,
                z=rows["z"].reshape(-1).astype(np.float32) / mul,
            )
        )
    return batches


def _batch_is_post(opt: int, shifted: bool, sibling_shifted: bool) -> bool | None:
    """Whether a batch holds filtered samples (None when the log cannot tell).

    A pass flagged post-filter takes filtered samples only when sensor-rate sampling is
    off for that IMU: at sensor rate the backend always feeds the sampler raw samples
    (_notify_new_gyro/accel_sensor_rate_sample, AP_InertialSensor_Backend.cpp), though
    Write_ISBH still offsets the instance. ``shifted``: this batch carries the offset;
    ``sibling_shifted``: the same sensor's offset batches exist in the log.
    """
    sensor_rate = bool(opt & _BAT_OPT_SENSOR_RATE)
    if opt & _BAT_OPT_PRE_POST:
        if not shifted:
            return False
        # Offset either way; filtered only if this IMU was not sampled at sensor rate.
        return None if sensor_rate else True
    if opt & _BAT_OPT_POST:
        # With sensor rate, the offset appears only when sensor-rate sampling is on, and
        # then every pass is raw; without it every pass is filtered.
        return not (sensor_rate and (shifted or sibling_shifted))
    return False


def _imu_count(log: FlightLog) -> int | None:
    """Gyros on the board: the IMU instances logged, else the detected gyro IDs (None if unknown)."""
    n = len(log.instances("IMU"))
    if n == 0:
        n = sum(1 for k in ("INS_GYR_ID", "INS_GYR2_ID", "INS_GYR3_ID") if log.params.get(k))
    return n or None


def _cstr(raw: bytes) -> str:
    """pymavlink's null_term(): decode, then cut at the first NUL."""
    s = raw.decode(errors="backslashreplace")
    i = s.find("\0")
    return s[:i] if i != -1 else s


def _columns_via_pymavlink(reader, fmt, offs: np.ndarray) -> dict[str, np.ndarray]:
    """Columns for a type the vectorised path can't view (e.g. ``a`` int16[32] arrays)."""
    rows: list[dict] = []
    for ofs in offs:
        reader.offset = int(ofs)
        m = reader._parse_next()
        if m is None:
            continue
        d = m.to_dict()
        d.pop("mavpackettype", None)
        rows.append(d)
    cols: dict[str, np.ndarray] = {}
    for col in fmt.columns:
        vals = [r.get(col) for r in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            cols[col] = np.array(vals, dtype=float)
        else:
            arr = np.empty(len(vals), dtype=object)
            arr[:] = vals
            cols[col] = arr
    return cols


def _read_records(reader) -> tuple[dict[str, list[dict]], LogIntegrity, str | None]:
    """Fallback: pymavlink's own per-message decoding (slow, but handles anything)."""
    messages: dict[str, list[dict]] = {}
    integrity = LogIntegrity.OK
    detail: str | None = None
    parsed = 0
    while True:
        try:
            m = reader.recv_match()
        except Exception as exc:  # noqa: BLE001 - truncated/corrupt tail
            integrity = LogIntegrity.TRUNCATED
            detail = f"parse stopped after {parsed} messages: {type(exc).__name__}: {exc}"
            break
        if m is None:
            break
        mtype = m.get_type()
        if mtype in _SKIP_TYPES:
            continue
        try:
            d = m.to_dict()
        except Exception:  # noqa: BLE001
            continue
        d.pop("mavpackettype", None)
        # Only TimeUS/TimeMS drive timestamps (handled in FlightLog). We do NOT
        # fall back to DFReader's _timestamp: for a GPS-clocked log that is a Unix
        # epoch (~1.7e9 s), and records without TimeUS (e.g. FILE) would otherwise
        # poison the time base and produce absurd durations.
        messages.setdefault(mtype, []).append(d)
        parsed += 1
    return messages, integrity, detail


def _split_old_position(reader, out: dict[str, dict[str, np.ndarray]]) -> None:
    """Add PSCN and PSCE (metres) from the one position controller record of a log from before 4.1."""
    for name, fields in _OLD_POSITION.items():
        cols = out.get(name)
        # Plane and Rover have an NTUN of their own, without these fields.
        if (
            cols is None
            or "PSCN" in out
            or not {f"{old}{ax}" for old in fields.values() for ax in "XY"} <= set(cols)
        ):
            continue
        scale = 0.01 if name == "NTUN" else _declared_multiplier(reader, name)
        if scale is None:
            continue  # metres or centimetres is unknown
        clock = {k: v for k, v in cols.items() if k in ("TimeUS", "TimeMS")}
        for ax, later in (("X", "N"), ("Y", "E")):
            out[f"PSC{later}"] = clock | {
                f"{new}{later}": cols[f"{old}{ax}"].astype(np.float64) * scale for new, old in fields.items()
            }


def _declared_multiplier(reader, name: str) -> float | None:
    """The multiplier FMTU gives the second field of message ``name``, None when the log does not say.

    Read from the record: pymavlink's own units stay empty when a log's UNIT records come after FMTU (Copter 3.6).
    """
    ids = {f.name: (tid, f) for tid, f in reader.formats.items()}
    if "FMTU" not in ids or name not in ids:
        return None
    tid, fmt = ids["FMTU"]
    offs = np.asarray(reader.offsets[tid], dtype=np.int64)
    if not offs.size:
        return None
    units = _columns_via_pymavlink(reader, fmt, offs[offs + fmt.len <= len(reader.data_map)])
    of_type = zip(units.get("FmtType", ()), units.get("MultIds", ()), strict=False)
    mults = [str(m) for k, m in of_type if k == ids[name][0]]
    return _MULTIPLIERS.get(mults[-1][1:2]) if mults else None


def _extract_instance_fields(reader) -> dict[str, str]:
    """Message name -> instance field, from the log's own FMTU ``#`` unit declarations."""
    out: dict[str, str] = {}
    for fmt in (getattr(reader, "formats", None) or {}).values():
        name = getattr(fmt, "name", None)
        field = getattr(fmt, "instance_field", None)
        if isinstance(name, str) and isinstance(field, str):
            out[name] = field
    return out


# DataFlash tolerates up to ~528 trailing bytes of block padding; a longer run of a
# single fill byte (0x00 / 0xFF) at EOF is the signature of a log cut short by a
# power loss or crash. Detected from the raw file so it is robust regardless of
# whether pymavlink uses its fast (C) or slow (Python) indexer.
_PAD_TOLERANCE = 528


def _assess_tail(path: str, integrity: LogIntegrity, detail: str | None) -> tuple[LogIntegrity, str | None]:
    """Flag truncation from a long run of fill bytes (0x00/0xFF) at end-of-file."""
    if integrity != LogIntegrity.OK:
        return integrity, detail
    try:
        size = os.path.getsize(path)
        window = min(8192, size)
        with open(path, "rb") as fh:
            fh.seek(size - window)
            data = fh.read(window)
    except OSError:
        return integrity, detail
    if not data:
        return integrity, detail
    last = data[-1]
    if last not in (0x00, 0xFF):
        return integrity, detail
    run = 0
    for b in reversed(data):
        if b == last:
            run += 1
        else:
            break
    if run > _PAD_TOLERANCE:
        return LogIntegrity.TRUNCATED, (
            f"log ends with {run}{'+' if run == window else ''} bytes of 0x{last:02X} fill "
            f"(> {_PAD_TOLERANCE}); the log was likely truncated by a power loss or crash mid-write."
        )
    return integrity, detail


def _coverage(reader) -> tuple[int, int, int, int]:
    """(data records, bytes between records that no record covers, runs of such bytes,
    bytes after the last record).

    A DataFlash log is records laid end to end, so every byte from the first record to
    the last belongs to one. Bytes that do not (a block of garbage, a record of a type no
    FMT defines) are corruption the indexer stepped over. This reads pymavlink's index,
    not its stderr warnings: the compiled indexer (``dfindexer``, the default) prints
    those below Python, where redirect_stderr cannot see them. pymavlink stops indexing
    at a record whose type has no FMT, so everything after it goes unread; the bytes
    after the last record tell that apart from a partly written last record.
    """
    starts: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    records = 0
    for tid, fmt in reader.formats.items():
        if tid >= len(reader.offsets) or not reader.offsets[tid]:
            continue
        offs = np.asarray(reader.offsets[tid], dtype=np.int64)
        starts.append(offs)
        lengths.append(np.full(offs.size, fmt.len, dtype=np.int64))
        if fmt.name != "FMT":
            records += int(offs.size)
    if not starts:
        return 0, 0, 0, 0
    s = np.concatenate(starts)
    order = np.argsort(s, kind="stable")
    s = s[order]
    ends = s + np.concatenate(lengths)[order]
    gaps = s[1:] - ends[:-1]
    gaps = gaps[gaps > 0]
    lead = int(s[0])  # bytes before the first record
    tail = max(0, int(reader.data_len) - int(ends.max()))
    return records, int(gaps.sum()) + lead, int(gaps.size) + (1 if lead else 0), tail


def _assess_gaps(
    gap_bytes: int, gap_runs: int, tail_bytes: int, size: int, integrity: LogIntegrity, detail: str | None
) -> tuple[LogIntegrity, str | None]:
    """Flag bytes inside the log that are not records, and a log whose reading stopped early.

    A tail up to _PAD_TOLERANCE is block-logging page padding; a longer tail of fill bytes
    is a truncation _assess_tail already reported (integrity no longer OK by then).
    """
    notes = []
    if gap_bytes > 0:
        notes.append(
            f"{gap_bytes} byte(s) in {gap_runs} place(s) inside the log are not valid records "
            "(corrupt write, SD card error or a message with no format); the records around them were read."
        )
    if tail_bytes > _PAD_TOLERANCE and integrity == LogIntegrity.OK:
        pct = 100.0 * tail_bytes / max(1, size)
        notes.append(
            f"Reading stopped {tail_bytes} byte(s) ({pct:.0f}% of the file) before its end, at a record "
            "the decoder could not place (corrupt data or a message with no format); nothing after it "
            "was analysed."
        )
    if not notes:
        return integrity, detail
    note = " ".join(notes)
    if integrity == LogIntegrity.OK:
        return LogIntegrity.PARTIAL, note
    return integrity, f"{detail} Also: {note}" if detail else note


def _assess_integrity(
    stderr_text: str, integrity: LogIntegrity, detail: str | None
) -> tuple[LogIntegrity, str | None]:
    """Flag truncation from DFReader's stderr warnings ('bad header'/'bad msg').

    A run of these almost always means the log ends in garbage — a power loss or
    crash that cut the write short. That truncation is itself diagnostic.
    """
    if integrity != LogIntegrity.OK:
        return integrity, detail
    low = stderr_text.lower()
    if "bad header" in low or "bad msg" in low:
        lines = [ln for ln in stderr_text.strip().splitlines() if ln.strip()]
        first = lines[0][:140] if lines else ""
        return LogIntegrity.TRUNCATED, (
            f"DataFlash parser reported {len(lines)} corrupt/garbage record(s); the log is "
            f"likely truncated (power loss or crash mid-write). First: {first!r}"
        )
    return integrity, detail


def _extract_params(log: FlightLog, reader) -> dict[str, float]:
    """Final value of every parameter (last PARM record wins, as in pymavlink)."""
    out: dict[str, float] = {}
    for rec in log.get("PARM"):
        name, value = rec.get("Name"), rec.get("Value")
        if (
            isinstance(name, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)  # a NaN/inf value is no setting, and breaks the JSON output
        ):
            out[name] = float(value)
    if out:
        return out
    raw = getattr(reader, "params", None) or {}
    for k, v in raw.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out[str(k)] = f
    return out


def _extract_firmware(log: FlightLog) -> tuple[str | None, str | None]:
    fw: str | None = None
    vehicle: str | None = None
    # Newer logs: VER message with a firmware string field.
    for rec in log.get("VER"):
        for key in ("FwString", "FWString", "fw_string"):
            if key in rec and isinstance(rec[key], str):
                fw = rec[key]  # type: ignore[assignment]
                vehicle = meta.vehicle_from_message(rec[key]) or vehicle  # type: ignore[arg-type]
                break
    # Classic: MSG text lines, the first matching a known vehicle prefix.
    for rec in log.get("MSG"):
        text = rec.get("Message") or rec.get("Msg")
        if isinstance(text, str):
            v = meta.vehicle_from_message(text)
            if v:
                vehicle = vehicle or v
                fw = fw or text.strip()
                break
    # A vendor's build prints its own name ("SimorghSoha V3.1.0"). Of the ArduPilot vehicles only Copter has both of these.
    if vehicle is None and {"FRAME_CLASS", "ATC_RAT_RLL_P"} <= log.params.keys():
        vehicle = "ArduCopter"
    # A log can name no firmware at all (forum 134825_0). Only Plane has the pitch controller's time constant.
    if vehicle is None and "PTCH2SRV_TCONST" in log.params:
        vehicle = "ArduPlane"
    return fw, vehicle


def _extract_modes(log: FlightLog, kind: str | None = None) -> list[str]:
    seen: list[str] = []
    for rec in log.get("MODE"):
        num = rec.get("ModeNum", rec.get("Mode"))
        if not isinstance(num, (int, float, str)) or isinstance(num, bool):
            continue
        name = meta.mode_name(num if isinstance(num, str) else int(num), kind)
        if name not in seen:
            seen.append(name)
    return seen


# Altitude ABOVE HOME/take-off, in preference order. POS.Alt and GPS.Alt are
# AMSL (metres above sea level), so mixing them in would report e.g. ~585 m for a
# vehicle sitting on the ground at Canberra; only relative sources are used.
# POS.RelHomeAlt: AP_AHRS LogStructure.h; CTUN.Alt (Copter, relative to EKF origin)
# and BARO.Alt (relative to the ground-level calibration): Copter-4.6.3 sources.
_REL_ALT_SOURCES = (("POS", "RelHomeAlt"), ("CTUN", "Alt"), ("BARO", "Alt"))


def _extract_max_alt(log: FlightLog) -> float | None:
    """The highest climb of an armed stretch (as in ``flights``); without one, the first relative source's maximum.

    On the ground the EKF's height drifts and is reset: 83360_0 read 30 m there and flew no higher than 15 m.
    """
    if log.armed_intervals():
        return log.highest_climb()
    for mtype, field in _REL_ALT_SOURCES:
        # First instance only: a second barometer is never mixed into the primary's altitude.
        insts = log.instances(mtype)
        _, vals = log.series(mtype, field, insts[0] if insts else None)
        if vals.size:
            return float(np.max(vals))
    return None
