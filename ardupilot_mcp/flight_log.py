# SPDX-License-Identifier: AGPL-3.0-only
"""In-memory flight-log domain model.

Deliberately free of any ``pymavlink`` dependency: checks, the orchestrator and
their tests all operate on this pure structure, so the entire logic layer is
testable with synthetic logs and never needs a real ``.bin`` file. Binary
parsing lives in :mod:`ardupilot_mcp.parser` and produces a ``FlightLog``.

Storage is columnar: each message type is a table of numpy arrays (one per
field) plus a flight-relative ``timestamp`` array in seconds (derived from
``TimeUS``/``TimeMS``). A 20-minute log with 400 Hz IMU data is ~1.6 M records;
as one Python dict per record it took ~1.5 GB, as columns it takes ~100 MB.
``get()`` still hands out plain ``dict`` records (with a ``timestamp`` key) for
the small, event-like message types checks iterate over (ERR/EV/MODE/MSG/...).
"""

from __future__ import annotations

import functools
import math
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

import numpy as np

from . import ardupilot_meta as meta
from .model import LogIntegrity, LogSummary

Record = dict[str, float | int | str]

# With LOG_DISARMED=0 the logger also records for 15 s after a disarm or a refused arming
# (HAL_LOGGER_ARM_PERSIST, AP_Logger.cpp), then pauses until the vehicle arms. Design choice: a
# pause in the attitude record at least this long, before the first AUTO_ARMED (15) or NOT_LANDED
# (28) event of a log that opens disarmed, is that wait, and the arming is at its end.
ARM_PERSIST_GAP_S = 5.0
# ArduPlane/is_flying.cpp: isFlying falls 3.0 s after movement ends; 1.5 m/s of ground speed is movement.
IS_FLYING_LAG_S, GPS_MOVING_MS = 3.0, 1.5
# Events the firmware writes in one step (EV 54 or 11 with 56) carry timestamps this close.
SAME_EVENT_S = 0.5
# Design choice: timestamps far from the rest are garbage below this share of a stream, and a stretch after a long break from it on.
STRETCH_SHARE, STRETCH_RECORDS = 0.05, 20
# Design choice: a fixed-wing that never reached this GPS speed while the flag read 1 was carried or taxied.
NEVER_FLEW_MS = 5.0
# Design choices (docs/SOURCES.md): the craft flew when it rose FLEW_M or, for one that takes off rolling, moved at NEVER_FLEW_MS.
FLEW_M = 1.5
# Without a GPS nothing tells a barometer that the propellers suck down from a real height: one that sank this far below the
# arming and never rose as far above it (121399_0: 10 m down while it hovered indoors) gives none.
BARO_SANK_M = 3.0
# An EKF on a rangefinder or a camera and the barometer know nothing of each other. Without a GPS the barometer decides, as a
# rangefinder that hangs and a camera that drifts both read low (39705_0, 73658_0, 119838_0), unless the barometer moves BARO_SANK_M
# in the BARO_SANK_S after the disarm too (83770_0 drifts by 25 m on the ground). They disagree when they lie APART_M apart in
# APART_SHARE of the time: propeller wash alone gives 1.5 m (113798_0).
BARO_SANK_S, APART_M, APART_SHARE = 3.0, 2.0, 0.2
TAILSITTER_FRAME_CLASS = 10  # Q_FRAME_CLASS: AP_Motors_Class.h MOTOR_FRAME_TAILSITTER
# Design choice: a multicopter falls 100 m or more in this time without thrust, so one whose motors stood at idle for
# longer lies on the ground, whatever its land detector says (42625_0: "landed" one minute after the crash, on the switch to Stabilize).
IDLED_FALL_S = 5.0
EXTERNAL_NAV = 6  # EK3_SRCn_VELZ, AP_NavEKF_Source.h SourceZ
# Two heights without a third to judge between them: a barometer this much over twice the GPS climb jumped (126100_0).
BARO_BEYOND_GPS_M = 100.0
FIX_3D = 3
# Design choice: a stretch without servo records longer than both of these (the gap `timing` reports), after which no output
# of a copter moves again for at least this many records, hides the disarm. Motors that idle or stand at full stand still too, so
# they have to be at the value that stops them, and the barometer must not run more than LOST_DISARM_STILL_M meanwhile.
LOST_DISARM_GAP_S, LOST_DISARM_GAP_FACTOR, LOST_DISARM_RECORDS = 0.5, 10.0, 10
LOST_DISARM_STILL_M, LOST_DISARM_STILL_S = 5.0, 5.0
# With OneShot125 the firmware up to Copter 4.0 logs pulses of 125 to 250 us, an eighth of the usual width (53229_0, 47139_1).
ONESHOT125_MIN, ONESHOT125_MAX, ONESHOT125_DIVIDER = 100.0, 500.0, 8.0
MOTOR_FUNCTIONS = {*range(33, 41), *range(82, 86)}  # SERVOn_FUNCTION of motors 1 to 12
ARM_RESUME_GAP_S, ARM_MODE_TOL_S = 0.5, 0.3  # Copter: a pause that ends at the MODE record written on arming

#: Field that carries the sensor/core instance for multi-instance messages. Modern
#: firmware logs every instance under ONE message name (e.g. all IMUs as ``VIBE``),
#: distinguished only by this field (the ``#`` unit in the format's FMTU). Used for
#: synthetic logs; the parser overrides it with the log's own FMTU declarations.
#: Source: Copter-4.6.3 LogStructure.h (AP_InertialSensor, AP_GPS, AP_Logger,
#: AP_BattMonitor, AP_NavEKF3, AP_Baro).
DEFAULT_INSTANCE_FIELDS: dict[str, str] = {
    "VIBE": "IMU",
    "IMU": "I",
    "GPS": "I",
    "GPA": "I",
    "MAG": "I",
    "BAT": "Inst",
    "BARO": "I",
    "ARSP": "I",
    "XKF1": "C",
    "XKF2": "C",
    "XKF3": "C",
    "XKF4": "C",
    "XKF5": "C",
    "RFND": "Instance",
    "ESC": "Instance",  # AP_ESC_Telem/LogStructure.h: "TimeUS,Instance,RPM,..."
}

#: Before 4.1 a second (third, ...) sensor or EKF core was logged under its own message
#: name with the same fields: base name -> (instance field, member names, member i is
#: instance i). Folded into the base name with the modern instance field, so every check
#: sees them as it does on 4.1+ logs. Source: Copter-3.5.7 / 3.6.12 / 4.0.7
#: LogStructure.h (IMU2/3, GPS2, GPA2, MAG2/3, BAR2/3, BAT2-9, CUR2). The EKF loggers write
#: core 0 as NKF1-4 / XKF1-4, core 1 as NKF6-9 / XKF6-9 and, from 4.0, core 2 as NK11-14 /
#: XK11-14 (NKF5 / XKF5 is written for one core only).
LEGACY_INSTANCES: dict[str, tuple[str, tuple[str, ...]]] = {
    "IMU": ("I", ("IMU", "IMU2", "IMU3")),
    "GPS": ("I", ("GPS", "GPS2")),
    "GPA": ("I", ("GPA", "GPA2")),
    "MAG": ("I", ("MAG", "MAG2", "MAG3")),
    "BARO": ("I", ("BARO", "BAR2", "BAR3")),
    "BAT": ("Inst", ("BAT",) + tuple(f"BAT{k}" for k in range(2, 10))),
    "CURR": ("Inst", ("CURR", "CUR2")),
    **{
        f"{ekf}F{k}": ("C", (f"{ekf}F{k}", f"{ekf}F{k + 5}", f"{ekf}1{k}"))
        for ekf in ("NK", "XK")
        for k in range(1, 5)
    },
}

#: RATE is in deg/s since Copter-3.4 / ArduPlane-3.7.0; before that DataFlash::Log_Write_Rate multiplied
#: the gyro by AC_ATTITUDE_CONTROL_DEGX100 (ArduPlane-3.6.0). Its size over the gyro's is then 100 instead of
#: 1: design choice, the geometric middle of the two.
CENTIDEGREE_RATIO = 10.0
# Design choice: RCO2 and RCOU records at most this far apart belong together (microseconds on the forum logs, and
# RCOU comes every 40 to 100 ms).
HIGH_OUTPUTS_LAG_S = 0.02
# ATT comes at 10 Hz or more (ten_hz_logging_loop); under STARVED_ATT_HZ the logger lost it. Design choice: of about 200 forum logs with
# ANG only 144835_1 is there (0.05 Hz, 341,259 records dropped), the next (145143_0) has 4 Hz. ANG is thinned to STARVED_ANG_HZ or a little more.
STARVED_ATT_HZ, STARVED_ANG_HZ = 2.0, 25.0

#: Copter up to 3.3 logged the outputs and the throttle under other names: RCOU fields Chan1.. (3.2) or Ch1.. (3.3)
#: for C1.., CTUN.ThrIn and ThrOut (0-1000) for ThI and ThO (0-1) (libraries/DataFlash/DataFlash.h and
#: ArduCopter/Log.pde of ArduCopter-3.2.1 and Copter-3.3). Its RATE outputs are not shares either: roll and pitch reach
#: +/-5000 and yaw +/-4500 (AC_ATTITUDE_RATE_RP/YAW_CONTROLLER_OUT_MAX, AC_AttitudeControl.h), the throttle 1000.
OLD_OUTPUT_FIELD = re.compile(r"Ch(?:an)?(\d+)")
OLD_CTUN_THROTTLE = {"ThrIn": "ThI", "ThrOut": "ThO"}
#: Plane wrote CTUN with these names up to 4.0 and QTUN up to 3.9 (ArduPlane/Log.cpp of ArduPlane-3.8.5, 3.9.11 and
#: ArduPlane 4.0 logs); units and scale are the later ones, percent in CTUN and 0-1 in QTUN.
OLD_PLANE_CTUN = {"ThrOut": "ThO", "ThrDem": "ThD", "Aspd": "As"}
OLD_PLANE_QTUN = {"ThrOut": "ThO", "AngBst": "ABst", "BarAlt": "BAlt"}
OLD_RATE_FULL = {"ROut": 5000.0, "POut": 5000.0, "YOut": 4500.0, "AOut": 1000.0}
#: A share of full output passes 1 by a little when its terms add up; design choice, far from both scales.
OLD_RATE_MIN, OLD_RATE_RECORDS = 10.0, 5
#: "Frame: QUAD" (FRAME_CONFIG_STRING) names the class in logs from before Copter 3.5, whose firmware was built for one
#: frame and has no FRAME_CLASS. Values: AP_Motors_Class.h.
OLD_FRAME_CLASS = {
    "QUAD": 1, "HEXA": 2, "OCTA": 3, "OCTA_QUAD": 4, "Y6": 5, "HELI": 6, "TRI": 7, "SINGLE": 8, "COAX": 9,
}  # fmt: skip


@dataclass
class LogMeta:
    vehicle_type: str | None = None
    vehicle_kind: str | None = None  # copter/heli/plane/rover/sub/tracker/unknown
    #: Copter's FRAME_CLASS as a telemetry log's messages tell it, for when its parameters do not.
    frame_class: int | None = None
    firmware_version: str | None = None
    board: str | None = None
    start_time_s: float | None = None
    duration_s: float | None = None
    integrity: LogIntegrity = LogIntegrity.OK
    integrity_detail: str | None = None
    #: True when later records follow the last one that could be read: the log's end is not the recording's.
    end_unread: bool = False
    #: "dataflash" (the onboard .bin log) or "tlog" (a ground station's MAVLink telemetry log).
    source: Literal["dataflash", "tlog"] = "dataflash"
    #: True when the log records the arm state throughout (a telemetry log's heartbeats), so
    #: its arm/disarm records are complete and no arming is inferred from LOG_DISARMED.
    arming_recorded: bool = False
    flight_modes: list[str] = field(default_factory=list)
    max_altitude_m: float | None = None


@dataclass
class ImuBatch:
    """One batch-sampler capture (ISBH header + its ISBD blocks): raw IMU at full rate.

    AP_InertialSensor's BatchSampler logs ``smp_cnt`` consecutive samples of one sensor
    as int16 scaled by ``mul`` (BatchSampler.cpp). ``post_filter`` is True for samples taken
    after the filters, False for raw ones, None when the log cannot tell (INS_LOG_BAT_OPT).
    """

    time_s: float  # when the header was written (ISBH.TimeUS), on the log's rebased clock
    sensor: str  # "gyro" or "accel"
    instance: int
    post_filter: bool | None
    rate_hz: float
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray


class _Table:
    """One message type: equal-length field columns plus a seconds time base.

    Numeric columns hold NaN where a record lacks the field (dict-built tables);
    string columns are object arrays with ``None`` for missing values.
    """

    __slots__ = ("cols", "n", "t", "int_cols", "_records")

    def __init__(self, cols: dict[str, np.ndarray], n: int, int_cols: set[str] | None = None) -> None:
        self.cols = cols
        self.n = n
        self.int_cols = (
            int_cols if int_cols is not None else {k for k, v in cols.items() if v.dtype.kind in "iu"}
        )
        self.t = _time_base(cols, n)
        self._records: list[Record] | None = None

    @classmethod
    def from_records(cls, records: list[Record]) -> _Table:
        n = len(records)
        keys: dict[str, None] = {}
        for r in records:
            for k in r:
                keys.setdefault(k, None)
        cols: dict[str, np.ndarray] = {}
        ints: set[str] = set()
        for k in keys:
            vals = [r.get(k) for r in records]
            present = [v for v in vals if v is not None]
            if present and all(_is_number(v) for v in present):
                cols[k] = np.array([np.nan if v is None else float(v) for v in vals], dtype=float)
                if all(isinstance(v, int) for v in present):
                    ints.add(k)
            else:
                arr = np.empty(n, dtype=object)
                arr[:] = vals
                cols[k] = arr
        return cls(cols, n, ints)

    def rename(self, names: dict[str, str]) -> None:
        self.cols = {names.get(k, k): v for k, v in self.cols.items()}
        self.int_cols = {names.get(k, k) for k in self.int_cols}

    def scale(self, name: str, factor: float) -> None:
        if self.cols[name].dtype != object:
            self.cols[name] = self.cols[name] * factor
            self.int_cols.discard(name)

    def records(self) -> list[Record]:
        """The table as plain dicts (built once, then cached)."""
        if self._records is not None:
            return self._records
        names = [k for k in self.cols if k != "timestamp"]
        out: list[Record] = []
        for i in range(self.n):
            rec: Record = {}
            for k in names:
                v = self.cols[k][i]
                if v is None:
                    continue
                if isinstance(v, (str, bytes)):
                    rec[k] = v.decode(errors="backslashreplace") if isinstance(v, bytes) else v
                    continue
                fv = float(v)
                if math.isnan(fv):
                    # Missing in a dict-built table (an int column with gaps is stored as
                    # float NaN); a real NaN sample is indistinguishable and equally
                    # unusable, so it is left out too.
                    continue
                rec[k] = int(v) if k in self.int_cols else fv
            ts = self.t[i]
            if not math.isnan(ts):
                rec["timestamp"] = float(ts)
            out.append(rec)
        self._records = out
        return out


def _time_base(cols: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Seconds timestamps per record from timestamp/TimeUS/TimeMS (NaN when absent)."""
    for name, per_s in (("timestamp", 1.0), ("TimeUS", 1e6), ("TimeMS", 1e3)):
        col = cols.get(name)
        if col is not None and col.dtype != object:
            # Divide (not multiply by 1e-6): exact for whole-ms stamps, so window
            # bounds like start_s=0.2 include the sample logged at 200000 us.
            return col.astype(float) / per_s
    return np.full(n, np.nan)


_T = TypeVar("_T")


def kept(fn: Callable[[FlightLog], _T]) -> Callable[[FlightLog], _T]:
    """Work ``fn(log)`` out once per log, for what many checks ask: a log does not change after it is read. Do not edit the result."""

    @functools.wraps(fn)
    def once(log: FlightLog) -> _T:
        if once not in log._kept:
            log._kept[once] = fn(log)
        return log._kept[once]

    return once


@kept
def _idled(log: FlightLog) -> list[tuple[float, float]]:
    """(start, end) of every time all motors of a multicopter stayed at ground idle or below for longer than IDLED_FALL_S."""
    from .checks.thrust_loss import highest_motor  # late: the checks read this module

    t, highest, idle = highest_motor(log)
    edges = np.flatnonzero(np.diff((highest <= idle).astype(int), prepend=0, append=0))
    return [
        (float(t[a]), float(t[b - 1]))
        for a, b in zip(edges[::2], edges[1::2], strict=True)
        if t[b - 1] - t[a] > IDLED_FALL_S
        and np.diff(t[a:b]).max() <= 1.0  # no outputs recorded, nothing known
    ]


class FlightLog:
    """A parsed flight log: messages grouped by type, plus params and metadata."""

    def __init__(
        self,
        messages: dict[str, list[Record]] | None = None,
        params: dict[str, float] | None = None,
        meta: LogMeta | None = None,
        path: str = "",
        _copy: bool = True,
        instance_fields: dict[str, str] | None = None,
        columns: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> None:
        self.path = path
        self.params: dict[str, float] = dict(params or {})
        self.meta = meta or LogMeta()
        self._instance_fields = dict(DEFAULT_INSTANCE_FIELDS)
        if instance_fields:
            self._instance_fields.update(instance_fields)
        # mtype -> {instance: record indices}; built lazily per type.
        self._instance_index: dict[str, dict[int, np.ndarray]] = {}
        self._tables: dict[str, _Table] = {}
        # Batch-sampler captures (ISBH/ISBD), kept apart from the per-record tables and
        # decoded on first use (only the notch advice reads them; see ``batches``).
        self._batches: list[ImuBatch] = []
        self._batch_loader: Callable[[FlightLog], list[ImuBatch]] | None = None
        # The MCP server runs tools on worker threads that share one parsed log, so the
        # lazily built parts (batches, instance index) are built under this lock.
        self._lazy_lock = threading.RLock()
        self._kept: dict[Callable, Any] = {}  # see ``kept``
        for mtype, records in (messages or {}).items():
            self._tables[mtype] = _Table.from_records(records)
        for mtype, cols in (columns or {}).items():
            n = len(next(iter(cols.values()))) if cols else 0
            self._tables[mtype] = _Table(cols, n)
        #: Base names whose instances were folded in from pre-4.1 per-instance messages.
        self.merged_legacy: dict[str, list[str]] = self._merge_legacy_instances()
        self._scale_centidegree_rates()
        self._modernise_old_copter_fields()
        self._modernise_old_plane_fields()
        self._widen_oneshot_pulses()
        self._join_high_outputs()
        self._fill_starved_attitude()
        self._rebase_times()

    # -- construction helpers ------------------------------------------------

    def _merge_legacy_instances(self) -> dict[str, list[str]]:
        """Fold pre-4.1 per-instance messages (IMU2, NKF6, ...) into their base name.

        Only when the base has no instance field of its own and every member has exactly
        the base's fields, so a modern log, or an unrelated message that happens to share a
        name, is never touched. The member tables stay available under their own names.
        """
        merged: dict[str, list[str]] = {}
        for base, (field_name, members) in LEGACY_INSTANCES.items():
            present = [(i, m) for i, m in enumerate(members) if m in self._tables and self._tables[m].n > 0]
            if base == "GPS" and present and present[0][1] != base:
                # Only the second receiver sent data (forum log 73128_1): it is the GPS the vehicle flew on.
                self._tables["GPS"] = self._tables[present[0][1]]
                merged["GPS"] = [present[0][1]]
            if len(present) < 2 or present[0][1] != base:
                continue
            names = set(self._tables[base].cols)
            declared = self._instance_fields.get(base)
            if field_name in names or (declared is not None and declared in names):
                continue
            if any(set(self._tables[m].cols) != names for _, m in present):
                continue
            tables = [self._tables[m] for _, m in present]
            inst = np.concatenate(
                [np.full(t.n, i, dtype=np.int64) for (i, _), t in zip(present, tables, strict=True)]
            )
            # Interleave by time, as 4.1+ logs them (stable: equal stamps keep member order).
            # Reordered column by column so only one concatenated temporary is alive at a time.
            order = np.argsort(np.concatenate([t.t for t in tables]), kind="stable")
            cols = {k: np.concatenate([t.cols[k] for t in tables])[order] for k in self._tables[base].cols}
            cols[field_name] = inst[order]
            # A field is integer only if it is integer in every member (else int() truncates).
            int_cols = set.intersection(*(t.int_cols for t in tables)) | {field_name}
            self._tables[base] = _Table(cols, int(inst.size), int_cols)
            self._instance_fields[base] = field_name
            merged[base] = [m for _, m in present]
        return merged

    def _scale_centidegree_rates(self) -> None:
        """Bring RATE to deg/s in logs whose firmware wrote it in centidegrees per second.

        Decided from the log itself, not from the version text (often missing or edited): the
        measured rates (RATE.R/P/Y) and the gyro (IMU.Gyr*, rad/s) are the same quantity.
        """
        rate, imu = self._tables.get("RATE"), self._tables.get("IMU")
        pairs = (("R", "GyrX"), ("P", "GyrY"), ("Y", "GyrZ"))
        if rate is None or imu is None:
            return
        if any(r not in rate.cols or g not in imu.cols for r, g in pairs):
            return

        # The gyro at the moments RATE was logged: RATE may cover only the flight, IMU the whole log.
        known = np.isfinite(imu.t)
        if not known.any():
            return
        order = np.argsort(imu.t[known], kind="stable")
        measured, gyro = [], []
        for r, g in pairs:
            col = self._numeric(imu.cols[g])[known][order]
            measured.append(np.abs(self._numeric(rate.cols[r])))
            gyro.append(np.abs(np.degrees(np.interp(rate.t, imu.t[known][order], col))))
        both = np.isfinite(measured) & np.isfinite(gyro)
        if not both.any():
            return
        gyro_dps = float(np.median(np.array(gyro)[both]))
        if gyro_dps <= 0.0 or float(np.median(np.array(measured)[both])) < CENTIDEGREE_RATIO * gyro_dps:
            return
        for k in ("RDes", "R", "PDes", "P", "YDes", "Y"):
            if k in rate.cols and rate.cols[k].dtype != object:
                rate.scale(k, 1.0 / 100.0)

    def _modernise_old_copter_fields(self) -> None:
        """Give the outputs and throttle of a Copter 3.3 or older log, and Plane's airspeed before 4.1, their later names."""
        for name in ("RCOU", "RCIN"):
            table = self._tables.get(name)
            if table is not None and "C1" not in table.cols:
                table.rename({k: f"C{m[1]}" for k in table.cols if (m := OLD_OUTPUT_FIELD.fullmatch(k))})
        ctun, rate = self._tables.get("CTUN"), self._tables.get("RATE")
        if ctun is not None and set(OLD_CTUN_THROTTLE) <= set(ctun.cols):  # Plane's CTUN has ThrOut alone
            for old in OLD_CTUN_THROTTLE:
                ctun.scale(old, 1.0 / 1000.0)
            ctun.rename(OLD_CTUN_THROTTLE)
        # Copter 3.2 and the Solo wrote CURR as int16 in hundredths of a volt and an ampere (Log_Write_Current,
        # ArduCopter/Log.pde of ArduCopter-3.2.1); every later CURR is a float in V and A.
        curr = self._tables.get("CURR")
        if curr is not None and "Vcc" in curr.cols and {"Volt", "Curr"} <= curr.int_cols:
            for k in ("Volt", "Curr"):
                curr.scale(k, 1.0 / 100.0)
        if rate is not None and set(OLD_RATE_FULL) <= set(rate.cols):
            # A damaged FMT record can turn a number column into text: _numeric reads that as NaN.
            outs = {k: self._numeric(rate.cols[k]) for k in OLD_RATE_FULL}
            peak = max(float(np.nanmax(np.abs(outs[k]), initial=0.0)) for k in ("ROut", "POut", "YOut"))
            # One damaged record does not make a log an old one.
            if peak > OLD_RATE_MIN and np.count_nonzero(outs["AOut"] > OLD_RATE_MIN) >= OLD_RATE_RECORDS:
                for k, full in OLD_RATE_FULL.items():
                    rate.scale(k, 1.0 / full)

    def _modernise_old_plane_fields(self) -> None:
        """Give the throttle and airspeed of a Plane 4.0 or older log their later names."""
        ctun, qtun = self._tables.get("CTUN"), self._tables.get("QTUN")
        # NavRoll: Plane's CTUN, not Copter's or Rover's.
        if ctun is not None and {"NavRoll", "ThrOut"} <= set(ctun.cols):
            ctun.rename(OLD_PLANE_CTUN)
        # Early QuadPlane firmware wrote 0-1000: left under its old name, which no reader takes for a share.
        thr = self._numeric(qtun.cols["ThrOut"]) if qtun is not None and "ThrOut" in qtun.cols else None
        if qtun is not None and thr is not None and np.nanmax(thr, initial=0.0) <= 2.0:
            qtun.rename(OLD_PLANE_QTUN)

    def _widen_oneshot_pulses(self) -> None:
        """Give OneShot125 outputs the usual width, so that every check reads them on MOT_PWM_MIN to MOT_PWM_MAX."""
        table = self._tables.get("RCOU")
        if table is None:
            return
        for name in [k for k in table.cols if re.fullmatch(r"C\d+", k)]:
            highest = float(np.nanmax(self._numeric(table.cols[name]), initial=0.0))
            if ONESHOT125_MIN < highest < ONESHOT125_MAX:
                table.scale(name, ONESHOT125_DIVIDER)

    def _join_high_outputs(self) -> None:
        """Give RCOU, which ends at output 14, the outputs 15 to 18 that the firmware writes right after it as RCO2."""
        low, high = self._tables.get("RCOU"), self._tables.get("RCO2")
        if low is None or high is None or not high.n:
            return
        at = np.clip(np.searchsorted(high.t, low.t), 0, high.n - 1)
        together = np.abs(high.t[at] - low.t) <= HIGH_OUTPUTS_LAG_S
        for name in ("C15", "C16", "C17", "C18"):
            if name in high.cols and name not in low.cols:
                low.cols[name] = np.where(together, self._numeric(high.cols[name])[at], np.nan)

    def _fill_starved_attitude(self) -> None:
        """Take the attitude from ANG where the logger dropped nearly every ATT record.

        AC_AttitudeControl::Write_ANG (Copter and Plane since 4.6) writes ATT's angles and targets in the fast loop, and a card that
        cannot keep up with that stream loses the 10 Hz messages first.
        """
        att, ang = self._tables.get("ATT"), self._tables.get("ANG")
        if ang is None or ang.n < 2:
            return
        span = float(ang.t[-1] - ang.t[0])
        if not span > 0 or (att is not None and att.n >= STARVED_ATT_HZ * span):
            return
        step = max(1, int(ang.n / span / STARVED_ANG_HZ))
        cols = {k: v[::step] for k, v in ang.cols.items() if k != "Dt"}
        self._tables["ATT"] = _Table(cols, len(next(iter(cols.values()))), ang.int_cols - {"Dt"})

    #: High-rate flight-controller messages that reliably carry the boot clock.
    #: Used to anchor the flight duration so a message family on a *different*
    #: clock (e.g. old GPS-week time in pre-2015 logs) can't distort it.
    _CLOCK_REFERENCE_MSGS = ("IMU", "IMU2", "ATT", "CTUN", "RATE", "NKF1", "XKF1", "BARO", "RCOU")
    # Records that carry the same boot clock and may precede the reference stream.
    _EVENT_CLOCK_MSGS = ("EV", "ARM", "MODE", "MSG", "ERR")
    # Design choice: arming writes its records milliseconds before the first IMU sample.
    _MAX_EVENT_LEAD_S = 10.0

    def _rebase_times(self) -> None:
        """Shift timestamps to be flight-relative (start at 0).

        Raw DataFlash ``TimeUS`` is microseconds since boot, so a log that began
        logging 200 s after power-up has timestamps starting at ~200 s. That is
        confusing in a diagnosis ("clipping at 905 s" on a "781 s flight"), so we
        rebase every timestamp to seconds-from-log-start. ``meta.start_time_s``
        keeps the original boot-relative origin for reference, and all findings,
        ``query_timeseries`` and ``list_events`` then share one intuitive clock.

        The flight *duration* is taken from a high-rate flight-controller stream
        when available, not the global min/max, so an oddly-clocked message family
        (some pre-2015 logs put GPS time-of-week in GPS records) cannot inflate it.
        """
        finite = [tb.t[np.isfinite(tb.t)] for tb in self._tables.values()]
        finite = [f for f in finite if f.size]
        if not finite:
            return
        # Every tlog record carries the ground station's clock: its whole span counts, also when only heartbeats still arrive.
        ref = self._reference_span() if self.meta.source != "tlog" else None
        if ref is not None:
            lo, hi = ref  # robust FC-stream span (origin + duration)
            # Event records share the flight controller's clock and can come before the
            # first reference sample (logging that starts at arming writes EV ARM first),
            # so the origin moves back to them. GPS-family records stay out: some old
            # logs time them by GPS time of week. A value further back than
            # _MAX_EVENT_LEAD_S is a corrupt timestamp (TimeUS 0), not an earlier event.
            for name in self._EVENT_CLOCK_MSGS:
                tb = self._tables.get(name)
                if tb is None or not tb.n:
                    continue
                ts = tb.t[np.isfinite(tb.t) & (tb.t >= lo - self._MAX_EVENT_LEAD_S)]
                if ts.size:
                    lo = min(lo, float(ts.min()))
        else:
            lo = min(float(f.min()) for f in finite)
            hi = max(float(f.max()) for f in finite)
        if lo != 0.0:
            for tb in self._tables.values():
                tb.t = tb.t - lo
            hi -= lo
        if self.meta.start_time_s is None:
            self.meta.start_time_s = lo
        if self.meta.duration_s is None:
            self.meta.duration_s = max(0.0, hi)

    def _reference_span(self) -> tuple[float, float] | None:
        """Robust (start, end) of the reliable FC stream that spans the most time.

        Rejects gross outlier timestamps via an IQR fence (some old logs carry a
        single garbage TimeUS that would otherwise imply a multi-day flight) but
        keeps the exact min/max of the inliers, so a clean log's duration is
        unchanged. Picks the widest-spanning candidate so a stream that only
        covers part of the flight isn't chosen.
        """
        best: tuple[float, float] | None = None
        best_span = -1.0
        for name in self._CLOCK_REFERENCE_MSGS:
            tb = self._tables.get(name)
            if tb is None or not tb.n:
                continue
            ts = tb.t[np.isfinite(tb.t)]
            if ts.size < 10:
                continue
            q1, q3 = np.percentile(ts, [25, 75])
            iqr = q3 - q1
            inliers = ts
            if iqr > 0:
                fence = 5.0 * iqr  # far enough that clean data is never trimmed
                kept = ts[(ts >= q1 - fence) & (ts <= q3 + fence)]
                # A stretch recorded after a long break is no garbage: it holds many records (77440_0, a second flight).
                if kept.size and ts.size - kept.size < max(STRETCH_SHARE * ts.size, STRETCH_RECORDS):
                    inliers = kept
            lo, hi = float(inliers.min()), float(inliers.max())
            if hi - lo > best_span:
                best_span = hi - lo
                best = (lo, hi)
        return best

    # -- access --------------------------------------------------------------

    @property
    def batches(self) -> list[ImuBatch]:
        """Batch-sampler captures, decoded by the parser's loader the first time they are read.

        Raw sensor-rate data can be most of a large log, so it is not held for tools that
        never look at it. A loader that fails leaves no batches (they are optional data).
        """
        with self._lazy_lock:
            loader, self._batch_loader = self._batch_loader, None
            if loader is not None:
                try:
                    self._batches = loader(self)
                except Exception:  # noqa: BLE001 - batch data is optional; never fail a tool over it
                    self._batches = []
            return self._batches

    @batches.setter
    def batches(self, value: list[ImuBatch]) -> None:
        with self._lazy_lock:
            self._batches = list(value)
            self._batch_loader = None

    @property
    def available_messages(self) -> set[str]:
        return set(self._tables.keys())

    def has(self, mtype: str) -> bool:
        tb = self._tables.get(mtype)
        return tb is not None and tb.n > 0

    def has_all(self, *mtypes: str) -> bool:
        return all(self.has(m) for m in mtypes)

    def fields(self, mtype: str) -> list[str]:
        """Field names logged for ``mtype`` (excluding the derived ``timestamp``)."""
        tb = self._tables.get(mtype)
        return [k for k in tb.cols if k != "timestamp"] if tb is not None else []

    @property
    def is_tailsitter(self) -> bool:
        """A VTOL that stands on its tail. Before Q_TAILSIT_ENABLE (Plane 4.1) the frame class or a motor mask made it one
        (Tailsitter::setup, Plane-4.6.3)."""
        p = self.params
        mask = "Q_TAILSIT_ENABLE" not in p and p.get("Q_TAILSIT_MOTMX", 0) != 0
        return p.get("Q_TAILSIT_ENABLE", 0) > 0 or p.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS or mask

    def frame(self) -> tuple[int | None, int | None]:
        """Copter's (FRAME_CLASS, FRAME_TYPE), before 3.5 from its "Frame:" message and the FRAME parameter."""
        cls, kind = self.params.get("FRAME_CLASS"), self.params.get("FRAME_TYPE")
        if cls is None and "FRAME" in self.params:
            texts = (str(r.get("Message", "")).strip() for r in self.get("MSG"))
            names = (t.removeprefix("Frame: ") for t in texts if t.startswith("Frame: "))
            cls, kind = OLD_FRAME_CLASS.get(next(names, "")), self.params["FRAME"]
        if cls is None:
            cls = meta.frame_class(self.params)
        if cls is None:
            cls = self.meta.frame_class
        return (None if cls is None else int(cls)), (None if kind is None else int(kind))

    def mode_reason(self, rec: Record) -> int | None:
        """Why a MODE record's mode was set, as a number of ``MODE_REASONS``."""
        return meta.mode_reason(rec.get("Rsn"), self.meta.vehicle_kind, self.meta.firmware_version)

    def param_name(self, *names: str) -> str:
        """Which of a renamed parameter's ``names`` (newest first) this log's firmware has; the newest if none.

        One name alone brings its earlier ones along (``meta.RENAMED_PARAMS``).
        """
        names = names if len(names) > 1 else (*names, *meta.RENAMED_PARAMS.get(names[0], ()))
        return next((n for n in names if n in self.params), names[0])

    def param(self, *names: str) -> float | None:
        """Value of a renamed parameter, under whichever of its ``names`` (newest first) this log has.

        With one name the value is in that name's unit, whatever the older firmware counted in; ``params`` keeps the log's own.
        """
        name = self.param_name(*names)
        value = self.params.get(name)
        if value is None or len(names) > 1 or name == names[0]:
            return value
        if re.fullmatch(r"RATE_\w+_[PID]", name) and (
            self.meta.vehicle_kind == "heli" or self.params.get("FRAME") not in (1, 2, 3)
        ):
            return value * meta.OLD_RATE_GAIN_OTHER_FRAME
        return value * meta.RENAMED_PARAMS[names[0]][name]

    def param_defaults(self, prefix: str = "") -> dict[str, float]:
        """Firmware default of each parameter as this board logs it (PARM.Default, 4.3 and later)."""
        out: dict[str, float] = {}
        for rec in self.get("PARM"):
            name, default = rec.get("Name"), rec.get("Default")
            if isinstance(name, str) and name.startswith(prefix) and isinstance(default, (int, float)):
                if math.isfinite(default):
                    out[name] = float(default)
        return out

    def changed_params(self, prefix: str = "") -> dict[str, tuple[float, float]]:
        """``{name: (value, default)}`` of the parameters set to something else than the logged default."""
        return {
            k: (self.params[k], d)
            for k, d in self.param_defaults(prefix).items()
            if k in self.params and not math.isclose(self.params[k], d, rel_tol=1e-6, abs_tol=1e-9)
        }

    def get(self, mtype: str, instance: int | None = None) -> list[Record]:
        """Records of a type as dicts; with ``instance``, only that sensor/core's records.

        Meant for small, event-like types. For high-rate numeric data use
        :meth:`series` / :meth:`times`, which never build per-record dicts.
        """
        tb = self._tables.get(mtype)
        if tb is None:
            return []
        recs = tb.records()
        if instance is None:
            return recs
        idx = self._index(mtype, instance)
        if idx is None:
            return []
        return recs[idx] if isinstance(idx, slice) else [recs[i] for i in idx]

    def count(self, mtype: str) -> int:
        tb = self._tables.get(mtype)
        return tb.n if tb is not None else 0

    def message_counts(self) -> dict[str, int]:
        """Records per message type; a folded pre-4.1 member (IMU2) counts only under its base."""
        folded = {m for base, members in self.merged_legacy.items() for m in members if m != base}
        return {m: tb.n for m, tb in sorted(self._tables.items()) if m not in folded}

    def instance_field(self, mtype: str) -> str | None:
        """Name of the field that carries the instance for ``mtype``, if it has one in this log."""
        name = self._instance_fields.get(mtype)
        tb = self._tables.get(mtype)
        # Text or a fraction there is a damaged FMT record: the stream then counts as one instance.
        if name is None or tb is None or name not in tb.cols or name not in tb.int_cols:
            return None
        return name

    def instances(self, mtype: str) -> list[int]:
        """Sorted instance ids present for ``mtype`` (``[0]`` for a single-instance stream)."""
        if not self.has(mtype):
            return []
        if self.instance_field(mtype) is None:
            return [0]
        return sorted(self._instance_map(mtype))

    def _instance_map(self, mtype: str) -> dict[int, np.ndarray]:
        cached = self._instance_index.get(mtype)
        if cached is not None:
            return cached
        with self._lazy_lock:
            cached = self._instance_index.get(mtype)
            if cached is not None:
                return cached
            out: dict[int, np.ndarray] = {}
            name = self.instance_field(mtype)
            if name is not None:
                col = self._numeric(self._tables[mtype].cols[name])
                for v in np.unique(col[np.isfinite(col)]):
                    out[int(v)] = np.flatnonzero(col == v)
            self._instance_index[mtype] = out
            return out

    def _index(self, mtype: str, instance: int | None) -> np.ndarray | slice | None:
        """Record selector for ``instance`` (None = all records; None result = no such instance).

        All records are selected with a slice, so indexing is a view, not a copy of the column.
        """
        tb = self._tables.get(mtype)
        if tb is None:
            return None
        if instance is None:
            return slice(None)
        if self.instance_field(mtype) is None:
            # Not a multi-instance type: the whole stream is instance 0.
            return slice(None) if int(instance) == 0 else None
        return self._instance_map(mtype).get(int(instance))

    @staticmethod
    def _numeric(col: np.ndarray) -> np.ndarray:
        if col.dtype != object:
            return col.astype(float, copy=False)
        return np.array([float(v) if _is_number(v) else np.nan for v in col], dtype=float)

    def times(self, mtype: str, instance: int | None = None) -> np.ndarray:
        """Timestamps (s) for a message type, in record order."""
        idx = self._index(mtype, instance)
        if idx is None:
            return np.array([], dtype=float)
        t = self._tables[mtype].t[idx]
        return t[np.isfinite(t)]

    def field(self, mtype: str, name: str, instance: int | None = None) -> np.ndarray:
        """Numeric values of one field across all records of a type (missing/NaN skipped)."""
        idx = self._index(mtype, instance)
        tb = self._tables.get(mtype)
        if idx is None or tb is None or name not in tb.cols:
            return np.array([], dtype=float)
        v = self._numeric(tb.cols[name][idx])
        return v[np.isfinite(v)]

    def series(self, mtype: str, name: str, instance: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Aligned (timestamps, values) for one field, restricted to records that have both.

        Pass ``instance`` for multi-instance messages (VIBE/GPS/MAG/BAT/IMU/XKF*):
        without it, every sensor's samples are interleaved in one series. NaN/inf
        samples (corrupt sensor reads) are dropped: they would poison max/mean
        comparisons and silently hide findings.
        """
        idx = self._index(mtype, instance)
        tb = self._tables.get(mtype)
        if idx is None or tb is None or name not in tb.cols:
            return np.array([], dtype=float), np.array([], dtype=float)
        t = tb.t[idx]
        v = self._numeric(tb.cols[name][idx])
        ok = np.isfinite(t) & np.isfinite(v)
        return t[ok], v[ok]

    def series_many(
        self, mtype: str, names: list[str], instance: int | None = None
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """(timestamps, [values per field]) from the records that have every field.

        Use this, not several :meth:`series` calls, when fields are compared sample by
        sample: :meth:`series` drops a record's NaN for that field alone, so two of its
        arrays can be offset from each other after the first missing value.
        """
        t, cols = self.aligned(mtype, names, instance)
        if t.size == 0:
            return t, [cols[n] for n in names]
        ok = np.isfinite(t)
        for n in names:
            ok &= np.isfinite(cols[n])
        return t[ok], [cols[n][ok] for n in names]

    def aligned(
        self, mtype: str, names: list[str], instance: int | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Record-aligned (times, {field: values}) — NaN where a record lacks a numeric value.

        Unlike :meth:`series`, records are never dropped, so every field lines up with
        the same time axis (used by ``query_timeseries``).
        """
        idx = self._index(mtype, instance)
        tb = self._tables.get(mtype)
        if idx is None or tb is None:
            return np.array([], dtype=float), {n: np.array([], dtype=float) for n in names}
        t = tb.t[idx]
        keep = np.isfinite(t)
        out: dict[str, np.ndarray] = {}
        for n in names:
            col = tb.cols.get(n)
            out[n] = self._numeric(col[idx])[keep] if col is not None else np.full(int(keep.sum()), np.nan)
        return t[keep], out

    @property
    def is_telemetry(self) -> bool:
        """A ground station's telemetry log: a missing message or a gap is the link, not the vehicle."""
        return self.meta.source == "tlog"

    @property
    def arming_complete(self) -> bool:
        """True when every arm of the vehicle in this log must have left a record.

        A telemetry log's heartbeats carry the arm state throughout. An onboard log with
        ``LOG_DISARMED`` 1 (log while disarmed) or 3 (the same, discarding never-armed logs)
        opens at boot, before any arm, and 4.x firmware writes EV ARMED and ARM for every
        arm (AP_Arming::arm), so a log without them was never armed. 0 and 2 (no logging
        while disarmed on USB) start a log at arming, after its record may have gone out.
        """
        if self.meta.arming_recorded:
            return True
        # Copter 3 wrote EV ARMED for every arm as well (init_arm_motors, 3.6.12): forum log 44928_0.
        m = re.search(r"V(\d+)\.", self.meta.firmware_version or "")
        if m is None or int(m.group(1)) < (3 if self.meta.vehicle_kind in ("copter", "heli") else 4):
            return False
        return self.params.get("LOG_DISARMED") in (1, 3) or self._only_refused_to_arm()

    def _only_refused_to_arm(self) -> bool:
        """Whether the arming checks spoke in this log and no record tells of an arm, a disarm or a takeoff. The firmware says
        "Arm: <reason>" and "PreArm: <reason>" only while disarmed (AP_Arming::pre_arm_checks, run_pre_arm_checks), so an arm
        after it would have left its record and a flight before it its disarm (110673_0; 100173_0, a bench log opened at boot)."""
        end = float(self.meta.duration_s or 0.0)
        return (
            any(str(r.get("Message", "")).startswith(("Arm: ", "PreArm: ")) for r in self.get("MSG"))
            and not any(r.get("Id") in (10, 11, 15, 28) for r in self.get("EV"))
            and not self.has("ARM")
            and self._said_armed(0.0, end) is None
        )

    @property
    def never_armed(self) -> bool:
        """True when the log records the arm state throughout and the vehicle never armed."""
        return self.arming_complete and not self.armed_intervals()

    def was_armed_at(self, t: float) -> bool:
        """Whether the vehicle was armed at ``t`` (True when arming is unknown)."""
        ivs = self.armed_intervals()
        if not ivs:
            return not self.arming_complete
        return any(a <= t <= b for a, b in ivs)

    def armed_window(self) -> tuple[float | None, float | None]:
        """(first-armed, last-disarmed) times, or (None, None) when arming is unknown.

        Lets checks ignore the pre-arm (e.g. GPS still acquiring) and post-land
        phases, which otherwise look like in-flight faults. From ``armed_intervals``,
        so EV and ARM records (and a telemetry log's heartbeats) all count.
        """
        ivs = self.armed_intervals()
        if not ivs:
            return None, None
        return ivs[0][0], ivs[-1][1]

    def armed_intervals(self) -> list[tuple[float, float]]:
        """Each (arm, disarm) interval, in order. A log can hold several flights.

        From EV ARMED(10)/DISARMED(11), which AP_Arming writes for every vehicle in
        4.x, together with ``ARM.ArmState`` (1 = armed). Two real-log cases matter:

        * With ``LOG_DISARMED=0`` logging starts *at* arming, so the arm record is
          often written before the file opens. A log whose first edge is a disarm was
          therefore armed from its start, unless it opens with the logger's 15 s
          persistence after a refused arming and a pause before the flight (then from the
          end of that pause, ``_opening_arm_time``).
        * Such a log may carry no edge at all (the disarm was not reached either). When
          ``LOG_DISARMED`` is 0 the whole log was recorded while armed, or from the
          "Throttle armed" message on (Plane, Rover).
        * The same goes for a later flight of the log: a second disarm with a takeoff before it
          (EV AUTO_ARMED or NOT_LANDED) had an arm the logger was not yet running for.

        An arm after another arm starts a new flight when the record paused there (``_back_from_pause``).
        An arm with no matching disarm (crash, truncated log) runs to the end of the log, or to
        the end of the hole in the record that swallowed the disarm (``_disarm_lost``).
        Returns ``[]`` when arming cannot be determined.
        """
        edges: list[tuple[float, bool]] = []
        for r in self.get("EV"):
            if r.get("Id") in (10, 11) and "timestamp" in r:
                edges.append((float(r["timestamp"]), r.get("Id") == 10))
        for r in self.get("ARM"):
            if _is_number(r.get("ArmState")) and "timestamp" in r:
                edges.append((float(r["timestamp"]), bool(r["ArmState"])))
        edges.sort()
        end = float(self.meta.duration_s) if self.meta.duration_s is not None else None
        complete = self.meta.arming_recorded  # every arm and disarm is recorded
        if not edges:
            if not self.arming_complete and self.params.get("LOG_DISARMED") == 0 and end is not None:
                since = self._said_armed(0.0, end) or 0.0
                return [(since, self._disarm_lost(since) or end)]
            return []  # with complete records: never armed
        out: list[tuple[float, float]] = []
        # An onboard log whose first record is a disarm was armed from its start; complete
        # records have no such gap.
        start: float | None = (
            self._opening_arm_time(edges[0][0]) if not edges[0][1] and not complete else None
        )
        disarmed: float | None = None
        for t, armed in edges:
            if not armed and start is None and disarmed is not None and not complete:
                start = self._opening_arm_time(t, disarmed)
            if not armed:
                disarmed = t
            if armed and start is None:
                start = t
            elif (
                armed
                and start is not None
                and t > start + SAME_EVENT_S
                and (back := self._back_from_pause(t)) is not None
            ):
                out.append((start, t))
                start = back
            elif not armed and start is not None:
                if t >= start:  # a disarm stamped before the log's clock started is no interval
                    out.append((start, t))
                start = None
        if start is not None:
            last = self._disarm_lost(start) or (end if end is not None else start)
            out.append((start, max(start, last)))
        return out

    def _back_from_pause(self, t: float) -> float | None:
        """When the record goes on after an ARMED at ``t`` that no disarm came before, if it had paused; else None.

        Copter 3.2 turns the log's writing off as it disarms, and the disarm can be missing. Its events carry no time, so the ARMED that ends the
        pause gets the time of the last record before it. Without a pause it says nothing: a ground station can send the arm
        command to a vehicle that is armed.
        """
        after = (times := self.times("ATT"))[times > t]
        return float(after[0]) if after.size and after[0] - t >= ARM_PERSIST_GAP_S else None

    def _disarm_lost(self, since: float) -> float | None:
        """End of a stretch without records that swallowed the disarm: the motors moved before it and stand still, stopped, after it.

        Without this, handling a copter on the ground was judged as flight.
        """
        if self.is_telemetry or self.meta.vehicle_kind != "copter":
            return None
        motors = [
            f"C{m[1]}"
            for k, v in self.params.items()
            if v in MOTOR_FUNCTIONS and (m := re.fullmatch(r"SERVO(\d+)_FUNCTION", k))
        ]
        t, outs = self.series_many("RCOU", motors or ["C1", "C2", "C3", "C4"])
        outs = [o[t >= since] for o in outs]
        t = t[t >= since]
        if t.size < LOST_DISARM_RECORDS:
            return None
        moved = np.flatnonzero(np.any([np.diff(o) != 0 for o in outs], axis=0))
        if not moved.size or t.size - 1 - moved[-1] < LOST_DISARM_RECORDS:
            return None
        k = int(moved[-1])  # the last change of any output lies between records k and k + 1
        dt = np.diff(t)
        hole = dt[k] > max(LOST_DISARM_GAP_S, LOST_DISARM_GAP_FACTOR * float(np.median(dt)))
        # SHUT_DOWN writes the lowest pulse, idling is above it (AP_MotorsMulticopter::output_to_pwm, Copter-4.6.3).
        lowest = self.params.get("MOT_PWM_MIN") or self.params.get("RC3_MIN") or 1000.0
        stopped = all(o[k + 1] <= lowest for o in outs)
        tb, alt = self.series("BARO", "Alt")
        alt = alt[(tb >= t[k + 1]) & (tb <= t[k + 1] + LOST_DISARM_STILL_S)]
        still = not alt.size or float(np.ptp(alt)) <= LOST_DISARM_STILL_M
        return float(t[k + 1]) if hole and stopped and still else None

    def _said_armed(self, after: float, before: float) -> float | None:
        """First "Throttle armed" between two times: ArduPlane and Rover say so on every arm (AP_Arming_Plane::arm)."""
        said = (
            float(r["timestamp"])
            for r in self.get("MSG")
            if str(r.get("Message", "")).startswith("Throttle armed") and _is_number(r.get("timestamp"))
        )
        return min((t for t in said if after < t < before), default=None)

    def _opening_arm_time(self, first_disarm: float, since: float | None = None) -> float | None:
        """When a log that opens armed-looking actually armed: 0, unless it opens with the
        logger's after-disarm/refusal persistence and a pause before the flight (ARM_PERSIST_GAP_S).

        With ``since``, the disarm before it: the arm of that later flight, or None if nothing took off."""
        opened = since if since is not None else -np.inf
        said = self._said_armed(opened, first_disarm)
        if said is not None:
            return said
        flight = [
            float(r["timestamp"])
            for r in self.get("EV")
            if r.get("Id") in (15, 28)
            and _is_number(r.get("timestamp"))
            and opened < float(r["timestamp"]) < first_disarm
        ]
        if not flight and not self.has("EV"):  # Plane before 4.0 logs no events
            t, up = self.series("STAT", "isFlying")
            flight = t[(up > 0) & (t > opened) & (t < first_disarm)].tolist()
        if not flight:
            return 0.0 if since is None else None
        t = self.times("ATT")
        t = t[t > opened]
        modes = self.times("MODE")
        if self.meta.vehicle_kind == "copter" and modes.size:
            # Copter writes a MODE record on every arm (AP_Arming_Copter::arm), so a pause in the
            # record that ends at one is the arm, however short; a pause without one is not.
            cand = np.flatnonzero((np.diff(t) >= ARM_RESUME_GAP_S) & (t[:-1] < min(flight)))
            ends_at_mode = [bool(np.any(np.abs(modes - t[int(i) + 1]) <= ARM_MODE_TOL_S)) for i in cand]
            gaps = cand[np.array(ends_at_mode, dtype=bool)]
        else:
            gaps = np.flatnonzero((np.diff(t) >= ARM_PERSIST_GAP_S) & (t[:-1] < min(flight)))
        # An "Arm:" refusal proves the vehicle was disarmed then (AP_Arming::arm returns at once
        # when armed), so the arm came after the last one before the flight.
        refused = [
            float(r["timestamp"])
            for r in self.get("MSG")
            if str(r.get("Message", "")).startswith("Arm: ")
            and _is_number(r.get("timestamp"))
            and opened < float(r["timestamp"]) < min(flight)
        ]
        found = [*([float(t[gaps[-1] + 1])] if gaps.size else []), *refused]
        return max(found, default=0.0 if since is None else min(flight))

    def armed_mask(self, times: np.ndarray) -> np.ndarray | None:
        """Boolean mask of ``times`` that fall inside any armed interval (None if never armed)."""
        ivs = self.armed_intervals()
        if not ivs:
            # Known never armed: no sample is armed. Otherwise arming is unknown.
            return np.zeros(times.shape, dtype=bool) if self.arming_complete else None
        mask = np.zeros(times.shape, dtype=bool)
        for t0, t1 in ivs:
            mask |= (times >= t0) & (times <= t1)
        return mask

    @property
    def flight_state_logged(self) -> bool:
        """Whether the log records being airborne, not only being armed: Plane's
        ``STAT.isFlying`` or Copter's land-detector events (EV LAND_COMPLETE 18 /
        NOT_LANDED 28). Without them ``flying_mask`` is the armed mask."""
        if self.series("STAT", "isFlying")[1].size:
            return True
        return any(r.get("Id") in (18, 28) for r in self.get("EV"))

    def heights(self, start: float, end: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """(times, height over where it stood at ``start``) by the autopilot's own estimate, the barometer and the GPS.

        First instances only, and the GPS where it had a 3D fix; a source the log lacks is left out.
        """
        out = []
        for options in (
            (("POS", "RelHomeAlt"), ("CTUN", "Alt")),
            (("BARO", "Alt"), ("CTUN", "BarAlt")),  # Copter up to 3.2 has the barometer in CTUN only
            (("GPS", "Alt"),),
        ):
            for mtype, name in options:
                inst = next(iter(self.instances(mtype)), None)
                t, h = self.series(mtype, name, inst)
                use = (t >= start) & (t <= end) & np.isfinite(h)
                if mtype == "GPS":
                    tf, fix = self.series(mtype, "Status", inst)
                    use &= (np.interp(t, tf, fix) >= FIX_3D) if tf.size else False
                if use.any():
                    t, h = t[use], h[use]
                    out.append((t, h - float(np.median(h[t <= t[0] + 1.0]))))
                    break
        return out

    def climb(self, start: float, end: float) -> float | None:
        """How far the craft rose above where it was armed at ``start``: every tool that names a height takes this one.

        Of the autopilot's estimate, the barometer and the GPS the middle one: each fails alone (docs/SOURCES.md).
        """
        return self._agreed_height(start, end, lambda t, h: float(np.max(h)))

    def highest_climb(self) -> float | None:
        """The largest climb of all armed stretches, 0 for one that never left the ground; None when the log does not tell."""
        grounded = self.on_the_ground()
        tops = [0.0 if iv in grounded else self.climb(*iv) for iv in self.armed_intervals()]
        top = max((h for h in tops if h is not None), default=None)
        return None if top is None or (top < FLEW_M and None in tops) else top

    def height_at_end(self, start: float, end: float) -> float | None:
        """The height over the arming in the last second before ``end``, judged like ``climb``."""
        return self._agreed_height(
            start, end, lambda t, h: float(np.median(h[-3:])) if t[-1] >= end - 1.0 else None
        )

    def _height_without_baro(self) -> bool:
        """Whether the EKF in use takes its height, or its climb rate from a camera, from something else than the barometer."""
        from .checks.vibration import flies_on_ekf2  # late: the checks read this module

        p = self.params
        if flies_on_ekf2(self):
            return p.get("EK2_ALT_SOURCE", 0) != 0
        source = p.get("EK3_SRC1_POSZ", p.get("EK3_ALT_SOURCE", 0) + 1)  # up to 4.0 the barometer was 0
        return source != 1 or p.get("EK3_SRC1_VELZ") == EXTERNAL_NAV

    def _agreed_height(
        self, start: float, end: float, pick: Callable[[np.ndarray, np.ndarray], float | None]
    ) -> float | None:
        from .checks.sensors import BARO_JUMP_M, _jumps  # late: the checks read this module

        gps = self.instances("GPS")
        fixed = (self.series("GPS", "Status", gps[0] if gps else None)[1] >= FIX_3D).any()
        heights = self.heights(start, end)
        tb, baro = self.series("BARO", "Alt", next(iter(self.instances("BARO")), None))
        if not fixed and baro.size and heights:
            t, sank = heights[min(1, len(heights) - 1)]
            if float(sank.min()) <= -BARO_SANK_M and float(sank.max()) < BARO_SANK_M:
                return None
            if self._height_without_baro():
                after = baro[(tb >= end) & (tb <= end + BARO_SANK_S)]
                stood = not after.size or float(np.ptp(after)) < BARO_SANK_M
                apart = np.percentile(np.abs(sank - np.interp(t, *heights[0])), 100 * (1 - APART_SHARE))
                if stood and apart >= APART_M:
                    heights = heights[1:]
            if float(_jumps(t, sank)[0].max(initial=0.0)) >= BARO_JUMP_M:
                return None  # 63992_0: 2970 m and -1844 m while it stood on the ground
        got = [x for t, h in heights if (x := pick(t, h)) is not None]
        if len(got) == 3:
            return sorted(got)[1]
        if len(got) == 2 and fixed and got[0] > 2 * got[1] + BARO_BEYOND_GPS_M:
            return got[1]
        return got[0] if got else None

    def on_the_ground(self) -> list[tuple[float, float]]:
        """The armed stretches in which the craft never left the ground, found once."""
        from .checks.attitude import grounded_stretches  # late: the checks read this module

        return grounded_stretches(self)

    def flying_mask(self, times: np.ndarray) -> np.ndarray | None:
        """``times`` that are armed and off the ground (None if arming is unknown).

        ``recorded_flight`` without the armed stretches that never left the ground: the land detector says "not landed" as soon
        as a pilot gives throttle, so a copter that stood there at full throttle counts as flying in its records.
        """
        flying = self.recorded_flight(times)
        if flying is not None and flying.any():
            for start, end in self.on_the_ground():
                flying &= (times < start) | (times > end)
        return flying

    def recorded_flight(self, times: np.ndarray) -> np.ndarray | None:
        """``times`` that are armed AND not on the ground by the vehicle's own records (None if arming is unknown).

        Plane logs ``STAT.isFlying`` (ArduPlane/Log.cpp), which is used when present.
        Copter's land detector logs EV LAND_COMPLETE (18) and NOT_LANDED (28)
        (ArduCopter/land_detector.cpp). When the log has them, armed time before a
        NOT_LANDED and after a LAND_COMPLETE is ground time: spool-up, touch-down and
        a crashed airframe lying on its side are not flight. Without them this is the
        armed mask. ``isFlying`` lags a landing by up to 3 s; that time on the ground is
        not flight either.
        """
        armed = self.armed_mask(times)
        if armed is None:
            return None
        # ArduPlane: STAT.isFlying ("True if aircraft is probably flying", ArduPlane/Log.cpp).
        st, is_flying = self.series("STAT", "isFlying")
        if is_flying.size:
            idx = np.searchsorted(st, times, side="right") - 1
            known = idx >= 0
            flying_now = np.zeros(times.shape, dtype=bool)
            flying_now[known] = is_flying[idx[known]] > 0
            for t0, t1 in self._stopped_before_flag(st, is_flying):
                flying_now &= (times <= t0) | (times > t1)
            return armed & flying_now
        edges = sorted(
            (float(r["timestamp"]), r.get("Id") == 28)
            for r in self.get("EV")
            if r.get("Id") in (18, 28) and "timestamp" in r
        )
        if not any(airborne for _, airborne in edges):
            return armed
        flying = np.zeros(times.shape, dtype=bool)
        state = False
        last = -np.inf
        for t, airborne in edges + [(np.inf, False)]:
            if state:
                flying |= (times >= last) & (times < t)
            state, last = airborne, t
        for start, end in _idled(self):
            flying &= (times < start + IDLED_FALL_S) | (times > end)
        return armed & flying

    def interlock_stops(self) -> list[tuple[float, float]]:
        """(start, end) of every motor interlock switched off while armed: EV 56 to the next 57, or to the disarm.

        The firmware also logs EV 56 with a disarm and with the emergency stop (EV 54); those are left out.
        """
        ev = [(float(r["timestamp"]), r.get("Id")) for r in self.get("EV") if "timestamp" in r]
        others = [t for t, i in ev if i in (11, 54)] + [b for _, b in self.armed_intervals()]
        out: list[tuple[float, float]] = []
        for t, i in ev:
            if i != 56 or any(abs(t - o) <= SAME_EVENT_S for o in others):
                continue
            end = next((b for a, b in self.armed_intervals() if a <= t < b), None)
            if end is not None and not (out and t < out[-1][1]):
                out.append((t, min((u for u, j in ev if j == 57 and u > t), default=end)))
        return out

    def motor_stops(self) -> list[tuple[float, float]]:
        """(start, end) of every motor emergency stop: EV 54 to its clearing (55), or to the end of the log.

        A switch moved while nothing is logged leaves no EV 55, but the firmware refuses to arm while the
        stop is on ("Motors Emergency Stopped", AP_Arming), so an arming after it clears it too. Only a switch
        that arms stopped (RCx_OPTION 165, ARM_EMERGENCY_STOP) is let through.
        """
        arms = [a for a, _ in self.armed_intervals()]
        if any(re.fullmatch(r"RC\d+_OPTION", k) and v == 165 for k, v in self.params.items()):
            arms = []
        out: list[tuple[float, float]] = []
        for r in self.get("EV"):
            if "timestamp" not in r or r.get("Id") not in (54, 55):
                continue
            t = float(r["timestamp"])
            on = bool(out) and t < out[-1][1]
            if r["Id"] == 54 and not on:
                out.append((t, min((a for a in arms if a > t), default=np.inf)))
            elif r["Id"] == 55 and on:
                out[-1] = (out[-1][0], t)
        return out

    def _stopped_before_flag(self, st: np.ndarray, is_flying: np.ndarray) -> list[tuple[float, float]]:
        """Spans in which a fixed-wing had already stopped while ``STAT.isFlying`` still read 1.

        The flag is a low-passed test of movement, so it falls up to IS_FLYING_LAG_S after the
        last sample above GPS_MOVING_MS (Plane::update_is_flying_5Hz). Falling counts as moving.
        A VTOL can hover without ground speed, so a QuadPlane has none. A stretch that never
        reached NEVER_FLEW_MS (a plane carried to the launch) is one from its start.
        """
        if self.meta.vehicle_kind != "plane" or self.params.get("Q_ENABLE"):
            return []
        gps = self.instances("GPS")
        inst = gps[0] if gps else None
        t, v = self.series("GPS", "Spd", inst)
        tz, vz = self.series("GPS", "VZ", inst)
        tf, fix = self.series("GPS", "Status", inst)
        if t.size and tz.size:
            v = np.hypot(v, np.interp(t, tz, vz))
        falls = st[1:][(is_flying[1:] <= 0) & (is_flying[:-1] > 0)].tolist()
        rises = st[np.flatnonzero((is_flying > 0) & (np.r_[0, is_flying[:-1]] <= 0))].tolist()
        out = []
        for rise, fall in zip(rises, [*falls, np.inf], strict=False):
            during, fixed = (t >= rise) & (t < fall), fix[(tf >= rise) & (tf < fall)]
            if during.any() and fixed.min(initial=3) >= 3 and fixed.size and v[during].max() < NEVER_FLEW_MS:
                out.append((float(np.nextafter(rise, -np.inf)), float(fall)))
        falls += [end for _, end in self.armed_intervals()]  # a disarm ends the flight before the flag does
        for fall in falls:
            before = (t >= fall - IS_FLYING_LAG_S) & (t < fall)
            fixed = fix[(tf >= fall - IS_FLYING_LAG_S) & (tf < fall)]
            if not before.any() or v[before][-1] >= GPS_MOVING_MS or not fixed.size or fixed.min() < 3:
                continue  # still moving at the end, or no fix to tell
            moving = t[before & (v >= GPS_MOVING_MS)]
            out.append((float(moving[-1]) if moving.size else fall - IS_FLYING_LAG_S, float(fall)))
        return out

    def mode_mask(self, times: np.ndarray, modes: set[int]) -> np.ndarray:
        """``times`` at which the flight mode (last MODE record at or before) is in ``modes``.

        ``MODE.ModeNum`` is the vehicle's mode number (``Mode`` on older logs). Samples
        before the first MODE record are in no mode.
        """
        changes: list[tuple[float, int]] = []
        for r in self.get("MODE"):
            num = r.get("ModeNum", r.get("Mode"))
            ts = r.get("timestamp")
            if isinstance(num, (int, float)) and isinstance(ts, (int, float)) and np.isfinite(num):
                changes.append((float(ts), int(num)))
        changes.sort()
        out = np.zeros(times.shape, dtype=bool)
        if not changes:
            return out
        t_change = np.array([t for t, _ in changes])
        in_set = np.array([m in modes for _, m in changes])
        idx = np.searchsorted(t_change, times, side="right") - 1
        known = idx >= 0
        out[known] = in_set[idx[known]]
        return out

    def clip_to_window(
        self, times: np.ndarray, values: np.ndarray, window: tuple[float | None, float | None]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Restrict an aligned (times, values) pair to a [t0, t1] window (open-ended ok)."""
        t0, t1 = window
        if t0 is None and t1 is None:
            return times, values
        mask = np.ones(times.shape, dtype=bool)
        if t0 is not None:
            mask &= times >= t0
        if t1 is not None:
            mask &= times <= t1
        return times[mask], values[mask]

    # -- summary -------------------------------------------------------------

    def summary(self) -> LogSummary:
        return LogSummary(
            path=self.path,
            vehicle_type=self.meta.vehicle_type,
            firmware_version=self.meta.firmware_version,
            board=self.meta.board,
            duration_s=self.meta.duration_s,
            start_time_s=self.meta.start_time_s,
            available_messages=sorted(self.available_messages),
            message_counts=self.message_counts(),
            flight_modes=list(self.meta.flight_modes),
            max_altitude_m=self.meta.max_altitude_m,
            integrity=self.meta.integrity,
            integrity_detail=self.meta.integrity_detail,
            source=self.meta.source,
        )


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
