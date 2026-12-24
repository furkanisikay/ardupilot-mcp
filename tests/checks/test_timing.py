"""Tests for the scheduler timing & log-gaps check."""

from __future__ import annotations

import numpy as np

from ardupilot_mcp.checks.timing import SLOW_LOOP_TITLE, TimingCheck
from ardupilot_mcp.model import CheckStatus, Severity
from tests.helpers import build_series, make_flight_log

# -- empty / skipped-equivalent ------------------------------------------------


def test_empty_log_no_findings():
    # requires=set(), so the check always RUNs; with no relevant messages it
    # must produce no findings.
    log = make_flight_log({})
    result = TimingCheck().execute(log)
    assert result.status == CheckStatus.RAN
    assert result.findings == []


def test_no_relevant_messages_returns_empty():
    # A message type we do not look at must not trigger anything.
    recs = build_series(0.0, 5.0, Alt=[10.0] * 10)
    findings = TimingCheck().run(make_flight_log({"GPS": recs}))
    assert findings == []


# -- logging gaps --------------------------------------------------------------


def test_evenly_spaced_att_no_findings():
    # 50 Hz ATT, perfectly even -> no gap finding.
    recs = build_series(0.0, 50.0, Roll=[0.0] * 200, Pitch=[0.0] * 200)
    findings = TimingCheck().run(make_flight_log({"ATT": recs}))
    assert findings == []


def test_att_gap_inserted_emits_warn():
    # 50 Hz ATT in two segments with a 2.0 s offset between them -> one big gap.
    seg1 = build_series(0.0, 50.0, Roll=[0.0] * 100, Pitch=[0.0] * 100)
    # First segment spans t=0..~1.98 s (100 samples @ 50 Hz). Start segment 2 at
    # 4.0 s so the gap between last of seg1 (~1.98 s) and first of seg2 is ~2.02 s.
    seg2 = build_series(4.0, 50.0, Roll=[0.0] * 100, Pitch=[0.0] * 100)
    recs = seg1 + seg2
    findings = TimingCheck().run(make_flight_log({"ATT": recs}))

    gap_findings = [f for f in findings if "gap" in f.title.lower()]
    assert gap_findings, "expected a logging-gap finding"
    f = gap_findings[0]
    assert f.severity == Severity.WARN
    assert f.evidence.message_types == ["ATT"]
    # The gap should be ~2.0 s; nominal dt 0.02 s.
    assert f.evidence.samples["gap_s"] >= 2.0
    assert abs(f.evidence.samples["nominal_dt_s"] - 0.02) < 1e-3
    # Gap starts at the last sample of segment 1 (~1.98 s).
    assert 1.9 <= f.evidence.samples["gap_start_s"] <= 2.0


def test_a_gap_the_logger_counted_as_dropped_writes_is_a_note():
    # Forum 127472_0: IMU stops for 1.8 s while DSF.Dp rises from 8 to 15288; PM shows one 30 ms loop.
    recs = build_series(0.0, 50.0, Roll=[0.0] * 100) + build_series(4.0, 50.0, Roll=[0.0] * 100)
    dsf = [{"TimeUS": 1_000_000, "Dp": 8}, {"TimeUS": 4_500_000, "Dp": 15288}]
    (f,) = [
        x for x in TimingCheck().run(make_flight_log({"ATT": recs, "DSF": dsf})) if "gap" in x.title.lower()
    ]
    assert f.severity == Severity.INFO
    assert f.evidence.samples["dropped_messages"] == 15280
    assert "15280 dropped messages" in f.explanation
    # A loop as long as the gap in the same PM window: the main loop stalled, whatever was dropped.
    pm = [{"TimeUS": 5_000_000, "MaxT": 1_900_000, "NLon": 1, "NL": 4000}]
    found = TimingCheck().run(make_flight_log({"ATT": recs, "DSF": dsf, "PM": pm}))
    (f,) = [x for x in found if "gap" in x.title.lower()]
    assert f.severity == Severity.WARN and "dropped messages" not in f.explanation


def test_multiple_gaps_capped_at_three():
    # Build four segments separated by 3 s offsets -> three gaps, all reported.
    recs: list[dict] = []
    for i in range(4):
        recs += build_series(i * 5.0, 50.0, Roll=[0.0] * 50, Pitch=[0.0] * 50)
    findings = TimingCheck().run(make_flight_log({"ATT": recs}))
    gap_findings = [f for f in findings if "gap" in f.title.lower()]
    # Three inter-segment gaps, cap is three.
    assert len(gap_findings) == 3
    assert all(f.severity == Severity.WARN for f in gap_findings)
    # Reported largest-first; each gap is ~3.0 s here.
    assert all(f.evidence.samples["gap_s"] >= 2.9 for f in gap_findings)


def test_gap_source_prefers_imu_over_att():
    # When both IMU and ATT exist, IMU is the chosen source. Put the gap only in
    # IMU; the finding must cite IMU.
    imu1 = build_series(0.0, 100.0, GyrX=[0.0] * 100, AccX=[0.0] * 100)
    imu2 = build_series(3.0, 100.0, GyrX=[0.0] * 100, AccX=[0.0] * 100)
    att = build_series(0.0, 50.0, Roll=[0.0] * 200, Pitch=[0.0] * 200)
    findings = TimingCheck().run(make_flight_log({"IMU": imu1 + imu2, "ATT": att}))
    gap_findings = [f for f in findings if "gap" in f.title.lower()]
    assert gap_findings, "expected a gap finding from IMU"
    assert gap_findings[0].evidence.message_types == ["IMU"]


def test_small_jitter_below_threshold_no_findings():
    # A 0.3 s gap in a 5 Hz stream: nominal dt 0.2 s, threshold = max(0.5, 2.0)=0.5;
    # 0.3 s < 0.5 s floor -> not flagged.
    seg1 = build_series(0.0, 5.0, Roll=[0.0] * 10, Pitch=[0.0] * 10)
    # seg1 ends ~1.8 s; start seg2 at 2.1 s -> gap ~0.3 s.
    seg2 = build_series(2.1, 5.0, Roll=[0.0] * 10, Pitch=[0.0] * 10)
    findings = TimingCheck().run(make_flight_log({"ATT": seg1 + seg2}))
    assert findings == []


def test_the_log_download_pauses_the_log():
    # Forum log 44928_0: the logger writes nothing while a ground station downloads a log.
    imu = build_series(0.0, 25.0, AccX=[0.0] * 100) + build_series(20.0, 25.0, AccX=[0.0] * 100)
    msg = [{"TimeUS": 12_000_000, "Message": "Log download in progress"}]
    assert TimingCheck().run(make_flight_log({"IMU": imu}))
    assert not TimingCheck().run(make_flight_log({"IMU": imu, "MSG": msg}))
    later = [{"TimeUS": 23_000_000, "Message": "Log download in progress"}]
    assert TimingCheck().run(make_flight_log({"IMU": imu, "MSG": later}))
    # A gap far from both downloads is one all the same.
    imu = build_series(0.0, 25.0, AccX=[0.0] * 2500) + build_series(130.0, 25.0, AccX=[0.0] * 2500)
    far = [{"TimeUS": t * 1_000_000, "Message": "Log download in progress"} for t in (5, 225)]
    assert TimingCheck().run(make_flight_log({"IMU": imu, "MSG": far}))


# -- PM scheduler overruns -----------------------------------------------------


def test_pm_long_loops_are_a_note():
    # 60 of 400 loops (15 %) overran in one window, as in healthy flights.
    pm = build_series(0.0, 1.0, NLon=[0.0, 2.0, 60.0, 0.0, 1.0], NL=[400.0] * 5, Load=[30.0] * 5)
    findings = TimingCheck().run(make_flight_log({"PM": pm}))
    pm_findings = [f for f in findings if "long loop" in f.title.lower()]
    assert pm_findings, "expected a PM long-loop finding"
    f = pm_findings[0]
    assert f.severity == Severity.INFO
    assert f.evidence.message_types == ["PM"]
    assert f.evidence.samples["long_loops_total"] == 63
    assert f.evidence.samples["max_long_loop_pct"] == 15.0


def test_a_main_loop_far_slower_than_configured_is_a_warning():
    def found(every_s, armed=(5.0, 195.0), slow=8):
        at = 9.0 + np.cumsum([every_s] * slow + [10.0] * (8 - slow))
        pm = [{"timestamp": float(t), "NLon": 254, "NL": 4000} for t in at]
        arm = [{"timestamp": t, "ArmState": s} for t, s in zip(armed, (1, 0), strict=True)]
        log = make_flight_log({"PM": pm, "ARM": arm}, params={"SCHED_LOOP_RATE": 400.0})
        return next((f.title, f.severity, f.explanation) for f in TimingCheck().run(log))

    title, severity, told = found(20.0)  # 122250_0 ran at 163 Hz
    assert title == SLOW_LOOP_TITLE and severity == Severity.WARN and "ran at 200 Hz while armed" in told
    title, severity, told = found(10.7)  # 7 % slower, as in healthy flights of every version
    assert title == "Scheduler recorded long loops" and severity == Severity.INFO and "ran at 374 Hz" in told
    assert "ran at" not in found(10.0)[2]
    assert found(20.0, armed=(180.0, 195.0))[1] == Severity.INFO  # on the ground
    # Two windows of seven: told with their own rate, as the median is what was set.
    title, severity, told = found(14.0, slow=3)
    assert severity == Severity.WARN and "2 PM windows while armed the main loop ran at 286 Hz" in told
    assert found(20.0, slow=3)[1] == Severity.INFO  # exactly twice as long: a record is missing


def test_pm_a_few_long_loops_are_normal():
    # Real healthy logs: a handful of long loops per 400-loop window (< 6 %).
    pm = build_series(0.0, 1.0, NLon=[0.0, 2.0, 3.0, 0.0, 1.0], NL=[400.0] * 5)
    assert [f for f in TimingCheck().run(make_flight_log({"PM": pm})) if "long loop" in f.title.lower()] == []


def test_pm_legacy_nloop_field_and_marginal_is_info():
    # Pre-4.x field name NLoop; 8 % in a single window -> INFO only.
    pm = build_series(0.0, 1.0, NLon=[20.0, 0.0, 0.0], NLoop=[250.0] * 3)
    f = [x for x in TimingCheck().run(make_flight_log({"PM": pm})) if "long loop" in x.title.lower()]
    assert f and f[0].severity == Severity.INFO


def test_pm_zero_long_loops_no_finding():
    pm = build_series(0.0, 1.0, NLon=[0.0] * 5, NL=[400.0] * 5, Load=[30.0] * 5)
    findings = TimingCheck().run(make_flight_log({"PM": pm}))
    assert [f for f in findings if "long loop" in f.title.lower()] == []


def test_pm_without_nlon_field_no_finding():
    # PM present but no NLon field -> guarded, no PM finding.
    pm = build_series(0.0, 1.0, Load=[30.0] * 5)
    findings = TimingCheck().run(make_flight_log({"PM": pm}))
    assert [f for f in findings if "long loop" in f.title.lower()] == []


def test_gap_and_pm_combined():
    # Both signals present at once -> both kinds of finding emitted.
    seg1 = build_series(0.0, 50.0, Roll=[0.0] * 100, Pitch=[0.0] * 100)
    seg2 = build_series(4.0, 50.0, Roll=[0.0] * 100, Pitch=[0.0] * 100)
    pm = build_series(0.0, 1.0, NLon=[50.0, 0.0], NL=[400.0, 400.0], Load=[40.0, 40.0])
    findings = TimingCheck().run(make_flight_log({"ATT": seg1 + seg2, "PM": pm}))
    titles = " ".join(f.title.lower() for f in findings)
    assert "gap" in titles
    assert "long loop" in titles


# -- registration --------------------------------------------------------------


def test_check_is_registered():
    from ardupilot_mcp.checks import get_check

    assert get_check("timing") is not None


def test_gap_between_flights_while_disarmed_is_expected():
    # LOG_DISARMED=0: disarm at t=3, logging stops shortly after (t=5), resumes at the next arm (t=20).
    seg1 = build_series(0.0, 50.0, Roll=[0.0] * 250)  # 0..5 s
    seg2 = build_series(20.0, 50.0, Roll=[0.0] * 250)  # 20..25 s
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 3_000_000, "Id": 11}, {"TimeUS": 20_000_000, "Id": 10}]
    findings = TimingCheck().run(make_flight_log({"ATT": seg1 + seg2, "EV": ev}))
    assert [f for f in findings if "gap" in f.title.lower()] == []


def test_gap_starting_in_flight_is_still_flagged():
    seg1 = build_series(0.0, 50.0, Roll=[0.0] * 250)
    seg2 = build_series(20.0, 50.0, Roll=[0.0] * 250)
    ev = [{"TimeUS": 0, "Id": 10}]  # armed throughout
    findings = TimingCheck().run(make_flight_log({"ATT": seg1 + seg2, "EV": ev}))
    assert [f for f in findings if "gap" in f.title.lower()]


def test_gap_with_an_arm_inside_is_a_disarmed_pause():
    # Copter 3.x logged only while armed and wrote no disarm: a gap ending in a re-arm is
    # the vehicle sitting disarmed, not a stalled loop.
    from ardupilot_mcp.checks.timing import TimingCheck
    from tests.helpers import build_series, make_flight_log

    att = build_series(0.0, 10.0, Roll=[0.0] * 100) + build_series(30.0, 10.0, Roll=[0.0] * 100)
    ev = [{"TimeUS": 0, "Id": 10}, {"TimeUS": 9_900_000, "Id": 10}]
    assert TimingCheck().run(make_flight_log({"ATT": att, "EV": ev})) == []
    stalled = make_flight_log({"ATT": att, "EV": ev[:1]})
    assert [f.title for f in TimingCheck().run(stalled)] == ["Logging gap / possible main-loop stall"]
