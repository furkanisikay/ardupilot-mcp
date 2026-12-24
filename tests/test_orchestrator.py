"""Tests for the diagnosis orchestrator, using purpose-built fake checks."""

from __future__ import annotations

from ardupilot_mcp.checks.base import Check
from ardupilot_mcp.checks.util import make_finding
from ardupilot_mcp.model import CheckStatus, Severity
from ardupilot_mcp.orchestrator import _finding_sort_key, diagnose
from tests.helpers import make_flight_log


class _Emit(Check):
    id = "emit"
    title = "Emit"
    requires = set()

    def run(self, log):
        return [
            make_finding("emit", Severity.WARN, "warn-late", "w", time_start_s=10.0),
            make_finding("emit", Severity.CRITICAL, "crit-late", "c", time_start_s=20.0),
            make_finding("emit", Severity.CRITICAL, "crit-early", "c", time_start_s=5.0),
            make_finding("emit", Severity.INFO, "info", "i"),
        ]


class _NeedsVibe(Check):
    id = "needs_vibe"
    title = "Needs VIBE"
    requires = {"VIBE"}

    def run(self, log):
        return []


class _Boom(Check):
    id = "boom"
    title = "Boom"
    requires = set()

    def run(self, log):
        raise RuntimeError("kaboom")


def test_a_quadplane_noisy_output_comes_after_other_warnings():
    noise = make_finding(
        "attitude", Severity.WARN, "Rate controller output oscillates (roll)", "x", time_start_s=1.0
    )
    rally = make_finding("config", Severity.WARN, "RTL returned to a rally point", "x", time_start_s=838.0)
    assert sorted([noise, rally], key=lambda f: _finding_sort_key(f, set(), True)) == [rally, noise]
    assert sorted([noise, rally], key=lambda f: _finding_sort_key(f, set())) == [noise, rally]


def test_what_the_firmware_reported_and_the_summaries_come_after_the_measured_findings():
    def order(severity: Severity, *findings: tuple[str, str, float]) -> list[str]:
        made = [make_finding(c, severity, title, "x", time_start_s=t) for c, title, t in findings]
        return [f.title for f in sorted(made, key=lambda f: _finding_sort_key(f, set()))]

    # Forum logs 40946_0, 82913_0 and 65365_4: the report came first in time and names no fault.
    swing = ("attitude", "Uncommanded roll oscillation", 31.0)
    variance = ("firmware", "Firmware reported EKF variance", 1.0)
    assert order(Severity.WARN, variance, swing) == [swing[1], variance[1]]
    disarm = ("events", "Disarmed in flight (RC switch)", 125.0)
    fence = ("events", "Error: FAILSAFE_FENCE (ECode 4)", 83.0)
    assert order(Severity.CRITICAL, fence, variance, disarm) == [disarm[1], variance[1], fence[1]]
    # A failsafe the firmware triggered is an event of its own, and so is a disarm: they keep their place in time.
    failsafe = ("firmware", "Firmware triggered a battery failsafe", 20.0)
    assert order(Severity.CRITICAL, disarm, failsafe) == [failsafe[1], disarm[1]]
    # Forum log 122069_0: the summaries are notes on the flight, not findings about it.
    modes, events = ("events", "Flight mode timeline", 0.0), ("events", "Flight events summary", 2.0)
    rtk = ("gps", "GPS RTK stayed at float for 55% of the flight", 5.0)
    assert order(Severity.INFO, modes, events, rtk) == [rtk[1], modes[1], events[1]]


def test_a_warning_that_reports_a_symptom_comes_after_the_measured_ones():
    # Forum logs 71308_0 and 73403_0: the EKF's rejection came first in time, the fault behind it was measured later.
    def finding(check: str, title: str, t: float, severity: Severity = Severity.WARN):
        return make_finding(check, severity, title, "x", time_start_s=t)

    symptom = finding("ekf", "EKF velocity variance (SV) (core 0)", 5.0)
    error = finding("events", "Error: FLIGHT_MODE (ECode 0)", 1.0)
    measured = finding("attitude", "Uncommanded roll oscillation", 90.0)
    order = sorted([error, symptom, measured], key=lambda f: _finding_sort_key(f, set()))
    assert order == [measured, error, symptom]
    # Forum log 145422_0: one that names its explanation brings it forward, so it keeps its place.
    symptom.explained_by = ["GPS2 vertical velocity lags its altitude by 0.4 s"]
    assert sorted([measured, symptom], key=lambda f: _finding_sort_key(f, set())) == [symptom, measured]
    # A critical one keeps its place in time.
    symptom.severity = measured.severity = Severity.CRITICAL
    assert sorted([measured, symptom], key=lambda f: _finding_sort_key(f, set())) == [symptom, measured]
    # An error in the attitude alone says no cause, so it waits; with a word on what it followed it does not.
    noise = finding("attitude", "Rate controller output oscillates (roll and pitch)", 5.6)
    for axis, late in (("yaw", True), ("roll", True), ("roll", False)):
        error = finding(
            "attitude",
            f"Sustained attitude tracking error ({axis})" + " after a roll oscillation" * (not late),
            5.5,
        )
        order = sorted([error, noise], key=lambda f: _finding_sort_key(f, set()))
        assert order == ([noise, error] if late else [error, noise])


def test_severity_and_time_sorting():
    log = make_flight_log({})
    rep = diagnose(log, checks=[_Emit()])
    titles = [f.title for f in rep.findings]
    # critical first (earliest critical before later critical), then warn, then info
    assert titles == ["crit-early", "crit-late", "warn-late", "info"]
    assert rep.critical_count == 2 and rep.warn_count == 1 and rep.info_count == 1


def test_skipped_check_recorded_not_fatal():
    log = make_flight_log({})  # no VIBE
    rep = diagnose(log, checks=[_NeedsVibe()])
    statuses = {r.check_id: r.status for r in rep.results}
    assert statuses["needs_vibe"] == CheckStatus.SKIPPED
    assert any(s.check_id == "needs_vibe" for s in rep.checks_skipped)


def test_erroring_check_is_isolated():
    log = make_flight_log({})
    rep = diagnose(log, checks=[_Boom(), _Emit()])
    boom = next(r for r in rep.results if r.check_id == "boom")
    assert boom.status == CheckStatus.ERROR
    assert "kaboom" in (boom.error or "")
    # The other check still ran and produced findings.
    assert rep.findings, "a misbehaving check must not suppress others"


def test_summary_text_mentions_counts():
    log = make_flight_log({})
    rep = diagnose(log, checks=[_Emit()])
    assert "critical" in rep.summary_text
    assert "ArduCopter" in rep.summary_text


def test_no_findings_clean_summary():
    log = make_flight_log({})
    rep = diagnose(log, checks=[_NeedsVibe()])
    assert rep.findings == []
    assert "No issues detected" in rep.summary_text


def test_a_warning_a_critical_finding_explains_comes_after_the_others():
    cut = make_finding("esc", Severity.CRITICAL, "Motors lost power", "x", time_start_s=90.0)
    ended = make_finding("integrity", Severity.WARN, "Recording ended while armed", "x", time_start_s=1.0)
    ended.explained_by.append(cut.title)
    noise = make_finding("attitude", Severity.WARN, "Output oscillates", "x", time_start_s=5.0)
    order = sorted([ended, noise, cut], key=lambda f: _finding_sort_key(f, {cut.title}))
    assert order == [cut, noise, ended]
    # Explained by a warning, it keeps its place: that warning is listed where its effect showed.
    assert sorted([noise, ended], key=lambda f: _finding_sort_key(f, set())) == [ended, noise]


def test_a_pre_arm_message_comes_after_what_was_measured_in_flight():
    message = make_finding("prearm", Severity.WARN, "Startup warning: x", "x", time_start_s=1.0)
    measured = make_finding("gps", Severity.WARN, "High HDOP", "x", time_start_s=60.0)
    assert sorted([message, measured], key=lambda f: _finding_sort_key(f, set())) == [measured, message]


def test_a_gps_or_supply_warning_the_vehicle_flew_on_after_comes_after_the_others():
    def report(sag_end, disarmed=120.0, check="power", land=None):
        class Two(_Emit):
            def run(self, log):
                sag = make_finding(
                    check, Severity.WARN, "Battery sagged", "x.", time_start_s=74.8, time_end_s=sag_end
                )
                approach = make_finding(
                    "landing", Severity.WARN, "Approach too steep", "x.", time_start_s=100.0
                )
                return [sag, approach]

        ground = [{"timestamp": 1.0, "Id": 28}, {"timestamp": land, "Id": 18}] if land else []
        events = [{"timestamp": 0.0, "Id": 10}, *ground, {"timestamp": disarmed, "Id": 11}]
        found = diagnose(make_flight_log({"EV": events}), checks=[Two()]).findings
        return [f.title for f in found], " ".join(f.explanation for f in found)

    order, text = report(75.3)  # forum log 82633_0
    assert order == ["Approach too steep", "Battery sagged"] and "the vehicle flew on for 45 s" in text
    assert report(115.0)[0][0] == "Battery sagged"  # still low when the flight ended
    assert report(75.3, land=80.0)[0][0] == "Battery sagged"  # armed for longer, but on the ground
    assert report(75.3, check="ekf")[0][0] == "Battery sagged"  # its cause may still be there
    assert "flew on" not in report(115.0)[1]


def test_a_gps_and_compass_that_never_came_back_are_not_over():
    from ardupilot_mcp.checks.gps import NOT_BACK_NOTE

    class Stopped(_Emit):
        def run(self, log):
            return [
                make_finding(
                    "gps",
                    Severity.WARN,
                    "GPS and compass stopped together",
                    f"{self.said}.",
                    time_start_s=16.0,
                    time_end_s=20.0,
                )
            ]

    events = [{"timestamp": 0.0, "Id": 10}, {"timestamp": 60.0, "Id": 11}]
    for said, over in ((NOT_BACK_NOTE, False), ("both were back at t=20.0s", True)):
        Stopped.said = said
        (f,) = diagnose(make_flight_log({"EV": events}), checks=[Stopped()]).findings
        assert ("flew on" in f.explanation) == over  # forum log 105481_2


def test_a_note_of_what_was_commanded_does_not_push_a_finding_down():
    # 115708_1a: the switch moved at 40 s, the slow loops the label names came at 58 s.
    notes = [
        make_finding("events", Severity.INFO, title, "x", time_start_s=1.0)
        for title in ("Flight commands given in the air", "Armed by force: the arming checks were skipped")
    ]
    loops = make_finding("timing", Severity.INFO, "Scheduler recorded long loops", "x", time_start_s=58.0)
    assert min([*notes, loops], key=lambda f: _finding_sort_key(f, set())) is loops


def test_a_secondary_imu_that_shook_the_flying_lane_explains_its_lost_horizon():
    # Forum log 94668_0: the vibration becomes critical by the firmware's own test first, and only then can it be a cause.
    from ardupilot_mcp.checks.ekf import LANE_JUMP_TITLE

    def made(check, severity, title, t0, t1, **samples):
        return make_finding(check, severity, title, "x", time_start_s=t0, time_end_s=t1, samples=samples)

    class Shaken(Check):
        id, title, requires = "shaken", "Shaken", set()

        def run(self, log):
            return [
                made("vibration", Severity.WARN, "Elevated VibeZ vibration (IMU2)", 11.4, 513.0, imu=2),
                made(
                    "ekf",
                    Severity.CRITICAL,
                    "EKF velocity variance (SV) (core 2)",
                    10.6,
                    470.1,
                    imu=2,
                    vibration_trigger_s=220.8,
                ),
                made("ekf", Severity.CRITICAL, LANE_JUMP_TITLE, 511.1, 511.2),
            ]

    found = {f.title: f for f in diagnose(make_flight_log({}), checks=[Shaken()]).findings}
    assert found[LANE_JUMP_TITLE].explained_by == ["Elevated VibeZ vibration (IMU2)"]


def test_advice_names_a_setting_as_this_logs_firmware_does():
    class Advice(Check):
        id = "advice"
        title = "Advice"
        requires = set()

        def run(self, log):
            return [
                make_finding(
                    "advice",
                    Severity.INFO,
                    "t",
                    "AIRSPEED_MIN is high.",
                    recommendation="Lower AIRSPEED_MIN; run fewer lanes (EK3_IMU_MASK, EK2_IMU_MASK before 4.1).",
                )
            ]

    def said(params):
        (f,) = diagnose(make_flight_log({}, params=params), checks=[Advice()]).findings
        return f.explanation, f.recommendation

    old = said({"ARSPD_FBW_MIN": 12.0, "EK2_IMU_MASK": 3.0})
    assert old == (
        "ARSPD_FBW_MIN is high.",
        "Lower ARSPD_FBW_MIN; run fewer lanes (EK3_IMU_MASK, EK2_IMU_MASK before 4.1).",
    )
    assert said({"AIRSPEED_MIN": 12.0})[0] == said({})[0] == "AIRSPEED_MIN is high."
