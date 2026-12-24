# SPDX-License-Identifier: AGPL-3.0-only
"""RC input check.

Reads ``RCIN`` (the RC channels the autopilot *received*). The clearest failure
signature is loss of the RC link: the receiver drops or holds all channels at an
abnormally low/failsafe value (~900-1000 us) at the same time. In normal flight
the sticks are independent — roll/pitch/yaw sit near centre (~1500 us) while only
throttle is low — so *all* primary channels being low together does not happen
unless the link failed. (This catches the classic "RC stuck at ~990 us, failsafe
didn't trigger" crash.)

Most receivers do NOT output low values on link loss — ArduPilot logs
``rc().get_radio_in()``, which holds the last good values — so the PWM heuristic
alone misses most real losses. Firmware 4.x also logs ``RCI2.Flags`` right after
``RCIN``: bit 0 HAS_VALID_INPUT ("receiving good RC values") and bit 1
IN_RC_FAILSAFE (Copter-4.6.3 libraries/AP_Logger/AP_Logger.h RCLoggingFlags,
LogFile.cpp Write_RCIN). When RCI2 is present it is the authoritative signal; the
PWM heuristic is the fallback for older logs. Only flight is judged
(``FlightLog.flying_mask``: armed, and airborne where the log says so): a receiver
with no transmitter on the bench, or a failsafe tested on the ground, is not an
in-flight link loss; the firmware's failsafe mode change is still reported.
"""

from __future__ import annotations

import re

import numpy as np

from .. import ardupilot_meta as meta
from ..flight_log import FlightLog
from ..model import Finding, Severity
from .base import Check, register_check
from .plane_settings import _roll_limit
from .power import lean_error_before
from .util import flown_after, intervals_above, make_finding, runs_above, wrap_180

# Below this PWM a primary channel is outside its normal range (min stick ~1000).
NO_SIGNAL_US = 1000.0
SHORTEST_PULSE_US = 800.0  # RC_Channel::RC_MIN_LIMIT_PWM: no stick gives less
# All primary channels under NO_SIGNAL_US for at least this long = link loss.
SUSTAINED_S = 0.5
# A channel pinned at/near zero is a hard no-pulse.
DEAD_US = 900.0

NO_INPUT_TITLE = "No RC input in this log"

_PRIMARY = ("C1", "C2", "C3", "C4")  # roll, pitch, throttle, yaw

# RCI2.Flags bits (AP_Logger::RCLoggingFlags).
FLAG_HAS_VALID_INPUT = 1
FLAG_IN_RC_FAILSAFE = 2

# Copter's radio failsafe in AUTO with FS_OPTIONS bit 0 (RC_CONTINUE_IF_AUTO) takes no action and
# announces "Radio Failsafe - Continuing Auto" (announce_failsafe, ArduCopter/events.cpp, Copter-4.6.3).
CONTINUE_AUTO_MSG = "Radio Failsafe - Continuing Auto"
# Copter 4.0 and later: also "Continuing Landing", "Continuing Guided Mode", "Continuing Follow Mode"; 4.0 wrote "Continuing Auto Mode".
NO_ACTION_MSG = re.compile(r"Radio(?: \+ Battery)? Failsafe - Continuing ")
# Design choice: the announcement belongs to a loss window when it is logged this close to it
# (RC_FS_TIMEOUT defaults to 1 s; benchmark 145382_0 logs it 0.0 s after the loss began).
CONTINUE_AUTO_SLACK_S = 1.5
DISARMING_MSG = "Radio Failsafe - Disarming"  # announce_failsafe, ArduCopter/events.cpp
DISARM_WITHIN_S = 1.0  # design choice: the message, the ERR record and the disarm of one failsafe
COPTER_AUTO = 3
# Plane::control_failsafe (ArduPlane/radio.cpp, Plane-4.6.2) says so when it has had no usable RC input for a while; a receiver
# that repeats its last values (CRSF, a preset) shows nothing in RCIN. FS_LONG_TIMEOUT's default (ArduPlane/Parameters.cpp): the
# long failsafe follows then, so a shorter gap changed little.
PLANE_FAILSAFE_MSG = {"Throttle failsafe on": True, "Throttle failsafe off": False}
FS_LONG_TIMEOUT_DEFAULT_S = 5.0
PLANE_FAILSAFE_TITLE = "Radio failsafe in flight"
# Design choice: a loss after whose last window the vehicle kept flying this long did not end the
# flight. Real logs: the RC losses that ended in a crash stopped 8.5-17 s before the log did; the
# recovered ones flew on for 217-1065 s.
MODE_REASON_RADIO_FAILSAFE = 3  # ModeReason::RADIO_FAILSAFE (AP_Vehicle/ModeReason.h)
FLEW_ON_S = 60.0
SHORT_LOSS_S = 2.0  # design choice: a loss at least this long can be critical on its own
# Design choice: a loss shorter than FS_LONG_TIMEOUT this close to the take-off height is the transmitter switched off after a landing.
SHORT_LOSS_ALOFT_M = 3.0
FLEW_ON_FRACTION = 0.9
# Copter modes that fly the throttle stick: Stabilize, Acro, AltHold, Loiter, Drift, Sport, PosHold, FlowHold.
STICK_THROTTLE_MODES = {0, 1, 2, 5, 11, 13, 16, 22}
# Design choice: between two records at most THROTTLE_CUT_GAP_S apart the throttle falls by a third of its range or more
# to its lowest tenth, while the other sticks stay within THROTTLE_CUT_STILL_US, and is there until the disarm, from at
# least THROTTLE_CUT_HEIGHT_M up. Of the forum copters flown on the stick, two (141437_0, 144952_0) do this.
THROTTLE_CUT_STEP, THROTTLE_CUT_LOW, THROTTLE_CUT_GAP_S = 0.35, 0.1, 0.15
THROTTLE_CUT_STILL_US, THROTTLE_CUT_HEIGHT_M = 4.0, 1.0
# Design choice: a receiver glitch puts one value under GLITCH_US, below every calibrated stick range, on two or more
# stick channels at once; it counts from the second one on. Two forum logs do this, 69107_0 (879 us) and 145881_0 (875).
GLITCH_US, GLITCH_MIN = 900.0, 2
# Design choice: no pilot moves three channels by JUMP_US from one record to the next and puts them back within JUMP_BACK_US of
# where they were in under JUMP_AWAY_S. Of 783 forum logs, six do it JUMP_MIN times or more: two of them were labelled as receiver
# faults, two list one as a second cause, one lost its receiver's protocol, one flew a damaged frame decoder (86431_0). Three others do it once or twice.
JUMP_US, JUMP_BACK_US, JUMP_AWAY_S, JUMP_MIN, JUMP_CHANNELS = 150.0, 40.0, 1.0, 3, 3
# Design choice: a leap of the arm switch's channel this long before a disarm by the switch made it. 129676_0: 2.0 s; the firmware takes a
# switch position after it stood for 0.2 s (SWITCH_DEBOUNCE_TIME_MS, RC_Channel.cpp) and disarms as the value comes back.
SWITCH_GLITCH_S = 3.0
JUMP_TITLE = "RC glitches: channels jump to other values and back"
# Roll and pitch come from one stick gimbal, and a loose contact in it throws both at once (13799_0: 1498/1497 to 1001/2003 us and
# back). Design choice: STICK_JUMP_MIN times or more in flight both move by STICK_JUMP_US in one record, and by no more than STICK_STILL_US
# from record to record for STICK_HELD_S on either side; a hand on the stick is on its way before and after. One still record is not
# enough: a link that brings a new value every 0.1 to 0.25 s turns a moving stick into steps (61150_0, sticks stirred on the ground after
# the crash, 0.2 s at most; 13799_0 holds 0.5 s or more).
STICK_JUMP_US, STICK_STILL_US, STICK_HELD_S, STICK_JUMP_MIN, STICK_JUMP_GAP_S = 300.0, 15.0, 0.3, 3, 0.25
STICK_JUMP_TITLE = "RC glitches: roll and pitch jump together"
# The same jump, only that the channels stay away for longer: a receiver that lost the transmitter and sends its own failsafe
# values. Design choice: PRESET_MIN times or more in flight JUMP_CHANNELS channels move by PRESET_JUMP_US in one record, two or more of them
# switches (nobody throws two switches within a tenth of a second again and again), no channel moves more than PRESET_STILL_US from there on,
# and those switches go back to where they were in one record, or everything stays there to the end of the recording; the same values each time.
PRESET_TITLE = "RC link lost: the receiver sent its own preset values"
PRESET_MIN, PRESET_JUMP_US, PRESET_STILL_US, PRESET_HELD_S = 3, 50.0, 4.0, 10.0
# A receiver that repeats its last frame (62240_0: 69 s, pitch 120 us off centre). Design choice: at least FROZEN_CHANNELS channels
# logged and all of them unchanged for FROZEN_S to the end of the recording in flight, a steering stick FROZEN_OFF_US off its
# trim. Untouched digital sticks stand still too, but in the middle.
FROZEN_TITLE = "RC input frozen: the receiver repeats its last values"
FROZEN_CHANNELS, FROZEN_S, FROZEN_OFF_US = 5, 30.0, 60.0
# Copter counts a throttle stick at its bottom for THROTTLE_ZERO_DEBOUNCE_TIME_MS (400 ms, ArduCopter/radio.cpp) in a mode with
# manual throttle as "not flying" and clears auto_armed (update_auto_armed, ArduCopter/system.cpp). Until the stick is raised
# every other mode then holds the motors at ground idle (Mode::is_disarmed_or_landed, ArduCopter/mode.cpp). Design choice:
# reported when all outputs sit at idle for IDLE_S within a second of that and the craft falls IDLE_FALL_M. In the mode itself a
# stick at its bottom sets the motors to ground idle and lets the attitude targets follow the craft (Mode::zero_throttle_and_relax_ac
# in Copter-3.6.12, ModeStabilize::run and ModeAcro::run in Copter-4.6.3).
MANUAL_THROTTLE_MODES = {0, 1}
EV_ARMED = 10  # LogEvent::ARMED (AP_Logger.h)
ACRO, AIR_MODE_SWITCH = 1, 84
THROTTLE_ZERO_S, IDLE_S, IDLE_FALL_M = 0.35, 0.5, 3.0
# Design choices; the barometer drifts IDLE_FALL_M in a longer time on the ground.
ZERO_JOIN_S, IDLE_FALL_WITHIN_S = 1.0, 5.0
CAUGHT_S = 10.0  # design choice, as timeline.FLOWN_OUT_S: it had caught itself
# Design choice: or it was in the air for 3 s more and by then no longer sank faster than this (142840_0 fell at 19 m/s).
CAUGHT_LOW_S, CAUGHT_SINK_MS, CAUGHT_ABOVE_M = 3.0, 3.0, 2.0
INVERTED_COS = -0.5  # a lean over 120 deg
LOST_LEAN_DEG = 20.0  # design choice, as consequences.THROTTLE_CUT_LEAN_DEG
THROTTLE_DZ_DEFAULT = 30  # Copter::default_dead_zones (ArduCopter/radio.cpp)
IDLE_IN_AIR_TITLE = "Motors at idle in the air"
THROTTLE_CUT_TITLE = "Throttle input cut off in one step"
# Stabilize and Acro hand the throttle stick to the motors (ArduCopter/mode_stabilize.cpp), so a copter switched there with
# the stick down falls. Design choice: stick in its lowest DROP_STICK at the switch out of a mode that holds the height,
# DROP_HEIGHT_M up or more, and half of that height or more gone DROP_WITHIN_S later. Critical when it came within
# DROP_GROUND_M of the takeoff height. Of 223 forum copters 104106_0 (7.7 m up, down at 8 m/s), 141295_0 (fell 20 m) and
# 145881_0 do this, the last one through its RC loss, which is reported instead.
DROP_STICK, DROP_HEIGHT_M, DROP_WITHIN_S, DROP_GROUND_M = 0.05, 2.0, 4.0, 2.0
DROP_FALL_MS = 3.0  # over half a second; a slower one is a descent
DROP_HELD_S, DROP_RAISED = 0.5, 0.3  # past DROP_RAISED sooner than this the stick was on its way up
STICK_TO_MOTOR_MODES = {0, 1}
DROP_TITLE = "Switched to Stabilize or Acro with the throttle stick at zero"
# The other way round: a copter that stands on the ground at idle in a mode that lands or holds the height, and is switched to
# Stabilize or Acro with the stick up. Copter::set_mode refuses that ("throttle too high": stick above half the hover throttle,
# Copter::get_non_takeoff_throttle) to keep it from leaping off the ground, but only once ap.land_complete is set, so not in the
# moments after touchdown. Design choice: output LEAP_IDLE or less and a climb rate under LEAP_STILL_MS over the LEAP_BEFORE_S
# before the switch, then half the hover throttle or more within LEAP_THROTTLE_S and LEAP_CLIMB_MS or faster within LEAP_WITHIN_S.
# Of 256 forum copters 144835_1 alone does this, and its owner confirmed the switch.
LEAP_IDLE, LEAP_STILL_MS, LEAP_CLIMB_MS = 0.05, 0.5, 2.0
LEAP_BEFORE_S, LEAP_THROTTLE_S, LEAP_WITHIN_S = 0.5, 0.6, 1.5
HOVER_DEFAULT = 0.35  # AP_MOTORS_THST_HOVER_DEFAULT (AP_MotorsMulticopter.h)
# AP_Arming_Copter::rc_calibration_checks and arm_checks (ArduCopter/AP_Arming.cpp) refuse to arm in Stabilize or Acro while the throttle
# stick is above zero ("Throttle too high"), unless the RC check is off or the arming was forced. Design choice: the lowest stick value of
# the first ARM_UP_S after arming is ARM_UP_STICK or more. Critical when the stick channels never moved in the whole log either.
ARM_UP_STICK, ARM_UP_S, STILL_US = 0.2, 0.5, 2.0
STILL_LOG_S = 10.0  # a shorter log cannot tell that the sticks never move
ARM_UP_TITLE = "Armed with the throttle stick up"
# With no receiver RCIN stays at 0 us, and a mode that flies the sticks can take that as sticks pushed all the way. Design choice: it did
# when such a mode asked for ZERO_LEAN_DEG of lean or more for ZERO_LEAN_S with roll and pitch at zero. Of the nine forum copters flown
# without RC input only 33228_0 does this (42 deg in POSHOLD).
ZERO_LEAN_DEG, ZERO_LEAN_S = 15.0, 1.0
ZERO_TITLE = "No RC input, and the mode flew the sticks at zero"
LEAP_TITLE = "Leapt off the ground: switched to Stabilize or Acro with the throttle stick up"
# The receiver decoder says which protocol it reads only when the protocol, or the port it comes in on, changes ("RCInput: decoding
# %s", severity DEBUG). In flight that is never the transmitter's doing: the decoder took a damaged or noisy signal for another protocol.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_HAL_ChibiOS/RCInput.cpp
SHORT_STICK_TITLE = "A stick never gives its full calibrated travel"
# Design choices: a stop is the same value within 3 us in three visits, with three quarters of all samples within 25 us of it. Of 1268 forum
# logs five do that under 75% of the travel; in 63452_0 the owner found the dual rates on.
SHORT_STICK_SHARE, SHORT_STICK_MOVED, SHORT_STICK_SIDE_US = 0.75, 0.15, 200.0
SHORT_STICK_VISITS, SHORT_STICK_SAMPLES = 3, 15
_DECODING = re.compile(r"RCInput: decoding (\S+)")
PROTOCOL_TITLE = "RC receiver signal read as another protocol in flight"
# Design choice: the attitude was lost to it when the lean error passed 30 deg (Copter's loss-of-control angle,
# ArduCopter/crash_check.cpp) within PROTOCOL_LOSS_S, and not in the same time before.
PROTOCOL_LOSS_S, PROTOCOL_LEAN_DEG = 10.0, 30.0
# A radio failsafe that is set and cleared again in under FLUTTER_S (ERR FAILSAFE_RADIO; Copter sets it when the throttle falls
# under FS_THR_VALUE or the frames stop, ArduCopter/radio.cpp) is no transmitter switched off or on, which lasts longer. Design
# choice: judged while disarmed, where the flight rules above are silent, from FLUTTER_MIN of them on. Of 933 forum logs only
# 54620_0 has that many (60, labelled as a receiver that bounces).
ERR_FAILSAFE_RADIO, FLUTTER_S, FLUTTER_MIN = 5, 1.0, 3
RECOVERED_TXT = (
    f" The link came back and the vehicle kept flying for at least {FLEW_ON_S:.0f} s after the last loss, "
    "so the loss did not end the flight."
)


@register_check
class RCInputCheck(Check):
    id = "rcin"
    title = "RC input"
    category = "rc"
    requires = {"RCIN"}
    description = (
        "Detects RC link loss while armed: RCI2.Flags 'no valid input' (4.x), else all primary channels "
        "dropping to a low/no-pulse value together. Plane: also the firmware's own radio failsafe in flight."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        idle = _idle_in_air_finding(log)
        link = self._link_findings(log)
        if not any(f.title == "RC signal loss" for f in link):
            link += _plane_failsafe_findings(log)
        found = ([idle] if idle else []) + link
        drop = _switched_with_throttle_down(log)
        if drop is not None:
            t = drop.evidence.time_start_s or 0.0
            # A dead link pulls the throttle and the mode channel down together: the RC loss is the cause then. One that
            # was over by the switch is not, and neither is the stick's own way down.
            if not any(
                f.title != THROTTLE_CUT_TITLE
                and (f.evidence.time_start_s or np.inf) <= t + 0.5
                and t <= (f.evidence.time_end_s or 0.0) + 0.5
                for f in found
            ):
                found.append(drop)
        leap = _switched_with_throttle_up(log)
        protocol = _protocol_changed(log)
        jumps = None if protocol else _channel_jumps(log) or _stick_jumps(log)
        if jumps is not None:
            found = [jumps] + [f for f in found if not f.title.startswith("RC glitches")]
        preset = None
        if not protocol and not any(
            f.title in (JUMP_TITLE, STICK_JUMP_TITLE, "RC signal loss") for f in found
        ):
            preset = _preset_drops(log)
            found += [preset] if preset else []
        zero = _zero_sticks_flown(log)
        if zero is not None:
            found = [zero] + [f for f in found if f.title != NO_INPUT_TITLE]
        up = _armed_with_throttle_up(log)
        found += [up] if up else []
        frozen = None if preset else _frozen_sticks(log)
        flutter = None if found or frozen or protocol else _failsafe_flutter(log)
        return found + [f for f in (leap, frozen, flutter, _short_stick(log)) if f] + protocol

    def _link_findings(self, log: FlightLog) -> list[Finding]:
        if log.has("RCI2"):
            times, flags = log.series("RCI2", "Flags")
            if flags.size:
                found = self._flag_findings(log, times, flags.astype(int))
                if found:
                    return found
                # The receiver kept reporting valid input; one that outputs its own failsafe
                # values on a dropout (a preset, not "no pulses") is only visible in the PWM.
                return self._pwm_findings(log, receiver_valid=True)
        return self._pwm_findings(log)

    def _flag_findings(self, log: FlightLog, times: np.ndarray, flags: np.ndarray) -> list[Finding]:
        if not np.any((flags & FLAG_HAS_VALID_INPUT) != 0):
            # Never a valid RC input in the whole log: no link was lost. The vehicle was driven
            # without an RC receiver (ArduSub logs RCIN while piloted by a MAVLink joystick,
            # ArduSub.cpp; a companion computer or GCS can fly any vehicle), or none was connected.
            return [
                make_finding(
                    self.id,
                    Severity.INFO,
                    NO_INPUT_TITLE,
                    "The autopilot never received a valid RC input in this log (RCI2.Flags HAS_VALID_INPUT "
                    "never set). There was no RC link to lose: the vehicle was controlled another way (a "
                    "MAVLink joystick, as ArduSub normally is, a ground station or a companion computer), or "
                    "the receiver was not connected.",
                    time_start_s=float(times[0]),
                    time_end_s=float(times[-1]),
                    message_types=["RCI2"],
                    samples={"valid_input_samples": 0.0},
                )
            ]
        lost = (flags & FLAG_HAS_VALID_INPUT) == 0
        armed = log.flying_mask(times)
        if armed is not None:
            lost &= armed
        intervals = [
            iv
            for iv in intervals_above(times, lost.astype(float), 0.5, min_duration_s=SUSTAINED_S)
            if iv.peak >= 1.0
        ]
        if not intervals:
            return []
        worst = max(intervals, key=lambda iv: iv.duration_s)
        lost_to_end = (float(times[-1]) - worst.end_s) < 1.0
        win = (times >= worst.start_s) & (times <= worst.end_s)
        failsafe = bool(np.any((flags[win] & FLAG_IN_RC_FAILSAFE) != 0))
        sev = Severity.CRITICAL if (lost_to_end or worst.duration_s >= SHORT_LOSS_S) else Severity.WARN
        flown_on = not lost_to_end and continued_auto(log, worst.start_s, worst.end_s)
        recovered = not lost_to_end and not flown_on and flew_on(log, intervals)
        if flown_on or recovered:
            sev = Severity.WARN
        fs_txt = (
            " The firmware entered RC failsafe during the loss."
            if failsafe
            else " The firmware did NOT report RC failsafe during the loss — check the failsafe configuration."
        )
        tail = " The link did not recover before the log ended." if lost_to_end else ""
        if recovered:
            tail += RECOVERED_TXT
        if flown_on:
            tail += (
                f" {flown_on} to fly the "
                "mission on without the pilot, and the link came back, so the loss did not change the flight."
            )
        f = make_finding(
            self.id,
            sev,
            "RC signal loss",
            f"While armed, the autopilot had no valid RC input (RCI2.Flags HAS_VALID_INPUT clear) for "
            f"{worst.duration_s:.1f} s starting at {worst.start_s:.0f} s ({len(intervals)} loss window(s))."
            + fs_txt
            + tail,
            recommendation=(
                "Check the RC link (receiver power, antenna placement, range, binding) and confirm the "
                f"radio failsafe ({_failsafe_params(log)[0]}{' / RC_FS_TIMEOUT' if 'RC_FS_TIMEOUT' in log.params else ''}) behaves as intended."
            ),
            time_start_s=worst.start_s,
            time_end_s=worst.end_s,
            message_types=["RCI2"],
            samples={
                "lost_duration_s": round(worst.duration_s, 1),
                "loss_windows": len(intervals),
                "rc_failsafe_flag": 1.0 if failsafe else 0.0,
                "lost_to_end": 1.0 if lost_to_end else 0.0,
            },
        )
        f._windows = [(iv.start_s, iv.end_s) for iv in intervals]
        return [f]

    def _pwm_findings(self, log: FlightLog, *, receiver_valid: bool = False) -> list[Finding]:
        # The primary channels of each RCIN record, kept together.
        times, cols = log.series_many("RCIN", list(_PRIMARY))
        if times.size == 0:
            return []  # not enough channel data to reason about
        stack = np.vstack(cols)  # shape (4, n)
        if not np.any(stack > NO_SIGNAL_US):
            if receiver_valid:
                return []
            # No primary channel ever carried a stick value: no receiver, so no link to lose.
            return [
                make_finding(
                    self.id,
                    Severity.INFO,
                    NO_INPUT_TITLE,
                    f"No primary RC channel ever rose above {NO_SIGNAL_US:.0f} us in this log. There was no "
                    "RC link to lose: the vehicle was controlled another way (a MAVLink joystick, a ground "
                    "station or a companion computer), or the receiver was not connected.",
                    time_start_s=float(times[0]),
                    time_end_s=float(times[-1]),
                    message_types=["RCIN"],
                    samples={"max_primary_us": float(np.nanmax(stack)) if np.isfinite(stack).any() else 0.0},
                )
            ]

        # All four primary channels simultaneously below the no-signal threshold.
        all_low_b = np.all(stack <= NO_SIGNAL_US, axis=0)
        armed = log.flying_mask(times)
        if armed is not None:
            all_low_b &= armed
        # A receiver that has never spoken is not lost: 74371_0 flew its mission without one, and it came on at the end.
        all_low_b &= np.maximum.accumulate(np.any(stack > NO_SIGNAL_US, axis=0))
        all_low = all_low_b.astype(float)
        intervals = intervals_above(times, all_low + 0.0, 0.5, min_duration_s=SUSTAINED_S)
        # intervals_above with threshold 0.5 on a 0/1 mask finds windows where mask==1.
        intervals = [iv for iv in intervals if iv.peak >= 1.0]
        if not intervals:
            cut = _throttle_cut(log, times, stack)
            glitch = _glitches(log, times, stack, armed)
            return [f for f in (cut, glitch) if f is not None]

        worst = max(intervals, key=lambda iv: iv.duration_s)
        # Did the link stay lost to the end of the log? (most damning)
        log_end = float(times[-1])
        lost_to_end = (log_end - worst.end_s) < 1.0

        in_loss = (times >= worst.start_s) & (times <= worst.end_s)
        min_val = float(stack[:, in_loss].min()) if np.any(in_loss) else float(stack.min())
        # With FS_THR_ENABLE 0 nothing catches a throttle that low: it goes to the motors.
        fs_off = log.params.get("FS_THR_ENABLE") == 0 and log.meta.vehicle_kind in ("copter", "heli")
        sev = (
            Severity.CRITICAL
            if (lost_to_end or worst.duration_s >= SHORT_LOSS_S or fs_off)
            else Severity.WARN
        )
        flown_on = not lost_to_end and continued_auto(log, worst.start_s, worst.end_s)
        recovered = not lost_to_end and not flown_on and flew_on(log, intervals)
        if flown_on or recovered:
            sev = Severity.WARN
        tail = (
            " The link did not recover before the log ended, consistent with an RC-loss-induced crash."
            if lost_to_end
            else ""
        )
        if receiver_valid:
            tail += (
                " The receiver kept reporting valid input (RCI2.Flags) throughout, so these are values it "
                "sent itself: a failsafe preset or a glitch, which the autopilot flies as real stick inputs."
            )
        if fs_off:
            tail += " FS_THR_ENABLE is 0, so the radio failsafe could not catch the low throttle."
            if min_val < SHORTEST_PULSE_US:
                tail += (
                    f" So the firmware went on taking {min_val:.0f} us for the sticks, far past their end of travel: in a mode that listens to the "
                    "yaw stick, RTL included, that turns the craft as fast as it can."
                )
        if recovered:
            tail += RECOVERED_TXT
        if flown_on:
            tail += (
                f" {flown_on} to fly the "
                "mission on without the pilot, and the link came back, so the loss did not change the flight."
            )
        modes = [
            float(r["timestamp"])
            for r in log.get("MODE")
            if isinstance(r.get("timestamp"), (int, float))
            # Not one that a failsafe or a ground station asked for (26036_0).
            and r.get("Rsn", meta.MODE_REASON_PILOT) == meta.MODE_REASON_PILOT
            and any(iv.start_s - 0.2 <= float(r["timestamp"]) <= iv.end_s for iv in intervals)
        ]
        if modes:
            tail += f" The flight mode changed during a drop ({len(modes)} time(s)): the mode channel fell with it."
        f = make_finding(
            self.id,
            sev,
            "RC signal loss",
            f"All primary RC channels (C1-C4) dropped together to ~{min_val:.0f} us "
            f"(below the {NO_SIGNAL_US:.0f} us valid floor) for {worst.duration_s:.1f} s starting at "
            f"{worst.start_s:.0f} s ({len(intervals)} drop(s) of {SUSTAINED_S:.1f} s or more). Normal flight "
            f"never drives roll, pitch, throttle and yaw all low at once, so this is the receiver losing "
            f"signal or outputting a failsafe value.{tail}",
            recommendation=(
                "Check the RC link (receiver power, antenna, range, binding) and verify the throttle "
                f"failsafe ({'/'.join(_failsafe_params(log))}) actually triggers at this value."
            ),
            time_start_s=worst.start_s,
            time_end_s=worst.end_s,
            message_types=["RCIN", "RCI2"] if receiver_valid else ["RCIN"],
            samples={
                "min_pwm_us": round(min_val, 0),
                "lost_duration_s": round(worst.duration_s, 1),
                "lost_to_end": 1.0 if lost_to_end else 0.0,
                "drops": len(intervals),
            },
        )
        f._windows = [(iv.start_s, iv.end_s) for iv in intervals]
        return [f]


def _plane_failsafe_findings(log: FlightLog) -> list[Finding]:
    """Plane: the firmware's own radio failsafe in flight, whether or not RCIN shows the loss."""
    if log.meta.vehicle_kind != "plane":
        return []
    said = [
        (float(r["timestamp"]), PLANE_FAILSAFE_MSG[text])
        for r in log.get("MSG")
        # Plane 3.x appends the pulse width: "Throttle failsafe on 1494".
        if (text := str(r.get("Message", "")).strip().rstrip("0123456789 ")) in PLANE_FAILSAFE_MSG
        and r.get("timestamp") is not None
    ]
    from .attitude import height_over_takeoff

    limit = log.params.get("FS_LONG_TIMEOUT", FS_LONG_TIMEOUT_DEFAULT_S)
    # A plane whose failsafe changes no mode, as in Auto with FS_LONG_ACTN 0, just flies its mission without a pilot (145846_0).
    taken = [
        float(r["timestamp"]) for r in log.get("MODE") if log.mode_reason(r) == MODE_REASON_RADIO_FAILSAFE
    ]
    worst: tuple[float, float, bool] | None = None
    for i, (start, on) in enumerate(said):
        flying = log.flying_mask(np.array([start])) if on else None
        landed = next((b for a, b in log.armed_intervals() if a <= start <= b), None)
        if flying is None or not flying[0] or landed is None:
            continue
        back = next((t for t, still in said[i + 1 :] if not still), np.inf)
        end = min(back, landed)
        if not any(start - 1.0 <= t <= end for t in taken):
            continue
        # A shorter loss counts when the attitude record shows that the plane did not fly on after it.
        ended = log.has("ATT") and not flew_on_after(log, end)
        height = height_over_takeoff(log, np.array([start])) if ended and end - start < limit else None
        if height is not None and height[0] < SHORT_LOSS_ALOFT_M:
            continue  # rolling out after the landing, with the transmitter switched off
        if (end - start >= limit or ended) and (worst is None or end - start > worst[1] - worst[0]):
            worst = start, end, back <= landed
    if worst is None:
        return []
    start, end, returned = worst
    enable, value = _failsafe_params(log)
    return [
        make_finding(
            "rcin",
            Severity.WARN,
            PLANE_FAILSAFE_TITLE,
            f'At t={start:.1f}s the plane lost its RC input in flight ("Throttle failsafe on") and '
            + (
                f"had it back after {end - start:.0f} s."
                if returned and end - start >= limit
                else f"had it back after {end - start:.1f} s, but the flight or its record ended within {FLEW_ON_S:.0f} s "
                "of that, or in the mode that the failsafe had set."
                if returned
                else f"never got it back: for the remaining {end - start:.0f} s nobody could take over with the transmitter."
            )
            + " The failsafe changed the flight mode, as FS_SHORT_ACTN and FS_LONG_ACTN say. The RCIN values can look normal all the while, "
            "because many receivers repeat their last values or send a preset.",
            recommendation="Find out why the link was lost: range, antenna position and shadowing by the airframe, the receiver's "
            f"supply and the receiver itself. Test on the ground that the failsafe ({enable}, {value}) and the mode it chooses do "
            "what you want, including what happens if the link never returns: a plane circling over home lands only when told to "
            "(RTL_AUTOLAND, or Q_RTL_MODE on a QuadPlane) and otherwise flies until its battery is empty.",
            time_start_s=start,
            time_end_s=end,
            message_types=["MSG", "RCIN"],
            samples={"failsafe_s": round(end - start, 1), "returned": float(returned)},
        )
    ]


def flew_on(log: FlightLog, intervals: list) -> bool:
    """Whether the vehicle kept flying FLEW_ON_S after the last loss window ended."""
    return flew_on_after(log, max(iv.end_s for iv in intervals))


def radio_failsafe_recovered(log: FlightLog, ts: float) -> bool:
    """Whether the radio failsafe raised at ``ts`` cleared (ERR FAILSAFE_RADIO ECode 0) and the
    vehicle then kept flying FLEW_ON_S."""
    clears = [
        float(r["timestamp"])
        for r in log.get("ERR")
        if r.get("Subsys") == 5 and r.get("ECode") == 0 and isinstance(r.get("timestamp"), (int, float))
    ]
    later = [c for c in clears if c >= ts]
    return bool(later) and flew_on_after(log, min(later))


def short_radio_loss_landed(log: FlightLog, ts: float) -> float | None:
    """When the last radio failsafe of the flight at ``ts`` cleared, if each was over in SHORT_LOSS_S and the flight ended with a
    disarm on the ground; else None. Copter's ERR FAILSAFE_RADIO, set and cleared."""
    from .events import _airborne_at  # events imports this module

    end = next((b for a, b in log.armed_intervals() if a <= ts <= b), None)
    if end is None or end >= (log.meta.duration_s or 0.0) - 0.1 or not log.flight_state_logged:
        return None
    if _airborne_at(log, end):
        return None
    said = sorted(
        (float(r["timestamp"]), bool(r.get("ECode")))
        for r in log.get("ERR")
        if r.get("Subsys") == ERR_FAILSAFE_RADIO
        and "timestamp" in r
        and ts - 1.0 <= float(r["timestamp"]) <= end
    )
    if not said or said[-1][1]:
        return None  # it never came back in that flight
    lasted = [b - a for (a, on), (b, still) in zip(said[:-1], said[1:], strict=True) if on and not still]
    return said[-1][0] if lasted and max(lasted) < SHORT_LOSS_S else None


def radio_failsafe_on_ground(log: FlightLog, ts: float) -> bool:
    """Whether Copter answered the radio failsafe at ``ts`` with a disarm on the ground.

    It does so only when landed, or in Stabilize and Acro with the throttle at zero (should_disarm_on_failsafe,
    ArduCopter/events.cpp); a disarm in the air stays what it is.
    """
    from .events import _airborne_at, inflight_disarms  # events imports this module

    said = any(
        str(r.get("Message", "")).startswith(DISARMING_MSG)
        and abs(float(r["timestamp"]) - ts) <= DISARM_WITHIN_S
        for r in log.get("MSG")
        if isinstance(r.get("timestamp"), (int, float))
    )
    return (
        said
        and log.flight_state_logged  # else "on the ground" is not known
        # Without the ARM message (Copter up to 4.0) not every disarm in the air is known; the land detector says where it was.
        and (bool(log.get("ARM")) or not _airborne_at(log, ts))
        and not any(abs(t - ts) <= DISARM_WITHIN_S for t, _ in inflight_disarms(log))
    )


def flew_on_after(log: FlightLog, end: float, reason: int = MODE_REASON_RADIO_FAILSAFE) -> bool:
    """Whether the vehicle kept flying for FLEW_ON_S after ``end``, and not to the end in the mode ``reason`` set."""
    t = log.times("ATT")
    after = t[(t > end) & (t <= end + FLEW_ON_S)]
    if after.size < 2 or after[-1] - end < FLEW_ON_S - 1.0:
        return False  # the log (or the attitude record) stopped too soon after
    flying = log.flying_mask(after)
    if flying is None or float(np.mean(flying)) < FLEW_ON_FRACTION:
        return False
    # A flight the failsafe's own mode carried to its end was ended by the loss: Copter keeps that
    # mode after the link returns until the pilot changes it (events.cpp failsafe_radio_off_event).
    stop = next((b for a, b in log.armed_intervals() if a <= end <= b), np.inf)
    modes = [r for r in log.get("MODE") if r.get("timestamp") is not None and float(r["timestamp"]) <= stop]
    return not (modes and log.mode_reason(modes[-1]) == reason)


def continued_auto(log: FlightLog, start_s: float, end_s: float) -> str:
    """What shows that Copter flew the mission on through this loss (events.cpp), or "" when nothing does."""
    if log.meta.vehicle_kind not in ("copter", "heli"):
        return ""
    for rec in log.get("MSG"):
        text, ts = rec.get("Message"), rec.get("timestamp")
        if isinstance(text, str) and ts is not None and text.strip().startswith(CONTINUE_AUTO_MSG):
            if start_s - CONTINUE_AUTO_SLACK_S <= float(ts) <= end_s + CONTINUE_AUTO_SLACK_S:
                return f'The firmware announced "{CONTINUE_AUTO_MSG}": FS_OPTIONS told it'
    # Before 4.0, which brought FS_OPTIONS, FS_THR_ENABLE 2 did the same without a message.
    if log.params.get("FS_THR_ENABLE") != 2 or "FS_OPTIONS" in log.params:
        return ""
    modes = [r.get("Mode") for r in log.get("MODE") if float(r.get("timestamp", np.inf)) <= start_s]
    if not modes or modes[-1] != COPTER_AUTO:
        return ""
    return "The copter was in AUTO and FS_THR_ENABLE 2 told the firmware"


def failsafe_took_no_action(log: FlightLog, ts: float) -> bool:
    """Whether Copter let the landing, the mission or the guided flight go on at the radio failsafe of ``ts`` (events.cpp)."""
    return any(
        NO_ACTION_MSG.match(str(r.get("Message", "")).strip())
        and abs(float(r["timestamp"]) - ts) <= CONTINUE_AUTO_SLACK_S
        for r in log.get("MSG")
        if r.get("timestamp") is not None
    )


def _failsafe_params(log: FlightLog) -> tuple[str, str]:
    """(switch, threshold) of the radio failsafe: ArduPlane has its own names for both."""
    if log.meta.vehicle_kind == "plane":
        return "THR_FAILSAFE", "THR_FS_VALUE"
    return "FS_THR_ENABLE", "FS_THR_VALUE"


def _throttle_cut(log: FlightLog, times: np.ndarray, stack: np.ndarray) -> Finding | None:
    """Copter: the throttle channel alone fell to its floor at once in flight and never came back."""
    from .attitude import airborne_mask

    ch = int(log.params.get("RCMAP_THROTTLE", 3))
    low, high = log.params.get(f"RC{ch}_MIN", 1000.0), log.params.get(f"RC{ch}_MAX", 2000.0)
    armed = log.armed_intervals()
    if (
        log.meta.vehicle_kind != "copter"
        or not 1 <= ch <= 4
        or high <= low
        or not armed
        or not log.has("BARO")
    ):
        return None
    stick = (stack[ch - 1] - low) / (high - low)
    if log.params.get(f"RC{ch}_REVERSED") or log.params.get(f"RC{ch}_REV") == -1:  # REV before 3.5
        stick = 1 - stick
    others = np.delete(stack, ch - 1, axis=0)
    flying = airborne_mask(log, times)
    step = (np.diff(stick) < -THROTTLE_CUT_STEP) & (stick[1:] < THROTTLE_CUT_LOW)
    step &= (np.diff(times) < THROTTLE_CUT_GAP_S) & log.mode_mask(times[1:], STICK_THROTTLE_MODES)
    if flying is not None:
        step &= flying[1:]
    tb, alt = log.series("BARO", "Alt", 0 if 0 in log.instances("BARO") else None)
    for i in np.flatnonzero(step).tolist():
        t0 = float(times[i + 1])
        start, end = next(((a, b) for a, b in armed if a <= t0 <= b), (t0, t0))
        rest = (times >= t0) & (times <= end)
        height = float(np.interp(t0, tb, alt) - np.interp(start, tb, alt)) if tb.size else 0.0
        still = np.ptp(others[:, max(i - 2, 0) : i + 4], axis=1).max() <= THROTTLE_CUT_STILL_US
        if not still or height < THROTTLE_CUT_HEIGHT_M or stick[rest].max() >= THROTTLE_CUT_LOW:
            continue
        if log.params.get("FS_THR_ENABLE") and stack[ch - 1][i + 1] < log.params.get("FS_THR_VALUE", 975.0):
            continue  # the radio failsafe takes this value and does not fly it (ArduCopter/radio.cpp)
        fs_off = log.params.get("FS_THR_ENABLE") == 0
        return make_finding(
            RCInputCheck.id,
            Severity.WARN,  # the pilot's own cut switch looks the same (144952_0, thrown against a yaw spin)
            THROTTLE_CUT_TITLE,
            f"At t={t0:.1f}s, {height:.1f} m up, the throttle channel fell from {stack[ch - 1][i]:.0f} to "
            f"{stack[ch - 1][i + 1]:.0f} us between two records while roll, pitch and yaw did not move, and it stayed down "
            "until the disarm. A thumb that pulls the stick moves the other axis with it, so this is a value the "
            "transmitter or receiver put there: a failsafe preset or a throttle-cut switch. The copter flew it as a real "
            "command to descend or to idle the motors."
            + (" The radio failsafe is off (FS_THR_ENABLE 0), so nothing caught it." if fs_off else ""),
            recommendation="Set the receiver's failsafe to 'no pulses', or its throttle preset below FS_THR_VALUE, and turn "
            "FS_THR_ENABLE on. Remove the transmitter's own failsafe and throttle-cut settings, then test with the props "
            "off by switching the transmitter off.",
            time_start_s=t0,
            time_end_s=end,
            message_types=["RCIN", "BARO"],
            samples={
                "height_m": round(height, 1),
                "throttle_us": float(stack[ch - 1][i + 1]),
                "lean_error_before_deg": round(lean_error_before(log, t0)),
            },
        )
    return None


def idled_by_the_stick(log: FlightLog, start: float, end: float) -> bool:
    """Copter: Stabilize or Acro with the throttle stick at its lowest from ``start`` to ``end``: the pilot stopped the thrust."""
    ch = int(log.params.get("RCMAP_THROTTLE", 3))
    t, stick = log.series("RCIN", f"C{ch}")
    low, high = log.params.get(f"RC{ch}_MIN"), log.params.get(f"RC{ch}_MAX")
    during = (t >= start) & (t <= end)
    if log.meta.vehicle_kind != "copter" or low is None or high is None or not during.any():
        return False
    # Air mode keeps the motors at work with the stick down: a switch, or ACRO_OPTIONS bit 0 (radio.cpp, mode_acro.cpp, Copter-4.6.3).
    if any(re.fullmatch(r"RC\d+_OPTION", k) and v == AIR_MODE_SWITCH for k, v in log.params.items()) or (
        int(log.params.get("ACRO_OPTIONS", 0)) & 1 and log.mode_mask(t[during], {ACRO}).any()
    ):
        return False
    dz = log.params.get(f"RC{ch}_DZ", THROTTLE_DZ_DEFAULT)
    down = stick >= high - dz if log.params.get(f"RC{ch}_REVERSED") else stick <= low + dz
    return bool((down & log.mode_mask(t, MANUAL_THROTTLE_MODES))[during].all())


def _switched_with_throttle_down(log: FlightLog) -> Finding | None:
    """Copter: it fell after a switch in flight to Stabilize or Acro with the throttle stick down."""
    from .attitude import ALTITUDE_MODES

    if log.meta.vehicle_kind != "copter" or not log.has_all("RCIN", "BARO", "MODE"):
        return None
    ch = int(log.params.get("RCMAP_THROTTLE", 3))
    low, high = log.params.get(f"RC{ch}_MIN", 1000.0), log.params.get(f"RC{ch}_MAX", 2000.0)
    t, pwm = log.series("RCIN", f"C{ch}")
    tb, alt = log.series("BARO", "Alt", 0 if 0 in log.instances("BARO") else None)
    tb, alt = tb[np.isfinite(alt)], alt[np.isfinite(alt)]
    flying = log.flying_mask(t)
    if high <= low or t.size < 2 or not tb.size or flying is None:
        return None
    stick = (pwm - low) / (high - low)
    if log.params.get(f"RC{ch}_REVERSED") or log.params.get(f"RC{ch}_REV") == -1:  # REV before 3.5
        stick = 1 - stick
    into = log.mode_mask(t, STICK_TO_MOTOR_MODES)
    switched = into[1:] & log.mode_mask(t, ALTITUDE_MODES)[:-1] & flying[1:] & (stick[1:] <= DROP_STICK)
    for i in (np.flatnonzero(switched) + 1).tolist():
        t0 = float(t[i])
        ground = next((float(np.interp(a, tb, alt)) for a, b in log.armed_intervals() if a <= t0 <= b), None)
        after = (tb >= t0) & (tb <= t0 + DROP_WITHIN_S)
        if ground is None or not after.any():
            continue
        height, lowest = float(np.interp(t0, tb, alt)) - ground, float(np.min(alt[after])) - ground
        if height < DROP_HEIGHT_M or height - lowest < height / 2:
            continue
        # A descent that was under way before the switch goes on: only what it does not explain is the fall.
        before = float(np.interp(t0 - 1.0, tb, alt)) - ground
        t_low = float(tb[after][int(np.argmax(alt[after] <= alt[after].min() + 0.5))])
        if height - lowest - max(before - height, 0.0) * (t_low - t0) < height / 2:
            continue
        ts, h = tb[after], alt[after]
        if float(np.max(h - np.interp(ts + 0.5, ts, h))) < DROP_FALL_MS / 2:
            continue
        back = np.flatnonzero((t > t0) & (stick > DROP_STICK))
        held = float(t[back[0]]) - t0 if back.size else float(t[-1]) - t0
        raised = np.flatnonzero((t > t0) & (stick > DROP_RAISED))
        if raised.size and float(t[raised[0]]) - t0 < DROP_HELD_S:
            continue
        return make_finding(
            RCInputCheck.id,
            Severity.CRITICAL if lowest < DROP_GROUND_M else Severity.WARN,
            DROP_TITLE,
            f"At t={t0:.1f}s, {height:.1f} m up, the mode was switched from one that holds the height to Stabilize or Acro while "
            f"the throttle stick was at {pwm[i]:.0f} us, {max(stick[i], 0.0) * 100:.0f}% of its travel. In those modes the "
            "stick drives the motors directly, so they went to idle and the copter fell: "
            f"it was {max(lowest, 0.0):.1f} m up at the lowest point of the next {DROP_WITHIN_S:.0f} s. The stick stayed there for "
            f"{held:.1f} s after the switch. If nobody touched the switch, the receiver did it: one that sends preset values "
            "when it loses the transmitter can move the mode and the throttle channel at once.",
            recommendation="Before switching to Stabilize or Acro in flight, put the throttle stick near its hover position. "
            "As the way out of trouble set AltHold, or Loiter with a good GPS fix, on the switch: they keep the height with "
            "the stick in the middle.",
            time_start_s=t0,
            time_end_s=t0 + DROP_WITHIN_S,
            message_types=["MODE", "RCIN", "BARO"],
            samples={
                "height_m": round(height, 1),
                "lowest_m": round(lowest, 1),
                "stick_down_s": round(held, 1),
            },
        )
    return None


def _protocol_changed(log: FlightLog) -> list[Finding]:
    """The receiver decoder locked on to another protocol while the vehicle was flying on RC."""
    said = [
        (float(r["timestamp"]), m[1])
        for r in log.get("MSG")
        if isinstance(r.get("timestamp"), (int, float)) and (m := _DECODING.match(str(r.get("Message", ""))))
    ]
    # "SBUS(1)" and "SBUS(2)": the number is the port (AP_HAL_ChibiOS/RCInput.cpp), another one is no other protocol.
    names = [""] + [name.split("(")[0] for _, name in said]
    said = [s for s, was, now in zip(said, names, names[1:], strict=False) if was != now]
    tr, cols = log.series_many("RCIN", list(_PRIMARY))
    ta, (dr, roll, dp, pitch) = log.series_many("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    lean = np.hypot(wrap_180(roll - dr), pitch - dp)
    for t, name in said:
        flying = log.flying_mask(np.array([t]))
        live = (tr < t) & (tr >= t - PROTOCOL_LOSS_S)
        if (
            flying is None
            or not flying[0]
            or not live.any()
            or np.max(np.array(cols)[:, live]) <= NO_SIGNAL_US
        ):
            continue  # on the ground, or the transmitter was switched on only now
        before = lean[(ta >= t - PROTOCOL_LOSS_S) & (ta < t)]
        after = (ta >= t) & (ta <= t + PROTOCOL_LOSS_S)
        already = np.max(before, initial=0.0) >= PROTOCOL_LEAN_DEG
        lost = not already and np.max(lean[after], initial=0.0) >= PROTOCOL_LEAN_DEG
        what = "no protocol it knows" if name == "UNKNOWN" else name
        return [
            make_finding(
                RCInputCheck.id,
                Severity.CRITICAL if lost else Severity.INFO,
                PROTOCOL_TITLE,
                f"At t={t:.1f}s, in flight, the autopilot began to read the RC receiver as {what} (MSG 'RCInput: decoding {name}'). A receiver "
                "does not change its protocol in flight: the decoder took a disturbed signal for another one, so the channel values after "
                "that need not be what the pilot's sticks asked for, and no radio failsafe starts while they look valid."
                + (
                    f" The roll and pitch error then passed {PROTOCOL_LEAN_DEG:.0f} deg within "
                    f"{float(ta[after][np.argmax(lean[after] >= PROTOCOL_LEAN_DEG)]) - t:.1f} s."
                    if lost
                    else f" The roll and pitch error had passed {PROTOCOL_LEAN_DEG:.0f} deg before it, so it did not start the loss of control."
                    if already
                    else " The vehicle held its attitude after it."
                    if after.any()
                    else ""
                ),
                recommendation="Where the firmware has RC_PROTOCOLS, set it to the one protocol your receiver sends, so that the decoder cannot pick another, and check the "
                "receiver's wiring, supply and antenna.",
                time_start_s=t,
                time_end_s=t + PROTOCOL_LOSS_S,
                message_types=["MSG", "RCIN"] + (["ATT"] if lost else []),
            )
        ]
    return []


def _switched_with_throttle_up(log: FlightLog) -> Finding | None:
    """Copter: it stood at idle in a mode that lands or holds the height, and leapt up when Stabilize or Acro took over."""
    from .attitude import ALTITUDE_MODES

    if log.meta.vehicle_kind != "copter" or not log.has_all("CTUN", "MODE"):
        return None
    t, (out, climb) = log.series_many("CTUN", ["ThO", "CRt"])
    armed = log.armed_mask(t)
    if t.size < 2 or armed is None:
        return None
    half_hover = log.params.get("MOT_THST_HOVER", HOVER_DEFAULT) / 2
    seen = [r for r in log.get("MODE") if isinstance(r.get("timestamp"), float)]
    times = [(float(r["timestamp"]), r.get("ModeNum", r.get("Mode"))) for r in seen]
    for (_, old), (at, new) in zip(times[:-1], times[1:], strict=True):
        before = (t >= at - LEAP_BEFORE_S) & (t < at) & armed
        pushed, after = (t >= at) & (t <= at + LEAP_THROTTLE_S), (t >= at) & (t <= at + LEAP_WITHIN_S)
        if (
            old not in ALTITUDE_MODES
            or new not in STICK_TO_MOTOR_MODES
            or not before.any()
            or not pushed.any()
        ):
            continue
        if out[before].max() > LEAP_IDLE or np.abs(climb[before]).max() >= LEAP_STILL_MS:
            continue
        thrust, fastest = float(out[pushed].max()), float(climb[after].max())
        if thrust < half_hover or fastest < LEAP_CLIMB_MS:
            continue
        return make_finding(
            RCInputCheck.id,
            Severity.WARN,
            LEAP_TITLE,
            f"At t={at:.1f}s the copter stood still with its motors at idle when the mode was switched to Stabilize or Acro. In "
            f"those modes the throttle stick drives the motors directly: the output went to {thrust:.0%} within "
            f"{LEAP_THROTTLE_S} s and the copter climbed at up to {fastest:.1f} m/s. The firmware refuses such a switch only after "
            "it has declared the landing complete (EV 18), which takes a moment after touchdown.",
            recommendation="After an automatic landing pull the throttle stick all the way down before moving the mode switch, "
            "and wait until the motors have stopped by themselves. Keep Stabilize off the switch position next to the one used "
            "for landing.",
            time_start_s=at,
            time_end_s=at + LEAP_WITHIN_S,
            message_types=["MODE", "CTUN"],
            samples={"throttle_out": round(thrust, 2), "climb_ms": round(fastest, 1)},
        )
    return None


def _frozen_sticks(log: FlightLog) -> Finding | None:
    """Every channel stands still to the end of the recording with a stick held off its centre: a receiver that repeats its last frame."""
    names = [c for c in (f"C{n}" for n in range(1, 9)) if c in log.fields("RCIN")]
    t, cols = log.series_many("RCIN", names)
    flying = log.flying_mask(t)
    if len(names) < FROZEN_CHANNELS or t.size < 3 or flying is None or not flying[-1]:
        return None
    moved = np.flatnonzero((np.diff(np.vstack(cols), axis=1) != 0).any(axis=0))
    if not moved.size:
        return None
    start = int(moved[-1]) + 1
    held = float(t[-1] - t[start])
    steering = {}
    for axis, number in (("roll", 1), ("pitch", 2), ("yaw", 4)):
        n = int(log.params.get(f"RCMAP_{axis.upper()}", number))
        if f"C{n}" in names:
            off = float(cols[names.index(f"C{n}")][-1]) - log.params.get(f"RC{n}_TRIM", 1500.0)
            if abs(off) > FROZEN_OFF_US:
                steering[axis] = off
    if held < FROZEN_S or not steering or not flying[start:].all() or not any(c[-1] for c in cols):
        return None  # channels that all read 0 are no radio at all, not a held frame
    if _failsafe_told(log, [(float(t[start]), float(t[-1]))], np.array([c[-1] for c in cols]), names):
        return None
    sticks = " and ".join(f"{a} {v:+.0f} us" for a, v in steering.items())
    return make_finding(
        RCInputCheck.id,
        Severity.CRITICAL,
        FROZEN_TITLE,
        f"From t={t[start]:.1f}s to the end of the recording, {held:.0f} s later, not one RC channel changed by a single step (RCIN), with "
        f"the stick off its centre ({sticks}). A hand on the stick never holds that still: the receiver had lost the "
        "transmitter and went on sending the last values it had. The autopilot sees a healthy radio then, so no radio failsafe "
        "starts, and the pilot's sticks and mode switch do nothing.",
        recommendation="Set the receiver's failsafe to 'no pulses', or to a throttle value below FS_THR_VALUE, and not to 'hold'. Then switch "
        "the transmitter off on the ground, propellers removed, and check that the autopilot reports the failsafe.",
        time_start_s=float(t[start]),
        time_end_s=float(t[-1]),
        message_types=["RCIN"],
        samples={"held_s": round(held, 1), **{f"{a}_off_us": round(v) for a, v in steering.items()}},
    )


# AP_Arming_Copter::pilot_throttle_checks / rc_throttle_failsafe_checks (Copter 4.0 to 4.6)
RADIO_REFUSAL_RE = re.compile(
    r"^(PreArm|Arm): .*(radio failsafe|(throttle|collective) below failsafe)", re.IGNORECASE
)


def radio_kept_disarmed(log: FlightLog, ts: float | None) -> str:
    """The firmware's own word, after ``ts``, that the radio failsafe is why it would not arm; "" without one.

    After a flight it only says that the pilot switched the transmitter off.
    """
    if any(start < min(end, ts or 0.0) for start, end in log.armed_intervals()):
        return ""
    said = next(
        (
            r
            for r in log.get("MSG")
            if RADIO_REFUSAL_RE.match(str(r.get("Message", "")))
            and float(r.get("timestamp") or 0.0) >= (ts or 0.0)
        ),
        None,
    )
    if said is None:
        return ""
    return (
        f' But it kept the vehicle from arming: "{str(said["Message"]).strip()}" at t={float(said["timestamp"]):.0f}s. '
        "Look at the RC link before the other arming messages."
    )


def _failsafe_flutter(log: FlightLog) -> Finding | None:
    """On the ground: the RC input is lost and back within a moment, again and again (FLUTTER_*)."""
    err = [
        (float(r["timestamp"]), int(r["ECode"]))
        for r in log.get("ERR")
        if r.get("Subsys") == ERR_FAILSAFE_RADIO and "timestamp" in r and "ECode" in r
    ]
    drops = [(a, b) for (a, on), (b, off) in zip(err, err[1:], strict=False) if on and not off]
    armed = log.armed_mask(np.array([a for a, _ in drops]))
    if armed is not None:
        drops = [d for d, up in zip(drops, armed, strict=True) if not up]
    short = [(a, b) for a, b in drops if b - a < FLUTTER_S]
    if len(short) < FLUTTER_MIN:
        return None
    enable, name = _failsafe_params(log)
    level = log.params.get(name)
    t, throttle = log.series("RCIN", f"C{int(log.params.get('RCMAP_THROTTLE', 3))}")
    near = throttle[(t >= short[0][0] - FLUTTER_S) & (t <= short[-1][1] + FLUTTER_S)]
    read = ""
    if near.size and level is not None and near.min() < level <= near.max():
        read = (
            f" The throttle channel went between {near.min():.0f} and {near.max():.0f} us meanwhile (RCIN); {enable} "
            f"takes anything under {name} ({level:.0f} us) for a lost link."
        )
    return make_finding(
        RCInputCheck.id,
        Severity.WARN,
        "RC input drops out and comes back, again and again",
        f"While disarmed, the radio failsafe was set and cleared {len(short)} times within {FLUTTER_S:.0f} s each (ERR FAILSAFE_RADIO), first at "
        f"t={short[0][0]:.1f}s and last at t={short[-1][0]:.1f}s.{read} A transmitter that is switched off or on "
        "does this once. An input that comes and goes this fast is a receiver, its supply, its wiring or the way two receivers "
        "are joined. In flight each drop would set off the failsafe action."
        + radio_kept_disarmed(log, short[0][0]),
        recommendation="Do not fly before the RC input is steady. Watch the channels in the ground station while you move the "
        "receiver's wires; test with one receiver connected directly, and check its supply voltage and its failsafe output.",
        time_start_s=short[0][0],
        time_end_s=short[-1][1],
        message_types=["ERR", "RCIN"],
        samples={"short_drops": len(short), "drops": len(drops)},
    )


def _overridden_steps(log: FlightLog, t: np.ndarray, names: list[str]) -> np.ndarray:
    """For each channel and step between two RCIN records, whether MAVLink held the channel on either side (RCI2.OMask, 4.1 and later).

    RCIN logs the overriding value, so the steps of a script or a ground station's joystick look like a receiver's glitches.
    """
    tm, mask = log.series("RCI2", "OMask")
    if not tm.size:
        return np.zeros((len(names), t.size - 1), dtype=bool)
    # RCI2 is written right after its RCIN (AP_Logger::Write_RCIN).
    now = mask.astype(int)[np.minimum(np.searchsorted(tm, t), tm.size - 1)]
    either = now[1:] | now[:-1]
    return np.vstack([(either & 1 << (int(name[1:]) - 1)) != 0 for name in names])


def _switch_channels(log: FlightLog) -> list[tuple[str, int]]:
    """("mode" or "arm", RC channel) of the switches that change the mode and arm or disarm."""
    mode = log.params.get("FLTMODE_CH") or (5 if log.meta.vehicle_kind == "copter" else None)
    arm = [("arm", n) for n in range(1, 17) if log.params.get(f"RC{n}_OPTION") in meta.DISARMING_AUX]
    return ([("mode", int(mode))] if mode else []) + arm


def arm_switch_glitch(log: FlightLog, disarmed: float) -> tuple[int, float, float, float, int] | None:
    """(channel, when, from us, to us, other channels) when the arm switch's channel had leapt with others and come back
    just before a disarm. Channels that stay where they went are switches a pilot threw (100868_0, 109349_0)."""
    names = [f"C{n}" for n in range(1, 17) if f"C{n}" in log.fields("RCIN")]
    t, cols = log.series_many("RCIN", names)
    if t.size < 2:
        return None
    ch = np.vstack(cols)
    step = np.abs(np.diff(ch, axis=1)) > JUMP_US
    step &= ~_overridden_steps(log, t, names)
    near = (t[1:] > disarmed - SWITCH_GLITCH_S) & (t[1:] <= disarmed)
    for what, n in _switch_channels(log):
        if what != "arm" or f"C{n}" not in names:
            continue
        row = names.index(f"C{n}")
        for i in np.flatnonzero(step[row] & near & (step.sum(axis=0) >= JUMP_CHANNELS)).tolist():
            old, new = float(cols[row][i]), float(cols[row][i + 1])
            after = ch[:, i + 2 :][:, t[i + 2 :] <= disarmed]
            back = (np.abs(after - ch[:, [i]]) <= JUMP_BACK_US) & step[:, [i]]
            returned = back[row] & (back.sum(axis=0) >= JUMP_CHANNELS)
            # The firmware takes no switch position from a channel without a pulse.
            if min(old, new) > DEAD_US and returned.any():
                return n, float(t[i + 1]), old, new, int(step[:, i].sum()) - 1
    return None


def _channel_jumps(log: FlightLog) -> Finding | None:
    """Several channels that leave for other values and come back at once, again and again: damaged or foreign RC frames."""
    names = [f"C{n}" for n in range(1, 9)]
    t, cols = log.series_many("RCIN", names)
    if t.size < 3:
        return None
    ch = np.vstack(cols)
    jumped = (np.abs(np.diff(ch, axis=1)) > JUMP_US) & ~_overridden_steps(log, t, names)
    flying = log.flying_mask(t)
    start = np.flatnonzero((jumped.sum(axis=0) >= JUMP_CHANNELS) & (True if flying is None else flying[1:]))
    away: list[tuple[float, float]] = []
    for n in start:
        if away and t[n + 1] <= away[-1][1]:
            continue
        for m in range(int(n) + 2, min(int(n) + 5, t.size)):
            back = jumped[:, n] & (np.abs(ch[:, m] - ch[:, n]) <= JUMP_BACK_US)
            if t[m] - t[n] <= JUMP_AWAY_S and back.sum() >= JUMP_CHANNELS:
                away.append((float(t[n + 1]), float(t[m])))
                break
    if len(away) < JUMP_MIN:
        return None
    modes = np.array([float(r["timestamp"]) for r in log.get("MODE") if "timestamp" in r])
    switched = sum(bool(((modes >= a - 0.1) & (modes <= b + 0.5)).any()) for a, b in away)
    first = int(np.searchsorted(t, away[0][0]))
    switches = []
    for what, number in _switch_channels(log):
        if f"C{number}" in names and ch[names.index(f"C{number}")].max() > 0:
            row = jumped[names.index(f"C{number}")]
            left = sum(bool(row[(t[1:] >= a) & (t[1:] <= b)].any()) for a, b in away)
            switches.append(f"the {what} switch (RC{number}) in {left}")
    example = ", ".join(
        f"{names[c]} {ch[c, first - 1]:.0f} -> {ch[c, first]:.0f}"
        for c in np.flatnonzero(jumped[:, first - 1])[:3]
    )
    return make_finding(
        RCInputCheck.id,
        Severity.CRITICAL if switched >= JUMP_MIN else Severity.WARN,
        JUMP_TITLE,
        f"{len(away)} times in flight, first at t={away[0][0]:.1f}s and last at t={away[-1][0]:.1f}s, three or more RC channels "
        f"jumped at once and were back within {JUMP_AWAY_S:.0f} s (first: {example} us). No pilot moves the sticks and switches like "
        "that: the autopilot took in damaged frames, or frames from a second source, and flew them as real inputs."
        + (
            f" The flight mode changed with {switched} of the jumps, because the mode channel jumped too."
            if switched
            else ""
        )
        + (f" Of these jumps, {' and '.join(switches)} moved too." if switches else ""),
        recommendation="Do not fly before the RC input is clean. Check the receiver's signal wire, its supply and its firmware, that "
        "only one receiver or RC source is connected, and keep the receiver away from video and telemetry transmitters. Where "
        "the firmware has RC_PROTOCOLS, set it to the one protocol the receiver sends.",
        time_start_s=away[0][0],
        time_end_s=away[-1][1],
        message_types=["RCIN", "MODE"],
        samples={"jumps": len(away), "mode_changes_with_them": switched},
    )


def _stick_jumps(log: FlightLog) -> Finding | None:
    """Roll and pitch thrown to other values in one record again and again, and still before and after."""
    names = [f"C{int(log.params.get(p, n) or n)}" for p, n in (("RCMAP_ROLL", 1), ("RCMAP_PITCH", 2))]
    t, cols = log.series_many("RCIN", names)
    flying = log.flying_mask(t)
    if t.size < 4 or flying is None:
        return None
    ch = np.vstack(cols)
    step = np.abs(np.diff(ch, axis=1))
    moves = np.flatnonzero(step.max(axis=0) > STICK_STILL_US)  # from this record to the next
    # How long both stood still before, between and after the moves.
    held = t[np.r_[moves, t.size - 1]] - t[np.r_[0, moves + 1]] >= STICK_HELD_S
    commanded = _overridden_steps(log, t, names)[:, moves].any(axis=0)
    far = step[:, moves].min(axis=0) >= STICK_JUMP_US
    at = moves[
        far & ~commanded & held[:-1] & held[1:] & flying[moves] & (np.diff(t)[moves] <= STICK_JUMP_GAP_S)
    ]
    if at.size < STICK_JUMP_MIN:
        return None
    n = int(at[0])
    start, end = float(t[n + 1]), float(t[at[-1] + 1])
    return make_finding(
        RCInputCheck.id,
        Severity.CRITICAL,
        STICK_JUMP_TITLE,
        f"{at.size} times in flight, first at t={start:.1f}s and last at t={end:.1f}s, roll and pitch leapt together from one record to the "
        f"next (first: {names[0]} {ch[0, n]:.0f} -> {ch[0, n + 1]:.0f}, {names[1]} {ch[1, n]:.0f} -> {ch[1, n + 1]:.0f} us) and stood still "
        f"for {STICK_HELD_S:g} s or longer before and after. A hand moves a stick over several records. The autopilot flew these values as real commands.",
        recommendation="Do not fly before the RC input is clean. Move the roll and pitch stick slowly in the ground station and tap the "
        "transmitter: if both jump, look at the stick gimbal's connector and potentiometers. If they jump with the stick at rest, check the "
        "receiver, its wiring and its supply.",
        time_start_s=start,
        time_end_s=end,
        message_types=["RCIN"],
        samples={"jumps": int(at.size)},
    )


def _failsafe_told(
    log: FlightLog, away: list[tuple[float, float]], preset: np.ndarray, names: list[str]
) -> bool:
    """Whether the autopilot took the receiver's preset for a radio failsafe: throttle below the threshold, or its own ERR record."""
    throttle = f"C{int(log.params.get('RCMAP_THROTTLE', 3))}"
    switch, threshold = (log.params.get(k) for k in _failsafe_params(log))
    if switch and threshold and throttle in names and preset[names.index(throttle)] < threshold:
        return True
    return any(
        e.get("Subsys") == ERR_FAILSAFE_RADIO
        and e.get("ECode")
        and a <= float(e.get("timestamp", -1.0)) <= b + 2.0
        for e in log.get("ERR")
        for a, b in away
    )


def _preset_drops(log: FlightLog) -> Finding | None:
    """Sticks and switches that jump together to values of their own and stand still there: the receiver's failsafe preset."""
    names = [c for c in (f"C{n}" for n in range(1, 9)) if c in log.fields("RCIN")]
    t, cols = log.series_many("RCIN", names)
    if len(names) < FROZEN_CHANNELS or t.size < 3:
        return None
    ch = np.vstack(cols)
    jumped = (np.abs(np.diff(ch, axis=1)) > PRESET_JUMP_US) & ~_overridden_steps(log, t, names)
    flying = log.flying_mask(t)
    start = (jumped.sum(axis=0) >= JUMP_CHANNELS) & (jumped[4:].sum(axis=0) >= 2)
    start &= ch[:, 1:].min(axis=0) > 0  # no pulses is no preset
    if flying is not None:
        start &= flying[1:]
    away: list[tuple[float, float]] = []
    held, preset = False, ch[:, 0]
    jumps = np.flatnonzero(start).tolist()
    for n in jumps:
        if away and t[n + 1] <= away[-1][1]:
            continue
        if (np.abs(ch[4:, n + 1] - ch[4:, jumps[0]]) <= JUMP_BACK_US).all():
            continue  # the way back
        if away and (np.abs(ch[:, n + 1] - preset) > PRESET_STILL_US).any():
            continue
        moved = np.flatnonzero((np.abs(ch[:, n + 1 :] - ch[:, [n + 1]]) > PRESET_STILL_US).any(axis=0))
        if not moved.size:
            held = bool(away) and float(t[-1] - t[n + 1]) >= PRESET_HELD_S
            if held:
                away.append((float(t[n + 1]), float(t[-1])))
            break
        m = n + 1 + int(moved[0])
        if (np.abs(ch[4:, m] - ch[4:, n])[jumped[4:, n]] <= JUMP_BACK_US).all():
            preset = preset if away else ch[:, n + 1]
            away.append((float(t[n + 1]), float(t[m])))
    if len(away) < PRESET_MIN:
        return None
    modes = np.array([float(r["timestamp"]) for r in log.get("MODE") if "timestamp" in r])
    switched = sum(bool(((modes >= a - 0.1) & (modes <= a + 1.0)).any()) for a, _ in away)
    last, end = away[-1]
    i = int(np.searchsorted(t, last if held else away[0][0]))
    if _failsafe_told(log, away, ch[:, i], names):
        return None  # the preset does its job: the autopilot sees the loss
    shown = ", ".join(f"{names[c]} {ch[c, i - 1]:.0f} -> {ch[c, i]:.0f}" for c in range(len(names)))
    throttle = int(log.params.get("RCMAP_THROTTLE", 3))
    longest = max(b - a for a, b in away)
    return make_finding(
        RCInputCheck.id,
        Severity.CRITICAL if held else Severity.WARN,
        PRESET_TITLE,
        f"{len(away)} times in flight, first at t={away[0][0]:.1f}s, three or more RC channels, switches among them, jumped in one record and then no "
        f"channel moved any more, for up to {longest:.0f} s ({'last' if held else 'first'} time: {shown} us). No pilot moves several switches and the "
        "sticks within a tenth of a second and then holds them dead still: the receiver had lost the transmitter and sent the "
        "failsafe values stored in it. The autopilot flies those as the pilot's sticks and switches, and no radio failsafe starts."
        + (f" The flight mode changed with {switched} of them." if switched else "")
        + (
            f" From t={last:.1f}s the link did not come back: the vehicle flew on those values, throttle at "
            f"{ch[names.index(f'C{throttle}'), -1]:.0f} us, for the {end - last:.0f} s to the end of the recording."
            if held and f"C{throttle}" in names
            else ""
        ),
        recommendation="Set the receiver's failsafe to 'no pulses', or its throttle preset below FS_THR_VALUE with the radio failsafe on "
        f"({_failsafe_params(log)[0]}), so that the autopilot notices the loss and returns home. Test it on the ground, propellers removed, by switching the "
        "transmitter off, and find out why the link drops: range, antennas, the receiver's supply.",
        time_start_s=last if held else away[0][0],
        time_end_s=end,
        message_types=["RCIN", "MODE"],
        samples={"drops": len(away), "mode_changes_with_them": switched, "longest_s": round(longest, 1)},
    )


def _zero_sticks_flown(log: FlightLog) -> Finding | None:
    """Copter before 4.0: a mode that flies the sticks leaned hard left and forward while the roll and pitch channels read 0 us."""
    release = re.search(r"V(\d+)\.", log.meta.firmware_version or "")
    if log.meta.vehicle_kind != "copter" or release is None or int(release[1]) >= 4:
        return None  # from 4.0 on get_pilot_desired_lean_angles asks for no lean without a receiver
    roll, pitch = (int(log.params.get(k, d)) for k, d in (("RCMAP_ROLL", 1), ("RCMAP_PITCH", 2)))
    t, sticks = log.series_many("RCIN", [f"C{roll}", f"C{pitch}"])
    ta, (dr, dp) = log.series_many("ATT", ["DesRoll", "DesPitch"])
    flying = log.flying_mask(ta)
    if not t.size or not ta.size or flying is None or np.max(sticks) > 0:
        return None
    lean = np.hypot(dr, dp)
    pilot = flying & log.mode_mask(ta, STICK_THROTTLE_MODES)
    p = log.params  # RCn_REV before 3.5
    turned = [p.get(f"RC{n}_REVERSED") == 1 or p.get(f"RC{n}_REV") == -1 for n in (roll, pitch)]
    # Both sticks at their lower end, which a reversed channel reads as the upper one.
    full = np.minimum(dr if turned[0] else -dr, dp if turned[1] else -dp)
    runs = intervals_above(ta, np.where(pilot, full, 0.0), ZERO_LEAN_DEG, min_duration_s=ZERO_LEAN_S)
    if not runs:
        return None
    a, b = runs[0].start_s, runs[0].end_s
    flown = [r for r in log.get("MODE") if "timestamp" in r and float(r["timestamp"]) <= a][-1]
    mode = meta.mode_name(int(flown.get("ModeNum", flown.get("Mode", -1))), "copter")
    peak = float(lean[(ta >= a) & (ta <= b)].max())
    return make_finding(
        RCInputCheck.id,
        Severity.CRITICAL,
        f"{ZERO_TITLE} ({mode})",
        f"No RC receiver was heard in this log: every record has the roll and pitch channels at 0 us (RCIN). At t={a:.1f}s, in flight, {mode} "
        f"was flying the sticks all the same and asked for up to {peak:.0f} deg of lean for {b - a:.1f} s (ATT DesRoll, DesPitch): it took the zero "
        "for sticks pushed all the way, so the copter ran off sideways with nobody steering it.",
        recommendation="Do not switch a copter without an RC receiver to a mode that flies the sticks (Stabilize, AltHold, Loiter, PosHold): use "
        "GUIDED, AUTO, BRAKE, LAND or RTL. If a joystick flies it, see that the ground station sends the stick values before the switch.",
        time_start_s=a,
        time_end_s=b,
        message_types=["RCIN", "MODE", "ATT"],
        samples={"lean_demand_deg": round(peak, 1), "roll_pitch_us": 0.0},
    )


def _armed_with_throttle_up(log: FlightLog) -> Finding | None:
    """Copter: armed in Stabilize or Acro with the throttle stick well above zero."""
    ch = int(log.params.get("RCMAP_THROTTLE", 3))
    low, high = log.params.get(f"RC{ch}_MIN"), log.params.get(f"RC{ch}_MAX")
    t, cols = log.series_many("RCIN", list(_PRIMARY))
    if (
        log.meta.vehicle_kind != "copter"
        or not 1 <= ch <= 4
        or low is None
        or high is None
        or high <= low
        or not t.size
    ):
        return None
    stick = (cols[ch - 1] - low) / (high - low)
    if log.params.get(f"RC{ch}_REVERSED") or log.params.get(f"RC{ch}_REV") == -1:  # REV before 3.5
        stick = 1 - stick
    armed_at = [float(e["timestamp"]) for e in log.get("EV") if e.get("Id") == EV_ARMED and "timestamp" in e]
    manual = log.mode_mask(t, MANUAL_THROTTLE_MODES)
    found: list[tuple[float, float, float]] = []
    for a in armed_at:
        first = (t >= a) & (t <= a + ARM_UP_S)
        if not first.any() or not manual[first].all() or cols[ch - 1][first].min() <= NO_SIGNAL_US - 100:
            continue
        if np.min(stick[first]) >= ARM_UP_STICK:
            found.append((a, float(np.min(stick[first])), float(cols[ch - 1][first][0])))
    if not found:
        return None
    a, up, pwm = found[0]
    still = t[-1] - t[0] >= STILL_LOG_S and bool(np.ptp(np.vstack(cols), axis=1).max() <= STILL_US)
    end = next((e for s, e in log.armed_intervals() if s - 0.5 <= found[-1][0] <= e), found[-1][0])
    times = "" if len(found) == 1 else f", {len(found)} times in this log (last at t={found[-1][0]:.1f}s)"
    return make_finding(
        RCInputCheck.id,
        Severity.CRITICAL if still else Severity.WARN,
        ARM_UP_TITLE + (", on RC channels that never move" if still else ""),
        f"At t={a:.1f}s{times} the copter was armed in Stabilize or Acro while the throttle channel read {pwm:.0f} us, {up:.0%} of its travel. In those "
        "modes the stick drives the motors directly, so they run up to that throttle as soon as they have spun up."
        + (
            f" Roll, pitch, throttle and yaw (C1-C4) never moved by more than {STILL_US:.0f} us in the whole log: the autopilot was not getting the pilot's "
            "sticks, but fixed values from a receiver that is not bound, not mapped to the sticks or in its failsafe."
            if still
            else ""
        )
        + " The firmware refuses to arm like this ('Throttle too high') unless the RC arming check is off or the arming was forced.",
        recommendation=(
            "Bind the transmitter and check in the ground station's radio calibration that every stick moves its own bar and that the "
            "throttle reads its lowest value with the stick down. "
            if still
            else "Pull the throttle stick all the way down before arming. "
        )
        + "Turn the arming checks back on: they stop exactly this.",
        time_start_s=a,
        time_end_s=end,
        message_types=["EV", "MODE", "RCIN"],
        samples={"throttle_us": pwm, "throttle_share": round(up, 2), "armings": len(found)},
    )


def _glitches(
    log: FlightLog, times: np.ndarray, stack: np.ndarray, armed: np.ndarray | None
) -> Finding | None:
    """Several stick channels that fall to the same impossible value for a moment, more than once."""
    stack = stack[stack.max(axis=1) > GLITCH_US]  # a channel that never carried a signal has no glitches
    if stack.shape[0] < 2:
        return None
    low = np.where(stack < GLITCH_US, stack, np.nan)
    count = np.sum(np.isfinite(low), axis=0)
    bad = (count >= 2) & (np.nanmax(np.nan_to_num(low, nan=0.0), axis=0) == np.min(stack, axis=0))
    if armed is not None:
        bad &= armed
    windows = intervals_above(times, bad.astype(float), 0.5)
    if len(windows) < GLITCH_MIN:
        return None
    value = float(np.min(stack[:, bad]))
    enable, threshold = _failsafe_params(log)
    return make_finding(
        RCInputCheck.id,
        Severity.WARN,
        "RC glitches: several sticks fell to one value",
        f"{len(windows)} times in flight, first at t={windows[0].start_s:.1f}s, two or more of roll, pitch, throttle and "
        f"yaw fell together to {value:.0f} us, below any stick position, and came back. The receiver or its wiring "
        "produced that value and the autopilot took it as full stick deflection; in a mission a yaw stick that moves "
        "takes the heading over from the autopilot.",
        recommendation="Check the receiver, its supply and its signal wire, and keep it away from video and telemetry "
        f"transmitters. Turn the radio failsafe on ({enable}) with {threshold} above this value.",
        time_start_s=windows[0].start_s,
        time_end_s=windows[-1].end_s,
        message_types=["RCIN"],
        samples={"glitches": len(windows), "glitch_us": value},
    )


def _short_stick(log: FlightLog) -> Finding | None:
    """A stick that again and again stops at one same value well inside its calibrated travel: rates cut in the transmitter."""
    told: list[str] = []
    samples: dict[str, float] = {}
    for stick, default in (("ROLL", 1), ("PITCH", 2), ("YAW", 4)):
        n = int(log.params.get(f"RCMAP_{stick}", default))
        ends = [log.params.get(f"RC{n}_{e}") for e in ("MIN", "TRIM", "MAX")]
        t, pwm = log.series("RCIN", f"C{n}")
        flying = log.flying_mask(t)
        pwm = pwm[flying] if flying is not None else pwm
        if None in ends or not pwm.size:
            continue
        low, trim, high = (float(e) for e in ends if e is not None)
        if min(trim - low, high - trim) < SHORT_STICK_SIDE_US:
            continue
        shares = ((trim - pwm) / (trim - low), (pwm - trim) / (high - trim))
        if max(s.max() for s in shares) >= SHORT_STICK_SHARE:
            continue
        for share, side in zip(shares, (trim - low, high - trim), strict=True):
            stop = float(share.max())
            at_stop, near = share >= stop - 3.0 / side, share >= stop - 25.0 / side
            visits = int(np.count_nonzero(np.diff(at_stop.astype(int), prepend=0) == 1))
            if (
                stop > SHORT_STICK_MOVED
                and visits >= SHORT_STICK_VISITS
                and at_stop.sum() >= max(SHORT_STICK_SAMPLES, 0.75 * near.sum())
            ):
                end = trim + stop * side * (-1.0 if share is shares[0] else 1.0)
                told.append(
                    f"{stick.lower()} (RC{n}) stopped {visits} times at {end:.0f} us, {stop * 100:.0f}% of the way from RC{n}_TRIM to "
                    f"RC{n}_{'MIN' if share is shares[0] else 'MAX'}"
                )
                samples[f"{stick.lower()}_share"] = round(stop, 2)
                break
    if not told:
        return None
    limit = _roll_limit(log)[1] if log.meta.vehicle_kind == "plane" else 0.0
    bank = (
        f" In FBWA it asks for at most {samples['roll_share'] * limit:.0f} of the {limit:.0f} degrees of bank the settings allow, "
        "so the turns are wide."
        if limit and "roll_share" in samples
        else ""
    )
    return make_finding(
        RCInputCheck.id,
        Severity.INFO,
        SHORT_STICK_TITLE,
        f"In flight {'; '.join(told)}. A stick held at its end gives such a repeated value, so the transmitter sends less than the "
        f"travel the autopilot was calibrated with, as dual rates or a changed end point do. The autopilot answers the same share.{bank}",
        recommendation="If the vehicle answers the sticks too weakly, switch the dual rates off in the transmitter, or set the end points back, "
        "and look at the radio calibration page: each stick must reach RCx_MIN and RCx_MAX. Ignore this if you cut the rates on purpose.",
        message_types=["RCIN", "PARM"],
        samples=samples,
    )


def _idle_in_air_finding(log: FlightLog) -> Finding | None:
    """Copter: a throttle stick at zero in Stabilize or Acro stops the motors in the air, and a switch out of them does not help."""
    from .thrust_loss import highest_motor

    ch = int(log.params.get("RCMAP_THROTTLE", 3))
    low, high = log.params.get(f"RC{ch}_MIN"), log.params.get(f"RC{ch}_MAX")
    tb, alt = log.series("BARO", "Alt", 0 if 0 in log.instances("BARO") else None)
    if low is None or high is None or tb.size < 2:
        return None
    t, stick = log.series("RCIN", f"C{ch}")
    to, highest, idle = highest_motor(log)
    if t.size < 2 or to.size < 2:
        return None
    dz = log.params.get(f"RC{ch}_DZ", THROTTLE_DZ_DEFAULT)
    down = stick >= high - dz if log.params.get(f"RC{ch}_REVERSED") else stick <= low + dz
    at_idle = highest <= idle
    modes = sorted(
        (float(m["timestamp"]), int(m.get("ModeNum", m.get("Mode", -1))))
        for m in log.get("MODE")
        if "timestamp" in m
    )
    zero: list[tuple[float, float]] = []
    for t0, held in runs_above(t, (down & log.mode_mask(t, MANUAL_THROTTLE_MODES)).astype(float), 0.5):
        # A short push at the stick between two of them does not bring the attitude back (25640_0).
        if zero and t0 - zero[-1][1] <= ZERO_JOIN_S:
            zero[-1] = (zero[-1][0], t0 + held)
        else:
            zero.append((t0, t0 + held))
    idles = intervals_above(to, at_idle.astype(float), 0.5, IDLE_S)
    for t0, t1 in zero:
        flying = log.flying_mask(np.array([t0]))
        run = next((iv for iv in idles if t0 <= iv.start_s <= t1 + 1.0), None)
        if t1 - t0 < THROTTLE_ZERO_S or run is None or flying is None or not flying[0]:
            continue
        a = run.start_s
        since, until = next(((s, e) for s, e in log.armed_intervals() if s <= a <= e), (a, a))
        b = min(run.end_s, until)
        at_a, soon, at_b = np.interp([a, min(b, a + IDLE_FALL_WITHIN_S), b], tb, alt)
        rose = log.climb(since, b)
        if at_a - soon < IDLE_FALL_M or (rose is not None and rose < IDLE_FALL_M):
            continue
        ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
        i = np.searchsorted(ta, a)
        if i < ta.size and np.cos(np.radians(roll[i])) * np.cos(np.radians(pitch[i])) < INVERTED_COS:
            continue  # it had turned over before its motors stopped, and may lie on the ground already (31874_0)
        fell = float(at_a - at_b)
        name = "Stabilize" if [m for at, m in modes if at <= t0 + 0.1][-1] == 0 else "Acro"
        left, to_mode = next(
            ((at, m) for at, m in modes if t0 < at <= a + 1.0 and m not in MANUAL_THROTTLE_MODES), (0.0, -1)
        )
        entered = max(at for at, _ in modes if at <= t0 + 0.1)
        begun = (
            f"was switched to {name} with the throttle stick at its lowest position"
            if t0 - entered <= 0.2
            else f"was in {name} and the throttle stick went to its lowest position"
        )
        why = (
            f" In {name} that stops the thrust, and {left - t0:.1f} s later it was switched to {meta.mode_name(to_mode, 'copter')}. "
            f"A throttle at zero in {name} tells the firmware that the flight is over (it clears auto_armed after 0.4 s), and until "
            "the stick is raised no other mode drives the motors."
            if left
            else f" In {name} that stops the thrust: the firmware lets the motors go to ground idle and no longer holds the attitude."
        )
        off = lean_error_before(log, t0)
        lost = off >= LOST_LEAN_DEG  # the pilot gave up a craft that was already going over (42625_0)
        flew_on = flown_after(log, b)
        above, there = np.interp([b + 1.0, b + CAUGHT_LOW_S], tb, alt)
        # A craft on the ground no longer sinks either, so it has to be above the lowest the log shows.
        held = there - alt.min() >= CAUGHT_ABOVE_M and above - there <= CAUGHT_SINK_MS * (CAUGHT_LOW_S - 1.0)
        caught = flew_on >= CAUGHT_S or (flew_on >= CAUGHT_LOW_S and held)
        return make_finding(
            RCInputCheck.id,
            Severity.WARN if lost or caught else Severity.CRITICAL,
            f"{IDLE_IN_AIR_TITLE}: throttle at zero in {name}"
            + (f", then {meta.mode_name(to_mode, 'copter')}" if left else ""),
            f"At t={t0:.1f}s the copter {begun}.{why} So "
            f"from t={a:.1f}s every motor stayed at ground idle ({float(np.max(highest[(to >= a) & (to <= b)])):.0f} us or less) "
            f"for {b - a:.1f} s and the copter fell {fell:.0f} m."
            + (
                f" Its lean was already {off:.0f} deg off the target shortly before the stick went down: control was lost "
                "first, so look for the cause in what came before."
                if lost
                else ""
            )
            + (f" The motors came back and it flew on for {flew_on:.0f} s." if caught else ""),
            recommendation="In Stabilize and Acro keep the throttle stick near hover while the copter is in the air, also before "
            "switching to them; to come down, lower it a little. If the motors ever stop like this, raise the throttle above its "
            "lowest position: the firmware drives them again at once.",
            time_start_s=t0,
            time_end_s=b,
            message_types=["MODE", "RCIN", "RCOU", "BARO"],
            samples={"idle_s": round(b - a, 1), "fell_m": round(fell, 1)},
        )
    return None
