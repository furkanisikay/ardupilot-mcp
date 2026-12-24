# SPDX-License-Identifier: AGPL-3.0-only
"""Sensor calibration check.

Inspects *parameters* (not time-series) to judge whether the magnetometers and
accelerometer were calibrated sensibly. This is a configuration/setup check, so
it always runs (``requires`` is empty) and guards each param family internally,
returning ``[]`` when none of the relevant params are present.

Compass offsets
---------------
For each compass instance the hard-iron offset vector COMPASS_OFS{n}_X/Y/Z is the
correction the calibration solved for. Its magnitude ``sqrt(x^2+y^2+z^2)`` (in
milligauss) is a direct quality signal:

* A well-sited, well-calibrated compass lands at roughly < 300 mGauss. Magnitudes
  above the limit the firmware arms with (COMPASS_OFFS_MAX) mean either a poor
  calibration or strong onboard magnetic interference (power wiring / ferrous
  structure near the mag), flagged WARN. Those between :data:`LARGE_OFFSET_MGAUSS`
  (600, the limit of old firmware) and that limit are a note.
* A compass whose three offsets are *all exactly 0.0* was never calibrated. We
  only flag that for the **primary** compass (instance 1) and only when its
  device is actually present (``COMPASS_DEV_ID != 0``): secondary internal mags
  are routinely carried with default (zero) offsets and ``COMPASS_USE{n} == 1``
  by firmware default, so flagging them produces constant false positives.

A compass instance ``n`` is only considered when at least one of its OFS params
is present in the log and neither ``COMPASS_USE{n}`` nor ``COMPASS_ENABLE`` is 0.

Radio stick centres (Copter, heli, plane)
-----------------------------------------
A stick the pilot is not touching rests at its centre. ArduPilot reads no input while the stick
is within RCn_TRIM +/- RCn_DZ (``RC_Channel::pwm_to_angle_dz_trim``); outside it, the stick
commands roll, pitch or yaw. A centre outside that band (a radio calibrated with its trims
elsewhere, or trims moved on the transmitter later) is a constant input: Loiter drifts, the
nose turns away during Auto legs. Flagged WARN, see :data:`STICK_REST_SHARE`. A plane's pilot holds the
stick more, so there only a rest worth :data:`PLANE_REST_INPUT` of the full input counts. In the modes a plane steers by itself
the stick has nothing to do, so there its median counts, wherever it stood (WARN too, with STICK_MIXING on).

Accelerometer (INFO only)
-------------------------
If INS_ACCSCAL_X/Y/Z are all exactly 1.0 and INS_ACCOFFS_X/Y/Z are all exactly
0.0, the accelerometer is sitting at factory defaults — it was never calibrated.
Informational, because the vehicle can still fly; just worth noting.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np

from ..flight_log import FlightLog
from ..model import Finding, Severity
from .attitude import (
    GRAVITY_MSS,
    PLANE_NO_TARGET_MODES,
    TAILSITTER_FRAME_CLASS,
    _aloft,
    _held,
    _plane_speed,
    vtol_motors_on,
)
from .base import Check, register_check
from .param_audit import HAND_MODES
from .util import intervals_above, make_finding, no_compass_found, wrap_180

# Hard-iron offset magnitude (mGauss) above which calibration is "large": poor
# calibration or strong onboard magnetic interference. A healthy compass is < ~300.
LARGE_OFFSET_MGAUSS = 600.0
# The firmware refuses to arm above COMPASS_OFFS_MAX (AP_Arming, "Compass offsets too high"): a fixed 600 up to 3.4, a parameter
# since 3.5 with the default 850, then 1250 (3.6) and 1800 (4.0 on), as newer sensors sit further from zero. Offsets between
# LARGE_OFFSET_MGAUSS and that limit are a note. A limit raised above the default is not followed.
# https://github.com/ArduPilot/ardupilot/blob/Copter-4.6.3/libraries/AP_Compass/AP_Compass.cpp
DEFAULT_OFFS_MAX_MGAUSS = 1800.0

# Accelerometer factory-default sentinels: scale exactly 1.0, offset exactly 0.0.
ACC_DEFAULT_SCALE = 1.0
ACC_DEFAULT_OFFSET = 0.0
# The full accelerometer calibration refuses an offset over this on any axis
# (AccelCalibrator::accept_result); the simple one keeps whatever is missing to 1 g downwards for the set AHRS_ORIENTATION
# (AP_InertialSensor::simple_accel_cal), so a board that lies turned by an angle leaves 2 x sin(angle / 2) g. Of the 2884
# accelerometers of 995 forum logs three are over it: 83493_0, whose orientation was wrong, and 102986_0 and 103657_1, whose owner had switched
# that sensor off (INS_USE 0). The next has 3.0 m/s/s.
ACC_OFFSETS = {
    1: "INS_ACCOFFS_",
    2: "INS_ACC2OFFS_",
    3: "INS_ACC3OFFS_",
    4: "INS4_ACCOFFS_",
    5: "INS5_ACCOFFS_",
}
UPSIDE_DOWN_DEG = 135.0  # from here on two of the three axes point nearer to the opposite way
ACC_USE = {1: "INS_USE", 2: "INS_USE2", 3: "INS_USE3", 4: "INS4_USE", 5: "INS5_USE"}

# Copter's default RCn_DZ for the roll, pitch and yaw channels (Copter::default_dead_zones,
# ArduCopter/radio.cpp, Copter-4.6.3); a helicopter's yaw default is 15.
STICK_DZ_DEFAULT = {"roll": 20, "pitch": 20, "yaw": 20}
HELI_YAW_DZ_DEFAULT = 15
PLANE_DZ_DEFAULT = 30  # Plane::set_control_channels (ArduPlane/radio.cpp, Plane-4.6.2)
# Design choice: the stick is "at rest" within this many microseconds of its most common armed
# value (receiver jitter); a rest more than STICK_REST_MAX_OFFSET_US from the trim is a held
# deflection, not a centre.
STICK_REST_JITTER_US = 5
STICK_REST_MAX_OFFSET_US = 150
# Design choice: the stick rested outside TRIM +/- DZ for at least this share of the armed time.
# On the 84 benchmark and pool logs every non-zero share is a rest off its trim: the four logs
# labelled with a trim/centre mismatch (143210_0, 145232_0, 145429_0, 145429_1) score 0.046-0.86
# on the labelled channel (143210_0's roll stick is the lowest), forum log 143010_0 0.53; every
# other log 0.
STICK_REST_SHARE = 0.02
# AutoTune holds its tests while roll, pitch or yaw input or the climb rate asked for is not zero and announces it every second as
# "AUTOTUNE: pilot overrides active" (AC_AutoTune::run, libraries/AC_AutoTune/AC_AutoTune.cpp, Copter-4.0.7). Design choice: the
# resting stick is named when OVERRIDE_MIN or more were sent and it stood outside its band at OVERRIDE_SHARE of them.
AUTOTUNE_OVERRIDE_MSG, OVERRIDE_MIN, OVERRIDE_SHARE = "pilot overrid", 3, 0.8
# A plane is flown on its trims and its pilot holds the stick more, so there the rest has to command PLANE_REST_INPUT of the full
# input beyond the deadzone. Design choice: of the forum planes only 70227_0, whose trims were the fault, does (0.19 and 0.13);
# the next one rests at 0.09 of it.
PLANE_REST_INPUT = 0.10
# A trim within the deadzone of RCn_MIN or RCn_MAX leaves the stick travel on one side only (RC_Channel::pwm_to_angle_dz_trim),
# so a released stick commands about half of the full lean. The arming check only refuses a trim beyond them (AP_Arming.cpp,
# rc_in_calibration_check). Of the forum logs two copters have it, 116994_0 and 122589_0, and one plane, 119353_0.
TRIM_AT_END_TITLE = "Stick centre set at the end of its travel"
BOARD_WRONG_TITLE = "Board orientation wrong"
# Plane attitude against GPS motion. In a coordinated turn a plane banks into the turn, so the
# sign of ATT.Roll matches the sign of the GPS course's rate of change; and its pitch follows the
# flight path angle atan(-GPS.VZ / GPS.Spd). An attitude estimate that contradicts both, all
# flight, comes from a board whose AHRS_ORIENTATION does not match how it is mounted. Design
# choices: GPS 3D fix, ground speed above ORIENT_MIN_SPEED_MS, bank beyond ORIENT_MIN_BANK_DEG,
# course turning faster than ORIENT_MIN_TURN_DPS; at least ORIENT_MIN_SAMPLES such samples, of
# which ORIENT_WRONG_SHARE bank against the turn, and a negative pitch/flight-path correlation.
# Benchmark and 4 forum pools (29 plane logs): forum 33501 (an expert named the orientation)
# banks against the turn in 1596 of 1596 samples, correlation -0.90; of the 12 other logs with
# 100 samples or more, the highest share is 0.64 (correlation +0.72), the rest 0.10 or less.
MIRRORED_TITLE = "Attitude estimate mirrored against the GPS motion"
ORIENT_MIN_SPEED_MS = 12.0
ORIENT_MIN_BANK_DEG = 20.0
ORIENT_MIN_TURN_DPS = 5.0
ORIENT_MIN_SAMPLES = 100
ORIENT_WRONG_SHARE = 0.8  # the geometric middle of 0.64 and 1.0
# Compass::consistent (AP_Compass.h AP_COMPASS_MAX_XY_ANG_DIFF): the firmware refuses to arm when two
# compasses in use point more than this apart in the horizontal plane.
COMPASS_MAX_ANGLE_DEG = 60.0
# Design choice: disarmed, before the last takeoff, the angle must hold within this for 90% of at least
# COMPASS_PAIR_SAMPLES samples (a wrong orientation is constant; interference and moving the craft are not).
COMPASS_PAIR_SPREAD_DEG = 10.0
COMPASS_PAIR_SAMPLES = 20
# Design choice: as the craft tilts in flight, the vertical field of a compass mounted as configured stays
# constant. The compass whose vertical field varies COMPASS_TURN_GAIN times less once turned by a multiple
# of 45 deg, the turn that also closes the angle to the other compass, is the one set wrong.
COMPASS_TURN_GAIN = 2.0
# Plane rudder direction: positive AETR.Rudd turns the nose right. Over RUDDER_MIN_FLIGHT_S of flight above
# RUDDER_MIN_SPEED_MS, the yaw acceleration RUDDER_LAG_S after a change in rudder demand correlates with
# it at RUDDER_AGAINST or less, and still opposes it once the roll and pitch demands (adverse yaw) and the
# yaw rate being damped are accounted for (standardised RUDDER_AGAINST_ALONE or less). Design choices on
# the forum planes with enough flight: 107732_0 -0.31 and -0.14, every other rudder -0.08 or above.
RUDDER_MIN_FLIGHT_S = 60.0
RUDDER_MIN_SPEED_MS = 8.0
RUDDER_LAG_S = 0.05
RUDDER_AGAINST = -0.2
RUDDER_AGAINST_ALONE = -0.1
# Share of the rudder demand that must not follow from the roll and pitch demands and the yaw rate. With
# YAW2SRV_DAMP 0 the rudder is KFF_RDDRMIX times the aileron and has none (4 forum planes: 0.00); the next has 0.04.
RUDDER_OWN_SHARE = 0.1
RUDDER_FUNCTIONS = {21, 79, 80}  # SRV_Channel: rudder, V-tail left and right
RUDDER_REVERSED_TITLE = "Rudder works backwards"
# A helicopter that climbs on less collective than it stood on the ground with has it reversed. Only flight by hand tells:
# in Stabilize and Acro CTUN.ThO is what the swashplate gets, while in every other mode it is what the height controller
# asks for before the landing floor holds it up (Copter::should_use_landing_swash, AP_MotorsHeli_Single::move_actuators).
# Design choice: the median output since arming within half a metre of the ground, so that pulling the collective up for the
# lift-off does not count as rest, against the median while it climbed at 1 m/s or more above 2 m for at least 5 s, 0.1 of
# the range apart (94127_0: 0.59 and 0.37, the only one of 62 forum logs of helicopters).
COLLECTIVE_REVERSED_TITLE = "Collective works backwards"
# A helicopter that hovers off its commanded lean angle. Below "dynamic flight" the rate integrator leaks down to ATC_RAT_xxx_ILMI
# (AC_HELI_PID::update_leaky_i), so what a swashplate out of level, the centre of gravity or a wrong trim needs beyond it stays as
# an angle error, and the helicopter drifts (hover trim and "Setting IMAX and ILMI":
# https://ardupilot.org/copter/docs/traditional-helicopter-tuning-other-topics.html). Design choice: the median of target less
# actual angle over HOVER_OFFSET_S of hover is HOVER_OFFSET_DEG or more, and four fifths of the samples lie on that side. Of 18
# forum helicopters with such a hover five have it (4.3 to 14 deg), four with ILMI at 0 and one at 0.05; the next is at 3.1 deg.
# With the I gain and ILMI both 0 there is no integrator to leak, so the whole flight counts (81252_0: 6 deg of roll).
HOVER_OFFSET_DEG, HOVER_OFFSET_S, HOVER_OFFSET_SIDE = 4.0, 20.0, 0.8
HOVER_OFFSET_HEIGHT_M, HOVER_OFFSET_SPEED_MS = 0.7, 2.0
ILMI_LARGEST = 0.1  # the same page: "recommended that this value is no larger than 0.1"
COLLECTIVE_GROUND_M, COLLECTIVE_ALOFT_M = 0.5, 2.0
COLLECTIVE_CLIMB_S, COLLECTIVE_CLIMB_MS, COLLECTIVE_MIN_S, COLLECTIVE_DROP = 1.0, 1.0, 5.0, 0.1
# Plane aileron and elevator direction. A stabilised plane with either reversed is lost within seconds. It takes
# both that loss (SURFACE_ERR_DEG off the demand, turning away against SURFACE_OUT of full travel) and, in the flight
# above SURFACE_MIN_SPEED_MS before the surface went there, an effect that points the wrong way: the angular
# acceleration per surface output, fitted with the damping by the rate itself. The loss is left out because the
# surface follows the rate there, and a stalled wing would look reversed. Design choice: SURFACE_AGAINST_T standard
# errors below zero, over at least SURFACE_MIN_SAMPLES of 50 ms. Forum log 34453_0 (elevator reversed) has -2.8; the
# other 10 fixed-wing logs with such a loss have +0.4 to +57. A QuadPlane is not judged: its motors act on the same demand.
SURFACE_ERR_DEG, SURFACE_OUT, SURFACE_MIN_SPEED_MS = 25.0, 0.66, 5.0
SURFACE_AGAINST_T, SURFACE_MIN_SAMPLES = -2.0, 100
SURFACE_TITLES = {"roll": "Ailerons work backwards", "pitch": "Elevator works backwards"}
# A nose that rises faster and faster against the elevator, with a QuadPlane's lift motors off. Design choice: the
# elevator at NOSE_OUT of full down travel or more, the nose rising at NOSE_MIN_DPS or more within NOSE_BANK_DEG of
# bank, for NOSE_S, and NOSE_GAIN_DPS faster at the end. Forum logs 31535_1 (reversed elevons, +28 deg/s in 0.6 s) and
# 65883_0 (wrong centre of gravity, 38 to 122 deg/s) pass; none of the other 51 QuadPlanes holds the pattern for NOSE_S
# at all, whatever the gain.
NOSE_RISES_TITLE = "Nose rises against full down elevator"
NOSE_OUT, NOSE_MIN_DPS, NOSE_BANK_DEG, NOSE_S, NOSE_GAIN_DPS, NOSE_STEP_S = 0.5, 15.0, 60.0, 0.5, 20.0, 0.05
# A trimmed plane flies level with its elevator near the middle. Design choice: a wing-borne plane (no lift motor running) within
# ELEV_LEVEL_DEG of level and of its pitch demand for ELEV_MIN_S needs a median elevator past ELEV_OFFSET of full travel, with
# half of the samples within ELEV_SPREAD. Of 45 forum planes 135787_0 (V-tail set 8 deg low) holds 0.60; the next steady
# one is under 0.35 with glides left out, and the limit is the geometric middle.
ELEV_LEVEL_DEG, ELEV_MIN_S, ELEV_OFFSET, ELEV_SPREAD, ELEV_MIN_SPEED_MS = 10.0, 30.0, 0.45, 0.1, 8.0
ELEV_CLIMB_MS = 1.0
ELEV_FULL = 4500.0  # AETR.Elev in centidegrees, held to +/- 4500 (AP_PitchController.cpp)
# The airspeed sensor against GPS: with turns to every side the wind drops out as a constant. Design choice: a factor SCALE_OFF or
# more off 1 (an ARSPD_RATIO a quarter off), over SCALE_MIN_S on the wing with SCALE_SIDES of the 12 sides of 30 deg, and at most
# SCALE_SPREAD_MS left over. Of 25 forum planes with that much flight five have it: 101680_0, 120562_0 and 139620_0 (airspeed
# named as the fault), 82892_0 and 107732_0 (lost to something else, their sensors 15% low); the next ones are 10% off.
# A ratio is one number for the whole flight: when the factors of its first and second half differ by this much, the sensor or its
# tube changed in the air. Design choice, the geometric middle of the gap: 12 of the 13 forum planes whose sensor reads off are at
# 1.00-1.06, and 63860_0, whose reading sank from 10 to 1.5 m/s in a steady cruise and came back, at 1.15.
SCALE_CHANGED = 1.10
RATIO_NORMAL = 1.5, 3.0  # where ARSPD_RATIO normally lands after a calibration (Plane wiki)
SCALE_OFF, SCALE_MIN_S, SCALE_SIDES, SCALE_SPREAD_MS, SCALE_MIN_AIR_MS = 0.12, 180.0, 10, 2.5, 4.0
# AP_Baro::get_EAS2TAS (ArduPlane-3.9.11), for logs without CTUN.E2T: the density from the pressure and the ground temperature less the ISA
# lapse. A sensor that warms itself is held to 35 deg C (INTERNAL_TEMPERATURE_CLAMP). Under BARO_MIN_PA it is no pressure in Pa.
SSL_AIR_DENSITY, ISA_GAS_CONSTANT, ISA_LAPSE_K_M = 1.225, 287.26, 0.0065
BARO_TEMP_MAX_C, BARO_MIN_PA = 35.0, 20000.0
# The same for the roll, on any plane fast enough to fly. Design choice: the ailerons go from less than ROLL_AIL_FROM of
# their travel to ROLL_AIL_TO against the roll without a break, and the roll rate is then ROLL_GAIN_DPS higher and within
# 10% of its highest, past ROLL_BANK_DEG of bank and still going over. Ailerons that work slow a roll down, whatever started it (a gust, 108252_0: 92 to 37 deg/s).
ROLLS_AGAINST_TITLE = "Rolls away against its ailerons"
ROLL_AIL_FROM, ROLL_AIL_TO, ROLL_MIN_S, ROLL_GAIN_DPS, ROLL_PEAK_SHARE = 0.4, 0.75, 0.5, 20.0, 0.9
ROLL_BANK_DEG = 45.0
# The travel is counted after the speed scaler (AETR.SS = SCALING_SPEED / airspeed, calc_speed_scaler in ArduPlane/Attitude.cpp): the
# force on a surface grows with the square of the speed, so at twice the scaling speed half the travel does more than all of it
# there. The scaler sets the gains, not a limit: the output may reach 4500 at any speed (AP_RollController.cpp). 122950_0 rolled
# over at 37 m/s against 30% at a scaler of 0.39. Down to 0.1 a scaler is read as one.
ROLL_SCALER_MIN = 0.1
# The mirror of the rising nose, for any plane: the elevator is held up and the nose goes down all the same. That is also what
# a stall looks like, so the speed has to rule one out: AIRSPEED_MIN times DIVE_SPEED, where the wing carries more than twice the
# plane's weight, as much as a level turn at 60 deg of bank asks of it. Design choice: DIVE_OUT of the travel, the nose falling at DIVE_MIN_DPS or more for DIVE_S and by DIVE_DEG in all,
# on a demand that is not lower. Of 250 forum planes 120353_0 (its elevator no longer moved the plane), 91481_0 and 103447_1 (a loose
# elevator servo plug) have it, at 3.4, 3.7 and 1.6 times AIRSPEED_MIN; the next ones are at 1.2 times or less, and those stalled.
NOSE_FALLS_TITLE = "Nose falls against full up elevator"
DIVE_OUT, DIVE_MIN_DPS, DIVE_S, DIVE_DEG, DIVE_SPEED = 0.5, 5.0, 1.0, 15.0, 1.5
# AIRSPEED_MIN still at the firmware's value (AIRSPEED_FBW_MIN 9, ArduPlane/config.h) says nothing about this plane's stall. Design choice: past
# FACTORY_SPEED times it no wing is still stalled in level flight.
AIRSPEED_MIN_FACTORY, FACTORY_SPEED = 9.0, 3.0
# Design choice: ailerons that bring the roll back to its target within ROLL_BACK_S, for a second, work; what turned the plane
# (a wake, a gust) was only stronger for a moment.
ROLL_BACK_S, ROLL_BACK_DEG = 4.0, 10.0
# Design choice: nor does a plane whose ailerons work backwards fly on level for this long.
ROLL_FLOWN_S = 10.0
# Ailerons that are held over and turn nothing, or are overpowered from the start, so that no roll rate grows with them. Design choice:
# ROLL_AIL_TO of the travel or more (after the speed scaler) toward a bank UNANSWERED_ERR_DEG or more away for UNANSWERED_S, while the
# bank moves toward it at UNANSWERED_DPS or less on average; or a roll of UNANSWERED_OVER_DEG against them in one go.
# Ailerons that work turn a plane at tens of deg/s there. A stalled wing does not answer them either: DIVE_SPEED rules it out as long as the
# lift (IMU.AccZ in g) is less than the wing can give at that speed, (V / AIRSPEED_MIN)^2. Of 250 forum planes 15 have it.
UNANSWERED_TITLE = "Roll does not answer the ailerons"
UNANSWERED_ERR_DEG, UNANSWERED_S, UNANSWERED_DPS = 20.0, 2.0, 5.0
UNANSWERED_OVER_DEG, UNANSWERED_OVER_S, UNANSWERED_OUT = 90.0, 1.0, 0.4
_STICKS = (("roll", "RCMAP_ROLL", 1), ("pitch", "RCMAP_PITCH", 2), ("yaw", "RCMAP_YAW", 4))

BACKWARDS_TITLE = "reads the field backwards"
# The three compass instances and the param suffix that distinguishes them.
# (instance number, OFS prefix, USE param, DEV_ID param)
_COMPASS_INSTANCES = (
    (1, "COMPASS_OFS_", "COMPASS_USE", "COMPASS_DEV_ID"),
    (2, "COMPASS_OFS2_", "COMPASS_USE2", "COMPASS_DEV_ID2"),
    (3, "COMPASS_OFS3_", "COMPASS_USE3", "COMPASS_DEV_ID3"),
)


@register_check
class CalibrationCheck(Check):
    id = "calibration"
    title = "Sensor calibration"
    category = "calibration"
    requires: set[str] = set()  # always runs; reads params, guarded internally
    description = (
        "Compass offset magnitudes and accelerometer calibration from parameters (missing, or hiding a wrong board orientation); radio stick centres; a plane "
        "attitude mirrored against the GPS motion (board orientation) or a rudder that yaws it backwards; "
        "compasses that point different ways (compass orientation); a plane that does not answer its ailerons or elevator."
    )

    def run(self, log: FlightLog) -> list[Finding]:
        findings: list[Finding] = []
        findings.extend(self._compass_findings(log))
        findings.extend(self._accel_findings(log))
        for extra in (
            _stick_rest_finding(log),
            _trim_at_end_finding(log),
            _plane_orientation_finding(log),
            _compass_orientation_finding(log),
            _rudder_reversed_finding(log),
            _surface_reversed_finding(log, "roll"),
            _surface_reversed_finding(log, "pitch"),
            _nose_rises_finding(log),
            _nose_falls_finding(log),
            _rolls_against_finding(log),
            _collective_reversed_finding(log),
            _hover_offset_finding(log),
            _airspeed_scale_finding(log),
            _elevator_offset_finding(log),
        ):
            if extra is not None:
                findings.append(extra)
        if any(
            f.title == SURFACE_TITLES["roll"] for f in findings
        ):  # measured over the whole flight, so it says more
            findings = [f for f in findings if f.title != ROLLS_AGAINST_TITLE]
        said = {SURFACE_TITLES["roll"], ROLLS_AGAINST_TITLE, MIRRORED_TITLE} & {f.title for f in findings}
        if not said and (unanswered := _roll_unanswered_finding(log)):
            findings.append(unanswered)
        return findings

    # -- compass offsets -----------------------------------------------------

    def _compass_findings(self, log: FlightLog) -> list[Finding]:
        out: list[Finding] = []
        params = log.params
        for n, ofs_prefix, use_key, devid_key in _COMPASS_INSTANCES:
            comps = [params.get(ofs_prefix + a) for a in ("X", "Y", "Z")]
            # Only consider this compass if at least one OFS param is present, and not
            # when it is switched off: the EKF never reads an unused compass.
            if all(c is None for c in comps) or self._is_disabled(log, use_key) or no_compass_found(log):
                continue
            dia_prefix = ofs_prefix.replace("OFS", "DIA")
            scale = [params.get(dia_prefix + a, 1.0) for a in ("X", "Y", "Z")]
            if max(scale) < 0:
                # AP_Compass_Backend::correct_field multiplies the reading by these. 27480_0 (31 N) and 26675_0 (49 N) log a field that points up.
                x, y, z = (f"{s:.2f}" for s in scale)
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"Compass {n} {BACKWARDS_TITLE}: {dia_prefix}X/Y/Z are negative",
                        f"The firmware multiplies the reading of compass {n} by {dia_prefix}X/Y/Z, which are {x}/{y}/{z}. A good calibration "
                        "gives values near 1. Three negative ones turn the measured field round, so north reads as south and the "
                        "heading is about 180 deg wrong. In Loiter, PosHold, Auto and RTL the craft then corrects away from its target.",
                        recommendation=f"Set {dia_prefix}X, Y and Z to 1, calibrate the compass again outdoors, and check that the three values "
                        "are positive afterwards. Compare the heading with the real direction before flying a GPS mode.",
                        message_types=["PARM"],
                        samples={f"compass{n}_dia_x": round(scale[0], 2)},
                    )
                )
            # Treat missing axes as 0.0 so a partial set still yields a magnitude.
            ox, oy, oz = (float(c) if c is not None else 0.0 for c in comps)
            mag = math.sqrt(ox * ox + oy * oy + oz * oz)

            limit = min(params.get("COMPASS_OFFS_MAX", LARGE_OFFSET_MGAUSS), DEFAULT_OFFS_MAX_MGAUSS)
            if LARGE_OFFSET_MGAUSS < mag <= limit:
                out.append(
                    make_finding(
                        self.id,
                        Severity.INFO,
                        f"Compass {n} offsets are large ({mag:.0f} mGauss)",
                        f"Compass {n} hard-iron offsets have a magnitude of {mag:.0f} mGauss "
                        f"({ofs_prefix}X/Y/Z = {ox:.0f}/{oy:.0f}/{oz:.0f}). The firmware accepts up to {limit:.0f} mGauss "
                        "(COMPASS_OFFS_MAX) and takes the offsets out of every reading, so they say little on their own; "
                        "a compass disturbed in flight shows in the field strength and the heading.",
                        samples={f"compass{n}_offset_mag": round(mag, 1), "offset_limit": round(limit, 1)},
                    )
                )
                continue
            if mag > LARGE_OFFSET_MGAUSS:
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"Compass {n} offsets are large ({mag:.0f} mGauss)",
                        f"Compass {n} hard-iron offsets are large: magnitude {mag:.0f} mGauss "
                        f"({ofs_prefix}X/Y/Z = {ox:.0f}/{oy:.0f}/{oz:.0f}), above the "
                        f"{limit:.0f} mGauss the firmware arms with by default. A healthy compass calibrates "
                        "to roughly under 300 mGauss; offsets this large indicate a poor calibration "
                        "or strong onboard magnetic interference, which degrades the EKF yaw estimate.",
                        recommendation="Re-run compass calibration and/or relocate the compass away from "
                        "power wiring and ferrous structure; an external compass usually helps.",
                        message_types=[],
                        samples={
                            f"compass{n}_offset_mag": round(mag, 1),
                            f"compass{n}_ofs_x": round(ox, 1),
                            f"compass{n}_ofs_y": round(oy, 1),
                            f"compass{n}_ofs_z": round(oz, 1),
                        },
                    )
                )
                continue

            # "Enabled but never calibrated": all three offsets exactly zero.
            # Restricted to the primary compass with a present device to avoid the
            # very common false positive of defaulted, unused secondary mags.
            if (
                n == 1
                and ox == 0.0
                and oy == 0.0
                and oz == 0.0
                and self._is_enabled(log, use_key)
                and self._device_present(params, devid_key)
            ):
                out.append(
                    make_finding(
                        self.id,
                        Severity.WARN,
                        f"Compass {n} enabled but never calibrated (offsets are zero)",
                        f"Compass {n} is enabled ({use_key} = 1) but its hard-iron offsets are all "
                        f"exactly zero ({ofs_prefix}X/Y/Z = 0/0/0), meaning it was never calibrated. "
                        "An uncalibrated compass that is in use feeds biased heading data to the EKF "
                        "and can cause yaw errors (toilet-bowling, fly-aways).",
                        recommendation="Run the compass calibration before flying; an enabled compass "
                        "should never have all-zero offsets.",
                        message_types=[],
                        samples={f"compass{n}_offset_mag": 0.0},
                    )
                )
        return out

    @staticmethod
    def _is_disabled(log: FlightLog, use_key: str) -> bool:
        """The log says this compass is off (COMPASS_USE{n} = 0 or COMPASS_ENABLE = 0)."""
        for key in (use_key, "COMPASS_ENABLE"):
            value = log.param(key)
            if value is not None and int(round(float(value))) == 0:
                return True
        return False

    @staticmethod
    def _is_enabled(log: FlightLog, use_key: str) -> bool:
        """A compass is enabled when USE==1 and (if present) COMPASS_ENABLE != 0."""
        use = log.params.get(use_key)
        if use is None or int(round(float(use))) != 1:
            return False
        enable = log.param("COMPASS_ENABLE")
        if enable is not None and int(round(float(enable))) == 0:
            return False
        return True

    @staticmethod
    def _device_present(params: dict, devid_key: str) -> bool:
        """A compass slot holds a real device when its DEV_ID is non-zero.

        When DEV_ID is absent we cannot tell, so default to ``True`` (present) so a
        log that simply doesn't record DEV_IDs still gets the primary check.
        """
        devid = params.get(devid_key)
        if devid is None:
            return True
        return float(devid) != 0.0

    # -- accelerometer -------------------------------------------------------

    def _hidden_gravity(self, log: FlightLog) -> list[Finding]:
        """Accelerometer offsets that no sensor has: the calibration made up for a board that lies turned."""
        p = log.params
        size = {
            i: float(np.linalg.norm([p[k + a] for a in "XYZ"]))
            for i, k in ACC_OFFSETS.items()
            if p.get(ACC_USE[i], 1)
            and all(k + a in p for a in "XYZ")
            and (any(p[k + a] for a in "XYZ") or p.get(f"INS_ACC{i if i > 1 else ''}_ID"))
        }
        if not size or min(size.values()) <= GRAVITY_MSS:
            return []
        first = min(size)
        g = size[first] / GRAVITY_MSS
        angle = 2.0 * np.degrees(np.arcsin(min(g / 2.0, 1.0)))
        given = ", ".join(f"{ACC_OFFSETS[first]}{a} {p[ACC_OFFSETS[first] + a]:.1f}" for a in "XYZ")
        orient = p.get("AHRS_ORIENTATION", 0.0)
        custom = [
            f"{k} {p[k]:g}" for k in ("AHRS_CUSTOM_ROLL", "AHRS_CUSTOM_PIT", "AHRS_CUSTOM_YAW") if p.get(k)
        ]
        armed = log.armed_intervals()
        return [
            make_finding(
                self.id,
                Severity.CRITICAL if armed else Severity.WARN,
                f"{BOARD_WRONG_TITLE} (AHRS_ORIENTATION {orient:.0f}): the accelerometer calibration hides {g:.1f} g",
                f"{given} m/s/s is an offset of {g:.1f} g. No working accelerometer is off by that much, and the full calibration refuses "
                "more than 1 g on an axis; the simple one (one position, level) takes what the sensor reads at rest and stores the difference to "
                f"1 g downwards. So the board lay turned by about {angle:.0f} deg from what the firmware was told (AHRS_ORIENTATION "
                f"{orient:.0f}). The horizon looks level with this, but only the resting accelerometer is made up for: the gyros and every "
                "real acceleration still come in "
                + (
                    "with the wrong sign, so the controller pushes an attitude error further instead of taking it back"
                    if angle >= UPSIDE_DOWN_DEG
                    else "turned by that angle, so the controller corrects about the wrong axis"
                )
                + (
                    ", and the craft spins or flips as it takes off."
                    if log.meta.vehicle_kind in ("copter", "heli")
                    else "."
                )
                + (
                    f" {', '.join(custom)} is set as well, but acts only with AHRS_ORIENTATION 100 (Custom)."
                    if custom and orient != 100
                    else ""
                ),
                recommendation="Set AHRS_ORIENTATION to the way the board is mounted (8 is upside down with the arrow forward), restart, do the full "
                "accelerometer calibration in six positions, then tilt and turn the craft by hand and check that the horizon follows.",
                time_start_s=armed[0][0] if armed else None,
                message_types=["PARM"],
                samples={"offset_g": round(g, 2), "turned_deg": round(float(angle))},
            )
        ]

    def _accel_findings(self, log: FlightLog) -> list[Finding]:
        if hidden := self._hidden_gravity(log):
            return hidden
        params = log.params
        scale = [params.get("INS_ACCSCAL_" + a) for a in ("X", "Y", "Z")]
        offset = [params.get("INS_ACCOFFS_" + a) for a in ("X", "Y", "Z")]
        # Only evaluate when all six params exist.
        if any(v is None for v in scale) or any(v is None for v in offset):
            return []
        scale_default = all(float(v) == ACC_DEFAULT_SCALE for v in scale)  # type: ignore[arg-type]
        offset_default = all(float(v) == ACC_DEFAULT_OFFSET for v in offset)  # type: ignore[arg-type]
        if not (scale_default and offset_default):
            return []
        return [
            make_finding(
                self.id,
                Severity.INFO,
                "Accelerometer appears uncalibrated (default scale/offset)",
                "The accelerometer is at factory defaults: INS_ACCSCAL_X/Y/Z are all exactly 1.0 and "
                "INS_ACCOFFS_X/Y/Z are all exactly 0.0, which means accelerometer calibration was never "
                "run. The vehicle can still fly, but an uncalibrated accelerometer can bias the level "
                "reference and the EKF.",
                recommendation="Run the accelerometer (3-axis level) calibration in the ground station.",
                message_types=[],
                samples={"acc_scale_x": 1.0, "acc_offset_x": 0.0},
            )
        ]


def _sticks_steer_auto(log: FlightLog) -> dict[str, tuple[float, float, float]]:
    """{axis: (share of the stick's travel, deg it adds, first time)} a plane's stick gave in the modes that steer themselves."""
    from .plane_settings import AUTO_MIN_S, STICK_MIXING_OFF, stick_channel, sticks_act

    p = log.params
    if p.get("STICK_MIXING", 1.0) in STICK_MIXING_OFF:
        return {}
    limits = {
        "roll": (log.param_name("ROLL_LIMIT_DEG", "LIM_ROLL_CD"),) * 2,
        "pitch": (
            log.param_name("PTCH_LIM_MAX_DEG", "LIM_PITCH_MAX"),
            log.param_name("PTCH_LIM_MIN_DEG", "LIM_PITCH_MIN"),
        ),
    }
    found = {}
    for axis, rcmap, default_ch in _STICKS[:2]:
        ch, low, high, dz = stick_channel(log, rcmap, default_ch)
        trim = p.get(f"RC{ch}_TRIM", 1500.0)
        t, v = log.series("RCIN", f"C{ch}")
        if not t.size or not low < trim - dz <= trim + dz < high:
            continue
        on = sticks_act(log, t) & (v >= low - dz) & (v <= high + dz)  # beyond its travel it is no stick
        if float(np.minimum(np.diff(t, append=t[-1:]), 1.0)[on].sum()) < AUTO_MIN_S:
            continue
        # RC_Channel::norm_input_dz
        x = float(np.median(v[on]))
        share = min(max((x - trim - dz) / (high - trim - dz), 0.0), 1.0)
        share -= min(max((trim - dz - x) / (trim - dz - low), 0.0), 1.0)
        if p.get(f"RC{ch}_REVERSED", 0) or p.get(f"RC{ch}_REV", 1) == -1:
            share = -share
        if abs(share) < PLANE_REST_INPUT:
            continue
        name = limits[axis][share < 0]
        limit = abs(p.get(name, 45.0)) / (1.0 if name.endswith("_DEG") else 100.0)
        # Plane::stabilize_stick_mixing_fbw: beyond half its travel a stick counts for up to twice the limit.
        gain = abs(share) if abs(share) <= 0.5 else 3 * abs(share) - 1
        found[axis] = share, float(np.copysign(gain * limit, share)), float(t[on][0])
    return found


def _autotune_overrides(log: FlightLog, rests: dict[str, float]) -> int:
    """How often AutoTune announced a pilot override, when one of the sticks at rest off its trim (``rests``, us) lay there each time (OVERRIDE_*)."""
    said = np.array(
        [
            float(r["timestamp"])
            for r in log.get("MSG")
            if "timestamp" in r and AUTOTUNE_OVERRIDE_MSG in str(r.get("Message", "")).lower()
        ]
    )
    if said.size < OVERRIDE_MIN or log.meta.vehicle_kind == "plane":
        return 0
    resting = np.zeros(said.size, dtype=bool)
    for axis, rcmap, default_ch in _STICKS:
        ch = int(log.params.get(rcmap, default_ch))
        t, v = log.series("RCIN", f"C{ch}")
        if axis in rests and t.size:
            trim = log.params.get(f"RC{ch}_TRIM", 1500.0)
            dz = log.params.get(f"RC{ch}_DZ", STICK_DZ_DEFAULT[axis])
            at = np.interp(said, t, v)
            resting |= (np.abs(at - trim) > dz) & (np.abs(at - rests[axis]) <= STICK_REST_JITTER_US)
    return int(said.size) if float(np.mean(resting)) >= OVERRIDE_SHARE else 0


def _stick_rest_finding(log: FlightLog) -> Finding | None:
    """A Copter, heli or plane whose roll, pitch or yaw stick rested outside RCn_TRIM +/- RCn_DZ."""
    kind = log.meta.vehicle_kind
    if kind not in ("copter", "heli", "plane") or not log.has("RCIN"):
        return None
    p = log.params
    off: list[str] = []
    rests: dict[str, float] = {}
    samples: dict[str, float] = {}
    first: float | None = None
    for axis, rcmap, default_ch in _STICKS:
        ch = int(p.get(rcmap, default_ch))
        trim = p.get(f"RC{ch}_TRIM")
        t, v = log.series("RCIN", f"C{ch}")
        armed = log.armed_mask(t) if t.size else None
        if trim is None or armed is None or not armed.any():
            continue
        t, v = t[armed], v[armed]
        default_dz = HELI_YAW_DZ_DEFAULT if kind == "heli" and axis == "yaw" else STICK_DZ_DEFAULT[axis]
        if kind == "plane":
            default_dz = PLANE_DZ_DEFAULT
        dz = p.get(f"RC{ch}_DZ", default_dz)
        values, counts = np.unique(np.round(v), return_counts=True)
        rest = float(values[np.argmax(counts)])
        # The rest value itself has to be outside: with a zero deadzone the jitter of a centred stick always is.
        # Yaw counts from the edge on: any yaw input, however small, takes the heading over from Auto
        # (AutoYaw::get_heading, ArduCopter/autoyaw.cpp), so jitter that crosses the edge is enough (145232_0).
        edge = max(dz - STICK_REST_JITTER_US, STICK_REST_JITTER_US) if axis == "yaw" else dz
        if not edge < abs(rest - trim) <= STICK_REST_MAX_OFFSET_US:
            continue
        if kind == "plane":
            end = p.get(f"RC{ch}_{'MAX' if rest > trim else 'MIN'}", 1900.0 if rest > trim else 1100.0)
            if abs(rest - trim) - dz < PLANE_REST_INPUT * (abs(end - trim) - dz):
                continue
        outside = (np.abs(v - rest) <= STICK_REST_JITTER_US) & ((v < trim - dz) | (v > trim + dz))
        share = float(np.mean(outside))
        if share < STICK_REST_SHARE:
            continue
        rests[axis] = rest
        off.append(
            f"{axis} (RC{ch}: rests at {rest:.0f} us, RC{ch}_TRIM {trim:.0f} +/- RC{ch}_DZ {dz:.0f}, "
            + ("at the edge of the band, and its jitter was outside for " if abs(rest - trim) <= dz else "")
            + f"{share * 100:.0f}% of the armed time)"
        )
        samples[f"{axis}_rest_us"] = rest
        samples[f"{axis}_trim_us"] = float(trim)
        samples[f"{axis}_rest_outside_share"] = round(share, 2)
        t0 = float(t[np.argmax(outside)])
        first = t0 if first is None else min(first, t0)
    steer = _sticks_steer_auto(log) if kind == "plane" else {}
    for axis, (share, deg, t0) in steer.items():
        samples[f"{axis}_auto_input"], samples[f"{axis}_auto_deg"] = round(share, 2), round(deg, 1)
        first = t0 if first is None else min(first, t0)
    steered = (
        "In the modes that steer themselves the stick stood off its trim more than half of the time, by "
        + " and ".join(f"{abs(s):.0%} of its travel in {axis}" for axis, (s, _, _) in steer.items())
        + " (RCIN), and with STICK_MIXING on the firmware added about "
        + " and ".join(f"{deg:.0f} deg of {axis}" for axis, (_, deg, _) in steer.items())
        + " to what the autopilot asked for."
    )
    if steer and not off:
        return make_finding(
            "calibration",
            Severity.WARN,
            f"Stick off its trim steered the automatic modes ({', '.join(steer)})",
            f"{steered} The plane then flies beside its course, climbs or sinks, and the autopilot works against its own pilot.",
            recommendation="If nobody held the stick, recalibrate the radio with the transmitter trims centred, so that RCn_TRIM is where "
            "the stick rests, and check that RCMAP_ROLL and RCMAP_PITCH name the right channels. Set STICK_MIXING to 0 if the sticks "
            "should not act in the automatic modes.",
            time_start_s=first,
            message_types=["RCIN", "MODE", "PARM"],
            samples=samples,
        )
    if not off:
        return None
    axes = ", ".join(o.split(" ")[0] for o in off)
    overrides = _autotune_overrides(log, rests)
    return make_finding(
        "calibration",
        # Pitch alone may be a trim that the pilot set on the transmitter. Of the forum logs of planes and helicopters with
        # it (142805_0, 18350_0, 54194_0, 80211_0, 80380_0, 93970_0, 94127_0) none is labelled with the
        # stick; with roll or yaw off its trim 46004_0 and 70227_0 are.
        Severity.INFO
        if kind != "copter" and list(rests) == ["pitch"] and not (steer or overrides)
        else Severity.WARN,
        f"Stick rests outside its trim deadzone ({axes})"
        + (": AutoTune takes it for the pilot's input" if overrides else ""),
        "With the stick released, ArduPilot reads no input only within RCn_TRIM +/- RCn_DZ. "
        + "; ".join(o[0].upper() + o[1:] for o in off)
        + ". Outside that band the resting stick is a constant input: "
        + (
            "FBWA and FBWB hold a bank or a pitch nobody asks for, and with STICK_MIXING on it is added to what Auto, RTL and "
            "Loiter steer, so the plane flies beside its course."
            if kind == "plane"
            else "the vehicle drifts or turns in modes that take stick input, and Auto takes yaw from it."
        )
        + (f" {steered}" if steer else "")
        + (
            f" AutoTune stops tuning while any stick is off its centre, and said so {overrides} times ('pilot overrides active') "
            "with this stick at rest."
            if overrides
            else ""
        ),
        recommendation="Recalibrate the radio (with the transmitter trims centred) so RCn_TRIM matches where "
        "each stick rests, or centre the transmitter trims.",
        time_start_s=first,
        message_types=["RCIN", "PARM"],
        samples=samples,
    )


def _trim_at_end_finding(log: FlightLog) -> Finding | None:
    """A craft whose roll, pitch or yaw trim is the channel's minimum or maximum, with the stick resting elsewhere."""
    if log.meta.vehicle_kind not in ("copter", "heli", "plane") or not log.has("RCIN"):
        return None
    p = log.params
    bad: list[str] = []
    samples: dict[str, float] = {}
    for axis, rcmap, default_ch in _STICKS:
        ch = int(p.get(rcmap, default_ch))
        low, high, trim = (p.get(f"RC{ch}_{k}") for k in ("MIN", "MAX", "TRIM"))
        dz = p.get(f"RC{ch}_DZ", STICK_DZ_DEFAULT[axis])
        t, v = log.series("RCIN", f"C{ch}")
        armed = log.armed_mask(t) if t.size else None
        if low is None or high is None or trim is None or armed is None or not armed.any():
            continue
        rest = float(np.median(v[armed]))
        if not low - dz <= rest <= high + dz:
            continue  # no receiver: not a stick at rest
        end = "MIN" if trim - low <= dz else "MAX" if high - trim <= dz else None
        if end is None or high - low <= 4 * dz or abs(rest - trim) <= STICK_REST_MAX_OFFSET_US:
            continue
        share = abs(rest - trim) / (high - low)
        bad.append(
            f"RC{ch}_TRIM ({axis}) is {trim:.0f}, RC{ch}_{end} {low if end == 'MIN' else high:.0f}, and the stick rested at {rest:.0f} us"
        )
        samples[f"{axis}_trim_us"], samples[f"{axis}_rest_us"] = float(trim), rest
        samples[f"{axis}_rest_input"] = round(share, 2)
        if axis != "yaw":
            ta, des = log.series("ATT", f"Des{axis.capitalize()}")
            at = log.armed_mask(ta) if ta.size else None
            if at is not None and at.any():
                samples[f"{axis}_demand_deg"] = round(float(np.median(des[at])), 1)
    if not bad:
        return None
    axes = [k.split("_")[0] for k in samples if k.endswith("_trim_us")]
    leans = [
        f"{samples[k]:.0f} deg of {k.split('_')[0]}"
        for k in samples
        if k.endswith("_demand_deg") and abs(samples[k]) >= 5
    ]
    return make_finding(
        "calibration",
        Severity.WARN,
        f"{TRIM_AT_END_TITLE} ({', '.join(axes)})",
        "; ".join(bad)
        + ". RCn_TRIM is where the firmware takes the stick as released, so with the stick let go it reads "
        f"{max(v for k, v in samples.items() if k.endswith('_rest_input')) * 100:.0f}% of full travel to one side."
        + (f" The median demand while armed was {' and '.join(leans)} (ATT)." if leans else "")
        + (
            " In every mode that takes the sticks the plane banks or pitches that way, or moves its rudder. The arming check "
            if log.meta.vehicle_kind == "plane"
            else " In every mode that takes the sticks the copter leans or turns that way as soon as it has thrust. The arming check "
        )
        + "does not catch it: it refuses only a trim beyond the minimum or maximum.",
        recommendation="Recalibrate the radio in the ground station and leave all sticks centred (throttle down) when it "
        "stores the trims. Then check that the roll, pitch and yaw bars sit in the middle with the sticks released.",
        message_types=["PARM", "RCIN"],
        samples=samples,
    )


def _plane_orientation_finding(log: FlightLog) -> Finding | None:
    """Plane: an attitude that banks against every GPS turn and pitches against the flight path."""
    if log.meta.vehicle_kind != "plane" or not log.has("GPS") or not log.has("ATT"):
        return None
    insts = log.instances("GPS")
    tg, (status, speed, course, vz) = log.series_many(
        "GPS", ["Status", "Spd", "GCrs", "VZ"], insts[0] if len(insts) > 1 else None
    )
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if tg.size < ORIENT_MIN_SAMPLES or ta.size < 2:
        return None
    turn = np.degrees(np.gradient(np.unwrap(np.radians(course)), tg))
    bank = np.interp(tg, ta, roll)
    nose = np.interp(tg, ta, pitch)
    flying = log.flying_mask(tg)
    moving = (status >= 3) & (speed > ORIENT_MIN_SPEED_MS)
    if flying is not None:
        moving &= flying
    turning = moving & (np.abs(bank) > ORIENT_MIN_BANK_DEG) & (np.abs(turn) > ORIENT_MIN_TURN_DPS)
    if int(turning.sum()) < ORIENT_MIN_SAMPLES:
        return None
    against = np.sign(bank[turning]) != np.sign(turn[turning])
    share = float(np.mean(against))
    path = np.degrees(np.arctan2(-vz[moving], speed[moving]))
    if share < ORIENT_WRONG_SHARE or np.std(path) == 0 or np.std(nose[moving]) == 0:
        return None
    corr = float(np.corrcoef(nose[moving], path)[0, 1])
    if not corr < 0:
        return None
    orient = log.params.get("AHRS_ORIENTATION")
    orient_txt = f" (AHRS_ORIENTATION {orient:.0f})" if orient is not None else ""
    return make_finding(
        "calibration",
        Severity.CRITICAL,
        MIRRORED_TITLE,
        f"In {share * 100:.0f}% of {int(turning.sum())} samples of banked, turning flight the attitude "
        "(ATT.Roll) banked away from the turn the GPS course showed, and the pitch moved against the "
        f"climb and descent of the GPS flight path (correlation {corr:.2f}). A plane banks into its turns "
        "and pitches with its flight path, so the autopilot's attitude was mirrored: the board is "
        f"mounted differently from its orientation setting{orient_txt}, and every stabilized mode "
        "corrects the wrong way.",
        recommendation=(
            "Before flying again, check AHRS_ORIENTATION against how the board is mounted: tilt the plane "
            "on the ground and confirm the artificial horizon moves the same way, then redo the "
            "accelerometer calibration in that orientation."
        ),
        time_start_s=float(tg[turning][0]),
        time_end_s=float(tg[turning][-1]),
        message_types=["ATT", "GPS"],
        samples={
            "bank_against_turn_share": round(share, 2),
            "turn_samples": float(int(turning.sum())),
            "pitch_path_correlation": round(corr, 2),
        },
    )


def _earth_field(log: FlightLog, inst: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(times, body field 3xN, body-to-down unit rows 3xN) of one compass, by ATT roll and pitch."""
    t, field = log.series_many("MAG", ["MagX", "MagY", "MagZ"], inst)
    ta, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if not ta.size:  # records without a readable angle
        t, field = t[:0], [f[:0] for f in field]
        ta = roll = pitch = np.zeros(1)
    r, p = np.radians(np.interp(t, ta, roll)), np.radians(np.interp(t, ta, pitch))
    return t, np.vstack(field), np.vstack([-np.sin(p), np.cos(p) * np.sin(r), np.cos(p) * np.cos(r)])


def _level_field(body: np.ndarray, down: np.ndarray) -> np.ndarray:
    """The horizontal field as a complex number: forward + 1j * right, tilt removed."""
    p = np.arcsin(-down[0])
    r = np.arctan2(down[1], down[2])
    x, y, z = body
    return x * np.cos(p) + (y * np.sin(r) + z * np.cos(r)) * np.sin(p) + 1j * (y * np.cos(r) - z * np.sin(r))


def _turned(body: np.ndarray, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.vstack([c * body[0] - s * body[1], s * body[0] + c * body[1], body[2]])


def _best_turn(body: np.ndarray, down: np.ndarray) -> tuple[int, float]:
    """(turn about the vertical axis that keeps the vertical field steadiest, gain over no turn)."""
    spread = {a: float(np.std(np.sum(down * _turned(body, a), axis=0))) for a in range(0, 360, 45)}
    best = min(spread, key=lambda a: spread[a])
    return best, spread[0] / max(spread[best], 1e-6)


def _compass_orientation_finding(log: FlightLog) -> Finding | None:
    """Two compasses in use that point different ways, steadily, on the ground before a flight."""
    if not log.has("ATT") or log.times("ATT").size < 2:
        return None
    use = [log.params.get(key) for _, _, key, _ in _COMPASS_INSTANCES]
    insts = [i for i in log.instances("MAG") if i < len(use) and use[i] == 1]
    if len(insts) < 2:
        return None
    t, body_a, down_a = _earth_field(log, insts[0])
    flying, armed, intervals = log.flying_mask(t), log.armed_mask(t), log.armed_intervals()
    if armed is None or not intervals:
        return None
    waiting = ~armed & (t < intervals[-1][0])
    level_a = _level_field(body_a, down_a)
    for inst in insts[1:]:
        tb, body_b, down_b = _earth_field(log, inst)
        if tb.size < COMPASS_PAIR_SAMPLES:
            continue
        level_b = _level_field(body_b, down_b)
        apart = (np.interp(t, tb, level_b.real) + 1j * np.interp(t, tb, level_b.imag)) * np.conj(level_a)
        ground = waiting & (np.abs(apart) > 0)
        if int(ground.sum()) < COMPASS_PAIR_SAMPLES:
            continue
        unit = apart[ground] / np.abs(apart[ground])
        angle = float(np.degrees(np.angle(np.mean(unit))))
        off = np.abs(np.degrees(np.angle(unit * np.exp(-1j * math.radians(angle)))))
        if abs(angle) <= COMPASS_MAX_ANGLE_DEG or float(np.percentile(off, 90)) > COMPASS_PAIR_SPREAD_DEG:
            continue
        a, b = insts[0] + 1, inst + 1
        wrong = ""
        flying_b = log.flying_mask(tb)
        for n, body, down, mask, sign in (
            (a, body_a, down_a, flying, -1),
            (b, body_b, down_b, flying_b, 1),
        ):
            if mask is None or not mask.any():
                continue
            turn, gain = _best_turn(body[:, mask], down[:, mask])
            left = (angle + sign * turn + 180.0) % 360.0 - 180.0
            if gain >= COMPASS_TURN_GAIN and abs(left) < 45.0:
                wrong = (
                    f" Compass {n} is the one set wrong: as the vehicle tilted in flight, its vertical field held "
                    f"{gain:.1f} times steadier once turned by a further {turn} deg of yaw, and that turn also brings "
                    f"it within {abs(left):.0f} deg of the other compass."
                )
        return make_finding(
            "calibration",
            Severity.CRITICAL if wrong else Severity.WARN,
            f"Compass orientation: compasses {a} and {b} point {abs(angle):.0f} deg apart",
            f"Disarmed on the ground, compasses {a} and {b}, both in use, gave headings a steady "
            f"{abs(angle):.0f} deg apart. The firmware refuses to arm above {COMPASS_MAX_ANGLE_DEG:.0f} deg when its "
            "compass check is on. "
            + (
                "An error this large and this steady is an orientation parameter that does not match how a compass is "
                "mounted, not interference."
                if wrong
                else "An orientation parameter that does not match how a compass is mounted does this; on a vehicle that "
                "stands still, so does a compass that was never calibrated or has metal or a magnet beside it."
            )
            + " The EKF then flies on a heading that can be far off: the "
            "vehicle twitches in yaw, circles in Loiter or flies away." + wrong,
            recommendation="Set the external compass's COMPASS_ORIENT (COMPASS_ORIENT2, COMPASS_ORIENT3) to the way it is "
            "mounted (Yaw 90 is 2, Yaw 180 is 4, Yaw 270 is 6), or let the onboard compass calibration find it "
            "(COMPASS_AUTO_ROT), then calibrate and compare both headings against a known direction before flying.",
            time_start_s=float(t[ground][0]),
            time_end_s=float(t[ground][-1]),
            message_types=["MAG", "ATT", "PARM"],
            samples={"heading_difference_deg": round(angle, 0)},
        )
    return None


def _collective_reversed_finding(log: FlightLog) -> Finding | None:
    """Helicopter: it stayed on the ground at more collective than it later climbed with."""
    if log.meta.vehicle_kind != "heli":
        return None
    t, out = log.series("CTUN", "ThO")
    tb, alt = log.series("BARO", "Alt", min(log.instances("BARO"), default=None))
    if t.size < 2 or tb.size < 2:
        return None
    by_hand = log.mode_mask(t, HAND_MODES)
    for start, end in log.armed_intervals():
        here = (t >= start) & (t <= end)
        height = np.interp(t[here], tb, alt)
        if height.size < 2:
            continue
        height = height - height[0]
        climbed = height - np.interp(t[here] - COLLECTIVE_CLIMB_S, t[here], height)
        aloft = np.flatnonzero(height > COLLECTIVE_ALOFT_M)
        if not aloft.size:
            continue
        lift = float(t[here][aloft[0]])
        ground = (np.arange(height.size) < aloft[0]) & (np.abs(height) < COLLECTIVE_GROUND_M)
        ground &= by_hand[here]
        climb = (height > COLLECTIVE_ALOFT_M) & (climbed > COLLECTIVE_CLIMB_S * COLLECTIVE_CLIMB_MS)
        climb &= by_hand[here]
        span = float(np.median(np.diff(t[here]))) * climb.sum()
        if ground.sum() < 2 or span < COLLECTIVE_MIN_S:
            continue
        low, high = float(np.median(out[here][climb])), float(np.median(out[here][ground]))
        if high - low < COLLECTIVE_DROP:
            continue
        col_dir = log.params.get("H_SW_COL_DIR")
        return make_finding(
            "calibration",
            Severity.CRITICAL,
            COLLECTIVE_REVERSED_TITLE,
            f"Before lifting off at t={lift:.0f}s the helicopter sat on the ground with the collective at {high:.2f}, and it "
            f"then climbed by hand for {span:.0f} s with {low:.2f} (CTUN.ThO, BARO.Alt). More collective must give more lift, so "
            "here the autopilot's up is the swashplate's down. In Stabilize the pilot flies around it; in AltHold, "
            "Loiter, AUTO, RTL and LAND the height controller adds collective the wrong way and runs off up or down.",
            recommendation="Do not fly. With the rotor stopped, raise the throttle stick and check that the blade pitch goes "
            "positive and that CTUN.ThO rises with it. Correct H_SW_COL_DIR"
            + (f" (now {col_dir:.0f})" if col_dir is not None else "")
            + ", or the throttle channel's reversal (RCx_REVERSED), then redo the collective range (H_COL_MIN, H_COL_MAX).",
            time_start_s=lift,
            time_end_s=end,
            message_types=["CTUN", "BARO", "MODE", "PARM"],
            samples={"ground_collective": round(high, 2), "climb_collective": round(low, 2)},
        )
    return None


def _hover_offset_finding(log: FlightLog) -> Finding | None:
    """Helicopter: in a hover the pitch or roll stands off its target by a constant angle."""
    from .attitude import height_over_takeoff

    if log.meta.vehicle_kind != "heli" or not log.has("ATT"):
        return None
    t, angles = log.aligned("ATT", ["DesRoll", "Roll", "DesPitch", "Pitch"])
    flying, height = log.flying_mask(t), height_over_takeoff(log, t)
    if t.size < 2 or flying is None or height is None:
        return None
    hover = flying & (height > HOVER_OFFSET_HEIGHT_M)
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    if not tg.size:
        return None  # it may have been flying forward all the time
    hover &= np.interp(t, tg, speed) < HOVER_OFFSET_SPEED_MS
    found = []
    for axis, param in (("Pitch", "PIT"), ("Roll", "RLL")):
        # With no integrator at all nothing takes the error up in forward flight either.
        none = all(log.params.get(f"ATC_RAT_{param}_{gain}") == 0 for gain in ("I", "ILMI"))
        counted, phase = (flying, "flight") if none else (hover, "hover")
        span = np.count_nonzero(counted) * float(np.median(np.diff(t)))
        if span < HOVER_OFFSET_S:
            continue
        error = wrap_180(angles[f"Des{axis}"] - angles[axis])[counted]
        offset = float(np.median(error))
        if abs(offset) >= HOVER_OFFSET_DEG and np.mean(error * offset > 0) >= HOVER_OFFSET_SIDE:
            found.append((abs(offset), offset, axis, param, span, phase))
    if not found:
        return None
    size, offset, axis, param, span, phase = max(found)
    lies = {
        ("Pitch", False): "nose higher than asked, which makes it drift backwards",
        ("Pitch", True): "nose lower than asked, which makes it drift forwards",
        ("Roll", False): "further right than asked, which makes it drift right",
        ("Roll", True): "further left than asked, which makes it drift left",
    }[axis, offset > 0]
    ilmi = f"ATC_RAT_{param}_ILMI"
    leaks = (
        int(log.params.get("H_OPTIONS", 1) or 0) & 1
    )  # bit 0: the leaky integrator, the only kind before H_OPTIONS
    limit = log.params.get(ilmi) if leaks else None
    return make_finding(
        "calibration",
        Severity.WARN,
        f"Constant {axis.lower()} offset in {phase} ({size:.0f} deg off the target)",
        f"In {span:.0f} s of {phase} the {axis.lower()} angle stood {size:.1f} deg "
        f"off its target (median of ATT.Des{axis} less {axis}): {lies}. A constant error means the swashplate has to stay tilted to "
        "hold the hover, because it is not level, the centre of gravity is off the mast, or the level calibration does not match "
        "the mast"
        + (
            f", and with ATC_RAT_{param}_I and {ilmi} both 0 the rate controller has no integrator to take it up."
            if phase == "flight"
            else f", and the rate integrator, which would take it up, keeps only {ilmi} ({limit:.2g} here) in a hover."
            if limit is not None
            else "."
        ),
        recommendation="Level the swashplate with the servos at their centre (H_SV_MAN), check the centre of gravity under the mast, and "
        "calibrate the accelerometers and level with the mast upright. Then set the hover trim (ATC_HOVR_ROL_TRM, AHRS_TRIM_Y)"
        + (
            f", set ATC_RAT_{param}_I (the guide sets it equal to the feed-forward) and raise {ilmi} towards {ILMI_LARGEST:.2g} if the error remains."
            if phase == "flight"
            else f", and raise {ilmi} towards {ILMI_LARGEST:.2g} if the error remains."
            if limit is not None and limit < ILMI_LARGEST
            else "."
        ),
        message_types=[
            "ATT",
            "PARM",
        ],  # undated, like other faults of the installation: it holds in every hover
        samples={"offset_deg": round(offset, 1)} | ({"ilmi": round(limit, 3)} if limit is not None else {}),
    )


def _surface_reversed_finding(log: FlightLog, axis: str) -> Finding | None:
    """Plane: attitude lost with the surface held against it, and the surface's effect points the wrong way."""
    if log.meta.vehicle_kind != "plane" or log.params.get("Q_ENABLE") or not log.has_all("AETR", "ATT"):
        return None
    out_name, gyro_name, angle, name = (
        ("Ail", "GyrX", "Roll", "aileron") if axis == "roll" else ("Elev", "GyrY", "Pitch", "elevator")
    )
    ta, out = log.series("AETR", out_name)
    ti, gyro = log.series("IMU", gyro_name, min(log.instances("IMU"), default=None))
    tg, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    tt, (actual, wanted) = log.series_many("ATT", [angle, "Des" + angle])
    if min(ta.size, ti.size, tg.size, tt.size) < 2:
        return None
    t = np.arange(max(ta[0], ti[0]), min(ta[-1], ti[-1]), RUDDER_LAG_S)
    flying = log.flying_mask(t)
    if flying is None or t.size < SURFACE_MIN_SAMPLES:
        return None
    flying = flying & (np.interp(t, tg, speed) > SURFACE_MIN_SPEED_MS)
    demand, rate = np.interp(t, ta, out) / 4500.0, np.degrees(np.interp(t, ti, gyro))
    error = np.interp(t, tt, actual - wanted)
    lost = flying & (np.abs(error) > SURFACE_ERR_DEG) & (np.abs(demand) > SURFACE_OUT) & (demand * rate < 0)
    accel = np.gradient(np.convolve(rate, np.ones(3) / 3, "same"), RUDDER_LAG_S)
    if not lost.any():
        return None
    i = int(np.flatnonzero(lost)[0])
    held = np.flatnonzero(np.abs(demand[:i]) <= SURFACE_OUT)
    before = np.arange(t.size) < (held[-1] if held.size else 0)
    use = flying[:-1] & before[1:]
    if use.sum() < SURFACE_MIN_SAMPLES:
        return None
    y = accel[1:][use]
    x = np.vstack([demand[:-1][use], rate[1:][use], np.ones(y.size)]).T
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < 3:
        return None
    spread = float(np.sqrt((y - x @ coef).var() * np.linalg.inv(x.T @ x)[0, 0]))
    if spread == 0.0 or coef[0] / spread > SURFACE_AGAINST_T:
        return None
    at = float(t[i])
    return make_finding(
        "calibration",
        Severity.CRITICAL,
        SURFACE_TITLES[axis],
        f"At t={at:.1f}s the plane was {abs(error[i]):.0f} deg off its {axis} demand and turning further away at "
        f"{abs(rate[i]):.0f} deg/s with the {name} output at {abs(demand[i]) * 100:.0f}% the other way. Over the "
        f"{use.sum() * RUDDER_LAG_S:.0f} s of flight before that the {name} output accelerated the plane against its own direction "
        f"({coef[0]:.0f} deg/s2 at full travel, {coef[0] / spread:.1f} standard errors; a surface that works is "
        "positive). In MANUAL the transmitter's own reverse hides this; the first stabilised mode then steers the plane "
        "into the ground.",
        recommendation=(
            f"On the ground in FBWA with the sticks centred, {'bank the plane right: the right aileron must go down and the left one up' if axis == 'roll' else 'lift the nose: the elevator must go down'}. "
            f"If it moves the other way, flip SERVOn_REVERSED on the {name} output, then check in MANUAL that the stick "
            "still moves it the right way and correct RCn_REVERSED if not."
        ),
        time_start_s=float(t[:-1][use][0]),
        time_end_s=at,
        message_types=["AETR", "IMU", "ATT", "GPS"],
        samples={
            "effect_dps2": round(float(coef[0])),
            "effect_standard_errors": round(float(coef[0]) / spread, 1),
        },
    )


def _nose_rises_finding(log: FlightLog) -> Finding | None:
    """Plane: with no lift motor running the nose rises ever faster while the elevator is held down."""
    if log.meta.vehicle_kind != "plane" or not log.has_all("AETR", "ATT"):
        return None
    quadplane = bool(log.params.get("Q_ENABLE"))
    if log.params.get("Q_TAILSIT_ENABLE") or log.params.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS:
        return None  # it stands on its tail by design
    ta, elev = log.series("AETR", "Elev")
    ti, gyro = log.series("IMU", "GyrY", min(log.instances("IMU"), default=None))
    tt, (roll, pitch) = log.series_many("ATT", ["Roll", "Pitch"])
    if min(ta.size, ti.size, tt.size, log.times("QTUN").size if quadplane else 2) < 2:
        return None
    t = np.arange(max(ta[0], ti[0]), min(ta[-1], ti[-1]), NOSE_STEP_S)
    flying = log.flying_mask(t)
    if flying is None or t.size < 5:
        return None
    down = -np.interp(t, ta, elev) / 4500.0
    rate = np.convolve(np.degrees(np.interp(t, ti, gyro)), np.ones(5) / 5, "same")
    rising = (
        flying
        & ~vtol_motors_on(log, t)
        & (down >= NOSE_OUT)
        & (rate >= NOSE_MIN_DPS)
        & (np.abs(np.interp(t, tt, roll)) < NOSE_BANK_DEG)
    )
    for iv in intervals_above(t, rising.astype(float), 0.5, NOSE_S):
        first, last = np.interp([iv.start_s, iv.end_s], t, rate)
        if last - first < NOSE_GAIN_DPS or not _aloft(log, iv.start_s):
            continue  # a nose lifted by hand rises against a right elevator too
        nose = np.interp([iv.start_s, iv.end_s], tt, pitch)
        return make_finding(
            "calibration",
            Severity.CRITICAL,
            NOSE_RISES_TITLE,
            f"From t={iv.start_s:.1f}s {'the lift motors were off (QTUN) and ' if quadplane else ''}the elevator was held down (AETR.Elev, "
            f"{float(np.median(down[(t >= iv.start_s) & (t <= iv.end_s)])) * 100:.0f}% of full travel), yet within "
            f"{iv.duration_s:.1f} s the nose went from {nose[0]:+.0f} to {nose[1]:+.0f} deg and rose faster and faster, from "
            f"{first:.0f} to {last:.0f} deg/s. A plane that is balanced and has its elevator the right way round drops its nose "
            "then, also in a stall. So either the elevator (or elevons) works backwards, or the centre of gravity is too "
            "far back for the wing alone."
            + (" In a hover neither shows: the lift motors hold the pitch." if quadplane else ""),
            recommendation="On the ground in FBWA, lift the nose: the elevator (both elevons) must go down; if it goes up, flip "
            "SERVOn_REVERSED on that output. Then balance the aircraft at the centre of gravity its maker or the wing's "
            "geometry gives, and only then "
            + (
                "try the transition again, high enough to switch back to QHOVER."
                if quadplane
                else "fly again: a glide with hands off shows whether it holds its nose."
            ),
            time_start_s=iv.start_s,
            time_end_s=iv.end_s,
            message_types=["AETR", "IMU", "ATT", *(["QTUN"] if quadplane else [])],
            samples={"nose_rate_start_dps": round(float(first)), "nose_rate_end_dps": round(float(last))},
        )
    return None


def _stall_bounds(
    log: FlightLog, vmin_name: str, vmin: float, slowest: float, during: np.ndarray
) -> tuple[float, float, bool]:
    """(g the wing carried at the times ``during``, g it can carry at ``slowest``, whether AIRSPEED_MIN is too much of a guess to say so)."""
    ti, lift = log.series("IMU", "AccZ", min(log.instances("IMU"), default=None))
    carried = float(np.median(np.abs(np.interp(during, ti, lift)))) / GRAVITY_MSS if ti.size else np.nan
    factory = log.param_defaults().get(vmin_name, AIRSPEED_MIN_FACTORY)
    return carried, (slowest / vmin) ** 2, vmin == factory and slowest < FACTORY_SPEED * vmin


def _nose_falls_finding(log: FlightLog) -> Finding | None:
    """Plane: far above its stall speed the nose drops while the elevator is held up."""
    vmin_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin = log.params.get(vmin_name)
    if log.meta.vehicle_kind != "plane" or not vmin or not log.has_all("AETR", "ATT", "GPS"):
        return None
    if log.params.get("Q_TAILSIT_ENABLE") or log.params.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS:
        return None
    ta, elev = log.series("AETR", "Elev")
    ti, gyro = log.series("IMU", "GyrY", min(log.instances("IMU"), default=None))
    tt, (pitch, demand) = log.series_many("ATT", ["Pitch", "DesPitch"])
    if min(ta.size, ti.size, tt.size) < 2:
        return None
    t = np.arange(max(ta[0], ti[0]), min(ta[-1], ti[-1]), NOSE_STEP_S)
    flying = log.flying_mask(t)
    if flying is None or t.size < 5:
        return None
    up = np.interp(t, ta, elev) / ELEV_FULL
    rate = np.convolve(np.degrees(np.interp(t, ti, gyro)), np.ones(5) / 5, "same")
    speed, source, types = _plane_speed(log, t)
    falling = flying & ~vtol_motors_on(log, t) & ~log.mode_mask(t, PLANE_NO_TARGET_MODES)
    falling &= (up >= DIVE_OUT) & (rate <= -DIVE_MIN_DPS) & (speed >= DIVE_SPEED * vmin)
    if types == ["ARSP"]:  # a blocked tube reads fast in a stall: GPS less wind has to agree
        second, _, others = _plane_speed(log, t, use_sensor=False)
        if others == ["GPS"]:
            return None
        falling &= second >= DIVE_SPEED * vmin
        source, types = f"{source}, and GPS less the wind ({others[1]}) agrees", [*types, *others]
    for iv in intervals_above(t, falling.astype(float), 0.5, DIVE_S):
        nose, asked = (np.interp([iv.start_s, iv.end_s], tt, v) for v in (pitch, demand))
        if nose[0] - nose[1] < DIVE_DEG or asked[1] < nose[1] + DIVE_DEG:
            continue
        held = (t >= iv.start_s) & (t <= iv.end_s)
        no_wind = types == ["GPS"]
        slowest = float(np.nanmin(speed[held]))
        carried, could, guess = _stall_bounds(log, vmin_name, vmin, slowest, t[held])
        heavy = carried >= could
        return make_finding(
            "calibration",
            Severity.WARN if no_wind or guess or heavy else Severity.CRITICAL,
            NOSE_FALLS_TITLE,
            f"From t={iv.start_s:.1f}s the autopilot held the elevator up (AETR.Elev, a median {float(np.median(up[held])) * 100:.0f}% of "
            f"full travel), yet within {iv.duration_s:.1f} s the nose fell from {nose[0]:+.0f} to {nose[1]:+.0f} deg, with "
            f"{asked[1]:+.0f} deg demanded. The plane flew at {slowest:.0f} m/s or more, {vmin_name} is {vmin:.0f} m/s: "
            + (
                "a speed over the ground, so rule out a strong tailwind first. Otherwise this is no stall, and the elevator"
                if no_wind
                else f"but the wing carried {carried:.1f} g and can carry {could:.1f} g at that speed, so it may have stalled in the "
                "pull-up. Otherwise the elevator"
                if heavy
                else "but that is the firmware's own value, not one measured on this plane. If this plane stalls near the speed it flew, "
                "this was a stall. Otherwise the elevator"
                if guess
                else "far too fast for a stall. So the elevator"
            )
            + " did not do what it was told: a servo, horn or linkage that let go or stalled against the air, a surface or "
            f"tail that bends or broke off, or an elevator that works backwards. The speed is {source}.",
            recommendation="Hold the elevator and try to turn it by hand against its servo: horn, linkage and hinge must not give, and "
            "the servo must have the torque for the plane's top speed. Then lift the nose on the ground in FBWA: the elevator must "
            "go down. Look for the first broken part in the wreck at the elevator and its servo.",
            time_start_s=iv.start_s,
            time_end_s=iv.end_s,
            message_types=["AETR", "IMU", "ATT", *types],
            samples={"nose_start_deg": round(float(nose[0])), "nose_end_deg": round(float(nose[1]))},
        )
    return None


def _rolls_against_finding(log: FlightLog) -> Finding | None:
    """Plane: in wing-borne flight the roll grows faster the further the ailerons are held against it."""
    vmin_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin = log.params.get(vmin_name)
    if log.meta.vehicle_kind != "plane" or not vmin or not log.has_all("AETR", "ATT", "GPS"):
        return None
    if log.params.get("Q_TAILSIT_ENABLE") or log.params.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS:
        return None
    ta, ail = log.series("AETR", "Ail")
    ti, gyro = log.series("IMU", "GyrX", min(log.instances("IMU"), default=None))
    tt, roll = log.series("ATT", "Roll")
    if min(ta.size, ti.size, tt.size) < 2:
        return None
    t = np.arange(max(ta[0], ti[0]), min(ta[-1], ti[-1]), NOSE_STEP_S)
    flying = log.flying_mask(t)
    if flying is None or t.size < 5:
        return None
    out = np.interp(t, ta, ail) / 4500.0
    ts, scaler = log.series("AETR", "SS")
    small = np.clip(np.interp(t, ts, scaler), ROLL_SCALER_MIN, 1.0) if ts.size else np.ones(t.size)
    worth = np.minimum(np.abs(out) / small, 1.0)  # at least this share of full travel at SCALING_SPEED
    rate = np.convolve(np.degrees(np.interp(t, ti, gyro)), np.ones(5) / 5, "same")
    against = flying & ~vtol_motors_on(log, t) & (out * rate < 0)
    runs = intervals_above(t, against.astype(float), 0.5, ROLL_MIN_S)
    # The whole travel first: with a small scaler the share of it is reached before the roll has grown.
    for iv, travel in product(runs, (np.abs(out), worth)):
        a, b = np.searchsorted(t, [iv.start_s, iv.end_s])
        full = a + int(np.argmax(travel[a : b + 1] >= ROLL_AIL_TO))
        if travel[full] < ROLL_AIL_TO or abs(out[a]) > ROLL_AIL_FROM or t[full] - t[a] < ROLL_MIN_S:
            continue
        rates = np.abs(rate[a : full + 1])
        if rates[-1] - rates[0] < ROLL_GAIN_DPS or rates[-1] < ROLL_PEAK_SHARE * rates.max():
            continue
        speed, source, types = _plane_speed(log, t[a : full + 1])
        if not np.nanmin(speed) >= vmin:
            continue  # too slow, or unknown: the wing may simply have stalled
        bank = np.interp([t[a], t[full]], tt, roll)
        if abs(bank[1]) < ROLL_BANK_DEG or bank[1] * rate[full] < 0:
            continue
        want = np.interp(tt, *log.series("ATT", "DesRoll"))
        # MANUAL and ACRO write the roll itself as the target, and lift motors level a plane without its ailerons.
        off = (
            (np.abs(wrap_180(roll - want)) > ROLL_BACK_DEG)
            | log.mode_mask(tt, PLANE_NO_TARGET_MODES)
            | vtol_motors_on(log, tt)
        )
        back = [
            s
            for s in tt[(tt > t[full]) & (tt <= t[full] + ROLL_BACK_S) & ~off]
            if tt[-1] >= s + 1.0 and not off[(tt >= s) & (tt <= s + 1.0)].any()
        ]
        if back and bool(log.flying_mask(np.array([back[0] + 1.0]))[0]):  # type: ignore[index]
            continue
        # Nor does a plane with reversed ailerons fly on for ROLL_FLOWN_S on its wing alone, unless in MANUAL, where the stick
        # drives the servo and may be reversed as well.
        later = (tt > t[full] + ROLL_BACK_S) & (tt <= t[full] + ROLL_BACK_S + ROLL_FLOWN_S)
        level = (
            np.asarray(log.flying_mask(tt), dtype=bool)
            & (np.abs(roll) < ROLL_BANK_DEG)
            & ~vtol_motors_on(log, tt)
        )
        level &= ~log.mode_mask(tt, {0})
        if tt[-1] >= t[full] + ROLL_BACK_S + ROLL_FLOWN_S and later.any() and level[later].all():
            continue
        no_wind = types == ["GPS"]
        return make_finding(
            "calibration",
            Severity.WARN if no_wind else Severity.CRITICAL,
            ROLLS_AGAINST_TITLE,
            f"From t={t[a]:.1f}s the plane rolled one way while the ailerons were held the other way (AETR.Ail against "
            f"IMU.GyrX). As they went from {abs(out[a]) * 100:.0f}% to {abs(out[full]) * 100:.0f}% of their travel within "
            f"{t[full] - t[a]:.1f} s"
            + (
                f" (at that speed, {1 / small[full]:.1f} times SCALING_SPEED by AETR.SS, the same travel gives {1 / small[full] ** 2:.0f} times the force)"
                if abs(out[full]) < ROLL_AIL_TO
                else ""
            )
            + f", the roll got faster and not slower, from {rates[0]:.0f} to {rates[-1]:.0f} deg/s (bank "
            f"{bank[0]:+.0f} to {bank[1]:+.0f} deg). The plane flew at {np.nanmin(speed):.0f} m/s or more, {vmin_name} is "
            f"{vmin:.0f} m/s. "
            + (
                "That is a speed over the ground: with a tailwind the wing may simply have stalled, so look at that first. "
                "If the air speed was high enough, the ailerons (or elevons) work"
                if no_wind
                else "So the ailerons (or elevons) work"
            )
            + " backwards, or they are loose, or so soft that the air "
            f"bends or breaks them or the wing at that speed; only a wing that stalls well above {vmin_name} looks the same. The speed "
            f"is {source}.",
            recommendation="On the ground in FBWA, bank the plane right: the right aileron must go down and the left one up; if "
            "not, flip SERVOn_REVERSED on those outputs, then correct RCn_REVERSED so that the stick still works in "
            "MANUAL. Then hold each surface and try to turn it by hand against its servo: horn, linkage and hinge must not "
            "give, and the wing must not twist.",
            time_start_s=float(t[a]),
            time_end_s=iv.end_s,
            message_types=["AETR", "IMU", "ATT", *types],
            samples={
                "roll_rate_start_dps": round(float(rates[0])),
                "roll_rate_end_dps": round(float(rates[-1])),
            },
        )
    return None


def _roll_unanswered_finding(log: FlightLog) -> Finding | None:
    """Plane: the ailerons are held over for seconds and the bank does not move the way they ask."""
    vmin_name = log.param_name("AIRSPEED_MIN", "ARSPD_FBW_MIN")
    vmin = log.params.get(vmin_name)
    if log.meta.vehicle_kind != "plane" or not vmin or not log.has_all("AETR", "ATT", "GPS"):
        return None
    if log.params.get("Q_TAILSIT_ENABLE") or log.params.get("Q_FRAME_CLASS") == TAILSITTER_FRAME_CLASS:
        return None
    ta, ail = log.series("AETR", "Ail")
    tt, (roll, want) = log.series_many("ATT", ["Roll", "DesRoll"])
    if min(ta.size, tt.size) < 2:
        return None
    t = np.arange(max(ta[0], tt[0]), min(ta[-1], tt[-1]), NOSE_STEP_S)
    flying = log.flying_mask(t)
    if flying is None or t.size < 5:
        return None
    out = np.interp(t, ta, ail) / 4500.0
    speed, source, types = _plane_speed(log, t)
    ts, scaler = log.series("AETR", "SS")
    small = (
        np.interp(t, ts, scaler)
        if ts.size
        else log.params.get("SCALING_SPEED", 0.0) / np.maximum(np.nan_to_num(speed), 1.0)
    )
    small = np.where(small > 0.0, np.clip(small, ROLL_SCALER_MIN, 1.0), 1.0)
    # The bank without its jumps from 180 to -180 deg.
    bank = np.interp(t, tt, np.degrees(np.unwrap(np.radians(roll))))
    error = wrap_180(np.interp(t, tt, np.degrees(np.unwrap(np.radians(want)))) - bank)
    # MANUAL and ACRO have no bank to reach; STABILIZE and TRAINING level the wings unless the stick moves the output itself.
    held = flying & ~vtol_motors_on(log, t) & ~log.mode_mask(t, {0, 4}) & (speed >= vmin)
    held &= (np.abs(out) >= UNANSWERED_OUT) & (np.abs(out) / small >= ROLL_AIL_TO)
    runs = []
    for side in (1.0, -1.0):
        toward = held & (out * side > 0)
        for asked, least in (
            (toward & (error * side >= UNANSWERED_ERR_DEG), UNANSWERED_S),
            (toward, UNANSWERED_OVER_S),
        ):
            for iv in intervals_above(t, asked.astype(float), 0.5, least):
                a, b = np.searchsorted(t, [iv.start_s, iv.end_s])
                moved = float(bank[b] - bank[a]) * side
                if abs(float(wrap_180(bank[a : a + 1])[0])) >= 90.0:
                    continue  # on its back already: 37840_0 lay so after its crash
                if (
                    least == UNANSWERED_S and moved <= UNANSWERED_DPS * iv.duration_s
                ) or moved <= -UNANSWERED_OVER_DEG:
                    runs.append((a, b, moved))
    if not runs:
        return None
    a, b, moved = min(runs, key=lambda r: r[2])
    during = (t >= t[a]) & (t <= t[b])
    slowest = float(np.nanmin(speed[during]))
    carried, could, guess = _stall_bounds(log, vmin_name, vmin, slowest, t[during])
    no_wind = types == ["GPS"]
    no_stall = not no_wind and not guess and slowest >= DIVE_SPEED * vmin and carried < could
    sensor = types == ["ARSP"]
    if no_stall and sensor:  # a blocked tube reads fast in a stall: GPS less wind has to agree
        second, _, others = _plane_speed(log, t[during], use_sensor=False)
        backed = float(np.min(np.nan_to_num(second)))
        no_stall = others != ["GPS"] and backed >= DIVE_SPEED * vmin and carried < (backed / vmin) ** 2
        if no_stall:
            source, types = f"{source}, and GPS less the wind ({others[1]}) agrees", [*types, *others]
    used, fast = float(np.median(np.abs(out[during]))), 1 / float(np.median(small[during]))
    start, end = (float(wrap_180(bank[k : k + 1])[0]) for k in (a, b))
    times = len({run[0] for run in runs})
    # The furthest it went against them, and whether they brought it back after all.
    side = 1.0 if out[a] > 0 else -1.0
    worst = a + int(np.argmin(bank[a : b + 1] * side))
    swing = float(bank[a] - bank[worst]) * side
    swung = moved > -ROLL_BANK_DEG and swing >= max(ROLL_BACK_DEG, ROLL_BACK_DEG - moved)
    later = (t > t[worst]) & (t <= t[b] + ROLL_BACK_S)
    back = swung and bool(intervals_above(t[later], -np.abs(error[later]), -ROLL_BACK_DEG, 1.0))
    return make_finding(
        "calibration",
        # A speed worked out from a wind estimate can be off, most of all soon after take-off.
        Severity.CRITICAL if no_stall and sensor and moved <= -ROLL_BANK_DEG else Severity.WARN,
        UNANSWERED_TITLE,
        f"From t={t[a]:.1f}s the ailerons were held to the {'right' if out[a] > 0 else 'left'} for {t[b] - t[a]:.1f} s, at a median "
        f"{used * 100:.0f}% of their travel (AETR.Ail)"
        + (
            f" (at that speed, {fast:.1f} times SCALING_SPEED, the same travel gives {fast**2:.0f} times the force)"
            if used < ROLL_AIL_TO
            else ""
        )
        + ". In that time the plane "
        + (
            f"rolled {-moved:.0f} deg the other way"
            if round(moved) < 0
            else f"rolled only {abs(moved):.0f} deg the way they ask"
        )
        + f", from {start:+.0f} to {end:+.0f} deg of bank."
        + (
            f" In between it went {swing:.0f} deg against them, to {float(wrap_180(bank[worst : worst + 1])[0]):+.0f} deg."
            if swung
            else ""
        )
        + (
            " Then they brought it to its target after all, so a gust or a wake that was stronger for a moment fits as well."
            if back
            else ""
        )
        + (f" The log has {times} such moments." if times > 1 else "")
        + f" The plane flew at {slowest:.0f} m/s or more, {vmin_name} is {vmin:.0f} m/s; the speed is {source}. "
        + (
            f"The wing carried {carried:.1f} g and can carry {could:.1f} g at that speed, so it had not stalled. The ailerons (or elevons)"
            if no_stall
            else "Two faults look like this and the log does not tell them apart: a wing that stalled (too slow for its bank and weight"
            + (", with a tailwind in the ground speed" if no_wind else "")
            + "), and ailerons (or elevons) that"
        )
        + " did not do what they were told: a servo without power or with a loose plug, a horn or linkage that came off, a surface that "
        "bends in the air or has too little travel, or a wing that is damaged, twisted or heavy on one side."
        + (
            " A SCALING_SPEED far below the speed flown keeps the travel this small as well."
            if used < ROLL_AIL_TO
            else ""
        ),
        recommendation="On the ground in FBWA, bank the plane by hand: both ailerons must move fully against it. Hold each surface and "
        "try to turn it by hand: servo, horn and linkage must not give. Wiggle the servo plugs while the surfaces move, and measure the "
        "servo supply under load. Then check the wing for damage and twist, and the balance from side to side."
        + ("" if no_stall else f" Check that {vmin_name} is 20% above the speed at which this plane stalls."),
        time_start_s=float(t[a]),
        time_end_s=float(t[b]),
        message_types=["AETR", "ATT", *(["IMU"] if no_stall else []), *types],
        samples={"bank_start_deg": round(start), "bank_end_deg": round(end), "times": times},
    )


def _rudder_reversed_finding(log: FlightLog) -> Finding | None:
    """Plane: the yaw acceleration opposes the rudder demand all flight."""
    p = log.params
    has_rudder = any(
        k.startswith("SERVO") and k.endswith("_FUNCTION") and v in RUDDER_FUNCTIONS for k, v in p.items()
    )
    if log.meta.vehicle_kind != "plane" or not has_rudder or not log.has("GPS"):
        return None
    ta, (ail, elev, rudd) = log.series_many("AETR", ["Ail", "Elev", "Rudd"])
    imu, gps = log.instances("IMU"), log.instances("GPS")
    ti, gyro_z = log.series("IMU", "GyrZ", imu[0] if imu else None)
    tg, speed = log.series("GPS", "Spd", gps[0] if gps else None)
    if min(ta.size, ti.size, tg.size) < 2:
        return None
    t = np.arange(max(ta[0], ti[0]), min(ta[-1], ti[-1]), RUDDER_LAG_S)
    flying = log.flying_mask(t)
    if flying is None or t.size < 3:
        return None
    flying = flying & (np.interp(t, tg, speed) > RUDDER_MIN_SPEED_MS)
    use = flying[:-1] & flying[1:]
    if int(use.sum()) * RUDDER_LAG_S < RUDDER_MIN_FLIGHT_S:
        return None

    def fast(v: np.ndarray) -> np.ndarray:
        """The part of a signal between 0.15 s and 2 s."""
        v = np.convolve(v, np.ones(3) / 3, "same")
        return v - np.convolve(v, np.ones(41) / 41, "same")

    rate = np.interp(t, ti, gyro_z)
    accel = fast(np.gradient(rate, RUDDER_LAG_S))[1:][use]
    demand, *others = (fast(np.interp(t, ta, v))[:-1][use] for v in (rudd, ail, elev))
    others.append(fast(rate)[:-1][use])
    if demand.std() == 0 or accel.std() == 0:
        return None
    corr = float(np.corrcoef(demand, accel)[0, 1])
    rest = np.vstack([*others, np.ones(demand.size)]).T
    own = demand - rest @ np.linalg.lstsq(rest, demand, rcond=None)[0]
    if own.var() < RUDDER_OWN_SHARE * demand.var():
        return None  # the rudder only follows the aileron: its effect and adverse yaw are one signal
    design = np.vstack([demand, *others, np.ones(demand.size)]).T
    coef = np.linalg.lstsq(design, accel, rcond=None)[0]
    alone = float(coef[0] * demand.std() / accel.std())
    if corr > RUDDER_AGAINST or alone > RUDDER_AGAINST_ALONE:
        return None
    return make_finding(
        "calibration",
        Severity.CRITICAL,
        RUDDER_REVERSED_TITLE,
        f"Over {use.sum() * RUDDER_LAG_S:.0f} s of flight the nose accelerated away from the side the autopilot asked the "
        f"rudder for (correlation {corr:+.2f} at {RUDDER_LAG_S * 1000:.0f} ms, {alone:+.2f} with the aileron, elevator and "
        "yaw-rate effects removed; a rudder that works is positive). Every coordination and yaw-damping command then "
        "pushes the nose the wrong way: turns tighten or slip and can end in a roll the ailerons cannot stop.",
        recommendation="On the ground, hold right rudder in MANUAL and then the roll stick right in FBWA (with "
        "KFF_RDDRMIX above 0): the rudder's trailing edge must move right both times. If it moves left, flip "
        "SERVOn_REVERSED on the rudder output (on a V-tail, both ruddervators must deflect the right way for elevator "
        "and for rudder); the transmitter's channel reverse only hides it in MANUAL.",
        time_start_s=float(t[:-1][use][0]),
        time_end_s=float(t[:-1][use][-1]),
        message_types=["AETR", "IMU", "GPS", "PARM"],
        samples={"rudder_yaw_correlation": round(corr, 2), "rudder_yaw_effect": round(alone, 2)},
    )


def _true_over_indicated(log: FlightLog, t: np.ndarray) -> np.ndarray | None:
    """True over indicated airspeed at each ``t``: CTUN.E2T, before Plane 4.1 from the barometer; None without either."""
    ratio = _held(log, "CTUN", "E2T", t)
    if np.isfinite(ratio).any():
        return np.where(np.isfinite(ratio) & (ratio >= 1.0), ratio, 1.0)
    baro = min(log.instances("BARO"), default=None)
    ground = "GndTemp" if "GndTemp" in log.fields("BARO") else "Temp"
    pressure, alt, warm = (_held(log, "BARO", f, t, baro) for f in ("Press", "Alt", ground))
    kelvin = np.minimum(warm, BARO_TEMP_MAX_C) + 273.15 - ISA_LAPSE_K_M * alt
    ok = (pressure > BARO_MIN_PA) & (kelvin > 200.0)
    if not ok.any():
        return None
    density = np.where(ok, pressure, np.nan) / (ISA_GAS_CONSTANT * kelvin)
    result: np.ndarray = np.sqrt(SSL_AIR_DENSITY / density)
    return result


def _airspeed_factor(
    air: np.ndarray, heading: np.ndarray, ground: np.ndarray, course: np.ndarray
) -> tuple[float, float, float, float]:
    """(factor, wind north, wind east, m/s left over): the speed over the ground is the airspeed along the nose, times the
    factor, plus one steady wind."""
    one, none = np.ones(air.size), np.zeros(air.size)
    parts = np.vstack(
        [
            np.column_stack([air * np.cos(heading), one, none]),
            np.column_stack([air * np.sin(heading), none, one]),
        ]
    )
    seen = np.concatenate([ground * np.cos(course), ground * np.sin(course)])
    (factor, north, east), *_ = np.linalg.lstsq(parts, seen, rcond=None)
    return (
        float(factor),
        float(north),
        float(east),
        float(np.std(seen - parts @ np.array([factor, north, east]))),
    )


def _airspeed_changed_finding(number: int, t: np.ndarray, halves: list[float]) -> Finding:
    name = "ARSPD_RATIO" if number == 1 else f"ARSPD{number}_RATIO"
    return make_finding(
        "calibration",
        Severity.WARN,
        f"Airspeed sensor {number} changed its reading in flight",
        f"Against the speed over the ground and one steady wind (GPS.Spd and GCrs, ATT.Yaw, ARSP.Airspeed with the air density "
        f"taken out) the airspeed has to be multiplied by {halves[0]:.2f} in the first half of the flight on the wing and by "
        f"{halves[1]:.2f} in the second. A wrong {name} is off by one factor all flight long, so this is not the ratio: the "
        "sensor or its tube changed. A blocked, wet, bent or slipped-off tube does that, and so does a sensor whose zero drifts. "
        "Whatever flew by it (speed limits, TECS, the surface scaling, stall protection) had a wrong speed from then on.",
        recommendation=f"Leave {name} alone. Check the pitot tube and both hoses for water, dirt, kinks and a loose end, then "
        "blow gently at the tube on the ground and watch whether the reading rises and comes back to zero. Replace the sensor if it does not.",
        time_start_s=float(t[0]),
        time_end_s=float(t[-1]),
        message_types=["ARSP", "GPS", "ATT"],
        samples={
            "sensor": float(number),
            "airspeed_factor_first_half": round(halves[0], 2),
            "airspeed_factor_second_half": round(halves[1], 2),
        },
    )


def _airspeed_scale_finding(log: FlightLog) -> Finding | None:
    """Plane: over turns to every side the airspeed sensor reads a constant factor off the speed GPS saw, less the wind."""
    if log.meta.vehicle_kind != "plane" or not log.has_all("ARSP", "GPS", "ATT"):
        return None
    receiver = min(log.instances("GPS"), default=None)
    t, (ground, course) = log.series_many("GPS", ["Spd", "GCrs"], receiver)
    tt, (roll, yaw) = log.series_many("ATT", ["Roll", "Yaw"])
    flying = log.flying_mask(t)
    if t.size < 2 or tt.size < 2 or flying is None:
        return None
    wing = flying & ~vtol_motors_on(log, t) & (ground > ELEV_MIN_SPEED_MS)
    wing &= np.abs(np.interp(t, tt, roll)) < NOSE_BANK_DEG
    heading = np.interp(t, tt, np.unwrap(np.radians(yaw)))
    dense = _true_over_indicated(log, t)
    if dense is None:
        return None
    _, primaries = log.series("ARSP", "Pri" if "Pri" in log.fields("ARSP") else "Primary")
    primary = int(np.median(primaries)) if primaries.size else int(log.params.get("ARSPD_PRIMARY", 0))
    sensors: list[int | None] = [*log.instances("ARSP")] or [None]
    for sensor in sensors:
        air = _held(log, "ARSP", "Airspeed", t, sensor) * dense
        use = wing & np.isfinite(air) & (air > SCALE_MIN_AIR_MS) & np.isfinite(course)
        seconds = float(np.minimum(np.diff(t), 1.0)[use[1:]].sum())
        sides = np.unique(np.degrees(heading[use]) % 360 // 30).size
        if seconds < SCALE_MIN_S or sides < SCALE_SIDES:
            continue
        factor, north, east, spread = _airspeed_factor(
            air[use], heading[use], ground[use], np.radians(course[use])
        )
        if abs(factor - 1.0) < SCALE_OFF or spread > SCALE_SPREAD_MS:
            continue
        halves = [
            _airspeed_factor(air[i], heading[i], ground[i], np.radians(course[i]))[0]
            for i in np.array_split(np.flatnonzero(use), 2)
        ]
        if min(halves) > 0 and max(halves) / min(halves) >= SCALE_CHANGED:
            return _airspeed_changed_finding((sensor or 0) + 1, t[use], halves)
        number = (sensor or 0) + 1
        name = "ARSPD_RATIO" if number == 1 else f"ARSPD{number}_RATIO"
        ratio = log.params.get(name)
        odd = ratio is not None and not RATIO_NORMAL[0] <= ratio * factor**2 <= RATIO_NORMAL[1]
        # USE 2 is "only when throttle = 0", and the autopilot flies by the primary sensor alone.
        used = (
            number == primary + 1
            and log.params.get("ARSPD_USE" if number == 1 else f"ARSPD{number}_USE") == 1
        )
        return make_finding(
            "calibration",
            Severity.WARN,
            f"Airspeed sensor {number} reads about {abs(1.0 / factor - 1.0) * 100:.0f}% too {'low' if factor > 1 else 'high'}",
            f"Over {seconds:.0f} s on the wing, with headings to {sides} of 12 sides, the speed over the ground fits the airspeed along the "
            f"nose times {factor:.2f} plus one steady wind of {math.hypot(north, east):.1f} m/s (GPS.Spd and GCrs, ATT.Yaw, "
            f"ARSP.Airspeed with the air density taken out; {spread:.1f} m/s left over). A right sensor gives 1.0. "
            + (
                "The autopilot flew by this reading: its speed limits, the height and throttle control (TECS) and the surface "
                "scaling are all off by that much."
                if used
                else "This was not the airspeed the autopilot flew by. With it in use it would fly at the wrong speed, and TECS and "
                "the surface scaling would act on it."
            ),
            recommendation=(
                f"An ARSPD_RATIO is normally between {RATIO_NORMAL[0]:g} and {RATIO_NORMAL[1]:g}, so look for a leaking "
                "hose or a tube in disturbed air first, then calibrate the sensor: "
                if odd
                else "Calibrate the sensor before relying on it: "
            )
            + (
                f"{name} is {ratio:.2f} and the flight asks for about {ratio * factor**2:.2f}. "
                if ratio
                else ""
            )
            + "Set the zero offset on the ground with the tube covered from the wind, then fly circles with ARSPD_AUTOCAL=1."
            + (
                ""
                if odd
                else " If the ratio lands far from 2, look for a leaking hose or a tube in disturbed air first."
            ),
            time_start_s=float(t[use][0]),
            time_end_s=float(t[use][-1]),
            message_types=["ARSP", "GPS", "ATT"],
            samples={"sensor": float(number), "airspeed_factor": round(float(factor), 2)},
        )
    return None


def _elevator_offset_finding(log: FlightLog) -> Finding | None:
    """Plane: level flight takes most of the elevator to one side."""
    if log.meta.vehicle_kind != "plane" or not (log.has("AETR") and log.has("ATT")):
        return None
    t, elev = log.series("AETR", "Elev")
    ta, (roll, pitch, demand) = log.series_many("ATT", ["Roll", "Pitch", "DesPitch"])
    ts, speed = log.series("GPS", "Spd", min(log.instances("GPS"), default=None))
    flying = log.flying_mask(t)
    if t.size < 2 or ta.size < 2 or ts.size < 2 or flying is None:
        return None
    level = flying & ~vtol_motors_on(log, t) & (np.interp(t, ts, speed) > ELEV_MIN_SPEED_MS)
    level &= np.abs(np.interp(t, ta, roll)) < ELEV_LEVEL_DEG
    level &= np.abs(np.interp(t, ta, pitch)) < ELEV_LEVEL_DEG
    level &= np.abs(np.interp(t, ta, pitch - demand)) < ELEV_LEVEL_DEG / 2
    level &= np.isfinite(elev)
    climbs = log.series("GPS", "VZ", min(log.instances("GPS"), default=None))
    if climbs[0].size > 1:
        level &= np.abs(np.interp(t, *climbs)) < ELEV_CLIMB_MS  # a glide is not level flight
    seconds = float(level.sum()) * float(np.median(np.diff(t)))
    if seconds < ELEV_MIN_S:
        return None
    share = elev[level] / ELEV_FULL
    offset, spread = float(np.median(share)), float(np.subtract(*np.percentile(share, [75, 25])))
    if abs(offset) < ELEV_OFFSET or spread > ELEV_SPREAD:
        return None
    side, other = ("up", "down") if offset > 0 else ("down", "up")
    return make_finding(
        "calibration",
        Severity.WARN,
        f"Elevator held {abs(offset) * 100:.0f}% {side} in level flight: pitch neutral is off",
        f"In {seconds:.0f} s of level flight on the wing, on its pitch demand, the plane needed a median {abs(offset) * 100:.0f}% of "
        f"full {side} elevator (AETR.Elev), and half of the samples lie within {spread * 100:.0f}% of travel. A trimmed plane "
        f"flies level with the surface near the middle. Only {100 - abs(offset) * 100:.0f}% is left to pitch {side}, and "
        "until the integrator has built this offset up, as after a transition or a mode change, the nose goes "
        f"{other}.",
        recommendation=f"Set the neutral of the elevator (or of both V-tail or elevon surfaces) further {side}: adjust the linkage "
        "or SERVOn_TRIM, or fly with SERVO_AUTO_TRIM on. Check the centre of gravity and the angle of the tail first. A flying wing whose "
        "profile needs raised elevons is built that way; leave it.",
        time_start_s=float(t[level][0]),
        time_end_s=float(t[level][-1]),
        message_types=["AETR", "ATT"],
        samples={"elevator_share": round(offset, 2), "spread": round(spread, 2), "level_s": round(seconds)},
    )
