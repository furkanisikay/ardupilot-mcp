# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `attitude`: "Position hold swings up": Loiter, PosHold or Brake moves the lean target from side to side, further each time, with the stick at rest and the
  craft following. The velocity controller is named with its gains, also when it lasted only seconds (forum logs 114677, 75213, 145555).
- `attitude`: the velocity-loop findings say when the EKF took its speed from optical flow at that time (forum log 102698).
- `vibration` (Copter): vertical vibration that grows with the speed is told with its level in the hover and in fast flight. It is a warning when the
  median in fast flight is above 30 m/s^2, however short that was (forum log 13607).
- `attitude`: a heading lost right over the mission's region of interest says that the heading target itself jumped (forum log 133473).
- `param_audit`: a roll or pitch rate gain above the documented range (0.5) is a warning now, not a note (forum log 32272).
- **A compass that the autopilot never found** (every COMPASS_DEV_ID 0, no compass data) is told as such in the setup lines, as a finding of its own on a
  copter or helicopter, and as the reason for "Compass not healthy" and for a refused position mode, with its two I2C wires to check (forum log 117116).
- `ekf`: **a plane without a compass whose heading said that it flew backwards**: the heading drifted off on a long straight leg, and the rejected GPS is a
  consequence of it (forum logs 74035, 73868 and 98076).
- `events`: a refused mode names in its title what the position lacked, and a refused AUTO on Copter up to 3.6 what it needs: a position and a stored
  mission (forum log 60087).
- `prearm`: "GPS 1: not healthy" with **GPS_PRIMARY on a receiver that is switched off** names that setting, not the wiring, and a position that
  EK3_SRC1_POSXY 0 keeps from the EKF names that one (forum log 133536).
- `gps`: **the GPS gave no heading while armed, and the EKF takes its heading from it** (EK3_SRC1_YAW 2 or 3, longer than the 10 s EKF3
  waits; forum log 74197). An unhealthy compass that is switched off is no longer sent to repair.
- `integrity`: a recording that stops in the air under control quotes the board's 5 V supply (forum log 63350: 4.69 V).
- `config`: "No battery monitor configured" no longer comes when a later monitor (BATT2_MONITOR to BATT9_MONITOR) measures the pack.
- EKF rejections name two receivers that lost their fix together once, not with the same sentence twice. Q_FRAME_CLASS 0 is a quad and
  no unusual setting.
- `sensors`: **Optical flow scale too large**: the flow sensor shows more than the craft's own turning on both axes; the report gives the
  FLOW_FXSCALER and FLOW_FYSCALER that correct it (forum logs 102698, 116877, 118260 and three more).
- `param_audit`: **MOT_PWM_MIN far over 1000** (forum log 70128), **a negative MOT_THST_EXPO** (forum log 42348) and **a batch log from before
  the filters**, which cannot show the notch at work (forum log 74340). MOT_SPIN_MIN from 0.20 on is named when a motor sat on it for a
  fifth of the flight (forum log 134455). The notch that does not track is
  told with its frequency.
- `rcin`: **a stick that never gives its full calibrated travel**, as with dual rates in the transmitter, with the bank FBWA can still ask for
  (forum log 63452).
- `gps`: a heading that the GPS stopped giving is a note when the EKF still agreed with it as it came back (forum log 71308), and is judged by the source set
  in use, on EKF3 only.
- `rcin`: "Motors at idle in the air" is a warning when the copter caught itself, also shortly before a landing, and is not said of a craft that had turned over
  before its motors stopped (forum log 31874).
- `firmware`, `events`: an EKF variance that came after the flight no longer reads as one from before the takeoff (forum log 141707), and the EKF failsafe raised with it
  is a note as well (forum log 71545).
- `ekf`: the plane whose heading said that it flew backwards is told when the EKF had just aligned that heading (forum log 98076).
- `events`: a position mode refused on optical flow alone points to the flow sensor, not to EK3_SRC1_POSXY.
- `param_audit`: a copter that sinks at each switch from Stabilize into a height-holding mode because the throttle stick stands below THR_DZ
  (forum logs 83397, 130747).
- `power`: a supply of the peripheral ports in overcurrent from the first record on, with the GPS and the compass silent, is a finding (forum log 66506).
- `rcin`: a receiver that has never given a pulse is not lost: a mission flown without one no longer reads as an "RC signal loss" (forum log 74371).
- `prearm`: an "After-flight" refusal says that no flight followed (forum log 118894).
- `rcin`: "RC signal loss" says that without the radio failsafe the firmware took 0 us for the sticks, and blames the mode channel only for a mode that the
  radio chose (forum log 26036).
- `events`: AutoTune that gave no twitch because a stick was off its centre says which stick, the throttle included, from 20 s on (forum logs 131181, 98493,
  61382, 30683).
- `prearm`: a message that came once the last flight was over, with the vehicle still armed, is an "After-flight" and no "Startup" one (forum log 53229).
- `prearm`: "radio min too high" and "radio max too low" name the RCx value and the bound of the firmware. `timing`: the pause while a ground
  station downloads a log is no longer a stalled main loop. A Copter 3 log recorded while disarmed that holds no arming is a log that never
  armed, so its EKF on the bench is not judged as in flight (forum log 44928).
- `param_audit`: the climb that stops at 0.7 times the rangefinder's maximum less 1 m is also found with EKx_GPS_TYPE 3 and no flow sensor, and on
  Copter 3.4, which logs the reading only in CTUN. "Rangefinder configured but no data logged" is no longer said there (forum log 10869).
- `calibration`: **negative COMPASS_DIA_X/Y/Z**, which turn the measured field round and the heading by about 180 degrees (forum logs 27480, 26675).
- `attitude`: a copter that **sinks at full throttle in a hard lean** is told, with its lean, speed and height loss; a warning from 10 m on (forum logs
  60077, 115598).
- `attitude`: a copter whose **rate controller output oscillates only in parts of the flight**, for example at speed, is a warning; the median over the
  flight hid it (forum log 104386).
- `attitude`: **turn rates that come too late for the angle gain** are a warning on any rate gain: gain times delay over pi / 2 cannot be stable (forum
  logs 40664, 90552).
- `events`: **an AutoTune that hardly tested anything** says what it waited for: a stick outside its dead zone, or a copter that never came to rest (forum
  logs 131743, 146483, 96277, 17593). **An angle P that AutoTune cut to half or less** is a warning, with the one-sided twitches behind it (forum
  logs 18457, 53734).
- `prearm`: "AutoTune: Twitch Size Determination Failed" and the other ways AutoTune gives up are explained, and a warning from the air is no longer
  called a pre-arm message (forum log 137245).
- `launch`: **an automatic take-off that noticed the throw and never started the motor** is reported with the condition that failed, TKOFF_THR_MINSPD or a
  "Bad launch AUTO" (forum logs 91664, 80437 and 123764). "Throw harder" was the wrong advice there.
- `gps`: a **position that drifts while the speed of the same receiver stands still**, in a mode that holds the position, so the craft follows it (forum
  log 58282); a warning when the receiver's own accuracy doubles meanwhile or the drift reaches 15 m.
- `esc`: **motors that send no speed over bidirectional DShot** although it is asked of their outputs, while others do; a warning when the notch follows
  these speeds (forum log 137549, an octocopter on a board that reads back four outputs only).
- `events`: a **motor interlock or emergency stop switch that kept the motors off** while the throttle was raised is a warning, with the channel that sets
  it and whether that channel ever moved (forum log 7716). Firmware up to 3.6 (CHn_OPT) is read too.
- `gps`: **two receivers that stop at the same moment** are reported as one fault of what they share, also when no compass stopped with them (forum log 18553).
- `power`: **a battery voltage that rises with the current** is a wrong reading, and is no longer judged against the failsafe levels (forum logs 27672, 39447).
- `sensors`: a barometer that jumps and that the firmware called unhealthy is a warning, counted from the arming on. The advice names the other devices on
  its bus (forum log 63992).
- `landing`: a flare that ballooned out of **a height that was already swinging on the approach** says so, with the climb rates, from the first swing on
  (forum log 13784, labelled with its TECS settings).
- `motors`: an imbalance is put down to **one spin direction** only when the diagonals lie further apart than the two motors of either one. One hot
  motor is called that, and no longer contradicts the yaw-spin finding that names it (forum log 83731).
- `attitude`: **a QuadPlane thrown over by turn-rate swings that grow** is reported as a growing oscillation also when it went too fast for four swings
  of the angle. The motor that stood at its maximum at the last peak is then a warning that names the swing, and its ESC, not a failed motor for certain
  (forum log 138573, fixed-wing ESCs on the lift motors).
- `sensors`: **an airspeed sensor in use that the firmware dropped once and flew on without** is reported with what it read against the GPS speed
  meanwhile (forum log 93970, 135 s). Until now only a sensor dropped twice or more was.
- `firmware`: the yaw-imbalance message of a helicopter says when **RTL stood over home and did not come down** because the heading stayed off
  (forum log 124060: 42 s).
- `events`, `firmware`: an arming by force names **what the arming checks had just refused with**, and a battery failsafe says when the craft was armed by
  force afterwards although the battery still stopped it (forum log 120347).
- `param_audit`: notches on every motor that are too wide are a **warning when the rate controller output also swung in that flight**, with the
  measured jump, also in a flight too short for the oscillation rule (forum log 104971: 17% over 8 s, logged at 10 Hz).
- **What the log shows and no finding said**:
  - `ekf`: the estimated height that leaves both the barometer and the GPS altitude while those two agree (forum log 18717); a height that runs away on
    the ground before arming, with the rangefinder offset that drives it (forum log 119838: 870 m); and a heading the EKF turned to the GPS track in
    flight although a compass was in use (forum log 108827: 152 deg).
  - `param_audit`: with the GPS as height source, how far the estimated height left the barometer in this flight (forum log 128829).
  - `attitude`: a plane's tracking failure says when the demand made the error, by a jump from one record to the next (forum log 141495) or by swings the
    plane followed late (forum log 13784). A loss of control says whether a motor, the aileron or the elevator was at its limit in its first second, and
    during AutoTune which gains it tried last (forum log 145446). The advice fits the kind of vehicle and points at the finding that explains the loss.
  - `motors`: "No lift-off at full throttle" says when the pack did not sag at all, so that the motors took no power, and when the outputs ran as plain PWM
    although MOT_PWM_TYPE asks for DShot (forum log 133986).
  - `baro`: a barometer that rises by metres as the motors stop under a craft that stands still (forum log 121399). The check now runs without a GPS
    too, for the parts that need none.
  - `ekf`: a rejected height names a barometer that stepped by itself at that moment (forum log 123961: 30 m in half a second).
  - `attitude`: a loss of control says when a stick had just gone far out from level flight and the craft went that way (forum logs 67656, 106039);
    a plane flown into the ground on a full nose-down stick
    is reported (forum log 87408); and a loss below AIRSPEED_MIN says that the plane can stall when the whole flight was that slow (forum log 63860).
  - `rcin`, `events`: RC glitches say how often the mode and arm switches jumped with them, and a disarm in the air that such a jump of the arm switch
    made is critical and says so (forum log 129676).
  - `events`: motor tests from a ground station, with the motor, its output, the time and the current, also in the summary (forum log 88454). `list_events` shows
    the arm/disarm switch among the AUXF records, and the throttle and seconds of a motor test.
  - `event_snapshot`: the airspeed column says when the autopilot does not use the sensor (ARSPD_USE 0; forum log 109568).
  - `motors`: a copter that does not lift off at full throttle and hardly draws current says that its motors were not loaded, when the current
    sensor can be believed (forum logs 123689, 134598).
- `gps`: **a note on how often the autopilot changed between two receivers in flight**, with how far apart they were at that moment (forum log 84593).
- `consequences`: an attitude finding on an axis without a rate integrator says how far that axis already hung off its target (forum log 98276).
- `thrust_loss`: **a fall toward the hardest-driven motor close to the ground, or with the opposite motor cut but not to idle**, is a warning: the
  rule for a weakening motor started at 2 m and wanted that motor at idle (forum logs 50593, 55598).
- `motors`: **a QuadPlane that hovers on more than half of its lift and touches a motor's maximum** gets the warning a copter gets, with the same
  limits (forum log 27180, which sank whenever it yawed). Not with tilting motors.
- `param_audit`: **four setup steps that forum helpers often find skipped**, picked by counting the causes they name in 1365 threads:
  - a harmonic notch that is told to follow the motors but stands still because INS_HNTCH_REF is 0; a warning when the motor speed
    (ESC telemetry) or the strongest line of the raw gyro spectrum is outside its band (forum logs 98578, 114496), otherwise a note.
  - notes on a clear line in the gyro noise while no harmonic notch is set up, on a vertical acceleration gain (PSC_ACCZ_P, PSC_D_ACC_P) of
    twice the hover throttle or more while a rate output oscillates (forum log 143061), and on an internal compass used before the external
    one (forum logs 98577, 98578).
- `baro`: **a barometer that reads half the real air pressure**, an MS5607 taken for an MS5611 as on many Pixhawk clones, which doubles Copter's
  outputs and gains (from 4.6 on only on boards that take the air density from the pressure; 48 of 995 forum logs).
- `rcin`: **roll and pitch that jump together**, a loose contact in the transmitter's stick (forum log 13799). Channels that a
  script or a ground station overrides over MAVLink no longer count as RC glitches.
- **Settings are found under the names older firmware gave them**, in today's unit; the texts keep the log's own name and number. A rate gain of zero is
  now reported on Copter 3.3 as well (RATE_RLL_P; forum log 11018, which crashed on it) and listed in front of the loss of attitude, and so are its low and high rate gains, a switched-off
  integrator, FS_BATT_MAH and MAG_ENABLE. The note that the rate gains are still the defaults knows those of Copter 3.3 to 3.6.
- **Advice names a setting the way the log's own firmware does**: EK2_IMU_MASK, ARSPD_FBW_MIN, FS_BATT_VOLTAGE, RNGFND_TYPE or Q_M_BAT_VOLT_MAX where the log
  has no parameter under today's name.
- `sensors`: a rangefinder that calls zero a good distance is also found in the records of 3.6 to 4.0, which hold two sensors.
- **Settings that contradict each other**, checked against the ArduPilot source:
  - `config`: **a stick channel calibrated over next to nothing** (forum log 33064: RC2_MIN 1486, RC2_MAX 1487).
  - `calibration`: **an accelerometer calibration that hides a wrong AHRS_ORIENTATION**: an offset over 1 g on every accelerometer in use
    (forum log 83493).
  - `events`, `param_audit`: **a mode refused because the position rests on optical flow without a rangefinder** no longer reads as a GPS problem
    (forum log 101885).
  - `param_audit`: **a GPS heading that firmware before 4.1 does not read** without EKx_MAG_CAL 5 (forum log 127737).
  - `param_audit`: the note on a height source other than the barometer also reads EK2_ALT_SOURCE and EK3_ALT_SOURCE, and says why the rangefinder
    does not fit a flight on GPS (forum log 38145).
  - `config`: **a gimbal that nothing drives**: a firmware without gimbal support, a driver without a serial port, or a gimbal left to a script that
    left no trace (forum logs 102950, 100173); a switch for a script while scripting is off is a note.
  - `firmware`: the table of fixed bugs has the speed command that Copter 4.2 to 4.4 ignores right after the takeoff (forum logs 90119, 97012, 115945).
- **More settings that do nothing or shut each other out**, checked against the ArduPilot source:
  - `config`: **a QuadPlane whose lift motors are never armed** because ARMING_REQUIRE is 0 (forum log 23293).
  - `events`: **a take-off command the armed copter turned down**, with the reason when the log shows it: a height estimate above the height asked
    for (forum log 119838).
  - `param_audit`: a rate gain of zero says when the transmitter's tuning knob wrote it (TUNE; forum log 11018).
  - `param_audit`: notes on a harmonic notch that follows an FFT that is switched off, on an INS_LOG_BAT_OPT value that firmware before 4.3 does not know
    (forum log 97071), on a low-battery failsafe without a level, and on a geofence without a kind.
- `prearm`: refusals that waiting for a position does not cure (GPS yaw, GPS_PRIMARY, GPS_AUTO_SWITCH, a second receiver without a fix, a receiver that stopped answering, the radio's end points, battery failsafe levels) get their own meaning and advice.
- `ekf`: a compass rejected for less than a second at a time, under a ratio of 3 and for less than 3 s in all, is a note and no
  longer a warning.
- Ranking: a launch or setting fault that began just before a loss of attitude without another reason is listed in front of it (forum logs 37840, 60455, 68125).
- `motors`: **a craft that turns the same way at every takeoff** is a yaw imbalance too, although the correction is too small and too short for the
  whole flight to show it (forum log 146567); a QuadPlane's hover is weighed without the time its lift motors spin up (forum log 146414).
- `param_audit`: **an acceleration limit so low that every turn is slow** (ATC_ACCEL_R_MAX, P_MAX, Y_MAX; forum logs 28273, 126196).
- `rcin`: **the receiver lost the link and sent its own preset values**: sticks and switches jump together to the same values again and again and
  stand still there. Critical when the flight ended on them (forum log 13560, which flew away in Stabilize with the throttle at the middle).
- `rcin`: **armed with the throttle stick up in Stabilize or Acro**; critical when the stick channels never move in the whole log, so that the
  autopilot flew fixed values and not the pilot's sticks (forum log 65833).
- `rcin`: **no RC receiver, and a mode that flew the zero stick values** as sticks pushed all the way (forum log 33228).
- `landing` (Copter 3.5 and 3.6): **a landing the firmware did not notice because the craft shook on the ground**, with the acceleration that kept its land
  detector from the quiet second it needs (forum log 15558).
- `sensors`: **a rangefinder whose distance does not follow the height** while the craft climbs and sinks over one spot. Copter slows its landing by that
  distance, so it can land hard (forum logs 120288, 47984).
- `attitude`: **a short oscillation of roll and pitch at one frequency** that neither target asked for, on copters and helicopters, read from ATT. The
  other rules want 15 s of it or a very hard shake (forum logs 144691, 129104, 54349, 143910: the four labelled ones of the six
  among 995 that get it).
- `attitude`: **oscillations the other rules did not see**:
  - a helicopter whose roll, pitch or yaw rate jumps to and fro through the whole flight, the tail included (forum log 126741).
  - a plane that swings around a still roll or pitch target for most of the flight (forum log 140393).
- `vibration`: **a helicopter that shakes at one fast frequency** in which its rate controller has no part (forum log 59724, mostly cured by
  balancing the rotor).
- `vibration`: **vibration that moves between the axes** counts as one level: above 30 m/s^2 on one axis or another for 10% of the flight is a warning,
  also when no single axis is that long (forum logs 141422, 96442). Benchmark, cause named: first 443 to 445, first three 514 to 518 of 688.
- `attitude`: **a height that swings slowly in the hover together with its target and the rangefinder**, with the test that tells a late rangefinder from
  too much vertical gain (forum logs 93876, 100101).
- `vibration`: logs without VIBE (before Copter 3.3) are judged by the range the wiki gives for the accelerometers (forum logs 17266, 36836).
- `prearm`: **why the vehicle would not arm, in one finding.** The refusals of the last round, what each asks for and what to do; those that had
  gone by then are only named. They used to be listed one by one, the first ones first. A log without any arming opens its summary with it
  (forum logs 81954, 89788, 110673, 138125, 89664).
- "Need Position Estimate", a refused Loiter and the like name what the EKF lacked: no GPS data, no 3D fix, its own GPS checks (which ones), the start
  on the GPS (forum log 71545) or a heading (forum log 138132: heading source GSF, which works in flight only).
- The flight list tells why an armed copter stayed on the ground when the log shows it: motor interlock off, emergency stop on, or, in
  AltHold, Loiter and PosHold, a throttle stick that never asked for a climb (forum log 34703).
- `analyze_log`: **`setup`**, a few lines on what the estimator takes height and heading from, which compasses are on, the gains, the settings few
  other craft have, and the largest speed, lean, current and lowest voltage of the flight with their times. Facts to compare with what the user
  saw, no findings. The answer is a tenth shorter all the same: `results` now lists only the checks that failed to run.
- `vehicle_profile`: **`unusual_settings`**, the parameters set to a value that few of several hundred other craft of the same kind have, with the
  usual ranges. It is no finding, only where to look when a setting may be the cause.
  It lists 15 at most, those furthest from the usual first and switches, wiring and failsafe choices last; a code counts as usual only when it is the same
  (frame class 7 is not close to 6), and the gyro and accelerometer filters and the motor pole count are looked at too. The long lists
  of 30 and more are gone, the typical one is two longer (8 to 9), and it holds the blamed setting about as often as before.
- `param_audit`: a fence limit of 0 is reported as what it is, a limit at 0 m that is breached from the start, and only when FENCE_TYPE switches
  that limit on. The advice to leave MOT_PWM_MIN and MOT_PWM_MAX at 0 is gone: since Copter 4.2 that refuses to arm.
- Advice checked against the ArduPilot source and wiki: what Q_TRANS_FAIL_ACT does after a failed transition, how far MOT_SPIN_ARM and MOT_SPIN_MIN go
  above the point where the motors start, where a watchdog reset is reported, and which GPS receivers ArduPilot sets up itself.
- `gps`: a GPS height that left the EKF origin is reported only when the height above home is wrong too (forum log 128873 armed with a new home).
- `timing`: two lost PM records no longer read as a slow main loop, and the warning always tells the measured rate.
- The end of a flight tells the sink rate of the touchdown itself, not the one before the flare (forum logs 80380, 108252).
- An attitude loss toward a motor that had lost its thrust earlier in the flight names that motor; a yaw imbalance is no longer given as its cause.
- `thrust_loss`: a hexacopter or octocopter that spins without the torque of one motor names that motor, also right after takeoff, where it
  used to read as motors turning the wrong way (forum log 32965).
- The findings of several EKF cores, IMUs or vibration axes that say the same at the same time are one line; the others stand in its
  `related` list and in the timeline (forum logs 133051, 103180).
- `motors`: **a yaw imbalance on a craft that hovers on little throttle**: a constant yaw output is weighed against the throttle too, because 0.07 is
  much on a throttle of 0.12 (forum logs 87353, 59540).
- `firmware`: **bugs of the installed ArduPilot release that could cost the flight**, from a table of nine fixed bugs (CRSF receiver frames, I2C interrupt
  storm, bidirectional DShot after 71.6 minutes, MS5525 airspeed driver, ground steering in the landing, height after DO_VTOL_TRANSITION, GPS yaw
  without a wind estimate). A warning when the log holds the bug's trace, a note when only the setup fits, nothing for the release alone
  (forum logs 47335, 47439, 86431, gh7188, 71030, 103142, 125871).
- `prearm`: **what the firmware says about its own faults and was passed over**. In flight a flight termination, Plane's "Crash detected", a parachute
  release, a governor fault, an engine that stopped, a landing gear that stayed in and a battery that switches off are warnings (they were notes or
  nothing). "AHRS: DCM active", "stopped aiding" and missing terrain data are notes. Whenever it comes, a part that failed is a warning: no memory for
  the EKF, a corrupt fence, logging that stopped, a script stopped for its run time, a fuel cell, an external AHRS sensor.
- Names for ERR, EV, MODE and ARM codes that had none: fixed-wing autoland (reason 54, mode 26), glide (mode 27), 31 events, the baro and
  compass error codes.
- `param_audit`: AutoTune started without the setup for propeller and battery (gyro filter, acceleration limits and battery range at
  their defaults) is a warning, also in logs before 4.3, which hold no defaults (forum logs 60455, 50541, 49140).
- EKF compass, velocity and position rejections during a stretch flown on a wrong heading name that finding, so it comes first (forum log 88482).
- `timing`: the finding on long loops tells the rate the main loop really ran at. It is a warning when that is under 90 % of SCHED_LOOP_RATE
  (forum log 122250), else a note, as healthy flights show long loops too.
- `gps`: **the receiver's altitude moved away from the EKF origin before takeoff**: with GPS as the height source every height is then flown
  that much too high or too low (forum log 142294: 56 m after a wrong height from the RTK base).
- `prearm`: a refusal after the last flight about a used pack, the motor interlock, a compass calibration or a mission is a note.
- `events`: a finished AutoTune whose gains were not saved is a warning.
- `ekf`: **the attitude estimate jumped at an EKF lane switch**: the new core held another attitude, so the craft was steered against a turn
  that never happened; critical when control or the recording was lost right after (forum logs 38764, 138886, 33955).
- `rcin`: **an RC input that drops out and comes back, again and again, while disarmed**: a receiver, its supply or its wiring (forum log 54620).
- `param_audit` (Plane): settings the flight contradicts:
  - **a throttle output that rose past its slew limit**, with the release that corrects it for planes with two motors (forum log 37840).
  - **a throttle that closed on the switch to an automatic mode**, because the plane flew much faster than its cruise airspeed (forum log 64456).
  - **a pilot descent speed under 1 m/s that ArduPlane 4.7 cuts to 0**, so the throttle stick cannot bring a QuadPlane down
    (Q_PILOT_SPD_DN; forum log gh35736).
- `param_audit` (Copter up to 4.0.3): **a mission that flies on at 2 m/s after a landing item**, because the landing's speed limit stays (forum log 57227).
- `landing`: **a flare that balloons and then drops the plane**, with the sink and the jolt at the real touchdown. The end of the sink in the air passed
  for the touchdown before (forum logs 99973, 82633).
- **Leading finding**: the summary and the forum report name the best-ranked finding when it is a setting or a statistic without a moment, and say
  that the leading event ranks behind it. Before, the line fell to a lower-ranked event (forum logs 57160, 90489).
- `ekf`: **EKF velocity ran away on the ground before takeoff**: an estimator core flies off at 5 m/s or more while the GPS stands still (critical when
  that core then flew the vehicle, forum log gh29384). It also reads the first seconds after arming of a log that records only while armed, and a
  core that the EKF switched to in flight (forum log 73859).
- `ekf` (Plane): **the EKF yaw aligned only minutes after takeoff**, so that the plane flew on DCM until then, with the missing compass and the speed
  accuracy of the GPS as reasons (forum log 91518).
- `gps`: **one of two receivers far less accurate than the other** in flight: its median speed accuracy is past what the EKF starts on, the other's under
  half of it (forum logs 107842, 73859).
- `power` (Plane, heli): **the servo rail voltage (VServo) dips far under its usual level in flight** (forum log 117790).
- `motors` (Copter): **little thrust headroom**: a hover at half of the thrust or more with a motor at its maximum for 5% of the flight (forum log 55480),
  or at 55% of the thrust or more with a motor at its maximum for 0.5% of it (forum logs 141765, 47139, 50541). An uncalibrated ESC range
  leaves the hover share out (forum log 115162).
- `ekf`: **the attitude estimate jumped at an EKF lane switch** (critical): the new core held another attitude, so the craft was steered against a turn
  that never happened (forum logs 38764, 138886, 33955).
- `firmware` (QuadPlane): a transition that starts over again and again because the airspeed estimate jumps between two values.
- `sensors`: a rangefinder that stays under its minimum distance while optical flow is the speed source.
- `motors` (single and coax copter): a control flap at the end of its travel; the flap servos no longer count as motors.
- `sensors`: an airspeed sensor in use that does not measure the airspeed; the slow-flight and stall-prevention findings name it as their cause.
- `health`: a crash dump on the board ("Logging @SYS/crash_dump.bin", "PreArm: CrashDump data detected"): the firmware failed in an earlier boot.
- `prearm`: a takeoff that the ESC RPM check blocked ("Takeoff blocked: ...") and that never happened.
- `thrust_loss`: a motor that weakens without reaching its maximum: the copter falls toward it while the opposite motor idles (forum log 87022).
- `motors` and `power`: **No lift-off at full throttle**: a copter that stands on the ground with the throttle fully up, and whether its pack gave way or
  held meanwhile (forum logs 25282, 123689, 133986, 134598). A lean asked for during that time is no attitude failure.
- `rcin`: **RC input frozen**: every channel stands still to the end of the recording with a stick off its centre, so the receiver repeats its last
  values and no radio failsafe starts (forum log 62240).
- `gps`: a log in which the vehicle would not arm for want of a position says that the GPS never had a fix, and how many satellites it saw
  (forum logs 65521, 86479).
- **How each flight ended**: `analyze_log` lists every armed stretch with its height and end (landed, hit the ground, lay over, disarmed in
  the air, cut off at a height, never left the ground), so a report full of findings no longer reads like a crash when the vehicle landed.
- **The impact is found without a crash check too**: a hard hit after which the craft lay over, or that came fast or out of control, and a
  fall that ends in stillness (forum logs 138573, 40649, 70766). With several flights, the last one that ended in an impact counts. When it took off again
  after the impact, that later flight is no consequence of it.
- **The impact of a flight that the crash check ended is the hit itself**, not the crash check, which fires 2 to 7 s later (forum log 78702).
- `incident_timeline` counts and folds what repeats within a phase (forum log 37984: 342 events to 32).
- Repeated ERR notes and startup messages that differ in a number only are one finding with its times (forum log 73859: 46 findings to 28).
- The timeline says when the vehicle flew on for 30 s or more after the onset, and names the last anomaly before the impact.
- **Who gave each command that changed the flight.** The mode timeline of `events`, `list_events` and `incident_timeline` name the source of
  every mode change (MODE.Rsn): pilot, ground station or companion computer, auxiliary switch, mission, script or the failsafe. Plane up to 4.0.3,
  Rover before 4.0 and Sub before 4.1 number these reasons differently and are read by their own lists.
- `list_events`: the families `ARM` (who armed or disarmed, and whether by force), `MAVC` (MAVLink commands that change the flight, with their
  result) and `AUXF` (auxiliary switches that change the flight).
- `events`: a note lists the **flight commands given in the air**: auxiliary switches (AUXF, on older firmware the channel RCn_OPTION or
  CHn_OPT names) and executed MAVLink commands, with who gave them and when.
- `events`: a **forced disarm by a MAVLink command** in flight is named as such, and is critical when it dropped a vehicle under control (forum log 75604).
- `events` (Plane): **the arm switch turned off at height** is critical when the plane was flying under control (forum log 91619).
- `events`: a warning when **a ground station or companion computer keeps commanding a mode against the pilot's switch** (forum log 43291).
- `events`: **AUTO switched on with an empty mission** (a warning in flight), and mission items skipped as invalid (forum log 42859).
- `events`: **AutoTune gains not saved** because AutoTune was left before the disarm, as a note (forum log 88939).
- `events`: an **arming by force**, which skips the arming checks, as a note.
- `rcin`: **the RC receiver read as another protocol in flight**, critical when the attitude was lost right after it; the attitude finding then
  names it (forum log 70766).
- `rcin`: **RC channels that jump to other values and back**, again and again in flight: damaged frames or a second source. Critical when the flight
  mode jumped along (forum logs 33507, 37984).
- `prearm`: what the firmware gives up or takes over in flight (SmartRTL, parachute, precision landing, landing sequence, engine, QuickTune) is
  told, and a long list of startup messages leaves room for the messages in flight.
- `sensors`: **readings no craft can produce**, with what they did to the flight. A warning when the autopilot answered them, otherwise a note:
  - **a barometer height that jumps** while the GPS stays, with the EKF core change or the throttle change behind it (forum logs 51345, 126100, 20157).
    The lane switches and height rejections it set off name it as their cause.
  - **a rangefinder that reads 0 m in the air and calls it good**, which a minimum distance of 0 allows (forum log 86311).
  - **an airspeed that jumps again and again** on the wing while the GPS speed stays (forum logs 32941, 143068).
  - **an accelerometer that contradicts another one** of the board for seconds in flight (forum logs 26675, 53229).
- **`event_snapshot`**, a new tool: the seconds around one moment in a table of 20 rows, with the mode, altitude, asked and actual attitude,
  sticks, every motor and control surface by name, battery and shake, and the events of the same seconds. Without a time it takes the
  impact, else a disarm in the air, else the first critical finding, else the onset.
  It reads the GPS receiver in use, shows every battery, and leaves a target the mode does not set empty instead of 0.
- `list_events` shows three records that say the same and counts the rest (one forum log went from 3346 records to 162), filters by text
  (`contains`) and says what an error code means, such as which fence was breached.
- `vehicle_profile` names what each output drives and where each lift motor sits, QuadPlanes included.
- `calibration` (Plane): **a stick off its trim that steered the automatic modes**, with the bank and pitch it added through STICK_MIXING. A
  warning, measured over the automatic flight alone, so a stick far off its trim counts too (forum log 68946).
- `param_audit` (Plane): **a throttle stick above the middle that sped up the whole automatic flight** (THROTTLE_NUDGE), as a note with the
  speed or throttle it added (forum logs 23347, 137716).
- `param_audit` (Plane): **a battery power limit that held the forward throttle down** while the plane was slower than its minimum
  (BATT_WATT_MAX; forum log 144054).
- `param_audit`: **a geofence breach that changed nothing**, with the FENCE_ACTION behind it (forum log 79712).
- `param_audit` (Copter): **a climb that stops because a height limit cuts it**, with the setting that does: the altitude fence (FENCE_ALT_MAX
  less FENCE_MARGIN) or the height limit of optical flow navigation (0.7 times the rangefinder's maximum less 1 m). A warning when the
  throttle stick asked for a climb and the height stood still at that limit (forum logs 71734, 26834, 133582).
- `param_audit` (Copter, heli): **mission corners flown wide** because WPNAV_ACCEL is far too low for WPNAV_SPEED (forum log 48069).
- `param_audit` (Copter): **a stick input in LAND that switched precision landing off** (LAND_REPOSITION; forum log 61267).
- `param_audit` (Copter): **a tumble in Stabilize with the throttle closed**, where the mixer has next to nothing to steer with
  (ATC_THR_MIX_MAN; forum log 118260).
- `param_audit` (Copter): **a lean target that hardly follows the stick** because ATC_INPUT_TC is far too long, critical (forum log 56806).
- `param_audit` (Plane): **one half of a servo pair without an output** (tilt servos, elevons, V-tail, twin throttles): a note, and a warning when the
  other half moved (forum log 70796).
- `param_audit`: one note names up to three **flight settings far outside their documented range**, most often a slip of the unit or the decimal point.
- `events` (Copter): **a yaw stick disarm in the air with the throttle stick down in Stabilize or Acro** is critical also while the copter
  falls: with the stick down the motors only idle, so the fall is no loss of control. The finding says why these two modes accept that
  disarm in flight (forum log 142840).
- `param_audit` (heli): **a lowest collective above the one the helicopter hovers on** (H_COL_LAND_MIN, in 4.0 and 4.1 H_COL_MID, up to 3.6
  H_LAND_COL_MIN), measured in flight. In Loiter and the other modes that hold the height such a helicopter cannot come down and takes
  itself for landed (forum logs 68137, 75270).
- `param_audit` (heli): **a landing detected in the air**, with the collective limits behind it (forum log 143468).
- `param_audit` (heli): **a rotor speed that is not held in flight**: a warning when it stays below the
  governor's setpoint because the throttle curve never takes it there, a note when it falls by 10% or more as the collective rises
  (forum logs 111928, 129104, 132302).
- `param_audit` (heli): **an AutoTune that ran out of its frequency range** names AUTOTUNE_FRQ_MIN and AUTOTUNE_FRQ_MAX (forum log 91915).
- `param_audit` (Copter, heli): **a lean angle limit that holds the speed down** in AUTO, GUIDED and RTL (ANGLE_MAX, ATC_ANGLE_MAX,
  PSC_ANGLE_MAX; forum log 132302).
- `calibration` (heli): the constant roll or pitch offset is also found over the whole flight when the rate controller has no integrator at
  all (ATC_RAT_xxx_I and _ILMI 0; forum log 81252).
- `param_audit` (Plane, QuadPlane): **settings the flight shows to be wrong**. Warnings, each with the effect measured in the log: lift motors that
  keep helping because Q_ASSIST_SPEED is above the speed flown; a VTOL landing that overshoots because the plane brakes less than Q_TRANS_DECEL
  assumes; a roll limit given in degrees where the parameter takes centidegrees (critical); STALL_PREVENTION that holds the bank down in a long turn; a loiter
  radius the roll limit cannot fly; a tilt-rotor with Q_TILT_TYPE 2 and no Q_TILT_YAW_ANGLE; yaw left out of AUTOTUNE by ACRO_YAW_RATE 0.
  A note: Q_ASSIST_SPEED above AIRSPEED_MIN (forum logs 103296, 94698, 135525, 29581, 79479, 18167,
  28875, 104226, 141417, 138468). While the airspeed sensor itself reads too low, the advice is to calibrate it and leave AIRSPEED_MIN alone.
- `calibration`: **a stick centre stored at the end of its travel** is found on planes too (forum log 119353).
- `thrust_loss` (Copter): **a motor at its maximum on a level copter that comes down is named**: its opposite is the lowest and the copter sinks at
  1.5 m/s or more, at a throttle under the 90% the firmware's own check waits for. A warning (forum log 29701).
- `integrity`: **a log without any arming record that stops in the middle of the flight** is reported like one that ended armed (forum log 112596).
- `health`: **a watchdog reset is found on firmware from before the WDOG record**, from the "Restored watchdog" and "for watchdog" texts (forum
  log 47335).
- Motors on outputs 15 to 18 (RCO2) are read by the checks that read the motor outputs (forum logs 142148, 145577, 146567).
- A log whose attitude records (ATT) the logger dropped takes the attitude from the fast one (ANG), so `event_snapshot` and the checks see
  it again (forum log 144835_1).
- An ERR record that the firmware writes several times is one finding when it is critical too, so it no longer pushes the cause out of the first
  three (forum logs 82913, 25518, 23691).
- `calibration` (Plane): **a roll that does not answer the ailerons**: they are held over for seconds and the bank stays, or goes the other
  way. The finding compares the speed and the g on the wing with what a stall needs, and names both faults where they cannot be told apart
  (forum logs 33873, 136731, 122360, 20763, 90646, 144973, 145765).
- `calibration` (Plane): **a nose that falls against full up elevator** is reported from 1.5 times AIRSPEED_MIN, where a level turn at 60
  degrees of bank does not stall the wing yet (forum log 103447).
- `baro` (Copter): **a barometer altitude that jumps as the propellers spin up**: at take-off it moves 6 m or more while the GPS altitude
  stays. A warning when the height the autopilot flies on follows, else a note (forum logs 133891, 133889, 142695).
- `config`: **settings the firmware's own arming checks refuse, found on a craft that flew with them**, as notes: one switch function on two
  channels, FS_THR_VALUE at the throttle stick's lowest position or under 910 (Copter, heli), and a QuadPlane with Q_ASSIST_SPEED left at 0,
  whose lift motors do not help it out of a stall (forum logs 144295, 105481, 57706).
- `param_audit` (heli): a note on **a rotor run-up time no longer than the throttle ramp** (H_RSC_RUNUP_TIME, H_RSC_RAMP_TIME; forum log 103922).
- `param_audit`: a note on **a harmonic notch on every motor at the bandwidth of a single one**, which delays the gyro signal enough to make a
  good tune wobble (INS_HNTCH_OPTS, INS_HNTCH_BW; forum log 104971).
- `thrust_loss` (Copter): **a corner that drops for a moment and comes back is reported with its motor**: the craft fell more than 30
  degrees off its target, straight toward one motor that was driven to its maximum, and was back on the target within 3 s. A warning, as a hard gust looks
  the same; it says what to check before the next flight (forum logs 100508, 105190).
- `motors` (QuadPlane): **no thrust headroom in the hover**: one lift motor is at its maximum for more than 20% of a steady hover, also when
  the aircraft barely leaves the ground (forum logs 91975, 102519).
- `vibration` (Copter, heli): **vibration that upset the navigation is critical, and the finding says how**: while the IMU shook at 30 m/s^2
  or more, the climb rate of the EKF lane flying the vehicle was 1.5 m/s or more off the barometer's for 3 s, which can make the vehicle
  climb or sink on its own in every mode that holds height (forum logs 63746, 18350, 115319, 141295).
- `vibration` (not for planes): the advice says where to look first for the axis that shakes: propeller track or play in a motor for
  the vertical, a motor bearing or propeller balance for both horizontal axes, the autopilot's mounting for one of them.
- `vibration`: a note about peaks past 30 m/s^2 gives the median and no longer calls the vibration "mostly fine" when it is above ArduPilot's
  normal 15 m/s^2 for most of the flight (forum logs 146483, 53734).
- `attitude` (Copter): **rate gains too low for the airframe**: the roll and the pitch rate follow their targets 0.22 s late or more, as slow as
  the angle loop around them, on rate P gains under the firmware's default (forum logs 107280, 69999, 98528, 113718).
- `attitude` (Copter, heli): **a hard shake in roll or pitch that lasts only seconds, or that the rate log folds down to a standstill**, is found
  in the gyro record. On helicopters the finding compares its frequency with the rotor's and says when the log is too slow to tell the
  gains from a rotor out of balance (forum logs 20039, 49961, 58380, 93323).
- `param_audit` (heli): **collective pitch angles never measured** (H_COL_ANG_MIN and H_COL_ANG_MAX outside -20 to 20 deg), with the lowest
  collective they leave to the modes that hold the height. Critical when the helicopter hovers below it or was taken for landed in the
  air (forum logs 87049, 103922, 94127).
- `attitude` (heli): **the collective swings for seconds while the height is held**, with the vertical gain to set and the rotor head as the
  other cause (forum logs 15605, 17026, 53539).
- `firmware` (heli): "Yaw Imbalance" is explained by the tail and no longer by a motor mount, with the heading error of the flight. It is a
  note when the heading held within 2 degrees.
- `thrust_loss` (Copter): **the firmware's "Potential Thrust Loss" on a copter too heavy for its motors no longer blames one motor.** The
  finding says how much of its thrust the copter needs to hover when that is 62% or more, or that one spin direction was at its
  limit when the two highest motors of a quad sit opposite each other (forum logs 108398, 130636, 51962, 120157, 144337).
- `motors` (Copter), `vehicle_profile`: **the hover is measured from the motor outputs** through the firmware's thrust curve, so a copter too heavy
  for its motors is found when CTUN.ThO reads low for a sagging battery or MOT_THST_HOVER has not been learned yet (forum logs 108398,
  130636, 121620). A high MOT_THST_HOVER alone is no longer reported as underpowered: it can be a leftover of an earlier build.
- `thrust_loss`, `attitude`: **a dead motor on a tricopter or tilt-rotor tricopter plane is named** when its corner falls while it is driven to
  full output (forum log 145153). QuadPlane logs from Plane 3.7 and older, and those with Q_FRAME_CLASS 0, are read with their own frame
  numbers and output names, so the motor checks run on them too.
- `param_audit` (Plane): **roll control too weak: slow to turn with aileron travel to spare**. In flight, before any loss of roll, the plane
  turned at under half the rate the autopilot asked for while more than half of the aileron stayed unused: gains or SCALING_SPEED that do not
  fit the plane, or ailerons that move too little. A loss of roll later in the flight names it (forum logs 56689, 94084, 137589, 144973).
- `thrust_loss`: **a motor that fails later in the flight is named** when the craft had already leaned past 30 degrees once and recovered,
  as in an AutoTune twitch or a gust. Only the first loss of attitude was judged for a falling corner (forum logs 54786, 123680). The front
  motors of a tricopter are judged against both other motors.
- `attitude` (Copter): **a small but steady throttle oscillation while holding altitude is found**: one frequency of 2 Hz or more that jolts
  the craft by 0.05 g for 15 s, with the vertical gains to set from the hover throttle (forum logs 85103, 140342).
- `attitude`: an uncommanded roll or pitch oscillation counts from 1% of the controller's output on, not 2%, as strong copters and
  helicopters need no more (forum logs 95759, 45544). Without the PID terms in the log the advice names rate P and D as the second step.
- `param_audit` (heli): **rate P or D gain on a head with a flybar** (H_FLYBAR_MODE 1), which ArduPilot's guide leaves at zero (forum logs
  45544, 64401, 54194).
- `param_audit` (Copter): a roll or pitch rate P under 0.04 is a warning, not a note, on a copter that hovers at 15% throttle or more
  (forum logs 69913, 113718).
- Helicopter builds of Copter 3.6 ("ArduHeli V3.6.7") and vendor builds of Copter under another name are known as what they are; before,
  no copter or helicopter check ran on them. `integrity` no longer calls a craft that shakes at the end of the log under control:
  a log that stops in the air like that is critical as a craft that shook, most likely, to pieces (forum log 45544).
- A plane whose log names no firmware is known by its parameters, so the plane checks and the plane's mode names apply to it: the pitch
  oscillation of forum log 134825 is found.
- `sensors` (Copter, heli): **an accelerometer that does not average 1 g along the vertical in flight**, further off than the bias the EKF can
  learn (EK3_ACC_BIAS_LIM, 1 m/s^2): vibration or a failing sensor behind a height that runs away (forum logs 54194, 17916, 94668).
  When the EKF flew on that IMU the finding opens the warnings and explains the height and velocity rejections of its core. One that
  is right at rest is reported by `vibration`, as vibration can shift an average without clipping (forum logs 84104, 136738).
- `compass` (Copter, heli): **a heading that does not fit the way the craft moves**: it leans one way and speeds up another, 30 deg or
  more apart, with drag and wind taken out (forum logs 119470, 124767, 88482).
- `firmware`: the note on vibration compensation no longer calls the vibration low when VIBE is zero because the board measures its
  first IMU only.
- `config`: **a flight mode channel that also carries a switch function** (FLTMODE_CH or MODE_CH and RCn_OPTION on one channel): each can
  swallow the other's switch movements, and firmware from 4.1 refuses to arm with it. The finding counts the mode positions the switch
  went through when the mode never changed (forum log 134888).
- `rcin` (Copter): **a leap off the ground after a switch to Stabilize or Acro with the throttle stick up**, in the moment after an automatic
  landing before the firmware has declared it complete (forum log 144835).
- `param_audit` (Copter): **attitude lost again and again with a motor at MOT_SPIN_MIN**, also when that parameter is at its default: at a
  low throttle the mixer has no room below (forum logs 141307, 130062).
- `calibration` (heli): **a hover that stands 4 degrees or more off its target in roll or pitch**: a swashplate out of level, the centre of
  gravity or the level calibration, with what ATC_RAT_xxx_ILMI keeps of the integrator (forum log 100626).
- `calibration` (Plane): **a nose that falls while the elevator is held up**, at twice AIRSPEED_MIN or more, where it cannot be a stall: an
  elevator, servo or linkage that let go (forum logs 120353, 91481). An attitude loss that follows names it.
- `calibration` (Plane): **an airspeed sensor that reads a constant factor off**, measured against GPS over full turns so that the wind
  drops out, with the ARSPD_RATIO the flight asks for (forum logs 120562, 101680, 139620).
- `param_audit` (Plane): **AIRSPEED_MIN above the speed flown**: the roll and pitch integrators stand still there (forum log 56689).
- `calibration` (Plane): a nose that rises against full down elevator is now found on planes without lift motors too (forum log 89643), and a
  roll against the ailerons also at a speed where a part of their travel has the force of all of it (forum log 122950).
- `attitude`: an oscillating rate loop is also found in a flight of less than 30 s (forum log 95644).
- `attitude` (heli): **roll and pitch that follow their targets 0.15 s or more late** are a warning, with the gains and the order in which
  ArduPilot's helicopter guide tunes them (forum logs 138486, 135104). Helicopter findings link to that guide, not to the multirotor pages.
- `attitude` (Copter): **a rate output that oscillates on a light copter is found**: the jump also counts from 30% of the hover throttle on,
  not only from 6% of full output (forum logs 130915, 96277, 133017). The finding says so when the rate gains are still the firmware defaults.
- `rcin` (Plane): **a radio failsafe in flight is reported from the firmware's own message** ("Throttle failsafe on"), because many receivers
  repeat their last stick values and RCIN then looks healthy. A plane lost while the failsafe was still on names it (forum log 110938).
- `sensors` (Plane): **an airspeed sensor the firmware disables again and again in flight** ("Airspeed sensor 1 failure. Disabling"), with
  the limits it broke and how to tell a wrong ratio from a blocked tube (forum log 139620).
- `param_audit` (Plane): **SCALING_SPEED at half the speed flown or less**: the surfaces and gains are scaled down so far that the plane
  turns late and overshoots its waypoints, also when it never passes AIRSPEED_MAX (forum log 143682).
- `motors`: **a yaw imbalance is now also found on QuadPlanes**, in their hover, and when gusts interrupt a strong one: a median of 0.2 of the
  yaw output with three quarters of the flight on one side (forum logs 146551, 121620, 98592, 20896, 144361).
- `motors`: **both motors of one spin direction held at maximum** for 5 s or more while the other two have power left: a twist in the
  airframe that uses up the yaw control (forum log 146571, a tailsitter).
- `thrust_loss`: **a hexacopter or octocopter flown level on a dead motor**: that motor is driven far above the others and its opposite sits
  at its minimum, although nothing reaches the maximum (forum log 83521). CRITICAL when the attitude is lost with it, else a warning.
- `calibration` (Plane): a roll, pitch or yaw stick that rests a tenth of its full input or more off its trim (forum log 70227).
- Logs from Copter 3.3 and older, the 3DR Solo included: the outputs (`Ch1`), the throttle (`ThrIn`, `ThrOut`), the rate outputs (0-5000) and
  the frame ("Frame: QUAD" with `FRAME`) are read as their later names and scales, so the motor and frame checks no longer pass such a log
  by. A helicopter built before FRAME_CLASS is told apart from a copter.
- `integrity`: **a recording that stops while the vehicle still flies as told is critical**: the autopilot lost its supply (or restarted)
  in the air, no crash cut the log (forum logs 146149, 133132, 142836 and eleven more). The finding is now dated at the end of the log.
  An incomplete copy of the file ends the same way, which the advice names first.
- `power`: **a battery feed that was cut** is told apart from an empty pack: voltage and current fall together, while an empty pack recovers
  when its load goes (forum log 97012, a burnt switch). A vehicle that flew on lost only its monitor or a pack it could spare (WARN).
  The attitude or thrust that went after the cut names it.
- `power`: **a battery failsafe voltage too low for the pack**, such as the default 10.5 V on four cells or more: a note that the failsafe
  cannot act before the pack is empty, with the levels for this pack. A warning when the pack flew below 3.0 V per cell for BATT_LOW_TIMER
  meanwhile (forum logs 56883, 123680).
- `power`: **a battery failsafe voltage above anything the pack ever read** is a warning about the voltage scale or the settings, not an
  empty pack (forum logs 100269, 142218).
- `power` (multirotor): **a battery current that does not rise when the motors fly the vehicle**, from a stuck, reversed or dead sensor. A
  warning when a capacity failsafe, the current limit or the compass compensation relies on it, else a note (forum log 94629).
- `power`: a pack held **below MOT_BAT_VOLT_MIN** is critical although the battery failsafe is set lower: the firmware no longer makes up
  for the falling voltage, by the resting voltage the mixer uses. A thrust loss that begins then names it (forum log 103338).
- `ekf`: **one core's height that ran away from the barometer** while another core still agreed with it: a warning when the autopilot
  flew on that core for 2 s or more, else a note. The height test ratio (SH) stays low in such a core, because its own uncertainty grows
  along (forum logs 73859, 62726).
- `ekf`: **lane switches driven by the barometer height**: three or more in flight, each with the height error on top of the EKF's own error
  score in both cores, point to the barometer and not to one IMU (forum log 102980, an autopilot in a sealed body).
- An EKF velocity or position rejection soon after "ground mag anomaly, yaw re-aligned" names **motor interference on the compass** the
  heading was taken from (forum log 90510). An unstable compass the EKF never used no longer leads by its time.
- `events`: **a disarm in flight is found without the ARM message** (Copter up to 4.0) when it dropped a craft that was under control. A
  disarm soon after a battery failsafe names the failsafe and a BATT_LOW_MAH set as the charge used (forum log 120807).
- An attitude loss while the throttle input is cut off names the cut (forum log 141437).
- **An EKF velocity or position rejection that begins or peaks as the receiver's own data go wrong names the GPS finding**, which then comes
  first: a position step its own velocity does not cover, or a speed accuracy worse than 1 m/s, while the GPS altitude runs away or the
  fix is lost (forum logs 33955, 103657, 108252, 137589).
- An EKF rejection while the GPS altitude is wrong also names GPS as the EKF's height source, which is then a warning (forum log 141345).
- Order of findings: an attitude loss in which the recording ended comes before sensor warnings and settings it does not name (145571), and a
  recording that stopped in the air names the voltage drop before it (97012, 120700).
- `launch` (Plane): **a launch too slow to fly**: control was lost within 3 s of the launch, before AIRSPEED_MIN was ever reached, and the
  aircraft came straight back down and stopped (CRITICAL; a warning when only the ground speed is known). It says so when the motor
  drew no current. The attitude loss names it (forum logs 68125, 102892).
- `calibration` (Plane): **the plane rolls away faster the further its ailerons are held against the roll**, in flight above
  AIRSPEED_MIN (CRITICAL, a warning on ground speed alone): reversed, loose or too soft ailerons or elevons (forum logs 122289, 123223).
- `attitude` (QuadPlane): a loss of attitude that begins **as the lift motors stop at the end of a transition** says so, with the speed
  at that moment and what to check (forum log 140403).
- `vibration` (heli): **the collective swings from end to end while the height is held** (CRITICAL), with the vertical vibration before and
  during it: a rotor head that has come loose or broken, or vertical gains too high. The attitude loss names it (forum log 145101).
- `rcin` (Copter): **switched to Stabilize or Acro in flight with the throttle stick at zero**, after which the copter fell (forum logs
  104106, 141295). A warning when the copter was already failing before the switch.
- An RC link lost more than a second into a loss of control, and vibration that begins in a tip-over or yaw spin, are warnings: the
  tumbling caused them (forum logs 82430, 81739, 132839).
- `param_audit` (Copter, QuadPlane): **MOT_SPIN_MIN set to what ArduPilot calls high (0.25 or more)** is named when a motor sat on that
  floor in flight and could not be slowed further (forum log 83840).
- `motors`: a tip-over or yaw spin at takeoff **names the frame type the log is set to** ("FRAME_TYPE 4, V-Tail"), so a wrong one shows
  at a glance (forum log 142574). Benchmark, with the entries above: the labelled cause is first in 189 of 269 flights (183 before) and
  in the first three in 208 (202), logs with a false critical 92 (93).
- `thrust_loss`: **a motor at its maximum that never turns the craft back is named**, also when the other motors run near full output or
  the opposite one is not the lowest (forum logs 129529, 132001, 132570, 133605, 29310). While the battery is below its critical
  voltage it is a warning that names the battery (140954). Benchmark, with the two `esc` rules below: the labelled cause is
  first in 183 of 269 flights (176 before) and in the first three in 202 (195), logs with a false critical 93 (93).
- `esc`: **a plane that glides down with the throttle open** is a lost forward motor, for logs without a current sensor (121573).
- `esc`: when **the telemetry of all ESCs stops** before the craft tips over, the power loss is the cause and not the effect (135782).
- `sensors`: **a gyro that failed**: one unit reads a fast turn or a frozen value for seconds while another contradicts it (CRITICAL in
  flight). The attitude loss it causes names it (forum log 126100).
- `calibration` (Copter, heli): **a stick centre set at the end of its travel** (RCn_TRIM at RCn_MIN or RCn_MAX): the released stick
  demands about half of the full lean. The arming check lets it pass. An attitude loss on that axis names it (forum log 116994).
- `calibration` (Plane): **level flight takes half or more of the elevator to one side**: the pitch neutral is off (forum log 135787).
- `motors`: **motors that stand still until far into their output range**: the ESC range was never calibrated (forum log 115162).
- `rcin` (Copter): **motors at idle in the air**: a switch to Stabilize or Acro with the throttle at zero and on to another mode, which
  then does not drive the motors until the stick is raised (CRITICAL). The attitude loss that follows names it (forum log 126622).
- `param_audit`: MOT_THST_HOVER set below the minimum the firmware uses, 0.125 (forum log 135798).
- `gps`: an RTK receiver that spent half of the flight or more on a float solution is information (forum log 122069).
- `attitude`: **an axis that oscillates by itself**, on copters, helicopters and QuadPlanes in hover, is found from its body rate: one
  frequency neither target asks for, with the controller's output swinging along. The finding names the gain whose term makes
  most of that output (forum logs 134167, 143932). Planes in forward flight are judged on their own controller and gains (73403).
- `attitude`: **a heading that swings around a still target** names the yaw gain and acceleration limit (122473), and **a lean target
  shaken by the velocity loop** names PSC_VELXY_D or PSC_NE_VEL_D (126920).
- `attitude`: the throttle oscillation in altitude-holding modes is measured **against the hover throttle**, so it is found on strong
  copters that hover low, and within seconds when it is violent (133017, 131743).
- `attitude`: a loss of attitude on an axis whose output was oscillating until that moment **names the oscillation as its
  explanation**, unless a motor, supply, EKF or vibration fault came first (131743, 132485).
- `calibration` (QuadPlane): **the nose rises faster and faster against full down elevator** with the lift motors off (CRITICAL): a
  reversed elevator or a centre of gravity too far back. An attitude loss names it (forum logs 31535, 65883).
- `motors`: an output imbalance between the two diagonals of a quad is reported as **a yaw torque, not a matter of balance**, and
  takes in the firmware's "Yaw Imbalance" message (forum log 98592).
- `thrust_loss`: a firmware message **starts when the motor it names was pinned at its maximum**, which can be seconds before the
  message, so a yaw spin in between names the motor (forum log 78702). Messages that name three or more motors during an
  output oscillation name the oscillation (114942).
- Order of findings: a motor pinned while the craft was under control comes before vibration that had run for 10 s (67291), and
  an attitude loss the vehicle recovered from comes before GPS, compass, EKF and vibration warnings (113718).
- `esc`: **all motors lost their power, seen by the accelerometer** (Copter): free fall without a yaw spin while the outputs ask
  for thrust, for logs without a usable current reading (forum logs 137243, 144337). The thrust loss of
  the one motor the craft tips toward afterwards is listed after it, as its effect.
- `motors`: **a climb with the throttle at zero** (Copter, CRITICAL): MOT_SPIN_MIN and the roll and pitch corrections on top of it lift the copter. The height
  fence breach and the in-flight disarm that follow name it (forum log 139902).
- `attitude` (QuadPlane): **a rate controller output that oscillates on the lift motors**, judged as on copters; when the D term makes the
  noise the finding names Q_A_RAT_RLL_D or Q_A_RAT_PIT_D (forum log 81822).
- `motors`: **a tip-over at takeoff names the motor it fell on** when that motor was driven hardest of all (forum log 89417).
- `power`, `gps`, `rcin`: a voltage drop, GPS loss or RC loss that came **with a hard hit** is a warning that says so, not a
  critical (forum logs 90510, 119050, 123223).
- `firmware` (QuadPlane): a failed transition the aircraft landed from, before it was armed again, is a warning (123223).
- `thrust_loss`: **the motor that failed is named in more falls**: when the mixer cut the opposite motor to its minimum before
  the dead one reached full output (forum logs 128352, 125755), and when a calm hover fell straight at a motor in under
  0.4 s (42527). A turn that the correction had already slowed is no longer read as a dead motor.
- `esc`: a loss of motor power is reported only when the craft falls, and is a warning that names the loss of control when the
  craft had tipped over first. Vibration that a motor outlived by a minute is listed after that motor's failure.
- `esc`: **full throttle without lift-off or current** (Copter, WARN): an ESC limit, a protocol mismatch or no propellers
  (forum log 139328). The loss of motor power is now judged on helicopters too, from the rotor speed output (143932).
- `esc`, `thrust_loss`: free fall counts only when the middle one of the live accelerometers shows it and the sink grows; the
  battery of the motors is the one with the highest current held for a second; a motor that spins without
  its propeller (almost no current) counts as one that gives no thrust.
- `attitude` (Plane): "Rolled over in flight" needs an armed flight off the ground (2 m up, or 5 m/s) and stays silent for inverted flight
  by switch (RCx_OPTION 43 or INVERTEDFLT_CH, judged by its position), by mission command and by script (forum log 130573).
- `power`: a pack that recovered from a sag but was empty at the end of the flight is critical, and the rest after the landing
  no longer counts as a recovery. `baro`: the airspeed error is judged against the airspeed sensor when there is one.
- `recommend_tuning`: a crash ends the PID data of its own flight only, not of the flights after it.
- `events`: **the motor interlock switched off in flight**, with the stick it sits on when it does (forum log 119050). A
  thrust-loss message while the rotor runs up again is no longer a fault, and on a helicopter it names no motor.
- `thrust_loss`: a firmware detection while even motors were already ending the descent is a warning (forum log 104106).
- `motors` (QuadPlane): **underpowered**, lift motors at 62% or more in a steady hover, measured from QTUN and not from the learned
  Q_M_THST_HOVER (forum log 136346).
- `motors` (QuadPlane): **one lift motor held at its maximum** while the others have power left (CRITICAL): the centre of gravity
  sits over it or it gives too little thrust (forum log 140119).
- `attitude` (QuadPlane): **an oscillation that grows on the lift motors** (CRITICAL), with the measured time the motors take to
  answer the controller; from 0.25 s on it names slow motors or ESCs (forum log 140099).
- `attitude` (Plane): **roll demands that jump inside the loiter circle**, which the firmware's L1 controller causes, not the
  pilot or the tuning (forum log 143791).
- `config` (Plane): **an airspeed calibration that ran into its limit**: ARSPD_AUTOCAL left ARSPD_RATIO at 1 or 4, the ends of the
  range the firmware allows it (forum log 101680).
- `config` (Plane): **an RTL that came home low**: it flew to a rally point under 10 m above home, or on a QuadPlane down to a
  Q_RTL_ALT that low whatever RTL_ALTITUDE says (forum logs 136161 and 142285 now lead with it).
- `attitude` (Plane): the stall finding also fires on a plane whose AIRSPEED_MIN is set below the speed its wing stalls at:
  the slowest level-equivalent speed of the flight, then a roll away from the commanded side (forum log 103274).
- `attitude` (Copter): **a throttle output that oscillates while holding altitude**, which vertical acceleration gains too
  high for a powerful copter cause.
- `param_audit` (Copter): **a hover throttle set too high**, MOT_THST_HOVER at twice the flown hover throttle or more. Every
  altitude-holding mode then starts with too much thrust and the copter shoots up.
- `param_audit`: a **low-battery reserve of half the pack or more** (BATT_LOW_MAH) and an **angle gain below its
  documented range**.
- `baro` (Plane): **barometer altitude that changes with the airspeed**: the slipstream makes it read 10 m or more off the GPS altitude
  once the plane reaches flying speed, so it flies lower (or higher) than it believes. Names the BARO1_WCF_FWD that corrects it.
- `landing` (Plane): **an approach that is too steep**: an automatic landing flown to its flare on a glide slope of 10 deg or more
  (ArduPilot advises 10%, 5.7 deg).
- `attitude` (Plane): **rolled over in flight** (CRITICAL): past 90 deg of bank in a mode that cannot ask for it, when no axis was
  critical against its demand. A pilot's switch into QSTABILIZE takes the actual attitude as the new demand, which hid the upset.
- `rcin`: **RC glitches**, several stick channels that fall to one impossible value for a moment. `power`: a pack that
  **collapses under load** is critical before the failsafe's timer runs out.
- `rcin` (Copter): **throttle input cut off in one step**: a failsafe preset or a throttle-cut switch flown as a real
  command. `motors`: **overpowered**, a hover throttle below what the firmware can learn. `gps`: **no date** (GPS week 0).
- `gps`: a receiver that **falls silent** is measured from its last frame to its next one. The firmware logs one NO_FIX record
  every 4 s meanwhile, which used to read as a 0.2 s dropout. The firmware's EKF variance during a lost fix names it.
- `health` (Copter): **motor outputs that froze in flight** (CRITICAL), with the firmware's iomcu_reset or iomcu_fail when it was
  raised: the board's IO processor restarted or died. The attitude, motor-power and RC losses after it name it.
- `attitude` (Copter): a loss of control that starts while AutoTune runs says so, is dated from its first swing, and points at
  the gains AutoTune started from.
- `calibration`: a helicopter that climbs on less collective than it stood on the ground with is reported as "Collective works
  backwards" (CRITICAL).
- `attitude`: a slow swing in Loiter, RTL or AUTO that ends in a loss of control is named as an oscillation even though the
  position controller moves the target with it, and points at rate gains that are too low when they are.
- `attitude` (Plane): **a stall** (CRITICAL): control was lost while the plane flew slower than AIRSPEED_MIN
  times the load factor of its bank, the limit ArduPlane itself uses. The text says which airspeed was used
  (the sensor, or GPS speed less the EKF wind). The attitude losses name it, and a compass rejection is
  listed after it. Landings, launches and hovering QuadPlanes are left out. Forum logs 57706 and 82892 now
  lead with it.
- `esc` (Plane): **a forward motor that stopped pulling at open throttle** (CRITICAL): the current fell to a
  fraction of what the same throttle drew earlier in the flight while the voltage held and the plane lost
  height and speed. A stall that follows names it and is a warning. Forum log 99302 now leads with it.
- `ekf`: **an external navigation position turned against the heading** (CRITICAL): motion capture or visual
  odometry whose north and east are more than 45 deg from the ones the accelerometers and the heading
  give. The position and velocity rejections name it (forum log 113798, a frame set up 90 deg off).
- `gps`: **a GPS and a compass that stop at the same moment** (CRITICAL) point to the unit, the cable or the
  supply they share; the report says when both are the same CAN node. The EKF variance, compass and GPS
  errors that follow name it (forum log 91009, a broken CAN cable). In a loss of control it is a warning.
- **Vibration behind EKF rejections leads the report.** When the firmware switched on vibration
  compensation in normal flight with the vibration already high on the IMU of the EKF lane in use, that
  vibration is CRITICAL and the lane's velocity, position and height rejections name it (forum logs
  94668 and 141295). The vibration measured before such a trigger is now read from that lane's IMU, not
  always from the primary one.
- `motors`: **a copter that its own correction tips over at takeoff** (CRITICAL): a motor on the wrong
  output, a motor or propeller turning the wrong way, or a wrong AHRS_ORIENTATION. The craft leans
  away faster the harder the roll or pitch controller pushes back, in a log where it never flew.
  Five forum logs now lead with it. The yaw-spin, tip-over and hover findings no longer depend on the
  motors having run fast enough for the balance test.
- `calibration` (Plane): **ailerons or an elevator that work backwards** (CRITICAL): the attitude was lost
  against a deflected surface, and in the flight before that the surface had pushed the plane the
  wrong way. Forum log 34453 now leads with the reversed elevator. QuadPlanes are not judged.
- `attitude`: **a rate controller output that oscillates all flight long** (WARN), whatever the attitude
  looks like: it heats the motors and ESCs. 11 of 89 forum copters have it. When ESCs cut out later in
  such a flight (forum logs 132194, 136727 and 143061), that finding says so.
- `get_params`: **what was changed from the firmware's defaults** (`changed_from_default`, `changed_only`), read
  from the defaults that firmware 4.3 and later writes to the log.
- Vibration compensation that switched on without vibration names the altitude controller parameters that
  were changed, and no longer advises balancing the propellers (forum log 145303).
- `param_audit`: **a custom board mounting angle that the firmware ignores** (WARN): AHRS_CUSTOM_ROLL, PIT or
  YAW set while AHRS_ORIENTATION is not 100, as in forum log 42009.
- `power`: **a current sensor that reads a load while the vehicle is disarmed** (WARN), as in forum log
  143210 (50 A before arming).
- `motors`: **a yaw spin against the controller in flight** (CRITICAL): the craft is level and still turns
  against a strong yaw output, as with a motor mount that turned on its arm (forum log 101517, which now
  leads with it) or a stopped motor. The same spin right after takeoff is also found when it is slow but
  lasts, and on QuadPlanes (forum log 20896, an X frame whose arms twist).
- `thrust_loss`: **a motor that stops while the copter stays level** shows as a yaw spin against the
  controller at full throttle (forum log 139836, a broken motor wire), and **a motor that grips again**
  after its opposite had run out of travel throws the craft the other way (forum log 137474).
- `param_audit` (Plane): **pitch control too weak: elevator barely used** (WARNING). When a plane loses
  pitch first, at flying speed, and the autopilot asked for less than a quarter of the elevator while
  the nose was not coming back, the finding says so and names what the log shows held it back:
  MIXING_GAIN on a V-tail or elevon plane, the speed scaler, the integrator, or AUTOTUNE having cut the
  pitch gain in flight. The attitude loss names it. Forum logs 117787 (both), 142491, 102244 and 128317
  now lead with it.
- `calibration`: **two compasses in use that point different ways** (CRITICAL). When they differ by
  more than the firmware's own 60 degree limit, steadily and with the craft disarmed on the ground,
  an orientation parameter is wrong. The finding names the compass and the missing turn when the
  flight shows it: as the craft tilts, a compass read the right way round has a constant vertical
  field. Forum log 135496 (compass 2 needed Yaw 270) now leads with it.
- `calibration` (Plane): **a rudder that works backwards** (CRITICAL), measured from flight: the nose
  accelerates away from the side the rudder was asked for. The effects of aileron, elevator and yaw
  damping are removed first; a rudder that only repeats the aileron is not judged, because adverse yaw
  would look the same. An attitude loss on such a plane names it. Forum log 107732, 806 s of
  flight that ended in a roll, now leads with it.
- `events`: **a commanded disarm that dropped a vehicle flying under control** (CRITICAL). A switch,
  rudder or ground-station disarm stays a note when it may have been the pilot's emergency stop. It
  is the cause when the vehicle was 10 m or more above the place it armed at, held its attitude to
  within 15 degrees for the two seconds before, and then fell. EKF rejections during the fall become
  warnings, and faults it had flown through are listed after it. Forum log 102748 (an arm switch
  moved at 40 m) now leads with it.
  The motor emergency stop (EV MOTORS_EMERGENCY_STOPPED), which leaves the vehicle armed, is reported
  and judged the same way.
- **EKF position, velocity and height rejections that begin during critical vibration name it.**
  Forum logs 115319 and 129116 gain the link.
- `param_audit` (heli): **a collective range that leaves the swashplate no cyclic travel**
  (WARNING at the end of the 1000-2000 us servo travel, CRITICAL past it). H_COL_MIN or H_COL_MAX
  there takes the servos to their end on collective alone. Forum log 138795 (H_COL_MAX 2100), which
  tipped over at takeoff, now leads with it.
- `thrust_loss` (QuadPlane): **a VTOL motor that fails in the hover and tips the plane over**
  (CRITICAL). The Copter test on the motor outputs now reads the Q_ frame and motor parameters. It
  is applied below half of AIRSPEED_MIN, where the wing cannot tip the plane, and not to tilting
  motors. Forum logs 140907 (motor 4) and 144100 (motor 3) now lead with the motor.
- **An attitude loss on a copter that was never tuned names that**, when no other finding explains it.
  Forum log 146609, flown and lost on firmware defaults, now leads with the missing tune.
- `gps`: **a GPS altitude that ran away from the barometer** while the receiver still claimed a 3D
  fix: 40 m of change between the two within 10 s (WARNING; CRITICAL when EK3_SRC1_POSZ makes the
  GPS the height source). EKF rejections that begin during it name it. Forum log 141345, where the
  GPS altitude fell 340 m in 14 s and the barometer 23 m, now leads with it.
- `ekf` (Copter): **an EKF height that drifts once the motors spin** (WARNING). The vertical
  accelerometer reading shifts on every IMU as the motors start, no vertical-velocity source is
  configured, and the EKF believes the craft is moving while it stands on the ground. Forum logs
  145352 and 145616 (three flights) get it.
- `events`: **a mission item that disarmed the vehicle in flight** (CRITICAL). A DO_AUX_FUNCTION
  item that disarms runs as soon as the item before it is done and does not wait for a landing. The
  finding reads who gave the command from AUXF.source; a pilot's own disarm switch stays a note.
  Forum log 138209 now leads with it.
- `param_audit` (Copter, heli, QuadPlane): **a rate integrator switched off by its limit** (WARNING).
  An IMAX of 0 holds the I term at 0 whatever the I gain says. An attitude loss on such a vehicle
  names it. Forum log 142017 (Q_A_RAT_PIT_IMAX 0) now leads with it.
- **A navigation fault the vehicle had flown through is listed after the loss of control.** A GPS,
  compass or EKF finding that ended 10 s before the loss, or had been running for a minute, stays
  critical, says how long the vehicle flew on, and no longer leads the report.
- `esc`: **power lost by the motors of a big craft, or shortly before the throttle was cut.** The
  current floor now scales with the craft, and the motor outputs are judged only until the throttle
  is cut, so a vehicle that fell for two seconds and then lay armed at idle counts. Forum log 141765
  (60 A to 1.7 A at full throttle) now leads with it. A craft already lying still on the ground when
  the current ends no longer counts (135472, 146546).
- `launch` (Plane): **a launch thrown too steeply to fly** (CRITICAL). When a hand or bungee throw
  leaves with the nose at 45 degrees or more, the limit at which the firmware itself refuses a
  launch, and the plane is back at its launch height within seconds, the finding gives the angle,
  the height it reached and the time. The stall's attitude finding names it, and an attitude finding
  from the wreck lying armed becomes a warning. Forum logs 141884 (70 degrees) and 143223 (65) now
  lead with it; the other throws in the fixed-wing logs were at 1 to 21 degrees.
- **Attitude losses name the fault that was already running**: a battery below its critical voltage,
  RC values flown as stick input, a yaw spin against the controller, or the same loss on another
  axis. Ten of the real logs gain such a link.
- `param_audit` (Copter): **a throttle-based harmonic notch that cannot follow the motors**
  (WARNING). With INS_HNTCH_MODE 1 the notch centre moves with the square root of throttle over
  INS_HNTCH_REF; when REF is at least twice the learned hover throttle the notch sits far below
  the motor noise in hover. Forum log 139585, whose cause was this setting, now has it first
  (benchmark: top finding 43 to 44 of 74, cause first 41 to 42 and in the top three 49 to 50 of
  67).
- `config`: **an arm/disarm switch that disarmed the vehicle as the RC link returned** (CRITICAL).
  When the switch disarms the vehicle in flight within 10 s of the radio failsafe clearing, the
  failsafe had done its job and the switch channel brought the vehicle down; the finding says how
  soon after the clear it happened, which switch channel RCIN shows in its disarm position (read
  as the firmware does: RCn_REVERSED only with RC_OPTIONS bit 7, no pulse below 800 us), and how
  to test the receiver's failsafe output. The events check's in-flight disarm at that moment names
  it as the explanation. Forum logs
  135872 and 141707 now carry their cause in the top three (cause in the top three 45 to 47 of 59);
  none of the 24 other switch disarms in flight comes within 30 s of a failsafe clearing.
- `thrust_loss` (Copter): **a motor that failed on a copter with power to spare** (CRITICAL).
  Copter's own thrust-loss check judges only a level, controlled copter sinking at high throttle,
  so it stays silent on a copter that hovers low in its range or tips over at once. When one motor
  is held at its maximum output for a second while the others have headroom and the opposite motor
  is lowest, the attitude was under control for the half second before that motor reached
  maximum, and the attitude error then passes 30 degrees tilting toward that motor's side, the
  finding names that motor. Forum log 138968, where motor 1 stopped at a 15% hover, had no
  critical finding at all and now leads with it; the motor-failure logs 138534 and 146546 now lead
  with the failed motor instead of the attitude loss it caused. Category first 37 to 40, in the
  top three 47 to 50; cause first 39 to 40 and in the top three 43 to 45 of 59. The pattern
  appears in no flight without a thrust loss. An attitude loss that starts within 5 s of a thrust
  loss beginning names it as its explanation.
- `motors` (Copter): **underpowered** (WARN). A copter that hovers at 62% throttle or more
  (MOT_THST_HOVER, else the in-flight median of CTUN.ThO) has little thrust left for climbing,
  wind and attitude corrections; ArduPilot calls 0.2-0.6 the usual range. A thrust-loss finding
  on such a copter names it as the explanation and follows it; at 0.6875, where the firmware stops
  learning MOT_THST_HOVER, the finding says "at least" unless the value was set by hand with
  learning off. Forum log 144361, labelled underpowered
  (hover 0.6875), now leads with its cause: cause in first place 33 to 34 and in the
  top three 36 to 37 of 48. No other log changes.
- `firmware`: **a battery failsafe the pilot overrode** (WARN). When the pilot or ground station
  takes the mode back within 30 s of a battery failsafe's mode change and the vehicle stays armed
  for a minute or more, the finding says so, with how long it flew on. Benchmark log 140954_0,
  whose pilot cancelled the RTL and flew 599 s more until the pack collapsed, gets it; no other
  log does.
- `config` (Plane): **a reversed flap input** (WARN). When the RC flap input (RCx_OPTION 208) is
  reversed and the log shows the flaps fully out with that switch at the low end of its range for
  2 s or more armed, the flap direction was set on the input instead of the servo, so an RC
  failsafe moves the flaps the wrong way. Benchmark log 141676_0, whose flaps behaved exactly so,
  now leads with it: top-1 25 to 26, cause in first place 22 to 23 and in the top three 30 to 31
  of 41.
- `param_audit` (Copter): **initial tuning parameters never set** (WARN). PARM.Default (4.1 and
  later) holds each parameter's firmware default. When the rate PIDs, gyro filter, MOT_THST_EXPO,
  MOT_BAT_VOLT_MAX/MIN, acceleration limits and harmonic notch (at least 12 of these 17 logged)
  are all still at their defaults, the copter was never set up for its airframe; the finding says
  when that left out voltage compensation or the notch. Forum logs 146609 and 144361, where
  experts said the parameters were at defaults, and benchmark 144427 get it; every other copter
  log on the benchmark and 4 forum pools changed 4 or more of them. The benchmark is unchanged.
- `calibration` (Plane): **an attitude estimate mirrored against the GPS motion** (CRITICAL). A
  plane banks into its turns and pitches with its flight path. When, in at least 100 samples of
  banked, turning flight, 90% bank away from the turn the GPS course shows and the pitch moves
  against the GPS flight path (negative correlation), the board is mounted differently from
  AHRS_ORIENTATION and every stabilized mode corrects the wrong way. Forum log 33501 (an expert
  named the orientation; the plane dove in RTL while its attitude read nose-up) banks against
  1596 of 1596 turns with a correlation of -0.90 and now leads with this; of the 12 other plane
  logs with enough turns the highest share is 0.64. The benchmark is unchanged.
- `param_audit` (Plane): **flew below AIRSPEED_MIN at full throttle** (WARN, timed). When the
  airspeed sensor read below AIRSPEED_MIN (ARSPD_FBW_MIN before 4.5) while the throttle output sat
  at THR_MAX, in flight, for 10 s without a break, the plane could not reach the slowest speed it
  is set to fly: under-powered, too heavy, or flying that close to the stall. Forum log 143696
  (an expert found it flying near the stall with the throttle pinned) holds it for 46 s; every
  other plane log on the benchmark and 4 forum pools for 2.3 s at most, during the launch. Logs
  without an airspeed sensor in use are not judged. The benchmark is unchanged.
- `attitude` (Plane): a roll critical now says when **the roll surfaces were not correcting**:
  the aileron output (`AETR.Ail`, before the flaperon/elevon mixers) stayed within 5% of neutral
  for 3 s or more while roll was over 15 deg off its target in a fixed-wing mode. When the speed
  scaler (`AETR.SS`) sat at its 0.001 floor while the GPS ground speed was above `AIRSPEED_MIN`,
  it names that too: ArduPlane holds the surfaces in VTOL-assisted flight when the airspeed
  estimate is low, and the estimate (`CTUN.As`) was near 0. Forum log 146120 (a Y3 tilt-rotor
  with no airspeed sensor that rolled in 12 s after switching to FBWA) now says so, with the
  estimate at 0.0 m/s and the ground speed at 17 m/s; its flaperons only reproduced the flat
  aileron. On the other 28 plane logs of the benchmark and pools the longest such run was
  0.3 s. The note never changes the severity; the benchmark is unchanged.
- `attitude` (Copter): **a lean target swung by the velocity loop** (WARN). AC_PosControl adds its
  horizontal velocity PID output to the path's acceleration and turns the sum into the roll/pitch
  target, and PSCN/PSCE log both (TA and DA). When, in 30 s windows of position-controlled flight,
  what the velocity loop adds swings by at least 0.7 m/s^2 RMS (about 4 deg of lean, steady wind and
  drag lean removed) while the attitude follows its target within 0.55 of that swing, in at least
  6 windows and half of all, the warning says the roll/pitch target is moving because the velocity
  loop is, and names the parameters for the log's firmware (PSC_NE_VEL_P/I/D, WP_ACC, WP_JERK in
  4.7; PSC_VELXY_P/I/D, WPNAV_ACCEL, WPNAV_JERK before) with their values. The benchmark's "Pitch
  peaks in AUTO turns" (145382_0), where the expert blamed the velocity loop and called the attitude
  tune fine, had only EKF, RC and GPS warnings; it now leads with "Velocity loop swinging the lean
  target (AUTO)" at 26 s (27 of 36 windows, 0.88 m/s^2, 1.8 deg attitude error). None of the other
  24 copter logs with a 30 s PSCN window in the benchmark and forum pools gets it. Benchmark: top-1
  24 -> 25, top-3 32 -> 33, cause top-1 21 -> 22, cause top-3 29 -> 30, false criticals unchanged.
  Fitted on that one log, so how often it finds the next one is not known yet.
- `attitude` (Copter, heli): a lean warning or critical now **names the motor that lost thrust**
  when one corner fell at full output: just before the lean error passed 30 deg, that motor was
  at full output and the opposite one at minimum for at least 0.3 s, yet the body kept turning
  toward it against the rate the controller demanded. Copter's own thrust-loss check stops judging
  past 30 deg of error, so a sudden motor, ESC or propeller failure that flips the copter in under
  a second had no finding naming the motor. Forum logs 146546 and 138534, where experts named
  motor 1 and motor 2, now say "Attitude tracking failure (roll) as motor N lost thrust" and lead
  the recommendation with inspecting that motor. Every other copter lean finding in the benchmark
  and 29 forum logs shows the pattern for 0.2 s or less, or moving between corners, and gets no
  note; the benchmark is unchanged. The note never changes the severity.
- `motors` (Copter): **a yaw spin against the controller right after takeoff** (CRITICAL). When,
  in every flight of the log and within 2 s of leaving the ground, the copter yawed beyond 30 deg/s
  one way for 0.3 s while the yaw demand and the yaw output (RATE.YDes, RATE.YOut) pointed the
  other way, peaking at 90 deg/s or more, the yaw correction is feeding its own error: the motors
  or props turn opposite to what FRAME_TYPE assumes. The recommendation names the reversed frame
  types and the motor direction check. Benchmark log 144952_0 (a props-out build on FRAME_TYPE 1,
  both flights spinning 1.1 s after takeoff, fixed with FRAME_TYPE 18) led with a pitch failure
  and now leads with this. Across the benchmark and 4 forum pools (53 copter logs) no other log
  fires; the nearest stretch starts 5.8 s after takeoff in one flight of two. The benchmark scorer
  counts this title as naming a configuration cause as well as a motor one.
- `gps`: **a receiver at the edge of 5 Hz whose late frames made it unhealthy** (WARN, timed).
  The slow-receiver warning needed the firmware's timing rule to fail for 10% of the armed time.
  Below that, a receiver is now reported when the rule failed at any moment (ArduPilot then shows
  "Unhealthy GPS"), or when its late frames were followed within 0.5 s by the EKF's position test
  ratio rising above 0.8, at least twice and for at least half of those rises. Benchmark log
  142202_0 (an Emlid receiver at 202 ms, "Unhealthy GPS" with good satellites, fixed by enabling
  fewer constellations) had no finding at all; it now leads with this one. In 142202_1 each of the
  four EKF position rejections came 0.1 s after a late frame, and the finding now names the
  receiver. No other benchmark or forum log is reported.
- `gps`: **a GPS the pilot switched off is not a lost fix.** With a GPS Disable aux switch
  (RCx_OPTION 65) high, ArduPilot logs GPS.Status as NO_FIX whatever the receiver sees, and it
  announces every switch move ("RC14: GPSDisable HIGH"). Those windows no longer count as a fix
  loss; when nothing else is left, an info finding says how long the pilot had the GPS off, and a
  real loss outside them stays critical and says the switched-off time was left out. Forum log
  146546 (a VIO copter flying with the GPS switched off for most of the flight) led with "GPS lost
  3D fix" (critical, 398 s); it now leads with the roll failure the expert explained. No benchmark
  log uses the switch, so the benchmark is unchanged.
- `gps`: **a vertical velocity that lags the receiver's own altitude** (WARN, per receiver). In
  10 s windows of flight with vertical motion, the climb rate of GPS.Alt is lined up with GPS.VZ;
  when every window (at least three) needs VZ shifted 0.3 s or more later, the finding names the
  receiver and the lag. ArduPilot's EKF gives a GPS sample's position and velocity the same delay,
  so it fuses such a vertical velocity late and no GPS_DELAY_MS setting can fix it; with
  EK3_SRC1_VELZ = 3 the height estimate trails the real climb. Benchmark log 145422_0 (a RemoteID
  module relaying GPS data, altitude oscillating) shows 0.40-0.50 s on GPS2, the receiver in use
  all flight. On the other 46 benchmark and 7 forum logs, the 29 receivers with three or more
  such windows show at most 0.05 s in their least-lagged window (single windows reach 0.85 s,
  hence the every-window rule); 29 more had too little vertical motion to be judged. It compares
  the receiver with itself, so a device that delays its altitude and velocity alike is not caught.
  It leaves every benchmark score unchanged: the finding holds for the whole flight, so it has no
  time and is listed after 145422_0's timed warnings, at sixth place.
- Incident timeline (Plane): **the moment a plane hit the ground**. Plane has no crash check of
  its own, so a plane log had no impact unless it ended armed or a flare touched down hard. A
  stop from flying speed (8 m/s to under 1 m/s within 2.5 s) with a jolt of 40 m/s^2 or more,
  after sinking at 4 m/s or faster, is now the impact, and what happens on the ground afterwards
  is listed after it. On the 13 benchmark and 4 forum Plane logs it marks 3 of the 8 labelled
  crashes and forum 128317's dive into the ground (sinking 5.1-13.2 m/s, jolts 71-92 m/s^2), and
  nothing else: a MANUAL glide-in with the throttle cut (2.4 m/s, 43 m/s^2) is not marked. The
  other crashes have no such stop in the log. Benchmark log 142491_1 now names its cause first.
- Incident timeline (Plane): **a plane log that ends in a dive** has its impact at the end of the
  recording. When the last second of an armed plane's log still shows the first GPS receiver, with
  a 3D fix, at 8 m/s or more and sinking 4 m/s or more, the recording stopped within a fraction of
  a second of the impact, before or after it (a caveat says so). Such logs carry no arm records at
  all (LOG_DISARMED=0), so "log ended while armed" could not mark them. It marks 4 of the 5 labelled
  plane crashes the stop rule misses (117787_0, 117787_1, 137589_1, 141884_0: 18.9-39.5 m/s,
  sinking 6.5-67.2 m/s), so the timeline now has an impact for 7 of the 8 labelled crashes. The
  other 13 benchmark and forum plane logs (and forum VTOL crash 146120_0) end at rest, at most
  0.2 m/s on the 8 that did not crash and 0.9 m/s on any, so this rule leaves them alone; none of
  them ends in normal flight, so that case is untested on real logs. 143223_0 stays unmarked: its
  GPS had no fix during the 3 s flight and the IMU jolt was 39 m/s^2. Checked afterwards on 30
  newer forum logs: it marks three plane crashes (143625, 143698 and 33501's nose dive) and no
  other log. It leaves every benchmark score unchanged: the impact is the last moment of the log,
  so only one finding (an EKF warning in 117787_0's last sample) starts after it.
- `attitude` (Copter, heli): a lean warning or critical now says when it **began as an uncommanded
  oscillation**: at least four roll- or pitch-rate swings in alternating directions (RATE, averaged
  to 10 Hz, each above 30 deg/s) running into it while the attitude target moved less than 15 deg.
  That is the controller overcorrecting (gains, filters or acceleration limits too aggressive for
  the airframe, or a flexible frame), and the recommendation leads with the retune. It only adds to
  an existing lean finding and never changes its severity. Benchmark: the 50 kg copter of 145571_0
  (6 roll swings growing from 58 to 228 deg/s, target within 2.7 deg) now names the oscillation in
  its top three (cause top-3 24 -> 25 of 41), and 141734_0 (labelled with large oscillations) gets
  the note on its existing critical; top-1, top-3 and false criticals are unchanged.
- `motors` (Copter): **yaw imbalance**, a yaw controller output held to one side for 90% of the
  flight (RATE.YOut beyond 0.15 of full authority). The motors were fighting a constant yaw
  torque: twisted or misaligned motor mounts, a motor or prop making more torque, a badly
  calibrated ESC. Copter's own "Yaw Imbalance" message waits for the yaw I term to reach 75%
  of its maximum; both benchmark logs labelled with a mechanical yaw bias (128873_2, 141734_0)
  stayed below that and now show it in the top three. No other benchmark log is flagged.
- `calibration` (Copter, heli): **a stick that rests outside its trim deadzone**. ArduPilot reads
  no input while a stick is within RCn_TRIM +/- RCn_DZ; a resting stick outside that band is a
  constant roll, pitch or yaw command, so Loiter drifts and the nose turns away in Auto. The
  finding names each channel, where it rests and for how much of the armed time. It is the
  labelled cause of four benchmark logs (143210_0, 145232_0, 145429_0, 145429_1) and appears on
  no other benchmark log.
- `attitude` (Plane): a critical now says when the **rate controller's integrator held the surface
  against the demand**. The roll and pitch controllers command the aileron and elevator as the sum
  of their P, I, D and FF terms (PIDR / PIDP); when the I term pointed the other way and outweighed
  the rest for most of the failure's first 1.5 s, the surface never moved the way the demand
  asked. Forum 128317 (a FBWA dive that did not pull out): 13 deg of down elevator held by the
  integrator against 10 deg of pull from the other terms, so the elevator only crept back to
  neutral, as the pilot saw. It also appears on the benchmark's 117787_0 and 137589_1, and on no
  flight that ended normally.
- `param_audit` (Copter, heli): **no EKF yaw source for compass-less flight**. With no compass in
  use, EK3_SRC1_YAW must name another yaw source on a Copter: GSF (8), GPS yaw (2, 3) or
  ExternalNav (6). The EKF sources page says Copter needs it set explicitly, unlike Plane.
  Benchmark log 138886 (an in-flight yaw reset that tilted the copter, EK3_SRC1_YAW=0 with every
  compass off) now names it; the three compass-less copters among the validation logs that set
  EK3_SRC1_YAW=8 stay clean.
- `landing` (Plane): **a flare that did not slow the descent**. For each automatic-landing flare
  the firmware announces ("Flare 2.0m sink=1.92 ..."), the check follows TECS.dh to the
  touchdown and reports a flare that reached the ground still sinking at half its starting rate
  or more, with the flare's height, its time to the ground, LAND_FLARE_ALT / LAND_FLARE_SEC,
  the TECS_LAND_SINK target and the touchdown jolt. The touchdown of the log's last such flare
  is the incident's impact, so what happens on the ground afterwards is listed after it. Forum
  log 142129 (flare started too low, fixed by raising LAND_FLARE_ALT) now names its cause: 2.07
  and 1.36 m/s at touchdown against a 0.25 m/s target. Validated on 26 flares in 23 Plane logs,
  21 of them downloaded for this: the 12 soft touchdowns stay clean, all 8 reported flares hit
  the ground at 26-81 m/s^2, and four hard touchdowns that kept less of the sink are missed. The
  benchmark counts it towards the configuration category, as it names the flare parameters.
- `attitude` (Plane): a loss of control that began above AIRSPEED_MAX, on a flight that spent
  much of its time there, now says the speed it began at and how much of their tuned deflection
  the surfaces had (SCALING_SPEED / airspeed, Plane::calc_speed_scaler). The report's first
  finding then points at the airspeed parameters instead of leaving them four findings down:
  forum logs 137589 (a wing at 50 m/s on AIRSPEED_MAX 28, surfaces at 0.30x) and 142491
  (TAKEOFF at 27 m/s on AIRSPEED_MAX 22, 0.56x), where the thread traced the crash to
  SCALING_SPEED and the airspeed range. It states the measurement only: forum log 136852, whose
  thread blamed roll tuning, shows the same.
- `esc` (QuadPlane): **VTOL motors lost power while still commanded**. A QuadPlane's VTOL motors
  run the multicopter motor library under Q_ parameters (Q_M_SPIN_MIN, Q_M_PWM_MIN/MAX) on the
  outputs whose SERVOn_FUNCTION is a motor; the copter power-cut test now runs on them, and ESC
  temperatures are read on planes too. Forum log 142142 (a 4-in-1 ESC overheating in an enclosed
  fuselage: 46 A to 0 A with the motors at 1800+ us) now opens with it; no other of the 38
  plane logs triggers it.
- `config`: **an arm/disarm switch on a stick channel** (RCx_OPTION ArmDisarm, ArmDisarm with
  AirMode or Arm/Emergency Stop on the roll, pitch, throttle or yaw channel of RCMAP_*): a stick
  movement then disarms the vehicle in flight. An in-flight disarm by RC switch with this set is
  a WARN that names the stick, not a commanded INFO. Found by forum thread 144992 (RC4_OPTION 153
  on the yaw stick of a QuadPlane); no other of the 145 validation logs has it.
- `firmware` (QuadPlane, Plane 4.7+): **VTOL thrust loss** ("Potential VTOL Thrust Loss (n)",
  CRITICAL, with the suspect motor). The copter `thrust_loss` check does not run on a plane, so
  this message went unreported beyond its ERR record. The QuadPlane transition-failure and VTOL
  assist messages are now confirmed on real forum logs (140907, 142096, 143642, 143882).
- `gps`: **poor reported accuracy in flight**. EKF3 starts using a GPS only once its horizontal
  accuracy is within 5 m and holds it to 1.3 times that once in use (EK3_CHECK_SCALE scales
  both); GPA.HAcc outside that for 10 s at a stretch in flight is a WARN. On the benchmark it
  fires only on 141345_0, the GPS glitch that corrupted the height before the crash.
- Vibration compensation (FAILSAFE_VIBE, "Vibration compensation ON") now says what the measured
  vibration was in the 3 s before. The firmware triggers it from the EKF's vertical innovations,
  not from the vibration level, and on the benchmark and forum logs it split cleanly: peaks of
  57 m/s^2 and more with clipping at crashes and tumbles, at most 15 m/s^2 with no clipping
  where the helpers found a height-estimate cause (a GPS glitch, poor GPS accuracy, prop wash on
  the barometer, an oscillating altitude controller). In the second case the finding says
  vibration did not trigger it and points at those causes.
- `gps`: **a receiver too slow for the autopilot**. AP_GPS counts a frame more than 245 ms after
  the last as delayed and holds the receiver unhealthy after two in a row or with an average
  of 215 ms; the same rule is applied to GPA.Delta, and a receiver unhealthy by it for 10% of the
  armed time is a WARN. It fires on one benchmark log: two NMEA receivers at 1 Hz (138886_0),
  which ArduPilot does not configure itself.
- `power` (multirotor): **the battery monitor is not reading the flight pack**. A configured
  voltage-and-current monitor whose current never reaches 1 A over 10 s of flight, or whose
  voltage stays under 4 V, is wired or set up wrong, and the capacity failsafe, current-based
  compass compensation and the voltage failsafe work from a wrong number (WARN). It fires on
  two benchmark logs with unconfigured sensors (141734_0, 144203_1) and one forum log reading
  0.11 V in flight.
- `health` check: **the flight controller was reset by its watchdog**. The firmware writes
  WDOG only on the boot after a watchdog reset; the finding names the fault type (a hard fault
  is CRITICAL, as the wiki calls it extremely serious), the fault line and task, and whether
  the vehicle was armed or its safety switch off at the reset. A telemetry log's `WDG:` text
  is read too. The same check reports a main loop stalled while armed (MON, WARN at the
  firmware's 500 ms main_loop_stuck line) and internal errors decoded by name from PM.InE or
  the "Internal errors 0x.." message, which the startup-message check no longer repeats.
  Validated on four forum watchdog logs; no benchmark log changes.
- Logging advice for Plane and Rover. Which LOG_BITMASK bit to turn on for a missing message
  was given for Copter only, as the bit numbers differ; Plane and Rover now get their own
  (Plane RC bit 13 and COMPASS 10, Rover RC 14 and COMPASS 11, from each vehicle's defines.h).
- `firmware` (QuadPlane): a forward transition that timed out ("Transition failed, exceeded time
  limit", CRITICAL, with the QLAND/QRTL it triggers counted as a failsafe mode change) and the
  VTOL motors assisting fixed-wing flight for low altitude or a large attitude error (WARN).
- `baro` check (multirotor): **the barometer follows the throttle**. Against the GPS altitude,
  with the slow drift between them removed, a baro reading that rises and falls with CTUN.ThO
  is prop wash or duct airflow on the barometer, which makes altitude hold surge. It fires on
  the two benchmark flights of the cinewhoop whose thread found exactly this (145480) and on no
  other log.
- `circling` check: **toilet bowling**, which the README listed as not detected. In LOITER,
  POSHOLD or QLOITER, the position error (PSCN/PSCE) turning the same way around a still target
  (a target the pilot moves faster than 2 m/s is not judged), orbit after orbit; the wiki ties it
  to a compass problem. Validated on a forum QuadPlane that
  toilet-bowled once a fan was fitted (3.8 turns) against its log without the fan (0.3) and the
  48 benchmark logs (at most 0.8).
- `esc` check (multirotor). **Motors lost power while still commanded**: the battery current
  collapses in flight while the motor outputs still ask for thrust, the pack voltage holds and
  the log keeps running, so only the ESCs stopped drawing power (an ESC protection shutdown or
  a failed ESC power feed). This is the signature the forum's helpers diagnose by hand; on
  the 48 benchmark logs it fires only on the labelled ESC-overheating crash (132194_0).
  **Hot ESCs**: ESC telemetry temperatures held at or above 80 degC, the bottom of BLHeli_S's
  programmable thermal-protection range (WARN above its 140 degC top); a reading already that
  high on a stopped motor at power-on is named and not judged.
- `param_audit`: MOT_BAT_VOLT_MAX / _MIN that the pack never enters. The firmware clamps the
  resting voltage into that range before scaling thrust, so a pack above MAX all flight (a 12S
  pack with the 6S default left in) gets no voltage compensation, and one below MIN gets its
  gains raised all flight. Found on one benchmark log (140954_0).
- `param_audit` (Plane): **flew far above AIRSPEED_MAX** (CTUN.As above it for 20% of the flight
  or more), with the surface speed scaling that results (SCALING_SPEED / airspeed, as
  `calc_speed_scaler` applies it), and **AIRSPEED_MAX not above AIRSPEED_MIN**. On the
  benchmark it fires on the six plane logs whose threads found the airspeed parameters wrong
  for the airframe and on one with MAX 8 below MIN 9, and on no other plane.
- `param_audit`: an EKF3 primary height source of GPS or rangefinder (EK3_SRC1_POSZ 3 / 2) is
  noted with what the EKF sources page says of it; a GPS glitch corrupts a GPS height directly.
- `events`: a disarm while still flying, with who did it (ARM.Method decoded: switch, rudder,
  GCS, a failsafe, ...). An autopilot-initiated one (a failsafe or termination) is a WARN; a
  commanded one is INFO, since it is most often the pilot's emergency stop after control was
  lost. A disarm right after a LAND_COMPLETE_MAYBE is a landing, not flight.
- `circling` runs on logs from before 4.1: the position controller's older records (NTUN of Copter 3.5 and older, PSC of 3.6 and 4.0) are
  read as PSCN and PSCE, in metres. It could not run on any of them before.
- Plane 4.0 and older: the throttle and airspeed fields of that time (CTUN.ThrOut and Aspd, QTUN.ThrOut) are known to every check, so that
  flying far above ARSPD_FBW_MAX is found there too (forum log 70227).
- `param_audit` (Plane): flying a few percent above AIRSPEED_MAX, as gusts do, is no longer "far above" it; it takes 10% (forum logs 73058, 42576).
- Copter 3.2 and 3DR Solo logs: battery voltage and current are read in volts and amperes, not in hundredths. The battery checks skipped
  such logs, and one reported 96 A on a disarmed craft that drew 1 A (forum log 37003).
- `compass`: a compass the EKF never used is known as a backup on 4.0 and older too, and the motor current is also read from the CURR record
  of Copter 3.5 and Plane 3.8.

### Fixed
- `compass`: interference that is under 30% over the throttle range of the flight, but above it at full throttle as CompassMot counts, is no longer left out
  (forum logs 79441, 100508).
- `attitude`: a lost heading is no longer put down to a motor mixer without room when the yaw controller never asked for more than MOT_YAW_HEADROOM
  always leaves it: the yaw rate gain is named instead (forum log 17089).
- `attitude`: a brief excursion is no longer called "a gust or aggressive input" when the target stood still (forum log 64179).
- `consequences`: critical vibration or clipping that is the body's own roll or pitch swing, as the gyro and the accelerometer of the same records show, names that
  oscillation as its cause (forum log 99121).
- `attitude` (QuadPlane): a swing that the pilot's stick asked for is no longer called a growing oscillation of the lift motors (forum log 8805).
- `events`: a battery failsafe of a monitor that never read a pack's voltage is a warning that says so, not a critical fault (forum log 32272).
- `events`: "AutoTune waited instead of tuning" is also given for a tune that gave a test every 8 s or less often, and says what the firmware
  named as the reason (forum logs 57807, 103338, 76889).
- `attitude`: a tailsitter that turns onto its tail after a switch to a VTOL mode has not lost its attitude (forum log 45514). Tailsitters set up before
  Q_TAILSIT_ENABLE with Q_TAILSIT_MOTMX are now recognised everywhere.
- "Low GPS satellite count" carries the time the count first was as low as the text says, and the time of the last frame when the receiver fell silent. It could carry the time of the take-off instead.
- A copter that tips over at the height it already had for five seconds is now said to have gone over on or close to the ground, not to have hit it.
- Where two motors work about as hard, the motor imbalance finding now names the side that carries more, and does so on a quad too.
- A copter whose throttle never came near a hover and whose barometer stayed down is no longer said to have flown because the EKF height drifted.
- An attitude or heading error that begins while the motor interlock is off now names the interlock, and the interlock finding is then a warning instead of a note.
- A GPS fault that had been running for a minute or more no longer stands in front of a motor that then lost its thrust, and two receivers that lose their fix together say so once.
- A battery voltage that goes up and down with the motor outputs is reported as a wrong reading also when the current sensor is dead, and it is no longer judged as a sudden voltage drop.
- A log without accelerometer records that stops right after both stages of the land detector now says that the copter had landed, instead of a power loss, brown-out or crash.
- A throttle stick that goes to zero in Stabilize or Acro stops the motors of a copter in the air. That is now reported in every case, not only when another mode followed. The time a copter lies on the ground with idle motors no longer counts as flight, a hard touch it climbed away from no longer counts as the impact, and an "EKF variance" that cleared before the takeoff no longer starts the incident.
- `firmware`, `events`: an **"EKF variance" that cleared before the takeoff** is a note, and no longer opens the report or counts as the onset (forum logs
  13356, 13607).
- `attitude`, `thrust_loss`: **a tip-over at takeoff** no longer comes with a critical failed motor of the same moment. Before any correction has worked,
  a dead motor and a wrong motor order look the same, so the order is checked first (forum log 70128).
- `health`: a single or a coax copter whose throttle closes is no longer told that **its motor outputs froze**: outputs 1 to 4 drive its vanes, and the
  firmware centres them (forum log 74336).
- `motors`, `power`: the "runs as plain PWM" note on a copter that does not lift is also given when the start-up line lists the PWM outputs in two groups, and no longer with BRD_IO_DSHOT on, where
  that line comes too early.
- `consequences`: a climb with the throttle closed no longer says that MOT_THST_HOVER can lift the craft alone: it only sets how far the mixer may raise the motors.
- `param_audit`: a switched-off yaw acceleration limit is answered with its own default (27000 cdeg/s/s), not with that of roll and pitch.
- `attitude`, `param_audit`: **a Y6 starts on a rate P of 0.1 and a D of 0.006**, on every firmware but 3.4. Its own defaults are no longer called too low, and are recognised as the
  defaults when it oscillates.
- `attitude`: how far the heading target of a QuadPlane before 4.5 can lead is worked out from Q_A_ANG_YAW_P, as it was from ATC_ANG_YAW_P on a copter.
- `vehicle_profile`: a power margin that comes from the stored MOT_THST_HOVER says so, instead of "not measured" in front of a number.
- Telemetry logs without a firmware banner call a beta or a release candidate that, not a development build, so the known firmware bugs are looked up for them too.
- `ekf`: two cores that lie apart by a constant height no longer look like a height that left the barometer and the GPS after a lane switch.
- `ekf`: **a height that ran away on the ground** says what lifts it: every reset of the height adds the rangefinder offset once, and without a heading source
  (EK3_SRC1_YAW 0) the resets go on. It said that the EKF corrects the offset with every reading and never gets there (forum log 119838).
- **The advice names the right gains of a plane before 4.1.** That release turned the old D into P and most of the old P into the feed-forward, so RLL_RATE_P
  is called RLL2SRV_D there, not RLL2SRV_P (PTCH the same). `recommend_tuning` names the feed-forward and P of a plane instead of P and D, and all gains AutoTune sets.
- `esc`: **a current sensor that reads nothing while the craft flies on** no longer makes a critical "Motors lost power while still commanded"
  (forum log 69850: 0 A in the hover and 130 A at idle).
- `power`: **a battery feed that opens under a light craft** (from 3 A on, before 15 A) is named as such, and the thrust loss of "one motor" that
  follows it points back at it (forum log 50267: 8.6 A in the hover).
- `flights`: a copter that stands armed with its motors idling did not fly, whatever speed a wandering GPS reads (forum log 77069).
- `power`: a flight controller whose supply went with a cut battery feed names the cut feed as its cause (forum log 112596).
- `power`: **an overcurrent of the peripheral ports in flight** (POWR.Flags) is reported, and a GPS or compass that stopped with it says so (forum logs
  16834, 79582, 91009 and 50142).
- `motors`: **one spin direction that works harder** is told apart from a balance problem on six and eight motors too, and where two motors run as
  hard as each other no single one is blamed (forum logs 99459, 53951 and 60077).
- `power`: **a battery current limiter that holds the throttle down** (MOT_BAT_CURR_MAX, or a pack under MOT_BAT_VOLT_MIN) is reported, critical when
  the craft sinks meanwhile (forum logs 31874 and 81810).
- `thrust_loss`, `motors`, `attitude`: **a motor that failed is named, and from the moment it began**:
  - a motor that dropped its corner once before it was pinned at its maximum is dated from that drop (forum log 17775: 228.7 s, not 234.4 s);
  - "No lift-off at full throttle" names the motor that stood alone at its maximum when it showed the thrust-loss pattern as well (forum log 28770);
  - a craft that went over and whose target the firmware then set onto it is no "brief spike" any more, and the motor it fell toward is named
    (forum log 17584).
- `events`, `firmware`: a **GPS glitch** report says when it was the EKF that disagreed with a receiver that rated itself good, and names a wrong heading
  flown at that time, instead of reading like a GPS failure (forum log 27480).
- `attitude`: "there was control left to ask for" looked at the first second only: an aileron or elevator that reaches its end within 5 s, toward the
  target, now says so, and the advice names the airspeed and the linkage (forum log 92798).
- `gps`: a receiver that **went silent** is no longer told as a 0.2 s dip of its satellite count (forum log 18553).
- `motors`: a tip-over at takeoff also tells how the craft had fought its controller before it (forum log 71298).
- `motors`: an uneven motor load is no critical finding of its own in a log whose copter tipped over at takeoff (forum log 9118).
- `param_audit`: the finding on a hover throttle set far too high no longer promises a jump at the change to an altitude-holding mode: the firmware hands
  the flown throttle over there. It says what the middle of the stick gives in Stabilize instead, and keeps the jump for a value the integrator cannot
  reach (forum logs 73296, 62151).
- `recommend_tuning`: the note on a small tracking error names the oscillation `analyze_log` reports on that axis, instead of reading as nothing to
  review (forum log 91334).
- `events`, flights: **a copter cut just above the ground had landed**, also when the land detector had not said so yet. The accelerometer decides:
  weight back within the time a fall of 1.5 m takes. The flight summary and "Disarmed in flight" now give the same answer (forum logs 104386, 83770,
  137549 and 20 more).
- flights, `log_summary`: **a barometer that jumps no longer gives a height** when there is no GPS to check it, nor a "disarmed in the air and fell"
  (forum log 63992: 2849 m while it stood on the ground). An EKF height from a rangefinder or a camera is checked against the barometer (forum logs
  39705, 73658, 119838, 142148), and a recording that stops in a roll high up no longer "lay over" there (forum logs 39705, 99897).
- `incident_timeline`: **the push of the hand in THROW mode is no impact**. The loss of roll that followed the throw is ranked as the start of the crash
  again (forum log 22556).
- `integrity`, flights, `incident_timeline`: **a recording that stops within a second of the touchdown** ended after a landing, not in an impact or an
  "in-flight power loss" (forum logs 25162, 20157, 29258, 39211 and 146624). A closed throttle with the full weight on the ground shows it.
- `attitude`, `motors`, flights: **a copter swung in a hand or on a strap with its motors at idle did not fly**, so it did not tip over at a takeoff, lose its
  attitude or land either (forum log 50653: 2% throttle and 2 A).
- flights, `attitude`: a copter that **lay on its side as the land detector saw it down** did not land, also when somebody set it upright before the end. A
  loss of attitude in STABILIZE says so when the throttle had been closed before it (forum log 14218).
- `attitude`: a loss of control **begins with the first swing** past 30 deg, counted as the firmware's parachute check counts it. One that swung through its
  target was dated after the impact (forum log 88407).
- `motors`: the **motor output imbalance** no longer averages over a tumble, where the controller drives the motors apart (forum log 40664).
- A copter that lost its attitude after it had been **sinking at full throttle on a low battery** names the battery (forum log 66804).
- **The summary no longer contradicts itself, and says what came just before the impact** (`analyze_log`, `forum_report`):
  - with 30 s or more between the leading event and the impact it says how long before the impact that was, and names the best-ranked event of the last
    30 s too (forum log 146571: a lane switch at 45 s led a flight that a cut battery feed ended at 429 s).
  - a finding that began in an earlier flight is dated in the one that crashed (forum log 120347).
  - a finding is no longer both the leading one and "context, not the onset", and what was measured at a moment or all flight long is no longer listed
    among the settings (forum logs 87096, 124060, 57348, 69107, 83731).
  - with nothing but a setting to report it says that no event stands out (forum log 42009), and with no bad ending and no critical finding it says that too.
- `flights`: a fast dive into level ground is no longer "an obstacle or higher ground" when both height sensors only lag behind the hit (forum log 87096).
- `events`, `firmware`: a crash check on a copter that never left the ground, tied down with its motors running, is no impact; the finding says what
  lean was asked for and what the craft had, and every such stretch ends "never left the ground; the crash check disarmed it" (forum log 25518).
- `motors`: the output imbalance and saturation findings give the motor's number, with its output where the two differ; they called output C5 "motor C5"
  (forum logs 50593, 56706).
- `power`: the texts on a second battery name its own settings (BATT2_LOW_VOLT), and a monitor that reads no current while another one measured the
  flight current is a note (forum log 127472).
- `recommend_tuning` names the rate gains of Plane before 4.1 as that firmware does (RLL2SRV_P, PTCH2SRV_P), and the advice on a barometer that jumps
  names only settings the log's firmware has (forum logs 13784, 10077).
- `ekf`: a compass rejection on a craft that flies on optical flow no longer says that navigation carried on from GPS.
- **What fresh readers of 19 forum logs could not find or was wrong**:
  - `incident_timeline`, `flights`: a plane that flies flat into the ground is a hit when it stops harder than a slide can, also without a steep
    descent (gh25290_1 read "landed and disarmed").
  - `incident_timeline`: one row for an error and the finding about it, "cleared" rows for errors and failsafes that ended, the phase
    `no_onset` when no onset was found, and notes that start after the impact are marked as such (forum logs 88482, 138468, 71140).
  - `attitude`: a QuadPlane that turns against the asked yaw in a VTOL mode is a warning, one whose heading stays behind is a note (forum log
    143955); a brief spike around the impact is no longer "usually a gust".
  - `motors`, `attitude` (QuadPlane): only the tilt types that yaw with their servos count as such; before 4.2 they are known by Q_TILT_MASK.
  - `vehicle_profile`: no "healthy power margin" beside a motor that stood at its maximum for a tenth of the flight, or from a hover the log does
    not show; an empty pack is named beside the margin (forum logs 38145, 145200, 87342).
  - `health`: a NaN in a calculation is told as one, dated from its ERR record, with the command just before it and the source line, and no
    longer as a failing bus (forum log 115598).
  - `recommend_tuning` tells a plane without lift motors to fly level, not to hover; `circling` wants the craft to stay out on its orbit (forum
    log 144548); the setup line says when no compass is in use; the advice on a shared mode channel does not promise a check that the log
    disproves (forum log 143560).
- `timeline`: **the onset is looked for in the flight that crashed, and not in what the crash itself did.**
  - A flight disarmed in the air ends with its fall, so a warning of the flight before no longer stands as the onset (forum logs 144835, 87611).
  - A loss of attitude the vehicle flew on from for 10 s or more, the lift motors' assist, and a supply or link that a hard hit knocked out are no
    longer the onset (forum logs 87408, 142096, 90510).
  - A caveat says so when nothing dated from the flight can be the onset (forum log 99712), and when the onset belongs to a log in which no
    flight ended badly and nothing is critical (forum logs 140393, 58366, 109568).
- **Texts that said more than the log shows:**
  - `motors`: "the outputs were at their maximum" stood there while the mixer held some of them back (forum logs 123689, 134598).
  - `attitude`: "back on its demand by" gave the end of the log's last excursion for every one (forum log 142096); "Heading not held (yaw)" is a note
    when the pilot held the stick at its end and the craft turned that way, and is gone for a craft that has not moved since it was armed (forum logs
    99712, 48145).
  - `power`: a pack at its low-voltage level is no longer "nearing depletion"; the text gives what the monitor had counted (forum log 48604).
  - `prearm`: a refusal the checks named once while the craft came to rest is a note (forum logs 86513, 145627).
  - `gps`: a receiver without a fix no longer quotes a refusal about the other one (forum log 86479).
  - `esc`: a forward motor that drew little current as the throttle came down is not titled "lost power" (forum log 98734).
  - `vibration`: the note on a few clips gives no episode length (forum log 76576).
- `events`: an error code whose meaning is known says it in the explanation ("ECode 2 (bad variance)").
- `recommend_tuning` says in `notes` why an analysis had nothing to recommend (forum logs 127804, 99897).
- **Whether a craft flew, how high and how it ended is decided once and told the same by every tool.**
  - An armed stretch in which the craft stood still is no flight for any check: a copter's land detector says "not landed" from the first throttle
    on, so findings read "in flight" for one that never left the ground (forum logs 23307, 123689, 134598).
  - A craft that only hopped, or whose barometer sinks in the propeller wash, is no longer said to have never left the ground, and
    `in_the_air_s` is no longer 0 for it (forum logs 121404, 27180, 121399) or for a log without a barometer (22675).
  - `max_height_m` and `max_altitude_m` are the same number: the middle one of the autopilot's estimate, the barometer and the GPS, above where the
    craft armed (forum logs 129378, 38764, 123961). `max_altitude_m` used to count from home.
  - `vehicle_profile` gives no hover throttle for a copter that did not lift off at full throttle, or had no steady level hover and no learned one (19 forum logs).
  - `log_ended_armed` is true whenever the recording stops without a disarm, also after a landing, and for a log without arming records that stops
    10 m or more up (forum log 76576).
  - A flight that the firmware's crash check ended no longer reads "landed and disarmed" when the report's impact lies in another flight
    (forum log 103707).
- `gps`: **several receivers and the compass that stop in the same second are one finding**, which points to the supply, hub or bus they share; the
  separate warnings name it as their cause (forum log 79582). It also counts a short joint stop beside a longer outage, and the compass of Copter 4.0.
- `esc`: a forward motor that loses its power is found when the throttle dips on the way or the lift motors catch the plane, if they are not on that
  current sensor. It is a warning when the motor worked again later in the air (forum log 141495).
- `rcin`, `firmware`: **radio failsafes under 2 s before a normal landing are a warning** (forum logs 121991, 118136), and the firmware's record of any of
  the counted losses joins the finding instead of standing beside it (79582, 135872, 137629).
- `param_audit`: a transition that the lift motors carried and that reached the speed is no longer "under-powered or too heavy" (forum logs 72976, 79479).
- `prearm`: EKF notes that differ only in the core or the angle are one line, "EKF yaw reset, 36 times, up to 7.1 deg" (forum log 32941); an angle
  far over the logged heading movement says so (79479). "DCM Roll/Pitch inconsistent" that comes again after the flight is no longer said to tell nothing about it (116067).
- `ekf`: "navigation carried on from GPS" is only said when a receiver had a fix in flight (forum log 143505).
- `esc`: **motors that lost their power less than a second before the recording ends** are found (forum log 29310).
- `motors`, `esc`: outputs still set to motors the frame does not have no longer halve the thrust and the mean output of the others: forum log 38145
  hovers on 62% of its thrust, not 41%.
- `param_audit`: no warning about the acceleration limit of 0 that Copter 3.2 ships with (forum logs 25282, 17266).
- `thrust_loss`: **a thrust loss that names three motors or two opposite ones in an oscillating copter is a warning**. Its text already said that no
  motor failed, but it stood as critical (forum logs 53734, 81810).
- **Ground time that counted as flight.** Copter's land detector reports no landing for a craft that tips over at idle or lies armed where it crashed.
  `attitude`, `motors`, `thrust_loss`, `events` and `rcin` now leave that time out (forum logs 66455, 65966, 20928, 67240, 55598): no loss of attitude, no
  "disarmed in flight" and no lost motor from a wreck. Motor averages count the time in the air alone, from 6 s of it on, and are critical past 400 PWM (was 300); the share of time a motor spends at its maximum is taken over the time in the air as well, and is a warning at most (was critical past 50%).
- `timeline`: a copter that climbs away from a bounce was not ended by it (forum log 69639).
- `thrust_loss`: a motor that reaches its maximum while the copter already tumbles is no longer named as the one that failed (forum log 15871).
- `attitude`: a loss of attitude is dated from its first swing past the limit, not from the one that lasts a second, which was often the tumble or the
  wreck (forum logs 55598, 19550, 109349).
- `firmware`: "Crash: Disarming" on a craft that stood level is a warning that says so (forum log 20928). The ERR record the firmware
  writes with it no longer makes it critical again, and the timeline and the flight list no longer call it an impact.
  A craft that hit hard and did not fly again crashed, however level it rests (forum log 42859).
- `motors`, `power`: **no lift-off because the motors cut out together** is told from a weak battery (forum log 22273).
- `param_audit`: BATT_CRT_MAH set as the charge used is named as BATT_LOW_MAH was (forum log 141786).
- `prearm`: a battery refusal while the monitor reads no pack no longer asks to charge it (forum logs 84469, 89333).
- `compass`: single wrong readings are told from motor interference; interference on a compass the EKF does not use no longer explains a rejection. `ekf`: a
  velocity or position rejection after "yaw re-aligned" says so and names the jump of the heading, with or without interference (forum log 47031).
- `firmware`: a terrain failsafe says so when it was the rangefinder that did not see the ground (forum log 47549).
- A switched-off rate integrator no longer explains a loss of attitude after an earlier flight that went well with it (forum log 98276).
- `query_timeseries`: **a long window keeps its peaks.** It used to show every n-th record and lost the moment that mattered: 58812_0 rolled to -121 deg
  and read as -32, 142574_0 sagged to 11.8 V and read as 22.5 V, and 69 of 366 logs lost over a quarter of their VibeZ range. It now shows the
  records that hold each field's lowest and highest value in every stretch, and says that they are not to be averaged.
- `list_events`: a change of the primary EKF core is named as one, not as "EKF_PRIMARY error" or "cleared", and an unknown name in ``kinds`` is
  refused instead of answered with an empty list.
- `vehicle_profile`, `forum_report`: a rover or boat is no longer called a quad with four motors (forum log 144108_0), a helicopter has no "X"
  layout, and a submarine no hover throttle and thrust-to-weight. MOT_THST_HOVER 0.35 and BATT_CAPACITY 3300 are the firmware's defaults: the first
  is not taken for a measured hover, the second is named as one.
- `recommend_tuning`: the throttle notch takes INS_HNTCH_REF from the throttle that was flown, not from MOT_THST_HOVER (142783_0 hovered at
  0.10 and got 0.35); a QuadPlane's notch is measured only while its lift motors hold it over one spot, not in the cruise on the forward motor; no notch values for
  firmware that has no harmonic notch (31535_1, Plane 3.8.5) or for motors slower than INS_GYRO_FILTER, where the notch would never reach them
  (138917_1: 116 Hz for motors at 19 Hz); a peak from one or two batches is of medium confidence.
  IMU.Gyr* is logged after the filters: a peak within twice INS_GYRO_FILTER (102616_0: 29 Hz for motors at 81 Hz), or one that a running notch
  leaves over (145429_1: 45 Hz would have moved to 171), no longer gives notch values.
- `log_summary`, `forum_report`, `compare_logs`: the highest altitude is that of the armed time; on the ground the EKF's height drifts (83360_0:
  30 m for a flight of 15 m).
- `compare_logs`: vibration is compared in the air only, the hover throttle is the one that was flown, stream rates (SRn_*, MAVn_*) are listed as set by the
  ground station and not as the user's changes, a log without a firmware version is no firmware change, and one that was never armed has 0 s of
  armed time instead of none (144108_0).
- Telemetry logs (.tlog): **a plane's throttle is in percent like its onboard log's** (it read 0.51 for 51 %); the log lasts as long as its heartbeats
  (46729_3 ended at 26 s of 1270 s); a record with a corrupt clock is left out; without a firmware banner the version comes from AUTOPILOT_VERSION.
- `analyze_log`, `forum_report`: a record that repeats is named once with its count (37984_0 listed 240 radio failsafes, 16 KB in one line).
  The count and the last time cover every repeat, also those beyond the ten lines listed (58812_0 said 693.8 s for 1047.4 s).
- `compare_logs`: a parameter that a later firmware renamed is compared across the two names, in today's unit, and no longer listed as removed and added.
- `incident_timeline`: an ERR record says what its code means (ECode 4 of the fence: "polygon breached").
- `rcin`: channels that all read 0 are no radio, not a receiver that holds its last frame (76791_0).
- `get_params`: a name that matches nothing says how to search. `load_param_file`: a line whose name is no parameter name is skipped.
- QuadPlanes up to Plane 4.1 drive their lift motors between Q_THR_MIN_PWM and Q_THR_MAX_PWM. The checks on a lift motor at its maximum skipped
  them, and the others read RC3_MIN and RC3_MAX, on which a motor at 86% could pass for one at its maximum (forum logs 20763, 45313).
- `events`: a disarm counts as a drop from the air only when the GPS, where it has a fix, shows that height too; a failing barometer alone no longer makes
  a landed copter fall.
- `attitude`: **a slow yaw oscillation (0.5 to 1.4 Hz) is found**: the angle loop turns such a swing into a rate target of its own, which counted as
  a demand and hid it (QuadPlane forum logs 144005, 145143).
- **How a flight ended is told as measured** (`flights`): a touchdown with a hard jolt and 2 m/s or more of sink is "came down hard at ..., still sinking at ...", not
  a plain landing, and one at 4 m/s or more "hit the ground"; a recording that stops on the ground while armed says so, with the throttle at that moment (forum
  logs 94432, 54786, 45751).
- **A later flight is no consequence of an earlier crash, however short it was**: one that was armed anew after the impact and left the ground counts from
  its arming; it used to need 30 s in the air, so the fence breach that the second flight ended on stood last (forum log 87611).
- The summary names the flight of each leading finding, of the leading event and of the impact when the log holds several, so a battery finding of the
  next flight does not read as the crash (forum logs 9874, 9118). The forum report also tells how the last flight ended when it went wrong after a crash.
- Copter 3.2 logs in which the disarm is missing are split into their flights where the record paused (forum logs 25282, 44767, 143010).
- `param_audit`: "Flew far above" the airspeed maximum is not said when the plane has no airspeed sensor in use and the GPS shows less than half the estimate:
  the estimate is what is wrong (forum log 91518).
- `param_audit`: a rangefinder that is the EKF's height source and reads far too low in flight is a warning (forum log 137641); so is a rate gain of a tenth of the default
  or less when the log has no hover to weigh it against (forum log 48434).
- `attitude`: the twitches of AutoTune do not count as an oscillation, its levelling between them still does (forum logs 83297, 103338), and an oscillation with the firmware's default gains asks for a mechanical
  cause as well (forum log 64484).
- `thrust_loss`: the finding made from the firmware's message also names the other motors that ran as high as the named one (forum log 77975).
- `events`: a failsafe while disarmed no longer "directly affects flight safety", and a radio failsafe that kept the vehicle from arming says so (forum log 54620).
- `power`: a corrupt Vcc record (655 V) is no board voltage (forum log 11283).
- An attitude loss on a plane whose airspeed reading was jumping names the sensor (forum log gh7188).
- A repeated finding that is folded into the first one names the largest of them (forum log 110673).
- **A radio failsafe that took no action** ("Continuing Landing", "Continuing Guided Mode") is a warning, as "Continuing Auto" was; the ERR record
  too (forum log 70970). Copter 4.0's wording "Continuing Auto Mode" and Plane 3's "Throttle failsafe on 982" are read too (seen in forum logs 77581 and 28155, whose findings stay the same).
- `events`: a main loop that stood still in flight (ERR CPU) is critical: Copter idles and disarms the motors.
- A fence breach or a terrain failsafe is one finding, no longer an ERR record and a mode change side by side; the one that names the fence leads.
- `health`: the mask of Copter 4.3's "Internal Errors 800" (no 0x) is read; the message was dropped. "Failed to initialise ..." no longer passes for
  a routine boot line.
- A second flight recorded after a long break counts into the length of the log, so `event_snapshot` and the flight list reach it (forum log 77440).
- `firmware`: a mode change by a failsafe while the vehicle stood disarmed is a note, and the mode a log opens in is no change (forum logs 146414, 71030).
- `sensors`: a craft whose EKF uses optical flow or an external position is not told that its GPS sends nothing (forum log 115549).
- `esc`: 255 degC, the full byte of the telemetry frame, is no temperature (forum log 124711).
- `motors`: the tip-over at takeoff against the controller was missed when the attitude had already been off once, as in a log that starts
  armed while the filter settles (forum logs 62779, 144952).
- `thrust_loss`: a hexacopter or octocopter that flies on with a dead motor is recognised although small corrections move its outputs, and a motor the
  firmware names later starts at that moment (forum logs 77581, 72447).
- `motors`: a motor function set on a second output no longer silences the check (forum log 90552).
- `integrity`: a recording that ends armed but level at its takeoff height is no longer called typical of a crash or a power loss in flight.
- `calibration`: ailerons held over while the plane lies on its back after a crash are not taken for a roll that does not answer.
- `motors`: the overpowered finding says how far PSC_ACCZ_P is above the hover throttle and what the initial setup would set.
- A log of a refused arming alone counts as never armed, and one cut off after the landing shows no impact. A hit well above the arming point no longer reads as "hit the ground", and a craft that stayed on the ground is no longer said to have flown without battery current.
- **OneShot125 outputs** (logged at an eighth of the usual width up to Copter 4.0) are read on the usual range, so the checks of motor outputs work on
  those logs too (forum log 47139 hovers at 56% of its thrust, not at 28%).
- `thrust_loss`: a hovering QuadPlane whose airspeed sensor reads far too high is still a hovering one (forum log 63807: motor 4), and a
  fall straight at one motor is recognised out of a hover with small swings too (forum logs 40649: motor 3, 68351: motor 1).
- `events`: a disarm, a motor stop or a motor interlock switched off is not "in flight" when the accelerometer felt the vehicle's full weight as the motors stopped, the barometer and the GPS
  saw no movement and the vehicle was near its arming height: the land detector lags the landing (forum logs 144054, 109568, 141495).
- `esc`: no **loss of motor power** is reported for a craft that is still in the air half a minute later: a current that reads zero for a
  moment at low throttle, or a monitor that does not see the lift motors (forum logs 91678, 20763).
- `motors`: **a tip-over at takeoff against the controller** is also found in a slow log whose last sample comes after the tumble (forum log 9118).
- `calibration` (heli): "Collective works backwards" is judged on flight by hand alone, against the collective since arming. In Loiter the
  log holds what the controller asks for, not what the swashplate gets, and a collective pulled up for the lift-off is not at rest
  (forum logs 68137, 132302, whose collective works the right way).
- `gps`: **a GPS altitude and a barometer that move apart no longer put the blame on the GPS** unless the receiver doubted itself in that
  time (speed accuracy worse than 1.5 m/s, EKF3's limit) or, without that figure in the log, its position jumped. Otherwise the finding is called "altitude and the barometer moved apart", says
  that the log does not tell which one was wrong, and sends you to the barometer first (forum logs 85880, 134825). It is critical only when
  the EKF took its height from a receiver that doubted itself.
- `.tlog`: **a telemetry log says when the craft was flying**, from the state in the autopilot's heartbeat. Taxiing, handling on the ground
  and a wreck lying on its side are no longer judged as flight: a loss of attitude 30 s after a hard landing and one on the launch strip
  are gone (forum logs 12728, 18790).
- `.tlog`: **the frame and the vehicle are read from the heartbeat when the parameters or the firmware's name were not received.** The tail
  servo of a tricopter and a spare channel of a quad were reported as motors out of balance (forum log 74787).
- `.tlog`: the receiver's channels are read from firmware that only sends RC_CHANNELS_RAW (Copter 3.2 and before), so RC loss and stick
  checks run on it (forum logs 9744, 15598).
- `.tlog`: **a log of another autopilot is refused with its reason** instead of being read with ArduPilot's modes, and an antenna tracker on
  the link is never taken for the vehicle.
- `.tlog`, `power`: a voltage that falls below its critical level in the last seconds of a craft already out of control no longer counts as
  an empty pack that caused it (forum log 95901).
- `.tlog`, `attitude`: a tumble is timed from its start also when the link lost the target attitude for up to 3 s, so the navigation errors it
  causes are no longer listed as the cause (forum log 142533).
- `attitude` (Copter): **a copter that stands on the ground is no longer called out of control.** The firmware reports no landing while the
  demanded lean is over 15 degrees, so a demand that winds up on the ground looked like a loss of attitude in flight. A craft that holds still,
  upright or as it was armed, with the throttle near zero is now left out (forum logs 63746, 116067, 116994).
- **A tool that fails now says why.** A wrong path, a folder, an empty file, a file without read permission or a file that is no log only gave the
  client "Error executing tool analyze_log"; the reason stayed in the server's own log. Pipes and devices are refused instead of opened.
- **Corrupt timestamps no longer upset the diagnosis.** One damaged time in a log put a sample years ahead: checks then failed with a request
  for terabytes, or ran for minutes. Records whose time does not fit the ones around them (corrupt data, blocks out of order or written twice, the
  end of another log) are left out, and the log integrity finding says how many. Two of 524 forum logs have such records (146712, 104106);
  their findings are the same, and 146712 is now timed from its real start.
- `integrity`: **a file that can only be read up to a damaged spot no longer reports a recording that stopped in the air.** The reading stopped
  there, not the autopilot. The finding is a warning that says so and asks for a fresh copy of the log,
  and the incident timeline no longer takes that moment for the impact (forum log 69170).
- **A disarm that fell into a hole of the record no longer leaves a copter armed to the end of the log.** When the motors stand at their stop
  value after the hole and the height holds, the armed time ends with it. Handling the craft on the ground afterwards looked like a loss of attitude in flight.
- A damaged format record that takes the name of the time field away no longer leaves the events of the log without a time, and one that turns a number into text, or takes a sensor's instance number away, no longer makes every tool fail on the log, and
  a log whose clock stands still or repeats a time no longer breaks the `gps`, `attitude` and `baro` checks.
- Two logs analysed at the same moment could leave the server without its error output and book one log's corruption on the other; logs are now read
  one at a time. What the decoder prints for each unreadable record no longer fills the client's server log.
- `query_timeseries`: one answer holds at most 5000 numbers, and each is as short as it was logged (0.02, not 0.019999999552965164), which halves the
  answer. `max_points=0` on a 270 MB log tried to send every sample.
- A log that is replaced by one of the same size and modification time is read again.
- **Large logs open faster**: reading a log of 200 to 450 MB takes a quarter to a third less time, and a 50 MB log whose card left long runs of
  zeros opens in 12 s instead of 28. The results are the same.
- `motors`: a yaw spin the craft came back from and flew on for a minute or more is a warning and names no motor (forum log 54786).
- `vibration`: a log with tens of thousands of messages is read in seconds instead of minutes (forum log 96429).
- An attitude loss is no longer blamed on a thrust loss that began minutes before it and had stopped in between (forum log 144361).
- `sensors`: a gyro that is switched off (INS_USE, INS_USE2 or INS_USE3 at 0) is a witness and no longer a suspect. A first gyro
  that reads two axes with the opposite sign all flight long, and is switched off, was reported as failed in flight (forum log 103657).
- `motors` (QuadPlane): a lift motor held at its maximum while the aircraft still climbs is a warning; it is critical when the aircraft
  stays down or sinks (forum logs 89325, 140119).
- `attitude` (Plane): a tailsitter that stands up from its belly is no longer reported as a lost attitude (forum log 87408).
- An attitude loss that comes as a long thrust loss ends names that motor (forum logs 83521, 72610). With the four entries above, the
  benchmark has 151 false criticals instead of 154; top-1 and top-3 stay at 254 and 289 of 350.
- An EKF velocity or position rejection that is at its worst while the GPS has no fix now names the lost fix, also when shorter rejections
  came before it (forum log 103657). Until now only one that began with the loss did.
- EKF height rejections in a flight whose lane switches came from the barometer height name that finding: all cores share the barometer
  (forum logs 146571, 145480).
- `thrust_loss` (QuadPlane): Plane 3.8 and older log the airspeed in ARSP only, so a lost lift motor is named there too (forum log 21768).
- `power`: a low supply is over once the voltage stayed back above the level for 10 s, so a dip minutes later no longer blames the pack for
  what happened in between. A pack that sagged is low until its last sample under the level (forum log 82633).
- `sensors`: a flight that ends in a fall no longer makes a sound accelerometer read as faulty.
- `compass`: interference on a compass the EKF never used says so instead of that the heading swings with the throttle.
- `integrity`: only turning to both sides counts as shaking when the recording stops in the air.
- A recording that stopped in the air while the craft shook names the oscillation measured before it (forum log 45544).
- `sensors`: a copter or helicopter log that never armed, with one IMU, no longer loses every sensor finding to an error.
- `esc` (Plane): a forward motor that cut out, came back and then stopped for good is reported by its last cut, as critical; the first one
  hid it.
- `calibration` (Plane): a nose lifted by hand on the ground is no reversed elevator, and an airspeed tube that reads fast no longer turns a
  stall into an elevator fault: GPS less the wind has to agree.
- `calibration` (Plane): the airspeed sensor is compared in thin air too when the log has no CTUN.E2T (before Plane 4.1), with the density from
  the barometer. The finding says that the autopilot flew by the sensor only for the primary one with ARSPD_USE 1.
- `calibration`: the roll against small ailerons no longer says that the speed scaler limits their travel, and a helicopter without a GPS speed
  is not taken to hover.
- `sensors` (Copter, heli): the accelerometer average covers every attitude, so an acrobatic flight does not read as a faulty sensor.
- `attitude` (Plane): a tracking error in a headwind is no longer taken for taxiing when an airspeed sensor in use shows that the plane is
  fast enough.
- `gps` (Copter): a lost fix in AltHold stays critical when the height came from the GPS (EK3_SRCn_POSZ 3).
- `config`: a mode switch that moved between positions with the same mode is no longer given as proof that the mode was stuck.
- `motors` (QuadPlane): a lift motor at its maximum on an aircraft that already lies on its back or side is no longer named as the overloaded
  corner (forum log 145153).
- A hard touchdown a plane went around from is no longer taken for the impact, which turned every later critical into a warning.
- `power`: an analog battery voltage whose BATT_VOLT_MULT is 1000 or more is noise: it is reported as such and no longer as an empty pack
  or a voltage drop (forum log 106024).
- A helicopter on old firmware without FRAME_CLASS (3.4.6) is judged as one, not as an underpowered multirotor (forum log 17026).
- Plane and Rover: a flight whose arm event is missing starts at its "Throttle armed" message, so bench time before it no longer counts as
  flight (seven forum logs, 106024, 82633 and 114913 among them).
- `attitude`: **the advice for an oscillating rate loop fits its speed**. A slow one, in which the angle loop outruns the rate loop, gets
  a lower ATC_ANG_xxx_P: halving the rate P makes it grow (simulated over 9000 settings). A fast one gets P, I and D halved together. The
  frequency is now the true one also at 10 Hz of logging, read from the size of the angle.
- `attitude`: system identification and QAUTOTUNE are no oscillation. Parameter names follow the firmware (ATC_ACC_Y_MAX from 4.7 on,
  RLL2SRV_P up to Plane 4.0). A record whose sampling rounded past its end no longer stops the check.
- An attitude loss does not name an oscillation when the craft was hit just before it, or when the log cannot show a dead motor.
- `vibration`: clipping that goes on in level flight after a short recovered attitude loss stays critical.
- `sensors`: of two gyros that contradict each other the compass decides which one failed; without it both are named.
- `calibration`: no stick-centre warning without a receiver, no elevator-offset warning from a glide.
- `gps`: a fix loss the vehicle flew on from "alone did not bring it down", which stays true when it crashed later.
- `events`, `firmware`: a radio failsafe is softened as "on the ground" only when the log says when the vehicle was on the ground.
- `thrust_loss`, `motors`: with `MOT_PWM_TYPE` 8 or 9 (PWMRange, PWMAngle) full motor output is read from `SERVOn_MIN`/`SERVOn_MAX`, not from
  1000-2000 us, which hid a motor at its maximum (129529).
- `thrust_loss`, `attitude`: a motor is named from its corner only when the log covers the 3 s of flight before; a log that began just
  before a tip-over skipped that condition.

- `thrust_loss`, `attitude`: **no motor is blamed for a tip-over at touchdown**, nor for a gust after which the craft flew on level, nor
  for a lean the pilot asked for. On a coaxial frame the finding names both motors of the arm ("motor 1/6").
- `thrust_loss`, `motors`, `esc`, `rcin`, `health`: with MOT_PWM_TYPE 8 or 9 each motor is judged on its own SERVOn_MIN/MAX.
- A battery just under its critical voltage no longer explains a failed motor: it must have fallen under 90% of that level.
- `attitude`: a plane that turns over on the runway after touchdown no longer "rolled over in flight".
- `esc`: a plane that slows down after a dive no longer glides; a motor that stopped before the telemetry of all ESCs did is not
  contradicted. `motors`: a tip-over reads each motor's speed from its own output, and a motor that spins without a propeller stays
  the suspect. A hit that pushes a flying plane forward counts, also when the first IMU has frozen.
- `firmware`, `events`: a radio failsafe that only disarmed a copter standing on the ground is a warning, not a critical in front of a
  later crash (forum log 120347). A "GPS Glitch or Compass error" message while disarmed no longer counts (forum log 135798).
- `gps`: a fix or satellite loss after which the vehicle flew on for a minute is a warning (forum logs 129644 and 108252).
- `compass`: motor interference in CompassMot's grey zone is a warning once the EKF rejects the compass, and that rejection names it
  (forum log 28290).
- `vibration`: accelerometer clipping that starts only after the attitude was lost is a warning that names the loss (forum log 131743).
- **Parameters that newer firmware renamed are read again**: `config` reports disabled arming checks from ARMING_SKIPCHK (4.7), `param_audit`
  a disabled acceleration limit from ATC_ACC_R/P/Y_MAX (4.7, in deg/s/s) and unused custom mounting angles from CUST_ROT1_* and
  CUST_ROT2_* (4.2). The check for a copter that was never tuned counts the acceleration limits on 4.7 too.
- `firmware` (Plane): "GCS Failsafe Off" is the end of a GCS failsafe, not another one.
- `landing`: the flare pitch is named LAND_PITCH_CD on Plane before 4.5.
- Events: the fence events of firmware 4.6 and later (altitude, circle and polygon fence on or off) have their names.
- Copter climb rates are read in m/s from the type the log stores them in, not from the version text: V4.7.0-dev logs carry
  either unit and were read 100 times too large.
- `flight_log`: a second flight of an old Plane log, which records no arming, is found from its flying flag (forum log 21768).
- `power`: two packs that drop together under a doubled current are one load, not two loose connectors (forum log 90510), and
  a drop that comes before the crash is reported ahead of a larger one during it.
- `attitude`: a later flight in the same log no longer softens the loss of control that ended an earlier one.
- `esc`, `health`, `events`: a lean the craft had recovered from does not explain a later power cut, outputs frozen in a calm
  hover are reported, and a helicopter that autorotated down after its interlock went off is not a crash.
- `esc`: with several battery monitors the loss of motor power is judged on the one with the highest current, not on the first, and
  the climb rate of a QuadPlane before 4.0 is read in cm/s, also by the hover-throttle finding (forum log 31535).
- `forum_report`: the first finding, a CRITICAL and a finding that another one names as its cause are listed under Findings even
  when they hold for the whole flight; that section no longer says that nothing in it is the cause.
- `motors`: the advice after a yaw spin no longer suggests FRAME_TYPE 18 without saying that it renumbers the motors.
- `events`: a disarm or motor stop during which the height did not change was on the ground, not in flight.
- `power`: a pack that dipped below the low level under load and came back is no pack near depletion.
- `firmware`: QuadPlane altitude assistance on an approach planned below Q_ASSIST_ALT is an INFO note.
- `prearm`: messages that came in flight are titled so. `ekf`: a single sample over the warning line is an INFO note.
- A thrust loss while the pack had collapsed names the pack, not the weight. EV 56 and 57 (motor interlock) have their names.
- `recommend_tuning`: **the crash no longer counts as bad tuning**. Tracking is judged up to 1 s before the first loss of
  control, on 10 s of flight or more, with the roll error wrapped, and the advice never asks for more gain when the diagnosis
  found an oscillation (forum logs 145571, 101517, 128352, 138795, 94127).
- `recommend_tuning`: autotune is mentioned only when it ran (ATUN records or an AUTOTUNE mode), not for the AUTOTUNE_*
  parameters every firmware carries. The in-flight FFT is left out when it sits at FFT_MINHZ or FFT_MAXHZ (145754).
- `recommend_tuning`: a log without batch-sampler data is no longer indexed a second time to look for some.
- **Parameter names fit the log's firmware**: before Plane 4.5 LIM_ROLL_CD, LIM_PITCH_MAX, ARSPD_FBW_MIN, TRIM_ARSPD_CM and
  ALT_HOLD_RTL, and on Plane THR_FAILSAFE and THR_FS_VALUE instead of Copter's names, in `attitude`, `param_audit`, `config` and `rcin`.
  Also in `firmware` (FS_GCS_ENABL and FS_LONG_TIMEOUT on Plane), `motors` (PSC_D_ACC_P and PSC_D_ACC_I from 4.7, Q_FRAME_CLASS on a
  QuadPlane), `gps` (GPS1_GNSS_MODE and GPS1_RATE_MS from 4.6, per receiver), `power` and `esc` (only the pins and scales the battery
  monitor has), `baro` (EK2_ALT_SOURCE) and `ekf` (no FS_EKF_THRESH on Plane before 4.1).
- `attitude`: the roll error is wrapped (it read 194 deg on 116493), a spike past 90 deg is no longer called a gust, and a loss
  that a setting explains advises on that setting instead of the airframe.
- `vehicle_profile`: a helicopter gets no power margin (its throttle output is collective), and with several batteries the
  cell count says which one it is.
- `calibration`: a stick is reported only when its rest itself is outside the trim deadzone (94127, 137257). Yaw still counts from
  the edge of the band, where its jitter gives Auto a yaw input, and the text says so (145232).
- Plane reports link to the Plane wiki's parameter, failsafe and autotune pages.
- `gps`: a fix that never comes back counts to the end of the flight; a gap in the log itself is no silent receiver.
- `ekf`: the compass-only downgrade counts like the firmware's own EKF check.
- A log that ends armed long after a landing (isFlying off, no jolt) was unplugged, not cut in flight: the end is no impact, low
  board voltage no in-flight brownout, and "Recording ended while armed" is an INFO note (forum log 101680).
- `attitude` (QuadPlane): a stick held over while the aircraft still stands on the ground is no tracking failure (forum log 140119).
- ERR INTERNAL_ERROR joins the finding that decodes the error and is a WARN: no failsafe acts on it (forum log 136161).
- `attitude` (Plane): a lag behind a step in the demand, which is no fault, is an INFO note and no longer leads a report.
- EKF test ratios of ArduPlane 4.6 development firmware that logs them as whole hundredths were read 100 times too large and
  gave four false CRITICALs (forum log 142285).
- An attitude loss (or stall) the vehicle recovered from, flew on and landed level after is a WARN, not a CRITICAL.
- A later flight in a log whose arm was not recorded (LOG_DISARMED 0) counts as armed, so its checks run.
- `power`: with no failsafe voltage configured, a pack that sagged below the estimated critical level and then held a healthy voltage
  for the rest of the flight is a warning about its discharge rating, no longer a CRITICAL "reached critical voltage".
- RATE of old firmware (ArduPlane before 3.7, Copter before 3.4) is in centidegrees per second and is now read as such; a slow
  turn of 8 deg/s used to look like a spin of 800.
- The firmware's thrust-loss message while the pilot's emergency stop holds the motors is no longer a thrust loss.
- A sudden voltage drop that comes while the motors fight a loss of control, in a log without a current reading, is a WARN.
- A motor emergency stop whose clearing was not logged no longer hides every later flight in the log: arming again
  clears it.
- A motor whose corner fell while it was at full output is reported as a `thrust_loss` CRITICAL that explains the attitude
  loss, not only inside the attitude finding. It no longer needs the opposite motor at its minimum, and covers QuadPlanes
  and tiltrotors in a hover.
- A thrust loss, tail or yaw-servo failure is no longer explained away: a VTOL wreck lying armed is not a climb that
  cleared the warning, a yaw spin is not blamed on weight, a failed motor outranks a parameter, and helicopters and
  tricopters are not told that a lift motor stopped.
- A disarm or motor stop of a copter already falling or spinning is no longer named as the cause of the crash.
- Critical vibration that begins minutes after a thrust loss, and a position fault that runs until the collision, keep
  their severity and rank. A log that ends in a tumble is not a brown-out.
- `calibration`: two compasses a steady angle apart are CRITICAL only when the flight shows which one is turned.
- A log whose attitude, rate or compass messages hold only one record or no readable value no longer
  makes the `attitude`, `motors` or `calibration` check fail.
- **Critical findings that no other finding explained**, looked at one by one in ten forum flights:
  - `compass`: an unstable compass that the EKF never selected (XKFS.MI) is a warning, also when no
    message names the one in use (142017_0).
  - `ekf`: a compass rejection stays critical only when velocity or position joined it for the 1 s the firmware's EKF
    check needs; a blip as the motors cut out no longer counts (143268_0, 137589_1, 128317).
  - `ekf`: **a velocity rejection that starts at a change of EKF source set** names that switch in a new
    warning: the two sources disagreed about the speed (144361_0).
  - `param_audit`: a compass-less yaw reset in Stabilize, Acro or AltHold that upset neither roll nor pitch is a
    warning (102748_0). One that did, or one in a mode that flies to a position, stays critical, and the finding
    points at that one instead of the first (144150_0: 413 s, 15 s before it flipped).
  - `power`, `firmware`: a critical battery level reached while every cell was still above 3.5 V is a
    warning that the level is set too high (144295_0: 3.8 V per cell on a 4S pack). The failsafe itself
    is one only when it had no action to take.
  - A yaw spin that begins inside critical vibration names the vibration (129116_0), a QuadPlane
    transition that failed at full throttle names the missing airspeed (140907_0), and an in-flight disarm while the
    EKF was rejecting the barometer names that (115319_0). They stay critical.
- `compass`: **motor interference is measured as a vector**, with the craft's own rotation taken out by
  the gyro, against the battery current or, without a sensor, the throttle. It now works on planes and
  sees a sideways field that leaves the magnitude unchanged; a field that only varied while the craft
  turned is no longer called interference (16 forum flights lose that warning, 10 gain one). An EKF
  compass rejection names it: 12 of the 16 forum flights past the 60 % limit have one. A compass with
  COMPASS_USE 0 gives notes only.
- **An attitude loss is dated from its first excursion**, not from its worst one, when they are 5 s or
  less apart. The loss then names the fault it followed: forum logs 144100 (motor 3) and 142574 (yaw
  spin) gain that link.
- **A vehicle picked up after the motor emergency stop, or carried to its launch, is not out of
  control.** Attitude is not judged while the stop switch holds the motors, and a fixed-wing that
  never reached 5 m/s while its flying flag was set was not flying. Forum logs 133889 and 98076 lose
  a false critical and now lead with the EKF.
- `power`: **a voltage drop as the motors load up** is no longer called sudden on a vehicle without a
  current sensor (forum log 107723, a VTOL takeoff), nor is the end of a spike in the reading (forum log
  137474, two samples of 112 V on a 43 V pack).
- **A plane that has stopped is no longer judged as flying.** The firmware's flying flag falls up to
  3 s after a fixed-wing comes to rest, and in that time a plane lying on the ground was reported with
  attitude losses, EKF rejections, an RC loss and an in-flight disarm. Forum logs 142129_0, 142491_0,
  142491_1 and 128317_1 lose five such criticals between them.
- **Vibration that starts with a motor's thrust loss is its effect.** It is a warning naming the
  thrust loss, and an attitude loss that starts at the same moment names it too, so 142364 now leads
  with motor 4. An attitude loss after the motors lost power, or in a yaw spin of a later flight,
  names that finding.
- **What brought the vehicle down is no longer listed after a fault it survived.** An RC loss the
  failsafe flew through until the returning link disarmed the vehicle is a warning that names that
  disarm (forum logs 135872 and 141707). A VTOL thrust-loss message whose descent stopped with
  throttle to spare is a warning, and a disarm in flight by a flight stick is critical (144992: the
  yaw stick was the arm switch). A fence breach that cleared before a normal landing is a warning
  (143210). All four now lead with their labelled cause.
- `timing`: **a logging gap the logger counted as dropped writes** is a note, not a warning.
  When the logger's dropped-message count (DSF.Dp) rises across the gap, the log device fell behind and
  the writes were discarded while the vehicle kept running; the finding gives the count. A gap whose
  PM window holds a loop about as long as the gap stays a warning: the main loop stalled. Forum log
  127472 (15280 messages dropped over a 1.8 s gap, worst loop 30 ms) and two others lose 4 gap
  warnings; benchmark scores are unchanged.
- `power`: with BATT_FS_VOLTSRC 1 the check judges the larger of the logged voltage and resting
  voltage, as the failsafe does. Firmware 4.1 and later log the raw resting estimate, which stays at
  0 V without a current sensor, so a healthy pack could be reported as having reached critical
  voltage.
- `config`: on firmware before 4.3 a pulse of 900 us or less is not read as a switch position
  (RC_MIN_LIMIT_PWM was 900 us then, 800 us from 4.3).
- `param_audit`: the throttle-notch reference is not called wrong when the throttle actually flown
  agrees with it; with MOT_HOVER_LEARN 0 a hand-set MOT_THST_HOVER can be stale.
- `rcin`, `firmware`, `events`: **an RC loss the vehicle flew on from** is a warning, not a
  critical finding. When the link came back (and the radio failsafe cleared) and the vehicle was
  still flying a minute later, the loss did not end the flight. Forum log 142836, whose flight
  controller lost power 18 minutes after a 2.6 s loss, now leads with the recording that stopped
  in the air (benchmark: top finding 44 to 45, cause first 42 to 43 of 67, false criticals 37 to
  35); RC losses that ended in a crash stopped 8.5-17 s before their logs did and stay critical,
  and so does a loss whose failsafe mode (RTL, LAND) was still flying the vehicle when it ended.
- `attitude`: **"Heading not held" at the firmware's cap** no longer reads as the full error. The
  firmware never lets its heading target lead the actual heading by more than 45 degrees (before
  4.5, 120 degrees over ATC_ANG_YAW_P) and drags the target along past that, so a logged error at
  the cap means the heading ran further off. 11 of the 18 such findings on the forum logs sit at
  45-48 degrees and four older-firmware logs at their 27 or 33 degree cap; all now say so.
- `flight_log`: **a log that opens already armed** after a refused arming is no longer read as
  armed from its first sample. When the log persists past a refused arming and the vehicle is
  armed later in that recording, the arm record can be missing; the armed span now starts at the
  end of the last logging pause before the first flight event (on Copter a pause of 0.5 s or more
  that ends at the MODE record Copter writes on arming, elsewhere one of 5 s or more), and never
  before an "Arm:" refusal logged ahead of the flight. Eight logging-gap warnings over the
  refused-arming pause disappear from five forum logs, and forum log 146609, armed at 17.3 s, has
  its refused arming in LAND mode as a note: the vehicle armed after it. That warning had put a configuration finding in that log's
  first three by accident (its cause, default tuning, is not there), so the benchmark's
  category-in-top-three count falls from 55 to 54.
- `firmware`: **"EKF variance" after a landed disarm** is no longer reported. The firmware sends
  it on the ground once the vehicle is disarmed and the filters settle; it is only kept when the
  vehicle was still armed or was disarmed in flight. Three forum logs lost a false warning.
- `power`: **a battery failsafe set to judge the resting voltage** (BATT_FS_VOLTSRC 1) is now
  checked against the resting voltage (BAT.VoltR) instead of the raw one. Forum log 144337 lost a
  low-voltage warning that the firmware never acted on.
- `gps`: the update-rate check no longer calls the GPS unhealthy for the first half minute of a
  log that starts with one slow frame. The firmware's running average of the frame gap has run
  since boot, so it is now seeded with the log's median gap instead of its first frame. Forum log
  145303 (opened at arming, first gap 600 ms, then a steady 200 ms) lost a false warning; no
  other log changed.
- `consequences`: **a recording cut by a crash** is listed after the loss of control that led
  to it. "Recording ended while armed" is dated from the arm, so it led every report whose log
  ended armed; when a loss of control runs up to the end of the log, the crash cut the
  recording and now comes first. A log that stops in the air with no loss of control keeps the
  cut recording first. Benchmark log 145571_0 now leads with its roll oscillation: top-1 28 to
  29, cause in first place 28 to 29 of 41.
- `consequences`: **an attitude loss during an earlier yaw imbalance** is listed after it. A
  constant yaw correction held all flight is a mechanical fault (twisted mounts, mismatched
  motors) that was already there when the attitude was lost. Benchmark logs 128873_2 and
  141734_0, both caused by a yaw bias, now lead with it: cause in first place 26 to 28 of 41.
- `calibration`: **a stick resting off its trim for 2% of the armed time** is reported (was
  5%). Benchmark log 143210_0's roll stick rested at 1383 us against a trim of 1495 for 4.6% of
  the flight, the axis the expert named, and was missed; it is now listed with the pitch stick.
  No other log on the benchmark or the forum pools rests off its trim at any share.
- `consequences`: **an EKF critical inside an attitude excursion past 30 degrees** is a WARN,
  even when the excursion was an oscillation that never held 30 degrees for a full second.
  Benchmark log 145571_0 (a roll oscillation that flipped a 50 kg copter) no longer reports its
  compass rejection as a separate critical fault: false criticals 21 to 20.
- `consequences`: **an EKF velocity or position rejection inside an earlier compass rejection**
  is listed after it. A yaw pulled off by bad magnetometer data makes the EKF's predicted
  velocity disagree with the GPS, so the compass is the first thing to check. Benchmark log
  144128_0 (ground magnetic anomalies behind a flyaway) leads with the compass: cause in first
  place 25 to 26 of 41.
- `consequences`: **EKF position rejections caused by late GPS frames** are listed after the
  GPS finding that traced them. When the update-rate finding showed the EKF rejected positions
  right after the receiver's late frames, the EKF finding now says the receiver is the cause to
  fix first. Benchmark log 142202_1 leads with its slow receiver: top-1 27 to 28, cause in first
  place 24 to 25 of 41.
- `consequences`: **an EKF critical that starts after the motors lost power** is a WARN that
  says so, as one inside an attitude failure already was. When the ESCs stop driving, the craft
  falls and the EKF's test ratios jump; the estimator did not cause that. Benchmark log 132194_0
  (an ESC thermal shutdown) loses its false EKF critical: false criticals 22 to 21.
- `gps`: **GPS findings on a vehicle flying on another position source** are INFO. When the
  EKF announced that it fused optical flow, external nav or range beacons and never announced
  using the GPS, a missing fix, a satellite drop or a high HDOP was not a fault in what the
  flight navigated on. On the three indoor optical-flow logs (145616_0/1/2) the GPS no longer
  leads; 145616_1 now leads with its EKF height fault: top-1 26 to 27, cause in first place 23
  to 24 of 41, false criticals 23 to 22. "Started relative aiding" counts too, and when the
  log missed those lines (they go out when aiding starts, often before logging), the EKF's
  status word answers instead: in flight a relative position with the optical-flow takeoff
  flag, never an absolute position and never the using-GPS flag. That reaches two more
  optical-flow logs, benchmark 145352_0 and forum log 144522_0. The category top-3 count goes
  33 to 34 (a post-flight EKF note now sits in 145352_0's first three); the cause scores do
  not move.
- `firmware`, `events`: **a battery failsafe at the low level is a warning.** The "Battery
  Failsafe" announcement and ERR FAILSAFE_BATT were always critical, but ArduPilot raises them for
  both levels. The battery's own status line just before says which one fired ("Battery 1 is low"
  or "is critical"); the low one, the planned land or return at the end of a pack, is now a
  warning, while a critical line or no line keeps it critical. Benchmark logs 143837_0 and
  145352_0, whose packs reached the low level after the flight had gone wrong for other reasons,
  lose a false critical (25 to 23); 140954_0, which went on to the critical level, keeps its.
- `vibration`: **a few seconds of flight ending in a crash is not critical vibration.** The "10%
  of the flight above 60 m/s^2" rule made a critical out of half a second of spikes when the
  flight lasted only a few seconds. The share now also needs 2 s above 60 m/s^2 in total, the same
  floor a single run needs. Forum logs 143710_0 (3.5 s in the air) and 143330_0 (5.8 s), the only
  two critical vibration findings on the benchmark and 4 forum pools, drop to warnings; in
  143330_0 the roll the copter could not hold now comes first. The benchmark is unchanged.
- `power`: **a voltage sag under load cut short by the end of the log is not a low battery.** A
  run below BATT_LOW_VOLT or BATT_CRT_VOLT that was still going when the log ended counted even
  when the pack was full and only sagging under current. It now needs the firmware's resting
  voltage (BAT.VoltR, when logged) below the threshold too. Forum log 143625_0 (a full 4S pack at
  13.4 V under 34 A, resting voltage 15.1 V or more) loses its low-battery warning, so its
  timeline now starts at the roll the ailerons could not hold; benchmark log 144952_0 loses one
  as well. The benchmark numbers are unchanged.
- `timeline`: **a vehicle that lay still and armed to the end of the log did not crash at the
  end.** The end of such a log was taken as the impact. When the first IMU and GPS show no motion
  for the last 5 s or more, the impact is the jolt of 40 m/s^2 or more in the 3 s before the
  stillness began; without one the vehicle landed and the log has no impact, and a caveat says
  so. Forum log 142142_0 (a VTOL whose motors lost power) moves its impact from 554.4 s to the
  487.8 s jolt, 0.6 s after the power loss; benchmark log 143955_0, which landed and sat armed
  for 79 s, no longer shows an impact. The benchmark numbers are unchanged.
- `timeline`: **a vehicle disarmed in the air and still falling when the log ends hit the
  ground.** A disarm stops the motors, not the fall, and a log that stops at the disarm used to
  show no impact at all. When the log ends within 5 s of a disarm and the first GPS receiver, on a
  3D fix, reads 4 m/s or more of descent in its last second, the end of the log is the impact.
  Forum log 144992_0 (disarmed at 20 m by a stick-mapped switch, the log ends 3.2 s later at
  15.7 m/s of descent) now has its impact; no other log on the benchmark and 4 forum pools changes.
- `timeline`: **a log that ends armed on the ground is not an impact.** The end of a recording
  that stops armed was taken as the impact even when the vehicle never took off. It now needs
  flight in the last armed stretch: Copter's NOT_LANDED event, 1 m of barometric altitude change or
  1 m/s of GPS ground speed; otherwise a caveat says the vehicle never left the ground. Forum log
  145787_1 (armed on the bench for 4 s, 0.2 m and 0.1 m/s) no longer reports an impact; the 11
  other logs that end armed, on the benchmark and 4 forum pools, read 2.1 m or more and keep it.
- `compass`: **an unstable backup compass the EKF never used is a warning, not a critical.** EKF3
  names the compass it fuses ("EKF3 IMU0 MAG0 in-flight yaw alignment complete", "switching to
  compass N"); when a log has those messages and never names the unstable one, it did not steer the
  heading in that flight, and the finding says so. One the EKF switched to, or any compass in a log
  without those messages, stays critical. Benchmark 141345_0 (a GPS glitch, with a bad second
  compass the EKF never selected) no longer leads with the compass: false criticals 26 -> 25, 20 of
  them before the impact.
- `rcin`, `firmware`, `events` (Copter): **an RC loss the mission flew through is a warning, not a
  critical.** In AUTO with FS_OPTIONS set to continue the mission, Copter's radio failsafe takes no
  action and announces "Radio Failsafe - Continuing Auto". When the link came back, the loss, the
  firmware's announcement and its ERR record are now a warning that says so; a loss to the end of
  the log, or one where the failsafe acted, stays critical. Benchmark 145382_0 (pitch oscillation in
  AUTO turns, a 3 s loss that changed nothing) no longer leads with it: false criticals 27 -> 26,
  21 of them before the impact.
- `firmware`: **each firmware verdict recommends a fix for its own subject.** Radio, battery and GCS
  failsafes, thrust loss, yaw imbalance, vibration compensation and the QuadPlane transition and
  assist verdicts (10 of the 15) all told the reader to "check the sensors behind the estimate":
  the keyword match was case-sensitive, so the yaw and vibration advice never matched either. Only
  the EKF, GPS and dead-reckoning verdicts keep that advice now.
- `attitude` (Plane): a turn reversal in AUTO was a critical tracking failure. Plane's roll and
  pitch controllers follow their demand with a time constant (RLL2SRV_TCONST, PTCH2SRV_TCONST),
  so when the demand jumps from +45 to -45 deg the aircraft lags it for about a second. A
  divergence in a fixed-wing mode that starts within 1 s of the demand moving more than 25 deg
  and is over within 1.5 s is now a WARN ("Attitude lagged a step in the demand"). VTOL modes are
  unchanged. In completed flights among the forum landing logs all five such criticals were
  these reversals; in the crash pools no labelled loss of control changes, and where a flight
  also had a real divergence that one stays critical.
- `attitude` (Plane): a turn reversal whose demand keeps moving after the error has grown (a
  90 deg reversal in RTL takes about 1.6 s) was still critical, because most of the step came
  after the divergence began. A divergence is now also that lag when the demand moved more than
  25 deg around it, the aircraft kept rotating toward the demand at least 90% of the time it was
  rotating, and it was over within the time the controller itself needs: four time constants
  (RLL2SRV_TCONST / PTCH2SRV_TCONST, 2 s by default), plus the time the rate limit
  (RLL2SRV_RMAX, PTCH2SRV_RMAX_UP / _DN) holds the rotation back on a large step, as
  AP_RollController and AP_PitchController compute it. A loss of control rotates away from the
  demand: no fixed-wing critical in the crash logs rotated toward it more than 79% of the time,
  and the windy FBWA upset of forum 99954 (51%, aileron and elevator at their limits, 13 m of
  height lost) stays critical.
- An EKF rejection that began while the aircraft was already out of control (inside an attitude
  tracking failure, or within 2 s of its end) was a second CRITICAL that read as an independent
  fault. It began after the loss of control, so it cannot have caused it: it is now a WARN that
  says how long after the loss it began. A tumbling aircraft makes the estimator's innovations
  jump. On the benchmark this removes 6 false criticals (EKF 11 -> 5) and changes no hit.
- `attitude` (Copter, heli): judged the way the firmware judges loss of control. Roll and pitch
  were two separate Euler errors critical at 25 deg; they are now one thrust-vector ("lean")
  error, named after the axis that carried most of it and critical at Copter's own line of
  30 deg off the target for 1 s (crash_check.cpp). A heading divergence is at most a warning
  ("Heading not held"): the motor mixer gives yaw only the room roll and pitch leave, and the
  crash check does not count heading. The heading error is now the rotation left once the thrust
  directions are aligned, as AC_AttitudeControl splits it, and is not judged while the lean
  error is over 30 deg, where the controller stops holding heading. Near 90 deg of pitch the
  Euler roll and yaw differences were reported as two critical tracking failures (forum log
  145303_4, 28 deg each with the thrust direction on target); they are gone. Plane is unchanged.
  On the 145 validation logs, attitude criticals fell from 107 to 80, none new.
- An ERR record written while the vehicle was disarmed (the transmitter switched off after
  landing, an EKF stopping its aiding at the disarm) was a CRITICAL fault at the top of the
  report; with arming recorded it is now an INFO note saying the vehicle was disarmed. A failsafe
  in flight is unchanged.
- When an event reaches the log as both an ERR record and a firmware message, the firmware's
  message now carries the merged finding ("Firmware detected a crash and disarmed" instead of
  "Error: CRASH_CHECK (ECode 1)"): it names the suspect motor or the failsafe action, and the ERR
  record stays listed under `related`. Benchmark top-3 22 -> 23 (144128_0).
- A compass rejected by the EKF (XKF4.SM over 1 for a second) was CRITICAL on its own. The
  firmware's EKF check (Copter and Plane) counts the compass only together with velocity or
  position and never acts on it alone, so with SV and SP under FS_EKF_THRESH it is now a WARN
  that says navigation carried on from GPS. Benchmark: top-1 10 -> 11, false criticals 48 -> 45.
- GPS and RC input are judged in flight, not over all armed time. A plane with ARMING_REQUIRE=0
  is armed from boot, so its GPS acquiring satellites and its receiver binding on the ground
  were CRITICAL (forum log 145430_0); an RC failsafe tested on the ground was a CRITICAL link
  loss (141676_0). Plane uses STAT.isFlying, Copter its land-detector events; the firmware's
  failsafe mode change is still reported. Benchmark false criticals 49 -> 48.
- "GPS / rangefinder configured but no data logged" when the data was simply not logged:
  LOG_BITMASK without the GPS bit (2), or on a copter without the CTUN bit (4) that carries RFND,
  says nothing about the sensor. The logging advice names the bit instead. Three benchmark and
  three forum findings go. One benchmark top-1/top-3 hit went with them (142202_0, whose
  labelled cause is a GNSS update rate, scored through the unrelated rangefinder line).
- A log with a corrupt stretch flooded stderr: pymavlink's compiled indexer prints a "bad
  header" line per bad byte below Python (146 MB for one 30 MB forum log), and MCP clients
  write the server's stderr to a log file on every call. File descriptor 2 is now silenced
  while the indexer runs; integrity is still judged from the record index.
- RC dropouts the receiver did not report. With RCI2 in the log, only its "no valid input"
  flag was read, so a receiver that sends its own failsafe values on a dropout (every channel
  at 875 us while still flagged valid, a FrSky Fport link in forum thread 145881) went unseen
  while the throttle and mode channel fell with it. The PWM signature is now checked too, and
  it is CRITICAL when FS_THR_ENABLE is 0, since nothing then catches the low throttle; mode
  changes during a drop are named.
- A board-voltage dip as a vehicle hits the ground no longer reads as an in-flight brown-out:
  CRITICAL also needs the rail under 4.6 V for 10% of the armed time (144427_0: 56%, 145881_0: 1%).
- Board voltage (POWR.Vcc) below 4.6 V was always a CRITICAL "brown-out", including a 0.1 V dip
  on a board running at 4.64 V that kept logging. 4.6 V is LogAnalyzer's FAIL level, which this
  project reports as WARN elsewhere; it is CRITICAL now only when the recording then stops while
  armed, the brown-out itself (benchmark log 144427_0).
- Copter 3.x logs: EV, ERR, MODE, MSG and PM carry no timestamp there, so their events had
  no time and a crash check never reached the incident timeline. Each such record now takes
  the time of the last boot-clock record before it in the file. A logging gap that holds a
  re-arm is a disarmed pause (3.x logged only while armed), not a stalled loop, and a log
  re-armed with no disarm record at all no longer claims it "ended while armed".
- Copter 3.x GPS records were timed by GPS time of week (GPS.TimeMS), hours away from the rest
  of the log, so no GPS sample fell inside the flight; they now use their boot clock (GPS.T).
- Bench logs judged as flights. An onboard log recorded from boot (LOG_DISARMED 1 or 3) with
  no arm record was treated as "arming unknown", so a USB-powered bench session raised a
  critical battery voltage and attitude failures. The firmware records every arm in such a
  log, so it is now read as never armed (4.x firmware); this removes 10 false CRITICALs from
  six forum logs and changes no benchmark log.
- A bare "PreArm:" line no longer becomes its own startup warning.
- Vibration false alarms. A single VIBE sample above 60 m/s^2 made the axis CRITICAL, and
  samples before arming and after landing counted. Levels are now judged in flight only, and
  CRITICAL needs 2 s above 60 m/s^2 or 10% of the flight (the wiki's levels are sustained
  levels); a shorter run is reported as a spike (INFO). 100 or more clips are a WARN, and
  CRITICAL only when the count keeps rising (3+ episodes, or one lasting 8 s or more): one
  burst of clipping is the tumble or impact, not its cause. On the 48 benchmark crash logs
  no run above 60 m/s^2 before the impact lasted more than 0.6 s, and every 100+ clip count
  came from bursts of at most 4.6 s.
- ERR FAILSAFE_VIBE was CRITICAL. The firmware only switches the altitude controller to
  vibration-resistant gains (no mode change), and it fires on an EKF pattern that a fall
  produces too (ekf_check.cpp); it is now a WARN, as the "Vibration compensation ON" text
  already was.
- EKF test ratios were judged on every sample, on the ground too, and a single sample above
  1.0 was CRITICAL. They are now judged in flight, and a rejection is CRITICAL when it lasts
  1 s, as long as Copter's own EKF failsafe waits (EKF_CHECK_ITERATIONS_MAX); a shorter one
  is a WARN.
- GPS: a single sample without a fix or with fewer than 4 satellites was CRITICAL, the time
  on the ground between two flights of one log was judged as flight, and a receiver that
  never had a fix (indoors) got a CRITICAL "0 satellites" on top of "never achieved a 3D
  fix". A fix loss, satellite drop or HDOP excursion is now CRITICAL when it lasts 1 s, each
  armed interval is judged on its own, and a receiver with no fix in flight gets the fix
  finding only.
- Plane: in MANUAL, STABILIZE, TRAINING and ACRO the logged roll/pitch target is no target
  (STABILIZE logs 0 while the pilot banks), so a normal banked turn was a CRITICAL "attitude
  tracking failure" and a "poor roll tracking" tuning advice. Those modes are no longer
  judged. PID advice names the vehicle's own parameters (Plane RLL_RATE_* / PTCH_RATE_*,
  not ATC_RAT_*) and is not given for Rover or Sub, which have no such parameters.
- A vehicle with no RC receiver (an ArduSub piloted by joystick, a GCS- or companion-flown
  vehicle) got a CRITICAL "RC signal loss" for the whole flight. A log that never had a
  valid RC input now gets an INFO "No RC input in this log".
- Helicopters were advised a throttle-based notch; a governed rotor does not follow throttle,
  and the helicopter wiki sets a static notch (REF 0) without an RPM sensor or ESC telemetry.
- A helicopter's default rate P (0.024; it flies on feed-forward) was "unusually low".
- A Tri's tail servo (Motor7 function) was counted as a motor, so it showed as a motor
  imbalance. Motor saturation is now judged at 95% of the vehicle's own MOT_PWM_MIN..MAX
  range instead of a fixed 1950 us, which a motor limited to 1900 us never reached; the
  evidence key `frac_above_1950_Cn` is now `frac_saturated_Cn`, with `saturation_pwm`.
- ArduSub: mode 21 (SURFTRAK) is named, the leak and depth-sensor failsafes (ERR 27, 26) are
  CRITICAL, and a "bad depth" mode change (ModeReason 28) counts as a failsafe.
- The battery cell count rounded the peak voltage at 4.2 V per cell, so a 12S pack at
  3.97 V per cell read 11S (and the derived low-voltage thresholds 11S), and a 6S pack at
  3.84 V per cell gave no estimate. Every cell count that fits 3.5-4.4 V per cell is now a
  candidate; MOT_BAT_VOLT_MAX / _MIN (4.2 / 3.3 V x cells, Copter wiki) decide between them
  when they agree with the voltage, else the one nearest 4.1 V per cell. On the 48 benchmark
  logs this matches MOT_BAT_VOLT_MAX on all 26 where that parameter fits the measured voltage.
- "Sudden voltage drop" fired on a pack sagging under a current spike (a 50 kg copter at
  120 A). When BAT.VoltR (the firmware's load-compensated resting voltage) is logged, a drop
  it does not share is now treated as load, not a loose connector.
- A non-finite parameter value (NaN or inf) in a log became `null` in `get_params`, which
  broke the tool's output schema and failed the whole call; such values are dropped, in logs
  and in `.param` files.
- A `.param` file saved with a UTF-8 byte-order mark lost its first parameter.
- `query_timeseries` with `instance` on a single-instance message returned the data anyway,
  as if it were that instance; it now says the instance is not present.
- A `.tlog` of a vehicle that never armed got an onset and the caveat "arming could not be
  determined"; it now has no onset and says the vehicle never armed.
- The vehicle profile estimated a hover throttle for a plane from its cruise throttle; only a
  multirotor gets that estimate.
- Real-crash benchmark on all 49 logs against 1.0.0: logs with a false critical 35 -> 22, false
  criticals 97 -> 27 (vibration 29 -> 0, ekf 25 -> 5, attitude 25 -> 14, gps 6 -> 1, events
  5 -> 1), top-1 11 -> 14 of 41, top-3 22 -> 25. Gained top-1: 132194_0 (the ESC-overheating
  crash, through `esc`), 144337_0 (`thrust_loss`, once a lost heading stopped outranking it),
  142129_1 (`landing`, with 142129_0 in the top 3),
  128873_2, 144427_0 (once a compass rejected alone stopped outranking them), 145429_0 (`config`)
  and 145616_0. Gained top-3: the two flights of 117787 through `param_audit`'s airspeed finding
  (flown at 27 m/s on a SCALING_SPEED of 13, which halves the surface throw; the labelled cause
  is a V-tail MIXING_GAIN of 0.5, another shortfall of elevator authority), 144128_0 and
  142491_1 (through a pre-arm compass warning, once its turn reversals stopped outranking it;
  the airspeed finding is fourth). Lost:
  142202_0, whose hit came from a rangefinder line unrelated to its GPS cause; 138886_0 and
  145352_0, whose hits came from an EKF variance written after the disarm or after landing;
  144203_1, whose top-1 now goes to its current sensor reading 0 A, a real fault but not the
  labelled one; 139371_0 (top-1 now its compass finding) and 145616_2 (no longer in the top 3).
- Corrupt logs passed as clean. Integrity was judged from pymavlink's "bad header"
  warnings, but its default compiled indexer prints them below Python, where they cannot be
  captured. A log with garbage in the middle, or random bytes named `.bin`, came back with
  integrity `ok` (the latter as "no issues detected"). The parser now reads pymavlink's
  record index instead: bytes inside the log that belong to no record make it `partial`;
  so does a log whose reading stopped early (pymavlink stops at a record whose type has no
  format, which used to drop the rest of the flight without a word); and a file with no
  records at all is an error. On the 48 benchmark logs, no record gap exists and no finding
  changed.
- `timeline`: **the onset comes from the flight that ends in the impact.** The incident timeline
  took an anomaly from an earlier flight in the same log as the onset of a later crash (a "long loops" finding 1455 s before the impact). With an impact, the
  onset is now the first anomaly in the armed period that ends in it; earlier ones stay in
  the event list as before-onset, and a caveat names the first. On the 84 local real logs 3
  onsets move, from 144–1455 s to 8–42 s before the impact; benchmark top-1, top-3 and false
  criticals are unchanged (`onset_check` of 142533_0 timing → vibration, 144427_0 ekf → power).
- `python examples/generate_demo_log.py --help` wrote a log file named `--help`. It now
  prints its usage; the output path stays an optional argument.

### Changed
- `compass`: interference or an unstable field on a compass the **EKF never used** is information, no longer a warning ahead of the real cause (forum
  log 11524).
- `power`: **"Voltage sag under load" is the fall when the load comes on**, with the current before and after and the resistance it makes. It used to be the
  spread over the whole flight, which is the discharge (forum logs 145446, 115546, 48430), and missed the voltage at rest (forum log 25282).
- `vehicle_profile`, `motors`: **the hover throttle says which one it is**: the share of full thrust the motor outputs give, or CTUN.ThO, the throttle asked
  for before the corrections for battery voltage and air density. Where they differ both are given (forum logs 62426, 126130, 137257). Without a level hover
  to measure or a learned value there is none, and no thrust-to-weight ratio (forum log 48434).
- `vehicle_profile`: `yaw_output_median`, the steady yaw correction, also below the limit of the warning (forum logs 137257, 145667).
- `event_snapshot`: a target the mode does not set is left empty (Plane's MANUAL kept the last one, forum log 48430), and `sources` says when a value is
  logged more slowly than the rows and what a target does not show (forum logs 25282, 142805, 27180).
- `query_timeseries`: RCOU outputs that drive nothing name the ones the motors are on (forum log 41928).
- `compass`: what is found on a compass that COMPASS_USEn 0 switches off says so in its title and closes the list (forum logs 48430, 145667).
- `power`: a pack that fell below the critical voltage is a warning when nobody had set that level and the pack stayed above 3.0 V per cell, the usual
  cut-off of a LiPo (forum logs 74176, 145846, 53637). The finding also gives the lowest voltage of the whole log, which can come in a later flight
  (forum logs 34700, 21768).
- `attitude`, `events`: **a copter or helicopter that still stands where it was armed** has not lost its attitude because it does not follow a lean
  demand, and an EKF failsafe there is a warning (forum logs 25518, 80211, 25282, 41956, 20928).
- `vibration`: short bursts of clipping that each end a flight are hard landings, not a rising count (forum log 131885), and a flight that was calm
  until the impact has no critical vibration because of the crash (forum log 121336). It is dated from the first stretch that is critical by itself, so
  a longer one of the wreck does not turn a fault in flight into a warning.
- `attitude`, `motors`: the advice on a swinging heading, a helicopter's shaking rate and an overpowered copter names the gains as the log's firmware does
  (RATE_RLL_P, STB_YAW_P up to Copter 3.3), as does the advice on a throttle output that oscillates (ACCEL_Z_P up to 3.5, THR_ACCEL_P on 3.2; forum log 17266), and a heading that swings without RATE in the log no longer claims that yaw control was left.
- `analyze_log`: large logs with many motor or impact events take less time (135787_0: 4.7 s instead of 11.4 s); hard hits and ground time are worked out once per log.
- `gps`: a fix lost in the tumble is a warning too when a glitch message came just before the attitude went (forum log 105481).
- More findings name the fault that was under way when they began: a wrong board orientation, an EKF velocity that ran away on the ground, a closed
  throttle in Stabilize, a throttle jump, a roll or pitch oscillation behind a climb at zero throttle, and critical vibration behind an attitude
  estimate that jumps or a recording that ends in the air (forum logs 83493, gh29384, 87611, 37840, 49961, 19650, 94668, 28957, 33228).
- **Planes and helicopters are no longer judged by multirotor habits** (measured on 341 forum logs of planes, QuadPlanes, tailsitters and helicopters):
  - `attitude`: a loss of attitude that a plane flew on from for a minute or more is a warning, however that flight ended (forum logs 99973, 89891).
    One that the pilot ended by going to MANUAL stays critical.
  - `attitude`: a helicopter's lost heading is explained by its tail and no longer by a motor mixer. It is a note when it lasted under 3 s with the
    tail short of its limit, and is not judged in ACRO with an external gyro, which has no heading target.
  - `attitude`: a weak roll or pitch oscillation of a wing (under 25 deg/s rms) is a note; three healthy planes do that (forum logs 115620, 80380, gh16166).
  - `esc`: a forward motor's current that fell as the throttle came down and came back later is a note: the air turned the propeller (forum logs
    42576, 109650).
  - `calibration`: a pitch stick alone that rests off its trim is a note on a plane or helicopter, where it may be a trim set on the transmitter
    (forum logs 80211, 80380).
  - `vibration`: a helicopter that shakes only sideways, and never over 60 m/s^2, gets a note (forum logs 145022, 145269).
  - `compass`: a field strength that swings because the craft banks with an uncalibrated compass is no longer blamed on the motors: the finding
    gives the constant offset that explains it and asks for a calibration (forum logs 108827, 109650).
- `attitude`, `thrust_loss`: a corner that falls is traced to its motor from 1.5 s after the take-off and from 45 deg/s on (before: 3 s and 60 deg/s).
  A full correction that never turns the craft back still needs 3 s of flight.
- `gps`: **a fix or satellite count first lost after the attitude was lost** is a warning that says so, not a second critical fault: the antenna of a
  tumbling vehicle no longer faces the sky. Five false criticals fewer on the benchmark, no true one changed (forum logs 40649, 48069, 70766, 88144).
- `vibration`: **clipping in under 5% of the seconds in flight** is a warning, critical only when it is dense somewhere: the wiki's serious case is a
  count that rises through the log. Five false criticals fewer, one more first-place hit, none lost (forum logs 71140, 28290, 80437, 125871, 40649).
- `power`: **a pack that only just reached its low level and landed the vehicle** is a warning, as one at its critical level already was, although the
  battery failsafe acted on it (forum logs 9874, 70970).
- A plane that lost **roll and pitch in one event** gets one critical finding for it, not two (forum logs 97108, 57706).
- `rcin`: **a switch to Stabilize with the stick at zero during critical vibration or an EKF height rejection** names what made the pilot take over
  (forum logs 11778, 136738).
- `rcin`: a switch to Stabilize or Acro with the throttle stick down counts from 2 m of height on, not 3 m (forum log 79294, which fell from 2.9 m).
- `calibration`: a stick that rests outside its trim deadzone says so when AutoTune took it for the pilot's input ("pilot overrides active") and
  therefore never tuned (forum log 66109).
- **A log that was never armed is no flight**: "PreArm: ..." lines without any arm, disarm or takeoff record mean the vehicle stayed disarmed, so bench
  logs opened at boot get no onset and no in-flight findings (forum logs 100173, 102950).
- `thrust_loss`: a "Potential Thrust Loss" while every motor stood at idle (interlock off, stick up) is no motor failure (65833); a motor at its
  maximum because a copter that was following its target had just hit something does not count (32040); a firmware pattern of 3 s or more on one motor is critical (29778);
  two motors that sit opposite each other, named in turn during an oscillation, are the oscillation (81810).
- Ranking: a radio failsafe the vehicle flew on from comes after the motor that failed later (29778), and a bare loss of attitude in an earlier
  flight after the motor failure of the flight that crashed (103707). A battery feed cut in the fall of a failed motor is a warning.
- `incident_timeline`: the impact is in the last flight when that one ended in a loss of control (103707), also when a hit threw a copter over and it
  came to lie level (32040); a low board voltage is a condition and not the onset (142786, 65833).
- `power`: a board voltage that never moves is no measurement and gives no finding (71963).
- `calibration`: an airspeed sensor whose error changes in flight is reported as that, and no new ARSPD_RATIO is suggested (63860).
- `integrity`: a recording that stops while the logger was dropping records is a warning about the card, not about the supply (141549).
- `attitude`: a short attitude jump in ACRO or FLIP reads as a flip, not as a crash (30493).
- The leading event is never a symptom: a warning that roll or pitch missed its target with no word on why, circling, an ERR code or a slipped heading.
  Such a roll or pitch warning and circling are now listed after the other warnings too.
- `motors`: a hover counts as underpowered from 60% of the measured thrust, the top of ArduPilot's usual range (was 62%).
- `attitude`: a multirotor's loss of control is named after the axis that left its target first, not the one that went furthest in the tumble.
- The incident's onset is now the start of the best-ranked finding that is an event, and no longer the earliest anomaly of the flight: it names the labelled cause on 257 of 539 forum logs instead of 161. Earlier anomalies stay in the timeline as `before_onset`, with a caveat.
- `compass`: interference measured against the throttle is judged at full throttle, as CompassMot does (forum log 81923).
- `motors`: a yaw spin against the controller counts with the throttle at zero too, while the yaw correction keeps the motors up (forum log 96442).
- A thrust loss that comes as the pack's voltage gives way names the battery, which is critical then (forum logs 87079, 88767).
- `motors`: the yaw spin right after takeoff is counted from the first metre of height, so a copter eased up slowly is covered (forum log 26288).
- `events`: a refused mode change is titled with the mode and the firmware's reason, "Mode refused: LOITER, it needs a position estimate (GPS)",
  and the message of the same instant is not repeated by `prearm` (forum log 33234). It says so when the pilot had the GPS switched off then
  (forum log 125871).
- `rcin` (Copter): the titles of a switch with the throttle stick at zero, or up on the ground, name the modes (**Stabilize or Acro**).
- **A passing fault that the vehicle flew on from for a minute is a warning**: an EKF rejection, the firmware's EKF variance message, a
  fence breach, a battery at its critical level or a climb with the throttle closed that was over 60 s or more before a flight in which
  nothing was lost and no crash followed. The finding says when it was over, how long the flight went on and that its cause is still there
  (forum logs 9711, 14862, 31031, 73128, 96221, 101722, 104226, 113381, 130076).
- `power`: a battery whose **critical level is set above 3.3 V per cell** is judged by its cells when the flight it served ended well
  (forum log 101722).
- `attitude` (QuadPlane): the search for **a hard shake in roll or pitch that lasts only seconds** also covers the flight on the lift
  motors, and names the Q_A_RAT_ gains (forum log 48108).
- `rcin` (Plane): **a radio failsafe shorter than FS_LONG_TIMEOUT** is reported when the flight or its record ended soon after it (forum
  log 107467).
- Report order: **what only the firmware reported** (an EKF variance, a glitch or a yaw imbalance without a measured reason, an ERR code) comes
  after the measured findings of the same severity, the critical ones too; the mode timeline and the event summary come after the other notes
  (forum logs 100626, 40946, 82913, 65365, 122069, 146212).
- `vibration`: **a vibration warning that lasted only while the body swung at 5 Hz or faster names that oscillation**, which is listed first:
  VIBE takes such a swing for vibration (forum logs 20039, 58380, 93323).
- `attitude`: **a lean toward the motor whose thrust loss the firmware reported as the craft came back from it names it**, and the motor is listed first. The
  firmware's check starts to count only once the attitude error is under 30 degrees (forum logs 129381, 61014).
- A loss of roll or pitch that nothing else explains **names the control that was too weak to follow**: a rate gain far under the default, a
  helicopter that follows its targets late, or an axis without an integrator. That finding is listed first (forum logs 69913, 90253, 135104,
  81252).
- **The advice of the most common findings starts at the step that solves the problem**, measured against what the owners and experts of 69 forum logs
  did. Titles, severities and order stay as they were.
  - `attitude`: an output that oscillates all flight asks for lower rate gains until the hover is quiet, and only then for the harmonic notch
    filter, as the wiki's initial tuning flight has it. An uncommanded oscillation names the gain that makes most of the output first.
  - `vibration`: the advice starts at loose arms, motors and frame screws, propellers and wires that pull on the flight controller. It no longer
    offers the harmonic notch filter, which filters the gyros and not the accelerometers.
  - `gps`: a lost fix or few satellites starts at the receiver's cable, connector and supply, then at the electronics near it. A Status of 0 is
    explained as no GPS messages at all.
  - `ekf`: a rejected velocity, position, height or compass measurement says what to check on that sensor.
  - `events`: an in-flight disarm or interlock stop carries its step as advice: the switch to move, the mission item to remove, ARMING_RUDDER, or
    a test of what the receiver outputs when the link drops.
  - `thrust_loss`, `esc`: the motor's phase wires, connectors and solder joints are named; an ESC that cut out without a reason is to be replaced.
  - `power`: a critical voltage that was never configured is given for the pack's cell count, with the actions to set.
  - `calibration`: an ARSPD_RATIO outside 1.5 to 3.0 sends to the hose and the tube before the calibration.
- `motors`: **a yaw spin in flight names the motor that alone stood at its maximum**, with its wires, ESC and propeller to check first: a
  yaw correction drives all motors of a spin direction together, so a turned mount or arm raises them all. A thrust loss on the same motor is
  listed before the spin, also when it was recognised seconds later (forum logs 98067, 88144).
- Report order: a sustained yaw tracking error (over 15 degrees) comes after the other warnings, as a heading that slipped already did. The
  motor mixer gives the heading up first, and in 106 labelled forum logs with either warning neither was the cause (forum logs 103076, 47306).
- **Fewer warnings about things the flight did not feel**:
  - `calibration`: compass offsets are a warning above the limit the firmware arms with (COMPASS_OFFS_MAX, 1800 mGauss since 4.0, or 600 where
    the parameter does not exist) and a note between 600 and that limit (forum logs 116994, 133248).
  - `ekf`: a compass test ratio that peaks between 0.8 and 1.0 is a note, as the EKF used every reading. Velocity, position and height stay
    warnings in that band (forum log 107807).
  - `gps` (Copter, heli): "never achieved a 3D fix" is a note when no mode of the flight uses a position (forum log 79441).
  - `prearm`: an arming refusal that first comes after the last flight and names the safety switch, an emergency stop or disarm switch, a lost
    radio or ground station, or a mode that cannot arm is a note. Refusals about a sensor or the battery stay warnings (forum log 126100).
- A warning that repeats (the same ERR record, another logging gap) is one finding with the times of its repeats; the incident timeline keeps each (forum log 65365).
- `power`: an unstable board supply is dated from when the voltage had moved past the limit instead of from arming, so it no longer opens a report about something that
  came before it (forum log 110081).
- Five limits that sat right at the values of the one log they came from now lie midway to the nearest other forum log, so that a milder case
  of the same fault is found too: toilet bowling from 1.6 turns (was 2; adds forum log 134514, a faulty compass), a mirrored plane attitude
  from 80% of the turns (90%), an elevator held 45% to one side (50%), no lift-off within 0.9 m of height (0.7 m), and a swinging velocity
  loop from 4 windows on (6).
- `ekf`: a rejection that **ended 30 s or more before the flight did** is a warning when the firmware's own EKF check never tripped on it and
  no control was lost in the 30 s after it (forum logs 50724, 109650, 142202). Time on the ground and a second hop do not count as flight,
  only a copter's or helicopter's finding cites the EKF check, and a rover or sub keeps the critical.
- `gps` (Copter, heli): a lost fix or satellite count is a warning when the whole loss was flown **in modes that use no position**
  (Stabilize, Acro, AltHold and the like) and the EKF failsafe did not act, nor had it chosen that mode (forum logs 144835, 53229).
- `esc` (Plane): a forward motor that **drew its current again at the same throttle** later in the flight had not failed: a warning that
  names a propeller turning without load as the other explanation (forum logs 109650, 42576).
- `attitude` (Plane): the roll-out and the last metres of a landing are not judged: below AIRSPEED_MIN, within 5 m of the arming height and
  upright, the plane is not flying on its demand (forum log 109650).
- `motors`: a climb with the throttle at zero **names an output oscillation that was running**, because the mixer raises the average
  output for those corrections (forum logs 101722, 116280, 140717, 139902, 101196). The oscillation is listed first.
- A loss of control in the mode the **EKF failsafe** switched to names the GPS, compass or EKF fault behind it (forum logs 49427, 58812,
  140808, 65365, 88482, 104106), when it came within a minute in the same flight.
- A nose or a roll that went against its surface explains **the loss on its own axis at that moment**, not an earlier one on another axis
  (forum log 120353).
- Report order: a **GPS or supply warning that was over while the vehicle flew on** for 10 s or more comes after the other warnings and
  says so (forum logs 82633, 145422). A low battery or board supply is over only at its last low reading in flight, so one that stayed low
  to the landing keeps its place (forum logs 129644, 103338, 80581).
- Report order: a loss of attitude that no other finding explains names an **angle gain below its documented range**, which is then
  listed first (forum logs 88325, 67713), as it already did for a vehicle that was never tuned. Both are now asked last, so that they no longer
  hide an EKF failsafe, an oscillation or a throttle cut.
- Report order: warnings that show a fault rather than name one (an EKF velocity rejection without an explanation, an ERR
  code, a heading that slipped, spare power, a check or monitor that was off, gaps in the recording) come after the other
  warnings. In 307 labelled forum logs none of them was ever the cause (forum logs 71308, 73403, 126920, 129644, 133017).
- `vibration`: accelerometer clipping is critical only for clips **in flight**; those of a landing or of a vehicle lying on
  the ground no longer count towards a steady rise (forum log 73868).
- `power`: a pack that was low only on the ground is no longer reported, and one that just reached its critical level is a
  warning, with its battery failsafe, when the flight lost no thrust, control or supply (forum logs 108977, 144548, 28290).
- `power`: a board voltage (Vcc) that **falls away in the last half second of a recording in the air** is critical, also
  without arming records: the autopilot lost its supply (forum logs 112596, 134473).
- `sensors`: an unhealthy compass that COMPASS_USEn takes out of use is information (forum logs 103922, 138125).
- Criticals that only began after the impact are warnings until the next arming; the crash record itself stays.
- EKF rejections and radio failsafes in the same fall as a loss of control, until the vehicle is level again (10 s at most),
  and EKF rejections in the first seconds of a thrust loss are warnings that name it (forum logs 78702, 67291, 121336).
- An EKF rejection that begins as the GPS fix is lost names the GPS. An arm/disarm switch on a flight stick that did
  disarm the vehicle in the air is CRITICAL and comes before the disarm.
- `ekf`: a compass variance names a velocity or position rejection only when it was high in the 10 s before it.
- `power`: a sudden voltage drop after a loss of control that had already tipped the vehicle over is a WARN.
  `events`: so is an EKF failsafe before the takeoff. `motors`: the tip-over test takes the peak rate, and a yaw imbalance
  counts from 12% of the yaw authority.
- Report order: a warning that a critical finding already explains, and messages the vehicle took off
  with anyway, now come after the warnings that stand on their own.
- EKF velocity rejections name a receiver in use whose vertical velocity comes late (forum log 145422).
- `bench`: **twelve more labelled flights**, most of them setup errors, scored once before a check was
  changed for them: top finding right on 2 of 12, labelled cause first on 1. `bench/README.md` has the
  unseen scores.
- `bench`: **sixteen more labelled flights**, scored once before anyone read their reports or changed
  a check for them: top finding right on 7 of 16, in the top three on 10; labelled cause first on 4
  of 12. `bench/README.md` keeps these unseen scores apart from the re-measured ones. A disarm by a
  mission item counts as a configuration finding (category first 62 to 63 of 82, top three unchanged).
- `bench`: a CRITICAL finding that states an entry's labelled cause itself is no longer counted as a
  false critical, and the results say how many false criticals the report itself traces to another
  finding. The same reports score 35 false criticals under the old rule and 30 under the new one.
  The two steep launches (141884_0, 143223_0) gain a cause pattern, so the strict score covers 69
  logs. `python -m bench.run --jobs N` analyses N logs at a time.
- `bench`: **seven more labelled flights** from forum crash threads whose cause a developer or
  experienced helper stated: two motor failures (138534_0, 146546_0), an overheated 4-in-1 ESC
  (142142_0), an RC link that dropped out with no receiver failsafe (145881_0), an arm/disarm
  switch on the yaw stick (144992_0), an underpowered quad (144361_0) and an untuned copter on
  default parameters (146609_0). Scored as they stood, before any change for them: the cause is
  first on 4 of the 7 and in the first three on 5. Totals: 54 logs scored, cause first on 33 and
  in the top three on 36 of 48. 144108 was left out: the developer named a known log-download
  watchdog bug, but it is not a flight and the pilot tied the fix to an SD card.
- `bench`: **eleven more labelled flights** from ten forum threads: two flight controllers that
  lost power in flight (127602_0, 141647_0), two arm/disarm switches that disarmed the copter when
  the RC link came back (135872_0, 141707_0), two motor failures (138968_0, 142364_0), an untuned
  copter whose motor 2 then lost thrust (136727_0), non-default altitude controller parameters
  that set off oscillation and vibration compensation (145303_0) and three flights with severe
  vibration (128618_0, 129116_0, 129116_1). Four threads were labelled by their outcome rather
  than their title: the "FC power", "compass" and "vibration compensation" titles were not the
  cause. Scored as they stood, before any change for them: the cause is first on 5 of the 11 and
  in the first three on 6. Totals: 65 logs, cause first on 39 and in the top three on 43 of 59.
  A quadplane compass thread (139172) was left out: its pilot found the cause, not a helper
  reading the log.
- `bench`: **nine more labelled flights** from nine forum threads: a copter whose oscillation on
  default rate gains probably overheated its ESCs (143061_0), a flight controller that lost power
  (142836_0), a quadplane motor that lost thrust (140907_0), a wall-contact copter brought down by
  a pilot error on an under-tuned pitch axis (121336_0, scored for false criticals only), compass
  interference behind EKF errors (127472_0), a motor failure (135472_0), a harmonic notch with the
  wrong throttle reference (139585_0), a half-finished pitch tune (135358_0) and a motor mount that
  lost its screw and turned in flight (101517_0). Scored as they stood, before any change for
  them: the cause is first on 1 of the 8 scored and in the first three on 2. Totals: 74 logs,
  cause first on 41 and in the top three on 49 of 67. A quadplane stall thread (140451) was left
  out: the helper listed weight, balance, wind and the pitch tune as possible causes.
- `param_audit` (Copter, heli): the compass-less yaw source finding is **critical when the heading
  jumped in flight**. The finding warns that without a yaw source the heading can jump once the
  EKF finds it; when the log shows that reset in flight (EV EKF_YAW_RESET), the finding is
  critical, placed at the reset, and says how far the heading jumped. Benchmark log 138886_0
  (166 deg at 267.7 s, then a 49 deg roll against a 20 deg target) now leads with its cause
  instead of two logging gaps.
- `compass` and `gps`: the motor/current interference and slow-receiver findings are statistics
  over the whole flight and no longer carry the log's first timestamp, which put them at the top
  of the report as if they were its first event (139371_0 now leads with its EKF magnetometer
  rejection).
- `attitude`: a brief tracking spike (over 30 deg for under 1 s, then recovered) is now an INFO
  note instead of a warning. It is a transient the vehicle recovered from, and as a warning it
  led the report of 142129_0 ahead of the flare that caused its hard landing.
- A pre-arm refusal ("PreArm: ...", "Arm: ...") followed by an arm that was not forced is now
  an INFO note: the firmware sends a refusal only for a check it runs and arms only once each
  of those passes, so the condition had cleared and says nothing about the flight. Such lines
  topped the report of logs whose real cause came later (145232_0, 143955_0). Before a forced
  arm (ARM.Forced), or after the last arm, it stays a warning.
- **Report order: an explanation comes before what it explains.** A finding can now name other
  findings as its explanation (`explained_by`), and the report lists each of those just in
  front of it, whatever their severity. The first link: a Plane loss of control that began
  above AIRSPEED_MAX on a flight that spent much of its time there names 'Flew far above
  AIRSPEED_MAX', so the configuration that cut the surface authority is read before the
  tracking failure it caused. Benchmark: top-1 14 -> 18 of 40, top-3 24 -> 27 (117787_0,
  117787_1, 137589_0 and 142491_0 now lead with the airspeed finding; 137589_1 has it in the
  top 3). No severity changes.
- Benchmark: each entry now carries `cause`, the findings that state its labelled cause, and the
  results add a strict score next to the category score: the finding that states the cause
  itself is first on 12 of 41 logs and in the first three on 17 (10 and 14 before the order
  change). The category score credits any finding from a check that could name the cause, so
  it was the kinder number. 144203_1 and 144690_0 are marked `unavailable`: their Google Drive
  files now return 404, so every score covers the other 47 logs.
- `pymavlink>=2.4.50` (was 2.4.49). The compiled log indexer in 2.4.49 ends the whole process
  with exit status 1 when it meets an FMT record with an invalid length, so one corrupt log
  stopped the server; 2.4.50 reports it and stops reading instead (pymavlink commit 20774b3).
- `scripts/gen_docs.py` now generates the README example output, the check and
  benchmark-log counts, and the benchmark table in `bench/README.md` (from the new
  `bench/results.json`). CI fails when these sections drift from the code and
  `bench/results.json`.
- `python -m bench.run --json` refuses to write when a log was skipped, unless
  `--allow-partial` is given, and records the version and revision it measured.

## [1.0.0] — 2026-10-18

The first stable release: the tool set, the report schema and the check catalogue are now
covered by semantic versioning.

### Fixed
- Arming refusals were dropped as boot chatter when they contained "calibrated" or
  " ready" ("PreArm: Compass calibrated requires reboot", "Arm: GPS not ready"), and an
  "Arm:" refusal was rated INFO. Both prefixes now always count, as WARN.
- Fields compared sample by sample (ATT demand vs actual, GPS HDop vs Status, MAG X/Y/Z,
  BAT Volt vs Curr, the RCIN primary channels) were read one by one and paired by index,
  so one missing or NaN value shifted every later pair. A record with a NaN demand turned
  perfect roll tracking into a "Poor roll tracking (25.8 deg RMS)" advice and a tracking
  spike. `FlightLog.series_many` keeps the fields of one record together.
- The battery thresholds counted samples taken before arming (a monitor reads 0 V before
  the pack is connected) and any momentary sag. A threshold now counts only within one armed
  period and when the voltage stays below it for `BATT_LOW_TIMER`, as the firmware's
  failsafe does, or for at least 1 s until that armed period ends.
- "Sudden voltage drop" kept only the largest step; when that was a glitch that recovered,
  a smaller drop that persisted went unreported. The largest persistent step is reported,
  judged while armed.
- An EV, MODE or MSG record written just before the first IMU sample (up to 10 s, as when
  logging starts at arming) got a negative time; the time origin now includes them.
- A motor held exactly at 1950 us did not count as saturated; the attitude check judged
  motor saturation over the whole flight instead of the divergence window; RC loss reported
  the lowest PWM of the whole log instead of the loss window.
- Compass offsets were judged for a compass with `COMPASS_USE{n} = 0`.
- An ERR FLIGHT_MODE record names the mode the vehicle could not switch to; its ECode 0
  is mode 0 (STABILIZE / MANUAL), not a cleared error. Corrupt ERR, MODE and EV records
  (missing, NaN, inf) no longer break `list_events`; `recommend_tuning` accepts an area
  with surrounding spaces.
- Real-crash benchmark: top-1 11, top-3 22 (unchanged), false criticals 101 -> 97.
- Checks that skip the pre-arm phase (GPS acquisition) read arming from EV records only; the
  armed window now comes from every arm/disarm record, ARM included.
- Pre-4.1 logs were judged on their primary sensor and EKF core only. Firmware before 4.1
  logged a second or third IMU, GPS, compass, barometer and battery, and EKF cores 1 and 2,
  under their own names (`IMU2`, `MAG2`, `BAR2`, `BAT2`, `CUR2`, `NKF6`-`NKF9`, `NK11`-`NK14`,
  ...). These are now folded into the base message with the modern instance field when their
  fields match, so every check judges them per instance as on 4.1+ logs. On 40 forum logs from
  3.2-3.6, 31 had such messages (IMU 29, compass 24, EKF cores 24, barometer 2, battery 1) and
  the findings changed on 20; the benchmark (all 4.x) is unchanged.
- The vehicle profile's cell count, the summary's barometric max altitude and the timing
  check's log-gap analysis read every battery / barometer / IMU as one interleaved series.
  They now read the first instance, so a second pack no longer sets the cell count and a
  primary IMU that stops logging is no longer hidden by a second one that keeps going.
- `metadata_url` was described as giving parameter defaults; `apm.pdef.xml` carries ranges,
  values and bitmasks but no defaults.
- The parser left pymavlink's memory map of the log open until a garbage collection, so on
  Windows a log the server had read could not be replaced or deleted. The reader is now closed
  once the log is decoded.
- Notch advice: the spectrum was taken over every IMU interleaved into one stream (4.x logs
  all IMUs as one message), which mixes sensors and multiplies the apparent sample rate by the
  IMU count. It also recommended a throttle notch with `INS_HNTCH_REF` 1.0, the value the
  parameter documentation gives for RPM/ESC tracking; for a throttle notch REF is the throttle
  FREQ was measured at. A throttle notch now gets the hover throttle as REF (or none, when it
  is not known), a fixed-wing-only plane a fixed notch, and ESC RPM telemetry the ESC notch.
  A peak must stand out from its local noise floor, so the rising low-frequency end of the
  spectrum no longer passes for motor noise.
- `power`: a battery-threshold finding now spans the run below the threshold that the failsafe
  timer counts (the first one lasting BATT_LOW_TIMER, AP_BattMonitor), up to the lowest voltage.
  It used to be a single point at the minimum, often after the failsafe had already acted; a
  momentary sag under load at takeoff does not start it.
- ERR EKF_PRIMARY was reported as an error. Its ECode is the new primary EKF core
  (ArduCopter/ekf_check.cpp), so ECode 1 or 2 is a lane switch and ECode 0 a switch to core 0,
  not a cleared error. It is now INFO "EKF primary core changed to N" (38 WARNs on the benchmark),
  and the incident timeline shows it as context, never as the onset.
- A status line that merely contained the word "prearm" (a script's own message) was reported
  as a pre-arm failure. Only a line that starts with the firmware's "PreArm:" counts now.
- **Multi-instance sensors were interleaved.** Firmware 4.x logs every IMU, GPS, compass,
  battery and EKF core under one message name (told apart by an instance field). Checks now
  judge each instance on its own samples, using the log's own FMTU `#` declarations. This
  removes false alarms such as a CRITICAL "GPS lost 3D fix" caused by a second receiver,
  a CRITICAL "battery critical voltage" caused by a 2S payload pack on the second monitor,
  and "unstable compass" caused by two healthy compasses with different field strengths.
- **Accelerometer clipping was never detected on 4.x logs**: modern `VIBE` has one `Clip`
  counter per IMU (the check only read the pre-4.0 `Clip0/1/2`). Counter resets are handled.
- `timing`: "long loops" warned whenever `PM.NLon > 0`, i.e. on almost every healthy log. It
  now judges the long-loop percentage per PM window (`NLon/NL`), as ArduPilot's LogAnalyzer
  did, and cites `PM.Ex`.
- Flight modes were decoded with the Copter table for every vehicle (a Plane in MANUAL was
  reported as STABILIZE). Plane, Rover and Sub have their own tables; Copter gains TURTLE.
- `max_altitude_m` mixed AMSL (`POS/GPS.Alt`) with relative altitude; it is now the maximum
  altitude above home (`POS.RelHomeAlt`, else `CTUN.Alt`/`BARO.Alt`).
- `rcin`: RC loss is judged only while armed (a receiver with no transmitter on the bench is
  no longer a CRITICAL), and uses `RCI2.Flags` (no valid input / RC failsafe) when logged —
  most receivers hold the last values on link loss, which the PWM heuristic cannot see.
- `motors`: motor outputs come from `SERVOn_FUNCTION` (or the frame's motor count), so a
  gimbal servo is no longer a "motor imbalance"; only armed time is averaged, so a real
  imbalance is no longer diluted by disarmed samples.
- `query_timeseries`: when a field was missing from some records, the time window was
  silently not applied and values no longer lined up with `times_s`. Values are now aligned
  by record (`null` where a record lacks the field) and unknown fields are reported.
- `sensors` recognises `GPS1_TYPE` (4.6 renamed `GPS_TYPE`); compass health is per compass.
- NaN/inf samples no longer poison max/mean comparisons (they are dropped from series).
- Arming detection on real logs: with `LOG_DISARMED=0` the log opens at arming and the arm record
  is often lost, so a log whose first edge is a disarm (or, with `LOG_DISARMED=0`, has none) is
  treated as armed from its start. Many forum logs were previously "never armed".
- `vibration`: fewer than 100 clips is INFO, not WARN (the wiki calls a small count around a hard
  landing likely OK); 100+ stays CRITICAL.
- `sensors`: "GPS configured but no data" is INFO when `GPS1_TYPE` is the default AUTO and no GPS
  mode was flown (indoor/optical-flow craft), WARN otherwise.
- `attitude`: judged in flight only (armed, and between Copter's NOT_LANDED and LAND_COMPLETE
  events when logged), and Plane yaw is skipped (ArduPlane logs `ATT.DesYaw` as a 0 placeholder).
  On 100 forum logs this was the most common CRITICAL: an upside-down crashed or carried
  airframe, and every Plane's heading, read as "attitude tracking failure". The PID tuning advice
  uses the same flight window. Compass field-strength stability uses it too.
- `timing`: a logging gap that starts while disarmed is expected with `LOG_DISARMED=0` (logging
  pauses between flights in the same file) and is no longer a "main-loop stall"; half of the gap
  warnings on the forum corpus were this.
- Logs without GPS parsed ~40x slower than the rest: pymavlink scans the whole log for a GPS clock
  we never use. The reader now skips that scan (15 MB forum log: 6.9 s -> 0.15 s).

### Added
- `tests/test_protocol.py`: an MCP client lists the tools and runs `analyze_log` against the
  server in-process, over the initialize handshake and over 2026-07-28.
- `ardupilot-mcp --version` prints the installed version without starting the server.
- `docs/reference.md` lists every tool with its arguments and every check with the vehicles,
  log types and messages it needs. `scripts/gen_docs.py` generates it from the code and
  keeps the version and license in `server.json` and the plugin manifests in step; a test
  fails when any of them is out of date.
- Repository automation: CodeQL and dependency review on every PR, Dependabot for pip and
  GitHub Actions, a PR check for the Conventional Commits title, the changelog entry and the
  CLA, labels from `.github/labels.json`, release notes grouped by label, and pre-commit
  hooks (ruff, the generated docs, whitespace).
- MAVLink telemetry logs (`.tlog`): every tool accepts the log a ground station records,
  mapped onto the DataFlash messages the checks read (ATT with the demand interpolated at
  each attitude sample, VIBE, XKF4, BAT, GPS, IMU, MAG, RCIN, RCOU, CTUN, POS, MODE, ARM,
  MSG and the parameters), reading only the vehicle's autopilot. Checks that would mistake
  a radio dropout for a vehicle fault (log integrity, timing gaps, configured-but-silent
  sensors) do not run on it, and a telemetry log that stops while armed is not taken as the
  impact. On seven SITL flights recorded both ways the WARN/CRITICAL findings match the
  onboard log's, except a fast voltage drop the 2 Hz battery stream cannot show; fifteen
  forum tlogs (3.1-4.5; Copter, Plane and Rover) parse in under 4 s each.
- Firmware verdicts for the failsafes Copter announces ("Radio Failsafe - ...", "Battery
  Failsafe", "GCS Failsafe"), the only record of them in a telemetry log; in an onboard log
  they merge into the RC and battery findings.
- Documented parameter metadata, offline: `get_params` (and `load_param_file` given a
  `firmware`) returns each parameter's documented range, units, listed values and bitmask
  bits for the log's firmware release, and lists the names that release does not document
  (script parameters, typos, another firmware's parameters). Facts from ArduPilot's
  `apm.pdef.xml` for Copter, Plane and Rover 4.4-4.7 and Sub 4.1/4.5/4.7 are bundled (330 KB),
  regenerated with `scripts/gen_param_meta.py`; a name documented twice (Copter's multirotor
  and heli `ATC_RAT_*`, two battery backends) keeps the widest range and every listed value
  and bit of both. It informs and never raises a finding: on
  30 Copter 4.6 forum logs a range/values check would have flagged 895 values, mostly
  defaults outside the recommended range and raw BAUD rates.
- Notch advice from the data that can show motor noise: the batch sampler (`ISBH`/`ISBD`,
  raw gyro at the sensor rate, decoded into `FlightLog.batches`), else the primary IMU when it
  is logged fast enough, else the in-flight FFT (`FTN1.PkAvg`). With pre- and post-filter
  batches the energy left after the filters is reported, and the in-flight FFT is quoted when
  it agrees or disagrees. With ESC RPM telemetry the advice is the ESC notch, FREQ set below
  the hover motor frequency and above `INS_GYRO_FILTER` as the wiki asks, and the gyro line is
  matched to the motors' harmonics: a line on no harmonic is called out as not motor noise,
  and a harmonic outside `INS_HNTCH_HMNCS` is added to it. A notch that already follows an
  RPM sensor or the in-flight FFT is kept, with a warning when its FREQ floor sits above the
  measured line. On 100 forum logs, 53 of the 61
  with such data get advice; where ESC RPM and gyro data meet (20 logs) the line is the
  fundamental on 11, a harmonic on 6 and no motor harmonic on 3.
- `forum_report(path)` tool: a Markdown reply for a discuss.ardupilot.org thread — vehicle and
  firmware, what went wrong first, up to six findings with their corroborating records, and a
  text sparkline of the data behind each (vibration axis, demanded vs actual attitude, pack
  voltage and current, satellites and HDOP, the EKF test ratio, the lost motor's output and
  throttle). It never reads a position (no GPS latitude/longitude), keeps only the file name,
  and returns text without writing anything.
- Real-crash benchmark (`bench/`): 49 forum flight logs whose cause a developer or experienced
  helper stated after analysing the log, stored as source URL + sha256 + label (logs are not
  redistributed), and an offline scorer (`python -m bench.run --logs DIR`) for top-1/top-3 cause
  hits and misleading CRITICAL findings.
- `incident_timeline` tool and `DiagnosisReport.incident`: the onset (first anomaly while armed)
  and the impact (ERR CRASH_CHECK, "Crash: Disarming", or the log ending while armed). Findings
  that start at or after the impact are flagged `after_impact` and listed last, so a crash's
  consequences (vibration spikes, attitude error, GPS loss) no longer top the report. Flight-long
  conditions (compass statistics, parameters, boot messages, windows covering most of the flight)
  are listed as context and never chosen as the onset. Time order only; no causal claims.
- `compare_logs(path_a, path_b)` tool: what changed between two flights — configuration
  parameter differences (kept apart from STAT_* counters, learned hover throttle, gyro offsets,
  calibration temperatures and other values the autopilot writes itself), parameters only in one
  log, the firmware change, and vibration / hover / voltage metrics side by side.
- Logging advice (`DiagnosisReport.logging_advice`, Copter/Heli): for data a check needed but the
  log lacks, the `LOG_BITMASK` bit that logs it — only when that bit is actually off — and
  `IMU_FAST`/`INS_LOG_BAT_MASK` when the IMU rate is too low for a notch spectrum.
- `thrust_loss` check (Copter, incl. Heli): the firmware's thrust-loss detection from any of its three traces
  ("Potential Thrust Loss (n)", ERR THRUST_LOSS_CHECK, `MOTB.FailFlags` thrust boost) is CRITICAL
  and names the motor and the output it is wired to. Without a detection, the same pattern in the
  motor outputs is WARN: one motor (or coaxial pair) at maximum, the motor opposite it in the
  frame's geometry the lowest of the rest, sinking at high throttle, near level and under control,
  for at least 1 s. Frame geometry for every quad/hexa/octa/octaquad/Y6/deca/dodecahexa type is
  generated from `AP_MotorsMatrix.cpp` (`scripts/gen_motor_geometry.py`); the output pattern is
  not judged on Y6, V-tail and A-tail quads, where no motor sits directly opposite another. On ArduCopter 4.6.3 SITL
  with a weakened motor the pattern names the same motor 0.9 s before the firmware does. The
  finding starts when the loss began (the firmware fires after 1 s of the pattern), so it ranks
  above the attitude error the loss causes. Real-crash benchmark: top-1 9 -> 10.
- `firmware` check: the autopilot's own in-flight verdicts — "Crash: Disarming", "EKF Failsafe", "Yaw Imbalance", "Vibration compensation ON", "EKF
  variance", GPS glitch, dead reckoning — and failsafe-driven mode changes decoded from
  `MODE.Rsn` (radio, battery, GCS, EKF, fence, crash, ...).
- `power`: flight-controller board voltage (`POWR.Vcc`) — CRITICAL below 4.6 V while armed,
  WARN on more than 0.3 V of ripple. Per-battery thresholds (`BATT2_*` for the second pack).
- `compass`: throttle-correlated interference estimate (% field change at full throttle, the
  quantity CompassMot shows), graded with ArduPilot's 30 % / 60 % bands.
- `ekf`: per-core evaluation; full severity only while the core was primary (`XKF4.PI`),
  standby-core strain is INFO, and an EKF lane switch is reported.
- `integrity`: "Recording ended while armed" — the log stops with no disarm, the signature of
  an in-flight power loss or crash.
- `query_timeseries(..., instance=)` and `available_instances` for multi-instance messages.
- `FlightLog.instances()`, `series(..., instance=)`, `armed_intervals()`, `armed_mask()`.
- `tests/test_scenarios.py`: 23 labelled fault-injection flights written in Copter-4.6.3's
  exact log format (dual GPS, dual compass, three IMUs, two EKF cores) run through the full
  pipeline; a clean flight that raises a single warning fails CI.

### Changed
- **MCP Python SDK 2** (`mcp>=2.0,<3`): the server is an `MCPServer` and speaks the
  2026-07-28 protocol revision as well as the initialize handshake (2024-11-05 to
  2025-11-25) that most desktop clients use today. It now tells clients its title, version,
  website and how to use the tools (`instructions`), and marks every tool read-only,
  idempotent and closed-world. The SDK runs the tools on worker threads, so the log cache is
  locked. mcp 1.x is no longer supported; pin `ardupilot-mcp<1` to keep it.
- `pydantic>=2.12` is declared (the models use it directly). The floors `mcp 2.0`,
  `pymavlink 2.4.49`, `numpy 2.0` and `pydantic 2.12` are tested in CI, and a weekly job
  tests the newest releases of those libraries, past our upper bounds and pre-releases
  included, and opens an issue when one breaks the suite.
- **License: AGPL-3.0-only** from this release on, with a commercial license available
  (contact@furkanisikay.com). The packages published on PyPI up to 0.1.3 remain under the
  MIT license.
  Contributions need the [Contributor License Agreement](.github/CLA.md).
- README (Turkish and English) cut to what a new user needs; client setup and
  troubleshooting moved to `docs/clients.md`. Community files (contributing, security,
  code of conduct, support) live in `.github/`.
- **One event, one finding.** A radio failsafe used to appear as ERR FAILSAFE_RADIO, ERR RADIO,
  a "radio failsafe" mode change and the RC-loss finding, each on its own line. ERR, failsafe
  mode-change and firmware echoes now join the finding that measured the event (RC, battery,
  GPS, EKF, vibration, thrust loss) when they start within 5 s of it. The merged finding keeps
  the higher severity and lists the echoes in `Finding.related`. Echoes with nothing to join
  (a crash recorded three ways) collapse into the first. On the real-crash benchmark: WARN
  findings 262 -> 178, CRITICAL 199 -> 169, false criticals 113 -> 101, top-1 10 -> 11,
  top-3 21 -> 22.
- `compass`: field-strength peak-to-peak spread no longer raises a warning on its own (it is
  kept as evidence). One glitched sample sets it; on 100 forum logs it fired on 36 % of compass
  instances, none of them a compass fault among the labelled flights. The coefficient of
  variation still grades the field. Real-crash benchmark: top-1 8 -> 9, top-3 20 -> 21.
- **Parsing is ~20x faster and uses ~4x less memory.** Messages are decoded into numpy
  columns straight from pymavlink's own index instead of one Python object per record (a
  20-minute log with 400 Hz IMU: 26 s / 1.6 GB -> 1.2 s / 0.4 GB). The decoder is checked
  field-for-field against pymavlink and falls back to it for unusual layouts. Raw sensor
  dumps no check reads (`ISBH/ISBD/ACC/GYR`) are not loaded.
- `analyze_log` lists each finding once (in `findings`); `results[]` now carries
  `finding_count` instead of a second copy, roughly halving the payload sent to the LLM.
- The server keeps at most two parsed logs in memory (LRU) instead of every log ever opened.
- A half-written final record (what unplugging the battery after landing leaves) is dropped
  without flagging the log as truncated.

## [0.1.3] — 2026-10-17

### Fixed
- Pinned `mcp` to `>=1.27,<2`. mcp 2.0 (July 2026) removed `mcp.server.fastmcp`, so fresh
  installs (`uvx ardupilot-mcp`, `pip install ardupilot-mcp`) crashed on startup with
  `ModuleNotFoundError`.

### Added
- `.oss-scanner/Dockerfile` and `.oss-scanner/threat_model.md` for Anthropic's OSS Scanner.
- A security contact email in `SECURITY.md`.

## [0.1.2] — 2026-06-14

### Added
- One-click "Add to X" install buttons (Cursor, VS Code, VS Code Insiders, LM Studio) and
  per-client setup snippets for Claude Code, Claude Desktop, Cursor, VS Code, Antigravity
  (IDE + CLI), Windsurf, Cline, Continue, Zed, Goose and LM Studio in both READMEs, plus an
  example-scenarios section. All launch via `uvx ardupilot-mcp`.
- `server.json` — Model Context Protocol registry manifest (PyPI package, stdio transport).
- Claude Code plugin: `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`, a
  root `.mcp.json`, and a `/diagnose` command that drives a full log diagnosis with the tools.
- Beginner onboarding in both READMEs: a plain-language opener (what it is, and that it
  plugs into an AI client), a 5-minute Quick start with one client, a "where to get a `.bin`
  log" section, a "try it with no AI app" path (clone + `examples/`), a sample diagnosis
  output, and a Troubleshooting section. `uv`/`uvx` is now explained and linked, and the
  pip-vs-uvx config choice is made explicit.
- A "why this" section comparing the tool, honestly, to Mission Planner Auto Analysis and
  the UAV Log Viewer — what each does, and when to use the others.

### Changed
- README reordered so install/usage comes before architecture/philosophy. Documentation
  only — no code or check behaviour changes.

## [0.1.1] — 2026-06-14

### Changed
- README is now Turkish (primary, `README.md`) with a plain link to the English
  version (`README.en.md`); removed audience/positioning meta-text from the README
  and package/repo descriptions. Documentation only — no code changes.

## [0.1.0] — 2026-06-14

First release: an offline, read-only MCP server that diagnoses ArduPilot DataFlash
`.bin` flight logs with a deterministic check engine; the LLM explains the grounded
findings.

### Added
- **Parser** (`pymavlink` DFReader) → pure `FlightLog` domain model; defensive against
  truncated/corrupt logs; flight-relative timestamps robust to corrupt outliers.
- **16 diagnostic checks** across two families:
  - Flight dynamics: events/errors, EKF health, vibration, power (BAT/CURR), GPS,
    compass, attitude tracking, motor balance, RC-link loss, timing.
  - Configuration & setup: risky parameters, parameter audit (contradictory/disabled/
    implausible values), calibration, configured-but-silent sensors, firmware pre-arm
    messages.
- **Vehicle awareness** (copter/heli/plane/rover) — checks gate to the vehicles they
  apply to.
- **Advisory tuning** — harmonic notch (gyro FFT), PID, autotune.
- **Documentation grounding** — every finding links authoritative ArduPilot docs;
  reports surface version-specific parameter definitions (`apm.pdef.xml`) for 4.x.
- **Physical profile** (`vehicle_profile`) — frame, motor count, battery cells, hover
  throttle → power margin and thrust-to-weight.
- **9 read-only MCP tools**: `analyze_log`, `log_summary`, `vehicle_profile`,
  `list_events`, `query_timeseries`, `get_params`, `load_param_file`, `recommend_tuning`,
  `list_checks`.
- **Parameter completeness** signals + `.param`/`.params` file ingestion.
- `examples/analyze.py` CLI and an MCP stdio smoke test.
- [`docs/SOURCES.md`](docs/SOURCES.md): every threshold/enum/fact audited against
  authoritative sources.

[Unreleased]: https://github.com/furkanisikay/ardupilot-mcp/compare/v1.0.0...main
[1.0.0]: https://pypi.org/project/ardupilot-mcp/1.0.0/
[0.1.3]: https://pypi.org/project/ardupilot-mcp/0.1.3/
[0.1.2]: https://pypi.org/project/ardupilot-mcp/0.1.2/
[0.1.1]: https://pypi.org/project/ardupilot-mcp/0.1.1/
[0.1.0]: https://pypi.org/project/ardupilot-mcp/0.1.0/
