# SPDX-License-Identifier: AGPL-3.0-only
from __future__ import annotations

from ardupilot_mcp.setup_lines import setup_lines
from tests.helpers import build_series, make_flight_log

COMPASS = {"COMPASS_DEV_ID": 11.0, "COMPASS_EXTERNAL": 1.0, "COMPASS_USE": 1.0}


def lines(messages=None, kind="copter", impact_s=None, **params) -> str:
    return "\n".join(setup_lines(make_flight_log(messages, params=params, vehicle_kind=kind), impact_s))


def test_the_height_source_is_named_on_old_and_new_firmware():
    # 38145_0: the height swung because EK2_ALT_SOURCE was the rangefinder; the numbers mean something else from 4.1 on.
    assert "height from rangefinder (EK2_ALT_SOURCE 1)" in lines(AHRS_EKF_TYPE=2.0, EK2_ALT_SOURCE=1.0)
    assert "height from barometer (EK3_SRC1_POSZ 1)" in lines(AHRS_EKF_TYPE=3.0, EK3_SRC1_POSZ=1.0)
    assert "height" not in lines(AHRS_EKF_TYPE=0.0, EK2_ALT_SOURCE=1.0)  # it flies on DCM


def test_the_heading_source_stands_beside_the_compasses():
    # 127737_1: GPS heading was wanted, EK3_MAG_CAL 3 left the EKF waiting for the compass that was off.
    off = COMPASS | {"COMPASS_USE": 0.0}
    said = "heading set to come from the compass, but COMPASS_USE is 0 (EK3_MAG_CAL 3). Compasses: 1 external switched off (COMPASS_USE 0)."
    assert said in lines(AHRS_EKF_TYPE=3.0, EK3_MAG_CAL=3.0, **off)
    assert "heading from GPS or another external yaw sensor" in lines(AHRS_EKF_TYPE=3.0, EK3_MAG_CAL=5.0)
    assert lines(**off).startswith("Compasses: 1 external switched off")
    # 117116_0: the firmware zeroes COMPASS_DEV_ID of a compass that it does not detect.
    none = {"COMPASS_DEV_ID": 0.0, "COMPASS_USE": 1.0, "AHRS_EKF_TYPE": 3.0, "EK3_SRC1_YAW": 1.0}
    assert "but none was found when the autopilot started" in lines(**none)
    assert "heading from compass" in lines({"MAG": [{"TimeUS": 0, "MagX": 1}]}, **none)


def test_compasses_go_by_priority():
    # COMPASS_USE2 belongs to the second in priority, which here sits in the first slot.
    two = COMPASS | {"COMPASS_DEV_ID2": 22.0, "COMPASS_EXTERN2": 0.0, "COMPASS_USE2": 0.0}
    assert "1 external; 2 internal switched off (COMPASS_USE2 0)" in lines(**two)
    assert "1 internal; 2 external switched off" in lines(**two, COMPASS_PRIO1_ID=22.0, COMPASS_PRIO2_ID=11.0)


def test_unusual_flight_settings_are_shown_and_output_assignments_counted():
    said = lines(LOIT_ANG_MAX=8.0, SERVO6_FUNCTION=62.0)
    assert "LOIT_ANG_MAX 8 (most 0); 1 output, switch or port settings in vehicle_profile" in said
    assert "SERVO6" not in said


def test_the_gains_are_shown():
    said = lines(ATC_ANG_PIT_P=18.0, ATC_RAT_PIT_P=0.082, ATC_RAT_PIT_I=0.082, WPNAV_SPEED=1400.0)
    assert "WPNAV_SPEED 1400, ATC_ANG_PIT_P 18, ATC_RAT_PIT P/I/D 0.082/0.082/0" in said


def flight(amps, motor=1500.0, **more):
    arm = [{"TimeUS": 0, "Id": 10}]
    return {
        "EV": arm,
        "BAT": build_series(0.0, 10.0, Curr=amps, Volt=[22.0] * len(amps)),
        "RCOU": build_series(0.0, 10.0, C1=[motor] * len(amps), C2=[1500.0] * len(amps)),
        **more,
    }


def test_the_feed_forward_of_a_plane_is_a_gain_even_with_no_p():
    said = lines(kind="plane", RLL_RATE_P=0.0, RLL_RATE_FF=1.93)  # 144100_0
    assert "RLL_RATE P/I/D 0/0/0 FF 1.93" in said
    assert "all switched off (MAG_ENABLE 0)" in lines(MAG_ENABLE=0.0, **COMPASS)


def test_the_moment_that_stands_out_is_told_with_its_time():
    # 110507_0: a current spike of 150 A in a flight on 57 A.
    amps = [57.0] * 100
    amps[60] = 150.0
    said = lines(flight(amps))
    assert "current 150 A at 6.0 s (57)" in said
    assert "at its maximum" not in said
    assert "150" not in lines(flight(amps), impact_s=5.0)  # what a crash did to the wreck stands out always
    assert "current" not in lines(flight([0.01] * 100))  # no current sensor


def test_a_motor_at_its_maximum_is_told_with_its_longest_time():
    motors = {"SERVO1_FUNCTION": 33.0, "SERVO2_FUNCTION": 34.0}
    said = lines(flight([20.0] * 100, motor=1950.0), **motors)
    assert "a motor at its maximum 100% of the time, longest 10.0 s from 0.0 s" in said
    assert "at its maximum" not in lines(flight([20.0] * 100, motor=1800.0), **motors)
    touched = flight([20.0] * 100)
    for rec in touched["RCOU"][50:55]:  # half a second
        rec["C1"] = 1950.0
    assert "at its maximum" not in lines(touched, **motors)


def test_the_time_between_two_flights_is_no_time_at_the_maximum():
    messages = flight([20.0] * 1000)
    messages["EV"] = [{"TimeUS": int(s * 1e6), "Id": i} for s, i in ((0, 10), (20, 11), (80, 10))]
    for rec in messages["RCOU"]:
        rec["C1"] = 1950.0 if 18.0 <= rec["TimeUS"] / 1e6 <= 82.0 else 1500.0
    said = lines(messages, SERVO1_FUNCTION=33.0, SERVO2_FUNCTION=34.0)
    assert "longest 4." in said  # 2 s before the disarm and 2 s after the next arming


def test_a_plane_far_from_its_trim():
    # 63860_0: the elevator was held 228 us from its trim.
    def said(pwm):
        messages = {
            "EV": [{"TimeUS": 0, "Id": 10}],
            "RCOU": build_series(0.0, 10.0, C2=[pwm] * 100),
        }
        return lines(messages, kind="plane", SERVO2_FUNCTION=19.0, SERVO2_TRIM=1500.0)

    assert "elevator output +228 us from its trim" in said(1728.0)
    assert "elevator" not in said(1560.0)
