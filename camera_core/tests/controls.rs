//! The write of a control and its answer, over a camera's device played in
//! memory.

use camera_core::controls::{
    AutoManualControl, AutoManualSetting, ControlFailure, VALUE_UNAVAILABLE, set_level,
};
use camera_core_testing::FakeDevice;

/// The controls of the played device.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Control {
    Gain,
    WhiteBalanceAuto,
    Temperature,
}
use Control::{Gain, Temperature, WhiteBalanceAuto};

/// White balance on a device whose temperature follows its auto mode.
const WHITE_BALANCE: AutoManualControl<Control> = AutoManualControl {
    switch: WhiteBalanceAuto,
    auto: 1,
    manual: 0,
    setpoint: Temperature,
    setpoint_follows_auto: true,
};

fn refused<T>() -> Result<T, ControlFailure> {
    Err(ControlFailure::rejected("the device refuses the write"))
}

#[test]
fn a_level_answers_the_value_the_device_rounds_it_to() {
    let mut device = FakeDevice::rounding_to(10);
    assert_eq!(set_level(&mut device, Gain, 123), Ok(120));
    assert_eq!(device.writes(), [(Gain, 123)]);
}

#[test]
fn a_level_the_driver_gives_no_reading_of_answers_minus_one() {
    let mut device = FakeDevice::rounding_to(10).without_readings();
    assert_eq!(set_level(&mut device, Gain, 123), Ok(VALUE_UNAVAILABLE));
    assert_eq!(device.writes(), [(Gain, 123)]);
}

#[test]
fn a_level_the_device_refuses_gives_the_failure_of_the_write() {
    let mut device = FakeDevice::rounding_to(10).refusing(Gain);
    assert_eq!(set_level(&mut device, Gain, 123), refused());
}

#[test]
fn manual_mode_switches_first_and_answers_the_setpoint_the_device_rounds_to() {
    let mut device = FakeDevice::rounding_to(100);
    let answer = WHITE_BALANCE.set(&mut device, AutoManualSetting::Manual(4630));
    assert_eq!(answer, Ok(4600));
    assert_eq!(
        device.writes(),
        [(WhiteBalanceAuto, 0), (Temperature, 4630)]
    );
}

#[test]
fn auto_mode_answers_the_value_the_device_runs_at() {
    let mut device = FakeDevice::rounding_to(1).holding(Temperature, 5200);
    let answer = WHITE_BALANCE.set(&mut device, AutoManualSetting::Auto);
    assert_eq!(answer, Ok(5200));
    assert_eq!(device.writes(), [(WhiteBalanceAuto, 1)]);
}

#[test]
fn auto_mode_answers_minus_one_where_the_setpoint_does_not_follow_it() {
    let control = AutoManualControl {
        setpoint_follows_auto: false,
        ..WHITE_BALANCE
    };
    let mut device = FakeDevice::rounding_to(1).holding(Temperature, 5200);
    let answer = control.set(&mut device, AutoManualSetting::Auto);
    assert_eq!(answer, Ok(VALUE_UNAVAILABLE));
    assert_eq!(device.writes(), [(WhiteBalanceAuto, 1)]);
}

#[test]
fn either_mode_answers_minus_one_when_the_driver_gives_no_reading() {
    for setting in [AutoManualSetting::Auto, AutoManualSetting::Manual(4600)] {
        let mut device = FakeDevice::rounding_to(1)
            .holding(Temperature, 5200)
            .without_readings();
        assert_eq!(
            WHITE_BALANCE.set(&mut device, setting),
            Ok(VALUE_UNAVAILABLE),
            "{setting:?}"
        );
    }
}

#[test]
fn a_refused_switch_leaves_the_setpoint_unwritten() {
    for setting in [AutoManualSetting::Auto, AutoManualSetting::Manual(4600)] {
        let mut device = FakeDevice::rounding_to(1).refusing(WhiteBalanceAuto);
        assert_eq!(WHITE_BALANCE.set(&mut device, setting), refused());
        assert_eq!(device.writes(), [], "{setting:?}");
    }
}
