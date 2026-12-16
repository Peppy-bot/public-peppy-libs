//! Camera controls: why a write gave no value, the setting a request asks of
//! a control with an auto and a manual mode, and the write of a control over a
//! camera's device with the reading its setter answers.

use std::io;

/// The value a control service answers when the control has no current value
/// to report, such as a control the driver runs in an automatic mode.
pub const VALUE_UNAVAILABLE: i32 = -1;

/// Why a control write gave no value: the failure kind of peppy that says
/// why, and the reason in words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlFailure {
    pub kind: ControlFailureKind,
    pub message: String,
}

/// The failure kinds of peppy that a control write gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlFailureKind {
    /// The device does not offer the control, or does not take the value.
    Rejected,
    /// The control does not take a write now: it is read-only, inactive in
    /// the current mode, or held by another application.
    PreconditionFailed,
    /// The device is gone.
    ResourceUnavailable,
    /// The write failed for another reason.
    AttemptFailed,
}

/// The error reply of `$service`, a generated service module, for a
/// [`ControlFailure`]: the generated failure kind of the same name, and the
/// message.
#[macro_export]
macro_rules! control_failure {
    ($service:ident, $failure:expr) => {{
        let $crate::controls::ControlFailure { kind, message } = $failure;
        let kind = match kind {
            $crate::controls::ControlFailureKind::Rejected => $service::FailureKind::Rejected,
            $crate::controls::ControlFailureKind::PreconditionFailed => {
                $service::FailureKind::PreconditionFailed
            }
            $crate::controls::ControlFailureKind::ResourceUnavailable => {
                $service::FailureKind::ResourceUnavailable
            }
            $crate::controls::ControlFailureKind::AttemptFailed => {
                $service::FailureKind::AttemptFailed
            }
        };
        $service::Failure::new(kind, message)
    }};
}

impl ControlFailureKind {
    /// The kind of a write the driver refused with `error`, by the errno
    /// that VIDIOC_S_EXT_CTRLS documents for it.
    fn of_refused_write(error: &io::Error) -> Self {
        match error.raw_os_error() {
            Some(libc::EINVAL | libc::ERANGE) => Self::Rejected,
            Some(libc::EACCES | libc::EBUSY) => Self::PreconditionFailed,
            Some(libc::ENODEV) => Self::ResourceUnavailable,
            _ => Self::AttemptFailed,
        }
    }
}

impl ControlFailure {
    /// A request the node does not take, such as an unknown mode.
    pub fn rejected(message: impl Into<String>) -> Self {
        Self {
            kind: ControlFailureKind::Rejected,
            message: message.into(),
        }
    }

    /// A write the driver refused with `error`, of the kind its errno names;
    /// `message` says which write and why.
    pub fn of_refused_write(error: &io::Error, message: String) -> Self {
        Self {
            kind: ControlFailureKind::of_refused_write(error),
            message,
        }
    }
}

/// The setting a request asks of a control that runs either on its own or at
/// a setpoint (exposure, white balance): its auto mode, or its manual mode at
/// the setpoint, in the unit of the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoManualSetting {
    Auto,
    Manual(i32),
}

impl AutoManualSetting {
    /// The setting of a request whose field `mode` spells `mode` and whose
    /// optional field `field` holds `setpoint`. The mode is exactly `"auto"`
    /// or `"manual"`, as the camera contracts spell it; manual mode requires
    /// the setpoint and auto mode takes none. Every camera node gives this
    /// one refusal, `rejected`, which names the field to change.
    pub fn of_request(
        mode: &str,
        setpoint: Option<i32>,
        field: &str,
    ) -> Result<Self, ControlFailure> {
        match (mode, setpoint) {
            ("auto", None) => Ok(Self::Auto),
            ("manual", Some(setpoint)) => Ok(Self::Manual(setpoint)),
            ("auto", Some(_)) => Err(ControlFailure::rejected(format!(
                "auto mode takes no `{field}`: leave it out"
            ))),
            ("manual", None) => Err(ControlFailure::rejected(format!(
                "manual mode requires `{field}`"
            ))),
            _ => Err(ControlFailure::rejected(format!(
                "`mode` must be \"auto\" or \"manual\", got {mode:?}"
            ))),
        }
    }
}

/// The device of a camera, as its driver writes and reads the controls.
pub trait ControlDevice {
    /// What names a control of the device, such as a V4L2 control id.
    type Control: Copy;

    /// Writes `value` to `control`, in the unit of the device.
    fn write(&mut self, control: Self::Control, value: i32) -> Result<(), ControlFailure>;

    /// The driver's reading of `control`, or none when it gives none.
    fn read(&self, control: Self::Control) -> Option<i32>;
}

/// Writes `value` to `control` of `device` and answers the value the device
/// holds after the write, which it can have clamped or rounded.
pub fn set_level<D: ControlDevice>(
    device: &mut D,
    control: D::Control,
    value: i32,
) -> Result<i32, ControlFailure> {
    device.write(control, value)?;
    Ok(answer_of(device, control))
}

/// What a setter answers for `control` of `device`: the driver's reading, or
/// [`VALUE_UNAVAILABLE`] when it gives none.
fn answer_of<D: ControlDevice>(device: &D, control: D::Control) -> i32 {
    device.read(control).unwrap_or(VALUE_UNAVAILABLE)
}

/// A control that runs on its own or at a setpoint, as a device holds it.
#[derive(Debug, Clone, Copy)]
pub struct AutoManualControl<C> {
    /// The control that switches between the modes.
    pub switch: C,
    /// The value of `switch` in auto mode.
    pub auto: i32,
    /// The value of `switch` in manual mode.
    pub manual: i32,
    /// The control that holds the setpoint.
    pub setpoint: C,
    /// Whether the reading of `setpoint` in auto mode is the value the
    /// device runs at. A setter answers [`VALUE_UNAVAILABLE`] in auto mode
    /// where it is not.
    pub setpoint_follows_auto: bool,
}

impl<C: Copy> AutoManualControl<C> {
    /// Puts the control of `device` to `setting`, its mode first, and answers
    /// the value the device runs at.
    pub fn set(
        &self,
        device: &mut impl ControlDevice<Control = C>,
        setting: AutoManualSetting,
    ) -> Result<i32, ControlFailure> {
        match setting {
            AutoManualSetting::Auto => {
                device.write(self.switch, self.auto)?;
                Ok(if self.setpoint_follows_auto {
                    answer_of(device, self.setpoint)
                } else {
                    VALUE_UNAVAILABLE
                })
            }
            AutoManualSetting::Manual(setpoint) => {
                device.write(self.switch, self.manual)?;
                set_level(device, self.setpoint, setpoint)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind_of_errno(errno: i32) -> ControlFailureKind {
        ControlFailureKind::of_refused_write(&io::Error::from_raw_os_error(errno))
    }

    #[test]
    fn a_control_or_a_value_the_device_does_not_take_is_rejected() {
        assert_eq!(kind_of_errno(libc::EINVAL), ControlFailureKind::Rejected);
        assert_eq!(kind_of_errno(libc::ERANGE), ControlFailureKind::Rejected);
    }

    #[test]
    fn a_control_that_takes_no_write_now_fails_a_precondition() {
        assert_eq!(
            kind_of_errno(libc::EACCES),
            ControlFailureKind::PreconditionFailed
        );
        assert_eq!(
            kind_of_errno(libc::EBUSY),
            ControlFailureKind::PreconditionFailed
        );
    }

    #[test]
    fn a_device_that_is_gone_is_unavailable() {
        assert_eq!(
            kind_of_errno(libc::ENODEV),
            ControlFailureKind::ResourceUnavailable
        );
    }

    #[test]
    fn any_other_refusal_of_the_driver_is_a_failed_attempt() {
        assert_eq!(kind_of_errno(libc::EIO), ControlFailureKind::AttemptFailed);
        let without_errno = io::Error::other("no errno");
        assert_eq!(
            ControlFailureKind::of_refused_write(&without_errno),
            ControlFailureKind::AttemptFailed
        );
    }

    #[test]
    fn a_refused_write_carries_the_message_it_is_given() {
        let failure = ControlFailure::of_refused_write(
            &io::Error::from_raw_os_error(libc::ERANGE),
            "set gain: out of range".to_string(),
        );
        assert_eq!(failure.kind, ControlFailureKind::Rejected);
        assert_eq!(failure.message, "set gain: out of range");
    }

    #[test]
    fn a_rejection_carries_its_message() {
        assert_eq!(
            ControlFailure::rejected("unknown mode"),
            ControlFailure {
                kind: ControlFailureKind::Rejected,
                message: "unknown mode".to_string(),
            }
        );
    }

    /// The refusals of a camera request's mode and setpoint, which
    /// camera_core_py's suite holds too.
    const REFUSALS: &str = include_str!("../tests/fixtures/auto_manual_refusals.tsv");

    #[test]
    fn a_request_is_refused_in_the_words_of_the_table() {
        let rows = REFUSALS.lines().filter(|line| !line.starts_with('#'));
        for row in rows.clone() {
            let [mode, setpoint, field, message] = row.split('\t').collect::<Vec<_>>()[..] else {
                panic!("a row gives a mode, a setpoint, a field and a message: {row}");
            };
            let setpoint = (!setpoint.is_empty()).then(|| setpoint.parse().unwrap());
            assert_eq!(
                AutoManualSetting::of_request(mode, setpoint, field),
                Err(ControlFailure::rejected(message)),
                "{row}"
            );
        }
        assert!(rows.count() > 0, "the table holds refusals");
    }

    #[test]
    fn auto_mode_without_a_setpoint_is_the_auto_setting() {
        assert_eq!(
            AutoManualSetting::of_request("auto", None, "value"),
            Ok(AutoManualSetting::Auto)
        );
    }

    #[test]
    fn manual_mode_takes_its_setpoint_zero_included() {
        for setpoint in [0, 4600, -3] {
            assert_eq!(
                AutoManualSetting::of_request("manual", Some(setpoint), "value"),
                Ok(AutoManualSetting::Manual(setpoint)),
                "{setpoint}"
            );
        }
    }

    /// A generated service module, as `control_failure!` reads one.
    mod set_gain {
        #[derive(Debug, PartialEq)]
        pub enum FailureKind {
            Rejected,
            PreconditionFailed,
            ResourceUnavailable,
            AttemptFailed,
        }

        #[derive(Debug, PartialEq)]
        pub struct Failure {
            pub kind: FailureKind,
            pub message: String,
        }

        impl Failure {
            pub fn new(kind: FailureKind, message: impl Into<String>) -> Self {
                Self {
                    kind,
                    message: message.into(),
                }
            }
        }
    }

    #[test]
    fn a_control_failure_becomes_the_service_failure_of_the_same_kind() {
        let cases = [
            (
                ControlFailureKind::Rejected,
                set_gain::FailureKind::Rejected,
            ),
            (
                ControlFailureKind::PreconditionFailed,
                set_gain::FailureKind::PreconditionFailed,
            ),
            (
                ControlFailureKind::ResourceUnavailable,
                set_gain::FailureKind::ResourceUnavailable,
            ),
            (
                ControlFailureKind::AttemptFailed,
                set_gain::FailureKind::AttemptFailed,
            ),
        ];
        for (kind, expected) in cases {
            let failure = ControlFailure {
                kind,
                message: "gain 9000 is above 255".to_owned(),
            };
            assert_eq!(
                crate::control_failure!(set_gain, failure),
                set_gain::Failure::new(expected, "gain 9000 is above 255")
            );
        }
    }
}
