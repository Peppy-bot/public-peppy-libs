//! The pieces of a simulated sensor's relay: the sensor that its link to the
//! simulation names ([`SimulatedSensor`]), read with
//! [`linked_sensor!`](crate::linked_sensor); and for a camera, the route its
//! calls take to the simulation's camera response model ([`ControlRoute`]),
//! why a call has no answer, the bounds and messages of the relay, and the
//! macros that map them onto the generated members a relay names
//! ([`relayed_failure!`](crate::relayed_failure) and
//! [`spawn_forwarding_control!`](crate::spawn_forwarding_control)). The relay
//! holds a relayed value's frame to the camera's with
//! [`check_relayed_frame`](crate::sensor_mounts::check_relayed_frame).

use std::fmt::Display;
use std::future::Future;
use std::time::Duration;

use control_core::latched_log::LatchedLog;
use control_core::sync::wait_for;

/// A sensor that a simulation offers at a named endpoint, as a relay's link
/// names it: `alpha.wrist_left` is the sensor `wrist_left` of the robot
/// `alpha`, and `wrist_left` that of a robot outside any copy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulatedSensor {
    /// The robot that carries the sensor, by the name it stands under; `None`
    /// for a robot outside any copy.
    pub robot: Option<String>,
    /// The sensor's name on its robot.
    pub name: String,
}

/// The [`SimulatedSensor`](crate::relay::SimulatedSensor) that `$link` names,
/// the producer a relay's simulation link is bound to; a link to an endpoint
/// with no name of its own is refused with how to write one of `$class`, a
/// [`SensorClass`](crate::sensor_mounts::SensorClass).
#[macro_export]
macro_rules! linked_sensor {
    ($class:expr, $link:expr) => {{
        let link = $link;
        match link
            .endpoint
            .as_ref()
            .and_then(|endpoint| endpoint.member())
        {
            Some(member) => Ok($crate::relay::SimulatedSensor {
                robot: member.copy().map(::std::string::ToString::to_string),
                name: member.part().to_string(),
            }),
            None => Err(format!(
                "the simulation link {target:?} names no {noun}: write it as \
                 <simulation>/<slot>/<{noun}>",
                target = link.link_target(),
                noun = $class.noun,
            )),
        }
    }};
}

/// Bounds every call forwarded to the simulation's camera response model. A
/// control is one round trip through the simulation's device model, so an
/// answer later than this means the model is gone, and the caller gets an
/// error reply of the kind `timeout`.
pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(5);

/// The message of the error reply every forwarded call (a control, the
/// profile, the reset) gets while the control slot is vacant: the launch
/// linked the relay to a simulation without a camera response model, so
/// there is nothing behind the controls to adjust, describe or reset.
pub const NO_RESPONSE_MODEL_MESSAGE: &str =
    "no camera response model is linked: nothing to adjust, describe or reset";

/// The message of the error reply a geometry service gives until the
/// simulation's first geometry arrives. The relay has no camera model of its
/// own: every pinhole model it answers is one the simulation sent.
pub const NO_GEOMETRY_MESSAGE: &str = "no camera geometry received from the simulation yet";

/// How a forwarded call failed on its way to the model or back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportFailure {
    /// The model gave no answer within [`CONTROL_TIMEOUT`].
    TimedOut,
    /// No model answers on the control slot.
    Unreachable,
    /// The call failed in another way, such as a request or an answer that
    /// does not encode or decode.
    Broken,
}

/// Why a forwarded call has no answer of the simulation's camera response
/// model. Each cause gives the caller an error reply of its own kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unanswered {
    /// The model gave an error reply. Its kind, by its wire name, and its
    /// message pass on as they came.
    Refused { kind: &'static str, message: String },
    /// No model is linked: the control slot is vacant.
    NoModel,
    /// The call failed on its way to the model or back.
    Transport {
        failure: TransportFailure,
        message: String,
    },
}

impl Unanswered {
    /// A call that failed in transport with `error`, as `failure` classes it.
    pub fn of_transport(failure: TransportFailure, error: impl Display) -> Self {
        Self::Transport {
            failure,
            message: format!(
                "forwarding to the simulation's camera response model failed: {error}"
            ),
        }
    }

    /// Whether the call failed on its way to the model or back. An error
    /// reply is an answer of the model, and a vacant slot is fixed for the
    /// life of the node.
    pub fn in_transport(&self) -> bool {
        matches!(self, Self::Transport { .. })
    }
}

/// The route from a relay's exposed controls to the simulation's camera
/// response model, shared by the task of every forwarded control. `R` is what
/// the relay polls the model with, its node runner.
pub struct ControlRoute<R> {
    runner: R,
    /// The camera every forwarded request names, and its robot.
    camera: SimulatedSensor,
    /// The run of forwarded calls failing in transport. The first failure of
    /// the run is logged and the rest are suppressed until a call reaches the
    /// model, so a caller retrying against a simulation that is gone leaves
    /// one line for the whole run.
    transport_failures: LatchedLog,
}

impl<R> ControlRoute<R> {
    pub fn new(runner: R, camera: SimulatedSensor) -> Self {
        Self {
            runner,
            camera,
            transport_failures: LatchedLog::warn("forwarding to the camera response model"),
        }
    }

    pub fn runner(&self) -> &R {
        &self.runner
    }

    /// Forwards one call. `bound` is the control slot's producer, `call`
    /// polls the response model for this relay's camera on it, and the
    /// model's answer relays verbatim. `unanswered_of` reads why a poll
    /// failed in its error. Every way the call gets no answer is an `Err`
    /// that says why: the vacant slot first, fixed for the life of the node;
    /// then the model's error reply or the transport. Whether the simulation
    /// offers the camera now is no condition here: a camera of a robot that
    /// left gets the model's own error reply, relayed like any other. Legal
    /// only on a multi-thread runtime, as [`wait_for`] is.
    pub fn forward<P, T, E, Fut>(
        &self,
        bound: Option<&P>,
        call: impl FnOnce(SimulatedSensor, P) -> Fut,
        unanswered_of: impl FnOnce(&E) -> Unanswered,
    ) -> Result<T, Unanswered>
    where
        P: Clone,
        E: Display,
        Fut: Future<Output = Result<T, E>>,
    {
        let target = bound.ok_or(Unanswered::NoModel)?;
        let error = match wait_for(call(self.camera.clone(), target.clone())) {
            Ok(answer) => {
                self.transport_failures.success();
                return Ok(answer);
            }
            Err(error) => error,
        };
        let unanswered = unanswered_of(&error);
        if unanswered.in_transport() {
            self.transport_failures.failure(error);
        } else {
            self.transport_failures.success();
        }
        Err(unanswered)
    }
}

/// The error reply of the exposed member `$service`, a generated service
/// module, for a forwarded call that has no answer, `$unanswered`, an
/// [`Unanswered`]. An error reply of the model passes on with its kind and
/// its message: the members of sim_camera_control and the members a relay
/// exposes declare the kinds of peppy alone, so a kind of the one is a kind
/// of the other. A vacant control slot gives `rejected` with
/// [`NO_RESPONSE_MODEL_MESSAGE`], as a model gives for a control it does not
/// model; a model that does not answer in time gives `timeout`; a model that
/// is not there gives `resource_unavailable`; any other failure gives
/// `attempt_failed`.
#[macro_export]
macro_rules! relayed_failure {
    ($service:ident, $unanswered:expr) => {
        match $unanswered {
            $crate::relay::Unanswered::Refused { kind, message } => match $service::FailureKind::parse(kind) {
                Some(kind) => $service::Failure::new(kind, message),
                None => $service::Failure::new(
                    $service::FailureKind::AttemptFailed,
                    format!(
                        "the simulation's camera response model gave the failure kind `{kind}`, which {} does not declare: {message}",
                        stringify!($service)
                    ),
                ),
            },
            $crate::relay::Unanswered::NoModel => $service::Failure::new(
                $service::FailureKind::Rejected,
                $crate::relay::NO_RESPONSE_MODEL_MESSAGE,
            ),
            $crate::relay::Unanswered::Transport {
                failure: $crate::relay::TransportFailure::TimedOut,
                message,
            } => $service::Failure::new($service::FailureKind::Timeout, message),
            $crate::relay::Unanswered::Transport {
                failure: $crate::relay::TransportFailure::Unreachable,
                message,
            } => $service::Failure::new($service::FailureKind::ResourceUnavailable, message),
            $crate::relay::Unanswered::Transport {
                failure: $crate::relay::TransportFailure::Broken,
                message,
            } => $service::Failure::new($service::FailureKind::AttemptFailed, message),
        }
    };
}

/// One camera control of a relay forwarded to its response-model twin: the
/// exposed member `$service`'s request fields `$field` go through to the
/// sim_camera_control member `$control` under the names of the camera and its
/// robot, and the model's response relays verbatim, as does the kind and the
/// message of its error reply. A call that gets no answer of the model gets
/// the error reply [`relayed_failure!`](crate::relayed_failure) names.
/// `$reading` names the one field of the response: a temperature for white
/// balance, a value for the other controls, the profile JSON for
/// get_camera_profile; reset_camera answers none. Each call waits
/// [`CONTROL_TIMEOUT`](crate::relay::CONTROL_TIMEOUT) at most.
///
/// `$route` is the relay's `Arc` of its
/// [`ControlRoute`](crate::relay::ControlRoute), and `$serve` the relay's
/// macro that serves a member: `$serve!(runner, $service, respond)`, where
/// `respond` maps each request to its response or its failure. The generated
/// modules and `peppygen::Error` are the relay's own.
#[macro_export]
macro_rules! spawn_forwarding_control {
    (
        $serve:ident,
        $route:expr,
        $service:ident => $control:ident,
        [$($field:ident),*] $(, $reading:ident)? $(,)?
    ) => {{
        let route: ::std::sync::Arc<$crate::relay::ControlRoute<_>> = $route.clone();
        let runner = route.runner().clone();
        $serve!(runner, $service, move |_request: $service::Request| {
            $(let $field = _request.data.$field;)*
            let route = &route;
            route
                .forward(
                    $control::bound_producer(route.runner()),
                    |camera, target| async move {
                        let request =
                            $control::Request::new(camera.robot, camera.name $(, $field)*);
                        $control::poll(
                            route.runner(),
                            &target,
                            $crate::relay::CONTROL_TIMEOUT,
                            request,
                        )
                        .await
                        $(.map(|response| response.data.$reading))?
                    },
                    |error: &peppygen::Error| match $control::Failure::of(error) {
                        Some(failure) => $crate::relay::Unanswered::Refused {
                            kind: failure.kind.as_str(),
                            message: failure.message,
                        },
                        None => $crate::relay::Unanswered::of_transport(
                            match error {
                                peppygen::Error::ServiceTimeout { .. } => {
                                    $crate::relay::TransportFailure::TimedOut
                                }
                                peppygen::Error::ServiceUnreachable { .. } => {
                                    $crate::relay::TransportFailure::Unreachable
                                }
                                _ => $crate::relay::TransportFailure::Broken,
                            },
                            error,
                        ),
                    },
                )
                $(.map(|$reading| $service::Response::new($reading)))?
                .map_err(|unanswered| $crate::relayed_failure!($service, unanswered))
        })
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A generated service module, as `relayed_failure!` reads one: the
    /// failure kinds of peppy, by their wire names.
    mod set_gain {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum FailureKind {
            Rejected,
            Timeout,
            ResourceUnavailable,
            AttemptFailed,
        }

        impl FailureKind {
            pub fn parse(name: &str) -> Option<Self> {
                match name {
                    "rejected" => Some(Self::Rejected),
                    "timeout" => Some(Self::Timeout),
                    "resource_unavailable" => Some(Self::ResourceUnavailable),
                    "attempt_failed" => Some(Self::AttemptFailed),
                    _ => None,
                }
            }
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
    fn an_error_reply_of_the_model_passes_on_with_its_kind_and_its_message() {
        let refused = Unanswered::Refused {
            kind: "timeout",
            message: "gain 9000 is above 255".to_owned(),
        };
        assert_eq!(
            crate::relayed_failure!(set_gain, refused),
            set_gain::Failure::new(set_gain::FailureKind::Timeout, "gain 9000 is above 255")
        );
    }

    #[test]
    fn a_kind_the_member_does_not_declare_is_a_failed_attempt_that_names_it() {
        let refused = Unanswered::Refused {
            kind: "out_of_paper",
            message: "the printer is empty".to_owned(),
        };
        assert_eq!(
            crate::relayed_failure!(set_gain, refused),
            set_gain::Failure::new(
                set_gain::FailureKind::AttemptFailed,
                "the simulation's camera response model gave the failure kind `out_of_paper`, which set_gain does not declare: the printer is empty"
            )
        );
    }

    #[test]
    fn a_vacant_control_slot_is_rejected_with_its_message() {
        assert_eq!(
            crate::relayed_failure!(set_gain, Unanswered::NoModel),
            set_gain::Failure::new(set_gain::FailureKind::Rejected, NO_RESPONSE_MODEL_MESSAGE)
        );
    }

    #[test]
    fn a_call_that_fails_in_transport_gives_the_kind_of_its_cause() {
        for (failure, kind) in [
            (TransportFailure::TimedOut, set_gain::FailureKind::Timeout),
            (
                TransportFailure::Unreachable,
                set_gain::FailureKind::ResourceUnavailable,
            ),
            (
                TransportFailure::Broken,
                set_gain::FailureKind::AttemptFailed,
            ),
        ] {
            assert_eq!(
                crate::relayed_failure!(set_gain, Unanswered::of_transport(failure, "no answer")),
                set_gain::Failure::new(
                    kind,
                    "forwarding to the simulation's camera response model failed: no answer"
                ),
                "{failure:?}"
            );
        }
    }

    #[test]
    fn a_transport_failure_names_the_model_and_the_error() {
        let unanswered = Unanswered::of_transport(TransportFailure::TimedOut, "timed out");
        assert_eq!(
            unanswered,
            Unanswered::Transport {
                failure: TransportFailure::TimedOut,
                message: "forwarding to the simulation's camera response model failed: timed out"
                    .to_owned(),
            }
        );
        assert!(unanswered.in_transport());
    }

    #[test]
    fn only_a_transport_failure_is_in_transport() {
        let refused = Unanswered::Refused {
            kind: "rejected",
            message: "gain 9000 is above 255".to_owned(),
        };
        for fixed in [refused, Unanswered::NoModel] {
            assert!(!fixed.in_transport(), "{fixed:?}");
        }
    }
}
