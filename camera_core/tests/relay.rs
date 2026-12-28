//! `spawn_forwarding_control!` expanded over a relay played in memory: the
//! modules below are shaped as the generated members a relay names, and the
//! serving macro answers one request. `linked_sensor!` reads the played
//! producer of a relay's link.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use camera_core::relay::{
    CONTROL_TIMEOUT, ControlRoute, NO_RESPONSE_MODEL_MESSAGE, SimulatedSensor,
};
use camera_core::sensor_mounts::{CAMERA as CAMERA_CLASS, LIDAR_2D};
use camera_core::{linked_sensor, spawn_forwarding_control};
use control_core::sync::lock_ignoring_poison;
use control_core::test_support::{keep_the_log, logged_with};

/// The camera the played relay is linked to, and its robot.
const CAMERA: &str = "wrist_left";
const ROBOT: &str = "alpha";

/// The failure kinds of peppy that the played members declare, by their wire
/// names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    Rejected,
    Timeout,
    ResourceUnavailable,
    AttemptFailed,
}

impl FailureKind {
    const ALL: [Self; 4] = [
        Self::Rejected,
        Self::Timeout,
        Self::ResourceUnavailable,
        Self::AttemptFailed,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Self::Rejected => "rejected",
            Self::Timeout => "timeout",
            Self::ResourceUnavailable => "resource_unavailable",
            Self::AttemptFailed => "attempt_failed",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == name)
    }
}

/// The error reply of a played member.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    kind: FailureKind,
    message: String,
}

impl Failure {
    fn new(kind: FailureKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    fn of(error: &peppygen::Error) -> Option<Self> {
        match error {
            peppygen::Error::Refused(failure) => Some(failure.clone()),
            _ => None,
        }
    }
}

/// The generated crate of the played relay, by the one type the forwarding
/// names: the error of a poll.
mod peppygen {
    #[derive(Debug, Clone)]
    pub enum Error {
        /// The error reply of the polled member.
        Refused(super::Failure),
        ServiceTimeout {
            service_name: String,
        },
        ServiceUnreachable {
            service_name: String,
        },
        Deserialization(String),
    }
}

impl fmt::Display for peppygen::Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(failure) => f.write_str(&failure.message),
            Self::ServiceTimeout { service_name } => {
                write!(f, "{service_name} gave no answer in time")
            }
            Self::ServiceUnreachable { service_name } => {
                write!(f, "{service_name} has no node behind it")
            }
            Self::Deserialization(reason) => f.write_str(reason),
        }
    }
}

/// A request the model took: its member, the robot and the camera it names,
/// and its value.
type Asked = (&'static str, Option<String>, String, Option<i32>);

/// The response model as its control slot binds it.
#[derive(Clone)]
pub struct Model;

/// What the played relay polls the model with: the model its slot binds, the
/// answer the model gives, and what the model was asked.
pub struct Runner {
    model: Option<Model>,
    answer: Mutex<Result<i32, peppygen::Error>>,
    asked: Mutex<Vec<Asked>>,
}

impl Runner {
    fn new(model: Option<Model>, answer: Result<i32, peppygen::Error>) -> Arc<Self> {
        Arc::new(Self {
            model,
            answer: Mutex::new(answer),
            asked: Mutex::default(),
        })
    }

    fn answering(answer: Result<i32, peppygen::Error>) -> Arc<Self> {
        Self::new(Some(Model), answer)
    }

    fn answer(&self, asked: Asked) -> Result<i32, peppygen::Error> {
        lock_ignoring_poison(&self.asked).push(asked);
        lock_ignoring_poison(&self.answer).clone()
    }

    fn asked(&self) -> Vec<Asked> {
        lock_ignoring_poison(&self.asked).clone()
    }
}

/// An exposed member with one field and one reading.
mod set_gain {
    pub use super::{Failure, FailureKind};

    pub struct RequestData {
        pub value: i32,
    }

    pub struct Request {
        pub data: RequestData,
    }

    impl Request {
        /// The request the played relay is asked.
        pub fn played() -> Self {
            Self {
                data: RequestData { value: 9000 },
            }
        }
    }

    #[derive(Debug, PartialEq)]
    pub struct Response {
        pub current_value: i32,
    }

    impl Response {
        pub fn new(current_value: i32) -> Self {
            Self { current_value }
        }
    }
}

/// The twin of `set_gain` on the model.
mod set_camera_gain {
    pub use super::Failure;
    use super::{CONTROL_TIMEOUT, Duration, Model, Runner, peppygen};

    pub struct Request(Option<String>, String, i32);

    impl Request {
        pub fn new(robot: Option<String>, camera: String, value: i32) -> Self {
            Self(robot, camera, value)
        }
    }

    pub struct ResponseData {
        pub current_value: i32,
    }

    pub struct Response {
        pub data: ResponseData,
    }

    pub fn bound_producer(runner: &Runner) -> Option<&Model> {
        runner.model.as_ref()
    }

    pub async fn poll(
        runner: &Runner,
        _model: &Model,
        timeout: Duration,
        Request(robot, camera, value): Request,
    ) -> Result<Response, peppygen::Error> {
        assert_eq!(timeout, CONTROL_TIMEOUT);
        runner
            .answer(("set_camera_gain", robot, camera, Some(value)))
            .map(|current_value| Response {
                data: ResponseData { current_value },
            })
    }
}

/// An exposed member with no field and no reading.
mod reset_camera {
    pub use super::{Failure, FailureKind};

    pub struct Request;

    impl Request {
        pub fn played() -> Self {
            Self
        }
    }
}

/// The twin of `reset_camera` on the model.
mod control_reset_camera {
    pub use super::Failure;
    use super::{Duration, Model, Runner, peppygen};

    pub struct Request(Option<String>, String);

    impl Request {
        pub fn new(robot: Option<String>, camera: String) -> Self {
            Self(robot, camera)
        }
    }

    pub fn bound_producer(runner: &Runner) -> Option<&Model> {
        runner.model.as_ref()
    }

    pub async fn poll(
        runner: &Runner,
        _model: &Model,
        _timeout: Duration,
        Request(robot, camera): Request,
    ) -> Result<(), peppygen::Error> {
        runner
            .answer(("reset_camera", robot, camera, None))
            .map(drop)
    }
}

/// Serves one request of `$service`: what `$respond` gives it.
macro_rules! serve_once {
    ($runner:expr, $service:ident, $respond:expr) => {{
        let _runner: Arc<Runner> = $runner;
        let respond = $respond;
        respond($service::Request::played())
    }};
}

fn route(runner: &Arc<Runner>) -> Arc<ControlRoute<Arc<Runner>>> {
    let camera = SimulatedSensor {
        robot: Some(ROBOT.to_owned()),
        name: CAMERA.to_owned(),
    };
    Arc::new(ControlRoute::new(runner.clone(), camera))
}

/// What the relay answers a gain of 9000 over `route`.
fn forwarded_gain(route: &Arc<ControlRoute<Arc<Runner>>>) -> Result<set_gain::Response, Failure> {
    spawn_forwarding_control!(
        serve_once,
        route,
        set_gain => set_camera_gain,
        [value],
        current_value
    )
}

fn error_reply(kind: FailureKind) -> peppygen::Error {
    peppygen::Error::Refused(Failure::new(kind, "gain 9000 is above 255"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_control_goes_to_its_twin_under_the_camera_and_relays_the_models_answer() {
    let runner = Runner::answering(Ok(255));
    assert_eq!(
        forwarded_gain(&route(&runner)),
        Ok(set_gain::Response::new(255))
    );
    assert_eq!(
        runner.asked(),
        [(
            "set_camera_gain",
            Some(ROBOT.to_owned()),
            CAMERA.to_owned(),
            Some(9000)
        )]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_control_with_no_field_and_no_reading_forwards_too() {
    let runner = Runner::answering(Ok(0));
    let route = route(&runner);
    let answered: Result<(), Failure> = spawn_forwarding_control!(
        serve_once,
        route,
        reset_camera => control_reset_camera,
        []
    );
    assert_eq!(answered, Ok(()));
    assert_eq!(
        runner.asked(),
        [(
            "reset_camera",
            Some(ROBOT.to_owned()),
            CAMERA.to_owned(),
            None
        )]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_control_with_no_model_linked_is_rejected_and_asks_nothing() {
    let runner = Runner::new(None, Ok(0));
    assert_eq!(
        forwarded_gain(&route(&runner)),
        Err(Failure::new(
            FailureKind::Rejected,
            NO_RESPONSE_MODEL_MESSAGE
        ))
    );
    assert_eq!(runner.asked(), []);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_models_error_reply_relays_with_its_kind_and_its_message() {
    for kind in FailureKind::ALL {
        let runner = Runner::answering(Err(error_reply(kind)));
        assert_eq!(
            forwarded_gain(&route(&runner)),
            Err(Failure::new(kind, "gain 9000 is above 255"))
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_poll_that_fails_gives_the_kind_of_its_cause() {
    let service_name = "set_camera_gain".to_owned();
    for (error, kind) in [
        (
            peppygen::Error::ServiceTimeout {
                service_name: service_name.clone(),
            },
            FailureKind::Timeout,
        ),
        (
            peppygen::Error::ServiceUnreachable { service_name },
            FailureKind::ResourceUnavailable,
        ),
        (
            peppygen::Error::Deserialization("a response that does not decode".to_owned()),
            FailureKind::AttemptFailed,
        ),
    ] {
        let message =
            format!("forwarding to the simulation's camera response model failed: {error}");
        assert_eq!(
            forwarded_gain(&route(&Runner::answering(Err(error)))),
            Err(Failure::new(kind, message))
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_of_transport_failures_is_logged_once_until_the_model_answers() {
    keep_the_log("control_core", tracing::Level::WARN);
    let runner = Runner::answering(Ok(0));
    let route = route(&runner);
    let ask = |answer: Result<i32, peppygen::Error>| {
        *lock_ignoring_poison(&runner.answer) = answer;
        drop(forwarded_gain(&route));
    };
    let gone = || {
        Err(peppygen::Error::Deserialization(
            "the simulation left".to_owned(),
        ))
    };
    let logged = || logged_with(&["camera response model failing", "the simulation left"]).len();

    ask(gone());
    ask(gone());
    assert_eq!(logged(), 1, "a run logs its first failure");
    ask(Ok(12));
    ask(gone());
    assert_eq!(logged(), 2, "an answer ends the run");
    ask(Err(error_reply(FailureKind::Rejected)));
    ask(gone());
    assert_eq!(
        logged(),
        3,
        "an error reply is an answer, which ends the run"
    );
}

/// The producer of a link, shaped as peppy's: the endpoint a contract link
/// names, and the member of that endpoint when its slot offers several.
struct Producer {
    endpoint: Option<Endpoint>,
}

struct Endpoint {
    member: Option<Member>,
}

struct Member {
    copy: Option<&'static str>,
    part: &'static str,
}

impl Producer {
    fn of(member: Option<Member>) -> Self {
        Self {
            endpoint: Some(Endpoint { member }),
        }
    }

    fn link_target(&self) -> &'static str {
        "simulation_inst/cameras"
    }
}

impl Endpoint {
    fn member(&self) -> Option<&Member> {
        self.member.as_ref()
    }
}

impl Member {
    fn copy(&self) -> Option<&str> {
        self.copy
    }

    fn part(&self) -> &str {
        self.part
    }
}

#[test]
fn a_link_names_the_sensor_and_the_robot_of_a_copy() {
    for (copy, robot) in [(Some(ROBOT), Some(ROBOT.to_owned())), (None, None)] {
        let link = Producer::of(Some(Member { copy, part: CAMERA }));
        assert_eq!(
            linked_sensor!(CAMERA_CLASS, &link),
            Ok(SimulatedSensor {
                robot,
                name: CAMERA.to_owned(),
            })
        );
    }
}

#[test]
fn a_link_to_an_endpoint_with_no_name_is_refused_with_how_to_write_one() {
    assert_eq!(
        linked_sensor!(LIDAR_2D, &Producer::of(None)),
        Err(
            "the simulation link \"simulation_inst/cameras\" names no lidar: write it as \
             <simulation>/<slot>/<lidar>"
                .to_owned()
        )
    );
}
