//! The assertions over a relay played in memory: an exposed control,
//! `set_gain`, and its twin on the response model, `set_camera_gain`, shaped
//! as their generated modules are. Each poll is ready at once, so a test
//! runs its future to the end on the current thread.

use std::cell::RefCell;
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use camera_core_testing::{assert_forwards, assert_refuses};

const TIMEOUT: Duration = Duration::from_secs(1);
const CAMERA: &str = "wrist_left";
const ROBOT: Option<&str> = Some("alpha");
const VACANT_SLOT_MESSAGE: &str = "the vacant slot, as this test words it";

/// Why a call of the played relay or of its model failed.
#[derive(Debug, Clone, PartialEq)]
struct CallFailed(String);

/// The output of `future`, which is ready at its first poll.
fn run<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("a poll of the played relay is ready at once"),
    }
}

/// A request the model's twin captured.
#[derive(Debug, Clone)]
struct TwinRequest {
    robot: Option<String>,
    camera: String,
    value: i32,
}

/// An answer scripted on the model's twin.
#[derive(Debug, Clone)]
struct TwinResponse {
    current_value: i32,
}

impl TwinResponse {
    fn new(current_value: i32) -> Self {
        Self { current_value }
    }
}

/// The model's twin of `set_gain`: the answers scripted on it, and the
/// requests it captured.
#[derive(Default)]
struct Twin {
    answers: RefCell<Vec<TwinResponse>>,
    requests: RefCell<Vec<TwinRequest>>,
}

impl Twin {
    fn enqueue_response(&self, answer: TwinResponse) -> Result<(), CallFailed> {
        self.answers.borrow_mut().push(answer);
        Ok(())
    }

    fn captured(&self) -> Result<Vec<TwinRequest>, CallFailed> {
        Ok(self.requests.borrow().clone())
    }
}

/// The mock of the response model, one twin per control.
#[derive(Default)]
struct Model {
    set_camera_gain: Twin,
}

/// A relay as its harness reaches it: forwarding to `model` under `camera`
/// and `robot` and answering `answer_of` the request's value and the model's
/// answer, or, with no model, refusing with `refusal`.
struct Relay<'a> {
    model: Option<&'a Model>,
    camera: &'static str,
    robot: Option<&'static str>,
    answer_of: fn(i32, TwinResponse) -> i32,
    refusal: &'static str,
}

/// The answer of a relay that passes the model's on.
fn the_models_answer(_requested: i32, answer: TwinResponse) -> i32 {
    answer.current_value
}

impl Relay<'_> {
    fn set_gain(&self, value: i32) -> Result<set_gain::Response, set_gain::Error> {
        let Some(model) = self.model else {
            return Err(set_gain::Error(set_gain::Failure::new(
                set_gain::FailureKind::Rejected,
                self.refusal,
            )));
        };
        let twin = &model.set_camera_gain;
        twin.requests.borrow_mut().push(TwinRequest {
            robot: self.robot.map(str::to_owned),
            camera: self.camera.to_owned(),
            value,
        });
        let answer = twin.answers.borrow_mut().remove(0);
        Ok(set_gain::Response {
            current_value: (self.answer_of)(value, answer),
        })
    }
}

/// The exposed control, shaped as its generated module is.
mod set_gain {
    use super::{CallFailed, Relay};
    use std::time::Duration;

    pub struct RequestData {
        pub value: i32,
    }

    #[derive(Debug)]
    pub struct Response {
        pub current_value: i32,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum FailureKind {
        Rejected,
    }

    #[derive(Debug, Clone, PartialEq)]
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

        pub fn of(error: &Error) -> Option<Self> {
            Some(error.0.clone())
        }
    }

    /// The error of a poll: the relay's error reply.
    #[derive(Debug)]
    pub struct Error(pub Failure);

    impl From<Error> for CallFailed {
        fn from(error: Error) -> Self {
            CallFailed(error.0.message)
        }
    }

    pub async fn poll(
        relay: &Relay<'_>,
        request: &RequestData,
        _timeout: Duration,
    ) -> Result<Response, Error> {
        relay.set_gain(request.value)
    }
}

fn vacant_relay(refusal: &'static str) -> Relay<'static> {
    Relay {
        model: None,
        camera: CAMERA,
        robot: ROBOT,
        answer_of: the_models_answer,
        refusal,
    }
}

fn forwarding_relay<'a>(
    model: &'a Model,
    camera: &'static str,
    robot: Option<&'static str>,
) -> Relay<'a> {
    Relay {
        model: Some(model),
        camera,
        robot,
        answer_of: the_models_answer,
        refusal: VACANT_SLOT_MESSAGE,
    }
}

async fn refuses(relay: Relay<'_>) {
    assert_refuses!(
        harness: relay,
        timeout: TIMEOUT,
        message: VACANT_SLOT_MESSAGE,
        set_gain => set_gain::RequestData { value: 10 },
    );
}

async fn forwards(relay: Relay<'_>, model: &Model) -> Result<(), CallFailed> {
    assert_forwards!(
        harness: relay,
        model: model,
        robot: ROBOT,
        camera: CAMERA,
        timeout: TIMEOUT,
        set_gain => set_camera_gain {
            request: set_gain::RequestData { value: 12 },
            answer: TwinResponse::new(10),
            reading: current_value,
            expect: |request: &TwinRequest| assert_eq!(request.value, 12),
        },
    );
    Ok(())
}

#[test]
fn a_relay_without_a_model_that_refuses_with_the_vacant_slot_message_passes() {
    run(refuses(vacant_relay(VACANT_SLOT_MESSAGE)));
}

#[test]
#[should_panic(expected = "set_gain must give an error reply")]
fn a_relay_that_answers_without_a_model_fails() {
    let model = Model::default();
    model
        .set_camera_gain
        .enqueue_response(TwinResponse::new(10))
        .unwrap();
    run(refuses(forwarding_relay(&model, CAMERA, ROBOT)));
}

#[test]
#[should_panic(expected = "the printer is empty")]
fn a_relay_that_refuses_with_another_message_fails() {
    run(refuses(vacant_relay("the printer is empty")));
}

#[test]
fn a_relay_that_forwards_under_the_camera_and_its_robot_passes() {
    let model = Model::default();
    run(forwards(forwarding_relay(&model, CAMERA, ROBOT), &model)).unwrap();
}

#[test]
fn an_answer_held_in_a_variable_goes_to_the_model() {
    let model = Model::default();
    let relay = forwarding_relay(&model, CAMERA, ROBOT);
    let answer = TwinResponse::new(10);
    run(async {
        assert_forwards!(
            harness: relay,
            model: model,
            robot: ROBOT,
            camera: CAMERA,
            timeout: TIMEOUT,
            set_gain => set_camera_gain {
                request: set_gain::RequestData { value: 12 },
                answer: answer,
                reading: current_value,
                expect: |request: &TwinRequest| assert_eq!(request.value, 12),
            },
        );
        Ok::<(), CallFailed>(())
    })
    .unwrap();
}

#[test]
#[should_panic(expected = "set_gain relays the model's answer")]
fn a_relay_that_alters_the_models_answer_fails() {
    let model = Model::default();
    let altering = Relay {
        answer_of: |_requested, answer| answer.current_value + 1,
        ..forwarding_relay(&model, CAMERA, ROBOT)
    };
    run(forwards(altering, &model)).unwrap();
}

#[test]
#[should_panic(expected = "set_gain relays the model's answer")]
fn a_relay_that_echoes_the_request_fails() {
    let model = Model::default();
    let echoing = Relay {
        answer_of: |requested, _answer| requested,
        ..forwarding_relay(&model, CAMERA, ROBOT)
    };
    run(forwards(echoing, &model)).unwrap();
}

#[test]
#[should_panic(expected = "chest")]
fn a_relay_that_forwards_under_another_camera_fails() {
    let model = Model::default();
    run(forwards(forwarding_relay(&model, "chest", ROBOT), &model)).unwrap();
}

#[test]
#[should_panic(expected = "bravo")]
fn a_relay_that_forwards_under_another_robot_fails() {
    let model = Model::default();
    let relay = forwarding_relay(&model, CAMERA, Some("bravo"));
    run(forwards(relay, &model)).unwrap();
}

#[test]
#[should_panic(expected = "left: None")]
fn a_relay_that_names_no_robot_fails() {
    let model = Model::default();
    run(forwards(forwarding_relay(&model, CAMERA, None), &model)).unwrap();
}
