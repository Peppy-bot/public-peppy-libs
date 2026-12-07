//! What the tests of control_core, of the crates on it and of the robot nodes
//! share: how long a node's test rig waits in real time for what the node
//! answers, the wait within it, a wire time as nanoseconds of the rig's clock,
//! the text logged while a test runs ([`Logged`]), a runtime clock a test sets
//! ([`runtime_clock`]), one every thread of a test reads
//! ([`shared_runtime_clock`]) and one before its first tick ([`unticked`]);
//! the reason a node ends for once its simulation clock's ticks end
//! ([`clock_closed_reason`]); the stand-ins of a node's generated crate that
//! the tests of the macros a node expands share ([`generated`]); the launch
//! parameters the tests run a backbone with ([`parameters`]); and the answers
//! of the robot's initializer a node's test rig declares by
//! [`initializer_answers!`], or the robot's model alone by
//! [`get_identity_answer!`].

use std::cell::Cell;
use std::fmt::Display;
use std::future::Future;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use control_core::node_clock::{clock_closed, ns_from_wire};
use control_core::sync::lock_ignoring_poison;

pub mod generated;
pub mod parameters;

thread_local! {
    /// The runtime clock of a test (ns), which each test sets on its own thread.
    pub static RUNTIME_NS: Cell<i64> = const { Cell::new(0) };
}

/// The runtime clock of a test ([`RUNTIME_NS`]), a
/// [`RuntimeClock`](control_core::node_clock::RuntimeClock).
pub fn runtime_clock() -> Result<i64, String> {
    Ok(RUNTIME_NS.get())
}

/// The runtime clock every thread of a test reads (ns), at the reading the
/// test that holds it took it at ([`SharedRuntimeClock`]).
static SHARED_RUNTIME_NS: AtomicI64 = AtomicI64::new(0);

/// Who holds [`SHARED_RUNTIME_NS`]: one test at a time.
static SHARED_RUNTIME_HOLDER: Mutex<()> = Mutex::new(());

/// A test's hold on the runtime clock every thread of it reads
/// ([`shared_runtime_clock`]), for a test whose tasks run on several threads:
/// while the hold lives, the clock reads the reading the test took it at, and
/// another test that holds it waits for the hold to drop.
pub struct SharedRuntimeClock {
    _held: MutexGuard<'static, ()>,
}

impl SharedRuntimeClock {
    /// Hold the shared runtime clock, reading `now_ns`.
    pub fn hold(now_ns: i64) -> Self {
        let held = Self {
            _held: lock_ignoring_poison(&SHARED_RUNTIME_HOLDER),
        };
        SHARED_RUNTIME_NS.store(now_ns, Ordering::Relaxed);
        held
    }
}

/// The runtime clock every thread of a test reads, at the reading the test
/// that holds it took it at ([`SharedRuntimeClock`]), a
/// [`RuntimeClock`](control_core::node_clock::RuntimeClock).
pub fn shared_runtime_clock() -> Result<i64, String> {
    Ok(SHARED_RUNTIME_NS.load(Ordering::Relaxed))
}

/// A runtime clock before its domain's first tick, which gives no time.
pub fn unticked() -> Result<i64, String> {
    Err("clock not ready: no tick yet".to_owned())
}

/// The reason a node ends for at the end of its simulation clock's ticks ([`clock_closed`]),
/// `waiting` naming what of the node waits on the clock: a node's `WAITS_ON_THE_CLOCK`.
pub fn clock_closed_reason(waiting: &'static str) -> String {
    let fault = Fault::default();
    clock_closed(&fault, waiting, || ());
    fault
        .take()
        .expect("the end of the ticks raises the fault")
        .to_string()
}

/// How long a rig waits in real time for what the node answers: a bound on a
/// test that fails.
pub const ANSWER_BUDGET: Duration = Duration::from_secs(30);

/// `answer`, which `what` names, within [`ANSWER_BUDGET`] of real time.
///
/// # Panics
///
/// When `answer` is not ready within [`ANSWER_BUDGET`], naming `what`.
pub async fn within<T>(what: impl Display, answer: impl Future<Output = T>) -> T {
    tokio::time::timeout(ANSWER_BUDGET, answer)
        .await
        .unwrap_or_else(|_| panic!("the rig waited {ANSWER_BUDGET:?} for {what}"))
}

/// The nanoseconds of a millisecond, the unit the tests write the rig's
/// times in.
pub const NANOS_PER_MILLI: i64 = 1_000_000;

/// A wire time as nanoseconds of the rig's clock.
///
/// # Panics
///
/// On a time no stamp holds.
pub fn ns(time: SystemTime) -> i64 {
    ns_from_wire(time).expect("a time of the rig's clock")
}

/// The text logged on this thread while the capture's guard lives. Every
/// test that reaches a log site a capture counts runs under a capture: a site
/// first reached on a thread with no subscriber can cache itself as never
/// logged, and a counting test then reads no line.
#[derive(Clone, Default)]
pub struct Logged(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        lock_ignoring_poison(&self.0).extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Logged {
    /// The capture of what is logged on this thread until the guard drops.
    pub fn capture() -> (Self, tracing::subscriber::DefaultGuard) {
        let logged = Self::default();
        let writer = logged.clone();
        let guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_writer(move || writer.clone())
                .with_ansi(false)
                .finish(),
        );
        (logged, guard)
    }

    /// How many lines logged so far hold `text`.
    pub fn lines_holding(&self, text: &str) -> usize {
        String::from_utf8_lossy(&lock_ignoring_poison(&self.0))
            .lines()
            .filter(|line| line.contains(text))
            .count()
    }
}

/// Declares, in a node's test rig, the answer of the robot's initializer to the node's ask of
/// robot_identity's `get_identity`.
///
/// Input: none, as in `node_test_support::get_identity_answer!();`.
///
/// Emits `pub async fn name_model(identity: &robot_identity::Mock, model: &str) ->
/// peppygen::Result<()>`, which answers the node's ask with `model`, waiting [`ANSWER_BUDGET`] at
/// most for it.
///
/// Needs: the generated mock `mock::deps::robot_identity` with `get_identity`, a service whose
/// `next_request` gives the responder of the node's ask; the node's dependency `peppygen`, with
/// its `testing` feature, under that name, as the path `::peppygen` names it where the macro
/// expands.
#[macro_export]
macro_rules! get_identity_answer {
    () => {
        /// Answers the node's ask of robot_identity's `get_identity` as the initializer of a
        /// robot of `model` does.
        pub async fn name_model(
            identity: &::peppygen::mock::deps::robot_identity::Mock,
            model: &str,
        ) -> ::peppygen::Result<()> {
            use ::peppygen::mock::deps::robot_identity::get_identity::ResponseData;
            identity
                .get_identity
                .next_request($crate::ANSWER_BUDGET)
                .await?
                .respond(ResponseData {
                    robot: "robot".to_owned(),
                    model: model.to_owned(),
                    core_node: "core".to_owned(),
                })
                .await
        }
    };
}

/// Declares, in a node's test rig, every answer of the robot's initializer to the node: its
/// readiness on robot_init, and the robot's model and its description on robot_identity.
///
/// Input: none, as in `node_test_support::initializer_answers!();`.
///
/// Emits `pub fn answer_readiness(service: is_ready::Service, ready: Arc<AtomicBool>)`, which
/// answers each `is_ready` poll of the node with the value of `ready` at the poll, until the
/// mock's session closes or [`ANSWER_BUDGET`] passes with no poll; `name_model`, as
/// [`get_identity_answer!`] emits it; `pub async fn serve_description(identity:
/// &robot_identity::Mock, model: &str, digest: Option<&str>) -> peppygen::Result<()>`, which
/// answers the node's ask of `get_description` with the description of `model` as
/// robot_description bundles it, its digest `digest` when given and the bundled one otherwise,
/// waiting [`ANSWER_BUDGET`] at most for it; and `pub async fn identify_as(identity:
/// &robot_identity::Mock, model: &str) -> peppygen::Result<()>`, which answers both asks of
/// robot_identity as the initializer of a robot of `model` does: `name_model`, then
/// `serve_description` with the bundled digest.
///
/// Needs: the generated mocks `mock::deps::robot_init::is_ready`, and
/// `mock::deps::robot_identity` with `get_identity` and `get_description`, each a service whose
/// `next_request` gives the responder of the node's ask; the node's dependencies `peppygen`, with
/// its `testing` feature, and `robot_description` under those names, as the paths `::peppygen`
/// and `::robot_description` name them where the macro expands.
#[macro_export]
macro_rules! initializer_answers {
    () => {
        /// Answers each robot_init `is_ready` poll of the node with the value of `ready` at the
        /// poll, as the robot's initializer does, until the mock's session closes or
        /// node_test_support's `ANSWER_BUDGET` passes with no poll.
        pub fn answer_readiness(
            service: ::peppygen::mock::deps::robot_init::is_ready::Service,
            ready: ::std::sync::Arc<::std::sync::atomic::AtomicBool>,
        ) {
            use ::peppygen::mock::deps::robot_init::is_ready::ResponseData;
            $crate::__private::tokio::spawn(async move {
                while let Ok(responder) = service.next_request($crate::ANSWER_BUDGET).await {
                    let ready = ready.load(::std::sync::atomic::Ordering::SeqCst);
                    if responder.respond(ResponseData { ready }).await.is_err() {
                        break;
                    }
                }
            });
        }

        $crate::get_identity_answer!();

        /// Answers the node's ask of robot_identity's `get_description` with the description
        /// of `model` as robot_description bundles it, its digest `digest` when given and the
        /// bundled one otherwise.
        pub async fn serve_description(
            identity: &::peppygen::mock::deps::robot_identity::Mock,
            model: &str,
            digest: Option<&str>,
        ) -> ::peppygen::Result<()> {
            use ::peppygen::mock::deps::robot_identity::get_description::ResponseData;
            let bundled = ::robot_description::model(model).expect("a bundled model");
            identity
                .get_description
                .next_request($crate::ANSWER_BUDGET)
                .await?
                .respond(ResponseData {
                    urdf: bundled.urdf().to_owned(),
                    srdf: bundled.srdf().to_owned(),
                    meshes: Vec::new(),
                    digest: digest.unwrap_or(bundled.digest()).to_owned(),
                })
                .await
        }

        /// Answers the node's asks of robot_identity as the initializer of a robot of `model`
        /// does: the model, then its description as robot_description bundles it.
        pub async fn identify_as(
            identity: &::peppygen::mock::deps::robot_identity::Mock,
            model: &str,
        ) -> ::peppygen::Result<()> {
            name_model(identity, model).await?;
            serve_description(identity, model, None).await
        }
    };
}

/// The crates the macros' bodies name, reached through this crate from the
/// test rig that expands them.
#[doc(hidden)]
pub mod __private {
    pub use tokio;
}

#[cfg(test)]
mod tests {
    use std::time::UNIX_EPOCH;

    use super::*;
    use control_core::node_clock::wire_from_ns;

    /// The granularity of tokio's timer, which rounds each deadline up to it: an answer this
    /// far inside the budget is due on an earlier tick of the timer than the budget's end.
    const TIMER_GRANULARITY: Duration = Duration::from_millis(1);

    #[tokio::test(start_paused = true)]
    async fn an_answer_within_the_budget_is_given() {
        let answer = async {
            tokio::time::sleep(ANSWER_BUDGET - TIMER_GRANULARITY).await;
            7
        };
        assert_eq!(within("the answer", answer).await, 7);
    }

    #[tokio::test(start_paused = true)]
    #[should_panic(expected = "the rig waited 30s for the lift's result")]
    async fn an_answer_that_never_comes_fails_the_test_naming_it() {
        within("the lift's result", std::future::pending::<()>()).await;
    }

    #[test]
    fn the_reason_of_a_closed_clock_names_what_of_the_node_waits_on_it() {
        assert_eq!(
            clock_closed_reason("no wait of a lookup ends"),
            "the simulation clock of the node closed: no wait of a lookup ends past its last \
             tick, so the node exits for its restart policy to subscribe again"
        );
    }

    #[test]
    fn a_wire_time_reads_as_the_nanoseconds_it_was_made_from() {
        let time_ns = 1_020_000_000;
        assert_eq!(ns(wire_from_ns(time_ns)), time_ns);
    }

    #[test]
    #[should_panic(expected = "a time of the rig's clock")]
    fn a_time_before_the_clocks_origin_fails_the_test() {
        ns(UNIX_EPOCH - Duration::from_nanos(1));
    }

    // Every thread reads the shared runtime clock at the reading its holder took it at, and the
    // holder takes the clock alone; once its hold drops, the next hold reads its own reading.
    #[test]
    fn every_thread_reads_the_shared_runtime_clock_at_its_holders_reading() {
        let read_elsewhere = || {
            std::thread::spawn(shared_runtime_clock)
                .join()
                .expect("the reader ends")
        };
        let held = SharedRuntimeClock::hold(5);
        assert_eq!(read_elsewhere(), Ok(5));
        assert!(
            SHARED_RUNTIME_HOLDER.try_lock().is_err(),
            "the holder takes it alone"
        );
        drop(held);
        assert!(SHARED_RUNTIME_HOLDER.try_lock().is_ok());
        let _held = SharedRuntimeClock::hold(7);
        assert_eq!(read_elsewhere(), Ok(7));
    }
}
