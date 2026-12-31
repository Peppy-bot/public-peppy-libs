//! The queue an action hands the goals it accepted for one limb to the
//! coordination loop on. The loop takes a goal at a step, and sees the cancel
//! of one that waits whenever it comes.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use tokio::sync::mpsc;

/// The wait for the cancel of a goal.
pub type Cancelled<'a> = Pin<Box<dyn Future<Output = ()> + Send + Sync + 'a>>;

/// A goal its caller can cancel.
pub trait Cancellable: Send + Sync {
    /// Resolves once the goal is cancelled.
    fn cancelled(&self) -> Cancelled<'_>;

    /// The reason of the cancel the goal received, or `None` before one.
    fn cancel_reason(&self) -> Option<String>;
}

/// The action endpoint owns delivery of the terminal result.
pub trait Reply<T, E = crate::failure::Failure>: Cancellable {
    fn finish(
        &self,
        result: Result<T, E>,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + '_>>;
}

/// The position reported at completion or cancellation, in joints or Cartesian space.
pub struct ArmResult<P> {
    pub cancelled: Option<String>,
    pub position: P,
    pub contact: bool,
    pub elapsed: f64,
}

pub struct FinalPose {
    pub frame: String,
    pub timestamp: std::time::SystemTime,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

pub struct GripperResult {
    pub cancelled: Option<String>,
    pub settled: bool,
    pub opening: f64,
    pub elapsed: f64,
}

/// The receiving end of the queue of one limb's goals.
pub struct GoalQueue<G> {
    goals: mpsc::Receiver<G>,
    /// The next goal, once a wait for its cancel found it.
    next: Option<Waiting<G>>,
}

/// A goal that waits for the loop, and the wait for its cancel, which shares
/// the goal.
struct Waiting<G> {
    goal: Arc<G>,
    cancelled: Cancelled<'static>,
}

impl<G> Waiting<G> {
    fn into_goal(self) -> G {
        drop(self.cancelled);
        Arc::into_inner(self.goal).expect("only the wait for its cancel shares a goal")
    }
}

/// A queue of `capacity` goals for one limb: the end its actions send on, and
/// the end the loop takes them from.
pub fn goal_queue<G>(capacity: usize) -> (mpsc::Sender<G>, GoalQueue<G>) {
    let (sender, goals) = mpsc::channel(capacity);
    (sender, GoalQueue { goals, next: None })
}

impl<G> GoalQueue<G> {
    /// The next goal that waits, if one does.
    pub(crate) fn take(&mut self) -> Option<G> {
        let next = self.next.take().map(Waiting::into_goal);
        next.or_else(|| self.goals.try_recv().ok())
    }

    /// The next goal, once one waits; `None` once every sender is gone.
    pub(crate) async fn recv(&mut self) -> Option<G> {
        match self.next.take() {
            Some(waiting) => Some(waiting.into_goal()),
            None => self.goals.recv().await,
        }
    }
}

impl<G: Cancellable + 'static> GoalQueue<G> {
    /// Ready once the next goal is cancelled, a goal that comes meanwhile
    /// included.
    pub(crate) fn poll_cancelled(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        let waiting = match &mut self.next {
            Some(waiting) => waiting,
            none => {
                let Some(goal) = ready!(self.goals.poll_recv(cx)) else {
                    return Poll::Pending;
                };
                let goal = Arc::new(goal);
                let shared = goal.clone();
                let cancelled = Box::pin(async move { shared.cancelled().await });
                none.insert(Waiting { goal, cancelled })
            }
        };
        waiting.cancelled.as_mut().poll(cx)
    }

    /// The next goal with the reason of its cancel, if it waits cancelled.
    pub(crate) fn take_cancelled(&mut self) -> Option<(G, String)> {
        let reason = self.next.as_ref()?.goal.cancel_reason()?;
        self.next
            .take()
            .map(|waiting| (waiting.into_goal(), reason))
    }
}
