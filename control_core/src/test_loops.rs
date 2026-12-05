//! What the loop tests share: a record of when a scripted loop listened, and
//! the cancel a scripted step fires.

use std::cell::{Cell, RefCell};
use std::future::Future;

use tokio::sync::oneshot;
use tokio::time::Instant;

/// When a scripted loop listened for each request or message, on the test's
/// clock. A listen past the most the test expects fails the test at once, so
/// a loop that runs on past a cancel ends the test with a failure.
pub(crate) struct Listened {
    most: usize,
    pub(crate) at: RefCell<Vec<Instant>>,
}

impl Listened {
    pub(crate) fn at_most(most: usize) -> Self {
        Self {
            most,
            at: RefCell::default(),
        }
    }

    /// Notes one listen and gives how many there were.
    pub(crate) fn note(&self) -> usize {
        let mut listens = self.at.borrow_mut();
        listens.push(Instant::now());
        assert!(
            listens.len() <= self.most,
            "listen {} is past the {} the test expects",
            listens.len(),
            self.most
        );
        listens.len()
    }

    pub(crate) fn count(&self) -> usize {
        self.at.borrow().len()
    }
}

/// The sender that cancels a loop, held so a scripted step can fire it, and
/// the future the loop watches.
pub(crate) fn cancellation() -> (Cell<Option<oneshot::Sender<()>>>, impl Future<Output = ()>) {
    let (cancel, cancelled) = oneshot::channel();
    (Cell::new(Some(cancel)), async move {
        let _ = cancelled.await;
    })
}

pub(crate) fn cancel(sender: &Cell<Option<oneshot::Sender<()>>>) {
    if let Some(sender) = sender.take() {
        let _ = sender.send(());
    }
}
