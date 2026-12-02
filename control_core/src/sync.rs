//! Waiting on a future, taking a lock and reading a watch's newest value from
//! synchronous code inside the tokio runtime.

use std::future::Future;
use std::sync::{Mutex, MutexGuard, PoisonError};

use tokio::sync::watch;

/// Runs `future` to completion from synchronous code on a runtime worker,
/// such as a service handler that takes a plain closure. `block_in_place`
/// hands this worker's queue to another runtime thread for the duration, so
/// the other tasks keep running while this one waits. Legal only on a
/// multi-thread runtime.
pub fn wait_for<T>(future: impl Future<Output = T>) -> T {
    tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(future))
}

/// The guard of `mutex`, also when a holder panicked and poisoned it: the
/// value stays usable as the last writer left it.
pub fn lock_ignoring_poison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The newest value of `latest` and whether it is new to this receiver, both
/// from one borrow, which marks the value seen: a value sent after an earlier
/// look at the watch is new to this read, and the last value of a closed
/// channel is new to one read.
pub fn take_newest<T: Clone>(latest: &mut watch::Receiver<T>) -> (T, bool) {
    let newest = latest.borrow_and_update();
    (newest.clone(), newest.has_changed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_future_runs_to_completion_inside_a_synchronous_handler() {
        let handler = || wait_for(async { 7 });
        assert_eq!(handler(), 7);
    }

    #[test]
    fn a_poisoned_lock_still_gives_its_value() {
        let shared = Mutex::new(7);
        let poisoner = std::panic::catch_unwind(|| {
            let _guard = shared.lock().unwrap();
            panic!("a writer panics while it holds the lock");
        });
        assert!(poisoner.is_err() && shared.is_poisoned());
        assert_eq!(*lock_ignoring_poison(&shared), 7);
    }

    /// A value sent after a look at the watch is new to the read that
    /// follows, once: the value and its newness come from one borrow, as
    /// tokio's watch gives them (`Ref::has_changed`), the guarantee
    /// [`take_newest`] rests on.
    #[test]
    fn a_value_sent_after_a_look_is_new_to_one_read() {
        let (sender, mut latest) = watch::channel(1);
        assert!(!latest.has_changed().expect("the sender is open"));
        sender.send_replace(2);
        assert_eq!(take_newest(&mut latest), (2, true));
        assert_eq!(take_newest(&mut latest), (2, false));
    }

    /// The value a closed channel's sender sent last is new to one read.
    #[test]
    fn a_closed_channels_last_value_is_new_to_one_read() {
        let (sender, mut latest) = watch::channel(1);
        sender.send_replace(2);
        drop(sender);
        assert_eq!(take_newest(&mut latest), (2, true));
        assert_eq!(take_newest(&mut latest), (2, false));
    }
}
