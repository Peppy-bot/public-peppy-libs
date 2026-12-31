//! Readings of the same clock the node schedules its control steps on.
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

/// The node schedules steps on the same time source it supplies to the planners.
/// A reset can wake the loop even while the next step is still in the future.
pub trait Schedule: Send + Sync {
    type Steps: Send;

    fn started(&self) -> impl Future<Output = ()> + Send;
    fn steps(&self, period: Duration) -> Result<Self::Steps, String>;
    fn next_step(steps: &mut Self::Steps) -> impl Future<Output = Instant> + Send;
    fn steps_back(&self) -> u64;
    fn next_tick(&mut self) -> impl Future<Output = ()> + Send;
}

#[derive(Clone)]
pub struct Clock {
    monotonic: Arc<dyn Fn() -> Instant + Send + Sync>,
    stamp: Arc<dyn Fn() -> Result<SystemTime, String> + Send + Sync>,
}

impl Clock {
    pub fn new(
        monotonic: impl Fn() -> Instant + Send + Sync + 'static,
        stamp: impl Fn() -> Result<SystemTime, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            monotonic: Arc::new(monotonic),
            stamp: Arc::new(stamp),
        }
    }

    pub fn monotonic(&self) -> Instant {
        (self.monotonic)()
    }

    pub fn now(&self) -> Result<SystemTime, String> {
        (self.stamp)()
    }

    #[cfg(test)]
    pub(crate) fn wall() -> Self {
        Self::new(
            || tokio::time::Instant::now().into_std(),
            || Ok(SystemTime::now()),
        )
    }
}
