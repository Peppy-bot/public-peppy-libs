//! The steps of a follower's control loop: one at each setpoint as it
//! arrives, and one every period while the next setpoint is overdue.

use std::future::pending;
use std::time::Duration;

use tokio::sync::watch;
use tokio::time::{Instant, timeout_at};

/// How many periods after a setpoint the next one is overdue.
const OVERDUE_AFTER_PERIODS: u32 = 2;

/// The steps of a loop that commands its hardware to the newest setpoint of a
/// stream, timed on the machine's clock. Each setpoint steps the loop as it
/// arrives, so the hardware gets it once. Of several that arrive during one
/// step, the hardware gets the newest. With no setpoint for two periods,
/// the loop steps every period until the next one arrives, so it goes on
/// reading its hardware while nothing streams.
#[derive(Debug)]
pub struct SetpointSteps<T> {
    setpoints: watch::Receiver<T>,
    period: Duration,
    /// When the loop steps if no setpoint arrives before.
    due: Instant,
}

impl<T: Copy> SetpointSteps<T> {
    /// The steps of a loop whose setpoints arrive a `period` apart in
    /// `setpoints`. The first step is due at once.
    pub fn new(setpoints: watch::Receiver<T>, period: Duration) -> Self {
        Self {
            setpoints,
            period,
            due: Instant::now(),
        }
    }

    /// Waits for the loop's next step and gives the newest value of the
    /// setpoints. A setpoint that arrived during the last step steps the loop
    /// at once. A step that is due when the loop asks late comes at once, and
    /// the next one a period later. Once the sender is dropped, the loop steps
    /// every period. Cancel-safe.
    pub async fn next_step(&mut self) -> T {
        // Lets the runtime's other tasks run while the loop's body overruns
        // its period.
        tokio::task::yield_now().await;
        let due = self.due.max(Instant::now());
        // A clone waits, so the setpoint stays unseen until `take` reads it.
        let mut arrivals = self.setpoints.clone();
        let arrival = async {
            if arrivals.changed().await.is_err() {
                pending::<()>().await;
            }
        };
        let _ = timeout_at(due, arrival).await;
        self.take(due)
    }

    /// Takes the newest setpoint, for the step that was due at `due`. The next
    /// step is due two periods from now if this setpoint is a new one, and a
    /// period after `due` if an earlier step gave it.
    fn take(&mut self, due: Instant) -> T {
        let setpoint = self.setpoints.borrow_and_update();
        self.due = if setpoint.has_changed() {
            Instant::now() + OVERDUE_AFTER_PERIODS * self.period
        } else {
            due + self.period
        };
        *setpoint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use tokio::time::{advance, sleep, sleep_until};

    const PERIOD: Duration = ms(10);

    const fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    /// The next `count` steps of a loop whose body takes `body`: how long
    /// after `start` each came, and the setpoint it gave.
    async fn steps_taken(
        steps: &mut SetpointSteps<Option<u32>>,
        start: Instant,
        body: Duration,
        count: usize,
    ) -> Vec<(Duration, Option<u32>)> {
        let mut taken = Vec::with_capacity(count);
        for _ in 0..count {
            let setpoint = steps.next_step().await;
            taken.push((start.elapsed(), setpoint));
            sleep(body).await;
        }
        taken
    }

    #[tokio::test(start_paused = true)]
    async fn each_setpoint_of_a_jittering_stream_steps_the_loop_once_at_any_offset() {
        const SETPOINTS: u32 = 60;
        /// How late each setpoint arrives, over and over.
        const JITTER_MS: [u64; 7] = [0, 3, 1, 4, 0, 4, 2];
        for offset_ms in 0..10 {
            let (sender, setpoints) = watch::channel(None);
            let mut steps = SetpointSteps::new(setpoints, PERIOD);
            let start = Instant::now();
            let arrivals: Vec<(Duration, Option<u32>)> = (0..SETPOINTS)
                .zip(JITTER_MS.iter().cycle())
                .map(|(k, &late)| (ms(offset_ms + late) + k * PERIOD, Some(k)))
                .collect();
            let streamed = arrivals.clone();
            let stream = tokio::spawn(async move {
                for (at, setpoint) in streamed {
                    sleep_until(start + at).await;
                    sender.send_replace(setpoint);
                }
                sender
            });
            // The steps before the first setpoint arrives, and then one for each.
            while steps.next_step().await.is_none() {}
            let mut taken = vec![(start.elapsed(), Some(0))];
            sleep(ms(2)).await;
            taken.extend(steps_taken(&mut steps, start, ms(2), arrivals.len() - 1).await);
            assert_eq!(taken, arrivals, "a stream {offset_ms} ms off the loop");
            stream.await.expect("the stream ends");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_stream_that_stops_is_overdue_after_two_periods_and_steps_every_period() {
        let (sender, setpoints) = watch::channel(None);
        let mut steps = SetpointSteps::new(setpoints, PERIOD);
        let start = Instant::now();
        sender.send_replace(Some(1));
        assert_eq!(
            steps_taken(&mut steps, start, ms(2), 4).await,
            [0, 20, 30, 40].map(|at| (ms(at), Some(1)))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_setpoint_after_an_overdue_step_steps_the_loop_as_it_arrives() {
        let (sender, setpoints) = watch::channel(Some(0));
        let mut steps = SetpointSteps::new(setpoints, PERIOD);
        let start = Instant::now();
        let stream = tokio::spawn(async move {
            sleep_until(start + ms(13)).await;
            sender.send_replace(Some(1));
            sender
        });
        assert_eq!(
            steps_taken(&mut steps, start, ms(2), 5).await,
            [(0, 0), (10, 0), (13, 1), (33, 1), (43, 1)].map(|(at, k)| (ms(at), Some(k)))
        );
        stream.await.expect("the stream ends");
    }

    #[tokio::test(start_paused = true)]
    async fn a_setpoint_that_lands_after_the_wait_timed_out_is_given_once() {
        let (sender, setpoints) = watch::channel(Some(0));
        let mut steps = SetpointSteps::new(setpoints, PERIOD);
        let start = Instant::now();
        assert_eq!(steps.next_step().await, Some(0));
        advance(PERIOD).await;
        // The wait for the step due now timed out, and then a setpoint landed.
        sender.send_replace(Some(1));
        assert_eq!(steps.take(Instant::now()), Some(1));
        assert_eq!(
            steps_taken(&mut steps, start, ms(2), 2).await,
            [30, 40].map(|at| (ms(at), Some(1)))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_dropped_sender_leaves_the_loop_stepping_every_period() {
        let (sender, setpoints) = watch::channel(None);
        let mut steps = SetpointSteps::new(setpoints, PERIOD);
        let start = Instant::now();
        sender.send_replace(Some(1));
        drop(sender);
        assert_eq!(
            steps_taken(&mut steps, start, ms(2), 4).await,
            [0, 20, 30, 40].map(|at| (ms(at), Some(1)))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_body_that_overruns_is_followed_by_one_step_at_once_after_the_other_tasks() {
        let (sender, setpoints) = watch::channel(Some(0));
        let mut steps = SetpointSteps::new(setpoints, PERIOD);
        let start = Instant::now();
        steps.next_step().await;
        for (arrives, stepped_at, next_at) in [(None, 35, 45), (Some(1), 80, 100)] {
            if arrives.is_some() {
                sender.send_replace(arrives);
            }
            advance(ms(35)).await;
            let other_task = tokio::spawn(async {});
            steps.next_step().await;
            assert!(other_task.is_finished(), "the other task ran first");
            assert_eq!(start.elapsed(), ms(stepped_at));
            steps.next_step().await;
            assert_eq!(start.elapsed(), ms(next_at), "after {arrives:?}");
        }
    }
}
