//! A person's drive controls, as drive_link's leader of a page maps them to the setpoints it
//! sends a mobile base.
//!
//! The page applies each stick's rest band and reports how far its controls are pushed, a
//! [`Deflection`]; the leader keeps the newest report ([`PageReport`]), which drives while it
//! acts on the leader's count of changes of its driven pair and until [`PAGE_SILENCE`] passes
//! with none. The velocity ranges of the base's newest drive_states ([`VelocityRanges`]) lay
//! the controls out and scale them ([`BaseLimits`]): a deflection asks for that fraction of
//! the limit in its direction ([`BaseLimits::setpoint`]). What the leader keeps of that
//! drive_states ([`BaseReport`]) says whether the base follows now, and the setpoint the
//! controls stream to it while it does, and the page's line says why it does not
//! ([`BaseLine`]). The [`Stream`] sends that setpoint to its pair every 0.05 s and ends each
//! stream with the release burst of zeros. Every time is on the leader's [`Timeline`], the
//! node's clock read so that it never goes back.
//!
//! One stick turns the base with its left and right and steps a lift with its up and down, and
//! registers one axis at a time ([`OneAxisStick`]). While the page holds a step of the lift,
//! the leader sends lift_motion's goals, each to the next of the lift's named states or a
//! step length on from the lift's measured position ([`LiftSteps`]), once drive_link's window
//! of its own stream has passed, and the page's line says how the steps go ([`LiftLine`]).
//!
//! - [`Deflection`]: the controls of the base as the page reports them, each axis from -1 to 1,
//!   [`LiftDeflection`]: the control of the lift beside them, and [`PageReport`]: the newest
//!   report as the leader keeps it.
//! - [`BaseLimits`]: the velocity ranges of a drive_states, and the setpoint a deflection asks
//!   for within them.
//! - [`BaseReport`]: the newest drive_states as the leader keeps it, and whether the base
//!   follows now.
//! - [`BaseLine`]: whether the base follows the controls, or why not.
//! - [`Stream`]: the stream of setpoints toward one pair at a time, the release bursts, and
//!   when drive_link's window of the last setpoint sent ends ([`window_ends_ns`]: that end from
//!   the setpoint's send and one step of the leader's loop).
//! - [`Timeline`]: the node's clock in nanoseconds that never go back.
//! - [`OneAxisStick`]: the stick that turns the base or steps the lift, one axis at a time,
//!   and [`STICK_REST_BAND`], how far a stick lies from its center while it rests.
//! - [`LiftSteps`]: the goals of the steps of the lift, from what its describe_lift gives
//!   ([`LiftDescription`]: its [`LiftLimits`] and where its steps go), its newest measured
//!   position ([`LiftReport`]) and the window of the leader's own stream as [`LiftView`] gives
//!   them, and the line of the steps.

mod deflection;
mod lift;
mod limits;
mod line;
mod report;
mod stick;
mod stream;
mod timeline;

pub use deflection::{Deflection, LiftDeflection, PAGE_SILENCE, PageReport};
pub use lift::{
    DescriptionRead, LiftDescription, LiftLimits, LiftLine, LiftOrder, LiftReport, LiftStep,
    LiftSteps, LiftView, NotAPosition, StepEnd, StepGoal, UnreadableDescription,
};
pub use limits::{BaseLimits, VelocityRanges};
pub use line::BaseLine;
pub use report::BaseReport;
pub use stick::{OneAxisStick, STICK_REST_BAND};
pub use stream::{Stream, window_ends_ns};
pub use timeline::Timeline;
