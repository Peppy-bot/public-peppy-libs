//! A robot's tree of frames as a node holds it: the messages of transforms taken into a
//! [`FrameTree`] by the node's followers ([`follow_moving`], [`follow_static`]), and
//! lookups in it that wait on the node's clock until the tree can answer them, as
//! tf2_ros's buffer waits in `canTransform` with a timeout: the place of a frame in another
//! at a time ([`RobotTree::lookup_within`]) or at one time in another at another through the
//! root of its chain ([`RobotTree::lookup_within_through`]), and a value of the geometry types
//! placed in a frame ([`RobotTree::place`]) or in the root of its frame's chain
//! ([`RobotTree::place_in_root`]), refused with a [`PlaceError`]; the failure of a command its
//! tree cannot place, in a node's own failure kinds ([`TargetFailure`]), each generated member
//! given the kind of the same name through its own parse, a kind of the node's by its
//! [`FailureName`] and a kind of a placement, every one of which [`PlaceKind::ALL`] lists, by
//! [`PlaceKind::of_member`]; the [`Placer`] of a node's commands in its robot frame or
//! another; and the two frames base_state names on transforms, [`ODOMETRY_FRAME`] and
//! [`MOBILE_ROBOT_FRAME`], with the place of the one in the other
//! ([`RobotTree::robot_in_odom`]) and the starts of the odometry the tree holds
//! ([`RobotTree::odometry_starts`]). A node expands its followers of a link of transforms with
//! [`follow_tree!`](crate::follow_tree), the payload of a message of transforms as its
//! emitted transforms topic carries it with [`transforms_payload!`](crate::transforms_payload),
//! and that of a message of static transforms as its emitted static_transforms topic carries it
//! with [`static_transforms_payload!`](crate::static_transforms_payload).
//!
//! Each message and each lookup looks at the node's clock first, so a clock that went back
//! since the look before drops every moving stamp before the tree changes or answers, as
//! the transforms contract asks. A simulation clock counts each of its steps back at its
//! feed ([`BackSteps`]), so a step back and a step forward between two looks still drop
//! them.

use std::collections::HashMap;
use std::fmt::Display;
use std::future::Future;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use frame_tree::{
    Found, FrameName, FrameTree, LookupError, LookupTime, MessageError, MovingMessage, Publisher,
    Stamp, StaticMessage, TransformError, ZeroWindow,
};
use tokio::sync::watch;
use tracing::warn;

use crate::geometry::{GeometryError, Placed, Point, Pose, Stamped, Twist};
use crate::latched_log::LatchedLog;
use crate::node_clock::{BackSteps, NodeClock};
use crate::receiving;
use crate::sync::{lock_ignoring_poison, wait_for};

/// base_state's odometry frame, odom on transforms: the robot frame where the base stood when its
/// odometry started, fixed to the floor from then on.
pub const ODOMETRY_FRAME: &str = "odom";

/// base_state's robot frame, base_footprint on transforms: the root link of the URDF of a robot
/// with a mobile base, which base_state places in odom.
pub const MOBILE_ROBOT_FRAME: &str = "base_footprint";

/// room_map's frame of the loaded map, map on transforms: fixed to the floor of the room, which
/// room_map places odom in.
pub const MAP_FRAME: &str = "map";

/// [`ODOMETRY_FRAME`] as the robot's tree names it.
pub fn odometry_frame() -> FrameName {
    FrameName::parse(ODOMETRY_FRAME).expect("odom is a frame name")
}

/// [`MOBILE_ROBOT_FRAME`] as the robot's tree names it.
pub fn mobile_robot_frame() -> FrameName {
    FrameName::parse(MOBILE_ROBOT_FRAME).expect("base_footprint is a frame name")
}

/// A value placed in a target frame, and the time of that frame's place it is in: none for a
/// value that holds at every time, as a lookup through static transforms alone places it.
/// [`report_timestamp`] gives the time as the timestamp of a report that leaves it out for such a
/// value.
///
/// [`report_timestamp`]: crate::geometry::report_timestamp
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedValue<T> {
    pub value: T,
    pub time: Option<Stamp>,
}

/// Why a value was not placed: the lookup that places it failed, or a coordinate the placement
/// reaches is not finite, which the value's parse refuses.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum PlaceError {
    #[error(transparent)]
    Lookup(#[from] LookupError),
    #[error(transparent)]
    Value(#[from] GeometryError),
}

impl PlaceError {
    /// The failure kind the contracts give this error: the lookup's, or `rejected` for a value
    /// no contract takes.
    pub fn failure_kind(&self) -> &'static str {
        match self {
            PlaceError::Lookup(error) => error.failure_kind(),
            PlaceError::Value(_) => "rejected",
        }
    }
}

/// The failure kind of a placement in the robot's tree, as [`PlaceError::failure_kind`] names
/// it: the kind of the lookup, as transform_lookup names the failures of a lookup, or `rejected`
/// for a placed value no contract takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaceKind(&'static str);

impl PlaceKind {
    /// Every failure kind of a placement: the kind of each failure of a lookup, as
    /// transform_lookup names them, and `rejected`. A member that places a frame lists each.
    pub const ALL: [PlaceKind; 5] = [
        PlaceKind("unknown_frame"),
        PlaceKind("no_chain"),
        PlaceKind("extrapolation"),
        PlaceKind("broken_tree"),
        PlaceKind("rejected"),
    ];

    pub fn of(error: &PlaceError) -> Self {
        Self(error.failure_kind())
    }

    /// The kind's name, as the contracts give it.
    pub fn name(self) -> &'static str {
        self.0
    }

    /// The generated failure kind of the same name of a member that places a frame, which
    /// lists the kinds of a lookup and `rejected`: `parse` is the member's parse of a kind's
    /// name.
    pub fn of_member<Member>(self, parse: impl FnOnce(&str) -> Option<Member>) -> Member {
        parse(self.0).expect("a member that places a frame lists each failure kind of a placement")
    }
}

/// A failure kind of a node's, by the name peppy or a contract gives it: a generated member
/// gives it the member's kind of that name, which the member's parse finds
/// ([`Failure::for_member`], [`TargetFailure::for_member`]).
pub trait FailureName {
    /// The kind's name, as peppy or the contract gives it.
    fn name(&self) -> &'static str;
}

/// Why a node refuses or fails a goal: a failure kind `K` of the node's, one that peppy or a
/// contract declares, and a message for a person. A node keeps one kind for every member, and
/// each generated member gets the kind of the same name ([`Failure::for_member`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure<K> {
    pub kind: K,
    pub message: String,
}

impl<K: FailureName> Failure<K> {
    /// The kind `Member`, the generated kind of a member that lists this failure's kind, gives
    /// this failure, and its message: the member's kind of the same name, through `parse`, the
    /// member's parse of a kind's name.
    pub fn for_member<Member>(
        self,
        parse: impl FnOnce(&str) -> Option<Member>,
    ) -> (Member, String) {
        let kind = parse(self.kind.name())
            .expect("a member lists each failure kind of the node that refuses or fails it");
        (kind, self.message)
    }
}

impl<K> Failure<K> {
    pub fn new(kind: K, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// The same failure with `label` before its message, such as the name of the part whose
    /// share of a goal failed.
    pub fn labelled(self, label: impl Display) -> Self {
        Self {
            message: format!("{label}: {}", self.message),
            ..self
        }
    }
}

/// Why the robot's tree cannot place a command: the kind of the placement, and a message that
/// names the command, then the cause as transform_lookup's message does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unplaced {
    pub kind: PlaceKind,
    pub message: String,
}

impl Unplaced {
    /// The failure of the placement `error` of the command `what` names.
    pub fn of(what: impl Display, error: &PlaceError) -> Self {
        Self {
            kind: PlaceKind::of(error),
            message: format!("{what}: {error}"),
        }
    }
}

/// Why a node refuses a command that places a target: a [`Failure`] of the node's kinds `K`, or a
/// target the robot's tree cannot place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetFailure<K> {
    Failed(Failure<K>),
    Unplaced(Unplaced),
}

impl<K> From<Failure<K>> for TargetFailure<K> {
    fn from(failure: Failure<K>) -> Self {
        Self::Failed(failure)
    }
}

impl<K> From<Unplaced> for TargetFailure<K> {
    fn from(unplaced: Unplaced) -> Self {
        Self::Unplaced(unplaced)
    }
}

impl<K: FailureName> TargetFailure<K> {
    /// The kind `Member`, the generated kind of a member that places a target, gives this
    /// failure, and its message: the member's kind of the name of a failure's own kind
    /// ([`Failure::for_member`]) or of a placement's ([`PlaceKind::of_member`]), through `parse`,
    /// the member's parse of a kind's name.
    pub fn for_member<Member>(
        self,
        parse: impl FnOnce(&str) -> Option<Member>,
    ) -> (Member, String) {
        match self {
            Self::Failed(failure) => failure.for_member(parse),
            Self::Unplaced(unplaced) => (unplaced.kind.of_member(parse), unplaced.message),
        }
    }
}

/// Gives a node's own kind the names of the first member's variants ([`FailureName`]), so a
/// failure reaches each member by the kind of the same name ([`Failure::for_member`]), and stops
/// the build unless every member listed has a variant of each name:
/// `member_failure_kinds!(FailureKind { Rejected, Timeout } => a::FailureKind, b::FailureKind)`.
#[macro_export]
macro_rules! member_failure_kinds {
    (@member $kind:ident { $($variant:ident),+ $(,)? } $member:ty) => {
        const _: () = {
            $(let _ = <$member>::$variant;)+
        };
    };
    (@names $kind:ident { $($variant:ident),+ $(,)? } $member:ty) => {
        impl $crate::robot_tree::FailureName for $kind {
            fn name(&self) -> &'static str {
                match self {
                    $($kind::$variant => <$member>::$variant.as_str(),)+
                }
            }
        }
    };
    ($kind:ident $variants:tt => $first:ty $(, $member:ty)* $(,)?) => {
        $crate::member_failure_kinds!(@names $kind $variants $first);
        $($crate::member_failure_kinds!(@member $kind $variants $member);)*
    };
}

/// A robot's tree of frames, shared by the followers that fill it and the lookups that
/// read it, on the node's clock.
#[derive(Debug)]
pub struct RobotTree {
    held: Mutex<Held>,
    /// Changes at each message the tree does not refuse whole, so a lookup that waits looks
    /// again.
    taken: watch::Sender<()>,
    /// The start of the odometry the tree holds, noted at each message of transforms
    /// ([`RobotTree::odometry_starts`]).
    odometry_starts: watch::Sender<Option<SystemTime>>,
    clock: NodeClock,
}

/// The tree and the watch of the clock's steps back, which change together.
#[derive(Debug)]
struct Held {
    tree: FrameTree,
    back_steps: BackSteps,
}

/// What the tree refused of a message: the whole message, or some of its transforms,
/// each with its reason.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error(transparent)]
    Message(#[from] MessageError),
    #[error("{}", listed(.0))]
    Transforms(Vec<TransformError>),
}

impl Refused {
    /// What a take refused: nothing, the message whole, or each transform it refused.
    fn of(taken: Result<Vec<TransformError>, MessageError>) -> Result<(), Self> {
        let refused = taken?;
        if refused.is_empty() {
            return Ok(());
        }
        Err(Self::Transforms(refused))
    }
}

fn listed(refused: &[TransformError]) -> String {
    refused
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// Resolves once a simulation `clock` reads before `start_ns`; never for the wall clock,
/// whose reading the wait looks at when its span has passed, nor once the simulation
/// clock's feed is gone.
async fn back_before(clock: &NodeClock, start_ns: u64) {
    let Some(mut ticks) = clock.ticks() else {
        return std::future::pending().await;
    };
    if ticks.wait_for(|now| *now < start_ns).await.is_err() {
        std::future::pending::<()>().await;
    }
}

impl RobotTree {
    /// An empty tree that keeps each moving transform's stamps within `window` of its
    /// child frame's newest, and reads and waits on `clock`.
    pub fn new(window: Duration, clock: NodeClock) -> Result<Self, ZeroWindow> {
        Ok(Self {
            held: Mutex::new(Held {
                tree: FrameTree::new(window)?,
                back_steps: clock.back_steps(),
            }),
            taken: watch::Sender::new(()),
            odometry_starts: watch::Sender::new(None),
            clock,
        })
    }

    /// Takes a message of `transforms` from `publisher`. A message the tree does not refuse
    /// whole wakes the lookups that wait, and the start of the odometry the tree then holds is
    /// noted under the tree's lock ([`RobotTree::odometry_starts`]), so the starts it notes
    /// follow the order of the takes.
    pub fn take_moving(
        &self,
        publisher: &Publisher,
        message: &MovingMessage,
    ) -> Result<(), Refused> {
        let taken = self.on_the_clock(|tree| {
            let taken = tree.take_moving(publisher, message);
            if let Some(start) = tree.start_of(&odometry_frame(), &mobile_robot_frame()) {
                self.odometry_starts
                    .send_if_modified(|held| held.replace(start) != Some(start));
            }
            taken
        });
        self.wake_unless_refused_whole(&taken);
        Refused::of(taken)
    }

    /// The starts of the odometry the tree holds, as base_state gave them: the start of the
    /// moving transform of [`MOBILE_ROBOT_FRAME`] in [`ODOMETRY_FRAME`] that the tree reads once
    /// it has taken or refused each message of transforms ([`FrameTree::start_of`]), none
    /// before the first. A new value means the odometry started over, as the transforms
    /// contract's "Starting over" says. A message after which the tree reads none of it, as
    /// while two publishers hold it, notes nothing.
    pub fn odometry_starts(&self) -> watch::Receiver<Option<SystemTime>> {
        self.odometry_starts.subscribe()
    }

    /// Takes a message of `static_transforms` from `publisher`, as its whole static set.
    /// A message the tree does not refuse whole wakes the lookups that wait.
    pub fn take_static(
        &self,
        publisher: &Publisher,
        message: &StaticMessage,
    ) -> Result<(), Refused> {
        let taken = self.on_the_clock(|tree| tree.take_static(publisher, message));
        self.wake_unless_refused_whole(&taken);
        Refused::of(taken)
    }

    /// The place of `source` in `target` at `time`: at once when the tree answers it, or
    /// once a message the tree takes lets it answer, or the failure of the last lookup
    /// once the node's clock reads `timeout` past the call, or reads before the call. A
    /// timeout of zero looks once. When the wait ends, the lookup looks a last time, as
    /// `canTransform` does. A clock that went back ends the wait at any step back below
    /// the call, the tree then holding a new timeline; tf2_ros ends its wait when its clock
    /// reads more than 3 s before the call (tf2_ros/src/buffer.cpp:162). A simulation
    /// clock's step back ends the wait at its tick; the wall clock's, when the wait's
    /// span has passed.
    pub async fn lookup_within(
        &self,
        target: &FrameName,
        source: &FrameName,
        time: LookupTime,
        timeout: Duration,
    ) -> Result<Found, LookupError> {
        self.answered_within(timeout, |tree| tree.lookup(target, source, time))
            .await
    }

    /// The place of `source` at `source_time` in `target` at `target_time`, either time the
    /// latest time, waiting as [`RobotTree::lookup_within`] waits. Equal times give the lookup
    /// at that time. Different times go through the root of `source`'s chain at `source_time`,
    /// the frame that holds still across a move of the robot (odom or map on a mobile base, the
    /// robot frame on a fixed one), as tf2's advanced `lookupTransform` goes through a fixed
    /// frame; the answer holds at the target's time. A source the tree does not know, looked up
    /// in itself, is the identity at the target's time, as tf2's lookup answers a frame in itself
    /// before it checks its frames (buffer_core.cpp:830-846): no transform moves it between the
    /// two times.
    pub async fn lookup_within_through(
        &self,
        target: &FrameName,
        target_time: LookupTime,
        source: &FrameName,
        source_time: LookupTime,
        timeout: Duration,
    ) -> Result<Found, LookupError> {
        if target_time == source_time {
            return self
                .lookup_within(target, source, source_time, timeout)
                .await;
        }
        self.answered_within(timeout, |tree| {
            if source == target && !tree.knows(source) {
                return tree.lookup(target, source, target_time);
            }
            let fixed = tree.root_at(source, source_time)?;
            tree.lookup_through(target, target_time, source, source_time, &fixed)
        })
        .await
    }

    /// The answer of `look` on the tree: at once when it succeeds, or once a message the tree
    /// takes lets it succeed, or its last failure once the node's clock reads `timeout` past
    /// the call, or reads before the call, as [`RobotTree::lookup_within`] waits.
    async fn answered_within<A>(
        &self,
        timeout: Duration,
        look: impl Fn(&FrameTree) -> Result<A, LookupError>,
    ) -> Result<A, LookupError> {
        let mut taken = self.taken.subscribe();
        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        let start_ns = self.clock.now_ns();
        let deadline_ns = start_ns.saturating_add(timeout_ns);
        loop {
            taken.borrow_and_update();
            let failure = match self.on_the_clock(|tree| look(tree)) {
                Ok(answer) => return Ok(answer),
                Err(failure) => failure,
            };
            let now_ns = self.clock.now_ns();
            if now_ns >= deadline_ns || now_ns < start_ns {
                return Err(failure);
            }
            // The tree holds the sender of `taken`, so `changed` never gives an error.
            // The ends of the wait come first, and the lookup then looks a last time.
            tokio::select! {
                biased;
                () = self.clock.until(deadline_ns) => {}
                () = back_before(&self.clock, start_ns) => {}
                _ = taken.changed() => {}
            }
        }
    }

    /// The value of `stamped` in `target` at the latest time, with the time of `target`'s place it
    /// is in (none for a value that holds at every time), or the failure of the lookup that places
    /// it or the refusal of the placed value ([`PlaceError`]), waiting within `timeout` as
    /// [`RobotTree::lookup_within`] waits. A value at the latest time is placed by the place of its
    /// frame in `target` then. A value at a time is placed where its frame stood at that time:
    /// through the root of its frame's chain at that time, the frame that holds still across a move
    /// of the robot (odom or map on a mobile base, the robot frame on a fixed one), as tf2's
    /// advanced `lookupTransform` places a value through a fixed frame. So a robot-frame pose from
    /// before a base move names the same place on the floor after it, as Nav2 places a goal at its
    /// stamp.
    pub async fn place<T: Placed>(
        &self,
        stamped: &Stamped<T>,
        target: &FrameName,
        timeout: Duration,
    ) -> Result<PlacedValue<T>, PlaceError> {
        let found = self
            .lookup_within_through(
                target,
                LookupTime::Latest,
                stamped.frame(),
                stamped.time(),
                timeout,
            )
            .await?;
        Ok(PlacedValue {
            value: stamped.value().placed_by(&found.placement)?,
            time: found.time,
        })
    }

    /// `stamped` placed in the root of its frame's chain at its time, stamped in that root at the
    /// latest time, or the failure of the lookup that places it or the refusal of the placed value
    /// ([`PlaceError`]), waiting within `timeout` as [`RobotTree::lookup_within`] waits. The root
    /// holds still across a move of the robot (odom or map on a mobile base, the robot frame on a
    /// fixed one), so the value names one place at every later time. A frame with no parent is its
    /// own root, and its value comes back as it was.
    pub async fn place_in_root<T: Placed>(
        &self,
        stamped: &Stamped<T>,
        timeout: Duration,
    ) -> Result<Stamped<T>, PlaceError> {
        let (root, found) = self
            .answered_within(timeout, |tree| {
                let root = tree.root_at(stamped.frame(), stamped.time())?;
                let found = tree.lookup(&root, stamped.frame(), stamped.time())?;
                Ok((root, found))
            })
            .await?;
        Ok(Stamped::at_latest(
            root,
            stamped.value().placed_by(&found.placement)?,
        ))
    }

    /// Where the robot frame of a mobile base, [`MOBILE_ROBOT_FRAME`], stands in
    /// [`ODOMETRY_FRAME`] at `time`, where base_state's odometry places it, with the time of its
    /// place, waiting within `timeout` as [`RobotTree::lookup_within`] waits; or the failure of
    /// the lookup, or the refusal of a place no contract takes ([`PlaceError`]).
    pub async fn robot_in_odom(
        &self,
        time: LookupTime,
        timeout: Duration,
    ) -> Result<PlacedValue<Pose>, PlaceError> {
        let found = self
            .lookup_within(&odometry_frame(), &mobile_robot_frame(), time, timeout)
            .await?;
        let position = Point::parse(found.placement.position())?;
        Ok(PlacedValue {
            value: Pose::new(position, found.placement.orientation()),
            time: found.time,
        })
    }

    /// Runs `act` on the tree once the tree looked at the node's clock: a clock that went
    /// back since the look before drops every moving stamp first, as tf2_ros's buffer
    /// clears on a jump back in time, with a warning once the tree is free again.
    fn on_the_clock<T>(&self, act: impl FnOnce(&mut FrameTree) -> T) -> T {
        let (went_back, acted) = {
            let mut guard = lock_ignoring_poison(&self.held);
            let held = &mut *guard;
            let went_back = held.back_steps.went_back();
            if went_back {
                held.tree.clear_moving();
            }
            (went_back, act(&mut held.tree))
        };
        if went_back {
            warn!(
                "the node's clock went back since the tree last looked at it, and reads {}: the \
                 tree drops the stamps of every moving transform and keeps the static ones",
                Stamp::from_nanos(self.clock.now_ns())
            );
        }
        acted
    }

    /// Wakes the lookups that wait, for a message the tree did not refuse whole.
    fn wake_unless_refused_whole(&self, taken: &Result<Vec<TransformError>, MessageError>) {
        if taken.is_ok() {
            self.taken.send_replace(());
        }
    }
}

/// The placer of a node's commands by the robot's tree: in the node's robot frame, or in another
/// frame of the tree, each placement waiting up to `wait` on the node's clock for the tree to
/// answer, as [`RobotTree::place`] and [`RobotTree::lookup_within`] wait. A placement that fails
/// gives the failure of the lookup, or the refusal of a placed value no contract takes.
pub struct Placer {
    tree: Arc<RobotTree>,
    robot_frame: FrameName,
    wait: Duration,
}

impl Placer {
    pub fn new(tree: Arc<RobotTree>, robot_frame: FrameName, wait: Duration) -> Self {
        Self {
            tree,
            robot_frame,
            wait,
        }
    }

    /// The robot frame, the root link of the robot's URDF, which every report names.
    pub fn robot_frame(&self) -> &FrameName {
        &self.robot_frame
    }

    /// The frame a command names: `frame`, or the robot frame for a command that names none, as
    /// the contracts read a command with no frame.
    pub fn frame_of<'a>(&'a self, frame: Option<&'a str>) -> &'a str {
        frame.unwrap_or(self.robot_frame.as_str())
    }

    /// `stamped` in the robot frame at the latest time, with the time of the robot frame's place
    /// ([`RobotTree::place`]).
    pub async fn place<T: Placed>(
        &self,
        stamped: &Stamped<T>,
    ) -> Result<PlacedValue<T>, PlaceError> {
        self.place_in(stamped, &self.robot_frame).await
    }

    /// [`Placer::place`] from a handler the generated code calls synchronously: the wait blocks
    /// in place on the runtime.
    pub fn place_now<T: Placed>(&self, stamped: &Stamped<T>) -> Result<PlacedValue<T>, PlaceError> {
        wait_for(self.place(stamped))
    }

    /// `stamped` in `target` at the latest time, as [`Placer::place`] places in the robot frame.
    async fn place_in<T: Placed>(
        &self,
        stamped: &Stamped<T>,
        target: &FrameName,
    ) -> Result<PlacedValue<T>, PlaceError> {
        self.tree.place(stamped, target, self.wait).await
    }

    /// `Placer::place_in` from a handler the generated code calls synchronously.
    pub fn place_in_now<T: Placed>(
        &self,
        stamped: &Stamped<T>,
        target: &FrameName,
    ) -> Result<PlacedValue<T>, PlaceError> {
        wait_for(self.place_in(stamped, target))
    }

    /// The velocity `stamped` in the robot frame at its own time: its vectors turned by the place
    /// of its frame in the robot frame then, so a velocity in the robot frame stands in it at any
    /// time, as transforms looks a frame up in itself.
    pub async fn place_velocity(&self, stamped: &Stamped<Twist>) -> Result<Twist, PlaceError> {
        let found = self
            .tree
            .lookup_within(
                &self.robot_frame,
                stamped.frame(),
                stamped.time(),
                self.wait,
            )
            .await?;
        Ok(stamped.value().placed_by(&found.placement)?)
    }

    /// [`Placer::place_velocity`] from a handler the generated code calls synchronously.
    pub fn place_velocity_now(&self, stamped: &Stamped<Twist>) -> Result<Twist, PlaceError> {
        wait_for(self.place_velocity(stamped))
    }
}

/// A node as a publisher of the robot's tree: its core node and its instance id.
pub fn measured_by(core_node: &str, instance_id: &str) -> Publisher {
    Publisher {
        core_node: core_node.to_owned(),
        instance_id: instance_id.to_owned(),
    }
}

/// Takes into `tree` each message of `transforms` that `next` receives with its publisher,
/// until `cancelled` resolves or the subscription closes, as [`receiving::receive`]
/// receives a subscription. A message the tree refuses, whole or in part, is logged once
/// for each run of refusals of its publisher, naming the publisher.
pub async fn follow_moving<E: Display>(
    tree: Arc<RobotTree>,
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<(Publisher, MovingMessage)>, E>,
) {
    follow("transforms", tree, cancelled, next, RobotTree::take_moving).await;
}

/// Takes into `tree` each message of `static_transforms` that `next` receives with its
/// publisher, as [`follow_moving`] takes each message of `transforms`.
pub async fn follow_static<E: Display>(
    tree: Arc<RobotTree>,
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<(Publisher, StaticMessage)>, E>,
) {
    follow(
        "static_transforms",
        tree,
        cancelled,
        next,
        RobotTree::take_static,
    )
    .await;
}

/// Takes into `tree` with `take` each message of the topic `topic` that `next` receives,
/// with a latch of refusals for each publisher.
async fn follow<M, E: Display>(
    topic: &'static str,
    tree: Arc<RobotTree>,
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<(Publisher, M)>, E>,
    take: fn(&RobotTree, &Publisher, &M) -> Result<(), Refused>,
) {
    let taking = format!("taking {topic}");
    let mut refused: HashMap<Publisher, LatchedLog> = HashMap::new();
    receiving::receive(topic, cancelled, next, async move |(publisher, message)| {
        let taken = take(&tree, &publisher, &message);
        let latch = refused
            .entry(publisher)
            .or_insert_with_key(|publisher| LatchedLog::warn(format!("{taking} from {publisher}")));
        match taken {
            Ok(()) => latch.success(),
            Err(error) => latch.failure(error),
        }
        ControlFlow::Continue(())
    })
    .await;
}

/// Declares a node's followers of a link of transforms, which fill its robot's
/// tree.
///
/// Input: the node's generated module of the link, as in
/// `use peppygen::consumed_topics::other_transforms;` then
/// `control_core::follow_tree!(other_transforms);`.
///
/// Emits `pub(crate) async fn follow_tree(runner: &Arc<NodeRunner>, tree:
/// Arc<RobotTree>) -> peppygen::Result<()>`, which subscribes to both topics of
/// the link, then takes each message into `tree` on a task of its own until the
/// node stops or the topic's subscription gives no message more (its `next`
/// gives `None`), by [`follow_moving`] and [`follow_static`], under the
/// publisher that sent it: its producer's core node and instance id. A
/// subscription that fails is the node's startup error.
///
/// Needs: in the link's module, the generated topics `transforms` and
/// `static_transforms`, each with its `subscribe` and its `Message`, whose
/// transforms each carry `frame`, `child_frame`, `position` and `orientation`;
/// the node's dependency `peppygen` under that name, as the path `::peppygen`
/// names it where the macro expands.
#[macro_export]
macro_rules! follow_tree {
    ($link:ident) => {
        #[doc = concat!(
            "Subscribes to both topics of the ",
            stringify!($link),
            " link, then takes each message into `tree` on a task of its own until the node \
             stops or the topic's subscription gives no message more. A subscription that \
             fails is the node's startup error."
        )]
        pub(crate) async fn follow_tree(
            runner: &::std::sync::Arc<::peppygen::NodeRunner>,
            tree: ::std::sync::Arc<$crate::robot_tree::RobotTree>,
        ) -> ::peppygen::Result<()> {
            use $crate::__private::frame_tree::{
                MovingMessage, Publisher, StaticMessage, TransformRecord,
            };

            /// The publisher of a message: its producer's core node and instance id.
            fn publisher_of(producer: ::peppygen::ProducerRef) -> Publisher {
                Publisher {
                    core_node: producer.core_node,
                    instance_id: producer.instance_id,
                }
            }

            /// A message of transforms as the tree takes it, field for field.
            fn moving_message(message: $link::transforms::Message) -> MovingMessage {
                MovingMessage {
                    timestamp: message.timestamp,
                    transforms: $crate::__transform_records!(message.transforms => TransformRecord),
                    start_timestamp: message.start_timestamp,
                }
            }

            /// A message of static_transforms as the tree takes it, field for field.
            fn static_message(message: $link::static_transforms::Message) -> StaticMessage {
                StaticMessage {
                    transforms: $crate::__transform_records!(message.transforms => TransformRecord),
                }
            }

            let mut moving = $link::transforms::subscribe(runner).await?;
            let mut fixed = $link::static_transforms::subscribe(runner).await?;
            let moving_stopped = runner.cancellation_token().clone();
            let fixed_stopped = moving_stopped.clone();
            $crate::__private::tokio::spawn($crate::robot_tree::follow_moving(
                tree.clone(),
                async move { moving_stopped.cancelled().await },
                async move || {
                    let received = moving.next().await?;
                    Ok::<_, ::peppygen::Error>(
                        received.map(|(producer, message)| {
                            (publisher_of(producer), moving_message(message))
                        }),
                    )
                },
            ));
            $crate::__private::tokio::spawn($crate::robot_tree::follow_static(
                tree,
                async move { fixed_stopped.cancelled().await },
                async move || {
                    let received = fixed.next().await?;
                    Ok::<_, ::peppygen::Error>(
                        received.map(|(producer, message)| {
                            (publisher_of(producer), static_message(message))
                        }),
                    )
                },
            ));
            Ok(())
        }
    };
}

/// Declares the payload of a message of transforms as a node's emitted
/// transforms topic carries it.
///
/// Input: the node's generated module of the topic, as in
/// `use peppygen::emitted_topics::transforms::transforms;` then
/// `control_core::transforms_payload!(transforms);`.
///
/// Emits `pub(crate) fn payload(message: MovingMessage) ->
/// peppygen::Result<peppylib::Payload>`, the message's records field for field
/// as the topic's items, built by the topic's `build_message`.
///
/// Needs: in the topic's module, the generated `MessageTransformsItem` and
/// `build_message`; the node's dependencies `peppygen` and `peppylib` under
/// those names, as the paths `::peppygen` and `::peppylib` name them where the
/// macro expands.
#[macro_export]
macro_rules! transforms_payload {
    ($topic:ident) => {
        /// `message` as the transforms topic carries it.
        pub(crate) fn payload(
            message: $crate::__private::frame_tree::MovingMessage,
        ) -> ::peppygen::Result<::peppylib::Payload> {
            let $crate::__private::frame_tree::MovingMessage {
                timestamp,
                transforms: records,
                start_timestamp,
            } = message;
            $topic::build_message(
                timestamp,
                $crate::__transform_records!(records => $topic::MessageTransformsItem),
                start_timestamp,
            )
        }
    };
}

/// Declares the payload of a message of static transforms as a node's
/// emitted static_transforms topic carries it.
///
/// Input: the node's generated module of the topic, as in
/// `use peppygen::emitted_topics::transforms::static_transforms;` then
/// `control_core::static_transforms_payload!(static_transforms);`.
///
/// Emits `pub(crate) fn static_payload(message: StaticMessage) ->
/// peppygen::Result<peppylib::Payload>`, the message's records field for
/// field as the topic's items, built by the topic's `build_message`.
///
/// Needs: in the topic's module, the generated `MessageTransformsItem` and
/// `build_message`; the node's dependencies `peppygen` and `peppylib` under
/// those names, as the paths `::peppygen` and `::peppylib` name them where the
/// macro expands.
#[macro_export]
macro_rules! static_transforms_payload {
    ($topic:ident) => {
        /// `message` as the static_transforms topic carries it.
        pub(crate) fn static_payload(
            message: $crate::__private::frame_tree::StaticMessage,
        ) -> ::peppygen::Result<::peppylib::Payload> {
            let $crate::__private::frame_tree::StaticMessage {
                transforms: records,
            } = message;
            $topic::build_message($crate::__transform_records!(
                records => $topic::MessageTransformsItem
            ))
        }
    };
}

/// The records of `$records` as `$item`s, field for field: frame_tree's
/// [`TransformRecord`](frame_tree::TransformRecord) and each generated topic's
/// item of transforms hold the same four fields, and each topic generates an
/// item type of its own.
#[doc(hidden)]
#[macro_export]
macro_rules! __transform_records {
    ($records:expr => $($item:ident)::+) => {
        $records
            .into_iter()
            .map(|t| $($item)::+ {
                frame: t.frame,
                child_frame: t.child_frame,
                position: t.position,
                orientation: t.orientation,
            })
            .collect()
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{SystemTime, UNIX_EPOCH};

    use frame_tree::arithmetic::IDENTITY;
    use frame_tree::{TransformErrorReason, TransformRecord};

    use crate::geometry::{Point, Pose, Twist};

    use crate::node_clock::TickFeed;
    use node_test_support::Logged;

    const WINDOW: Duration = Duration::from_secs(10);
    const WAIT: Duration = Duration::from_secs(5);
    const NANOS_PER_SECOND: u64 = 1_000_000_000;
    /// The time on the runtime's paused clock a test grants a task to end. The runtime moves
    /// that clock only once every task waits, so it runs out at once for a task that waits
    /// on, and never for one that ends.
    const TO_END: Duration = Duration::from_secs(1);

    fn backbone() -> Publisher {
        Publisher {
            core_node: "core".into(),
            instance_id: "backbone".into(),
        }
    }

    fn initializer() -> Publisher {
        Publisher {
            core_node: "core".into(),
            instance_id: "init_inst".into(),
        }
    }

    fn frame(name: &str) -> FrameName {
        FrameName::parse(name).expect("a frame name")
    }

    fn nanos(seconds: u64) -> u64 {
        seconds * NANOS_PER_SECOND
    }

    fn stamp(seconds: u64) -> Stamp {
        Stamp::from_nanos(nanos(seconds))
    }

    fn time(seconds: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(seconds)
    }

    /// An empty tree on a simulation clock that reads `seconds`, and the feed of the
    /// clock's ticks.
    fn tree_at(seconds: u64) -> (Arc<RobotTree>, TickFeed) {
        let (clock, ticks) = NodeClock::simulation();
        ticks.tick(nanos(seconds));
        let tree = RobotTree::new(WINDOW, clock).expect("a window above 0");
        (Arc::new(tree), ticks)
    }

    /// The arm link `x` m along the base link's x, measured at `seconds`.
    fn arm_at(seconds: u64, x: f64) -> MovingMessage {
        MovingMessage {
            timestamp: time(seconds),
            transforms: vec![TransformRecord::new(
                "base_link",
                "arm",
                [x, 0.0, 0.0],
                IDENTITY,
            )],
            start_timestamp: time(1),
        }
    }

    /// The camera fixed 1 m above the arm link.
    fn camera_on_the_arm() -> StaticMessage {
        StaticMessage {
            transforms: vec![TransformRecord::new(
                "arm",
                "camera",
                [0.0, 0.0, 1.0],
                IDENTITY,
            )],
        }
    }

    async fn camera_at(
        tree: &RobotTree,
        time: LookupTime,
        timeout: Duration,
    ) -> Result<Found, LookupError> {
        tree.lookup_within(&frame("base_link"), &frame("camera"), time, timeout)
            .await
    }

    /// A lookup of the camera at `seconds` within `WAIT`, on a task of its own.
    fn waiting_for_the_camera_at(
        tree: &Arc<RobotTree>,
        seconds: u64,
    ) -> tokio::task::JoinHandle<Result<Found, LookupError>> {
        let tree = Arc::clone(tree);
        tokio::spawn(async move { camera_at(&tree, LookupTime::At(stamp(seconds)), WAIT).await })
    }

    /// Whether `waiting` still waits once every other task waits.
    async fn still_waits<T>(waiting: &mut tokio::task::JoinHandle<T>) -> bool {
        tokio::time::timeout(TO_END, waiting).await.is_err()
    }

    /// What `waiting` ends with, which it must end with before every other task waits.
    async fn ended<T>(waiting: tokio::task::JoinHandle<T>) -> T {
        tokio::time::timeout(TO_END, waiting)
            .await
            .expect("the lookup ends")
            .expect("the lookup's task ends without a panic")
    }

    fn position(found: Result<Found, LookupError>) -> [f64; 3] {
        found.expect("a lookup that succeeds").placement.position()
    }

    fn is_extrapolation_of_the_arm(failure: &Result<Found, LookupError>) -> bool {
        matches!(
            failure,
            Err(LookupError::Extrapolation { transform, .. }) if transform.child == frame("arm")
        )
    }

    /// The point at the camera's origin, in the camera frame at `timestamp`, or at the latest
    /// time for none.
    fn camera_origin(timestamp: Option<SystemTime>) -> Stamped<Point> {
        Stamped::parse(
            "camera",
            timestamp,
            Point::parse([0.0; 3]).expect("a point"),
        )
        .expect("a stamped point")
    }

    // A point is placed where its frame stood at its time, and at the newest stamp of the chain
    // for no timestamp, as Nav2 places a goal at its stamp; the Unix epoch is a time like any
    // other, which the tree does not hold.
    #[tokio::test(start_paused = true)]
    async fn a_point_is_placed_where_its_frame_stood_at_its_time() {
        let (tree, _ticks) = tree_at(21);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(18, 0.5))
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(20, 0.9))
            .expect("taken");
        let base = frame("base_link");
        let then = tree
            .place(&camera_origin(Some(time(18))), &base, Duration::ZERO)
            .await;
        assert_eq!(then.expect("placed").value.position(), [0.5, 0.0, 1.0]);
        let latest = tree
            .place(&camera_origin(None), &base, Duration::ZERO)
            .await;
        assert_eq!(latest.expect("placed").value.position(), [0.9, 0.0, 1.0]);
        let unknown = Stamped::parse(
            "gripper",
            Some(time(18)),
            Point::parse([0.0; 3]).expect("a point"),
        )
        .expect("a stamped point");
        assert!(matches!(
            tree.place(&unknown, &base, Duration::ZERO).await,
            Err(PlaceError::Lookup(LookupError::UnknownFrame { .. }))
        ));
        for before in [time(5), UNIX_EPOCH] {
            assert!(matches!(
                tree.place(&camera_origin(Some(before)), &base, Duration::ZERO)
                    .await,
                Err(PlaceError::Lookup(LookupError::Extrapolation { .. }))
            ));
        }
    }

    // A robot-frame point stamped before the base moves names the same place on the floor after
    // it: it is placed through the root of its frame's chain, odom; one at the latest time stands
    // where the robot frame stands then.
    #[tokio::test(start_paused = true)]
    async fn a_robot_frame_point_from_before_a_base_move_keeps_its_place_on_the_floor() {
        let (tree, _ticks) = tree_at(21);
        let base_at = |seconds, x| MovingMessage {
            transforms: vec![TransformRecord::new(
                "odom",
                "base_footprint",
                [x, 0.0, 0.0],
                IDENTITY,
            )],
            ..arm_at(seconds, x)
        };
        tree.take_moving(&backbone(), &base_at(18, 0.0))
            .expect("taken");
        tree.take_moving(&backbone(), &base_at(20, 1.0))
            .expect("taken");
        let base = frame("base_footprint");
        let ahead = |timestamp| {
            Stamped::parse(
                "base_footprint",
                timestamp,
                Point::parse([1.0, 0.0, 0.0]).unwrap(),
            )
            .unwrap()
        };
        let before = tree
            .place(&ahead(Some(time(18))), &base, Duration::ZERO)
            .await;
        assert_eq!(
            before.as_ref().expect("placed").value.position(),
            [0.0, 0.0, 0.0]
        );
        assert_eq!(before.map(|placed| placed.time), Ok(Some(stamp(20))));
        let latest = tree.place(&ahead(None), &base, Duration::ZERO).await;
        assert_eq!(latest.expect("placed").value.position(), [1.0, 0.0, 0.0]);
        assert!(matches!(
            tree.place(&ahead(Some(time(5))), &base, Duration::ZERO)
                .await,
            Err(PlaceError::Lookup(LookupError::Extrapolation { .. }))
        ));
    }

    // A value is placed in the root of its frame's chain where its frame stood at its time, and
    // comes back stamped in that root at the latest time; a frame with no parent is its own
    // root, and a frame the tree does not know is refused.
    #[tokio::test(start_paused = true)]
    async fn a_value_is_placed_in_the_root_of_its_frames_chain_at_its_time() {
        let (tree, _ticks) = tree_at(21);
        let base_at = |seconds, x| MovingMessage {
            transforms: vec![TransformRecord::new(
                "odom",
                "base_footprint",
                [x, 0.0, 0.0],
                IDENTITY,
            )],
            ..arm_at(seconds, x)
        };
        tree.take_moving(&backbone(), &base_at(18, 0.5))
            .expect("taken");
        tree.take_moving(&backbone(), &base_at(20, 1.0))
            .expect("taken");
        let ahead = |frame: &str| {
            Stamped::parse(
                frame,
                Some(time(18)),
                Point::parse([1.0, 0.0, 0.0]).unwrap(),
            )
            .unwrap()
        };
        let in_odom = tree
            .place_in_root(&ahead("base_footprint"), Duration::ZERO)
            .await
            .expect("placed");
        assert_eq!(in_odom.frame(), &frame("odom"));
        assert_eq!(in_odom.time(), LookupTime::Latest);
        assert_eq!(in_odom.value().position(), [1.5, 0.0, 0.0]);
        let in_itself = tree
            .place_in_root(&ahead("odom"), Duration::ZERO)
            .await
            .expect("placed");
        assert_eq!(in_itself.frame(), &frame("odom"));
        assert_eq!(in_itself.value().position(), [1.0, 0.0, 0.0]);
        assert!(matches!(
            tree.place_in_root(&ahead("gripper"), Duration::ZERO).await,
            Err(PlaceError::Lookup(LookupError::UnknownFrame { .. }))
        ));
    }

    // A value whose placement reaches a coordinate that is not finite is refused as its parse
    // refuses one, with `rejected`; a failed lookup keeps its own kind.
    #[tokio::test(start_paused = true)]
    async fn a_value_placed_past_the_finite_numbers_is_refused_as_its_parse_refuses_it() {
        let (tree, _ticks) = tree_at(21);
        tree.take_static(
            &initializer(),
            &StaticMessage {
                transforms: vec![TransformRecord::new(
                    "base_link",
                    "far",
                    [f64::MAX, 0.0, 0.0],
                    IDENTITY,
                )],
            },
        )
        .expect("taken");
        let beyond =
            Stamped::parse("far", None, Point::parse([f64::MAX, 0.0, 0.0]).unwrap()).unwrap();
        let refused = tree
            .place(&beyond, &frame("base_link"), Duration::ZERO)
            .await
            .expect_err("refused");
        assert_eq!(
            refused.to_string(),
            "a position must be finite: got x inf, y 0, z 0; give a finite number of meters on \
             each axis"
        );
        assert_eq!(refused.failure_kind(), "rejected");
        let in_root = tree.place_in_root(&beyond, Duration::ZERO).await;
        assert_eq!(
            in_root.map_err(|error| error.failure_kind()),
            Err("rejected")
        );
        let unknown = tree
            .place(&beyond, &frame("gripper"), Duration::ZERO)
            .await
            .expect_err("refused");
        assert_eq!(unknown.failure_kind(), "unknown_frame");
    }

    // A lookup across two times goes through the root of the source's chain at the source's
    // time, either time the latest; equal times give the lookup at that time.
    #[tokio::test(start_paused = true)]
    async fn a_lookup_across_two_times_goes_through_the_root_and_equal_times_do_not() {
        let (tree, _ticks) = tree_at(21);
        let base_at = |seconds, x| MovingMessage {
            transforms: vec![TransformRecord::new(
                "odom",
                "base_footprint",
                [x, 0.0, 0.0],
                IDENTITY,
            )],
            ..arm_at(seconds, x)
        };
        tree.take_moving(&backbone(), &base_at(18, 0.0))
            .expect("taken");
        tree.take_moving(&backbone(), &base_at(20, 1.0))
            .expect("taken");
        let base = frame("base_footprint");
        let at = |seconds| LookupTime::At(stamp(seconds));
        let position =
            |found: Result<Found, LookupError>| found.expect("found").placement.position();
        let then_in_now = tree
            .lookup_within_through(&base, LookupTime::Latest, &base, at(18), Duration::ZERO)
            .await;
        assert_eq!(position(then_in_now), [-1.0, 0.0, 0.0]);
        let now_in_then = tree
            .lookup_within_through(&base, at(18), &base, LookupTime::Latest, Duration::ZERO)
            .await;
        assert_eq!(position(now_in_then), [1.0, 0.0, 0.0]);
        let equal = tree
            .lookup_within_through(&base, at(18), &base, at(18), Duration::ZERO)
            .await;
        assert_eq!(position(equal), [0.0, 0.0, 0.0]);
    }

    // A frame the tree does not know, looked up in itself across two times, is the identity at
    // the target's time, so a value in it at a time is placed as it was; in another frame it is
    // refused.
    #[tokio::test(start_paused = true)]
    async fn an_unknown_frame_in_itself_across_two_times_is_the_identity() {
        let (tree, _ticks) = tree_at(21);
        let base = frame("base_footprint");
        let at = |seconds| LookupTime::At(stamp(seconds));
        let now = tree
            .lookup_within_through(&base, LookupTime::Latest, &base, at(18), Duration::ZERO)
            .await
            .expect("the identity");
        assert_eq!(now.placement, frame_tree::Placement::IDENTITY);
        assert_eq!(now.time, None);
        let then = tree
            .lookup_within_through(&base, at(20), &base, at(18), Duration::ZERO)
            .await
            .expect("the identity");
        assert_eq!(then.time, Some(stamp(20)));
        let ahead = Stamped::parse(
            "base_footprint",
            Some(time(18)),
            Point::parse([1.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let placed = tree.place(&ahead, &base, Duration::ZERO).await;
        assert_eq!(placed.expect("placed").value.position(), [1.0, 0.0, 0.0]);
        assert!(matches!(
            tree.place(&ahead, &frame("odom"), Duration::ZERO).await,
            Err(PlaceError::Lookup(LookupError::UnknownFrame { .. }))
        ));
    }

    // Values of one frame at one time are placed by one answer of the tree, each where its frame
    // stood then, and refused whole where one leaves the finite numbers.
    #[tokio::test(start_paused = true)]
    async fn values_of_one_frame_and_one_time_are_placed_together() {
        let (tree, _ticks) = tree_at(21);
        tree.take_static(
            &initializer(),
            &StaticMessage {
                transforms: vec![
                    TransformRecord::new("arm", "camera", [0.0, 0.0, 1.0], IDENTITY),
                    TransformRecord::new("base_link", "far", [f64::MAX, 0.0, 0.0], IDENTITY),
                ],
            },
        )
        .expect("taken");
        tree.take_moving(&backbone(), &arm_at(18, 0.5))
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(20, 0.9))
            .expect("taken");
        let points = |frame: &str, timestamp, positions: &[[f64; 3]]| {
            let points: Vec<Point> = positions
                .iter()
                .map(|p| Point::parse(*p).unwrap())
                .collect();
            Stamped::parse(frame, timestamp, points).unwrap()
        };
        let base = frame("base_link");
        let placed = tree
            .place(
                &points("camera", Some(time(18)), &[[0.0; 3], [1.0, 0.0, 0.0]]),
                &base,
                Duration::ZERO,
            )
            .await
            .expect("placed");
        let positions: Vec<[f64; 3]> = placed.value.iter().map(|p| p.position()).collect();
        assert_eq!(positions, [[0.5, 0.0, 1.0], [1.5, 0.0, 1.0]]);
        let one_past = points("far", None, &[[0.0; 3], [f64::MAX, 0.0, 0.0]]);
        let refused = tree.place(&one_past, &base, Duration::ZERO).await;
        assert_eq!(
            refused.map_err(|error| error.failure_kind()),
            Err("rejected")
        );
    }

    // A pose's orientation and a twist's vectors turn by the place of their frame; a twist does
    // not move with the place's origin.
    #[tokio::test(start_paused = true)]
    async fn a_pose_turns_with_its_frame_and_a_twist_turns_alone() {
        let (tree, _ticks) = tree_at(21);
        let half = std::f64::consts::FRAC_PI_4;
        let quarter_turn = [0.0, 0.0, half.sin(), half.cos()];
        tree.take_static(
            &initializer(),
            &StaticMessage {
                transforms: vec![TransformRecord::new(
                    "base_link",
                    "turned",
                    [1.0, 0.0, 0.0],
                    quarter_turn,
                )],
            },
        )
        .expect("taken");
        let base = frame("base_link");
        let pose = Stamped::parse(
            "turned",
            None,
            Pose::parse([1.0, 0.0, 0.0], quarter_turn).unwrap(),
        )
        .unwrap();
        let placed = tree
            .place(&pose, &base, Duration::ZERO)
            .await
            .expect("placed")
            .value;
        let [x, y, z] = placed.position().position();
        assert!(
            (x - 1.0).abs() < 1e-12 && (y - 1.0).abs() < 1e-12 && z == 0.0,
            "{x} {y} {z}"
        );
        let [qx, qy, qz, qw] = placed.orientation().to_xyzw();
        assert!(
            qx.abs() < 1e-12 && qy.abs() < 1e-12 && (qz - 1.0).abs() < 1e-12 && qw.abs() < 1e-12
        );
        let twist = Stamped::parse(
            "turned",
            None,
            Twist::parse([1.0, 0.0, 0.0], [0.0, 0.0, 0.5]).unwrap(),
        )
        .unwrap();
        let turned = tree
            .place(&twist, &base, Duration::ZERO)
            .await
            .expect("placed")
            .value;
        let [vx, vy, vz] = turned.linear_velocity();
        assert!(
            vx.abs() < 1e-12 && (vy - 1.0).abs() < 1e-12 && vz == 0.0,
            "{vx} {vy} {vz}"
        );
        assert_eq!(turned.angular_velocity(), [0.0, 0.0, 0.5]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_lookup_waits_until_a_message_lets_the_tree_answer_it() {
        let (tree, _ticks) = tree_at(21);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        assert!(matches!(
            camera_at(&tree, LookupTime::At(stamp(21)), Duration::ZERO).await,
            Err(LookupError::Extrapolation { .. })
        ));
        let mut waiting = waiting_for_the_camera_at(&tree, 21);
        assert!(
            still_waits(&mut waiting).await,
            "the lookup waits for the stamp of 21 s"
        );
        tree.take_moving(&backbone(), &arm_at(21, 2.0))
            .expect("taken");
        let found = ended(waiting).await.expect("a lookup that succeeds");
        assert_eq!(found.placement.position(), [2.0, 0.0, 1.0]);
        assert_eq!(found.time, Some(stamp(21)));
        assert_eq!(
            position(camera_at(&tree, LookupTime::At(stamp(20)), Duration::ZERO).await),
            [1.0, 0.0, 1.0]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_lookup_at_the_latest_time_answers_the_newest_stamp_of_the_chain() {
        let (tree, _ticks) = tree_at(21);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(21, 2.0))
            .expect("taken");
        let found = camera_at(&tree, LookupTime::Latest, Duration::ZERO)
            .await
            .expect("a lookup at the latest time");
        assert_eq!(found.placement.position(), [2.0, 0.0, 1.0]);
        assert_eq!(found.time, Some(stamp(21)));
        let fixed = tree
            .lookup_within(
                &frame("arm"),
                &frame("camera"),
                LookupTime::Latest,
                Duration::ZERO,
            )
            .await
            .expect("a static chain");
        assert_eq!(fixed.time, None, "a static chain holds at every time");
    }

    #[tokio::test(start_paused = true)]
    async fn a_lookup_the_tree_cannot_answer_fails_once_the_node_clock_passes_its_wait() {
        let (tree, ticks) = tree_at(21);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        // The lookup starts its wait at 21 s on the node's clock, which then moves on to
        // 1 ns before the wait runs out, then to its end.
        let mut waiting = waiting_for_the_camera_at(&tree, 30);
        assert!(still_waits(&mut waiting).await);
        ticks.tick(nanos(21) + nanos(5) - 1);
        assert!(
            still_waits(&mut waiting).await,
            "the wait runs 5 s of the node's clock"
        );
        ticks.tick(nanos(21) + nanos(5));
        let failure = ended(waiting).await;
        assert!(is_extrapolation_of_the_arm(&failure), "{failure:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_waiting_lookup_ends_with_its_failure_when_the_clock_goes_back_below_its_call() {
        let (_logged, _guard) = Logged::capture();
        let (tree, ticks) = tree_at(1_000);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(999, 1.0))
            .expect("taken");
        let mut waiting = waiting_for_the_camera_at(&tree, 1_001);
        // A step back that stays at or after the call keeps the wait; one below it ends
        // the wait far before the clock reads the deadline again.
        assert!(still_waits(&mut waiting).await);
        ticks.tick(nanos(1_002));
        ticks.tick(nanos(1_000));
        assert!(
            still_waits(&mut waiting).await,
            "the clock reads the call's start, not before it"
        );
        ticks.tick(nanos(1_000) - 1);
        let failure = ended(waiting).await;
        assert!(is_extrapolation_of_the_arm(&failure), "{failure:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn a_lookup_whose_wait_runs_out_looks_a_last_time() {
        let (tree, ticks) = tree_at(21);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        let mut waiting = waiting_for_the_camera_at(&tree, 20);
        assert!(still_waits(&mut waiting).await);
        // The message and the end of the wait come together: the lookup that looks at the
        // end of its wait finds the message.
        ticks.tick(nanos(26));
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        assert_eq!(position(ended(waiting).await), [1.0, 0.0, 1.0]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_moving_stamps_are_dropped_when_the_clock_goes_back_and_the_static_ones_kept() {
        let (_logged, _guard) = Logged::capture();
        let (tree, ticks) = tree_at(100);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        ticks.tick(nanos(101));
        assert_eq!(
            position(camera_at(&tree, LookupTime::At(stamp(20)), Duration::ZERO).await),
            [1.0, 0.0, 1.0]
        );
        // A lookup looks at the clock that went back before it looks in the tree.
        ticks.tick(nanos(50));
        assert!(matches!(
            camera_at(&tree, LookupTime::At(stamp(20)), Duration::ZERO).await,
            Err(LookupError::Extrapolation { .. })
        ));
        let fixed = tree
            .lookup_within(
                &frame("arm"),
                &frame("camera"),
                LookupTime::At(stamp(20)),
                Duration::ZERO,
            )
            .await;
        assert_eq!(position(fixed), [0.0, 0.0, 1.0]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_step_back_and_forward_between_two_looks_drops_the_moving_stamps() {
        let (logged, _guard) = Logged::capture();
        let (tree, ticks) = tree_at(100);
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        // Back to 10 s and on to 200 s, with no message and no lookup between.
        ticks.tick(nanos(10));
        ticks.tick(nanos(200));
        assert!(matches!(
            tree.lookup_within(
                &frame("base_link"),
                &frame("arm"),
                LookupTime::At(stamp(20)),
                Duration::ZERO,
            )
            .await,
            Err(LookupError::Extrapolation { .. })
        ));
        assert_eq!(
            logged.lines_holding(
                "the node's clock went back since the tree last looked at it, and reads \
                 200.000000000 s"
            ),
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_message_looks_at_the_clock_that_went_back_before_the_tree_takes_it() {
        let (_logged, _guard) = Logged::capture();
        let (tree, ticks) = tree_at(100);
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        ticks.tick(nanos(50));
        tree.take_moving(&backbone(), &arm_at(40, 3.0))
            .expect("taken");
        let arm = |seconds| {
            let tree = Arc::clone(&tree);
            async move {
                tree.lookup_within(
                    &frame("base_link"),
                    &frame("arm"),
                    LookupTime::At(stamp(seconds)),
                    Duration::ZERO,
                )
                .await
            }
        };
        assert!(
            arm(20).await.is_err(),
            "the stamp of 20 s went with the clock"
        );
        assert_eq!(position(arm(40).await), [3.0, 0.0, 0.0]);
    }

    #[tokio::test(start_paused = true)]
    async fn two_publishers_of_one_transform_break_the_tree_there() {
        let (tree, _ticks) = tree_at(21);
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        tree.take_moving(&initializer(), &arm_at(20, 1.0))
            .expect("taken");
        let failure = tree
            .lookup_within(
                &frame("base_link"),
                &frame("arm"),
                LookupTime::At(stamp(20)),
                Duration::ZERO,
            )
            .await
            .expect_err("the arm link has two publishers");
        assert!(
            failure.to_string().contains("instance backbone of core")
                && failure.to_string().contains("instance init_inst of core"),
            "{failure}"
        );
    }

    #[test]
    fn a_refused_transform_and_a_message_refused_whole_are_named() {
        let (tree, _ticks) = tree_at(21);
        let mut looped = arm_at(20, 1.0);
        looped.transforms[0].frame = "arm".into();
        assert!(matches!(
            tree.take_moving(&backbone(), &looped),
            Err(Refused::Transforms(refused))
                if refused.len() == 1 && refused[0].reason == TransformErrorReason::SelfTransform
        ));
        tree.take_moving(&backbone(), &arm_at(20, 1.0))
            .expect("taken");
        let old = tree
            .take_moving(&backbone(), &arm_at(5, 1.0))
            .expect_err("a stamp older than the window");
        assert!(old.to_string().contains("\"arm\""), "{old}");
        let mut twice = camera_on_the_arm();
        twice.transforms.push(twice.transforms[0].clone());
        assert!(matches!(
            tree.take_static(&initializer(), &twice),
            Err(Refused::Message(MessageError::RepeatedChild { .. }))
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_message_refused_whole_wakes_no_lookup() {
        let (tree, _ticks) = tree_at(21);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("taken");
        let mut waiting = waiting_for_the_camera_at(&tree, 21);
        assert!(still_waits(&mut waiting).await);
        let woken = tree.taken.subscribe();
        let mut twice = arm_at(21, 1.0);
        twice.transforms.push(twice.transforms[0].clone());
        assert!(tree.take_moving(&backbone(), &twice).is_err());
        assert!(!woken.has_changed().expect("the tree holds the sender"));
        assert!(still_waits(&mut waiting).await);
        tree.take_moving(&backbone(), &arm_at(21, 1.0))
            .expect("taken");
        assert!(woken.has_changed().expect("the tree holds the sender"));
        assert_eq!(position(ended(waiting).await), [1.0, 0.0, 1.0]);
    }

    /// base_footprint `x` m along odom's x, measured at `seconds`, its odometry started at
    /// `start_s`.
    fn base_at(seconds: u64, x: f64, start_s: u64) -> MovingMessage {
        MovingMessage {
            timestamp: time(seconds),
            transforms: vec![TransformRecord::new(
                ODOMETRY_FRAME,
                MOBILE_ROBOT_FRAME,
                [x, 0.0, 0.0],
                IDENTITY,
            )],
            start_timestamp: time(start_s),
        }
    }

    // The robot frame of a mobile base stands in odom where the odometry places it at the time
    // asked, with that time. The tree notes the start of the odometry at the first message of
    // odom to base_footprint and at each new start, and at no other message: a repeated start,
    // another transform, a message the tree refuses whole, or one of another publisher with an
    // older start, which the tree holds beside the first publisher's.
    #[tokio::test(start_paused = true)]
    async fn the_robot_frame_stands_in_odom_where_the_odometry_places_it_since_its_start() {
        let (tree, _ticks) = tree_at(21);
        let mut starts = tree.odometry_starts();
        for (seconds, x) in [(20, 1.0), (21, 3.0)] {
            tree.take_moving(&backbone(), &base_at(seconds, x, 1))
                .expect("taken");
        }
        assert_eq!(*starts.borrow_and_update(), Some(time(1)));
        let placed = tree
            .robot_in_odom(LookupTime::At(stamp(20)), Duration::ZERO)
            .await
            .expect("the robot frame in odom at 20 s");
        assert_eq!(placed.value.position().position(), [1.0, 0.0, 0.0]);
        assert_eq!(placed.time, Some(stamp(20)));
        tree.take_moving(&backbone(), &base_at(21, 3.0, 1))
            .expect("taken");
        tree.take_moving(&backbone(), &arm_at(21, 1.0))
            .expect("taken");
        let mut twice = base_at(21, 1.0, 3);
        twice.transforms.push(twice.transforms[0].clone());
        assert!(tree.take_moving(&backbone(), &twice).is_err());
        assert!(!starts.has_changed().expect("the tree holds the sender"));
        tree.take_moving(&backbone(), &base_at(22, 0.0, 2))
            .expect("taken");
        assert_eq!(*starts.borrow_and_update(), Some(time(2)));
        tree.take_moving(&initializer(), &base_at(21, 0.0, 1))
            .expect("taken");
        tree.take_moving(&backbone(), &base_at(23, 0.0, 2))
            .expect("taken");
        assert!(!starts.has_changed().expect("the tree holds the sender"));
    }

    /// The waker of a wait on the starts of the odometry, which notes at its wake whether the
    /// tree's lock is held.
    struct LockProbe {
        tree: Arc<RobotTree>,
        held_at_wake: std::sync::OnceLock<bool>,
    }

    impl std::task::Wake for LockProbe {
        fn wake(self: Arc<Self>) {
            let held = self.tree.held.try_lock().is_err();
            self.held_at_wake
                .set(held)
                .expect("one new start, one wake");
        }
    }

    // The tree notes a new start of the odometry while it holds its lock, so the starts it
    // notes follow the order of its takes: a wait on the starts wakes while the take that noted
    // the new start holds the tree.
    #[tokio::test(start_paused = true)]
    async fn the_tree_notes_a_new_start_of_the_odometry_under_its_lock() {
        let (tree, _ticks) = tree_at(21);
        let mut starts = tree.odometry_starts();
        let probe = Arc::new(LockProbe {
            tree: Arc::clone(&tree),
            held_at_wake: std::sync::OnceLock::new(),
        });
        let waker = std::task::Waker::from(Arc::clone(&probe));
        let mut changed = std::pin::pin!(starts.changed());
        assert!(
            changed
                .as_mut()
                .poll(&mut std::task::Context::from_waker(&waker))
                .is_pending()
        );
        tree.take_moving(&backbone(), &base_at(20, 1.0, 1))
            .expect("taken");
        assert_eq!(probe.held_at_wake.get(), Some(&true));
    }

    #[tokio::test(start_paused = true)]
    async fn the_followers_take_each_message_and_log_a_run_of_refusals_once() {
        let (logged, _guard) = Logged::capture();
        let (tree, _ticks) = tree_at(21);
        let mut twice = arm_at(20, 1.0);
        twice.transforms.push(twice.transforms[0].clone());
        let mut received = vec![
            Ok(Some((backbone(), twice.clone()))),
            Ok(Some((backbone(), twice))),
            Err("a message that does not decode"),
            Ok(Some((backbone(), arm_at(20, 1.0)))),
            Ok(None),
            Ok(Some((backbone(), arm_at(21, 9.0)))),
        ]
        .into_iter();
        follow_moving(Arc::clone(&tree), std::future::pending(), async || {
            received.next().expect("a receive past the end")
        })
        .await;
        assert_eq!(
            logged.lines_holding(
                "taking transforms from instance backbone of core failing, suppressing repeats"
            ),
            1
        );
        assert_eq!(logged.lines_holding("transforms receive failing"), 1);
        let arm = tree
            .lookup_within(
                &frame("base_link"),
                &frame("arm"),
                LookupTime::Latest,
                Duration::ZERO,
            )
            .await
            .expect("the message of 20 s, and none after the subscription closed");
        assert_eq!(arm.time, Some(stamp(20)));

        let mut fixed = vec![
            Ok::<_, &str>(Some((initializer(), camera_on_the_arm()))),
            Ok(None),
        ]
        .into_iter();
        follow_static(Arc::clone(&tree), std::future::pending(), async || {
            fixed.next().expect("a receive past the end")
        })
        .await;
        assert_eq!(
            position(camera_at(&tree, LookupTime::At(stamp(20)), Duration::ZERO).await),
            [1.0, 0.0, 1.0]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn each_publishers_refusals_are_logged_once_a_run_whatever_the_others_send() {
        let (logged, _guard) = Logged::capture();
        let (tree, _ticks) = tree_at(21);
        // A message stamped before the epoch, which the tree refuses whole.
        let untimely = MovingMessage {
            timestamp: UNIX_EPOCH - Duration::from_nanos(1),
            ..arm_at(20, 1.0)
        };
        let camera = |seconds, x| MovingMessage {
            transforms: vec![TransformRecord::new(
                "base_link",
                "camera",
                [x, 0.0, 0.0],
                IDENTITY,
            )],
            ..arm_at(seconds, x)
        };
        let mut received = (0..3)
            .flat_map(|second| {
                [
                    Ok::<_, &str>(Some((initializer(), untimely.clone()))),
                    Ok(Some((backbone(), camera(10 + second, 1.0)))),
                ]
            })
            .chain([Ok(None)]);
        follow_moving(Arc::clone(&tree), std::future::pending(), async || {
            received.next().expect("a receive past the end")
        })
        .await;
        assert_eq!(
            logged.lines_holding(
                "taking transforms from instance init_inst of core failing, suppressing repeats"
            ),
            1,
            "the backbone's messages leave the initializer's run of refusals"
        );
        assert_eq!(
            logged.lines_holding("taking transforms from instance backbone of core"),
            0
        );
    }

    #[test]
    fn a_followers_future_is_send_so_a_node_spawns_it() {
        fn spawnable(_: impl Future<Output = ()> + Send) {}
        let (tree, _ticks) = tree_at(21);
        spawnable(follow_moving(
            Arc::clone(&tree),
            std::future::pending(),
            async || Ok::<_, String>(None),
        ));
        spawnable(follow_static(tree, std::future::pending(), async || {
            Ok::<_, String>(None)
        }));
    }

    /// A node's own failure kinds.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum NodeKind {
        Rejected,
        Timeout,
    }

    /// A generated member's failure kinds: the node's, and those of a placement.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum MemberKind {
        Rejected,
        Timeout,
        UnknownFrame,
        NoChain,
        Extrapolation,
        BrokenTree,
    }

    impl MemberKind {
        fn parse(name: &str) -> Option<Self> {
            Some(match name {
                "rejected" => Self::Rejected,
                "timeout" => Self::Timeout,
                "unknown_frame" => Self::UnknownFrame,
                "no_chain" => Self::NoChain,
                "extrapolation" => Self::Extrapolation,
                "broken_tree" => Self::BrokenTree,
                _ => return None,
            })
        }

        fn as_str(self) -> &'static str {
            match self {
                Self::Rejected => "rejected",
                Self::Timeout => "timeout",
                Self::UnknownFrame => "unknown_frame",
                Self::NoChain => "no_chain",
                Self::Extrapolation => "extrapolation",
                Self::BrokenTree => "broken_tree",
            }
        }
    }

    crate::member_failure_kinds!(NodeKind { Rejected, Timeout } => MemberKind);

    // A failure of the node reaches a member with the kind of the same name, and a target the
    // tree cannot place with the kind of the placement and a message that names the target, then
    // the cause; a labelled failure keeps its kind and names the label first.
    #[test]
    fn a_failure_reaches_a_member_by_the_kind_of_its_name() {
        let failed = TargetFailure::from(Failure::new(NodeKind::Timeout, "unsettled"));
        assert_eq!(
            failed.for_member(MemberKind::parse),
            (MemberKind::Timeout, "unsettled".to_string())
        );
        let unknown = PlaceError::Lookup(LookupError::UnknownFrame {
            frame: frame("gripper"),
            held: Vec::new(),
        });
        let unplaced = TargetFailure::<NodeKind>::from(Unplaced::of("the target", &unknown));
        assert_eq!(
            unplaced.for_member(MemberKind::parse),
            (MemberKind::UnknownFrame, format!("the target: {unknown}"))
        );
        let refused = PlaceError::Value(GeometryError::NoFrame);
        assert_eq!(
            PlaceKind::of(&refused).of_member(MemberKind::parse),
            MemberKind::Rejected
        );
        assert_eq!(
            Failure::new(NodeKind::Rejected, "too far").labelled("left_arm"),
            Failure::new(NodeKind::Rejected, "left_arm: too far")
        );
    }

    // Each failure of a placement has a kind that PlaceKind::ALL lists, and ALL lists no other:
    // one failure of each kind of a lookup, then a placed value no contract takes.
    #[test]
    fn every_kind_of_a_placement_is_listed_once() {
        use frame_tree::{BrokenTree, HeldStamps, TransformName};
        let transform = TransformName {
            parent: frame("odom"),
            child: frame("base_footprint"),
        };
        let lookups = [
            LookupError::UnknownFrame {
                frame: frame("gripper"),
                held: Vec::new(),
            },
            LookupError::NoChain {
                target_frame: frame("base_link"),
                source_frame: frame("odom"),
            },
            LookupError::Extrapolation {
                transform: transform.clone(),
                requested: LookupTime::At(Stamp::from_nanos(5)),
                held: HeldStamps::Empty,
            },
            LookupError::BrokenTree(BrokenTree::Cycle {
                transforms: vec![transform],
            }),
        ];
        // One failure of each kind of a lookup: a kind the list lacks fails to compile here.
        for lookup in &lookups {
            match lookup {
                LookupError::UnknownFrame { .. }
                | LookupError::NoChain { .. }
                | LookupError::Extrapolation { .. }
                | LookupError::BrokenTree(_) => {}
            }
        }
        let kinds: Vec<PlaceKind> = lookups
            .into_iter()
            .map(PlaceError::Lookup)
            .chain([PlaceError::Value(GeometryError::NoFrame)])
            .map(|error| PlaceKind::of(&error))
            .collect();
        assert_eq!(kinds, PlaceKind::ALL);
        assert_eq!(
            PlaceKind::ALL.map(PlaceKind::name),
            [
                "unknown_frame",
                "no_chain",
                "extrapolation",
                "broken_tree",
                "rejected"
            ]
        );
    }

    // A placer reads a command with no frame in the robot frame, places a value in the robot
    // frame or in another, and a velocity in the robot frame by the place of its frame there.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_placer_places_commands_in_the_robot_frame_or_another() {
        let (tree, _ticks) = tree_at(20);
        tree.take_static(&initializer(), &camera_on_the_arm())
            .expect("the camera's transform");
        tree.take_moving(&backbone(), &arm_at(20, 0.5))
            .expect("the arm's transform");
        let placer = Placer::new(Arc::clone(&tree), frame("base_link"), WAIT);
        assert_eq!(placer.frame_of(None), "base_link");
        assert_eq!(placer.frame_of(Some("camera")), "camera");
        let placed = placer.place(&camera_origin(None)).await.expect("placed");
        assert_eq!(placed.value.position(), [0.5, 0.0, 1.0]);
        let in_arm = placer
            .place_in(&camera_origin(None), &frame("arm"))
            .await
            .expect("placed in the arm");
        assert_eq!(in_arm.value.position(), [0.0, 0.0, 1.0]);
        let turning = Stamped::parse(
            "camera",
            None,
            Twist::parse([1.0, 0.0, 0.0], [0.0, 0.0, 0.5]).unwrap(),
        )
        .unwrap();
        let velocity = placer.place_velocity(&turning).await.expect("placed");
        assert_eq!(velocity, *turning.value());
    }

    // A placed velocity turns by the place of its frame in the robot frame: one in odom, where
    // the base faces a half turn from odom's +x, drives the base backward, and one in a
    // camera's optical frame turns the view's axis, the frame's +z, onto the base's +x, and the
    // frame's +y, down the picture, onto the base's -z.
    #[tokio::test(start_paused = true)]
    async fn a_placed_velocity_turns_by_the_place_of_its_frame_in_the_robot_frame() {
        async fn placed(
            placer: &Placer,
            frame: &str,
            linear: [f64; 3],
            angular: [f64; 3],
        ) -> Twist {
            let velocity = Stamped::parse(frame, None, Twist::parse(linear, angular).unwrap())
                .expect("a stamped twist");
            placer.place_velocity(&velocity).await.expect("placed")
        }
        let assert_near = |found: [f64; 3], expected: [f64; 3]| {
            assert!(
                found
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-12),
                "{found:?} != {expected:?}"
            );
        };
        let (tree, _ticks) = tree_at(20);
        let half_turn = [0.0, 0.0, 1.0, 0.0];
        tree.take_moving(
            &backbone(),
            &MovingMessage {
                timestamp: time(20),
                transforms: vec![TransformRecord::new(
                    "odom",
                    "base_link",
                    [3.0, 0.0, 0.0],
                    half_turn,
                )],
                start_timestamp: time(1),
            },
        )
        .expect("the base's place in odom");
        let optical = [-0.5, 0.5, -0.5, 0.5];
        tree.take_static(
            &initializer(),
            &StaticMessage {
                transforms: vec![TransformRecord::new(
                    "base_link",
                    "camera_optical",
                    [0.2, 0.0, 0.5],
                    optical,
                )],
            },
        )
        .expect("the camera's optical frame");
        let placer = Placer::new(Arc::clone(&tree), frame("base_link"), WAIT);
        let backward = placed(&placer, "odom", [0.3, 0.0, 0.0], [0.0, 0.0, 0.5]).await;
        assert_near(backward.linear_velocity(), [-0.3, 0.0, 0.0]);
        assert_near(backward.angular_velocity(), [0.0, 0.0, 0.5]);
        let viewed = placed(&placer, "camera_optical", [0.0, 0.0, 0.3], [0.0, 0.5, 0.0]).await;
        assert_near(viewed.linear_velocity(), [0.3, 0.0, 0.0]);
        assert_near(viewed.angular_velocity(), [0.0, 0.0, -0.5]);
    }

    #[test]
    fn a_window_of_zero_is_refused() {
        let clock = NodeClock::simulation().0;
        assert!(RobotTree::new(Duration::ZERO, clock).is_err());
    }

    // A node as a publisher of the tree is its core node and its instance id.
    #[test]
    fn a_node_measures_as_its_core_node_and_its_instance() {
        assert_eq!(
            measured_by("botshare_backbone", "backbone_inst"),
            Publisher {
                core_node: "botshare_backbone".to_string(),
                instance_id: "backbone_inst".to_string(),
            }
        );
    }
}
