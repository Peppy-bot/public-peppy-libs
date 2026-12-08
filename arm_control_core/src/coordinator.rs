//! The bimanual coordination loop. Every tick it advances both arms' planners
//! and both grippers to candidate setpoints, governs the whole step
//! against the self-collision model in one call (arms and grippers are one
//! governed configuration), and publishes the governed per-arm setpoints and
//! per-gripper gripper fractions. One loop owns the governor (the single collision
//! model), both planners, and the backbone-executed gripper moves, so everything is
//! always governed together against a consistent configuration, and the
//! governed result is fed back so the next tick chases from where each DOF was
//! actually allowed to go.
//!
//! A robot's lift, when it has one, runs beside the arms ([`crate::lift`]):
//! the loop reads its measurement once each tick, writes whether its sensing
//! reports for the goal handlers ([`crate::lift::LiftStatus`]) and stands
//! each planner on the frame of that position, every governor query of the
//! tick takes it as the mount's position, the lift's command is judged with
//! the arms where the tick governed them, and each report, stamped at the
//! time of the joints it carries, stands on the frame of the lift's newest
//! measurement that counts at or before that time on the runtime clock
//! ([`crate::lift`]). While the lift's sensing is silent with the lift away
//! from its command, the arms are held where they stand and each gripper
//! holds where it was last governed, silent on its wire.
//!
//! An arm whose follower has stopped delivering state is frozen at its held
//! setpoint and its wire goes silent, and the first delivery after the gap
//! re-anchors that setpoint on the measured pose, so a follower that restarts
//! is never handed a target that drifted while nobody could see the arm.
//!
//! A tick whose reading of the runtime clock lies before the last tick's, a
//! clock that stepped back ([`LastTick`]), on the host's time as on the
//! node's clock (a simulation that starts over, a wall clock set back),
//! answers the requests queued for it first, a robot stop that came ending
//! each move cancelled for its reason, then ends every move in flight on the
//! arms and the grippers whose goal was admitted before the step back, failed
//! with `resource_unavailable`, and holds each part as a robot stop holds it.
//! A goal admitted before the step back fails at its start ([`StepBack`]).
//! The lift's window and its run read the same step back.
//!
//! At the start of a tick, the loop also answers the requests of the
//! actions and services ([`CoordinatorRequest`]):
//! - a stop ends every move in flight on both arms;
//! - a plan check asks one arm's planner whether a Cartesian goal has a plan
//!   from where it stands;
//! - the path of an execute_joint_path goal starts on every arm it moves at
//!   once, or fails before any arm moves, and is judged beside the loop
//!   against the self-collision governor, its arms held until the judgment
//!   comes;
//! - a posture goal that completes or ends cancelled asks for the grasp pose
//!   of each arm.

use std::future::Future;
use std::time::{Duration, Instant, SystemTime};

use srs_model::nalgebra::Isometry3;
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{error, info, warn};

use control_core::chase::rate_limited;
use control_core::filters::LowPassFilter;
use control_core::footprint::{Footprint, StampedFlags};
use control_core::loop_time::{LastTick, LoopTime, TickTime};
use control_core::move_slot::{Busy, MoveSlot};
use control_core::node_clock::{RuntimeClock, ns_from_wire};
use control_core::pacer::Pacer;
use control_core::stop_reason::stop_reason;
use control_core::sync::take_newest;
use robot_description::{ArmId, PerArm};
use srs_model::ARM_DOF;

use crate::actions::{ARM_WORDS, busy_refusal};
use crate::failure::{Failure, FailureKind, PathFailure, clock_went_back_failure, stale_failure};
use crate::governor::{GovState, Governor, Guard, GuardAt, PathArms};
use crate::gripper_move::{
    CommandedOpening, GripperGoal, GripperMove, GripperTerminal, MeasuredOpening, end_gripper_move,
    service_gripper_move,
};
use crate::lift::{
    CountedAt, Lift, LiftCheck, LiftCommand, LiftOutputs, LiftSent, LiftState, LiftTick,
    lift_silent_arm_failure, lift_silent_refusal,
};
use crate::liveness::{Admission, Cadence, CadenceChange, Liveness, Readiness, SharedReadiness};
use crate::outputs::{LimbStateSnapshot, Outputs, Publishers};
use crate::path_checks::PathChecks;
use crate::planner::{
    self, Admitted, ArmMoveRequest, Goal, Measurement, Outcome, PathGoal, PathJudgment, PlanCheck,
    Planner, StepBack, Unmeasured, chase_together, clock_now, commit_both, start_path,
};
use crate::robot::{ARMS, arm_name, gripper_name};
use crate::streams::{ArmState, GovernorConfig, GripperCommand, GripperState, LeaderActivity};
use crate::upstream::{Upstream, UpstreamMode};

/// How long [`seed_all`] waits for an arm's first measured state between warnings that
/// the backbone is still blocked, so a silent arm shows in the log while it stalls.
const SEED_WAIT_WARN_PERIOD: Duration = Duration::from_secs(2);

/// One arm's inbound channels into the coordinator: the leading node's arm
/// command stream, its gripper opening command stream, the measured arm state,
/// the measured gripper opening, the accepted-goal queues, and the move slots
/// (one for arm moves, one for gripper moves).
///
/// The two command streams are held as their `watch::Sender`, through which the
/// coordinator both reads the latest (`borrow`) and clears it (`send_replace`)
/// while a move runs on that arm, so a setpoint still in flight when the move was
/// fired cannot re-target the arm (or snap the grippers) when the move ends. The
/// stream listener holds a clone of the same sender and fills it.
pub struct ArmChannels {
    pub command: watch::Sender<Option<Upstream>>,
    pub gripper_command: watch::Sender<Option<GripperCommand>>,
    /// When the arm's and the gripper's leaders last streamed a well-formed
    /// command. A command is followed only while its leader is streaming.
    pub leader: LeaderActivity,
    pub gripper_leader: LeaderActivity,
    pub measured: watch::Receiver<Option<ArmState>>,
    pub gripper: watch::Receiver<Option<GripperState>>,
    pub goals: mpsc::Receiver<Goal>,
    pub move_slot: MoveSlot,
    pub gripper_goals: mpsc::Receiver<GripperGoal>,
    pub gripper_move_slot: MoveSlot,
    /// Whether the arm and the gripper can take a move, written every tick
    /// for the goal handlers, which refuse a goal on a limb whose follower is
    /// stale or has not reported yet, and on a limb the loop holds for the
    /// lift's silence.
    pub readiness: SharedReadiness,
    pub gripper_readiness: SharedReadiness,
}

/// The coordinator's run parameters. A *leading node* that stops streaming is
/// held off by the leader window (`LEADER_STREAMING_WINDOW`):
/// its last command is dropped and the limb holds its governed setpoint. A
/// *follower* that stops delivering has its own limit, `stale_limit` (see
/// [`crate::liveness`]).
pub struct RunConfig {
    pub cycle_period: Duration,
    /// Silence a follower is allowed before its limb is frozen.
    pub stale_limit: Duration,
    /// The rate the followers were launched to report at; a follower running
    /// well under it is warned about ahead of the stale limit.
    pub follower_state_rate_hz: u32,
    /// Cutoff (Hz) for the low-pass on each published desired velocity. `dq` is a
    /// per-tick position difference scaled by `1/dt`, so it amplifies any setpoint noise
    /// by the control rate; filtering it keeps the arm's Kd term from buzzing on a noisy
    /// stream without touching the desired position.
    pub velocity_filter_cutoff_hz: f64,
    /// Which upstream kind this instance follows. Joints mode has no pose_link
    /// peer, so the upstream relay skips the per-tick FK and pose publish.
    pub upstream_mode: UpstreamMode,
    /// On a robot with a base, the readout of base_state's
    /// parts_within_footprint; none on a robot that stands where it is put.
    pub parts: Option<PartsReadout>,
    /// The time the loop runs on: what paces it, and what times its moves,
    /// settles, stale limits and leader windows.
    pub time: LoopTime,
}

/// The readout of base_state's parts_within_footprint the loop records: the
/// base's footprint, and the flags the loop records for the base's loop to
/// read at the timestamp of each base_states.
pub struct PartsReadout {
    pub footprint: Footprint,
    pub flags: StampedFlags,
}

impl PartsReadout {
    /// Record whether every limb stands within the footprint, judged by
    /// `governor` at `arms` and `grippers`, every limb's live measurement, the
    /// mount at `mount`, and stamped with the newest of the arms' times
    /// ([`newest_of`]). A tick with a limb that is not live records nothing, so
    /// the base reads false once the flags' span passes with no live limbs.
    fn record(
        &self,
        governor: &mut Governor,
        arms: Option<PerArm<ArmState, ARMS>>,
        grippers: Option<PerArm<GripperState, ARMS>>,
        mount: &[f64],
    ) {
        let (Some(arms), Some(grippers)) = (arms, grippers) else {
            return;
        };
        let Some(stamp_ns) = ns_from_wire(newest_of(arms.map(|_, arm| arm.timestamp))) else {
            return;
        };
        let measured = GovState::new(
            arms.map(|_, arm| arm.positions),
            grippers.map(|_, gripper| gripper.fraction),
        );
        let within = governor.limbs_within(&self.footprint, &measured, mount);
        self.flags.record(stamp_ns, within);
    }
}

/// The grasp pose of one arm in the robot frame, from the joints it
/// measured, at the time its follower stamped them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredGrasp {
    pub pose: Isometry3<f64>,
    pub timestamp: SystemTime,
}

/// The [`MeasuredGrasp`] of one arm, or why it has no fresh measurement of
/// its joints.
pub(crate) type GraspMeasurement = Result<MeasuredGrasp, Unmeasured>;

/// The time of a report that holds every arm: the newest of their
/// joint-state times, as MoveIt's CurrentStateMonitor stamps the robot state
/// with its latest joint update.
pub(crate) fn newest_of(times: PerArm<SystemTime, ARMS>) -> SystemTime {
    times
        .into_array()
        .into_iter()
        .max()
        .expect("the robot has arms")
}

/// What the limb_motion services, the posture moves and execute_joint_path
/// ask of the loop, answered on the reply channel each carries. A reply that
/// the asker no longer waits for is dropped.
pub enum CoordinatorRequest {
    /// End every planned move in flight on both arms, answering the names of
    /// the limbs whose move was ended.
    Stop {
        reason: String,
        reply: oneshot::Sender<Vec<String>>,
    },
    /// Whether a `move_arm` goal with these fields has a plan from where the
    /// arm stands, or the refusal the goal would get.
    CheckArmMove {
        request: ArmMoveRequest,
        reply: oneshot::Sender<Result<PlanCheck, Failure>>,
    },
    /// The grasp pose of each arm, measured when the loop serves the
    /// request: what a posture result gives when its goal completes or ends
    /// cancelled.
    MeasureGrasps {
        reply: oneshot::Sender<PerArm<GraspMeasurement, ARMS>>,
    },
    /// Start the path of an execute_joint_path goal on every arm it moves at
    /// once, answering that the loop took it, or the failure it ended with
    /// before any arm moved. Its shares report how they end, the failure of
    /// the path's judgment among them, and a stop that comes before the path
    /// starts ends each of them.
    StartPath {
        goal: PathGoal,
        started: oneshot::Sender<Result<(), Failure>>,
    },
}

/// Run the coordination loop, sending through `publishers`. Holds the
/// governor, both planners and `lift`, the lift that carries the arms, none
/// on a robot without one. Runs until `stopped` resolves, the node's stop; a
/// node takes any return as its end.
#[expect(
    clippy::too_many_arguments,
    reason = "one input per producer the loop reads, wired once by the node"
)]
pub async fn run(
    mut publishers: Publishers<impl Outputs>,
    mut governor: Governor,
    mut planners: PerArm<Planner, ARMS>,
    channels: PerArm<ArmChannels, ARMS>,
    mut lift: Option<Lift<impl LiftOutputs>>,
    mut requests: mpsc::Receiver<CoordinatorRequest>,
    mut path_checks: PathChecks,
    governor_config: watch::Receiver<GovernorConfig>,
    config: RunConfig,
    stopped: impl Future<Output = ()>,
) {
    let RunConfig {
        cycle_period,
        stale_limit,
        follower_state_rate_hz,
        velocity_filter_cutoff_hz,
        upstream_mode,
        parts,
        time,
    } = config;
    let mut stopped = std::pin::pin!(stopped);

    // Hold each arm's real pose: wait for the first measured
    // state from both arms, and from the lift, and seed the held setpoints and
    // the lift's command there before publishing.
    let Ok(mut channels) = seed_all(channels, &mut planners, &mut requests, lift.as_mut()).await
    else {
        return;
    };
    let seeded_ns = publishers.clock()().ok();
    if let Some(lift) = lift.as_mut() {
        lift.seed(seeded_ns);
    }
    let mut runtime_ticks = runtime_ticks_from(seeded_ns);
    let mut step_back = StepBack::default();
    info!("bimanual backbone: both arms reporting; governed streaming begins");

    // A gripper's latest measured gripper fraction. `seed_all` gated on each
    // arm's first reading and the watch never reverts to `None`, so the read
    // is infallible from here on.
    let gripper_fraction = |gripper: &watch::Receiver<Option<GripperState>>| {
        gripper
            .borrow()
            .map(|g| g.fraction)
            .expect("seed gated on the first gripper opening")
    };
    // Track the opening the governor published last per gripper, and whether
    // it changed the chase's step: the governed configuration's `prev`, and
    // what a gripper move reads its commanded travel from. Anchored on the
    // measured grippers (here and whenever a gripper idles) so governing always
    // ramps from where the fingers really are; the opening rate is read from
    // the governor, its single owner.
    let mut commanded_grippers =
        PerArm::from_fn(|arm| CommandedOpening::idle(gripper_fraction(&channels[arm].gripper)));
    // In-flight backbone-executed gripper moves, at most one per arm.
    let mut gripper_moves: PerArm<Option<GripperMove>, ARMS> = PerArm::from_fn(|_| None);
    // The effort cap of the last setpoint each gripper got, `None` for no
    // preference and before the first setpoint: what a move that keeps the
    // effort of its gripper relays.
    let mut sent_efforts: PerArm<Option<f64>, ARMS> = PerArm::from_fn(|_| None);

    let dt = cycle_period.as_secs_f64();
    // One low-pass per joint per arm, smoothing the published desired velocity. `node`
    // validates `0 < cutoff < Nyquist` at bringup, a strict superset of what `from_cutoff`
    // rejects, so construction cannot fail: build one filter and copy it per joint (the
    // same bringup-invariant pattern as `Pacer::on(...).expect(...)`).
    let filter = LowPassFilter::from_cutoff(velocity_filter_cutoff_hz, dt)
        .expect("velocity_filter_cutoff_hz is bringup-validated in (0, Nyquist)");
    let mut dq_filters: PerArm<_, ARMS> = PerArm::from_fn(|_| [filter; ARM_DOF]);
    let mut lift_dq_filter = [filter];
    // What each arm's readiness was on the last tick: an arm that turns
    // held for the lift's silence on this one fails its move and holds.
    let mut last_readiness: PerArm<Readiness, ARMS> = PerArm::from_fn(|_| Readiness::Fresh);
    let readout_every = ticks_per_readout(dt);
    let mut tick: u64 = 0;
    let mut pacer =
        Pacer::on(cycle_period, &time).expect("control_rate_hz is asserted > 0 at startup");
    // Both arms are seeded from their first measurement above, which is the
    // anchor a recovery would re-establish, so they start live.
    let (mut arm_liveness, mut gripper_liveness, mut arm_cadence, mut gripper_cadence) = {
        let seeded = time.instants().now();
        let cadence = || Cadence::new(follower_state_rate_hz, seeded);
        (
            PerArm::from_fn(|_| Liveness::seeded(seeded)),
            PerArm::from_fn(|_| Liveness::seeded(seeded)),
            PerArm::from_fn(|_| cadence()),
            PerArm::from_fn(|_| cadence()),
        )
    };
    // The grippers chase their target at the gripper rate exactly as the planner
    // velocity-limits the arm candidates; an idle arm chases nowhere.
    // The chase lands on the target exactly, so a gripper move sees its
    // commanded travel end by equality.
    let chase_gripper = |prev_frac: f64, target: Option<GripperTarget>, rate: f64| -> f64 {
        let target_frac = target.map_or(prev_frac, |t| t.frac);
        if (target_frac - prev_frac).abs() <= rate * dt {
            return target_frac;
        }
        rate_limited(prev_frac, target_frac, rate, dt)
    };
    loop {
        consume_streams_of_busy_arms(&channels);
        apply_controls(&mut governor, &mut planners, *governor_config.borrow());
        // Re-read every tick: the operator retunes this live, and the chase and
        // the governor's own clamp agree on it within the tick.
        let gripper_rate = governor.max_gripper_rate_frac_s();
        let TickTime { now, now_ns } = time.tick_time();
        let clock_went_back_to = runtime_ticks.went_back_to(now_ns);
        if clock_went_back_to.is_some() {
            step_back.read_now();
        }
        // The lift's measurement, read once: every read of the tick, each
        // planner's frame and each governor query, stands on it.
        let lift_tick = lift
            .as_mut()
            .map(|lift| LiftReading::of(lift, now_ns, clock_went_back_to));
        let lift_at = lift_tick.map(|reading| reading.newest.position);
        let mount = lift_at.as_slice();
        for arm in PerArm::<(), ARMS>::ids() {
            let base = planners[arm].base_frame_at(mount);
            planners[arm].stand(&base);
        }
        let lift_held = lift_tick.is_some_and(|reading| reading.holds_arms(governor.d_stop()));

        let gripper_delivered = take_gripper_deliveries(&mut channels);
        let gripper_admission = admit_grippers(
            &mut gripper_liveness,
            &mut gripper_cadence,
            gripper_delivered,
            now,
            stale_limit,
        );
        let tick_state = TickState {
            arm_liveness: &mut arm_liveness,
            arm_cadence: &mut arm_cadence,
            channels: &mut channels,
            planners: &mut planners,
            commanded_grippers: &commanded_grippers,
            requests: &mut requests,
            gripper_moves: &mut gripper_moves,
            path_checks: &mut path_checks,
            lift: lift.as_mut(),
            lift_held,
            clock_went_back_to,
            step_back,
        };
        let arm_admission = admit_and_serve(
            tick_state,
            &gripper_fraction,
            |held| governor.guard_at(held, mount),
            now,
            stale_limit,
        )
        .await;
        let arm_readiness = PerArm::from_fn(|arm| readiness_of(arm_admission[arm], lift_held));
        let gripper_readiness =
            PerArm::from_fn(|arm| readiness_of(gripper_admission[arm], lift_held));
        for arm in PerArm::<(), ARMS>::ids() {
            let channel = &channels[arm];
            channel.readiness.set(arm_readiness[arm]);
            channel.gripper_readiness.set(gripper_readiness[arm]);
        }
        let held = PerArm::from_fn(|arm| {
            (arm_readiness[arm] == Readiness::LiftHeld)
                .then_some(last_readiness[arm] != Readiness::LiftHeld)
        });
        last_readiness = arm_readiness;
        let arm_ticks = advance_arms(
            &mut channels,
            &mut planners,
            arm_admission,
            held,
            step_back,
            now,
        )
        .await;
        let paths = paths_of(PerArm::from_fn(|arm| arm_ticks[arm].on_path));
        let holding: PerArm<_, ARMS> = PerArm::from_fn(|arm| arm_ticks[arm].holds);
        let (arm_candidate, hands) = arm_ticks
            .map(|_, tick| (tick.candidate, tick.streamed_hand))
            .unzip();
        let arm_candidate = chase_together(&planners, arm_candidate);
        let measured_grippers = PerArm::from_fn(|arm| gripper_fraction(&channels[arm].gripper));
        let targets = step_grippers(
            &mut gripper_moves,
            &mut channels,
            &mut commanded_grippers,
            PerArm::from_fn(|arm| MeasuredOpening {
                frac: measured_grippers[arm],
                fresh: gripper_delivered[arm],
            }),
            gripper_readiness,
            lift_held,
            sent_efforts,
            step_back,
            now,
        )
        .await;

        // One governed configuration: the last published setpoints and grippers
        // as `prev`, the rate-limited chases as the candidate. The governor
        // throttles, holds, scans and monitors everything through one barrier.
        let prev = last_governed(&planners, &commanded_grippers);
        let cand = GovState::new(
            arm_candidate,
            PerArm::from_fn(|arm| chase_gripper(prev.grippers[arm], targets[arm], gripper_rate)),
        );
        let measured = measured_config(&channels, &prev, measured_grippers);
        let governed = governor.govern_along(&prev, &cand, &measured, &hands, &paths, mount, dt);
        commanded_grippers = PerArm::from_fn(|arm| {
            CommandedOpening::published(
                governed.grippers[arm],
                prev.grippers[arm],
                cand.grippers[arm],
            )
        });

        // Every arm commits (identity for a stale one, whose candidate was
        // the frozen setpoint), and a stale arm stays silent, so its
        // follower holds its own last setpoint.
        commit_both(&mut planners, &governed.arms);
        // Publish one governed setpoint per arm on its pairing slot; the slot
        // scopes the stream to its paired arm, so the message names no arm.
        for arm in PerArm::<(), ARMS>::ids() {
            let governed_q = governed.arms[arm];
            // Desired velocity is the per-tick position delta; low-pass it per joint so a
            // noisy stream does not drive the arm's Kd term into buzz. The published
            // position (`governed_q`) is untouched, so tracking is unaffected.
            let dq = published_velocity(
                &mut dq_filters[arm],
                &governed_q,
                &prev.arms[arm],
                holding[arm],
                dt,
            );
            if arm_admission[arm] == Admission::Stale {
                continue;
            }
            publishers.arm_setpoint(arm, &governed_q, &dq).await;
        }

        // Publish each active arm's governed opening fraction on its pairing
        // slot (the slot scopes the stream to its paired gripper, so the message
        // names no arm); an idle arm stays silent and its gripper holds its
        // opening.
        for arm in PerArm::<(), ARMS>::ids() {
            if let Some(target) = targets[arm] {
                publishers
                    .gripper_setpoint(arm, commanded_grippers[arm].frac, target.max_effort)
                    .await;
                sent_efforts[arm] = target.max_effort;
            }
        }

        if let (Some(lift), Some(reading)) = (lift.as_mut(), lift_tick) {
            let lift_inputs = LiftInputs {
                governed: &governed,
                measured_arms: &measured,
                reading,
                now_ns,
                clock_went_back: clock_went_back_to.is_some(),
                clock: publishers.clock(),
                dt,
            };
            step_lift(
                lift,
                &mut governor,
                &mut path_checks,
                &mut lift_dq_filter,
                lift_inputs,
            )
            .await;
        }

        // The parts flag of each tick whose limbs are all live, at any lift.
        if let Some(parts) = &parts {
            let (arms, grippers) = live_limbs(&channels, arm_admission, gripper_admission);
            parts.record(&mut governor, arms.transpose(), grippers.transpose(), mount);
        }

        relay_upstream(
            &mut publishers,
            &channels,
            &mut planners,
            lift.as_ref(),
            arm_admission,
            gripper_admission,
            upstream_mode,
        )
        .await;

        // Operator readouts (rate-limited), sharing one cadence: the proximity
        // feed and the whole-robot state snapshot.
        if tick.is_multiple_of(readout_every) {
            // The nearest checked pair's signed distance and link names, live
            // regardless of the governor state, plus the governor's current
            // disposition of the commanded motion.
            if let Some(p) = governor.proximity(&prev, mount) {
                let guard = governor.guard();
                publishers
                    .status(
                        p.distance,
                        p.link_a,
                        p.link_b,
                        guard == Guard::Throttling,
                        guard == Guard::Stopped,
                    )
                    .await;
            }
            // Published only while every limb has a live measurement, so a
            // reader never sees a snapshot the backbone has stopped vouching
            // for; a silent stretch reads as staleness on the consumer's side.
            let gathered = gathered_limbs(&channels, arm_admission, gripper_admission);
            // Read after the measurements it counts ([`CountedAt`]).
            let readout_ns = publishers.clock()().ok();
            let snapshot = gathered.and_then(|gathered| {
                limb_state_snapshot(gathered, &planners, lift.as_ref(), readout_ns)
            });
            if let Some(snapshot) = snapshot {
                publishers.limb_states(&snapshot).await;
                if let (Some(lift), Some(measured)) = (lift.as_mut(), snapshot.lift) {
                    lift.states(snapshot.measured_at, &measured).await;
                }
            }
        }
        tick += 1;
        tokio::select! {
            () = &mut stopped => return,
            _ = pacer.pace() => {}
        }
    }
}

/// The lift's measurement on a tick: the newest, which every read of the
/// tick stands on, and whether its sensing reports, as lift_state defines
/// silence.
#[derive(Clone, Copy)]
struct LiftReading {
    newest: LiftState,
    reporting: bool,
    /// The command the loop sent last.
    commanded: f64,
}

impl LiftReading {
    /// The reading of `lift` this tick, at `now_ns` on the runtime clock,
    /// which went back to `went_back_to` when it lies before the last tick's
    /// reading ([`LastTick::went_back_to`]): the lift's measurements after it go
    /// ([`Lift::clock_went_back`]). The lift's status takes whether it reports
    /// ([`LiftStatus`](crate::lift::LiftStatus)), so a goal's admission reads
    /// what the tick acts on.
    fn of(
        lift: &mut Lift<impl LiftOutputs>,
        now_ns: Option<i64>,
        went_back_to: Option<i64>,
    ) -> Self {
        if let Some(back_ns) = went_back_to {
            lift.clock_went_back(back_ns);
        }
        let newest = lift.read(now_ns);
        let reporting = lift.reporting(now_ns).is_some();
        lift.status().set_reports(reporting);
        Self {
            newest,
            reporting,
            commanded: lift.commanded(),
        }
    }

    /// Whether the loop holds the arms for the lift's silence under a guard
    /// that stops at `d_stop`: the lift is silent, and its last measurement
    /// lies `d_stop` or farther from its last command, so it may still move.
    fn holds_arms(&self, d_stop: f64) -> bool {
        !self.reporting && (self.newest.position - self.commanded).abs() >= d_stop
    }
}

/// The ticks from one proximity readout to the next on a loop of period `dt` (s), at least
/// one: the readout is for human eyes, so it publishes at about 20 Hz, one extra distance
/// query each time.
fn ticks_per_readout(dt: f64) -> u64 {
    (0.05 / dt).round().max(1.0) as u64
}

/// The readiness of a limb its follower's `admission` admits: stale for a
/// stale follower, held for the lift's silence while `lift_held`, and fresh
/// otherwise.
fn readiness_of(admission: Admission, lift_held: bool) -> Readiness {
    match (admission, lift_held) {
        (Admission::Stale, _) => Readiness::Stale,
        (_, true) => Readiness::LiftHeld,
        (Admission::Live | Admission::Reanchor, false) => Readiness::Fresh,
    }
}

/// The loop's state that the first half of a tick reads and writes
/// ([`admit_and_serve`]), borrowed for that half: each arm follower's
/// delivery watchdog and cadence, both arms' channels and planners, the
/// openings the last tick commanded, the requests queued for the loop, the
/// gripper moves in flight, the judgments of joint paths, the lift, whether
/// the loop holds the arms for the lift's silence on this tick, the runtime
/// clock's reading (ns) when the clock went back to it on this tick, and the
/// step back the loop read last ([`StepBack`]).
struct TickState<'a, L> {
    arm_liveness: &'a mut PerArm<Liveness, ARMS>,
    arm_cadence: &'a mut PerArm<Cadence, ARMS>,
    channels: &'a mut PerArm<ArmChannels, ARMS>,
    planners: &'a mut PerArm<Planner, ARMS>,
    commanded_grippers: &'a PerArm<CommandedOpening, ARMS>,
    requests: &'a mut mpsc::Receiver<CoordinatorRequest>,
    gripper_moves: &'a mut PerArm<Option<GripperMove>, ARMS>,
    path_checks: &'a mut PathChecks,
    lift: Option<&'a mut Lift<L>>,
    lift_held: bool,
    clock_went_back_to: Option<i64>,
    step_back: StepBack,
}

/// The first half of a tick at `now`, in its order, ahead of the arms'
/// advance, on the loop's `state`:
/// - admit each arm's follower against `stale_limit`, which re-anchors an
///   arm whose follower recovered on its measured pose ([`admit_arms`]);
/// - answer the queued requests ([`serve_queued`]) ahead of the advance, so a
///   stop ends every move before the planners step it once more, and a plan
///   check or a path that starts plans from where a recovered arm stands, as
///   a move_arm goal its planner takes this tick does;
/// - on a clock that went back, end every move in flight that was admitted
///   before the step back and hold each part
///   ([`end_moves_of_a_clock_gone_back`]), so the moves the arms' planners
///   take from this tick on play from `now`, and keep the judgments of the
///   paths whose shares still wait for them;
/// - judge each path that starts against the guard `guard_at` gives for the
///   limbs where the last tick governed them, a recovered arm re-anchored
///   ([`PathChecks::judge`]);
/// - resume the shares of each path whose judgment came, a path judged again
///   from where its arms stand against the guard `guard_at` gives for the
///   limbs where the last tick governed them ([`PathChecks::resume_judged`]).
///
/// The arms' admissions this tick.
async fn admit_and_serve<L: LiftOutputs>(
    state: TickState<'_, L>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    guard_at: impl Fn(GovState) -> GuardAt,
    now: Instant,
    stale_limit: Duration,
) -> PerArm<Admission, ARMS> {
    let TickState {
        arm_liveness,
        arm_cadence,
        channels,
        planners,
        commanded_grippers,
        requests,
        gripper_moves,
        path_checks,
        lift,
        lift_held,
        clock_went_back_to,
        step_back,
    } = state;
    let arm_admission = admit_arms(
        arm_liveness,
        arm_cadence,
        channels,
        planners,
        now,
        stale_limit,
    );
    let held = last_governed(planners, commanded_grippers);
    let mut judgments = serve_queued(
        requests,
        channels,
        planners,
        lift,
        arm_admission,
        lift_held,
        gripper_moves,
        gripper_fraction,
        step_back,
        now,
    )
    .await;
    if let Some(now_ns) = clock_went_back_to {
        let measured = limbs_measured(channels, arm_admission, gripper_fraction);
        end_moves_of_a_clock_gone_back(planners, gripper_moves, measured, now_ns, step_back, now)
            .await;
        judgments.retain(|judgment| judgment.is_awaited(planners));
    }
    for judgment in judgments {
        path_checks.judge(judgment, guard_at(held));
    }
    let measured = PerArm::from_fn(|arm| seeded_measurement(&channels[arm], arm_admission[arm]));
    path_checks.resume_judged(planners, &measured, guard_at(held), now);
    arm_admission
}

/// Answer every request queued on `requests` ([`serve_request`]), giving
/// the judgments of the paths that start and still wait for them, for the
/// loop to judge: a stop ends the paths started before it among these
/// requests before they are judged. A stop also ends each
/// execute_joint_path goal admitted before it whose path has not started,
/// when the loop takes that goal ([`stop_before_path`],
/// [`stop_unstarted_path`]), as it ends the goals admitted for a limb.
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of the loop a request reads, borrowed from the tick"
)]
async fn serve_queued<L: LiftOutputs>(
    requests: &mut mpsc::Receiver<CoordinatorRequest>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    mut lift: Option<&mut Lift<L>>,
    arm_admission: PerArm<Admission, ARMS>,
    lift_held: bool,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    step_back: StepBack,
    now: Instant,
) -> Vec<PathJudgment> {
    let mut judgments = Vec::new();
    while let Ok(request) = requests.try_recv() {
        let stop = stop_before_path(&request, channels);
        let request = match (request, stop) {
            (CoordinatorRequest::StartPath { goal, started }, Some(reason)) => {
                stop_unstarted_path(goal, started, &reason, channels, planners, arm_admission);
                continue;
            }
            (request, _) => request,
        };
        let judgment = serve_request(
            request,
            channels,
            planners,
            lift.as_deref_mut(),
            arm_admission,
            lift_held,
            gripper_moves,
            gripper_fraction,
            step_back,
            now,
        )
        .await;
        judgments.extend(judgment);
    }
    judgments.retain(|judgment| judgment.is_awaited(planners));
    judgments
}

/// Answer one request:
/// - A stop ends the moves in flight on both arms and on the lift, and the
///   goals admitted but not started; the lift's run ends its goal by its own
///   rule ([`crate::lift::LiftControl::stop`]). The planner ends an arm's move; the gripper's
///   terminal ends a gripper's move. A goal that holds a limb and that the
///   loop has not taken yet is marked on its move slot
///   ([`MoveSlot::stop_unstarted`](control_core::move_slot::MoveSlot::stop_unstarted)),
///   and ends when the loop takes it.
/// - Each goal the stop ends is cancelled, for a reason that names the
///   stop. The answer names each limb whose move in flight, queued goal or
///   admitted goal the loop has not taken the stop ended, once each, in
///   ascending byte order. Each arm
///   whose move had played holds where it stands: its command moves to the
///   joints it measures. Every other setpoint holds where it was last
///   governed.
/// - A check asks the named arm's planner and moves nothing.
/// - A grasp request answers the grasp pose of each arm.
/// - The path of an execute_joint_path goal starts on every arm it moves, or
///   fails before any arm moves ([`start_path`]), as a path does on arms the
///   loop holds for the lift's silence (`lift_held`): the path's judgment is
///   what this gives, for the loop to judge. A path whose action no longer
///   waits for it starts nowhere, and its arms are freed.
///
/// The results, the grasp poses and the measurement a path starts from come
/// from each arm's [`seeded_measurement`] under `arm_admission`.
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of the loop a request reads, borrowed from the tick"
)]
async fn serve_request<L: LiftOutputs>(
    request: CoordinatorRequest,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    lift: Option<&mut Lift<L>>,
    arm_admission: PerArm<Admission, ARMS>,
    lift_held: bool,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
    step_back: StepBack,
    now: Instant,
) -> Option<PathJudgment> {
    match request {
        CoordinatorRequest::Stop { reason, reply } => {
            let reason = stop_reason(&reason);
            info!("stop requested: {reason}");
            let mut stopped = Vec::new();
            let limbs = limbs_measured(channels, arm_admission, gripper_fraction);
            for arm in PerArm::<(), ARMS>::ids() {
                let channel = &mut channels[arm];
                let planner = &mut planners[arm];
                let (measured, measured_frac) = limbs[arm];
                let ends = InFlightEnds {
                    arm: Outcome::Cancelled(reason.clone()),
                    gripper: GripperTerminal::Cancelled(reason.clone()),
                };
                let ended = end_moves_in_flight(
                    arm,
                    planner,
                    &mut gripper_moves[arm],
                    limbs[arm],
                    ends,
                    |_| true,
                    now,
                )
                .await;
                stopped.extend(ended.map(str::to_string));
                while let Ok(goal) = channel.goals.try_recv() {
                    goal.stop(&reason, measured, planner).await;
                    stopped.push(arm_name(arm).to_string());
                }
                while let Ok(goal) = channel.gripper_goals.try_recv() {
                    goal.stop(&reason, measured_frac).await;
                    stopped.push(gripper_name(arm).to_string());
                }
                // Every goal the loop held is ended and its slot freed, so a
                // slot still claimed holds a goal the loop has not taken.
                if channel.move_slot.stop_unstarted(&reason) {
                    stopped.push(arm_name(arm).to_string());
                }
                if channel.gripper_move_slot.stop_unstarted(&reason) {
                    stopped.push(gripper_name(arm).to_string());
                }
            }
            if let Some(lift) = lift
                && stop_lift(lift, &reason).await
            {
                stopped.push(lift.name().to_string());
            }
            stopped.sort_unstable();
            stopped.dedup();
            let _ = reply.send(stopped);
            None
        }
        CoordinatorRequest::CheckArmMove { request, reply } => {
            let arm = request.arm;
            let _ = reply.send(check_arm_move(
                &channels[arm].move_slot,
                &mut planners[arm],
                &request,
            ));
            None
        }
        CoordinatorRequest::MeasureGrasps { reply } => {
            let _ = reply.send(measured_grasps(channels, planners, arm_admission));
            None
        }
        CoordinatorRequest::StartPath { goal, started } => {
            if started.is_closed() {
                return None;
            }
            let path_arms = goal.path.arms.ids().to_vec();
            let measured =
                PerArm::from_fn(|arm| seeded_measurement(&channels[arm], arm_admission[arm]));
            match start_path(planners, goal, &measured, lift_held, step_back) {
                Ok(judgment) => {
                    if started.send(Ok(())).is_ok() {
                        return Some(judgment);
                    }
                    for arm in path_arms {
                        planners[arm].drop_share();
                    }
                    None
                }
                Err(failure) => {
                    let _ = started.send(Err(failure));
                    None
                }
            }
        }
    }
}

/// How the loop ends the moves in flight on an arm and its gripper: the
/// arm's move on `arm`, the gripper's on `gripper`.
struct InFlightEnds {
    arm: Outcome,
    gripper: GripperTerminal,
}

/// End the moves in flight on the limbs of `arm` by `ends`, each move whose
/// claim `ending` takes ([`Admitted`]), reporting where each limb measures,
/// `measured` the arm's joints and `measured_frac` the gripper's opening:
/// the arm's move ([`Planner::end_active`]), the arm holding where it
/// stands once its move played, and the gripper's move
/// ([`end_gripper_move`]), the gripper idle once it ends, its governed
/// opening re-anchored on the opening it measures ([`step_grippers`]). The
/// names of the limbs whose move ended.
async fn end_moves_in_flight(
    arm: ArmId,
    planner: &mut Planner,
    gripper_move: &mut Option<GripperMove>,
    (measured, measured_frac): (Measurement, f64),
    ends: InFlightEnds,
    ending: impl Fn(&Admitted) -> bool,
    now: Instant,
) -> impl Iterator<Item = &'static str> {
    let arm_ended = match planner.move_claim().is_some_and(&ending) {
        true => planner.end_active(ends.arm, measured, now).await,
        false => false,
    };
    let gripper_ended = match gripper_move.take_if(|m| ending(m.claim())) {
        Some(m) => {
            end_gripper_move(m, ends.gripper, measured_frac, now).await;
            true
        }
        None => false,
    };
    [
        arm_ended.then_some(arm_name(arm)),
        gripper_ended.then_some(gripper_name(arm)),
    ]
    .into_iter()
    .flatten()
}

/// The runtime clock went back to `now_ns`, before the last tick's reading
/// ([`LastTick::went_back_to`]), and the tick answered the requests queued
/// for it: every move in flight on the arms and the grippers whose goal was
/// admitted before the step back `step_back` names ends, failed with
/// `resource_unavailable` ([`clock_went_back_failure`]), each part held as
/// the robot stop holds it ([`end_moves_in_flight`]), each limb measuring
/// `measured` ([`limbs_measured`]). A path admitted after the step back,
/// which the tick started, runs on. The loop warns once, naming the limbs
/// whose move, admitted before the step back, ended. The lift's window let
/// go of its measurements after `now_ns` as the tick read the lift
/// ([`LiftReading::of`]), and its run reads the step back on its tick
/// ([`LiftTick::clock_went_back`]). A goal admitted before the step back
/// fails at its start ([`StepBack`]).
async fn end_moves_of_a_clock_gone_back(
    planners: &mut PerArm<Planner, ARMS>,
    gripper_moves: &mut PerArm<Option<GripperMove>, ARMS>,
    measured: PerArm<(Measurement, f64), ARMS>,
    now_ns: i64,
    step_back: StepBack,
    now: Instant,
) {
    let mut ended = Vec::new();
    for arm in PerArm::<(), ARMS>::ids() {
        let ends = InFlightEnds {
            arm: Outcome::Failed(clock_went_back_failure()),
            gripper: GripperTerminal::ClockWentBack,
        };
        ended.extend(
            end_moves_in_flight(
                arm,
                &mut planners[arm],
                &mut gripper_moves[arm],
                measured[arm],
                ends,
                |claim| step_back.admitted_before(claim),
                now,
            )
            .await,
        );
    }
    let ended = if ended.is_empty() {
        "no move admitted before it was in flight".to_string()
    } else {
        format!("the moves of {}, admitted before it, end", ended.join(", "))
    };
    warn!("the runtime clock went back to {now_ns} ns: {ended}");
}

/// The loop's last tick on the runtime clock, from `now_ns`, its reading at
/// the seed.
fn runtime_ticks_from(now_ns: Option<i64>) -> LastTick<i64> {
    let mut runtime_ticks = LastTick::none();
    if let Some(now_ns) = now_ns {
        runtime_ticks.tick(now_ns);
    }
    runtime_ticks
}

/// Each limb's measurement under `arm_admission`, the arm's joints
/// ([`seeded_measurement`]) and the gripper's opening (`gripper_fraction`),
/// as an end of the moves in flight reports them ([`end_moves_in_flight`]).
fn limbs_measured(
    channels: &PerArm<ArmChannels, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_fraction: &impl Fn(&watch::Receiver<Option<GripperState>>) -> f64,
) -> PerArm<(Measurement, f64), ARMS> {
    PerArm::from_fn(|arm| {
        let channel = &channels[arm];
        (
            seeded_measurement(channel, arm_admission[arm]),
            gripper_fraction(&channel.gripper),
        )
    })
}

/// The reason of the stop that came after the admission of the
/// execute_joint_path goal of `request` and before the loop took it: the
/// mark the stop left on the move slot of an arm of the path. `None` for a
/// path that no stop came before, and for a request that starts no path.
fn stop_before_path(
    request: &CoordinatorRequest,
    channels: &PerArm<ArmChannels, ARMS>,
) -> Option<String> {
    let CoordinatorRequest::StartPath { goal, .. } = request else {
        return None;
    };
    goal.path
        .arms
        .ids()
        .iter()
        .find_map(|&arm| channels[arm].move_slot.take_stop())
}

/// End the path of an execute_joint_path goal that a stop came before, for
/// `reason`, which names the stop: each of its arms reports the joints it
/// measures, its arms are freed, and its action learns that the loop took
/// it. A goal whose action no longer waits is dropped.
fn stop_unstarted_path(
    goal: PathGoal,
    started: oneshot::Sender<Result<(), Failure>>,
    reason: &str,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
) {
    if started.is_closed() {
        return;
    }
    let measured = PerArm::from_fn(|arm| seeded_measurement(&channels[arm], arm_admission[arm]));
    goal.stop(reason, &measured, planners);
    let _ = started.send(Ok(()));
}

/// Whether a `move_arm` goal of `request` has a plan from where its arm is
/// commanded, as its planner answers ([`Planner::check_cartesian`]), or the
/// refusal such a goal gets: `precondition_failed` in the holder's words
/// while a holder that is no goal holds the arm's `slot`, read once here.
fn check_arm_move(
    slot: &MoveSlot,
    planner: &mut Planner,
    request: &ArmMoveRequest,
) -> Result<PlanCheck, Failure> {
    if let Some(holder) = slot.held_by() {
        return Err(busy_refusal(Busy::Held(holder), &ARM_WORDS));
    }
    planner.check_cartesian(request)
}

/// End the lift's goals for robot_stop's `reason`: each goal admitted and
/// queued for the loop ends cancelled, the lift measured where it stands
/// last, the run ends its goal by its own rule, and a goal admitted that the
/// loop has not received is marked on the lift's slot, to end when the loop
/// takes it. Whether the stop names the lift.
async fn stop_lift(lift: &mut Lift<impl LiftOutputs>, reason: &str) -> bool {
    let measured = lift.newest().position;
    let mut stopped = false;
    while let Some(goal) = lift.queued() {
        goal.stop(reason, measured).await;
        stopped = true;
    }
    let ran = lift.control().stop(reason);
    let marked = lift.slot().stop_unstarted(reason);
    stopped || ran || marked
}

/// What the lift's step of a tick reads: where the tick governed the arms
/// and grippers and where they measure, the lift's reading, the tick's
/// reading of the runtime clock and whether it went back, the runtime clock
/// the lift's command is stamped on, and the loop's period (s).
struct LiftInputs<'a> {
    governed: &'a GovState,
    measured_arms: &'a GovState,
    reading: LiftReading,
    now_ns: Option<i64>,
    clock_went_back: bool,
    clock: RuntimeClock,
    dt: f64,
}

/// The lift's step of a tick, after the arms are governed:
/// - the goal that arrived, ended cancelled when a stop came before the
///   loop took it ([`MoveSlot::take_stop`]);
/// - the run's tick, with the verdict of its move's judgment once it came;
/// - the judgment the run asks for, against the guard with the limbs where
///   they measure, or the stop of the one that runs;
/// - the command the run wants, judged by the guard with the arms where this
///   tick governed them ([`Governor::guard_lift_step`]), stamped on the runtime
///   clock and sent with the filtered velocity of its step, none of a step of
///   a hold;
/// - what went out, to the run, and the reply of the goal that ends on it.
async fn step_lift<L: LiftOutputs>(
    lift: &mut Lift<L>,
    governor: &mut Governor,
    path_checks: &mut PathChecks,
    velocity_filter: &mut [LowPassFilter; 1],
    inputs: LiftInputs<'_>,
) {
    let LiftInputs {
        governed,
        measured_arms,
        reading,
        now_ns,
        clock_went_back,
        clock,
        dt,
    } = inputs;
    let measured = reading.newest.position;
    let arrived = take_lift_goal(lift, measured).await;
    let step = lift.control().tick(LiftTick {
        now_ns,
        clock_went_back,
        measured: reading.reporting.then_some(reading.newest),
        commanded: reading.commanded,
        arrived,
        verdict: path_checks.lift_verdict(),
    });
    match step.check {
        Some(LiftCheck::Judge { from, to }) => {
            let guard = governor.guard_at(*measured_arms, &[measured]);
            path_checks.judge_lift(guard, from, to, lift.check_spacing());
        }
        Some(LiftCheck::Stop) => path_checks.stop_lift(),
        None => {}
    }
    let sent = match step.command {
        None => None,
        Some(LiftCommand {
            position: wanted,
            holds,
        }) => {
            let from = reading.commanded;
            let command = governor.guard_lift_step(governed, measured, from, wanted, dt);
            let velocity = published_velocity(velocity_filter, &[command], &[from], holds, dt);
            match clock_now(clock) {
                Ok(now) => {
                    lift.setpoint(now, command, velocity[0]).await;
                    lift.command(command);
                    Some(LiftSent { command, wanted })
                }
                Err(e) => {
                    lift.setpoint_unstamped(&e);
                    None
                }
            }
        }
    };
    if let Some(reply) = lift.control().sent(sent)
        && let Err(e) = reply.await
    {
        error!("move_lift end: {e}");
    }
}

/// The goal of the lift that arrived since the last tick, `None` for none
/// and for one a stop came before after its admission, which ends here
/// cancelled for the stop's reason, the lift measured at `measured`.
async fn take_lift_goal(
    lift: &mut Lift<impl LiftOutputs>,
    measured: f64,
) -> Option<crate::lift::LiftGoal> {
    let goal = lift.queued()?;
    match lift.slot().take_stop() {
        Some(reason) => {
            goal.stop(&reason, measured).await;
            None
        }
        None => Some(goal),
    }
}

/// Wipe the streamed command of any arm or gripper a goal holds.
///
/// This drops a setpoint still in flight when the move was fired (the leading node
/// streams at the control rate, so one is almost always queued), so it cannot
/// re-target the arm, or snap the grippers, the moment the move ends and Follow
/// resumes. Streaming and discrete moves are mutually exclusive per
/// limb, so this never drops a command the operator still wants. A holder that
/// is no goal of the limb leaves its stream running.
fn consume_streams_of_busy_arms(channels: &PerArm<ArmChannels, ARMS>) {
    for arm in PerArm::<(), ARMS>::ids() {
        let ch = &channels[arm];
        if ch.move_slot.goal_holds() {
            ch.command.send_replace(None);
        }
        if ch.gripper_move_slot.goal_holds() {
            ch.gripper_command.send_replace(None);
        }
    }
}

/// Apply the commander's latest runtime controls. Cheap no-ops when unchanged;
/// an invalid band or speed is rejected by the setter, keeping the last good
/// value, so a malformed control message cannot disarm the governor.
fn apply_controls(
    governor: &mut Governor,
    planners: &mut PerArm<Planner, ARMS>,
    cfg: GovernorConfig,
) {
    governor.set_enabled(cfg.enabled);
    governor.set_band(cfg.d_stop, cfg.d_safe);
    // The cap lives twice by design: the governor limits streamed hands with
    // it, and the planners step streamed poses with it.
    governor.set_stream_ee_cap(cfg.max_stream_ee_velocity_m_s);
    governor.set_gripper_rate(cfg.max_gripper_rate_frac_s);
    for arm in PerArm::<(), ARMS>::ids() {
        planners[arm].set_max_stream_ee_velocity(cfg.max_stream_ee_velocity_m_s);
    }
}

/// Judge each arm's follower before commanding it.
///
/// A follower that has stopped delivering cannot be vouched for: its limb
/// freezes at the held setpoint and its wire goes silent, so the follower holds
/// its own last setpoint while the operator's stream keeps advancing and the
/// real arm drifts. The first delivery back
/// re-anchors the held setpoint on the measured pose here, as the tick
/// admits the follower and before it serves its requests, so the limb never
/// steps by the drift it accumulated unseen, and a path that starts on that
/// tick is checked and runs from where the arm stands. The per-joint
/// velocity limit in the chase then walks the setpoint back to the
/// operator's command, a tick's step at a time.
///
/// Each delivery counts once, on the tick that judges it: the watch is
/// marked seen here, so a state that arrives later in this tick counts on
/// the next one.
fn admit_arms(
    liveness: &mut PerArm<Liveness, ARMS>,
    cadence: &mut PerArm<Cadence, ARMS>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    now: Instant,
    stale_limit: Duration,
) -> PerArm<Admission, ARMS> {
    PerArm::from_fn(|arm| {
        let delivered = take_arm_delivery(&mut channels[arm].measured);
        report_cadence(arm, "arm", cadence[arm].observe(delivered, now));
        let admission = liveness[arm].admit(delivered, now, stale_limit);
        if admission == Admission::Reanchor {
            warn!("arm follower stream recovered; re-anchoring on the measured pose");
            let measured = channels[arm]
                .measured
                .borrow()
                .expect("seed gated on the first state");
            planners[arm].seed_from_measured(measured.positions);
        }
        admission
    })
}

/// The configuration the last tick governed: each arm's setpoint and each
/// gripper's commanded opening.
fn last_governed(
    planners: &PerArm<Planner, ARMS>,
    grippers: &PerArm<CommandedOpening, ARMS>,
) -> GovState {
    GovState::new(
        PerArm::from_fn(|arm| planners[arm].setpoint()),
        PerArm::from_fn(|arm| grippers[arm].frac),
    )
}

/// Log the delivery cadence of the follower of `arm`'s `limb` crossing the
/// threshold under its declared rate: the signal that the launcher's
/// follower_state_rate_hz is a promise the follower is not keeping, ahead of
/// the stale limit freezing the limb.
fn report_cadence(arm: ArmId, limb: &str, change: Option<CadenceChange>) {
    match change {
        Some(CadenceChange::Degraded {
            delivered,
            expected,
        }) => warn!(
            "{} {limb} follower delivered {delivered} states in the last second, under its \
             declared {expected}",
            arm_name(arm)
        ),
        Some(CadenceChange::Recovered {
            delivered,
            expected,
        }) => {
            info!(
                "{} {limb} follower delivery back to {delivered} of its declared {expected}",
                arm_name(arm)
            )
        }
        None => {}
    }
}

/// Whether the arm follower of `measured` delivered a state since the tick
/// that last judged it, and the mark that this tick has judged it
/// ([`take_newest`]).
fn take_arm_delivery(measured: &mut watch::Receiver<Option<ArmState>>) -> bool {
    let (_, delivered) = take_newest(measured);
    delivered
}

/// Whether each gripper follower delivered an opening since the last tick.
fn take_gripper_deliveries(channels: &mut PerArm<ArmChannels, ARMS>) -> PerArm<bool, ARMS> {
    // One borrow reads the flag and marks the watch seen ([`take_newest`]),
    // so the next tick asks about that tick's delivery. Nothing else updates
    // this watch; the other readers only borrow.
    PerArm::from_fn(|arm| {
        let (_, delivered) = take_newest(&mut channels[arm].gripper);
        delivered
    })
}

/// Judge each gripper follower's delivery, the opening analog of
/// [`admit_arms`] over each gripper's own pairing.
///
/// Gates the upstream relay and a gripper move: a gripper that has stopped
/// delivering goes silent on the leading node's back-channel, and must not pass
/// for a gripper standing still. The governed opening still streams down,
/// because a held gripper holds where the operator put it, while an
/// uncommanded arm drifts away unseen.
fn admit_grippers(
    liveness: &mut PerArm<Liveness, ARMS>,
    cadence: &mut PerArm<Cadence, ARMS>,
    delivered: PerArm<bool, ARMS>,
    now: Instant,
    stale_limit: Duration,
) -> PerArm<Admission, ARMS> {
    PerArm::from_fn(|arm| {
        report_cadence(arm, "gripper", cadence[arm].observe(delivered[arm], now));
        liveness[arm].admit(delivered[arm], now, stale_limit)
    })
}

/// The paths the arms step along this tick, from what each arm's tick
/// stepped along: one path of both arms when every arm steps along its share
/// of it, else each arm's own.
fn paths_of(on_path: PerArm<Option<PathArms>, ARMS>) -> Vec<PathArms> {
    if on_path.iter().all(|path| *path == Some(PathArms::Both)) {
        return vec![PathArms::Both];
    }
    PerArm::<(), ARMS>::ids()
        .filter(|&arm| on_path[arm].is_some())
        .map(PathArms::One)
        .collect()
}

/// Advance both planners to this tick's candidate setpoints and hand bases.
/// The share of a path of an arm whose follower is stale, or that the loop
/// holds for the lift's silence (`lift_held`, `Some` for an arm held, true
/// on the tick it turns held), fails before either arm advances, so it ends
/// the other arm's share of a path of both arms on the same tick; any other
/// move of such an arm fails as its arm ticks ([`tick_arm`]), which admits
/// each arm's goals under the step back `step_back` names.
async fn advance_arms(
    channels: &mut PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    admission: PerArm<Admission, ARMS>,
    lift_held: PerArm<Option<bool>, ARMS>,
    step_back: StepBack,
    now: Instant,
) -> PerArm<planner::Tick, ARMS> {
    for arm in PerArm::<(), ARMS>::ids() {
        if admission[arm] == Admission::Stale {
            planners[arm].fail_path_share(stale_failure());
        } else if lift_held[arm].is_some() {
            planners[arm].fail_path_share(lift_silent_arm_failure());
        }
    }
    let mut ticks = PerArm::from_fn(|_| None);
    for arm in PerArm::<(), ARMS>::ids() {
        let tick = tick_arm(
            &mut channels[arm],
            &mut planners[arm],
            admission[arm],
            lift_held[arm],
            step_back,
            now,
        );
        ticks[arm] = Some(tick.await);
    }
    ticks.transpose().expect("every arm ticked")
}

/// The grippers' step of a tick: serve their moves under each gripper's
/// `readiness` and the step back of the runtime clock `step_back` names
/// ([`service_gripper_moves`]), and resolve each gripper's
/// target ([`gripper_target`]), which this gives. A gripper with none is
/// silent on its wire, so its follower keeps its last setpoint. While the
/// loop holds the limbs for the lift's silence (`lift_held`), each gripper
/// has none, whatever its follower's readiness, and keeps in `commanded` the
/// governed opening the last tick left it; any other gripper with none idles
/// (never commanded, or unpaired), its governed opening re-anchored on the
/// opening it measures.
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of the loop the grippers' step reads, borrowed from the tick"
)]
async fn step_grippers(
    moves: &mut PerArm<Option<GripperMove>, ARMS>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    commanded: &mut PerArm<CommandedOpening, ARMS>,
    measured: PerArm<MeasuredOpening, ARMS>,
    readiness: PerArm<Readiness, ARMS>,
    lift_held: bool,
    sent_efforts: PerArm<Option<f64>, ARMS>,
    step_back: StepBack,
    now: Instant,
) -> PerArm<Option<GripperTarget>, ARMS> {
    service_gripper_moves(
        moves, channels, *commanded, measured, readiness, step_back, now,
    )
    .await;
    let targets = PerArm::from_fn(|arm| {
        gripper_target(&moves[arm], &channels[arm], lift_held, sent_efforts[arm])
    });
    for arm in PerArm::<(), ARMS>::ids() {
        if targets[arm].is_none() && !lift_held {
            commanded[arm] = CommandedOpening::idle(measured[arm].frac);
        }
    }
    targets
}

/// Service both arms' backbone-executed gripper moves: admit a queued goal
/// into a free gripper, and end an in-flight move once its jaws stand still or
/// its settle timeout passes, on cancellation, on a follower gone stale, or
/// on a gripper the loop holds for the lift's silence (`readiness`); a
/// queued goal admitted before the step back `step_back` names fails.
/// `commanded` is the opening the governor published last tick and whether
/// the guard held it: what a move reads its commanded travel from.
async fn service_gripper_moves(
    moves: &mut PerArm<Option<GripperMove>, ARMS>,
    channels: &mut PerArm<ArmChannels, ARMS>,
    commanded: PerArm<CommandedOpening, ARMS>,
    measured: PerArm<MeasuredOpening, ARMS>,
    readiness: PerArm<Readiness, ARMS>,
    step_back: StepBack,
    now: Instant,
) {
    for arm in PerArm::<(), ARMS>::ids() {
        let channel = &mut channels[arm];
        service_gripper_move(
            &mut moves[arm],
            &mut channel.gripper_goals,
            &channel.gripper_move_slot,
            commanded[arm],
            measured[arm],
            readiness[arm],
            step_back,
            now,
        )
        .await;
    }
}

/// The real configuration the governor's measured-state monitor judges against.
/// An arm falls back to its held setpoint if a measurement is momentarily
/// absent (only before the first state, which `seed_all` already gated on), so
/// a gap never reads as a breach.
fn measured_config(
    channels: &PerArm<ArmChannels, ARMS>,
    prev: &GovState,
    grippers: PerArm<f64, ARMS>,
) -> GovState {
    GovState::new(
        PerArm::from_fn(|arm| {
            channels[arm]
                .measured
                .borrow()
                .as_ref()
                .map_or(prev.arms[arm], |m| m.positions)
        }),
        grippers,
    )
}

/// A stale arm reads as nothing to report, whatever the measurement is.
fn live<T>(admission: Admission, read: impl FnOnce() -> Option<T>) -> Option<T> {
    (admission != Admission::Stale).then(read).flatten()
}

/// Every limb's live measurement, as [`live`] reads it: the joint state of
/// each arm and the gripper state of each gripper.
fn live_limbs(
    channels: &PerArm<ArmChannels, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_admission: PerArm<Admission, ARMS>,
) -> (
    PerArm<Option<ArmState>, ARMS>,
    PerArm<Option<GripperState>, ARMS>,
) {
    (
        PerArm::from_fn(|arm| live(arm_admission[arm], || *channels[arm].measured.borrow())),
        PerArm::from_fn(|arm| live(gripper_admission[arm], || *channels[arm].gripper.borrow())),
    )
}

/// The joint state an arm's move results report after the seed: its latest
/// measurement, or [`Unmeasured::Stale`] for a stale arm, as [`live`]
/// reads it. The seed gated on every arm's first measurement, so a live
/// arm always holds one.
fn seeded_measurement(channels: &ArmChannels, admission: Admission) -> Measurement {
    if admission == Admission::Stale {
        return Err(Unmeasured::Stale);
    }
    Ok(channels
        .measured
        .borrow()
        .expect("seed gated on the first state"))
}

/// The grasp pose of each arm after the seed, at the joints of its
/// [`seeded_measurement`] under `arm_admission` and at their time, or why it
/// has none.
fn measured_grasps(
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
) -> PerArm<GraspMeasurement, ARMS> {
    PerArm::from_fn(|arm| {
        seeded_measurement(&channels[arm], arm_admission[arm]).map(|state| MeasuredGrasp {
            pose: planners[arm].root_ee_pose(&state.positions),
            timestamp: state.timestamp,
        })
    })
}

/// The lift's measurement a report of the time `at` carries, on a robot
/// with `lift`, taken by the loop at `now_ns` on the runtime clock: the
/// newest that counts at or before the time `at` counts at ([`CountedAt`]),
/// while the lift's sensing reports at `now_ns`; `None` otherwise, while the
/// clock gives no time, and for an `at` that counts at no time, and the
/// report is not sent. `Some(None)` on a robot with no lift, whose reports
/// carry none whatever the clock reads.
fn lift_for(
    lift: Option<&Lift<impl LiftOutputs>>,
    now_ns: Option<i64>,
    at: SystemTime,
) -> Option<Option<LiftState>> {
    let Some(lift) = lift else {
        return Some(None);
    };
    let now_ns = now_ns?;
    lift.reporting(Some(now_ns))?;
    lift.at_or_before(CountedAt::of(at, now_ns)?).map(Some)
}

/// The limbs' live measurements a readout gathered, at the newest of the arms'
/// joint-state times ([`newest_of`]).
struct Gathered {
    arms: PerArm<ArmState, ARMS>,
    grippers: PerArm<GripperState, ARMS>,
    measured_at: SystemTime,
}

/// Every limb's live measurement as one gathering, or none while a limb is
/// stale or unmeasured: a partial robot is not a snapshot.
fn gathered_limbs(
    channels: &PerArm<ArmChannels, ARMS>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_admission: PerArm<Admission, ARMS>,
) -> Option<Gathered> {
    let (arms, grippers) = live_limbs(channels, arm_admission, gripper_admission);
    let (arms, grippers) = (arms.transpose()?, grippers.transpose()?);
    Some(Gathered {
        measured_at: newest_of(arms.map(|_, arm| arm.timestamp)),
        arms,
        grippers,
    })
}

/// The whole-robot snapshot for the limb_state readout of the limbs
/// `gathered`, taken by the loop at `now_ns` on the runtime clock: the
/// lift's measurement at their time on a robot with `lift` ([`lift_for`]),
/// and the arms' grasp-point poses FK'd from their joints on the frame of
/// that lift. None while there is no lift's measurement to place it.
fn limb_state_snapshot(
    gathered: Gathered,
    planners: &PerArm<Planner, ARMS>,
    lift: Option<&Lift<impl LiftOutputs>>,
    now_ns: Option<i64>,
) -> Option<LimbStateSnapshot> {
    let Gathered {
        arms,
        grippers,
        measured_at,
    } = gathered;
    let lift = lift_for(lift, now_ns, measured_at)?;
    let mount = lift.map(|lift| lift.position);
    Some(LimbStateSnapshot {
        joints: arms.map(|_, arm| arm.positions),
        poses: arms.map(|arm, state| {
            let base = planners[arm].base_frame_at(mount.as_slice());
            planners[arm].root_ee_pose_on(&base, &state.positions)
        }),
        openings: grippers.map(|_, gripper| gripper.fraction),
        lift,
        measured_at,
    })
}

/// Relay every limb's measured state up its leader pairing slot, so the
/// leading node sees the same back-channel a follower gives the backbone. A
/// stale arm's relay goes silent with its setpoint stream, so the leading node
/// gets no measurement of a limb the backbone has stopped vouching for. Each
/// watch is read out before its send, so no borrow guard is held across an
/// await.
async fn relay_upstream(
    publishers: &mut Publishers<impl Outputs>,
    channels: &PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    lift: Option<&Lift<impl LiftOutputs>>,
    arm_admission: PerArm<Admission, ARMS>,
    gripper_admission: PerArm<Admission, ARMS>,
    upstream_mode: UpstreamMode,
) {
    let (arms, grippers) = live_limbs(channels, arm_admission, gripper_admission);
    // Read after the measurements it counts ([`CountedAt`]).
    let now_ns = publishers.clock()().ok();
    // In pose mode the arm back-channel also carries the same measurement as
    // the end-effector pose, FK'd here on the frame of the lift at the arm's
    // measurement ([`lift_for`]), and paused while there is none; joints mode
    // has no pose_link peer, so that work is skipped.
    for arm in PerArm::<(), ARMS>::ids() {
        let Some(m) = arms[arm] else {
            continue;
        };
        publishers.arm_state(arm, &m.positions, &m.velocities).await;
        if upstream_mode != UpstreamMode::Pose {
            continue;
        }
        let Some(at_lift) = lift_for(lift, now_ns, m.timestamp) else {
            continue;
        };
        let mount = at_lift.map(|lift| lift.position);
        let base = planners[arm].base_frame_at(mount.as_slice());
        let pose = planners[arm].root_ee_pose_on(&base, &m.positions);
        publishers.arm_pose(arm, m.timestamp, &pose).await;
    }
    for arm in PerArm::<(), ARMS>::ids() {
        if let Some(g) = grippers[arm] {
            publishers.gripper_state(arm, &g).await;
        }
    }
}

/// All senders on the measured-state channel dropped (its only producer is the
/// state listener task), so no measurement will ever arrive: seeding is abandoned.
struct Shutdown;

/// The failure of every goal that reaches the coordinator while the
/// followers are still silent, and the refusal of a plan check then.
fn seed_failure() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the follower has not reported its first state yet",
    )
}

/// The failure of a goal of the lift that reaches the coordinator before
/// every part has reported: `attempt_failed`, naming the parts `unreported`
/// gives.
fn lift_seed_failure(unreported: &[&str]) -> PathFailure {
    Failure::new(
        FailureKind::AttemptFailed,
        format!(
            "{} not reported a first state yet: retry once each reports",
            match unreported {
                [one] => format!("{one} has"),
                many => format!("{} have", many.join(", ")),
            }
        ),
    )
    .into()
}

/// The parts that have not reported their first state: each arm and gripper
/// of `first` and `second`, in place order, and the lift of `lift_measured`.
fn unreported<'a>(
    first: &ArmChannels,
    second: &ArmChannels,
    lift: Option<(&'a str, &watch::Receiver<Option<LiftState>>)>,
) -> Vec<&'a str> {
    let [first_arm, second_arm] = PerArm::from_fn(|arm| arm).into_array();
    let limbs = [(first, first_arm), (second, second_arm)]
        .into_iter()
        .flat_map(|(channels, arm)| {
            [
                channels.measured.borrow().is_none().then(|| arm_name(arm)),
                channels
                    .gripper
                    .borrow()
                    .is_none()
                    .then(|| gripper_name(arm)),
            ]
        });
    let lift = lift.and_then(|(name, measured)| measured.borrow().is_none().then_some(name));
    limbs.chain([lift]).flatten().collect()
}

/// Wait for every arm's first measured state, every gripper's first gripper
/// fraction and the first measurement of `lift`, then seed each planner's held
/// setpoint from its measured pose (clamped into the joint limits), and give
/// the channels back. One wait over every goal queue: a goal accepted for ANY
/// arm before its follower reports fails with [`seed_failure`], its move slot
/// released, so a silent arm cannot strand another arm's goals, and a goal of
/// the lift fails with `attempt_failed`, naming every part that has not
/// reported ([`lift_seed_failure`]). A stop marks the lift's slot when a goal
/// holds it ([`MoveSlot::stop_unstarted`]) and names the lift then; a goal of
/// the lift that a stop came before ends cancelled for the stop's reason
/// ([`MoveSlot::take_stop`]), the lift measured where it stands, once the
/// lift has reported. Warns
/// periodically while a stream stays silent; `Err(Shutdown)` if a channel
/// closes first.
async fn seed_all(
    channels: PerArm<ArmChannels, ARMS>,
    planners: &mut PerArm<Planner, ARMS>,
    requests: &mut mpsc::Receiver<CoordinatorRequest>,
    mut lift: Option<&mut Lift<impl LiftOutputs>>,
) -> Result<PerArm<ArmChannels, ARMS>, Shutdown> {
    let [first_arm, second_arm] = PerArm::from_fn(|arm| arm).into_array();
    let [mut first, mut second] = channels.into_array();
    let lift_name = lift.as_ref().map(|lift| lift.name().to_string());
    let mut lift_measured = lift.as_ref().map(|lift| lift.measured().clone());
    loop {
        tokio::select! {
            firsts = async {
                wait_for_first(&mut first.measured, arm_name(first_arm), "arm measured state").await?;
                wait_for_first(&mut first.gripper, arm_name(first_arm), "gripper opening").await?;
                wait_for_first(&mut second.measured, arm_name(second_arm), "arm measured state").await?;
                wait_for_first(&mut second.gripper, arm_name(second_arm), "gripper opening").await?;
                match (&mut lift_measured, &lift_name) {
                    (Some(measured), Some(name)) => wait_for_first(measured, name, "measured state").await,
                    _ => Ok(()),
                }
            } => {
                firsts?;
                break;
            }
            Some(goal) = async {
                match lift.as_deref_mut() {
                    Some(lift) => lift.queued_wait().await,
                    None => std::future::pending().await,
                }
            } => {
                let stop = lift.as_deref().and_then(|lift| lift.slot().take_stop());
                let measured = lift_measured.as_ref().and_then(|measured| *measured.borrow());
                if let (Some(reason), Some(measured)) = (stop, measured) {
                    goal.stop(&reason, measured.position).await;
                    continue;
                }
                let lift_reported = lift_name.as_deref().zip(lift_measured.as_ref());
                goal.fail(lift_seed_failure(&unreported(&first, &second, lift_reported))).await;
            }
            Some(goal) = first.goals.recv() => {
                goal.fail(seed_failure(), &planners[first_arm]).await;
            }
            Some(goal) = second.goals.recv() => {
                goal.fail(seed_failure(), &planners[second_arm]).await;
            }
            Some(goal) = first.gripper_goals.recv() => {
                goal.fail(seed_failure()).await;
            }
            Some(goal) = second.gripper_goals.recv() => {
                goal.fail(seed_failure()).await;
            }
            // Nothing moves before the seed, so a stop stops nothing but marks
            // a goal of the lift its slot holds, and a check or a joint path
            // has no held pose to start from. The seed
            // judges no liveness, so no measurement is known to be fresh: a
            // grasp request gets no pose for either arm.
            Some(request) = requests.recv() => match request {
                CoordinatorRequest::Stop { reason, reply } => {
                    let marked = lift
                        .as_deref()
                        .filter(|lift| lift.slot().stop_unstarted(&stop_reason(&reason)))
                        .map(|lift| lift.name().to_string());
                    let _ = reply.send(marked.into_iter().collect());
                }
                CoordinatorRequest::CheckArmMove { reply, .. } => {
                    let _ = reply.send(Err(seed_failure()));
                }
                CoordinatorRequest::MeasureGrasps { reply } => {
                    let unseeded = Err(Unmeasured::NotYet);
                    let _ = reply.send(PerArm::from_fn(|_| unseeded));
                }
                CoordinatorRequest::StartPath { started, .. } => {
                    let _ = started.send(Err(seed_failure()));
                }
            }
        }
    }
    let channels = PerArm::new([first, second]);
    for arm in PerArm::<(), ARMS>::ids() {
        let q0 = channels[arm]
            .measured
            .borrow()
            .expect("gated on first state")
            .positions;
        planners[arm].seed_from_measured(q0);
    }
    Ok(channels)
}

/// Block until `latest` holds its first value, warning every
/// [`SEED_WAIT_WARN_PERIOD`] while the `what` of `part` stays silent;
/// `Err(Shutdown)` if the channel closes first (its listener task died).
async fn wait_for_first<T>(
    latest: &mut watch::Receiver<Option<T>>,
    part: &str,
    what: &str,
) -> Result<(), Shutdown> {
    loop {
        match tokio::time::timeout(SEED_WAIT_WARN_PERIOD, latest.wait_for(Option::is_some)).await {
            Ok(Ok(_)) => return Ok(()),
            Ok(Err(_)) => {
                error!("{part} {what} channel closed before its first value");
                return Err(Shutdown);
            }
            Err(_) => warn!("{part} {what} not reported yet; backbone waiting to stream"),
        }
    }
}

/// Advance one arm's planner to its candidate setpoint for this tick: feed it
/// the measured pose and the latest leader command, and admit any pending move
/// goal. An arm whose follower recovered this tick was re-anchored as the tick
/// admitted it ([`admit_arms`]). Runs only after the seed, which gated on the
/// arm's first measurement.
///
/// An arm the loop holds for the lift's silence (`lift_held`, `Some` while
/// it holds, true on the tick it turns held) follows no leader and takes no
/// goal: on the tick it turns held its move fails and its command sets out
/// for the joints it measures ([`Planner::hold_failing`]), each queued goal
/// is refused with the refusal its admission gives a held limb
/// ([`lift_silent_refusal`]), and its planner steps with no goal queue
/// ([`Planner::step`]). Only an arm the lift does not hold
/// reaches the admission of its goals, under the step back `step_back`
/// names ([`Planner::tick`]).
async fn tick_arm(
    channels: &mut ArmChannels,
    planner: &mut Planner,
    admission: Admission,
    lift_held: Option<bool>,
    step_back: StepBack,
    now: Instant,
) -> planner::Tick {
    // A stale limb holds exactly where it was last governed: its planner does
    // not advance while nobody can see the arm, and a held setpoint needs no
    // hand basis, as there is no streamed motion to cap. A move in that
    // darkness can neither progress nor be verified, so it and any queued goal
    // fail here with no result, freeing the claim each holds and ending each
    // posture share for the posture action that waits on it.
    if admission == Admission::Stale {
        planner.fail_active(stale_failure()).await;
        while let Ok(goal) = channels.goals.try_recv() {
            goal.fail(stale_failure(), planner).await;
        }
        return planner::Tick {
            candidate: planner.setpoint(),
            holds: false,
            streamed_hand: None,
            on_path: None,
        };
    }
    // A plain borrow leaves the delivery unseen: only `admit_arms` marks a
    // delivery seen, so a state that arrived after it judged this arm still
    // counts on the next tick.
    let measured = channels
        .measured
        .borrow()
        .expect("seed gated on the first state");
    if let Some(turned) = lift_held {
        if turned {
            planner
                .hold_failing(lift_silent_arm_failure(), measured.positions)
                .await;
        }
        while let Ok(goal) = channels.goals.try_recv() {
            goal.fail(lift_silent_refusal(), planner).await;
        }
        return planner.step(measured, None, now).await;
    }
    // Read out so no watch borrow guard is held across the await below. A
    // leader that has stopped streaming leaves nothing to follow: its last
    // command is dropped and the limb holds its setpoint.
    let command = channels
        .leader
        .streaming()
        .then(|| *channels.command.borrow())
        .flatten();
    planner
        .tick(
            measured,
            command,
            &mut channels.goals,
            &channels.move_slot,
            step_back,
            now,
        )
        .await
}

/// One arm's resolved tick command: the opening fraction to chase and the
/// effort cap to relay on the pairing setpoint (`None` = no preference, sent
/// as the wire's 0, leaving the follower's configured ceiling in charge).
#[derive(Clone, Copy, Debug, PartialEq)]
struct GripperTarget {
    frac: f64,
    max_effort: Option<f64>,
}

/// The arm's target for this tick: `None` for a gripper the loop holds for
/// the lift's silence (`lift_held`), which holds where it was last governed,
/// as a stop holds it, its leader's stream unfollowed; otherwise an
/// in-flight backbone-executed move owns it, through its chase and its
/// settle alike, so a settling gripper keeps being commanded to the move's
/// target; otherwise the leading node's streamed command drives it;
/// otherwise `None` (idle: before any command, or on an unpaired gripper).
/// `sent_effort` is the effort cap of the last setpoint the gripper got,
/// which a move that keeps the effort of its gripper relays.
fn gripper_target(
    mv: &Option<GripperMove>,
    channels: &ArmChannels,
    lift_held: bool,
    sent_effort: Option<f64>,
) -> Option<GripperTarget> {
    if lift_held {
        return None;
    }
    if let Some(m) = mv {
        return Some(GripperTarget {
            frac: m.target_frac(),
            max_effort: m.effort().relayed(sent_effort),
        });
    }
    channels
        .gripper_leader
        .streaming()
        .then(|| follow_gripper_target(&channels.gripper_command.borrow().clone()))
        .flatten()
}

/// Resolve the streamed target: the latest leader command with its opening
/// clamped into `[0, 1]`, or `None` when none has arrived. The stream is
/// paired to one producer, so there is nothing to arbitrate; the caller hands
/// a stopped producer's command in as `None`, which leaves the gripper holding
/// its setpoint.
fn follow_gripper_target(command: &Option<GripperCommand>) -> Option<GripperTarget> {
    command.as_ref().map(|c| GripperTarget {
        frac: c.opening.clamp(0.0, 1.0),
        max_effort: c.max_effort,
    })
}

/// The published desired velocity: per joint, the tick's position delta scaled to a rate
/// and low-passed. `filters` carries the per-joint state across ticks, so the smoothing is
/// over time, not within a tick. Only the velocity is shaped; the position (`governed_q`)
/// is published as-is.
fn filtered_velocity<const N: usize>(
    filters: &mut [LowPassFilter; N],
    governed_q: &[f64; N],
    prev_q: &[f64; N],
    dt: f64,
) -> [f64; N] {
    std::array::from_fn(|j| filters[j].filter((governed_q[j] - prev_q[j]) / dt))
}

/// The velocity published with one arm's or the lift's setpoint
/// `governed_q`, which the last tick governed to `prev_q`: the filtered rate
/// of that step ([`filtered_velocity`]). A step of a hold (`holds`) moves the
/// command onto a part that stands still, so it asks the part for the
/// filtered rate of no step.
fn published_velocity<const N: usize>(
    filters: &mut [LowPassFilter; N],
    governed_q: &[f64; N],
    prev_q: &[f64; N],
    holds: bool,
    dt: f64,
) -> [f64; N] {
    let step_from = if holds { governed_q } else { prev_q };
    filtered_velocity(filters, governed_q, step_from, dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bringup::{Bringup, NodeEnds, bringup};
    use crate::lift::{LIFT_GOAL_RUNS, LiftControl, LiftGoal, LiftStatus, LiftStep, NoLift};
    use crate::planner::{GoalEnd, Outcome, PlanConfig};
    use crate::robot::postures_of;
    use crate::settle::{ContactGap, Settle};
    use crate::test_support::{
        ARMS_WOULD_MEET, OpenGuard, Refusing, Witness, Witnessed, WitnessedEnd, admitted_lift_move,
        arm_launch, claimed_move_slot, distance_to_segment, gripper_step, lift_at, lift_goal,
        measured_at_setpoints, path_goal_through, plan_config, planner_holding, seen, share_reply,
        standing_at, test_guard, test_settle,
    };
    use arm_fixtures::{
        BOTH_HELD, LEFT, PLATFORM, RIGHT, bundled_arm, description, driven, measured_at, meshes,
        platform_lift,
    };
    use control_core::loop_time::Instants;
    use control_core::move_seconds::MAX_MOVE_DURATION_S;
    use control_core::node_clock::{NodeClock, TickFeed};
    use control_core::port::PortError;
    use control_core::stream_window::SILENT_AFTER_NS;
    use node_test_support::parameters::arms;
    use node_test_support::{Logged, RUNTIME_NS, runtime_clock};
    use robot_description::states;
    use srs_model::JointVec;

    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use control_core::path_timing::RoundedPath;

    use crate::arm_order::ArmOrder;
    use crate::failure::PathFailure;
    use crate::governor::PathBlocked;
    use crate::planner::{PathGuard, ShareReport};
    use crate::types::dual_joints;
    use control_core::positive_finite::PositiveFinite;
    use srs_model::nalgebra::Vector3;

    fn cmd(opening: f64) -> Option<GripperCommand> {
        Some(GripperCommand {
            opening,
            max_effort: None,
        })
    }

    fn target(frac: f64) -> Option<GripperTarget> {
        Some(GripperTarget {
            frac,
            max_effort: None,
        })
    }

    const DT: f64 = 0.01;

    /// Neither arm held for the lift's silence.
    const NOT_HELD: PerArm<Option<bool>, ARMS> = PerArm::new([None, None]);
    // The launchers' cutoff, below the loop's 50 Hz Nyquist, so the filter attenuates.
    const CUTOFF_HZ: f64 = arms::VELOCITY_FILTER_CUTOFF_HZ;

    fn dq_filters() -> [LowPassFilter; ARM_DOF] {
        std::array::from_fn(|_| LowPassFilter::from_cutoff(CUTOFF_HZ, DT).unwrap())
    }

    /// A step of a hold, however long, asks the arm for no velocity, and an
    /// ordinary step for its rate.
    #[test]
    fn a_step_of_a_hold_is_published_with_no_velocity() {
        let prev = [0.0; ARM_DOF];
        let q = [0.07; ARM_DOF];
        let held = published_velocity(&mut dq_filters(), &q, &prev, true, DT);
        assert_eq!(held, [0.0; ARM_DOF]);
        let moved = published_velocity(&mut dq_filters(), &q, &prev, false, DT);
        assert!(
            moved.iter().all(|v| (v - 7.0).abs() < 1e-9),
            "0.07 rad a tick at 100 Hz is 7 rad/s: {moved:?}"
        );
    }

    #[test]
    fn filtered_velocity_differentiates_position_into_a_rate() {
        // A steady position delta of 0.01 rad/tick at 100 Hz is a 1 rad/s velocity; the
        // first tick seeds on that value (no startup transient).
        let mut filters = dq_filters();
        let prev = [0.0; ARM_DOF];
        let q = [0.01; ARM_DOF];
        let dq = filtered_velocity(&mut filters, &q, &prev, DT);
        assert!(
            dq.iter().all(|v| (v - 1.0).abs() < 1e-12),
            "delta/dt is the rate"
        );
    }

    #[test]
    fn filtered_velocity_attenuates_a_noisy_stream() {
        // A jittering position (alternating +/-) makes the raw per-tick velocity swing
        // by +/- (2*amp/dt); the low-pass carries state across ticks and damps it.
        let mut filters = dq_filters();
        let amp = 0.001;
        let mut prev = [0.0; ARM_DOF];
        let mut worst_raw: f64 = 0.0;
        let mut worst_filtered: f64 = 0.0;
        for k in 0..200 {
            let q = [if k % 2 == 0 { amp } else { -amp }; ARM_DOF];
            let raw = (q[0] - prev[0]) / DT;
            let filtered = filtered_velocity(&mut filters, &q, &prev, DT)[0];
            if k > 1 {
                worst_raw = worst_raw.max(raw.abs());
                worst_filtered = worst_filtered.max(filtered.abs());
            }
            prev = q;
        }
        assert!(
            worst_filtered < worst_raw * 0.5,
            "the low-pass more than halves the jitter amplitude ({worst_filtered} vs {worst_raw})"
        );
    }

    #[test]
    fn follow_clamps_the_wire_fraction() {
        // In-range passes through; past-open and negative commands clamp into
        // [0, 1] at this boundary.
        assert_eq!(follow_gripper_target(&cmd(0.5)), target(0.5));
        assert_eq!(follow_gripper_target(&cmd(1.5)), target(1.0));
        assert_eq!(follow_gripper_target(&cmd(-0.5)), target(0.0));
    }

    #[test]
    fn follow_relays_the_effort_cap_unchanged() {
        let command = Some(GripperCommand {
            opening: 0.5,
            max_effort: Some(1.5),
        });
        assert_eq!(
            follow_gripper_target(&command),
            Some(GripperTarget {
                frac: 0.5,
                max_effort: Some(1.5),
            })
        );
    }

    #[test]
    fn follow_stays_idle_without_a_command() {
        assert_eq!(follow_gripper_target(&None), None);
    }

    #[test]
    fn a_consumed_command_holds_the_move_endpoint_until_a_newer_one() {
        // The gripper twin of the arm handoff: while a move_gripper goal holds
        // the arm's move slot, `consume_streams_of_busy_arms` clears the
        // arm's command watch (`send_replace(None)`) every tick, so the
        // gripper follows nothing new and holds the move's endpoint until a
        // command that arrives after the clear. Locks that contract.
        let (tx, rx) = watch::channel(None);

        tx.send_replace(cmd(0.6));
        assert_eq!(
            follow_gripper_target(&rx.borrow()),
            target(0.6),
            "a live streamed opening is followed"
        );

        tx.send_replace(None);
        assert_eq!(
            follow_gripper_target(&rx.borrow()),
            None,
            "a consumed command leaves the gripper holding the move endpoint"
        );

        tx.send_replace(cmd(0.3));
        assert_eq!(
            follow_gripper_target(&rx.borrow()),
            target(0.3),
            "an opening after the move resumes following"
        );
    }

    /// One arm's channels, with its move slot free. The test drives them
    /// through the two senders it also gets: the measured state and the goal
    /// queue.
    fn arm_channels() -> (
        ArmChannels,
        watch::Sender<Option<ArmState>>,
        mpsc::Sender<Goal>,
    ) {
        let (command, _) = watch::channel(None);
        let (gripper_command, _) = watch::channel(None);
        let (measured_tx, measured) = watch::channel(None);
        let (_, gripper) = watch::channel(None);
        let (goal_tx, goals) = mpsc::channel(2);
        let (_, gripper_goals) = mpsc::channel(1);
        let channels = ArmChannels {
            command,
            gripper_command,
            leader: LeaderActivity::on(Instants::Host),
            gripper_leader: LeaderActivity::on(Instants::Host),
            measured,
            gripper,
            goals,
            move_slot: MoveSlot::default(),
            gripper_goals,
            gripper_move_slot: MoveSlot::default(),
            readiness: SharedReadiness::default(),
            gripper_readiness: SharedReadiness::default(),
        };
        (channels, measured_tx, goal_tx)
    }

    /// One arm's channels as [`arm_channels`] gives them, with its move slot
    /// claimed as at a goal's accept, and the claim, which the
    /// goal carries.
    fn claimed_arm_channels() -> (
        ArmChannels,
        watch::Sender<Option<ArmState>>,
        mpsc::Sender<Goal>,
        Admitted,
    ) {
        let (channels, measured_tx, goal_tx) = arm_channels();
        let claim = Admitted::claim(&channels.move_slot).expect("a new slot is free");
        (channels, measured_tx, goal_tx, claim)
    }

    #[tokio::test]
    async fn a_stale_tick_fails_queued_goals_instead_of_parking_them() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, _measured_tx, goal_tx, claim) = claimed_arm_channels();
        let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(1);
        goal_tx
            .send(Goal::posture_share(held, done_tx, claim))
            .await
            .expect("queue the goal");

        let tick = tick_arm(
            &mut channels,
            &mut planner,
            Admission::Stale,
            None,
            StepBack::default(),
            Instant::now(),
        )
        .await;

        let outcome = done_rx.recv().await.expect("a failed goal must report");
        assert_eq!(
            outcome,
            Outcome::Failed(stale_failure().labelled(arm_name(LEFT)))
        );
        assert!(
            !channels.move_slot.is_claimed(),
            "the failure releases the claim"
        );
        assert_eq!(tick.candidate, planner.setpoint(), "a stale arm holds");
        assert!(tick.streamed_hand.is_none(), "a stale arm streams nothing");
    }

    /// A leader's command is followed only while the leader streams: once it
    /// stops, the arm holds its setpoint.
    #[tokio::test]
    async fn a_command_from_a_leader_that_stopped_streaming_is_held_not_followed() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, _goal_tx, _claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        let target = [0.3, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        channels
            .command
            .send_replace(Some(Upstream::Joints(target)));

        let silent = tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            None,
            StepBack::default(),
            Instant::now(),
        )
        .await;
        assert_eq!(silent.candidate, held, "no leader streaming: the arm holds");

        channels.leader.note();
        let streaming = tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            None,
            StepBack::default(),
            Instant::now(),
        )
        .await;
        assert!(
            streaming.candidate[0] > held[0],
            "a streaming leader's command is chased: {:?}",
            streaming.candidate
        );
    }

    /// Each delivery counts once, on the tick that judges it: a state that
    /// arrives after the tick judged its arm, and before the tick commands
    /// that arm, counts on the next tick.
    #[tokio::test]
    async fn a_state_that_arrives_after_its_arm_was_judged_counts_on_the_next_tick() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, _goal_tx, _claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        assert!(take_arm_delivery(&mut channels.measured), "the first state");
        measured_tx.send_replace(Some(standing_at(held)));
        tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            None,
            StepBack::default(),
            Instant::now(),
        )
        .await;
        assert!(
            take_arm_delivery(&mut channels.measured),
            "the next tick counts the state that came after the judge"
        );
        assert!(!take_arm_delivery(&mut channels.measured), "once only");
    }

    /// The state an arm's or a gripper's follower sent last before its
    /// channel closed is a delivery, counted on one tick.
    #[test]
    fn a_followers_last_state_before_its_channel_closes_counts_once() {
        let (mut arm, measured_tx, _goal_tx) = arm_channels();
        measured_tx.send_replace(Some(standing_at([0.0; ARM_DOF])));
        drop(measured_tx);
        assert!(take_arm_delivery(&mut arm.measured), "the arm's last state");
        assert!(!take_arm_delivery(&mut arm.measured), "once only");

        let mut channels = PerArm::from_fn(|_| arm_channels().0);
        let (gripper_tx, gripper) = watch::channel(None);
        channels[LEFT].gripper = gripper;
        gripper_tx.send_replace(Some(GripperState {
            fraction: 0.5,
            effort: 0.0,
            max_effort: 0.0,
        }));
        drop(gripper_tx);
        assert_eq!(
            take_gripper_deliveries(&mut channels),
            PerArm::new([true, false]),
            "the left gripper's last state"
        );
        assert_eq!(
            take_gripper_deliveries(&mut channels),
            PerArm::new([false, false]),
            "once only"
        );
    }

    /// A posture share in flight when its follower goes stale fails at the
    /// first stale tick and frees its arm.
    #[tokio::test]
    async fn a_stale_tick_ends_the_posture_share_in_flight() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, goal_tx, claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(1);
        goal_tx
            .send(Goal::posture_share([0.3; ARM_DOF], done_tx, claim))
            .await
            .expect("queue the goal");

        let start = Instant::now();
        tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            None,
            StepBack::default(),
            start,
        )
        .await;
        assert!(done_rx.try_recv().is_err(), "the share is in flight");
        assert!(channels.move_slot.is_claimed());

        tick_arm(
            &mut channels,
            &mut planner,
            Admission::Stale,
            None,
            StepBack::default(),
            start + Duration::from_millis(100),
        )
        .await;
        let outcome = done_rx.try_recv().expect("the stale tick ends the share");
        assert_eq!(
            outcome,
            Outcome::Failed(stale_failure().labelled(arm_name(LEFT)))
        );
        assert!(
            !channels.move_slot.is_claimed(),
            "the failure releases the claim"
        );
    }

    /// A grasp request measures each arm when the loop serves it, not when
    /// the arm's posture share ended:
    /// - the left share settles at its posture, then the left follower goes
    ///   stale, so the left arm has no fresh measurement;
    /// - the right share fails on a stale follower, then the right follower
    ///   recovers, so the right arm has the grasp pose of its latest joints.
    #[tokio::test]
    async fn a_grasp_request_measures_each_arm_when_it_is_served() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (left, left_measured, left_goals, left_claim) = claimed_arm_channels();
        let (right, right_measured, right_goals, right_claim) = claimed_arm_channels();
        let mut channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        let (done_tx, mut done_rx) = mpsc::channel::<Outcome>(2);
        for (measured, goals, claim) in [
            (&left_measured, &left_goals, left_claim),
            (&right_measured, &right_goals, right_claim),
        ] {
            measured.send_replace(Some(standing_at(held)));
            goals
                .send(Goal::posture_share([0.3; ARM_DOF], done_tx.clone(), claim))
                .await
                .expect("queue the share");
        }

        let start = Instant::now();
        for arm in PerArm::<(), ARMS>::ids() {
            let (arm, planner) = (&mut channels[arm], &mut planners[arm]);
            tick_arm(
                arm,
                planner,
                Admission::Live,
                None,
                StepBack::default(),
                start,
            )
            .await;
        }
        assert!(done_rx.try_recv().is_err(), "both shares are in flight");
        left_measured.send_replace(Some(standing_at([0.3; ARM_DOF])));
        let late = start + Duration::from_secs(3600);
        tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            None,
            StepBack::default(),
            late,
        )
        .await;
        tick_arm(
            &mut channels[RIGHT],
            &mut planners[RIGHT],
            Admission::Stale,
            None,
            StepBack::default(),
            late,
        )
        .await;
        let left_end = done_rx.try_recv().expect("the left share ends");
        assert_eq!(left_end, Outcome::Complete);
        let right_end = done_rx.try_recv().expect("the right share ends");
        assert_eq!(
            right_end,
            Outcome::Failed(stale_failure().labelled(arm_name(RIGHT)))
        );

        let recovered = [0.2, -0.6, 0.1, 1.0, 0.0, 0.0, 0.0];
        right_measured.send_replace(Some(standing_at(recovered)));
        let (reply, answer) = oneshot::channel();
        serve_request(
            CoordinatorRequest::MeasureGrasps { reply },
            &mut channels,
            &mut planners,
            None::<&mut Lift<NoLift>>,
            PerArm::new([Admission::Stale, Admission::Reanchor]),
            false,
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            StepBack::default(),
            late,
        )
        .await;
        let grasps = answer.await.expect("the loop answers the request");
        assert_eq!(grasps[LEFT], Err(Unmeasured::Stale));
        assert_eq!(
            grasps[RIGHT],
            Ok(MeasuredGrasp {
                pose: planners[RIGHT].root_ee_pose(&recovered),
                timestamp: measured_at(),
            })
        );
    }

    /// A stop ends every move in flight, whoever started it, and every goal
    /// admitted but not started yet: each ends cancelled for a reason that
    /// names the stop and the reason of its request. The answer names the
    /// limbs it stopped, the left arm's posture share in flight and the right
    /// arm's queued one, in ascending byte order, and both arms are free
    /// again.
    #[tokio::test]
    async fn a_stop_ends_each_move_cancelled_for_the_stops_reason() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (left, left_measured, left_goals, left_claim) = claimed_arm_channels();
        let (right, right_measured, right_goals, right_claim) = claimed_arm_channels();
        let mut channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        left_measured.send_replace(Some(standing_at(held)));
        right_measured.send_replace(Some(standing_at(held)));
        let (running_tx, mut running) = mpsc::channel::<Outcome>(1);
        left_goals
            .send(Goal::posture_share([0.3; ARM_DOF], running_tx, left_claim))
            .await
            .expect("queue the left share");
        let start = Instant::now();
        tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            None,
            StepBack::default(),
            start,
        )
        .await;
        assert!(running.try_recv().is_err(), "the left share is in flight");
        let (queued_tx, mut queued) = mpsc::channel::<Outcome>(1);
        right_goals
            .send(Goal::posture_share([0.3; ARM_DOF], queued_tx, right_claim))
            .await
            .expect("queue the right share");

        let (reply, answer) = oneshot::channel();
        serve_request(
            CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            },
            &mut channels,
            &mut planners,
            None::<&mut Lift<NoLift>>,
            PerArm::new([Admission::Live, Admission::Live]),
            false,
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            StepBack::default(),
            start,
        )
        .await;
        assert_eq!(
            answer.await.expect("the loop answers the stop"),
            ["left_arm", "right_arm"]
        );
        let stopped = Outcome::Cancelled("stopped: the operator asked".to_string());
        assert_eq!(
            running.try_recv().expect("the move in flight ends"),
            stopped
        );
        assert_eq!(queued.try_recv().expect("the queued goal ends"), stopped);
        assert!(!channels[LEFT].move_slot.is_claimed());
        assert!(!channels[RIGHT].move_slot.is_claimed());
    }

    /// During the seed wait, a grasp request gets no pose for either arm,
    /// also when both arms have measured their joints. Here the grippers
    /// stay silent, so the seed never ends.
    #[tokio::test]
    async fn a_grasp_request_during_the_seed_wait_gets_no_pose() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (mut left, left_measured, _left_goals, _left_claim) = claimed_arm_channels();
        let (mut right, right_measured, _right_goals, _right_claim) = claimed_arm_channels();
        let (_left_gripper, silent) = watch::channel(None);
        left.gripper = silent;
        let (_right_gripper, silent) = watch::channel(None);
        right.gripper = silent;
        left_measured.send_replace(Some(standing_at(held)));
        right_measured.send_replace(Some(standing_at(held)));
        let channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, answer) = oneshot::channel();
        requests_tx
            .send(CoordinatorRequest::MeasureGrasps { reply })
            .await
            .expect("queue the request");

        tokio::select! {
            _ = seed_all(channels, &mut planners, &mut requests, None::<&mut Lift<NoLift>>) => {
                panic!("the seed ended while the grippers are silent");
            }
            grasps = answer => {
                let grasps = grasps.expect("the seed wait answers the request");
                assert_eq!(grasps[LEFT], Err(Unmeasured::NotYet));
                assert_eq!(grasps[RIGHT], Err(Unmeasured::NotYet));
            }
        }
    }

    /// After the seed, an arm's results report its latest measurement while
    /// it delivers, and no measurement once it is stale, whatever it last
    /// measured.
    #[test]
    fn a_stale_arm_reports_no_measurement_and_a_live_arm_its_latest() {
        let (channels, measured_tx, _goal_tx, _claim) = claimed_arm_channels();
        let latest = [0.1, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        measured_tx.send_replace(Some(standing_at(latest)));
        assert_eq!(
            seeded_measurement(&channels, Admission::Live),
            Ok(standing_at(latest))
        );
        assert_eq!(
            seeded_measurement(&channels, Admission::Reanchor),
            Ok(standing_at(latest))
        );
        assert_eq!(
            seeded_measurement(&channels, Admission::Stale),
            Err(Unmeasured::Stale)
        );
    }
    // --- execute_joint_path ------------------------------------------------

    /// Each arm measuring [`BOTH_HELD`].
    fn measuring_held() -> PerArm<Measurement, ARMS> {
        PerArm::from_fn(|arm| Ok(standing_at(BOTH_HELD[arm])))
    }

    const LIVE: PerArm<Admission, ARMS> = PerArm::new([Admission::Live, Admission::Live]);

    /// Both arms' channels, each arm measuring [`BOTH_HELD`] with its move slot
    /// free, the sender of each follower's measured state, and both planners
    /// holding [`BOTH_HELD`].
    fn followed_arms() -> (
        PerArm<ArmChannels, ARMS>,
        PerArm<Follower, ARMS>,
        PerArm<Planner, ARMS>,
    ) {
        let (channels, followers) = PerArm::from_fn(|arm| {
            let (channels, measured_tx, _goals) = arm_channels();
            measured_tx.send_replace(Some(standing_at(BOTH_HELD[arm])));
            (channels, measured_tx)
        })
        .unzip();
        let planners = PerArm::from_fn(|arm| planner_holding(arm, BOTH_HELD[arm]));
        (channels, followers, planners)
    }

    /// Where a follower's measured state comes from.
    type Follower = watch::Sender<Option<ArmState>>;

    /// Both arms' channels and planners as [`followed_arms`] gives them, the
    /// followers' senders dropped.
    fn both_arms() -> (PerArm<ArmChannels, ARMS>, PerArm<Planner, ARMS>) {
        let (channels, _followers, planners) = followed_arms();
        (channels, planners)
    }

    /// Both arms as [`both_arms`] gives them, the left planner holding 0.2
    /// rad off [`BOTH_HELD`], where the left arm measures, at joint 1 and 0.3 rad
    /// at joint 3.
    fn left_lagging() -> (PerArm<ArmChannels, ARMS>, PerArm<Planner, ARMS>) {
        let (channels, mut planners) = both_arms();
        let mut lagging = BOTH_HELD[LEFT];
        lagging[0] += 0.2;
        lagging[2] += 0.3;
        planners[LEFT] = planner_holding(LEFT, lagging);
        (channels, planners)
    }

    /// The goal of a path of the arms `arm_names` names, 0.3 rad out at their
    /// first joint over one second, claiming their slots as the action's
    /// admission does, its shares reporting on the receiver this gives.
    fn path_goal(
        channels: &PerArm<ArmChannels, ARMS>,
        arm_names: &[&str],
    ) -> (PathGoal, mpsc::Receiver<ShareReport>) {
        path_goal_admitted_at(channels, arm_names, Instant::now())
    }

    /// The goal of a path as [`path_goal`] gives it, admitted at `at`.
    fn path_goal_admitted_at(
        channels: &PerArm<ArmChannels, ARMS>,
        arm_names: &[&str],
        at: Instant,
    ) -> (PathGoal, mpsc::Receiver<ShareReport>) {
        let arms = ArmOrder::parse(arm_names).expect("the arms of this robot");
        let to = BOTH_HELD.map(|_, mut q| {
            q[0] += 0.3;
            q
        });
        let claims = arms
            .ids()
            .iter()
            .map(|&arm| Admitted::claim_at(&channels[arm].move_slot, at).expect("the arm is free"))
            .collect();
        let (reply, done_rx) = share_reply(&Arc::new(AtomicBool::new(false)));
        let goal = path_goal_through(
            &arms,
            &[to],
            Duration::from_secs(1),
            test_settle(&arms),
            reply,
            claims,
        );
        (goal, done_rx)
    }

    /// Serve every request queued on `requests` at `now`, the arms admitted
    /// as `admission` and held for the lift's silence when `lift_held`: the
    /// judgments of the paths that start.
    async fn serve_all(
        requests: &mut mpsc::Receiver<CoordinatorRequest>,
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        admission: PerArm<Admission, ARMS>,
        lift_held: bool,
        now: Instant,
    ) -> Vec<PathJudgment> {
        serve_queued(
            requests,
            channels,
            planners,
            None::<&mut Lift<NoLift>>,
            admission,
            lift_held,
            &mut PerArm::new([None, None]),
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            StepBack::default(),
            now,
        )
        .await
    }

    /// Ask the loop to start the path of `goal` at `now`: the loop's answer,
    /// and the judgment of a path that starts.
    async fn start_path_of(
        goal: PathGoal,
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        admission: PerArm<Admission, ARMS>,
        now: Instant,
    ) -> (Result<(), Failure>, Option<PathJudgment>) {
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath { goal, started })
            .expect("queue the start");
        let mut judgments =
            serve_all(&mut requests, channels, planners, admission, false, now).await;
        (answer.await.expect("the loop answers"), judgments.pop())
    }

    /// Ask the loop to stop for "the operator asked" at `now`, alone on its
    /// tick: the limbs whose move the stop ended.
    async fn stop_alone(
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        now: Instant,
    ) -> Vec<String> {
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        serve_all(&mut requests, channels, planners, LIVE, false, now).await;
        stopped.await.expect("the loop answers the stop")
    }

    /// A stop marks each goal that holds a limb and that the loop has not
    /// taken, on the move slot of the limb, and no free limb; it names each
    /// limb it marked, in ascending byte order.
    #[tokio::test]
    async fn a_stop_marks_the_goals_that_the_loop_has_not_taken() {
        let (mut channels, mut planners) = both_arms();
        let _arm_goal = channels[LEFT].move_slot.claim().expect("the arm is free");
        let _gripper_goal = channels[RIGHT]
            .gripper_move_slot
            .claim()
            .expect("the gripper is free");
        let stopped = stop_alone(&mut channels, &mut planners, Instant::now()).await;
        assert_eq!(stopped, ["left_arm", "right_gripper"]);

        let reason = Some("stopped: the operator asked".to_string());
        assert_eq!(channels[LEFT].move_slot.take_stop(), reason);
        assert_eq!(channels[RIGHT].gripper_move_slot.take_stop(), reason);
        assert_eq!(channels[RIGHT].move_slot.take_stop(), None);
        assert!(
            !channels[RIGHT].move_slot.is_claimed(),
            "a stop claims no limb"
        );
        assert!(!channels[LEFT].gripper_move_slot.is_claimed());
    }

    /// A stop that came on an earlier tick than the goal of an arm, after
    /// the admission of the goal, ends the goal when the arm's tick takes
    /// it: cancelled for the stop's reason, the arm held and freed.
    #[tokio::test]
    async fn a_stop_before_the_tick_that_takes_an_arm_goal_ends_the_goal() {
        let (mut channels, mut planners) = both_arms();
        let claim = Admitted::claim(&channels[LEFT].move_slot).expect("the arm is free");
        let now = Instant::now();
        stop_alone(&mut channels, &mut planners, now).await;

        let (goal_tx, goals) = mpsc::channel(1);
        channels[LEFT].goals = goals;
        let (done_tx, mut done_rx) = mpsc::channel(1);
        goal_tx
            .try_send(Goal::posture_share([0.5; ARM_DOF], done_tx, claim))
            .expect("queue the goal");
        let tick = tick_arm(
            &mut channels[LEFT],
            &mut planners[LEFT],
            Admission::Live,
            None,
            StepBack::default(),
            now + Duration::from_millis(10),
        )
        .await;
        assert_eq!(
            done_rx.try_recv().expect("the goal ends"),
            Outcome::Cancelled("stopped: the operator asked".to_string())
        );
        assert_eq!(tick.candidate, BOTH_HELD[LEFT], "the arm holds");
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
    }

    /// A stop that came on an earlier tick than the start of a path, after
    /// the admission of its goal, ends the path before it starts, each arm
    /// cancelled for the stop's reason, and frees its arms; it names both
    /// arms, whose admitted goal it ended.
    #[tokio::test]
    async fn a_stop_before_the_tick_that_takes_a_path_ends_the_path() {
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        let now = Instant::now();
        let stopped = stop_alone(&mut channels, &mut planners, now).await;
        assert_eq!(stopped, ["left_arm", "right_arm"]);

        let later = now + Duration::from_millis(10);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, later).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_none(), "no path starts");
        for arm in PerArm::<(), ARMS>::ids() {
            let report = done_rx.try_recv().expect("each arm reports");
            assert_eq!(report.arm, arm);
            assert_eq!(
                report.outcome,
                Outcome::Cancelled("stopped: the operator asked".to_string())
            );
        }
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));
    }

    /// A path on an arm whose follower is stale fails before any arm moves,
    /// labeled with that arm, and frees the arms it claimed; with both arms
    /// live, its shares hold their arms until it is judged.
    #[tokio::test]
    async fn a_path_on_a_stale_arm_fails_before_any_arm_moves() {
        let (mut channels, mut planners) = both_arms();
        let both = ["left_arm", "right_arm"];
        let right_stale = PerArm::new([Admission::Live, Admission::Stale]);
        let now = Instant::now();
        let (goal, _done_rx) = path_goal(&channels, &both);
        let (failed, judgment) =
            start_path_of(goal, &mut channels, &mut planners, right_stale, now).await;
        assert_eq!(failed, Err(stale_failure().labelled(arm_name(RIGHT))));
        assert!(judgment.is_none());
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));

        let (goal, mut done_rx) = path_goal(&channels, &both);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_some(), "the path waits for its judgment");
        assert!(done_rx.try_recv().is_err(), "both shares are in flight");
        assert!(channels.iter().all(|arm| arm.move_slot.is_claimed()));
    }

    /// A path on arms the loop holds for the lift's silence fails before any
    /// arm moves, labeled with its first arm, in the lift's words, and frees
    /// the arms it claimed.
    #[tokio::test]
    async fn a_path_on_arms_the_lift_holds_fails_before_any_arm_moves() {
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath { goal, started })
            .expect("queue the start");
        let lift_held = true;
        let judgments = serve_all(
            &mut requests,
            &mut channels,
            &mut planners,
            LIVE,
            lift_held,
            Instant::now(),
        )
        .await;
        assert!(judgments.is_empty());
        assert_eq!(
            answer.await.expect("the loop answers"),
            Err(lift_silent_refusal().labelled(arm_name(LEFT)))
        );
        assert!(done_rx.try_recv().is_err(), "no share started");
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));
    }

    /// A path whose action no longer waits for it starts on no arm, and its
    /// arms are freed.
    #[tokio::test]
    async fn a_path_whose_action_is_gone_starts_nowhere() {
        let (mut channels, mut planners) = both_arms();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (started, answer) = oneshot::channel();
        drop(answer);
        requests_tx
            .try_send(CoordinatorRequest::StartPath { goal, started })
            .expect("queue the start");
        let judgments = serve_all(
            &mut requests,
            &mut channels,
            &mut planners,
            LIVE,
            false,
            Instant::now(),
        )
        .await;
        assert!(judgments.is_empty());
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, _) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, Instant::now()).await;
        assert_eq!(started, Ok(()), "the arm takes the next path");
    }

    /// A stop ends the path of every execute_joint_path goal queued behind
    /// it before the path starts, each arm cancelled for the stop's reason
    /// with the joints it measures, and frees its arms, and names both arms;
    /// a path queued after the stop's tick starts.
    #[tokio::test]
    async fn a_stop_ends_a_path_queued_behind_it_before_the_path_starts() {
        let (mut channels, mut planners) = both_arms();
        let (requests_tx, mut requests) = mpsc::channel(2);
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        let (goal, mut done_rx) = path_goal(&channels, &["right_arm", "left_arm"]);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath { goal, started })
            .expect("queue the start");
        let now = Instant::now();
        let judgments = serve_all(
            &mut requests,
            &mut channels,
            &mut planners,
            LIVE,
            false,
            now,
        )
        .await;
        assert!(judgments.is_empty(), "no path starts");
        assert_eq!(
            stopped.await.expect("the loop answers the stop"),
            ["left_arm", "right_arm"]
        );
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        for arm in [RIGHT, LEFT] {
            let report = done_rx.try_recv().expect("each arm reports");
            assert_eq!(report.arm, arm);
            assert_eq!(
                report.outcome,
                Outcome::Cancelled("stopped: the operator asked".to_string())
            );
            assert_eq!(report.joints, BOTH_HELD[arm]);
            assert_eq!(report.elapsed_s, 0.0);
        }
        assert!(channels.iter().all(|arm| !arm.move_slot.is_claimed()));

        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        assert!(judgment.is_some(), "a later path starts");
    }

    /// On the tick that reads a step back of the runtime clock, a move in
    /// flight whose goal was admitted before the step back ends, failed with
    /// resource_unavailable, and a path admitted after it, which the tick
    /// started, runs on: the left arm's path, claimed before the loop read
    /// the step back, ends, and the right arm's, claimed after it, holds its
    /// arm and reports nothing. The claims and the read of the step back
    /// stand on instants one millisecond apart. The loop's one warning names
    /// the left arm's move as the move admitted before the step back.
    #[tokio::test]
    async fn a_step_back_ends_the_moves_admitted_before_it_and_leaves_a_path_admitted_after_it() {
        let (logged, _guard) = Logged::capture();
        let (mut channels, mut planners) = both_arms();
        let now = Instant::now();
        let read_at = now + Duration::from_millis(1);
        let step_back = StepBack::read_at(read_at);
        let (before, mut before_done) = path_goal_admitted_at(&channels, &["left_arm"], now);
        let (started, _) = start_path_of(before, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        let (after, mut after_done) = path_goal_admitted_at(
            &channels,
            &["right_arm"],
            read_at + Duration::from_millis(1),
        );
        let (started, _) = start_path_of(after, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));

        let measured = limbs_measured(&channels, LIVE, &|_: &watch::Receiver<
            Option<GripperState>,
        >| 0.0);
        let mut gripper_moves = PerArm::new([None, None]);
        end_moves_of_a_clock_gone_back(
            &mut planners,
            &mut gripper_moves,
            measured,
            0,
            step_back,
            now,
        )
        .await;
        let report = before_done
            .try_recv()
            .expect("the path admitted before ends");
        assert_eq!(
            report.outcome,
            Outcome::Failed(PathFailure::Failed(clock_went_back_failure()))
        );
        assert!(!channels[LEFT].move_slot.is_claimed());
        assert_eq!(
            after_done.try_recv().err(),
            Some(mpsc::error::TryRecvError::Empty)
        );
        assert!(
            planners[RIGHT].move_claim().is_some(),
            "the right arm's path runs on"
        );
        assert!(channels[RIGHT].move_slot.is_claimed());
        let warning =
            "the runtime clock went back to 0 ns: the moves of left_arm, admitted before it, end";
        assert_eq!(logged.lines_holding("the runtime clock went back"), 1);
        assert_eq!(logged.lines_holding(warning), 1);
    }

    /// When the follower of one arm of a path of both arms goes stale, the
    /// shares of both arms end on that tick, the stale arm's first with the
    /// stale failure, and the live arm holds where it stands, whichever arm
    /// goes stale.
    #[tokio::test]
    async fn a_stale_arm_ends_both_shares_of_a_path_on_the_same_tick() {
        for stale in PerArm::<(), ARMS>::ids() {
            let (mut channels, mut planners) = both_arms();
            let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
            let start = Instant::now();
            let (started, judgment) =
                start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
            assert_eq!(started, Ok(()));
            let judgment = judgment.expect("the path waits for its judgment");
            let mut checks = PathChecks::new(Arc::new(Mutex::new(OpenGuard)));
            checks.judge(
                judgment,
                GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
            );
            checks.resume_once_judged(&mut planners, start).await;
            let ticks = advance_arms(
                &mut channels,
                &mut planners,
                LIVE,
                NOT_HELD,
                StepBack::default(),
                start,
            )
            .await;
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            assert!(done_rx.try_recv().is_err(), "both shares are in flight");

            let live = if stale == LEFT { RIGHT } else { LEFT };
            let admission = PerArm::from_fn(|arm| {
                if arm == stale {
                    Admission::Stale
                } else {
                    Admission::Live
                }
            });
            let held = planners[live].setpoint();
            let ticks = advance_arms(
                &mut channels,
                &mut planners,
                admission,
                NOT_HELD,
                StepBack::default(),
                start + Duration::from_millis(20),
            )
            .await;
            assert_eq!(ticks[live].candidate, held, "the live arm holds");
            assert!(ticks[live].on_path.is_none());
            let first = done_rx.try_recv().expect("both shares end on this tick");
            assert_eq!(first.arm, stale, "the stale arm's share reports first");
            assert_eq!(
                first.outcome,
                Outcome::Failed(stale_failure().labelled(arm_name(stale)).into())
            );
            let second = done_rx.try_recv().expect("both shares end on this tick");
            assert_eq!(second.arm, live);
            assert!(matches!(second.outcome, Outcome::Failed(_)), "{second:?}");
        }
    }

    /// A share of a path on an arm the loop holds for the lift's silence
    /// fails on each tick the loop holds the arm, a tick after the one it
    /// turned held included: both shares of a path of both arms end on that
    /// tick, the first arm's with the failure of the lift's silence, and
    /// neither arm steps along the path.
    #[tokio::test]
    async fn the_share_of_an_arm_the_lift_holds_fails_on_each_held_tick() {
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        let start = Instant::now();
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let judgment = judgment.expect("the path waits for its judgment");
        let mut checks = PathChecks::new(Arc::new(Mutex::new(OpenGuard)));
        checks.judge(
            judgment,
            GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
        );
        checks.resume_once_judged(&mut planners, start).await;

        let stays_held = PerArm::new([Some(false), Some(false)]);
        let ticks = advance_arms(
            &mut channels,
            &mut planners,
            LIVE,
            stays_held,
            StepBack::default(),
            start + Duration::from_millis(20),
        )
        .await;
        let first = done_rx.try_recv().expect("both shares end on this tick");
        assert_eq!(first.arm, LEFT);
        assert_eq!(
            first.outcome,
            Outcome::Failed(PathFailure::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "left_arm: the lift's position sensing fell silent with the lift away from its command: the arm holds where it stands",
            )))
        );
        let second = done_rx.try_recv().expect("both shares end on this tick");
        assert_eq!(second.arm, RIGHT);
        assert!(matches!(second.outcome, Outcome::Failed(_)), "{second:?}");
        assert!(ticks.iter().all(|tick| tick.on_path.is_none()));
    }

    /// What the test hands a check of [`Gated`] at each of its probes.
    enum Gate {
        Shut,
        Open,
    }

    /// What a check of [`Gated`] did at a probe the test handed it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Probed {
        /// The gate was shut: the check goes on to its next probe.
        Shut,
        /// The gate was open: the check lets the path through.
        Opened,
        /// The judgment's stop was raised: the check ended.
        Stopped,
    }

    /// The words of a check of [`Gated`] that ended with its test.
    const TEST_ENDED: &str = "the test ended";

    /// A checker the test steps probe by probe, as a long path keeps the
    /// checker busy until its check ends. At each probe it waits for the gate
    /// the test hands it, ends the check once its stop is raised, as the path
    /// checker does at its next measured probe, else lets the path through when
    /// the gate is open, and tells the test what it did.
    struct Gated {
        gates: std::sync::mpsc::Receiver<Gate>,
        probes: mpsc::UnboundedSender<Probed>,
    }

    impl PathGuard for Gated {
        fn check(
            &mut self,
            _arms: PathArms,
            _guard: &GuardAt,
            _path: &RoundedPath,
            stop: &AtomicBool,
        ) -> Result<(), String> {
            loop {
                let Ok(gate) = self.gates.recv() else {
                    return Err(TEST_ENDED.to_string());
                };
                let probed = match (stop.load(Ordering::Acquire), gate) {
                    (true, _) => Probed::Stopped,
                    (false, Gate::Open) => Probed::Opened,
                    (false, Gate::Shut) => Probed::Shut,
                };
                if self.probes.send(probed).is_err() {
                    return Err(TEST_ENDED.to_string());
                }
                match probed {
                    Probed::Shut => {}
                    Probed::Opened => return Ok(()),
                    Probed::Stopped => return Err("the check stopped".to_string()),
                }
            }
        }

        fn check_lift(
            &mut self,
            _guard: &GuardAt,
            _from: f64,
            _to: f64,
            _spacing: PositiveFinite,
            _stop: &AtomicBool,
        ) -> Result<(), PathBlocked> {
            unreachable!("a test of joint paths judges no move of the lift")
        }
    }

    /// The judgments of a [`Gated`] checker: where the test hands it a gate
    /// at each probe, and what it did there.
    fn gated_checks() -> (
        std::sync::mpsc::Sender<Gate>,
        mpsc::UnboundedReceiver<Probed>,
        PathChecks,
    ) {
        let (gates_tx, gates) = std::sync::mpsc::channel();
        let (probes_tx, probes) = mpsc::unbounded_channel();
        let checker = Gated {
            gates,
            probes: probes_tx,
        };
        (
            gates_tx,
            probes,
            PathChecks::new(Arc::new(Mutex::new(checker))),
        )
    }

    /// The first probe of the check of the first path being judged: a
    /// judgment that ends before its check probes fails the test. The check
    /// reports each probe before it ends, so a probe that came wins.
    async fn first_probe(
        probes: &mut mpsc::UnboundedReceiver<Probed>,
        path_checks: &mut PathChecks,
    ) -> Probed {
        tokio::select! {
            biased;
            probed = probes.recv() => probed.expect("the checker holds its probes"),
            verdict = path_checks.first_verdict() => {
                panic!("the judgment ended before its check probed: {verdict:?}")
            }
        }
    }

    /// The loop ticks on while the path of an execute_joint_path goal is
    /// judged. Serving the goal returns while the checker has not judged the
    /// path, and each tick until the judgment comes holds the path's arm
    /// where it stands while the other arm follows its leader. The first
    /// tick after the judgment starts the path. No tick waits on the checker:
    /// here the checker judges nothing until the test opens its gate, after
    /// a hundred ticks.
    #[tokio::test]
    async fn the_loop_ticks_on_while_a_path_is_judged() {
        let (mut channels, mut planners) = both_arms();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let start = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let judgment = judgment.expect("the path waits for its judgment");
        let held = GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]));
        path_checks.judge(judgment, GuardAt::disabled(held));

        let mut reach = BOTH_HELD[RIGHT];
        reach[0] += 0.3;
        channels[RIGHT]
            .command
            .send_replace(Some(Upstream::Joints(reach)));
        let period = Duration::from_millis(10);
        let mut now = start;
        for _ in 0..100 {
            channels[RIGHT].leader.note();
            let held = measured_at_setpoints(&planners);
            path_checks.resume_judged_by_test_guard(&mut planners, &held, now);
            let ticks = advance_arms(
                &mut channels,
                &mut planners,
                LIVE,
                NOT_HELD,
                StepBack::default(),
                now,
            )
            .await;
            assert_eq!(
                ticks[LEFT].candidate, BOTH_HELD[LEFT],
                "the path's arm holds"
            );
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            now += period;
        }
        assert_eq!(
            planners[RIGHT].setpoint(),
            reach,
            "the other arm followed its leader all the way"
        );
        assert!(path_checks.is_judging(), "the path waits for its judgment");
        assert!(done_rx.try_recv().is_err(), "the share waits");
        assert!(channels[LEFT].move_slot.is_claimed(), "and holds its arm");

        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks.resume_once_judged(&mut planners, now).await;
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));
        let ticks = advance_arms(
            &mut channels,
            &mut planners,
            LIVE,
            NOT_HELD,
            StepBack::default(),
            now + period,
        )
        .await;
        assert_eq!(ticks[LEFT].on_path, Some(PathArms::One(LEFT)));
        assert_ne!(
            ticks[LEFT].candidate, BOTH_HELD[LEFT],
            "the path's arm moves"
        );
    }

    /// The stop ends a path while its judgment runs, and the stop's own tick
    /// stops the judgment at its next measured probe, which frees the checker:
    /// the judgment of the next path runs, and that path starts. The test steps
    /// the checker probe by probe, its gate shut until the next path's check,
    /// so the first check ends on its stop alone.
    #[tokio::test]
    async fn a_stop_while_a_path_is_judged_stops_its_judgment() {
        let (mut channels, mut planners) = both_arms();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let guard = GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0])));
        let now = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            guard.clone(),
        );
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(
            first_probe(&mut probes, &mut path_checks).await,
            Probed::Shut,
            "the check runs on"
        );

        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        serve_all(
            &mut requests,
            &mut channels,
            &mut planners,
            LIVE,
            false,
            now,
        )
        .await;
        stopped.await.expect("the loop answers the stop");
        let report = done_rx.try_recv().expect("the stop ends the path's share");
        assert_eq!(
            report.outcome,
            Outcome::Cancelled("stopped: the operator asked".to_string())
        );

        let held = measured_at_setpoints(&planners);
        path_checks.resume_judged_by_test_guard(&mut planners, &held, now);
        assert!(!path_checks.is_judging(), "no path waits for a judgment");
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(
            probes.recv().await,
            Some(Probed::Stopped),
            "the next probe stops"
        );

        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
        assert_eq!(started, Ok(()));
        path_checks.judge(
            judgment.expect("the next path waits for its judgment"),
            guard,
        );
        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks.resume_once_judged(&mut planners, now).await;
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));
        let ticks = advance_arms(
            &mut channels,
            &mut planners,
            LIVE,
            NOT_HELD,
            StepBack::default(),
            now + Duration::from_millis(10),
        )
        .await;
        assert_eq!(ticks[LEFT].on_path, Some(PathArms::One(LEFT)));
    }

    /// A path whose goal a stop served on the same tick ends is never judged:
    /// the stop ends the path's share, and the requests served give no
    /// judgment.
    #[tokio::test]
    async fn a_path_the_stop_ends_on_the_tick_it_starts_is_never_judged() {
        let (mut channels, mut planners) = both_arms();
        let (requests_tx, mut requests) = mpsc::channel(2);
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::StartPath { goal, started })
            .expect("queue the start");
        let (reply, stopped) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::Stop {
                reason: "the operator asked".to_string(),
                reply,
            })
            .expect("queue the stop");
        let now = Instant::now();
        let judgments = serve_all(
            &mut requests,
            &mut channels,
            &mut planners,
            LIVE,
            false,
            now,
        )
        .await;
        assert!(judgments.is_empty(), "no path waits for a judgment");
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        stopped.await.expect("the loop answers the stop");
        let report = done_rx.try_recv().expect("the stop ends the path's share");
        assert_eq!(
            report.outcome,
            Outcome::Cancelled("stopped: the operator asked".to_string())
        );
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
    }

    /// Dropping the loop's judgments stops each judgment still running: its
    /// check, here past its first probe, ends at its next one.
    #[tokio::test]
    async fn dropping_the_judgments_stops_each_running_judgment() {
        let (mut channels, mut planners) = both_arms();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, Instant::now()).await;
        assert_eq!(started, Ok(()));
        let guard = GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0])));
        path_checks.judge(judgment.expect("the path waits for its judgment"), guard);
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(
            first_probe(&mut probes, &mut path_checks).await,
            Probed::Shut,
            "the check runs"
        );
        drop(path_checks);
        gates
            .send(Gate::Shut)
            .expect("the checker waits at the gate");
        assert_eq!(probes.recv().await, Some(Probed::Stopped));
    }

    /// A path of an arm whose command lags where the arm measures holds the
    /// command where it stands while the path is judged, and starts on the
    /// judgment with the command moved onto the path's run start, where the
    /// arm measures: the path's first step runs from there.
    #[tokio::test]
    async fn a_path_starts_with_its_arms_command_moved_onto_where_the_arm_measures() {
        let (mut channels, mut planners) = left_lagging();
        let lagging = planners[LEFT].setpoint();
        let (gates, mut probes, mut path_checks) = gated_checks();
        let start = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
        );
        let period = Duration::from_millis(10);
        let measured = measuring_held();
        let mut now = start;
        for _ in 0..10 {
            path_checks.resume_judged_by_test_guard(&mut planners, &measured, now);
            let ticks = advance_arms(
                &mut channels,
                &mut planners,
                LIVE,
                NOT_HELD,
                StepBack::default(),
                now,
            )
            .await;
            assert_eq!(
                ticks[LEFT].candidate, lagging,
                "the command holds while the path is judged"
            );
            commit_both(&mut planners, &ticks.map(|_, tick| tick.candidate));
            now += period;
        }

        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, now);
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command moves onto the path's run start"
        );
        let ticks = advance_arms(
            &mut channels,
            &mut planners,
            LIVE,
            NOT_HELD,
            StepBack::default(),
            now + period,
        )
        .await;
        assert_eq!(ticks[LEFT].on_path, Some(PathArms::One(LEFT)));
        let mut to = BOTH_HELD[LEFT];
        to[0] += 0.3;
        let off = distance_to_segment(&ticks[LEFT].candidate, &BOTH_HELD[LEFT], &to);
        assert!(off < 1e-12, "the first step runs {off} rad off the path");
        assert_ne!(
            ticks[LEFT].candidate, BOTH_HELD[LEFT],
            "the path's arm moves"
        );
        assert!(done_rx.try_recv().is_err(), "and nothing failed");
    }

    /// A path its judgment refuses fails with the judgment's failure, running
    /// none of the path, frees its arm and leaves the arm's command where it
    /// held, off where the arm measures.
    #[tokio::test]
    async fn a_refused_path_leaves_its_arms_command_where_it_held() {
        let (mut channels, mut planners) = left_lagging();
        let lagging = planners[LEFT].setpoint();
        let start = Instant::now();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let mut path_checks = PathChecks::new(Arc::new(Mutex::new(Refusing)));
        path_checks.judge(
            judgment.expect("the path waits for its judgment"),
            GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
        );
        let refused = PathFailure::Unreachable(ARMS_WOULD_MEET.to_string());
        assert_eq!(path_checks.first_verdict().await, Err(refused.clone()));
        path_checks.resume_judged_by_test_guard(&mut planners, &measuring_held(), start);
        let report = done_rx.try_recv().expect("the path ends on this tick");
        assert_eq!(report.outcome, Outcome::Failed(refused));
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
        assert!(!path_checks.is_judging(), "no path waits for a judgment");
        let ticks = advance_arms(
            &mut channels,
            &mut planners,
            LIVE,
            NOT_HELD,
            StepBack::default(),
            start,
        )
        .await;
        assert_eq!(
            ticks[LEFT].candidate, lagging,
            "the command holds where it held"
        );
    }

    /// A checker that panics.
    struct Panicking;

    impl PathGuard for Panicking {
        fn check(
            &mut self,
            _arms: PathArms,
            _guard: &GuardAt,
            _path: &RoundedPath,
            _stop: &AtomicBool,
        ) -> Result<(), String> {
            panic!("the test's checker panics");
        }

        fn check_lift(
            &mut self,
            _guard: &GuardAt,
            _from: f64,
            _to: f64,
            _spacing: PositiveFinite,
            _stop: &AtomicBool,
        ) -> Result<(), PathBlocked> {
            unreachable!("a test of joint paths judges no move of the lift")
        }
    }

    /// A path whose checker panics fails with `attempt_failed` once the loop
    /// finds the verdict its checker's thread dropped, and frees its arm.
    #[test]
    fn a_path_whose_checker_panics_fails_with_attempt_failed() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        let (mut channels, mut planners) = both_arms();
        let (goal, mut done_rx) = path_goal(&channels, &["left_arm"]);
        let mut path_checks = PathChecks::new(Arc::new(Mutex::new(Panicking)));
        let now = Instant::now();
        runtime.block_on(async {
            let (started, judgment) =
                start_path_of(goal, &mut channels, &mut planners, LIVE, now).await;
            assert_eq!(started, Ok(()));
            path_checks.judge(
                judgment.expect("the path waits for its judgment"),
                GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0]))),
            );
        });
        // Dropping the runtime waits for its blocking threads: the checker's
        // thread has panicked and dropped the verdict.
        drop(runtime);
        path_checks.resume_judged_by_test_guard(&mut planners, &measuring_held(), now);
        let report = done_rx.try_recv().expect("the path ends");
        assert_eq!(
            report.outcome,
            Outcome::Failed(PathFailure::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "the check of the path against the robot's body failed"
            )))
        );
        assert!(!channels[LEFT].move_slot.is_claimed(), "the arm is freed");
        assert!(!path_checks.is_judging(), "no path waits for a judgment");
    }

    /// The silence after which a test follower's arm freezes.
    const STALE_LIMIT: Duration = Duration::from_millis(100);

    /// Run the first half of the tick ([`admit_and_serve`]) on which the
    /// right arm's follower delivers again after a silence that froze its
    /// arm, the left one delivering throughout, each measuring its arm of
    /// `measuring`, with `requests` queued and each path that starts judged on
    /// `path_checks` against a disabled guard: that tick's admissions and its
    /// instant.
    async fn serve_as_right_recovers(
        channels: &mut PerArm<ArmChannels, ARMS>,
        followers: &PerArm<Follower, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
        measuring: PerArm<JointVec, ARMS>,
        requests: Vec<CoordinatorRequest>,
        path_checks: &mut PathChecks,
    ) -> (PerArm<Admission, ARMS>, Instant) {
        let start = Instant::now();
        let mut liveness = PerArm::from_fn(|_| Liveness::seeded(start));
        let mut cadence = PerArm::from_fn(|_| Cadence::new(100, start));
        for arm in PerArm::<(), ARMS>::ids() {
            let _ = channels[arm].measured.borrow_and_update();
        }
        let silent = start + 2 * STALE_LIMIT;
        followers[LEFT].send_replace(Some(standing_at(measuring[LEFT])));
        let frozen = admit_arms(
            &mut liveness,
            &mut cadence,
            channels,
            planners,
            silent,
            STALE_LIMIT,
        );
        assert_eq!(frozen, PerArm::new([Admission::Live, Admission::Stale]));
        let _ = channels[LEFT].measured.borrow_and_update();
        for arm in PerArm::<(), ARMS>::ids() {
            followers[arm].send_replace(Some(standing_at(measuring[arm])));
        }
        let (requests_tx, mut queued) = mpsc::channel(requests.len().max(1));
        for request in requests {
            requests_tx.try_send(request).expect("queue the request");
        }
        let back = silent + Duration::from_millis(10);
        let state = TickState {
            arm_liveness: &mut liveness,
            arm_cadence: &mut cadence,
            channels,
            planners,
            commanded_grippers: &PerArm::from_fn(|_| CommandedOpening::idle(1.0)),
            requests: &mut queued,
            gripper_moves: &mut PerArm::new([None, None]),
            path_checks,
            lift: None::<&mut Lift<NoLift>>,
            lift_held: false,
            clock_went_back_to: None,
            step_back: StepBack::default(),
        };
        let admission = admit_and_serve(
            state,
            &|_: &watch::Receiver<Option<GripperState>>| 0.0,
            GuardAt::disabled,
            back,
            STALE_LIMIT,
        )
        .await;
        assert_eq!(
            admission,
            PerArm::new([Admission::Live, Admission::Reanchor])
        );
        (admission, back)
    }

    /// A plan check served on the tick the arm's follower recovers plans from
    /// the arm's measured pose, where the tick re-anchors it, as a move_arm
    /// goal the arm's planner takes on that tick does.
    #[tokio::test]
    async fn a_plan_check_as_the_follower_recovers_plans_from_where_the_arm_stands() {
        let (mut channels, followers, mut planners) = followed_arms();
        let mut recovered = BOTH_HELD[RIGHT];
        recovered[0] += 0.2;
        let pose = planner_holding(RIGHT, recovered).root_ee_pose(&recovered);
        let target = Isometry3::from_parts(
            (pose.translation.vector + Vector3::new(0.0, 0.0, 0.02)).into(),
            pose.rotation,
        );
        let request = ArmMoveRequest {
            arm: RIGHT,
            position: target.translation,
            orientation: Some(target.rotation),
            duration: Duration::ZERO,
        };
        let check_from = |held: JointVec| planner_holding(RIGHT, held).check_cartesian(&request);
        let (from_recovered, from_frozen) = (check_from(recovered), check_from(BOTH_HELD[RIGHT]));
        assert_ne!(from_recovered, from_frozen, "the two starts plan apart");
        let (reply, answer) = oneshot::channel();
        serve_as_right_recovers(
            &mut channels,
            &followers,
            &mut planners,
            PerArm::new([BOTH_HELD[LEFT], recovered]),
            vec![CoordinatorRequest::CheckArmMove { request, reply }],
            &mut PathChecks::new(Arc::new(Mutex::new(OpenGuard))),
        )
        .await;
        assert_eq!(answer.await.expect("the loop answers"), from_recovered);
    }

    /// The plan check of the right arm's pose at [`BOTH_HELD`], which its
    /// planner finds reachable.
    fn right_arm_where_it_holds(planners: &PerArm<Planner, ARMS>) -> ArmMoveRequest {
        let pose = planners[RIGHT].root_ee_pose(&BOTH_HELD[RIGHT]);
        ArmMoveRequest {
            arm: RIGHT,
            position: pose.translation,
            orientation: Some(pose.rotation),
            duration: Duration::ZERO,
        }
    }

    /// The loop's answer to the plan check `request`, both arms live.
    async fn plan_check(
        request: ArmMoveRequest,
        channels: &mut PerArm<ArmChannels, ARMS>,
        planners: &mut PerArm<Planner, ARMS>,
    ) -> Result<PlanCheck, Failure> {
        let (requests_tx, mut requests) = mpsc::channel(1);
        let (reply, answer) = oneshot::channel();
        requests_tx
            .try_send(CoordinatorRequest::CheckArmMove { request, reply })
            .expect("queue the check");
        let live = PerArm::from_fn(|_| Admission::Live);
        serve_all(
            &mut requests,
            channels,
            planners,
            live,
            false,
            Instant::now(),
        )
        .await;
        answer.await.expect("the loop answers")
    }

    // A plan check of an arm a holder that is no goal holds is refused in
    // the holder's words, and one of a free arm asks its planner.
    #[tokio::test]
    async fn a_plan_check_of_an_arm_a_holder_holds_is_refused_in_its_words() {
        let (mut channels, mut planners) = both_arms();
        let request = right_arm_where_it_holds(&planners);
        let asked = planner_holding(RIGHT, BOTH_HELD[RIGHT]).check_cartesian(&request);
        assert!(matches!(asked, Ok(PlanCheck::Reachable(_))), "{asked:?}");
        let held = channels[RIGHT]
            .move_slot
            .hold(LIFT_GOAL_RUNS)
            .expect("a free arm");
        assert_eq!(
            plan_check(request, &mut channels, &mut planners).await,
            Err(Failure::new(
                FailureKind::PreconditionFailed,
                LIFT_GOAL_RUNS
            ))
        );
        drop(held);
        assert_eq!(
            plan_check(request, &mut channels, &mut planners).await,
            asked
        );
    }

    // A plan check of an arm while a move_lift goal the lift's admission took
    // runs is refused `precondition_failed` in the lift goal's words, and once
    // that goal ends, its holds dropped, the check asks the arm's planner.
    #[tokio::test]
    async fn a_plan_check_while_a_lift_goal_runs_is_refused_until_the_goal_ends() {
        let (mut channels, mut planners) = both_arms();
        let request = right_arm_where_it_holds(&planners);
        let asked = planner_holding(RIGHT, BOTH_HELD[RIGHT]).check_cartesian(&request);
        assert!(matches!(asked, Ok(PlanCheck::Reachable(_))), "{asked:?}");
        let arm_slots = PerArm::from_fn(|arm| channels[arm].move_slot.clone());
        let gripper_slots = PerArm::from_fn(|arm| channels[arm].gripper_move_slot.clone());
        let lift_move = admitted_lift_move(&arm_slots, &gripper_slots);
        assert_eq!(
            plan_check(request, &mut channels, &mut planners).await,
            Err(Failure::new(
                FailureKind::PreconditionFailed,
                LIFT_GOAL_RUNS
            ))
        );
        drop(lift_move);
        assert_eq!(
            plan_check(request, &mut channels, &mut planners).await,
            asked
        );
    }

    // A goal's slot clears its limb's streamed command each tick; a holder
    // that is no goal leaves the stream to run.
    #[test]
    fn a_holder_that_is_no_goal_leaves_the_streams_of_its_limbs() {
        let (channels, _planners) = both_arms();
        let streams = |channels: &PerArm<ArmChannels, ARMS>| {
            for arm in PerArm::<(), ARMS>::ids() {
                channels[arm]
                    .command
                    .send_replace(Some(Upstream::Joints(BOTH_HELD[arm])));
                channels[arm].gripper_command.send_replace(cmd(0.4));
            }
            consume_streams_of_busy_arms(channels);
            PerArm::from_fn(|arm| {
                (
                    channels[arm].command.borrow().is_some(),
                    channels[arm].gripper_command.borrow().is_some(),
                )
            })
        };
        let _arm_held = channels[LEFT].move_slot.hold(LIFT_GOAL_RUNS).expect("free");
        let _gripper_held = channels[LEFT]
            .gripper_move_slot
            .hold(LIFT_GOAL_RUNS)
            .expect("free");
        let _arm_goal = channels[RIGHT].move_slot.claim().expect("free");
        let _gripper_goal = channels[RIGHT].gripper_move_slot.claim().expect("free");
        assert_eq!(
            streams(&channels),
            PerArm::new([(true, true), (false, false)])
        );
    }

    /// A checker that lets every path through, recording the guard each
    /// path is checked against and where each path starts.
    #[derive(Default)]
    struct Recording(Vec<(GuardAt, Vec<f64>)>);

    impl PathGuard for Recording {
        fn check(
            &mut self,
            _arms: PathArms,
            guard: &GuardAt,
            path: &RoundedPath,
            _stop: &AtomicBool,
        ) -> Result<(), String> {
            self.0.push((guard.clone(), path.at(0.0)));
            Ok(())
        }

        fn check_lift(
            &mut self,
            _guard: &GuardAt,
            _from: f64,
            _to: f64,
            _spacing: PositiveFinite,
            _stop: &AtomicBool,
        ) -> Result<(), PathBlocked> {
            unreachable!("a test of joint paths judges no move of the lift")
        }
    }

    /// A path whose arm measures elsewhere once its judgment comes, within
    /// its start tolerance, is checked again from where the arm stands,
    /// against the guard as the tick holds it, the command holding, and
    /// starts once that judgment comes, its command moved onto where the arm
    /// measures: the left shoulder moves 0.005 rad, and the right arm's
    /// command 0.2 rad between the two checks.
    #[tokio::test]
    async fn a_path_whose_arm_moved_while_judged_is_checked_again_from_where_it_stands() {
        let (mut channels, mut planners) = both_arms();
        let recording = Arc::new(Mutex::new(Recording::default()));
        let mut path_checks = PathChecks::new(recording.clone());
        let start = Instant::now();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, judgment) =
            start_path_of(goal, &mut channels, &mut planners, LIVE, start).await;
        assert_eq!(started, Ok(()));
        let judgment = judgment.expect("the path waits for its judgment");
        path_checks.judge(judgment, test_guard(&planners));
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        let mut moved = BOTH_HELD[LEFT];
        moved[0] += 0.005;
        let measured = PerArm::new([Ok(standing_at(moved)), Ok(standing_at(BOTH_HELD[RIGHT]))]);
        let mut right = BOTH_HELD[RIGHT];
        right[0] += 0.2;
        planners[RIGHT].seed_from_measured(right);
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, start);
        assert!(
            path_checks.is_judging(),
            "the path waits for its next judgment"
        );
        assert_eq!(
            planners[LEFT].setpoint(),
            BOTH_HELD[LEFT],
            "the command holds"
        );
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through again");
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, start);
        assert!(!path_checks.is_judging(), "the path starts");
        assert_eq!(
            planners[LEFT].setpoint(),
            moved,
            "the command moves onto where the arm measures"
        );
        let recorded = recording.lock().expect("the checks ended");
        let starts: Vec<&[f64]> = recorded
            .0
            .iter()
            .map(|(_, path_start)| &path_start[..ARM_DOF])
            .collect();
        assert_eq!(starts, [&BOTH_HELD[LEFT][..], &moved[..]]);
        let guards: Vec<GuardAt> = recorded.0.iter().map(|(guard, _)| guard.clone()).collect();
        let right_at = |right| {
            GuardAt::disabled(GovState::new(
                PerArm::new([BOTH_HELD[LEFT], right]),
                PerArm::new([1.0, 1.0]),
            ))
        };
        assert_eq!(guards, [right_at(BOTH_HELD[RIGHT]), right_at(right)]);
    }

    /// A path of the left arm that starts on the tick the right arm's
    /// follower recovers is checked with the right arm where it stands: the
    /// tick re-anchors the right arm on its measured pose as it admits the
    /// followers, before it serves the path's goal.
    #[tokio::test]
    async fn a_path_that_starts_as_the_other_follower_recovers_is_checked_where_that_arm_stands() {
        let (mut channels, followers, mut planners) = followed_arms();
        let mut recovered = BOTH_HELD[RIGHT];
        recovered[0] += 0.2;
        let recording = Arc::new(Mutex::new(Recording::default()));
        let mut path_checks = PathChecks::new(recording.clone());
        let (goal, _done_rx) = path_goal(&channels, &["left_arm"]);
        let (started, answer) = oneshot::channel();
        serve_as_right_recovers(
            &mut channels,
            &followers,
            &mut planners,
            PerArm::new([BOTH_HELD[LEFT], recovered]),
            vec![CoordinatorRequest::StartPath { goal, started }],
            &mut path_checks,
        )
        .await;
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        let recorded = recording.lock().expect("the check ended");
        let [(guard, path_start)] = &recorded.0[..] else {
            panic!("the path is checked once: {:?}", recorded.0);
        };
        assert_eq!(
            *guard,
            GuardAt::disabled(GovState::new(
                PerArm::new([BOTH_HELD[LEFT], recovered]),
                PerArm::new([1.0, 1.0])
            ))
        );
        assert_eq!(
            path_start[ARM_DOF..],
            recovered,
            "the path holds the right arm there"
        );
    }

    /// A path of both arms that starts on the tick the right arm's follower
    /// recovers runs from where both arms measure: the recovery re-anchors
    /// the right arm's command on its measured pose, the left arm's command
    /// holds off its measured pose while the path is judged, and the path
    /// starts with both commands moved onto its run start. Every command
    /// from then on lies on the path from there.
    #[tokio::test]
    async fn a_path_of_both_arms_that_starts_as_a_follower_recovers_runs_from_where_both_measure() {
        let (mut channels, followers, mut planners) = followed_arms();
        let mut recovered = BOTH_HELD[RIGHT];
        recovered[0] += 0.2;
        let mut left = BOTH_HELD[LEFT];
        left[0] += 0.3;
        let start = PerArm::new([left, recovered]);
        let (gates, mut probes, mut path_checks) = gated_checks();
        let (goal, _done_rx) = path_goal(&channels, &["left_arm", "right_arm"]);
        let (started, answer) = oneshot::channel();
        let (admission, now) = serve_as_right_recovers(
            &mut channels,
            &followers,
            &mut planners,
            start,
            vec![CoordinatorRequest::StartPath { goal, started }],
            &mut path_checks,
        )
        .await;
        assert_eq!(answer.await.expect("the loop takes the path"), Ok(()));
        assert_eq!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            PerArm::new([BOTH_HELD[LEFT], recovered]),
            "the recovery re-anchors the right arm's command and the left one holds"
        );
        gates
            .send(Gate::Open)
            .expect("the checker waits at the gate");
        path_checks
            .first_verdict()
            .await
            .expect("the check lets the path through");
        assert_eq!(probes.try_recv(), Ok(Probed::Opened));

        let measured = start.map(|_, q| Ok(standing_at(q)));
        path_checks.resume_judged_by_test_guard(&mut planners, &measured, now);
        assert_eq!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            start,
            "both commands move onto the path's run start"
        );
        let to = BOTH_HELD.map(|_, mut q| {
            q[0] += 0.3;
            q
        });
        let (from, to) = (dual_joints(&start), dual_joints(&to));
        let period = Duration::from_millis(10);
        let mut tick_admission = admission;
        for k in 0..10 {
            let at = now + period * k;
            let ticks = advance_arms(
                &mut channels,
                &mut planners,
                tick_admission,
                NOT_HELD,
                StepBack::default(),
                at,
            )
            .await;
            tick_admission = LIVE;
            let candidates = chase_together(&planners, ticks.map(|_, tick| tick.candidate));
            commit_both(&mut planners, &candidates);
            let commanded = dual_joints(&PerArm::from_fn(|arm| planners[arm].setpoint()));
            let off = distance_to_segment(&commanded, &from, &to);
            assert!(off < 1e-12, "tick {k} commands {off} rad off the path");
        }
        assert_ne!(
            PerArm::from_fn(|arm| planners[arm].setpoint()),
            start,
            "the path moves the arms"
        );
    }

    /// Both arms on their shares of one path of both arms step along that
    /// path; otherwise each arm on a path steps along its own.
    #[test]
    fn the_arms_step_along_one_path_only_when_both_follow_its_shares() {
        let both = Some(PathArms::Both);
        assert_eq!(paths_of(PerArm::new([both, both])), [PathArms::Both]);
        assert_eq!(paths_of(PerArm::new([both, None])), [PathArms::One(LEFT)]);
        assert_eq!(
            paths_of(PerArm::new([Some(PathArms::One(LEFT)), both])),
            [PathArms::One(LEFT), PathArms::One(RIGHT)]
        );
        assert!(paths_of(PerArm::new([None, None])).is_empty());
    }

    /// The lift's sends of the tests, which go nowhere.
    struct Unsent;

    impl LiftOutputs for Unsent {
        async fn send_lift_setpoint(&self, _: SystemTime, _: f64, _: f64) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_lift_states(&self, _: SystemTime, _: f64, _: f64) -> Result<(), PortError> {
            Ok(())
        }
    }

    /// A run of the lift's goals that runs none and says whether a stop
    /// names the lift: `running`.
    struct Idle {
        running: bool,
    }

    impl LiftControl for Idle {
        fn tick(&mut self, _: LiftTick) -> LiftStep {
            LiftStep {
                command: None,
                check: None,
            }
        }

        fn sent(&mut self, _: Option<LiftSent>) -> Option<GoalEnd<'_>> {
            None
        }

        fn stop(&mut self, _: &str) -> bool {
            self.running
        }
    }

    /// The platform's lift of the tests, measured on `measured`, its goals
    /// sent on the sender this gives and admitted on the slot it gives, run
    /// by an [`Idle`] run that `running` says runs a goal.
    fn test_lift(
        measured: watch::Receiver<Option<LiftState>>,
        running: bool,
    ) -> (Lift<Unsent>, mpsc::Sender<LiftGoal>, MoveSlot) {
        test_lift_on(measured, Box::new(Idle { running }), Unsent)
    }

    /// [`test_lift`], its goals run by `control`, its sends on `outputs`.
    fn test_lift_on<L: LiftOutputs>(
        measured: watch::Receiver<Option<LiftState>>,
        control: Box<dyn LiftControl>,
        outputs: L,
    ) -> (Lift<L>, mpsc::Sender<LiftGoal>, MoveSlot) {
        let (goals_tx, goals) = mpsc::channel(1);
        let slot = MoveSlot::default();
        let lift = Lift::new(
            &platform_lift(),
            measured,
            goals,
            slot.clone(),
            LiftStatus::default(),
            control,
            outputs,
        );
        (lift, goals_tx, slot)
    }

    /// `at` as nanoseconds on the runtime clock.
    fn ns_of(at: SystemTime) -> i64 {
        ns_from_wire(at).expect("a time after the epoch")
    }

    /// Seed `lift` at `now_ns` on the runtime clock, as the loop seeds it,
    /// and the loop's runtime ticks from there ([`runtime_ticks_from`]).
    fn seed(lift: &mut Lift<impl LiftOutputs>, now_ns: Option<i64>) -> LastTick<i64> {
        lift.seed(now_ns);
        runtime_ticks_from(now_ns)
    }

    // The loop's runtime ticks start at the seed's reading: a first tick that reads before it
    // is a step back, and with no reading at the seed there is none to go back from.
    #[test]
    fn the_loops_runtime_ticks_start_at_the_seeds_reading() {
        assert_eq!(
            runtime_ticks_from(Some(1_000)).went_back_to(Some(900)),
            Some(900)
        );
        assert_eq!(runtime_ticks_from(None).went_back_to(Some(0)), None);
    }

    /// The loop's reading of `lift` on a tick at `now_ns`, the step back of
    /// the runtime clock read against `ticks`, the loop's runtime ticks
    /// ([`LastTick::went_back_to`]).
    fn reading_of(
        lift: &mut Lift<impl LiftOutputs>,
        ticks: &mut LastTick<i64>,
        now_ns: Option<i64>,
    ) -> LiftReading {
        let went_back_to = ticks.went_back_to(now_ns);
        LiftReading::of(lift, now_ns, went_back_to)
    }

    /// A limb is stale for a stale follower, held for the lift's silence
    /// while the lift holds the limbs, and fresh otherwise.
    #[test]
    fn a_limbs_readiness_is_its_followers_then_the_lifts() {
        for admission in [Admission::Live, Admission::Reanchor] {
            assert_eq!(readiness_of(admission, false), Readiness::Fresh);
            assert_eq!(readiness_of(admission, true), Readiness::LiftHeld);
        }
        assert_eq!(readiness_of(Admission::Stale, true), Readiness::Stale);
        assert_eq!(readiness_of(Admission::Stale, false), Readiness::Stale);
    }

    /// While the loop holds the limbs for the lift's silence, each gripper
    /// its leader streams has no target, its follower stale or not, and
    /// keeps the governed opening the last tick left it.
    #[tokio::test]
    async fn each_gripper_the_lift_holds_is_silent_on_its_wire_stale_or_not() {
        const GOVERNED: f64 = 0.6;
        let mut channels = PerArm::from_fn(|_| {
            let (mut channels, _, _) = arm_channels();
            channels.gripper_leader = LeaderActivity::streaming_always();
            channels.gripper_command.send_replace(cmd(0.0));
            channels
        });
        let mut commanded = PerArm::from_fn(|_| CommandedOpening::idle(GOVERNED));
        let targets = step_grippers(
            &mut PerArm::from_fn(|_| None),
            &mut channels,
            &mut commanded,
            PerArm::from_fn(|_| MeasuredOpening {
                frac: 0.4,
                fresh: false,
            }),
            PerArm::new([Readiness::Stale, Readiness::LiftHeld]),
            true,
            PerArm::from_fn(|_| None),
            StepBack::default(),
            Instant::now(),
        )
        .await;
        assert_eq!(targets, PerArm::from_fn(|_| None));
        assert_eq!(
            commanded.map(|_, opening| opening.frac),
            PerArm::from_fn(|_| GOVERNED)
        );
    }

    /// The lift holds the arms while it is silent with its last measurement
    /// the stop distance or farther from its last command, and never while it
    /// reports. The command and the stop distance are binary fractions, so a
    /// measurement the stop distance off the command lies exactly that far.
    #[test]
    fn a_silent_lift_away_from_its_command_holds_the_arms() {
        let commanded = 0.25;
        let reading = |reporting, position| LiftReading {
            newest: lift_at(position, measured_at()),
            reporting,
            commanded,
        };
        let d_stop = 1.0 / 128.0;
        assert_eq!((commanded + d_stop) - commanded, d_stop);
        assert!(reading(false, commanded + d_stop).holds_arms(d_stop));
        assert!(reading(false, commanded - d_stop).holds_arms(d_stop));
        assert!(!reading(false, commanded + 0.5 * d_stop).holds_arms(d_stop));
        assert!(!reading(true, commanded + 0.1).holds_arms(d_stop));
    }

    /// A step back of the runtime clock: the tick that sees it lets go of
    /// each sample that counts after the clock's reading. One that counts at
    /// or before it stays, and the lift reports on it while it is fresh;
    /// with none, the lift reads silent until a sample arrives, which it then
    /// reports and which a report of that time carries.
    #[test]
    fn a_step_back_of_the_clock_lets_go_of_the_samples_after_it() {
        let before = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, before)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let mut ticks = seed(&mut lift, Some(ns_of(before)));
        let later = before + Duration::from_millis(100);
        measured_tx.send_replace(Some(lift_at(0.11, later)));
        assert!(reading_of(&mut lift, &mut ticks, Some(ns_of(later))).reporting);

        let a_little_back = before + Duration::from_millis(50);
        let reading = reading_of(&mut lift, &mut ticks, Some(ns_of(a_little_back)));
        assert!(reading.reporting, "the sample at {before:?} stays");
        assert_eq!(lift.kept_ns(), [ns_of(before)]);
        let reading = reading_of(&mut lift, &mut ticks, Some(ns_of(before)));
        assert!(
            reading.reporting,
            "the sample that counts at the reading stays"
        );
        assert_eq!(lift.kept_ns(), [ns_of(before)]);

        let back = before - Duration::from_secs(60);
        let reading = reading_of(&mut lift, &mut ticks, Some(ns_of(back)));
        assert!(
            !reading.reporting,
            "no sample counts at or before the reading"
        );
        measured_tx.send_replace(Some(lift_at(0.12, back)));
        let reading = reading_of(&mut lift, &mut ticks, Some(ns_of(back)));
        assert!(reading.reporting, "the first sample after the step");
        assert_eq!(reading.newest, lift_at(0.12, back));
        assert_eq!(
            lift_for(Some(&lift), Some(ns_of(back)), back),
            Some(Some(lift_at(0.12, back)))
        );
    }

    /// lift_state's silence.
    fn lift_silence() -> Duration {
        Duration::from_nanos(SILENT_AFTER_NS.unsigned_abs())
    }

    /// A sample stamped ahead of the runtime clock counts at its arrival: the
    /// window holds no time after the clock's reading, a report of that
    /// reading carries the sample, and the lift falls silent lift_state's
    /// silence after its arrival.
    #[test]
    fn a_sample_stamped_ahead_of_the_clock_counts_at_its_arrival() {
        let at = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let mut ticks = seed(&mut lift, Some(ns_of(at)));
        let arrival = at + Duration::from_millis(1);
        let ahead = arrival + Duration::from_millis(5);
        measured_tx.send_replace(Some(lift_at(0.11, ahead)));
        assert!(reading_of(&mut lift, &mut ticks, Some(ns_of(arrival))).reporting);
        let kept = lift.kept_ns();
        assert!(
            kept.iter().all(|&kept_ns| kept_ns <= ns_of(arrival)),
            "kept {kept:?}, read at {}",
            ns_of(arrival)
        );
        assert_eq!(
            lift_for(Some(&lift), Some(ns_of(arrival)), arrival),
            Some(Some(lift_at(0.11, ahead))),
            "a report of the clock's reading carries the sample as stamped"
        );
        let after = arrival + lift_silence() + Duration::from_nanos(1);
        assert!(!reading_of(&mut lift, &mut ticks, Some(ns_of(after))).reporting);
    }

    /// The lift's status follows each tick's reading: it does not report
    /// before the first tick, reports on a tick that reads a fresh sample,
    /// and does not report on a tick the runtime clock gives no time.
    #[test]
    fn the_lifts_status_follows_each_ticks_reading() {
        let at = measured_at();
        let (_measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let status = lift.status().clone();
        let mut ticks = seed(&mut lift, Some(ns_of(at)));
        assert!(!status.reports(), "before the first tick");
        assert!(reading_of(&mut lift, &mut ticks, Some(ns_of(at))).reporting);
        assert!(status.reports(), "a tick that reads a fresh sample");
        assert!(!reading_of(&mut lift, &mut ticks, None).reporting);
        assert!(!status.reports(), "a tick the clock gives no time");
    }

    /// The last sample of a lift's follower, stamped 10 s ahead of the
    /// runtime clock, counts at its arrival: the lift's status reports on
    /// the tick that takes it and is silent on a tick 1 s later, while the
    /// sample's stamp still lies ahead of the clock.
    #[test]
    fn the_lifts_status_is_silent_a_second_after_a_last_sample_stamped_ahead() {
        let at = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let status = lift.status().clone();
        let mut ticks = seed(&mut lift, Some(ns_of(at)));
        let arrival = at + Duration::from_millis(10);
        let ahead = arrival + Duration::from_secs(10);
        measured_tx.send_replace(Some(lift_at(0.11, ahead)));
        reading_of(&mut lift, &mut ticks, Some(ns_of(arrival)));
        assert!(status.reports(), "the tick that takes the sample");
        let a_second_later = arrival + Duration::from_secs(1);
        let reading = reading_of(&mut lift, &mut ticks, Some(ns_of(a_second_later)));
        assert_eq!(reading.newest, lift_at(0.11, ahead));
        assert!(!status.reports(), "1 s after the sample's arrival");
    }

    /// The time `ns` nanoseconds from the Unix epoch, before it for `ns`
    /// below 0.
    fn time_of_ns(ns: i64) -> SystemTime {
        let from_epoch = Duration::from_nanos(ns.unsigned_abs());
        if ns < 0 {
            SystemTime::UNIX_EPOCH - from_epoch
        } else {
            SystemTime::UNIX_EPOCH + from_epoch
        }
    }

    /// A sample whose stamp no time of the runtime clock's nanoseconds holds,
    /// 100 ms before the clock's origin or past the last of them, counts at
    /// no time, on a simulation clock that starts at 0: the window keeps
    /// neither the seed nor a sample so stamped that arrives at 300 ms, the
    /// lift is silent, and a report of the stamp or of the arrival carries
    /// nothing.
    #[test]
    fn a_sample_whose_stamp_the_clock_does_not_hold_is_not_kept() {
        let before_the_origin = time_of_ns(-100_000_000);
        let past_the_last = time_of_ns(i64::MAX) + Duration::from_secs(1);
        for stamp in [before_the_origin, past_the_last] {
            let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, stamp)));
            let (mut lift, _goals, _slot) = test_lift(measured, false);
            let mut ticks = seed(&mut lift, Some(0));
            measured_tx.send_replace(Some(lift_at(0.11, stamp)));
            let arrival_ns = 300_000_000;
            let reading = reading_of(&mut lift, &mut ticks, Some(arrival_ns));
            assert!(!reading.reporting, "stamped {stamp:?}");
            assert!(lift.kept_ns().is_empty(), "stamped {stamp:?}");
            for report in [stamp, time_of_ns(arrival_ns)] {
                assert_eq!(
                    lift_for(Some(&lift), Some(arrival_ns), report),
                    None,
                    "stamped {stamp:?}, a report of {report:?}"
                );
            }
        }
    }

    /// Two samples stamped ahead of a clock that moves in steps, each read
    /// while the clock reads X: both count at X, the later stamped is kept,
    /// and the lift and a report of X carry it.
    #[test]
    fn of_two_samples_that_count_at_one_reading_the_later_stamped_is_carried() {
        let before = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, before)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let mut ticks = seed(&mut lift, Some(ns_of(before)));
        let x = before + Duration::from_millis(20);
        let earlier = lift_at(0.11, x + Duration::from_millis(3));
        let later = lift_at(0.12, x + Duration::from_millis(6));
        for sample in [earlier, later] {
            measured_tx.send_replace(Some(sample));
            reading_of(&mut lift, &mut ticks, Some(ns_of(x)));
        }
        assert_eq!(lift.kept_ns().last(), Some(&ns_of(x)));
        assert_eq!(lift.reporting(Some(ns_of(x))), Some(later));
        assert_eq!(
            lift_for(Some(&lift), Some(ns_of(x)), later.timestamp),
            Some(Some(later))
        );
    }

    /// A tick reads the lift at T, its sample of T + 5 ms arrives, the
    /// runtime clock steps back 60 s, and the next tick reads that sample. It
    /// counts at its arrival, so the lift reports, the first sample stamped
    /// after that arrival replaces it, a report of the new times carries that
    /// sample, and the lift falls silent lift_state's silence after it.
    #[test]
    fn a_late_sample_from_before_a_step_back_counts_at_its_arrival() {
        let t = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, t)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let mut ticks = seed(&mut lift, Some(ns_of(t)));
        assert!(reading_of(&mut lift, &mut ticks, Some(ns_of(t))).reporting);
        measured_tx.send_replace(Some(lift_at(0.11, t + Duration::from_millis(5))));
        let back = t - Duration::from_secs(60);
        assert!(reading_of(&mut lift, &mut ticks, Some(ns_of(back))).reporting);
        let kept = lift.kept_ns();
        assert!(
            kept.iter().all(|&kept_ns| kept_ns <= ns_of(back)),
            "kept {kept:?}, read at {}",
            ns_of(back)
        );
        let next = back + Duration::from_millis(10);
        measured_tx.send_replace(Some(lift_at(0.12, next)));
        assert!(reading_of(&mut lift, &mut ticks, Some(ns_of(next))).reporting);
        assert_eq!(
            lift_for(Some(&lift), Some(ns_of(next)), next),
            Some(Some(lift_at(0.12, next)))
        );
        let silent = next + lift_silence() + Duration::from_nanos(1);
        assert!(!reading_of(&mut lift, &mut ticks, Some(ns_of(silent))).reporting);
    }

    /// The sample the lift's follower sent last before its sender closed is
    /// kept like any other: the tick that reads it reports it.
    #[test]
    fn the_last_sample_before_the_lifts_measurements_close_is_kept() {
        let at = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let mut ticks = seed(&mut lift, Some(ns_of(at)));
        let last = lift_at(0.11, at + Duration::from_millis(10));
        measured_tx.send_replace(Some(last));
        drop(measured_tx);
        let now = Some(ns_of(last.timestamp));
        assert_eq!(reading_of(&mut lift, &mut ticks, now).newest, last);
        assert_eq!(lift.reporting(now), Some(last));
    }

    /// The lift's window as its rule states it, over every sample the loop
    /// took on a tick the runtime clock gave a reading: a sample stamped
    /// before the clock's origin counts at no time, and the rule takes
    /// nothing from it; each other counts at the earlier of its stamp and its
    /// arrival, and orders by that time, then by its stamp. A sample that
    /// orders after every sample kept is kept, and lets go of each kept that
    /// counts at its time or more than lift_state's silence before it; a tick
    /// whose reading comes before the last reading the clock gave lets go of
    /// each kept that counts after its reading.
    #[derive(Default)]
    struct WindowModel {
        taken: Vec<Taken>,
        clock_ns: Option<i64>,
    }

    /// A sample the loop took, its stamp and the time it counts at (ns), and
    /// whether the rule keeps it.
    struct Taken {
        measured: LiftState,
        stamp_ns: i64,
        counted_ns: i64,
        kept: bool,
    }

    impl Taken {
        fn order(&self) -> (i64, i64) {
            (self.counted_ns, self.stamp_ns)
        }
    }

    impl WindowModel {
        /// A tick at `now_ns` that takes `arrived`, a sample and its stamp
        /// (ns), when one arrived.
        fn tick(&mut self, now_ns: Option<i64>, arrived: Option<(LiftState, i64)>) {
            let Some(now_ns) = now_ns else {
                return;
            };
            if self.clock_ns.is_some_and(|last_ns| now_ns < last_ns) {
                self.let_go(|taken| taken.counted_ns > now_ns);
            }
            self.clock_ns = Some(now_ns);
            let Some((measured, stamp_ns)) = arrived.filter(|&(_, stamp_ns)| stamp_ns >= 0) else {
                return;
            };
            let counted_ns = stamp_ns.min(now_ns);
            let kept = self
                .newest()
                .is_none_or(|newest| newest.order() < (counted_ns, stamp_ns));
            if kept {
                self.let_go(|taken| {
                    taken.counted_ns == counted_ns
                        || counted_ns - taken.counted_ns > SILENT_AFTER_NS
                });
            }
            self.taken.push(Taken {
                measured,
                stamp_ns,
                counted_ns,
                kept,
            });
        }

        fn let_go(&mut self, goes: impl Fn(&Taken) -> bool) {
            self.taken
                .iter_mut()
                .filter(|taken| goes(taken))
                .for_each(|taken| taken.kept = false);
        }

        fn kept(&self) -> impl Iterator<Item = &Taken> {
            self.taken.iter().filter(|taken| taken.kept)
        }

        fn newest(&self) -> Option<&Taken> {
            self.kept().max_by_key(|taken| taken.order())
        }

        /// The newest kept while it is at most lift_state's silence old at
        /// `now_ns`, and none while the clock gives no time.
        fn reporting(&self, now_ns: Option<i64>) -> Option<LiftState> {
            let now_ns = now_ns?;
            self.newest()
                .filter(|newest| now_ns - newest.counted_ns <= SILENT_AFTER_NS)
                .map(|newest| newest.measured)
        }

        /// The newest kept that counts at or before `at_ns`.
        fn at_or_before(&self, at_ns: i64) -> Option<LiftState> {
            self.kept()
                .filter(|taken| taken.counted_ns <= at_ns)
                .max_by_key(|taken| taken.order())
                .map(|taken| taken.measured)
        }

        /// The time each sample taken counts at.
        fn counted_times(&self) -> Vec<i64> {
            self.taken.iter().map(|taken| taken.counted_ns).collect()
        }
    }

    /// Over any run of the runtime clock's readings, forward, repeated, back,
    /// onto the time a sample taken counts at, and none, from a simulation
    /// clock's start near 0 or from [`measured_at`], a fixed time of its own,
    /// and samples of the lift stamped behind, at and ahead of the clock,
    /// before its origin among them, each taken on the loop's next tick: the
    /// lift reports what its rule keeps ([`WindowModel`]), and a report of
    /// any time carries the sample the rule carries.
    #[hegel::test]
    fn the_lift_reports_and_carries_what_its_rule_keeps(tc: hegel::TestCase) {
        use hegel::generators::{self as gs, Generator};
        let tick_ns =
            i64::try_from(arm_launch().cycle_period.as_nanos()).expect("a period within i64");
        let start_ns: i64 = tc.draw(hegel::one_of!(
            gs::integers().min_value(0).max_value(2 * SILENT_AFTER_NS),
            gs::just(ns_of(measured_at())),
        ));
        let first = lift_at(0.0, time_of_ns(start_ns));
        let (measured_tx, measured) = watch::channel(Some(first));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        let mut runtime_ticks = seed(&mut lift, Some(start_ns));
        let mut model = WindowModel::default();
        model.tick(Some(start_ns), Some((first, start_ns)));
        let mut last_ns = start_ns;
        let ticks: u32 = tc.draw(gs::integers().min_value(1).max_value(40));
        for tick in 1..=ticks {
            let now_ns: Option<i64> = tc.draw(hegel::one_of!(
                gs::integers()
                    .min_value(1)
                    .max_value(2 * tick_ns)
                    .map(move |ahead| Some(last_ns + ahead)),
                gs::just(Some(last_ns)),
                gs::integers()
                    .min_value(1)
                    .max_value(2 * SILENT_AFTER_NS)
                    .map(move |back| Some((last_ns - back).max(0))),
                gs::sampled_from(model.counted_times()).map(Some),
                gs::just(None),
            ));
            let offset: Option<i64> = tc.draw(gs::optional(hegel::one_of!(
                gs::integers().min_value(-2 * SILENT_AFTER_NS).max_value(-1),
                gs::just(0),
                gs::integers().min_value(1).max_value(2 * SILENT_AFTER_NS),
            )));
            let arrived = offset.map(|offset| {
                let stamp_ns = now_ns.unwrap_or(last_ns) + offset;
                (lift_at(f64::from(tick), time_of_ns(stamp_ns)), stamp_ns)
            });
            if let Some((sample, _)) = arrived {
                measured_tx.send_replace(Some(sample));
            }
            reading_of(&mut lift, &mut runtime_ticks, now_ns);
            model.tick(now_ns, arrived);
            assert_eq!(
                lift.reporting(now_ns),
                model.reporting(now_ns),
                "read at {now_ns:?}"
            );
            let Some(now_ns) = now_ns else {
                continue;
            };
            last_ns = now_ns;
            let reports: Vec<i64> = tc.draw(
                gs::vecs(hegel::one_of!(
                    gs::integers()
                        .min_value(-2 * SILENT_AFTER_NS)
                        .max_value(2 * SILENT_AFTER_NS)
                        .map(move |offset| now_ns + offset),
                    gs::sampled_from(model.counted_times()),
                ))
                .min_size(1)
                .max_size(3),
            );
            for report_ns in reports {
                assert_eq!(
                    CountedAt::of(time_of_ns(report_ns), now_ns)
                        .and_then(|at| lift.at_or_before(at)),
                    model.at_or_before(report_ns.min(now_ns)),
                    "a report of {report_ns} read at {now_ns}"
                );
            }
        }
    }

    /// On the tick an arm turns held for the lift's silence its running move
    /// fails `attempt_failed`, its slot freed before the end is built, and its
    /// command sets out for the joints it measures; while it stays held a
    /// leader's command is not followed and a queued goal is refused in the
    /// lift's words.
    #[tokio::test]
    async fn an_arm_held_for_the_lifts_silence_fails_its_move_and_holds_where_it_stands() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let measured = [0.1, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let mut planner = planner_holding(LEFT, held);
        let (mut channels, measured_tx, goal_tx, claim) = claimed_arm_channels();
        measured_tx.send_replace(Some(standing_at(held)));
        let (witness, ends) = Witness::of(&channels.move_slot, None);
        goal_tx
            .send(Goal::Joint {
                target: [0.5; ARM_DOF],
                duration: Duration::from_secs(1),
                reply: planner::JointReply::MoveArmJoints {
                    ctx: Box::new(witness),
                    settle: Settle {
                        tolerance: [0.01; ARM_DOF],
                        timeout: Duration::from_secs(1),
                    },
                    contact: ContactGap::NONE,
                },
                move_slot: claim,
            })
            .await
            .expect("queue the goal");
        let start = Instant::now();
        tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            None,
            StepBack::default(),
            start,
        )
        .await;
        assert!(seen(&ends).is_empty(), "the move runs");

        measured_tx.send_replace(Some(standing_at(measured)));
        channels.leader.note();
        channels
            .command
            .send_replace(Some(Upstream::Joints([0.3; ARM_DOF])));
        let turned = tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            Some(true),
            StepBack::default(),
            start + Duration::from_millis(10),
        )
        .await;
        assert_eq!(
            seen(&ends),
            [(
                WitnessedEnd::Failed(lift_silent_arm_failure().into()),
                false
            )]
        );
        assert!(!channels.move_slot.is_claimed());
        assert!(turned.holds, "the command steps as a hold");
        let toward = |q: &JointVec| distance_to_segment(q, &measured, &measured);
        assert!(
            toward(&turned.candidate) < toward(&held),
            "the command sets out for the measured joints: {:?}",
            turned.candidate
        );
        planner.commit(turned.candidate);

        let (queued_slot, queued_claim) = claimed_move_slot();
        let (done_tx, mut done_rx) = mpsc::channel(1);
        goal_tx
            .send(Goal::posture_share([0.5; ARM_DOF], done_tx, queued_claim))
            .await
            .expect("queue the goal");
        let stays = tick_arm(
            &mut channels,
            &mut planner,
            Admission::Live,
            Some(false),
            StepBack::default(),
            start + Duration::from_millis(20),
        )
        .await;
        assert_eq!(
            done_rx.try_recv().expect("the queued goal ends"),
            Outcome::Failed(lift_silent_refusal().labelled(arm_name(LEFT)))
        );
        assert!(!queued_slot.is_claimed());
        assert!(
            stays
                .candidate
                .iter()
                .zip(&measured)
                .zip(&held)
                .all(|((c, m), h)| { (c - m).abs() <= (h - m).abs() + 1e-12 }),
            "the leader's command is not followed: {:?}",
            stays.candidate
        );
    }

    /// What a goal of the lift that a stop ended before it ran saw: cancelled
    /// for `reason`, the lift measured at 0.1 m, its slot freed before the end
    /// was built.
    fn stopped_at_0_1(reason: &str) -> [(WitnessedEnd, bool); 1] {
        let end = WitnessedEnd::LiftCancelled {
            reason: reason.to_string(),
            final_position: 0.1,
        };
        [(end, false)]
    }

    /// A goal of the lift that a stop came before during the seed, after its
    /// admission, ends cancelled for the stop's reason when the seed takes it,
    /// the lift measured where it stands, its slot freed before its end is
    /// built.
    #[tokio::test]
    async fn a_lift_goal_a_stop_came_before_during_the_seed_ends_cancelled() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (left, _left_measured, _left_goals) = arm_channels();
        let (right, _right_measured, _right_goals) = arm_channels();
        let channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        let (_requests_tx, mut requests) = mpsc::channel(1);
        let (_measured_tx, measured) = watch::channel(Some(lift_at(0.1, measured_at())));
        let (mut lift, goals, slot) = test_lift(measured, false);
        let (witness, ends) = Witness::of(&slot, None);
        let claim = slot.claim().expect("a free lift");
        assert!(slot.stop_unstarted("stopped: the operator asked"));
        goals
            .try_send(lift_goal(0.2, witness, vec![claim]))
            .unwrap_or_else(|_| panic!("room for the goal"));
        tokio::select! {
            _ = seed_all(channels, &mut planners, &mut requests, Some(&mut lift)) => {
                panic!("the seed ended while the arms are silent");
            }
            () = async {
                while seen(&ends).is_empty() {
                    tokio::task::yield_now().await;
                }
            } => {}
        }
        assert_eq!(seen(&ends), stopped_at_0_1("stopped: the operator asked"));
    }

    /// A goal of the lift that a stop came before, after its admission, ends
    /// cancelled for the stop's reason when the loop takes it, its slot freed
    /// before its end is built; one with no stop before it goes to the run.
    #[tokio::test]
    async fn a_stop_before_the_tick_that_takes_a_lift_goal_ends_the_goal() {
        let (_measured_tx, measured) = watch::channel(Some(lift_at(0.1, measured_at())));
        let (mut lift, goals, slot) = test_lift(measured, false);
        lift.seed(Some(ns_of(measured_at())));
        let (witness, ends) = Witness::of(&slot, None);
        let claim = slot.claim().expect("a free lift");
        goals
            .try_send(lift_goal(0.2, witness, vec![claim]))
            .unwrap_or_else(|_| panic!("room for the goal"));
        assert!(slot.stop_unstarted("stopped: the operator asked"));
        assert!(take_lift_goal(&mut lift, 0.1).await.is_none());
        assert_eq!(seen(&ends), stopped_at_0_1("stopped: the operator asked"));
        assert!(!slot.is_claimed());

        let (witness, ends) = Witness::of(&slot, None);
        let claim = slot.claim().expect("a free lift");
        goals
            .try_send(lift_goal(0.2, witness, vec![claim]))
            .unwrap_or_else(|_| panic!("room for the goal"));
        let taken = take_lift_goal(&mut lift, 0.1)
            .await
            .expect("the goal arrives");
        assert_eq!(taken.request.target, 0.2);
        assert!(seen(&ends).is_empty());
    }

    /// A stop ends a goal of the lift queued for the loop, cancelled, its
    /// slot freed before its end is built, and names the lift; it names the
    /// lift for a goal the run ends and for a goal it marks on the slot, and
    /// not for a lift with none.
    #[tokio::test]
    async fn a_stop_names_the_lift_for_each_goal_it_ends() {
        let (_measured_tx, measured) = watch::channel(Some(lift_at(0.1, measured_at())));
        let (mut lift, goals, slot) = test_lift(measured.clone(), false);
        lift.seed(Some(ns_of(measured_at())));
        assert!(!stop_lift(&mut lift, "stopped").await, "no goal");

        let (witness, ends) = Witness::of(&slot, None);
        goals
            .try_send(lift_goal(0.2, witness, vec![slot.claim().expect("free")]))
            .unwrap_or_else(|_| panic!("room for the goal"));
        assert!(stop_lift(&mut lift, "stopped").await);
        assert_eq!(seen(&ends), stopped_at_0_1("stopped"));

        let held = slot.claim().expect("free");
        assert!(stop_lift(&mut lift, "stopped").await, "the slot is marked");
        assert_eq!(slot.take_stop(), Some("stopped".to_string()));
        drop(held);

        let (mut running, _goals, _slot) = test_lift(measured, true);
        running.seed(Some(ns_of(measured_at())));
        assert!(
            stop_lift(&mut running, "stopped").await,
            "the run ends its goal"
        );
    }

    /// A goal of the lift during the seed fails `attempt_failed` at once,
    /// naming each part that has not reported, its slot freed before its end
    /// is built.
    #[tokio::test]
    async fn a_lift_goal_during_the_seed_fails_naming_the_parts_that_have_not_reported() {
        let held = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
        let (mut left, left_measured, _left_goals) = arm_channels();
        let (mut right, _right_measured, _right_goals) = arm_channels();
        let (_left_gripper, silent) = watch::channel(None);
        left.gripper = silent;
        let (_right_gripper, silent) = watch::channel(None);
        right.gripper = silent;
        left_measured.send_replace(Some(standing_at(held)));
        let channels = PerArm::new([left, right]);
        let mut planners = PerArm::new([planner_holding(LEFT, held), planner_holding(RIGHT, held)]);
        let (_requests_tx, mut requests) = mpsc::channel(1);
        let (_measured_tx, measured) = watch::channel(None);
        let (mut lift, goals, slot) = test_lift(measured, false);
        let (witness, ends) = Witness::of(&slot, None);
        goals
            .try_send(lift_goal(0.2, witness, vec![slot.claim().expect("free")]))
            .unwrap_or_else(|_| panic!("room for the goal"));
        tokio::select! {
            _ = seed_all(channels, &mut planners, &mut requests, Some(&mut lift)) => {
                panic!("the seed ended while parts are silent");
            }
            () = async {
                while seen(&ends).is_empty() {
                    tokio::task::yield_now().await;
                }
            } => {}
        }
        let silent = ["left_gripper", "right_arm", "right_gripper", "lift"];
        assert_eq!(
            seen(&ends),
            [(WitnessedEnd::Failed(lift_seed_failure(&silent)), false)]
        );
        let (left, left_measured, _) = arm_channels();
        let (right, _, _) = arm_channels();
        left_measured.send_replace(Some(standing_at(held)));
        let (_silent_tx, silent) = watch::channel(None);
        assert_eq!(
            unreported(&left, &right, Some(("lift", &silent))),
            ["left_gripper", "right_arm", "right_gripper", "lift"]
        );
        assert_eq!(
            lift_seed_failure(&["left_gripper", "right_arm", "right_gripper", "lift"]),
            PathFailure::Failed(Failure::new(
                FailureKind::AttemptFailed,
                "left_gripper, right_arm, right_gripper, lift have not reported a first state \
                 yet: retry once each reports"
            ))
        );
    }

    /// A report carries the lift's newest measurement that counts at or
    /// before its time while the lift reports, a report stamped ahead of the
    /// clock counting at the clock's reading; none while the lift is silent
    /// and while the clock gives no time; and a robot with no lift reports
    /// none, whatever the clock reads.
    #[test]
    fn a_report_carries_the_lifts_measurement_at_its_time() {
        let at = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        lift.seed(Some(ns_of(at)));
        let later = at + Duration::from_millis(20);
        measured_tx.send_replace(Some(lift_at(0.11, later)));
        lift.read(Some(ns_of(later)));
        let now = Some(ns_of(later));
        assert_eq!(lift_for(Some(&lift), now, at), Some(Some(lift_at(0.1, at))));
        assert_eq!(
            lift_for(Some(&lift), now, later),
            Some(Some(lift_at(0.11, later)))
        );
        assert_eq!(
            lift_for(Some(&lift), now, later + Duration::from_millis(5)),
            Some(Some(lift_at(0.11, later))),
            "a report ahead of the clock counts at its reading"
        );
        let silent = Some(ns_of(later + lift_silence() + Duration::from_nanos(1)));
        assert_eq!(
            lift_for(Some(&lift), silent, later),
            None,
            "the lift is silent"
        );
        assert_eq!(lift_for(Some(&lift), None, later), None, "no clock");
        assert_eq!(lift_for(None::<&Lift<Unsent>>, None, at), Some(None));
    }

    /// The lift's window keeps a measurement only when it is newer than the
    /// newest kept: one that arrives out of order adds nothing, and the lift
    /// reports the newest, which a report of its time carries.
    #[test]
    fn a_measurement_older_than_the_newest_kept_adds_nothing() {
        let at = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        lift.seed(Some(ns_of(at)));
        let newer = at + Duration::from_millis(20);
        let between = at + Duration::from_millis(10);
        let now = ns_of(newer);
        measured_tx.send_replace(Some(lift_at(0.12, newer)));
        lift.read(Some(now));
        measured_tx.send_replace(Some(lift_at(0.11, between)));
        lift.read(Some(now));
        assert_eq!(lift.reporting(Some(now)), Some(lift_at(0.12, newer)));
        assert_eq!(
            lift_for(Some(&lift), Some(now), newer),
            Some(Some(lift_at(0.12, newer)))
        );
        assert_eq!(
            lift_for(Some(&lift), Some(now), between),
            Some(Some(lift_at(0.1, at))),
            "the measurement out of order is not kept"
        );
    }

    /// The lift's window lets go of each measurement that counts more than
    /// lift_state's silence before the newest, and keeps one that counts that
    /// long before it.
    #[test]
    fn the_window_lets_go_of_a_measurement_older_than_the_silence() {
        let at = measured_at();
        let (measured_tx, measured) = watch::channel(Some(lift_at(0.1, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        lift.seed(Some(ns_of(at)));
        let seeded = CountedAt::of(at, ns_of(at)).expect("a stamp after the epoch");
        let silent_after = at + lift_silence();
        measured_tx.send_replace(Some(lift_at(0.11, silent_after)));
        lift.read(Some(ns_of(silent_after)));
        assert_eq!(lift.at_or_before(seeded), Some(lift_at(0.1, at)));
        let past = silent_after + Duration::from_nanos(1);
        measured_tx.send_replace(Some(lift_at(0.12, past)));
        lift.read(Some(ns_of(past)));
        assert_eq!(lift.at_or_before(seeded), None);
    }

    /// The snapshot of the platform's arms stands on the frame of its own
    /// lift value: each grasp pose is the one at the lift's measurement at
    /// the arms' time, whichever frame the planners stand on this tick.
    #[test]
    fn a_snapshot_stands_on_the_frame_of_its_own_lift_value() {
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        let at = measured_at();
        let mut planners = PerArm::from_fn(|arm| {
            let model = bundled_arm(PLATFORM, arm);
            let base = model
                .base_frame_at(&[0.0])
                .expect("the lift's one position");
            let cfg = PlanConfig {
                limits: model.limits(),
                ..plan_config()
            };
            let mut planner = Planner::new(arm, model, &base, cfg);
            planner.commit(home[arm]);
            planner
        });
        let tick_frame = planners[LEFT].base_frame_at(&[0.3]);
        planners[LEFT].stand(&tick_frame);
        let (left, left_measured, _) = arm_channels();
        let (right, right_measured, _) = arm_channels();
        let mut channels = PerArm::new([left, right]);
        left_measured.send_replace(Some(standing_at(home[LEFT])));
        right_measured.send_replace(Some(standing_at(home[RIGHT])));
        let openings: PerArm<_, ARMS> = PerArm::from_fn(|_| {
            watch::channel(Some(GripperState {
                fraction: 0.5,
                effort: 0.0,
                max_effort: 0.0,
            }))
        });
        let (gripper_txs, grippers) = openings.unzip();
        for arm in PerArm::<(), ARMS>::ids() {
            channels[arm].gripper = grippers[arm].clone();
        }
        let (_measured_tx, measured) = watch::channel(Some(lift_at(0.2, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        lift.seed(Some(ns_of(at)));
        let live = PerArm::new([Admission::Live, Admission::Live]);
        let gathered = gathered_limbs(&channels, live, live).expect("every limb live");
        let snapshot = limb_state_snapshot(gathered, &planners, Some(&lift), Some(ns_of(at)))
            .expect("the lift's measurement at the arms' time");
        assert_eq!(snapshot.lift, Some(lift_at(0.2, at)));
        assert_eq!(snapshot.measured_at, at);
        for arm in PerArm::<(), ARMS>::ids() {
            let model = bundled_arm(PLATFORM, arm);
            let base = model
                .base_frame_at(&[0.2])
                .expect("the lift's one position");
            assert_eq!(
                snapshot.poses[arm],
                model.root_ee_pose(&base, &home[arm]),
                "{arm:?}"
            );
        }
        drop(gripper_txs);
    }

    /// The parts flag is recorded on a tick whose limbs are all live, at the
    /// newest of the arms' times, and not on one with a limb that is not, so
    /// the base reads false once the flags' span passes with an arm stale.
    #[test]
    fn the_parts_flag_goes_false_once_an_arm_stays_stale_past_its_span() {
        let mut governor = Governor::build(
            description(PLATFORM),
            &meshes(PLATFORM),
            arm_launch().governor,
        )
        .expect("the platform's governor");
        let outline = description(PLATFORM).outline().expect("an outline");
        let span = Duration::from_millis(80);
        let parts = PartsReadout {
            footprint: Footprint::parse(&outline.corners()).expect("a footprint"),
            flags: StampedFlags::new(span),
        };
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        let at = measured_at();
        let arms = PerArm::from_fn(|arm| standing_at(home[arm]));
        let grippers = PerArm::from_fn(|_| GripperState {
            fraction: 0.5,
            effort: 0.0,
            max_effort: 0.0,
        });
        parts.record(&mut governor, Some(arms), Some(grippers), &[0.1]);
        assert!(
            parts.flags.at(ns_of(at)),
            "the arms at home stand within it"
        );
        parts.record(&mut governor, None, Some(grippers), &[0.1]);
        assert!(parts.flags.at(ns_of(at + span)), "within the span");
        assert!(
            !parts.flags.at(ns_of(at + span + Duration::from_millis(1))),
            "a stale arm records nothing, and the span passes"
        );
    }

    /// The lift's setpoint of a hold step asks for no velocity, and that of
    /// any other step for its rate.
    #[test]
    fn a_lift_hold_step_is_published_with_no_velocity() {
        let mut filter = [LowPassFilter::from_cutoff(CUTOFF_HZ, DT).unwrap()];
        assert_eq!(
            published_velocity(&mut filter, &[0.2], &[0.1998], true, DT),
            [0.0]
        );
        let mut filter = [LowPassFilter::from_cutoff(CUTOFF_HZ, DT).unwrap()];
        let moved = published_velocity(&mut filter, &[0.2], &[0.1998], false, DT);
        assert!((moved[0] - 0.02).abs() < 1e-9, "{moved:?}");
    }

    /// The judgment of a move of the lift comes back once, on a later tick:
    /// a move the guard holds short fails `unreachable`, and a stopped
    /// judgment gives no verdict.
    #[tokio::test]
    async fn the_lifts_judgment_comes_back_once_on_a_later_tick() {
        let spacing = PositiveFinite::parse(0.00175).expect("a spacing");
        let guard = GuardAt::disabled(GovState::new(BOTH_HELD, PerArm::new([1.0, 1.0])));
        let mut checks = PathChecks::new(Arc::new(Mutex::new(Refusing)));
        assert_eq!(checks.lift_verdict(), None, "nothing judged");
        checks.judge_lift(guard.clone(), 0.1, 0.0, spacing);
        let verdict = loop {
            if let Some(verdict) = checks.lift_verdict() {
                break verdict;
            }
            tokio::task::yield_now().await;
        };
        assert!(
            matches!(verdict, Err(PathFailure::Unreachable(_))),
            "{verdict:?}"
        );
        assert_eq!(checks.lift_verdict(), None, "the verdict is taken once");

        let mut open = PathChecks::new(Arc::new(Mutex::new(OpenGuard)));
        open.judge_lift(guard, 0.1, 0.0, spacing);
        open.stop_lift();
        assert_eq!(open.lift_verdict(), None, "a stopped judgment gives none");
    }

    /// A port that records which arms' states and poses it relays.
    #[derive(Default)]
    struct Relaying {
        relayed: std::sync::Mutex<Vec<(&'static str, ArmId)>>,
    }

    impl Relaying {
        fn note(&self, what: &'static str, arm: ArmId) -> Result<(), PortError> {
            self.relayed.lock().expect("no panic").push((what, arm));
            Ok(())
        }
    }

    impl Outputs for Relaying {
        async fn send_arm_setpoint(
            &self,
            _: ArmId,
            _: SystemTime,
            _: &JointVec,
            _: &JointVec,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_gripper_setpoint(
            &self,
            _: ArmId,
            _: SystemTime,
            _: f64,
            _: Option<f64>,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn relay_arm_state(
            &self,
            arm: ArmId,
            _: SystemTime,
            _: &JointVec,
            _: &JointVec,
        ) -> Result<(), PortError> {
            self.note("joint_states", arm)
        }

        async fn relay_arm_pose(
            &self,
            arm: ArmId,
            _: &str,
            _: SystemTime,
            _: &Isometry3<f64>,
        ) -> Result<(), PortError> {
            self.note("pose_states", arm)
        }

        async fn relay_gripper_state(
            &self,
            _: ArmId,
            _: SystemTime,
            _: &GripperState,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_status(
            &self,
            _: SystemTime,
            _: f64,
            _: String,
            _: String,
            _: bool,
            _: bool,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_limb_states(&self, _: &str, _: &LimbStateSnapshot) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_transforms(&self, _: frame_tree::MovingMessage) -> Result<(), PortError> {
            Ok(())
        }
    }

    /// While the lift reports, each arm's joint state and grasp pose go up
    /// their leader slots; while it is silent the joint relay goes on, the
    /// arms' measurements live, and the pose relay pauses, as it needs the
    /// lift.
    #[tokio::test]
    async fn the_joint_relay_goes_on_and_the_pose_relay_pauses_while_the_lift_is_silent() {
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        let at = measured_at();
        let mut planners = PerArm::from_fn(|arm| {
            let model = bundled_arm(PLATFORM, arm);
            let base = model
                .base_frame_at(&[0.0])
                .expect("the lift's one position");
            Planner::new(arm, model, &base, plan_config())
        });
        let (left, left_measured, _) = arm_channels();
        let (right, right_measured, _) = arm_channels();
        let channels = PerArm::new([left, right]);
        left_measured.send_replace(Some(standing_at(home[LEFT])));
        right_measured.send_replace(Some(standing_at(home[RIGHT])));
        let (_measured_tx, measured) = watch::channel(Some(lift_at(0.2, at)));
        let (mut lift, _goals, _slot) = test_lift(measured, false);
        lift.seed(Some(ns_of(at)));
        let tree = control_core::robot_tree::RobotTree::new(
            Duration::from_secs(10),
            control_core::node_clock::NodeClock::wall(),
        )
        .expect("a window");
        let mut publishers = Publishers::new(
            Relaying::default(),
            crate::outputs::Stamping::new(
                runtime_clock,
                crate::transforms::JointTransforms::new(
                    description(PLATFORM),
                    Some(&platform_lift()),
                    SystemTime::UNIX_EPOCH,
                ),
            ),
            Arc::new(tree),
            frame_tree::Publisher {
                core_node: "core".to_string(),
                instance_id: "backbone_inst".to_string(),
            },
        );
        let live = PerArm::new([Admission::Live, Admission::Live]);
        let silent = at + lift_silence() + Duration::from_nanos(1);
        for (now, poses) in [(at, true), (silent, false)] {
            RUNTIME_NS.set(ns_of(now));
            publishers.port().relayed.lock().expect("no panic").clear();
            relay_upstream(
                &mut publishers,
                &channels,
                &mut planners,
                Some(&lift),
                live,
                live,
                UpstreamMode::Pose,
            )
            .await;
            let relayed = publishers.port().relayed.lock().expect("no panic").clone();
            let mut expected = vec![("joint_states", LEFT), ("joint_states", RIGHT)];
            if poses {
                expected.insert(1, ("pose_states", LEFT));
                expected.push(("pose_states", RIGHT));
            }
            assert_eq!(relayed, expected, "poses relayed: {poses}");
        }
    }

    // --- the loop's run ----------------------------------------------------

    /// The silence the loop allows the followers of a run that sets no limit
    /// of its own: a run's followers deliver once, at the seed, and no run of
    /// the tests reaches it on either time.
    const NEVER_STALE: Duration = Duration::from_secs(3600);

    /// The time a run of the loop runs on: the host's, paced by tokio's
    /// timer, which the tests pause, or the node's clock, which the run's port
    /// ticks with the runtime clock.
    #[derive(Clone, Copy, Debug)]
    enum RunTime {
        Host,
        NodeClock,
    }

    /// Where the lift of a run stands and is commanded at the seed (m).
    const LIFT_AT: f64 = 0.2;

    /// Where the lift of a run measures once something moved it (m): the
    /// governor's stop distance and farther from its command.
    const LIFT_MOVED_TO: f64 = 0.25;

    /// The opening the left gripper of a run measures: its jaws stand on an
    /// item, short of the closed setpoint its leader streams.
    const ON_THE_ITEM: f64 = 0.3;

    /// What the scenario of a run of the loop drives: the node's ends of the
    /// loop's channels, the sender of the lift's measurements, the loop's
    /// period, and the feed of the node's clock on a run on it.
    struct Scene {
        ends: NodeEnds,
        lift: watch::Sender<Option<LiftState>>,
        period: Duration,
        ticks: Option<Arc<TickFeed>>,
    }

    /// `by` as nanoseconds of the runtime clock.
    fn ns_in(by: Duration) -> i64 {
        i64::try_from(by.as_nanos()).expect("a span within i64 nanoseconds")
    }

    /// Set the runtime clock of a run to `now_ns`, then the node's clock
    /// `ticks` on a run on it.
    fn set_run_clock(ticks: Option<&TickFeed>, now_ns: i64) {
        RUNTIME_NS.set(now_ns);
        if let Some(ticks) = ticks {
            ticks.tick(u64::try_from(now_ns).expect("a time after the epoch"));
        }
    }

    /// The runtime clock's time of a run, on the wire.
    fn run_now() -> SystemTime {
        control_core::node_clock::wire_from_ns(RUNTIME_NS.get())
    }

    impl Scene {
        /// Step the runtime clock on by `by`, then the node's clock to the same
        /// time on a run on it.
        fn step_clock(&self, by: Duration) {
            self.set_clock(RUNTIME_NS.get() + ns_in(by));
        }

        /// Step the runtime clock back by `by`, then the node's clock to the
        /// same time on a run on it.
        fn step_clock_back(&self, by: Duration) {
            self.set_clock(RUNTIME_NS.get() - ns_in(by));
        }

        /// Set the runtime clock to `now_ns`, then the node's clock on a run on
        /// it.
        fn set_clock(&self, now_ns: i64) {
            set_run_clock(self.ticks.as_deref(), now_ns);
        }

        /// Step both clocks of a run on the node's clock one period on once the
        /// loop waits on them, as a domain whose clock runs on its own ticks:
        /// one period of tokio's timer, which passes only while every task
        /// waits.
        fn tick_once_the_loop_waits(&self) {
            let feed = self.ticks.clone().expect("a run on the node's clock");
            let period = self.period;
            tokio::spawn(async move {
                tokio::time::sleep(period).await;
                set_run_clock(Some(&feed), RUNTIME_NS.get() + ns_in(period));
            });
        }

        /// The lift measures `position`, stamped at the runtime clock's time.
        fn lift_measures(&self, position: f64) {
            self.lift.send_replace(Some(lift_at(position, run_now())));
        }

        /// Both arms measure themselves standing at home, stamped `at`.
        fn arms_measure(&self, at: SystemTime) {
            let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
            for arm in PerArm::<(), ARMS>::ids() {
                self.ends.measured[arm].send_replace(Some(ArmState {
                    timestamp: at,
                    ..standing_at(home[arm])
                }));
            }
        }

        /// The lift's sensing falls silent: the clock steps past lift_state's
        /// silence from the lift's last measurement.
        fn silence_lift(&self) {
            self.step_clock(lift_silence());
        }

        /// The left gripper's leader streams `opening`, `None` once its
        /// stream leaves the gripper.
        fn left_leader_streams(&self, opening: Option<f64>) {
            self.ends.gripper_commands[LEFT].send_replace(opening.and_then(cmd));
        }
    }

    /// What a run of the loop sent, each under the number of its tick: the
    /// first joint of each setpoint of the left arm, the setpoints of the left
    /// gripper, the time of each limb_states and of each lift_states, and
    /// whether each tick of the lift's run read a step back of the runtime
    /// clock ([`LiftTick::clock_went_back`]).
    #[derive(Clone, Default)]
    struct Recorded {
        left_arm: Vec<(u32, f64)>,
        left_gripper: Vec<(u32, f64)>,
        limb_states: Vec<(u32, SystemTime)>,
        lift_states: Vec<(u32, SystemTime)>,
        lift_clock_went_back: Vec<(u32, bool)>,
    }

    /// The record of a run of the loop as it runs: the number of the tick it
    /// runs, and what it sent so far ([`Recorded`]), which the loop's port
    /// ([`Scripted`]) and the lift's ([`ScriptedLift`]) write.
    #[derive(Default)]
    struct Recorder {
        ticks: AtomicU32,
        recorded: Mutex<Recorded>,
    }

    impl Recorder {
        /// Record what `sent` adds, under the number of this tick.
        fn record(&self, sent: impl FnOnce(&mut Recorded, u32)) {
            let tick = self.ticks.load(Ordering::Relaxed);
            sent(
                &mut self.recorded.lock().expect("no panic while recording"),
                tick,
            );
        }
    }

    /// The scenario of a run of the loop: what it changes on each tick, by
    /// the tick's number.
    type Scenario = Box<dyn FnMut(u32, &Scene) + Send>;

    /// A port that plays the scenario of a run of the loop: once each tick,
    /// as the loop sends the left arm's setpoint, the runtime clock steps one
    /// period and the scenario runs on the tick's number, from 1, so what it
    /// changes reaches the loop on the next tick. It records what the loop
    /// sends ([`Recorder`]), and stops the loop once the tick `last` has run.
    struct Scripted {
        scene: Scene,
        scenario: Mutex<Scenario>,
        last: u32,
        stop: Mutex<Option<oneshot::Sender<()>>>,
        recorder: Arc<Recorder>,
    }

    /// The lift's port of a run of the loop: it records the time of each
    /// lift_states on the run's [`Recorder`], and sends nothing.
    struct ScriptedLift(Arc<Recorder>);

    /// The lift's run of a run of the loop: it runs no goal, names the lift
    /// for no stop, and records on the run's [`Recorder`] whether each of its
    /// ticks read a step back of the runtime clock.
    struct ScriptedRun(Arc<Recorder>);

    impl LiftControl for ScriptedRun {
        fn tick(&mut self, tick: LiftTick) -> LiftStep {
            self.0.record(|recorded, n| {
                recorded
                    .lift_clock_went_back
                    .push((n, tick.clock_went_back));
            });
            LiftStep {
                command: None,
                check: None,
            }
        }

        fn sent(&mut self, _: Option<LiftSent>) -> Option<GoalEnd<'_>> {
            None
        }

        fn stop(&mut self, _: &str) -> bool {
            false
        }
    }

    impl LiftOutputs for ScriptedLift {
        async fn send_lift_setpoint(&self, _: SystemTime, _: f64, _: f64) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_lift_states(
            &self,
            timestamp: SystemTime,
            _: f64,
            _: f64,
        ) -> Result<(), PortError> {
            self.0
                .record(|recorded, tick| recorded.lift_states.push((tick, timestamp)));
            Ok(())
        }
    }

    impl Outputs for Scripted {
        async fn send_arm_setpoint(
            &self,
            arm: ArmId,
            _: SystemTime,
            positions: &JointVec,
            _: &JointVec,
        ) -> Result<(), PortError> {
            if arm != LEFT {
                return Ok(());
            }
            let tick = self.recorder.ticks.fetch_add(1, Ordering::Relaxed) + 1;
            self.recorder
                .record(|recorded, tick| recorded.left_arm.push((tick, positions[0])));
            self.scene.step_clock(self.scene.period);
            (self.scenario.lock().expect("no panic while playing"))(tick, &self.scene);
            if tick == self.last
                && let Some(stop) = self.stop.lock().expect("no panic while stopping").take()
            {
                let _ = stop.send(());
            }
            Ok(())
        }

        async fn send_gripper_setpoint(
            &self,
            arm: ArmId,
            _: SystemTime,
            opening: f64,
            _: Option<f64>,
        ) -> Result<(), PortError> {
            if arm == LEFT {
                self.recorder
                    .record(|recorded, tick| recorded.left_gripper.push((tick, opening)));
            }
            Ok(())
        }

        async fn relay_arm_state(
            &self,
            _: ArmId,
            _: SystemTime,
            _: &JointVec,
            _: &JointVec,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn relay_arm_pose(
            &self,
            _: ArmId,
            _: &str,
            _: SystemTime,
            _: &Isometry3<f64>,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn relay_gripper_state(
            &self,
            _: ArmId,
            _: SystemTime,
            _: &GripperState,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_status(
            &self,
            _: SystemTime,
            _: f64,
            _: String,
            _: String,
            _: bool,
            _: bool,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_limb_states(
            &self,
            _: &str,
            snapshot: &LimbStateSnapshot,
        ) -> Result<(), PortError> {
            self.recorder
                .record(|recorded, tick| recorded.limb_states.push((tick, snapshot.measured_at)));
            Ok(())
        }

        async fn send_transforms(&self, _: frame_tree::MovingMessage) -> Result<(), PortError> {
            Ok(())
        }
    }

    /// Run the loop of the platform on the host's time through the tick
    /// `last`, playing `scenario` ([`Scripted`]) on time that runs only as the
    /// loop waits, and allowing its followers [`NEVER_STALE`]
    /// ([`run_scripted_on`]).
    async fn run_scripted(
        last: u32,
        scenario: impl FnMut(u32, &Scene) + Send + 'static,
    ) -> Recorded {
        run_scripted_on(RunTime::Host, NEVER_STALE, last, scenario).await
    }

    /// Run the loop of the platform on `time` through the tick `last`,
    /// playing `scenario` ([`Scripted`]), its followers allowed `stale_limit`.
    /// Both arms stand at home, and the lift at [`LIFT_AT`], each measured at
    /// the runtime clock's first reading, the lift's goals run by a
    /// [`ScriptedRun`]; the left gripper measures
    /// [`ON_THE_ITEM`] while its leader streams the closed opening, and the
    /// right gripper measures open with no leader. What the loop sent.
    async fn run_scripted_on(
        time: RunTime,
        stale_limit: Duration,
        last: u32,
        scenario: impl FnMut(u32, &Scene) + Send + 'static,
    ) -> Recorded {
        let start = measured_at();
        RUNTIME_NS.set(ns_of(start));
        let (loop_time, ticks) = match time {
            RunTime::Host => (LoopTime::host(runtime_clock), None),
            RunTime::NodeClock => {
                let (clock, feed) = NodeClock::simulation();
                feed.tick(u64::try_from(ns_of(start)).expect("a time after the epoch"));
                (LoopTime::node(runtime_clock, clock), Some(Arc::new(feed)))
            }
        };
        let Bringup {
            governor,
            planners,
            mut channels,
            requests,
            path_checks,
            governor_config,
            mut run_config,
            stamping,
            meshes: _meshes,
            ends,
            ..
        } = bringup(
            driven(PLATFORM),
            &arm_launch(),
            loop_time,
            SystemTime::UNIX_EPOCH,
        )
        .expect("the platform brings up");
        run_config.stale_limit = stale_limit;
        channels[LEFT].gripper_leader = LeaderActivity::streaming_always();
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        let opening = |fraction| {
            Some(GripperState {
                fraction,
                effort: 0.0,
                max_effort: 0.0,
            })
        };
        for arm in PerArm::<(), ARMS>::ids() {
            ends.measured[arm].send_replace(Some(standing_at(home[arm])));
        }
        ends.gripper_states[LEFT].send_replace(opening(ON_THE_ITEM));
        ends.gripper_states[RIGHT].send_replace(opening(1.0));
        ends.gripper_commands[LEFT].send_replace(cmd(0.0));
        let (lift_tx, lift_measured) = watch::channel(Some(lift_at(LIFT_AT, start)));
        let recorder = Arc::new(Recorder::default());
        let (lift, _lift_goals, _lift_slot) = test_lift_on(
            lift_measured,
            Box::new(ScriptedRun(recorder.clone())),
            ScriptedLift(recorder.clone()),
        );
        let (stop, stopped) = oneshot::channel();
        let port = Scripted {
            scene: Scene {
                ends,
                lift: lift_tx,
                period: run_config.cycle_period,
                ticks,
            },
            scenario: Mutex::new(Box::new(scenario)),
            last,
            stop: Mutex::new(Some(stop)),
            recorder: recorder.clone(),
        };
        let tree = control_core::robot_tree::RobotTree::new(
            Duration::from_secs(10),
            control_core::node_clock::NodeClock::wall(),
        )
        .expect("a window");
        let publishers = Publishers::new(
            port,
            stamping,
            Arc::new(tree),
            frame_tree::Publisher {
                core_node: "core".to_string(),
                instance_id: "backbone_inst".to_string(),
            },
        );
        run(
            publishers,
            governor,
            planners,
            channels,
            Some(lift),
            requests,
            path_checks,
            governor_config,
            run_config,
            async {
                let _ = stopped.await;
            },
        )
        .await;
        let recorded = recorder.recorded.lock().expect("no panic while recording");
        recorded.clone()
    }

    /// The tick on which the left gripper's setpoint of a run, stepping
    /// [`gripper_step`] a tick from [`ON_THE_ITEM`] toward the closed opening
    /// its leader streams, stands closed.
    fn closed_on() -> u32 {
        (ON_THE_ITEM / gripper_step()).ceil() as u32
    }

    /// The left gripper's setpoints of a run from its first tick through
    /// [`closed_on`]: each [`gripper_step`] closer to closed.
    fn closing() -> Vec<(u32, f64)> {
        let closed = closed_on();
        (1..closed)
            .map(|tick| (tick, ON_THE_ITEM - f64::from(tick) * gripper_step()))
            .chain([(closed, 0.0)])
            .collect()
    }

    // The proximity readout comes every 50 ms of the loop, in whole ticks and at least one:
    // 5 ticks at 100 Hz, 3 at 50 Hz (60 ms), 1 at 10 Hz and 1 at 2 Hz.
    #[test]
    fn the_readout_comes_every_50_ms_of_the_loop_in_whole_ticks_at_least_one() {
        assert_eq!(ticks_per_readout(0.01), 5);
        assert_eq!(ticks_per_readout(0.02), 3);
        assert_eq!(ticks_per_readout(0.1), 1);
        assert_eq!(ticks_per_readout(0.5), 1);
    }

    /// The ticks from one readout of the loop to the next on the tests'
    /// launch ([`ticks_per_readout`]).
    fn readout_every() -> u32 {
        u32::try_from(ticks_per_readout(arm_launch().cycle_period.as_secs_f64()))
            .expect("a few ticks")
    }

    /// The tick of a run on which the loop gives its readout `n`, counted from
    /// 0 on the first tick.
    fn readout_tick(n: u32) -> u32 {
        1 + n * readout_every()
    }

    /// Whether the setpoints of the left gripper a run recorded are
    /// `expected`, tick for tick, each opening within float dust.
    fn assert_setpoints(recorded: &[(u32, f64)], expected: &[(u32, f64)]) {
        let matches = recorded.len() == expected.len()
            && recorded
                .iter()
                .zip(expected)
                .all(|((tick, opening), (want_tick, want))| {
                    tick == want_tick && (opening - want).abs() < 1e-9
                });
        assert!(matches, "recorded {recorded:?}, expected {expected:?}");
    }

    /// A gripper whose jaws squeeze an item, its last setpoint closed and
    /// its measured opening on the item, keeps its closed setpoint through a
    /// hold of the lift's silence and after it: the loop sends it nothing
    /// once its leader's stream leaves it, on the tick its setpoint closes,
    /// while the lift holds it and once the lift reports again.
    #[tokio::test(start_paused = true)]
    async fn a_gripper_squeezing_an_item_keeps_its_setpoint_through_a_lift_hold() {
        let closed = closed_on();
        let recorded = run_scripted(closed + 5, move |tick, scene| {
            match tick.checked_sub(closed) {
                Some(0) => scene.left_leader_streams(None),
                Some(1) => scene.lift_measures(LIFT_MOVED_TO),
                Some(2) => scene.silence_lift(),
                Some(4) => scene.lift_measures(LIFT_MOVED_TO),
                _ => {}
            }
        })
        .await;
        assert_setpoints(&recorded.left_gripper, &closing());
    }

    /// A gripper its leader streams holds its last setpoint while the lift's
    /// silence holds it, chased neither to the opening it measures nor to a
    /// new opening its leader streams, and once the lift reports again it
    /// follows its leader from that setpoint. The lift moves on the tick the
    /// setpoint closes.
    #[tokio::test(start_paused = true)]
    async fn a_streamed_gripper_the_lift_holds_resumes_from_its_last_setpoint() {
        let closed = closed_on();
        let recorded = run_scripted(closed + 5, move |tick, scene| {
            match tick.checked_sub(closed) {
                Some(0) => scene.lift_measures(LIFT_MOVED_TO),
                Some(1) => scene.silence_lift(),
                Some(2) => scene.left_leader_streams(Some(1.0)),
                Some(3) => scene.lift_measures(LIFT_MOVED_TO),
                _ => {}
            }
        })
        .await;
        let step = gripper_step();
        let expected: Vec<_> = closing()
            .into_iter()
            .chain([
                (closed + 1, 0.0),
                (closed + 4, step),
                (closed + 5, 2.0 * step),
            ])
            .collect();
        assert_setpoints(&recorded.left_gripper, &expected);
    }

    /// The path of an execute_joint_path goal that reaches the loop while
    /// the lift's silence holds the arms fails before any arm moves, in the
    /// lift's words.
    #[tokio::test(start_paused = true)]
    async fn the_loop_refuses_a_path_while_the_lift_holds_the_arms() {
        let (started, mut answer) = oneshot::channel();
        let mut started = Some(started);
        run_scripted(4, move |tick, scene| match tick {
            1 => scene.lift_measures(LIFT_MOVED_TO),
            2 => scene.silence_lift(),
            3 => {
                let arms = ArmOrder::parse(&["left_arm"]).expect("the arms of this robot");
                let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
                let to = home.map(|_, mut q| {
                    q[0] += 0.3;
                    q
                });
                let claim = Admitted::claim(&scene.ends.move_slots[LEFT]).expect("the arm is free");
                let (reply, _done) = share_reply(&Arc::new(AtomicBool::new(false)));
                let goal = path_goal_through(
                    &arms,
                    &[to],
                    Duration::from_secs(1),
                    test_settle(&arms),
                    reply,
                    vec![claim],
                );
                let started = started.take().expect("one path");
                scene
                    .ends
                    .requests
                    .try_send(CoordinatorRequest::StartPath { goal, started })
                    .expect("queue the start");
            }
            _ => {}
        })
        .await;
        assert_eq!(answer.try_recv(), Ok(Err(lift_silent_refusal())));
    }

    /// A goal queued for an arm the lift's silence holds is refused in the
    /// lift's words, labeled with its arm.
    #[tokio::test(start_paused = true)]
    async fn the_loop_refuses_a_goal_for_an_arm_the_lift_holds() {
        let (done_tx, mut done) = mpsc::channel(1);
        let mut done_tx = Some(done_tx);
        run_scripted(4, move |tick, scene| match tick {
            1 => scene.lift_measures(LIFT_MOVED_TO),
            2 => scene.silence_lift(),
            3 => {
                let mut to =
                    postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture")[LEFT];
                to[0] += 0.3;
                let claim = Admitted::claim(&scene.ends.move_slots[LEFT]).expect("the arm is free");
                let done_tx = done_tx.take().expect("one goal");
                scene.ends.goals[LEFT]
                    .try_send(Goal::posture_share(to, done_tx, claim))
                    .unwrap_or_else(|_| panic!("room for the goal"));
            }
            _ => {}
        })
        .await;
        assert_eq!(
            done.try_recv(),
            Ok(Outcome::Failed(
                lift_silent_refusal().labelled(arm_name(LEFT))
            ))
        );
    }

    /// A limb readout whose arms are stamped ahead of the runtime clock goes
    /// out with that stamp, on each readout while the arms report it.
    #[tokio::test(start_paused = true)]
    async fn a_limb_readout_stamped_ahead_of_the_clock_goes_out_with_its_stamp() {
        const AHEAD: Duration = Duration::from_millis(50);
        let [first, second] = [1, 2].map(readout_tick);
        let recorded = run_scripted(second, |tick, scene| {
            if tick == 2 {
                scene.arms_measure(run_now() + AHEAD);
            }
        })
        .await;
        let stamp = measured_at() + arm_launch().cycle_period * 2 + AHEAD;
        let after_the_stamp: Vec<_> = recorded
            .limb_states
            .into_iter()
            .filter(|&(tick, _)| tick > 2)
            .collect();
        assert_eq!(after_the_stamp, [(first, stamp), (second, stamp)]);
    }

    /// Arms and a lift whose every sample is stamped ahead of each reading
    /// of the runtime clock the loop takes, as a follower's newest stamp
    /// stands ahead of a reading taken before its state came: every readout
    /// of a run twice lift_state's silence long sends limb_states at the
    /// stamp of the arms it gathers, and lift_states at that stamp beside it.
    #[tokio::test(start_paused = true)]
    async fn snapshots_stamped_ahead_of_the_loops_reading_go_out_on_every_readout_of_the_run() {
        const AHEAD: Duration = Duration::from_millis(5);
        let period = arm_launch().cycle_period;
        let last = u32::try_from(2 * lift_silence().as_nanos() / period.as_nanos())
            .expect("a run of a few ticks");
        let recorded = run_scripted(last, |_, scene| {
            let ahead = run_now() + AHEAD;
            scene.arms_measure(ahead);
            scene.lift.send_replace(Some(lift_at(LIFT_AT, ahead)));
        })
        .await;
        let readouts: Vec<_> = (1..=last)
            .step_by(readout_every() as usize)
            .map(|tick| (tick, measured_at() + period * tick + AHEAD))
            .collect();
        assert_eq!(recorded.limb_states, readouts);
        assert_eq!(recorded.lift_states, recorded.limb_states);
    }

    /// The race of the readout's gathering: the arms' samples of T + 5 ms
    /// arrive, the runtime clock steps back 60 s, and the readout after the
    /// step gathers those samples. Once the arms and the lift report at the
    /// new times, the next readout sends limb_states at the arms' time.
    #[tokio::test(start_paused = true)]
    async fn limb_states_go_on_after_a_late_sample_from_before_a_step_back() {
        const STEP_BACK: Duration = Duration::from_secs(60);
        let [gathering, sending] = [2, 3].map(readout_tick);
        let (stepped_back_on, measured_on) = (gathering - 2, gathering + 1);
        let recorded = run_scripted(sending, move |tick, scene| {
            if tick == stepped_back_on {
                scene.arms_measure(run_now() + Duration::from_millis(5));
                scene.step_clock_back(STEP_BACK);
            }
            if tick == measured_on {
                scene.arms_measure(run_now());
                scene.lift_measures(LIFT_AT);
            }
        })
        .await;
        let new_times = measured_at() + arm_launch().cycle_period * measured_on - STEP_BACK;
        let after_the_step: Vec<_> = recorded
            .limb_states
            .into_iter()
            .filter(|&(tick, _)| tick > stepped_back_on)
            .collect();
        assert_eq!(after_the_step, [(sending, new_times)]);
    }

    /// How long the joint move of a run on the node's clock asks to take.
    const MOVE_TIME: Duration = Duration::from_millis(200);

    /// The ends a goal's witness saw by each tick of a run.
    type EndsByTick = Vec<(u32, Vec<(WitnessedEnd, bool)>)>;

    // On the node's clock a joint move runs on the clock's time alone: the run's port steps
    // the clock one period a tick, and no time of tokio's timer passes. The move, sent on tick
    // 1, starts on tick 2, asks for 200 ms, a whole number of periods, to step the left arm's
    // first joint 0.01 rad from home, and ends completed on the first tick whose time is 200 ms
    // past its start: the arm, measured at home, stands within its settle tolerance.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_joint_move_runs_to_its_end_on_the_clocks_time() {
        let period = arm_launch().cycle_period;
        assert_eq!(
            MOVE_TIME.as_nanos() % period.as_nanos(),
            0,
            "a move of whole periods"
        );
        let ends_on = 2 + u32::try_from(MOVE_TIME.as_nanos() / period.as_nanos())
            .expect("a move of a few periods");
        let started = tokio::time::Instant::now();
        let ends: Arc<Mutex<EndsByTick>> = Arc::default();
        let recorded = ends.clone();
        let mut witnessed = None;
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        let mut target = home[LEFT];
        target[0] += 0.01;
        run_scripted_on(
            RunTime::NodeClock,
            NEVER_STALE,
            ends_on + 4,
            move |tick, scene| {
                if tick == 1 {
                    let slot = &scene.ends.move_slots[LEFT];
                    let claim = Admitted::claim(slot).expect("a free slot");
                    let (witness, seen) = Witness::of(slot, None);
                    let goal = Goal::Joint {
                        target,
                        duration: MOVE_TIME,
                        reply: planner::JointReply::MoveArmJoints {
                            ctx: Box::new(witness),
                            settle: Settle {
                                tolerance: [0.05; ARM_DOF],
                                timeout: Duration::from_secs(1),
                            },
                            contact: ContactGap::NONE,
                        },
                        move_slot: claim,
                    };
                    scene.ends.goals[LEFT]
                        .try_send(goal)
                        .unwrap_or_else(|_| panic!("room for the goal"));
                    witnessed = Some(seen);
                }
                let ended = witnessed.as_ref().map(seen).unwrap_or_default();
                recorded
                    .lock()
                    .expect("no panic while recording")
                    .push((tick, ended));
            },
        )
        .await;
        let ends = ends.lock().expect("no panic while recording");
        let first_end = ends.iter().find(|(_, ended)| !ended.is_empty());
        assert_eq!(
            first_end,
            Some(&(ends_on, vec![(WitnessedEnd::Completed, false)])),
            "{ends:?}"
        );
        assert_eq!(
            tokio::time::Instant::now(),
            started,
            "no time of tokio's timer passed"
        );
    }

    // On the node's clock a follower's stale limit runs on the clock's time: the right arm,
    // measured once at the seed, stays fresh while at most the launch's stale window, 40 ms, of
    // the clock has run since, through the tick 40 ms past the seed, and is stale from the tick
    // after, the left arm
    // measured on each tick; no time of tokio's timer passes. The run's pace is ready at once on
    // each tick, so the loop can run ticks past the last before it takes its stop: the ticks
    // through two past the last fresh one are judged.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_follower_goes_stale_on_the_clocks_time() {
        let launch = arm_launch();
        let stale_limit = launch.stale_limit;
        let fresh_through =
            1 + u32::try_from(stale_limit.as_nanos() / launch.cycle_period.as_nanos())
                .expect("a limit of a few periods");
        let judged = fresh_through + 2;
        let started = tokio::time::Instant::now();
        let readiness: Arc<Mutex<Vec<(u32, Readiness)>>> = Arc::default();
        let recorded = readiness.clone();
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        run_scripted_on(
            RunTime::NodeClock,
            stale_limit,
            judged,
            move |tick, scene| {
                scene.ends.measured[LEFT].send_replace(Some(ArmState {
                    timestamp: run_now(),
                    ..standing_at(home[LEFT])
                }));
                recorded
                    .lock()
                    .expect("no panic while recording")
                    .push((tick, scene.ends.readiness[RIGHT].get()));
            },
        )
        .await;
        let expected: Vec<(u32, Readiness)> = (1..=judged)
            .map(|tick| {
                let readiness = if tick <= fresh_through {
                    Readiness::Fresh
                } else {
                    Readiness::Stale
                };
                (tick, readiness)
            })
            .collect();
        let readiness = readiness.lock().expect("no panic while recording");
        assert_eq!(readiness.get(..expected.len()), Some(expected.as_slice()));
        assert_eq!(
            tokio::time::Instant::now(),
            started,
            "no time of tokio's timer passed"
        );
    }

    /// How far out from home each arm's move of a run through a step back
    /// takes its first joint (rad).
    const MOVE_OUT: f64 = 0.3;

    /// How far ahead of home the left arm of a run measures its first joint
    /// once the clock steps back (rad): past its move's target, [`MOVE_OUT`]
    /// from home, so every command of the move stays short of it, on the
    /// host's time and on the node's clock alike.
    const MEASURED_AHEAD: f64 = 0.35;
    const _: () = assert!(MEASURED_AHEAD > MOVE_OUT);

    /// How long the moves of a run through a step back ask to take and to
    /// settle: the longest a move may take ([`MAX_MOVE_DURATION_S`]), which
    /// no run of the tests reaches on either time, so each move is in flight
    /// when the clock steps back.
    const LONGEST_MOVE: Duration = Duration::from_secs(MAX_MOVE_DURATION_S as u64);

    /// The tick of a run on whose scenario the clock steps back: the loop
    /// reads the step back on the tick after it.
    const STEP_BACK_TICK: u32 = 5;

    /// Step the runtime clock of a run on `time` back `by`: on the node's
    /// clock, the node's clock steps back with it, then takes its next tick
    /// on its own once the loop waits ([`Scene::tick_once_the_loop_waits`]);
    /// on the host's time, tokio's timer paces the loop on.
    fn step_back(time: RunTime, scene: &Scene, by: Duration) {
        scene.step_clock_back(by);
        if let RunTime::NodeClock = time {
            scene.tick_once_the_loop_waits();
        }
    }

    /// How a run's moves ended through a step back of its clock: what the left
    /// arm's joint move and the right gripper's move saw, how the right arm's
    /// posture share ended, the robot stop's answer, the first joint of each
    /// setpoint of the left arm from the step back on, and the time of tokio's
    /// timer the run took.
    struct ThroughAStepBack {
        arm: Vec<(WitnessedEnd, bool)>,
        gripper: Vec<(WitnessedEnd, bool)>,
        share: Result<Outcome, mpsc::error::TryRecvError>,
        stopped: Result<Vec<String>, oneshot::error::TryRecvError>,
        commanded: Vec<f64>,
        timer: Duration,
    }

    /// A run on `time` of three moves, each sent on tick 1 and lasting
    /// [`LONGEST_MOVE`]: the left arm's joint move, the right arm's posture
    /// share and the right gripper's move, each arm [`MOVE_OUT`] out on its
    /// first joint. On [`STEP_BACK_TICK`] the left arm measures
    /// [`MEASURED_AHEAD`] past home on its first joint, and the runtime clock
    /// steps back 1 s ([`step_back`]). The robot stop "the operator asked" is
    /// sent on `stop_tick`.
    async fn moves_through_a_step_back(time: RunTime, stop_tick: u32) -> ThroughAStepBack {
        const STEP_BACK: Duration = Duration::from_secs(1);
        let home = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture");
        let [target, share_target] = [LEFT, RIGHT].map(|arm| {
            let mut target = home[arm];
            target[0] += MOVE_OUT;
            target
        });
        let (share_tx, mut share) = mpsc::channel(1);
        let (stop_tx, mut stop_answer) = oneshot::channel();
        let (mut share_tx, mut stop_tx) = (Some(share_tx), Some(stop_tx));
        let witnessed: Arc<Mutex<Option<(Witnessed, Witnessed)>>> = Arc::default();
        let seen_by_moves = witnessed.clone();
        let run = run_scripted_on(time, NEVER_STALE, 12, move |tick, scene| {
            let ends = &scene.ends;
            if tick == 1 {
                let slot = &ends.move_slots[LEFT];
                let (witness, arm_seen) = Witness::of(slot, None);
                let goal = Goal::Joint {
                    target,
                    duration: LONGEST_MOVE,
                    reply: planner::JointReply::MoveArmJoints {
                        ctx: Box::new(witness),
                        settle: Settle {
                            tolerance: [0.05; ARM_DOF],
                            timeout: LONGEST_MOVE,
                        },
                        contact: ContactGap::NONE,
                    },
                    move_slot: Admitted::claim(slot).expect("a free slot"),
                };
                ends.goals[LEFT]
                    .try_send(goal)
                    .unwrap_or_else(|_| panic!("room for the goal"));
                let share = Goal::posture_share_over(
                    share_target,
                    LONGEST_MOVE,
                    share_tx.take().expect("one share"),
                    Admitted::claim(&ends.move_slots[RIGHT]).expect("a free slot"),
                );
                ends.goals[RIGHT]
                    .try_send(share)
                    .unwrap_or_else(|_| panic!("room for the share"));
                let slot = &ends.gripper_move_slots[RIGHT];
                let (witness, gripper_seen) = Witness::of(slot, None);
                let goal = GripperGoal {
                    opening: 0.0,
                    effort: crate::gripper_move::EffortCap::Named(None),
                    settle_timeout: LONGEST_MOVE,
                    travel_timeout: None,
                    reply: crate::gripper_move::GripperReply::MoveGripper(Box::new(witness)),
                    move_slot: Admitted::claim(slot).expect("a free slot"),
                };
                ends.gripper_goals[RIGHT]
                    .try_send(goal)
                    .unwrap_or_else(|_| panic!("room for the gripper goal"));
                *seen_by_moves.lock().expect("no panic while noting") =
                    Some((arm_seen, gripper_seen));
            }
            if tick == STEP_BACK_TICK {
                let mut ahead = home[LEFT];
                ahead[0] += MEASURED_AHEAD;
                ends.measured[LEFT].send_replace(Some(ArmState {
                    timestamp: run_now(),
                    ..standing_at(ahead)
                }));
                step_back(time, scene, STEP_BACK);
            }
            if tick == stop_tick {
                let reply = stop_tx.take().expect("one stop");
                ends.requests
                    .try_send(CoordinatorRequest::Stop {
                        reason: "the operator asked".to_string(),
                        reply,
                    })
                    .unwrap_or_else(|_| panic!("room for the stop"));
            }
        });
        let started = tokio::time::Instant::now();
        let recorded = tokio::time::timeout(NEVER_STALE, run)
            .await
            .expect("the loop ticks on past the step back");
        let (arm_seen, gripper_seen) = witnessed
            .lock()
            .expect("no panic while noting")
            .take()
            .expect("the moves were sent");
        ThroughAStepBack {
            arm: seen(&arm_seen),
            gripper: seen(&gripper_seen),
            share: share.try_recv(),
            stopped: stop_answer.try_recv(),
            commanded: recorded
                .left_arm
                .iter()
                .filter(|&&(tick, _)| tick >= STEP_BACK_TICK)
                .map(|&(_, first_joint)| first_joint)
                .collect(),
            timer: tokio::time::Instant::now() - started,
        }
    }

    /// Whether the left arm of a run held where it measures from the step back
    /// on: its command never goes back toward the start of its move, and ends
    /// on the joints it measures.
    fn assert_held_where_measured(commanded: &[f64]) {
        let measured = postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture")
            [LEFT][0]
            + MEASURED_AHEAD;
        assert!(
            commanded.windows(2).all(|step| step[0] <= step[1]),
            "the command never goes back toward the start: {commanded:?}"
        );
        assert_eq!(commanded.last(), Some(&measured), "{commanded:?}");
    }

    /// Whether every move of `run` ended on the tick that read the step back,
    /// failed with resource_unavailable, the robot stop sent on that tick
    /// answered with no move left to end, and the left arm, measured
    /// [`MEASURED_AHEAD`] past home on the first joint, held where it measures
    /// ([`assert_held_where_measured`]).
    fn assert_every_move_ended_and_held(run: &ThroughAStepBack) {
        let failed = [(
            WitnessedEnd::Failed(clock_went_back_failure().into()),
            false,
        )];
        assert_eq!(run.arm, failed);
        assert_eq!(run.gripper, failed);
        assert_eq!(
            run.share,
            Ok(Outcome::Failed(
                clock_went_back_failure().labelled(arm_name(RIGHT))
            ))
        );
        assert_eq!(run.stopped, Ok(Vec::new()));
        assert_held_where_measured(&run.commanded);
    }

    // On the node's clock, a clock that steps back 1 s during the moves of a run ends each
    // move in flight on the tick that reads it, and the left arm holds where it measures
    // ([`assert_every_move_ended_and_held`]): from the step back on its command steps onto
    // those joints and stays there, never back toward the start of its move. The loop ticks
    // on: its next tick is due one period past the step back, and the clock takes that tick on
    // its own while the loop waits, one period of tokio's timer, the only time of it the run
    // takes.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_step_back_ends_every_move_and_holds_each_part_where_it_measures() {
        let run = moves_through_a_step_back(RunTime::NodeClock, STEP_BACK_TICK + 1).await;
        assert_every_move_ended_and_held(&run);
        assert_eq!(run.timer, arm_launch().cycle_period);
    }

    // On the host's time, a runtime clock that steps back 1 s during the moves of a run, as a
    // simulation that starts over or a wall clock set back does, ends each move in flight on
    // the tick that reads it, and the left arm holds where it measures, as on the node's clock
    // ([`assert_every_move_ended_and_held`]), while tokio's timer paces the loop on.
    #[tokio::test(start_paused = true)]
    async fn on_the_hosts_time_a_step_back_ends_every_move_and_holds_each_part_where_it_measures() {
        let run = moves_through_a_step_back(RunTime::Host, STEP_BACK_TICK + 1).await;
        assert_every_move_ended_and_held(&run);
    }

    // The loop hands the step back of the runtime clock to the lift's run on the tick that
    // reads it alone, on either time: of the run's ticks, the one after the scenario's step
    // back carries it, and no other.
    #[tokio::test(start_paused = true)]
    async fn the_lifts_run_reads_the_step_back_on_the_tick_that_reads_it() {
        const LAST: u32 = STEP_BACK_TICK + 3;
        for time in [RunTime::NodeClock, RunTime::Host] {
            let recorded = run_scripted_on(time, NEVER_STALE, LAST, move |tick, scene| {
                if tick == STEP_BACK_TICK {
                    step_back(time, scene, Duration::from_secs(1));
                }
            })
            .await;
            let expected: Vec<(u32, bool)> = (1..=LAST)
                .map(|tick| (tick, tick == STEP_BACK_TICK + 1))
                .collect();
            let ticks = &recorded.lift_clock_went_back;
            assert!(
                ticks.starts_with(&expected)
                    && ticks[expected.len()..].iter().all(|&(_, back)| !back),
                "{time:?}: {ticks:?}"
            );
        }
    }

    // A robot stop that comes on the tick that reads a step back of the clock is answered
    // before the step back is handled: each move ends cancelled for the stop's reason and the
    // stop names each limb whose move it ended, and the left arm holds where it measures, as
    // the stop holds it; the step back then finds no move in flight, and the loop's one warning
    // says so.
    #[tokio::test(start_paused = true)]
    async fn a_stop_on_the_tick_of_a_step_back_ends_each_move_cancelled_before_the_step_back() {
        let (logged, _guard) = Logged::capture();
        let run = moves_through_a_step_back(RunTime::NodeClock, STEP_BACK_TICK).await;
        assert_eq!(run.arm, [(WitnessedEnd::Cancelled, false)]);
        assert_eq!(run.gripper, [(WitnessedEnd::Cancelled, false)]);
        assert_eq!(
            run.share,
            Ok(Outcome::Cancelled(
                "stopped: the operator asked".to_string()
            ))
        );
        assert_eq!(
            run.stopped,
            Ok(["left_arm", "right_arm", "right_gripper"]
                .map(str::to_string)
                .to_vec())
        );
        assert_held_where_measured(&run.commanded);
        assert_eq!(logged.lines_holding("the runtime clock went back"), 1);
        assert_eq!(
            logged.lines_holding("ns: no move admitted before it was in flight"),
            1
        );
    }

    // On the node's clock, a goal admitted before a step back of the runtime clock and taken by
    // the loop after it fails at its start ([`goals_admitted_around_a_step_back`]).
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_goal_admitted_before_a_step_back_fails_at_its_start() {
        goals_admitted_around_a_step_back(RunTime::NodeClock).await;
    }

    // On the host's time, a goal admitted before a step back of the runtime clock and taken by
    // the loop after it fails at its start ([`goals_admitted_around_a_step_back`]).
    #[tokio::test(start_paused = true)]
    async fn on_the_hosts_time_a_goal_admitted_before_a_step_back_fails_at_its_start() {
        goals_admitted_around_a_step_back(RunTime::Host).await;
    }

    /// A run on `time` whose goals were admitted around a step back of the
    /// runtime clock. A goal admitted before the step back and taken by the
    /// loop after it fails at its start, resource_unavailable: the left arm's
    /// posture share, the right gripper's move and a joint path of the right
    /// arm, each claimed on tick 4 and sent once the loop read the step back.
    /// The failed share moves nothing. A goal admitted after the step back,
    /// once the failed share freed the arm, starts: the left arm's next
    /// posture share, lasting [`LONGEST_MOVE`], moves the arm's command off
    /// home and runs on to the end of the run, with no end reported.
    async fn goals_admitted_around_a_step_back(time: RunTime) {
        const ADMITTED_TICK: u32 = STEP_BACK_TICK - 1;
        const SENT_TICK: u32 = STEP_BACK_TICK + 1;
        const READMITTED_TICK: u32 = SENT_TICK + 2;
        let targets = postures_of(driven(PLATFORM), states::HOME)
            .expect("each arm's posture")
            .map(|_, mut target| {
                target[0] += MOVE_OUT;
                target
            });
        let left_target = targets[LEFT];
        let (before_tx, mut before) = mpsc::channel(1);
        let (after_tx, mut after) = mpsc::channel(1);
        let (started_tx, mut started) = oneshot::channel();
        let (mut before_tx, mut after_tx, mut started_tx) =
            (Some(before_tx), Some(after_tx), Some(started_tx));
        let mut admitted = None;
        let gripper_seen: Arc<Mutex<Option<Witnessed>>> = Arc::default();
        let seen_by_gripper = gripper_seen.clone();
        let run = run_scripted_on(time, NEVER_STALE, 10, move |tick, scene| {
            let ends = &scene.ends;
            if tick == ADMITTED_TICK {
                let claim = Admitted::claim(&ends.move_slots[LEFT]).expect("a free slot");
                let share =
                    Goal::posture_share(left_target, before_tx.take().expect("one share"), claim);
                let slot = &ends.gripper_move_slots[RIGHT];
                let (witness, seen) = Witness::of(slot, None);
                *seen_by_gripper.lock().expect("no panic while noting") = Some(seen);
                let gripper = GripperGoal {
                    opening: 0.0,
                    effort: crate::gripper_move::EffortCap::Named(None),
                    settle_timeout: Duration::from_secs(1),
                    travel_timeout: None,
                    reply: crate::gripper_move::GripperReply::MoveGripper(Box::new(witness)),
                    move_slot: Admitted::claim(slot).expect("a free slot"),
                };
                let arms = ArmOrder::parse(&["right_arm"]).expect("the arms of this robot");
                let claim = Admitted::claim(&ends.move_slots[RIGHT]).expect("a free slot");
                let (reply, _done) = share_reply(&Arc::new(AtomicBool::new(false)));
                let path = path_goal_through(
                    &arms,
                    &[targets],
                    Duration::from_secs(1),
                    test_settle(&arms),
                    reply,
                    vec![claim],
                );
                admitted = Some((share, gripper, path));
            }
            if tick == STEP_BACK_TICK {
                step_back(time, scene, Duration::from_secs(1));
            }
            if tick == SENT_TICK {
                let (share, gripper, path) = admitted.take().expect("the goals were admitted");
                ends.goals[LEFT]
                    .try_send(share)
                    .unwrap_or_else(|_| panic!("room for the share"));
                ends.gripper_goals[RIGHT]
                    .try_send(gripper)
                    .unwrap_or_else(|_| panic!("room for the gripper goal"));
                let started = started_tx.take().expect("one path");
                ends.requests
                    .try_send(CoordinatorRequest::StartPath {
                        goal: path,
                        started,
                    })
                    .unwrap_or_else(|_| panic!("room for the path"));
            }
            if tick == READMITTED_TICK {
                let claim =
                    Admitted::claim(&ends.move_slots[LEFT]).expect("the failed share freed it");
                ends.goals[LEFT]
                    .try_send(Goal::posture_share_over(
                        left_target,
                        LONGEST_MOVE,
                        after_tx.take().expect("one share"),
                        claim,
                    ))
                    .unwrap_or_else(|_| panic!("room for the share"));
            }
        });
        let recorded = tokio::time::timeout(NEVER_STALE, run)
            .await
            .expect("the loop ticks on past the step back");
        let home =
            postures_of(driven(PLATFORM), states::HOME).expect("each arm's posture")[LEFT][0];
        let moved = |&(_, first_joint): &(u32, f64)| first_joint > home;
        let until_readmitted: Vec<(u32, bool)> = recorded
            .left_arm
            .iter()
            .filter(|(tick, _)| (SENT_TICK..=READMITTED_TICK).contains(tick))
            .map(|record| (record.0, moved(record)))
            .collect();
        assert_eq!(
            until_readmitted,
            [
                (SENT_TICK, false),
                (SENT_TICK + 1, false),
                (READMITTED_TICK, false)
            ],
            "the failed share moved nothing"
        );
        assert!(
            recorded.left_arm.last().is_some_and(moved),
            "the share admitted after it runs"
        );
        assert_eq!(
            before.try_recv(),
            Ok(Outcome::Failed(
                clock_went_back_failure().labelled(arm_name(LEFT))
            ))
        );
        let gripper_seen = gripper_seen
            .lock()
            .expect("no panic while noting")
            .take()
            .expect("the gripper goal was admitted");
        assert_eq!(
            seen(&gripper_seen),
            [(
                WitnessedEnd::Failed(clock_went_back_failure().into()),
                false
            )]
        );
        let failure = started
            .try_recv()
            .expect("the loop answers the path")
            .expect_err("the path fails at its start");
        assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
        assert!(
            failure
                .message
                .ends_with(&clock_went_back_failure().message),
            "{failure:?}"
        );
        assert_eq!(
            after.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
    }
}
