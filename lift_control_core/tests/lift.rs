use std::time::{Duration, SystemTime};

use control_core::node_clock::wire_from_ns;
use lift_control_core::{
    End, Failure, FailureKind, LiftCommand, LiftControl, LiftGoalFields, LiftModel, LiftState,
    Signal,
};
use robot_description::{Lift, RobotDescription, model};

const PLATFORM: &str = "botshare_openarm_v2";
const TICK: i64 = 10_000_000;

fn lift() -> Lift {
    model(PLATFORM)
        .unwrap()
        .description()
        .lift()
        .unwrap()
        .unwrap()
}

fn sample(time_ns: i64, position: f64) -> LiftState {
    LiftState {
        position,
        velocity: 0.0,
        timestamp: wire_from_ns(time_ns),
    }
}

fn standing(position: f64) -> LiftControl {
    let mut control = LiftControl::new(LiftModel::of(lift(), "lift").unwrap());
    assert!(control.observe(sample(0, position), 0));
    control
}

fn goal(joint_position: f64) -> LiftGoalFields {
    LiftGoalFields {
        joint_position,
        duration_s: 0.0,
        settle_tolerance_m: 0.001,
        settle_timeout_s: 1.0,
    }
}

fn hold(position: f64) -> Option<LiftCommand> {
    Some(LiftCommand {
        position,
        velocity: 0.0,
    })
}

#[test]
fn the_endpoint_uses_the_lift_group_and_its_smallest_step() {
    let model = model(PLATFORM).unwrap();
    let parse = |srdf: &str| {
        RobotDescription::parse(model.urdf(), srdf)
            .unwrap()
            .lift()
            .unwrap()
            .unwrap()
    };
    let unequal = model.srdf().replace("value=\"0.175\"", "value=\"0.1\"");
    assert_eq!(
        LiftModel::of(parse(&unequal), "lift")
            .unwrap()
            .step_length(),
        0.1
    );
    let mismatch = LiftModel::of(lift(), "slide").unwrap_err().to_string();
    assert!(mismatch.contains("lift") && mismatch.contains("slide"));
    let mut srdf = model.srdf().to_owned();
    for state in ["L1350", "L1175", "L1000"] {
        let start = srdf
            .find(&format!("<group_state name=\"{state}\""))
            .unwrap();
        let closing = "</group_state>";
        let end = srdf[start..].find(closing).unwrap() + closing.len();
        srdf.replace_range(start..start + end, "");
        if state == "L1350" {
            continue;
        }
        let refusal = LiftModel::of(parse(&srdf), "lift").unwrap_err().to_string();
        let detail = if state == "L1175" {
            "L1000"
        } else {
            "no named states"
        };
        assert!(
            refusal.contains("lift") && refusal.contains(detail),
            "{refusal}"
        );
    }
}

#[test]
fn invalid_requests_leave_the_hold_unchanged() {
    let mut control = standing(0.2);
    let valid = goal(0.35);
    for fields in [
        goal(0.352),
        goal(-0.002),
        goal(f64::NAN),
        LiftGoalFields {
            duration_s: 61.0,
            ..valid
        },
        LiftGoalFields {
            duration_s: -0.1,
            ..valid
        },
        LiftGoalFields {
            settle_tolerance_m: 0.0,
            ..valid
        },
        LiftGoalFields {
            settle_tolerance_m: f64::NAN,
            ..valid
        },
        LiftGoalFields {
            settle_timeout_s: -1.0,
            ..valid
        },
        LiftGoalFields {
            settle_timeout_s: f64::INFINITY,
            ..valid
        },
    ] {
        let error = control.start(fields, 0).unwrap_err();
        assert_eq!(error.kind, FailureKind::Rejected);
        if fields.joint_position == 0.352 {
            assert!(error.message.contains("0.352") && error.message.contains("0 and 0.35"));
        }
        assert!(!control.active());
        assert_eq!(control.tick(0, Signal::Run).command, hold(0.2));
    }
}

#[test]
fn travel_time_alone_can_exceed_sixty_seconds() {
    let mut slow = lift();
    slow.max_velocity = 0.005;
    let mut control = LiftControl::new(LiftModel::of(slow, "lift").unwrap());
    assert!(control.observe(sample(0, 0.0), 0));
    let error = control.start(goal(0.35), 0).unwrap_err();
    assert_eq!(error.kind, FailureKind::Rejected);
    assert!(error.message.contains("60 s"));
    control.start(goal(0.3), 0).unwrap();
}

#[test]
fn a_short_request_runs_each_way_at_the_speed_limit_and_stops_at_the_joint_limit() {
    for (from, request, target) in [(0.0, 0.3505, 0.35), (0.35, -0.0005, 0.0)] {
        let mut control = standing(from);
        let limit = lift().max_velocity;
        let mut position = from;
        control
            .start(
                LiftGoalFields {
                    duration_s: 0.1,
                    ..goal(request)
                },
                0,
            )
            .unwrap();
        let last_tick = ((target - from).abs() / limit * 100.0).ceil() as i64;
        for tick in 1..=last_tick {
            let now = tick * TICK;
            assert!(control.observe(sample(now, position), now));
            let step = control.tick(now, Signal::Run);
            let next = step.command.unwrap();
            assert!((0.0..=0.35).contains(&next.position));
            assert!((next.position - position).abs() <= limit * 0.01 + 1e-15);
            if tick == last_tick {
                assert_eq!(step.end, Some(End::Completed(position)));
                assert_eq!(step.command, hold(target));
            } else {
                assert_eq!(step.end, None);
                assert!((next.velocity - limit * (target - from).signum()).abs() < 1e-12);
            }
            position = next.position;
        }
    }
}

#[test]
fn measured_settling_beats_timeout_at_the_requested_end() {
    let mut control = standing(0.0);
    let request = LiftGoalFields {
        duration_s: 0.4,
        settle_timeout_s: 0.0,
        ..goal(0.004)
    };
    control.start(request, 0).unwrap();
    assert_eq!(
        control
            .tick(20 * TICK, Signal::Run)
            .command
            .unwrap()
            .position,
        0.002
    );
    assert!(control.observe(sample(39 * TICK, 0.0035), 39 * TICK));
    assert_eq!(control.tick(39 * TICK, Signal::Run).end, None);
    let settled = control.tick(40 * TICK, Signal::Run);
    assert_eq!(settled.end, Some(End::Completed(0.0035)));
    assert_eq!(settled.command, hold(0.004));
    assert_eq!(control.tick(41 * TICK, Signal::Run).command, hold(0.004));
}

#[test]
fn a_blocked_lift_holds_the_measured_position_at_timeout() {
    for ticks in [0, 10] {
        let mut control = standing(0.0);
        control
            .start(
                LiftGoalFields {
                    duration_s: 0.25,
                    settle_timeout_s: ticks as f64 * 0.01,
                    ..goal(0.004)
                },
                0,
            )
            .unwrap();
        let deadline = (25 + ticks) * TICK;
        assert_eq!(control.tick(deadline - 1, Signal::Run).end, None);
        let end = control.tick(deadline, Signal::Run);
        assert!(
            matches!(end.end,Some(End::Failed(f)) if f.kind == FailureKind::Timeout && f.message.contains("0.004"))
        );
        assert_eq!(end.command, hold(0.0));
    }
}

#[test]
fn only_new_valid_samples_refresh_the_half_second_window() {
    let mut control = LiftControl::new(LiftModel::of(lift(), "lift").unwrap());
    assert_eq!(
        control.start(goal(0.1), 0).unwrap_err().kind,
        FailureKind::ResourceUnavailable
    );
    let first = sample(100, 0.2);
    assert!(control.observe(first, 101));
    for invalid in [
        sample(99, 0.3),
        sample(100, 0.3),
        sample(102, f64::INFINITY),
        sample(500_000_201, 0.01),
        LiftState {
            velocity: f64::NAN,
            ..sample(103, 0.3)
        },
        LiftState {
            timestamp: SystemTime::UNIX_EPOCH - Duration::from_secs(1),
            ..first
        },
    ] {
        assert!(!control.observe(invalid, 200), "{invalid:?}");
    }
    assert_eq!(control.measured(500_000_100), Some(first));
    assert_eq!(control.measured(500_000_101), None);
    assert!(!control.observe(sample(101, 0.1), 500_000_102));
    assert_eq!(control.advance(500_000_201), None);
}

#[test]
fn the_nearest_early_report_waits_for_the_clock_and_ages_from_arrival() {
    let mut control = LiftControl::new(LiftModel::of(lift(), "lift").unwrap());
    let next = sample(TICK, 0.1);
    assert!(!control.observe(sample(3 * TICK, 0.3), 0));
    assert!(!control.observe(next, 0));
    assert!(!control.observe(sample(2 * TICK, 0.2), 0));
    assert_eq!(control.advance(TICK - 1), None);
    assert_eq!(control.measured(TICK - 1), None);
    assert!(!control.at_rest(TICK - 1));
    assert_eq!(control.tick(TICK - 1, Signal::Run).command, None);
    assert!(!control.observe(sample(TICK, 0.2), TICK));
    assert_eq!(control.advance(TICK), Some(next));
    assert!(control.at_rest(TICK));
    assert_eq!(control.tick(TICK, Signal::Run).command, hold(0.1));
    assert_eq!(control.advance(TICK), None);
    assert_eq!(control.measured(500_000_000), Some(sample(3 * TICK, 0.3)));
    assert_eq!(control.measured(500_000_001), None);
    assert!(!control.observe(sample(53 * TICK, 0.3), 51 * TICK));
    assert_eq!(control.advance(102 * TICK), None);
}

#[test]
fn guards_and_goals_read_the_newest_due_report_before_publication() {
    let mut control = standing(0.1);
    let moving = LiftState {
        velocity: 0.015,
        ..sample(2 * TICK, 0.1)
    };
    for state in [sample(3 * TICK, 0.1), moving, sample(TICK, 0.1)] {
        assert!(!control.observe(state, 0));
    }
    assert!(control.at_rest(TICK));
    assert_eq!(control.measured(2 * TICK), Some(moving));
    assert!(!control.at_rest(2 * TICK));
    assert_eq!(control.advance(2 * TICK), Some(moving));
    assert_eq!(control.advance(2 * TICK), None);
    assert!(control.at_rest(3 * TICK));
    let recovered = sample(60 * TICK, 0.2);
    assert!(!control.observe(recovered, 59 * TICK));
    assert!(!control.at_rest(59 * TICK));
    assert!(control.at_rest(60 * TICK));
    control.start(goal(0.3), 60 * TICK).unwrap();
    assert_eq!(control.advance(60 * TICK), Some(recovered));
    assert_eq!(control.advance(60 * TICK), None);
    let first = control.tick(60 * TICK, Signal::Run);
    assert_eq!(first.end, None);
    assert_eq!(first.command.unwrap().position, recovered.position);
}

#[test]
fn an_expired_moving_report_blocks_older_stationary_readings() {
    let mut control = standing(0.1);
    let moving = LiftState {
        velocity: 0.015,
        ..sample(45 * TICK, 0.1)
    };
    assert!(!control.observe(moving, 0));
    assert!(!control.observe(sample(42 * TICK, 0.1), 40 * TICK));
    assert!(control.at_rest(42 * TICK));
    assert!(!control.at_rest(51 * TICK));
    assert_eq!(control.advance(51 * TICK), None);
    assert!(!control.observe(sample(44 * TICK, 0.1), 51 * TICK));
    assert_eq!(control.measured(51 * TICK), None);
    assert!(control.observe(sample(51 * TICK, 0.1), 51 * TICK));
    assert!(control.at_rest(51 * TICK));
}

#[test]
fn early_report_overflow_retains_the_nearest_stamps() {
    let mut control = standing(0.0);
    for stamp in (1..=501).rev() {
        assert!(!control.observe(sample(stamp, 0.1), 0));
    }
    assert_eq!(control.advance(1), Some(sample(1, 0.1)));
    assert_eq!(control.advance(501), Some(sample(500, 0.1)));
}

#[test]
fn a_newer_measurement_or_reset_discards_an_early_report() {
    let mut control = standing(0.0);
    assert!(!control.observe(sample(TICK, 0.1), 0));
    let newer = sample(2 * TICK, 0.2);
    assert!(control.observe(newer, 2 * TICK));
    assert_eq!(control.advance(2 * TICK), None);
    assert_eq!(control.measured(2 * TICK), Some(newer));
    assert!(!control.observe(sample(3 * TICK, 0.3), 2 * TICK));
    control.reset();
    assert_eq!(control.advance(3 * TICK), None);
    assert_eq!(control.measured(3 * TICK), None);
}

#[test]
fn rest_requires_a_fresh_quiet_hold() {
    let mut control = standing(0.0);
    assert!(control.at_rest(0));
    assert!(control.observe(
        LiftState {
            velocity: -0.002,
            ..sample(1, 0.0)
        },
        1
    ));
    assert!(!control.at_rest(1));
    assert!(control.holding(1));
    assert!(control.observe(sample(2, 0.002), 2));
    assert!(!control.at_rest(2));
    assert!(!control.holding(2));
    assert!(control.observe(sample(3, 0.001), 3));
    assert!(control.at_rest(3));
    control.start(goal(0.01), 3).unwrap();
    assert!(!control.at_rest(3));
    assert!(!control.holding(3));
    control.tick(3, Signal::Cancel("stop".into()));
    assert!(!control.at_rest(500_000_004));
    assert!(!control.holding(500_000_004));
}

#[test]
fn cancellation_and_external_failure_drop_the_running_goal_and_hold_the_measurement() {
    let mut control = standing(0.0);
    control.start(goal(0.35), 0).unwrap();
    assert_eq!(
        control.start(goal(0.0), 0).unwrap_err().kind,
        FailureKind::PreconditionFailed
    );
    assert!(control.tick(TICK, Signal::Run).command.unwrap().velocity > 0.0);
    assert!(control.observe(sample(2 * TICK, 0.00015), 2 * TICK));
    let step = control.tick(2 * TICK, Signal::Cancel("stop".into()));
    assert_eq!(
        step.end,
        Some(End::Cancelled {
            reason: "stop".into(),
            position: 0.00015
        })
    );
    assert_eq!(step.command, hold(0.00015));
    let idle = control.tick(3 * TICK, Signal::Run);
    assert_eq!(idle.command, step.command);
    assert_eq!(idle.end, None);
    control.start(goal(0.2), 3 * TICK).unwrap();
    let failure = Failure::new(FailureKind::AttemptFailed, "base moved");
    let failed = control.tick(4 * TICK, Signal::Fail(failure.clone()));
    assert_eq!(failed.end, Some(End::Failed(failure)));
    assert_eq!(failed.command, step.command);
}

#[test]
fn a_wide_settle_tolerance_keeps_the_target_and_guards_the_quiet_position() {
    for velocity in [0.0, 0.015] {
        let mut control = standing(0.196);
        let request = LiftGoalFields {
            duration_s: 0.4,
            settle_tolerance_m: 0.005,
            ..goal(0.2)
        };
        control.start(request, 0).unwrap();
        let end = 40 * TICK;
        let reading = LiftState {
            velocity,
            ..sample(end, 0.197)
        };
        assert!(control.observe(reading, end));
        let completed = control.tick(end, Signal::Run);
        assert_eq!(completed.end, Some(End::Completed(0.197)));
        assert_eq!(completed.command, hold(0.2));
        assert_eq!(control.at_rest(end), velocity == 0.0);

        let settled = if velocity == 0.0 { 0.197 } else { 0.1982 };
        assert!(!control.observe(sample(end + 1, settled), end));
        assert!(control.at_rest(end + 1));
        assert!(control.start(goal(-0.01), end + 1).is_err());
        assert!(control.at_rest(end + 1));
        assert_eq!(control.tick(end + 1, Signal::Run).command, hold(0.2));
        assert!(control.observe(sample(end + 2, settled - 0.0015), end + 2));
        assert!(!control.at_rest(end + 2));
        assert!(control.observe(sample(end + 3, 0.2), end + 3));
        assert!(control.at_rest(end + 3));
        assert!(control.observe(sample(end + 4, settled), end + 4));
        assert!(!control.at_rest(end + 4));
    }
}

#[test]
fn a_stop_after_success_holds_the_measurement_even_with_a_wide_tolerance() {
    let mut control = standing(0.0);
    let request = LiftGoalFields {
        duration_s: 0.4,
        settle_tolerance_m: 0.005,
        ..goal(0.004)
    };
    control.start(request, 0).unwrap();
    let completed = control.tick(40 * TICK, Signal::Run);
    assert_eq!(completed.end, Some(End::Completed(0.0)));
    assert_eq!(completed.command, hold(0.004));
    assert!(control.observe(sample(41 * TICK, 0.001), 41 * TICK));
    let stopped = control.tick(41 * TICK, Signal::Cancel("stop".into()));
    assert_eq!(stopped.end, None);
    assert_eq!(stopped.command, hold(0.001));
    assert!(control.observe(sample(42 * TICK, 0.0012), 42 * TICK));
    assert_eq!(
        control.tick(42 * TICK, Signal::Run).command,
        stopped.command
    );
}

#[test]
fn sensing_loss_zeros_feedforward_and_recovery_never_resumes_the_move() {
    for recovers_before_tick in [false, true] {
        let mut control = standing(0.0);
        control.start(goal(0.2), 0).unwrap();
        let command = control.tick(50 * TICK, Signal::Run).command.unwrap();
        assert!(command.velocity > 0.0);
        if recovers_before_tick {
            assert!(control.observe(sample(51 * TICK, 0.008), 51 * TICK));
        }
        let step = control.tick(51 * TICK, Signal::Run);
        assert!(
            matches!(step.end,Some(End::Failed(f)) if f.kind == FailureKind::ResourceUnavailable)
        );
        assert_eq!(
            step.command,
            hold(if recovers_before_tick {
                0.008
            } else {
                command.position
            })
        );
        assert!(control.observe(sample(52 * TICK, 0.008), 52 * TICK));
        assert_eq!(control.tick(52 * TICK, Signal::Run).command, hold(0.008));
    }
}

#[test]
fn a_rewind_or_intervening_reset_drops_the_plan_and_its_command() {
    for intervening in [false, true] {
        let mut control = standing(0.2);
        control.start(goal(0.35), 0).unwrap();
        control.tick(TICK, Signal::Run);
        let end = if intervening {
            control.reset()
        } else {
            control.tick(0, Signal::Run).end
        };
        assert!(matches!(end,Some(End::Failed(f)) if f.kind == FailureKind::ResourceUnavailable));
        assert_eq!(control.tick(TICK, Signal::Run).command, None);
        assert_eq!(control.measured(TICK), None);
        assert!(control.observe(sample(2 * TICK, 0.0), 2 * TICK));
        assert_eq!(control.tick(2 * TICK, Signal::Run).command, hold(0.0));
    }
}
