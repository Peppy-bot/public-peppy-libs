//! botshare's OpenArm-ready platform, the model botshare_openarm_v2: how near each arm and
//! its gripper come to the base and the column's fixed parts over the arm's joints, the
//! gripper's opening and the lift's stroke, judged against the governor's stop distance.

use std::collections::BTreeSet;

use chain_kinematics::Limit;
use collision_geometry::gjk;
use robot_description::{RobotDescription, states};
use self_collision_model::{Joints, SelfCollisionModel};

#[path = "fixtures/models.rs"]
mod fixture;

use fixture::{arm_chain, carries, description, model, posture};

const PLATFORM: &str = "botshare_openarm_v2";

/// The joints of each arm and the arms of the platform.
const N: usize = 7;
const K: usize = 2;

type Platform = SelfCollisionModel<N, K>;

/// The governor's stop distance (m), `d_stop_m` of the OpenArm launches of launchers-hub
/// (openarm/fragments/openarm.json5 and openarm_sim.json5), which the platform's arms take.
const GOVERNOR_STOP_M: f64 = 0.005;

/// The samples of each arm over its joints, its gripper's opening and the lift's stroke:
/// they reach 65 mm or more into the column's fixed parts.
const STROKE_SAMPLES: u32 = 1024;

/// The samples of each arm over its joints and its gripper's opening at each end of the
/// lift's stroke. At the lift's highest the gripper alone reaches the column's fixed
/// parts: 512 samples stop 22 mm short of them, and 4096 reach 4 mm into them.
const END_SAMPLES: u32 = 4096;

/// The first primes, the bases of the Halton sequence's dimensions.
const PRIMES: [u32; 9] = [2, 3, 5, 7, 11, 13, 17, 19, 23];

/// The radical inverse of `index` in `base`: its digits in `base` mirrored about the
/// point, a number in [0, 1).
fn radical_inverse(index: u32, base: u32) -> f64 {
    let base_f = f64::from(base);
    std::iter::successors(Some(index), |&rest| {
        Some(rest / base).filter(|&rest| rest > 0)
    })
    .zip(std::iter::successors(Some(1.0 / base_f), |scale| {
        Some(scale / base_f)
    }))
    .map(|(rest, scale)| f64::from(rest % base) * scale)
    .sum()
}

/// The point `index` of the Halton sequence in `D` dimensions, each coordinate in [0, 1).
fn halton<const D: usize>(index: u32) -> [f64; D] {
    std::array::from_fn(|dimension| radical_inverse(index, PRIMES[dimension]))
}

/// The base's bodies: each body of the platform that no arm moves and the lift does not
/// carry, the base with its wheels and the column's fixed parts.
fn base_bodies(
    model: &mut Platform,
    description: &RobotDescription,
    lift: &str,
) -> BTreeSet<String> {
    model
        .fixed_pieces_in_root()
        .into_iter()
        .map(|(body, _)| body.to_string())
        .filter(|body| !carries(description, lift, body))
        .collect()
}

/// The bodies that ride the arm `arm`, its gripper's fingers among them.
fn arm_bodies(model: &mut Platform, arm: usize) -> BTreeSet<String> {
    model
        .pieces_of_chain_in_root(arm, &[[0.0; N]; K])
        .expect("a configuration of zeros is finite")
        .into_iter()
        .map(|(body, _)| body.to_string())
        .collect()
}

/// Where a sample stands: the arm's joints, its gripper's opening and the lift's position.
#[derive(Clone, Copy)]
struct Sample {
    joints: [f64; N],
    opening: f64,
    lift: f64,
}

/// The nearest a sample brings an arm to the base's bodies, with the two bodies.
struct Nearest {
    distance: f64,
    arm_body: String,
    base_body: String,
    sample: Sample,
}

/// The distance between the bodies of the arm `arm` and the base's bodies `base` at
/// `sample`, the other arm at home, with the nearest pair.
fn nearest_at(
    model: &mut Platform,
    home: &Joints<N, K>,
    (arm, arm_names): (usize, &BTreeSet<String>),
    base: &BTreeSet<String>,
    sample: Sample,
) -> Nearest {
    model.set_gripper_openings(&[sample.opening; K]);
    model
        .set_mount_positions(&[sample.lift])
        .expect("the lift's one position");
    let q: Joints<N, K> = std::array::from_fn(|index| {
        if index == arm {
            sample.joints
        } else {
            home[index]
        }
    });
    let bodies = model.pieces_in_root(&q).expect("a finite configuration");
    let of = |names: &BTreeSet<String>| {
        bodies
            .iter()
            .filter(|(body, _)| names.contains(*body))
            .collect::<Vec<_>>()
    };
    let (on_arm, on_base) = (of(arm_names), of(base));
    on_arm
        .iter()
        .flat_map(|(arm_body, arm_pieces)| {
            on_base.iter().flat_map(move |(base_body, pieces)| {
                arm_pieces.iter().flat_map(move |a| {
                    pieces.iter().map(move |b| Nearest {
                        distance: gjk::distance(a, b).distance,
                        arm_body: arm_body.to_string(),
                        base_body: base_body.to_string(),
                        sample,
                    })
                })
            })
        })
        .min_by(|a, b| a.distance.total_cmp(&b.distance))
        .expect("an arm body and a base body")
}

/// The nearest of `samples` Halton samples of the arm `arm` to the base's bodies: its
/// joints within their limits, its gripper's opening, and the lift at `lift`, or anywhere
/// over its stroke where `lift` gives none.
fn nearest_of_samples(
    model: &mut Platform,
    description: &RobotDescription,
    arm: usize,
    samples: u32,
    lift: Option<f64>,
) -> Nearest {
    let home = posture::<N, K>(description, states::HOME);
    let limits: [Limit; N] = arm_chain::<N>(description, &description.arms()[arm]).limits();
    let stroke = description
        .lift()
        .expect("a lift the description gives")
        .expect("the platform's lift");
    let (arm_names, base) = (
        arm_bodies(model, arm),
        base_bodies(model, description, &stroke.joint),
    );
    (1..=samples)
        .map(|index| {
            let point = halton::<9>(index);
            Sample {
                joints: std::array::from_fn(|joint| {
                    limits[joint].lo + (limits[joint].hi - limits[joint].lo) * point[joint]
                }),
                opening: point[N],
                lift: lift.unwrap_or(stroke.lower + (stroke.upper - stroke.lower) * point[N + 1]),
            }
        })
        .map(|sample| nearest_at(model, &home, (arm, &arm_names), &base, sample))
        .min_by(|a, b| a.distance.total_cmp(&b.distance))
        .expect("one sample or more")
}

// Over each arm's joints within their limits and its gripper's opening, with the lift at
// its lowest, at its highest and anywhere between, a configuration brings the arm or its
// gripper within the governor's stop distance of the base or of the column's fixed parts:
// the governor alone keeps them apart there. Each smallest distance and the configuration
// that gives it are printed, the targets of the backbone's harness test of that hold.
#[test]
fn each_arm_reaches_within_the_governors_stop_distance_of_the_base_at_every_lift_position() {
    let description = description(PLATFORM);
    let mut model = model::<N, K>(PLATFORM);
    let stroke = description
        .lift()
        .expect("a lift the description gives")
        .expect("the platform's lift");
    let reaches: Vec<String> = (0..K)
        .flat_map(|arm| {
            [
                (Some(stroke.lower), END_SAMPLES),
                (Some(stroke.upper), END_SAMPLES),
                (None, STROKE_SAMPLES),
            ]
            .map(|(lift, samples)| (arm, lift, samples))
        })
        .filter_map(|(arm, lift, samples)| {
            let nearest = nearest_of_samples(&mut model, &description, arm, samples, lift);
            let arm_name = &description.arms()[arm].name;
            println!(
                "{arm_name}, lift {}: {:.4} m, {} - {}, joints {:?}, opening {:.3}, lift {:.4}",
                lift.map_or("over its stroke".to_owned(), |at| format!("at {at}")),
                nearest.distance,
                nearest.arm_body,
                nearest.base_body,
                nearest.sample.joints,
                nearest.sample.opening,
                nearest.sample.lift
            );
            (nearest.distance > GOVERNOR_STOP_M).then(|| {
                format!(
                    "{arm_name} with the lift {lift:?} stays {:.4} m from the base",
                    nearest.distance
                )
            })
        })
        .collect();
    assert!(
        reaches.is_empty(),
        "arms that stay beyond the governor's stop distance of {GOVERNOR_STOP_M} m: {reaches:#?}"
    );
}

// The radical inverse mirrors an index's digits about the point: 1, 2 and 3 in base 2 are
// 0.5, 0.25 and 0.75, and 5 in base 3 (12) is 2/3 + 1/9.
#[test]
fn the_radical_inverse_mirrors_the_digits_of_an_index() {
    assert_eq!(radical_inverse(0, 2), 0.0);
    assert_eq!(radical_inverse(1, 2), 0.5);
    assert_eq!(radical_inverse(2, 2), 0.25);
    assert_eq!(radical_inverse(3, 2), 0.75);
    assert!((radical_inverse(5, 3) - (2.0 / 3.0 + 1.0 / 9.0)).abs() < 1e-15);
}
