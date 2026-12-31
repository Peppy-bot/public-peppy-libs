//! Properties of the distance queries of the self model of every robot model
//! robot_description bundles with arms, at configurations drawn inside each arm's joint
//! limits and gripper openings drawn inside `[0, 1]`:
//!
//! - A check at a clearance (`min_distance_within` and its forms of one chain) reads the
//!   distance of its exact query where that distance lies under the clearance, and
//!   elsewhere a value at or above the clearance and at or below the distance.
//! - Each scope reads the least distance of the checked pairs it names: every pair, the
//!   pairs one of whose bodies rides a chain, and of those the pairs neither of whose bodies
//!   rides another chain. The distance of a chain is therefore no nearer than the distance
//!   of the whole robot, and the distance of the chain alone no nearer than the distance of
//!   the chain: each scope reads a subset of the pairs of the scope before it. On a robot of one chain, the two
//!   scopes of the chain read the same pairs and the same distance.
//! - The rate of the gradient along a drawn direction of the joints and the openings is
//!   the rate at which the nearest pair's witness points, carried by their bodies,
//!   separate along the pair's normal.
//! - The distance at a configuration is no larger than the gap between the witness points
//!   of another configuration whose nearest pair is apart, carried there by their bodies.
//! - The step bound of a step in the joints and the openings bounds the change of the
//!   distance, and of the distance of each checked pair, at every point of the step.
//!
//! The third and the fourth properties hold the gradient to the finite differences of
//! `min_distance` over a step whose two ends hold their nearest pairs apart. The distance
//! is a minimum over piece pairs, and the distance of one pair of convex pieces bends where
//! its nearest features change while parallel (a face turning through parallel to a face),
//! so a central difference of `min_distance` straddles a kink wherever the nearest pair or
//! its nearest features switch inside the step, and the public queries name the nearest
//! pair but not its features. The bound of the carried witnesses, taken at the two ends of
//! a step `q - h v` and `q + h v`, puts `min_distance(q + h v) - min_distance(q - h v)`
//! between the changes over the step of the witness gaps carried from either end: at an end
//! whose nearest pair is apart, the gap of its witnesses is the distance there, and the
//! distance at the other end is no larger than that gap carried to it. The third property
//! makes the rate of each carried gap the gradient's rate at its end. A central difference
//! of `min_distance` over such a step therefore agrees with the gradient where the gradient
//! holds across the step, and lies between the gradients of the two ends where the nearest
//! pair or its features switch. At an end whose nearest pair penetrates, the gap of the
//! witnesses is the depth, and the gap of two points of overlapping bodies bounds no depth,
//! so there the third property alone holds the gradient, to the motion of its witnesses.
//!
//! The models are the bundled ones: a self model fits its pieces to the collision meshes
//! its URDF names and reads its arms and grippers from its SRDF, and kinematics_properties
//! draws robots with neither. Each test binary builds each model once and clones it for
//! every case.

use std::any::Any;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::{LazyLock, Mutex, PoisonError};

use chain_kinematics::Limit;
use collision_geometry::gjk::EPA_TOL;
use hegel::TestCase;
use hegel::generators as gs;
use kinematics_properties::{TOLERANCE, configs};
use robot_description::{OnShape, RobotDescription, on_shape};
use self_collision_model::nalgebra::{Isometry3, Point3};
use self_collision_model::{CollisionError, Joints, Proximity, SelfCollisionModel};

#[path = "fixtures/models.rs"]
mod fixture;

use fixture::{arm_chain, model, pieces_of, placed_distance_between};

/// The step of the central differences of the gradient property, in units of a drawn
/// direction. The differenced function is a witness gap along a fixed normal, a smooth
/// function of the configuration, so the difference misses its rate by at most
/// `FD_STEP² / 6` times its third derivative: under 3e-7 for points within 2 m of every
/// joint axis moved along a direction of at most [`MOST_DIRECTION_COMPONENTS`] components
/// of at most 1, below [`TOLERANCE`], with the rounding of positions within meters of the
/// root, 1e-14 m over `2 FD_STEP`, far below it.
const FD_STEP: f64 = 1e-5;

/// The most joints and openings a direction of the gradient property moves, for the error
/// bound of [`FD_STEP`]: two arms of seven joints and their two grippers.
const MOST_DIRECTION_COMPONENTS: usize = 16;

/// The tolerance of every comparison of distances in this suite: the most a distance GJK
/// or EPA reports lies past the true distance of its pieces. GJK stops within 1e-10 of the
/// distance, under [`EPA_TOL`] for pieces within 10 m, and EPA within [`EPA_TOL`] of the
/// depth, and both report a point of the pieces' difference, so a reported distance never
/// lies under the true one.
const DISTANCE_PRECISION_M: f64 = EPA_TOL;

/// The joints and the gripper openings of every chain of a model: a configuration, or a
/// step between two.
#[derive(Debug, Clone, Copy)]
struct Configuration<const N: usize, const K: usize> {
    joints: Joints<N, K>,
    openings: [f64; K],
}

impl<const N: usize, const K: usize> Configuration<N, K> {
    /// This configuration moved by `step` scaled by `by`.
    fn moved(&self, step: &Self, by: f64) -> Self {
        Self {
            joints: std::array::from_fn(|k| {
                std::array::from_fn(|j| self.joints[k][j] + by * step.joints[k][j])
            }),
            openings: std::array::from_fn(|k| self.openings[k] + by * step.openings[k]),
        }
    }

    /// This step, its joints scaled by `joints_by` and its openings by `openings_by`.
    fn scaled(&self, joints_by: f64, openings_by: f64) -> Self {
        Self {
            joints: self
                .joints
                .map(|joints| joints.map(|joint| joint * joints_by)),
            openings: self.openings.map(|opening| opening * openings_by),
        }
    }

    /// The step from this configuration to `to`.
    fn step_to(&self, to: &Self) -> Self {
        Self {
            joints: std::array::from_fn(|k| {
                std::array::from_fn(|j| to.joints[k][j] - self.joints[k][j])
            }),
            openings: std::array::from_fn(|k| to.openings[k] - self.openings[k]),
        }
    }

    /// The sum of the products of this step's components with `rates`' components.
    fn dot(&self, rates: &Self) -> f64 {
        let joints: f64 = self
            .joints
            .iter()
            .flatten()
            .zip(rates.joints.iter().flatten())
            .map(|(a, b)| a * b)
            .sum();
        let openings: f64 = self
            .openings
            .iter()
            .zip(&rates.openings)
            .map(|(a, b)| a * b)
            .sum();
        joints + openings
    }
}

/// A configuration inside `limits`, each opening at least `inset` inside `[0, 1]`.
#[hegel::composite]
fn configurations<const N: usize, const K: usize>(
    tc: &TestCase,
    limits: [[Limit; N]; K],
    inset: f64,
) -> Configuration<N, K> {
    Configuration {
        joints: limits.map(|limits| tc.draw(configs(limits))),
        openings: std::array::from_fn(|_| {
            tc.draw(gs::floats().min_value(inset).max_value(1.0 - inset))
        }),
    }
}

/// A direction of the joints and the openings: every component within 1 of 0.
#[hegel::composite]
fn directions<const N: usize, const K: usize>(tc: &TestCase) -> Configuration<N, K> {
    let component = || tc.draw(gs::floats().min_value(-1.0).max_value(1.0));
    Configuration {
        joints: std::array::from_fn(|_| std::array::from_fn(|_| component())),
        openings: std::array::from_fn(|_| component()),
    }
}

/// A fraction of a step, both ends included.
fn fractions() -> gs::FloatGenerator<f64> {
    gs::floats().min_value(0.0).max_value(1.0)
}

/// A bundled model's self model and each arm's joint limits, in the order of the
/// description's arms.
#[derive(Clone)]
struct Robot<const N: usize, const K: usize> {
    model: SelfCollisionModel<N, K>,
    limits: [[Limit; N]; K],
}

/// The description of every bundled model with arms, by its model id.
static DESCRIPTIONS: LazyLock<Vec<(&'static str, RobotDescription)>> = LazyLock::new(|| {
    robot_description::models_with_arms()
        .map(|bundled| (bundled.id(), bundled.description()))
        .collect()
});

/// The [`Robot`] of each model id this test binary has built, each of its own shape.
static ROBOTS: LazyLock<Mutex<HashMap<&'static str, Box<dyn Any + Send>>>> =
    LazyLock::new(Mutex::default);

/// The [`Robot`] of the model `id`, built on its first use in this test binary.
fn robot<const N: usize, const K: usize>(
    id: &'static str,
    description: &RobotDescription,
) -> Robot<N, K> {
    let mut robots = ROBOTS.lock().unwrap_or_else(PoisonError::into_inner);
    let built = robots.entry(id).or_insert_with(|| {
        let limits = std::array::from_fn(|arm| {
            arm_chain::<N>(description, &description.arms()[arm]).limits()
        });
        Box::new(Robot::<N, K> {
            model: model(id),
            limits,
        })
    });
    built
        .downcast_ref::<Robot<N, K>>()
        .unwrap_or_else(|| panic!("{id} has one shape"))
        .clone()
}

/// A property of the self model of every bundled model with arms, whatever its shape.
trait ModelProperty {
    fn check<const N: usize, const K: usize>(tc: &TestCase, robot: Robot<N, K>);
}

/// [`ModelProperty`] `P` checked on the model `id`, at the shape of its arms.
struct OnModel<'t, P> {
    tc: &'t TestCase,
    id: &'static str,
    description: &'static RobotDescription,
    property: PhantomData<P>,
}

impl<P: ModelProperty> OnShape for OnModel<'_, P> {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        P::check::<N, K>(self.tc, robot(self.id, self.description));
    }
}

/// Checks `P` on a drawn bundled model with arms.
fn on_a_drawn_model<P: ModelProperty>(tc: &TestCase) {
    let index = tc.draw(
        gs::integers::<usize>()
            .min_value(0)
            .max_value(DESCRIPTIONS.len() - 1),
    );
    let (id, description) = &DESCRIPTIONS[index];
    let on = OnModel::<P> {
        tc,
        id,
        description,
        property: PhantomData,
    };
    on_shape(description, on).unwrap_or_else(|error| panic!("{id}: {error}"));
}

/// Sample both arms and both grippers at the three lift stops. A contact
/// outside the mechanically joined pairs must be visible to the caller.
#[hegel::test]
fn the_platform_reports_unlisted_contacts_and_keeps_never_pairs_clear(tc: TestCase) {
    let &(id, ref description) = DESCRIPTIONS
        .iter()
        .find(|(id, _)| *id == "botshare_openarm_v2")
        .unwrap();
    let Robot { mut model, limits } = robot::<7, 2>(id, description);
    let at = tc.draw(configurations(limits, 0.0));
    model.set_gripper_openings(&at.openings);
    let lift = description.lift().unwrap().unwrap();
    for stop in lift.named_states.as_slice() {
        model.set_lift_position(stop.joint_position).unwrap();
        let placed = model.pieces_in_root(&at.joints).unwrap();
        for pair in description
            .disabled_pairs()
            .iter()
            .filter(|p| p.reason == robot_description::DisabledReason::Never)
        {
            let gap = placed_distance_between(&placed, &pair.link1, &pair.link2);
            assert!(gap > 0.0, "{}: {pair:?} at {gap} m", stop.name);
        }
        let expected = pair_distances(&mut model, &at)
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        let nearest = model.min_distance(&at.joints).unwrap();
        assert!(
            (nearest.distance - expected).abs() <= DISTANCE_PRECISION_M,
            "{}: {nearest:?}, expected {expected}",
            stop.name
        );
    }
}

/// The pairs a distance query reads.
#[derive(Debug, Clone, Copy)]
enum Scope {
    /// Every checked pair: `min_distance`.
    Robot,
    /// The pairs of a chain: `min_distance_of_chain`.
    Chain(usize),
    /// The pairs of a chain alone: `min_distance_of_chain_alone`.
    ChainAlone(usize),
}

/// A scope of a model of `chains` chains.
#[hegel::composite]
fn scopes(tc: &TestCase, chains: usize) -> Scope {
    let chain = tc.draw(gs::integers::<usize>().min_value(0).max_value(chains - 1));
    match tc.draw(gs::integers::<u8>().min_value(0).max_value(2)) {
        0 => Scope::Robot,
        1 => Scope::Chain(chain),
        _ => Scope::ChainAlone(chain),
    }
}

impl Scope {
    /// Whether this scope reads a checked pair whose bodies ride the chains `a` and `b`,
    /// none for a body no chain moves.
    fn reads(self, a: Option<usize>, b: Option<usize>) -> bool {
        let rides = |chain: usize| a == Some(chain) || b == Some(chain);
        let rides_no_other =
            |chain: usize| [a, b].iter().all(|body| body.is_none_or(|on| on == chain));
        match self {
            Scope::Robot => true,
            Scope::Chain(chain) => rides(chain),
            Scope::ChainAlone(chain) => rides(chain) && rides_no_other(chain),
        }
    }

    /// The distance this scope's exact query reads at `at`.
    fn distance<const N: usize, const K: usize>(
        self,
        model: &mut SelfCollisionModel<N, K>,
        at: &Configuration<N, K>,
    ) -> f64 {
        model.set_gripper_openings(&at.openings);
        let q = &at.joints;
        let nearest = match self {
            Scope::Robot => model.min_distance(q),
            Scope::Chain(chain) => model.min_distance_of_chain(chain, q),
            Scope::ChainAlone(chain) => model.min_distance_of_chain_alone(chain, q),
        };
        nearest
            .expect("a bundled model checks pairs in every scope")
            .distance
    }

    /// The distance this scope's check at `clearance` reads at `at`.
    fn within<const N: usize, const K: usize>(
        self,
        model: &mut SelfCollisionModel<N, K>,
        at: &Configuration<N, K>,
        clearance: f64,
    ) -> f64 {
        model.set_gripper_openings(&at.openings);
        let q = &at.joints;
        let read = match self {
            Scope::Robot => model.min_distance_within(q, clearance),
            Scope::Chain(chain) => model.min_distance_of_chain_within(chain, q, clearance),
            Scope::ChainAlone(chain) => {
                model.min_distance_of_chain_alone_within(chain, q, clearance)
            }
        };
        read.expect("a bundled model checks pairs in every scope")
    }
}

/// The nearest checked pair at a configuration: its distance, its two bodies and the
/// witness point on each.
#[derive(Debug)]
struct Nearest {
    distance: f64,
    bodies: [String; 2],
    witnesses: [Point3<f64>; 2],
}

impl From<&Proximity<'_>> for Nearest {
    fn from(proximity: &Proximity<'_>) -> Self {
        Nearest {
            distance: proximity.distance,
            bodies: [proximity.link_a.to_owned(), proximity.link_b.to_owned()],
            witnesses: [proximity.on_a, proximity.on_b],
        }
    }
}

/// The nearest checked pair of `model` at `at`.
fn nearest<const N: usize, const K: usize>(
    model: &mut SelfCollisionModel<N, K>,
    at: &Configuration<N, K>,
) -> Nearest {
    model.set_gripper_openings(&at.openings);
    let nearest = model
        .min_distance(&at.joints)
        .expect("a bundled model checks pairs");
    Nearest::from(&nearest)
}

/// The root-frame pose at `at` of each of `bodies`.
fn body_poses<const N: usize, const K: usize>(
    model: &mut SelfCollisionModel<N, K>,
    at: &Configuration<N, K>,
    bodies: &[String; 2],
) -> [Isometry3<f64>; 2] {
    model.set_gripper_openings(&at.openings);
    let placed = model
        .pieces_in_root(&at.joints)
        .expect("a finite configuration");
    bodies.each_ref().map(|body| {
        *pieces_of(&placed, body)
            .first()
            .expect("a body holds a piece")
            .pose()
    })
}

/// The witness points of `nearest`, the nearest pair at `from`, where their bodies carry
/// them at `to`.
fn carried<const N: usize, const K: usize>(
    model: &mut SelfCollisionModel<N, K>,
    nearest: &Nearest,
    from: &Configuration<N, K>,
    to: &Configuration<N, K>,
) -> [Point3<f64>; 2] {
    let at_from = body_poses(model, from, &nearest.bodies);
    let at_to = body_poses(model, to, &nearest.bodies);
    std::array::from_fn(|body| {
        at_to[body] * at_from[body].inverse_transform_point(&nearest.witnesses[body])
    })
}

/// The distance of each checked pair of `model` at `at`, in the order of
/// [`SelfCollisionModel::checked_pairs`]: the least distance between its two bodies'
/// pieces.
fn pair_distances<const N: usize, const K: usize>(
    model: &mut SelfCollisionModel<N, K>,
    at: &Configuration<N, K>,
) -> Vec<f64> {
    let pairs: Vec<(String, String)> = model
        .checked_pairs()
        .into_iter()
        .map(|(a, b)| (a.to_owned(), b.to_owned()))
        .collect();
    model.set_gripper_openings(&at.openings);
    let placed = model
        .pieces_in_root(&at.joints)
        .expect("a finite configuration");
    pairs
        .iter()
        .map(|(a, b)| placed_distance_between(&placed, a, b))
        .collect()
}

/// A check at a clearance, the distance of another drawn configuration, reads the distance
/// of its scope where it lies under the clearance, and elsewhere a value between the
/// clearance and the distance.
#[hegel::test]
fn a_check_at_a_clearance_reads_the_distance_under_it_and_a_bound_past_it(tc: TestCase) {
    struct WithinReadsTheDistanceUnderTheClearance;

    impl ModelProperty for WithinReadsTheDistanceUnderTheClearance {
        fn check<const N: usize, const K: usize>(tc: &TestCase, robot: Robot<N, K>) {
            let Robot { mut model, limits } = robot;
            let at = tc.draw(configurations(limits, 0.0));
            let scope = tc.draw(scopes(K));
            let elsewhere = tc.draw(configurations(limits, 0.0));
            let clearance = scope.distance(&mut model, &elsewhere);
            let exact = scope.distance(&mut model, &at);
            let within = scope.within(&mut model, &at, clearance);
            let context =
                format!("{scope:?} at {at:?}: exact {exact}, within {clearance} reads {within}");
            if exact < clearance {
                assert!((within - exact).abs() <= DISTANCE_PRECISION_M, "{context}");
                return;
            }
            assert!(
                within >= clearance - DISTANCE_PRECISION_M
                    && within <= exact + DISTANCE_PRECISION_M,
                "{context}"
            );
        }
    }

    on_a_drawn_model::<WithinReadsTheDistanceUnderTheClearance>(&tc);
}

/// Each scope reads the least distance of the checked pairs it names; the distance of a
/// chain is no nearer than the robot's, and the distance of the chain alone no nearer than
/// the chain's; on one chain, the chain's two distances are one.
#[hegel::test]
fn the_distance_of_a_chain_lies_between_the_robots_and_the_chain_alones(tc: TestCase) {
    struct ScopesOfAChainReadNoNearer;

    impl ModelProperty for ScopesOfAChainReadNoNearer {
        fn check<const N: usize, const K: usize>(tc: &TestCase, robot: Robot<N, K>) {
            let Robot { mut model, limits } = robot;
            let at = tc.draw(configurations(limits, 0.0));
            let chain = tc.draw(gs::integers::<usize>().min_value(0).max_value(K - 1));
            let scopes = [Scope::Robot, Scope::Chain(chain), Scope::ChainAlone(chain)];
            let [robot, of_chain, alone] = scopes.map(|scope| scope.distance(&mut model, &at));
            let context =
                format!("chain {chain} at {at:?}: robot {robot}, chain {of_chain}, alone {alone}");
            let riders: [Vec<String>; K] = std::array::from_fn(|chain| {
                model
                    .pieces_of_chain_in_root(chain, &at.joints)
                    .expect("a finite configuration")
                    .into_iter()
                    .map(|(body, _)| body.to_owned())
                    .collect()
            });
            let chain_of = |body: &str| {
                riders
                    .iter()
                    .position(|bodies| bodies.iter().any(|b| b == body))
            };
            let pairs: Vec<[Option<usize>; 2]> = model
                .checked_pairs()
                .into_iter()
                .map(|(a, b)| [chain_of(a), chain_of(b)])
                .collect();
            let distances = pair_distances(&mut model, &at);
            for (scope, read) in scopes.iter().zip([robot, of_chain, alone]) {
                let least = pairs
                    .iter()
                    .zip(&distances)
                    .filter(|([a, b], _)| scope.reads(*a, *b))
                    .map(|(_, distance)| *distance)
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    (read - least).abs() <= DISTANCE_PRECISION_M,
                    "{context}: {scope:?} reads {read}, its pairs' least distance is {least}"
                );
            }
            assert!(robot <= of_chain + DISTANCE_PRECISION_M, "{context}");
            assert!(of_chain <= alone + DISTANCE_PRECISION_M, "{context}");
            if K == 1 {
                assert_eq!(of_chain, alone, "{context}");
            }
        }
    }

    on_a_drawn_model::<ScopesOfAChainReadNoNearer>(&tc);
}

/// The gradient's rate along a drawn direction is the central difference of the gap, along
/// the nearest pair's normal, between its witness points carried by their bodies.
#[hegel::test]
fn the_gradient_is_the_rate_the_carried_witnesses_separate(tc: TestCase) {
    struct GradientIsTheRateOfTheWitnessGap;

    impl ModelProperty for GradientIsTheRateOfTheWitnessGap {
        fn check<const N: usize, const K: usize>(tc: &TestCase, robot: Robot<N, K>) {
            let Robot { mut model, limits } = robot;
            assert!(
                N * K + K <= MOST_DIRECTION_COMPONENTS,
                "a direction of {K} arms of {N} joints and their grippers moves more than \
                 {MOST_DIRECTION_COMPONENTS} components, past the error bound of FD_STEP"
            );
            let at = tc.draw(configurations(limits, FD_STEP));
            let direction = tc.draw(directions::<N, K>());
            model.set_gripper_openings(&at.openings);
            let (rate, nearest) = match model.distance_gradient(&at.joints) {
                Ok(gradient) => (
                    direction.dot(&Configuration {
                        joints: gradient.joints,
                        openings: gradient.openings,
                    }),
                    Nearest::from(&gradient.proximity),
                ),
                // Cores in degenerate contact define no normal and no gradient.
                Err(CollisionError::WitnessesCoincide { .. }) => tc.reject(),
                Err(error) => panic!("the gradient at {at:?}: {error}"),
            };
            // The witnesses lie the distance apart along the normal: a pair farther than
            // TOLERANCE from contact fixes its normal by them to the rounding of their
            // positions over TOLERANCE.
            tc.assume(nearest.distance.abs() > TOLERANCE);
            let [on_a, on_b] = nearest.witnesses;
            let normal = (on_a - on_b) / nearest.distance;
            let mut gap_at = |by: f64| {
                let [a, b] = carried(&mut model, &nearest, &at, &at.moved(&direction, by));
                normal.dot(&(a - b))
            };
            let difference = (gap_at(FD_STEP) - gap_at(-FD_STEP)) / (2.0 * FD_STEP);
            assert!(
                (difference - rate).abs() <= TOLERANCE,
                "{nearest:?} at {at:?} along {direction:?}: gradient rate {rate}, central \
                 difference {difference}"
            );
        }
    }

    on_a_drawn_model::<GradientIsTheRateOfTheWitnessGap>(&tc);
}

/// The distance at a configuration on the segment between two drawn ones is no larger than
/// the gap between the witness points of the segment's start, carried there by their
/// bodies, where the nearest pair at the start is apart.
#[hegel::test]
fn no_distance_lies_past_witnesses_carried_to_it(tc: TestCase) {
    struct NoDistancePastCarriedWitnesses;

    impl ModelProperty for NoDistancePastCarriedWitnesses {
        fn check<const N: usize, const K: usize>(tc: &TestCase, robot: Robot<N, K>) {
            let Robot { mut model, limits } = robot;
            let from = tc.draw(configurations(limits, 0.0));
            let toward = tc.draw(configurations(limits, 0.0));
            let to = from.moved(&from.step_to(&toward), tc.draw(fractions()));
            let witnessed = nearest(&mut model, &from);
            // Apart, the witnesses lie the distance apart, so their carried gap is the
            // distance at the start. The gap of two points of penetrating bodies is no
            // bound on the depth.
            tc.assume(witnessed.distance > 0.0);
            let [a, b] = carried(&mut model, &witnessed, &from, &to);
            let distance = nearest(&mut model, &to).distance;
            assert!(
                distance <= (a - b).norm() + DISTANCE_PRECISION_M,
                "{witnessed:?} at {from:?}, carried to {to:?}: {} apart, distance {distance}",
                (a - b).norm()
            );
        }
    }

    on_a_drawn_model::<NoDistancePastCarriedWitnesses>(&tc);
}

/// Over a step from one drawn configuration toward another, of its joints, its openings or
/// both, each taken a drawn fraction of the way, the distance and the distance of each
/// checked pair at every point of the step lie within the step bound of their distances at
/// its start: the bound's levers bound the closing rate of every checked pair.
#[hegel::test]
fn the_step_bound_bounds_the_change_along_its_step(tc: TestCase) {
    struct StepBoundHoldsAlongTheStep;

    impl ModelProperty for StepBoundHoldsAlongTheStep {
        fn check<const N: usize, const K: usize>(tc: &TestCase, robot: Robot<N, K>) {
            let Robot { mut model, limits } = robot;
            let from = tc.draw(configurations(limits, 0.0));
            let toward = tc.draw(configurations(limits, 0.0));
            // A step of the joints alone, of the openings alone, or of both.
            let (joints_move, openings_move) = tc.draw(gs::sampled_from(vec![
                (true, false),
                (false, true),
                (true, true),
            ]));
            let fraction_if = |moves: bool| if moves { tc.draw(fractions()) } else { 0.0 };
            let step = from
                .step_to(&toward)
                .scaled(fraction_if(joints_move), fraction_if(openings_move));
            let bound = model.clearance_step_bound(&step.joints, &step.openings);
            let on_step = from.moved(&step, tc.draw(fractions()));
            let context = format!("from {from:?} by {step:?} to {on_step:?}, bound {bound}");
            let start = nearest(&mut model, &from).distance;
            let reached = nearest(&mut model, &on_step).distance;
            assert!(
                (reached - start).abs() <= bound + DISTANCE_PRECISION_M,
                "{context}: the distance {start} reaches {reached}"
            );
            let pairs = model.checked_pairs().len();
            let starts = pair_distances(&mut model, &from);
            let reaches = pair_distances(&mut model, &on_step);
            for (pair, (start, reached)) in starts.iter().zip(&reaches).enumerate() {
                assert!(
                    (reached - start).abs() <= bound + DISTANCE_PRECISION_M,
                    "{context}: pair {pair} of {pairs}, {:?}, {start} reaches {reached}",
                    model.checked_pairs()[pair]
                );
            }
        }
    }

    on_a_drawn_model::<StepBoundHoldsAlongTheStep>(&tc);
}
