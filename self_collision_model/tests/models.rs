//! The checks every robot model robot_description bundles passes, each at the shape of
//! its self model: it builds from its description and stands clear at home, it checks
//! every pair of its bodies but the pairs its SRDF disables, and the pairs its SRDF
//! disables as never touching stay apart within its joint limits.

use std::collections::BTreeSet;

use robot_description::{DisabledReason, OnShape, states};

#[path = "fixtures/models.rs"]
mod fixture;

use fixture::{
    check_every_model, description, least_distance_within_the_limits, model, posture, unordered,
};

/// The minimum clearance for links that move relative to each other. On the
/// carriage, the rigid arm base is 31 mm from the center of a 60 mm rail.
/// The STL projects 0.102446 micrometers past its mounting plane.
const NEVER_TOUCHING_LEAST_M: f64 = 0.001;
const MOUNT_GAP_M: f64 = 0.031 - 0.060 / 2.0 - 0.102446e-6;

struct BuildsAndStandsClearAtHome(&'static str);

impl OnShape for BuildsAndStandsClearAtHome {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        let id = self.0;
        let mut model = model::<N, K>(id);
        assert!(!model.checked_pairs().is_empty(), "{id} checks no pair");
        let home = posture::<N, K>(&description(id), states::HOME);
        let nearest = model.min_distance(&home).expect("a distance");
        assert!(
            nearest.distance > 0.0,
            "{id} collides at home: {} - {} at {}",
            nearest.link_a,
            nearest.link_b,
            nearest.distance
        );
    }
}

// Each model builds from its description, checks pairs, and stands with every checked
// pair apart at home, its grippers at the model's default opening.
#[test]
fn each_model_builds_from_its_description_and_stands_clear_at_home() {
    check_every_model(BuildsAndStandsClearAtHome);
}

struct ChecksEveryPairButTheDisabledOnes(&'static str);

impl OnShape for ChecksEveryPairButTheDisabledOnes {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        let id = self.0;
        let description = description(id);
        let mut model = model::<N, K>(id);
        let checked: BTreeSet<(String, String)> = model
            .checked_pairs()
            .into_iter()
            .map(|(a, b)| unordered(a, b))
            .collect();
        assert_eq!(
            checked.len(),
            model.checked_pairs().len(),
            "{id} checks each pair once"
        );
        let bodies: Vec<String> = model
            .pieces_in_root(&posture(&description, states::HOME))
            .expect("a finite configuration")
            .into_iter()
            .map(|(body, _)| body.to_string())
            .collect();
        let every: BTreeSet<(String, String)> = bodies
            .iter()
            .enumerate()
            .flat_map(|(index, a)| bodies[index + 1..].iter().map(|b| unordered(a, b)))
            .collect();
        let disabled: BTreeSet<(String, String)> = description
            .disabled_pairs()
            .iter()
            .map(|pair| unordered(&pair.link1, &pair.link2))
            .collect();
        assert!(
            disabled.is_subset(&every),
            "{id} disables pairs of no two bodies: {:?}",
            &disabled - &every
        );
        assert_eq!(checked, &every - &disabled, "{id}");
    }
}

// Each model checks every pair of its bodies but the pairs its SRDF disables, each once,
// and each pair its SRDF disables is a pair of its bodies.
#[test]
fn each_model_checks_every_pair_of_its_bodies_but_the_disabled_ones() {
    check_every_model(ChecksEveryPairButTheDisabledOnes);
}

struct NeverTouchingPairsStayApart(&'static str);

impl OnShape for NeverTouchingPairsStayApart {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        let id = self.0;
        let description = description(id);
        let mut model = model::<N, K>(id);
        let nearer: Vec<String> = description
            .disabled_pairs()
            .iter()
            .filter(|pair| pair.reason == DisabledReason::Never)
            .filter_map(|pair| {
                let (a, b) = (pair.link1.as_str(), pair.link2.as_str());
                let least = least_distance_within_the_limits(&mut model, &description, a, b);
                let (a, b) = if a < b { (a, b) } else { (b, a) };
                let required = if id == "botshare_openarm_v2"
                    && a == "arm_profile_link"
                    && matches!(b, "openarm_left_base_link" | "openarm_right_base_link")
                {
                    MOUNT_GAP_M - collision_geometry::gjk::EPA_TOL
                } else {
                    NEVER_TOUCHING_LEAST_M
                };
                println!("{id} {a} - {b}: least {least:.7} m");
                (least < required)
                    .then(|| format!("{a} - {b} at {least:.10} m, expected {required} m"))
            })
            .collect();
        assert!(
            nearer.is_empty(),
            "{id}: pairs below their minimum clearance: {nearer:#?}"
        );
    }
}

// Check each pair over the grid of the joints between its two bodies.
#[test]
fn the_pairs_disabled_as_never_touching_stay_apart_within_the_joint_limits() {
    check_every_model(NeverTouchingPairsStayApart);
}

#[test]
fn a_misplaced_wheel_reports_the_base_geometry_error() {
    let id = "botshare_openarm_v2";
    let description = fixture::edited(
        id,
        |urdf| urdf.replacen(r#"xyz="0 0.200 0""#, r#"xyz="0 0.210 0""#, 1),
        str::to_owned,
    )
    .unwrap();
    let reason = description.differential_base().unwrap_err();
    assert!(matches!(
        reason,
        robot_description::NoDifferentialBase::AxleOffOrigin { .. }
    ));
    let meshes = fixture::meshes(id);
    let error = self_collision_model::SelfCollisionModel::<7, 2>::from_description(
        &description,
        meshes.path().to_str().unwrap(),
    )
    .err()
    .expect("a wheel off center is refused")
    .to_string();
    assert!(error.contains(&reason.to_string()), "{error}");
}

#[test]
fn only_the_carriage_and_its_descendants_move_with_the_lift() {
    let id = "botshare_openarm_v2";
    let description = description(id);
    let tree = chain_kinematics::Tree::from_robot(description.robot()).unwrap();
    let lift = description.lift().unwrap().unwrap();
    let joint = tree.joint_index(&lift.joint).unwrap();
    let home = posture::<7, 2>(&description, states::HOME);
    let mut model = model(id);
    let initial = model
        .pieces_in_root(&home)
        .unwrap()
        .into_iter()
        .map(|(name, pieces)| (name.to_owned(), *pieces[0].pose()))
        .collect::<std::collections::BTreeMap<_, _>>();
    for height in [0.175, 0.350, 0.0] {
        model.set_lift_position(height).unwrap();
        for (name, pieces) in model.pieces_in_root(&home).unwrap() {
            let mut expected = initial[name];
            if tree
                .path_to(tree.link_index(name).unwrap())
                .contains(&joint)
            {
                expected.translation.z += height;
            }
            for piece in pieces {
                let error = piece.pose().to_homogeneous() - expected.to_homogeneous();
                assert!(error.norm() < 1e-12, "{name} at {height} m: {error}");
            }
        }
    }
    assert!(matches!(
        model.set_lift_position(f64::NAN),
        Err(self_collision_model::CollisionError::NonFinite)
    ));
    assert!(matches!(
        fixture::openarm::model().set_lift_position(0.1),
        Err(self_collision_model::CollisionError::NoLift)
    ));
}
