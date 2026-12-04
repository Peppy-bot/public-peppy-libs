//! Properties of the base kept in a map of a drawn room, a rectangle with a box in one
//! corner or an oblong L, so no pose sees what another sees:
//!
//! - in an oblong L-shaped room, a start pose whose search holds the true pose matches
//!   within one cell of the map and one coarse angle step of the matcher of it; one whose
//!   true pose lies past the search by the matcher's reach gives no match, or a match
//!   inside the search where a wrong pose fits the scan as the matching's limits accept,
//!   which an L-shaped room can hold; a search angle of pi or more matches from any
//!   heading;
//! - driven again through the room from a start pose, with odometry in a frame of its own,
//!   the base stays localized near its true pose;
//! - after mapping, the pose goes on from the mapping's estimate within one cell of the
//!   true pose;
//! - after a start, a turn in place and a drive, with the lidar blocked ahead so its scans
//!   after the turn see what the start's did not, the base stays localized near its true
//!   pose while karto places it there, and is not localized while the weak match drags the
//!   pose off the map;
//! - scans that match nothing leave the base not localized, and scans that match again
//!   localize it again.

use camera_core::laser_scan::{LaserScan, NO_RETURN_MARK_M};
use control_core::planar_pose::PlanarPose;
use hegel::TestCase;
use hegel::generators as gs;
use mapping_core::{InitialPose, InitialPoseFailure, Localization, MapPose, RoomMap};

mod common;
use common::properties::{
    Room, SCAN_BEAMS, asymmetric_room, circle_drive, compose, drifting_odometry, heading_error,
    loop_drive, planar, position_error, relative, room,
};
use common::{
    LOCALIZED_POSITION, MAPPING_START_UNIX_NS, SCAN_PERIOD_NS, finished, localization_parameters,
    map_of, map_of_scans, placed, room_map_of, slam_toolbox_localization, sync_parameters,
};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// A pose of the drive through the room, moved by up to 0.2 m and 0.2 rad, so no scan of
/// the map was taken there.
fn true_pose(tc: &TestCase, drive: &[PlanarPose]) -> PlanarPose {
    let index: usize = tc.draw(gs::integers().min_value(0).max_value(drive.len() - 1));
    compose(
        drive[index],
        planar(
            tc.draw(gs::floats().min_value(-0.2).max_value(0.2)),
            tc.draw(gs::floats().min_value(-0.2).max_value(0.2)),
            tc.draw(gs::floats().min_value(-0.2).max_value(0.2)),
        ),
    )
}

/// `set_initial_pose` at `initial` with its search, a radius and an angle, the base
/// standing at `truth` by its odometry and in the room.
fn start(
    room: &Room,
    map: &RoomMap,
    initial: PlanarPose,
    search: (f64, f64),
    truth: PlanarPose,
) -> Result<(Localization, MapPose), InitialPoseFailure> {
    let initial = InitialPose::parse(initial, search.0, search.1).expect("valid");
    Localization::from_initial_pose(
        map,
        localization_parameters(),
        &initial,
        truth,
        &placed(0, truth, &room.scan(truth)),
    )
}

/// Whether `matched` lies within one cell of the map and one coarse angle step of the
/// matcher of `truth`.
fn within_one_step(matched: PlanarPose, truth: PlanarPose) -> bool {
    let parameters = slam_toolbox_localization();
    position_error(matched, truth) <= parameters.resolution
        && heading_error(matched, truth) <= parameters.coarse_angle_resolution
}

#[hegel::test(test_cases = 10)]
fn a_start_whose_search_holds_the_true_pose_matches_within_one_cell_and_one_angular_step(
    tc: TestCase,
) {
    let room = asymmetric_room(&tc);
    let drive = loop_drive(&tc, &room);
    let map = room_map_of(&room, &drive, &drive, sync_parameters());
    let truth = true_pose(&tc, &drive);
    let search_radius: f64 = tc.draw(gs::floats().min_value(0.2).max_value(0.6));
    let search_angle: f64 = tc.draw(gs::floats().min_value(0.1).max_value(1.0));
    let distance: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.9 * search_radius));
    let direction: f64 = tc.draw(gs::floats().min_value(-3.1).max_value(3.1));
    let turn = tc.draw(gs::floats::<f64>().min_value(-0.9).max_value(0.9)) * search_angle;
    let initial = planar(
        truth.x() + distance * direction.cos(),
        truth.y() + distance * direction.sin(),
        truth.yaw() + turn,
    );
    let (_, matched) = start(&room, &map, initial, (search_radius, search_angle), truth)
        .unwrap_or_else(|failure| panic!("{truth:?} from {initial:?}: {failure:?}"));
    assert!(matched.localized);
    assert!(
        within_one_step(matched.pose, truth),
        "{truth:?} from {initial:?} matched at {:?}",
        matched.pose
    );
}

/// Whether `pose` lies within the search `(radius, angle)` about `center`, as a start's
/// search holds a pose: within the radius of its position and the angle of its heading.
fn inside_the_search(pose: PlanarPose, center: PlanarPose, (radius, angle): (f64, f64)) -> bool {
    position_error(pose, center) <= radius && heading_error(pose, center) <= angle
}

/// Whether a start from `initial` with its search accepts any pose inside that search, the
/// base standing at `truth`: the search covered by smaller searches, each a start of its
/// own, every position within the search's radius by a sub-window's radius and every
/// heading within its angle by a sub-window's angle.
fn a_pose_inside_the_search_is_accepted(
    room: &Room,
    map: &RoomMap,
    initial: PlanarPose,
    search: (f64, f64),
    truth: PlanarPose,
) -> bool {
    const SUB_RADIUS: f64 = 0.1;
    const SUB_ANGLE: f64 = 0.1;
    let (radius, angle) = search;
    // Squares of side sqrt(2) x SUB_RADIUS, each inside the disc of a sub-window about its
    // center, tile the search's disc; headings SUB_ANGLE either side of each center.
    let spacing = SUB_RADIUS * std::f64::consts::SQRT_2;
    let positions = (radius / spacing).ceil() as i32;
    let headings = (angle / SUB_ANGLE).ceil() as i32;
    let centers = (-positions..=positions).flat_map(|i| {
        (-positions..=positions).flat_map(move |j| {
            (-headings..=headings).map(move |k| {
                compose(
                    planar(f64::from(i) * spacing, f64::from(j) * spacing, 0.0),
                    planar(0.0, 0.0, f64::from(k) * 2.0 * SUB_ANGLE),
                )
            })
        })
    });
    centers
        .map(|offset| {
            planar(
                initial.x() + offset.x(),
                initial.y() + offset.y(),
                initial.yaw() + offset.yaw(),
            )
        })
        .filter(|center| {
            position_error(*center, initial) <= radius + SUB_RADIUS
                && heading_error(*center, initial) <= angle + SUB_ANGLE
        })
        .any(|center| {
            start(room, map, center, (SUB_RADIUS, SUB_ANGLE), truth)
                .is_ok_and(|(_, matched)| inside_the_search(matched.pose, initial, search))
        })
}

/// The least share of the scan that a pose the start takes explains: two fifths of its
/// measured rays, below the 0.45 of the least of the poses taken in a sweep of 456 starts
/// in the drawn rooms, the pinned L-shaped room and a rectangle with a box.
const EXPLAINED_SHARE: f64 = 0.4;

/// The distance from `point` to the wall from `a` to `b` (m).
fn distance_to_wall(point: [f64; 2], [a, b]: [[f64; 2]; 2]) -> f64 {
    let edge = [b[0] - a[0], b[1] - a[1]];
    let offset = [point[0] - a[0], point[1] - a[1]];
    let along = ((offset[0] * edge[0] + offset[1] * edge[1]) / (edge[0].powi(2) + edge[1].powi(2)))
        .clamp(0.0, 1.0);
    (offset[0] - along * edge[0]).hypot(offset[1] - along * edge[1])
}

/// The share of the measured rays of the base at `truth` that, cast from `pose` at the
/// ranges they measured, end within one cell of the map of a wall of `room`: how much of
/// the scan `pose` explains, read on the room's walls.
fn share_of_the_scan_explained(room: &Room, truth: PlanarPose, pose: PlanarPose) -> f64 {
    let cell = slam_toolbox_localization().resolution;
    let measured: Vec<(f64, f64)> = (0..SCAN_BEAMS)
        .map(|beam| -PI + beam as f64 * TAU / SCAN_BEAMS as f64)
        .filter_map(|bearing| {
            let range = room.range([truth.x(), truth.y()], truth.yaw() + bearing);
            (range != NO_RETURN_MARK_M).then_some((bearing, f64::from(range)))
        })
        .collect();
    let explained = measured
        .iter()
        .filter(|&&(bearing, range)| {
            let angle = pose.yaw() + bearing;
            let end = [
                pose.x() + range * angle.cos(),
                pose.y() + range * angle.sin(),
            ];
            room.walls
                .iter()
                .any(|&wall| distance_to_wall(end, wall) <= cell)
        })
        .count();
    explained as f64 / measured.len() as f64
}

// The true pose lies past the search by the matcher's reach, so a pose the start takes
// inside the search is a wrong one. The start gives no_match unless such a pose fits the
// scan as the matching's limits accept, which an L-shaped room can hold; a match it gives
// lies inside the search, the base localized there, and explains much of the scan.
#[hegel::test(test_cases = 10)]
fn a_start_whose_search_leaves_out_the_true_pose_matches_only_inside_its_search(tc: TestCase) {
    let room = asymmetric_room(&tc);
    let drive = loop_drive(&tc, &room);
    let map = room_map_of(&room, &drive, &drive, sync_parameters());
    let truth = true_pose(&tc, &drive);
    let search_radius: f64 = tc.draw(gs::floats().min_value(0.2).max_value(0.6));
    let search_angle: f64 = tc.draw(gs::floats().min_value(0.1).max_value(1.0));
    let reach = slam_toolbox_localization().matcher_reach();
    let outside_by_position: bool = tc.draw(gs::booleans());
    let direction: f64 = tc.draw(gs::floats().min_value(-3.1).max_value(3.1));
    let (distance, turn) = if outside_by_position {
        (search_radius + reach.position_m, 0.0)
    } else {
        (0.0, search_angle + reach.yaw_rad)
    };
    let initial = planar(
        truth.x() + distance * direction.cos(),
        truth.y() + distance * direction.sin(),
        truth.yaw() + turn,
    );
    let search = (search_radius, search_angle);
    match start(&room, &map, initial, search, truth) {
        Err(InitialPoseFailure::NoMatch { .. }) => {}
        Err(failure) => panic!("{failure:?}"),
        Ok((_, matched)) => {
            assert!(
                matched.localized && inside_the_search(matched.pose, initial, search),
                "{matched:?} from {initial:?}"
            );
            assert!(
                a_pose_inside_the_search_is_accepted(&room, &map, initial, search, truth),
                "{truth:?} from {initial:?} matched {matched:?}, which no smaller search accepts"
            );
            let explained = share_of_the_scan_explained(&room, truth, matched.pose);
            assert!(
                explained >= EXPLAINED_SHARE,
                "{truth:?} from {initial:?} matched {matched:?}, explaining {explained} of the scan"
            );
        }
    }
}

// An L-shaped room, the start a quarter turn off the truth with a search that holds no
// pose within the matcher's reach of it: no pose inside the search fits the scan, and the
// start gives no_match.
#[test]
fn a_start_a_quarter_turn_off_in_an_l_shaped_room_gives_no_match() {
    let room = Room::l_shaped(3.0, 2.0, 1);
    let drive = circle_drive(0.5);
    let map = room_map_of(&room, &drive, &drive, sync_parameters());
    let truth = planar(0.6875, 0.0, FRAC_PI_2);
    let initial = planar(0.6875, 0.0, PI);
    match start(&room, &map, initial, (0.3, 0.3), truth) {
        Err(InitialPoseFailure::NoMatch { .. }) => {}
        Err(failure) => panic!("{failure:?}"),
        Ok((_, matched)) => panic!("matched {matched:?}"),
    }
}

// An L-shaped room where a pose a quarter turn and 0.44 m off the truth, inside the start's
// search, fits much of the scan: the start takes it, the base localized there, as karto's
// matcher takes such a match.
#[test]
fn a_wrong_pose_inside_the_search_that_fits_much_of_the_scan_is_taken() {
    let room = Room::l_shaped(3.0, 2.0, 1);
    let drive = circle_drive(0.5);
    let map = room_map_of(&room, &drive, &drive, sync_parameters());
    let truth = planar(0.6875, 0.0, FRAC_PI_2);
    let initial = planar(0.6875, 0.0, FRAC_PI_2 + 1.4537);
    let (_, matched) = start(&room, &map, initial, (0.5, 1.0), truth).expect("a match");
    assert!(
        matched.localized
            && position_error(matched.pose, truth) > 0.4
            && heading_error(matched.pose, truth) > 1.5
            && share_of_the_scan_explained(&room, truth, matched.pose) >= EXPLAINED_SHARE,
        "{matched:?}"
    );
}

#[hegel::test(test_cases = 10)]
fn a_search_angle_of_pi_or_more_matches_from_any_heading(tc: TestCase) {
    let room = asymmetric_room(&tc);
    let drive = loop_drive(&tc, &room);
    let map = room_map_of(&room, &drive, &drive, sync_parameters());
    let truth = true_pose(&tc, &drive);
    let search_angle: f64 = tc.draw(gs::floats().min_value(std::f64::consts::PI).max_value(7.0));
    let heading: f64 = tc.draw(gs::floats().min_value(-10.0).max_value(10.0));
    let initial = planar(truth.x() + 0.1, truth.y() - 0.1, heading);
    let (_, matched) = start(&room, &map, initial, (0.3, search_angle), truth)
        .unwrap_or_else(|failure| panic!("{truth:?} from {initial:?}: {failure:?}"));
    assert!(
        within_one_step(matched.pose, truth),
        "{truth:?} from {initial:?} matched at {:?}",
        matched.pose
    );
}

#[hegel::test(test_cases = 5)]
fn a_base_driven_again_through_a_mapped_room_stays_localized_near_its_truth(tc: TestCase) {
    let room = room(&tc);
    let drive = loop_drive(&tc, &room);
    let map = room_map_of(
        &room,
        &drive,
        &drifting_odometry(&tc, &drive),
        sync_parameters(),
    );
    // The second drive's odometry starts in a frame of its own.
    let frame = planar(
        tc.draw(gs::floats().min_value(-5.0).max_value(5.0)),
        tc.draw(gs::floats().min_value(-5.0).max_value(5.0)),
        tc.draw(gs::floats().min_value(-3.0).max_value(3.0)),
    );
    let odometry: Vec<PlanarPose> = drifting_odometry(&tc, &drive)
        .into_iter()
        .map(|pose| compose(frame, pose))
        .collect();
    let initial = InitialPose::parse(drive[0], 0.3, 0.3).expect("valid");
    let (mut localization, _) = Localization::from_initial_pose(
        &map,
        localization_parameters(),
        &initial,
        odometry[0],
        &placed(0, odometry[0], &room.scan(drive[0])),
    )
    .expect("the first scan matches at the start");
    for (index, (truth, odometry)) in drive.iter().zip(&odometry).enumerate().skip(1) {
        let Some(localized) = localization
            .add(&placed(
                index as i64 * SCAN_PERIOD_NS,
                *odometry,
                &room.scan(*truth),
            ))
            .expect("a scan")
        else {
            continue;
        };
        let error = position_error(localized.pose, *truth);
        assert!(
            error <= LOCALIZED_POSITION && localized.localized,
            "scan {index} localized {error} m from the truth: {localized:?}"
        );
    }
}

/// The first update of the estimate after a start, a turn in place of pi and a drive ahead,
/// with the drawn lidar blocked within `blocked_ahead_rad` of ahead, and the base's true
/// pose then. The map's scans are blocked alike, and the start faces as the map's scan
/// nearest it does, so after the turn the scans see what the start's scans did not.
fn first_update_after_a_turn(blocked_ahead_rad: f64) -> (PlanarPose, MapPose) {
    // A drive of 0.7 m in steps of 0.05 m, past the gate's 0.447 m.
    const STEP_M: f64 = 0.05;
    const STEPS: i64 = 14;
    let room = Room::new(3.0, 2.0, 0.25, 0);
    let drive = circle_drive(1.2);
    let scan_at = |pose| room.scan_blocked_ahead(pose, blocked_ahead_rad);
    let map = finished(map_of_scans(&drive, &drive, scan_at, sync_parameters()));
    // The drive's first scan stands at (1.2, 0), facing +y.
    let start = planar(1.2, 0.05, FRAC_PI_2);
    let initial = InitialPose::parse(start, 0.3, 0.3).expect("valid");
    let (mut localization, _) = Localization::from_initial_pose(
        &map,
        localization_parameters(),
        &initial,
        start,
        &placed(0, start, &scan_at(start)),
    )
    .expect("the start matches");
    let turned = compose(start, planar(0.0, 0.0, PI));
    (1..=STEPS)
        .find_map(|step| {
            let truth = compose(turned, planar(step as f64 * STEP_M, 0.0, 0.0));
            localization
                .add(&placed(step * SCAN_PERIOD_NS, truth, &scan_at(truth)))
                .expect("a scan")
                .map(|update| (truth, update))
        })
        .expect("the drive updates the estimate")
}

// Blocked within 1 rad of ahead, as the botshare base's body blocks its lidar's rays ahead,
// the first scan after the turn matches the start's scans weakly while karto places it
// within a few millimeters: the deviations against the map hold it localized.
#[test]
fn after_a_start_a_turn_and_a_drive_the_base_stays_localized_while_its_lidar_is_blocked_ahead() {
    let (truth, update) = first_update_after_a_turn(1.0);
    assert!(
        update.localized && position_error(update.pose, truth) <= LOCALIZED_POSITION,
        "{update:?} at {truth:?}"
    );
}

// Blocked within 1.2 rad, the weak match drags karto's pose along the drive, past
// LOCALIZED_POSITION from the truth: the deviations, taken about that pose, count the
// offset at which the map places the scan, and the base is not localized.
#[test]
fn a_pose_the_weak_match_drags_off_the_map_is_not_localized() {
    let (truth, update) = first_update_after_a_turn(1.2);
    assert!(
        position_error(update.pose, truth) > LOCALIZED_POSITION && !update.localized,
        "{update:?} at {truth:?}"
    );
}

#[hegel::test(test_cases = 5)]
fn after_mapping_the_pose_goes_on_from_the_mappings_estimate_within_one_cell(tc: TestCase) {
    let room = room(&tc);
    let drive = loop_drive(&tc, &room);
    let odometry = drifting_odometry(&tc, &drive);
    let (_, mut localization) = map_of(&room, &drive, &odometry, sync_parameters())
        .finish(MAPPING_START_UNIX_NS, localization_parameters())
        .expect("valid parameters")
        .expect("the drive maps the room");
    // The base drives the loop again from where mapping left it, its odometry going on.
    let (last_truth, last_odometry) = (drive[drive.len() - 1], odometry[odometry.len() - 1]);
    let again = drifting_odometry(&tc, &drive);
    let resolution = sync_parameters().resolution;
    for (index, (step_truth, step_odometry)) in drive.iter().zip(&again).enumerate() {
        let truth = compose(last_truth, relative(drive[0], *step_truth));
        let odometry = compose(last_odometry, relative(again[0], *step_odometry));
        let stamp_ns = (drive.len() + index) as i64 * SCAN_PERIOD_NS;
        let Some(localized) = localization
            .add(&placed(stamp_ns, odometry, &room.scan(truth)))
            .expect("a scan")
        else {
            continue;
        };
        let error = position_error(localized.pose, truth);
        assert!(
            error <= resolution && localized.localized,
            "scan {index} after mapping localized {error} m from the truth: {localized:?}"
        );
    }
}

/// A scan that sees nothing: every bearing with no return.
fn blind(scan: &LaserScan) -> LaserScan {
    LaserScan::parse(
        scan.min_angle_rad(),
        scan.angle_increment_rad(),
        0.0,
        scan.min_range_m(),
        scan.max_range_m(),
        &vec![NO_RETURN_MARK_M; scan.ray_count()],
    )
    .expect("a scan of no returns")
}

#[test]
fn scans_that_match_nothing_leave_the_pose_not_localized_until_scans_match_again() {
    let room = Room::new(4.0, 3.0, 0.25, 2);
    let drive = circle_drive(1.2);
    let map = room_map_of(&room, &drive, &drive, sync_parameters());
    let initial = InitialPose::parse(drive[0], 0.3, 0.3).expect("valid");
    let (mut localization, _) = Localization::from_initial_pose(
        &map,
        localization_parameters(),
        &initial,
        drive[0],
        &placed(0, drive[0], &room.scan(drive[0])),
    )
    .expect("the first scan matches at the start");
    let mut answers = Vec::new();
    for (index, truth) in drive.iter().enumerate().skip(1) {
        // The scans of the second third of the drive see nothing.
        let seen = room.scan(*truth);
        let blinded = index > drive.len() / 3 && index <= 2 * drive.len() / 3;
        let scan = if blinded { blind(&seen) } else { seen };
        if let Some(localized) = localization
            .add(&placed(index as i64 * SCAN_PERIOD_NS, *truth, &scan))
            .expect("a scan")
        {
            answers.push((blinded, localized));
        }
    }
    assert!(
        answers.iter().any(|(blinded, _)| *blinded),
        "the blinded third adds scans"
    );
    let first_blinded = answers
        .iter()
        .position(|(blinded, _)| *blinded)
        .expect("a blinded answer");
    assert!(
        answers[..first_blinded]
            .iter()
            .all(|(_, localized)| localized.localized),
        "{answers:?}"
    );
    assert!(
        answers
            .iter()
            .filter(|(blinded, _)| *blinded)
            .all(|(_, localized)| !localized.localized),
        "{answers:?}"
    );
    let (blinded, last) = answers.last().expect("an answer");
    assert!(!blinded && last.localized, "{answers:?}");
}
