//! The last turn of a path with a requested goal heading.

use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;

use super::{CostGrid, PaddedFootprint, PlanError, SearchParams, in_collision};
use crate::grid::MAX_AXIS_CELLS;

fn toward(a: PlanarPose, b: PlanarPose) -> f64 {
    (b.y() - a.y()).atan2(b.x() - a.x())
}

fn turned(pose: PlanarPose, yaw: f64) -> PlanarPose {
    PlanarPose::new(pose.x(), pose.y(), yaw).expect("a finite heading")
}

// A straight or a turn, up to its end, sampled every half cell or closer.
fn samples(
    from: PlanarPose,
    to: PlanarPose,
    radius: f64,
    cell: f64,
) -> impl Iterator<Item = PlanarPose> {
    let angle = from.yaw_to(to);
    let travel = from.distance_to(to) + radius * angle.abs();
    let steps = (2.0 * travel / cell).ceil() as u32;
    (0..steps).map(move |i| {
        let t = f64::from(i) / f64::from(steps);
        PlanarPose::new(
            from.x() + t * (to.x() - from.x()),
            from.y() + t * (to.y() - from.y()),
            from.yaw() + t * angle,
        )
        .expect("a sample of a grid segment or a turn")
    })
}

/// Whether the turn onto the requested goal heading encounters an obstacle.
/// The approach direction comes from the path over one footprint radius.
/// The caller checks the goal pose itself. A path shorter than the radius
/// or a turn larger than a grid axis supplies no approach to check.
pub fn goal_turn_blocked(
    path: &[PlanarPose],
    footprint: &PaddedFootprint,
    cell: PositiveFinite,
    blocked: impl Fn(PlanarPose) -> bool,
) -> bool {
    let Some(&goal) = path.last() else {
        return false;
    };
    let radius = footprint.circumscribed_radius_m();
    if radius / cell.get() > f64::from(MAX_AXIS_CELLS) {
        return false;
    }
    let Some(&near) = path.iter().rev().find(|p| p.distance_to(goal) >= radius) else {
        return false;
    };
    let arrival = turned(goal, toward(near, goal));
    samples(arrival, goal, radius, cell.get()).any(blocked)
}

pub(super) fn align(
    path: &mut Vec<PlanarPose>,
    start: PlanarPose,
    grid: &CostGrid,
    footprint: &PaddedFootprint,
    search: &SearchParams,
    cancelled: &impl Fn() -> bool,
) -> Result<(), PlanError> {
    let geometry = grid.geometry();
    let cell = geometry.resolution_m();
    let radius = footprint.circumscribed_radius_m();
    let goal = *path.last().expect("a path holds a pose");
    // A rolling grid can end under the turning circle before it reaches
    // the goal. Wait until the grid covers the whole turn.
    if start.distance_to(goal) < radius
        || [-radius, radius].into_iter().any(|reach| {
            geometry
                .cell_of([goal.x() + reach, goal.y() + reach])
                .is_none()
        })
    {
        return Ok(());
    }
    let cost = |p: PlanarPose| geometry.cell_of([p.x(), p.y()]).map(|c| grid.cost(c));
    let blocked = |p: PlanarPose| {
        cost(p).is_none_or(|c| in_collision(c, search.allow_unknown))
            || footprint.collides_at(grid, p)
    };
    let resolution = PositiveFinite::parse(cell).expect("a grid's resolution");
    if blocked(goal) || !goal_turn_blocked(path, footprint, resolution, blocked) {
        return Ok(());
    }

    // Leave one cell between the padded front and the goal while turning.
    let front = footprint
        .points()
        .iter()
        .map(|point| point[0])
        .fold(0.0, f64::max);
    let back = (front / cell).ceil() * cell + cell;
    let join = path
        .iter()
        .rposition(|p| {
            p.distance_to(goal) >= 2.0 * radius || goal.apply_inverse([p.x(), p.y()])[0] <= -back
        })
        .unwrap_or(0);
    let from = path[join];
    let before = if join > 0 {
        toward(path[join - 1], from)
    } else {
        start.yaw()
    };
    let worst = path[join..]
        .iter()
        .copied()
        .filter_map(cost)
        .max()
        .expect("the goal lies on the grid");
    let mut remaining = search.max_iterations.get();
    // Search across one footprint radius either side of the arrival line.
    let offsets = (2.0 * radius / cell).ceil() as i64;
    'candidate: for i in std::iter::once(0).chain((1..=offsets).flat_map(|i| [i, -i])) {
        let [x, y] = goal.apply([-back, cell * 0.5 * i as f64]);
        let via = PlanarPose::new(x, y, goal.yaw()).expect("a grid offset");
        let entry = toward(from, via);
        let exit = toward(via, goal);
        let poses = [
            turned(from, before),
            turned(from, entry),
            turned(via, entry),
            turned(via, exit),
            turned(goal, exit),
            goal,
        ];
        for pair in poses.windows(2) {
            for p in samples(pair[0], pair[1], radius, cell) {
                if remaining == 0 {
                    return Ok(());
                }
                remaining -= 1;
                if cancelled() {
                    return Err(PlanError::Cancelled);
                }
                if blocked(p) || cost(p).is_none_or(|c| c > worst) {
                    continue 'candidate;
                }
            }
        }
        path.truncate(join);
        // Store one pose per cell on each straight. The turn samples check clearance.
        for i in [1, 3] {
            path.extend(samples(poses[i], poses[i + 1], radius, cell).step_by(2));
        }
        path.push(goal);
        break;
    }
    Ok(())
}
