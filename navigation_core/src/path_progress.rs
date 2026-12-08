//! The distance left along a navigation's path, as Nav2 1.5.2's navigators
//! give it in their feedback (nav2_bt_navigator
//! src/navigators/navigate_through_poses.cpp:157-176, which
//! navigate_to_pose.cpp:138-157 repeats): the segment of the path nearest the
//! base, searched forward from the one found before within a window along the
//! path, and the path's length from that segment's first pose. The search
//! starts over at the path's first segment when the path changes its count of
//! poses or its last position (nav2_util src/path_utils.cpp:233-250).

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::planar_pose::PlanarPose;

use crate::path_geometry::{
    calculate_path_length, distance_to_path_segment, first_after_integrated_distance,
};

/// What the feedback keeps of the path its search started over on
/// (`previous_path_`): its count of poses and its last pose's position.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SearchedPath {
    len: usize,
    end: [f64; 2],
}

impl SearchedPath {
    /// What the feedback keeps of `path`; none for a path of no pose.
    fn of(path: &[PlanarPose]) -> Option<Self> {
        let last = path.last()?;
        Some(Self {
            len: path.len(),
            end: [last.x(), last.y()],
        })
    }

    /// Whether `new` starts the search over: `isPathUpdated`, another count
    /// of poses with the same last position (path_utils.cpp:233-241), or
    /// `isGoalUpdated`, another last position (:243-250).
    fn is_replaced_by(self, new: Self) -> bool {
        let path_updated = new.len != self.len && new.end == self.end;
        let goal_updated = new.end != self.end;
        path_updated || goal_updated
    }
}

/// The feedback's distance along the path of one navigation: the navigator's
/// search window, the path its search started over on, and the index of the
/// segment found nearest the base (`start_index_`).
#[derive(Debug, Clone, PartialEq)]
pub struct PathProgress {
    search_window_m: NonNegativeFinite,
    searched: Option<SearchedPath>,
    start_index: usize,
}

impl PathProgress {
    /// The feedback of a navigation as it starts, which has seen no path
    /// (`initializeGoalPoses`, navigate_through_poses.cpp:286), its search
    /// reaching `search_window_m` along the path (`search_window`, :49).
    pub fn new(search_window_m: NonNegativeFinite) -> Self {
        Self {
            search_window_m,
            searched: None,
            start_index: 0,
        }
    }

    /// The distance left (m) along `path` for a base at `base`, both in the
    /// navigation's frame (:157-176); none for a path of no pose (:160). The
    /// search starts over at the first segment when the feedback has seen no
    /// path or `path` starts it over ([`SearchedPath::is_replaced_by`],
    /// :162-168), and otherwise starts at the segment found before. The
    /// segment it finds nearest the base ([`closest_segment`]) is the next
    /// search's start, and the distance is the path's length from that
    /// segment's first pose (:174-176).
    pub fn distance_remaining(&mut self, path: &[PlanarPose], base: PlanarPose) -> Option<f64> {
        let seen = SearchedPath::of(path)?;
        if self
            .searched
            .is_none_or(|searched| searched.is_replaced_by(seen))
        {
            self.start_index = 0;
            self.searched = Some(seen);
        }
        self.start_index = closest_segment(
            path,
            [base.x(), base.y()],
            self.start_index,
            self.search_window_m.get(),
        );
        Some(calculate_path_length(path, self.start_index))
    }

    /// The index of the path's segment, by its first pose, that the newest
    /// distance was measured from (`start_index_`), 0 before one.
    pub fn start_index(&self) -> usize {
        self.start_index
    }
}

/// `distance_from_path`'s closest segment (path_utils.cpp:27-77) for
/// `point` on `path`, searched from `start_index`: of the segments that start
/// at the poses before the first past `search_window_m` along the path from
/// `start_index` ([`first_after_integrated_distance`]), the segments whose
/// distance along the path before them is at most the window (:56-59,
/// :71-73), the one nearest the point ([`distance_to_path_segment`]), the
/// first of equally near ones (:66-69), or `start_index` where none lies
/// nearer than the largest double (:34-35). A path of one pose has no
/// segment, and its search starts at 0, the index :41-46 give it.
fn closest_segment(
    path: &[PlanarPose],
    point: [f64; 2],
    start_index: usize,
    search_window_m: f64,
) -> usize {
    let window_end =
        start_index + first_after_integrated_distance(&path[start_index..], search_window_m);
    let searched = &path[start_index..(window_end + 1).min(path.len())];
    let (closest, _) = searched.windows(2).zip(start_index..).fold(
        (start_index, f64::MAX),
        |(closest, lowest), (segment, index)| {
            let distance = distance_to_path_segment(point, segment[0], segment[1]);
            if distance < lowest {
                (index, distance)
            } else {
                (closest, lowest)
            }
        },
    );
    closest
}
