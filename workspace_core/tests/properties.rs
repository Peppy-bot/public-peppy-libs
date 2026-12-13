//! Properties of the grid and of the judgement of a surface, on drawn grids and drawn
//! surfaces: a grid point and its row and lane name each other, a point behind, between
//! or beyond the grid points has no row and lane, and the grid lists rows times lanes
//! points; the workable area is the area of the workable grid points, each counted once
//! however many points stand on it; the largest workable rectangle has workable grid
//! points alone, as many as the fullest rectangle has; the nearest workable point is, of the
//! workable points within a micrometre of the nearest distance, the one nearest the robot
//! and then furthest to its right;
//! more workable points never shrink the workable area or the largest workable rectangle;
//! the bounds of the reached and of the seen points hold each such point and touch one on
//! every side; and fit judges a surface by the first of its steps that fails, the grid
//! points alone.

use hegel::TestCase;
use hegel::generators as gs;
use workspace_core::{
    Fit, Grid, GridPoint, Limits, Reach, Rectangle, TIE_TOLERANCE, View, fit,
    largest_workable_rectangle, nearest_workable, reach_bounds, view_bounds, workable_area,
};

/// The finest step drawn, in metres: its hundredth, the part of a step within which
/// `Grid::index_of` finds a grid point, is twice the half nanometre by which
/// `Grid::point` rounds.
const FINEST_STEP: f64 = 1e-7;

/// The coarsest step drawn, in metres: the depth of the standard grid, which a grid of
/// one step spans.
const COARSEST_STEP: f64 = Grid::STANDARD.x[1] - Grid::STANDARD.x[0];

/// The most whole steps drawn along one axis of a grid: few enough points for the
/// brute-force search of every rectangle.
const MOST_STEPS: usize = 5;

/// The most points drawn to stand on a grid point that already has one.
const MOST_EXTRA_POINTS: usize = 5;

/// The most points drawn off the grid.
const MOST_STRAY_POINTS: usize = 5;

/// How a robot fares with one point: whether an arm reaches it, and what its perception
/// camera makes of it.
type Verdict = (Reach, View);

/// The reach of a point an arm reaches.
fn reached() -> Reach {
    Reach::Reached {
        arm: "left_arm".into(),
    }
}

/// Every reach paired with every view, and none for a grid point the surface is not
/// under.
fn verdicts() -> Vec<Option<Verdict>> {
    let reaches = [reached(), Reach::Short { by: 0.1 }];
    let views = [
        View::NoCamera,
        View::Seen,
        View::OutsideField,
        View::OutOfDepth,
        View::HiddenBy("object a (object/cube)".into()),
    ];
    let pairs = reaches.iter().flat_map(|reach| {
        views
            .iter()
            .map(move |view| Some((reach.clone(), view.clone())))
    });
    std::iter::once(None).chain(pairs).collect()
}

/// One axis of a grid: its first value within `span`, its step, and its last value a
/// drawn number of whole steps and a drawn part of one further on.
#[hegel::composite]
fn axes(tc: &TestCase, span: [f64; 2]) -> ([f64; 2], f64) {
    let low: f64 = tc.draw(gs::floats().min_value(span[0]).max_value(span[1]));
    let step: f64 = tc.draw(gs::floats().min_value(FINEST_STEP).max_value(COARSEST_STEP));
    let whole: usize = tc.draw(gs::integers().min_value(0).max_value(MOST_STEPS));
    let part: f64 = tc.draw(gs::floats().min_value(0.0).max_value_exclusive(1.0));
    ([low, low + (whole as f64 + part) * step], step)
}

/// A grid whose first row and lane lie within the standard grid.
#[hegel::composite]
fn grids(tc: &TestCase) -> Grid {
    let (x, step_x) = tc.draw(axes(Grid::STANDARD.x));
    let (y, step_y) = tc.draw(axes(Grid::STANDARD.y));
    Grid {
        x,
        y,
        step_x,
        step_y,
    }
}

/// A drawn surface under a drawn grid.
#[derive(Clone, Debug)]
struct Surface {
    grid: Grid,
    /// The verdict of each grid point, row by row as `Grid::points` lists them; none
    /// where the surface is not under the point.
    cells: Vec<Option<Verdict>>,
    /// More points on grid points, `(row, lane, verdict)`: a grid point measured twice.
    extras: Vec<(usize, usize, Verdict)>,
    /// Points halfway between two rows, or beyond the last: off the grid.
    strays: Vec<GridPoint>,
}

impl Surface {
    fn verdict(&self, row: usize, lane: usize) -> Option<&Verdict> {
        self.cells[row * self.grid.lanes() + lane].as_ref()
    }

    /// Whether some point on the grid point at `row` and `lane` is workable.
    fn is_workable(&self, row: usize, lane: usize) -> bool {
        let is_workable = |(reach, view): &Verdict| workspace_core::workable(reach, view);
        self.verdict(row, lane).is_some_and(is_workable)
            || self
                .extras
                .iter()
                .any(|(r, l, verdict)| (*r, *l) == (row, lane) && is_workable(verdict))
    }

    /// How many grid points are workable.
    fn workable_count(&self) -> usize {
        let lanes = self.grid.lanes();
        (0..self.cells.len())
            .filter(|index| self.is_workable(index / lanes, index % lanes))
            .count()
    }

    /// The measured points on the grid: one for each grid point under the surface, then
    /// the extra ones.
    fn on_grid(&self) -> Vec<GridPoint> {
        let under_surface =
            self.grid
                .points()
                .into_iter()
                .zip(&self.cells)
                .filter_map(|((x, y), verdict)| {
                    let (reach, view) = verdict.clone()?;
                    Some(GridPoint { x, y, reach, view })
                });
        let extras = self.extras.iter().map(|(row, lane, (reach, view))| {
            let (x, y) = self.grid.point(*row, *lane);
            GridPoint {
                x,
                y,
                reach: reach.clone(),
                view: view.clone(),
            }
        });
        under_surface.chain(extras).collect()
    }

    /// Every measured point: on the grid, then the strays.
    fn points(&self) -> Vec<GridPoint> {
        self.on_grid()
            .into_iter()
            .chain(self.strays.iter().cloned())
            .collect()
    }

    /// This surface with each grid point `promoted` marks workable.
    fn with_workable(&self, promoted: &[bool]) -> Self {
        let cells = self
            .cells
            .iter()
            .zip(promoted)
            .map(|(verdict, &promote)| {
                if promote {
                    Some((reached(), View::Seen))
                } else {
                    verdict.clone()
                }
            })
            .collect();
        Self {
            cells,
            ..self.clone()
        }
    }
}

#[hegel::composite]
fn surfaces(tc: &TestCase) -> Surface {
    let grid = tc.draw(grids());
    let verdicts = verdicts();
    let cells = tc.draw(
        gs::vecs(gs::sampled_from(verdicts.as_slice()))
            .min_size(grid.rows() * grid.lanes())
            .max_size(grid.rows() * grid.lanes()),
    );
    let pairs: Vec<Verdict> = verdicts.into_iter().flatten().collect();
    let grid_point = || -> (usize, usize) {
        let row = tc.draw(gs::integers().min_value(0).max_value(grid.rows() - 1));
        let lane = tc.draw(gs::integers().min_value(0).max_value(grid.lanes() - 1));
        (row, lane)
    };
    let extra_count: usize = tc.draw(gs::integers().min_value(0).max_value(MOST_EXTRA_POINTS));
    let extras = (0..extra_count)
        .map(|_| {
            let (row, lane) = grid_point();
            (row, lane, tc.draw(gs::sampled_from(pairs.as_slice())))
        })
        .collect();
    let stray_count: usize = tc.draw(gs::integers().min_value(0).max_value(MOST_STRAY_POINTS));
    let strays = (0..stray_count)
        .map(|_| {
            let (row, lane) = grid_point();
            let (reach, view) = tc.draw(gs::sampled_from(pairs.as_slice()));
            GridPoint {
                x: grid.x[0] + (row as f64 + 0.5) * grid.step_x,
                y: grid.point(row, lane).1,
                reach,
                view,
            }
        })
        .collect();
    Surface {
        grid,
        cells,
        extras,
        strays,
    }
}

/// A target around `grid`: within its extent widened by that extent and a step on each
/// side.
#[hegel::composite]
fn targets(tc: &TestCase, grid: Grid) -> [f64; 2] {
    let around = |[low, high]: [f64; 2], step: f64| {
        let margin = high - low + step;
        gs::floats()
            .min_value(low - margin)
            .max_value(high + margin)
    };
    [
        tc.draw(around(grid.x, grid.step_x)),
        tc.draw(around(grid.y, grid.step_y)),
    ]
}

/// The first and last row and the first and last lane of `rectangle`, whose corners
/// lie on points of `grid`.
fn span_of(grid: &Grid, rectangle: &Rectangle) -> ([usize; 2], [usize; 2]) {
    let corner = |x, y| grid.index_of(x, y).expect("a corner on a grid point");
    let (first_row, first_lane) = corner(rectangle.x[0], rectangle.y[0]);
    let (last_row, last_lane) = corner(rectangle.x[1], rectangle.y[1]);
    ([first_row, last_row], [first_lane, last_lane])
}

fn point_count([first_row, last_row]: [usize; 2], [first_lane, last_lane]: [usize; 2]) -> usize {
    (last_row - first_row + 1) * (last_lane - first_lane + 1)
}

/// Whether every grid point from row `rows[0]` to `rows[1]` and lane `lanes[0]` to
/// `lanes[1]` is workable.
fn is_full(surface: &Surface, rows: [usize; 2], lanes: [usize; 2]) -> bool {
    (rows[0]..=rows[1]).all(|row| (lanes[0]..=lanes[1]).all(|lane| surface.is_workable(row, lane)))
}

/// The most grid points of a rectangle of workable grid points, by a search of every
/// rectangle; zero when no grid point is workable.
fn most_points_of_a_full_rectangle(surface: &Surface) -> usize {
    let (rows, lanes) = (surface.grid.rows(), surface.grid.lanes());
    (0..rows)
        .flat_map(|first| (first..rows).map(move |last| [first, last]))
        .flat_map(|row_span| {
            (0..lanes)
                .flat_map(move |first| (first..lanes).map(move |last| [first, last]))
                .map(move |lane_span| (row_span, lane_span))
        })
        .filter(|&(row_span, lane_span)| is_full(surface, row_span, lane_span))
        .map(|(row_span, lane_span)| point_count(row_span, lane_span))
        .max()
        .unwrap_or(0)
}

/// The workable area `workable_area` gives of every point of `surface`, in square
/// metres.
fn workable_area_of(surface: &Surface) -> f64 {
    workable_area(&surface.points(), &surface.grid)
}

/// How many grid points the largest workable rectangle of `surface` has; zero when it
/// has none.
fn largest_rectangle_points(surface: &Surface) -> usize {
    largest_workable_rectangle(&surface.points(), &surface.grid)
        .map(|rectangle| {
            let (rows, lanes) = span_of(&surface.grid, &rectangle);
            point_count(rows, lanes)
        })
        .unwrap_or(0)
}

#[hegel::test]
fn a_grid_point_and_its_row_and_lane_name_each_other(tc: TestCase) {
    let grid = tc.draw(grids());
    let (rows, lanes) = (grid.rows(), grid.lanes());
    let points = grid.points();
    assert_eq!(points.len(), rows * lanes);
    for row in 0..rows {
        for lane in 0..lanes {
            let (x, y) = grid.point(row, lane);
            assert_eq!(points[row * lanes + lane], (x, y));
            assert_eq!(grid.index_of(x, y), Some((row, lane)), "{grid:?}");
        }
    }
}

#[hegel::test]
fn a_point_behind_between_or_beyond_the_grid_points_has_no_row_and_lane(tc: TestCase) {
    let grid = tc.draw(grids());
    let row: usize = tc.draw(gs::integers().min_value(0).max_value(grid.rows() - 1));
    let lane: usize = tc.draw(gs::integers().min_value(0).max_value(grid.lanes() - 1));
    let (x, y) = grid.point(row, lane);
    let (last_x, last_y) = grid.point(grid.rows() - 1, grid.lanes() - 1);
    let off_grid = [
        (grid.x[0] - grid.step_x, y),
        (x, grid.y[0] - grid.step_y),
        (x + grid.step_x / 2.0, y),
        (x, y + grid.step_y / 2.0),
        (last_x + grid.step_x, y),
        (x, last_y + grid.step_y),
    ];
    for (x, y) in off_grid {
        assert_eq!(grid.index_of(x, y), None, "({x}, {y}) on {grid:?}");
    }
}

#[hegel::test]
fn the_workable_area_is_that_of_the_workable_grid_points(tc: TestCase) {
    let surface = tc.draw(surfaces());
    let grid = surface.grid;
    assert_eq!(
        workable_area_of(&surface),
        surface.workable_count() as f64 * grid.cell_area()
    );
}

#[hegel::test]
fn the_largest_workable_rectangle_is_full_and_as_large_as_any(tc: TestCase) {
    let surface = tc.draw(surfaces());
    let most = most_points_of_a_full_rectangle(&surface);
    let Some(rectangle) = largest_workable_rectangle(&surface.points(), &surface.grid) else {
        assert_eq!(surface.workable_count(), 0, "no rectangle on {surface:?}");
        return;
    };
    let (rows, lanes) = span_of(&surface.grid, &rectangle);
    assert!(
        is_full(&surface, rows, lanes),
        "{rectangle:?} on {surface:?}"
    );
    assert_eq!(
        point_count(rows, lanes),
        most,
        "{rectangle:?} on {surface:?}"
    );
}

#[hegel::test]
fn the_nearest_workable_point_is_workable_and_no_workable_point_is_nearer(tc: TestCase) {
    let surface = tc.draw(surfaces());
    let target = tc.draw(targets(surface.grid));
    let points = surface.points();
    let distance = |[x, y]: [f64; 2]| (x - target[0]).hypot(y - target[1]);
    let workable: Vec<[f64; 2]> = points
        .iter()
        .filter(|point| point.workable())
        .map(|point| [point.x, point.y])
        .collect();
    let Some(nearest) = nearest_workable(&points, target) else {
        assert!(workable.is_empty(), "no nearest of {workable:?}");
        return;
    };
    assert!(workable.contains(&nearest), "{nearest:?} of {workable:?}");
    let least = workable
        .iter()
        .map(|&point| distance(point))
        .fold(f64::INFINITY, f64::min);
    assert!(
        distance(nearest) - least <= TIE_TOLERANCE,
        "{nearest:?} at {} of {least}",
        distance(nearest)
    );
    let tied_and_ahead = workable.iter().any(|&point| {
        distance(point) - least <= TIE_TOLERANCE && (point[0], point[1]) < (nearest[0], nearest[1])
    });
    assert!(!tied_and_ahead, "{nearest:?} of {workable:?}");
}

#[hegel::test]
fn more_workable_points_never_shrink_the_workable_area_or_the_largest_rectangle(tc: TestCase) {
    let surface = tc.draw(surfaces());
    let promoted: Vec<bool> = tc.draw(
        gs::vecs(gs::booleans())
            .min_size(surface.cells.len())
            .max_size(surface.cells.len()),
    );
    let more = surface.with_workable(&promoted);
    assert!(workable_area_of(&more) >= workable_area_of(&surface));
    assert!(largest_rectangle_points(&more) >= largest_rectangle_points(&surface));
}

/// `bounds` holds every point of `points` that `counts` keeps, and each of its sides
/// passes through one of them; it is none when `counts` keeps none.
fn assert_tight_bounds(
    bounds: Option<Rectangle>,
    points: &[GridPoint],
    counts: impl Fn(&GridPoint) -> bool,
) {
    let kept: Vec<&GridPoint> = points.iter().filter(|point| counts(point)).collect();
    let Some(Rectangle { x, y }) = bounds else {
        assert!(kept.is_empty(), "no bounds of {kept:?}");
        return;
    };
    let holds =
        |point: &&GridPoint| (x[0]..=x[1]).contains(&point.x) && (y[0]..=y[1]).contains(&point.y);
    assert!(kept.iter().all(holds), "{x:?} {y:?} of {kept:?}");
    for side in x {
        assert!(
            kept.iter().any(|point| point.x == side),
            "{side} of {kept:?}"
        );
    }
    for side in y {
        assert!(
            kept.iter().any(|point| point.y == side),
            "{side} of {kept:?}"
        );
    }
}

#[hegel::test]
fn the_reach_and_view_bounds_hold_the_reached_and_seen_points_and_touch_them(tc: TestCase) {
    let points = tc.draw(surfaces()).points();
    assert_tight_bounds(reach_bounds(&points), &points, |point| {
        point.reach.reached()
    });
    assert_tight_bounds(view_bounds(&points), &points, |point| point.view.seen());
}

#[hegel::test]
fn fit_judges_the_grid_points_by_the_first_step_that_fails(tc: TestCase) {
    let surface = tc.draw(surfaces());
    let grid = surface.grid;
    let least_points: usize = tc.draw(
        gs::integers()
            .min_value(0)
            .max_value(grid.rows() * grid.lanes()),
    );
    let limits = Limits {
        grid,
        min_workable_area: least_points as f64 * grid.cell_area(),
        ..Limits::STANDARD
    };
    let on_grid = surface.on_grid();
    let area = workable_area(&on_grid, &grid);
    let expected = if on_grid.is_empty() {
        Fit::NotMeasured
    } else if !on_grid.iter().any(|point| point.reach.reached()) {
        Fit::NotReachable
    } else if surface.workable_count() == 0 {
        Fit::NotVisible {
            reach: reach_bounds(&on_grid).expect("a reached point"),
            view: view_bounds(&on_grid),
        }
    } else if surface.workable_count() < least_points {
        Fit::TooLittleRoom {
            area,
            min: limits.min_workable_area,
        }
    } else {
        Fit::Workable {
            area,
            rectangle: largest_workable_rectangle(&on_grid, &grid).expect("a workable point"),
        }
    };
    assert_eq!(fit(&surface.points(), &limits), expected, "{surface:?}");
}
