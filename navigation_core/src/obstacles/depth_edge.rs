//! A forward depth camera can lose a low obstacle below its image or inside its
//! near limit. Keep measured obstacles there and notice a loss of visible floor.
use super::LiveObstacles;
use camera_core::encoding::DepthFrame;
use camera_core::pinhole::{DepthModel, PixelRays};
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use frame_tree::{FrameName, Transform};
use occupancy_map::{DepthError, Reading, Scan, depth_points};

const ROWS: usize = 5;
const SUPPORT: usize = ROWS / 2 + 1;

/// A depth cloud with the pixel positions of its lower edge. Read the cloud
/// once, before acquiring the map lock. Zero samples contribute no points.
pub struct DepthImage {
    pub(super) points: Vec<[f32; 3]>,
    width: usize,
    edge: Vec<Option<f64>>,
    half_count_m: f64,
}

impl From<Vec<[f32; 3]>> for DepthImage {
    /// A cloud without pixel coordinates has no image edge to monitor.
    fn from(points: Vec<[f32; 3]>) -> Self {
        Self {
            points,
            width: 0,
            edge: Vec::new(),
            half_count_m: 0.,
        }
    }
}

impl DepthImage {
    /// Each reading on the edge keeps its distance to the camera's near limit.
    pub fn read(
        data: &[u8],
        rays: &PixelRays,
        unit: f32,
        model: DepthModel,
        min_depth_m: NonNegativeFinite,
    ) -> Result<Self, DepthError> {
        let points = depth_points(data, rays, unit, model)?;
        let (width, height) = (rays.width(), rays.height());
        let frame = DepthFrame::parse(data, width, height)?;
        let mut edge = Vec::with_capacity(width as usize * ROWS);
        if height >= ROWS as u32 {
            for v in height - ROWS as u32..height {
                for u in 0..width {
                    let sample = frame.sample(u, v).expect("a pixel of this frame");
                    edge.push(
                        (sample != 0)
                            .then(|| f64::from(sample) * f64::from(unit) - min_depth_m.get()),
                    );
                }
            }
        }
        Ok(Self {
            points,
            width: width as usize,
            edge,
            half_count_m: 0.5 * f64::from(unit),
        })
    }

    fn edge_readings(
        &self,
        frame: &FrameName,
        sensor: Transform,
        max_range_m: PositiveFinite,
    ) -> Vec<Option<([f64; 3], f64)>> {
        // Nonzero pixels on the edge supply the last points of the cloud, in
        // raster order. Apply the same ray clipping as the occupancy map.
        let count = self.edge.iter().flatten().count();
        let scan = Scan {
            frame,
            sensor,
            points: &self.points[self.points.len() - count..],
            max_range_m,
        };
        let mut readings = scan.readings();
        self.edge
            .iter()
            .map(|&margin| {
                let margin = margin?;
                let reading = readings.next().expect("one point per nonzero depth");
                match reading {
                    // The reported minimum can round down by half a depth count.
                    Reading::Return(point) if margin >= -self.half_count_m => Some((point, margin)),
                    _ => None,
                }
            })
            .collect()
    }
}

/// One source's last measured surfaces along the lower edge of the image.
#[derive(Clone, Debug, Default)]
pub(super) struct DepthEdge {
    columns: Vec<EdgeColumn>,
    obscured: bool,
}

#[derive(Clone, Debug, Default)]
struct EdgeColumn {
    lateral: [Option<f64>; ROWS],
    /// Position in the grid frame of the obstacle that covers this column.
    retained: Option<[f64; 2]>,
}

impl DepthEdge {
    /// A gap at least one voxel across with no retained obstacle covering it,
    /// or a blank image after a visible strip of that width.
    pub(super) fn obscured(&self) -> bool {
        self.obscured
    }

    /// Keep a near obstacle in the grid if a majority of the lower rows
    /// see it across adjacent columns. A missing reading can obscure a
    /// previously visible surface, but gives no position to mark.
    pub(super) fn observe(
        &mut self,
        image: &DepthImage,
        sensor: Transform,
        base: PlanarPose,
        live: &mut LiveObstacles,
        max_range_m: PositiveFinite,
    ) {
        let [x, y, z] = sensor.position();
        let [ax, ay, _] = sensor.apply([0., 0., 1.]);
        self.obscured = false;
        if ax - x <= (ay - y).abs() || image.edge.is_empty() {
            self.columns.clear();
            return;
        }
        if self.columns.len() != image.width {
            self.columns = vec![EdgeColumn::default(); image.width];
        }
        let edge = image.edge_readings(live.map.frame(), sensor, max_range_m);
        let voxel = live.heights.voxel_m.get();
        let mut first = None;
        let placement = base.placement();
        let mut group = Vec::new();
        let keep = |live: &mut LiveObstacles,
                    group: &mut Vec<(usize, [f64; 2])>,
                    columns: &mut [EdgeColumn]| {
            if group.len() < SUPPORT {
                group.clear();
                return;
            }
            for (u, point) in group.drain(..) {
                let position = placement.apply(point);
                let Some(cell) = live.columns.cell_of(position) else {
                    continue;
                };
                live.retained.insert(cell);
                columns[u].retained = Some(position);
                // A strip cut off by the image can continue past the last
                // measured pixel. Reserve one voxel on the unseen side.
                if u != 0 && u + 1 != image.width {
                    continue;
                }
                let across = if u == 0 { -voxel } else { voxel };
                let [sx, sy, _] = sensor.apply([across, 0., 0.]);
                let beyond = [point[0] + (sx - x), point[1] + (sy - y)];
                if !live.footprint.outline_holds(beyond)
                    && let Some(next) = live.columns.cell_of(placement.apply(beyond))
                {
                    live.retained.insert(next);
                }
            }
        };
        for u in 0..image.width {
            let column = &mut self.columns[u];
            let (mut holes, mut hits) = (0, 0);
            let mut lateral = 0.;
            let mut nearest = f64::INFINITY;
            let mut point = [0.; 2];
            for v in (0..ROWS).rev() {
                let i = v * image.width + u;
                let Some(([x, y, h], margin)) = edge[i] else {
                    if let Some(y) = column.lateral[v] {
                        holes += 1;
                        lateral = y;
                    }
                    continue;
                };
                let low = live.heights.is_obstacle(h) && h < z;
                column.lateral[v] = None;
                if live.footprint.outline_holds([x, y])
                    || !live.within_obstacle_range(sensor.position(), Reading::Return([x, y, h]))
                {
                    continue;
                }
                column.lateral[v] =
                    (low || h.abs() < live.heights.min_obstacle_height_m).then_some(y);
                if low && margin <= voxel {
                    hits += 1;
                    if margin < nearest {
                        nearest = margin;
                        point = [x, y];
                    }
                }
            }
            // A measured obstacle can pass inside the camera's near limit.
            // The planner can still route around it while the grid holds it.
            let covered = holes >= SUPPORT
                && !image.points.is_empty()
                && column
                    .retained
                    .and_then(|point| live.columns.cell_of(point))
                    .is_some_and(|cell| live.retained.contains(&cell));
            if !covered {
                column.retained = None;
            }
            if holes >= SUPPORT && !covered {
                let start = first.get_or_insert(lateral);
                self.obscured |= (*start - lateral).abs() >= voxel;
            } else {
                first = None;
            }
            if hits >= SUPPORT {
                group.push((u, point));
            } else {
                keep(live, &mut group, &mut self.columns);
            }
        }
        keep(live, &mut group, &mut self.columns);
    }
}
