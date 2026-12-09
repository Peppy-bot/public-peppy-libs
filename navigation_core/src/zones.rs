//! The zones of a map as a navigation reads them: a keepout zone, which the
//! base keeps out of, and a speed zone, in which it drives no faster than the
//! zone's speed, each with its name and a polygon of points in meters in the
//! map's frame. A polygon is three points or more, each finite, as Nav2
//! 1.5.2's vector object server takes a polygon
//! (nav2_map_server/src/vo_server/vector_object_shapes.cpp:406-413); its edges
//! join the points in their order, the last back to the first.
//! [`crate::mask`] draws zones on a grid's cells.

use control_core::positive_finite::PositiveFinite;

/// A zone's polygon: three points or more, each finite, in meters.
#[derive(Debug, Clone, PartialEq)]
pub struct ZonePolygon {
    points: Vec<[f64; 2]>,
}

/// Why points make no zone polygon.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ZonePolygonError {
    #[error("a polygon of {0} points encloses no area: give at least 3 points")]
    TooFew(usize),
    #[error("polygon point {index}, {point:?}, is not a point: give finite coordinates in meters")]
    NotFinite { index: usize, point: [f64; 2] },
}

impl ZonePolygon {
    /// The polygon of `points`, in their order.
    pub fn parse(points: &[[f64; 2]]) -> Result<Self, ZonePolygonError> {
        if points.len() < 3 {
            return Err(ZonePolygonError::TooFew(points.len()));
        }
        if let Some((index, &point)) = points
            .iter()
            .enumerate()
            .find(|(_, point)| !point.iter().all(|c| c.is_finite()))
        {
            return Err(ZonePolygonError::NotFinite { index, point });
        }
        Ok(Self {
            points: points.to_vec(),
        })
    }

    /// The polygon's points, in their order.
    pub fn points(&self) -> &[[f64; 2]] {
        &self.points
    }
}

/// What a zone does to a base in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZoneKind {
    /// The base keeps out of the zone.
    Keepout,
    /// The base drives no faster than `max_speed_m_s` in the zone.
    Speed { max_speed_m_s: PositiveFinite },
}

/// A zone of a map: its name, its kind and its polygon in the map's frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Zone {
    pub name: String,
    pub kind: ZoneKind,
    pub polygon: ZonePolygon,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_polygon_wants_three_finite_points() {
        assert_eq!(
            ZonePolygon::parse(&[[0.0, 0.0], [1.0, 0.0]]),
            Err(ZonePolygonError::TooFew(2))
        );
        assert_eq!(
            ZonePolygon::parse(&[[0.0, 0.0], [1.0, f64::INFINITY], [0.0, 1.0]]),
            Err(ZonePolygonError::NotFinite {
                index: 1,
                point: [1.0, f64::INFINITY]
            })
        );
        assert!(matches!(
            ZonePolygon::parse(&[[0.0, 0.0], [1.0, 0.0], [f64::NAN, 1.0]]),
            Err(ZonePolygonError::NotFinite { index: 2, .. })
        ));
        let points = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let polygon = ZonePolygon::parse(&points).expect("a square");
        assert_eq!(polygon.points(), points);
        let refused = ZonePolygon::parse(&[]).expect_err("no point").to_string();
        assert!(refused.contains("give at least 3 points"), "{refused}");
    }
}
