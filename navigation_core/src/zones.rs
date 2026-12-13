//! The zones of a map as a navigation reads them: a keepout zone, which the
//! base keeps out of, and a speed zone, in which it drives no faster than the
//! zone's speed, each with its name and a polygon of points in meters in the
//! map's frame. A polygon is three points or more, as Nav2 1.5.2's vector
//! object server takes a polygon (`Polygon::checkConsistency`,
//! nav2_map_server/src/vo_server/vector_object_shapes.cpp:406-421), each point
//! finite; its edges join the points in their order, the last back to the
//! first. A zone's polygon lies inside its map's extent
//! ([`ZonePolygon::refuse_outside`]).
//! [`crate::mask`] draws zones on a grid's cells.
//!
//! A zone's record, as a map's zones file holds it and as [`Zone`] serializes, is an object
//! of its `kind`, `"keepout"` or `"speed"`, its `name`, a speed zone's `max_speed_m_s`, and
//! its `polygon`'s points `[x, y]`; a record deserializes into a zone only when its polygon
//! and its speed parse, and holds no other field.

use control_core::positive_finite::PositiveFinite;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::saved_grid::MapExtent;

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

    /// Refuses the polygon when a point of it lies outside `extent`, a map's closed
    /// rectangle, naming the first such point in the polygon's order.
    pub fn refuse_outside(&self, extent: &MapExtent) -> Result<(), PointOutsideMap> {
        let Some(&point) = self.points.iter().find(|&&point| !extent.contains(point)) else {
            return Ok(());
        };
        let ([x_min, y_min], [x_max, y_max]) = (extent.min(), extent.max());
        Err(PointOutsideMap {
            point,
            extent: [x_min, x_max, y_min, y_max],
        })
    }
}

/// A point of a zone's polygon outside its map, and the map's extent
/// `[x_min, x_max, y_min, y_max]` in meters.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error(
    "the point {point:?} lies outside the map, whose extent [x_min, x_max, y_min, y_max] is \
     {extent:?}: give points inside it"
)]
pub struct PointOutsideMap {
    pub point: [f64; 2],
    pub extent: [f64; 4],
}

/// What a zone does to a base in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZoneKind {
    /// The base keeps out of the zone.
    Keepout,
    /// The base drives no faster than `max_speed_m_s` in the zone.
    Speed { max_speed_m_s: PositiveFinite },
}

/// A number that is no speed of a speed zone.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("max_speed_m_s {0} is no speed: give a finite speed above 0 (m/s)")]
pub struct NotAZoneSpeed(pub f64);

impl ZoneKind {
    /// The kind of a speed zone of `max_speed_m_s` (m/s), finite and above 0.
    pub fn speed(max_speed_m_s: f64) -> Result<Self, NotAZoneSpeed> {
        PositiveFinite::parse(max_speed_m_s)
            .map(|max_speed_m_s| Self::Speed { max_speed_m_s })
            .map_err(|_| NotAZoneSpeed(max_speed_m_s))
    }
}

/// A zone of a map: its name, its kind and its polygon in the map's frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Zone {
    pub name: String,
    pub kind: ZoneKind,
    pub polygon: ZonePolygon,
}

/// A zone's record, as serde reads and writes it.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ZoneRecord {
    Keepout {
        name: String,
        polygon: Vec<[f64; 2]>,
    },
    Speed {
        name: String,
        max_speed_m_s: f64,
        polygon: Vec<[f64; 2]>,
    },
}

impl ZoneRecord {
    fn of(zone: &Zone) -> Self {
        let (name, polygon) = (zone.name.clone(), zone.polygon.points().to_vec());
        match zone.kind {
            ZoneKind::Keepout => Self::Keepout { name, polygon },
            ZoneKind::Speed { max_speed_m_s } => Self::Speed {
                name,
                max_speed_m_s: max_speed_m_s.get(),
                polygon,
            },
        }
    }

    /// The zone of the record; why it is none, naming the zone.
    fn zone(self) -> Result<Zone, String> {
        let (name, kind, points) = match self {
            Self::Keepout { name, polygon } => (name, Ok(ZoneKind::Keepout), polygon),
            Self::Speed {
                name,
                max_speed_m_s,
                polygon,
            } => (name, ZoneKind::speed(max_speed_m_s), polygon),
        };
        let parsed = ZonePolygon::parse(&points)
            .map_err(|error| error.to_string())
            .and_then(|polygon| Ok((kind.map_err(|error| error.to_string())?, polygon)));
        match parsed {
            Ok((kind, polygon)) => Ok(Zone {
                name,
                kind,
                polygon,
            }),
            Err(why) => Err(format!("the zone {name:?} is no zone: {why}")),
        }
    }
}

impl Serialize for Zone {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ZoneRecord::of(self).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Zone {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        ZoneRecord::deserialize(deserializer)?
            .zone()
            .map_err(serde::de::Error::custom)
    }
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

    // A polygon lies in a map when each of its points lies on the extent's closed
    // rectangle, its edges and corners among it; the first point past an edge, in the
    // polygon's order, is named with the extent's edges.
    #[test]
    fn a_polygon_lies_inside_its_maps_extent() {
        let extent = MapExtent::parse([-1.0, 2.0, 0.0, 1.0]).expect("an extent");
        let polygon = |points: &[[f64; 2]]| ZonePolygon::parse(points).expect("a polygon");
        let on_the_edges = polygon(&[[-1.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.5, 0.5]]);
        assert_eq!(on_the_edges.refuse_outside(&extent), Ok(()));
        let past = polygon(&[[0.0, 0.0], [2.0_f64.next_up(), 0.0], [1.0, 1.5], [0.0, 1.0]]);
        let refused = past
            .refuse_outside(&extent)
            .expect_err("a point past x_max");
        assert_eq!(
            refused,
            PointOutsideMap {
                point: [2.0_f64.next_up(), 0.0],
                extent: [-1.0, 2.0, 0.0, 1.0],
            }
        );
        let text = refused.to_string();
        assert!(text.contains("is [-1.0, 2.0, 0.0, 1.0]"), "{text}");
        assert!(text.contains("give points inside it"), "{text}");
        let below = polygon(&[[0.0, 0.0], [1.0, 0.0], [0.5, 0.0_f64.next_down()]]);
        assert!(matches!(
            below.refuse_outside(&extent),
            Err(PointOutsideMap { point: [0.5, y], .. }) if y < 0.0
        ));
    }

    #[test]
    fn a_speed_zones_speed_is_finite_and_above_zero() {
        assert!(matches!(
            ZoneKind::speed(0.25),
            Ok(ZoneKind::Speed { max_speed_m_s }) if max_speed_m_s.get() == 0.25
        ));
        for refused in [0.0, -0.1, f64::INFINITY] {
            assert_eq!(ZoneKind::speed(refused), Err(NotAZoneSpeed(refused)));
        }
        assert!(ZoneKind::speed(f64::NAN).is_err());
        let text = NotAZoneSpeed(0.0).to_string();
        assert!(text.contains("give a finite speed above 0"), "{text}");
    }

    fn zone(name: &str, kind: ZoneKind, points: &[[f64; 2]]) -> Zone {
        Zone {
            name: name.into(),
            kind,
            polygon: ZonePolygon::parse(points).expect("a polygon"),
        }
    }

    // A record names each zone's kind, and the zones read back with every number's bits.
    #[test]
    fn a_zone_reads_back_from_its_record() {
        let zones = vec![
            zone(
                "stairs",
                ZoneKind::Keepout,
                &[[0.1, -0.2], [0.30000000000000004, 0.0], [0.0, 1.0 / 3.0]],
            ),
            zone(
                "dock",
                ZoneKind::speed(0.1).expect("a speed"),
                &[[0.0, 0.0], [1.5, 0.0], [1.5, 0.25]],
            ),
        ];
        let text = serde_json::to_string(&zones).expect("zones serialize");
        assert!(text.contains(r#""kind":"keepout""#), "{text}");
        assert!(text.contains(r#""kind":"speed""#), "{text}");
        assert!(text.contains(r#""max_speed_m_s":0.1"#), "{text}");
        let read: Vec<Zone> = serde_json::from_str(&text).expect("the records read");
        assert_eq!(read, zones);
    }

    // A record whose polygon or speed does not parse reads as no zone, its name and its
    // cause in the error; so does a record of another kind or with a field it does not hold.
    #[test]
    fn a_record_that_is_no_zone_does_not_read() {
        let refused = |text: &str| {
            serde_json::from_str::<Zone>(text)
                .expect_err("no zone")
                .to_string()
        };
        let text = refused(r#"{"kind": "keepout", "name": "a", "polygon": [[0, 0], [1, 0]]}"#);
        assert!(text.contains(r#"the zone "a""#), "{text}");
        assert!(text.contains("give at least 3 points"), "{text}");
        let text = refused(
            r#"{"kind": "speed", "name": "b", "max_speed_m_s": -1, "polygon": [[0, 0], [1, 0], [1, 1]]}"#,
        );
        assert!(text.contains(r#"the zone "b""#), "{text}");
        assert!(text.contains("give a finite speed above 0"), "{text}");
        for text in [
            r#"{"kind": "keepout", "name": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "max_speed_m_s": 1.0}"#,
            r#"{"kind": "slow", "name": "a", "polygon": [[0, 0], [1, 0], [1, 1]]}"#,
            r#"{"kind": "speed", "name": "a", "polygon": [[0, 0], [1, 0], [1, 1]]}"#,
            r#"{"name": "a", "polygon": [[0, 0], [1, 0], [1, 1]]}"#,
        ] {
            assert!(serde_json::from_str::<Zone>(text).is_err(), "{text}");
        }
    }
}
