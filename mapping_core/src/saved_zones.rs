// Copyright 2026 Peppy Inc
//
// This file is part of mapping_core.
//
// mapping_core is free software: you can redistribute it and/or modify it under the terms of
// the GNU General Public License as published by the Free Software Foundation, either version
// 3 of the License, or (at your option) any later version.
//
// mapping_core is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
// without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// See the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with
// mapping_core, in COPYING. If not, see <https://www.gnu.org/licenses/>.

//! The zones of a saved map, as room_map:v1 keeps them beside the map: the text of the file
//! `zones.json` in the map's directory, which [`crate::MapStore::replace_zones`] writes and
//! [`crate::MapStore::zones`] reads. The file holds the zones in their order, each with its
//! name, its kind and its polygon's points `[x, y]` in meters in the map's frame; a speed
//! zone holds its `max_speed_m_s` too. The store keeps the zones as given: the zone's rules
//! belong to its reader.

use serde::{Deserialize, Serialize};

/// The file of a map's zones, in the map's directory.
pub(crate) const ZONES_FILE: &str = "zones.json";

/// A zone of a saved map: its name, its kind, and its polygon's points `[x, y]` in meters in
/// the map's frame, in their order.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedZone {
    pub name: String,
    pub kind: SavedZoneKind,
    pub polygon: Vec<[f64; 2]>,
}

/// What a zone does to a base in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SavedZoneKind {
    /// The base keeps out of the zone.
    Keepout,
    /// The base drives no faster than `max_speed_m_s` (m/s) in the zone.
    Speed { max_speed_m_s: f64 },
}

/// A zone that holds a number that is not finite, which the file's JSON cannot hold.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error(
    "the zone {name:?} holds {value}, which is not a finite number: give finite coordinates and \
     speeds"
)]
pub struct NotFiniteZone {
    pub name: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ZonesFile {
    zones: Vec<ZoneFile>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ZoneFile {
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

impl SavedZone {
    /// The first number of the zone that is not finite: a coordinate of its polygon or its
    /// speed.
    fn not_finite(&self) -> Option<f64> {
        let speed = match self.kind {
            SavedZoneKind::Keepout => None,
            SavedZoneKind::Speed { max_speed_m_s } => Some(max_speed_m_s),
        };
        self.polygon
            .iter()
            .flatten()
            .copied()
            .chain(speed)
            .find(|value| !value.is_finite())
    }

    fn file(&self) -> ZoneFile {
        let (name, polygon) = (self.name.clone(), self.polygon.clone());
        match self.kind {
            SavedZoneKind::Keepout => ZoneFile::Keepout { name, polygon },
            SavedZoneKind::Speed { max_speed_m_s } => ZoneFile::Speed {
                name,
                max_speed_m_s,
                polygon,
            },
        }
    }
}

impl From<ZoneFile> for SavedZone {
    fn from(file: ZoneFile) -> Self {
        match file {
            ZoneFile::Keepout { name, polygon } => Self {
                name,
                kind: SavedZoneKind::Keepout,
                polygon,
            },
            ZoneFile::Speed {
                name,
                max_speed_m_s,
                polygon,
            } => Self {
                name,
                kind: SavedZoneKind::Speed { max_speed_m_s },
                polygon,
            },
        }
    }
}

/// The text of the zones file of `zones`, in their order: pretty JSON with a final newline.
/// A zone with a number that is not finite is refused.
pub(crate) fn zones_text(zones: &[SavedZone]) -> Result<String, NotFiniteZone> {
    if let Some((zone, value)) = zones
        .iter()
        .find_map(|zone| zone.not_finite().map(|value| (zone, value)))
    {
        return Err(NotFiniteZone {
            name: zone.name.clone(),
            value,
        });
    }
    let file = ZonesFile {
        zones: zones.iter().map(SavedZone::file).collect(),
    };
    let mut text = serde_json::to_string_pretty(&file).expect("a zones file serializes");
    text.push('\n');
    Ok(text)
}

/// The zones of the text of a zones file, in their order.
pub(crate) fn parse_zones(bytes: &[u8]) -> Result<Vec<SavedZone>, serde_json::Error> {
    let file: ZonesFile = serde_json::from_slice(bytes)?;
    Ok(file.zones.into_iter().map(SavedZone::from).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speed_zone(max_speed_m_s: f64) -> SavedZone {
        SavedZone {
            name: "dock".into(),
            kind: SavedZoneKind::Speed { max_speed_m_s },
            polygon: vec![[0.0, 0.0], [1.5, 0.0], [1.5, 0.25]],
        }
    }

    // The file names each zone's kind and keeps the zones' order and every number's bits.
    #[test]
    fn the_zones_read_back_in_their_order() {
        let zones = vec![
            SavedZone {
                name: "stairs".into(),
                kind: SavedZoneKind::Keepout,
                polygon: vec![[0.1, -0.2], [0.30000000000000004, 0.0], [0.0, 1.0 / 3.0]],
            },
            speed_zone(0.1),
        ];
        let text = zones_text(&zones).expect("finite zones");
        assert!(text.contains(r#""kind": "keepout""#), "{text}");
        assert!(text.contains(r#""kind": "speed""#), "{text}");
        assert!(text.ends_with('\n'));
        assert_eq!(
            parse_zones(text.as_bytes()).expect("the file parses"),
            zones
        );
        assert_eq!(parse_zones(b"{\"zones\": []}").expect("no zone"), []);
    }

    #[test]
    fn a_zone_with_a_number_that_is_not_finite_is_refused() {
        let mut corner = speed_zone(0.2);
        corner.polygon[1][1] = f64::NAN;
        let refused = zones_text(&[corner]).expect_err("refused");
        assert_eq!(refused.name, "dock");
        assert!(refused.value.is_nan());
        assert!(refused.to_string().contains("give finite"), "{refused}");
        let refused = zones_text(&[speed_zone(f64::INFINITY)]).expect_err("refused");
        assert_eq!(refused.value, f64::INFINITY);
    }

    #[test]
    fn a_file_with_a_field_it_does_not_hold_does_not_parse() {
        for text in [
            r#"{"zones": [{"kind": "keepout", "name": "a", "polygon": [], "max_speed_m_s": 1.0}]}"#,
            r#"{"zones": [{"kind": "slow", "name": "a", "polygon": []}]}"#,
            r#"{"zones": [{"kind": "speed", "name": "a", "polygon": []}]}"#,
            r#"{"zones": [], "version": 1}"#,
            "{",
        ] {
            assert!(parse_zones(text.as_bytes()).is_err(), "{text}");
        }
    }
}
