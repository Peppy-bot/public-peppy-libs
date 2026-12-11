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
//! [`crate::MapStore::zones`] reads. The file holds an object whose one field, `zones`, is
//! the zones in their order, each the record its caller's zone type serializes to and
//! parses from, such as navigation_core's `Zone`.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

/// The file of a map's zones, in the map's directory.
pub(crate) const ZONES_FILE: &str = "zones.json";

#[derive(Serialize)]
struct ZonesText<'a, T> {
    zones: &'a [T],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ZonesFile<T> {
    zones: Vec<T>,
}

/// The text of the zones file of `zones`, in their order: pretty JSON with a final newline;
/// the error of a zone that does not serialize.
pub(crate) fn zones_text<T: Serialize>(zones: &[T]) -> Result<String, serde_json::Error> {
    let mut text = serde_json::to_string_pretty(&ZonesText { zones })?;
    text.push('\n');
    Ok(text)
}

/// The zones of the text of a zones file, in their order, each parsed by its type.
pub(crate) fn parse_zones<T: DeserializeOwned>(bytes: &[u8]) -> Result<Vec<T>, serde_json::Error> {
    serde_json::from_slice::<ZonesFile<T>>(bytes).map(|file| file.zones)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Named {
        name: String,
        at: [f64; 2],
    }

    // The file keeps the zones' order and every number's bits.
    #[test]
    fn the_zones_read_back_in_their_order() {
        let zones = vec![
            Named {
                name: "stairs".into(),
                at: [0.30000000000000004, 1.0 / 3.0],
            },
            Named {
                name: "dock".into(),
                at: [-0.2, 0.1],
            },
        ];
        let text = zones_text(&zones).expect("the zones serialize");
        assert!(text.starts_with("{\n  \"zones\": ["), "{text}");
        assert!(text.ends_with('\n'));
        assert_eq!(
            parse_zones::<Named>(text.as_bytes()).expect("the file parses"),
            zones
        );
        assert_eq!(
            parse_zones::<Named>(b"{\"zones\": []}").expect("no zone"),
            []
        );
    }

    #[test]
    fn a_file_with_a_field_it_does_not_hold_does_not_parse() {
        for text in [
            r#"{"zones": [], "version": 1}"#,
            r#"{"zones": [{"name": "a"}]}"#,
            r#"{}"#,
            "{",
        ] {
            assert!(parse_zones::<Named>(text.as_bytes()).is_err(), "{text}");
        }
    }
}
