//! Masks against Nav2's vector object server (nav2_map_server 1.5.2): `Mask::put_fill` ports
//! `Shape::putFill` of a polygon and `Shape::processRun`'s overlays. For each case of each
//! vector object mask scenario of the ROS reference harness, whose committed outputs hold
//! the server's map, the test fills a mask of the map's size, resolution and origin with
//! the case's default value, draws the case's polygons on it in their order with their
//! values and the case's overlay, and compares each cell with the server's, bit for bit.
//! The scenarios' coordinates are whole numbers of 2^-6 m below 2^10 m, on which the
//! server's single precision points and their differences are exact, so the port's double
//! precision runs the same arithmetic.
#![cfg(target_arch = "x86_64")]

mod common;

use common::clouds::geometry_of;
use navigation_core::mask::{Mask, OccupancyValue, Overlay};
use navigation_core::zones::ZonePolygon;
use ros_reference::vector_object_mask::{Cases, Overlay as NavOverlay};

fn value(value: i8) -> OccupancyValue {
    OccupancyValue::parse(value).expect("an occupancy grid's value")
}

fn overlay(overlay: NavOverlay) -> Overlay {
    match overlay {
        NavOverlay::Seq => Overlay::Sequence,
        NavOverlay::Max => Overlay::Max,
        NavOverlay::Min => Overlay::Min,
    }
}

// Each case's polygons draw the server's map, cell for cell.
#[test]
fn each_mask_is_the_vector_object_servers() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a vector object mask scenario"
    );
    for cases in &scenarios {
        for (index, case) in cases.cases.iter().enumerate() {
            let what = format!("{} case {index}", cases.name);
            let mut mask = Mask::filled(geometry_of(&case.grid), value(case.default_value));
            for (polygon_index, polygon) in case.polygons.iter().enumerate() {
                let points = ZonePolygon::parse(&polygon.points).expect("a polygon");
                // The server stops drawing at a polygon whose bounds reach off its map.
                let drawn = mask.put_fill(&points, value(polygon.value), overlay(case.overlay));
                assert!(
                    drawn,
                    "{what}: polygon {polygon_index} lies on the map the server grew to it"
                );
            }
            let ours: Vec<i8> = mask.values().iter().map(|value| value.get()).collect();
            let differing: Vec<(usize, i8, i8)> = ours
                .iter()
                .zip(&case.values)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (&a, &b))| (i, a, b))
                .collect();
            assert!(
                differing.is_empty(),
                "{what}: {} cells differ from Nav2's, the first (index, ours, Nav2's): {:?}",
                differing.len(),
                &differing[..differing.len().min(5)]
            );
        }
    }
}
