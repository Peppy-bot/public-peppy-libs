//! Reads a binary STL file for the construction-time fit and tests: its triangle vertices,
//! three per facet in file order, as chain_kinematics' [`stl_vertices`] parses them; the fit
//! only needs the vertex cloud and the visualization only needs triangles, so no topology
//! reconstruction is done.

use chain_kinematics::stl_vertices;
use nalgebra::Point3;

/// Read and parse a binary STL file.
pub fn load_stl(path: &str) -> Result<Vec<Point3<f64>>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read stl '{path}': {e}"))?;
    stl_vertices(&bytes).map_err(|e| format!("{path}: {e}"))
}
