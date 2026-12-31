//! The collision meshes a URDF names, each by the path its `<mesh>` gives and by its file
//! name, the name a description holds it by. The build script, which bundles each model's
//! meshes by these names, shares this module.

/// The path of each collision mesh `robot` names, in the order of its links and of their
/// collision elements.
pub(crate) fn collision_mesh_paths(robot: &urdf_rs::Robot) -> impl Iterator<Item = &str> {
    robot
        .links
        .iter()
        .flat_map(|link| &link.collision)
        .filter_map(|collision| match &collision.geometry {
            urdf_rs::Geometry::Mesh { filename, .. } => Some(filename.as_str()),
            _ => None,
        })
}

/// The file name a description holds the collision mesh at `path` by: the last part of
/// the path.
pub fn mesh_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}
