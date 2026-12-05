//! What the unit tests share: where a bundled model's collision meshes are.

/// The directory of the collision meshes of the robot_description model `model`, its
/// meshes folder ([`robot_description::Model::meshes_folder`]).
pub(crate) fn bundled_meshes(model: &str) -> String {
    robot_description::model(model)
        .expect("robot_description bundles the model")
        .meshes_folder()
        .expect("the model's meshes write")
        .to_str()
        .expect("the temporary directory is UTF-8")
        .to_owned()
}
