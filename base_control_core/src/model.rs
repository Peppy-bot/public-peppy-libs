//! A differential base uses the wheel joints, radii and separation from
//! [`RobotDescription::differential_base`]. The root link is base_footprint.
//! A standalone base also needs a fixed outline. Its two wheels are the
//! only joints that can move, so the outline covers every part at rest.

use control_core::footprint::{Footprint, FootprintError};
use control_core::odometry::{WheelGeometry, WheelGeometryError};
use robot_description::urdf_rs::JointType;
use robot_description::{Model, NoDifferentialBase, NoOutline, RobotDescription};

use crate::transforms::ROBOT_FRAME;

/// What a model's description gives the base.
#[derive(Debug)]
pub(crate) struct BaseModel {
    pub wheels: WheelGeometry,
    /// The wheel joints, [left, right], whose transforms the node publishes.
    pub wheel_joints: [String; 2],
    /// The description, which places the wheel joints' links.
    pub description: RobotDescription,
}

/// The base of a bundled model, with the model it is built from.
#[derive(Debug)]
pub(crate) struct BundledBase {
    pub model: &'static Model,
    pub base: BaseModel,
}

/// Why a description gives no differential base this node drives.
#[derive(Debug, thiserror::Error)]
pub enum BaseError {
    #[error(transparent)]
    NoWheels(#[from] NoDifferentialBase),
    #[error(
        "its root link is {root}: the root link of a mobile base is its robot frame, base_footprint, which odom places on transforms; name the URDF's root link base_footprint"
    )]
    RobotFrame { root: String },
    #[error("joint {joint} can move: use a model whose only movable joints are its two wheels")]
    MovingPart { joint: String },
    #[error(transparent)]
    Wheels(#[from] WheelGeometryError),
    #[error(transparent)]
    Outline(#[from] NoOutline),
    #[error("the outline: {0}")]
    Footprint(FootprintError),
}

/// Why this node takes no robot of a model.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Unknown(#[from] robot_description::UnknownModel),
    #[error("model {model} is no differential base this node drives: {reason}")]
    NoBase { model: String, reason: BaseError },
}

impl BaseModel {
    /// The base of the bundled model `model`.
    pub fn of(model: &str) -> Result<BundledBase, ModelError> {
        let bundled = robot_description::model(model)?;
        let base =
            BaseModel::parse(bundled.description()).map_err(|reason| ModelError::NoBase {
                model: model.to_owned(),
                reason,
            })?;
        Ok(BundledBase {
            model: bundled,
            base,
        })
    }

    /// The base `description` gives.
    pub fn parse(description: RobotDescription) -> Result<BaseModel, BaseError> {
        let base = description.differential_base()?;
        let root = description.root_link();
        if root != ROBOT_FRAME {
            return Err(BaseError::RobotFrame {
                root: root.to_owned(),
            });
        }
        let wheel_joints = [base.left.joint, base.right.joint];
        Ok(BaseModel {
            wheels: WheelGeometry::parse(
                base.separation_m,
                base.left.radius_m,
                base.right.radius_m,
            )?,
            wheel_joints,
            description,
        })
    }
}

pub(crate) fn standalone_footprint(
    description: &RobotDescription,
    wheel_joints: &[String; 2],
) -> Result<Footprint, BaseError> {
    if let Some(part) =
        description.robot().joints.iter().find(|joint| {
            joint.joint_type != JointType::Fixed && !wheel_joints.contains(&joint.name)
        })
    {
        return Err(BaseError::MovingPart {
            joint: part.name.clone(),
        });
    }
    let outline = description.outline()?;
    Footprint::parse(&outline.corners()).map_err(BaseError::Footprint)
}

#[cfg(test)]
mod tests;
