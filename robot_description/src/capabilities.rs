//! Physical capabilities of a robot: declared facts from `<id>.capabilities.json5`
//! merged with URDF/SRDF-derived arm and sensor facts and cross-validated against
//! the robot's [`RobotDescription`].

use chain_kinematics::JointKind;
use serde::{Deserialize, Serialize};

use crate::{Arm, RobotDescription};

/// The locomotion class of a robot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocomotionKind {
    Fixed,
    WheeledDifferential,
    WheeledOmnidirectional,
    Legged,
    Aerial,
}

impl LocomotionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::WheeledDifferential => "wheeled_differential",
            Self::WheeledOmnidirectional => "wheeled_omnidirectional",
            Self::Legged => "legged",
            Self::Aerial => "aerial",
        }
    }
}

/// How a fixed robot is mounted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MountKind {
    FloorStanding,
    TableClamped,
    WallMounted,
}

impl MountKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FloorStanding => "floor_standing",
            Self::TableClamped => "table_clamped",
            Self::WallMounted => "wall_mounted",
        }
    }
}

/// Terrain class a mobile robot traverses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainKind {
    FlatIndoor,
    RoughOutdoor,
}

impl TerrainKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlatIndoor => "flat_indoor",
            Self::RoughOutdoor => "rough_outdoor",
        }
    }
}

/// Kind of gripper carried by an arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GripperKind {
    ParallelJaw,
    SingleJaw,
    Suction,
    DexterousHand,
}

impl GripperKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParallelJaw => "parallel_jaw",
            Self::SingleJaw => "single_jaw",
            Self::Suction => "suction",
            Self::DexterousHand => "dexterous_hand",
        }
    }
}

/// Kind of sensor carried by a robot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorKind {
    #[serde(rename = "rgb_camera")]
    RgbCamera,
    #[serde(rename = "rgbd_camera")]
    RgbdCamera,
    #[serde(rename = "lidar_2d")]
    Lidar2d,
}

impl SensorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RgbCamera => "rgb_camera",
            Self::RgbdCamera => "rgbd_camera",
            Self::Lidar2d => "lidar_2d",
        }
    }
}

/// Locomotion capabilities of a robot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocomotionCapabilities {
    pub kind: LocomotionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mount: Option<MountKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_linear_speed_m_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<TerrainKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climbs_stairs: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carrying_payload_kg: Option<f64>,
}

/// Capabilities of one manipulator arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArmCapability {
    pub name: String,
    pub dof: u32,
    pub has_gripper: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gripper_kind: Option<GripperKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rated_payload_kg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approx_reach_m: Option<f64>,
}

/// Capabilities of one sensor carried by a robot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorCapability {
    pub name: String,
    pub kind: SensorKind,
    /// Name of the nearest arm or lift that moves the sensor, empty for a fixed mount.
    pub mounted_on: String,
}

/// Physical capabilities of a robot, matching `robot_capabilities:v1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RobotCapabilities {
    pub locomotion: LocomotionCapabilities,
    pub arms: Vec<ArmCapability>,
    pub sensors: Vec<SensorCapability>,
}

/// Refusal when parsing or cross-validating `<id>.capabilities.json5` against a
/// [`RobotDescription`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CapabilitiesError {
    #[error("capabilities document does not parse: {0}")]
    Parse(String),
    #[error("{field} must be a finite number above 0, got {value}")]
    NonPositiveNumber { field: &'static str, value: f64 },
    #[error("locomotion kind `{kind}` {reason} `{field}`")]
    InvalidLocomotionField {
        kind: &'static str,
        field: &'static str,
        reason: &'static str,
    },
    #[error("locomotion kind `{kind}` disagrees with the URDF: {detail}")]
    LocomotionMismatch { kind: &'static str, detail: String },
    #[error("manipulation declaration ({declared}) disagrees with the SRDF ({arm_count} arm(s))")]
    ManipulationMismatch { declared: bool, arm_count: usize },
    #[error("gripper_kind {reason}")]
    GripperMismatch { reason: &'static str },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCapabilities {
    locomotion: LocomotionCapabilities,
    #[serde(default)]
    manipulation: Option<RawManipulation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManipulation {
    rated_payload_kg_per_arm: f64,
    #[serde(default)]
    gripper_kind: Option<GripperKind>,
}

fn check_positive(field: &'static str, value: f64) -> Result<f64, CapabilitiesError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CapabilitiesError::NonPositiveNumber { field, value })
    }
}

fn validate_locomotion(
    locomotion: &LocomotionCapabilities,
    description: &RobotDescription,
) -> Result<(), CapabilitiesError> {
    if let Some(speed) = locomotion.max_linear_speed_m_s {
        check_positive("locomotion.max_linear_speed_m_s", speed)?;
    }
    if let Some(payload) = locomotion.carrying_payload_kg {
        check_positive("locomotion.carrying_payload_kg", payload)?;
    }

    let kind = locomotion.kind;
    match kind {
        LocomotionKind::Fixed => {
            if locomotion.mount.is_none() {
                return Err(CapabilitiesError::InvalidLocomotionField {
                    kind: kind.as_str(),
                    field: "mount",
                    reason: "requires",
                });
            }
            for (field, present) in [
                (
                    "max_linear_speed_m_s",
                    locomotion.max_linear_speed_m_s.is_some(),
                ),
                ("terrain", locomotion.terrain.is_some()),
                ("climbs_stairs", locomotion.climbs_stairs.is_some()),
                (
                    "carrying_payload_kg",
                    locomotion.carrying_payload_kg.is_some(),
                ),
            ] {
                if present {
                    return Err(CapabilitiesError::InvalidLocomotionField {
                        kind: kind.as_str(),
                        field,
                        reason: "does not accept",
                    });
                }
            }
            if description.differential_base().is_ok() {
                return Err(CapabilitiesError::LocomotionMismatch {
                    kind: kind.as_str(),
                    detail: "URDF defines a differential base".to_owned(),
                });
            }
        }
        LocomotionKind::WheeledDifferential => {
            if locomotion.mount.is_some() {
                return Err(CapabilitiesError::InvalidLocomotionField {
                    kind: kind.as_str(),
                    field: "mount",
                    reason: "does not accept",
                });
            }
            if let Err(err) = description.differential_base() {
                return Err(CapabilitiesError::LocomotionMismatch {
                    kind: kind.as_str(),
                    detail: err.to_string(),
                });
            }
        }
        LocomotionKind::WheeledOmnidirectional
        | LocomotionKind::Legged
        | LocomotionKind::Aerial => {
            if locomotion.mount.is_some() {
                return Err(CapabilitiesError::InvalidLocomotionField {
                    kind: kind.as_str(),
                    field: "mount",
                    reason: "does not accept",
                });
            }
            if description.differential_base().is_ok() {
                return Err(CapabilitiesError::LocomotionMismatch {
                    kind: kind.as_str(),
                    detail: "URDF defines a differential base".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Approximate reach (m) of `arm` from its base link to its grasp link, computed as
/// the sum of rigid link segment lengths between consecutive movable joints plus any
/// prismatic joint travel, rounded to the nearest centimeter.
fn approx_arm_reach_m(description: &RobotDescription, arm: &Arm) -> Option<f64> {
    let base_idx = description.tree.link_index(&arm.base_link)?;
    let tip_idx = description.tree.link_index(&arm.grasp_link)?;
    let base_path = description.tree.path_to(base_idx);
    let tip_path = description.tree.path_to(tip_idx);
    if !tip_path.starts_with(&base_path) {
        return None;
    }

    let mut total = 0.0;
    let mut segment = chain_kinematics::nalgebra::Isometry3::identity();
    for &joint_idx in &tip_path[base_path.len()..] {
        let joint = description.tree.joint(joint_idx);
        segment *= joint.placement.origin;
        if joint.placement.kind.is_movable() {
            total += segment.translation.vector.norm();
            segment = chain_kinematics::nalgebra::Isometry3::identity();
            if matches!(joint.placement.kind, JointKind::Prismatic { .. })
                && let Some((lo, hi)) = joint.limit
            {
                total += lo.abs().max(hi.abs());
            }
        }
    }
    total += segment.translation.vector.norm();

    let rounded = (total * 100.0).round() / 100.0;
    (rounded.is_finite() && rounded > 0.0).then_some(rounded)
}

impl RobotDescription {
    /// Parses `capabilities_json5`, cross-validates it against this URDF/SRDF
    /// description, and returns the merged [`RobotCapabilities`].
    pub fn capabilities(
        &self,
        capabilities_json5: &str,
    ) -> Result<RobotCapabilities, CapabilitiesError> {
        let raw: RawCapabilities = json5::from_str(capabilities_json5)
            .map_err(|err| CapabilitiesError::Parse(err.to_string()))?;

        validate_locomotion(&raw.locomotion, self)?;

        let has_arms = !self.arms().is_empty();
        if raw.manipulation.is_some() != has_arms {
            return Err(CapabilitiesError::ManipulationMismatch {
                declared: raw.manipulation.is_some(),
                arm_count: self.arms().len(),
            });
        }

        let arms = match raw.manipulation {
            None => Vec::new(),
            Some(manip) => {
                let rated_payload_kg = check_positive(
                    "manipulation.rated_payload_kg_per_arm",
                    manip.rated_payload_kg_per_arm,
                )?;
                let any_gripper = self
                    .arms()
                    .iter()
                    .any(|arm| !arm.gripper.fingers.is_empty());
                if any_gripper && manip.gripper_kind.is_none() {
                    return Err(CapabilitiesError::GripperMismatch {
                        reason: "is required when an arm has a gripper",
                    });
                }
                if !any_gripper && manip.gripper_kind.is_some() {
                    return Err(CapabilitiesError::GripperMismatch {
                        reason: "is set but no arm has a gripper",
                    });
                }
                self.arms()
                    .iter()
                    .map(|arm| {
                        let has_gripper = !arm.gripper.fingers.is_empty();
                        ArmCapability {
                            name: arm.name.clone(),
                            dof: u32::try_from(arm.joints.len())
                                .expect("arm joint count fits in u32"),
                            has_gripper,
                            gripper_kind: has_gripper.then_some(manip.gripper_kind).flatten(),
                            rated_payload_kg: Some(rated_payload_kg),
                            approx_reach_m: approx_arm_reach_m(self, arm),
                        }
                    })
                    .collect()
            }
        };

        Ok(RobotCapabilities {
            locomotion: raw.locomotion,
            arms,
            sensors: self.sensor_mounts().map(|(sensor, _)| sensor).collect(),
        })
    }

    /// Each sensor and its measurement frame, cameras first and then 2-D lidars,
    /// each in URDF order. The nearest arm or lift joint above the frame
    /// determines the carrier shared by sensor_mounts and robot_capabilities.
    pub fn sensor_mounts(&self) -> impl Iterator<Item = (SensorCapability, String)> {
        let cameras = self.cameras().iter().map(|camera| {
            let kind = match camera.depth_range {
                Some(_) => SensorKind::RgbdCamera,
                None => SensorKind::RgbCamera,
            };
            (&camera.name, kind, camera.frame())
        });
        let lidars = self
            .lidars()
            .iter()
            .map(|lidar| (&lidar.name, SensorKind::Lidar2d, lidar.frame.clone()));
        cameras.chain(lidars).map(|(name, kind, frame)| {
            let sensor = SensorCapability {
                name: name.clone(),
                kind,
                mounted_on: self.sensor_carrier(&frame),
            };
            (sensor, frame)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model, models};

    #[test]
    fn every_bundled_model_produces_valid_capabilities() {
        for bundled in models() {
            let caps = bundled.capabilities();
            let desc = bundled.description();
            assert_eq!(caps.arms.len(), desc.arms().len(), "{}", bundled.id());
            assert_eq!(
                caps.sensors.len(),
                desc.cameras().len() + desc.lidars().len(),
                "{}",
                bundled.id()
            );
        }
    }

    #[test]
    fn bundled_models_report_expected_capabilities() {
        let openarm_v2 = model("openarm_v2").unwrap().capabilities();
        assert_eq!(
            openarm_v2,
            RobotCapabilities {
                locomotion: LocomotionCapabilities {
                    kind: LocomotionKind::Fixed,
                    mount: Some(MountKind::FloorStanding),
                    max_linear_speed_m_s: None,
                    terrain: None,
                    climbs_stairs: None,
                    carrying_payload_kg: None,
                },
                arms: vec![
                    ArmCapability {
                        name: "left_arm".to_owned(),
                        dof: 7,
                        has_gripper: true,
                        gripper_kind: Some(GripperKind::ParallelJaw),
                        rated_payload_kg: Some(3.0),
                        approx_reach_m: Some(0.72),
                    },
                    ArmCapability {
                        name: "right_arm".to_owned(),
                        dof: 7,
                        has_gripper: true,
                        gripper_kind: Some(GripperKind::ParallelJaw),
                        rated_payload_kg: Some(3.0),
                        approx_reach_m: Some(0.72),
                    },
                ],
                sensors: vec![
                    SensorCapability {
                        name: "wrist_left".to_owned(),
                        kind: SensorKind::RgbCamera,
                        mounted_on: "left_arm".to_owned(),
                    },
                    SensorCapability {
                        name: "wrist_right".to_owned(),
                        kind: SensorKind::RgbCamera,
                        mounted_on: "right_arm".to_owned(),
                    },
                    SensorCapability {
                        name: "chest".to_owned(),
                        kind: SensorKind::RgbdCamera,
                        mounted_on: String::new(),
                    },
                ],
            }
        );

        let openarm_v1 = model("openarm_v1").unwrap().capabilities();
        assert_eq!(openarm_v1.locomotion.kind, LocomotionKind::Fixed);
        assert_eq!(openarm_v1.locomotion.mount, Some(MountKind::FloorStanding));
        assert_eq!(openarm_v1.arms.len(), 2);
        assert_eq!(openarm_v1.arms[0].dof, 7);
        assert_eq!(openarm_v1.arms[0].approx_reach_m, Some(0.81));
        assert!(openarm_v1.sensors.is_empty());

        let so101 = model("so101").unwrap().capabilities();
        assert_eq!(
            so101,
            RobotCapabilities {
                locomotion: LocomotionCapabilities {
                    kind: LocomotionKind::Fixed,
                    mount: Some(MountKind::TableClamped),
                    max_linear_speed_m_s: None,
                    terrain: None,
                    climbs_stairs: None,
                    carrying_payload_kg: None,
                },
                arms: vec![ArmCapability {
                    name: "arm".to_owned(),
                    dof: 5,
                    has_gripper: true,
                    gripper_kind: Some(GripperKind::SingleJaw),
                    rated_payload_kg: Some(0.3),
                    approx_reach_m: Some(0.55),
                }],
                sensors: vec![SensorCapability {
                    name: "wrist".to_owned(),
                    kind: SensorKind::RgbCamera,
                    mounted_on: "arm".to_owned(),
                }],
            }
        );

        let botshare = model("botshare_base").unwrap().capabilities();
        assert_eq!(
            botshare,
            RobotCapabilities {
                locomotion: LocomotionCapabilities {
                    kind: LocomotionKind::WheeledDifferential,
                    mount: None,
                    max_linear_speed_m_s: Some(0.2),
                    terrain: Some(TerrainKind::FlatIndoor),
                    climbs_stairs: Some(false),
                    carrying_payload_kg: Some(30.0),
                },
                arms: Vec::new(),
                sensors: vec![
                    SensorCapability {
                        name: "base_camera".to_owned(),
                        kind: SensorKind::RgbdCamera,
                        mounted_on: String::new(),
                    },
                    SensorCapability {
                        name: "lidar".to_owned(),
                        kind: SensorKind::Lidar2d,
                        mounted_on: String::new(),
                    },
                ],
            }
        );

        let mobile = model("openamrobot_v2").unwrap().capabilities();
        assert_eq!(mobile.arms, openarm_v2.arms);
        assert_eq!(
            mobile.locomotion,
            LocomotionCapabilities {
                carrying_payload_kg: None,
                ..botshare.locomotion
            }
        );
        assert_eq!(mobile.sensors.len(), 5);
        for sensor in botshare.sensors.iter().chain(&openarm_v2.sensors[..2]) {
            assert!(mobile.sensors.contains(sensor), "{sensor:?}");
        }
        assert!(mobile.sensors.contains(&SensorCapability {
            name: "head_camera".to_owned(),
            kind: SensorKind::RgbdCamera,
            mounted_on: "lift".to_owned(),
        }));
    }

    #[test]
    fn sensor_carriers_follow_the_frame_and_the_nearest_group() {
        let mobile = model("openamrobot_v2").unwrap();
        let urdf = mobile
            .urdf()
            .replace(
                r#"<parent link="head_camera_link" />"#,
                r#"<parent link="base_camera_link" />"#,
            )
            .replace(
                r#"<parent link="lidar_link" />"#,
                r#"<parent link="head_camera_link" />"#,
            );
        let srdf = mobile.srdf().replace(r#""lift""#, r#""slide""#);
        let description = RobotDescription::parse(&urdf, &srdf).unwrap();
        let mounts: Vec<_> = description
            .sensor_mounts()
            .map(|(sensor, frame)| (frame, sensor.mounted_on))
            .collect();
        assert_eq!(
            mounts,
            [
                ("base_camera_optical_frame", ""),
                ("head_camera_optical_frame", ""),
                ("wrist_left_optical_frame", "left_arm"),
                ("wrist_right_optical_frame", "right_arm"),
                ("lidar_frame", "slide"),
            ]
            .map(|(frame, carrier)| (frame.to_owned(), carrier.to_owned()))
        );
    }

    #[test]
    fn refuses_unknown_fields_and_invalid_numbers() {
        let openarm = model("openarm_v2").unwrap().description();
        let err = openarm
            .capabilities(
                r#"{
                    locomotion: { kind: "fixed", mount: "floor_standing", extra: 1 },
                    manipulation: { rated_payload_kg_per_arm: 3.0, gripper_kind: "parallel_jaw" },
                }"#,
            )
            .unwrap_err();
        assert!(matches!(err, CapabilitiesError::Parse(_)), "{err}");

        for bad in ["0.0", "-1.0", "NaN", "Infinity"] {
            let err = openarm
                .capabilities(&format!(
                    r#"{{
                        locomotion: {{ kind: "fixed", mount: "floor_standing" }},
                        manipulation: {{ rated_payload_kg_per_arm: {bad}, gripper_kind: "parallel_jaw" }},
                    }}"#
                ))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    CapabilitiesError::NonPositiveNumber {
                        field: "manipulation.rated_payload_kg_per_arm",
                        ..
                    }
                ),
                "{bad}: {err}"
            );
        }

        let botshare = model("botshare_base").unwrap().description();
        for (field, snippet) in [
            (
                "locomotion.max_linear_speed_m_s",
                "max_linear_speed_m_s: 0.0",
            ),
            (
                "locomotion.max_linear_speed_m_s",
                "max_linear_speed_m_s: -0.2",
            ),
            ("locomotion.carrying_payload_kg", "carrying_payload_kg: 0.0"),
            ("locomotion.carrying_payload_kg", "carrying_payload_kg: NaN"),
        ] {
            let err = botshare
                .capabilities(&format!(
                    r#"{{ locomotion: {{ kind: "wheeled_differential", {snippet} }} }}"#
                ))
                .unwrap_err();
            assert!(
                matches!(err, CapabilitiesError::NonPositiveNumber { field: f, .. } if f == field),
                "{snippet}: {err}"
            );
        }
    }

    #[test]
    fn refuses_locomotion_and_manipulation_disagreement_with_urdf_srdf() {
        let openarm = model("openarm_v2").unwrap().description();
        let err = openarm
            .capabilities(
                r#"{
                    locomotion: { kind: "wheeled_differential", max_linear_speed_m_s: 0.5 },
                    manipulation: { rated_payload_kg_per_arm: 3.0, gripper_kind: "parallel_jaw" },
                }"#,
            )
            .unwrap_err();
        assert!(
            matches!(err, CapabilitiesError::LocomotionMismatch { .. }),
            "{err}"
        );

        let err = openarm
            .capabilities(r#"{ locomotion: { kind: "fixed", mount: "floor_standing" } }"#)
            .unwrap_err();
        assert_eq!(
            err,
            CapabilitiesError::ManipulationMismatch {
                declared: false,
                arm_count: 2
            }
        );

        let err = openarm
            .capabilities(
                r#"{
                    locomotion: { kind: "fixed" },
                    manipulation: { rated_payload_kg_per_arm: 3.0, gripper_kind: "parallel_jaw" },
                }"#,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                CapabilitiesError::InvalidLocomotionField {
                    kind: "fixed",
                    field: "mount",
                    ..
                }
            ),
            "{err}"
        );

        let err = openarm
            .capabilities(
                r#"{
                    locomotion: { kind: "fixed", mount: "floor_standing", max_linear_speed_m_s: 1.0 },
                    manipulation: { rated_payload_kg_per_arm: 3.0, gripper_kind: "parallel_jaw" },
                }"#,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                CapabilitiesError::InvalidLocomotionField {
                    kind: "fixed",
                    field: "max_linear_speed_m_s",
                    ..
                }
            ),
            "{err}"
        );

        let err = openarm
            .capabilities(
                r#"{
                    locomotion: { kind: "fixed", mount: "floor_standing" },
                    manipulation: { rated_payload_kg_per_arm: 3.0 },
                }"#,
            )
            .unwrap_err();
        assert!(
            matches!(err, CapabilitiesError::GripperMismatch { .. }),
            "{err}"
        );

        let botshare = model("botshare_base").unwrap().description();
        let err = botshare
            .capabilities(r#"{ locomotion: { kind: "fixed", mount: "floor_standing" } }"#)
            .unwrap_err();
        assert!(
            matches!(err, CapabilitiesError::LocomotionMismatch { .. }),
            "{err}"
        );

        let err = botshare
            .capabilities(r#"{ locomotion: { kind: "legged" } }"#)
            .unwrap_err();
        assert!(
            matches!(err, CapabilitiesError::LocomotionMismatch { .. }),
            "{err}"
        );

        let err = botshare
            .capabilities(
                r#"{
                    locomotion: { kind: "wheeled_differential", max_linear_speed_m_s: 0.2 },
                    manipulation: { rated_payload_kg_per_arm: 1.0, gripper_kind: "parallel_jaw" },
                }"#,
            )
            .unwrap_err();
        assert_eq!(
            err,
            CapabilitiesError::ManipulationMismatch {
                declared: true,
                arm_count: 0
            }
        );

        let err = botshare
            .capabilities(
                r#"{
                    locomotion: { kind: "wheeled_differential", mount: "floor_standing" },
                }"#,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                CapabilitiesError::InvalidLocomotionField {
                    kind: "wheeled_differential",
                    field: "mount",
                    ..
                }
            ),
            "{err}"
        );
    }
}
