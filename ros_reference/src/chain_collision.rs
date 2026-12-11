//! The collision geometry of an arm. The reference is MoveIt: its robot model names the
//! links with collision geometry that the arm carries, its robot state, posed at each
//! configuration of the arm, gives the global transform of each carried link, and CHOMP's
//! collision checker gives the collision spheres of each carried link at each of the
//! scenario's sphere paddings.

use crate::{Kind, LinkPose, Robot, read_reference, read_robot, read_scenario, scenario_names};
use robot_description::Arm;
use serde::Deserialize;

/// The `kind` of a chain collision scenario and of its reference output, which refuses
/// every other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "chain_collision")]
    ChainCollision,
}

/// A robot, the paddings of its links' collision spheres, and the arms of it to pose.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    /// The robot's model directory, relative to the repository root.
    description: String,
    /// The paddings, in meters, that CHOMP's collision checker grows each link's bodies
    /// by before it places their collision spheres.
    sphere_paddings: Vec<f64>,
    arms: Vec<ArmPosed>,
}

/// The arm `name` of the description, and the configurations to pose it at, each with
/// its positions in the order of the arm's joints.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmPosed {
    name: String,
    configurations: Vec<Posed>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Posed {
    positions: Vec<f64>,
}

/// For each arm of the scenario, in its order, and each of its configurations: the global
/// transform of each link the arm carries, in the order of the links.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    arms: Vec<ArmOutput>,
}

/// An arm's output: the links with collision geometry that MoveIt's arm carries, their
/// collision spheres, and one output per configuration.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmOutput {
    name: String,
    links: Vec<String>,
    spheres: Vec<Vec<Vec<Sphere>>>,
    configurations: Vec<PosedOutput>,
}

/// A collision sphere of a link, its center in the link's frame.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sphere {
    pub center: [f64; 3],
    pub radius: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PosedOutput {
    links: Vec<LinkPose>,
}

/// A chain collision scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub robot: Robot,
    pub sphere_paddings: Vec<f64>,
    pub arms: Vec<ArmCase>,
}

/// An arm of the robot, the chain from the URDF root to its grasp link that its joints
/// drive in their order, which carries `links`, the links with collision geometry that
/// MoveIt's arm carries.
pub struct ArmCase {
    pub arm: Arm,
    pub links: Vec<String>,
    /// For each sphere padding, in its order, the collision spheres of each link, in the
    /// order of the links.
    pub spheres: Vec<Vec<Vec<Sphere>>>,
    pub configurations: Vec<Configuration>,
}

/// One configuration of an arm, and the pose MoveIt gives each link the arm carries at it.
pub struct Configuration {
    /// One position per joint of the arm, in its order.
    pub positions: Vec<f64>,
    /// The pose of each link the arm carries, in the order of its links.
    pub links: Vec<LinkPose>,
}

impl Cases {
    /// Every chain collision scenario under `scenarios/`, in the order of their names,
    /// each paired with its reference output: each arm's output holds the spheres of each
    /// link for each sphere padding, and one output per arm and per configuration, which
    /// holds one pose per carried link.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::ChainCollision)
            .into_iter()
            .map(Self::load)
            .collect()
    }

    fn load(name: String) -> Self {
        let Scenario {
            kind: ThisKind::ChainCollision,
            description,
            sphere_paddings,
            arms,
        } = read_scenario(&name);
        let robot = read_robot(&name, &description);
        let Reference {
            kind: ThisKind::ChainCollision,
            arms: outputs,
        } = read_reference(&name);
        assert_eq!(arms.len(), outputs.len(), "{name}: one output per arm");
        let arms = arms
            .into_iter()
            .zip(outputs)
            .map(|(posed, output)| {
                let arm = robot.arm(&name, &posed.name);
                pair(&name, sphere_paddings.len(), arm, posed, output)
            })
            .collect();
        Cases {
            name,
            robot,
            sphere_paddings,
            arms,
        }
    }
}

/// The arm `arm` of the scenario `name`, posed as `posed`, paired with its output: one
/// set of spheres per sphere padding of the scenario's `sphere_paddings`.
fn pair(
    name: &str,
    sphere_paddings: usize,
    arm: Arm,
    posed: ArmPosed,
    output: ArmOutput,
) -> ArmCase {
    let context = format!("{name} {}", arm.name);
    assert_eq!(
        arm.name, output.name,
        "{context}: the arms are in one order"
    );
    let links = output.links;
    assert_eq!(
        output.spheres.len(),
        sphere_paddings,
        "{context}: one set of spheres per sphere padding"
    );
    for spheres in &output.spheres {
        assert_eq!(
            spheres.len(),
            links.len(),
            "{context}: the spheres of each carried link"
        );
    }
    assert_eq!(
        posed.configurations.len(),
        output.configurations.len(),
        "{context}: one output per configuration"
    );
    let configurations = posed
        .configurations
        .into_iter()
        .zip(output.configurations)
        .enumerate()
        .map(|(index, (posed, output))| {
            let context = format!("{context} configuration {index}");
            assert_eq!(
                posed.positions.len(),
                arm.joints.len(),
                "{context}: one position per joint"
            );
            let linked: Vec<&str> = output.links.iter().map(|pose| pose.link.as_str()).collect();
            assert_eq!(linked, links, "{context}: one pose per carried link");
            Configuration {
                positions: posed.positions,
                links: output.links,
            }
        })
        .collect();
    ArmCase {
        arm,
        links,
        spheres: output.spheres,
        configurations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SO-101's arm, and its zero configuration.
    fn so101_arm() -> (Arm, ArmPosed) {
        let arm = robot_description::model("so101")
            .expect("a bundled model")
            .description()
            .arms()[0]
            .clone();
        let posed = ArmPosed {
            name: arm.name.clone(),
            configurations: vec![Posed {
                positions: vec![0.0; arm.joints.len()],
            }],
        };
        (arm, posed)
    }

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let scenario = |kind: &str| {
            format!(
                r#"{{"kind": "{kind}", "description": "d", "sphere_paddings": [], "arms": []}}"#
            )
        };
        assert!(serde_json::from_str::<Scenario>(&scenario("forward_kinematics")).is_err());
        assert!(serde_json::from_str::<Scenario>(&scenario("chain_collision")).is_ok());
    }

    #[test]
    #[should_panic(expected = "one pose per carried link")]
    fn an_output_missing_a_pose_does_not_pair() {
        let (arm, posed) = so101_arm();
        let output = ArmOutput {
            name: arm.name.clone(),
            links: vec!["l".into()],
            spheres: vec![],
            configurations: vec![PosedOutput { links: vec![] }],
        };
        pair("scenario", 0, arm, posed, output);
    }

    #[test]
    fn every_chain_collision_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a chain collision scenario"
        );
        for cases in scenarios {
            assert!(!cases.arms.is_empty(), "{} names an arm", cases.name);
            for arm in &cases.arms {
                assert!(
                    !arm.configurations.is_empty(),
                    "{} {} holds a configuration",
                    cases.name,
                    arm.arm.name
                );
            }
        }
    }
}
