//! The lift a description gives ([`RobotDescription::lift`]): the part that carries other
//! parts of the robot, such as its arms, on one prismatic joint along the vertical, as the
//! lift_state contract defines it, read in the frame of the root link, the robot frame,
//! with the named states the SRDF gives its group.

use chain_kinematics::nalgebra::{Unit, Vector3};

use crate::RobotDescription;
use crate::base::{VERTICAL, same};

/// A robot's lift: the SRDF group of one prismatic joint that no arm group holds and that
/// is no end effector's group, the joint hanging from a link that fixed joints alone join
/// to the root link and moving along +z of the root link's frame. The lift carries every
/// link below its joint.
#[derive(Clone, Debug, PartialEq)]
pub struct Lift {
    /// The group's name, the lift's part name.
    pub name: String,
    /// Its prismatic joint.
    pub joint: String,
    /// The lowest position of the joint (m), the lower value of its URDF limit.
    pub lower: f64,
    /// The highest position of the joint (m), the upper value of its URDF limit, above
    /// `lower`.
    pub upper: f64,
    /// The fastest the joint moves (m/s), the velocity of its URDF limit, above 0.
    pub max_velocity: f64,
    /// The largest force of the joint (N), the effort of its URDF limit, above 0.
    pub max_effort: f64,
    /// The states the SRDF gives the group (e.g. "L1000"), each within `lower` and `upper`.
    pub named_states: NamedStates,
}

impl Lift {
    /// The least spacing between adjacent named states (m), above 0; none on a lift with
    /// fewer than two.
    pub fn step_length(&self) -> Option<f64> {
        self.named_states
            .as_slice()
            .windows(2)
            .map(|pair| pair[1].joint_position - pair[0].joint_position)
            .reduce(f64::min)
    }
}

/// A state the SRDF gives a lift's group: its name and the position of the lift's joint
/// (m) it sets.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedState {
    pub name: String,
    pub joint_position: f64,
}

/// A lift's named states, by joint position from lowest to highest, each at a position of
/// its own.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedStates(Vec<NamedState>);

impl NamedStates {
    /// The states `states` by joint position from lowest to highest; two at one position
    /// are refused, naming both.
    fn new(mut states: Vec<NamedState>) -> Result<Self, SharedPosition> {
        states.sort_by(|a, b| a.joint_position.total_cmp(&b.joint_position));
        match states
            .windows(2)
            .find(|pair| pair[0].joint_position == pair[1].joint_position)
        {
            Some([first, second]) => Err(SharedPosition {
                first: first.name.clone(),
                second: second.name.clone(),
                joint_position: first.joint_position,
            }),
            _ => Ok(Self(states)),
        }
    }

    /// The states, by joint position from lowest to highest.
    pub fn as_slice(&self) -> &[NamedState] {
        &self.0
    }
}

/// Two named states of a lift at one joint position.
struct SharedPosition {
    first: String,
    second: String,
    joint_position: f64,
}

/// A group of the SRDF that a lift may be: of the joints it holds, one moves, a prismatic
/// joint that no arm holds, and no end effector names the group.
#[derive(Clone, Debug)]
pub(crate) struct LiftGroup {
    /// The group's name.
    pub(crate) name: String,
    /// Its prismatic joint, an index of the tree.
    pub(crate) joint: usize,
    /// The joint's axis in the joint's frame.
    pub(crate) axis: Unit<Vector3<f64>>,
}

/// Why a description gives no lift it can run.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum LiftError {
    #[error(
        "the groups {first} and {second} of the SRDF are each a lift, a group of one \
         prismatic joint that no arm group holds and that is no end effector's group, and a \
         robot has at most one lift: keep one of them"
    )]
    TwoLifts { first: String, second: String },
    #[error(
        "lift {group}: its joint {joint} hangs from the link {parent}, which the joint \
         {moving} moves; a lift's joint hangs from a link that fixed joints alone join to \
         the root link"
    )]
    OnAMovingLink {
        group: String,
        joint: String,
        parent: String,
        moving: String,
    },
    #[error(
        "lift {group}: its joint {joint} moves along {axis:?} in the root link's frame; a \
         lift moves along +z of the root link's frame: turn the joint's axis or its origin \
         to it"
    )]
    Axis {
        group: String,
        joint: String,
        axis: [f64; 3],
    },
    #[error(
        "lift {group}: its joint {joint} has the limit lower {lower}, upper {upper}, velocity \
         {velocity} and effort {effort}; a lift's limit is finite, its upper above its lower \
         and its velocity and its effort above 0"
    )]
    Limits {
        group: String,
        joint: String,
        lower: f64,
        upper: f64,
        velocity: f64,
        effort: f64,
    },
    #[error(
        "lift {group}: its joint {joint} mimics the joint {leader}; a lift's joint moves of \
         its own: drop its <mimic>"
    )]
    Mimics {
        group: String,
        joint: String,
        leader: String,
    },
    #[error(
        "lift {group}: its named states {first} and {second} both set its joint to \
         {joint_position} m; each named state of a lift stands at a position of its own: \
         remove one of them or move it"
    )]
    SharedPosition {
        group: String,
        first: String,
        second: String,
        joint_position: f64,
    },
}

impl RobotDescription {
    /// The robot's lift: the SRDF group of one prismatic joint that no arm group holds and
    /// that is no end effector's group, with its joint's limits as the URDF's `<limit>`
    /// gives them and the group's states; none for a robot that has no such group. Two
    /// such groups, a joint that hangs from a link a moving joint carries, a joint that
    /// moves other than along +z of the root link's frame, a joint that mimics another, a
    /// limit that is not finite, whose upper is not above its lower or whose velocity or
    /// effort is not above 0, and two states at one position are refused, naming the group
    /// and the cause.
    pub fn lift(&self) -> Result<Option<Lift>, LiftError> {
        let group = match self.lift_groups.as_slice() {
            [] => return Ok(None),
            [group] => group,
            [first, second, ..] => {
                return Err(LiftError::TwoLifts {
                    first: first.name.clone(),
                    second: second.name.clone(),
                });
            }
        };
        let joint = self.tree.joint(group.joint);
        let parent = self.tree.parent_of(group.joint);
        let names = || (group.name.clone(), joint.name.clone());
        let Some(parent_frame) = self.fixed_to_root(parent) else {
            let moving = self
                .tree
                .path_to(parent)
                .into_iter()
                .rev()
                .find(|&above| self.tree.joint(above).placement.kind.is_movable())
                .expect("a link that fixed joints alone do not hold hangs below a moving joint");
            let (group, joint) = names();
            return Err(LiftError::OnAMovingLink {
                group,
                joint,
                parent: self.tree.link(parent).name.clone(),
                moving: self.tree.joint(moving).name.clone(),
            });
        };
        let turned = (parent_frame * joint.placement.origin).rotation * group.axis.into_inner();
        let axis = [turned.x, turned.y, turned.z];
        if !same(axis, VERTICAL) {
            let (group, joint) = names();
            return Err(LiftError::Axis { group, joint, axis });
        }
        let urdf_joint = &self.robot().joints[group.joint];
        if let Some(mimic) = &urdf_joint.mimic {
            let (group, joint) = names();
            return Err(LiftError::Mimics {
                group,
                joint,
                leader: mimic.joint.clone(),
            });
        }
        let limit = &urdf_joint.limit;
        let finite = [limit.lower, limit.upper, limit.velocity, limit.effort]
            .iter()
            .all(|value| value.is_finite());
        if !(finite && limit.upper > limit.lower && limit.velocity > 0.0 && limit.effort > 0.0) {
            let (group, joint) = names();
            return Err(LiftError::Limits {
                group,
                joint,
                lower: limit.lower,
                upper: limit.upper,
                velocity: limit.velocity,
                effort: limit.effort,
            });
        }
        let named_states = NamedStates::new(
            self.states_of(&group.name)
                .map(|(name, values)| {
                    let [joint_position] = values else {
                        unreachable!("a state of the lift's group sets its one joint")
                    };
                    NamedState {
                        name: name.to_owned(),
                        joint_position: *joint_position,
                    }
                })
                .collect(),
        )
        .map_err(|shared| LiftError::SharedPosition {
            group: group.name.clone(),
            first: shared.first,
            second: shared.second,
            joint_position: shared.joint_position,
        })?;
        Ok(Some(Lift {
            name: group.name.clone(),
            joint: joint.name.clone(),
            lower: limit.lower,
            upper: limit.upper,
            max_velocity: limit.velocity,
            max_effort: limit.effort,
            named_states,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A column fixed to the root link `base`, a carriage on the prismatic joint
    /// `lift_joint` 0.5 m up the column along +z, and on the carriage an arm of one
    /// prismatic joint, `slide_joint`, whose hand holds the grasp point and a finger.
    const URDF: &str = r#"<robot name="lifted">
  <link name="base"/><link name="column"/><link name="carriage"/><link name="hand"/>
  <link name="grasp"/><link name="finger"/>
  <joint name="column_joint" type="fixed"><parent link="base"/><child link="column"/></joint>
  <joint name="lift_joint" type="prismatic">
    <origin rpy="0 0 0" xyz="0 0 0.5"/><parent link="column"/><child link="carriage"/>
    <axis xyz="0 0 1"/><limit lower="0" upper="0.35" effort="800" velocity="0.018"/>
  </joint>
  <joint name="slide_joint" type="prismatic">
    <parent link="carriage"/><child link="hand"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="0.2" effort="10" velocity="0.1"/>
  </joint>
  <joint name="grasp_joint" type="fixed"><parent link="hand"/><child link="grasp"/></joint>
  <joint name="finger_joint" type="prismatic">
    <parent link="hand"/><child link="finger"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="0.04" effort="1" velocity="1"/>
  </joint>
</robot>"#;

    /// The arm on the carriage, with a group of its slide's one joint, and its gripper of
    /// one prismatic finger.
    const ARM: &str = r#"<group name="arm"><chain base_link="carriage" tip_link="grasp"/></group>
  <group name="slide"><joint name="slide_joint"/></group>
  <group name="gripper"><joint name="finger_joint"/></group>
  <group_state name="closed" group="gripper"><joint name="finger_joint" value="0"/></group_state>
  <group_state name="open" group="gripper"><joint name="finger_joint" value="0.04"/></group_state>
  <end_effector name="hand" parent_link="grasp" group="gripper"/>"#;

    const LIFT: &str = r#"<group name="lift"><joint name="lift_joint"/></group>"#;

    /// The lift of [`URDF`] edited by `urdf`, with the SRDF groups `groups`.
    fn lift_of(urdf: impl FnOnce(&str) -> String, groups: &str) -> Result<Option<Lift>, LiftError> {
        RobotDescription::parse(
            &urdf(URDF),
            &format!(r#"<robot name="lifted">{groups}</robot>"#),
        )
        .unwrap_or_else(|error| panic!("{error}"))
        .lift()
    }

    /// [`URDF`] with `from` replaced by `to`, which it holds once.
    fn replaced(from: &'static str, to: &'static str) -> impl FnOnce(&str) -> String {
        move |urdf: &str| {
            assert_eq!(
                urdf.matches(from).count(),
                1,
                "the URDF holds {from:?} once"
            );
            urdf.replacen(from, to, 1)
        }
    }

    fn unedited(urdf: &str) -> String {
        urdf.to_owned()
    }

    /// The lift of [`URDF`] as the group `name` gives it.
    fn the_lift(name: &str) -> Lift {
        Lift {
            name: name.to_owned(),
            joint: "lift_joint".to_owned(),
            lower: 0.0,
            upper: 0.35,
            max_velocity: 0.018,
            max_effort: 800.0,
            named_states: NamedStates(Vec::new()),
        }
    }

    /// The lift group with the states `states`, each its name and the position it sets.
    fn lift_with_states(states: &[(&str, &str)]) -> String {
        states
            .iter()
            .map(|(name, value)| {
                format!(
                    r#"<group_state name="{name}" group="lift"><joint name="lift_joint" value="{value}"/></group_state>"#
                )
            })
            .fold(LIFT.to_owned(), |groups, state| groups + &state)
    }

    /// Each named state of `lift`, its name and its position.
    fn named(lift: &Lift) -> Vec<(&str, f64)> {
        lift.named_states
            .as_slice()
            .iter()
            .map(|state| (state.name.as_str(), state.joint_position))
            .collect()
    }

    // A group of one prismatic joint is the lift, with the URDF's limit, whether the group
    // names the joint, its child link or the chain over it; a robot of no such group has
    // none.
    #[test]
    fn a_group_of_one_prismatic_joint_is_the_lift_with_its_urdfs_limit() {
        assert_eq!(lift_of(unedited, LIFT), Ok(Some(the_lift("lift"))));
        let by_link = r#"<group name="column_slide"><link name="carriage"/></group>"#;
        assert_eq!(
            lift_of(unedited, by_link),
            Ok(Some(the_lift("column_slide")))
        );
        let by_chain =
            r#"<group name="mast"><chain base_link="base" tip_link="carriage"/></group>"#;
        assert_eq!(lift_of(unedited, by_chain), Ok(Some(the_lift("mast"))));
        assert_eq!(lift_of(unedited, ""), Ok(None));
    }

    // A prismatic joint that an arm holds is no lift, though a group of it alone holds
    // nothing else, nor is a prismatic finger, its gripper an end effector's group.
    #[test]
    fn a_prismatic_joint_of_an_arm_or_of_its_gripper_is_no_lift() {
        assert_eq!(lift_of(unedited, ARM), Ok(None));
        assert_eq!(
            lift_of(unedited, &format!("{ARM}{LIFT}")),
            Ok(Some(the_lift("lift")))
        );
    }

    // The lift's axis is read in the root link's frame: an axis along x that the joint's
    // origin turns to +z moves the lift up, and one that the column's fixed joint turns
    // downward is refused, naming the group, the joint and the axis.
    #[test]
    fn a_lift_that_moves_off_the_vertical_of_the_root_link_is_refused() {
        let turned_up = |urdf: &str| {
            replaced(r#"<axis xyz="0 0 1"/>"#, r#"<axis xyz="1 0 0"/>"#)(urdf).replacen(
                r#"<origin rpy="0 0 0" xyz="0 0 0.5"/>"#,
                r#"<origin rpy="0 -1.5707963267948966 0" xyz="0 0 0.5"/>"#,
                1,
            )
        };
        assert_eq!(lift_of(turned_up, LIFT), Ok(Some(the_lift("lift"))));
        let sideways = lift_of(
            replaced(r#"<axis xyz="0 0 1"/>"#, r#"<axis xyz="0 1 0"/>"#),
            LIFT,
        )
        .expect_err("a lift along y");
        assert_eq!(
            sideways.to_string(),
            "lift lift: its joint lift_joint moves along [0.0, 1.0, 0.0] in the root link's \
             frame; a lift moves along +z of the root link's frame: turn the joint's axis or \
             its origin to it"
        );
        let upside_down = lift_of(
            replaced(
                r#"<joint name="column_joint" type="fixed">"#,
                r#"<joint name="column_joint" type="fixed"><origin rpy="3.141592653589793 0 0" xyz="0 0 0"/>"#,
            ),
            LIFT,
        )
        .expect_err("a lift turned downward");
        assert!(
            matches!(&upside_down, LiftError::Axis { axis, .. } if same(*axis, [0.0, 0.0, -1.0])),
            "{upside_down}"
        );
    }

    // A lift whose column a moving joint carries is refused, naming the joint that moves.
    #[test]
    fn a_lift_on_a_link_a_moving_joint_carries_is_refused() {
        let turning = replaced(
            r#"<joint name="column_joint" type="fixed"><parent link="base"/><child link="column"/></joint>"#,
            r#"<joint name="column_joint" type="revolute"><parent link="base"/><child link="column"/>
                 <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>"#,
        );
        assert_eq!(
            lift_of(turning, LIFT).map_err(|error| error.to_string()),
            Err(
                "lift lift: its joint lift_joint hangs from the link column, which the joint \
                 column_joint moves; a lift's joint hangs from a link that fixed joints alone \
                 join to the root link"
                    .to_owned()
            )
        );
    }

    // The lift's named states are its group's states alone, by position from lowest to
    // highest whatever the SRDF's order, and its step the least spacing between adjacent
    // ones; a lift of one state or of none has no step.
    #[test]
    fn a_lifts_named_states_run_from_lowest_to_highest_and_its_step_is_their_least_spacing() {
        let groups = format!(
            "{ARM}{}",
            lift_with_states(&[("top", "0.35"), ("bottom", "0"), ("middle", "0.1")])
        );
        let lift = lift_of(unedited, &groups)
            .expect("a lift")
            .expect("the lift group");
        assert_eq!(
            named(&lift),
            [("bottom", 0.0), ("middle", 0.1), ("top", 0.35)]
        );
        assert_eq!(lift.step_length(), Some(0.1));
        let alone = lift_of(unedited, &lift_with_states(&[("middle", "0.1")]))
            .expect("a lift")
            .expect("the lift group");
        assert_eq!(named(&alone), [("middle", 0.1)]);
        assert_eq!(alone.step_length(), None);
        assert_eq!(the_lift("lift").step_length(), None);
    }

    // Two named states at one position are refused, naming both and the position.
    #[test]
    fn two_named_states_of_a_lift_at_one_position_are_refused() {
        let twice = lift_with_states(&[("low", "0.1"), ("high", "0.3"), ("also_low", "0.10")]);
        assert_eq!(
            lift_of(unedited, &twice).map_err(|error| error.to_string()),
            Err(
                "lift lift: its named states low and also_low both set its joint to 0.1 m; each \
                 named state of a lift stands at a position of its own: remove one of them or \
                 move it"
                    .to_owned()
            )
        );
    }

    // A lift whose joint mimics another is refused, naming the joint it follows.
    #[test]
    fn a_lift_whose_joint_mimics_another_is_refused() {
        let following = replaced(
            r#"<axis xyz="0 0 1"/><limit"#,
            r#"<axis xyz="0 0 1"/><mimic joint="slide_joint"/><limit"#,
        );
        assert_eq!(
            lift_of(following, LIFT).map_err(|error| error.to_string()),
            Err(
                "lift lift: its joint lift_joint mimics the joint slide_joint; a lift's joint \
                 moves of its own: drop its <mimic>"
                    .to_owned()
            )
        );
    }

    // Two groups that are each a lift are refused, naming both.
    #[test]
    fn two_lift_groups_are_refused() {
        let twice = format!(r#"{LIFT}<group name="lift_too"><joint name="lift_joint"/></group>"#);
        assert_eq!(
            lift_of(unedited, &twice).map_err(|error| error.to_string()),
            Err(
                "the groups lift and lift_too of the SRDF are each a lift, a group of one \
                 prismatic joint that no arm group holds and that is no end effector's group, \
                 and a robot has at most one lift: keep one of them"
                    .to_owned()
            )
        );
    }

    // A limit that is not finite, whose upper is not above its lower, or whose velocity or
    // effort is not above 0 is refused, naming the limit; a joint with no <limit> reads as
    // one of zeros.
    #[test]
    fn a_lift_whose_limit_is_no_range_of_motion_is_refused() {
        const LIMIT: &str = r#"<limit lower="0" upper="0.35" effort="800" velocity="0.018"/>"#;
        let limits = [
            r#"<limit lower="0" upper="0.35" effort="800" velocity="inf"/>"#,
            r#"<limit lower="0" upper="0.35" effort="NaN" velocity="0.018"/>"#,
            r#"<limit lower="0.2" upper="0.2" effort="800" velocity="0.018"/>"#,
            r#"<limit lower="0" upper="0.35" effort="800" velocity="0"/>"#,
            r#"<limit lower="0" upper="0.35" effort="-1" velocity="0.018"/>"#,
            "",
        ];
        for limit in limits {
            let refused = lift_of(replaced(LIMIT, limit), LIFT).expect_err(limit);
            assert!(
                matches!(refused, LiftError::Limits { .. }),
                "{limit}: {refused}"
            );
        }
        assert_eq!(
            lift_of(replaced(LIMIT, limits[0]), LIFT).map_err(|error| error.to_string()),
            Err(
                "lift lift: its joint lift_joint has the limit lower 0, upper 0.35, velocity \
                 inf and effort 800; a lift's limit is finite, its upper above its lower and \
                 its velocity and its effort above 0"
                    .to_owned()
            )
        );
    }
}
