//! The settings of one run of a workflow revision: each role bound to a robot
//! or to `"auto"`, who attends the run, what the run does on incidents and
//! on a difference from the lock of its bundle, and the stage it starts at. A caller gives them to
//! the workflow director as the arguments of its `run`, and the director
//! gives them back as a plain record, which is no versioned document.

use documents_core::Revision;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};

use crate::names::{Name, NameTag, RobotName};
use crate::refusal::{At, Refusal, Refusals};
use crate::work_cell::{RoleValues, WatchParameter, WorkCell, watch_refusals};
use crate::workflow::Workflow;

/// The workflow revision a run runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowRef {
    pub name: String,
    pub revision: Revision,
}

/// The robot a role binds to: a robot of the fleet listing by its name, or
/// the first present robot that fits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoleBinding {
    Robot(RobotName),
    Auto,
}

const AUTO: &str = "auto";

impl Serialize for RoleBinding {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            RoleBinding::Robot(robot) => robot.serialize(serializer),
            RoleBinding::Auto => serializer.serialize_str(AUTO),
        }
    }
}

impl<'de> Deserialize<'de> for RoleBinding {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<RoleBinding, D::Error> {
        let text = String::deserialize(deserializer)?;
        if text == AUTO {
            return Ok(RoleBinding::Auto);
        }
        RobotName::parse(&text)
            .map(RoleBinding::Robot)
            .map_err(serde::de::Error::custom)
    }
}

/// Who decides on incidents: a person, or only the fallbacks of the
/// workflow. A run whose caller does not say is attended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Attendance {
    #[default]
    Attended,
    Unattended,
}

/// The severity of an anomaly that the monitor reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Low,
    Medium,
    High,
}

/// The member of an allowed contract that looks for anomalies after each
/// call step whose `done_when` holds, and the instance in the stack that
/// serves it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Monitor {
    pub contract: NameTag,
    pub member: Name,
    pub stack_instance: String,
}

/// How a run meets incidents: with no monitor, or with an anomaly monitor
/// and the severities that let an unattended run go on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Incidents {
    #[default]
    None,
    Monitored {
        monitor: Monitor,
        continue_on_severity: BTreeSet<Severity>,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct IncidentFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    monitor: Option<Monitor>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    continue_on_severity: BTreeSet<Severity>,
}

impl Serialize for Incidents {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let fields = match self {
            Incidents::None => IncidentFields {
                monitor: None,
                continue_on_severity: BTreeSet::new(),
            },
            Incidents::Monitored {
                monitor,
                continue_on_severity,
            } => IncidentFields {
                monitor: Some(monitor.clone()),
                continue_on_severity: continue_on_severity.clone(),
            },
        };
        fields.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Incidents {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Incidents, D::Error> {
        let fields = IncidentFields::deserialize(deserializer)?;
        match fields.monitor {
            Some(monitor) => Ok(Incidents::Monitored {
                monitor,
                continue_on_severity: fields.continue_on_severity,
            }),
            None if fields.continue_on_severity.is_empty() => Ok(Incidents::None),
            None => Err(serde::de::Error::custom(
                "`continue_on_severity` needs a `monitor`: the severities are those of its anomalies",
            )),
        }
    }
}

impl Incidents {
    pub fn is_none(&self) -> bool {
        *self == Incidents::None
    }
}

/// What a run does on a difference from the lock of its bundle. A run whose
/// caller does not say refuses each difference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VersionPolicy {
    #[default]
    Refuse,
    Warn,
}

/// The settings of a run, as the record that the director gives and keeps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    pub workflow: WorkflowRef,
    pub roles: BTreeMap<Name, RoleBinding>,
    pub attendance: Attendance,
    /// The assumptions without a check that the caller confirms.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub confirmed: BTreeSet<Name>,
    #[serde(default, skip_serializing_if = "Incidents::is_none")]
    pub incidents: Incidents,
    #[serde(default)]
    pub versions: VersionPolicy,
    /// The measured value of each control and distance parameter of the
    /// work cell, per role for a parameter with one value per role.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub work_cell: WorkCell,
    /// The observations that the director reads through the robots before
    /// the initialization, with those of the bundle.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub watch: BTreeMap<Name, WatchParameter>,
    /// The stage that the run starts at, after a reset of its robots; none
    /// for a run that starts at the first stage with no reset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_stage: Option<Name>,
}

impl RunConfig {
    /// The settings of a run in the JSON5 text of their record.
    pub fn parse(text: &str) -> Result<RunConfig, Refusals> {
        let tree = documents_core::parse(text)?;
        serde_path_to_error::deserialize(tree)
            .map_err(|error| Refusals::one(Refusal::new(At::Document, error.to_string())))
    }

    /// The record of the settings as JSON5 text, which [`RunConfig::parse`]
    /// reads back.
    pub fn to_json5(&self) -> String {
        let tree =
            documents_core::tree_of(self).expect("the settings of a run serialize to a value tree");
        json5::to_string(&tree).expect("a value tree serializes to JSON5")
    }

    /// The settings of a run of `workflow` that binds the roles given and
    /// leaves every other role to `"auto"`, each other setting as a caller
    /// that does not say leaves it: attended, with no confirmation, no
    /// monitor, no work cell value and no watch parameter, refused on a
    /// difference from a lock, and started at the first stage.
    pub fn of_roles(
        workflow: &Workflow,
        roles: BTreeMap<Name, RoleBinding>,
    ) -> Result<RunConfig, Refusals> {
        let unknown: Vec<Refusal> = roles
            .keys()
            .filter(|role| !workflow.roles.contains_key(*role))
            .map(|role| {
                Refusal::new(
                    At::field(format!("roles.{role}")),
                    "is no role of the workflow",
                )
            })
            .collect();
        Refusals::or_ok(unknown, ())?;
        let roles = workflow
            .roles
            .keys()
            .map(|role| {
                let binding = roles.get(role).cloned().unwrap_or(RoleBinding::Auto);
                (role.clone(), binding)
            })
            .collect();
        Ok(RunConfig {
            workflow: WorkflowRef {
                name: workflow.manifest.name.clone(),
                revision: workflow.manifest.revision,
            },
            roles,
            attendance: Attendance::default(),
            confirmed: BTreeSet::new(),
            incidents: Incidents::None,
            versions: VersionPolicy::default(),
            work_cell: WorkCell::new(),
            watch: BTreeMap::new(),
            start_stage: None,
        })
    }
}

/// The settings of a run that fit its workflow: the same name and revision,
/// every role bound and no other, no robot named for two roles, `confirmed`
/// naming only assumptions without a check, a value per role of the work
/// cell only for roles of the workflow, each watch parameter reading
/// observations of the workflow, and `start_stage` naming a stage of the
/// workflow.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub config: RunConfig,
}

impl Run {
    pub fn new(workflow: &Workflow, config: RunConfig) -> Result<Run, Refusals> {
        let mut refusals = binding_refusals(
            workflow,
            &config.workflow,
            &config.roles,
            "name one, or `\"auto\"`",
        );
        refusals.extend(robots_named_twice(config.roles.iter().filter_map(
            |(role, binding)| match binding {
                RoleBinding::Robot(robot) => Some((role, robot)),
                RoleBinding::Auto => None,
            },
        )));
        for name in &config.confirmed {
            let fits = workflow
                .assumptions
                .get(name)
                .is_some_and(|assumption| assumption.check.is_none());
            if !fits {
                refusals.push(Refusal::new(
                    At::field("confirmed"),
                    format!("names `{name}`, which is no assumption without a `check`"),
                ));
            }
        }
        refusals.extend(work_cell_role_refusals(
            workflow,
            "work_cell",
            &config.work_cell,
        ));
        refusals.extend(watch_refusals(
            workflow,
            "watch",
            config
                .watch
                .iter()
                .map(|(name, watch)| (name, &watch.observation)),
        ));
        if let Some(stage) = &config.start_stage
            && workflow.stage_index(stage.as_str()).is_none()
        {
            let ids: Vec<String> = workflow
                .stages
                .iter()
                .map(|stage| format!("`{}`", stage.id))
                .collect();
            refusals.push(Refusal::new(
                At::field("start_stage"),
                format!(
                    "names `{stage}`, which is no stage of the workflow; name one of {}",
                    ids.join(", ")
                ),
            ));
        }
        Refusals::or_ok(refusals, Run { config })
    }
}

/// The refusals of settings that name the revision `named` of `workflow`
/// and bind `roles`: another name or revision, then the refusals of the
/// roles ([`role_refusals`]).
pub fn binding_refusals<T>(
    workflow: &Workflow,
    named: &WorkflowRef,
    roles: &BTreeMap<Name, T>,
    hint: &str,
) -> Vec<Refusal> {
    let mut refusals = Vec::new();
    if named.name != workflow.manifest.name || named.revision != workflow.manifest.revision {
        refusals.push(Refusal::new(
            At::field("workflow"),
            format!(
                "names `{}` revision {}, and the workflow is `{}` revision {}",
                named.name, named.revision, workflow.manifest.name, workflow.manifest.revision
            ),
        ));
    }
    refusals.extend(role_refusals(workflow, roles, hint));
    refusals
}

/// The refusals of `roles`, which bind the roles of `workflow`: a role of
/// the workflow that they leave out (with `hint` to bind it), and a role
/// that is not of the workflow.
pub(crate) fn role_refusals<T>(
    workflow: &Workflow,
    roles: &BTreeMap<Name, T>,
    hint: &str,
) -> Vec<Refusal> {
    let mut refusals = Vec::new();
    for role in workflow.roles.keys() {
        if !roles.contains_key(role) {
            refusals.push(Refusal::new(
                At::field("roles"),
                format!("binds no robot to the role `{role}`; {hint}"),
            ));
        }
    }
    for role in roles.keys() {
        if !workflow.roles.contains_key(role) {
            refusals.push(Refusal::new(
                At::field(format!("roles.{role}")),
                "is no role of the workflow",
            ));
        }
    }
    refusals
}

/// The refusal of each value per role of `work_cell` whose role is no role
/// of `workflow`, at `field.<parameter>.<role>`.
pub(crate) fn work_cell_role_refusals(
    workflow: &Workflow,
    field: &str,
    work_cell: &WorkCell,
) -> Vec<Refusal> {
    work_cell
        .iter()
        .filter_map(|(name, values)| match values {
            RoleValues::PerRole(per_role) => Some((name, per_role)),
            RoleValues::Single(_) => None,
        })
        .flat_map(|(name, per_role)| {
            per_role
                .keys()
                .filter(|role| !workflow.roles.contains_key(*role))
                .map(move |role| {
                    Refusal::new(
                        At::field(format!("{field}.{name}.{role}")),
                        "is no role of the workflow",
                    )
                })
        })
        .collect()
}

/// The refusal of each role that names a robot that a role before it, in
/// the order of `roles`, names too: one robot takes one role. A run and the
/// check of a binding refuse each.
pub fn robots_named_twice<'a>(
    roles: impl IntoIterator<Item = (&'a Name, &'a RobotName)>,
) -> Vec<Refusal> {
    let mut bound: BTreeMap<&RobotName, &Name> = BTreeMap::new();
    roles
        .into_iter()
        .filter_map(|(role, robot)| match bound.get(robot) {
            Some(earlier) => Some(Refusal::new(
                At::field(format!("roles.{role}")),
                format!("`{robot}` is the robot of the role `{earlier}` too: name another robot for each role"),
            )),
            None => {
                bound.insert(robot, role);
                None
            }
        })
        .collect()
}

/// The start of the name of each lease that the workflow director takes for
/// a run.
const RUN_LEASE: &str = "run ";

/// The name of the leases that the workflow director takes for the run
/// `run`: "run r7" for the run r7.
pub fn run_lease_name(run: &str) -> String {
    format!("{RUN_LEASE}{run}")
}

/// The run whose leases bear the name `name`, as [`run_lease_name`] writes
/// it: an id `r<N>`; none for the name of any other lease.
pub fn run_of_lease_name(name: &str) -> Option<&str> {
    name.strip_prefix(RUN_LEASE).filter(|run| {
        run.strip_prefix('r')
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn workflow() -> Workflow {
        let home = |id: &str| json!({ "tree": { "id": id, "timeout_s": 30, "call": { "member": "postures.move_to_home" } } });
        let text = json!({
            "workflow_schema": "workflow/v1",
            "manifest": { "name": "home", "revision": 1 },
            "task": { "objective": "Go home" },
            "contracts": { "postures": "postures:v1" },
            "roles": { "arm": {}, "helper": {} },
            "assumptions": {
                "clean": { "says": "The pan is clean" },
                "near": { "says": "The table is near", "check": "true" },
            },
            "success": "true",
            "stages": [{
                "id": "home",
                "label": "Move each robot to its home posture",
                "actions": { "arm": home("home"), "helper": home("home") },
            }],
        });
        Workflow::parse(&text.to_string()).unwrap()
    }

    fn name(text: &str) -> Name {
        Name::parse(text).unwrap()
    }

    fn robot(text: &str) -> RoleBinding {
        RoleBinding::Robot(RobotName::parse(text).unwrap())
    }

    /// The settings of `text`, the JSON5 text of their record without the
    /// workflow, of the revision 1 of `home`.
    fn config(text: &str) -> Result<RunConfig, Refusals> {
        RunConfig::parse(&format!(
            "{{ workflow: {{ name: \"home\", revision: 1 }}, {text} }}"
        ))
    }

    #[test]
    fn each_role_that_names_a_robot_of_an_earlier_role_is_refused() {
        let pair = |role: &str, robot: &str| (name(role), RobotName::parse(robot).unwrap());
        let roles = BTreeMap::from([
            pair("left", "alpha"),
            pair("right", "alpha"),
            pair("spare", "alpha"),
            pair("tool", "beta"),
        ]);
        let refused: Vec<String> = robots_named_twice(&roles)
            .iter()
            .map(Refusal::to_string)
            .collect();
        assert_eq!(
            refused,
            [
                "roles.right: `alpha` is the robot of the role `left` too: name another robot for each role",
                "roles.spare: `alpha` is the robot of the role `left` too: name another robot for each role",
            ]
        );
        let apart = BTreeMap::from([pair("left", "alpha"), pair("right", "beta")]);
        assert!(robots_named_twice(&apart).is_empty());
    }

    #[test]
    fn the_lease_name_of_a_run_reads_back_as_its_run() {
        for run in ["r1", "r7", "r1024"] {
            assert_eq!(run_of_lease_name(&run_lease_name(run)), Some(run));
        }
        assert_eq!(run_lease_name("r7"), "run r7");
        for other in [
            "run ", "run r", "run 7", "run r7 ", "run r7a", "run  r7", "lease r7", "r7", "",
        ] {
            assert_eq!(run_of_lease_name(other), None, "{other:?}");
        }
    }

    #[test]
    fn roles_given_bind_and_the_others_take_auto_with_each_default() {
        let workflow = workflow();
        let roles = BTreeMap::from([(name("arm"), robot("alpha"))]);
        let config = RunConfig::of_roles(&workflow, roles).unwrap();
        assert_eq!(config.roles[&name("arm")], robot("alpha"));
        assert_eq!(config.roles[&name("helper")], RoleBinding::Auto);
        assert_eq!(config.attendance, Attendance::Attended);
        assert_eq!(config.versions, VersionPolicy::Refuse);
        let text = config.to_json5();
        assert!(text.contains("helper: \"auto\""), "{text}");
        assert!(!text.contains("workflow_schema"), "{text}");
        assert_eq!(RunConfig::parse(&text).unwrap(), config);
        assert!(Run::new(&workflow, config).is_ok());
        let stranger = BTreeMap::from([(name("visitor"), RoleBinding::Auto)]);
        assert_eq!(
            RunConfig::of_roles(&workflow, stranger)
                .unwrap_err()
                .to_string(),
            "roles.visitor: is no role of the workflow"
        );
    }

    #[test]
    fn the_record_of_the_settings_is_no_versioned_document() {
        let refused =
            config(r#"workflow_schema: "workflow/v1", roles: {}, attendance: "attended""#)
                .unwrap_err()
                .to_string();
        assert!(
            refused.contains("unknown field `workflow_schema`"),
            "{refused}"
        );
    }

    #[test]
    fn settings_that_do_not_fit_their_workflow_are_refused_by_each_rule() {
        let workflow = workflow();
        let text = r#"{ workflow: { name: "home", revision: 2 },
            roles: { arm: "alpha", visitor: "beta" }, attendance: "attended", confirmed: ["near"] }"#;
        let refused = Run::new(&workflow, RunConfig::parse(text).unwrap())
            .unwrap_err()
            .to_string();
        for part in ["revision 2", "the role `helper`", "roles.visitor", "`near`"] {
            assert!(refused.contains(part), "{part}: {refused}");
        }
        let twice = config(r#"roles: { arm: "alpha", helper: "alpha" }, attendance: "attended""#);
        let refused = Run::new(&workflow, twice.unwrap()).unwrap_err().to_string();
        assert!(
            refused.contains("roles.helper: `alpha` is the robot of the role `arm` too: name another robot for each role"),
            "{refused}"
        );
        let both_auto = config(r#"roles: { arm: "auto", helper: "auto" }, attendance: "attended""#);
        assert!(Run::new(&workflow, both_auto.unwrap()).is_ok());
        let monitorless = config(
            r#"roles: { arm: "auto", helper: "auto" }, attendance: "unattended", incidents: { continue_on_severity: ["low"] }"#,
        );
        assert!(
            monitorless
                .unwrap_err()
                .to_string()
                .contains("needs a `monitor`")
        );
    }

    #[test]
    fn settings_give_their_work_cell_and_watch_and_write_them_back() {
        let workflow = workflow();
        let given = config(
            r#"roles: { arm: "alpha", helper: "beta" }, attendance: "unattended",
            work_cell: { belt_speed_mps: 0.2, belt_top_above_base_m: { arm: 0.18, helper: 0.21 } }"#,
        )
        .unwrap();
        let top = &given.work_cell[&name("belt_top_above_base_m")];
        assert_eq!(
            *top,
            RoleValues::PerRole(BTreeMap::from([
                (name("arm"), 0.18),
                (name("helper"), 0.21)
            ]))
        );
        assert_eq!(RunConfig::parse(&given.to_json5()).unwrap(), given);
        assert!(Run::new(&workflow, given).is_ok());
        let plain = config(r#"roles: { arm: "alpha", helper: "beta" }, attendance: "attended""#);
        let written = plain.unwrap().to_json5();
        assert!(
            !written.contains("work_cell") && !written.contains("watch"),
            "{written}"
        );
    }

    #[test]
    fn a_work_cell_value_of_another_role_or_a_watch_of_another_observation_is_refused() {
        let workflow = workflow();
        let given = config(
            r#"roles: { arm: "alpha", helper: "beta" }, attendance: "attended",
            work_cell: { belt_top_above_base_m: { arm: 0.18, courier: 0.2 } },
            watch: { loose_items_at_start: { unit: "items", observation: "loose.count" } }"#,
        );
        let refused: Vec<String> = Run::new(&workflow, given.unwrap())
            .unwrap_err()
            .iter()
            .map(Refusal::to_string)
            .collect();
        assert_eq!(
            refused,
            [
                "work_cell.belt_top_above_base_m.courier: is no role of the workflow",
                "watch.loose_items_at_start: reads `loose`, which is no observation of the workflow",
            ]
        );
        let blank_unit = config(
            r#"roles: { arm: "alpha", helper: "beta" }, attendance: "attended",
            watch: { loose: { unit: "", observation: "loose.count" } }"#,
        );
        assert!(
            blank_unit
                .unwrap_err()
                .to_string()
                .contains("the unit is blank"),
        );
    }

    #[test]
    fn a_start_stage_of_the_workflow_reads_and_writes_back_and_another_is_refused() {
        let workflow = workflow();
        let given = config(
            r#"roles: { arm: "alpha", helper: "beta" }, attendance: "unattended", start_stage: "home""#,
        )
        .unwrap();
        assert_eq!(given.start_stage, Some(name("home")));
        assert_eq!(RunConfig::parse(&given.to_json5()).unwrap(), given);
        assert!(Run::new(&workflow, given).is_ok());
        let plain =
            config(r#"roles: { arm: "alpha", helper: "beta" }, attendance: "attended""#).unwrap();
        assert_eq!(plain.start_stage, None);
        assert!(!plain.to_json5().contains("start_stage"));
        let elsewhere = config(
            r#"roles: { arm: "alpha", helper: "beta" }, attendance: "attended", start_stage: "away""#,
        );
        assert_eq!(
            Run::new(&workflow, elsewhere.unwrap())
                .unwrap_err()
                .to_string(),
            "start_stage: names `away`, which is no stage of the workflow; name one of `home`"
        );
    }
}
