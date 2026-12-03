//! The settings of a run and of a trial as a caller gives them: the
//! arguments of `run` and of `trial` of the workflow director. An argument
//! whose keys are names of a workflow (`roles`, `work_cell` and `watch`) is
//! JSON5 text, since the message format of a contract has no type for an
//! object with such keys.

use documents_core::{Manifest, Revision};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, BTreeSet};

use crate::names::{Name, RobotName};
use crate::refusal::{At, Refusal, Refusals};
use crate::run::{Attendance, Incidents, RoleBinding, RunConfig, VersionPolicy, WorkflowRef};
use crate::trial::TrialConfig;
use crate::work_cell::{WatchParameter, WorkCell};
use crate::workflow::Workflow;

/// The arguments of a run: each one optional.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunArguments {
    /// JSON5 text of an object from each role to a robot name or `"auto"`.
    pub roles: Option<String>,
    pub attendance: Option<Attendance>,
    pub versions: Option<VersionPolicy>,
    /// The assumptions without a check that the caller confirms.
    pub confirmed: Option<Vec<String>>,
    pub incidents: Option<Incidents>,
    /// JSON5 text of the work cell block.
    pub work_cell: Option<String>,
    /// JSON5 text of an object from each watch parameter to
    /// `{ unit, observation }`.
    pub watch: Option<String>,
}

/// The arguments of a trial.
#[derive(Clone, Debug, PartialEq)]
pub struct TrialArguments {
    pub name: String,
    pub revision: u32,
    /// JSON5 text of an object from each role to a robot name.
    pub roles: String,
    /// The number of runs that count.
    pub runs: u32,
    /// JSON5 text of the work cell block.
    pub work_cell: Option<String>,
    pub incidents: Option<Incidents>,
}

impl RunConfig {
    /// The settings of a run of `workflow` from the arguments of its caller.
    /// A role that `roles` leaves out takes `"auto"`, and a run whose caller
    /// leaves the argument out is attended, confirms nothing, has no monitor,
    /// no work cell value and no watch parameter, and refuses a difference
    /// from a lock. Each refusal names its argument.
    pub fn of_arguments(
        workflow: &Workflow,
        arguments: &RunArguments,
    ) -> Result<RunConfig, Refusals> {
        let mut refusals = Vec::new();
        let roles: BTreeMap<Name, RoleBinding> =
            taken(of_text("roles", arguments.roles.as_deref()), &mut refusals);
        let work_cell: WorkCell = taken(
            of_text("work_cell", arguments.work_cell.as_deref()),
            &mut refusals,
        );
        let watch: BTreeMap<Name, WatchParameter> =
            taken(of_text("watch", arguments.watch.as_deref()), &mut refusals);
        let confirmed = taken(
            confirmed_of(arguments.confirmed.as_deref().unwrap_or_default()),
            &mut refusals,
        );
        Refusals::or_ok(refusals, ())?;
        Ok(RunConfig {
            attendance: arguments.attendance.unwrap_or_default(),
            confirmed,
            incidents: arguments.incidents.clone().unwrap_or_default(),
            versions: arguments.versions.unwrap_or_default(),
            work_cell,
            watch,
            ..RunConfig::of_roles(workflow, roles)?
        })
    }

    /// The arguments that give these settings to a run of their workflow.
    pub fn arguments(&self) -> RunArguments {
        RunArguments {
            roles: Some(text_of(&self.roles)),
            attendance: Some(self.attendance),
            versions: Some(self.versions),
            confirmed: (!self.confirmed.is_empty())
                .then(|| self.confirmed.iter().map(Name::to_string).collect()),
            incidents: (!self.incidents.is_none()).then(|| self.incidents.clone()),
            work_cell: (!self.work_cell.is_empty()).then(|| text_of(&self.work_cell)),
            watch: (!self.watch.is_empty()).then(|| text_of(&self.watch)),
        }
    }
}

impl TrialConfig {
    /// The settings of a trial of `workflow`, the workflow of its bundle,
    /// from the arguments of its caller. Each refusal names its argument.
    pub fn of_arguments(
        workflow: &Workflow,
        arguments: &TrialArguments,
    ) -> Result<TrialConfig, Refusals> {
        let mut refusals = Vec::new();
        if arguments.name.trim().is_empty() {
            refusals.push(Refusal::new(
                At::field("name"),
                documents_core::Error::BlankName.to_string(),
            ));
        }
        let revision = Revision::new(arguments.revision).unwrap_or_else(|| {
            refusals.push(Refusal::new(
                At::field("revision"),
                documents_core::Error::ZeroRevision.to_string(),
            ));
            Revision::FIRST
        });
        let roles: BTreeMap<Name, RobotName> =
            taken(of_text("roles", Some(&arguments.roles)), &mut refusals);
        let work_cell: WorkCell = taken(
            of_text("work_cell", arguments.work_cell.as_deref()),
            &mut refusals,
        );
        Refusals::or_ok(refusals, ())?;
        Ok(TrialConfig {
            manifest: Manifest {
                name: arguments.name.clone(),
                revision,
            },
            workflow: WorkflowRef {
                name: workflow.manifest.name.clone(),
                revision: workflow.manifest.revision,
            },
            roles,
            work_cell,
            incidents: arguments.incidents.clone().unwrap_or_default(),
            runs: arguments.runs,
        })
    }

    /// The arguments that give these settings to a trial of their bundle.
    pub fn arguments(&self) -> TrialArguments {
        TrialArguments {
            name: self.manifest.name.clone(),
            revision: self.manifest.revision.get(),
            roles: text_of(&self.roles),
            runs: self.runs,
            work_cell: (!self.work_cell.is_empty()).then(|| text_of(&self.work_cell)),
            incidents: (!self.incidents.is_none()).then(|| self.incidents.clone()),
        }
    }
}

/// The value of the argument `field` from its JSON5 text, or the default of
/// an argument that the caller leaves out.
fn of_text<T: DeserializeOwned + Default>(field: &str, text: Option<&str>) -> Result<T, Refusal> {
    let Some(text) = text else {
        return Ok(T::default());
    };
    let refused = |reason: String| Refusal::new(At::field(field), reason);
    let tree = documents_core::parse(text).map_err(|error| refused(error.to_string()))?;
    serde_path_to_error::deserialize(tree).map_err(|error| refused(error.to_string()))
}

/// The JSON5 text of the argument that gives `value`.
fn text_of<T: Serialize>(value: &T) -> String {
    let tree = documents_core::tree_of(value).expect("an argument serializes to a value tree");
    json5::to_string(&tree).expect("a value tree serializes to JSON5")
}

/// The names of the argument `confirmed`.
fn confirmed_of(names: &[String]) -> Result<BTreeSet<Name>, Refusal> {
    names
        .iter()
        .map(|name| Name::parse(name))
        .collect::<Result<BTreeSet<Name>, _>>()
        .map_err(|error| Refusal::new(At::field("confirmed"), error.to_string()))
}

/// The value that `read` gives, or its default once its refusal is in
/// `refusals`.
fn taken<T: Default>(read: Result<T, Refusal>, refusals: &mut Vec<Refusal>) -> T {
    read.unwrap_or_else(|refusal| {
        refusals.push(refusal);
        T::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::Bundle;
    use crate::lock::Lock;
    use crate::run::{Monitor, Run, Severity};
    use crate::trial::Trial;
    use crate::work_cell::RoleValues;

    fn name(text: &str) -> Name {
        Name::parse(text).unwrap()
    }

    fn robot(text: &str) -> RobotName {
        RobotName::parse(text).unwrap()
    }

    fn workflow() -> Workflow {
        let home = |id: &str| serde_json::json!({ "tree": { "id": id, "timeout_s": 30, "call": { "member": "postures.move_to_home" } } });
        let text = serde_json::json!({
            "workflow_schema": "workflow/v1",
            "manifest": { "name": "home", "revision": 2 },
            "task": { "objective": "Go home" },
            "contracts": { "postures": "postures:v1" },
            "roles": { "arm": {}, "helper": {} },
            "observations": { "posture": { "member": "postures.current", "role": "arm" } },
            "assumptions": {
                "table_clear": { "says": "Nothing is on the table" },
                "at_home": { "says": "The arm is near its home", "check": "posture.near_home" },
            },
            "success": "true",
            "stages": [{
                "id": "home",
                "label": "Go home",
                "actions": { "arm": home("arm_home"), "helper": home("helper_home") },
            }],
        });
        Workflow::parse(&text.to_string()).unwrap()
    }

    fn monitored() -> Incidents {
        Incidents::Monitored {
            monitor: Monitor {
                contract: crate::names::NameTag::parse("anomaly_monitor:v1").unwrap(),
                member: name("look"),
                stack_instance: "monitor_inst".to_owned(),
            },
            continue_on_severity: BTreeSet::from([Severity::Low]),
        }
    }

    fn texts(refusals: Refusals) -> Vec<String> {
        refusals.iter().map(Refusal::to_string).collect()
    }

    #[test]
    fn a_run_with_no_argument_is_attended_binds_each_role_to_auto_and_refuses_a_difference() {
        let workflow = workflow();
        let config = RunConfig::of_arguments(&workflow, &RunArguments::default()).unwrap();
        assert_eq!(
            config,
            RunConfig::of_roles(&workflow, BTreeMap::new()).unwrap()
        );
        assert_eq!(config.attendance, Attendance::Attended);
        assert_eq!(config.versions, VersionPolicy::Refuse);
        assert_eq!(
            config.roles,
            BTreeMap::from([
                (name("arm"), RoleBinding::Auto),
                (name("helper"), RoleBinding::Auto)
            ])
        );
    }

    #[test]
    fn each_argument_of_a_run_gives_its_setting_and_the_settings_give_the_arguments_back() {
        let workflow = workflow();
        let arguments = RunArguments {
            roles: Some(r#"{ arm: "alpha" }"#.to_owned()),
            attendance: Some(Attendance::Unattended),
            versions: Some(VersionPolicy::Warn),
            confirmed: Some(vec!["table_clear".to_owned()]),
            incidents: Some(monitored()),
            work_cell: Some("{ belt_speed: 0.2, reach: { arm: 0.4, helper: 0.5 } }".to_owned()),
            watch: Some(
                r#"{ loose_items: { unit: "items", observation: "posture.count" } }"#.to_owned(),
            ),
        };
        let config = RunConfig::of_arguments(&workflow, &arguments).unwrap();
        assert_eq!(config.workflow.name, "home");
        assert_eq!(config.workflow.revision.get(), 2);
        assert_eq!(
            config.roles,
            BTreeMap::from([
                (name("arm"), RoleBinding::Robot(robot("alpha"))),
                (name("helper"), RoleBinding::Auto)
            ])
        );
        assert_eq!(config.attendance, Attendance::Unattended);
        assert_eq!(config.versions, VersionPolicy::Warn);
        assert_eq!(config.confirmed, BTreeSet::from([name("table_clear")]));
        assert_eq!(config.incidents, monitored());
        assert_eq!(
            config.work_cell[&name("belt_speed")],
            RoleValues::Single(0.2)
        );
        assert_eq!(
            config.work_cell[&name("reach")],
            RoleValues::PerRole(BTreeMap::from([(name("arm"), 0.4), (name("helper"), 0.5)]))
        );
        assert_eq!(config.watch[&name("loose_items")].unit, "items");
        assert!(Run::new(&workflow, config.clone()).is_ok());
        assert_eq!(
            RunConfig::of_arguments(&workflow, &config.arguments()).unwrap(),
            config
        );
        let plain = RunConfig::of_roles(&workflow, BTreeMap::new()).unwrap();
        let given = plain.arguments();
        assert_eq!(
            (
                &given.confirmed,
                &given.incidents,
                &given.work_cell,
                &given.watch
            ),
            (&None, &None, &None, &None)
        );
        assert_eq!(RunConfig::of_arguments(&workflow, &given).unwrap(), plain);
    }

    #[test]
    fn an_argument_of_a_run_that_does_not_read_is_refused_at_its_name() {
        let workflow = workflow();
        let arguments = RunArguments {
            roles: Some("{ arm: 4 }".to_owned()),
            confirmed: Some(vec!["Table Clear".to_owned()]),
            work_cell: Some("[".to_owned()),
            watch: Some(r#"{ loose_items: { unit: "items" } }"#.to_owned()),
            ..RunArguments::default()
        };
        let refused = texts(RunConfig::of_arguments(&workflow, &arguments).unwrap_err());
        let places: Vec<&str> = refused
            .iter()
            .map(|refusal| refusal.split(':').next().unwrap())
            .collect();
        assert_eq!(
            places,
            ["roles", "work_cell", "watch", "confirmed"],
            "{refused:?}"
        );
        assert!(refused[0].starts_with("roles: arm: "), "{refused:?}");
        assert!(
            refused[2].contains("missing field `observation`"),
            "{refused:?}"
        );
        let stranger = RunArguments {
            roles: Some(r#"{ visitor: "alpha" }"#.to_owned()),
            ..RunArguments::default()
        };
        assert_eq!(
            texts(RunConfig::of_arguments(&workflow, &stranger).unwrap_err()),
            ["roles.visitor: is no role of the workflow"]
        );
    }

    fn trial_arguments() -> TrialArguments {
        TrialArguments {
            name: "home_on_the_line".to_owned(),
            revision: 3,
            roles: r#"{ arm: "alpha", helper: "bravo" }"#.to_owned(),
            runs: 20,
            work_cell: Some("{ belt_speed: 0.2 }".to_owned()),
            incidents: Some(monitored()),
        }
    }

    #[test]
    fn the_arguments_of_a_trial_give_its_settings_and_the_settings_give_them_back() {
        let workflow = workflow();
        let config = TrialConfig::of_arguments(&workflow, &trial_arguments()).unwrap();
        assert_eq!(config.manifest.name, "home_on_the_line");
        assert_eq!(config.manifest.revision.get(), 3);
        assert_eq!(config.workflow.name, "home");
        assert_eq!(config.workflow.revision.get(), 2);
        assert_eq!(
            config.roles,
            BTreeMap::from([
                (name("arm"), robot("alpha")),
                (name("helper"), robot("bravo"))
            ])
        );
        assert_eq!(config.runs, 20);
        assert_eq!(
            config.work_cell[&name("belt_speed")],
            RoleValues::Single(0.2)
        );
        assert_eq!(config.incidents, monitored());
        assert_eq!(config.arguments(), {
            let mut arguments = trial_arguments();
            arguments.roles = config.arguments().roles;
            arguments.work_cell = config.arguments().work_cell;
            arguments
        });
        assert_eq!(
            TrialConfig::of_arguments(&workflow, &config.arguments()).unwrap(),
            config
        );
        let bare = TrialArguments {
            work_cell: None,
            incidents: None,
            ..trial_arguments()
        };
        let config = TrialConfig::of_arguments(&workflow, &bare).unwrap();
        assert!(config.work_cell.is_empty());
        assert!(config.incidents.is_none());
        assert_eq!(config.arguments(), {
            let mut arguments = bare;
            arguments.roles = config.arguments().roles;
            arguments
        });
    }

    #[test]
    fn an_argument_of_a_trial_that_does_not_read_is_refused_at_its_name() {
        let workflow = workflow();
        let arguments = TrialArguments {
            name: "  ".to_owned(),
            revision: 0,
            roles: "{ arm: [] }".to_owned(),
            work_cell: Some("{ belt_speed: true }".to_owned()),
            ..trial_arguments()
        };
        let refused = texts(TrialConfig::of_arguments(&workflow, &arguments).unwrap_err());
        let places: Vec<&str> = refused
            .iter()
            .map(|refusal| refusal.split(':').next().unwrap())
            .collect();
        assert_eq!(
            places,
            ["name", "revision", "roles", "work_cell"],
            "{refused:?}"
        );
    }

    /// A trial checks the settings that its arguments give against its
    /// bundle, as it checks any other settings.
    #[test]
    fn the_settings_from_the_arguments_of_a_trial_meet_the_rules_of_a_trial() {
        let workflow = workflow();
        let files = Bundle::write(&workflow, Vec::new(), Lock::default()).unwrap();
        let bundle = Bundle::open(files).unwrap();
        let auto = TrialArguments {
            roles: r#"{ arm: "alpha", helper: "auto" }"#.to_owned(),
            runs: 0,
            work_cell: None,
            ..trial_arguments()
        };
        let config = TrialConfig::of_arguments(&bundle.workflow, &auto).unwrap();
        let refused = texts(Trial::new(&bundle, config).unwrap_err());
        assert_eq!(
            &refused[..2],
            [
                "roles.helper: is `\"auto\"`; a trial signs off one binding, so name the robot of each role",
                "runs: is 0; a trial counts at least one run",
            ],
            "{refused:?}"
        );
    }
}
