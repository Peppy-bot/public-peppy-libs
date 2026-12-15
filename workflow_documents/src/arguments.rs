//! The settings of a run and of a trial as a caller gives them: the
//! arguments of `run` and of `trial` of the workflow director, each as the
//! message of the contract holds it. An argument whose keys are names of a
//! workflow (`roles`, `work_cell` and `watch`) is JSON5 text, since the
//! message format of a contract has no type for an object with such keys,
//! and a word of a closed set (`attendance`, `versions`, a severity) is a
//! string. `start_stage` is the id of a stage, absent for the first
//! stage.

use documents_core::{Manifest, Revision};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use crate::names::{Name, RobotName};
use crate::refusal::{At, Refusal, Refusals};
use crate::run::{Attendance, Incidents, RoleBinding, RunConfig, VersionPolicy};
use crate::trial::TrialConfig;
use crate::work_cell::{WatchParameter, WorkCell};
use crate::workflow::Workflow;

/// The arguments of a run: each one optional. Their serde form is the object
/// of the arguments of a request, with no key for an argument left out.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunArguments {
    /// JSON5 text of an object from each role to a robot name or `"auto"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roles: Option<String>,
    /// `attended` or `unattended`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attendance: Option<String>,
    /// `refuse` or `warn`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub versions: Option<String>,
    /// The assumptions without a check that the caller confirms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirmed: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incidents: Option<IncidentArguments>,
    /// JSON5 text of the work cell block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_cell: Option<String>,
    /// JSON5 text of an object from each watch parameter to
    /// `{ unit, observation }`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watch: Option<String>,
    /// The id of the stage that the run starts at; absent for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_stage: Option<String>,
}

/// The argument `incidents` of a run and of a trial.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IncidentArguments {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monitor: Option<MonitorArguments>,
    /// `low`, `medium` or `high`, each at most once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continue_on_severity: Option<Vec<String>>,
}

/// The anomaly monitor of the argument `incidents`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonitorArguments {
    /// The contract of the monitor, as `name:tag`.
    pub contract: String,
    pub member: String,
    pub stack_instance: String,
}

/// The arguments of a trial. Their serde form is the object of the arguments
/// of a request, with no key for an argument left out.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialArguments {
    pub name: String,
    pub revision: u32,
    /// JSON5 text of an object from each role to a robot name.
    pub roles: String,
    /// The number of runs that count.
    pub runs: u32,
    /// JSON5 text of the work cell block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_cell: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incidents: Option<IncidentArguments>,
}

impl RunConfig {
    /// The settings of a run of `workflow` from the arguments of its caller.
    /// A role that `roles` leaves out takes `"auto"`, and a run whose caller
    /// leaves the argument out is attended, confirms nothing, has no monitor,
    /// no work cell value and no watch parameter, refuses a difference from
    /// a lock, and starts at the first stage. An empty `start_stage` is a
    /// placeholder, refused. Each refusal names its argument.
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
        let attendance: Attendance = taken(
            of_value("attendance", arguments.attendance.as_ref()),
            &mut refusals,
        );
        let versions: VersionPolicy = taken(
            of_value("versions", arguments.versions.as_ref()),
            &mut refusals,
        );
        let confirmed: BTreeSet<Name> = taken(
            of_value("confirmed", arguments.confirmed.as_ref()),
            &mut refusals,
        );
        let incidents: Incidents = taken(
            of_value("incidents", arguments.incidents.as_ref()),
            &mut refusals,
        );
        let start_stage: Option<Name> = taken(
            given_start_stage(arguments.start_stage.as_deref())
                .and_then(|id| of_value("start_stage", id.as_ref())),
            &mut refusals,
        );
        Refusals::or_ok(refusals, ())?;
        Ok(RunConfig {
            attendance,
            confirmed,
            incidents,
            versions,
            work_cell,
            watch,
            start_stage,
            ..RunConfig::of_roles(workflow, roles)?
        })
    }

    /// The arguments that give these settings to a run of their workflow.
    pub fn arguments(&self) -> RunArguments {
        RunArguments {
            roles: Some(text_of(&self.roles)),
            attendance: Some(argument_of(&self.attendance)),
            versions: Some(argument_of(&self.versions)),
            confirmed: (!self.confirmed.is_empty()).then(|| argument_of(&self.confirmed)),
            incidents: incident_arguments(&self.incidents),
            work_cell: (!self.work_cell.is_empty()).then(|| text_of(&self.work_cell)),
            watch: (!self.watch.is_empty()).then(|| text_of(&self.watch)),
            start_stage: self.start_stage.as_ref().map(Name::to_string),
        }
    }
}

impl TrialConfig {
    /// The settings of a trial from the arguments of its caller. Each
    /// refusal names its argument.
    pub fn of_arguments(arguments: &TrialArguments) -> Result<TrialConfig, Refusals> {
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
        let incidents: Incidents = taken(
            of_value("incidents", arguments.incidents.as_ref()),
            &mut refusals,
        );
        Refusals::or_ok(refusals, ())?;
        Ok(TrialConfig {
            manifest: Manifest {
                name: arguments.name.clone(),
                revision,
            },
            roles,
            work_cell,
            incidents,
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
            incidents: incident_arguments(&self.incidents),
        }
    }
}

/// The text of the argument `start_stage` of a run, none when its caller
/// leaves it out. An empty text is a placeholder, refused with what to send.
/// [`RunConfig::of_arguments`] reads the text as the id of a stage.
pub fn given_start_stage(start_stage: Option<&str>) -> Result<Option<&str>, Refusal> {
    if start_stage.is_some_and(str::is_empty) {
        return Err(Refusal::new(
            At::field("start_stage"),
            "is empty, a placeholder; leave it out to start at the first stage",
        ));
    }
    Ok(start_stage)
}

/// The value of the argument `field` from its JSON5 text, or the default of
/// an argument that the caller leaves out.
fn of_text<T: DeserializeOwned + Default>(field: &str, text: Option<&str>) -> Result<T, Refusal> {
    let Some(text) = text else {
        return Ok(T::default());
    };
    let tree = documents_core::parse(text)
        .map_err(|error| Refusal::new(At::field(field), error.to_string()))?;
    of_tree(field, tree)
}

/// The value of the argument `field` from what its message holds, or the
/// default of an argument that the caller leaves out.
fn of_value<T: DeserializeOwned + Default>(
    field: &str,
    argument: Option<&impl Serialize>,
) -> Result<T, Refusal> {
    let Some(argument) = argument else {
        return Ok(T::default());
    };
    of_tree(field, tree_of(argument))
}

fn of_tree<T: DeserializeOwned>(field: &str, tree: Value) -> Result<T, Refusal> {
    serde_path_to_error::deserialize(tree)
        .map_err(|error| Refusal::new(At::field(field), error.to_string()))
}

fn tree_of(value: &impl Serialize) -> Value {
    documents_core::tree_of(value).expect("an argument serializes to a value tree")
}

/// The JSON5 text of the argument that gives `value`.
fn text_of(value: &impl Serialize) -> String {
    json5::to_string(&tree_of(value)).expect("a value tree serializes to JSON5")
}

/// What the message of an argument holds for `value`.
fn argument_of<T: DeserializeOwned>(value: &impl Serialize) -> T {
    serde_json::from_value(tree_of(value)).expect("a setting reads as its argument")
}

/// The argument `incidents` of `incidents`: none with no monitor.
fn incident_arguments(incidents: &Incidents) -> Option<IncidentArguments> {
    (!incidents.is_none()).then(|| argument_of(incidents))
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

    fn monitor_arguments() -> IncidentArguments {
        IncidentArguments {
            monitor: Some(MonitorArguments {
                contract: "anomaly_monitor:v1".to_owned(),
                member: "look".to_owned(),
                stack_instance: "monitor_inst".to_owned(),
            }),
            continue_on_severity: Some(vec!["low".to_owned()]),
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
        assert_eq!(config.start_stage, None);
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
            attendance: Some("unattended".to_owned()),
            versions: Some("warn".to_owned()),
            confirmed: Some(vec!["table_clear".to_owned()]),
            incidents: Some(monitor_arguments()),
            work_cell: Some("{ belt_speed: 0.2, reach: { arm: 0.4, helper: 0.5 } }".to_owned()),
            watch: Some(
                r#"{ loose_items: { unit: "items", observation: "posture.count" } }"#.to_owned(),
            ),
            start_stage: Some("home".to_owned()),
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
        assert_eq!(config.start_stage, Some(name("home")));
        assert!(Run::new(&workflow, config.clone()).is_ok());
        let given = config.arguments();
        assert_eq!(
            (
                given.attendance.as_deref(),
                given.versions.as_deref(),
                &given.confirmed,
                &given.incidents,
                &given.start_stage
            ),
            (
                Some("unattended"),
                Some("warn"),
                &arguments.confirmed,
                &arguments.incidents,
                &arguments.start_stage
            )
        );
        assert_eq!(RunConfig::of_arguments(&workflow, &given).unwrap(), config);
        let plain = RunConfig::of_roles(&workflow, BTreeMap::new()).unwrap();
        let given = plain.arguments();
        assert_eq!(
            (
                &given.confirmed,
                &given.incidents,
                &given.work_cell,
                &given.watch,
                &given.start_stage
            ),
            (&None, &None, &None, &None, &None)
        );
        assert_eq!(RunConfig::of_arguments(&workflow, &given).unwrap(), plain);
    }

    #[test]
    fn an_empty_start_stage_is_refused_as_a_placeholder() {
        let workflow = workflow();
        let arguments = RunArguments {
            start_stage: Some(String::new()),
            ..RunArguments::default()
        };
        assert_eq!(
            texts(RunConfig::of_arguments(&workflow, &arguments).unwrap_err()),
            ["start_stage: is empty, a placeholder; leave it out to start at the first stage"]
        );
    }

    // The text passes as it stands, also one that is no id, which the settings refuse.
    #[test]
    fn a_given_start_stage_is_any_text_but_the_empty_placeholder() {
        for start_stage in [None, Some("home"), Some("Go Home")] {
            assert_eq!(given_start_stage(start_stage), Ok(start_stage));
        }
        assert_eq!(
            given_start_stage(Some("")).unwrap_err().to_string(),
            "start_stage: is empty, a placeholder; leave it out to start at the first stage"
        );
    }

    #[test]
    fn an_argument_of_a_run_that_does_not_read_is_refused_at_its_name() {
        let workflow = workflow();
        let arguments = RunArguments {
            roles: Some("{ arm: 4 }".to_owned()),
            attendance: Some("alone".to_owned()),
            versions: Some("ignore".to_owned()),
            confirmed: Some(vec!["Table Clear".to_owned()]),
            incidents: Some(IncidentArguments {
                monitor: None,
                continue_on_severity: Some(vec!["low".to_owned()]),
            }),
            work_cell: Some("[".to_owned()),
            watch: Some(r#"{ loose_items: { unit: "items" } }"#.to_owned()),
            start_stage: Some("Go Home".to_owned()),
        };
        let refused = texts(RunConfig::of_arguments(&workflow, &arguments).unwrap_err());
        let places: Vec<&str> = refused
            .iter()
            .map(|refusal| refusal.split(':').next().unwrap())
            .collect();
        assert_eq!(
            places,
            [
                "roles",
                "work_cell",
                "watch",
                "attendance",
                "versions",
                "confirmed",
                "incidents",
                "start_stage"
            ],
            "{refused:?}"
        );
        assert!(refused[0].starts_with("roles: arm: "), "{refused:?}");
        assert!(
            refused[2].contains("missing field `observation`"),
            "{refused:?}"
        );
        assert!(
            refused[3].contains("unknown variant `alone`, expected `attended` or `unattended`"),
            "{refused:?}"
        );
        assert!(
            refused[6].contains("`continue_on_severity` needs a `monitor`"),
            "{refused:?}"
        );
        let monitor = RunArguments {
            incidents: Some(IncidentArguments {
                monitor: Some(MonitorArguments {
                    contract: "anomaly_monitor".to_owned(),
                    ..monitor_arguments().monitor.unwrap()
                }),
                continue_on_severity: Some(vec!["grave".to_owned()]),
            }),
            ..RunArguments::default()
        };
        let refused = texts(RunConfig::of_arguments(&workflow, &monitor).unwrap_err());
        assert_eq!(refused.len(), 1, "{refused:?}");
        assert!(
            refused[0].starts_with("incidents: monitor.contract: "),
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
            incidents: Some(monitor_arguments()),
        }
    }

    #[test]
    fn the_arguments_of_a_trial_give_its_settings_and_the_settings_give_them_back() {
        let config = TrialConfig::of_arguments(&trial_arguments()).unwrap();
        assert_eq!(config.manifest.name, "home_on_the_line");
        assert_eq!(config.manifest.revision.get(), 3);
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
            TrialConfig::of_arguments(&config.arguments()).unwrap(),
            config
        );
        let bare = TrialArguments {
            work_cell: None,
            incidents: None,
            ..trial_arguments()
        };
        let config = TrialConfig::of_arguments(&bare).unwrap();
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
        let arguments = TrialArguments {
            name: "  ".to_owned(),
            revision: 0,
            roles: "{ arm: [] }".to_owned(),
            work_cell: Some("{ belt_speed: true }".to_owned()),
            incidents: Some(IncidentArguments {
                monitor: None,
                continue_on_severity: Some(vec!["low".to_owned()]),
            }),
            ..trial_arguments()
        };
        let refused = texts(TrialConfig::of_arguments(&arguments).unwrap_err());
        let places: Vec<&str> = refused
            .iter()
            .map(|refusal| refusal.split(':').next().unwrap())
            .collect();
        assert_eq!(
            places,
            ["name", "revision", "roles", "work_cell", "incidents"],
            "{refused:?}"
        );
    }

    /// The serde form of the arguments is the object of a request: one key
    /// for each argument given, and none for an argument left out.
    #[test]
    fn the_arguments_write_as_the_object_of_a_request_and_read_back() {
        let run = RunArguments {
            roles: Some(r#"{ arm: "alpha" }"#.to_owned()),
            confirmed: Some(vec!["table_clear".to_owned()]),
            incidents: Some(monitor_arguments()),
            ..RunArguments::default()
        };
        let written = serde_json::to_value(&run).unwrap();
        assert_eq!(
            written,
            serde_json::json!({
                "roles": r#"{ arm: "alpha" }"#,
                "confirmed": ["table_clear"],
                "incidents": {
                    "monitor": {
                        "contract": "anomaly_monitor:v1",
                        "member": "look",
                        "stack_instance": "monitor_inst",
                    },
                    "continue_on_severity": ["low"],
                },
            })
        );
        assert_eq!(
            serde_json::from_value::<RunArguments>(written).unwrap(),
            run
        );
        assert_eq!(
            serde_json::to_value(RunArguments::default()).unwrap(),
            serde_json::json!({})
        );
        let trial = TrialArguments {
            work_cell: None,
            incidents: None,
            ..trial_arguments()
        };
        let written = serde_json::to_value(&trial).unwrap();
        let keys: Vec<&String> = written.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["name", "revision", "roles", "runs"]);
        assert_eq!(
            serde_json::from_value::<TrialArguments>(written).unwrap(),
            trial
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
        let config = TrialConfig::of_arguments(&auto).unwrap();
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
