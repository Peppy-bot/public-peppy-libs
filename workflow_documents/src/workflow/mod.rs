//! `workflow/v1`: the program of the robots. A workflow names roles and the
//! contracts of their skills, never a robot, a world or an object of one. Its
//! steps form stages, which a run runs in order; a stage holds one lane per
//! role that takes part in it, and a run binds each role to a robot.

mod object;
mod rules;
mod stage;
mod step;
#[cfg(test)]
mod tests;

use documents_core::{Digest, Document, Manifest, Revision};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

use crate::expression::Expression;
use crate::names::{Bound, InstanceName, MemberRef, Name, NameTag, StepId};
use crate::refusal::{At, Refusal, Refusals};
use object::{Fields, read_value};
use step::{SAFE_STEP_FIELDS, StepReader};

pub use stage::{Stage, StageLabel};
pub use step::{Arg, Call, Param, Policy, SafeCall, Step, StepKind};

/// The kind of a workflow document.
const WORKFLOW: documents_core::Kind = documents_core::Kind::new("workflow_schema", "workflow", 1);

/// The task of a workflow, in prose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub objective: String,
}

/// A role: a name that a run binds to one robot, with the model id that
/// `robot_identity:v1` reports when the role needs one model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Role {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// A named read on the robot of one role.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub role: Name,
    pub instance: Option<InstanceName>,
    pub source: ObservationSource,
}

/// What an observation reads: a service called on demand, or the latest
/// message of a topic, which fails when older than its bound.
#[derive(Clone, Debug, PartialEq)]
pub enum ObservationSource {
    Member {
        member: MemberRef,
        args: BTreeMap<String, Arg>,
    },
    Topic {
        topic: MemberRef,
        max_age: Bound,
    },
}

impl Observation {
    /// The member or topic the observation names.
    pub fn named(&self) -> &MemberRef {
        match &self.source {
            ObservationSource::Member { member, .. } => member,
            ObservationSource::Topic { topic, .. } => topic,
        }
    }
}

/// A fact a run needs at its start.
#[derive(Clone, Debug, PartialEq)]
pub struct Assumption {
    pub says: String,
    /// An expression over observations; without it, a person confirms.
    pub check: Option<Expression>,
    /// `kind: "reach"`: the role reaches its work zone.
    pub reach: bool,
}

/// Where a lane comes from: the lane of its role, or a lane group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaneOrigin {
    Role,
    Group(Name),
}

/// The tree of steps of one role in one stage.
#[derive(Clone, Debug, PartialEq)]
pub struct Lane {
    pub tree: Step,
    pub origin: LaneOrigin,
}

/// A table agreed with the user: one row, a literal, per value of the enum
/// that keys it.
pub type Table = BTreeMap<String, Value>;

/// A workflow that parsed and holds every rule that needs no contract. The
/// workflow director checks the rest against the contracts it names.
#[derive(Clone, Debug, PartialEq)]
pub struct Workflow {
    pub manifest: Manifest,
    pub task: Task,
    pub contracts: BTreeMap<Name, NameTag>,
    pub roles: BTreeMap<Name, Role>,
    /// The locations the workflow names, which the skills of each role know
    /// through locations:v1.
    pub locations: BTreeSet<Name>,
    pub tables: BTreeMap<Name, Table>,
    pub observations: BTreeMap<Name, Observation>,
    pub assumptions: BTreeMap<Name, Assumption>,
    pub success: Expression,
    pub minimum: Option<Expression>,
    /// The preparation tree of each role that has one.
    pub initialization: BTreeMap<Name, Step>,
    /// The stages, in the order a run runs them: at least one.
    pub stages: Vec<Stage>,
    /// The calls that bring the robot of each role that has some to a safe
    /// state when its lane suspends, fails or is aborted, in any stage.
    pub safe_state: BTreeMap<Name, Vec<SafeCall>>,
    document: Document,
}

/// The top-level fields read with serde; steps and lanes are read by hand.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TopFields {
    manifest: Manifest,
    task: Task,
    #[serde(default)]
    contracts: BTreeMap<Name, NameTag>,
    #[serde(default)]
    roles: BTreeMap<Name, Role>,
    #[serde(default)]
    locations: Vec<Name>,
    #[serde(default)]
    tables: BTreeMap<Name, Table>,
    #[serde(default)]
    observations: BTreeMap<Name, Value>,
    #[serde(default)]
    assumptions: BTreeMap<Name, AssumptionFields>,
    success: Expression,
    minimum: Option<Expression>,
    #[serde(default)]
    initialization: BTreeMap<Name, Value>,
    #[serde(default)]
    safe_state: BTreeMap<Name, Value>,
    stages: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssumptionFields {
    says: String,
    check: Option<Expression>,
    kind: Option<AssumptionKind>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum AssumptionKind {
    Reach,
}

impl Workflow {
    /// Parses a workflow and applies every rule that needs no contract; each
    /// refusal names its step as `<role>.<id>` or its field by its path.
    pub fn parse(text: &str) -> Result<Workflow, Refusals> {
        let document = Document::parse(text, WORKFLOW)?;
        Workflow::of_document(document)
    }

    fn of_document(document: Document) -> Result<Workflow, Refusals> {
        let top = document.read::<TopFields>()?;
        let mut refusals = Vec::new();
        if top.roles.is_empty() {
            refusals.push(Refusal::new(At::field("roles"), "names at least one role"));
        }
        let mut locations = BTreeSet::new();
        for location in &top.locations {
            if !locations.insert(location.clone()) {
                refusals.push(Refusal::new(
                    At::field("locations"),
                    format!("names `{location}` twice"),
                ));
            }
        }
        let observations: BTreeMap<Name, Observation> = top
            .observations
            .iter()
            .filter_map(|(name, value)| {
                observation(name, value, &mut refusals)
                    .map(|observation| (name.clone(), observation))
            })
            .collect();
        // A row of a table is named by a value of the enum that keys it, and `$` starts a reference.
        for (table, rows) in &top.tables {
            for key in rows.keys().filter(|key| key.starts_with('$')) {
                refusals.push(Refusal::new(
                    At::field(format!("tables.{table}.{key}")),
                    "names a row with a value of the enum that keys the table; a value never starts with `$`",
                ));
            }
        }
        let assumptions = top
            .assumptions
            .into_iter()
            .map(|(name, fields)| {
                let assumption = Assumption {
                    says: fields.says,
                    check: fields.check,
                    reach: matches!(fields.kind, Some(AssumptionKind::Reach)),
                };
                (name, assumption)
            })
            .collect();
        let initialization = top
            .initialization
            .iter()
            .filter_map(|(role, value)| {
                let mut reader = StepReader {
                    role,
                    params: None,
                    refusals: &mut refusals,
                };
                reader
                    .step(value, &format!("initialization.{role}"))
                    .map(|step| (role.clone(), step))
            })
            .collect();
        let safe_state = top
            .safe_state
            .iter()
            .filter_map(|(role, value)| {
                let mut reader = StepReader {
                    role,
                    params: None,
                    refusals: &mut refusals,
                };
                safe_calls(&mut reader, value, &format!("safe_state.{role}"))
                    .map(|calls| (role.clone(), calls))
            })
            .collect();
        let stages = stage::stages(&top.stages, &observations, &mut refusals);
        let workflow = Workflow {
            manifest: top.manifest,
            task: top.task,
            contracts: top.contracts,
            roles: top.roles,
            locations,
            tables: top.tables,
            observations,
            assumptions,
            success: top.success,
            minimum: top.minimum,
            initialization,
            stages,
            safe_state,
            document,
        };
        if !refusals.is_empty() {
            return Err(refused(refusals));
        }
        Refusals::or_ok(sorted(rules::check(&workflow)), workflow)
    }

    pub fn document(&self) -> &Document {
        &self.document
    }

    /// The trees of the role `role`: its initialization, when it has one,
    /// then the tree of its lane in each stage that has one, in the order of
    /// the stages.
    pub fn trees_of(&self, role: &Name) -> impl Iterator<Item = &Step> {
        self.initialization
            .get(role)
            .into_iter()
            .chain(self.lane_trees_of(role))
    }

    /// The tree of the lane of the role `role` in each stage that has one,
    /// in the order of the stages.
    pub fn lane_trees_of(&self, role: &Name) -> impl Iterator<Item = &Step> {
        self.stages
            .iter()
            .filter_map(move |stage| stage.lanes.get(role).map(|lane| &lane.tree))
    }

    /// The place of the stage `id` in the order of the stages: none for an
    /// id of no stage.
    pub fn stage_index(&self, id: &str) -> Option<usize> {
        self.stages.iter().position(|stage| stage.id.as_str() == id)
    }

    /// The calls of the `safe_state` of the role `role`: none for a role
    /// without one.
    pub fn safe_state_of(&self, role: &Name) -> &[SafeCall] {
        self.safe_state.get(role).map_or(&[], Vec::as_slice)
    }

    /// The step `id` of the role `role`, in its initialization or in its
    /// lane of a stage.
    pub fn step(&self, role: &Name, id: &StepId) -> Option<&Step> {
        let mut found = None;
        for tree in self.trees_of(role) {
            tree.visit(&mut |step| {
                if found.is_none() && step.id == *id {
                    found = Some(step);
                }
            });
        }
        found
    }

    /// Whether the role `role` has a step `id`, in its initialization or in
    /// its lane of a stage.
    pub fn has_step(&self, role: &Name, id: &StepId) -> bool {
        self.step(role, id).is_some()
    }

    pub fn digest(&self) -> Digest {
        self.document.digest()
    }

    pub fn to_json5(&self) -> String {
        self.document.to_json5()
    }
}

/// A workflow as a robot session writes it: its manifest has a name and no
/// revision, which the chat gives.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowDraft {
    name: String,
    tree: Value,
}

impl WorkflowDraft {
    pub fn parse(text: &str) -> Result<WorkflowDraft, Refusals> {
        let tree = documents_core::parse(text)?;
        let manifest = tree
            .get("manifest")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                Refusals::one(Refusal::new(
                    At::field("manifest"),
                    "is an object with the name of the workflow",
                ))
            })?;
        if manifest.contains_key("revision") {
            return Err(Refusals::one(Refusal::new(
                At::field("manifest.revision"),
                "is given by the chat; leave it out",
            )));
        }
        let name = manifest
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Refusals::one(Refusal::new(
                    At::field("manifest.name"),
                    "names the workflow",
                ))
            })?
            .to_owned();
        Ok(WorkflowDraft { name, tree })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The workflow of this draft at `revision`.
    pub fn revised(&self, revision: Revision) -> Result<Workflow, Refusals> {
        let mut tree = self.tree.clone();
        tree["manifest"]["revision"] = Value::from(revision.get());
        let text = serde_json::to_string(&tree).expect("a value tree serializes to JSON");
        Workflow::parse(&text)
    }
}

fn observation(name: &Name, value: &Value, refusals: &mut Vec<Refusal>) -> Option<Observation> {
    let path = format!("observations.{name}");
    let mut refuse = |refusal: Refusal| {
        refusals.push(refusal);
        None
    };
    let fields = match Fields::of(value, &path) {
        Ok(fields) => fields,
        Err(refusal) => return refuse(refusal),
    };
    let role = match fields.read_required::<Name>("role") {
        Ok(role) => role,
        Err(refusal) => return refuse(refusal),
    };
    let instance = match fields.read::<InstanceName>("instance") {
        Ok(instance) => instance,
        Err(refusal) => return refuse(refusal),
    };
    let at = At::field(&path);
    let source = match (fields.get("member"), fields.get("topic")) {
        (Some(member), None) => {
            let member = match read_value::<MemberRef>(member, &fields.at("member")) {
                Ok(member) => member,
                Err(refusal) => return refuse(refusal),
            };
            let anonymous = Name::parse("observation").expect("a name");
            let mut reader = StepReader {
                role: &anonymous,
                params: None,
                refusals,
            };
            let args = reader.args(fields.get("args"), &fields.at("args"), &at)?;
            ObservationSource::Member { member, args }
        }
        (None, Some(topic)) => {
            let topic = match read_value::<MemberRef>(topic, &fields.at("topic")) {
                Ok(topic) => topic,
                Err(refusal) => return refuse(refusal),
            };
            let max_age = match fields.read_required::<Bound>("max_age_s") {
                Ok(max_age) => max_age,
                Err(refusal) => return refuse(refusal),
            };
            ObservationSource::Topic { topic, max_age }
        }
        _ => {
            return refuse(Refusal::new(
                at,
                "an observation names one `member` (a service) or one `topic`",
            ));
        }
    };
    let unknown = fields.unknown();
    if !unknown.is_empty() {
        refusals.extend(unknown);
        return None;
    }
    Some(Observation {
        role,
        instance,
        source,
    })
}

/// The calls of the `safe_state` of one role, at `path`.
fn safe_calls(reader: &mut StepReader, value: &Value, path: &str) -> Option<Vec<SafeCall>> {
    let Value::Array(items) = value else {
        reader
            .refusals
            .push(Refusal::new(At::field(path), "is a list of calls"));
        return None;
    };
    let calls: Vec<Option<SafeCall>> = items
        .iter()
        .enumerate()
        .map(|(index, item)| safe_call(reader, item, &format!("{path}[{index}]")))
        .collect();
    calls.into_iter().collect()
}

fn safe_call(reader: &mut StepReader, value: &Value, path: &str) -> Option<SafeCall> {
    let fields = match Fields::of(value, path) {
        Ok(fields) => fields,
        Err(refusal) => {
            reader.refusals.push(refusal);
            return None;
        }
    };
    let id = match fields.read_required("id") {
        Ok(id) => id,
        Err(refusal) => {
            reader.refusals.push(refusal);
            return None;
        }
    };
    let at = At::step(reader.role, &id);
    if !fields.has("timeout_s") {
        reader.refusals.push(Refusal::new(
            at,
            "a call of a `safe_state` has its own `timeout_s`, a field of the step, beside `call`",
        ));
        return None;
    }
    let timeout = match fields.read_required::<Bound>("timeout_s") {
        Ok(timeout) => timeout,
        Err(refusal) => {
            reader.refusals.push(refusal);
            return None;
        }
    };
    let call = match fields.require("call") {
        Ok(call) => call,
        Err(refusal) => {
            reader.refusals.push(refusal);
            return None;
        }
    };
    let call = reader.call(call, &fields.at("call"), &at, &SAFE_STEP_FIELDS)?;
    if call.result.is_some() || call.done_when.is_some() {
        reader.refusals.push(Refusal::new(
            at,
            "a call of a `safe_state` takes `member`, `instance` and `args` only",
        ));
        return None;
    }
    let unknown = fields.unknown();
    if !unknown.is_empty() {
        reader.refusals.extend(unknown);
        return None;
    }
    Some(SafeCall {
        id,
        timeout,
        member: call.member,
        instance: call.instance,
        args: call.args,
    })
}

fn sorted(mut refusals: Vec<Refusal>) -> Vec<Refusal> {
    refusals.sort();
    refusals.dedup();
    refusals
}

fn refused(refusals: Vec<Refusal>) -> Refusals {
    Refusals::or_ok(sorted(refusals), ()).expect_err("refused with at least one refusal")
}
