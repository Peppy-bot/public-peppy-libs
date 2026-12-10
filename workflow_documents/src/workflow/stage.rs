//! The stages of a workflow: an ordered list, each stage with its id, the
//! label that a person reads, and the lane of each role that takes part in
//! it. A lane group gives one tree to several roles, each with its own
//! parameters, and reads as one lane per role.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::object::{Fields, read_value};
use super::step::StepReader;
use super::{Lane, LaneOrigin, Observation, Param};
use crate::names::Name;
use crate::refusal::{At, Refusal};

/// The most characters of the label of a stage.
const LABEL_MAX_CHARS: usize = 120;

/// The label of a stage: what the stage does, in plain words, for a person.
/// One line of 1 to 120 characters that is not blank.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct StageLabel(String);

impl StageLabel {
    pub fn parse(text: &str) -> Result<StageLabel, String> {
        if text.trim().is_empty() {
            return Err("is blank; a label says in plain words what the stage does".to_owned());
        }
        let chars = text.chars().count();
        if chars > LABEL_MAX_CHARS {
            return Err(format!(
                "has {chars} characters; a label has at most {LABEL_MAX_CHARS}"
            ));
        }
        if text.chars().any(char::is_control) {
            return Err("holds a control character; a label is one line of text".to_owned());
        }
        Ok(StageLabel(text.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for StageLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for StageLabel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<StageLabel, D::Error> {
        let text = String::deserialize(deserializer)?;
        StageLabel::parse(&text).map_err(serde::de::Error::custom)
    }
}

/// One stage of a workflow: a unit of work that reads no result and takes no
/// signal of another stage.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub id: Name,
    pub label: StageLabel,
    /// The lane of each role that takes part in the stage, lane groups
    /// expanded.
    pub lanes: BTreeMap<Name, Lane>,
}

/// The stages of `values`, the list `stages` of a workflow: at least one,
/// each with its own id.
pub(super) fn stages(
    values: &[Value],
    observations: &BTreeMap<Name, Observation>,
    refusals: &mut Vec<Refusal>,
) -> Vec<Stage> {
    if values.is_empty() {
        refusals.push(Refusal::new(
            At::field("stages"),
            "holds at least one stage",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut stages = Vec::new();
    for (index, value) in values.iter().enumerate() {
        let Some(stage) = stage(value, &format!("stages[{index}]"), observations, refusals) else {
            continue;
        };
        if !seen.insert(stage.id.clone()) {
            refusals.push(Refusal::new(
                At::field(format!("stages[{index}].id")),
                format!(
                    "`{}` is the id of a stage before it too; give each stage its own id",
                    stage.id
                ),
            ));
            continue;
        }
        stages.push(stage);
    }
    stages
}

/// The stage at `path`, or `None` once its refusals are recorded.
fn stage(
    value: &Value,
    path: &str,
    observations: &BTreeMap<Name, Observation>,
    refusals: &mut Vec<Refusal>,
) -> Option<Stage> {
    let fields = match Fields::of(value, path) {
        Ok(fields) => fields,
        Err(refusal) => {
            refusals.push(refusal);
            return None;
        }
    };
    let id = fields.read_required::<Name>("id");
    let label = fields.read_required::<StageLabel>("label");
    let actions = fields
        .require("actions")
        .and_then(|actions| read_value::<BTreeMap<Name, Value>>(actions, &fields.at("actions")));
    let unknown = fields.unknown();
    let read = match (id, label, actions) {
        (Ok(id), Ok(label), Ok(actions)) if unknown.is_empty() => Some((id, label, actions)),
        (id, label, actions) => {
            refusals.extend(id.err());
            refusals.extend(label.err());
            refusals.extend(actions.err());
            refusals.extend(unknown);
            None
        }
    };
    let (id, label, actions) = read?;
    if actions.is_empty() {
        refusals.push(Refusal::new(
            At::field(fields.at("actions")),
            "gives no lane; a stage holds the lane of at least one role",
        ));
        return None;
    }
    let lanes = lanes(&actions, &fields.at("actions"), observations, refusals);
    Some(Stage { id, label, lanes })
}

/// A role that an entry of `actions` gives a lane, with the parameters of its
/// lane group and where the lane comes from.
type LaneOfRole = (Name, Option<BTreeMap<Name, Param>>, LaneOrigin);

/// The lane of each role of one stage: each lane of its `actions`, at `path`,
/// keyed by its role, and one lane per role of each lane group, its
/// parameters put in.
fn lanes(
    actions: &BTreeMap<Name, Value>,
    path: &str,
    observations: &BTreeMap<Name, Observation>,
    refusals: &mut Vec<Refusal>,
) -> BTreeMap<Name, Lane> {
    let mut lanes = BTreeMap::new();
    for (key, value) in actions {
        let fields = match Fields::of(value, &format!("{path}.{key}")) {
            Ok(fields) => fields,
            Err(refusal) => {
                refusals.push(refusal);
                continue;
            }
        };
        let tree = match fields.require("tree") {
            Ok(tree) => tree,
            Err(refusal) => {
                refusals.push(refusal);
                continue;
            }
        };
        let members: Vec<LaneOfRole> = match fields.get("roles") {
            None => vec![(key.clone(), None, LaneOrigin::Role)],
            Some(roles) => {
                match group_roles(roles, fields.get("params"), observations, &fields, refusals) {
                    Some(members) => members
                        .into_iter()
                        .map(|(role, params)| (role, Some(params), LaneOrigin::Group(key.clone())))
                        .collect(),
                    None => continue,
                }
            }
        };
        refusals.extend(fields.unknown());
        for (role, params, origin) in members {
            let mut reader = StepReader {
                role: &role,
                params: params.as_ref(),
                refusals,
            };
            let Some(tree) = reader.step(tree, &fields.at("tree")) else {
                continue;
            };
            if lanes.contains_key(&role) {
                refusals.push(Refusal::new(
                    At::field(path),
                    format!(
                        "the role `{role}` has two lanes in the stage; give each role one lane"
                    ),
                ));
                continue;
            }
            lanes.insert(role, Lane { tree, origin });
        }
    }
    lanes
}

/// The roles of a lane group, each with the values of its parameters; every
/// role gives the same parameters.
fn group_roles(
    roles: &Value,
    params: Option<&Value>,
    observations: &BTreeMap<Name, Observation>,
    fields: &Fields,
    refusals: &mut Vec<Refusal>,
) -> Option<Vec<(Name, BTreeMap<Name, Param>)>> {
    let roles: Vec<Name> = match read_value(roles, &fields.at("roles")) {
        Ok(roles) => roles,
        Err(refusal) => {
            refusals.push(refusal);
            return None;
        }
    };
    if roles.is_empty() {
        refusals.push(Refusal::new(
            At::field(fields.at("roles")),
            "names at least one role",
        ));
        return None;
    }
    let given: BTreeMap<Name, BTreeMap<Name, Value>> = match params {
        None => BTreeMap::new(),
        Some(params) => match read_value(params, &fields.at("params")) {
            Ok(params) => params,
            Err(refusal) => {
                refusals.push(refusal);
                return None;
            }
        },
    };
    let names_of = |role: &Name| -> Vec<&Name> {
        given
            .get(role)
            .map(|params| params.keys().collect())
            .unwrap_or_default()
    };
    let first = names_of(&roles[0]);
    let mut members = Vec::new();
    for role in &roles {
        if names_of(role) != first {
            refusals.push(Refusal::new(
                At::field(fields.at("params")),
                format!(
                    "the role `{role}` gives other parameters than `{}`; give each role the same",
                    roles[0]
                ),
            ));
            return None;
        }
        let values = given.get(role).cloned().unwrap_or_default();
        let mut params = BTreeMap::new();
        for (name, value) in values {
            let at = format!("{}.{role}.{name}", fields.at("params"));
            let param = match value {
                Value::Object(ref map) if map.len() == 1 && map.contains_key("$observation") => {
                    let observation = match read_value::<Name>(&map["$observation"], &at) {
                        Ok(observation) => observation,
                        Err(refusal) => {
                            refusals.push(refusal);
                            return None;
                        }
                    };
                    // A lane of the group reads the observations of its own role.
                    let refusal = match observations.get(&observation) {
                        None => Some(format!("`{observation}` is no observation of the workflow")),
                        Some(read) if read.role != *role => Some(format!(
                            "`{observation}` is an observation of the role `{}`; a parameter of `{role}` names one of `{role}`",
                            read.role
                        )),
                        Some(_) => None,
                    };
                    if let Some(message) = refusal {
                        refusals.push(Refusal::new(At::field(at), message));
                        return None;
                    }
                    Param::Observation(observation)
                }
                Value::Object(ref map) if map.len() == 1 && map.contains_key("$location") => {
                    match read_value::<Name>(&map["$location"], &at) {
                        Ok(location) => Param::Location(location),
                        Err(refusal) => {
                            refusals.push(refusal);
                            return None;
                        }
                    }
                }
                Value::Object(ref map) if map.len() == 1 && map.contains_key("$signal") => {
                    match read_value::<Name>(&map["$signal"], &at) {
                        Ok(signal) => Param::Signal(signal),
                        Err(refusal) => {
                            refusals.push(refusal);
                            return None;
                        }
                    }
                }
                Value::Object(ref map) if map.keys().any(|key| key.starts_with('$')) => {
                    refusals.push(Refusal::new(
                        At::field(at),
                        "a parameter is a literal, `{ $observation }`, `{ $location }` or `{ $signal }`",
                    ));
                    return None;
                }
                Value::Null => {
                    refusals.push(Refusal::new(
                        At::field(at),
                        "is null; give the parameter a value",
                    ));
                    return None;
                }
                literal => Param::Literal(literal),
            };
            params.insert(name, param);
        }
        members.push((role.clone(), params));
    }
    let unknown: Vec<&Name> = given.keys().filter(|role| !roles.contains(role)).collect();
    if let Some(role) = unknown.first() {
        refusals.push(Refusal::new(
            At::field(fields.at("params")),
            format!("gives parameters to `{role}`, which is no role of the group"),
        ));
        return None;
    }
    Some(members)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_is_one_line_of_1_to_120_characters_that_is_not_blank() {
        assert_eq!(
            StageLabel::parse("Pick the block").unwrap().as_str(),
            "Pick the block"
        );
        assert!(StageLabel::parse(&"é".repeat(LABEL_MAX_CHARS)).is_ok());
        for (text, part) in [
            ("", "is blank"),
            ("   ", "is blank"),
            (
                &"a".repeat(LABEL_MAX_CHARS + 1) as &str,
                "has 121 characters",
            ),
            ("Pick\nthe block", "holds a control character"),
        ] {
            let refused = StageLabel::parse(text).unwrap_err();
            assert!(refused.contains(part), "{text:?}: {refused}");
        }
    }
}
