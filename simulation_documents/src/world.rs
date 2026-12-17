//! The world/v1 document: its fields, their rules, and the text form.

use std::collections::BTreeMap;
use std::fmt;

use documents_core::{Digest, Document, Kind, Manifest};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::daylight::Daylight;
use crate::furnish::FixedStation;
use crate::geometry::{Offset, Placement, Point, Pose, Raise, Region, is_riser_height};
use crate::limbs::Limbs;
use crate::names::{
    RESERVED_PEPPY_NAME, RESERVED_REASON, first_named_twice, is_peppy_name, peppy_name_grammar,
};
use crate::pattern::{MinSpacing, ObjectEntry, WorkCellParameter};
use crate::sampler::Sampled;
use crate::{AssetField, AssetKind, AssetRef, Error, Name, ParameterName, RobotName};

/// The kind of a world document.
pub(crate) const WORLD: Kind = Kind::new("simulation_schema", "world", 1);

/// A concrete world: every value fixed, every base resolved.
#[derive(Clone, Debug, PartialEq)]
pub struct World {
    pub manifest: Manifest,
    pub catalogue: Catalogue,
    pub scene: Scene,
    pub robots: BTreeMap<RobotName, Robot>,
    pub scene_objects: BTreeMap<Name, SceneObject>,
    pub objects: BTreeMap<Name, Object>,
    /// The risers that their stand or their raise left, which the document
    /// writes among its `objects`.
    pub risers: BTreeMap<Name, Riser>,
    pub lighting: BTreeMap<String, Light>,
    pub materials: BTreeMap<String, Material>,
    pub daylight: Option<Daylight>,
    pub regions: BTreeMap<Name, Region>,
    pub locations: BTreeMap<Name, Location>,
}

/// The catalogue release a world is built from: the digest of the release,
/// or `local` for a simulation with a local catalogue directory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Catalogue {
    Release(Digest),
    Local,
}

impl TryFrom<String> for Catalogue {
    type Error = Error;

    fn try_from(text: String) -> Result<Catalogue, Error> {
        if text == "local" {
            return Ok(Catalogue::Local);
        }
        Digest::parse(&text)
            .map(Catalogue::Release)
            .ok_or_else(|| {
                Error::rule(format!(
                    "`{text}` is not the digest of a catalogue release (64 lowercase hex digits) or `local`"
                ))
            })
    }
}

impl From<Catalogue> for String {
    fn from(catalogue: Catalogue) -> String {
        match catalogue {
            Catalogue::Release(digest) => digest.to_string(),
            Catalogue::Local => "local".to_owned(),
        }
    }
}

/// The scene asset of the world, a reference to a scene, and the scale it
/// is loaded at.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SceneFields", into = "SceneFields")]
pub struct Scene {
    pub asset: AssetRef,
    pub scale: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields, expecting = "a scene, { asset, scale }")]
struct SceneFields {
    asset: AssetRef,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale: Option<f64>,
}

impl TryFrom<SceneFields> for Scene {
    type Error = Error;

    fn try_from(fields: SceneFields) -> Result<Scene, Error> {
        fields.asset.check_kind(AssetKind::Scene)?;
        Ok(Scene {
            asset: fields.asset,
            scale: positive_scale(fields.scale)?,
        })
    }
}

impl From<Scene> for SceneFields {
    fn from(scene: Scene) -> SceneFields {
        SceneFields {
            asset: scene.asset,
            scale: written_scale(scene.scale),
        }
    }
}

/// An omitted scale is 1; a written one is positive.
pub(crate) fn positive_scale(scale: Option<f64>) -> Result<f64, Error> {
    scale_above_zero(scale.unwrap_or(1.0), "1")
}

/// `scale` when it is above 0, as each scale of a document is. The refusal
/// of another one ends with `omitted`, what its entry reads when it writes
/// no scale.
fn scale_above_zero(scale: f64, omitted: &str) -> Result<f64, Error> {
    let above_zero = scale > 0.0;
    if !above_zero {
        return Err(Error::rule(format!(
            "the scale {scale} is not above 0; write a scale above 0, or leave it out for {omitted}"
        )));
    }
    Ok(scale)
}

fn written_scale(scale: f64) -> Option<f64> {
    (scale != 1.0).then_some(scale)
}

/// A simulated robot of the world: how it joins the stack, where it stands,
/// and where its limbs stand. A robot without limbs stands at Ready, its
/// grippers closed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, expecting = "a robot, { join, stand, limbs }")]
pub struct Robot {
    pub join: Join,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stand: Option<Stand>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limbs: Option<Limbs>,
}

/// The join of a robot: an option of the `robot_membership` scope, its
/// features, each named once, and the core node it runs on when that is
/// another machine than the daemon.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "JoinFields", into = "JoinFields")]
pub struct Join {
    pub option: String,
    pub features: Vec<Feature>,
    pub core_node: Option<String>,
}

/// Two joins are equal when they name the same option, the same core node and
/// the same features, in any order: the stack lists a copy's features in the
/// order of its option.
impl PartialEq for Join {
    fn eq(&self, other: &Join) -> bool {
        let holds_each_of = |join: &Join, of: &Join| {
            of.features
                .iter()
                .all(|feature| join.features.contains(feature))
        };
        self.option == other.option
            && self.core_node == other.core_node
            && holds_each_of(self, other)
            && holds_each_of(other, self)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a join, { option, features, core_node }"
)]
struct JoinFields {
    option: String,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "features_named_once"
    )]
    features: Vec<Feature>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "core_node_of_join"
    )]
    core_node: Option<String>,
}

impl TryFrom<JoinFields> for Join {
    type Error = Error;

    fn try_from(fields: JoinFields) -> Result<Join, Error> {
        Ok(Join {
            option: named(fields.option, "option", "an option of the stack")?,
            features: fields.features,
            core_node: fields.core_node,
        })
    }
}

/// The features of a join, each named once, as peppy joins them.
fn features_named_once<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<Feature>, D::Error> {
    let features = Vec::<Feature>::deserialize(deserializer)?;
    let twice = first_named_twice(&features, |a, b| a.name() == b.name()).map(Feature::name);
    if let Some(name) = twice {
        return Err(serde::de::Error::custom(format!(
            "the feature `{name}` is named twice; name each feature once"
        )));
    }
    Ok(features)
}

fn core_node_of_join<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Option::<String>::deserialize(deserializer)?
        .map(core_node_named)
        .transpose()
        .map_err(serde::de::Error::custom)
}

/// `text` when it names a `field`; a blank one is refused with `what` to name.
fn named(text: String, field: &str, what: &str) -> Result<String, Error> {
    if text.trim().is_empty() {
        return Err(Error::rule(format!("the {field} is blank; name {what}")));
    }
    Ok(text)
}

/// `text` when it names a core node as peppy does ([`peppy_name_grammar`]),
/// and not [`RESERVED_PEPPY_NAME`].
fn core_node_named(text: String) -> Result<String, Error> {
    if text == RESERVED_PEPPY_NAME {
        return Err(Error::rule(format!(
            "the core_node `{RESERVED_PEPPY_NAME}` {RESERVED_REASON}; write the core node's own name"
        )));
    }
    if !is_peppy_name(&text) {
        return Err(Error::rule(format!(
            "the core_node `{text}` is not {}; write the name of a core node of the stack",
            peppy_name_grammar()
        )));
    }
    Ok(text)
}

/// A join writes its features in name order, so two equal joins write one
/// text and give one digest.
impl From<Join> for JoinFields {
    fn from(join: Join) -> JoinFields {
        let mut features = join.features;
        features.sort_by(|a, b| a.name().cmp(b.name()));
        JoinFields {
            option: join.option,
            features,
            core_node: join.core_node,
        }
    }
}

/// A feature of a join: by name, or placed on a core node.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Feature {
    Named(String),
    Placed { feature: String, core_node: String },
}

const FEATURE_FORM: &str = "a feature is a name, or { feature, core_node }";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlacedFeatureFields {
    feature: String,
    core_node: String,
}

impl<'de> Deserialize<'de> for Feature {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Feature, D::Error> {
        let value = Value::deserialize(deserializer)?;
        feature_of(value).map_err(serde::de::Error::custom)
    }
}

/// The feature `value` writes: a name, or `{ feature, core_node }`.
fn feature_of(value: Value) -> Result<Feature, Error> {
    let feature_named = |text| named(text, "feature", "a feature of the option");
    match value {
        Value::String(name) => Ok(Feature::Named(feature_named(name)?)),
        Value::Object(fields) => {
            let PlacedFeatureFields { feature, core_node } =
                serde_json::from_value(Value::Object(fields))
                    .map_err(|_| Error::rule(FEATURE_FORM))?;
            Ok(Feature::Placed {
                feature: feature_named(feature)?,
                core_node: core_node_named(core_node)?,
            })
        }
        _ => Err(Error::rule(FEATURE_FORM)),
    }
}

impl Feature {
    pub fn name(&self) -> &str {
        match self {
            Feature::Named(name) | Feature::Placed { feature: name, .. } => name,
        }
    }
}

/// A side of a work surface's rectangle, in the frame of the body of the
/// landmark the work surface stands on: the edge at its highest or lowest x
/// or y. Written `"+x"`, `"-x"`, `"+y"` or `"-y"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Side {
    #[serde(rename = "+x")]
    PosX,
    #[serde(rename = "-x")]
    NegX,
    #[serde(rename = "+y")]
    PosY,
    #[serde(rename = "-y")]
    NegY,
}

impl Side {
    /// Every side, in the order a catalogue lists them.
    pub const ALL: [Side; 4] = [Side::PosX, Side::NegX, Side::PosY, Side::NegY];

    /// The side as a document writes it.
    pub fn as_str(self) -> &'static str {
        match self {
            Side::PosX => "+x",
            Side::NegX => "-x",
            Side::PosY => "+y",
            Side::NegY => "-y",
        }
    }

    /// The side `written` names, if any.
    pub fn parse(written: &str) -> Option<Side> {
        Side::ALL.into_iter().find(|side| side.as_str() == written)
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Where a robot with a body stands: at a side of a work surface of an
/// object, offset on its own axes and raised on a riser, at a named pose of
/// the scene, offset on its own axes, or at a position with a yaw. A stand
/// at a work surface without a side stands at the side the simulation
/// takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StandFields", into = "StandFields")]
pub enum Stand {
    Surface {
        object: Name,
        landmark: String,
        side: Option<Side>,
        offset: Offset,
        raise: Raise,
    },
    At {
        at: Name,
        offset: Offset,
    },
    Placed(Placement),
}

/// The words of a refusal of a stand of another form.
const STAND_FORM: &str = "a stand is { object, landmark, side, offset, raise_m } (a work surface of an object), { at, offset } (a named pose of the scene) or { position, yaw }; side, offset and raise_m are optional";

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a stand, { object, landmark, side, offset, raise_m }, { at, offset } or { position, yaw }"
)]
struct StandFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    object: Option<Name>,
    #[serde(skip_serializing_if = "Option::is_none")]
    landmark: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    side: Option<Side>,
    #[serde(skip_serializing_if = "Option::is_none")]
    at: Option<Name>,
    #[serde(skip_serializing_if = "Option::is_none")]
    position: Option<Point>,
    #[serde(skip_serializing_if = "Option::is_none")]
    yaw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<Offset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    raise_m: Option<Raise>,
}

impl TryFrom<StandFields> for Stand {
    type Error = Error;

    fn try_from(fields: StandFields) -> Result<Stand, Error> {
        match fields {
            StandFields {
                object: Some(object),
                landmark: Some(landmark),
                side,
                at: None,
                position: None,
                yaw: None,
                offset,
                raise_m,
            } => Ok(Stand::Surface {
                object,
                landmark,
                side,
                offset: offset.unwrap_or_default(),
                raise: raise_m.unwrap_or_default(),
            }),
            StandFields {
                object: None,
                landmark: None,
                side: None,
                at: Some(at),
                position: None,
                yaw: None,
                offset,
                raise_m: None,
            } => Ok(Stand::At {
                at,
                offset: offset.unwrap_or_default(),
            }),
            StandFields {
                object: None,
                landmark: None,
                side: None,
                at: None,
                position: Some(position),
                yaw: Some(yaw),
                offset: None,
                raise_m: None,
            } => Ok(Stand::Placed(Placement { position, yaw })),
            _ => Err(Error::rule(STAND_FORM)),
        }
    }
}

impl From<Stand> for StandFields {
    fn from(stand: Stand) -> StandFields {
        let written_offset = |offset: Offset| (offset != Offset::default()).then_some(offset);
        let none = StandFields {
            object: None,
            landmark: None,
            side: None,
            at: None,
            position: None,
            yaw: None,
            offset: None,
            raise_m: None,
        };
        match stand {
            Stand::Surface {
                object,
                landmark,
                side,
                offset,
                raise,
            } => StandFields {
                object: Some(object),
                landmark: Some(landmark),
                side,
                offset: written_offset(offset),
                raise_m: (!raise.is_none()).then_some(raise),
                ..none
            },
            Stand::At { at, offset } => StandFields {
                at: Some(at),
                offset: written_offset(offset),
                ..none
            },
            Stand::Placed(Placement { position, yaw }) => StandFields {
                position: Some(position),
                yaw: Some(yaw),
                ..none
            },
        }
    }
}

/// An object the scene places, as the world has it: removed, or at a pose
/// with its control values, raised on a riser or not, at the size that the
/// scene gives it or at a size of its own. Written as `{ removed: true }` or
/// `{ pose, scale, controls, raise_m }`, read by the parser of the marks of
/// a map entry.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneObject {
    Removed,
    Placed {
        pose: Pose,
        /// The uniform scale of the object, 1 = as authored: a number above
        /// 0. None for the scale that the scene places the object at.
        scale: Option<f64>,
        controls: BTreeMap<String, f64>,
        raise: Raise,
    },
}

/// The fields of a placed scene object.
#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a scene object, { removed: true } or { pose, scale, controls, raise_m }"
)]
struct PlacedFields {
    pose: Pose,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    controls: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Raise::is_none")]
    raise_m: Raise,
}

/// The scale of a placed scene object as its entry writes it: none for an
/// entry without one, else a number above 0.
fn placed_scale(scale: Option<f64>) -> Result<Option<f64>, Error> {
    scale
        .map(|written| scale_above_zero(written, "the scale that the scene places the object at"))
        .transpose()
}

impl Serialize for SceneObject {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let entry = match self {
            SceneObject::Removed => Entry::Removed,
            SceneObject::Placed {
                pose,
                scale,
                controls,
                raise,
            } => Entry::Value(PlacedFields {
                pose: pose.clone(),
                scale: *scale,
                controls: controls.clone(),
                raise_m: *raise,
            }),
        };
        entry.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SceneObject {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<SceneObject, D::Error> {
        match Entry::<PlacedFields>::deserialize(deserializer)? {
            Entry::Removed => Ok(SceneObject::Removed),
            Entry::Kept => Err(serde::de::Error::custom(
                "`kept` drops an entry of a base, in a world document that extends one",
            )),
            Entry::Value(PlacedFields {
                pose,
                scale,
                controls,
                raise_m,
            }) => Ok(SceneObject::Placed {
                pose,
                scale: placed_scale(scale).map_err(serde::de::Error::custom)?,
                controls,
                raise: raise_m,
            }),
        }
    }
}

/// The initial liquid of a spawned container: the fluid class and the share
/// of the container's capacity it holds, above 0 and at most 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FillFields", into = "FillFields")]
pub struct Fill {
    pub fluid: String,
    pub fraction: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields, expecting = "a fill, { fluid, fraction }")]
struct FillFields {
    fluid: String,
    fraction: f64,
}

impl TryFrom<FillFields> for Fill {
    type Error = Error;

    fn try_from(fields: FillFields) -> Result<Fill, Error> {
        let fluid = named(fields.fluid, "fluid", "a fluid class, such as `water`")?;
        let in_range = fields.fraction > 0.0 && fields.fraction <= 1.0;
        if !in_range {
            return Err(Error::rule(format!(
                "the fraction {} is not above 0 and at most 1; write the share of the container's capacity",
                fields.fraction
            )));
        }
        Ok(Fill {
            fluid,
            fraction: fields.fraction,
        })
    }
}

impl From<Fill> for FillFields {
    fn from(fill: Fill) -> FillFields {
        FillFields {
            fluid: fill.fluid,
            fraction: fill.fraction,
        }
    }
}

/// An object spawned into the world. An omitted `physics`, `mass` or control
/// takes the value of the asset in the catalogue. An omitted `fill` leaves a
/// container empty. A raised object stands on a riser, at its pose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ObjectFields", into = "ObjectFields")]
pub struct Object {
    pub asset: AssetRef,
    pub pose: Pose,
    pub scale: f64,
    pub physics: Option<Physics>,
    pub mass: Option<f64>,
    pub controls: BTreeMap<String, f64>,
    pub fill: Option<Fill>,
    pub raise: Raise,
}

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "an object, { asset, pose, scale, physics, mass, controls, fill, raise_m }"
)]
struct ObjectFields {
    asset: AssetRef,
    pose: Pose,
    #[serde(skip_serializing_if = "Option::is_none")]
    scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    physics: Option<Physics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mass: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    controls: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fill: Option<Fill>,
    #[serde(default, skip_serializing_if = "Raise::is_none")]
    raise_m: Raise,
}

impl TryFrom<ObjectFields> for Object {
    type Error = Error;

    fn try_from(fields: ObjectFields) -> Result<Object, Error> {
        fields.asset.check_kind(AssetKind::Object)?;
        if let Some(mass) = fields.mass {
            let above_zero = mass > 0.0;
            if !above_zero {
                return Err(Error::rule(format!(
                    "the mass {mass} is not above 0; write a mass above 0 kg, or leave it out for the mass of the catalogue"
                )));
            }
        }
        Ok(Object {
            asset: fields.asset,
            pose: fields.pose,
            scale: positive_scale(fields.scale)?,
            physics: fields.physics,
            mass: fields.mass,
            controls: fields.controls,
            fill: fields.fill,
            raise: fields.raise_m,
        })
    }
}

impl From<Object> for ObjectFields {
    fn from(object: Object) -> ObjectFields {
        ObjectFields {
            asset: object.asset,
            pose: object.pose,
            scale: written_scale(object.scale),
            physics: object.physics,
            mass: object.mass,
            controls: object.controls,
            fill: object.fill,
            raise_m: object.raise,
        }
    }
}

/// A riser that its stand or its raise left, which stays where it stands,
/// fixed in place: a platform built to measure, an instance of no asset.
/// Its deck is `width_m` along its own x by `depth_m` along its own y, and
/// `height_m` is the height of the top of its deck above its origin, the
/// height of a riser ([`Raise::LOWEST_M`], [`Raise::HIGHEST_M`]). Written
/// among the `objects` of a document as `{ riser: { width_m, depth_m,
/// height_m }, pose }`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RiserFields", into = "RiserFields")]
pub struct Riser {
    pub width_m: f64,
    pub depth_m: f64,
    pub height_m: f64,
    pub pose: Pose,
}

/// The key that makes an entry of `objects` a riser.
pub(crate) const RISER_KEY: &str = "riser";

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a riser, { riser: { width_m, depth_m, height_m }, pose }"
)]
struct RiserFields {
    riser: RiserSize,
    pose: Pose,
}

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "the size of a riser, { width_m, depth_m, height_m }"
)]
struct RiserSize {
    width_m: f64,
    depth_m: f64,
    height_m: f64,
}

impl TryFrom<RiserFields> for Riser {
    type Error = Error;

    fn try_from(fields: RiserFields) -> Result<Riser, Error> {
        let RiserSize {
            width_m,
            depth_m,
            height_m,
        } = fields.riser;
        for (side, metres) in [("width_m", width_m), ("depth_m", depth_m)] {
            let above_zero = metres > 0.0;
            if !above_zero {
                return Err(Error::rule(format!(
                    "the {side} {metres} of the riser is not above 0; write the side of its deck in metres"
                )));
            }
        }
        if !is_riser_height(height_m) {
            return Err(Error::rule(format!(
                "the height_m {height_m} of the riser is not from {} m to {} m, the heights of a riser",
                Raise::LOWEST_M,
                Raise::HIGHEST_M
            )));
        }
        Ok(Riser {
            width_m,
            depth_m,
            height_m,
            pose: fields.pose,
        })
    }
}

impl From<Riser> for RiserFields {
    fn from(riser: Riser) -> RiserFields {
        RiserFields {
            riser: RiserSize {
                width_m: riser.width_m,
                depth_m: riser.depth_m,
                height_m: riser.height_m,
            },
            pose: riser.pose,
        }
    }
}

/// Whether `value`, an entry of `objects`, writes a riser: it holds the key
/// [`RISER_KEY`].
pub(crate) fn writes_a_riser(value: &Value) -> bool {
    value
        .as_object()
        .is_some_and(|fields| fields.contains_key(RISER_KEY))
}

/// An entry of `objects` of a setup record: an object, or a riser that its
/// stand or its raise left.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RecordedObject {
    Object(Object),
    Riser(Riser),
}

impl Serialize for RecordedObject {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            RecordedObject::Object(object) => object.serialize(serializer),
            RecordedObject::Riser(riser) => riser.serialize(serializer),
        }
    }
}

/// An entry that holds the key [`RISER_KEY`] is a riser, and any other is
/// an object.
impl<'de> Deserialize<'de> for RecordedObject {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let read = match writes_a_riser(&value) {
            true => serde_path_to_error::deserialize(value).map(RecordedObject::Riser),
            false => serde_path_to_error::deserialize(value).map(RecordedObject::Object),
        };
        read.map_err(serde::de::Error::custom)
    }
}

/// Refuses a name that an object of `objects` and a riser of `risers`
/// share: a document writes both in its `objects`, by their names.
/// Refuses a scene whose asset is not a scene and an object whose asset is
/// not an object, by the field of the asset: a document that reads back
/// names a scene in `scene.asset` and an object in each
/// `objects.<name>.asset`.
pub(crate) fn check_asset_kinds(
    scene: &Scene,
    objects: &BTreeMap<Name, Object>,
) -> Result<(), Error> {
    let of_the_objects = objects
        .iter()
        .map(|(name, object)| (AssetField::Object(name), &object.asset));
    for (field, asset) in std::iter::once((AssetField::Scene, &scene.asset)).chain(of_the_objects) {
        asset
            .check_kind(field.kind())
            .map_err(|refusal| Error::field(field.to_string(), refusal.to_string()))?;
    }
    Ok(())
}

pub(crate) fn check_riser_names(
    objects: &BTreeMap<Name, Object>,
    risers: &BTreeMap<Name, Riser>,
) -> Result<(), Error> {
    match risers.keys().find(|name| objects.contains_key(*name)) {
        Some(shared) => Err(Error::field(
            format!("objects.{shared}"),
            "is the name of an object and of a riser; a document writes both in `objects`, so give one of the two another name",
        )),
        None => Ok(()),
    }
}

/// `objects` and `risers` as the one map of `objects` that a setup record
/// writes, with the refusal of [`check_riser_names`].
pub(crate) fn recorded_objects(
    objects: BTreeMap<Name, Object>,
    risers: BTreeMap<Name, Riser>,
) -> Result<BTreeMap<Name, RecordedObject>, Error> {
    check_riser_names(&objects, &risers)?;
    let objects = objects
        .into_iter()
        .map(|(name, object)| (name, RecordedObject::Object(object)));
    let risers = risers
        .into_iter()
        .map(|(name, riser)| (name, RecordedObject::Riser(riser)));
    Ok(objects.chain(risers).collect())
}

/// The objects and the risers of `recorded`, the `objects` of a document.
pub(crate) fn objects_and_risers(
    recorded: BTreeMap<Name, RecordedObject>,
) -> (BTreeMap<Name, Object>, BTreeMap<Name, Riser>) {
    let mut objects = BTreeMap::new();
    let mut risers = BTreeMap::new();
    for (name, entry) in recorded {
        match entry {
            RecordedObject::Object(object) => {
                objects.insert(name, object);
            }
            RecordedObject::Riser(riser) => {
                risers.insert(name, riser);
            }
        }
    }
    (objects, risers)
}

/// How an object takes part in physics, as `scene.spawn_object` takes it:
/// written `dynamic`, `static` or `none`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Physics {
    Dynamic,
    Static,
    None,
}

impl TryFrom<String> for Physics {
    type Error = Error;

    fn try_from(word: String) -> Result<Physics, Error> {
        match word.as_str() {
            "dynamic" => Ok(Physics::Dynamic),
            "static" => Ok(Physics::Static),
            "none" => Ok(Physics::None),
            other => Err(Error::rule(format!(
                "the physics `{other}` is none of dynamic, static and none; write one of them"
            ))),
        }
    }
}

impl From<Physics> for String {
    fn from(physics: Physics) -> String {
        match physics {
            Physics::Dynamic => "dynamic",
            Physics::Static => "static",
            Physics::None => "none",
        }
        .to_owned()
    }
}

/// The settings of one light of the scene, by its id: each the last value a
/// `lighting.set_*` call gave it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LightFields")]
pub struct Light {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<Point>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cone: Option<Cone>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orientation: Option<[f64; 4]>,
}

#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a light, { intensity, color, position, direction, cone, orientation }"
)]
struct LightFields {
    intensity: Option<f64>,
    color: Option<[f64; 3]>,
    position: Option<Point>,
    direction: Option<[f64; 3]>,
    cone: Option<Cone>,
    orientation: Option<[f64; 4]>,
}

impl TryFrom<LightFields> for Light {
    type Error = Error;

    fn try_from(fields: LightFields) -> Result<Light, Error> {
        let light = Light {
            intensity: fields.intensity,
            color: fields.color,
            position: fields.position,
            direction: fields.direction,
            cone: fields.cone,
            orientation: fields
                .orientation
                .map(crate::geometry::unit_quaternion)
                .transpose()?,
        };
        if light == Light::EMPTY {
            return Err(Error::rule(
                "a light entry names at least one setting: intensity, color, position, direction, cone or orientation",
            ));
        }
        Ok(light)
    }
}

impl Light {
    pub const EMPTY: Light = Light {
        intensity: None,
        color: None,
        position: None,
        direction: None,
        cone: None,
        orientation: None,
    };
}

/// The cone of a spot light, radians.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a cone, { inner_angle, outer_angle }"
)]
pub struct Cone {
    pub inner_angle: f64,
    pub outer_angle: f64,
}

/// The settings of one material, by its id: each the last value a
/// `materials.set_*` call gave it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MaterialFields")]
pub struct Material {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish: Option<Finish>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, expecting = "a material, { color, finish }")]
struct MaterialFields {
    color: Option<[f64; 3]>,
    finish: Option<Finish>,
}

impl TryFrom<MaterialFields> for Material {
    type Error = Error;

    fn try_from(fields: MaterialFields) -> Result<Material, Error> {
        let material = Material {
            color: fields.color,
            finish: fields.finish,
        };
        if material == Material::EMPTY {
            return Err(Error::rule(
                "a material entry names at least one setting: color or finish",
            ));
        }
        Ok(material)
    }
}

impl Material {
    pub const EMPTY: Material = Material {
        color: None,
        finish: None,
    };
}

/// The finish of a material, as `materials.set_material_finish` takes it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, expecting = "a finish, { metallic, roughness }")]
pub struct Finish {
    pub metallic: f64,
    pub roughness: f64,
}

/// A named location of the task: a landmark of an object, which names a
/// work surface by the landmark it stands on, a named pose of the scene or
/// a region of the world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LocationFields", into = "LocationFields")]
pub enum Location {
    Landmark { object: Name, landmark: String },
    At(Name),
    In(Name),
}

#[derive(Serialize, Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "a location, { object, landmark }, { at } or { in }"
)]
struct LocationFields {
    #[serde(skip_serializing_if = "Option::is_none")]
    object: Option<Name>,
    #[serde(skip_serializing_if = "Option::is_none")]
    landmark: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    at: Option<Name>,
    #[serde(rename = "in", skip_serializing_if = "Option::is_none")]
    region: Option<Name>,
}

impl TryFrom<LocationFields> for Location {
    type Error = Error;

    fn try_from(fields: LocationFields) -> Result<Location, Error> {
        match fields {
            LocationFields {
                object: Some(object),
                landmark: Some(landmark),
                at: None,
                region: None,
            } => Ok(Location::Landmark { object, landmark }),
            LocationFields {
                object: None,
                landmark: None,
                at: Some(at),
                region: None,
            } => Ok(Location::At(at)),
            LocationFields {
                object: None,
                landmark: None,
                at: None,
                region: Some(region),
            } => Ok(Location::In(region)),
            _ => Err(Error::rule(
                "a location is { object, landmark } (a landmark of an object, a work surface among them), { at } (a named pose) or { in } (a named region)",
            )),
        }
    }
}

impl From<Location> for LocationFields {
    fn from(location: Location) -> LocationFields {
        let (object, landmark, at, region) = match location {
            Location::Landmark { object, landmark } => (Some(object), Some(landmark), None, None),
            Location::At(at) => (None, None, Some(at), None),
            Location::In(region) => (None, None, None, Some(region)),
        };
        LocationFields {
            object,
            landmark,
            at,
            region,
        }
    }
}

/// An entry of a map of a world document: a value, or a mark that drops the
/// base's entry of the key (`{ removed: true }`), or, in `scene_objects`,
/// a mark that drops it so the scene object stays as the scene places it
/// (`{ kept: true }`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Entry<T> {
    Removed,
    Kept,
    Value(T),
}

impl<T: Serialize> Serialize for Entry<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mark = |key: &str| Value::Object(Map::from_iter([(key.to_owned(), Value::Bool(true))]));
        match self {
            Entry::Removed => mark("removed").serialize(serializer),
            Entry::Kept => mark("kept").serialize(serializer),
            Entry::Value(value) => value.serialize(serializer),
        }
    }
}

/// The parser of the marks: an object that holds a mark key is that mark,
/// written `{ <mark>: true }` alone; any other value is the entry's value.
impl<'de, T: DeserializeOwned> Deserialize<'de> for Entry<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Entry<T>, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let marked = value.as_object().and_then(|fields| {
            [("removed", Entry::Removed), ("kept", Entry::Kept)]
                .into_iter()
                .find(|(key, _)| fields.contains_key(*key))
                .map(|(key, entry)| (key, entry, fields))
        });
        let Some((key, entry, fields)) = marked else {
            return serde_path_to_error::deserialize(value)
                .map(Entry::Value)
                .map_err(serde::de::Error::custom);
        };
        if fields.len() != 1 || fields[key] != Value::Bool(true) {
            return Err(serde::de::Error::custom(format!(
                "`{key}` is `true` for a {key} entry; write `{key}: true` or the entry's fields"
            )));
        }
        Ok(entry)
    }
}

/// The fields of a world document as written, before its base is resolved.
/// An entry holds samplers in a world pattern, and the pattern adds
/// entries of an item kind to `objects`, `work_cell_parameters`,
/// `min_spacing_m` and `stations`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorldFields {
    pub manifest: Manifest,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub catalogue: Option<Catalogue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extends: Option<Manifest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene: Option<Sampled<Scene>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub robots: BTreeMap<RobotName, Entry<Sampled<Robot>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scene_objects: BTreeMap<Name, Entry<Sampled<SceneObject>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub objects: BTreeMap<Name, Entry<ObjectEntry>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lighting: BTreeMap<String, Entry<Sampled<Light>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub materials: BTreeMap<String, Entry<Sampled<Material>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub daylight: Option<Entry<Sampled<Daylight>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<Name, Entry<Sampled<Region>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub locations: BTreeMap<Name, Entry<Sampled<Location>>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub work_cell_parameters: BTreeMap<ParameterName, Entry<WorkCellParameter>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_spacing_m: Option<MinSpacing>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stations: Option<Vec<FixedStation>>,
}

/// A world document as written: it may extend a base.
/// [`WorldDocument::resolve`] gives the concrete [`World`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorldDocument {
    pub(crate) fields: WorldFields,
}

impl WorldDocument {
    /// Parses JSON5 text as a world document. Refuses a text whose root key or
    /// kind is not `simulation_schema: "world/v1"` before it reads another
    /// field, then each field by its rule.
    pub fn parse(text: &str) -> Result<WorldDocument, Error> {
        let document = Document::parse(text, WORLD)?;
        if !document.holds("manifest") {
            return Err(Error::rule(
                "the world has no manifest; add `manifest: { name: \"<its name>\", revision: 1 }`",
            ));
        }
        let fields: WorldFields = document.read()?;
        check_name_rules(&fields)?;
        Ok(WorldDocument { fields })
    }

    /// The name and revision of the document.
    pub fn manifest(&self) -> &Manifest {
        &self.fields.manifest
    }

    /// The concrete world of fields that extend no base. `origin` says where
    /// they come from: the refusal of a missing catalogue or scene says where
    /// it was looked for, and a scene object a base keeps has no entry.
    /// Refuses the fields of a world pattern.
    pub(crate) fn into_world(self, origin: Origin) -> Result<World, Error> {
        let fields = self.fields;
        if fields.extends.is_some() {
            return Err(Error::Unresolved(fields.manifest.name));
        }
        let (catalogue, scene) = fields.catalogue_and_scene(origin)?;
        let scene = concrete_value("scene", scene)?;
        if !fields.work_cell_parameters.is_empty() {
            return Err(pattern_field("work_cell_parameters"));
        }
        if fields.min_spacing_m.is_some() {
            return Err(pattern_field("min_spacing_m"));
        }
        if fields.stations.is_some() {
            return Err(pattern_field("stations"));
        }
        let maps = fields.concrete_maps(origin)?;
        let world = World {
            manifest: fields.manifest,
            catalogue,
            scene,
            robots: maps.robots,
            scene_objects: maps.scene_objects,
            objects: maps.objects,
            risers: maps.risers,
            lighting: maps.lighting,
            materials: maps.materials,
            daylight: maps.daylight,
            regions: maps.regions,
            locations: maps.locations,
        };
        check_region_names(&world)?;
        Ok(world)
    }
}

/// Where the fields of a concrete world come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Origin {
    /// One document that extends no base.
    Alone,
    /// A document merged with its bases.
    WithBases,
}

/// The refusal of a field that only a world pattern has, in a concrete
/// world.
fn pattern_field(field: &str) -> Error {
    Error::field(
        field,
        "is a field of a world pattern; resolve the world as a pattern, or leave the field out",
    )
}

/// The refusal of a sampler at `field` of a concrete world.
pub(crate) fn sampler_in_concrete_world(field: impl Into<String>) -> Error {
    Error::field(
        field,
        "holds a sampler, so the world is a world pattern; expand it with a seed, or write each value",
    )
}

/// The value of an entry that holds no sampler, named by `field`.
fn concrete_value<T: Clone>(field: &str, entry: &Sampled<T>) -> Result<T, Error> {
    match entry {
        Sampled::Fixed(value) => Ok(value.clone()),
        Sampled::Drawn(_) => Err(sampler_in_concrete_world(field)),
    }
}

/// The maps of a world, every entry a value.
pub(crate) struct ConcreteMaps {
    robots: BTreeMap<RobotName, Robot>,
    scene_objects: BTreeMap<Name, SceneObject>,
    objects: BTreeMap<Name, Object>,
    risers: BTreeMap<Name, Riser>,
    lighting: BTreeMap<String, Light>,
    materials: BTreeMap<String, Material>,
    daylight: Option<Daylight>,
    regions: BTreeMap<Name, Region>,
    locations: BTreeMap<Name, Location>,
}

impl WorldFields {
    /// The catalogue and the scene of fields whose bases are folded in,
    /// refused when neither the world nor its bases name one, as `origin`
    /// says.
    pub(crate) fn catalogue_and_scene(
        &self,
        origin: Origin,
    ) -> Result<(Catalogue, &Sampled<Scene>), Error> {
        let unnamed = |field: &str, what: &str, form: &str| {
            let reason = match origin {
                Origin::Alone => format!("a world that extends no base names its {what}"),
                Origin::WithBases => format!("neither the world nor its bases name a {what}"),
            };
            Error::field(field, format!("{reason}; add {form}"))
        };
        let catalogue = self.catalogue.clone().ok_or_else(|| {
            unnamed(
                "catalogue",
                "catalogue release",
                "`catalogue: \"<digest of the release>\"`, or `catalogue: \"local\"` for a local catalogue",
            )
        })?;
        let scene = self
            .scene
            .as_ref()
            .ok_or_else(|| unnamed("scene", "scene", "`scene: { asset: \"scene/<id>\" }`"))?;
        Ok((catalogue, scene))
    }

    /// The maps of a document, every entry a value. A document that extends
    /// no base is refused `kept`, and `removed` outside `scene_objects`: each
    /// drops an entry of a base. In a document merged with its bases, a kept
    /// scene object stands as the scene has it, under no entry. An entry that
    /// holds a sampler, adds objects of an item kind or has a furnish pose is
    /// refused.
    pub(crate) fn concrete_maps(&self, origin: Origin) -> Result<ConcreteMaps, Error> {
        let marked = self.marked_maps(origin)?;
        let robots = concrete_values("robots", marked.robots)?;
        let scene_objects = concrete_values("scene_objects", marked.scene_objects)?;
        let mut objects = BTreeMap::new();
        let mut risers = BTreeMap::new();
        for (name, entry) in marked.objects {
            match entry {
                ObjectEntry::Object(object) => {
                    let object = concrete_value(&format!("objects.{name}"), object)?;
                    objects.insert(name.clone(), object);
                }
                ObjectEntry::Riser(riser) => {
                    risers.insert(name.clone(), riser.clone());
                }
                ObjectEntry::ItemKind(_) | ObjectEntry::Furnished(_) => {
                    return Err(sampler_in_concrete_world(format!("objects.{name}")));
                }
            }
        }
        Ok(ConcreteMaps {
            robots,
            scene_objects,
            objects,
            risers,
            lighting: concrete_values("lighting", marked.lighting)?,
            materials: concrete_values("materials", marked.materials)?,
            daylight: marked
                .daylight
                .map(|daylight| concrete_value("daylight", daylight))
                .transpose()?,
            regions: concrete_values("regions", marked.regions)?,
            locations: concrete_values("locations", marked.locations)?,
        })
    }

    /// The entries of the maps of a document, with the refusals of the marks
    /// of [`WorldFields::concrete_maps`]; a removed scene object is the value
    /// [`SceneObject::Removed`].
    pub(crate) fn marked_maps(&self, origin: Origin) -> Result<MarkedMaps<'_>, Error> {
        let scene_objects = self.scene_objects.iter().filter_map(|(name, entry)| {
            let object = match (entry, origin) {
                (Entry::Value(object), _) => object,
                (Entry::Removed, _) => &REMOVED_SCENE_OBJECT,
                (Entry::Kept, Origin::WithBases) => return None,
                (Entry::Kept, Origin::Alone) => {
                    return Some(Err(Error::field(
                        format!("scene_objects.{name}"),
                        "`kept` drops an entry of a base; this world extends no base",
                    )));
                }
            };
            Some(Ok((name, object)))
        });
        Ok(MarkedMaps {
            robots: entry_values("robots", &self.robots)?,
            scene_objects: scene_objects.collect::<Result<_, _>>()?,
            objects: entry_values("objects", &self.objects)?,
            lighting: entry_values("lighting", &self.lighting)?,
            materials: entry_values("materials", &self.materials)?,
            daylight: daylight_value(&self.daylight)?,
            regions: entry_values("regions", &self.regions)?,
            locations: entry_values("locations", &self.locations)?,
            work_cell_parameters: entry_values("work_cell_parameters", &self.work_cell_parameters)?,
        })
    }
}

/// A scene object that the world removes, as an entry.
static REMOVED_SCENE_OBJECT: Sampled<SceneObject> = Sampled::Fixed(SceneObject::Removed);

/// The entries of the maps of a document whose marks are resolved.
pub(crate) struct MarkedMaps<'a> {
    pub(crate) robots: BTreeMap<&'a RobotName, &'a Sampled<Robot>>,
    pub(crate) scene_objects: BTreeMap<&'a Name, &'a Sampled<SceneObject>>,
    pub(crate) objects: BTreeMap<&'a Name, &'a ObjectEntry>,
    pub(crate) lighting: BTreeMap<&'a String, &'a Sampled<Light>>,
    pub(crate) materials: BTreeMap<&'a String, &'a Sampled<Material>>,
    pub(crate) daylight: Option<&'a Sampled<Daylight>>,
    pub(crate) regions: BTreeMap<&'a Name, &'a Sampled<Region>>,
    pub(crate) locations: BTreeMap<&'a Name, &'a Sampled<Location>>,
    pub(crate) work_cell_parameters: BTreeMap<&'a ParameterName, &'a WorkCellParameter>,
}

/// The values of entries that hold no sampler, each named by `field` and
/// its key.
fn concrete_values<K: Ord + Clone + std::fmt::Display, T: Clone>(
    field: &str,
    entries: BTreeMap<&K, &Sampled<T>>,
) -> Result<BTreeMap<K, T>, Error> {
    entries
        .into_iter()
        .map(|(key, entry)| {
            Ok((
                key.clone(),
                concrete_value(&format!("{field}.{key}"), entry)?,
            ))
        })
        .collect()
}

/// The values of a map whose entries drop nothing, named by `field`.
fn entry_values<'a, K: Ord + std::fmt::Display, T>(
    field: &str,
    entries: &'a BTreeMap<K, Entry<T>>,
) -> Result<BTreeMap<&'a K, &'a T>, Error> {
    entries
        .iter()
        .map(|(key, entry)| match entry {
            Entry::Value(value) => Ok((key, value)),
            Entry::Removed => Err(Error::field(
                format!("{field}.{key}"),
                "`removed` drops an entry of a base; this world extends no base",
            )),
            Entry::Kept => Err(kept_outside_scene_objects(field, key)),
        })
        .collect()
}

/// The daylight of a document whose entry drops nothing.
fn daylight_value(
    entry: &Option<Entry<Sampled<Daylight>>>,
) -> Result<Option<&Sampled<Daylight>>, Error> {
    match entry {
        None => Ok(None),
        Some(Entry::Value(daylight)) => Ok(Some(daylight)),
        Some(Entry::Removed) => Err(Error::field(
            "daylight",
            "`removed` drops the daylight of a base; this world extends no base",
        )),
        Some(Entry::Kept) => Err(kept_daylight()),
    }
}

/// The refusal of `{ kept: true }` as the daylight.
pub(crate) fn kept_daylight() -> Error {
    Error::field(
        "daylight",
        "`kept` drops a `scene_objects` entry of a base; write `removed: true` to drop the daylight of a base, or the daylight's settings",
    )
}

/// The refusal of `{ kept: true }` at `key` of `field`, a map other than
/// `scene_objects`.
pub(crate) fn kept_outside_scene_objects(field: &str, key: &dyn std::fmt::Display) -> Error {
    Error::field(
        format!("{field}.{key}"),
        "`kept` drops a `scene_objects` entry of a base; write `removed: true` to drop this entry, or the entry's fields",
    )
}

/// The rules on names that hold in each document and after each base is
/// resolved: no name of a robot the world stands followed by `_` begins
/// another, and no object shares a name with a scene object. A removed or a
/// kept entry stands nothing, but a removed or a kept scene object keeps its
/// name in the scene.
pub(crate) fn check_name_rules(fields: &WorldFields) -> Result<(), Error> {
    robot_names_free_of_prefixes(
        fields
            .robots
            .iter()
            .filter(|(_, entry)| matches!(entry, Entry::Value(_)))
            .map(|(name, _)| name),
    )?;
    first_shared_name(
        fields
            .objects
            .iter()
            .filter(|(_, entry)| {
                matches!(
                    entry,
                    Entry::Value(
                        ObjectEntry::Object(_) | ObjectEntry::Riser(_) | ObjectEntry::Furnished(_)
                    )
                )
            })
            .map(|(name, _)| name),
        |name| {
            matches!(
                fields.scene_objects.get(name),
                Some(Entry::Value(_) | Entry::Removed | Entry::Kept)
            )
        },
    )
}

/// Object names, riser names and scene object names share one namespace.
pub(crate) fn check_namespaces(world: &World) -> Result<(), Error> {
    check_riser_names(&world.objects, &world.risers)?;
    first_shared_name(world.objects.keys().chain(world.risers.keys()), |name| {
        world.scene_objects.contains_key(name)
    })
}

/// Each location `in` a region names a region of the world.
pub(crate) fn check_region_names(world: &World) -> Result<(), Error> {
    for (name, location) in &world.locations {
        let Location::In(region) = location else {
            continue;
        };
        if !world.regions.contains_key(region) {
            return Err(no_such_region(format!("locations.{name}"), region));
        }
    }
    Ok(())
}

/// The refusal of `region` at `field`, which names no region of the world.
pub(crate) fn no_such_region(field: String, region: &Name) -> Error {
    Error::field(
        field,
        format!("names the region `{region}`, which the world does not declare in `regions`"),
    )
}

/// The refusal of the first of `objects` that `in_the_scene` holds as the
/// name of a scene object.
fn first_shared_name<'a>(
    mut objects: impl Iterator<Item = &'a Name>,
    in_the_scene: impl Fn(&Name) -> bool,
) -> Result<(), Error> {
    match objects.find(|name| in_the_scene(name)) {
        Some(name) => Err(Error::NameInBothNamespaces(name.to_string())),
        None => Ok(()),
    }
}

pub(crate) fn robot_names_free_of_prefixes<'a>(
    names: impl Iterator<Item = &'a RobotName> + Clone,
) -> Result<(), Error> {
    for shorter in names.clone() {
        if let Some(longer) = names.clone().find(|longer| shorter.prefixes(longer)) {
            return Err(Error::RobotNamePrefix {
                shorter: shorter.to_string(),
                longer: longer.to_string(),
            });
        }
    }
    Ok(())
}

impl World {
    /// Parses JSON5 text as a concrete world: a world document that extends no
    /// base.
    pub fn parse(text: &str) -> Result<World, Error> {
        WorldDocument::parse(text)?.into_world(Origin::Alone)
    }

    /// The document of this world. Refuses a number of the world that a
    /// document cannot hold, by its path: a float that is not finite, or a
    /// number beyond 2^53. Refuses an asset of the other kind than its field
    /// takes ([`check_asset_kinds`]).
    pub fn document(&self) -> Result<Document, Error> {
        check_asset_kinds(&self.scene, &self.objects)?;
        check_riser_names(&self.objects, &self.risers)?;
        Ok(Document::of(WORLD, &self.fields())?)
    }

    /// The world as JSON5 text, with the refusals of [`World::document`].
    pub fn to_json5(&self) -> Result<String, Error> {
        Ok(self.document()?.to_json5())
    }

    /// Each asset that the world names, with the field that names it: its
    /// scene, then each object by its name. A riser is an instance of no
    /// asset.
    pub fn assets(&self) -> impl Iterator<Item = (AssetField<'_>, &AssetRef)> {
        let objects = self
            .objects
            .iter()
            .map(|(name, object)| (AssetField::Object(name), &object.asset));
        std::iter::once((AssetField::Scene, &self.scene.asset)).chain(objects)
    }

    /// Whether the scene and each object of the world name the version of
    /// their asset. Such a world builds on each catalogue release that holds
    /// these versions; a world with an asset at no version builds on its own
    /// release only ([`World::asset_bound_to_its_release`]).
    pub fn versioned(&self) -> bool {
        self.assets().all(|(_, asset)| asset.version().is_some())
    }

    /// The release rule of a world, for a simulation that runs `release`:
    /// the first asset of the world that names no version ([`World::assets`]),
    /// with its field, when the world names another catalogue release than
    /// `release`. An asset with no version is the live version of the release
    /// that its world names, so such a world builds on that release only.
    /// None for a world that builds on `release`: it names `release`, or
    /// each of its assets names a version.
    pub fn asset_bound_to_its_release(
        &self,
        release: &Catalogue,
    ) -> Option<(AssetField<'_>, &AssetRef)> {
        if self.catalogue == *release {
            return None;
        }
        self.assets().find(|(_, asset)| asset.version().is_none())
    }

    /// The world with each asset at no version: the scene and each object at
    /// the live version of the catalogue release that builds it.
    pub fn without_versions(&self) -> World {
        let mut world = self.clone();
        world.scene.asset = world.scene.asset.without_version();
        for object in world.objects.values_mut() {
            object.asset = object.asset.without_version();
        }
        world
    }

    /// The world on `release` with each asset at no version
    /// ([`World::without_versions`]): the scene and each object at the live
    /// version of `release`. It builds on `release`
    /// ([`World::asset_bound_to_its_release`]).
    pub fn at_the_live_versions_of(&self, release: &Catalogue) -> World {
        World {
            catalogue: release.clone(),
            ..self.without_versions()
        }
    }

    /// Whether `other` sets up the same world, whatever the two manifests
    /// say, with the limbs of each robot alike ([`Limbs::alike`]) rather than
    /// equal: a measured joint moves by a hair from one read to the next. An
    /// asset at a version and the same asset at no version are not the same.
    /// The two catalogue releases are part of the two setups, unless each
    /// asset of the two worlds names a version ([`World::versioned`]): an
    /// asset with no version is the live version of the release that its
    /// world names, so two such worlds on two releases are not the same.
    pub fn same_setup_as(&self, other: &World) -> bool {
        let on_one_release = self.catalogue == other.catalogue;
        let on_each_release = self.versioned() && other.versioned();
        if !on_one_release && !on_each_release {
            return false;
        }
        let limbs_alike =
            self.robots.len() == other.robots.len()
                && self.robots.iter().zip(&other.robots).all(
                    |((name, mine), (other_name, theirs))| {
                        name == other_name
                            && match (&mine.limbs, &theirs.limbs) {
                                (Some(mine), Some(theirs)) => mine.alike(theirs),
                                (mine, theirs) => mine.is_none() && theirs.is_none(),
                            }
                    },
                );
        let without_limbs = |world: &World| {
            let mut world = world.clone();
            world.manifest = other.manifest.clone();
            world.catalogue = other.catalogue.clone();
            for robot in world.robots.values_mut() {
                robot.limbs = None;
            }
            world
        };
        limbs_alike && without_limbs(self) == without_limbs(other)
    }

    pub(crate) fn fields(&self) -> WorldFields {
        WorldFields {
            manifest: self.manifest.clone(),
            catalogue: Some(self.catalogue.clone()),
            extends: None,
            scene: Some(Sampled::Fixed(self.scene.clone())),
            robots: value_entries(&self.robots),
            scene_objects: value_entries(&self.scene_objects),
            objects: self
                .objects
                .iter()
                .map(|(name, object)| {
                    let entry = ObjectEntry::Object(Sampled::Fixed(object.clone()));
                    (name.clone(), Entry::Value(entry))
                })
                .chain(self.risers.iter().map(|(name, riser)| {
                    (
                        name.clone(),
                        Entry::Value(ObjectEntry::Riser(riser.clone())),
                    )
                }))
                .collect(),
            lighting: value_entries(&self.lighting),
            materials: value_entries(&self.materials),
            daylight: self
                .daylight
                .clone()
                .map(|daylight| Entry::Value(Sampled::Fixed(daylight))),
            regions: value_entries(&self.regions),
            locations: value_entries(&self.locations),
            work_cell_parameters: BTreeMap::new(),
            min_spacing_m: None,
            stations: None,
        }
    }
}

/// Each entry of `map` as a value entry that holds no sampler.
fn value_entries<K: Clone + Ord, T: Clone>(map: &BTreeMap<K, T>) -> BTreeMap<K, Entry<Sampled<T>>> {
    map.iter()
        .map(|(key, value)| (key.clone(), Entry::Value(Sampled::Fixed(value.clone()))))
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{JOINT_SLACK, OPENING_SLACK, SetupRecord};
    use documents_core::Revision;
    use std::collections::BTreeSet;

    pub(crate) const RELEASE: &str =
        "504661c4504661c4504661c4504661c4504661c4504661c4504661c4504661c4";

    /// The world of the ticket's worked example, revision 3.
    pub(crate) fn example_text() -> String {
        format!(
            r#"{{
  simulation_schema: "world/v1",
  manifest: {{ name: "world_3f9a1c27", revision: 3 }},
  catalogue: "{RELEASE}",
  scene: {{ asset: "scene/living_room", scale: 1 }},
  robots: {{ alpha: {{ join: {{ option: "openarm_sim", features: ["ai_brain"] }}, stand: {{ object: "modern_coffee_table_01", landmark: "top", side: "-x" }} }} }},
  scene_objects: {{ mantel_clock_01: {{ removed: true }} }},
  objects: {{ crate: {{ asset: "object/polyhaven_plastic_crate_01", pose: {{ position: [0.55, 0.0, 0.39], yaw: 0.0 }}, physics: "dynamic", mass: 1.6 }} }},
}}"#
        )
    }

    pub(crate) fn example() -> World {
        World::parse(&example_text()).unwrap()
    }

    pub(crate) fn asset(text: &str) -> AssetRef {
        AssetRef::parse(text).unwrap()
    }

    pub(crate) fn name(text: &str) -> Name {
        Name::parse(text).unwrap()
    }

    pub(crate) fn robot(text: &str) -> RobotName {
        RobotName::parse(text).unwrap()
    }

    #[test]
    fn the_worked_example_parses_into_its_fields() {
        let world = example();
        assert_eq!(
            world.manifest,
            Manifest {
                name: "world_3f9a1c27".into(),
                revision: Revision::new(3).unwrap()
            }
        );
        assert_eq!(
            world.catalogue,
            Catalogue::Release(Digest::parse(RELEASE).unwrap())
        );
        assert_eq!(
            world.scene,
            Scene {
                asset: asset("scene/living_room"),
                scale: 1.0
            }
        );
        let alpha = &world.robots[&robot("alpha")];
        assert_eq!(
            alpha.join,
            Join {
                option: "openarm_sim".into(),
                features: vec![Feature::Named("ai_brain".into())],
                core_node: None
            }
        );
        assert_eq!(
            alpha.stand,
            Some(Stand::Surface {
                object: name("modern_coffee_table_01"),
                landmark: "top".into(),
                side: Some(Side::NegX),
                offset: Offset::default(),
                raise: Raise::NONE,
            })
        );
        assert_eq!(
            world.scene_objects[&name("mantel_clock_01")],
            SceneObject::Removed
        );
        let crate_ = &world.objects[&name("crate")];
        assert_eq!(crate_.asset, asset("object/polyhaven_plastic_crate_01"));
        assert_eq!(
            crate_.pose,
            Pose::Yawed {
                position: [0.55, 0.0, 0.39],
                yaw: 0.0
            }
        );
        assert_eq!(
            (crate_.scale, crate_.physics, crate_.mass),
            (1.0, Some(Physics::Dynamic), Some(1.6))
        );
        assert!(
            crate_.controls.is_empty()
                && world.lighting.is_empty()
                && world.materials.is_empty()
                && world.locations.is_empty()
        );
    }

    #[test]
    fn a_world_writes_as_json5_that_parses_back_to_it() {
        let world = example();
        let text = world.to_json5().unwrap();
        assert!(
            text.starts_with("{\n  simulation_schema: \"world/v1\",\n  manifest: {"),
            "{text}"
        );
        assert!(
            !text.contains("scale"),
            "an omitted scale of 1 stays omitted: {text}"
        );
        assert_eq!(World::parse(&text).unwrap(), world);
        assert_eq!(
            World::parse(&text).unwrap().document().unwrap().digest(),
            world.document().unwrap().digest()
        );
    }

    #[test]
    fn a_world_with_a_daylight_writes_it_after_the_materials_and_parses_back_to_it() {
        let text = example_text().replace(
            "\n  objects: {",
            "\n  daylight: { time: \"22:00\", weather: { cloud_cover: 1, rain_mm_h: 4 } }, objects: {",
        );
        let world = World::parse(&text).unwrap();
        let daylight = world.daylight.clone().unwrap();
        assert_eq!(
            (
                daylight.date,
                daylight.time.map(|time| time.to_string()),
                daylight.rate
            ),
            (None, Some("22:00:00".to_owned()), None)
        );
        let written = world.to_json5().unwrap();
        assert!(
            written.find("objects:") < written.find("daylight:"),
            "{written}"
        );
        assert_eq!(World::parse(&written).unwrap(), world);
        assert_eq!(
            World::parse(&text.replace("\"22:00\"", "\"22:00:00\""))
                .unwrap()
                .document()
                .unwrap()
                .digest(),
            world.document().unwrap().digest(),
            "one hour, one text"
        );
    }

    #[test]
    fn a_world_with_a_number_no_document_holds_is_refused_at_its_path() {
        let mut world = example();
        world.objects.get_mut(&name("crate")).unwrap().pose = Pose::Yawed {
            position: [0.0, 0.0, 0.0],
            yaw: f64::NAN,
        };
        assert_eq!(
            world.to_json5().unwrap_err().to_string(),
            "objects.crate.pose.yaw: the number NaN is not finite; a document holds finite numbers only"
        );
        let mut world = example();
        world.scene.scale = 1e16;
        assert_eq!(
            world.document().unwrap_err().to_string(),
            "scene.scale: the number 1e16 is beyond 2^53, the largest magnitude of a number in a document"
        );
    }

    #[test]
    fn another_kind_is_refused_before_the_fields() {
        let other_kind =
            r#"the root key `simulation_schema` holds "world/v2"; this parser reads "world/v1""#;
        let text = example_text()
            .replace("world/v1", "world/v2")
            .replace("manifest", "manifesto");
        assert_eq!(World::parse(&text).unwrap_err().to_string(), other_kind);
        let with_nan = example_text()
            .replace("world/v1", "world/v2")
            .replace("mass: 1.6", "mass: NaN");
        assert_eq!(World::parse(&with_nan).unwrap_err().to_string(), other_kind);
        let other_side = example_text()
            .replace("simulation_schema", "peppy_schema")
            .replace("\n  objects: {", "\n  objects: {}, objects: {");
        assert_eq!(
            World::parse(&other_side).unwrap_err().to_string(),
            r#"the document has no root key `simulation_schema`; add `simulation_schema: "world/v1"` as the first key"#
        );
    }

    #[test]
    fn a_nan_scale_or_mass_is_refused() {
        assert_eq!(
            json5::from_str::<Scene>("{ asset: 'scene/default', scale: NaN }")
                .unwrap_err()
                .to_string(),
            "the scale NaN is not above 0; write a scale above 0, or leave it out for 1"
        );
        assert_eq!(
            json5::from_str::<Object>(
                "{ asset: 'object/box', pose: { at: 'corner_a' }, mass: NaN }"
            )
            .unwrap_err()
            .to_string(),
            "the mass NaN is not above 0; write a mass above 0 kg, or leave it out for the mass of the catalogue"
        );
    }

    /// The `{ ... }` forms a refusal names, in order.
    pub(crate) fn forms_named(refusal: &str) -> Vec<String> {
        refusal
            .split('{')
            .skip(1)
            .filter_map(|rest| rest.split_once('}'))
            .map(|(form, _)| form.trim().to_owned())
            .collect()
    }

    /// The refusal of `text` read as a `T`, as the crate reads a document's
    /// values.
    pub(crate) fn refusal_of<T: DeserializeOwned + std::fmt::Debug>(text: &str) -> String {
        crate::text::from_json5::<T>(text).unwrap_err().to_string()
    }

    /// The field names the forms of a refusal name, marks left out.
    fn fields_named(refusal: &str) -> BTreeSet<String> {
        forms_named(refusal)
            .iter()
            .filter(|form| !form.contains(':'))
            .flat_map(|form| form.split(',').map(|field| field.trim().to_owned()))
            .collect()
    }

    /// The field names serde lists in its refusal of an unknown field.
    fn fields_serde_takes(refusal: &str) -> BTreeSet<String> {
        let (_, listed) = refusal
            .split_once(", expected ")
            .unwrap_or_else(|| panic!("no field list in {refusal}"));
        listed
            .split('`')
            .skip(1)
            .step_by(2)
            .map(str::to_owned)
            .collect()
    }

    /// The refusal of a value of another type and of an unknown field, for
    /// `T` read as the crate reads a document's values.
    fn refusals_of<T: DeserializeOwned + std::fmt::Debug>() -> (String, String) {
        (refusal_of::<T>("1"), refusal_of::<T>("{ zz_unknown: 1 }"))
    }

    /// Every type a document reads from an object names, in the refusal of a
    /// value of another type, the forms to write and no Rust type, and the
    /// fields those forms name are the fields it takes.
    #[test]
    fn every_value_of_another_type_is_refused_with_the_fields_it_takes() {
        use crate::{
            Band, ContentsOn, Control, Count, Holding, Landmark, LandmarkOn, NearPoint, Offset,
            Place, Placement, Reachable, Target, Verdict,
        };
        let cases = [
            ("scene", refusals_of::<Scene>()),
            ("join", refusals_of::<Join>()),
            ("robot", refusals_of::<Robot>()),
            ("limbs", refusals_of::<Limbs>()),
            ("stand", refusals_of::<Stand>()),
            ("scene object", refusals_of::<SceneObject>()),
            ("object", refusals_of::<Object>()),
            ("light", refusals_of::<Light>()),
            ("cone", refusals_of::<Cone>()),
            ("material", refusals_of::<Material>()),
            ("finish", refusals_of::<Finish>()),
            ("daylight", refusals_of::<crate::Daylight>()),
            ("weather", refusals_of::<crate::Weather>()),
            ("location", refusals_of::<Location>()),
            ("pose", refusals_of::<Pose>()),
            ("offset", refusals_of::<Offset>()),
            ("placement", refusals_of::<Placement>()),
            ("region", refusals_of::<crate::Region>()),
            ("holding", refusals_of::<Holding>()),
            ("landmark", refusals_of::<Landmark>()),
            ("band", refusals_of::<Band>()),
            ("target", refusals_of::<Target>()),
            ("place", refusals_of::<Place>()),
            ("landmark_on", refusals_of::<LandmarkOn>()),
            ("contents_on", refusals_of::<ContentsOn>()),
            ("near_point", refusals_of::<NearPoint>()),
            ("reachable", refusals_of::<Reachable>()),
            ("control", refusals_of::<Control>()),
            ("verdict", refusals_of::<Verdict>()),
            ("setup record", refusals_of::<crate::SetupRecord>()),
            ("count", refusals_of::<Count>()),
            (
                "work cell parameter",
                refusals_of::<crate::WorkCellParameter>(),
            ),
            ("seeds", refusals_of::<crate::Seeds>()),
            ("push", refusals_of::<crate::Push>()),
        ];
        for (named, (other_type, unknown)) in cases {
            assert!(other_type.contains("expected "), "{named}: {other_type}");
            for rust in ["struct", "Fields", "variant", "enum"] {
                assert!(!other_type.contains(rust), "{named}: {other_type}");
            }
            assert_eq!(
                fields_named(&other_type),
                fields_serde_takes(&unknown),
                "{named}: {other_type} | {unknown}"
            );
        }
    }

    /// A stand and a location name the same forms whether a value has another
    /// type or its fields form none.
    #[test]
    fn the_two_refusals_of_a_stand_or_a_location_name_the_same_forms() {
        let pairs = [
            (refusal_of::<Stand>("1"), refusal_of::<Stand>("{}")),
            (refusal_of::<Location>("1"), refusal_of::<Location>("{}")),
        ];
        for (other_type, no_form) in pairs {
            assert_eq!(
                forms_named(&other_type),
                forms_named(&no_form),
                "{other_type} | {no_form}"
            );
        }
    }

    /// A placement read on its own, as the first stands hold one, is refused
    /// as a stand: the one noun of where a robot stands.
    #[test]
    fn a_placement_of_another_type_is_refused_as_a_stand() {
        let refusal = refusal_of::<Placement>("1");
        assert!(
            refusal.ends_with("expected a stand, { position, yaw }"),
            "{refusal}"
        );
    }

    #[test]
    fn a_physics_is_one_of_three_words() {
        assert_eq!(
            crate::text::from_json5::<Physics>("\"static\"").unwrap(),
            Physics::Static
        );
        for other in ["springy", "Static", " static", "off"] {
            assert_eq!(
                refusal_of::<Physics>(&format!("{other:?}")),
                format!(
                    "the physics `{other}` is none of dynamic, static and none; write one of them"
                )
            );
        }
        for other in ["1", "{ static: null }"] {
            assert!(
                refusal_of::<Physics>(other).ends_with("expected a string"),
                "{other}: {}",
                refusal_of::<Physics>(other)
            );
        }
    }

    #[test]
    fn a_feature_written_as_an_object_takes_its_two_fields_alone() {
        assert_eq!(
            refusal_of::<Feature>(r#"{ feature: "ai_brain_vla", core_node: "gpu_box", zz: 1 }"#),
            FEATURE_FORM
        );
    }

    #[test]
    fn the_required_fields_are_the_root_key_the_manifest_the_catalogue_and_the_scene() {
        let fields = [
            ("manifest", r#"manifest: { name: "w", revision: 1 }"#),
            ("catalogue", r#"catalogue: "local""#),
            ("scene", r#"scene: { asset: "scene/default" }"#),
        ];
        let minimal = |omitted: &str| {
            let kept = fields
                .iter()
                .filter(|(field, _)| *field != omitted)
                .map(|(_, text)| *text)
                .collect::<Vec<_>>()
                .join(", ");
            format!(r#"{{ simulation_schema: "world/v1", {kept} }}"#)
        };
        let world = World::parse(&minimal("")).unwrap();
        assert_eq!(
            (world.catalogue, world.scene.scale),
            (Catalogue::Local, 1.0)
        );
        for (omitted, expected) in [
            (
                "manifest",
                "the world has no manifest; add `manifest: { name: \"<its name>\", revision: 1 }`",
            ),
            (
                "catalogue",
                "catalogue: a world that extends no base names its catalogue release; add `catalogue: \"<digest of the release>\"`, or `catalogue: \"local\"` for a local catalogue",
            ),
            (
                "scene",
                "scene: a world that extends no base names its scene; add `scene: { asset: \"scene/<id>\" }`",
            ),
        ] {
            assert_eq!(
                World::parse(&minimal(omitted)).unwrap_err().to_string(),
                expected
            );
        }
        assert_eq!(
            World::parse(&minimal("").replace("simulation_schema", "peppy_schema"))
                .unwrap_err()
                .to_string(),
            r#"the document has no root key `simulation_schema`; add `simulation_schema: "world/v1"` as the first key"#
        );
    }

    #[test]
    fn refusals_name_the_field_and_the_rule() {
        let cases = [
            (
                example_text().replace(RELEASE, "504661c4"),
                "catalogue: `504661c4` is not the digest of a catalogue release (64 lowercase hex digits) or `local`",
            ),
            (
                example_text().replace(RELEASE, &RELEASE.to_uppercase()),
                "catalogue: `504661C4504661C4504661C4504661C4504661C4504661C4504661C4504661C4` is not the digest of a catalogue release (64 lowercase hex digits) or `local`",
            ),
            (
                example_text().replace(RELEASE, "Local"),
                "catalogue: `Local` is not the digest of a catalogue release (64 lowercase hex digits) or `local`",
            ),
            (
                example_text().replace("catalogue:", "workflow: 1, catalogue:"),
                "workflow: unknown field `workflow`, expected one of `manifest`, `catalogue`, `extends`, `scene`, `robots`, `scene_objects`, `objects`, `lighting`, `materials`, `daylight`, `regions`, `locations`, `work_cell_parameters`, `min_spacing_m`, `stations`",
            ),
            (
                example_text().replace("scale: 1", "scale: 0"),
                "scene: the scale 0 is not above 0; write a scale above 0, or leave it out for 1",
            ),
            (
                example_text().replace("mass: 1.6", "mass: 0"),
                "objects.crate: the mass 0 is not above 0; write a mass above 0 kg, or leave it out for the mass of the catalogue",
            ),
            (
                example_text().replace("mass: 1.6", "mass: -1"),
                "objects.crate: the mass -1 is not above 0; write a mass above 0 kg, or leave it out for the mass of the catalogue",
            ),
            (
                example_text().replace("crate:", "mantel_clock_01:"),
                "`mantel_clock_01` is an object name and a scene object name; the two share one namespace, so give the object another name",
            ),
            (
                example_text().replace("alpha:", "alpha_2:").replace(
                    "robots: {",
                    "robots: { alpha: { join: { option: \"so101_sim\" } },",
                ),
                "the robot names `alpha` and `alpha_2` cannot stand together: a robot name followed by `_` begins no other, so rename one of the two robots",
            ),
            (
                example_text().replace("crate:", "Crate:"),
                "objects.Crate: the name `Crate` is not lowercase letters, digits and `_`",
            ),
            (
                example_text().replace("position: [0.55, 0.0, 0.39]", "position: [0.55, 0.0]"),
                "objects.crate: pose.position: invalid length 2, expected an array of length 3",
            ),
            (
                example_text().replace(r#"option: "openarm_sim""#, r#"option: " ""#),
                "robots.alpha: join: the option is blank; name an option of the stack",
            ),
            (
                example_text().replace(r#"features: ["ai_brain"]"#, r#"core_node: """#),
                "robots.alpha: join.core_node: the core_node `` is not 1 to 63 letters, digits, `_` and `-`; write the name of a core node of the stack",
            ),
            (
                example_text().replace(r#"features: ["ai_brain"]"#, r#"core_node: "gpu box""#),
                "robots.alpha: join.core_node: the core_node `gpu box` is not 1 to 63 letters, digits, `_` and `-`; write the name of a core node of the stack",
            ),
            (
                example_text().replace(r#"features: ["ai_brain"]"#, r#"core_node: "self""#),
                "robots.alpha: join.core_node: the core_node `self` is reserved: it names the daemon a launch or join targets; write the core node's own name",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: ["ai_brain", "camera", "ai_brain"]"#,
                ),
                "robots.alpha: join.features: the feature `ai_brain` is named twice; name each feature once",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: ["ai_brain", { feature: "ai_brain", core_node: "gpu_box" }]"#,
                ),
                "robots.alpha: join.features: the feature `ai_brain` is named twice; name each feature once",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: [{ feature: " ", core_node: "gpu_box" }]"#,
                ),
                "robots.alpha: join.features[0]: the feature is blank; name a feature of the option",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: [{ feature: "ai_brain", core_node: "a/b" }]"#,
                ),
                "robots.alpha: join.features[0]: the core_node `a/b` is not 1 to 63 letters, digits, `_` and `-`; write the name of a core node of the stack",
            ),
            (
                example_text().replace(r#"features: ["ai_brain"]"#, r#"features: [" "]"#),
                "robots.alpha: join.features[0]: the feature is blank; name a feature of the option",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: [{ feature: "ai_brain", core_node: "" }]"#,
                ),
                "robots.alpha: join.features[0]: the core_node `` is not 1 to 63 letters, digits, `_` and `-`; write the name of a core node of the stack",
            ),
            (
                example_text().replace(r#"features: ["ai_brain"]"#, r#"features: [7]"#),
                "robots.alpha: join.features[0]: a feature is a name, or { feature, core_node }",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: [{ feature: "ai_brain" }]"#,
                ),
                "robots.alpha: join.features[0]: a feature is a name, or { feature, core_node }",
            ),
            (
                example_text().replace(
                    r#"features: ["ai_brain"]"#,
                    r#"features: [{ feature: "ai_brain", core_node: "gpu_box", at: "x" }]"#,
                ),
                "robots.alpha: join.features[0]: a feature is a name, or { feature, core_node }",
            ),
            (
                example_text().replace("alpha:", "\"alpha 2\":"),
                "robots.alpha 2: the robot name `alpha 2` is not 1 to 63 letters, digits, `_` and `-`",
            ),
            (
                example_text().replace("{ removed: true }", "{ kept: true }"),
                "scene_objects.mantel_clock_01: `kept` drops an entry of a base; this world extends no base",
            ),
            (
                example_text().replace(
                    "\n  objects: { crate:",
                    "\n  objects: { box: { removed: true }, crate:",
                ),
                "objects.box: `removed` drops an entry of a base; this world extends no base",
            ),
            (
                example_text().replace("{ removed: true }", "{ removed: false }"),
                "scene_objects.mantel_clock_01: `removed` is `true` for a removed entry; write `removed: true` or the entry's fields",
            ),
            (
                example_text().replace(
                    "{ removed: true }",
                    "{ removed: true, pose: { at: \"corner_a\" } }",
                ),
                "scene_objects.mantel_clock_01: `removed` is `true` for a removed entry; write `removed: true` or the entry's fields",
            ),
            (
                example_text().replace("{ removed: true }", "{ removed: true, controls: {} }"),
                "scene_objects.mantel_clock_01: `removed` is `true` for a removed entry; write `removed: true` or the entry's fields",
            ),
            (
                example_text().replace("{ removed: true }", "{ kept: 1 }"),
                "scene_objects.mantel_clock_01: `kept` is `true` for a kept entry; write `kept: true` or the entry's fields",
            ),
            (
                example_text().replace(
                    "{ removed: true }",
                    "{ pose: { at: \"corner_a\" }, typo: 1 }",
                ),
                "scene_objects.mantel_clock_01: typo: unknown field `typo`, expected one of `pose`, `scale`, `controls`, `raise_m`",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  lighting: { key: { intensity: 1, typo: 1 } }, objects: {",
                ),
                "lighting.key: typo: unknown field `typo`, expected one of `intensity`, `color`, `position`, `direction`, `cone`, `orientation`",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  materials: { alpha_arm_metal: { color: [1, 1, 1], typo: 1 } }, objects: {",
                ),
                "materials.alpha_arm_metal: typo: unknown field `typo`, expected `color` or `finish`",
            ),
            (
                example_text().replace("\n  objects: {", "\n  lighting: { key: {} }, objects: {"),
                "lighting.key: a light entry names at least one setting: intensity, color, position, direction, cone or orientation",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  lighting: { environment: { orientation: [0, 0, 0, 2] } }, objects: {",
                ),
                "lighting.environment: the orientation [x, y, z, w] has norm 2; a unit quaternion has norm 1 within 0.001",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  materials: { alpha_arm_metal: {} }, objects: {",
                ),
                "materials.alpha_arm_metal: a material entry names at least one setting: color or finish",
            ),
            (
                example_text().replace("\n  objects: {", "\n  daylight: {}, objects: {"),
                "daylight: a daylight entry names at least one setting: date, time, rate or weather",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  daylight: { time: \"25:00\" }, objects: {",
                ),
                "daylight: time: the time `25:00` must be written HH:MM or HH:MM:SS, from 00:00 to 23:59:59",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  daylight: { removed: true }, objects: {",
                ),
                "daylight: `removed` drops the daylight of a base; this world extends no base",
            ),
            (
                example_text()
                    .replace("\n  objects: {", "\n  daylight: { kept: true }, objects: {"),
                "daylight: `kept` drops a `scene_objects` entry of a base; write `removed: true` to drop the daylight of a base, or the daylight's settings",
            ),
            (
                example_text().replace(
                    "stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }",
                    "stand: { object: \"x\", landmark: \"top\", yaw: 1 }",
                ),
                "robots.alpha: stand: a stand is { object, landmark, side, offset, raise_m } (a work surface of an object), { at, offset } (a named pose of the scene) or { position, yaw }; side, offset and raise_m are optional",
            ),
            (
                example_text().replace(
                    "stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }",
                    "stand: { position: [0, 0, 0], yaw: 1, offset: { ahead_m: 0.2 } }",
                ),
                "robots.alpha: stand: a stand is { object, landmark, side, offset, raise_m } (a work surface of an object), { at, offset } (a named pose of the scene) or { position, yaw }; side, offset and raise_m are optional",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  locations: { drop: { object: \"crate\" } }, objects: {",
                ),
                "locations.drop: a location is { object, landmark } (a landmark of an object, a work surface among them), { at } (a named pose) or { in } (a named region)",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  locations: { drop: { in: \"output_area\" } }, objects: {",
                ),
                "locations.drop: names the region `output_area`, which the world does not declare in `regions`",
            ),
            (
                example_text().replace(
                    "\n  objects: {",
                    "\n  regions: { output_area: { centre: [0, 0, 0], size: [1, 1, -1] } }, objects: {",
                ),
                "regions.output_area: the size [1.0, 1.0, -1.0] of a region has a side that is not above 0; write [x, y, z], each above 0 m",
            ),
        ];
        for (text, expected) in cases {
            assert_eq!(World::parse(&text).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn stands_locations_and_features_take_each_of_their_forms() {
        let text = example_text()
            .replace("stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }", "stand: { at: \"corner_a\", offset: { ahead_m: 0.2 } }")
            .replace("features: [\"ai_brain\"]", "features: [{ feature: \"ai_brain\", core_node: \"gpu_box\" }], core_node: \"arm_box\"")
            .replace("\n  objects: {", "\n  regions: { output_area: { centre: [1, 0, 0.5], size: [1, 1, 1] } }, locations: { drop: { in: \"output_area\" }, lid: { object: \"crate\", landmark: \"top\" }, spot: { at: \"corner_b\" } }, objects: {");
        let world = World::parse(&text).unwrap();
        let alpha = &world.robots[&robot("alpha")];
        assert_eq!(
            alpha.stand,
            Some(Stand::At {
                at: name("corner_a"),
                offset: Offset {
                    ahead_m: 0.2,
                    side_m: 0.0
                }
            })
        );
        assert_eq!(
            alpha.join.features,
            vec![Feature::Placed {
                feature: "ai_brain".into(),
                core_node: "gpu_box".into()
            }]
        );
        assert_eq!(alpha.join.core_node.as_deref(), Some("arm_box"));
        assert_eq!(
            world.locations[&name("drop")],
            Location::In(name("output_area"))
        );
        assert_eq!(
            world.locations[&name("lid")],
            Location::Landmark {
                object: name("crate"),
                landmark: "top".into()
            }
        );
        assert_eq!(
            world.locations[&name("spot")],
            Location::At(name("corner_b"))
        );
        assert_eq!(World::parse(&world.to_json5().unwrap()).unwrap(), world);
    }

    #[test]
    fn a_stand_at_a_work_surface_names_its_object_its_landmark_and_maybe_its_side() {
        let stand = |written: &str| {
            World::parse(&example_text().replace(
                "stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }",
                written,
            ))
            .map(|world| world.robots[&robot("alpha")].stand.clone())
            .map_err(|error| error.to_string())
        };
        assert_eq!(
            stand("stand: { object: \"shelving\", landmark: \"level_2\" }").unwrap(),
            Some(Stand::Surface {
                object: name("shelving"),
                landmark: "level_2".into(),
                side: None,
                offset: Offset::default(),
                raise: Raise::NONE,
            })
        );
        for side in Side::ALL {
            let written =
                format!("stand: {{ object: \"shelving\", landmark: \"top\", side: \"{side}\" }}");
            let Some(Stand::Surface { side: read, .. }) = stand(&written).unwrap() else {
                panic!("{written}");
            };
            assert_eq!(read, Some(side));
            assert_eq!(Side::parse(side.as_str()), Some(side));
        }
        assert!(
            stand("stand: { object: \"shelving\", landmark: \"top\", side: \"front\" }")
                .unwrap_err()
                .contains("unknown variant `front`")
        );
        for refused in [
            "stand: { object: \"shelving\" }",
            "stand: { landmark: \"top\" }",
            "stand: { at: \"corner_a\", side: \"-y\" }",
            "stand: { surface: \"coffee table at the origin\" }",
        ] {
            let error = stand(refused).unwrap_err();
            assert!(
                error.starts_with("robots.alpha: stand"),
                "{refused}: {error}"
            );
        }
        let world = World::parse(&example_text()).unwrap();
        let written = world.to_json5().unwrap();
        assert!(written.contains("side: \"-x\""), "{written}");
        assert_eq!(World::parse(&written).unwrap(), world);
    }

    #[test]
    fn a_stand_writes_its_offset_unless_the_offset_is_zero() {
        let stand = |offset: &str| {
            World::parse(&example_text().replace(
                "stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }",
                &format!("stand: {{ object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\"{offset} }}"),
            ))
            .unwrap()
        };
        let zero = stand(", offset: { ahead_m: 0, side_m: 0 }");
        assert_eq!(zero, example());
        assert!(!zero.to_json5().unwrap().contains("offset"));
        let ahead = stand(", offset: { ahead_m: 0.2 }").to_json5().unwrap();
        assert!(ahead.contains("ahead_m: 0.2"), "{ahead}");
    }

    /// A robot at a work surface, an object and a scene object stand on a
    /// riser of their raise_m, which each writes back unless it is 0; a
    /// raise that is neither 0 nor the height of a riser is refused, and so
    /// is a raise of a stand at a named pose or at a position.
    #[test]
    fn a_stand_an_object_and_a_scene_object_write_their_raise_unless_it_is_zero() {
        let world = |stand: &str, object: &str, clock: &str| {
            World::parse(
                &example_text()
                    .replace(
                        "stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }",
                        &format!("stand: {{ object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\"{stand} }}"),
                    )
                    .replace("physics: \"dynamic\", mass: 1.6", &format!("physics: \"dynamic\", mass: 1.6{object}"))
                    .replace("mantel_clock_01: { removed: true }", clock),
            )
            .map_err(|error| error.to_string())
        };
        let raised = world(
            ", raise_m: 0.35",
            ", raise_m: 0.1",
            "mantel_clock_01: { pose: { position: [1, 2, 0.5], yaw: 0 }, raise_m: 0.5 }",
        )
        .unwrap();
        let Some(Stand::Surface { raise, .. }) = raised.robots[&robot("alpha")].stand else {
            panic!("a stand at a work surface");
        };
        assert_eq!(raise.metres(), 0.35);
        assert_eq!(raised.objects[&name("crate")].raise.metres(), 0.1);
        let SceneObject::Placed { raise, .. } = &raised.scene_objects[&name("mantel_clock_01")]
        else {
            panic!("a placed scene object");
        };
        assert_eq!(raise.metres(), 0.5);
        let written = raised.to_json5().unwrap();
        for raise in ["raise_m: 0.35", "raise_m: 0.1", "raise_m: 0.5"] {
            assert!(written.contains(raise), "{raise}: {written}");
        }
        assert_eq!(World::parse(&written).unwrap(), raised);

        let on_the_floor = world(
            ", raise_m: 0",
            ", raise_m: -0",
            "mantel_clock_01: { pose: { position: [1, 2, 0.5], yaw: 0 }, raise_m: 0 }",
        )
        .unwrap();
        assert!(!on_the_floor.to_json5().unwrap().contains("raise_m"));
        assert_eq!(
            on_the_floor.robots,
            example().robots,
            "a raise of 0 is no raise"
        );

        for (stand, object, refusal) in [
            (
                ", raise_m: -0.1",
                "",
                "is neither 0 nor the height of a riser",
            ),
            (
                "",
                ", raise_m: 0.05",
                "is neither 0 nor the height of a riser",
            ),
            (
                ", raise_m: 0.85",
                "",
                "is neither 0 nor the height of a riser",
            ),
            (", raise_m: NaN", "", "finite numbers only"),
            ("", ", raise_m: Infinity", "finite numbers only"),
        ] {
            let error = world(stand, object, "mantel_clock_01: { removed: true }").unwrap_err();
            assert!(error.contains(refusal), "{stand}{object}: {error}");
        }
        for refused in [
            "stand: { at: \"corner_a\", raise_m: 0.2 }",
            "stand: { position: [0, 0, 0], yaw: 0, raise_m: 0.2 }",
        ] {
            let error = World::parse(&example_text().replace(
                "stand: { object: \"modern_coffee_table_01\", landmark: \"top\", side: \"-x\" }",
                refused,
            ))
            .unwrap_err()
            .to_string();
            assert!(
                error.starts_with("robots.alpha: stand"),
                "{refused}: {error}"
            );
        }
    }

    #[test]
    fn an_object_writes_its_fill_and_checks_its_bounds() {
        let with_fill = |fill: &str| {
            World::parse(&example_text().replace(
                "physics: \"dynamic\", mass: 1.6",
                &format!("physics: \"dynamic\", mass: 1.6{fill}"),
            ))
            .map_err(|error| error.to_string())
        };

        let empty = with_fill("").unwrap();
        assert_eq!(empty.objects[&name("crate")].fill, None);
        assert!(!empty.to_json5().unwrap().contains("fill"));

        for fraction in [0.5, 1.0, 1e-6] {
            let filled = with_fill(&format!(", fill: {{ fluid: \"water\", fraction: {fraction} }}"))
                .unwrap();
            assert_eq!(
                filled.objects[&name("crate")].fill,
                Some(Fill {
                    fluid: "water".into(),
                    fraction,
                })
            );
            let written = filled.to_json5().unwrap();
            assert!(written.contains("fill: {"), "{written}");
            assert_eq!(World::parse(&written).unwrap(), filled);
        }

        let same_as_empty = with_fill(", fill: { fluid: \"coffee\", fraction: 0.7 }").unwrap();
        assert!(!same_as_empty.same_setup_as(&empty));

        for (fill, expected) in [
            (
                ", fill: { fluid: \"water\", fraction: 0 }",
                "objects.crate: fill: the fraction 0 is not above 0 and at most 1; write the share of the container's capacity",
            ),
            (
                ", fill: { fluid: \"water\", fraction: -0.1 }",
                "objects.crate: fill: the fraction -0.1 is not above 0 and at most 1; write the share of the container's capacity",
            ),
            (
                ", fill: { fluid: \"water\", fraction: 1.01 }",
                "objects.crate: fill: the fraction 1.01 is not above 0 and at most 1; write the share of the container's capacity",
            ),
            (
                ", fill: { fluid: \"\", fraction: 0.5 }",
                "objects.crate: fill: the fluid is blank; name a fluid class, such as `water`",
            ),
            (
                ", fill: { fluid: \"   \", fraction: 0.5 }",
                "objects.crate: fill: the fluid is blank; name a fluid class, such as `water`",
            ),
            (
                ", fill: { fluid: \"water\", fraction: NaN }",
                "objects.crate.fill.fraction: the number NaN is not finite; a document holds finite numbers only",
            ),
            (
                ", fill: { fluid: \"water\", fraction: Infinity }",
                "objects.crate.fill.fraction: the number is an infinity or beyond the range of a double; a document holds finite numbers only",
            ),
            (
                ", fill: { fluid: \"water\", fraction: 0.5, extra: 1 }",
                "objects.crate: fill.extra: unknown field `extra`, expected `fluid` or `fraction`",
            ),
        ] {
            assert_eq!(with_fill(fill).unwrap_err(), expected, "{fill}");
        }
    }

    /// A raise is 0, for none, or the height of a riser, from 0.10 m to
    /// 0.80 m, both ends read.
    #[test]
    fn a_raise_is_zero_or_the_height_of_a_riser() {
        for metres in [0.0, -0.0, 0.10, 0.35, 0.80] {
            let raise = Raise::new(metres).unwrap_or_else(|error| panic!("{metres}: {error}"));
            assert_eq!(raise.metres(), metres);
            assert_eq!(raise.is_none(), metres == 0.0);
        }
        for metres in [0.05, 0.099, 0.801, 0.85, -0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                Raise::new(metres).unwrap_err().to_string(),
                format!(
                    "the raise_m {metres} is neither 0 nor the height of a riser, from 0.1 m to 0.8 m; \
                     write the height of a riser in metres, or leave it out for none"
                ),
            );
        }
    }

    /// The text of the worked example with the entry `riser` among its
    /// objects, under the name `alpha_riser`.
    fn text_with_a_riser(riser: &str) -> String {
        example_text().replace(
            "  objects: {",
            &format!("  objects: {{\n    alpha_riser: {riser},"),
        )
    }

    /// A riser that its stand or its raise left is an entry of `objects`
    /// that holds `riser`: a world reads it into its risers, with its deck,
    /// its height and its pose, and writes it back among its objects.
    #[test]
    fn a_riser_of_objects_reads_and_writes_back_the_same() {
        let text = text_with_a_riser(
            "{ riser: { width_m: 0.61, depth_m: 0.45, height_m: 0.35 }, pose: { position: [1, 2, 0], yaw: 1.5 } }",
        );
        let world = World::parse(&text).unwrap();
        assert_eq!(
            world.risers,
            BTreeMap::from([(
                name("alpha_riser"),
                Riser {
                    width_m: 0.61,
                    depth_m: 0.45,
                    height_m: 0.35,
                    pose: Pose::Yawed {
                        position: [1.0, 2.0, 0.0],
                        yaw: 1.5,
                    },
                },
            )])
        );
        assert_eq!(world.objects, example().objects, "a riser is no object");
        let written = world.to_json5().unwrap();
        assert!(
            written.contains("riser: {") && written.contains("height_m: 0.35"),
            "{written}"
        );
        assert_eq!(World::parse(&written).unwrap(), world);
        let record = SetupRecord::built(&world);
        assert_eq!(record.risers, world.risers);
        assert_eq!(
            SetupRecord::parse(&record.to_json5().unwrap()).unwrap(),
            record
        );
    }

    /// A riser writes each of its values: a side of its deck above 0, the
    /// height of a riser, a pose, and no other field.
    #[test]
    fn a_riser_with_another_size_or_another_field_is_refused() {
        let refusal = |riser: &str| {
            World::parse(&text_with_a_riser(riser))
                .unwrap_err()
                .to_string()
        };
        let pose = "pose: { position: [0, 0, 0], yaw: 0 }";
        for (riser, reason) in [
            (
                format!("{{ riser: {{ width_m: 0, depth_m: 1, height_m: 0.3 }}, {pose} }}"),
                "the width_m 0 of the riser is not above 0",
            ),
            (
                format!("{{ riser: {{ width_m: 1, depth_m: -1, height_m: 0.3 }}, {pose} }}"),
                "the depth_m -1 of the riser is not above 0",
            ),
            (
                format!("{{ riser: {{ width_m: 1, depth_m: 1, height_m: 0.05 }}, {pose} }}"),
                "the height_m 0.05 of the riser is not from 0.1 m to 0.8 m",
            ),
            (
                format!("{{ riser: {{ width_m: 1, depth_m: 1, height_m: 0.85 }}, {pose} }}"),
                "the height_m 0.85 of the riser is not from 0.1 m to 0.8 m",
            ),
            (
                format!("{{ riser: {{ width_m: 1, depth_m: 1 }}, {pose} }}"),
                "missing field `height_m`",
            ),
            (
                format!(
                    "{{ riser: {{ width_m: 1, depth_m: 1, height_m: 0.3 }}, {pose}, asset: \"object/box\" }}"
                ),
                "unknown field `asset`",
            ),
            (
                "{ riser: { width_m: 1, depth_m: 1, height_m: 0.3 } }".to_owned(),
                "missing field `pose`",
            ),
            (
                format!(
                    "{{ riser: {{ width_m: {{ range: [1, 2] }}, depth_m: 1, height_m: 0.3 }}, {pose} }}"
                ),
                "riser.width_m",
            ),
        ] {
            let refused = refusal(&riser);
            assert!(
                refused.starts_with("objects.alpha_riser") && refused.contains(reason),
                "{riser}: {refused}"
            );
        }
    }

    /// An object and a riser of a world share no name, since the document
    /// writes both in its `objects`: the write of such a world is refused.
    #[test]
    fn an_object_and_a_riser_share_no_name() {
        let mut world = example();
        world.risers.insert(
            name("crate"),
            Riser {
                width_m: 1.0,
                depth_m: 1.0,
                height_m: 0.3,
                pose: Pose::Yawed {
                    position: [0.0; 3],
                    yaw: 0.0,
                },
            },
        );
        let refusal = "objects.crate: is the name of an object and of a riser; a document writes both in `objects`, so give one of the two another name";
        assert_eq!(world.to_json5().unwrap_err().to_string(), refusal);
        assert_eq!(
            SetupRecord::built(&world)
                .to_json5()
                .unwrap_err()
                .to_string(),
            refusal
        );
    }

    #[test]
    fn a_join_is_the_same_whatever_the_order_of_its_features() {
        let world = |features: &str| {
            World::parse(&example_text().replace(r#"features: ["ai_brain"]"#, features)).unwrap()
        };
        let join = |features: &str| world(features).robots[&robot("alpha")].join.clone();
        let ordered = r#"features: ["ai_brain", { feature: "camera", core_node: "gpu_box" }]"#;
        let reordered = r#"features: [{ feature: "camera", core_node: "gpu_box" }, "ai_brain"]"#;
        assert_eq!(join(ordered), join(reordered));
        assert_ne!(join(ordered), join(r#"features: ["ai_brain"]"#));
        assert_ne!(
            join(r#"features: ["ai_brain"]"#),
            join(ordered),
            "a join is not equal to one that holds a feature more"
        );
        let same_features = join(r#"features: ["ai_brain"]"#);
        assert_ne!(
            Join {
                option: "so101_sim".into(),
                ..same_features.clone()
            },
            same_features,
            "another option is another join"
        );
        assert_ne!(
            Join {
                core_node: Some("gpu_box".into()),
                ..same_features.clone()
            },
            same_features,
            "another core node is another join"
        );
        assert_ne!(
            join(ordered),
            join(r#"features: ["ai_brain", { feature: "camera", core_node: "arm_box" }]"#)
        );
        let mut renamed = world(reordered);
        renamed.manifest.name = "world_other".into();
        assert!(world(ordered).same_setup_as(&renamed));
        assert_eq!(
            world(ordered).to_json5().unwrap(),
            world(reordered).to_json5().unwrap(),
            "equal joins write one text"
        );
        assert_eq!(
            world(ordered).document().unwrap().digest(),
            world(reordered).document().unwrap().digest()
        );
    }

    #[test]
    fn same_setup_ignores_the_manifest_alone() {
        let world = example();
        let mut renamed = world.clone();
        renamed.manifest = Manifest {
            name: "world_other".into(),
            revision: Revision::FIRST,
        };
        assert!(world.same_setup_as(&renamed));
        let mut moved = world.clone();
        moved.scene.scale = 2.0;
        assert!(!world.same_setup_as(&moved));
    }

    /// The catalogue releases that are not the release of the worked
    /// example.
    fn other_releases() -> [Catalogue; 2] {
        [
            Catalogue::Local,
            Catalogue::try_from("b".repeat(64)).unwrap(),
        ]
    }

    #[test]
    fn same_setup_ignores_the_catalogue_release_of_two_worlds_with_versions() {
        let world = example_with_versions();
        for catalogue in other_releases() {
            let mut on_another_release = world.clone();
            on_another_release.catalogue = catalogue;
            assert!(
                world.same_setup_as(&on_another_release)
                    && on_another_release.same_setup_as(&world),
                "{on_another_release:?}"
            );
            let mut moved = on_another_release.clone();
            moved.scene.scale = 2.0;
            assert!(!world.same_setup_as(&moved) && !moved.same_setup_as(&world));
        }
    }

    #[test]
    fn same_setup_keeps_the_catalogue_release_of_a_world_with_an_asset_at_no_version() {
        let mut scene_alone = example();
        scene_alone.scene.asset = example_with_versions().scene.asset;
        for world in [example(), scene_alone] {
            assert!(!world.versioned());
            assert!(world.same_setup_as(&world.clone()));
            for catalogue in other_releases() {
                let mut on_another_release = world.clone();
                on_another_release.catalogue = catalogue;
                assert!(
                    !world.same_setup_as(&on_another_release)
                        && !on_another_release.same_setup_as(&world),
                    "{on_another_release:?}"
                );
            }
        }
        let mut local = example();
        local.catalogue = Catalogue::Local;
        assert!(local.same_setup_as(&local.clone()));
    }

    const VERSION: &str = "9f2c41d07a3be518";

    /// The world of the worked example with its scene and its one object at
    /// a version each.
    fn example_with_versions() -> World {
        let mut world = example();
        world.scene.asset = asset(&format!("scene/living_room@{VERSION}"));
        world.objects.get_mut(&name("crate")).unwrap().asset =
            asset("object/polyhaven_plastic_crate_01@0123456789abcdef");
        world
    }

    #[test]
    fn a_world_reads_and_writes_an_asset_with_its_version() {
        let world = example_with_versions();
        let text = world.to_json5().unwrap();
        assert!(
            text.contains(&format!("scene/living_room@{VERSION}"))
                && text.contains("object/polyhaven_plastic_crate_01@0123456789abcdef"),
            "{text}"
        );
        assert_eq!(World::parse(&text).unwrap(), world);
        let record = SetupRecord::built(&world);
        assert_eq!(
            SetupRecord::parse(&record.to_json5().unwrap()).unwrap(),
            record
        );
        assert_eq!(record.scene.asset, world.scene.asset);
    }

    #[test]
    fn a_world_is_versioned_when_its_scene_and_each_object_name_a_version() {
        let versioned = example_with_versions();
        assert!(versioned.versioned());
        assert!(!example().versioned());

        let mut scene_alone = example();
        scene_alone.scene.asset = versioned.scene.asset.clone();
        assert!(!scene_alone.versioned(), "the object names no version");

        let mut object_alone = versioned.clone();
        object_alone.scene.asset = example().scene.asset;
        assert!(!object_alone.versioned(), "the scene names no version");

        let mut no_object = versioned.clone();
        no_object.objects.clear();
        no_object.locations.clear();
        no_object.risers.insert(
            name("step"),
            crate::text::from_json5(
                "{ riser: { width_m: 1, depth_m: 1, height_m: 0.3 }, pose: { position: [0, 0, 0], yaw: 0 } }",
            )
            .unwrap(),
        );
        assert!(
            no_object.versioned(),
            "a riser is an instance of no asset, so it names no version"
        );
    }

    #[test]
    fn a_world_names_its_assets_by_their_fields_the_scene_first() {
        let world = example_with_versions();
        let named: Vec<(String, String)> = world
            .assets()
            .map(|(field, asset)| (field.to_string(), asset.to_string()))
            .collect();
        assert_eq!(
            named,
            [
                (
                    "scene.asset".to_owned(),
                    format!("scene/living_room@{VERSION}")
                ),
                (
                    "objects.crate.asset".to_owned(),
                    "object/polyhaven_plastic_crate_01@0123456789abcdef".to_owned()
                ),
            ]
        );
    }

    #[test]
    fn a_world_with_an_asset_at_no_version_is_bound_to_its_release() {
        let own = example().catalogue;
        let bound = |world: &World, release: &Catalogue| {
            world
                .asset_bound_to_its_release(release)
                .map(|(field, asset)| format!("{field}: {asset}"))
        };
        let live = example();
        let versioned = example_with_versions();
        let mut object_alone = versioned.clone();
        object_alone.objects.get_mut(&name("crate")).unwrap().asset =
            asset("object/polyhaven_plastic_crate_01");
        assert_eq!(bound(&live, &own), None, "its own release builds it");
        assert_eq!(bound(&object_alone, &own), None);
        for release in other_releases() {
            assert_eq!(
                bound(&live, &release).as_deref(),
                Some("scene.asset: scene/living_room"),
                "the scene is the first field"
            );
            assert_eq!(
                bound(&object_alone, &release).as_deref(),
                Some("objects.crate.asset: object/polyhaven_plastic_crate_01")
            );
            assert_eq!(bound(&versioned, &release), None, "{release:?}");
        }
    }

    #[test]
    fn a_world_at_the_live_versions_of_a_release_names_that_release_and_no_version() {
        let versioned = example_with_versions();
        for release in other_releases() {
            let moved = versioned.at_the_live_versions_of(&release);
            assert_eq!(moved.catalogue, release);
            assert_eq!(
                World {
                    catalogue: versioned.catalogue.clone(),
                    ..moved.clone()
                },
                example()
            );
            assert_eq!(moved.asset_bound_to_its_release(&release), None);
            assert_eq!(moved.at_the_live_versions_of(&release), moved);
        }
    }

    #[test]
    fn a_world_without_versions_names_the_live_version_of_each_asset() {
        let versioned = example_with_versions();
        let live = versioned.without_versions();
        assert_eq!(live, example());
        assert!(!live.versioned());
        assert_eq!(live.without_versions(), live);
        assert!(
            !versioned.same_setup_as(&live) && !live.same_setup_as(&versioned),
            "an asset at a version is not the asset at no version"
        );
    }

    #[test]
    fn an_asset_of_the_other_kind_is_refused_at_its_field() {
        let refusal = |from: &str, to: &str| {
            World::parse(&example_text().replace(from, to))
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            refusal("scene/living_room", "object/living_room"),
            "scene: the asset `object/living_room` is not a scene; write `scene/<id>`"
        );
        assert_eq!(
            refusal(
                "object/polyhaven_plastic_crate_01",
                &format!("scene/polyhaven_plastic_crate_01@{VERSION}")
            ),
            format!(
                "objects.crate: the asset `scene/polyhaven_plastic_crate_01@{VERSION}` is not an object; write `object/<id>`"
            )
        );

        let mut scene_as_object = example();
        scene_as_object.scene.asset = asset("object/living_room");
        assert_eq!(
            scene_as_object.to_json5().unwrap_err().to_string(),
            "scene.asset: the asset `object/living_room` is not a scene; write `scene/<id>`"
        );
        let mut object_as_scene = example();
        object_as_scene
            .objects
            .get_mut(&name("crate"))
            .unwrap()
            .asset = asset("scene/living_room");
        assert_eq!(
            object_as_scene.to_json5().unwrap_err().to_string(),
            "objects.crate.asset: the asset `scene/living_room` is not an object; write `object/<id>`"
        );
        assert_eq!(
            SetupRecord::built(&object_as_scene)
                .to_json5()
                .unwrap_err()
                .to_string(),
            "objects.crate.asset: the asset `scene/living_room` is not an object; write `object/<id>`"
        );
    }

    #[test]
    fn an_asset_of_another_form_is_refused_at_its_field() {
        let refusal = |from: &str, to: &str| {
            World::parse(&example_text().replace(from, to))
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            refusal("scene/living_room", "living_room"),
            "scene: asset: `living_room` is not an asset id; write `scene/<id>` or `object/<id>`, and `@<version>` after it for one version of the asset (16 lowercase hex digits)"
        );
        assert_eq!(
            refusal(
                "object/polyhaven_plastic_crate_01",
                "object/polyhaven_plastic_crate_01@9f2c"
            ),
            "objects.crate: asset: `object/polyhaven_plastic_crate_01@9f2c` is not an asset id; write `scene/<id>` or `object/<id>`, and `@<version>` after it for one version of the asset (16 lowercase hex digits)"
        );
    }

    /// The world of the worked example whose robot `alpha` stands with its
    /// one arm at `joint` and its gripper at `opening`, or at Ready.
    fn with_limbs(limbs: Option<(f64, f64)>) -> World {
        let mut world = example();
        world.robots.get_mut(&robot("alpha")).unwrap().limbs = limbs.map(|(joint, opening)| {
            crate::text::from_json5(&format!(
                "{{ arms: {{ left_arm: [{joint}, 0] }}, grippers: {{ left_gripper: {opening} }} }}"
            ))
            .unwrap()
        });
        world
    }

    #[test]
    fn same_setup_takes_limbs_within_their_slack_and_tells_limbs_from_home() {
        let world = with_limbs(Some((0.5, 0.5)));
        let mut drifted = with_limbs(Some((0.5 + JOINT_SLACK / 2.0, 0.5 - OPENING_SLACK / 2.0)));
        drifted.manifest.name = "world_other".into();
        assert!(world.same_setup_as(&drifted) && drifted.same_setup_as(&world));
        let unlike = [
            with_limbs(Some((0.5 + JOINT_SLACK * 2.0, 0.5))),
            with_limbs(Some((0.5, 0.5 + OPENING_SLACK * 2.0))),
            with_limbs(None),
        ];
        for other in unlike {
            assert!(
                !world.same_setup_as(&other) && !other.same_setup_as(&world),
                "{other:?}"
            );
        }
        let mut moved = with_limbs(Some((0.5, 0.5)));
        moved.scene.scale = 2.0;
        assert!(
            !world.same_setup_as(&moved),
            "alike limbs keep the other fields compared"
        );
        assert!(with_limbs(None).same_setup_as(&example()));
    }
}
