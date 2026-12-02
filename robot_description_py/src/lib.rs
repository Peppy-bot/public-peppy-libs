//! The Python bindings of `robot_description`: the extension module that
//! Python imports as `robot_description_py`. Its types are in
//! `robot_description_py.pyi`.

use std::collections::HashMap;
use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::{PyBaseException, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple, PyType};
use robot_description::chain_kinematics::Mimic;
use robot_description::chain_kinematics::nalgebra::Isometry3;
use robot_description::{
    Arm, CameraFrame, DepthRange, DifferentialBase, Finger, FingerSpan, Gripper, LidarFrame,
    LidarRange, Lift, LinkTransform, Model, NamedState, RobotDescription, Wheel, states,
};

/// A point or a set of angles, `(x, y, z)` or `(roll, pitch, yaw)`.
type Vector3 = (f64, f64, f64);

create_exception!(
    robot_description_py,
    NoDifferentialBase,
    PyValueError,
    "Why a description gives no differential base, its message robot_description's: `kind`, \
     the rule its wheels break, one of the class's attributes WHEEL_COUNT, WHEEL_AXIS, NO_AXLE, \
     NO_TRACK, AXLE_OFF_ORIGIN, WHEEL_SHAPE, WHEEL_OFF_AXIS and WHEEL_CARRIES; and for \
     WHEEL_COUNT, `found`, the continuous joints on the base body that no group of the SRDF \
     holds, and `grouped`, those a group holds, each empty for every other kind."
);

create_exception!(
    robot_description_py,
    LiftError,
    PyValueError,
    "Why a description gives no lift it can run, its message robot_description's: `kind`, the \
     rule its lift breaks, one of the class's attributes TWO_LIFTS, ON_A_MOVING_LINK, AXIS, \
     LIMITS, MIMICS and SHARED_POSITION."
);

/// Each kind of a refusal, the name of a variant of robot_description's enum of it: a
/// constant of this module, and the class attribute of the same name; `$kinds`, each kind by
/// the name of its class attribute.
macro_rules! refusal_kinds {
    ($kinds:ident: $($attribute:ident = $kind:literal),+ $(,)?) => {
        $(const $attribute: &str = $kind;)+
        /// Each kind by the name of its class attribute.
        const $kinds: &[(&str, &str)] = &[$((stringify!($attribute), $attribute)),+];
    };
}

refusal_kinds! {
    NO_DIFFERENTIAL_BASE_KINDS:
    WHEEL_COUNT = "wheel_count",
    WHEEL_AXIS = "wheel_axis",
    NO_AXLE = "no_axle",
    NO_TRACK = "no_track",
    AXLE_OFF_ORIGIN = "axle_off_origin",
    WHEEL_SHAPE = "wheel_shape",
    WHEEL_OFF_AXIS = "wheel_off_axis",
    WHEEL_CARRIES = "wheel_carries",
}

refusal_kinds! {
    LIFT_ERROR_KINDS:
    TWO_LIFTS = "two_lifts",
    ON_A_MOVING_LINK = "on_a_moving_link",
    AXIS = "axis",
    LIMITS = "limits",
    MIMICS = "mimics",
    SHARED_POSITION = "shared_position",
}

/// `error` with the attributes `describe` sets on its value, or the failure to set them.
fn described(
    py: Python<'_>,
    error: PyErr,
    describe: impl FnOnce(&Bound<'_, PyBaseException>) -> PyResult<()>,
) -> PyErr {
    match describe(error.value(py)) {
        Ok(()) => error,
        Err(failure) => failure,
    }
}

/// The [`NoDifferentialBase`] of `refusal`, its `kind` the kind of the refusal's variant, and
/// its `found` and `grouped` the joints a `WheelCount` names.
fn no_differential_base(py: Python<'_>, refusal: &robot_description::NoDifferentialBase) -> PyErr {
    use robot_description::NoDifferentialBase as Refusal;
    let (kind, found, grouped): (&str, &[String], &[String]) = match refusal {
        Refusal::WheelCount { found, grouped, .. } => (WHEEL_COUNT, found, grouped),
        Refusal::WheelAxis { .. } => (WHEEL_AXIS, &[], &[]),
        Refusal::NoAxle { .. } => (NO_AXLE, &[], &[]),
        Refusal::NoTrack { .. } => (NO_TRACK, &[], &[]),
        Refusal::AxleOffOrigin { .. } => (AXLE_OFF_ORIGIN, &[], &[]),
        Refusal::WheelShape { .. } => (WHEEL_SHAPE, &[], &[]),
        Refusal::WheelOffAxis { .. } => (WHEEL_OFF_AXIS, &[], &[]),
        Refusal::WheelCarries { .. } => (WHEEL_CARRIES, &[], &[]),
    };
    described(
        py,
        NoDifferentialBase::new_err(refusal.to_string()),
        |value| {
            value.setattr("kind", kind)?;
            value.setattr("found", PyTuple::new(py, found)?)?;
            value.setattr("grouped", PyTuple::new(py, grouped)?)
        },
    )
}

/// The [`LiftError`] of `refusal`, its `kind` the kind of the refusal's variant.
fn lift_error(py: Python<'_>, refusal: &robot_description::LiftError) -> PyErr {
    use robot_description::LiftError as Refusal;
    let kind = match refusal {
        Refusal::TwoLifts { .. } => TWO_LIFTS,
        Refusal::OnAMovingLink { .. } => ON_A_MOVING_LINK,
        Refusal::Axis { .. } => AXIS,
        Refusal::Limits { .. } => LIMITS,
        Refusal::Mimics { .. } => MIMICS,
        Refusal::SharedPosition { .. } => SHARED_POSITION,
    };
    described(py, LiftError::new_err(refusal.to_string()), |value| {
        value.setattr("kind", kind)
    })
}

/// Adds the exception `exception` to `module` under `name`, each kind of `kinds` a class
/// attribute of it.
fn add_refusal(
    module: &Bound<'_, PyModule>,
    name: &str,
    exception: Bound<'_, PyType>,
    kinds: &[(&str, &str)],
) -> PyResult<()> {
    for (attribute, kind) in kinds {
        exception.setattr(*attribute, *kind)?;
    }
    module.add(name, exception)
}

/// The Python bindings of robot_description, for the Python nodes and the
/// simulation engines: each bundled model by its model id, and a robot's
/// description read from its URDF and SRDF, every name of the SRDF held to
/// the URDF.
#[pymodule]
fn robot_description_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("READY", states::READY)?;
    module.add("HOME", states::HOME)?;
    module.add("START", states::START)?;
    module.add("PARK", states::PARK)?;
    module.add("CLOSED", states::CLOSED)?;
    module.add("OPEN", states::OPEN)?;
    module.add_class::<PyModel>()?;
    module.add_class::<PyRobotDescription>()?;
    module.add_class::<PyArm>()?;
    module.add_class::<PyGripper>()?;
    module.add_class::<PyFinger>()?;
    module.add_class::<PyFingerSpan>()?;
    module.add_class::<PyMimic>()?;
    module.add_class::<PyLinkTransform>()?;
    module.add_class::<PyCameraFrame>()?;
    module.add_class::<PyDepthRange>()?;
    module.add_class::<PyLidarFrame>()?;
    module.add_class::<PyLidarRange>()?;
    module.add_class::<PyJointLimits>()?;
    module.add_class::<PyDifferentialBase>()?;
    module.add_class::<PyWheel>()?;
    module.add_class::<PyLift>()?;
    module.add_class::<PyNamedState>()?;
    add_refusal(
        module,
        "NoDifferentialBase",
        module.py().get_type::<NoDifferentialBase>(),
        NO_DIFFERENTIAL_BASE_KINDS,
    )?;
    add_refusal(
        module,
        "LiftError",
        module.py().get_type::<LiftError>(),
        LIFT_ERROR_KINDS,
    )?;
    module.add_function(wrap_pyfunction!(model, module)?)?;
    module.add_function(wrap_pyfunction!(models, module)?)?;
    Ok(())
}

/// The bundled model of the id `id`, as robot_identity gives it. An id of no
/// bundled model raises ValueError, naming the models.
#[pyfunction]
fn model(id: &str) -> PyResult<PyModel> {
    robot_description::model(id)
        .map(PyModel)
        .map_err(|unknown| PyValueError::new_err(unknown.to_string()))
}

/// The bundled models, in the order of their ids.
#[pyfunction]
fn models(py: Python<'_>) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(
        py,
        robot_description::models().map(PyModel).collect::<Vec<_>>(),
    )
}

/// One bundled robot model: its URDF, its SRDF and its collision meshes.
#[pyclass(name = "Model", module = "robot_description_py", frozen)]
struct PyModel(&'static Model);

#[pymethods]
impl PyModel {
    /// The model's id.
    #[getter]
    fn id(&self) -> &'static str {
        self.0.id()
    }

    /// The URDF's text.
    #[getter]
    fn urdf(&self) -> &'static str {
        self.0.urdf()
    }

    /// The SRDF's text.
    #[getter]
    fn srdf(&self) -> &'static str {
        self.0.srdf()
    }

    /// The digest of the URDF, the SRDF and the collision meshes, in
    /// lowercase hex.
    #[getter]
    fn digest(&self) -> &'static str {
        self.0.digest()
    }

    /// Each collision mesh the URDF names, `(file name, bytes)`, in the order
    /// of the names.
    #[getter]
    fn meshes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.0
                .meshes()
                .iter()
                .map(|(name, bytes)| (*name, PyBytes::new(py, bytes))),
        )
    }

    /// Writes the URDF as `<id>.urdf`, the SRDF as `<id>.srdf` and the
    /// collision meshes under `meshes/` into `directory`, created if absent,
    /// for a reader that takes the files from disk.
    fn write_to(&self, directory: PathBuf) -> PyResult<()> {
        let id = self.0.id();
        let written = std::fs::create_dir_all(&directory)
            .and_then(|()| std::fs::write(directory.join(format!("{id}.urdf")), self.0.urdf()))
            .and_then(|()| std::fs::write(directory.join(format!("{id}.srdf")), self.0.srdf()))
            .and_then(|()| self.0.write_meshes_to(&directory.join("meshes")));
        written.map_err(|error| {
            PyValueError::new_err(format!(
                "the files of {id} could not be written into {}: {error}",
                directory.display()
            ))
        })
    }

    /// The model's description.
    fn description(&self) -> PyRobotDescription {
        PyRobotDescription(self.0.description())
    }

    fn __repr__(&self) -> String {
        format!("<Model {}>", self.0.id())
    }
}

/// A robot's description: its URDF and its SRDF, each name of the SRDF found
/// in the URDF.
#[pyclass(name = "RobotDescription", module = "robot_description_py", frozen)]
struct PyRobotDescription(RobotDescription);

#[pymethods]
impl PyRobotDescription {
    /// Reads `urdf` and `srdf` together. A file that does not read, an
    /// element or an attribute the reader does not read, and a name the URDF
    /// lacks raise ValueError, naming what the files got wrong.
    #[staticmethod]
    fn parse(urdf: &str, srdf: &str) -> PyResult<Self> {
        RobotDescription::parse(urdf, srdf)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// The URDF's text.
    #[getter]
    fn urdf(&self) -> &str {
        self.0.urdf()
    }

    /// The SRDF's text.
    #[getter]
    fn srdf(&self) -> &str {
        self.0.srdf()
    }

    /// The robot's arms, in the SRDF's order.
    #[getter]
    fn arms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.arms().iter().cloned().map(PyArm))
    }

    /// The state `name` of the group `group`: a position for each joint of
    /// the group that moves of its own, in the group's order. A state the
    /// SRDF does not give the group raises KeyError.
    fn state(&self, group: &str, name: &str) -> PyResult<Vec<f64>> {
        self.0
            .state(group, name)
            .map(<[f64]>::to_vec)
            .map_err(|unknown| PyKeyError::new_err(unknown.to_string()))
    }

    /// The optical frame of each camera the robot carries, with the depths
    /// it measures where the URDF gives it a depth sensor.
    #[getter]
    fn cameras<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.cameras().iter().cloned().map(PyCameraFrame))
    }

    /// Each 2-D lidar the robot carries, its frame the link its sensor
    /// references, with the ranges it measures.
    #[getter]
    fn lidars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.lidars().iter().cloned().map(PyLidarFrame))
    }

    /// The URDF's root link, the robot frame.
    #[getter]
    fn root_link(&self) -> &str {
        self.0.root_link()
    }

    /// The arm whose chain carries the link `link`: of the joints of every
    /// arm, the arm that holds the one nearest above the link, the first in
    /// the SRDF's order of two that hold it. None for a link that no arm's
    /// joint moves, such as one fixed to the root. A link the URDF lacks
    /// raises KeyError.
    fn arm_carrying(&self, link: &str) -> PyResult<Option<PyArm>> {
        self.0
            .arm_carrying(link)
            .map(|arm| arm.cloned().map(PyArm))
            .map_err(|error| PyKeyError::new_err(error.to_string()))
    }

    /// The limits of the joint `joint`: its position limits, the URDF's,
    /// unbounded for a continuous joint and `[0, 0]` for a fixed one, and the
    /// speed and effort limits the URDF gives it. A joint the URDF lacks raises
    /// KeyError.
    fn joint_limits(&self, joint: &str) -> PyResult<PyJointLimits> {
        let position = self
            .0
            .position_limits(joint)
            .map_err(|unknown| PyKeyError::new_err(unknown.to_string()))?;
        let found = self
            .0
            .robot()
            .joints
            .iter()
            .find(|candidate| candidate.name == joint)
            .expect("every joint of the tree is a joint of the URDF");
        Ok(PyJointLimits {
            position,
            velocity: found.limit.velocity,
            effort: found.limit.effort,
        })
    }

    /// The two wheels of the differential base the description gives. A
    /// description that gives none raises NoDifferentialBase, a ValueError
    /// naming why, with the kind of the rule its wheels break.
    fn differential_base(&self, py: Python<'_>) -> PyResult<PyDifferentialBase> {
        self.0
            .differential_base()
            .map(PyDifferentialBase)
            .map_err(|refusal| no_differential_base(py, &refusal))
    }

    /// The robot's lift: the SRDF group of one prismatic joint that no arm
    /// group holds and that is no end effector's group, or None for a robot
    /// of no such group. A lift that robot_description refuses raises
    /// LiftError, a ValueError naming the group and the cause, with the kind
    /// of the rule its lift breaks.
    fn lift(&self, py: Python<'_>) -> PyResult<Option<PyLift>> {
        self.0
            .lift()
            .map(|lift| lift.map(PyLift))
            .map_err(|refusal| lift_error(py, &refusal))
    }

    /// The transform of every fixed joint of the URDF, in the URDF's order
    /// of joints.
    fn fixed_transforms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.0.fixed_transforms().iter().map(PyLinkTransform::of),
        )
    }

    /// Where each link stands in the root link's frame with every joint at
    /// zero, as the transform of the link in the root link: the root link
    /// first, at the identity, then the links below it, breadth first.
    fn link_frames_at_zero<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let root = self.0.root_link();
        PyTuple::new(
            py,
            self.0
                .link_frames_at_zero()
                .iter()
                .map(|(link, frame)| PyLinkTransform::placed(root, &link.name, frame)),
        )
    }

    /// The transform of every joint of the URDF that moves and has a
    /// position, in the URDF's order of joints, with `positions` by joint
    /// name, radians or meters. A joint that follows another stands where its
    /// mimic puts it when `positions` holds the followed joint, and at its own
    /// position otherwise; a joint with neither has no transform.
    fn transforms_at<'py>(
        &self,
        py: Python<'py>,
        positions: HashMap<String, f64>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let positions: HashMap<&str, f64> = positions
            .iter()
            .map(|(joint, position)| (joint.as_str(), *position))
            .collect();
        PyTuple::new(
            py,
            self.0
                .transforms_at(&positions)
                .iter()
                .map(PyLinkTransform::of),
        )
    }
}

/// Where a child link stands in its parent link: a point p of the child
/// link's frame stands at R(orientation) * p + position of the parent link's.
#[pyclass(name = "LinkTransform", module = "robot_description_py", frozen)]
struct PyLinkTransform {
    parent: String,
    child: String,
    position: Vector3,
    orientation: (f64, f64, f64, f64),
}

impl PyLinkTransform {
    fn of(transform: &LinkTransform) -> Self {
        Self::placed(transform.parent, transform.child, &transform.pose)
    }

    /// `child` standing at `pose` in `parent`.
    fn placed(parent: &str, child: &str, pose: &Isometry3<f64>) -> Self {
        let position = pose.translation.vector;
        let orientation = pose.rotation;
        Self {
            parent: parent.to_owned(),
            child: child.to_owned(),
            position: (position.x, position.y, position.z),
            orientation: (orientation.i, orientation.j, orientation.k, orientation.w),
        }
    }
}

#[pymethods]
impl PyLinkTransform {
    /// The parent link.
    #[getter]
    fn parent(&self) -> &str {
        &self.parent
    }

    /// The child link.
    #[getter]
    fn child(&self) -> &str {
        &self.child
    }

    /// The child link's origin in the parent link's frame, meters.
    #[getter]
    fn position(&self) -> Vector3 {
        self.position
    }

    /// The child link's orientation in the parent link's frame, a unit
    /// quaternion `(x, y, z, w)`.
    #[getter]
    fn orientation(&self) -> (f64, f64, f64, f64) {
        self.orientation
    }

    fn __repr__(&self) -> String {
        format!("<LinkTransform {} in {}>", self.child, self.parent)
    }
}

/// An arm: a group of one chain from its base link to its grasp link, with
/// its gripper.
#[pyclass(name = "Arm", module = "robot_description_py", frozen)]
struct PyArm(Arm);

#[pymethods]
impl PyArm {
    /// The group's name, the name limb_motion addresses the arm by.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// The first link of the chain.
    #[getter]
    fn base_link(&self) -> &str {
        &self.0.base_link
    }

    /// The tip of the chain: the grasp point its end effector stands on.
    #[getter]
    fn grasp_link(&self) -> &str {
        &self.0.grasp_link
    }

    /// The joints of the chain that move of their own, base to tip.
    #[getter]
    fn joints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.0.joints)
    }

    /// The gripper the arm carries.
    #[getter]
    fn gripper(&self) -> PyGripper {
        PyGripper(self.0.gripper.clone())
    }

    fn __repr__(&self) -> String {
        format!("<Arm {}>", self.0.name)
    }
}

/// A gripper: the group of its fingers' joints.
#[pyclass(name = "Gripper", module = "robot_description_py", frozen)]
struct PyGripper(Gripper);

#[pymethods]
impl PyGripper {
    /// The group's name, the name the gripper answers to.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// Each joint of the group that moves, in the group's order.
    #[getter]
    fn fingers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.fingers.iter().cloned().map(PyFinger))
    }

    /// The position of every finger joint at opening fraction `opening`, by
    /// joint name: 0 at the `closed` state and 1 at the `open` one, a finger
    /// that mimics another included.
    fn finger_positions_at(&self, opening: f64) -> HashMap<String, f64> {
        self.0
            .finger_positions_at(opening)
            .map(|(joint, position)| (joint.to_string(), position))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("<Gripper {}>", self.0.name)
    }
}

/// One finger of a gripper: its joint, the link the joint moves, the span the
/// gripper's `closed` and `open` states give the joint, and the finger it
/// follows where its URDF gives the joint a mimic.
#[pyclass(name = "Finger", module = "robot_description_py", frozen)]
struct PyFinger(Finger);

#[pymethods]
impl PyFinger {
    #[getter]
    fn joint(&self) -> &str {
        &self.0.joint
    }

    #[getter]
    fn link(&self) -> &str {
        &self.0.link
    }

    /// Where the gripper's `closed` and `open` states put the joint.
    #[getter]
    fn span(&self) -> PyFingerSpan {
        PyFingerSpan(self.0.span)
    }

    /// The finger joint this one follows, or None for a joint that moves of
    /// its own.
    #[getter]
    fn mimic(&self) -> Option<PyMimic> {
        self.0.mimic.clone().map(PyMimic)
    }

    fn __repr__(&self) -> String {
        format!("<Finger {}>", self.0.joint)
    }
}

/// Where a finger joint stands between its gripper's `closed` and `open`
/// states, two finite positions in the joint's unit farther apart than
/// robot_description's least finger travel: an opening
/// fraction places the joint on the line through them, 0 at `closed` and 1 at
/// `open`.
#[pyclass(name = "FingerSpan", module = "robot_description_py", frozen, eq)]
#[derive(PartialEq)]
struct PyFingerSpan(FingerSpan);

#[pymethods]
impl PyFingerSpan {
    /// The span from `closed` to `open`. Ends that are not finite, or a
    /// travel between them too small for an opening to scale, raise
    /// ValueError with robot_description's message.
    #[new]
    fn new(closed: f64, open: f64) -> PyResult<Self> {
        FingerSpan::new(closed, open)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[getter]
    fn closed(&self) -> f64 {
        self.0.closed()
    }

    #[getter]
    fn open(&self) -> f64 {
        self.0.open()
    }

    /// The signed distance from `closed` to `open`, larger in magnitude than
    /// robot_description's least finger travel.
    #[getter]
    fn travel(&self) -> f64 {
        self.0.travel()
    }

    /// The joint's position at opening fraction `opening`.
    fn position_at(&self, opening: f64) -> f64 {
        self.0.position_at(opening)
    }

    /// The opening fraction at which the joint stands at `position`.
    fn opening_at(&self, position: f64) -> f64 {
        self.0.opening_at(position)
    }

    fn __repr__(&self) -> String {
        format!("<FingerSpan {} to {}>", self.0.closed(), self.0.open())
    }
}

/// How a finger joint follows another finger joint of its gripper, one that
/// moves of its own: it stands at `multiplier` times that joint's position
/// plus `offset`, in the joints' unit.
#[pyclass(name = "Mimic", module = "robot_description_py", frozen, eq)]
#[derive(PartialEq)]
struct PyMimic(Mimic);

#[pymethods]
impl PyMimic {
    /// The mimic of the joint `joint` at `multiplier` and `offset`, both
    /// finite; a value that is not raises ValueError.
    #[new]
    fn new(joint: String, multiplier: f64, offset: f64) -> PyResult<Self> {
        Mimic::new(joint, multiplier, offset)
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// The position of the following joint when the followed one stands at
    /// `leader`.
    fn position_from(&self, leader: f64) -> f64 {
        self.0.position_from(leader)
    }

    /// The joint followed.
    #[getter]
    fn joint(&self) -> &str {
        self.0.joint()
    }

    #[getter]
    fn multiplier(&self) -> f64 {
        self.0.multiplier()
    }

    /// Radians or meters, the joints' unit.
    #[getter]
    fn offset(&self) -> f64 {
        self.0.offset()
    }

    fn __repr__(&self) -> String {
        format!("<Mimic of {}>", self.0.joint())
    }
}

/// The optical frame of a camera: +z along the view, +x to the right of the
/// picture and +y down it, fixed to its parent link.
#[pyclass(name = "CameraFrame", module = "robot_description_py", frozen)]
struct PyCameraFrame(CameraFrame);

#[pymethods]
impl PyCameraFrame {
    /// The camera's name on the robot.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// The link the frame is fixed to.
    #[getter]
    fn parent_link(&self) -> &str {
        &self.0.parent_link
    }

    /// The camera's optical frame: the link `<name>_optical_frame` of the
    /// URDF.
    #[getter]
    fn frame(&self) -> String {
        self.0.frame()
    }

    /// The frame's origin in the parent link's frame, meters.
    #[getter]
    fn xyz(&self) -> Vector3 {
        vector3(self.0.xyz)
    }

    /// The depths the camera measures, as the depth sensor the URDF gives on
    /// its optical frame, or None for a camera the URDF gives no depth
    /// sensor.
    #[getter]
    fn depth_range(&self) -> Option<PyDepthRange> {
        self.0.depth_range.map(PyDepthRange)
    }

    fn __repr__(&self) -> String {
        format!("<CameraFrame {}>", self.0.name)
    }
}

/// The depths a camera measures, meters along its view: the near and far of
/// its depth sensor's clip, the nearest above 0 and below the farthest.
#[pyclass(name = "DepthRange", module = "robot_description_py", frozen)]
struct PyDepthRange(DepthRange);

#[pymethods]
impl PyDepthRange {
    /// The nearest depth the camera measures, meters.
    #[getter]
    fn near(&self) -> f64 {
        self.0.near()
    }

    /// The farthest depth the camera measures, meters.
    #[getter]
    fn far(&self) -> f64 {
        self.0.far()
    }

    fn __repr__(&self) -> String {
        format!("<DepthRange {} to {} m>", self.0.near(), self.0.far())
    }
}

/// A 2-D lidar: its frame is the link its `gpu_lidar` sensor references, on
/// a fixed joint, and its rays sweep that frame's x-y plane.
#[pyclass(name = "LidarFrame", module = "robot_description_py", frozen)]
struct PyLidarFrame(LidarFrame);

#[pymethods]
impl PyLidarFrame {
    /// The lidar's name on the robot, its sensor's name.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// The link that is the lidar's frame.
    #[getter]
    fn frame(&self) -> &str {
        &self.0.frame
    }

    /// The ranges the lidar measures, as its sensor's `<range>` gives them.
    #[getter]
    fn range(&self) -> PyLidarRange {
        PyLidarRange(self.0.range)
    }

    fn __repr__(&self) -> String {
        format!("<LidarFrame {}>", self.0.name)
    }
}

/// The ranges a lidar measures, meters along its rays: the `<min>` and
/// `<max>` of its sensor's `<range>`, the nearest 0 or above and below the
/// farthest.
#[pyclass(name = "LidarRange", module = "robot_description_py", frozen)]
struct PyLidarRange(LidarRange);

#[pymethods]
impl PyLidarRange {
    /// The nearest range the lidar measures, meters.
    #[getter]
    fn min(&self) -> f64 {
        self.0.min()
    }

    /// The farthest range the lidar measures, meters.
    #[getter]
    fn max(&self) -> f64 {
        self.0.max()
    }

    fn __repr__(&self) -> String {
        format!("<LidarRange {} to {} m>", self.0.min(), self.0.max())
    }
}

/// The limits of a joint: its position limits, the URDF's, unbounded for a
/// continuous joint and `[0, 0]` for a fixed one, and the speed and effort
/// limits the URDF gives it.
#[pyclass(name = "JointLimits", module = "robot_description_py", frozen)]
struct PyJointLimits {
    position: [f64; 2],
    velocity: f64,
    effort: f64,
}

#[pymethods]
impl PyJointLimits {
    /// The lowest position, radians or meters: -inf for a continuous joint.
    #[getter]
    fn lower(&self) -> f64 {
        self.position[0]
    }

    /// The highest position, radians or meters: inf for a continuous joint.
    #[getter]
    fn upper(&self) -> f64 {
        self.position[1]
    }

    /// The highest speed, radians or meters a second.
    #[getter]
    fn velocity(&self) -> f64 {
        self.velocity
    }

    /// The highest effort, newton meters or newtons.
    #[getter]
    fn effort(&self) -> f64 {
        self.effort
    }
}

/// The two wheels of a differential base, as its description gives them.
#[pyclass(name = "DifferentialBase", module = "robot_description_py", frozen)]
struct PyDifferentialBase(DifferentialBase);

#[pymethods]
impl PyDifferentialBase {
    /// The wheel further along the robot frame's +y.
    #[getter]
    fn left(&self) -> PyWheel {
        PyWheel(self.0.left.clone())
    }

    /// The wheel further along the robot frame's -y.
    #[getter]
    fn right(&self) -> PyWheel {
        PyWheel(self.0.right.clone())
    }

    /// The distance between the two wheel joints' origins, meters, along y.
    #[getter]
    fn separation_m(&self) -> f64 {
        self.0.separation_m
    }

    fn __repr__(&self) -> String {
        format!(
            "<DifferentialBase {} and {}>",
            self.0.left.joint, self.0.right.joint
        )
    }
}

/// A wheel of a differential base.
#[pyclass(name = "Wheel", module = "robot_description_py", frozen)]
struct PyWheel(Wheel);

#[pymethods]
impl PyWheel {
    /// Its continuous joint.
    #[getter]
    fn joint(&self) -> &str {
        &self.0.joint
    }

    /// The radius of its link's one collision cylinder, meters.
    #[getter]
    fn radius_m(&self) -> f64 {
        self.0.radius_m
    }

    /// The length of that cylinder, the width of its tire, meters.
    #[getter]
    fn width_m(&self) -> f64 {
        self.0.width_m
    }

    fn __repr__(&self) -> String {
        format!("<Wheel {}>", self.0.joint)
    }
}

/// A robot's lift: its group and its prismatic joint, which moves along +z of
/// the root link's frame, with the joint's limits as its URDF gives them and
/// the group's named states.
#[pyclass(name = "Lift", module = "robot_description_py", frozen)]
struct PyLift(Lift);

#[pymethods]
impl PyLift {
    /// The group's name, the lift's part name.
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// Its prismatic joint.
    #[getter]
    fn joint(&self) -> &str {
        &self.0.joint
    }

    /// The lowest position of the joint, meters.
    #[getter]
    fn lower(&self) -> f64 {
        self.0.lower
    }

    /// The highest position of the joint, meters, above the lowest.
    #[getter]
    fn upper(&self) -> f64 {
        self.0.upper
    }

    /// The fastest the joint moves, meters a second, above 0.
    #[getter]
    fn max_velocity(&self) -> f64 {
        self.0.max_velocity
    }

    /// The largest force of the joint, newtons, above 0.
    #[getter]
    fn max_effort(&self) -> f64 {
        self.0.max_effort
    }

    /// The states the SRDF gives the group, by joint position from lowest to
    /// highest, each at a position of its own.
    #[getter]
    fn named_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.0
                .named_states
                .as_slice()
                .iter()
                .cloned()
                .map(PyNamedState),
        )
    }

    /// The least spacing between adjacent named states, meters, above 0; None
    /// on a lift with fewer than two.
    #[getter]
    fn step_length(&self) -> Option<f64> {
        self.0.step_length()
    }

    fn __repr__(&self) -> String {
        format!("<Lift {} on {}>", self.0.name, self.0.joint)
    }
}

/// A state the SRDF gives a lift's group: its name and the position of the
/// lift's joint it sets.
#[pyclass(name = "NamedState", module = "robot_description_py", frozen)]
struct PyNamedState(NamedState);

#[pymethods]
impl PyNamedState {
    #[getter]
    fn name(&self) -> &str {
        &self.0.name
    }

    /// The position of the lift's joint, meters.
    #[getter]
    fn joint_position(&self) -> f64 {
        self.0.joint_position
    }

    fn __repr__(&self) -> String {
        format!(
            "<NamedState {} at {} m>",
            self.0.name, self.0.joint_position
        )
    }
}

fn vector3([x, y, z]: [f64; 3]) -> Vector3 {
    (x, y, z)
}
