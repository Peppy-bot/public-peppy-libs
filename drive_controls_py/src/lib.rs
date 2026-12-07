//! The Python bindings of `control_core`'s drive controls: the extension module that Python
//! imports as `drive_controls_py`. Its types are in `drive_controls_py.pyi`.

mod warnings;

use control_core::drive_controls::{
    self, Deflection, DescriptionRead, LiftDeflection, LiftDescription, LiftLimits, LiftLine,
    LiftOrder, LiftReport, LiftStep, LiftSteps, LiftView, OneAxisStick, STICK_REST_BAND, StepEnd,
    StepGoal,
};
use control_core::drive_link::WINDOW_NS;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The Python bindings of control_core's drive controls, for a leader of drive_link in
/// Python: drive_link's window (`WINDOW_NS`), its end for the leader's own stream, how far a
/// stick lies from its center while it rests (`STICK_REST_BAND`), the stick that turns the
/// base or steps the lift one axis at a time, and a person's steps of a robot's lift as
/// lift_motion's move_lift goals, from what its describe_lift gives, its newest measured
/// position and that window, with the line of the steps.
#[pymodule]
fn drive_controls_py(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("WINDOW_NS", WINDOW_NS)?;
    module.add_function(wrap_pyfunction!(window_ends_ns, module)?)?;
    module.add_class::<PyLiftStep>()?;
    module.add("STICK_REST_BAND", STICK_REST_BAND)?;
    module.add_class::<PyOneAxisStick>()?;
    module.add_class::<PyLiftLimits>()?;
    module.add_class::<PyLiftDescription>()?;
    module.add_class::<PyDescriptionRead>()?;
    module.add_class::<PyLiftReport>()?;
    module.add_class::<PyLiftView>()?;
    module.add_class::<PyStepGoal>()?;
    module.add_class::<PyLiftOrder>()?;
    module.add_class::<PyStepEnd>()?;
    module.add_class::<PyLiftLine>()?;
    module.add_class::<PyLiftSteps>()?;
    Ok(())
}

/// When drive_link's window of a leader's own stream ends (ns), its last setpoint, a zero of
/// a release burst included, sent at `last_sent_ns` from a loop that steps every
/// `loop_step_ns`: the send, drive_link's 0.5 s and one step of the loop, as control_core's
/// window_ends_ns gives it. Raises ValueError for a step below 0.
#[pyfunction]
fn window_ends_ns(last_sent_ns: i64, loop_step_ns: i64) -> PyResult<i64> {
    if loop_step_ns < 0 {
        return Err(PyValueError::new_err(format!(
            "a leader's loop steps every 0 ns or more, not {loop_step_ns}"
        )));
    }
    Ok(drive_controls::window_ends_ns(last_sent_ns, loop_step_ns))
}

/// A step of the lift: up or down.
#[pyclass(name = "LiftStep", module = "drive_controls_py", frozen, eq, eq_int)]
#[derive(Clone, Copy, PartialEq)]
enum PyLiftStep {
    #[pyo3(name = "UP")]
    Up,
    #[pyo3(name = "DOWN")]
    Down,
}

#[pymethods]
impl PyLiftStep {
    /// The step that the control of the lift pushed `lift`, from -1 to 1, asks for: up above
    /// 0, down below, None at rest. Raises ValueError for a deflection that is not a finite
    /// number from -1 to 1.
    #[staticmethod]
    fn of(lift: f64) -> PyResult<Option<Self>> {
        let lift = LiftDeflection::parse(lift).map_err(refusal)?;
        Ok(LiftStep::of(lift).map(Self::from))
    }
}

impl From<LiftStep> for PyLiftStep {
    fn from(step: LiftStep) -> Self {
        match step {
            LiftStep::Up => Self::Up,
            LiftStep::Down => Self::Down,
        }
    }
}

impl From<PyLiftStep> for LiftStep {
    fn from(step: PyLiftStep) -> Self {
        match step {
            PyLiftStep::Up => Self::Up,
            PyLiftStep::Down => Self::Down,
        }
    }
}

/// The stick that turns the base with its left and right and steps the lift with its up and
/// down, as control_core's OneAxisStick registers it: the axis that leaves the rest band first
/// takes the stick until the stick is back within the rest band on both axes, and the other
/// axis counts as at rest meanwhile; when both leave the rest band in the same reading, the
/// axis of the larger deflection takes the stick, the turn on a tie.
#[pyclass(name = "OneAxisStick", module = "drive_controls_py")]
struct PyOneAxisStick(OneAxisStick);

#[pymethods]
impl PyOneAxisStick {
    /// A stick at rest: no axis holds it.
    #[new]
    fn new() -> Self {
        Self(OneAxisStick::default())
    }

    /// A reading of the stick, its `turn` and its `lift` each a deflection from -1 to 1 with
    /// the rest band applied, 0 within it: the turn as the stick registers it, 0 while the
    /// lift holds the stick, and the step the lift asks for while the lift holds it, None
    /// otherwise. Raises ValueError for a deflection that is not a finite number from -1 to
    /// 1, and the stick stays as it was.
    fn register(&mut self, turn: f64, lift: f64) -> PyResult<(f64, Option<PyLiftStep>)> {
        // The stick's two axes are the turn and the lift: x and y, which it does not carry,
        // go in at rest.
        let deflection = Deflection::parse(0.0, 0.0, turn).map_err(refusal)?;
        let lift = LiftDeflection::parse(lift).map_err(refusal)?;
        let (registered, step) = self.0.register(deflection, lift);
        Ok((registered.turn(), step.map(PyLiftStep::from)))
    }
}

/// The limits of a lift's motion that its steps keep within, as describe_lift gives them.
#[pyclass(name = "LiftLimits", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyLiftLimits(LiftLimits);

#[pymethods]
impl PyLiftLimits {
    /// The limits of describe_lift's `lower_limit`, `upper_limit` (m) and `max_velocity`
    /// (m/s). Raises ValueError, naming the values, for limits that are not finite with the
    /// upper above the lower, and for a velocity that is not a finite number above 0.
    #[staticmethod]
    fn parse(lower_limit: f64, upper_limit: f64, max_velocity: f64) -> PyResult<Self> {
        LiftLimits::parse(lower_limit, upper_limit, max_velocity)
            .map(Self)
            .map_err(refusal)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// What the leader reads of a lift's describe_lift: the limits of its motion and where its
/// steps go.
#[pyclass(name = "LiftDescription", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyLiftDescription(LiftDescription);

#[pymethods]
impl PyLiftDescription {
    /// What describe_lift gives: its `limits`, the positions of its `named_states` (m), any
    /// iterable of numbers, and its `step_length` (m). The steps go to the named states, or
    /// on a lift with none, by the step length. Raises ValueError, naming the values, for a
    /// step length that is not a finite number above 0, and for named states that are not
    /// ascending positions of their own within the limits.
    #[staticmethod]
    fn parse(
        limits: PyRef<'_, PyLiftLimits>,
        named_states: &Bound<'_, PyAny>,
        step_length: f64,
    ) -> PyResult<Self> {
        LiftDescription::parse(limits.0.clone(), numbers(named_states)?, step_length)
            .map(Self)
            .map_err(refusal)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// How far the leader has read a lift's describe_lift.
#[pyclass(name = "DescriptionRead", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyDescriptionRead(DescriptionRead);

#[pymethods]
impl PyDescriptionRead {
    /// No answer yet: the leader has not asked, or waits for the answer.
    #[staticmethod]
    fn unread() -> Self {
        Self(DescriptionRead::Unread)
    }

    /// The answer gives `description`.
    #[staticmethod]
    fn read(description: PyRef<'_, PyLiftDescription>) -> Self {
        Self(DescriptionRead::Read(description.0.clone()))
    }

    /// The call failed, or its answer gives no lift the leader steps, for `why`.
    #[staticmethod]
    fn unreadable(why: String) -> Self {
        Self(DescriptionRead::Unreadable(why))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// A lift's newest lift_states as the leader keeps it: the measured position of its joint (m)
/// and when it arrived on the leader's timeline (ns).
#[pyclass(name = "LiftReport", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyLiftReport(LiftReport);

#[pymethods]
impl PyLiftReport {
    /// The lift_states that arrived at `arrived_ns`, giving `joint_position` (m). Raises
    /// ValueError for a position that is not a finite number.
    #[staticmethod]
    fn parse(joint_position: f64, arrived_ns: i64) -> PyResult<Self> {
        LiftReport::parse(joint_position, arrived_ns)
            .map(Self)
            .map_err(refusal)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// What the leader knows of the lift of the robot it drives now.
#[pyclass(name = "LiftView", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyLiftView(LiftView);

#[pymethods]
impl PyLiftView {
    /// The robot has no lift that the leader reaches: no node of the robot gives it
    /// lift_state and lift_motion.
    #[staticmethod]
    fn no_lift() -> Self {
        Self(LiftView::NoLift)
    }

    /// The view at `now_ns` of a lift whose describe_lift reads as `description` and whose
    /// newest lift_states is `report`, None before the first, while drive_link's window of
    /// the leader's own stream ends at `stream_ends_ns`, None before its first setpoint
    /// (`window_ends_ns`): the description first, then whether the lift reported within
    /// 0.5 s, then whether the leader's own stream is within its window, else the
    /// description and the measured position.
    #[staticmethod]
    fn of(
        description: PyRef<'_, PyDescriptionRead>,
        report: Option<PyRef<'_, PyLiftReport>>,
        stream_ends_ns: Option<i64>,
        now_ns: i64,
    ) -> Self {
        Self(LiftView::of(
            &description.0,
            report.as_ref().map(|report| &report.0),
            stream_ends_ns,
            now_ns,
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// A move_lift goal of a step, by the fields of its request.
#[pyclass(name = "StepGoal", module = "drive_controls_py", frozen, eq, get_all)]
#[derive(PartialEq)]
struct PyStepGoal {
    /// The position the lift moves its joint to (m).
    joint_position: f64,
    /// How long the move takes (s): 0, the fastest the lift's limits allow.
    duration_s: f64,
    /// How near the target the lift settles (m).
    settle_tolerance_m: f64,
    /// How long after its planned end the lift may take to settle (s).
    settle_timeout_s: f64,
}

#[pymethods]
impl PyStepGoal {
    #[new]
    #[pyo3(signature = (*, joint_position, duration_s, settle_tolerance_m, settle_timeout_s))]
    fn new(
        joint_position: f64,
        duration_s: f64,
        settle_tolerance_m: f64,
        settle_timeout_s: f64,
    ) -> Self {
        Self {
            joint_position,
            duration_s,
            settle_tolerance_m,
            settle_timeout_s,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "StepGoal(joint_position={}, duration_s={}, settle_tolerance_m={}, \
             settle_timeout_s={})",
            self.joint_position, self.duration_s, self.settle_tolerance_m, self.settle_timeout_s
        )
    }
}

impl From<&StepGoal> for PyStepGoal {
    fn from(goal: &StepGoal) -> Self {
        Self {
            joint_position: goal.joint_position,
            duration_s: goal.duration_s,
            settle_tolerance_m: goal.settle_tolerance_m,
            settle_timeout_s: goal.settle_timeout_s,
        }
    }
}

impl From<&PyStepGoal> for StepGoal {
    fn from(goal: &PyStepGoal) -> Self {
        Self {
            joint_position: goal.joint_position,
            duration_s: goal.duration_s,
            settle_tolerance_m: goal.settle_tolerance_m,
            settle_timeout_s: goal.settle_timeout_s,
        }
    }
}

/// What the leader asks of the lift's node after a step of LiftSteps: send a goal, or cancel
/// the goal that the lift's node accepted.
#[pyclass(name = "LiftOrder", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyLiftOrder(LiftOrder);

#[pymethods]
impl PyLiftOrder {
    /// Send `goal` to the lift's node of the robot the leader drives.
    #[staticmethod]
    fn send(goal: PyRef<'_, PyStepGoal>) -> Self {
        Self(LiftOrder::Send(StepGoal::from(&*goal)))
    }

    /// Cancel the goal that the lift's node accepted.
    #[staticmethod]
    fn cancel() -> Self {
        Self(LiftOrder::Cancel)
    }

    /// The goal to send, or None for a cancel.
    #[getter]
    fn goal(&self) -> Option<PyStepGoal> {
        match &self.0 {
            LiftOrder::Send(goal) => Some(goal.into()),
            LiftOrder::Cancel => None,
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            LiftOrder::Send(goal) => {
                format!("LiftOrder.send({})", PyStepGoal::from(goal).__repr__())
            }
            LiftOrder::Cancel => "LiftOrder.cancel()".to_owned(),
        }
    }
}

/// How a goal that the lift's node accepted ended.
#[pyclass(name = "StepEnd", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyStepEnd(StepEnd);

#[pymethods]
impl PyStepEnd {
    /// The goal completed.
    #[staticmethod]
    fn completed() -> Self {
        Self(StepEnd::Completed)
    }

    /// Another caller than the leader, such as robot_stop's stop, cancelled the goal for
    /// `reason`.
    #[staticmethod]
    fn cancelled(reason: String) -> Self {
        Self(StepEnd::Cancelled { reason })
    }

    /// The goal failed, or ended with no result, for `why`.
    #[staticmethod]
    fn failed(why: String) -> Self {
        Self(StepEnd::Failed { why })
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// What the leader tells of its steps of the lift.
#[pyclass(name = "LiftLine", module = "drive_controls_py", frozen, eq)]
#[derive(PartialEq)]
struct PyLiftLine(LiftLine);

#[pymethods]
impl PyLiftLine {
    /// The name a page reads the line by: raising, lowering, stopping, at_top, at_bottom,
    /// refused, failed, ended, no_lift, reading_description, description_unreadable,
    /// not_reporting or waiting.
    #[getter]
    fn name(&self) -> &'static str {
        self.0.as_str()
    }

    /// The target of the goal that runs or is sent (m), for raising and lowering; None
    /// otherwise.
    #[getter]
    fn target(&self) -> Option<f64> {
        self.0.target()
    }

    /// Why, for refused, failed, ended and description_unreadable; None otherwise.
    #[getter]
    fn why(&self) -> Option<&str> {
        self.0.why()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// The leader's steps of the lift, as control_core's LiftSteps takes them: each reading of the
/// controls, each answer of the lift's node to a goal, each end of an accepted goal, and the
/// line of the steps. `warn` takes the text of each warning of the steps: an answer that
/// comes to no goal sent, and an end that comes to no goal accepted.
#[pyclass(name = "LiftSteps", module = "drive_controls_py")]
struct PyLiftSteps {
    steps: LiftSteps,
    warn: Py<PyAny>,
}

#[pymethods]
impl PyLiftSteps {
    /// No goal of the leader, no step held, and none stopped.
    #[new]
    fn new(warn: Py<PyAny>) -> Self {
        Self {
            steps: LiftSteps::default(),
            warn,
        }
    }

    /// A reading of the controls that hold the step `held`, None while the control of the
    /// lift rests, with the lift of the robot the leader drives as `view` gives it: the order
    /// for the lift's node, None for none.
    fn step(
        &mut self,
        held: Option<PyRef<'_, PyLiftStep>>,
        view: PyRef<'_, PyLiftView>,
    ) -> Option<PyLiftOrder> {
        let held = held.map(|held| LiftStep::from(*held));
        self.steps.step(held, &view.0).map(PyLiftOrder)
    }

    /// The answer of the lift's node to the goal the leader sent: accepted with `why` None,
    /// refused for `why` otherwise. The order for the lift's node, None for none. Raises what
    /// `warn` raises.
    fn answered(&mut self, py: Python<'_>, why: Option<String>) -> PyResult<Option<PyLiftOrder>> {
        let answer = why.map_or(Ok(()), Err);
        let (order, messages) = warnings::of(|| self.steps.answered(answer));
        self.warn_each(py, messages)?;
        Ok(order.map(PyLiftOrder))
    }

    /// The end of the goal that the lift's node accepted. Raises what `warn` raises.
    fn ended(&mut self, py: Python<'_>, end: PyRef<'_, PyStepEnd>) -> PyResult<()> {
        let end = end.0.clone();
        let ((), messages) = warnings::of(|| self.steps.ended(end));
        self.warn_each(py, messages)
    }

    /// What the leader tells of its steps, with the lift of the robot it drives as `view`
    /// gives it, None for nothing.
    fn line(&self, view: PyRef<'_, PyLiftView>) -> Option<PyLiftLine> {
        self.steps.line(&view.0).map(PyLiftLine)
    }
}

impl PyLiftSteps {
    /// Hands each of `messages` to `warn`, in order.
    fn warn_each(&self, py: Python<'_>, messages: Vec<String>) -> PyResult<()> {
        messages
            .into_iter()
            .try_for_each(|message| self.warn.call1(py, (message,)).map(drop))
    }
}

/// The ValueError that carries `error`'s text.
fn refusal(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// The numbers of `values`, any iterable of them: a list, a tuple, a numpy array.
fn numbers(values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    values
        .try_iter()?
        .map(|value| value?.extract::<f64>())
        .collect()
}
