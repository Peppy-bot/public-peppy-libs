//! The events of a run, as the feedback of `run`, `resume`,
//! `jump_to_stage` and `abort` of workflow_director:v1 and its topic
//! `run_events` give them: each names its run, its kind, the role and the
//! step it concerns, the failure kind where one applies, a message, and its
//! details as JSON text. An event of a stage names the stage id in `step`
//! and no role.

use serde::{Deserialize, Serialize};

use crate::Name;
use crate::result::{RunResult, Suspension, ToConfirm};
use crate::workflow::{Stage, StageLabel};

/// What an event of a run says happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    RunStarts,
    ToConfirm,
    Differences,
    /// Each value of the work cell and each watch value that no test
    /// covered.
    Uncovered,
    /// Each check of a run of a trial with its value, for the operator to
    /// judge.
    ChecksToJudge,
    InitializationStarts,
    ActionsStart,
    /// A stage starts: its lanes run.
    StageStarts,
    /// A stage ends: each of its lanes ended, or a jump left it. A stage
    /// whose lanes did not all complete names the failure kind.
    StageEnds,
    /// A stage that the run does not run: a stage before the `start_stage`
    /// of the run, or a stage between the stage that a jump leaves and a
    /// later stage that it goes to.
    StageSkipped,
    StepStarts,
    /// A new sentence of the work of the call of a step, from the field
    /// with the mark `activity` of the feedback of its goal: the sentence
    /// is the message, and the feedback message the details.
    StepReports,
    StepEnds,
    LaneSuspends,
    LaneResumes,
    LaneEnds,
    Incident,
    RunSuspends,
    RunEnds,
    /// The heartbeat of a run: how it stands, at least every 5 s.
    Progress,
}

impl EventKind {
    pub const ALL: [EventKind; 20] = [
        EventKind::RunStarts,
        EventKind::ToConfirm,
        EventKind::Differences,
        EventKind::Uncovered,
        EventKind::ChecksToJudge,
        EventKind::InitializationStarts,
        EventKind::ActionsStart,
        EventKind::StageStarts,
        EventKind::StageEnds,
        EventKind::StageSkipped,
        EventKind::StepStarts,
        EventKind::StepReports,
        EventKind::StepEnds,
        EventKind::LaneSuspends,
        EventKind::LaneResumes,
        EventKind::LaneEnds,
        EventKind::Incident,
        EventKind::RunSuspends,
        EventKind::RunEnds,
        EventKind::Progress,
    ];

    /// Whether an event of the kind concerns a stage.
    pub fn is_of_a_stage(self) -> bool {
        matches!(
            self,
            EventKind::StageStarts | EventKind::StageEnds | EventKind::StageSkipped
        )
    }

    /// The kind that `name` names in the `event` field.
    pub fn parse(name: &str) -> Option<EventKind> {
        EventKind::ALL.into_iter().find(|kind| kind.name() == name)
    }

    /// The name of the kind in the `event` field.
    pub fn name(self) -> &'static str {
        match self {
            EventKind::RunStarts => "run_starts",
            EventKind::ToConfirm => "to_confirm",
            EventKind::Differences => "differences",
            EventKind::Uncovered => "uncovered",
            EventKind::ChecksToJudge => "checks_to_judge",
            EventKind::InitializationStarts => "initialization_starts",
            EventKind::ActionsStart => "actions_start",
            EventKind::StageStarts => "stage_starts",
            EventKind::StageEnds => "stage_ends",
            EventKind::StageSkipped => "stage_skipped",
            EventKind::StepStarts => "step_starts",
            EventKind::StepReports => "step_reports",
            EventKind::StepEnds => "step_ends",
            EventKind::LaneSuspends => "lane_suspends",
            EventKind::LaneResumes => "lane_resumes",
            EventKind::LaneEnds => "lane_ends",
            EventKind::Incident => "incident",
            EventKind::RunSuspends => "run_suspends",
            EventKind::RunEnds => "run_ends",
            EventKind::Progress => "progress",
        }
    }
}

/// The details of an event of a stage (`stage_starts`, `stage_ends` and
/// `stage_skipped`): the id and the label of the stage, which read as a name
/// and a stage label do.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageDetails {
    pub id: Name,
    pub label: StageLabel,
}

impl StageDetails {
    /// The details of the events of `stage`.
    pub fn of(stage: &Stage) -> StageDetails {
        StageDetails {
            id: stage.id.clone(),
            label: stage.label.clone(),
        }
    }
}

/// One event of a run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunEvent {
    pub run: String,
    pub role: String,
    pub event: EventKind,
    pub step: String,
    pub failure_kind: String,
    pub message: String,
    pub details: String,
}

impl RunEvent {
    /// Whether the event is the heartbeat of its run, which says no more
    /// than how the run stands.
    pub fn is_heartbeat(&self) -> bool {
        self.event == EventKind::Progress
    }

    /// The run result of a `run_ends` event.
    pub fn run_result(&self) -> Option<RunResult> {
        self.details_of(EventKind::RunEnds)
    }

    /// The suspension of a `run_suspends` event.
    pub fn suspension(&self) -> Option<Suspension> {
        self.details_of(EventKind::RunSuspends)
    }

    /// The assumptions that wait for a confirmation, of a `to_confirm`
    /// event.
    pub fn to_confirm(&self) -> Option<Vec<ToConfirm>> {
        self.details_of(EventKind::ToConfirm)
    }

    /// The stage of an event of a stage, when its details read as one.
    pub fn stage(&self) -> Option<StageDetails> {
        if !self.event.is_of_a_stage() {
            return None;
        }
        self.details_of(self.event)
    }

    /// The details of an event of `kind`, when they read as `T`.
    fn details_of<T: for<'de> Deserialize<'de>>(&self, kind: EventKind) -> Option<T> {
        (self.event == kind)
            .then(|| serde_json::from_str(&self.details).ok())
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{EventKind, RunEvent, StageDetails};
    use crate::Name;
    use crate::workflow::StageLabel;

    #[test]
    fn an_event_kind_reads_and_prints_as_its_name() {
        for kind in EventKind::ALL {
            assert_eq!(serde_json::to_value(kind).unwrap(), kind.name(), "{kind:?}");
            assert_eq!(EventKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(EventKind::parse("suspends"), None);
    }

    #[test]
    fn the_details_of_an_event_read_only_for_its_kind() {
        let suspends = |event: &str| {
            serde_json::from_value::<RunEvent>(json!({
                "run": "r1", "role": "", "event": event, "step": "", "failure_kind": "run_suspended",
                "message": "", "details": json!({ "lanes": [], "incidents": [] }).to_string(),
            }))
            .unwrap()
        };
        let suspension = suspends("run_suspends").suspension().unwrap();
        assert!(suspension.lanes.is_empty() && suspension.resume_refusal.is_none());
        assert_eq!(suspends("lane_suspends").suspension(), None);
        assert_eq!(suspends("run_suspends").run_result(), None);
    }

    #[test]
    fn an_event_of_a_stage_names_its_stage_in_its_step_and_its_details() {
        let with_details = |event: &str, details: serde_json::Value| {
            serde_json::from_value::<RunEvent>(json!({
                "run": "r1", "role": "", "event": event, "step": "pick", "failure_kind": "",
                "message": "Pick the part", "details": details.to_string(),
            }))
            .unwrap()
        };
        let of_a_stage =
            |event: &str| with_details(event, json!({ "id": "pick", "label": "Pick the part" }));
        let pick = StageDetails {
            id: Name::parse("pick").unwrap(),
            label: StageLabel::parse("Pick the part").unwrap(),
        };
        for kind in ["stage_starts", "stage_ends", "stage_skipped"] {
            let event = of_a_stage(kind);
            assert!(event.event.is_of_a_stage(), "{kind}");
            assert_eq!(event.stage(), Some(pick.clone()), "{kind}");
        }
        assert_eq!(of_a_stage("step_starts").stage(), None);
        assert!(!EventKind::StepStarts.is_of_a_stage());
        // Details whose id is no name, or whose label is blank, read as no
        // stage.
        let no_name = json!({ "id": "Pick It", "label": "Pick the part" });
        let blank = json!({ "id": "pick", "label": " " });
        for details in [no_name, blank] {
            assert_eq!(
                with_details("stage_starts", details.clone()).stage(),
                None,
                "{details}"
            );
        }
    }
}
