# workflow_documents

The documents of the workflow side: workflows and their bundles, the settings
of a run and of a trial, the expressions of a workflow, the work cell and the
thresholds of sign-off, and the JSON texts that the workflow director gives
with the events of a run and its end.

```rust
use workflow_documents::{Bundle, Run, RunArguments, RunConfig, RunEvent, Trial, TrialConfig, Workflow, WorkflowDraft};

let workflow = Workflow::parse(text)?;
let next = WorkflowDraft::parse(draft_text)?.revised(revision)?;
let run = Run::new(&workflow, RunConfig::of_arguments(&workflow, &run_arguments)?)?;

let files = Bundle::write(&workflow, world_files, lock)?;
let files = Bundle::write_signed_off(&workflow, sweep_files, sweep_lock, validation)?;
let archive = Bundle::write_archive(&files)?;
let bundle = Bundle::open_archive(&archive)?;
let digest = bundle.document.digest();

let trial = Trial::new(&bundle, TrialConfig::of_arguments(&trial_arguments)?)?;

let event: RunEvent = serde_json::from_str(&feedback)?;
let result = event.run_result();
```

The crate has two versioned documents, `workflow/v1` and
`workflow_bundle/v1`. The settings of a run and of a trial are plain records
with no root key.

A `Workflow` (`workflow/v1`) says what robots do: its roles and the contracts
of their skills, its tables, observations and assumptions, the expressions
`success` and `minimum`, a step of initialization per role, the `safe_state`
of each role, which a lane of the role runs when it suspends, fails or is
aborted and which the role runs when the run fails or is aborted while it
waits for a later stage, and its `stages`. A `Stage` has an id, the
`StageLabel` that a person reads, and one lane of steps for each role that
takes part in it. The stages
run in their order, and each one is complete in itself: it reads no result
and takes no signal of another stage or of the initialization. Its
`locations` name the places of the world that the skills of its roles know
through `locations:v1`. A `{ $location }` argument gives one of them to a
field with the mark `location`. A lane group gives one tree to several roles,
each with its own parameters, and reads as one lane per role.
`Workflow::parse` holds the structural rules that need no contract: closed
step kinds and fields, one namespace, stage ids that are unique, step ids and
names that are unique for a role over the whole workflow, a bound on every
call, loop and wait, each `$ref` defined before it on every path of its
stage, and each awaited signal emitted by another lane of its stage with no
waits that hold each other. Every refusal names its place: a field path, or
`<role>.<id>` of a step. `WorkflowDraft` reads a workflow whose revision the
chat gives it, with `revised`.

An expression is a subset of CEL (`expression`): literals, names, fields,
indexes, `!`, `&&`, `||`, comparisons, `in`, `size()`, `all()` and
`exists()`, parsed with no macro, typed against what it reads, and evaluated
over values. A form outside the subset is refused at its place, counted in
characters.

A `RunConfig` holds the settings of one run of a workflow revision: the robot
of each role, by name or `"auto"`, whether a person attends the run
(`attended` when it says nothing), which assumptions the caller confirms, how
incidents are monitored, whether a difference from the lock of a bundle
refuses the run, the measured value of each parameter of its work cell
(`work_cell`, one value or one per role), the observations that the
director reads before the initialization (`watch`, `{ unit, observation }`)
and the stage that the run starts at (`start_stage`, none for the first
stage).
A caller gives the settings as the arguments of `run` of the workflow
director, each one optional (`RunArguments`), as the message of the contract
holds them: `roles`, `work_cell` and `watch`, whose keys are names of the
workflow, are JSON5 text, and `attendance`, `versions`, `start_stage` and
each severity of `incidents` (`IncidentArguments`) are strings.
`RunConfig::of_arguments` reads them, each refusal at the name of its
argument, a role that `roles` leaves out takes `"auto"`, an absent
`start_stage` gives no stage and an empty one is refused as a placeholder,
and `RunConfig::arguments` gives the arguments of the settings back.
`given_start_stage` is the check of an empty `start_stage` alone, for a caller
that refuses the placeholder before it reads the settings.
`RunConfig::of_roles` gives the settings of a run that names its roles alone.
`RunConfig::to_json5` writes the record of the settings and
`RunConfig::parse` reads it. `Run::new` checks the
settings against their workflow: a `start_stage` names a stage of it.
`Workflow::stage_index` gives the place of a stage in the order of the
stages. `robots_named_twice` refuses each role that
names the robot of another role, for a run and for the check of a binding.
`run_lease_name` writes, and `run_of_lease_name` reads, the name of the leases
that the director takes for a run.

A `Bundle` (`workflow_bundle/v1`) carries a workflow out of the chat with its
world files, the digest of each file and the `Lock` of the versions it ran
with: the peppy version, the sha256 of each contract and of each node, and
each node's commit when it has one. A bundle travels as a `.workflow`
archive, a zip file with `bundle.json5` and `workflow.json5` at its root, the
world files under `files/` and the reports of its trials under `trials/`.
`Bundle::write_archive` writes the archive of the files of a bundle, the same
bytes for the same files, and `Bundle::open_archive` reads one in memory
within `ARCHIVE_LIMITS`. A read refuses an archive that is too large, a name
or a file that is no UTF-8, a path that leaves the archive and a symbolic
link, and takes an archive whose one top-level directory holds every file as
that directory. The bundle of a signed-off sweep also gives a
`Validation`: the `thresholds` of sign-off, the `work_cell_parameters` (each
with its unit and its kind, `control`, `distance` with an optional
`per_role`, or `watch` with its `observation`) and the `envelope`, the
`[min, max]` that the sweep tested for each parameter, per role for a
parameter with `per_role`. Its `trials` list the reports of its trials under
`trials/`, which are for people only. The digest of a bundle is that of its
bundle document without `trials`, so a trial that adds its report keeps it.

The work cell (`work_cell`) holds the parameters, the envelope and the values
of a work cell. `uncovered_work_cell` and `uncovered_watch` name each value
that no test covered: a parameter of the bundle with no value, a value
outside its range, or a value that no envelope gives a range. The sign-off
(`sign_off`) holds the `Thresholds`, the four `Measures` over the runs of a
sweep or a trial, the thresholds that plain rates and counts do not meet, and
whether the runs that are left can still meet them.

A `TrialConfig` holds the settings of a trial, which signs off a bundle on one
physical stack: its name and revision, a robot for each role of the workflow
of the bundle, the values of its work cell, its incidents and the number of
runs that count.
`Trial::new` refuses a trial with no run, a role with no robot of its own, a
trial whose bundle has no envelope, a value of its work cell outside the
envelope, and a workflow with an assumption that has no `check`.
`Trial::run_config` gives the settings of the unattended run of each of its
runs. `TrialConfig::of_arguments` reads the settings from the arguments of
`trial` of the workflow director (`TrialArguments`), and
`TrialConfig::arguments` gives them back.

The results (`result`) are the JSON texts the director gives: the `RunResult`
of a run that ended, the `Suspension` of a suspended run, each
`IncidentRecord`, and the `RunStatus` of a run. Each writes every field but an
empty optional one, and its read refuses any other missing field. A `RunEvent`
is one event of a run, of an `EventKind`, as the feedback of `run`, `resume`,
`jump_to_stage` and `abort` and the topic `run_events` give it, and reads the
result, the suspension or the assumptions that wait from its details. The
events `stage_starts`, `stage_ends` and `stage_skipped` name their stage id in
`step` and no role, and give the id and the label of the stage as their
details (`StageDetails`, a `Name` and a `StageLabel`, which `RunEvent::stage`
reads; details that do not read as these give no stage). The event
`step_reports` gives a new sentence of the work of the call of a step: the
sentence of the field with the mark `activity` of the feedback of its goal is
its message, and that feedback message its details. A run result gives
the work cell block of the run, each watch value that the director read, and
each of these values that no test covered (`Uncovered`); the event
`uncovered` gives these values, and the event `checks_to_judge` gives each
check of a run of a trial with its value (`CheckToJudge`).

The marks (`marks`) are the marks of fields that the director reads:
`item_id` and `location`, which its checker reads, and `activity`, whose
sentence its run gives as the event `step_reports`.
`Workflow::trees_of` gives the trees of a role, its initialization then its
lane of each stage, `Workflow::lane_trees_of` its lanes alone,
`Workflow::safe_state_of` its `safe_state`, and `Workflow::step` the step of
a role with an id.
`LANGUAGE` is the language reference that a model that writes workflows
reads.

Each of the two documents carries the root key `workflow_schema` and takes the
root key rule, the manifest and the digest from `documents_core`. The crate gives the
JSON5 parse of `documents_core` as `parse`, which reads a text within the
limits of a document.
