use robot_description::Lift;

#[derive(Debug, thiserror::Error)]
pub enum LiftModelError {
    #[error("lift group {group} must match the lift endpoint {slot}. Name the SRDF group {slot}")]
    OtherName { group: String, slot: &'static str },
    #[error("lift group {group} has {states}. Give {group} at least two named states in the SRDF")]
    FewerThanTwoStates { group: String, states: String },
}

#[derive(Clone, Debug)]
pub struct LiftModel {
    lift: Lift,
    step_length: f64,
}

impl LiftModel {
    pub fn of(lift: Lift, slot: &'static str) -> Result<Self, LiftModelError> {
        if lift.name != slot {
            return Err(LiftModelError::OtherName {
                group: lift.name,
                slot,
            });
        }
        let Some(step_length) = lift.step_length() else {
            let states = match lift.named_states.as_slice().first() {
                Some(state) => format!("one named state, {}", state.name),
                None => "no named states".to_owned(),
            };
            return Err(LiftModelError::FewerThanTwoStates {
                group: lift.name,
                states,
            });
        };
        Ok(Self { lift, step_length })
    }

    pub fn lift(&self) -> &Lift {
        &self.lift
    }

    pub fn step_length(&self) -> f64 {
        self.step_length
    }
}
