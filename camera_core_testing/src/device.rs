//! A camera's device played in memory.

use camera_core::controls::{ControlDevice, ControlFailure};

/// A camera's device played in memory: it holds each control at the value
/// written to it, rounded to a multiple of its step as a driver rounds or
/// clamps, and keeps the writes in their order.
#[derive(Debug)]
pub struct FakeDevice<C> {
    step: i32,
    gives_readings: bool,
    refused: Option<C>,
    held: Vec<(C, i32)>,
    writes: Vec<(C, i32)>,
}

impl<C> FakeDevice<C> {
    /// A device that holds multiples of `step`, the nearest to each written
    /// value.
    pub fn rounding_to(step: i32) -> Self {
        Self {
            step,
            gives_readings: true,
            refused: None,
            held: Vec::new(),
            writes: Vec::new(),
        }
    }

    /// The same device with `control` held at `value`, such as the value an
    /// auto mode runs the control at.
    pub fn holding(mut self, control: C, value: i32) -> Self {
        self.held.push((control, value));
        self
    }

    /// The same device with a driver that gives no reading of any control.
    pub fn without_readings(mut self) -> Self {
        self.gives_readings = false;
        self
    }

    /// The same device with a driver that refuses each write of `control`.
    pub fn refusing(mut self, control: C) -> Self {
        self.refused = Some(control);
        self
    }

    /// The writes the device took, in their order: each control with the
    /// value asked of it.
    pub fn writes(&self) -> &[(C, i32)] {
        &self.writes
    }
}

impl<C: Copy + PartialEq> ControlDevice for FakeDevice<C> {
    type Control = C;

    fn write(&mut self, control: C, value: i32) -> Result<(), ControlFailure> {
        if self.refused == Some(control) {
            return Err(ControlFailure::rejected("the device refuses the write"));
        }
        self.writes.push((control, value));
        let rounded = (value + self.step / 2).div_euclid(self.step) * self.step;
        self.held.push((control, rounded));
        Ok(())
    }

    fn read(&self, control: C) -> Option<i32> {
        self.held
            .iter()
            .rfind(|(held, _)| *held == control)
            .filter(|_| self.gives_readings)
            .map(|(_, value)| *value)
    }
}
