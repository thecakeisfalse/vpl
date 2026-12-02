//! Identity, ordering and work grants for bounded acquisition transitions.

pub type Id = u64;
pub const CONTROL_TARIFF: u64 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub run: Id,
    pub alphabet: usize,
    pub word_cap: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PositionToken {
    pub component: Id,
    pub scope: Id,
    pub epoch: Id,
    pub serial: Id,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("acquisition arithmetic")]
    Arithmetic,
    #[error("acquisition storage")]
    Storage,
    #[error("acquisition allocation")]
    Allocation,
    #[error("acquisition capacity")]
    Capacity,
    #[error("acquisition range")]
    Range,
    #[error("acquisition elementsize")]
    ElementSize,
    #[error("acquisition busy")]
    Busy,
    #[error("acquisition scope")]
    Scope,
    #[error("acquisition symbol")]
    Symbol,
    #[error("acquisition token")]
    Token,
    #[error("acquisition input")]
    Input,
    #[error("acquisition invariant")]
    Invariant,
    #[error("acquisition sink")]
    Sink,
}

/// Charge a control transition atomically in its caller-owned accounting scope.
pub(crate) fn record_control(calls: &mut u64, work: &mut u128) -> Result<(), Error> {
    let next_calls = calls.checked_add(1).ok_or(Error::Arithmetic)?;
    let next_work = work
        .checked_add(CONTROL_TARIFF as u128)
        .ok_or(Error::Arithmetic)?;

    *calls = next_calls;
    *work = next_work;
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Fuel {
    remaining: u64,
    used: u64,
}

impl Fuel {
    pub fn new(amount: u64) -> Self {
        Self {
            remaining: amount,
            used: 0,
        }
    }

    /// One bounded scalar transition, including its constant PC/frame updates.
    pub fn take(&mut self) -> bool {
        if self.remaining == 0 {
            return false;
        }

        self.remaining -= 1;

        // used + remaining is the original u64 grant; this cannot overflow.
        self.used += 1;
        true
    }

    pub fn remaining(&self) -> u64 {
        self.remaining
    }

    pub fn used(&self) -> u64 {
        self.used
    }
}

#[cfg(test)]
#[path = "acq_protocol_test.rs"]
mod tests;
