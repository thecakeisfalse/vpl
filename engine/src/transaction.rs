//! Caller-side ordering guard. It never queries an oracle or changes a model.
//! Word leases and audit truth are authoritative caller preconditions.

use crate::acq_protocol::{Error, Id, PositionToken, record_control};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Phase {
    Idle,
    Dispatching,
    CommitQueued,
    CommitFinalizing,
    ApplyingChanges,
    Unresolved,
    TerminalUnresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct FrozenDispatch {
    pub token: PositionToken,
    pub word_lease: Id,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelAuditReceipt {
    pub token: PositionToken,
    pub word_lease: Id,
    pub actual: bool,
    pub audit_success: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct UnresolvedRecord {
    pub dispatch: FrozenDispatch,
    pub fault: Id,
    pub stored_label: Option<bool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Stats {
    pub control_calls: u64,
    pub control_work: u128,
    pub completed: u64,
    pub faults: u64,
}

pub struct Transaction {
    phase: Phase,
    pinned: Option<FrozenDispatch>,
    stored_label: Option<bool>,
    last_fault: Option<Id>,
    stats: Stats,
}

impl Transaction {
    pub fn new() -> Self {
        Self {
            phase: Phase::Idle,
            pinned: None,
            stored_label: None,
            last_fault: None,
            stats: Stats::default(),
        }
    }

    fn control(&mut self) -> Result<(), Error> {
        record_control(&mut self.stats.control_calls, &mut self.stats.control_work)
    }

    fn matching(&self, receipt: LabelAuditReceipt) -> Result<(), Error> {
        let pinned = self.pinned.ok_or(Error::Token)?;

        if pinned.token != receipt.token || pinned.word_lease != receipt.word_lease {
            return Err(Error::Token);
        }

        if !receipt.audit_success {
            return Err(Error::Input);
        }

        if self
            .stored_label
            .is_some_and(|label| label != receipt.actual)
        {
            return Err(Error::Invariant);
        }

        Ok(())
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn begin(&mut self, dispatch: FrozenDispatch) -> Result<(), Error> {
        self.control()?;

        if self.phase != Phase::Idle {
            return Err(Error::Busy);
        }

        self.pinned = Some(dispatch);
        self.stored_label = None;
        self.phase = Phase::Dispatching;
        Ok(())
    }

    /// No post-query H argument: expected withdrawal cannot reject this token.
    pub fn raw_success(&mut self, receipt: LabelAuditReceipt) -> Result<(), Error> {
        self.control()?;

        if self.phase != Phase::Dispatching {
            return Err(Error::Busy);
        }

        self.matching(receipt)?;
        self.stored_label = Some(receipt.actual);
        self.phase = Phase::CommitQueued;
        Ok(())
    }

    pub fn component_ack_queued(&mut self, token: PositionToken) -> Result<(), Error> {
        self.control()?;

        if self.pinned.map(|p| p.token) != Some(token) {
            return Err(Error::Token);
        }

        if self.phase == Phase::CommitFinalizing {
            return Ok(());
        }

        if self.phase != Phase::CommitQueued {
            return Err(Error::Busy);
        }

        self.phase = Phase::CommitFinalizing;
        Ok(())
    }

    /// Called only after the source's separately funded finalizer reports Done.
    pub fn component_commit_done(&mut self, token: PositionToken) -> Result<(), Error> {
        self.control()?;

        if self.pinned.map(|p| p.token) != Some(token) {
            return Err(Error::Token);
        }

        if self.phase == Phase::ApplyingChanges {
            return Ok(());
        }

        if self.phase != Phase::CommitFinalizing {
            return Err(Error::Busy);
        }

        let completed = self
            .stats
            .completed
            .checked_add(1)
            .ok_or(Error::Arithmetic)?;

        self.stats.completed = completed;
        self.phase = Phase::ApplyingChanges;
        Ok(())
    }

    pub fn changes_done(&mut self) -> Result<(), Error> {
        self.control()?;

        if self.phase != Phase::ApplyingChanges {
            return Err(Error::Busy);
        }

        self.pinned = None;
        self.stored_label = None;
        self.phase = Phase::Idle;
        Ok(())
    }

    pub fn raw_error(&mut self, fault: Id, stored_label: Option<bool>) -> Result<(), Error> {
        self.control()?;

        if self.phase != Phase::Dispatching {
            return Err(Error::Busy);
        }

        let faults = self.stats.faults.checked_add(1).ok_or(Error::Arithmetic)?;

        self.stats.faults = faults;
        self.last_fault = Some(fault);
        self.stored_label = stored_label;
        self.phase = Phase::Unresolved;
        Ok(())
    }

    pub fn terminal_unresolved_export(&mut self) -> Result<UnresolvedRecord, Error> {
        self.control()?;

        if self.phase != Phase::Unresolved {
            return Err(Error::Busy);
        }

        let record = UnresolvedRecord {
            dispatch: self.pinned.ok_or(Error::Invariant)?,
            fault: self.last_fault.ok_or(Error::Invariant)?,
            stored_label: self.stored_label,
        };

        self.phase = Phase::TerminalUnresolved;
        Ok(record)
    }
}

#[cfg(test)]
#[path = "transaction_test.rs"]
mod tests;
