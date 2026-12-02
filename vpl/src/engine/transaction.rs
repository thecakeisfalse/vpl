//! Caller-side ordering guard. It never queries an oracle or changes a model.
//! Word leases and audit truth are authoritative caller preconditions.
use crate::engine::common::{CONTROL_TARIFF, Error, HKey, Id, PositionToken};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonMode {
    ActivePublication,
    FrozenDiagnostic,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Dispatching,
    CommitQueued,
    CommitFinalizing,
    ApplyingChanges,
    Unresolved,
    TerminalUnresolved,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrozenDispatch {
    pub token: PositionToken,
    pub word_lease: Id,
    pub pre_h: Option<HKey>,
    pub pre_prediction: Option<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelAuditReceipt {
    pub token: PositionToken,
    pub word_lease: Id,
    pub actual: bool,
    pub audit_success: bool,
    pub from_cache: bool,
    pub label_seq: Id,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnresolvedRecord {
    pub dispatch: FrozenDispatch,
    pub fault: Id,
    pub stored_label: Option<bool>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub control_calls: u64,
    pub control_work: u128,
    pub completed: u64,
    pub faults: u64,
}

pub struct Transaction {
    mode: ComparisonMode,
    phase: Phase,
    pinned: Option<FrozenDispatch>,
    receipt: Option<LabelAuditReceipt>,
    stored_label: Option<bool>,
    last_fault: Option<Id>,
    stats: Stats,
}
impl Transaction {
    pub fn new(mode: ComparisonMode) -> Self {
        Self {
            mode,
            phase: Phase::Idle,
            pinned: None,
            receipt: None,
            stored_label: None,
            last_fault: None,
            stats: Stats::default(),
        }
    }
    fn control(&mut self) -> Result<(), Error> {
        let calls = self
            .stats
            .control_calls
            .checked_add(1)
            .ok_or(Error::Arithmetic)?;
        let work = self
            .stats
            .control_work
            .checked_add(CONTROL_TARIFF as u128)
            .ok_or(Error::Arithmetic)?;
        self.stats.control_calls = calls;
        self.stats.control_work = work;
        Ok(())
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
    pub fn pinned(&self) -> Option<FrozenDispatch> {
        self.pinned
    }
    pub fn receipt(&self) -> Option<LabelAuditReceipt> {
        self.receipt
    }
    pub fn last_fault(&self) -> Option<Id> {
        self.last_fault
    }
    /// This remains evidence against the frozen H even after a late raw error.
    /// It does not imply dispatch success or a newly acquired distinct label.
    pub fn mismatch_against_frozen(&self) -> Option<bool> {
        let frozen = self.pinned?;
        Some(self.stored_label? != frozen.pre_prediction?)
    }
    /// Notifications are legal only without a dispatch, or after CommitDone.
    pub fn may_notify_changes(&self) -> bool {
        matches!(self.phase, Phase::Idle | Phase::ApplyingChanges)
    }
    pub fn may_dispatch(&self) -> bool {
        self.phase == Phase::Idle
    }
    pub fn begin(
        &mut self,
        dispatch: FrozenDispatch,
        current_h: Option<HKey>,
    ) -> Result<(), Error> {
        self.control()?;
        if self.phase != Phase::Idle {
            return Err(Error::Busy);
        }
        if dispatch.pre_h.is_some() != dispatch.pre_prediction.is_some() {
            return Err(Error::Input);
        }
        if self.mode == ComparisonMode::ActivePublication
            && dispatch.pre_h.is_some()
            && dispatch.pre_h != current_h
        {
            return Err(Error::Stale);
        }
        self.pinned = Some(dispatch);
        self.receipt = None;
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
        self.receipt = Some(receipt);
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
        self.receipt = None;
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
    /// Caller must separately authorize recovery and provide a successful audit.
    /// This does not clear STOP/clock/snapshot halts or authorize another query.
    pub fn resolve_cached_audit(&mut self, receipt: LabelAuditReceipt) -> Result<(), Error> {
        self.control()?;
        if self.phase != Phase::Unresolved {
            return Err(Error::Busy);
        }
        if !receipt.from_cache {
            return Err(Error::Input);
        }
        self.matching(receipt)?;
        self.receipt = Some(receipt);
        self.stored_label = Some(receipt.actual);
        self.phase = Phase::CommitQueued;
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
mod tests {
    use super::*;
    fn key(revision: Id) -> HKey {
        HKey {
            run: 1,
            slot: 2,
            revision,
            bytes_digest: [0; 32],
        }
    }
    fn token() -> PositionToken {
        PositionToken {
            component: 3,
            scope: 4,
            epoch: 5,
            serial: 6,
        }
    }
    fn frozen() -> FrozenDispatch {
        FrozenDispatch {
            token: token(),
            word_lease: 7,
            pre_h: Some(key(8)),
            pre_prediction: Some(false),
        }
    }
    fn receipt(actual: bool, cache: bool) -> LabelAuditReceipt {
        LabelAuditReceipt {
            token: token(),
            word_lease: 7,
            actual,
            audit_success: true,
            from_cache: cache,
            label_seq: 9,
        }
    }
    #[test]
    fn expected_withdrawal_cannot_invalidate_a_successful_old_token() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        t.begin(frozen(), Some(key(8))).unwrap();
        // Core now withdraws H, grows support and decides to replace a pool entry.
        assert!(!t.may_notify_changes());
        t.raw_success(receipt(true, false)).unwrap();
        assert_eq!(t.mismatch_against_frozen(), Some(true));
        assert!(!t.may_notify_changes());
        t.component_ack_queued(token()).unwrap();
        assert!(!t.may_notify_changes());
        t.component_commit_done(token()).unwrap();
        assert!(t.may_notify_changes());
        assert_eq!(t.stats().completed, 1);
        t.component_commit_done(token()).unwrap();
        assert_eq!(t.stats().completed, 1);
        t.changes_done().unwrap();
        assert!(t.may_dispatch());
    }
    #[test]
    fn already_stale_active_snapshot_is_rejected_before_dispatch() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        assert_eq!(t.begin(frozen(), None), Err(Error::Stale));
        assert!(t.may_dispatch());
        assert!(t.pinned().is_none());
    }
    #[test]
    fn frozen_diagnostic_does_not_claim_current_publication() {
        let mut t = Transaction::new(ComparisonMode::FrozenDiagnostic);
        t.begin(frozen(), None).unwrap();
        t.raw_success(receipt(true, true)).unwrap();
        assert_eq!(t.phase(), Phase::CommitQueued);
    }
    #[test]
    fn late_false_is_paid_evidence_not_absent_evidence_or_autocommit() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        t.begin(frozen(), Some(key(8))).unwrap();
        t.raw_error(10, Some(false)).unwrap();
        assert_eq!(t.stats().completed, 0);
        assert!(!t.may_notify_changes());
        assert_eq!(t.mismatch_against_frozen(), Some(false));
        assert_eq!(t.raw_success(receipt(false, true)), Err(Error::Busy));
        assert_eq!(
            t.resolve_cached_audit(receipt(true, true)),
            Err(Error::Invariant)
        );
        t.resolve_cached_audit(receipt(false, true)).unwrap();
        assert_eq!(t.last_fault(), Some(10));
        t.component_ack_queued(token()).unwrap();
        t.component_commit_done(token()).unwrap();
        assert_eq!(t.stats().completed, 1);
        assert_eq!(t.stats().faults, 1);
    }
    #[test]
    fn unresolved_export_retains_leases_and_prevents_new_dispatch() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        t.begin(frozen(), Some(key(8))).unwrap();
        t.raw_error(10, Some(true)).unwrap();
        let r = t.terminal_unresolved_export().unwrap();
        assert_eq!(r.stored_label, Some(true));
        assert_eq!(r.dispatch, frozen());
        assert_eq!(r.fault, 10);
        assert!(!t.may_dispatch());
        assert!(!t.may_notify_changes());
        assert_eq!(t.stats().completed, 0);
    }
    #[test]
    fn wrong_word_or_missing_audit_never_releases_the_barrier() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        t.begin(frozen(), Some(key(8))).unwrap();
        let mut wrong = receipt(true, false);
        wrong.word_lease += 1;
        assert_eq!(t.raw_success(wrong), Err(Error::Token));
        let mut unaudited = receipt(true, false);
        unaudited.audit_success = false;
        assert_eq!(t.raw_success(unaudited), Err(Error::Input));
        assert_eq!(t.phase(), Phase::Dispatching);
        assert_eq!(t.pinned(), Some(frozen()));
    }
    #[test]
    fn query_only_is_not_a_synthetic_false_hypothesis() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        let f = FrozenDispatch {
            pre_h: None,
            pre_prediction: None,
            ..frozen()
        };
        t.begin(f, None).unwrap();
        t.raw_success(receipt(true, false)).unwrap();
        assert_eq!(t.mismatch_against_frozen(), None);
        t.component_ack_queued(token()).unwrap();
        t.component_commit_done(token()).unwrap();
        assert_eq!(t.stats().completed, 1);
    }
    #[test]
    fn missing_late_label_is_distinct_from_known_false() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        t.begin(frozen(), Some(key(8))).unwrap();
        t.raw_error(11, None).unwrap();
        assert_eq!(t.mismatch_against_frozen(), None);
        assert_eq!(t.terminal_unresolved_export().unwrap().stored_label, None);
    }
    #[test]
    fn query_only_can_coexist_with_an_unretained_publication() {
        let mut t = Transaction::new(ComparisonMode::ActivePublication);
        let f = FrozenDispatch {
            pre_h: None,
            pre_prediction: None,
            ..frozen()
        };
        t.begin(f, Some(key(8))).unwrap();
        t.raw_success(receipt(true, false)).unwrap();
        assert_eq!(t.mismatch_against_frozen(), None);
        assert_eq!(t.phase(), Phase::CommitQueued);
    }
}
