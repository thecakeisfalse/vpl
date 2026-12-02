//! A-only caller adapter: one live Runtime.raw, no H retention or scoring.
//! Every ready step consumes one shared semantic grant. Transaction observer
//! calls and all A/API boundaries pay their additional fixed control tariffs.
use super::*;
use crate::engine::{
    acquisition as a,
    common::{self, Error, Fuel, MemoryStats, PodBuffer, PositionToken, Scope, SharedMemoryLedger},
    transaction as tx,
};
use std::mem::size_of;
pub const QUANTUM: u64 = 128;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pc {
    Allocate,
    Select,
    Ingest,
    ReleaseInput,
    Generate,
    Dormant,
    Raw,
    QueueAck,
    Finalize,
    Boundary,
    BoundaryAck,
    StopBegin,
    ExportWord,
    ShutdownActor,
    RetireActor,
    Report,
    ReportInput,
    ReportBuffer,
    Retired,
}
#[derive(Clone, Copy)]
struct InputLease {
    index: usize,
    meta: a::PositiveMeta,
    bytes: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct Partial {
    pub token: PositionToken,
    pub anchor: a::Frontier,
    pub materialized: usize,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct SourceStats {
    pub rounds: u128,
    pub granted: u128,
    pub used: u128,
    pub unused: u128,
    pub cleanup_granted: u128,
    pub cleanup_used: u128,
    pub cleanup_unused: u128,
    pub waits: u128,
    pub actor_polls: u128,
    pub notifications: u128,
    pub reads: u128,
    pub events: u128,
    pub ingested: u128,
    pub input_bytes_peak: usize,
    pub raw_calls: u128,
    pub cache_successes: u128,
    pub fresh_mq: usize,
    pub fresh_true: usize,
    pub withdrawals: usize,
    pub commit_events: u128,
    pub family_done: u128,
    pub local_stops: u128,
    pub unresolved: u128,
    pub exported_symbols: u128,
    pub cleanup_steps: u128,
    pub raw_us: u128,
    pub total_us: u128,
    pub cleanup_us: u128,
}
#[cfg(test)]
mod tests;
#[derive(Clone, Copy, Debug)]
pub struct Snapshot {
    pub stats: SourceStats,
    pub memory: MemoryStats,
    pub actor: a::Stats,
    pub transaction: tx::Stats,
    pub allowance: usize,
    pub processed_positives: usize,
    pub terminal: Option<&'static str>,
    pub unresolved: Option<tx::UnresolvedRecord>,
    pub partial: Option<Partial>,
    pub unresolved_token: Option<PositionToken>,
    pub stored_late_label: Option<bool>,
    pub actor_retired: bool,
    pub report_retired: bool,
    pub evidence_symbols: usize,
    pub cleanup_debt: bool,
}
pub struct AdaptiveSource {
    ledger: SharedMemoryLedger,
    actor: a::Acquisition,
    transaction: tx::Transaction,
    evidence: PodBuffer<usize>,
    word_cap: usize,
    caller_bytes: usize,
    pc: Pc,
    input: Option<InputLease>,
    input_queued: bool,
    stored_late_label: Option<bool>,
    observed: usize,
    token: Option<PositionToken>,
    allowance: usize,
    terminal: Option<&'static str>,
    stop_requested: bool,
    unresolved: Option<tx::UnresolvedRecord>,
    partial: Option<Partial>,
    export_at: usize,
    actor_retired: bool,
    shell: bool,
    stats: SourceStats,
}
fn bug(e: Error) -> String {
    format!("BUG:adaptive:{e:?}")
}
impl AdaptiveSource {
    pub(super) fn new(alphabet: usize, rt: &Shared<'_>) -> Result<Self> {
        Self::with_cap(alphabet, rt, common::BYTE_CAP)
    }
    fn with_cap(alphabet: usize, rt: &Shared<'_>, cap: usize) -> Result<Self> {
        let r = rt.borrow();
        let mut ledger = SharedMemoryLedger::new(cap).map_err(bug)?;
        ledger.record_control_call().map_err(bug)?;
        ledger.charge(size_of::<Self>()).map_err(bug)?;
        let scope = Scope {
            run: 1,
            alphabet,
            word_cap: r.limits.word,
        };
        let actor = match a::Acquisition::new(scope, 1, 1, &mut ledger) {
            Ok(x) => x,
            Err(e) => {
                ledger.release(size_of::<Self>()).map_err(bug)?;
                return Err(bug(e));
            }
        };
        Ok(Self {
            ledger,
            actor,
            transaction: tx::Transaction::new(tx::ComparisonMode::ActivePublication),
            evidence: PodBuffer::new(),
            word_cap: r.limits.word,
            caller_bytes: 0,
            pc: Pc::Allocate,
            input: None,
            input_queued: false,
            stored_late_label: None,
            observed: 0,
            token: None,
            allowance: r.limits.mq / 8,
            terminal: None,
            stop_requested: false,
            unresolved: None,
            partial: None,
            export_at: 0,
            actor_retired: false,
            shell: true,
            stats: SourceStats::default(),
        })
    }
    /// A notification only. It performs no payload scan, copy or cleanup.
    pub fn request_stop(&mut self, reason: &'static str) -> Result<()> {
        self.notify()?;
        if reason.len() > 128 {
            return Err("BUG:adaptive:stop_reason_length".into());
        }
        self.stop_requested = true;
        if self.terminal.is_none() {
            self.terminal = Some(reason);
        }
        Ok(())
    }
    fn notify(&mut self) -> Result<()> {
        self.stats.notifications += 1;
        self.ledger.record_control_call().map_err(bug)
    }
    fn tx_phase(&mut self) -> Result<tx::Phase> {
        self.stats.reads += 1;
        self.ledger.record_control_call().map_err(bug)?;
        Ok(self.transaction.phase())
    }
    /// Fixed read snapshots are caller-paid, including ACC-N1 Tx observations.
    pub fn snapshot(&mut self) -> Result<Snapshot> {
        self.stats.reads += 1;
        self.ledger.record_control_call().map_err(bug)?;
        let actor = self.actor.stats(&mut self.ledger).map_err(bug)?;
        self.ledger.record_control_call().map_err(bug)?;
        let transaction = self.transaction.stats();
        Ok(Snapshot {
            stats: self.stats,
            memory: self.ledger.stats(),
            actor,
            transaction,
            allowance: self.allowance,
            processed_positives: self.observed,
            terminal: self.terminal,
            unresolved: self.unresolved,
            partial: self.partial,
            unresolved_token: if self.stats.unresolved > 0 {
                self.token
            } else {
                None
            },
            stored_late_label: self.stored_late_label,
            actor_retired: self.actor_retired,
            report_retired: self.pc == Pc::Retired,
            evidence_symbols: self.evidence.len(),
            cleanup_debt: self.pc != Pc::Retired || self.caller_bytes > 0,
        })
    }
    pub fn unresolved_word(&mut self) -> Result<&[usize]> {
        self.stats.reads += 1;
        self.ledger.record_control_call().map_err(bug)?;
        Ok(self.evidence.as_slice())
    }
    pub(super) fn round(&mut self, rt: &Shared<'_>) -> Result<()> {
        self.quantum(rt)
    }
    pub(super) fn cleanup_quantum(&mut self, positives: &[(usize, Vec<usize>)]) -> Result<()> {
        self.continue_cleanup(positives, &mut Fuel::new(QUANTUM))
    }
    fn quantum(&mut self, rt: &Shared<'_>) -> Result<()> {
        self.ledger.record_control_call().map_err(bug)?;
        let begin = Instant::now();
        self.stats.rounds += 1;
        self.stats.granted += QUANTUM as u128;
        let mut grant = Fuel::new(QUANTUM);
        let before_fresh = self.stats.fresh_mq;
        let answer = (|| {
            for _ in 0..QUANTUM {
                if matches!(
                    self.pc,
                    Pc::Report | Pc::ReportInput | Pc::ReportBuffer | Pc::Retired
                ) {
                    break;
                }
                rt.borrow().check()?;
                let used = grant.used();
                let ready = self.step(rt, &mut grant)?;
                if !ready || grant.used() == used {
                    self.stats.waits += 1;
                    break;
                }
                if self.stats.fresh_mq > before_fresh {
                    break;
                }
            }
            Ok(())
        })();
        self.stats.used += grant.used() as u128;
        self.stats.unused += grant.remaining() as u128;
        self.stats.total_us += begin.elapsed().as_micros();
        answer
    }
    fn local_stop(&mut self, why: &'static str) -> Result<()> {
        self.stats.local_stops += 1;
        self.request_stop(why)?;
        self.pc = Pc::StopBegin;
        Ok(())
    }
    fn acquire(&mut self, rt: &Shared<'_>) -> Result<bool> {
        let r = rt.borrow();
        let Some((mq, w)) = r.positives.get(self.observed) else {
            return Ok(false);
        };
        let bytes = w
            .capacity()
            .checked_mul(size_of::<usize>())
            .and_then(|x| x.checked_add(size_of::<Vec<usize>>()))
            .ok_or("BUG:adaptive:input_bytes")?;
        if let Err(e) = self.ledger.charge(bytes) {
            if e == Error::Storage {
                self.local_stop("input_storage")?;
                return Ok(true);
            }
            return Err(bug(e));
        }
        let meta = a::PositiveMeta {
            seq: (self.observed as u64)
                .checked_add(1)
                .ok_or("BUG:adaptive:positive_seq")?,
            actual_mq: *mq as u64,
            word_id: self.observed as u64,
            lease_id: self.observed as u64 + 1,
            len: w.len(),
        };
        self.input = Some(InputLease {
            index: self.observed,
            meta,
            bytes,
        });
        self.input_queued = true;
        self.stats.input_bytes_peak = self.stats.input_bytes_peak.max(bytes);
        self.notify()?;
        self.actor
            .notify_positive(meta, &mut self.ledger)
            .map_err(bug)?;
        self.pc = Pc::Ingest;
        Ok(true)
    }
    fn actor_step(
        &mut self,
        positives: &[(usize, Vec<usize>)],
        fuel: &mut Fuel,
    ) -> Result<a::Poll> {
        let view = if let Some(lease) = self.input {
            let (mq, w) = positives
                .get(lease.index)
                .ok_or("BUG:adaptive:missing_input_lease")?;
            if *mq as u64 != lease.meta.actual_mq
                || w.len() != lease.meta.len
                || w.capacity()
                    .checked_mul(size_of::<usize>())
                    .and_then(|x| x.checked_add(size_of::<Vec<usize>>()))
                    != Some(lease.bytes)
            {
                return Err("BUG:adaptive:changed_input_lease".into());
            }
            Some(a::PositiveView {
                meta: lease.meta,
                word: w.as_slice(),
            })
        } else {
            None
        };
        self.stats.actor_polls += 1;
        let tx = &mut self.transaction;
        let partial = &mut self.partial;
        let stats = &mut self.stats;
        let result = self
            .actor
            .poll(fuel, &mut self.ledger, view, |event| {
                stats.events += 1;
                match event {
                    a::Event::CommitDone { token, .. } => {
                        tx.component_commit_done(token)?;
                        stats.commit_events += 1;
                    }
                    a::Event::PositionCancelled {
                        token,
                        frontier,
                        materialized,
                        ..
                    } => {
                        *partial = Some(Partial {
                            token,
                            anchor: frontier,
                            materialized,
                        });
                    }
                    // A-only: there are no downstream H/B leases. No borrowed event escapes.
                    _ => {}
                }
                Ok(())
            })
            .map_err(bug);
        self.input_queued = false;
        result
    }
    fn step(&mut self, rt: &Shared<'_>, fuel: &mut Fuel) -> Result<bool> {
        if fuel.remaining() == 0 {
            return Ok(false);
        }
        if self.stop_requested {
            return self.terminal_step(&rt.borrow().positives, fuel);
        }
        if matches!(
            self.pc,
            Pc::Ingest | Pc::Generate | Pc::Finalize | Pc::RetireActor | Pc::BoundaryAck
        ) {
            let boundary_ack = self.pc == Pc::BoundaryAck;
            let p = self.actor_step(&rt.borrow().positives, fuel)?;
            if boundary_ack {
                self.transaction.changes_done().map_err(bug)?;
                self.token = None;
                self.pc = Pc::Select;
                return Ok(true);
            }
            match p {
                a::Poll::InputDone(_) => {
                    self.observed = self
                        .observed
                        .checked_add(1)
                        .ok_or("BUG:adaptive:positive_index")?;
                    self.stats.ingested += 1;
                    self.pc = Pc::ReleaseInput;
                }
                a::Poll::Proposal(t) => {
                    self.token = Some(t);
                    self.pc = Pc::Raw;
                }
                a::Poll::FamilyDone => {
                    self.stats.family_done += 1;
                    self.pc = Pc::Dormant;
                }
                a::Poll::Boundary => self.pc = Pc::Boundary,
                a::Poll::LocalStorageStop => {
                    self.request_stop("actor_storage")?;
                    self.pc = Pc::RetireActor;
                    self.stats.local_stops += 1;
                }
                a::Poll::Retired => {
                    self.actor_retired = true;
                    self.pc = Pc::Report;
                }
                a::Poll::NeedInput(_) | a::Poll::NeedLabel(_) => {
                    return Err("BUG:adaptive:unexpected_external_wait".into());
                }
                _ => {}
            }
            return Ok(true);
        }
        if !fuel.take() {
            return Ok(false);
        }
        match self.pc {
            Pc::Allocate => match self
                .evidence
                .try_reserve_empty(rt.borrow().limits.word, &mut self.ledger)
            {
                Ok(()) => self.pc = Pc::Select,
                Err(Error::Storage | Error::Allocation | Error::Arithmetic) => {
                    self.local_stop("export_storage")?
                }
                Err(e) => return Err(bug(e)),
            },
            Pc::Select | Pc::Dormant => {
                if !self.acquire(rt)? {
                    if self.pc == Pc::Dormant {
                        return Ok(false);
                    }
                    self.pc = Pc::Generate;
                }
            }
            Pc::ReleaseInput => {
                let lease = self.input.take().ok_or("BUG:adaptive:input_release")?;
                self.ledger.release(lease.bytes).map_err(bug)?;
                self.pc = if self.tx_phase()? == tx::Phase::ApplyingChanges {
                    Pc::Boundary
                } else {
                    Pc::Select
                };
            }
            Pc::Raw => {
                let token = self.token.ok_or("BUG:adaptive:missing_token")?;
                let proposal = self.actor.current(token, &mut self.ledger).map_err(bug)?;
                let mut r = rt.borrow_mut();
                if r.active_branch.is_some() {
                    return Err("BUG:adaptive:active_core_branch".into());
                }
                let cached = r.raw.contains_key(proposal.word);
                if !cached && self.stats.fresh_mq >= self.allowance {
                    self.local_stop("source_fresh_allowance")?;
                    return Ok(true);
                }
                self.transaction
                    .begin(
                        tx::FrozenDispatch {
                            token,
                            word_lease: token.serial,
                            pre_h: None,
                            pre_prediction: None,
                        },
                        None,
                    )
                    .map_err(bug)?;
                let before = r.stats.mq;
                let withdrawn = r.stats.withdrawals;
                self.stats.raw_calls += 1;
                let begin = Instant::now();
                let answer = r.raw(proposal.word);
                self.stats.raw_us += begin.elapsed().as_micros();
                let actual = r.raw.get(proposal.word).copied();
                let fresh = r.stats.mq - before;
                self.stats.fresh_mq += fresh;
                self.stats.fresh_true += usize::from(actual == Some(true)) * fresh;
                self.stats.withdrawals += r.stats.withdrawals - withdrawn;
                if r.limits.hybrid_trace {
                    eprintln!(
                        "E\t{{\"event\":\"acquisition_raw\",\"token\":{},\"word\":{:?},\"cached\":{cached},\"mq_before\":{before},\"mq_after\":{},\"actual\":{},\"success\":{}}}",
                        token.serial,
                        proposal.word,
                        r.stats.mq,
                        actual.map(|v| v.to_string()).unwrap_or("null".into()),
                        answer.is_ok()
                    );
                }
                match answer {
                    Ok(v) => {
                        self.stats.cache_successes += u128::from(cached);
                        self.transaction
                            .raw_success(tx::LabelAuditReceipt {
                                token,
                                word_lease: token.serial,
                                actual: v,
                                audit_success: true,
                                from_cache: cached,
                                label_seq: r.stats.mq as u64,
                            })
                            .map_err(bug)?;
                        self.pc = Pc::QueueAck;
                    }
                    Err(e) => {
                        self.transaction.raw_error(1, actual).map_err(bug)?;
                        self.stats.unresolved += 1;
                        self.stored_late_label = actual;
                        self.request_stop("raw_error")?;
                        self.pc = Pc::StopBegin;
                        return Err(e);
                    }
                }
            }
            Pc::QueueAck => {
                let token = self.token.ok_or("BUG:adaptive:ack_token")?;
                self.notify()?;
                self.actor
                    .notify_commit(
                        a::AuditReceipt {
                            token,
                            audit_id: token.serial,
                        },
                        &mut self.ledger,
                    )
                    .map_err(bug)?;
                self.transaction.component_ack_queued(token).map_err(bug)?;
                self.pc = Pc::Finalize;
            }
            Pc::Boundary => {
                if self.stop_requested {
                    self.transaction.changes_done().map_err(bug)?;
                    self.pc = Pc::StopBegin;
                } else if !self.acquire(rt)? {
                    self.notify()?;
                    self.actor
                        .notify_boundary_complete(&mut self.ledger)
                        .map_err(bug)?;
                    self.pc = Pc::BoundaryAck;
                }
            }
            Pc::StopBegin | Pc::ExportWord | Pc::ShutdownActor => {
                return Err("BUG:adaptive:unrequested_terminal_state".into());
            }
            Pc::Report | Pc::ReportInput | Pc::ReportBuffer | Pc::Retired => return Ok(false),
            Pc::Ingest | Pc::Generate | Pc::Finalize | Pc::RetireActor | Pc::BoundaryAck => {
                unreachable!()
            }
        }
        Ok(true)
    }
    /// After all Runtime activity has stopped, caller may fund remaining export
    /// and actor cleanup WITHOUT any raw query or automatic error recovery.
    pub fn continue_cleanup(
        &mut self,
        positives: &[(usize, Vec<usize>)],
        fuel: &mut Fuel,
    ) -> Result<()> {
        let begin = Instant::now();
        self.ledger.record_control_call().map_err(bug)?;
        if !self.stop_requested {
            return Err("BUG:adaptive:cleanup_without_stop".into());
        }
        let offered = fuel.remaining();
        self.stats.cleanup_granted += offered as u128;
        let before = fuel.used();
        let answer = (|| {
            while fuel.remaining() > 0
                && !matches!(
                    self.pc,
                    Pc::Report | Pc::ReportInput | Pc::ReportBuffer | Pc::Retired
                )
            {
                let used = fuel.used();
                self.terminal_step(positives, fuel)?;
                if fuel.used() == used {
                    break;
                }
            }
            Ok(())
        })();
        let used = fuel.used() - before;
        self.stats.cleanup_used += used as u128;
        self.stats.cleanup_unused += (offered - used) as u128;
        self.stats.cleanup_steps += used as u128;
        self.stats.cleanup_us += begin.elapsed().as_micros();
        answer
    }
    fn terminal_step(
        &mut self,
        positives: &[(usize, Vec<usize>)],
        fuel: &mut Fuel,
    ) -> Result<bool> {
        if fuel.remaining() == 0 {
            return Ok(false);
        }
        // Resolve a queued input intent before shutdown; never enumerate/query it.
        if self.pc == Pc::Ingest && self.input_queued {
            self.actor_step(positives, fuel)?;
            self.pc = Pc::StopBegin;
            return Ok(true);
        }
        if matches!(self.pc, Pc::Finalize | Pc::BoundaryAck | Pc::RetireActor) {
            let old = self.pc;
            let p = self.actor_step(positives, fuel)?;
            if old == Pc::BoundaryAck {
                self.transaction.changes_done().map_err(bug)?;
                self.pc = Pc::StopBegin;
            } else {
                match p {
                    a::Poll::Boundary => self.pc = Pc::Boundary,
                    a::Poll::Retired => {
                        self.actor_retired = true;
                        self.pc = Pc::Report;
                    }
                    _ => {}
                }
            }
            return Ok(true);
        }
        if !fuel.take() {
            return Ok(false);
        }
        match self.pc {
            Pc::QueueAck => {
                let token = self.token.ok_or("BUG:adaptive:ack_token")?;
                self.notify()?;
                self.actor
                    .notify_commit(
                        a::AuditReceipt {
                            token,
                            audit_id: token.serial,
                        },
                        &mut self.ledger,
                    )
                    .map_err(bug)?;
                self.transaction.component_ack_queued(token).map_err(bug)?;
                self.pc = Pc::Finalize;
            }
            Pc::Boundary => {
                self.transaction.changes_done().map_err(bug)?;
                self.pc = Pc::StopBegin;
            }
            Pc::StopBegin => {
                if self.tx_phase()? == tx::Phase::Unresolved {
                    self.export_at = 0;
                    self.pc = Pc::ExportWord;
                } else {
                    self.pc = Pc::ShutdownActor;
                }
            }
            Pc::ExportWord => {
                let token = self.token.ok_or("BUG:adaptive:export_token")?;
                let view = self.actor.current(token, &mut self.ledger).map_err(bug)?;
                if self.export_at < view.word.len() {
                    self.evidence
                        .try_push(view.word[self.export_at], &mut self.ledger)
                        .map_err(bug)?;
                    self.export_at += 1;
                    self.stats.exported_symbols += 1;
                } else {
                    self.unresolved =
                        Some(self.transaction.terminal_unresolved_export().map_err(bug)?);
                    self.pc = Pc::ShutdownActor;
                }
            }
            Pc::ShutdownActor => {
                self.notify()?;
                self.actor.notify_shutdown(&mut self.ledger).map_err(bug)?;
                self.pc = Pc::RetireActor;
            }
            Pc::Report | Pc::ReportInput | Pc::ReportBuffer | Pc::Retired => return Ok(false),
            _ => self.pc = Pc::StopBegin,
        }
        Ok(true)
    }
    /// Read/serialize the charged evidence first. Explicit final header releases
    /// is separate from actor retirement; never silently call this from Drop.
    pub fn retire_report(&mut self, fuel: &mut Fuel) -> Result<bool> {
        let begin = Instant::now();
        self.ledger.record_control_call().map_err(bug)?;
        let offered = fuel.remaining();
        let before = fuel.used();
        self.stats.cleanup_granted += offered as u128;
        let answer = (|| {
            if self.pc == Pc::Retired {
                return Ok(true);
            }
            if !matches!(self.pc, Pc::Report | Pc::ReportInput | Pc::ReportBuffer) {
                return Ok(false);
            }
            if !fuel.take() {
                return Ok(false);
            }
            if self.pc == Pc::Report {
                if let Some(lease) = self.input.take() {
                    self.ledger.release(lease.bytes).map_err(bug)?;
                }
                self.pc = Pc::ReportInput;
            } else if self.pc == Pc::ReportInput {
                self.evidence.retire(&mut self.ledger).map_err(bug)?;
                self.pc = Pc::ReportBuffer;
            } else {
                if self.shell {
                    self.ledger.release(size_of::<Self>()).map_err(bug)?;
                    self.shell = false;
                }
                self.pc = Pc::Retired;
            }
            Ok(self.pc == Pc::Retired)
        })();
        let used = fuel.used() - before;
        self.stats.cleanup_used += used as u128;
        self.stats.cleanup_unused += (offered - used) as u128;
        self.stats.cleanup_steps += used as u128;
        self.stats.cleanup_us += begin.elapsed().as_micros();
        answer
    }
    /// One aggregate caller-output lease. Caller ensures simultaneously retained
    /// report strings, temporary strings and IO buffers fit this charged envelope.
    pub fn reserve_caller(&mut self, bytes: usize) -> Result<()> {
        self.ledger.record_control_call().map_err(bug)?;
        if self.caller_bytes != 0 || bytes == 0 {
            return Err("BUG:adaptive:caller_reservation".into());
        }
        self.ledger.charge(bytes).map_err(bug)?;
        self.caller_bytes = bytes;
        Ok(())
    }
    pub fn release_caller(&mut self, bytes: usize, fuel: &mut Fuel) -> Result<bool> {
        self.ledger.record_control_call().map_err(bug)?;
        if bytes != self.caller_bytes || bytes == 0 {
            return Err("BUG:adaptive:caller_release".into());
        }
        let offered = fuel.remaining();
        self.stats.cleanup_granted += offered as u128;
        if !fuel.take() {
            self.stats.cleanup_unused += offered as u128;
            return Ok(false);
        }
        self.ledger.release(bytes).map_err(bug)?;
        self.caller_bytes = 0;
        self.stats.cleanup_used += 1;
        self.stats.cleanup_unused += (offered - 1) as u128;
        self.stats.cleanup_steps += 1;
        Ok(true)
    }
    pub fn json_bound(&mut self) -> Result<usize> {
        self.ledger.record_control_call().map_err(bug)?;
        self.word_cap
            .checked_mul(32)
            .and_then(|x| x.checked_add(8192))
            .ok_or("BUG:adaptive:json_bound".into())
    }
    /// Caller-owned serialization is outside the private payload envelope and is
    /// timed/capped by the host. This does not claim that cleanup debt is paid.
    pub fn json(&mut self) -> Result<String> {
        use std::fmt::Write;
        self.ledger.record_control_call().map_err(bug)?;
        let bound = self.json_bound()?;
        if self.caller_bytes < bound.checked_add(1024).ok_or("BUG:adaptive:json_bound")? {
            return Err("BUG:adaptive:unfunded_json".into());
        }
        let phase = self.tx_phase()?;
        let s = self.snapshot()?;
        let mut out = String::with_capacity(bound);
        if out.capacity() > self.caller_bytes - 1024 {
            return Err("BUG:adaptive:json_capacity".into());
        }
        out.push_str("{\"method\":\"A_only_live\",\"query_only\":true,\"h_scores\":0");
        macro_rules! n {
            ($key:literal,$value:expr) => {
                write!(&mut out, ",\"{}\":{}", $key, $value).unwrap()
            };
        }
        n!("source_fresh_allowance", s.allowance);
        n!("fresh_mq", s.stats.fresh_mq);
        n!("fresh_true", s.stats.fresh_true);
        n!("raw_calls", s.stats.raw_calls);
        n!("cache_successes", s.stats.cache_successes);
        n!("withdrawals_nested", s.stats.withdrawals);
        n!("rounds", s.stats.rounds);
        n!("round_granted", s.stats.granted);
        n!("round_used", s.stats.used);
        n!("round_unused", s.stats.unused);
        n!("cleanup_grant_offered", s.stats.cleanup_granted);
        n!("cleanup_used", s.stats.cleanup_used);
        n!("cleanup_unused_offered", s.stats.cleanup_unused);
        n!("waits", s.stats.waits);
        n!("actor_polls", s.stats.actor_polls);
        n!("notifications", s.stats.notifications);
        n!("observer_calls", s.stats.reads);
        n!("events", s.stats.events);
        n!("processed_positives", s.processed_positives);
        n!("input_bytes_peak", s.stats.input_bytes_peak);
        n!("commit_events", s.stats.commit_events);
        n!("family_done", s.stats.family_done);
        n!("local_stops", s.stats.local_stops);
        n!("unresolved_count", s.stats.unresolved);
        n!("exported_symbols", s.stats.exported_symbols);
        n!("cleanup_steps", s.stats.cleanup_steps);
        n!("raw_us_nested", s.stats.raw_us);
        n!("round_us", s.stats.total_us);
        n!("cleanup_us", s.stats.cleanup_us);
        n!("actor_transitions_subset", s.actor.transitions);
        n!("actor_copies", s.actor.copies);
        n!("actor_comparisons", s.actor.comparisons);
        n!("actor_generated", s.actor.generated);
        n!("actor_committed", s.actor.committed);
        n!("actor_cleanup_steps_subset", s.actor.cleanup_steps);
        n!("ledger_control_calls", s.memory.control_calls);
        n!("ledger_control_work", s.memory.caller_control_work);
        n!("tx_mutator_control_calls", s.transaction.control_calls);
        n!("tx_mutator_control_work", s.transaction.control_work);
        n!("tx_completed", s.transaction.completed);
        n!("tx_faults", s.transaction.faults);
        n!("memory_cap", s.memory.cap);
        n!("memory_used", s.memory.used);
        n!("memory_peak", s.memory.peak);
        n!("accepted_reservation_bytes", s.memory.allocated_bytes);
        n!("buffer_reservations", s.memory.allocation_calls);
        n!("memory_refusals", s.memory.refusals);
        n!("actor_retired", s.actor_retired);
        n!("report_retired", s.report_retired);
        n!("cleanup_debt", s.cleanup_debt);
        n!("caller_reserved", self.caller_bytes);
        n!("evidence_symbols", s.evidence_symbols);
        write!(
            &mut out,
            ",\"state\":\"{:?}\",\"transaction_phase\":\"{phase:?}\",\"terminal\":",
            self.pc
        )
        .unwrap();
        if let Some(reason) = s.terminal {
            out.push('"');
            for c in reason.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    c if c < ' ' => write!(&mut out, "\\u{:04x}", c as u32).unwrap(),
                    c => out.push(c),
                }
            }
            out.push('"');
        } else {
            out.push_str("null");
        }
        write!(
            &mut out,
            ",\"stored_late_label\":{}",
            s.stored_late_label
                .map(|x| x.to_string())
                .unwrap_or_else(|| "null".into())
        )
        .unwrap();
        if let Some(token) = s.unresolved_token {
            write!(
                &mut out,
                ",\"unresolved_token\":[{},{},{},{}],\"unresolved_word\":",
                token.component, token.scope, token.epoch, token.serial
            )
            .unwrap();
            if s.report_retired {
                out.push_str("null");
            } else if self.unresolved.is_some() {
                write!(&mut out, "{:?}", self.evidence.as_slice()).unwrap();
            } else {
                let word = self.actor.current(token, &mut self.ledger).map_err(bug)?;
                write!(&mut out, "{:?}", word.word).unwrap();
            }
        } else {
            out.push_str(",\"unresolved_token\":null,\"unresolved_word\":null");
        }
        if let Some(p) = s.partial {
            write!(&mut out,",\"partial\":{{\"token\":[{},{},{},{}],\"anchor_id\":{},\"first_mq\":{},\"materialized\":{},\"committed\":{},\"map\":{{\"t\":{},\"i\":{},\"j\":{},\"x\":{},\"y\":{},\"done\":{}}}}}",p.token.component,p.token.scope,p.token.epoch,p.token.serial,p.anchor.anchor_id,p.anchor.first_mq,p.materialized,p.anchor.committed,p.anchor.cursor.t,p.anchor.cursor.i,p.anchor.cursor.j,p.anchor.cursor.x,p.anchor.cursor.y,p.anchor.cursor.done).unwrap();
        } else {
            out.push_str(",\"partial\":null");
        }
        out.push('}');
        if out.len() > bound || out.capacity() > self.caller_bytes - 1024 {
            return Err("BUG:adaptive:json_bound_exceeded".into());
        }
        Ok(out)
    }
}
