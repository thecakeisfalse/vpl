//! Chronological bounded pattern retention and simultaneous two-type maps.
//! Every poll executes at most one funded, bounded control/payload transition.
//! No oracle, H, target syntax or mutable cache is available here.
use crate::engine::common::{Error, Fuel, Id, PodBuffer, PositionToken, Scope, SharedMemoryLedger};
use std::mem::size_of;
pub const BANK: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositiveMeta {
    pub seq: Id,
    pub actual_mq: u64,
    pub word_id: Id,
    pub lease_id: Id,
    pub len: usize,
}
#[derive(Clone, Copy)]
pub struct PositiveView<'a> {
    pub meta: PositiveMeta,
    pub word: &'a [usize],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditReceipt {
    pub token: PositionToken,
    pub audit_id: Id,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapCursor {
    pub t: u8,
    pub i: usize,
    pub j: usize,
    pub x: usize,
    pub y: usize,
    pub done: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    Admitted,
    Duplicate,
    Rejected,
    LengthTruncated,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Evicted,
    Cancelled,
    Shutdown,
    Storage,
}
#[derive(Clone, Copy, Debug)]
pub struct Frontier {
    pub anchor_id: Id,
    pub first_mq: u64,
    pub cursor: MapCursor,
    pub committed: u128,
}
#[derive(Clone, Copy)]
pub struct AnchorView<'a> {
    pub id: Id,
    pub first_mq: u64,
    pub word_id: Id,
    pub word: &'a [usize],
    pub pattern: &'a [usize],
    pub types: &'a [usize],
}
pub struct WordView<'a> {
    pub token: PositionToken,
    pub anchor_id: Id,
    pub cursor: MapCursor,
    pub word: &'a [usize],
}
pub enum Event<'a> {
    InputDone {
        input: PositiveMeta,
        disposition: Disposition,
        anchor_id: Option<Id>,
    },
    AnchorRetiring {
        reason: Reason,
        frontier: Frontier,
        word: &'a [usize],
    },
    PositionCancelled {
        reason: Reason,
        token: PositionToken,
        frontier: Frontier,
        word: &'a [usize],
        materialized: usize,
    },
    CommitDone {
        token: PositionToken,
        audit_id: Id,
    },
    InputCancelled {
        input: PositiveMeta,
        copied: usize,
        reason: Reason,
    },
    StorageStop,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Poll {
    Progress,
    NeedInput(Id),
    NeedLabel(PositionToken),
    Proposal(PositionToken),
    InputDone(Id),
    CommitDone(PositionToken),
    Boundary,
    FamilyDone,
    Cancelled,
    LocalStorageStop,
    Retiring,
    Retired,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub transitions: u128,
    pub ingested: u128,
    pub copies: u128,
    pub comparisons: u128,
    pub admitted: u128,
    pub duplicates: u128,
    pub rejected: u128,
    pub replacements: u128,
    pub generated: u128,
    pub committed: u128,
    pub events: u128,
    pub sink_failures: u128,
    pub zero_fuel_calls: u128,
    pub cleanup_steps: u128,
}

struct Anchor {
    active: bool,
    cancelled: bool,
    meta: PositiveMeta,
    word: PodBuffer<usize>,
    pattern: PodBuffer<usize>,
    types: PodBuffer<usize>,
    cursor: MapCursor,
    committed: u128,
}
impl Anchor {
    fn empty() -> Self {
        Self {
            active: false,
            cancelled: false,
            meta: PositiveMeta {
                seq: 0,
                actual_mq: 0,
                word_id: 0,
                lease_id: 0,
                len: 0,
            },
            word: PodBuffer::new(),
            pattern: PodBuffer::new(),
            types: PodBuffer::new(),
            cursor: MapCursor::default(),
            committed: 0,
        }
    }
    fn frontier(&self) -> Frontier {
        Frontier {
            anchor_id: self.meta.seq,
            first_mq: self.meta.actual_mq,
            cursor: self.cursor,
            committed: self.committed,
        }
    }
}
#[derive(Clone, Copy)]
enum Intent {
    Positive(PositiveMeta),
    Boundary,
    Cancel(PositionToken),
    Shutdown,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pc {
    Ready,
    InputAlloc(u8),
    Read,
    FindType,
    AddType,
    Pattern,
    CopyWord,
    Compare,
    ComparePattern,
    Worst,
    EvictEvent,
    EvictBuffer(u8),
    Adopt(u8),
    Discard(u8),
    InputEvent,
    Pick,
    WordPrepare,
    WordCopy,
    NeedLabel,
    CommitPrepare,
    CommitAdvance,
    CommitEvent,
    WordRelease,
    Boundary,
    CancelEvent,
    CancelRelease,
    StorageEvent,
    CleanupAnchor,
    CleanupEvent,
    CleanupBuffer(u8),
    CleanupInputEvent,
    CleanupTemp(u8),
    Retired,
}
#[derive(Clone, Copy)]
struct Pending {
    token: PositionToken,
    slot: usize,
    cursor: MapCursor,
    offset: usize,
}

pub struct Acquisition {
    scope: Scope,
    component: Id,
    scope_id: Id,
    ledger_id: Id,
    shell: bool,
    pc: Pc,
    intent: Option<Intent>,
    ack: Option<AuditReceipt>,
    anchors: [Anchor; BANK],
    temp: Anchor,
    input: Option<PositiveMeta>,
    last_seq: Option<Id>,
    last_mq: Option<u64>,
    after_input_boundary: bool,
    barrier: bool,
    disposition: Disposition,
    selected: usize,
    scan: usize,
    offset: usize,
    symbol: usize,
    lookup: usize,
    pattern_type: usize,
    worst: Option<usize>,
    rr: usize,
    serial: Id,
    pending: Option<Pending>,
    next_cursor: MapCursor,
    next_anchor_credit: u128,
    next_total_credit: u128,
    word: PodBuffer<usize>,
    reason: Reason,
    cleanup: usize,
    stopped: bool,
    stats: Stats,
}
impl Acquisition {
    pub fn new(
        scope: Scope,
        component: Id,
        scope_id: Id,
        m: &mut SharedMemoryLedger,
    ) -> Result<Self, Error> {
        m.record_control_call()?;
        m.charge(size_of::<Self>())?;
        Ok(Self {
            scope,
            component,
            scope_id,
            ledger_id: m.ledger_id(),
            shell: true,
            pc: Pc::Ready,
            intent: None,
            ack: None,
            anchors: std::array::from_fn(|_| Anchor::empty()),
            temp: Anchor::empty(),
            input: None,
            last_seq: None,
            last_mq: None,
            after_input_boundary: false,
            barrier: false,
            disposition: Disposition::Rejected,
            selected: 0,
            scan: 0,
            offset: 0,
            symbol: 0,
            lookup: 0,
            pattern_type: 0,
            worst: None,
            rr: 0,
            serial: 0,
            pending: None,
            next_cursor: MapCursor::default(),
            next_anchor_credit: 0,
            next_total_credit: 0,
            word: PodBuffer::new(),
            reason: Reason::Shutdown,
            cleanup: 0,
            stopped: false,
            stats: Stats::default(),
        })
    }
    fn control(&self, m: &mut SharedMemoryLedger) -> Result<(), Error> {
        if m.ledger_id() != self.ledger_id {
            return Err(Error::Scope);
        }
        m.record_control_call()
    }
    pub fn stats(&self, m: &mut SharedMemoryLedger) -> Result<Stats, Error> {
        self.control(m)?;
        Ok(self.stats)
    }
    pub fn status(&self, m: &mut SharedMemoryLedger) -> Result<Poll, Error> {
        self.control(m)?;
        Ok(self.read_status())
    }
    pub fn notify_positive(
        &mut self,
        p: PositiveMeta,
        m: &mut SharedMemoryLedger,
    ) -> Result<(), Error> {
        self.control(m)?;
        if self.stopped || self.intent.is_some() || !matches!(self.pc, Pc::Ready | Pc::Boundary) {
            return Err(Error::Busy);
        }
        if self.last_seq.is_some_and(|v| p.seq <= v)
            || self.last_mq.is_some_and(|v| p.actual_mq <= v)
        {
            return Err(Error::Input);
        }
        self.intent = Some(Intent::Positive(p));
        Ok(())
    }
    pub fn notify_commit(
        &mut self,
        r: AuditReceipt,
        m: &mut SharedMemoryLedger,
    ) -> Result<(), Error> {
        self.control(m)?;
        let p = self.pending.ok_or(Error::Token)?;
        if p.token != r.token {
            return Err(Error::Token);
        }
        if let Some(old) = self.ack {
            return if old == r { Ok(()) } else { Err(Error::Token) };
        }
        if self.pc != Pc::NeedLabel {
            return Err(Error::Busy);
        }
        self.ack = Some(r);
        Ok(())
    }
    pub fn notify_boundary_complete(&mut self, m: &mut SharedMemoryLedger) -> Result<(), Error> {
        self.control(m)?;
        if self.pc != Pc::Boundary || self.intent.is_some() {
            return Err(Error::Busy);
        }
        self.intent = Some(Intent::Boundary);
        Ok(())
    }
    pub fn notify_cancel(
        &mut self,
        t: PositionToken,
        m: &mut SharedMemoryLedger,
    ) -> Result<(), Error> {
        self.control(m)?;
        if self.ack.is_some() || self.intent.is_some() {
            return Err(Error::Busy);
        }
        if self.pending.is_none_or(|p| p.token != t) {
            return Err(Error::Token);
        }
        self.intent = Some(Intent::Cancel(t));
        Ok(())
    }
    /// Explicit terminal export/cancellation, including an unresolved late error.
    /// This never manufactures a successful audit receipt or resumes a position.
    pub fn notify_shutdown(&mut self, m: &mut SharedMemoryLedger) -> Result<(), Error> {
        self.control(m)?;
        if self.pc == Pc::Retired {
            return Ok(());
        }
        if self.ack.is_some() || self.intent.is_some() {
            return Err(Error::Busy);
        }
        self.intent = Some(Intent::Shutdown);
        Ok(())
    }
    pub fn anchor(
        &self,
        id: Id,
        m: &mut SharedMemoryLedger,
    ) -> Result<Option<AnchorView<'_>>, Error> {
        self.control(m)?;
        // BANK is the compile-time constant8, independent of input size.
        Ok(self
            .anchors
            .iter()
            .find(|a| a.active && a.meta.seq == id)
            .map(|a| AnchorView {
                id: a.meta.seq,
                first_mq: a.meta.actual_mq,
                word_id: a.meta.word_id,
                word: a.word.as_slice(),
                pattern: a.pattern.as_slice(),
                types: a.types.as_slice(),
            }))
    }
    pub fn bank_ids(&self, m: &mut SharedMemoryLedger) -> Result<[Option<Id>; BANK], Error> {
        self.control(m)?;
        Ok(std::array::from_fn(|i| {
            self.anchors[i].active.then_some(self.anchors[i].meta.seq)
        }))
    }
    pub fn current(
        &self,
        t: PositionToken,
        m: &mut SharedMemoryLedger,
    ) -> Result<WordView<'_>, Error> {
        self.control(m)?;
        let p = self.pending.ok_or(Error::Token)?;
        if p.token != t
            || !matches!(
                self.pc,
                Pc::NeedLabel
                    | Pc::CommitPrepare
                    | Pc::CommitAdvance
                    | Pc::CommitEvent
                    | Pc::WordRelease
            )
        {
            return Err(Error::Token);
        }
        Ok(WordView {
            token: t,
            anchor_id: self.anchors[p.slot].meta.seq,
            cursor: p.cursor,
            word: self.word.as_slice(),
        })
    }
    fn read_status(&self) -> Poll {
        match self.pc {
            Pc::Retired => Poll::Retired,
            Pc::NeedLabel => Poll::NeedLabel(self.pending.unwrap().token),
            Pc::Boundary => Poll::Boundary,
            Pc::StorageEvent => Poll::LocalStorageStop,
            Pc::CleanupAnchor
            | Pc::CleanupEvent
            | Pc::CleanupBuffer(_)
            | Pc::CleanupInputEvent
            | Pc::CleanupTemp(_) => Poll::Retiring,
            _ => Poll::Progress,
        }
    }
    pub fn poll<F>(
        &mut self,
        fuel: &mut Fuel,
        m: &mut SharedMemoryLedger,
        input: Option<PositiveView<'_>>,
        mut sink: F,
    ) -> Result<Poll, Error>
    where
        F: for<'a> FnMut(Event<'a>) -> Result<(), Error>,
    {
        self.control(m)?;
        if fuel.remaining() == 0 {
            self.stats.zero_fuel_calls = self
                .stats
                .zero_fuel_calls
                .checked_add(1)
                .ok_or(Error::Arithmetic)?;
            return Ok(self.read_status());
        }
        if self.pc == Pc::Retired {
            return Ok(Poll::Retired);
        }
        if self.pc == Pc::NeedLabel && self.ack.is_none() && self.intent.is_none() {
            return Ok(self.read_status());
        }
        if self.pc == Pc::Boundary && self.intent.is_none() {
            return Ok(Poll::Boundary);
        }
        if matches!(self.pc, Pc::Read) && self.offset < self.temp.meta.len && input.is_none() {
            return Ok(Poll::NeedInput(self.temp.meta.lease_id));
        }
        fuel.take();
        self.stats.transitions = self
            .stats
            .transitions
            .checked_add(1)
            .ok_or(Error::Arithmetic)?;
        let result = self.step(m, input, &mut sink);
        match result {
            Err(Error::Storage | Error::Allocation) => {
                self.stopped = true;
                self.reason = Reason::Storage;
                self.pc = Pc::StorageEvent;
                Ok(Poll::LocalStorageStop)
            }
            other => other,
        }
    }
    fn emit<F>(
        &mut self,
        sink: &mut F,
        event: Event<'_>,
        m: &mut SharedMemoryLedger,
    ) -> Result<(), Error>
    where
        F: for<'a> FnMut(Event<'a>) -> Result<(), Error>,
    {
        m.record_control_call()?;
        // No state/credit is published on an unsuccessful sink acknowledgement.
        if sink(event).is_err() {
            self.stats.sink_failures = self
                .stats
                .sink_failures
                .checked_add(1)
                .ok_or(Error::Arithmetic)?;
            return Err(Error::Sink);
        }
        self.stats.events = self.stats.events.checked_add(1).ok_or(Error::Arithmetic)?;
        Ok(())
    }
    fn step<F>(
        &mut self,
        m: &mut SharedMemoryLedger,
        input: Option<PositiveView<'_>>,
        sink: &mut F,
    ) -> Result<Poll, Error>
    where
        F: for<'a> FnMut(Event<'a>) -> Result<(), Error>,
    {
        // Only fixed-size intent is handled here; payload work starts next poll.
        if let Some(intent) = self.intent.take() {
            match intent {
                Intent::Positive(p) => {
                    self.after_input_boundary = self.barrier;
                    self.input = Some(p);
                    self.temp.meta = p;
                    self.offset = 0;
                    if p.len > self.scope.word_cap {
                        self.disposition = Disposition::LengthTruncated;
                        self.pc = Pc::InputEvent;
                    } else {
                        self.pc = Pc::InputAlloc(0);
                    }
                    return Ok(Poll::Progress);
                }
                Intent::Boundary => {
                    self.barrier = false;
                    self.pc = Pc::Ready;
                    return Ok(Poll::Progress);
                }
                Intent::Cancel(t) => {
                    if self.pending.is_none_or(|p| p.token != t) {
                        return Err(Error::Token);
                    }
                    self.reason = Reason::Cancelled;
                    self.pc = Pc::CancelEvent;
                    return Ok(Poll::Progress);
                }
                Intent::Shutdown => {
                    self.stopped = true;
                    self.reason = Reason::Shutdown;
                    self.pc = if self.pending.is_some() {
                        Pc::CancelEvent
                    } else {
                        self.cleanup = 0;
                        Pc::CleanupAnchor
                    };
                    return Ok(Poll::Retiring);
                }
            }
        }
        match self.pc {
            Pc::Ready => {
                self.scan = 0;
                self.pc = Pc::Pick;
            }
            Pc::InputAlloc(which) => {
                match which {
                    0 => self.temp.word.try_reserve_empty(self.temp.meta.len, m)?,
                    1 => self.temp.pattern.try_reserve_empty(self.temp.meta.len, m)?,
                    2 => self
                        .temp
                        .types
                        .try_reserve_empty(self.temp.meta.len.min(self.scope.alphabet), m)?,
                    _ => return Err(Error::Invariant),
                }
                self.pc = if which == 2 {
                    Pc::Read
                } else {
                    Pc::InputAlloc(which + 1)
                };
            }
            Pc::Read => {
                if self.offset == self.temp.meta.len {
                    self.scan = 0;
                    self.pc = Pc::Compare;
                } else {
                    let v = input.ok_or(Error::Input)?;
                    if v.meta != self.temp.meta || v.word.len() != v.meta.len {
                        return Err(Error::Input);
                    }
                    let x = v.word[self.offset];
                    if x >= self.scope.alphabet {
                        return Err(Error::Symbol);
                    }
                    self.symbol = x;
                    self.lookup = 0;
                    self.pc = Pc::FindType;
                }
            }
            Pc::FindType => {
                if self.lookup == self.temp.types.len() {
                    self.pc = Pc::AddType;
                } else {
                    self.stats.comparisons += 1;
                    if self.temp.types.read(self.lookup)? == self.symbol {
                        self.pattern_type = self.lookup;
                        self.pc = Pc::Pattern;
                    } else {
                        self.lookup += 1;
                    }
                }
            }
            Pc::AddType => {
                self.pattern_type = self.temp.types.len();
                self.temp.types.try_push(self.symbol, m)?;
                self.pc = Pc::Pattern;
            }
            Pc::Pattern => {
                self.temp.pattern.try_push(self.pattern_type, m)?;
                self.pc = Pc::CopyWord;
            }
            Pc::CopyWord => {
                self.temp.word.try_push(self.symbol, m)?;
                self.stats.copies += 1;
                self.offset += 1;
                self.pc = Pc::Read;
            }
            Pc::Compare => {
                if self.scan == BANK {
                    self.scan = 0;
                    self.worst = None;
                    self.pc = Pc::Worst;
                } else if !self.anchors[self.scan].active
                    || self.anchors[self.scan].word.len() != self.temp.word.len()
                {
                    self.scan += 1;
                } else {
                    self.offset = 0;
                    self.pc = Pc::ComparePattern;
                }
            }
            Pc::ComparePattern => {
                if self.offset == self.temp.pattern.len() {
                    self.disposition = Disposition::Duplicate;
                    self.pc = Pc::Discard(0);
                } else {
                    self.stats.comparisons += 1;
                    if self.temp.pattern.read(self.offset)?
                        != self.anchors[self.scan].pattern.read(self.offset)?
                    {
                        self.scan += 1;
                        self.pc = Pc::Compare;
                    } else {
                        self.offset += 1;
                    }
                }
            }
            Pc::Worst => {
                if self.scan < BANK {
                    if !self.anchors[self.scan].active {
                        self.selected = self.scan;
                        self.disposition = Disposition::Admitted;
                        self.pc = Pc::Adopt(0);
                    } else {
                        if self.worst.is_none_or(|j| {
                            (
                                self.anchors[self.scan].meta.len,
                                self.anchors[self.scan].meta.actual_mq,
                            ) > (self.anchors[j].meta.len, self.anchors[j].meta.actual_mq)
                        }) {
                            self.worst = Some(self.scan);
                        }
                        self.scan += 1;
                    }
                } else {
                    let j = self.worst.ok_or(Error::Invariant)?;
                    if (self.temp.meta.len, self.temp.meta.actual_mq)
                        < (self.anchors[j].meta.len, self.anchors[j].meta.actual_mq)
                    {
                        self.selected = j;
                        self.disposition = Disposition::Admitted;
                        self.pc = Pc::EvictEvent;
                    } else {
                        self.disposition = Disposition::Rejected;
                        self.pc = Pc::Discard(0);
                    }
                }
            }
            Pc::EvictEvent => {
                let a = &self.anchors[self.selected];
                let event = Event::AnchorRetiring {
                    reason: Reason::Evicted,
                    frontier: a.frontier(),
                    word: a.word.as_slice(),
                };
                m.record_control_call()?;
                if sink(event).is_err() {
                    self.stats.sink_failures += 1;
                    return Err(Error::Sink);
                }
                self.stats.events += 1;
                // Sink success certifies downstream read leases were released.
                self.pc = Pc::EvictBuffer(0);
            }
            Pc::EvictBuffer(which) => {
                let a = &mut self.anchors[self.selected];
                match which {
                    0 => a.word.retire(m)?,
                    1 => a.pattern.retire(m)?,
                    2 => a.types.retire(m)?,
                    _ => return Err(Error::Invariant),
                }
                self.stats.cleanup_steps += 1;
                if which == 2 {
                    a.active = false;
                    self.stats.replacements += 1;
                    self.pc = Pc::Adopt(0);
                } else {
                    self.pc = Pc::EvictBuffer(which + 1);
                }
            }
            Pc::Adopt(which) => {
                let a = &mut self.anchors[self.selected];
                match which {
                    0 => std::mem::swap(&mut a.word, &mut self.temp.word),
                    1 => std::mem::swap(&mut a.pattern, &mut self.temp.pattern),
                    2 => std::mem::swap(&mut a.types, &mut self.temp.types),
                    _ => return Err(Error::Invariant),
                }
                if which == 2 {
                    a.meta = self.temp.meta;
                    a.cursor = MapCursor::default();
                    a.cancelled = false;
                    a.committed = 0;
                    self.pc = Pc::InputEvent;
                } else {
                    self.pc = Pc::Adopt(which + 1);
                }
            }
            Pc::Discard(which) => {
                match which {
                    0 => self.temp.word.retire(m)?,
                    1 => self.temp.pattern.retire(m)?,
                    2 => self.temp.types.retire(m)?,
                    _ => return Err(Error::Invariant),
                }
                self.stats.cleanup_steps += 1;
                self.pc = if which == 2 {
                    Pc::InputEvent
                } else {
                    Pc::Discard(which + 1)
                };
            }
            Pc::InputEvent => {
                let p = self.input.ok_or(Error::Invariant)?;
                let anchor_id = (self.disposition == Disposition::Admitted).then_some(p.seq);
                self.emit(
                    sink,
                    Event::InputDone {
                        input: p,
                        disposition: self.disposition,
                        anchor_id,
                    },
                    m,
                )?;
                if self.disposition == Disposition::Admitted {
                    self.anchors[self.selected].active = true;
                    self.stats.admitted += 1;
                }
                if self.disposition == Disposition::Duplicate {
                    self.stats.duplicates += 1;
                }
                if self.disposition == Disposition::Rejected {
                    self.stats.rejected += 1;
                }
                self.last_seq = Some(p.seq);
                self.last_mq = Some(p.actual_mq);
                self.stats.ingested += 1;
                self.input = None;
                self.pc = if self.after_input_boundary {
                    Pc::Boundary
                } else {
                    Pc::Ready
                };
                return Ok(Poll::InputDone(p.seq));
            }
            Pc::Pick => {
                if self.scan == BANK {
                    self.pc = Pc::Ready;
                    return Ok(if self.anchors.iter().any(|a| a.active && a.cancelled) {
                        Poll::Cancelled
                    } else {
                        Poll::FamilyDone
                    });
                }
                let j = (self.rr + self.scan) % BANK;
                self.scan += 1;
                if self.anchors[j].active && !self.anchors[j].cursor.done {
                    self.serial = self.serial.checked_add(1).ok_or(Error::Arithmetic)?;
                    let token = PositionToken {
                        component: self.component,
                        scope: self.scope_id,
                        epoch: self.anchors[j].meta.seq,
                        serial: self.serial,
                    };
                    self.pending = Some(Pending {
                        token,
                        slot: j,
                        cursor: self.anchors[j].cursor,
                        offset: 0,
                    });
                    self.rr = (j + 1) % BANK;
                    self.pc = Pc::WordPrepare;
                }
            }
            Pc::WordPrepare => {
                let p = self.pending.ok_or(Error::Invariant)?;
                let len = self.anchors[p.slot].word.len();
                if !self.word.is_empty() {
                    return Err(Error::Invariant);
                }
                if self.word.capacity() < len {
                    if self.word.charged_bytes() != 0 {
                        self.word.retire(m)?;
                    } else {
                        self.word.try_reserve_empty(len, m)?;
                    }
                } else {
                    self.pc = Pc::WordCopy;
                }
            }
            Pc::WordCopy => {
                let p = self.pending.as_mut().ok_or(Error::Invariant)?;
                let a = &self.anchors[p.slot];
                if p.offset == a.word.len() {
                    self.pc = Pc::NeedLabel;
                    self.stats.generated += 1;
                    return Ok(Poll::Proposal(p.token));
                }
                let t = a.pattern.read(p.offset)?;
                let c = p.cursor;
                let symbol = if c.t >= 1 && t == c.i {
                    image(c.x, a.types.read(c.i)?, self.scope.alphabet)?
                } else if c.t == 2 && t == c.j {
                    image(c.y, a.types.read(c.j)?, self.scope.alphabet)?
                } else {
                    a.word.read(p.offset)?
                };
                self.word.try_push(symbol, m)?;
                p.offset += 1;
                self.stats.copies += 1;
            }
            Pc::NeedLabel => {
                if self.ack.is_some() {
                    self.pc = Pc::CommitPrepare;
                } else {
                    return Ok(self.read_status());
                }
            }
            Pc::CommitPrepare => {
                let p = self.pending.ok_or(Error::Invariant)?;
                self.next_cursor = p.cursor;
                self.next_anchor_credit = self.anchors[p.slot]
                    .committed
                    .checked_add(1)
                    .ok_or(Error::Arithmetic)?;
                self.next_total_credit = self
                    .stats
                    .committed
                    .checked_add(1)
                    .ok_or(Error::Arithmetic)?;
                self.pc = Pc::CommitAdvance;
            }
            Pc::CommitAdvance => {
                let p = self.pending.ok_or(Error::Invariant)?;
                // At most two image digits and two domain indices: fixed bound.
                self.next_cursor = advance(
                    self.next_cursor,
                    self.anchors[p.slot].types.len(),
                    self.scope.alphabet,
                )?;
                self.pc = Pc::CommitEvent;
            }
            Pc::CommitEvent => {
                let p = self.pending.ok_or(Error::Invariant)?;
                let ack = self.ack.ok_or(Error::Invariant)?;
                self.emit(
                    sink,
                    Event::CommitDone {
                        token: p.token,
                        audit_id: ack.audit_id,
                    },
                    m,
                )?;
                let a = &mut self.anchors[p.slot];
                a.cursor = self.next_cursor;
                a.committed = self.next_anchor_credit;
                self.stats.committed = self.next_total_credit;
                self.barrier = true;
                self.pc = Pc::WordRelease;
                return Ok(Poll::CommitDone(p.token));
            }
            Pc::WordRelease => {
                self.word.clear_pod();
                self.pending = None;
                self.ack = None;
                self.pc = Pc::Boundary;
            }
            Pc::Boundary => return Ok(Poll::Boundary),
            Pc::CancelEvent => {
                let p = self.pending.ok_or(Error::Invariant)?;
                let a = &self.anchors[p.slot];
                m.record_control_call()?;
                if sink(Event::PositionCancelled {
                    reason: self.reason,
                    token: p.token,
                    frontier: a.frontier(),
                    word: self.word.as_slice(),
                    materialized: p.offset,
                })
                .is_err()
                {
                    self.stats.sink_failures += 1;
                    return Err(Error::Sink);
                }
                self.stats.events += 1;
                self.pc = Pc::CancelRelease;
            }
            Pc::CancelRelease => {
                let p = self.pending.take().ok_or(Error::Invariant)?;
                self.anchors[p.slot].cursor.done = true;
                self.anchors[p.slot].cancelled = true;
                self.word.clear_pod();
                if self.stopped {
                    self.cleanup = 0;
                    self.pc = Pc::CleanupAnchor;
                } else {
                    self.barrier = true;
                    self.pc = Pc::Boundary;
                }
            }
            Pc::StorageEvent => {
                self.emit(sink, Event::StorageStop, m)?;
                self.cleanup = 0;
                self.pc = if self.pending.is_some() {
                    Pc::CancelEvent
                } else {
                    Pc::CleanupAnchor
                };
                return Ok(Poll::Retiring);
            }
            Pc::CleanupAnchor => {
                if self.cleanup == BANK {
                    self.pc = if self.input.is_some() {
                        Pc::CleanupInputEvent
                    } else {
                        Pc::CleanupTemp(0)
                    };
                } else if self.anchors[self.cleanup].active {
                    self.pc = Pc::CleanupEvent;
                } else {
                    self.pc = Pc::CleanupBuffer(0);
                }
            }
            Pc::CleanupEvent => {
                let a = &self.anchors[self.cleanup];
                m.record_control_call()?;
                if sink(Event::AnchorRetiring {
                    reason: self.reason,
                    frontier: a.frontier(),
                    word: a.word.as_slice(),
                })
                .is_err()
                {
                    self.stats.sink_failures += 1;
                    return Err(Error::Sink);
                }
                self.stats.events += 1;
                self.pc = Pc::CleanupBuffer(0);
            }
            Pc::CleanupBuffer(which) => {
                let a = &mut self.anchors[self.cleanup];
                match which {
                    0 => a.word.retire(m)?,
                    1 => a.pattern.retire(m)?,
                    2 => a.types.retire(m)?,
                    _ => return Err(Error::Invariant),
                }
                self.stats.cleanup_steps += 1;
                if which == 2 {
                    a.active = false;
                    self.cleanup += 1;
                    self.pc = Pc::CleanupAnchor;
                } else {
                    self.pc = Pc::CleanupBuffer(which + 1);
                }
            }
            Pc::CleanupInputEvent => {
                let input = self.input.ok_or(Error::Invariant)?;
                self.emit(
                    sink,
                    Event::InputCancelled {
                        input,
                        copied: self.temp.word.len(),
                        reason: self.reason,
                    },
                    m,
                )?;
                self.input = None;
                self.pc = Pc::CleanupTemp(0);
            }
            Pc::CleanupTemp(which) => {
                match which {
                    0 => self.temp.word.retire(m)?,
                    1 => self.temp.pattern.retire(m)?,
                    2 => self.temp.types.retire(m)?,
                    3 => self.word.retire(m)?,
                    4 => {
                        if self.shell {
                            m.release(size_of::<Self>())?;
                            self.shell = false;
                        }
                        self.pc = Pc::Retired;
                        return Ok(Poll::Retired);
                    }
                    _ => return Err(Error::Invariant),
                }
                self.stats.cleanup_steps += 1;
                self.pc = Pc::CleanupTemp(which + 1);
            }
            Pc::Retired => return Ok(Poll::Retired),
        }
        Ok(self.read_status())
    }
}
fn image(ord: usize, original: usize, n: usize) -> Result<usize, Error> {
    if n < 2 || original >= n || ord >= n - 1 {
        return Err(Error::Invariant);
    }
    if ord >= original {
        ord.checked_add(1).ok_or(Error::Arithmetic)
    } else {
        Ok(ord)
    }
}
fn advance(mut c: MapCursor, r: usize, n: usize) -> Result<MapCursor, Error> {
    if c.done {
        return Err(Error::Invariant);
    }
    if c.t == 0 {
        if n < 2 || r == 0 {
            c.done = true;
        } else {
            c.t = 1;
            c.i = 0;
            c.x = 0;
        }
        return Ok(c);
    }
    if c.t == 1 {
        if c.x < n - 2 {
            c.x += 1;
        } else if c.i + 1 < r {
            c.i += 1;
            c.x = 0;
        } else if r >= 2 {
            c.t = 2;
            c.i = 0;
            c.j = 1;
            c.x = 0;
            c.y = 0;
        } else {
            c.done = true;
        }
        return Ok(c);
    }
    if c.t != 2 || n < 2 || r < 2 {
        return Err(Error::Invariant);
    }
    if c.y < n - 2 {
        c.y += 1;
    } else if c.x < n - 2 {
        c.y = 0;
        c.x += 1;
    } else if c.j + 1 < r {
        c.x = 0;
        c.y = 0;
        c.j += 1;
    } else if c.i + 2 < r {
        c.i += 1;
        c.j = c.i + 1;
        c.x = 0;
        c.y = 0;
    } else {
        c.done = true;
    }
    Ok(c)
}

#[cfg(test)]
mod acquisition_tests;
