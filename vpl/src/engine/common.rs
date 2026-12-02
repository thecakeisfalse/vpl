//! Shared POD storage and semantic fuel for the bounded pure prototype.
//! Payload loops belong to component state machines, not these accessors.
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Id = u64;
pub const BYTE_CAP: usize = 8 * 1024 * 1024;
pub const CONTROL_TARIFF: u64 = 512;
pub const MAX_ELEMENT_BYTES: usize = 1024;
const LEDGER_SCRATCH: usize = 4096;
static NEXT_LEDGER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scope {
    pub run: Id,
    pub alphabet: usize,
    pub word_cap: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HKey {
    pub run: Id,
    pub slot: Id,
    pub revision: Id,
    pub bytes_digest: [u8; 32],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionToken {
    pub component: Id,
    pub scope: Id,
    pub epoch: Id,
    pub serial: Id,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Arithmetic,
    Storage,
    Allocation,
    Capacity,
    Range,
    ElementSize,
    Busy,
    Scope,
    Symbol,
    Token,
    Input,
    Stale,
    Invariant,
    Signature,
    Sink,
    NotRetired,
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Cumulative logical charge attempts accepted, not physical allocator RSS.
    pub cap: usize,
    pub used: usize,
    pub peak: usize,
    pub allocated_bytes: u128,
    /// Successful buffer reservation requests, including an empty reservation.
    pub allocation_calls: u64,
    pub releases: u64,
    pub refusals: u64,
    pub control_calls: u64,
    pub caller_control_work: u128,
}
pub struct SharedMemoryLedger {
    stats: MemoryStats,
    id: u64,
}
impl SharedMemoryLedger {
    pub fn new(cap: usize) -> Result<Self, Error> {
        let base = LEDGER_SCRATCH
            .checked_add(size_of::<Self>())
            .ok_or(Error::Arithmetic)?;
        if cap > BYTE_CAP || cap < base {
            return Err(Error::Storage);
        }
        let id = NEXT_LEDGER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| Error::Arithmetic)?;
        Ok(Self {
            stats: MemoryStats {
                cap,
                used: base,
                peak: base,
                ..MemoryStats::default()
            },
            id,
        })
    }
    pub fn stats(&self) -> MemoryStats {
        self.stats
    }
    pub fn available(&self) -> usize {
        self.stats.cap - self.stats.used
    }
    pub fn ledger_id(&self) -> u64 {
        self.id
    }
    /// Also used for constant-size inline shells and a separately known H lease.
    pub fn charge(&mut self, bytes: usize) -> Result<(), Error> {
        let next = self
            .stats
            .used
            .checked_add(bytes)
            .ok_or(Error::Arithmetic)?;
        if next > self.stats.cap {
            self.stats.refusals = self
                .stats
                .refusals
                .checked_add(1)
                .ok_or(Error::Arithmetic)?;
            return Err(Error::Storage);
        }
        let allocated = self
            .stats
            .allocated_bytes
            .checked_add(bytes as u128)
            .ok_or(Error::Arithmetic)?;
        self.stats.used = next;
        self.stats.peak = self.stats.peak.max(next);
        self.stats.allocated_bytes = allocated;
        Ok(())
    }
    pub fn release(&mut self, bytes: usize) -> Result<(), Error> {
        let next = self.stats.used.checked_sub(bytes).ok_or(Error::Invariant)?;
        let base = LEDGER_SCRATCH + size_of::<Self>();
        if next < base {
            return Err(Error::Invariant);
        }
        let releases = self
            .stats
            .releases
            .checked_add(1)
            .ok_or(Error::Arithmetic)?;
        self.stats.used = next;
        self.stats.releases = releases;
        Ok(())
    }
    pub fn record_control_call(&mut self) -> Result<(), Error> {
        let calls = self
            .stats
            .control_calls
            .checked_add(1)
            .ok_or(Error::Arithmetic)?;
        let work = self
            .stats
            .caller_control_work
            .checked_add(CONTROL_TARIFF as u128)
            .ok_or(Error::Arithmetic)?;
        self.stats.control_calls = calls;
        self.stats.caller_control_work = work;
        Ok(())
    }
    fn allocation(&mut self) -> Result<(), Error> {
        self.stats.allocation_calls = self
            .stats
            .allocation_calls
            .checked_add(1)
            .ok_or(Error::Arithmetic)?;
        Ok(())
    }
}

/// Flat POD payload. It intentionally does not grow or perform variable loops.
/// Normal callers retire it through a funded transition before owner destruction.
/// Abandoning it without retirement leaves its ledger charge outstanding.
pub struct PodBuffer<T: Copy> {
    data: Vec<T>,
    charged: usize,
    owner: u64,
}
impl<T: Copy> Default for PodBuffer<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: Copy> PodBuffer<T> {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            charged: 0,
            owner: 0,
        }
    }
    pub fn try_with_capacity(
        capacity: usize,
        ledger: &mut SharedMemoryLedger,
    ) -> Result<Self, Error> {
        let mut result = Self::new();
        result.try_reserve_empty(capacity, ledger)?;
        Ok(result)
    }
    pub fn try_reserve_empty(
        &mut self,
        capacity: usize,
        ledger: &mut SharedMemoryLedger,
    ) -> Result<(), Error> {
        if !self.data.is_empty() || self.charged != 0 {
            return Err(Error::Busy);
        }
        if self.owner != 0 && self.owner != ledger.id {
            return Err(Error::Scope);
        }
        if size_of::<T>() == 0 || size_of::<T>() > MAX_ELEMENT_BYTES {
            return Err(Error::ElementSize);
        }
        let requested = capacity
            .checked_mul(size_of::<T>())
            .ok_or(Error::Arithmetic)?;
        ledger.charge(requested)?;
        let mut candidate = Vec::new();
        if candidate.try_reserve_exact(capacity).is_err() {
            ledger.release(requested)?;
            return Err(Error::Allocation);
        }
        let actual = candidate
            .capacity()
            .checked_mul(size_of::<T>())
            .ok_or(Error::Arithmetic)?;
        if actual > requested {
            if let Err(error) = ledger.charge(actual - requested) {
                ledger.release(requested)?;
                return Err(error);
            }
        } else if actual < requested {
            ledger.release(requested - actual)?;
        }
        if let Err(error) = ledger.allocation() {
            ledger.release(actual)?;
            return Err(error);
        }
        self.data = candidate;
        self.charged = actual;
        self.owner = ledger.id;
        Ok(())
    }
    pub fn try_push(&mut self, value: T, ledger: &mut SharedMemoryLedger) -> Result<(), Error> {
        if self.data.len() == self.data.capacity() {
            return Err(Error::Capacity);
        }
        if self.owner != ledger.id {
            return Err(Error::Scope);
        }
        self.data.push(value);
        Ok(())
    }
    pub fn read(&self, index: usize) -> Result<T, Error> {
        self.data.get(index).copied().ok_or(Error::Range)
    }
    pub fn get(&self, index: usize) -> Option<&T> {
        self.data.get(index)
    }
    pub fn set(&mut self, index: usize, value: T) -> Result<(), Error> {
        *self.data.get_mut(index).ok_or(Error::Range)? = value;
        Ok(())
    }
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }
    pub fn charged_bytes(&self) -> usize {
        self.charged
    }
    pub fn pop(&mut self) -> Option<T> {
        self.data.pop()
    }
    /// T:Copy has no per-element destructor. Variable payload wiping is separate.
    pub fn clear_pod(&mut self) {
        self.data.clear();
    }
    /// Call only in a funded lifecycle transition; flat POD deallocation only.
    pub fn retire(&mut self, ledger: &mut SharedMemoryLedger) -> Result<(), Error> {
        if self.owner != 0 && self.owner != ledger.id {
            return Err(Error::Scope);
        }
        ledger.release(self.charged)?;
        self.data = Vec::new();
        self.charged = 0;
        self.owner = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fuel_zero_one_and_max_are_exact() {
        let mut zero = Fuel::new(0);
        assert!(!zero.take());
        assert_eq!(zero.used(), 0);
        let mut one = Fuel::new(1);
        assert!(one.take());
        assert!(!one.take());
        assert_eq!((one.used(), one.remaining()), (1, 0));
        let mut large = Fuel::new(u64::MAX);
        assert!(large.take());
        assert_eq!((large.used(), large.remaining()), (1, u64::MAX - 1));
    }
    #[test]
    fn capacity_never_grows_implicitly() {
        let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let base = m.stats().used;
        let mut p = PodBuffer::try_with_capacity(2, &mut m).unwrap();
        let cap = p.capacity();
        for x in 0..cap {
            p.try_push(x, &mut m).unwrap();
        }
        let before = m.stats();
        assert_eq!(p.try_push(99, &mut m), Err(Error::Capacity));
        assert_eq!(m.stats(), before);
        assert_eq!(p.capacity(), cap);
        assert_eq!(p.try_reserve_empty(20, &mut m), Err(Error::Busy));
        p.retire(&mut m).unwrap();
        assert_eq!(m.stats().used, base);
    }
    #[test]
    fn shared_ledger_and_inline_h_reservation_compose() {
        let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let base = m.stats().used;
        m.charge(160).unwrap();
        m.charge(1024).unwrap();
        let mut a = PodBuffer::<u64>::try_with_capacity(3, &mut m).unwrap();
        let mut b = PodBuffer::<u8>::try_with_capacity(5, &mut m).unwrap();
        assert_eq!(
            m.stats().used,
            base + 1184 + a.charged_bytes() + b.charged_bytes()
        );
        let rest = m.available();
        m.charge(rest).unwrap();
        assert_eq!(m.available(), 0);
        assert!(matches!(
            PodBuffer::<u64>::try_with_capacity(1, &mut m),
            Err(Error::Storage)
        ));
        assert_eq!(m.stats().used, BYTE_CAP);
        m.release(rest).unwrap();
        a.retire(&mut m).unwrap();
        b.retire(&mut m).unwrap();
        m.release(1184).unwrap();
        assert_eq!(m.stats().used, base);
        assert_eq!(m.stats().peak, BYTE_CAP);
    }
    #[test]
    fn wrong_ledger_cannot_release_or_write_someone_elses_payload() {
        let mut a = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let mut b = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let mut p = PodBuffer::<u64>::try_with_capacity(1, &mut a).unwrap();
        b.charge(p.charged_bytes()).unwrap();
        let before = b.stats();
        assert_eq!(p.try_push(5, &mut b), Err(Error::Scope));
        assert_eq!(p.retire(&mut b), Err(Error::Scope));
        assert_eq!(b.stats(), before);
        p.try_push(5, &mut a).unwrap();
        p.retire(&mut a).unwrap();
    }
    #[test]
    fn overflow_and_unsupported_element_fail_before_payload() {
        let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let before = m.stats();
        assert!(matches!(
            PodBuffer::<u64>::try_with_capacity(usize::MAX, &mut m),
            Err(Error::Arithmetic)
        ));
        assert!(matches!(
            PodBuffer::<()>::try_with_capacity(0, &mut m),
            Err(Error::ElementSize)
        ));
        assert!(matches!(
            PodBuffer::<[u8; 1025]>::try_with_capacity(1, &mut m),
            Err(Error::ElementSize)
        ));
        assert_eq!(m.stats(), before);
    }
    #[test]
    fn controls_are_paid_separately_from_payload_fuel() {
        let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let fuel = Fuel::new(0);
        m.record_control_call().unwrap();
        m.record_control_call().unwrap();
        assert_eq!(m.stats().control_calls, 2);
        assert_eq!(m.stats().caller_control_work, 1024);
        assert_eq!(fuel.used(), 0);
    }
    #[test]
    fn empty_payload_and_pod_clear_have_no_element_destructors() {
        let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
        let base = m.stats().used;
        let mut empty = PodBuffer::<usize>::try_with_capacity(0, &mut m).unwrap();
        assert_eq!(empty.try_push(0, &mut m), Err(Error::Capacity));
        empty.retire(&mut m).unwrap();
        let mut p = PodBuffer::<u64>::try_with_capacity(3, &mut m).unwrap();
        p.try_push(2, &mut m).unwrap();
        p.try_push(4, &mut m).unwrap();
        p.clear_pod();
        assert_eq!(p.len(), 0);
        assert!(p.charged_bytes() > 0);
        p.retire(&mut m).unwrap();
        assert_eq!(m.stats().used, base);
    }
}
