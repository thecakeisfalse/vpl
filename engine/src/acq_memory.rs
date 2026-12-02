//! Explicitly charged POD storage for the bounded acquisition state machine.

use crate::acq_protocol::{Error, record_control};
use std::{
    mem::size_of,
    sync::atomic::{AtomicU64, Ordering},
};

pub const BYTE_CAP: usize = 8 * 1024 * 1024;
pub const MAX_ELEMENT_BYTES: usize = 1024;
const LEDGER_SCRATCH: usize = 4096;
static NEXT_LEDGER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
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

    pub fn ledger_id(&self) -> u64 {
        self.id
    }

    /// Also used for constant-size inline shells.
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
        record_control(
            &mut self.stats.control_calls,
            &mut self.stats.caller_control_work,
        )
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

    pub fn as_slice(&self) -> &[T] {
        &self.data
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
#[path = "acq_memory_test.rs"]
mod tests;
