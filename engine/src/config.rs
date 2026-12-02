//! Learning budgets and validation of caller configuration.

use crate::{Error, Result};
use std::time::Duration;

/// Policy for the additional branch restricted by balanced positive evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConditionalPolicy {
    /// Run only the general branch.
    Disabled,
    /// Use balanced evidence for admission, keeping the general model signature.
    BalancedEvidence,
    /// Also restrict this branch to well-matched model operations.
    #[default]
    WellMatchedHypotheses,
}

/// Work caps and scheduling policy for the recovery learner.
///
/// Defaults use recovery scheduling with a 100,000 membership-query
/// budget. `None` for workers chooses `2 * min(3^alphabet_size, 729)`; `None`
/// for symbols chooses `mq * word`. Explicit numeric caps are independent.
#[derive(Clone, Debug)]
pub struct LearningConfig {
    /// Maximum fresh physical membership calls, including seed validation.
    pub mq: usize,
    /// Maximum total queried symbols; `None` derives this from `mq * word`.
    pub symbols: Option<usize>,
    /// Maximum charged controller polls.
    pub polls: usize,
    /// Maximum retained arena nodes (at least two).
    pub nodes: usize,
    /// Maximum membership-query length in atomic symbols.
    pub word: usize,
    /// Maximum arena term height.
    pub height: usize,
    /// Maximum total GF(2) rank, between one and 63.
    pub rank: usize,
    /// Maximum admitted workers; `None` uses alphabet-dependent policy.
    pub workers: Option<usize>,
    /// Maximum simultaneously running workers.
    pub live_workers: usize,
    /// Policy for the additional branch using balanced positive evidence.
    pub conditional: ConditionalPolicy,
    /// Enable the experimental transplant arm (default false).
    pub transplant: bool,
    /// Enable the experimental hybrid arm (default false).
    pub hybrid: bool,
    /// Emit the search trace on stderr (default false for library use).
    pub trace: bool,
    /// Enable the experimental acquisition arm (default false).
    pub adaptive_acq: bool,
    /// Maximum elapsed learning time. The oracle itself must return promptly.
    pub wall: Duration,
    /// Use sequential admission instead of the default mode.
    pub sequential: bool,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            mq: 100_000,
            symbols: None,
            polls: 100_000_000,
            nodes: 10_000_000,
            word: 1024,
            height: 1024,
            rank: 63,
            workers: None,
            live_workers: 9,
            conditional: ConditionalPolicy::WellMatchedHypotheses,
            transplant: false,
            hybrid: false,
            trace: false,
            adaptive_acq: false,
            wall: Duration::from_secs(540),
            sequential: false,
        }
    }
}

impl LearningConfig {
    /// Validate public inputs and resolve derived caps without running an oracle.
    pub fn validate(&self, alphabet_size: usize) -> Result<()> {
        self.limits(alphabet_size).map(|_| ())
    }

    pub(crate) fn limits(&self, alphabet_size: usize) -> Result<Limits> {
        if alphabet_size > 64 {
            return Err(kernel::Error::AlphabetLimit {
                actual: alphabet_size,
            }
            .into());
        }

        let invalid = |field, reason| Error::InvalidLearningConfig { field, reason };

        if alphabet_size == 0 {
            return Err(invalid(
                "alphabet_size",
                "learning requires at least one symbol",
            ));
        }

        for (field, value) in [
            ("mq", self.mq),
            ("polls", self.polls),
            ("word", self.word),
            ("height", self.height),
            ("live_workers", self.live_workers),
        ] {
            if value == 0 {
                return Err(invalid(field, "must be positive"));
            }
        }

        if self.nodes < 2 {
            return Err(invalid("nodes", "must be at least two"));
        }

        if !(1..=63).contains(&self.rank) {
            return Err(invalid("rank", "must be between one and 63"));
        }

        if self.hybrid && self.adaptive_acq {
            return Err(invalid("adaptive_acq", "cannot be combined with hybrid"));
        }

        if self.wall.is_zero() {
            return Err(invalid("wall", "must be positive"));
        }

        let workers = self.workers.unwrap_or_else(|| {
            2 * (0..alphabet_size)
                .fold(1usize, |n, _| n.saturating_mul(3))
                .min(729)
        });

        if workers == 0 {
            return Err(invalid("workers", "must be positive"));
        }

        let symbols = match self.symbols {
            Some(value) => value,
            None => self
                .mq
                .checked_mul(self.word)
                .ok_or_else(|| invalid("symbols", "mq * word overflows usize"))?,
        };

        if symbols == 0 {
            return Err(invalid("symbols", "must be positive"));
        }

        Ok(Limits {
            mq: self.mq,
            symbols,
            polls: self.polls,
            nodes: self.nodes,
            word: self.word,
            height: self.height,
            rank: self.rank,
            workers,
            live_workers: self.live_workers,
            conditional: self.conditional,
            transplant: self.transplant,
            hybrid: self.hybrid,
            hybrid_trace: self.trace,
            adaptive_acq: self.adaptive_acq,
            wall: self.wall,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Limits {
    pub mq: usize,
    pub symbols: usize,
    pub polls: usize,
    pub nodes: usize,
    pub word: usize,
    pub height: usize,
    pub rank: usize,
    pub workers: usize,
    pub live_workers: usize,
    pub conditional: ConditionalPolicy,
    pub transplant: bool,
    pub hybrid: bool,
    pub hybrid_trace: bool,
    pub adaptive_acq: bool,
    pub wall: Duration,
}

#[cfg(test)]
#[path = "config_test.rs"]
mod tests;
