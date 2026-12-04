//! Visibility-role equations and independently owned traversal positions.

use crate::{Result, Role};

/// One bounded role-enumeration transition.
#[derive(Debug, PartialEq, Eq)]
pub enum RoleStep {
    /// A role per alphabet symbol: internal, call or return.
    Candidate(Vec<Role>),
    /// One assignment was examined without producing a candidate.
    Pending,
    /// This scan has enumerated every assignment allowed by the current constraints.
    Exhausted,
}

/// Symbol-count equations constraining roles of well-matched positive words.
/// Each word requires `sum(count(symbol) * role.delta()) == 0`.
/// Scans have independent positions; prefix balance is checked separately.
pub trait RoleConstraints {
    /// Traversal state without borrowing or owning the count constraints.
    type Scan;

    /// Number of independent count equations.
    fn rank(&self) -> usize;

    /// Add evidence atomically; return whether the rank increased.
    fn add(&mut self, word: &[usize]) -> Result<bool>;

    /// Open an independent traversal, initially at the all-internal assignment.
    fn scan(&self) -> Self::Scan;

    /// Advance a scan created by this space against its current constraints.
    /// A rank change restarts traversal; extend the space only through `add`.
    fn step(&self, scan: &mut Self::Scan) -> Result<RoleStep>;
}
