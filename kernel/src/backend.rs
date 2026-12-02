//! Replaceable computations over the fixed indexed-role / packed GF(2) contract.

use crate::Result;
use crate::Role;
use std::{cell::RefCell, fmt::Debug, rc::Rc};

/// Shared, single-threaded mathematical implementation retained by learned models.
pub type SharedKernel = Rc<dyn Kernel>;

/// One bounded role-enumeration transition.
#[derive(Debug, PartialEq, Eq)]
pub enum RoleStep {
    /// A role per alphabet symbol: internal, call or return.
    Candidate(Vec<Role>),
    /// One assignment was examined without producing a candidate.
    Pending,
    /// This scan has enumerated its current count space.
    Exhausted,
}

/// Independent scan of a count space; observations must remain visible to it.
pub trait RoleScan {
    /// Perform one bounded step; a rank change restarts traversal.
    fn step(&mut self) -> Result<RoleStep>;
}

/// Mutable count constraints over verified positive observations.
pub trait CountSpace {
    /// Number of independent count equations.
    fn rank(&self) -> usize;

    /// Add evidence atomically; return whether the rank increased.
    fn add(&mut self, word: &[usize]) -> Result<bool>;

    /// Open an independent traversal, initially at the all-internal assignment.
    fn scan(&self) -> Box<dyn RoleScan>;
}

/// Computational contract used by the learner and every returned model.
///
/// Methods do not perform I/O or membership queries. Implementations must return
/// promptly. Scalar semantics are fixed: Role describes visibility,
/// binary coefficients occupy u64 rows, and inverse dimensions are at most 63.
/// Required methods have no implicit fallback to the exact implementation.
pub trait Kernel: Debug {
    /// Check well-matched prefixes and final height for indexed visibility roles.
    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool;

    /// Greatest common divisor, including gcd(0,0)=0.
    fn gcd(&self, left: u128, right: u128) -> u128;

    /// Scalar product modulo two.
    fn dot(&self, left: u64, right: u64) -> bool;

    /// XOR of rows selected by coefficient bits.
    fn combine(&self, coefficients: u64, rows: &[u64]) -> u64;

    /// Invert a square packed binary matrix, or report its mathematical failure.
    fn invert(&self, rows: &[u64]) -> Result<Vec<u64>>;

    /// Create a fresh count space for this learning run.
    fn counts(&self, alphabet_size: usize) -> Result<Box<dyn CountSpace>>;
}

/// Exact checked rational constraints and packed binary arithmetic.
#[derive(Debug, Default)]
pub struct ExactKernel;

impl Kernel for ExactKernel {
    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
        crate::count::balanced(word, roles)
    }

    fn gcd(&self, left: u128, right: u128) -> u128 {
        crate::gcd(left, right)
    }

    fn dot(&self, left: u64, right: u64) -> bool {
        crate::gf2::dot(left, right)
    }

    fn combine(&self, coefficients: u64, rows: &[u64]) -> u64 {
        crate::gf2::linear_combination(coefficients, rows)
    }

    fn invert(&self, rows: &[u64]) -> Result<Vec<u64>> {
        crate::gf2::invert_rows(rows)
    }

    fn counts(&self, alphabet_size: usize) -> Result<Box<dyn CountSpace>> {
        Ok(Box::new(ExactCounts(Rc::new(RefCell::new(
            crate::count::Kernel::new(alphabet_size)?,
        )))))
    }
}

struct ExactCounts(Rc<RefCell<crate::count::Kernel>>);

impl CountSpace for ExactCounts {
    fn rank(&self) -> usize {
        self.0.borrow().rank()
    }

    fn add(&mut self, word: &[usize]) -> Result<bool> {
        self.0.borrow_mut().add(word)
    }

    fn scan(&self) -> Box<dyn RoleScan> {
        Box::new(ExactScan {
            cursor: crate::count::Cursor::new(&self.0.borrow()),
            space: self.0.clone(),
        })
    }
}

struct ExactScan {
    cursor: crate::count::Cursor,
    space: Rc<RefCell<crate::count::Kernel>>,
}

impl RoleScan for ExactScan {
    fn step(&mut self) -> Result<RoleStep> {
        Ok(match self.cursor.step(&self.space.borrow())? {
            None => RoleStep::Exhausted,
            Some(None) => RoleStep::Pending,
            Some(Some(roles)) => RoleStep::Candidate(roles),
        })
    }
}

#[cfg(test)]
#[path = "backend_test.rs"]
mod tests;
