//! Replaceable computations over the fixed indexed-role / packed GF(2) contract.

use crate::{Error, Result};
use crate::{Role, RoleStep};
use gf2::{Matrix, MatrixView, Vector};
use std::{cell::RefCell, fmt::Debug, rc::Rc};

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
/// vectors and matrices carry checked dimensions; the native learner uses rank at most 63.
/// Scalar products and multiplication must succeed for compatible checked operands.
/// Inversion may additionally report singularity or backend resource limits.
/// Required methods have no implicit fallback to the exact implementation.
pub trait Kernel: Debug {
    /// Check well-matched prefixes and final height for indexed visibility roles.
    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool;

    /// Greatest common divisor, including gcd(0,0)=0.
    fn gcd(&self, left: u128, right: u128) -> u128;

    /// Scalar product modulo two; incompatible vector lengths are errors.
    fn dot(&self, left: Vector, right: Vector) -> Result<bool>;

    /// Multiply a row vector by a matrix; incompatible dimensions are errors.
    fn combine(&self, coefficients: Vector, matrix: MatrixView<'_>) -> Result<Vector>;

    /// Invert a square packed binary matrix, or report its mathematical failure.
    fn invert(&self, matrix: MatrixView<'_>) -> Result<Matrix>;

    /// Create a fresh count space for this learning run.
    fn counts(&self, alphabet_size: usize) -> Result<Box<dyn CountSpace>>;
}

/// Exact checked rational constraints and packed binary arithmetic.
#[derive(Debug, Default)]
pub struct ExactKernel;

impl Kernel for ExactKernel {
    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
        crate::count_constraints::balanced(word, roles)
    }

    fn gcd(&self, left: u128, right: u128) -> u128 {
        crate::gcd(left, right)
    }

    fn dot(&self, left: Vector, right: Vector) -> Result<bool> {
        left.dot(right).map_err(Error::from)
    }

    fn combine(&self, coefficients: Vector, matrix: MatrixView<'_>) -> Result<Vector> {
        matrix.left_mul(coefficients).map_err(Error::from)
    }

    fn invert(&self, matrix: MatrixView<'_>) -> Result<Matrix> {
        if matrix.shape().0 > crate::MAX_DIMENSION {
            return Err(Error::DimensionLimit {
                actual: matrix.shape().0,
            });
        }

        matrix.inverse().map_err(Error::from)
    }

    fn counts(&self, alphabet_size: usize) -> Result<Box<dyn CountSpace>> {
        Ok(Box::new(ExactCounts(Rc::new(RefCell::new(
            crate::count_constraints::CountConstraints::new(alphabet_size)?,
        )))))
    }
}

struct ExactCounts(Rc<RefCell<crate::count_constraints::CountConstraints>>);

impl CountSpace for ExactCounts {
    fn rank(&self) -> usize {
        self.0.borrow().rank()
    }

    fn add(&mut self, word: &[usize]) -> Result<bool> {
        self.0.borrow_mut().add(word)
    }

    fn scan(&self) -> Box<dyn RoleScan> {
        Box::new(ExactScan {
            cursor: crate::count_constraints::Cursor::new(&self.0.borrow()),
            space: self.0.clone(),
        })
    }
}

struct ExactScan {
    cursor: crate::count_constraints::Cursor,
    space: Rc<RefCell<crate::count_constraints::CountConstraints>>,
}

impl RoleScan for ExactScan {
    fn step(&mut self) -> Result<RoleStep> {
        self.cursor.step(&self.space.borrow())
    }
}

#[cfg(test)]
#[path = "kernel_test.rs"]
mod tests;
