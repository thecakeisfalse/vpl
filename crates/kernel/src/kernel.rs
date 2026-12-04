//! Replaceable computations over the fixed indexed-role / packed GF(2) contract.

use crate::count_constraints::CountConstraints;
use crate::{Error, Result, Role, RoleConstraints};
use gf2::{Matrix, MatrixView, Vector};
use std::fmt::Debug;

/// Computational contract used by the learner and every returned model.
///
/// Methods do not perform I/O or membership queries. Implementations must return
/// promptly. Scalar semantics are fixed: Role describes visibility,
/// vectors and matrices carry checked dimensions; the native learner uses rank at most 63.
/// Scalar products and multiplication must succeed for compatible checked operands.
/// Inversion may additionally report singularity or backend resource limits.
/// Required methods have no implicit fallback to the exact implementation.
pub trait Kernel: Debug {
    /// Role constraints and their associated traversal state.
    type Constraints: RoleConstraints;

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

    /// Create fresh role constraints for this learning run.
    fn role_constraints(&self, alphabet_size: usize) -> Result<Self::Constraints>;
}

/// Exact checked rational constraints and packed binary arithmetic.
#[derive(Debug, Default)]
pub struct ExactKernel;

impl Kernel for ExactKernel {
    type Constraints = CountConstraints;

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

    fn role_constraints(&self, alphabet_size: usize) -> Result<Self::Constraints> {
        Ok(CountConstraints::new(alphabet_size))
    }
}

#[cfg(test)]
#[path = "kernel_test.rs"]
mod tests;
