//! Shared test backend for checking mathematical work at the Kernel interface.

use kernel::{ExactKernel, Kernel, Result, Role};
use std::cell::RefCell;

#[derive(Debug, Default)]
pub(crate) struct RecordingKernel {
    pub(crate) inverse_sizes: RefCell<Vec<usize>>,
}

impl Kernel for RecordingKernel {
    type Constraints = <ExactKernel as Kernel>::Constraints;

    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
        ExactKernel.balanced(word, roles)
    }

    fn gcd(&self, left: u128, right: u128) -> u128 {
        ExactKernel.gcd(left, right)
    }

    fn dot(&self, left: gf2::Vector, right: gf2::Vector) -> Result<bool> {
        ExactKernel.dot(left, right)
    }

    fn combine(
        &self,
        coefficients: gf2::Vector,
        matrix: gf2::MatrixView<'_>,
    ) -> Result<gf2::Vector> {
        ExactKernel.combine(coefficients, matrix)
    }

    fn invert(&self, matrix: gf2::MatrixView<'_>) -> Result<gf2::Matrix> {
        self.inverse_sizes.borrow_mut().push(matrix.shape().0);
        ExactKernel.invert(matrix)
    }

    fn role_constraints(&self, alphabet_size: usize) -> Result<Self::Constraints> {
        ExactKernel.role_constraints(alphabet_size)
    }
}
