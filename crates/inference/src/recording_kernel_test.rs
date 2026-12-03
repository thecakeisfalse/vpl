//! Shared test backend for checking mathematical work at the Kernel interface.

use kernel::{CountSpace, ExactKernel, Kernel, Result, Role};
use std::cell::RefCell;

#[derive(Debug, Default)]
pub(crate) struct RecordingKernel {
    pub(crate) inverse_sizes: RefCell<Vec<usize>>,
}

impl Kernel for RecordingKernel {
    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
        ExactKernel.balanced(word, roles)
    }

    fn gcd(&self, left: u128, right: u128) -> u128 {
        ExactKernel.gcd(left, right)
    }

    fn dot(&self, left: u64, right: u64) -> bool {
        ExactKernel.dot(left, right)
    }

    fn combine(&self, coefficients: u64, rows: &[u64]) -> u64 {
        ExactKernel.combine(coefficients, rows)
    }

    fn invert(&self, rows: &[u64]) -> Result<Vec<u64>> {
        self.inverse_sizes.borrow_mut().push(rows.len());
        ExactKernel.invert(rows)
    }

    fn counts(&self, alphabet_size: usize) -> Result<Box<dyn CountSpace>> {
        ExactKernel.counts(alphabet_size)
    }
}
