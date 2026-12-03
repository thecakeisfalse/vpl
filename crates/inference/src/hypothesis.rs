//! Interpret learner trees through a checked mathematical model.

use crate::error::{Error, Failure, Limit};
use crate::tree::{Arena, Id, Op, Result};
use kernel::Kernel;
use model::{Model, ModelData};
use std::rc::Rc;

/// Invert packed observation rows using the supplied mathematical backend.
///
/// # Errors
/// Returns singular-matrix or kernel failures; dimension exhaustion remains a local bound.
pub fn inv(kernel: &impl Kernel, rows: &[u64]) -> Result<Vec<u64>> {
    kernel
        .invert(rows)
        .map_err(|error| match error {
            kernel::Error::DimensionLimit { .. } => {
                Failure::Stopped(Limit::KernelLimit { source: error })
            }
            other => Failure::Kernel(other),
        })
        .map_err(Error::from)
}

/// A checked candidate together with learner-specific tree interpretation.
#[derive(Debug)]
pub struct Hyp<'k, K: Kernel> {
    /// The immutable checked model shared with publications and snapshots.
    pub model: Rc<Model<'k, K>>,
}

impl<K: Kernel> Clone for Hyp<'_, K> {
    fn clone(&self) -> Self {
        Self {
            model: Rc::clone(&self.model),
        }
    }
}

impl<'k, K: Kernel> Hyp<'k, K> {
    /// Check candidate tables and retain the caller-owned mathematical backend.
    ///
    /// # Errors
    /// Returns an error when model shapes, dimensions or coefficients are invalid.
    pub fn new(kernel: &'k K, data: ModelData) -> Result<Self> {
        Ok(Self {
            model: Rc::new(Model::new(kernel, data)?),
        })
    }

    /// Construct the rejecting candidate for an already validated alphabet.
    ///
    /// # Panics
    /// Panics if the alphabet exceeds the checked-model representation contract.
    pub fn zero_with_kernel(alphabet_size: usize, kernel: &'k K) -> Self {
        // LearningConfig validated the alphabet size before the run began.
        let model = Model::rejecting(kernel, alphabet_size)
            .expect("the learner alphabet was validated before construction");

        Self {
            model: Rc::new(model),
        }
    }

    /// Evaluate an operation whose sorts and operands were checked by inference.
    ///
    /// # Panics
    /// Panics if the operation or operand coefficients violate the checked-model contract.
    /// Use the model evaluator directly for fallible validation of untrusted operands.
    pub fn apply(&self, op: Op, left: u64, right: u64) -> u64 {
        // Arena typing and coefficient construction preserve the checked sorts.
        self.model
            .evaluate(op, left, right)
            .expect("learner operations and operands obey the model signature")
    }

    /// Predict a word already checked against this candidate alphabet.
    ///
    /// # Panics
    /// Panics for an out-of-alphabet symbol. Use the model predictor for fallible input validation.
    pub fn accepts(&self, word: &[usize]) -> bool {
        // Learning queries and generated words have already passed alphabet checks.
        self.model
            .accepts_indices(word)
            .expect("learner words use the validated alphabet")
    }

    /// Interpret a well-sorted arena term in this candidate representation.
    ///
    /// # Panics
    /// The term must be a valid handle from the supplied arena.
    pub fn vector(&self, a: &Arena, t: Id) -> u64 {
        a.fold(t, 0, |op, kids| {
            self.apply(
                op,
                kids.first().copied().unwrap_or(0),
                kids.get(1).copied().unwrap_or(0),
            )
        })
    }

    /// Interpret a full-word term, returning false for other output sorts.
    ///
    /// # Panics
    /// The term must be a valid handle from the supplied arena.
    pub fn value(&self, a: &Arena, t: Id) -> bool {
        a.sort(t) == Some(1)
            && self
                .model
                .kernel()
                .dot(self.vector(a, t), self.model.final_vector())
    }
}
