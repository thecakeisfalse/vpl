//! Immutable VPA publications backed by checked linear tree transitions.

use crate::tree::{Op, Result};
use kernel::Kernel;
use model::{Model, ModelData};
use std::rc::Rc;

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

    /// Attach checked tree transitions to the visibility map used by this worker.
    /// Rejects a fitter that returned transitions for a different map.
    pub fn from_automaton(
        roles: Vec<kernel::Role>,
        automaton: model::LinearTreeAutomaton<'k, K>,
    ) -> Result<Self> {
        let model = model::VpaHypothesis::from_automaton(roles, automaton)?;

        Ok(Self {
            model: Rc::new(model),
        })
    }

    /// Construct the rejecting candidate for an already validated alphabet.
    ///
    /// # Panics
    /// Panics if the alphabet exceeds the checked-model representation contract.
    pub fn zero_with_kernel(alphabet_size: usize, kernel: &'k K) -> Self {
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
        self.model
            .evaluate(op, left, right)
            .expect("learner operations and operands obey the model signature")
    }

    /// Predict a word already checked against this candidate alphabet.
    ///
    /// # Panics
    /// Panics for an out-of-alphabet symbol. Use the model predictor for fallible input validation.
    pub fn accepts(&self, word: &[usize]) -> bool {
        self.model
            .accepts_indices(word)
            .expect("learner words use the validated alphabet")
    }
}
