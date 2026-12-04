//! Immutable VPA publications independent of tree-state representation.

use crate::Result;
use crate::tree::Op;
use kernel::Kernel;
use model::{LinearTreeAutomaton, Model, ModelData, TreeAutomaton, VpaHypothesis};
use std::rc::Rc;

/// A checked word hypothesis and the observation rank retained when it was fitted.
#[derive(Debug)]
pub struct TreeHypothesis<A: TreeAutomaton> {
    model: Rc<VpaHypothesis<A>>,
    rank: usize,
}

/// Standard publication using the packed linear tree representation.
pub type Hyp<'k, K> = TreeHypothesis<LinearTreeAutomaton<'k, K>>;

impl<A: TreeAutomaton> Clone for TreeHypothesis<A> {
    fn clone(&self) -> Self {
        Self {
            model: Rc::clone(&self.model),
            rank: self.rank,
        }
    }
}

impl<A: TreeAutomaton> TreeHypothesis<A> {
    /// Share a checked word interpretation with its retained observation rank.
    pub fn from_model(model: VpaHypothesis<A>, rank: usize) -> Self {
        Self {
            model: Rc::new(model),
            rank,
        }
    }

    /// Bind checked transitions to their visibility map and retained observation rank.
    pub fn from_automaton(roles: Vec<kernel::Role>, automaton: A, rank: usize) -> Result<Self> {
        let model = VpaHypothesis::from_automaton(roles, automaton)?;

        Ok(Self::from_model(model, rank))
    }

    /// Borrow the checked word interpretation without exposing its ownership.
    pub fn model(&self) -> &VpaHypothesis<A> {
        self.model.as_ref()
    }

    /// Retain the immutable interpretation for an independently owned snapshot.
    pub fn share_model(&self) -> Rc<VpaHypothesis<A>> {
        Rc::clone(&self.model)
    }

    /// Transfer the retained interpretation without copying model coefficients.
    pub fn into_model(self) -> Rc<VpaHypothesis<A>> {
        self.model
    }

    /// Rank of the observation basis at publication, distinct from an explicit state count.
    pub fn rank(&self) -> usize {
        self.rank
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

impl<'k, K: Kernel> TreeHypothesis<LinearTreeAutomaton<'k, K>> {
    /// Check candidate tables and retain the caller-owned mathematical backend.
    ///
    /// # Errors
    /// Returns an error when model shapes, dimensions or coefficients are invalid.
    pub fn new(kernel: &'k K, data: ModelData) -> Result<Self> {
        let model = Model::new(kernel, data)?;
        let rank = model.rank();

        Ok(Self::from_model(model, rank))
    }

    /// Construct the rejecting candidate for an already validated alphabet.
    ///
    /// # Panics
    /// Panics if the alphabet exceeds the checked-model representation contract.
    pub fn zero_with_kernel(alphabet_size: usize, kernel: &'k K) -> Self {
        let model = Model::rejecting(kernel, alphabet_size)
            .expect("the learner alphabet was validated before construction");

        Self::from_model(model, 0)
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
}
