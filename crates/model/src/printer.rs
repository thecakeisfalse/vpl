//! Replaceable presentation of a learned model and its original alphabet.

use crate::{
    ExportLimits, LinearTreeAutomaton, Model, Result as ModelResult, TreeAutomaton, Vpa,
    VpaHypothesis,
};
use kernel::{Alphabet, Kernel};
use std::result::Result;

/// A custom printer receives the selected tree representation and its word interpretation.
/// The alphabet must have the original symbol order. Printing receives no oracle.
pub trait ModelPrinter<S, A: TreeAutomaton> {
    /// Printer-specific error; infallible and application-level printers are allowed.
    type Error;

    /// Render a complete representation without mutating the learned model.
    fn print(
        &self,
        model: &VpaHypothesis<A>,
        alphabet: &Alphabet<S>,
    ) -> Result<String, Self::Error>;
}

/// Default Graphviz printer for the equivalent ordinary deterministic VPA.
#[derive(Clone, Copy, Debug, Default)]
pub struct DotPrinter {
    /// Bounds on the complete concrete automaton, before rendering.
    pub limits: ExportLimits,
}

impl<'k, S: std::fmt::Debug, K: Kernel> ModelPrinter<S, LinearTreeAutomaton<'k, K>> for DotPrinter {
    type Error = crate::Error;

    fn print(&self, model: &Model<'k, K>, alphabet: &Alphabet<S>) -> ModelResult<String> {
        if model.alphabet_size() != alphabet.len() {
            return Err(kernel::Error::AlphabetMismatch {
                expected: model.alphabet_size(),
                actual: alphabet.len(),
            }
            .into());
        }

        self.print_vpa(&Vpa::from_model(model, self.limits)?, alphabet)
    }
}

impl DotPrinter {
    /// Render an already expanded VPA without repeating its expansion.
    /// The original alphabet order is required; expansion limits are not used here.
    pub fn print_vpa<S: std::fmt::Debug>(
        &self,
        automaton: &Vpa,
        alphabet: &Alphabet<S>,
    ) -> ModelResult<String> {
        crate::automaton_display::dot(automaton, alphabet)
    }
}
