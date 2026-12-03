//! Replaceable presentation of a learned model and its original alphabet.

use crate::{ExportLimits, Model, Result, Vpa};
use kernel::{Alphabet, Kernel};

/// A custom printer may use either the linear model or its concrete VPA export.
/// The alphabet must have the original symbol order. Printing receives no oracle.
pub trait ModelPrinter<S, K: Kernel> {
    /// Printer-specific error; infallible and application-level printers are allowed.
    type Error;

    /// Render a complete representation without mutating the learned model.
    fn print(
        &self,
        model: &Model<'_, K>,
        alphabet: &Alphabet<S>,
    ) -> std::result::Result<String, Self::Error>;
}

/// Default Graphviz printer for the equivalent ordinary deterministic VPA.
#[derive(Clone, Copy, Debug, Default)]
pub struct DotPrinter {
    /// Bounds on the complete concrete automaton, before rendering.
    pub limits: ExportLimits,
}

impl<S: std::fmt::Debug, K: Kernel> ModelPrinter<S, K> for DotPrinter {
    type Error = crate::Error;

    fn print(&self, model: &Model<'_, K>, alphabet: &Alphabet<S>) -> crate::Result<String> {
        if model.alphabet_size() != alphabet.len() {
            return Err(kernel::Error::AlphabetMismatch {
                expected: model.alphabet_size(),
                actual: alphabet.len(),
            }
            .into());
        }

        self.print_vpa(&model.to_vpa(self.limits)?, alphabet)
    }
}

impl DotPrinter {
    /// Render an already expanded VPA without repeating its expansion.
    /// The original alphabet order is required; expansion limits are not used here.
    pub fn print_vpa<S: std::fmt::Debug>(
        &self,
        automaton: &Vpa,
        alphabet: &Alphabet<S>,
    ) -> crate::Result<String> {
        crate::automaton_display::dot(automaton, alphabet)
    }
}

impl<K: Kernel> Model<'_, K> {
    /// Render through the default DOT printer with bounded concrete expansion.
    /// The original alphabet order is required.
    pub fn display<S: std::fmt::Debug>(&self, alphabet: &Alphabet<S>) -> Result<String> {
        self.print_with(alphabet, &crate::DotPrinter::default())
    }

    /// Use a custom printer, preserving its own output error type.
    pub fn print_with<S, P: crate::ModelPrinter<S, K> + ?Sized>(
        &self,
        alphabet: &Alphabet<S>,
        printer: &P,
    ) -> std::result::Result<String, P::Error> {
        printer.print(self, alphabet)
    }
}
