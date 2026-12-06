//! Composition root for the standard adapters; the learning use cases inject ports.

use crate::{Learner, LearningConfig, LearningResult, Result};
use kernel::{Alphabet, Word};

impl Default for Learner<'static, kernel::ExactKernel, inference::LinearTreeFactory> {
    fn default() -> Self {
        Self::new(
            &kernel::ExactKernel,
            crate::LinearTreeFactory,
            crate::DirectedSearch,
            crate::Z3Solver::default(),
            crate::EnumeratingExplorer,
            crate::DefaultLocalSearch,
        )
    }
}

/// Learn from an ordered character, string or enum alphabet and membership call.
///
/// Seeds are optional proposals. The learner checks their shape before any membership
/// call, queries epsilon first, and validates positive seed labels in order.
/// All fresh labels use the same query budget. An invalid/rejected seed is
/// reported in the returned seed diagnostics rather than treated as evidence.
/// The function must be pure, stable and total; no equivalence oracle is assumed.
/// The supplied alphabet order must also be used for seeds and predictions.
///
/// ```no_run
/// use engine::{LearningConfig, learn};
/// use kernel::Alphabet;
///
/// let alphabet = Alphabet::new(['a', 'b'])?;
/// let mut membership = |word: &[char]| word.iter().all(|&c| c == 'a');
///
/// let result = learn(&alphabet, &mut membership, &[], &LearningConfig::default())?;
///
/// if let Some(model) = result.model() {
///     let prediction = model.accepts(&alphabet.encode(&['a'])?)?;
///
///     // A prediction of the transcript-checked approximation, not an exactness claim.
///     println!("{prediction}");
/// }
///
/// # Ok::<(), engine::Error>(())
/// ```
pub fn learn<S: Clone>(
    alphabet: &Alphabet<S>,
    oracle: &mut impl FnMut(&[S]) -> bool,
    seeds: &[Word],
    config: &LearningConfig,
) -> Result<LearningResult<model::LinearTreeAutomaton<'static, kernel::ExactKernel>>> {
    Learner::default().learn(alphabet, oracle, seeds, config)
}

/// Learn directly from compact indices without cloning or decoding symbols.
///
/// Each oracle input uses indices smaller than `alphabet_size`. Initial words
/// are checked and charged in input order, with failures retained in diagnostics.
/// No oracle call is made when a seed contains an invalid symbol.
pub fn learn_indices(
    alphabet_size: usize,
    oracle: impl FnMut(&[usize]) -> bool,
    seeds: &[Vec<usize>],
    config: &LearningConfig,
) -> Result<LearningResult<model::LinearTreeAutomaton<'static, kernel::ExactKernel>>> {
    Learner::default().learn_indices(alphabet_size, oracle, seeds, config)
}

#[cfg(test)]
#[path = "defaults_test.rs"]
mod tests;
