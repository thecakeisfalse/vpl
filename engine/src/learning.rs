//! Compose the learner and adapt symbolic alphabets to indexed membership.

use crate::{LearningConfig, LearningResult, Result, learner};
use kernel::{Alphabet, Word};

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
) -> Result<LearningResult> {
    Learner::default().learn(alphabet, oracle, seeds, config)
}

/// One configured run with replaceable mathematics, word search and role solving.
pub struct Learner {
    kernel: kernel::SharedKernel,
    search: Box<dyn crate::CounterexampleSearch>,
    solver: Box<dyn crate::RoleSolver>,
}

impl Default for Learner {
    fn default() -> Self {
        Self::new(std::rc::Rc::new(kernel::ExactKernel), crate::DirectedSearch)
    }
}

impl Learner {
    /// Inject all mathematical computations, including returned-model prediction.
    pub fn new(
        kernel: kernel::SharedKernel,
        search: impl crate::CounterexampleSearch + 'static,
    ) -> Self {
        Self {
            kernel,
            search: Box::new(search),
            solver: Box::new(crate::Z3Solver::default()),
        }
    }

    /// Replace the role solver without changing kernel, search, or admission logic.
    pub fn with_solver(mut self, solver: impl crate::RoleSolver + 'static) -> Self {
        self.solver = Box::new(solver);
        self
    }

    /// Learn with this implementation; membership and resource ownership stay here.
    pub fn learn<S: Clone>(
        self,
        alphabet: &Alphabet<S>,
        oracle: &mut impl FnMut(&[S]) -> bool,
        seeds: &[Word],
        config: &LearningConfig,
    ) -> Result<LearningResult> {
        learn_with_kernel(
            alphabet,
            oracle,
            seeds,
            config,
            self.kernel,
            self.search,
            self.solver,
        )
    }

    /// Learn directly from indices using the selected mathematical implementation.
    pub fn learn_indices(
        self,
        alphabet_size: usize,
        oracle: impl FnMut(&[usize]) -> bool,
        seeds: &[Vec<usize>],
        config: &LearningConfig,
    ) -> Result<LearningResult> {
        learn_indices_with_kernel(
            alphabet_size,
            oracle,
            seeds,
            config,
            self.kernel,
            self.search,
            self.solver,
        )
    }
}

fn learn_with_kernel<S: Clone>(
    alphabet: &Alphabet<S>,
    oracle: &mut impl FnMut(&[S]) -> bool,
    seeds: &[Word],
    config: &LearningConfig,
    backend: kernel::SharedKernel,
    strategy: Box<dyn crate::CounterexampleSearch>,
    solver: Box<dyn crate::RoleSolver>,
) -> Result<LearningResult> {
    config.validate(alphabet.len())?;

    for seed in seeds {
        seed.check_alphabet(alphabet.len())?;
    }

    let seeds = seeds
        .iter()
        .map(|seed| seed.as_indices().to_vec())
        .collect::<Vec<_>>();

    let mut decoded = Vec::new();

    learn_indices_with_kernel(
        alphabet.len(),
        |indices| {
            decoded.clear();
            decoded.extend(
                indices
                    .iter()
                    .map(|&index| alphabet.symbols()[index].clone()),
            );
            oracle(&decoded)
        },
        &seeds,
        config,
        backend,
        strategy,
        solver,
    )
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
) -> Result<LearningResult> {
    Learner::default().learn_indices(alphabet_size, oracle, seeds, config)
}

fn learn_indices_with_kernel(
    alphabet_size: usize,
    oracle: impl FnMut(&[usize]) -> bool,
    seeds: &[Vec<usize>],
    config: &LearningConfig,
    backend: kernel::SharedKernel,
    strategy: Box<dyn crate::CounterexampleSearch>,
    mut solver: Box<dyn crate::RoleSolver>,
) -> Result<LearningResult> {
    let limits = config.limits(alphabet_size)?;

    let seeded = learner::learn_recovery_with(
        alphabet_size,
        oracle,
        limits,
        solver.as_mut(),
        config.sequential,
        seeds,
        backend,
        strategy,
    );

    Ok(LearningResult::from_engine(alphabet_size, seeded))
}

#[cfg(test)]
#[path = "learning_test.rs"]
mod tests;
