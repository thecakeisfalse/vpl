//! Application use cases over injected mathematical, search and solver ports.

use crate::{LearningConfig, LearningResult, Result, session::run};
use inference::{LinearTreeFactory, LinearTreeLearning};
use kernel::{Alphabet, Kernel, Word};

/// One configured run with replaceable mathematics, word search and role solving.
pub struct Learner<'k, K: Kernel, F> {
    kernel: &'k K,
    tree_learning: F,
    search: Box<dyn crate::CounterexampleSearch>,
    solver: Box<dyn crate::RoleSolver>,
    explorer: Option<Box<dyn crate::Explorer<'k, K> + 'k>>,
    bootstrap: Box<dyn crate::Explorer<'k, K> + 'k>,
}

impl<'k, K: Kernel> Learner<'k, K, LinearTreeFactory> {
    /// Inject mathematics, counterexample search, role solving and cold word search.
    /// Returned models borrow this kernel; the oracle is used only during the run.
    pub fn new(
        kernel: &'k K,
        search: impl crate::CounterexampleSearch + 'static,
        solver: impl crate::RoleSolver + 'static,
        bootstrap: impl crate::Explorer<'k, K> + 'k,
    ) -> Self {
        Self {
            kernel,
            tree_learning: LinearTreeFactory,
            search: Box::new(search),
            solver: Box::new(solver),
            explorer: None,
            bootstrap: Box::new(bootstrap),
        }
    }
}

impl<'k, K: Kernel, F: LinearTreeLearning<'k, K>> Learner<'k, K, F> {
    /// Replace fitting, refinement and checkpoint restoration for the native linear profile.
    /// The factory's associated types enforce compatibility with the VPA coordinator.
    pub fn with_tree_learner<G: LinearTreeLearning<'k, K>>(
        self,
        tree_learning: G,
    ) -> Learner<'k, K, G> {
        Learner {
            kernel: self.kernel,
            tree_learning,
            search: self.search,
            solver: self.solver,
            explorer: self.explorer,
            bootstrap: self.bootstrap,
        }
    }

    /// Install a run-level word explorer; no concrete algorithm is selected by learner.
    pub fn with_explorer(mut self, explorer: impl crate::Explorer<'k, K> + 'k) -> Self {
        self.explorer = Some(Box::new(explorer));
        self
    }

    /// Learn with these ports; membership and resource ownership stay here.
    pub fn learn<S: Clone>(
        self,
        alphabet: &Alphabet<S>,
        oracle: &mut impl FnMut(&[S]) -> bool,
        seeds: &[Word],
        config: &LearningConfig,
    ) -> Result<LearningResult<'k, K>> {
        config.validate(alphabet.len())?;

        for seed in seeds {
            seed.check_alphabet(alphabet.len())?;
        }

        let seeds = seeds
            .iter()
            .map(|seed| seed.as_indices().to_vec())
            .collect::<Vec<_>>();
        let mut decoded = Vec::new();

        self.learn_indices(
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
        )
    }

    /// Run the indexed use case using the selected mathematical implementation.
    pub fn learn_indices(
        mut self,
        alphabet_size: usize,
        oracle: impl FnMut(&[usize]) -> bool,
        seeds: &[Vec<usize>],
        config: &LearningConfig,
    ) -> Result<LearningResult<'k, K>> {
        let limits = config.limits(alphabet_size)?;

        if config.adaptive_acq && self.explorer.is_some() {
            return Err(crate::Error::InvalidLearningConfig {
                field: "explorer",
                reason: "adaptive acquisition requires an exclusive proposal source",
            });
        }

        let seeded = run::learn_recovery_with(
            run::RunInput {
                alphabet: alphabet_size,
                limits,
                sequential: config.sequential,
                seeds,
            },
            oracle,
            run::RunPorts {
                kernel: self.kernel,
                tree_learning: &self.tree_learning,
                role_solver: self.solver.as_mut(),
                strategy: self.search,
                explorer: self.explorer,
                bootstrap: self.bootstrap,
            },
        );

        Ok(LearningResult::from_run(alphabet_size, seeded))
    }
}
