//! Small shared configurations for private learner checks.

use crate::ConditionalPolicy;
use crate::{LearningConfig, config::Limits};
use std::time::Duration;

pub(crate) fn tiny_config() -> LearningConfig {
    LearningConfig {
        mq: 1,
        nodes: 100,
        polls: 1000,
        word: 4,
        height: 8,
        workers: Some(1),
        live_workers: 1,
        ..LearningConfig::default()
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            mq: 2000,
            symbols: 512000,
            polls: 200000,
            nodes: 100000,
            word: 256,
            height: 256,
            rank: 32,
            workers: 9,
            live_workers: 9,
            conditional: ConditionalPolicy::Disabled,
            transplant: false,
            adaptive_acq: false,
            wall: Duration::from_secs(10),
        }
    }
}

pub(crate) fn learner() -> crate::Learner<'static, kernel::ExactKernel, inference::LinearTreeFactory>
{
    crate::Learner::new(
        &kernel::ExactKernel,
        crate::LinearTreeFactory,
        crate::DirectedSearch,
        role_solver(),
        crate::EnumeratingExplorer,
        crate::DefaultLocalSearch,
    )
}

#[cfg(feature = "z3")]
pub(crate) fn role_solver() -> impl crate::RoleSolver {
    crate::Z3Solver::default()
}

#[cfg(not(feature = "z3"))]
pub(crate) fn role_solver() -> impl crate::RoleSolver {
    struct UnknownSolver;

    impl crate::RoleSolver for UnknownSolver {
        fn solve(
            &mut self,
            problem: &crate::RoleProblem<'_>,
        ) -> Result<crate::SolveOutcome, crate::SolverError> {
            problem.validate()?;
            Ok(crate::SolveOutcome::Unknown("fixture fallback".into()))
        }
    }

    UnknownSolver
}

pub(crate) fn learn_recovery<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    sequential: bool,
    seeds: &[Vec<usize>],
) -> crate::session::run::Outcome<model::LinearTreeAutomaton<'static, kernel::ExactKernel>> {
    crate::session::run::learn_recovery_with(
        crate::session::run::RunInput {
            alphabet,
            limits,
            sequential,
            seeds,
        },
        oracle,
        crate::session::run::RunPorts {
            kernel: &kernel::ExactKernel,
            tree_learning: &inference::LinearTreeFactory,
            role_solver: &mut role_solver(),
            strategy: Box::new(crate::DirectedSearch),
            local_search: Box::new(crate::DefaultLocalSearch),
            explorer: None,
            bootstrap: Box::new(crate::EnumeratingExplorer),
        },
    )
}

pub(crate) fn rejecting(
    alphabet_size: usize,
) -> inference::hypothesis::Hyp<'static, kernel::ExactKernel> {
    let model = model::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, alphabet_size)
        .and_then(|automaton| {
            model::Model::from_automaton(vec![kernel::Role::Internal; alphabet_size], automaton)
        })
        .expect("fixture alphabets have a representable model signature");

    inference::hypothesis::Hyp::from_model(model, 0)
}
