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

pub(crate) fn learn_recovery<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    sequential: bool,
    seeds: &[Vec<usize>],
) -> crate::session::run::SeededOutcome<'static, kernel::ExactKernel> {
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
            role_solver: &mut crate::Z3Solver::default(),
            strategy: Box::new(crate::DirectedSearch),
            explorer: None,
            bootstrap: Box::new(crate::EnumeratingExplorer),
        },
    )
}
