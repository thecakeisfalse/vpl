//! Small shared configurations for private engine checks.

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
            hybrid: false,
            hybrid_trace: false,
            adaptive_acq: false,
            wall: Duration::from_secs(10),
        }
    }
}

impl crate::algebra::Hyp {
    pub(crate) fn zero(a: usize) -> Self {
        Self::zero_with_kernel(a, std::rc::Rc::new(kernel::ExactKernel))
    }
}

pub(crate) fn learn_recovery<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    sequential: bool,
    seeds: &[Vec<usize>],
) -> crate::learner::SeededOutcome {
    crate::learner::learn_recovery_with(
        alphabet,
        oracle,
        limits,
        &mut crate::Z3Solver::default(),
        sequential,
        seeds,
        std::rc::Rc::new(::kernel::ExactKernel),
        Box::new(crate::DirectedSearch),
    )
}
