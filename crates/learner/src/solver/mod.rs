//! Native role solving and learner-owned call accounting.

pub(crate) mod z3;

pub(crate) use inference::{RoleProblem, RoleSolver, SolveOutcome, SolverError};

/// Solver-adapter calls and elapsed time, measured by the learner.
#[derive(Default, Debug)]
pub struct Metrics {
    /// Number of calls, including errors and Unknown results.
    pub calls: usize,
    /// Total adapter time in microseconds, including construction and solving.
    pub micros: u128,
}
