#![forbid(unsafe_code)]
//! Bounded learning from a membership function with inferred visibility roles.
//!
//! Models are checked against all paid observations; this is not an
//! equivalence oracle. The default role solver uses native Z3 bindings.

extern crate serde;

pub(crate) mod acq;
pub(crate) mod acq_memory;
pub(crate) mod acq_protocol;
pub(crate) mod algebra;
mod config;
pub(crate) mod context_search;
pub(crate) mod context_table;
mod counterexamples;
pub(crate) mod cursor;
mod error;
pub(crate) mod guards;
pub(crate) mod learner;
mod learning;
pub(crate) mod local_model;
mod membership;
mod model;
mod result;
pub(crate) mod role_candidates;
mod run_error;
pub(crate) mod search;

pub(crate) mod solver;
pub(crate) mod substitution_grammar;
pub(crate) mod transaction;
pub(crate) mod tree;
mod words;
mod z3;

pub use config::{ConditionalPolicy, LearningConfig};
pub use error::{Error, Result};
pub use guards::Clause as RankCertificate;
pub use learner::{HybridStats, SeedReport, Stats as LearningStats};
pub use learning::{Learner, learn, learn_indices};
pub use model::Model;
pub use run_error::{RunError, StopReason, Termination};

pub use result::{AcquisitionReport, LearningResult};
pub use solver::Metrics as SolverMetrics;
pub use tree::Op as ModelOperation;

pub use counterexamples::{
    CounterexampleSearch, DirectedSearch, FunctionSearch, ProbeKind, Proposal, Publication,
    SearchError, SearchSession, SearchStart, SearchStep, SearchView,
};

pub use solver::{RoleBound, RoleGuard, RoleProblem, RoleSolver, SolveOutcome, SolverError};
pub use z3::Z3Solver;

#[cfg(test)]
#[path = "fixtures_test.rs"]
mod fixtures;

#[cfg(test)]
#[path = "seed_test.rs"]
mod seed_tests;

#[cfg(test)]
#[path = "serialization_test.rs"]
mod serialization_tests;
