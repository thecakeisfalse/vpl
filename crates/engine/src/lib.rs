#![forbid(unsafe_code)]
//! Bounded learning from a membership function with inferred visibility roles.
//!
//! Models are checked against all paid observations; this is not an
//! equivalence oracle. The default `z3` feature provides native Z3 bindings and
//! convenience entry points. Disable default features to inject only your own ports.

mod config;
#[cfg(feature = "z3")]
mod defaults;
mod error;
mod learner;
mod result;
mod run_error;
mod session;
mod solver;

pub use config::{ConditionalPolicy, LearningConfig};
#[cfg(feature = "z3")]
pub use defaults::{learn, learn_indices};
pub use error::{Error, Result};
pub use inference::{
    BracketAnchor, BracketHint, DefaultLocalSearch, LocalGraph, LocalProbe, LocalSearchPolicy,
    RankCertificate,
};
pub use inference::{Error as InferenceError, Limit as InferenceLimit};
pub use inference::{
    LinearTreeFactory, LinearTreeLearner, TreeLearner, TreeLearnerFactory, VpaTreeLearning,
};
pub use inference::{TermDomain, TermId};
pub use learner::Learner;
pub use run_error::{RunError, StopReason, Termination};
pub use session::Stats as LearningStats;
pub use session::bootstrap::SeedReport;

pub use result::LearningResult;
pub use session::run::SlotSummary;
pub use solver::Metrics as SolverMetrics;

pub use inference::{
    RoleBound, RoleGuard, RoleProblem, RoleRow, RoleSolver, SolveOutcome, SolverError,
};
pub use search::{
    CounterexampleSearch, DirectedSearch, EnumeratingExplorer, Error as SearchError,
    ExplorationCorpus, ExplorationEvent, ExplorationFeedback, ExplorationSession, ExplorationStart,
    ExplorationStats, Explorer, FunctionSearch, HybridExplorer, ModelSnapshot, ProbeKind, Proposal,
    Publication, SearchSession, SearchStart, SearchStep, SearchView,
};
#[cfg(feature = "z3")]
pub use solver::z3::Z3Solver;

#[cfg(test)]
#[path = "fixtures_test.rs"]
mod fixtures;

#[cfg(test)]
#[path = "seed_test.rs"]
mod seed_tests;

#[cfg(test)]
#[path = "serialization_test.rs"]
mod serialization_tests;
