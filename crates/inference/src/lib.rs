#![forbid(unsafe_code)]
//! Typed inference mathematics over a borrowed kernel, independent of learner policy and Z3.

mod basis;
pub mod context_table;
mod error;
pub mod hypothesis;
mod linear_tree_learner;
mod local_automaton;
pub mod local_learning;
mod local_policy;
mod membership;
pub mod rank_certificates;
pub mod role_candidates;
mod roles;
mod term_enumeration;
pub mod tree;
mod tree_learner;

pub use error::{Error, Limit, Result};
pub use local_policy::{
    BracketAnchor, DefaultLocalSearch, LocalGraph, LocalProbe, LocalSearchPolicy,
};
pub use role_candidates::BracketHint;
pub use roles::{
    RoleBound, RoleGuard, RoleProblem, RoleRow, RoleSolver, SolveOutcome, SolverError,
};

pub use basis::{Basis, TermDomain};
pub use linear_tree_learner::{LinearTreeFactory, LinearTreeLearner};
pub use rank_certificates::RankCertificate;
pub use term_enumeration::Cursor as Enumeration;
pub use tree::TermId;
pub use tree_learner::{
    EnumerationStep, FitEvent, FitLimits, Observations, RecoveryAdapter, RefinementKind,
    TermEnumeration, TreeLearner, TreeLearnerFactory, TreeProposal, VpaTreeLearning, propose,
};

#[cfg(test)]
#[path = "recording_kernel_test.rs"]
mod recording_kernel;
