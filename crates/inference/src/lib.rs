#![forbid(unsafe_code)]
//! Typed inference mathematics over a borrowed kernel, independent of learner policy and Z3.

mod basis;
pub mod context_table;
mod error;
pub mod hypothesis;
mod linear_tree_learner;
pub mod local_model;
mod membership;
pub mod rank_certificates;
pub mod role_candidates;
mod roles;
mod term_enumeration;
pub mod tree;
mod tree_learner;

pub use error::{Error, Limit};
pub use roles::{RoleBound, RoleGuard, RoleProblem, RoleSolver, SolveOutcome, SolverError};

pub use basis::Basis;
pub use linear_tree_learner::{
    Enumeration, LinearTreeFactory, LinearTreeLearner, LinearTreeLearning, RankCertificate,
};
pub use tree_learner::{
    EnumerationStep, FitEvent, FitLimits, Observations, RefinementKind, TermDomain,
    TermEnumeration, TreeLearner, TreeLearnerFactory, TreeProposal, propose,
};

#[cfg(test)]
#[path = "recording_kernel_test.rs"]
mod recording_kernel;
