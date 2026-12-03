#![forbid(unsafe_code)]
//! Typed inference mathematics over a borrowed kernel, independent of learner policy and Z3.

mod basis;
pub mod context_table;
mod error;
pub mod hypothesis;
pub mod local_model;
mod membership;
pub mod rank_certificates;
pub mod role_candidates;
mod roles;
mod term_enumeration;
pub mod tree;

pub use error::{Error, Limit};
pub use roles::{RoleBound, RoleGuard, RoleProblem, RoleSolver, SolveOutcome, SolverError};

pub use basis::{
    Basis, Enumeration, EnumerationStep, FitEvent, FitLimits, Observations, RankCertificate,
    RefinementKind, TermDomain,
};

#[cfg(test)]
#[path = "recording_kernel_test.rs"]
mod recording_kernel;
