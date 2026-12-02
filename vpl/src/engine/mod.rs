//! Private materialized R01 implementation, with original algorithm policy.
//!
//! This module is deliberately internal. The public learning API validates
//! inputs and exposes checked models; no research build-time rewriting is used.
// The R01 telemetry schema is retained verbatim; public wrappers document it.
#![allow(dead_code, missing_docs)]
// Keep R01's index-based scheduling and mathematical tables literal during the
// port. Iterator rewrites, argument bundles, and type aliases would obscure the
// correspondence without changing the engine's behavior or resource policy.
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]
pub(crate) mod acquisition;
pub(crate) mod algebra;
pub(crate) mod common;
pub(crate) mod context_search;
pub(crate) mod context_table;
pub(crate) mod cursor;
pub(crate) mod factor_table;
pub(crate) mod guards;
pub(crate) mod kernel;
pub(crate) mod learner;
pub(crate) mod local_model;
pub(crate) mod pipe;
pub(crate) mod process_group;
pub(crate) mod role_candidates;
pub(crate) mod search;
pub(crate) mod seed_file;
#[cfg(test)]
mod seed_tests;
pub(crate) mod solver;
pub(crate) mod substitution_grammar;
pub(crate) mod transaction;
pub(crate) mod tree;
