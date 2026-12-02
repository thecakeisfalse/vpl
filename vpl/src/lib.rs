//! Inductive inference of visibly pushdown languages from membership calls.
//!
//! The practical R01 learner infers symbol roles and a bounded candidate model.
//! Returned models are approximations checked against paid observations;
//! the library does not manufacture an equivalence oracle. Mathematical
//! visibility constraints and GF(2) primitives are also available separately.
//! Symbols have no prescribed call/return/internal roles on input.
//!
//! ```
//! use vpl::{Alphabet, VisibilityKernel, RoleStep};
//!
//! let alphabet = Alphabet::new(['(', ')', 'x'])?;
//! let positive = alphabet.encode(&['(', 'x', ')'])?;
//! let mut kernel = VisibilityKernel::new(alphabet.len())?;
//! kernel.observe_positive(&positive)?;
//! let mut search = kernel.candidates();
//! loop {
//!     match search.step()? {
//!         RoleStep::Candidate(partition) => {
//!             // Count equations alone do not ensure balanced prefixes.
//!             if partition.is_well_matched(&positive)? {
//!                 break;
//!             }
//!         }
//!         RoleStep::NonTernary => continue,
//!         RoleStep::Exhausted => break,
//!     }
//! }
//! # Ok::<(), vpl::Error>(())
//! ```

mod alphabet;
mod error;
pub mod gf2;
mod rational;
mod visibility;

pub use alphabet::{Alphabet, Word};
pub use error::{Error, Result};
pub use visibility::{Partition, Role, RoleCandidates, RoleStep, VisibilityKernel};

#[cfg(unix)]
mod engine;

/// Entry point of the compatibility query/answer transport binary.
#[cfg(unix)]
#[doc(hidden)]
pub fn run_pipe() {
    engine::pipe::main();
}

#[cfg(unix)]
mod learning;
#[cfg(unix)]
pub use learning::{
    AcquisitionReport, HybridStats, LearningConfig, LearningResult, LearningStats, Model,
    ModelOperation, RankCertificate, SeedReport, SolverMetrics, learn, learn_indices,
};
