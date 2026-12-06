/// A checked learner input or model-publication error.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// An alphabet or mathematical constraint failed.
    #[error("{0}")]
    Kernel(#[from] kernel::Error),
    /// A mathematical model or prediction input is invalid.
    #[error("{0}")]
    Model(#[from] model::Error),
    /// Invalid configuration; no membership query has been made.
    #[error("invalid learning configuration {field}: {reason}")]
    InvalidLearningConfig {
        /// Configuration field.
        field: &'static str,
        /// Violated constraint.
        reason: &'static str,
    },
    /// A model failed structural or paid-transcript validation.
    #[error("invalid learned model: {reason}")]
    InvalidModel {
        /// Violated invariant.
        reason: &'static str,
    },
}

/// A checked learner result, distinct from a membership answer.
pub type Result<T> = std::result::Result<T, Error>;
