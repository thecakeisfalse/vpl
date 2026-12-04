/// A finite expansion could not fit its explicit output budget.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ExportError {
    /// Another control state is necessary.
    #[error("VPA export exceeds the state limit {limit}")]
    StateLimit {
        /// Configured state limit.
        limit: usize,
    },
    /// Another transition is necessary.
    #[error("VPA export exceeds the transition limit {limit}")]
    TransitionLimit {
        /// Configured transition limit.
        limit: usize,
    },
}

/// An invalid model, prediction input or concrete export.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Alphabet validation or a mathematical operation failed.
    #[error("{0}")]
    Kernel(#[from] kernel::Error),
    /// The proposed coefficient tables are not a valid representation.
    #[error("invalid model: {reason}")]
    InvalidModel {
        /// Violated representation invariant.
        reason: &'static str,
    },
    /// No such operation belongs to this model's inferred signature.
    #[error("operation {operation:?} does not belong to this model")]
    UnknownOperation {
        /// Requested operation.
        operation: crate::ModelOperation,
    },
    /// A constructor received the wrong number of children.
    #[error("operation {operation:?} expects {expected} children, received {actual}")]
    InvalidArity {
        /// Constructor being evaluated.
        operation: crate::ModelOperation,
        /// Required arity.
        expected: usize,
        /// Supplied child count.
        actual: usize,
    },
    /// A packed operand has coefficients beyond its declared input dimension.
    #[error("operand {input} exceeds its dimension for {operation:?}")]
    InvalidOperand {
        /// Requested operation.
        operation: crate::ModelOperation,
        /// Zero-based argument index.
        input: usize,
    },
    /// A complete concrete expansion exceeded its output budget.
    #[error("{0}")]
    Export(#[from] crate::ExportError),
}

/// The result of constructing, evaluating or exporting a model.
pub type Result<T> = std::result::Result<T, Error>;
