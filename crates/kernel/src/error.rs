/// A checked input or mathematical resource error, never a membership answer.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Two alphabet entries compare equal.
    #[error("duplicate alphabet symbol at {second} (first at {first})")]
    DuplicateSymbol {
        /// Position of the first occurrence.
        first: usize,
        /// Position of the repeated entry.
        second: usize,
    },
    /// A word contains an element outside the supplied alphabet.
    #[error("unknown symbol at word position {position}")]
    UnknownSymbol {
        /// Position in the word.
        position: usize,
    },
    /// An encoded word and consumer have different alphabet sizes.
    #[error("expected alphabet size {expected}, got {actual}")]
    AlphabetMismatch {
        /// Size required by the consumer.
        expected: usize,
        /// Size used to encode the word.
        actual: usize,
    },
    /// The count kernel supports at most 64 alphabet entries.
    #[error("alphabet size {actual} exceeds limit 64")]
    AlphabetLimit {
        /// Requested size.
        actual: usize,
    },
    /// An exact rational intermediate does not fit in i128.
    #[error("exact rational arithmetic exceeds i128")]
    ArithmeticLimit,
    /// The GF(2) representation supports dimensions at most 63.
    #[error("dimension {actual} exceeds limit 63")]
    DimensionLimit {
        /// Requested dimension.
        actual: usize,
    },
    /// A checked vector or matrix operation rejected its operands.
    #[error("{0}")]
    LinearAlgebra(#[source] gf2::Error),
    /// A square matrix has no inverse over GF(2).
    #[error("singular GF(2) matrix")]
    SingularMatrix,
}

/// A checked result used throughout the library.
pub type Result<T> = std::result::Result<T, Error>;

impl From<gf2::Error> for Error {
    fn from(source: gf2::Error) -> Self {
        match source {
            gf2::Error::SingularMatrix => Self::SingularMatrix,
            other => Self::LinearAlgebra(other),
        }
    }
}
