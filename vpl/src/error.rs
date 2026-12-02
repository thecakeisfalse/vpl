use std::fmt;

/// A checked input or mathematical resource error, never a membership answer.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// Two alphabet entries compare equal.
    DuplicateSymbol {
        /// Position of the first occurrence.
        first: usize,
        /// Position of the repeated entry.
        second: usize,
    },
    /// A word contains an element outside the supplied alphabet.
    UnknownSymbol {
        /// Position in the word.
        position: usize,
    },
    /// An encoded word and consumer have different alphabet sizes.
    AlphabetMismatch {
        /// Size required by the consumer.
        expected: usize,
        /// Size used to encode the word.
        actual: usize,
    },
    /// R01's count kernel supports at most 64 alphabet entries.
    AlphabetLimit {
        /// Requested size.
        actual: usize,
    },
    /// An exact rational intermediate does not fit in i128.
    ArithmeticLimit,
    /// R01's GF(2) representation supports dimensions at most 63.
    DimensionLimit {
        /// Requested dimension.
        actual: usize,
    },
    /// Algebraic inputs have incompatible dimensions.
    DimensionMismatch {
        /// Required dimension or row count.
        expected: usize,
        /// Supplied dimension or row count.
        actual: usize,
    },
    /// A packed vector has nonzero bits above its declared dimension.
    InvalidVector,
    /// A square matrix has no inverse over GF(2).
    SingularMatrix,
    /// Invalid public learner configuration; no oracle has been called.
    InvalidLearningConfig {
        /// Configuration field with an invalid value.
        field: &'static str,
        /// Constraint the supplied value violates.
        reason: &'static str,
    },
    /// Internal learner output failed validation before model publication.
    InvalidModel {
        /// Failed structural or paid-transcript invariant.
        reason: &'static str,
    },
}

/// A checked result used throughout the library.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateSymbol { first, second } => {
                write!(
                    f,
                    "duplicate alphabet symbol at {second} (first at {first})"
                )
            }
            Self::UnknownSymbol { position } => {
                write!(f, "unknown symbol at word position {position}")
            }
            Self::AlphabetMismatch { expected, actual } => {
                write!(f, "expected alphabet size {expected}, got {actual}")
            }
            Self::AlphabetLimit { actual } => {
                write!(f, "alphabet size {actual} exceeds R01 limit 64")
            }
            Self::ArithmeticLimit => f.write_str("exact rational arithmetic exceeds i128"),
            Self::DimensionLimit { actual } => write!(f, "dimension {actual} exceeds R01 limit 63"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "expected dimension {expected}, got {actual}")
            }
            Self::InvalidVector => f.write_str("vector contains bits outside its dimension"),
            Self::SingularMatrix => f.write_str("singular GF(2) matrix"),
            Self::InvalidLearningConfig { field, reason } => {
                write!(f, "invalid learning configuration {field}: {reason}")
            }
            Self::InvalidModel { reason } => write!(f, "invalid learned model: {reason}"),
        }
    }
}

impl std::error::Error for Error {}
