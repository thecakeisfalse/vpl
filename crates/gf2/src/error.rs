use std::{
    error::Error as StdError,
    fmt::{Display, Formatter, Result as FmtResult},
};

/// A checked representation, shape or mathematical failure.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A vector or matrix axis exceeds the packed capacity.
    DimensionLimit {
        /// Requested dimension.
        actual: usize,
    },
    /// An operand does not have the required vector length or matrix axis.
    DimensionMismatch {
        /// Required dimension.
        expected: usize,
        /// Supplied dimension.
        actual: usize,
    },
    /// Packed coefficients extend beyond the declared vector length.
    NonzeroPadding {
        /// Number of meaningful coefficients.
        dimension: usize,
    },
    /// A coordinate is outside its vector or matrix axis.
    IndexOutOfBounds {
        /// Requested coordinate.
        index: usize,
        /// Number of coordinates on the axis.
        length: usize,
    },
    /// An inverse was requested for a rectangular matrix.
    NonSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        columns: usize,
    },
    /// A square matrix has no inverse over GF(2).
    SingularMatrix,
}

impl Display for Error {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::DimensionLimit { actual } => write!(formatter, "dimension {actual} exceeds 64"),
            Self::DimensionMismatch { expected, actual } => {
                write!(formatter, "expected dimension {expected}, got {actual}")
            }
            Self::NonzeroPadding { dimension } => {
                write!(formatter, "coefficients exceed dimension {dimension}")
            }
            Self::IndexOutOfBounds { index, length } => {
                write!(formatter, "index {index} is outside length {length}")
            }
            Self::NonSquare { rows, columns } => {
                write!(formatter, "matrix shape {rows} by {columns} is not square")
            }
            Self::SingularMatrix => formatter.write_str("singular GF(2) matrix"),
        }
    }
}

impl StdError for Error {}

/// The result of a checked GF(2) operation.
pub type Result<T> = std::result::Result<T, Error>;
