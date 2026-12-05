#![forbid(unsafe_code)]
//! Checked, packed linear algebra over GF(2), without external dependencies.
//!
//! Vectors and matrix dimensions range from zero to 64. Coordinate zero is the
//! least significant packed bit. Every constructor checks its shape and padding;
//! incompatible operations return an [`Error`] instead of silently truncating data.
//! [`MatrixView`] is the same [`Matrix`] type with borrowed slice storage; read-only
//! operations are implemented once for both forms.
//! Row-vector multiplication is [`Matrix::left_mul`]; column-vector multiplication
//! is [`Matrix::mul_vector`]. Gaussian elimination produces reduced row echelon form.
//!
//! ```
//! use gf2::{Matrix, Vector};
//!
//! let matrix = Matrix::from_packed_rows(3, [0b011, 0b110, 0b100])?;
//! let vector = Vector::from_bits(3, 0b101)?;
//! let image = matrix.left_mul(vector)?;
//!
//! assert_eq!(matrix.inverse()?.left_mul(image)?, vector);
//! assert_eq!(matrix.rank(), 3);
//!
//! # Ok::<(), gf2::Error>(())
//! ```

mod error;
mod matrix;
mod vector;

pub use error::{Error, Result};
pub use matrix::{Matrix, MatrixView};
pub use vector::Vector;
