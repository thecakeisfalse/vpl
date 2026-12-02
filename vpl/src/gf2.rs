//! Checked packed linear algebra over GF(2), preserving R01's row convention.
//!
//! Vectors represent algebra coefficients, not call/return/internal labels.
//! `apply(x)` computes the XOR of matrix rows selected by the bits of `x`.

use crate::{Error, Result};

/// A packed vector whose bits above its declared dimension are zero.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BinaryVector {
    dimension: usize,
    bits: u64,
}

impl BinaryVector {
    /// Validate a packed vector. Dimensions 0 through 63 are supported.
    pub fn new(dimension: usize, bits: u64) -> Result<Self> {
        check_dimension(dimension)?;
        if bits >> dimension != 0 {
            return Err(Error::InvalidVector);
        }
        Ok(Self { dimension, bits })
    }

    /// Number of coordinates.
    pub fn dimension(self) -> usize {
        self.dimension
    }

    /// Packed coefficients, with coordinate zero in the least significant bit.
    pub fn bits(self) -> u64 {
        self.bits
    }

    /// Scalar product modulo two.
    pub fn dot(self, other: Self) -> Result<bool> {
        check_equal(self.dimension, other.dimension)?;
        Ok((self.bits & other.bits).count_ones() % 2 == 1)
    }

    /// Vector addition modulo two.
    pub fn xor(self, other: Self) -> Result<Self> {
        check_equal(self.dimension, other.dimension)?;
        Ok(Self {
            dimension: self.dimension,
            bits: self.bits ^ other.bits,
        })
    }
}

/// A square binary matrix stored as packed rows.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BinaryMatrix {
    dimension: usize,
    rows: Vec<u64>,
}

impl BinaryMatrix {
    /// Validate the shape and high bits of all rows.
    pub fn new(dimension: usize, rows: Vec<u64>) -> Result<Self> {
        check_dimension(dimension)?;
        check_equal(dimension, rows.len())?;
        for &bits in &rows {
            BinaryVector::new(dimension, bits)?;
        }
        Ok(Self { dimension, rows })
    }

    /// Construct the identity matrix (including the empty identity).
    pub fn identity(dimension: usize) -> Result<Self> {
        check_dimension(dimension)?;
        Ok(Self {
            dimension,
            rows: (0..dimension).map(|i| 1 << i).collect(),
        })
    }

    /// Number of rows and columns.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Packed rows, in coordinate order.
    pub fn rows(&self) -> &[u64] {
        &self.rows
    }

    /// Multiply a row vector by this matrix.
    pub fn apply(&self, vector: BinaryVector) -> Result<BinaryVector> {
        check_equal(self.dimension, vector.dimension)?;
        let bits = self.rows.iter().enumerate().fold(0, |result, (i, row)| {
            result ^ if vector.bits >> i & 1 != 0 { *row } else { 0 }
        });
        Ok(BinaryVector {
            dimension: self.dimension,
            bits,
        })
    }

    /// Exact Gauss-Jordan inversion. Singularity is a mathematical error.
    pub fn inverse(&self) -> Result<Self> {
        let n = self.dimension;
        let mut rows = self.rows.clone();
        let mut inverse = Self::identity(n)?.rows;
        for column in 0..n {
            let pivot = (column..n)
                .find(|&i| rows[i] >> column & 1 != 0)
                .ok_or(Error::SingularMatrix)?;
            rows.swap(column, pivot);
            inverse.swap(column, pivot);
            for i in 0..n {
                if i != column && rows[i] >> column & 1 != 0 {
                    rows[i] ^= rows[column];
                    inverse[i] ^= inverse[column];
                }
            }
        }
        Ok(Self {
            dimension: n,
            rows: inverse,
        })
    }
}

fn check_dimension(actual: usize) -> Result<()> {
    if actual > 63 {
        return Err(Error::DimensionLimit { actual });
    }
    Ok(())
}

fn check_equal(expected: usize, actual: usize) -> Result<()> {
    if expected != actual {
        return Err(Error::DimensionMismatch { expected, actual });
    }
    Ok(())
}
