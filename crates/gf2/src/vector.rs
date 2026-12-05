use crate::{Error, Result as Gf2Result};
use std::fmt::{Display, Formatter, Result as FmtResult};

/// A binary vector with explicit length, packed into one machine-independent u64.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Vector {
    pub(crate) length: usize,
    pub(crate) bits: u64,
}

impl Vector {
    /// Maximum supported number of coefficients.
    pub const CAPACITY: usize = u64::BITS as usize;

    /// Construct a vector from low-bit-first packed coefficients.
    ///
    /// # Errors
    /// Rejects dimensions above capacity and nonzero bits beyond the declared length.
    pub fn from_bits(length: usize, bits: u64) -> Gf2Result<Self> {
        check_dimension(length)?;

        if bits & !mask(length) != 0 {
            return Err(Error::NonzeroPadding { dimension: length });
        }

        Ok(Self { length, bits })
    }

    /// Construct an all-zero vector of the requested length.
    ///
    /// # Errors
    /// Rejects a length above capacity.
    pub fn zeros(length: usize) -> Gf2Result<Self> {
        Self::from_bits(length, 0)
    }

    /// Construct the unit vector with the specified coefficient set.
    ///
    /// # Errors
    /// Rejects an unsupported length or an out-of-range coordinate.
    pub fn basis(length: usize, index: usize) -> Gf2Result<Self> {
        let mut vector = Self::zeros(length)?;

        vector.set(index, true)?;
        Ok(vector)
    }

    /// Number of meaningful coefficients.
    pub fn len(self) -> usize {
        self.length
    }

    /// Whether the vector has no coordinates.
    pub fn is_empty(self) -> bool {
        self.length == 0
    }

    /// Low-bit-first coefficients for interchange with packed storage.
    pub fn bits(self) -> u64 {
        self.bits
    }

    /// Whether every coefficient is zero.
    pub fn is_zero(self) -> bool {
        self.bits == 0
    }

    /// Read a coordinate, returning None outside the vector.
    pub fn get(self, index: usize) -> Option<bool> {
        (index < self.length).then(|| self.bits >> index & 1 != 0)
    }

    /// Set one coefficient without changing the vector length.
    ///
    /// # Errors
    /// Rejects an out-of-range coordinate without modifying the vector.
    pub fn set(&mut self, index: usize, value: bool) -> Gf2Result<()> {
        if index >= self.length {
            return Err(Error::IndexOutOfBounds {
                index,
                length: self.length,
            });
        }

        let bit = 1u64 << index;

        self.bits = if value {
            self.bits | bit
        } else {
            self.bits & !bit
        };
        Ok(())
    }

    /// Iterate over coefficients in increasing coordinate order.
    pub fn iter(self) -> impl ExactSizeIterator<Item = bool> + DoubleEndedIterator {
        (0..self.length).map(move |index| self.bits >> index & 1 != 0)
    }

    /// Add equally sized vectors over GF(2).
    ///
    /// # Errors
    /// Rejects a vector of a different length.
    pub fn xor(self, other: Self) -> Gf2Result<Self> {
        check_length(self.length, other.length)?;
        Ok(Self {
            length: self.length,
            bits: self.bits ^ other.bits,
        })
    }

    /// Compute the scalar product modulo two.
    ///
    /// # Errors
    /// Rejects a vector of a different length.
    pub fn dot(self, other: Self) -> Gf2Result<bool> {
        check_length(self.length, other.length)?;
        Ok((self.bits & other.bits).count_ones() % 2 == 1)
    }
}

impl Display for Vector {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.write_str("[")?;

        for (index, value) in self.iter().enumerate() {
            if index > 0 {
                formatter.write_str(" ")?;
            }

            write!(formatter, "{}", u8::from(value))?;
        }

        formatter.write_str("]")
    }
}

pub(crate) fn check_dimension(dimension: usize) -> Gf2Result<()> {
    if dimension > Vector::CAPACITY {
        return Err(Error::DimensionLimit { actual: dimension });
    }
    Ok(())
}

pub(crate) fn check_length(expected: usize, actual: usize) -> Gf2Result<()> {
    if actual != expected {
        return Err(Error::DimensionMismatch { expected, actual });
    }
    Ok(())
}

pub(crate) fn mask(length: usize) -> u64 {
    if length == Vector::CAPACITY {
        u64::MAX
    } else {
        (1u64 << length) - 1
    }
}

#[cfg(test)]
#[path = "vector_test.rs"]
mod tests;
