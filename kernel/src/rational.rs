//! Private checked rationals for the exact positive visibility kernel.

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Rational {
    pub(crate) numerator: i128,
    pub(crate) denominator: i128,
}

impl Rational {
    pub(crate) const ZERO: Self = Self::integer(0);

    pub(crate) const fn integer(numerator: i128) -> Self {
        Self {
            numerator,
            denominator: 1,
        }
    }

    pub(crate) fn new(mut numerator: i128, mut denominator: i128) -> Result<Self> {
        if denominator == 0 {
            return Err(Error::ArithmeticLimit);
        }

        if denominator < 0 {
            numerator = numerator.checked_neg().ok_or(Error::ArithmeticLimit)?;
            denominator = denominator.checked_neg().ok_or(Error::ArithmeticLimit)?;
        }

        // The gcd is at most the positive denominator, hence fits in i128.
        let divisor = gcd(numerator.unsigned_abs(), denominator as u128) as i128;

        Ok(Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        })
    }

    pub(crate) fn neg(self) -> Result<Self> {
        Ok(Self {
            numerator: self.numerator.checked_neg().ok_or(Error::ArithmeticLimit)?,
            denominator: self.denominator,
        })
    }

    pub(crate) fn add(self, other: Self) -> Result<Self> {
        let divisor = gcd(self.denominator as u128, other.denominator as u128) as i128;

        let left = self
            .numerator
            .checked_mul(other.denominator / divisor)
            .ok_or(Error::ArithmeticLimit)?;

        let right = other
            .numerator
            .checked_mul(self.denominator / divisor)
            .ok_or(Error::ArithmeticLimit)?;

        Self::new(
            left.checked_add(right).ok_or(Error::ArithmeticLimit)?,
            self.denominator
                .checked_mul(other.denominator / divisor)
                .ok_or(Error::ArithmeticLimit)?,
        )
    }

    pub(crate) fn sub(self, other: Self) -> Result<Self> {
        self.add(other.neg()?)
    }

    pub(crate) fn mul(self, other: Self) -> Result<Self> {
        let left = gcd(self.numerator.unsigned_abs(), other.denominator as u128) as i128;
        let right = gcd(other.numerator.unsigned_abs(), self.denominator as u128) as i128;

        Self::new(
            (self.numerator / left)
                .checked_mul(other.numerator / right)
                .ok_or(Error::ArithmeticLimit)?,
            (self.denominator / right)
                .checked_mul(other.denominator / left)
                .ok_or(Error::ArithmeticLimit)?,
        )
    }

    pub(crate) fn div(self, other: Self) -> Result<Self> {
        self.mul(Self::new(other.denominator, other.numerator)?)
    }
}

/// Greatest common divisor; `gcd(0, 0)` is zero.
pub fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

#[cfg(test)]
#[path = "rational_test.rs"]
mod tests;
