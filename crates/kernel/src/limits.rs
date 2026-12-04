//! Bounds shared by the indexed native model and packed binary representation.

/// Largest supported dimension; keeps `(1 << dimension) - 1` representable.
pub const MAX_DIMENSION: usize = gf2::Vector::CAPACITY - 1;

/// Alphabet bound of the native model, role solver and exact count constraints.
pub const MAX_ALPHABET_SIZE: usize = 64;
