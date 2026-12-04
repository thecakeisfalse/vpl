//! Bounds shared by the indexed native model and packed binary representation.

/// Largest supported dimension; keeps `(1 << dimension) - 1` representable.
pub const MAX_DIMENSION: usize = gf2::Vector::CAPACITY - 1;
