//! Bounds shared by the indexed native model and packed binary representation.

/// Number of coefficient bits in one packed row.
pub const PACKED_BITS: usize = u64::BITS as usize;

/// Largest supported dimension; keeps `(1 << dimension) - 1` representable.
pub const MAX_DIMENSION: usize = PACKED_BITS - 1;

/// Alphabet bound of the native model, role solver and exact count constraints.
pub const MAX_ALPHABET_SIZE: usize = 64;
