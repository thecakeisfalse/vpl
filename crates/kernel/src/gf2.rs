//! Checked packed linear algebra over GF(2), with row-vector multiplication.
//!
//! Vectors represent algebra coefficients, not call/return/internal labels.
//! `apply(x)` computes the XOR of matrix rows selected by the bits of `x`.

use crate::{Error, Result};
use crate::{MAX_DIMENSION, PACKED_BITS};

/// Scalar product of packed binary vectors.
pub fn dot(x: u64, y: u64) -> bool {
    (x & y).count_ones() % 2 == 1
}

/// XOR of rows selected by the bits of `x`; at most 64 rows can be selected.
pub fn linear_combination(x: u64, rows: &[u64]) -> u64 {
    rows.iter()
        .take(PACKED_BITS)
        .enumerate()
        .fold(0, |result, (i, row)| {
            result ^ if x >> i & 1 != 0 { *row } else { 0 }
        })
}

/// Invert indexed rows over GF(2); dimensions above 63 and singularity are errors.
/// Bits above the row count are not input coordinates and are ignored.
pub fn invert_rows(rows: &[u64]) -> Result<Vec<u64>> {
    let n = rows.len();

    if n > MAX_DIMENSION {
        return Err(Error::DimensionLimit { actual: n });
    }

    let mut rows = rows.to_vec();
    let mut inverse = (0..n).map(|i| 1 << i).collect::<Vec<_>>();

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

    Ok(inverse)
}
