use crate::vector::{check_dimension, check_length, mask};
use crate::{Error, Result, Vector};
use std::fmt;

/// A checked row-packed binary matrix with dimensions up to 64 by 64.
/// The default storage owns its coefficients; [`MatrixView`] borrows a slice.
/// All read-only operations share the same implementation for either storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Matrix<S = Vec<u64>> {
    columns: usize,
    rows: S,
}

/// An immutable borrowed matrix; copying the view never copies coefficients.
pub type MatrixView<'a> = Matrix<&'a [u64]>;

impl Default for Matrix {
    fn default() -> Self {
        Self {
            columns: 0,
            rows: Vec::new(),
        }
    }
}

impl Matrix {
    /// Construct a matrix from packed rows, preserving their order.
    ///
    /// # Errors
    /// Rejects unsupported dimensions or coefficients outside the declared columns.
    pub fn from_packed_rows(columns: usize, rows: impl IntoIterator<Item = u64>) -> Result<Self> {
        check_dimension(columns)?;

        let mut packed = Vec::new();

        for row in rows {
            check_dimension(packed.len() + 1)?;
            Vector::from_bits(columns, row)?;
            packed.push(row);
        }

        Ok(Self {
            columns,
            rows: packed,
        })
    }

    /// Construct a matrix from equally sized row vectors.
    /// The column count remains explicit even when there are no rows.
    ///
    /// # Errors
    /// Rejects unsupported dimensions or a row with a different vector length.
    pub fn from_rows(columns: usize, rows: impl IntoIterator<Item = Vector>) -> Result<Self> {
        let mut matrix = Self::zeros(0, columns)?;

        for row in rows {
            check_dimension(matrix.rows.len() + 1)?;
            check_length(columns, row.len())?;
            matrix.rows.push(row.bits());
        }

        Ok(matrix)
    }

    /// Construct a zero matrix, including empty rectangular shapes.
    ///
    /// # Errors
    /// Rejects an axis larger than capacity.
    pub fn zeros(rows: usize, columns: usize) -> Result<Self> {
        check_dimension(rows)?;
        check_dimension(columns)?;
        Ok(Self {
            columns,
            rows: vec![0; rows],
        })
    }

    /// Construct a square identity matrix.
    ///
    /// # Errors
    /// Rejects a dimension larger than capacity.
    pub fn identity(dimension: usize) -> Result<Self> {
        check_dimension(dimension)?;
        Self::from_packed_rows(dimension, (0..dimension).map(|index| 1u64 << index))
    }

    /// Set one coefficient without changing the matrix shape.
    ///
    /// # Errors
    /// Rejects an out-of-range coordinate without modifying the matrix.
    pub fn set(&mut self, row: usize, column: usize, value: bool) -> Result<()> {
        let length = self.rows.len();
        let bits = self
            .rows
            .get_mut(row)
            .ok_or(Error::IndexOutOfBounds { index: row, length })?;
        let mut vector = Vector {
            length: self.columns,
            bits: *bits,
        };

        vector.set(column, value)?;
        *bits = vector.bits();
        Ok(())
    }

    /// Reduce in place to reduced row echelon form and return pivot columns.
    /// Gaussian elimination uses only row swaps and XORs over GF(2).
    pub fn row_reduce(&mut self) -> Vec<usize> {
        eliminate(&mut self.rows, self.columns, None)
    }
}

impl<'a> Matrix<&'a [u64]> {
    /// Validate and borrow row-packed storage without allocating.
    ///
    /// # Errors
    /// Rejects unsupported dimensions or nonzero padding in any row.
    pub fn from_packed_slice(columns: usize, rows: &'a [u64]) -> Result<Self> {
        check_dimension(rows.len())?;
        check_dimension(columns)?;

        if rows.iter().any(|row| row & !mask(columns) != 0) {
            return Err(Error::NonzeroPadding { dimension: columns });
        }

        Ok(Self { columns, rows })
    }
}

impl<S: AsRef<[u64]>> Matrix<S> {
    /// Borrow the checked matrix without copying coefficients.
    pub fn as_view(&self) -> MatrixView<'_> {
        Matrix {
            columns: self.columns,
            rows: self.rows.as_ref(),
        }
    }

    /// Copy the coefficients into an independently owned matrix.
    pub fn to_owned(&self) -> Matrix {
        Matrix {
            columns: self.columns,
            rows: self.rows.as_ref().to_vec(),
        }
    }

    /// Compute rank without modifying this matrix or its borrowed storage.
    pub fn rank(&self) -> usize {
        let mut reduced = self.to_owned();
        reduced.row_reduce().len()
    }

    /// Matrix shape as (rows, columns).
    pub fn shape(&self) -> (usize, usize) {
        (self.rows.as_ref().len(), self.columns)
    }

    /// Iterate over copied row vectors without allocating.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = Vector> + DoubleEndedIterator + '_ {
        self.rows.as_ref().iter().map(move |&bits| Vector {
            length: self.columns,
            bits,
        })
    }

    /// Read one row, returning None outside the matrix.
    pub fn row(&self, index: usize) -> Option<Vector> {
        self.rows.as_ref().get(index).map(|&bits| Vector {
            length: self.columns,
            bits,
        })
    }

    /// Read one coefficient, returning None outside either matrix axis.
    pub fn get(&self, row: usize, column: usize) -> Option<bool> {
        self.row(row)?.get(column)
    }

    /// Multiply a row vector by this matrix: x A.
    ///
    /// # Errors
    /// Rejects a vector whose length differs from the number of rows.
    pub fn left_mul(&self, vector: Vector) -> Result<Vector> {
        check_length(self.rows.as_ref().len(), vector.len())?;

        let mut bits = 0;

        for (index, &row) in self.rows.as_ref().iter().enumerate() {
            if vector.bits() >> index & 1 != 0 {
                bits ^= row;
            }
        }

        Ok(Vector {
            length: self.columns,
            bits,
        })
    }

    /// Multiply this matrix by a column vector: A x.
    ///
    /// # Errors
    /// Rejects a vector whose length differs from the number of columns.
    pub fn mul_vector(&self, vector: Vector) -> Result<Vector> {
        check_length(self.columns, vector.len())?;

        let mut bits = 0;

        for (index, &row) in self.rows.as_ref().iter().enumerate() {
            bits |= u64::from((row & vector.bits()).count_ones() % 2 == 1) << index;
        }

        Ok(Vector {
            length: self.rows.as_ref().len(),
            bits,
        })
    }

    /// Multiply matrices over GF(2).
    ///
    /// # Errors
    /// Rejects incompatible inner dimensions.
    pub fn mul_matrix(&self, other: MatrixView<'_>) -> Result<Matrix> {
        check_length(self.columns, other.rows.len())?;

        let rows = self
            .rows()
            .map(|row| other.left_mul(row).map(Vector::bits))
            .collect::<Result<Vec<_>>>()?;
        Ok(Matrix {
            columns: other.columns,
            rows,
        })
    }

    /// Return the transpose without changing the borrowed storage.
    pub fn transpose(&self) -> Matrix {
        let mut rows = vec![0; self.columns];

        for (column, output) in rows.iter_mut().enumerate() {
            for (row, &bits) in self.rows.as_ref().iter().enumerate() {
                *output |= ((bits >> column) & 1) << row;
            }
        }

        Matrix {
            columns: self.rows.as_ref().len(),
            rows,
        }
    }

    /// Compute the inverse using Gaussian elimination.
    ///
    /// # Errors
    /// Rejects rectangular or singular matrices.
    pub fn inverse(&self) -> Result<Matrix> {
        if self.rows.as_ref().len() != self.columns {
            return Err(Error::NonSquare {
                rows: self.rows.as_ref().len(),
                columns: self.columns,
            });
        }

        let mut reduced = self.rows.as_ref().to_vec();
        let mut inverse = Matrix::identity(self.columns)?;
        let pivots = eliminate(&mut reduced, self.columns, Some(&mut inverse.rows));

        if pivots.len() != self.columns {
            return Err(Error::SingularMatrix);
        }

        Ok(inverse)
    }
}

fn eliminate(rows: &mut [u64], columns: usize, mut companion: Option<&mut [u64]>) -> Vec<usize> {
    let mut pivots = Vec::new();

    for column in 0..columns {
        let pivot_row = pivots.len();
        let Some(selected) = (pivot_row..rows.len()).find(|&row| rows[row] >> column & 1 != 0)
        else {
            continue;
        };

        rows.swap(pivot_row, selected);

        if let Some(other) = companion.as_mut() {
            other.swap(pivot_row, selected);
        }

        for row in 0..rows.len() {
            if row == pivot_row || rows[row] >> column & 1 == 0 {
                continue;
            }

            rows[row] ^= rows[pivot_row];

            if let Some(other) = companion.as_mut() {
                other[row] ^= other[pivot_row];
            }
        }

        pivots.push(column);
    }

    pivots
}

impl<S: AsRef<[u64]>> fmt::Display for Matrix<S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, row) in self.rows().enumerate() {
            if index > 0 {
                writeln!(formatter)?;
            }

            write!(formatter, "{row}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "matrix_test.rs"]
mod tests;
