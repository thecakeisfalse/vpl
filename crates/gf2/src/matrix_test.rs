use super::*;
use std::{collections::BTreeSet, error::Error as StdError};

fn reference_left_mul(vector: u64, rows: &[u64], columns: usize) -> u64 {
    let mut output = 0;

    for column in 0..columns {
        let ones = rows
            .iter()
            .enumerate()
            .filter(|&(row, coefficients)| {
                vector >> row & 1 != 0 && coefficients >> column & 1 != 0
            })
            .count();

        output |= ((ones % 2) as u64) << column;
    }
    output
}

#[test]
fn exhaustive_small_matrices_agree_with_independent_images() -> Gf2Result<()> {
    for dimension in 0..=3 {
        for code in 0..1u64 << (dimension * dimension) {
            let rows = (0..dimension)
                .map(|row| (code >> (row * dimension)) & mask(dimension))
                .collect::<Vec<_>>();

            let matrix = Matrix::from_packed_rows(dimension, rows.iter().copied())?;
            let mut images = BTreeSet::new();

            for bits in 0..1u64 << dimension {
                let vector = Vector::from_bits(dimension, bits)?;
                let expected = reference_left_mul(bits, &rows, dimension);

                assert_eq!(matrix.left_mul(vector)?.bits(), expected);
                images.insert(expected);
            }

            let rank = images.len().ilog2() as usize;
            let mut reduced = matrix.clone();
            let pivots = reduced.row_reduce();

            assert_eq!(matrix.rank(), rank);
            assert_eq!(pivots.len(), rank);
            assert!(pivots.windows(2).all(|pair| pair[0] < pair[1]));

            for (pivot_row, &column) in pivots.iter().enumerate() {
                for (row, coefficients) in reduced.rows().enumerate() {
                    assert_eq!(coefficients.get(column), Some(row == pivot_row));
                }
            }

            let before = reduced.clone();

            assert_eq!(reduced.row_reduce(), pivots);
            assert_eq!(reduced, before);

            if rank == dimension {
                let inverse = matrix.inverse()?;
                let identity = Matrix::identity(dimension)?;

                assert_eq!(matrix.mul_matrix(inverse.as_view())?, identity);
                assert_eq!(inverse.mul_matrix(matrix.as_view())?, identity);
            } else {
                assert_eq!(matrix.inverse(), Err(Error::SingularMatrix));
            }
        }
    }
    Ok(())
}

#[test]
fn rectangular_orientations_views_and_empty_shapes_are_preserved() -> Gf2Result<()> {
    for rows in 0..=3 {
        for columns in 0..=3 {
            for code in 0..1u64 << (rows * columns) {
                let packed = (0..rows)
                    .map(|row| (code >> (row * columns)) & mask(columns))
                    .collect::<Vec<_>>();

                let matrix = Matrix::from_packed_rows(columns, packed.iter().copied())?;
                let view = MatrixView::from_packed_slice(columns, &packed)?;
                let transposed = matrix.transpose();

                assert_eq!(matrix.shape(), (rows, columns));
                assert_eq!(view, matrix.as_view());
                assert_eq!(transposed.shape(), (columns, rows));
                assert_eq!(transposed.transpose(), matrix);
                assert_eq!(matrix.row(rows), None);
                assert_eq!(matrix.column(columns), None);
                assert_eq!(matrix.column(usize::MAX), None);

                for column in 0..columns {
                    assert_eq!(matrix.column(column), transposed.row(column));
                    assert_eq!(view.column(column), matrix.column(column));
                    assert_eq!(
                        matrix.column(column),
                        Some(matrix.mul_vector(Vector::basis(columns, column)?)?),
                    );
                }

                for bits in 0..1u64 << rows {
                    let vector = Vector::from_bits(rows, bits)?;

                    assert_eq!(
                        view.left_mul(vector)?.bits(),
                        reference_left_mul(bits, &packed, columns)
                    );
                    assert_eq!(view.left_mul(vector)?, transposed.mul_vector(vector)?);
                }

                assert_eq!(
                    matrix.mul_matrix(Matrix::identity(columns)?.as_view())?,
                    matrix
                );
                assert_eq!(Matrix::identity(rows)?.mul_matrix(view)?, matrix);

                if rows != columns {
                    assert_eq!(matrix.inverse(), Err(Error::NonSquare { rows, columns }));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn full_word_dimension_has_no_shift_by_capacity() -> Gf2Result<()> {
    let dimension = Vector::CAPACITY;
    let identity = Matrix::identity(dimension)?;
    let reverse = Matrix::from_packed_rows(
        dimension,
        (0..dimension).map(|row| 1u64 << (dimension - row - 1)),
    )?;
    let highest = Vector::basis(dimension, dimension - 1)?;
    let all = Vector::from_bits(dimension, u64::MAX)?;

    assert_eq!(identity.column(dimension - 1), Some(highest));
    assert_eq!(reverse.column(0), Some(highest));
    assert_eq!(
        reverse.column(dimension - 1),
        Some(Vector::basis(dimension, 0)?)
    );
    assert_eq!(identity.column(dimension), None);
    assert_eq!(identity.left_mul(highest)?, highest);
    assert_eq!(identity.mul_vector(all)?, all);
    assert_eq!(identity.inverse()?, identity);
    assert_eq!(reverse.inverse()?, reverse);
    assert_eq!(reverse.mul_matrix(reverse.as_view())?, identity);
    assert_eq!(Matrix::from_packed_rows(dimension, [u64::MAX])?.rank(), 1);
    Ok(())
}

#[test]
fn invalid_shapes_and_operands_return_typed_errors() -> Gf2Result<()> {
    assert_eq!(
        Matrix::zeros(65, 1),
        Err(Error::DimensionLimit { actual: 65 })
    );
    assert_eq!(
        Matrix::from_packed_rows(65, []),
        Err(Error::DimensionLimit { actual: 65 })
    );
    assert_eq!(
        Matrix::from_packed_rows(0, std::iter::repeat(0)),
        Err(Error::DimensionLimit { actual: 65 })
    );
    assert_eq!(
        MatrixView::from_packed_slice(3, &[8]),
        Err(Error::NonzeroPadding { dimension: 3 })
    );
    assert!(Matrix::from_rows(2, [Vector::zeros(3)?]).is_err());
    assert_eq!(
        Matrix::from_rows(0, std::iter::repeat(Vector::zeros(0)?)),
        Err(Error::DimensionLimit { actual: 65 })
    );

    let matrix = Matrix::identity(3)?;

    assert!(matrix.left_mul(Vector::zeros(2)?).is_err());
    assert!(matrix.mul_vector(Vector::zeros(2)?).is_err());
    assert!(matrix.mul_matrix(Matrix::identity(2)?.as_view()).is_err());
    assert_eq!(matrix, Matrix::identity(3)?);
    Ok(())
}

#[test]
fn rectangular_products_match_independent_cell_arithmetic() -> Gf2Result<()> {
    let left = Matrix::from_packed_rows(3, [0b101, 0b110])?;
    let right = Matrix::from_packed_rows(4, [0b1010, 0b0111, 0b1100])?;
    let product = left.mul_matrix(right.as_view())?;

    for row in 0..2 {
        for column in 0..4 {
            let parity = (0..3)
                .filter(|&inner| {
                    left.get(row, inner) == Some(true) && right.get(inner, column) == Some(true)
                })
                .count()
                % 2
                == 1;

            assert_eq!(product.get(row, column), Some(parity));
        }
    }

    let mut changed = product.clone();
    let before = changed.clone();

    assert!(changed.set(0, 4, true).is_err());
    assert!(changed.set(2, 0, true).is_err());
    assert_eq!(changed, before);
    changed.set(1, 3, true)?;
    assert_eq!(changed.get(1, 3), Some(true));
    Ok(())
}

#[test]
fn borrowed_storage_and_explicit_owned_copies_preserve_the_same_operations() -> Gf2Result<()> {
    let matrix = Matrix::from_packed_rows(3, [0b011, 0b110, 0b100])?;
    let view: Matrix<&[u64]> = matrix.as_view();
    let mut owned = view.to_owned();
    let vector = Vector::from_bits(3, 0b101)?;

    assert_eq!(view.left_mul(vector)?, matrix.left_mul(vector)?);
    assert_eq!(view.inverse()?, matrix.inverse()?);
    assert_eq!(view.transpose(), matrix.transpose());
    assert_eq!(view.rank(), matrix.rank());
    assert_eq!(view.to_string(), matrix.to_string());
    assert_eq!(owned, matrix);

    owned.set(0, 0, false)?;

    assert_eq!(owned.get(0, 0), Some(false));
    assert_eq!(view.get(0, 0), Some(true));
    assert_eq!(matrix.get(0, 0), Some(true));
    Ok(())
}

#[test]
fn errors_and_values_have_the_expected_standard_traits() {
    fn send_sync<T: Send + Sync>() {}

    send_sync::<Matrix>();
    send_sync::<MatrixView<'_>>();
    send_sync::<Vector>();
    send_sync::<Error>();

    let error: &dyn StdError = &Error::SingularMatrix;

    assert_eq!(error.to_string(), "singular GF(2) matrix");
    assert!(error.source().is_none());
}
