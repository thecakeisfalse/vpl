use super::*;

#[test]
fn lengths_padding_coordinates_and_display_are_explicit() -> Gf2Result<()> {
    for length in 0..=Vector::CAPACITY {
        let mut vector = Vector::zeros(length)?;

        assert_eq!(vector.len(), length);
        assert_eq!(vector.iter().count(), length);
        assert_eq!(vector.get(length), None);

        for coordinate in 0..length {
            let basis = Vector::basis(length, coordinate)?;

            assert!(basis.dot(basis)?);
            vector.set(coordinate, true)?;
            assert_eq!(vector.get(coordinate), Some(true));
            assert!(vector.xor(vector)?.is_zero());
        }

        assert_eq!(vector.bits(), mask(length));
    }

    assert_eq!(Vector::from_bits(3, 5)?.to_string(), "[1 0 1]");
    assert_ne!(Vector::zeros(0)?, Vector::zeros(1)?);
    assert_eq!(Vector::zeros(65), Err(Error::DimensionLimit { actual: 65 }));
    assert_eq!(
        Vector::from_bits(0, 1),
        Err(Error::NonzeroPadding { dimension: 0 })
    );
    assert_eq!(
        Vector::from_bits(3, 8),
        Err(Error::NonzeroPadding { dimension: 3 })
    );
    Ok(())
}

#[test]
fn mismatches_and_invalid_updates_are_errors_without_mutation() -> Gf2Result<()> {
    let mut vector = Vector::basis(3, 2)?;
    let before = vector;

    assert!(matches!(
        vector.set(3, false),
        Err(Error::IndexOutOfBounds { .. })
    ));
    assert_eq!(vector, before);
    assert_eq!(
        vector.dot(Vector::zeros(2)?),
        Err(Error::DimensionMismatch {
            expected: 3,
            actual: 2
        })
    );
    assert!(vector.xor(Vector::zeros(2)?).is_err());
    assert!(Vector::basis(0, 0).is_err());
    Ok(())
}

#[test]
fn scalar_products_match_independent_coefficient_arithmetic() -> Gf2Result<()> {
    for length in 0..=6 {
        for left in 0..1u64 << length {
            for right in 0..1u64 << length {
                let expected = (0..length)
                    .filter(|&coordinate| {
                        left >> coordinate & 1 != 0 && right >> coordinate & 1 != 0
                    })
                    .count()
                    % 2
                    == 1;

                assert_eq!(
                    Vector::from_bits(length, left)?.dot(Vector::from_bits(length, right)?)?,
                    expected
                );
            }
        }
    }
    Ok(())
}
