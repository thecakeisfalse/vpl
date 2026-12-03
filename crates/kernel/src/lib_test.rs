//! Public checks of the kernel operations used by the learner.

use kernel::Role;
use kernel::count_constraints::{CountConstraints, Cursor};
use kernel::gf2::{dot, invert_rows, linear_combination};
use kernel::{Alphabet, Error};

#[test]
fn alphabet_supports_atomic_enums_and_reports_invalid_inputs() {
    #[derive(Debug, Eq, PartialEq)]
    enum Token {
        Open,
        Close,
        Atom,
    }

    let alphabet = Alphabet::new([Token::Open, Token::Close, Token::Atom]).unwrap();
    let word = alphabet
        .encode(&[Token::Open, Token::Atom, Token::Close])
        .unwrap();

    assert_eq!(word.as_indices(), &[0, 2, 1]);
    assert_eq!(
        alphabet.decode(&word).unwrap(),
        vec![&Token::Open, &Token::Atom, &Token::Close]
    );
    assert_eq!(
        alphabet.word([0, 3]),
        Err(Error::UnknownSymbol { position: 1 })
    );
    assert_eq!(
        Alphabet::new(['a', 'b', 'a']),
        Err(Error::DuplicateSymbol {
            first: 0,
            second: 2
        })
    );

    let small = Alphabet::new(['a']).unwrap();

    assert_eq!(
        small.encode(&['b']),
        Err(Error::UnknownSymbol { position: 0 })
    );
    assert_eq!(
        small.decode(&word),
        Err(Error::AlphabetMismatch {
            expected: 1,
            actual: 3
        })
    );
}

#[test]
fn count_limits_empty_alphabet_and_fractional_pivots() {
    assert!(CountConstraints::new(64).is_ok());
    assert_eq!(
        CountConstraints::new(65).unwrap_err(),
        Error::AlphabetLimit { actual: 65 }
    );

    let mut empty = CountConstraints::new(0).unwrap();

    assert!(!empty.add(&[]).unwrap());

    let mut cursor = Cursor::new(&empty);

    assert_eq!(cursor.step(&empty).unwrap(), Some(Some(vec![])));
    assert_eq!(cursor.step(&empty).unwrap(), None);

    let mut kernel = CountConstraints::new(2).unwrap();

    kernel.add(&[0, 0, 1]).unwrap();

    let mut cursor = Cursor::new(&kernel);

    assert_eq!(
        cursor.step(&kernel).unwrap(),
        Some(Some(vec![Role::Internal, Role::Internal]))
    );
    assert_eq!(cursor.step(&kernel).unwrap(), Some(None));
    assert_eq!(cursor.step(&kernel).unwrap(), Some(None));
    assert_eq!(cursor.step(&kernel).unwrap(), None);
}

#[test]
fn gf2_inverses_agree_with_independent_products_for_all_small_matrices() {
    for dimension in 0..=3 {
        for code in 0..1u64 << (dimension * dimension) {
            let mask = (1u64 << dimension) - 1;
            let rows: Vec<_> = (0..dimension)
                .map(|i| (code >> (i * dimension)) & mask)
                .collect();

            // Direct column parity is independent of the packed implementation.
            for bits in 0..1u64 << dimension {
                let mut expected = 0;

                for column in 0..dimension {
                    let mut parity = 0;
                    for (row, &coefficients) in rows.iter().enumerate() {
                        parity ^= ((bits >> row) & 1) & ((coefficients >> column) & 1);
                    }
                    expected |= parity << column;
                }

                assert_eq!(linear_combination(bits, &rows), expected);
            }

            match invert_rows(&rows) {
                Ok(inverse) => {
                    for bits in 0..1u64 << dimension {
                        assert_eq!(
                            linear_combination(linear_combination(bits, &rows), &inverse),
                            bits
                        );
                    }
                }
                Err(Error::SingularMatrix) => {
                    assert!((1..1u64 << dimension).any(|bits| linear_combination(bits, &rows) == 0))
                }
                other => panic!("unexpected inverse result: {other:?}"),
            }
        }
    }

    let identity: Vec<_> = (0..63).map(|i| 1u64 << i).collect();
    let highest = 1u64 << 62;

    assert_eq!(
        linear_combination(highest, &invert_rows(&identity).unwrap()),
        highest
    );
    assert_eq!(
        invert_rows(&vec![0; 64]),
        Err(Error::DimensionLimit { actual: 64 })
    );
    assert!(dot(highest, highest));
    assert!(!dot(highest, 1));
}

#[test]
fn role_numeric_contract_is_explicit_and_rejects_unknown_codes() {
    for (role, code, delta) in [
        (Role::Internal, 0, 0),
        (Role::Call, 1, 1),
        (Role::Return, 2, -1),
    ] {
        assert_eq!(u64::from(role.code()), code);
        assert_eq!(Role::from_code(code), Some(role));
        assert_eq!(role.delta(), delta);
    }

    assert_eq!(Role::from_code(3), None);
    assert_eq!(Role::from_code(u64::MAX), None);
}
