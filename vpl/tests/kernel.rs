//! Differential and exhaustive checks of the mathematical R01 port.

use std::collections::BTreeSet;
use vpl::gf2::{BinaryMatrix, BinaryVector};
use vpl::{Alphabet, Error, Partition, Role, RoleStep, VisibilityKernel};

// The unmodified R01 kernel is a test-only behavioral reference. It is not a
// production dependency and does not require the old repository at build time.
mod tree {
    pub type Result<T> = std::result::Result<T, String>;
}
#[path = "reference/r01_kernel.rs"]
#[rustfmt::skip]
#[allow(clippy::all)]
mod r01;

fn role_code(partition: &Partition) -> Vec<u8> {
    partition
        .roles()
        .iter()
        .map(|role| match role {
            Role::Internal => 0,
            Role::Call => 1,
            Role::Return => 2,
        })
        .collect()
}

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
    let mut kernel = VisibilityKernel::new(1).unwrap();
    assert!(matches!(
        kernel.observe_positive(&word),
        Err(Error::AlphabetMismatch { .. })
    ));
    assert_eq!(kernel.rank(), 0);
}

#[test]
fn r01_candidate_order_and_independent_exhaustive_enumeration_agree() {
    let mut rng = 70913u64;
    for size in 0..=5 {
        let alphabet = Alphabet::new(0..size).unwrap();
        for _ in 0..24 {
            let mut positives = vec![alphabet.word([]).unwrap()];
            if size > 0 {
                for _ in 0..7 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let length = (rng % 9) as usize;
                    let mut indices = Vec::new();
                    for _ in 0..length {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        indices.push((rng % size as u64) as usize);
                    }
                    positives.push(alphabet.word(indices).unwrap());
                }
            }
            let mut kernel = VisibilityKernel::new(size).unwrap();
            let mut old = r01::Kernel::new(size).unwrap();
            for word in &positives {
                assert_eq!(
                    kernel.observe_positive(word).unwrap(),
                    old.add(word.as_indices()).unwrap()
                );
                assert_eq!(kernel.rank(), old.rank());
            }
            let mut cursor = kernel.candidates();
            let mut old_cursor = r01::Cursor::new(&old);
            let mut matched = BTreeSet::new();
            let mut steps = 0;
            loop {
                let new_step = cursor.step().unwrap();
                let old_step = old_cursor.step(&old).unwrap();
                match (new_step, old_step) {
                    (RoleStep::Exhausted, None) => break,
                    (RoleStep::NonTernary, Some(None)) => (),
                    (RoleStep::Candidate(partition), Some(Some(old_partition))) => {
                        assert_eq!(role_code(&partition), old_partition);
                        if positives
                            .iter()
                            .all(|word| partition.is_well_matched(word).unwrap())
                        {
                            matched.insert(role_code(&partition));
                        }
                    }
                    other => panic!("candidate order diverged: {other:?}"),
                }
                steps += 1;
            }
            assert_eq!(steps, 3usize.pow(kernel.nullity() as u32));
            assert_eq!(cursor.step().unwrap(), RoleStep::Exhausted);
            let expected = (0..3usize.pow(size as u32))
                .filter_map(|mut code| {
                    let roles = (0..size)
                        .map(|_| {
                            let role = (code % 3) as u8;
                            code /= 3;
                            role
                        })
                        .collect::<Vec<_>>();
                    // Independent direct prefix/height test, not RREF or the new checker.
                    let balanced = positives.iter().all(|word| {
                        let mut height = 0i64;
                        for &symbol in word.as_indices() {
                            height += [0, 1, -1][roles[symbol] as usize];
                            if height < 0 {
                                return false;
                            }
                        }
                        height == 0
                    });
                    balanced.then_some(roles)
                })
                .collect::<BTreeSet<_>>();
            assert_eq!(matched, expected);
        }
    }
}

#[test]
fn dependent_words_still_supply_prefix_constraints() {
    let alphabet = Alphabet::new(['(', ')']).unwrap();
    let forward = alphabet.word([0, 1]).unwrap();
    let backward = alphabet.word([1, 0]).unwrap();
    let mut kernel = VisibilityKernel::new(2).unwrap();
    assert!(kernel.observe_positive(&forward).unwrap());
    assert!(!kernel.observe_positive(&backward).unwrap());
    let mut cursor = kernel.candidates();
    let mut forward_count = 0;
    let mut both_count = 0;
    loop {
        match cursor.step().unwrap() {
            RoleStep::Candidate(partition) => {
                if partition.is_well_matched(&forward).unwrap() {
                    forward_count += 1;
                    both_count += usize::from(partition.is_well_matched(&backward).unwrap());
                }
            }
            RoleStep::NonTernary => (),
            RoleStep::Exhausted => break,
        }
    }
    assert_eq!((forward_count, both_count), (2, 1));
}

#[test]
fn controllers_can_own_cursors_without_self_references() {
    let alphabet = Alphabet::new(['a']).unwrap();
    let mut kernel = VisibilityKernel::new(1).unwrap();
    let mut original_snapshot = kernel.candidates();
    assert!(
        kernel
            .observe_positive(&alphabet.word([0]).unwrap())
            .unwrap()
    );

    // Changes require a fresh cursor; an existing cursor is a fixed snapshot.
    let mut updated = kernel.candidates();
    assert_eq!(
        updated.step().unwrap(),
        RoleStep::Candidate(Partition::new(vec![Role::Internal]))
    );
    assert_eq!(updated.step().unwrap(), RoleStep::Exhausted);
    for role in [Role::Internal, Role::Call, Role::Return] {
        assert_eq!(
            original_snapshot.step().unwrap(),
            RoleStep::Candidate(Partition::new(vec![role]))
        );
    }
    assert_eq!(original_snapshot.step().unwrap(), RoleStep::Exhausted);
}

#[test]
fn boundary_dimensions_empty_alphabets_and_fractional_pivots() {
    assert!(VisibilityKernel::new(64).is_ok());
    assert_eq!(
        VisibilityKernel::new(65).unwrap_err(),
        Error::AlphabetLimit { actual: 65 }
    );
    let mut empty = VisibilityKernel::new(0).unwrap();
    let epsilon = Alphabet::<char>::new([]).unwrap().word([]).unwrap();
    assert!(!empty.observe_positive(&epsilon).unwrap());
    assert_eq!(
        empty.candidates().step().unwrap(),
        RoleStep::Candidate(Partition::new(vec![]))
    );
    let alphabet = Alphabet::new(['a', 'b']).unwrap();
    let mut kernel = VisibilityKernel::new(2).unwrap();
    kernel
        .observe_positive(&alphabet.word([0, 0, 1]).unwrap())
        .unwrap();
    let mut cursor = kernel.candidates();
    assert_eq!(
        cursor.step().unwrap(),
        RoleStep::Candidate(Partition::new(vec![Role::Internal; 2]))
    );
    assert_eq!(cursor.step().unwrap(), RoleStep::NonTernary);
    assert_eq!(cursor.step().unwrap(), RoleStep::NonTernary);
    assert_eq!(cursor.step().unwrap(), RoleStep::Exhausted);
}

#[test]
fn gf2_inverses_agree_with_independent_products_for_all_small_matrices() {
    for dimension in 0..=3 {
        for code in 0..1u64 << (dimension * dimension) {
            let mask = (1u64 << dimension) - 1;
            let rows = (0..dimension)
                .map(|i| (code >> (i * dimension)) & mask)
                .collect();
            let matrix = BinaryMatrix::new(dimension, rows).unwrap();
            match matrix.inverse() {
                Ok(inverse) => {
                    for bits in 0..1u64 << dimension {
                        let input = BinaryVector::new(dimension, bits).unwrap();
                        assert_eq!(inverse.apply(matrix.apply(input).unwrap()).unwrap(), input);
                        // Independent column-by-column product parity.
                        let mut expected = 0;
                        for column in 0..dimension {
                            let mut parity = 0;
                            for row in 0..dimension {
                                parity ^=
                                    ((bits >> row) & 1) & ((matrix.rows()[row] >> column) & 1);
                            }
                            expected |= parity << column;
                        }
                        assert_eq!(matrix.apply(input).unwrap().bits(), expected);
                    }
                }
                Err(Error::SingularMatrix) => {
                    assert!((1..1u64 << dimension).any(|bits| {
                        matrix
                            .apply(BinaryVector::new(dimension, bits).unwrap())
                            .unwrap()
                            .bits()
                            == 0
                    }));
                }
                other => panic!("unexpected inverse result: {other:?}"),
            }
        }
    }
    let identity = BinaryMatrix::identity(63).unwrap();
    let highest = BinaryVector::new(63, 1 << 62).unwrap();
    assert_eq!(identity.inverse().unwrap().apply(highest).unwrap(), highest);
    assert_eq!(BinaryVector::new(63, 1 << 63), Err(Error::InvalidVector));
    assert_eq!(
        BinaryMatrix::identity(64),
        Err(Error::DimensionLimit { actual: 64 })
    );
    assert!(matches!(
        BinaryMatrix::new(2, vec![1]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert_eq!(highest.dot(highest), Ok(true));
    assert_eq!(highest.xor(highest).unwrap().bits(), 0);
    assert!(matches!(
        highest.dot(BinaryVector::new(0, 0).unwrap()),
        Err(Error::DimensionMismatch { .. })
    ));
}
