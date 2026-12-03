use super::*;
use crate::error::Error;

fn database() -> Database<'static, kernel::ExactKernel> {
    Database::new(1, &kernel::ExactKernel)
}

#[test]
fn seed_creation_commits_its_guard_and_both_certificate_counters() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    let certificate = database.add_seed(&mut arena, &[0], &raw, 4)?;

    assert_eq!(certificate.order, 2);
    assert_eq!(database.seed_certificates(), 1);
    assert_eq!(database.source_certificates, 1);
    assert!(!database.role_bounds().is_empty());
    Ok(())
}

#[test]
fn missing_or_negative_labels_never_commit_a_seed_guard() {
    for raw in [BTreeMap::new(), [(vec![0], false)].into_iter().collect()] {
        let mut arena = Arena::new(100, 8);
        let mut database = database();
        let positive = [(vec![0], true)].into_iter().collect();

        database.add_seed(&mut arena, &[0], &positive, 4).unwrap();

        let verdicts = |database: &Database<'_, kernel::ExactKernel>| {
            Role::ALL.map(|role| [0, 1, 2, 3].map(|rank| database.excludes(&[role], rank, false)))
        };
        let before = verdicts(&database);

        assert!(database.add_seed(&mut arena, &[0], &raw, 4).is_err());
        assert_eq!(database.seed_certificates(), 1);
        assert_eq!(database.source_certificates, 1);
        assert_eq!(verdicts(&database), before);
    }
}

#[test]
fn a_seed_encoding_limit_does_not_change_the_guard_database() {
    let mut arena = Arena::new(100, 1);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    assert!(matches!(
        database
            .add_seed(&mut arena, &[0], &raw, 4)
            .map_err(Error::into_kind),
        Err(Failure::Stopped(Limit::HeightLimit))
    ));
    assert_eq!(database.seed_certificates(), 0);
    assert_eq!(database.source_certificates, 0);
    assert!(database.role_bounds().is_empty());
}

#[test]
fn a_singular_certificate_is_an_invariant_failure_with_its_original_cause() {
    use std::error::Error as _;

    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();
    let mut certificate = database.add_seed(&mut arena, &[0], &raw, 4).unwrap();

    certificate.basis[0] = 0;

    let error = database.add(&arena, &certificate, &raw, 4).unwrap_err();
    let mut cause = error.source();
    let mut singular_cause = false;

    while let Some(source) = cause {
        singular_cause |=
            source.downcast_ref::<kernel::Error>() == Some(&kernel::Error::SingularMatrix);
        cause = source.source();
    }

    assert!(
        error.is_invariant(),
        "a supplied certificate claims nonsingularity"
    );
    assert!(singular_cause);
    assert_eq!(database.source_certificates, 1);
    assert_eq!(database.block_count(), 2);
}

#[test]
fn oversized_component_lengths_are_rejected_without_overflow_or_partial_commit() {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();
    let mut certificate = database.add_seed(&mut arena, &[0], &raw, 4).unwrap();

    certificate.components[1].1 = usize::MAX;

    let error = database.add(&arena, &certificate, &raw, 4).unwrap_err();

    assert!(error.is_invariant());
    assert_eq!(database.source_certificates, 1);
    assert_eq!(database.block_count(), 2);
}

#[test]
fn all_two_by_two_certificate_rows_require_actual_block_diagonal_paid_evidence() {
    for first in 0..4 {
        for second in 0..4 {
            let mut arena = Arena::new(100, 8);
            let mut database = database();
            let raw = [(vec![0], true)].into_iter().collect();
            let mut certificate = database.add_seed(&mut arena, &[0], &raw, 4).unwrap();
            let bounds_before: Vec<_> = database
                .role_bounds()
                .iter()
                .map(|bound| (bound.sort, bound.minimum, bound.guard.clone()))
                .collect();

            for role in Role::ALL {
                database.excludes(&[role], 2, false);
            }

            let cache_entries = database.cache.borrow().len();

            certificate.basis = vec![first, second];

            let result = database.add(&arena, &certificate, &raw, 4);
            let valid = first == 1 && second == 2;

            assert_eq!(result.is_ok(), valid, "rows: {first:02b}, {second:02b}");

            if valid {
                assert_eq!(database.source_certificates, 2);
                assert_eq!(database.block_count(), 4);
                continue;
            }

            assert!(result.unwrap_err().is_invariant());
            assert_eq!(database.source_certificates, 1);
            assert_eq!(database.block_count(), 2);
            assert_eq!(database.cache.borrow().len(), cache_entries);
            assert!(database.compiled.get().is_some());

            let bounds_after: Vec<_> = database
                .role_bounds()
                .iter()
                .map(|bound| (bound.sort, bound.minimum, bound.guard.clone()))
                .collect();

            assert_eq!(bounds_after, bounds_before);
        }
    }
}

#[test]
fn certificate_validation_inverts_each_component_once() {
    #[derive(Debug, Default)]
    struct CountingKernel {
        inverse_sizes: RefCell<Vec<usize>>,
    }

    impl Kernel for CountingKernel {
        fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
            kernel::ExactKernel.balanced(word, roles)
        }

        fn gcd(&self, left: u128, right: u128) -> u128 {
            kernel::ExactKernel.gcd(left, right)
        }

        fn dot(&self, left: u64, right: u64) -> bool {
            kernel::ExactKernel.dot(left, right)
        }

        fn combine(&self, coefficients: u64, rows: &[u64]) -> u64 {
            kernel::ExactKernel.combine(coefficients, rows)
        }

        fn invert(&self, rows: &[u64]) -> kernel::Result<Vec<u64>> {
            self.inverse_sizes.borrow_mut().push(rows.len());
            kernel::ExactKernel.invert(rows)
        }

        fn counts(&self, alphabet_size: usize) -> kernel::Result<Box<dyn kernel::CountSpace>> {
            kernel::ExactKernel.counts(alphabet_size)
        }
    }

    let kernel = CountingKernel::default();
    let mut arena = Arena::new(100, 8);
    let mut database = Database::new(1, &kernel);
    let raw = [(vec![0], true)].into_iter().collect();

    database.add_seed(&mut arena, &[0], &raw, 4).unwrap();

    assert_eq!(*kernel.inverse_sizes.borrow(), vec![1, 1]);
}
