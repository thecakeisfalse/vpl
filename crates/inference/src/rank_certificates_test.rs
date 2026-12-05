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

        let verdicts = |database: &mut Database<'_, kernel::ExactKernel>| {
            Role::ALL.map(|role| {
                [0, 1, 2, 3].map(|rank| database.excludes(&[role], rank, TermDomain::General))
            })
        };
        let before = verdicts(&mut database);

        assert!(database.add_seed(&mut arena, &[0], &raw, 4).is_err());
        assert_eq!(database.seed_certificates(), 1);
        assert_eq!(database.source_certificates, 1);
        assert_eq!(verdicts(&mut database), before);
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
                database.excludes(&[role], 2, TermDomain::General);
            }

            let cache_key = database
                .cache
                .as_ref()
                .map(|selection| (selection.roles.clone(), selection.domain));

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
            assert_eq!(
                database
                    .cache
                    .as_ref()
                    .map(|selection| (selection.roles.clone(), selection.domain)),
                cache_key
            );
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
    let kernel = crate::recording_kernel::RecordingKernel::default();
    let mut arena = Arena::new(100, 8);
    let mut database = Database::new(1, &kernel);
    let raw = [(vec![0], true)].into_iter().collect();

    database.add_seed(&mut arena, &[0], &raw, 4).unwrap();

    assert_eq!(*kernel.inverse_sizes.borrow(), vec![1, 1]);
}

#[test]
fn scanning_role_assignments_retains_only_the_current_selection() {
    let mut database = Database::new(8, &kernel::ExactKernel);
    let mut roles = vec![Role::Internal; 8];

    loop {
        let dimensions = database.dimensions(&roles, TermDomain::General);

        assert_eq!(dimensions, vec![0; 18]);
        assert!(database.cache.as_ref().is_some_and(|selection| {
            selection.roles == roles && selection.dimensions.len() == 18
        }));

        if !kernel::count_constraints::advance_roles(&mut roles) {
            break;
        }
    }
}

#[test]
fn replacing_cached_roles_or_domain_preserves_certified_verdicts() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    database.add_seed(&mut arena, &[0], &raw, 4)?;

    for domain in [TermDomain::General, TermDomain::WellMatched] {
        for role in Role::ALL {
            let mut reference = self::database();

            reference.add_seed(&mut arena, &[0], &raw, 4)?;

            let expected = reference.dimensions(&[role], domain);
            let actual = database.dimensions(&[role], domain);
            let checks = database.checks;
            let hits = database.cache_hits;

            assert_eq!(actual, expected);
            assert_eq!(database.dimensions(&[role], domain), expected);
            assert_eq!(database.checks, checks);
            assert_eq!(database.cache_hits, hits + 1);

            for rank in 0..=4 {
                assert_eq!(
                    database.excludes(&[role], rank, domain),
                    !within_rank(expected.iter().copied(), rank)
                );
            }
        }
    }

    Ok(())
}

#[test]
fn committing_a_certificate_invalidates_the_current_selection() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    assert_eq!(
        database.dimensions(&[Role::Internal], TermDomain::General),
        vec![0; 4]
    );

    database.add_seed(&mut arena, &[0], &raw, 4)?;

    assert!(database.cache.is_none());
    assert!(database.excludes(&[Role::Internal], 0, TermDomain::General));
    Ok(())
}
