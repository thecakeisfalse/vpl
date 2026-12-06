use super::*;
use crate::{error::Error, roles::within_rank};

fn database() -> Database<'static, kernel::ExactKernel> {
    Database::new(1, &kernel::ExactKernel)
}

fn prefix_certificate(arena: &mut Arena, order: usize) -> Result<RankCertificate> {
    let roles = [Role::Internal];
    let mut roots = Vec::new();

    for length in 0..order {
        roots.push(arena.encode_fragment(&vec![0; length], &roles, 0)?);
    }

    for &length in &[0, 2, 1][..order] {
        roots.push(arena.raw_context(&[], &vec![0; length], &roles, 0)?);
    }

    Ok(RankCertificate {
        order,
        support: arena.support(&roots),
        roots,
        basis: (0..order).map(|row| 1u64 << row).collect(),
        components: vec![(0, order)],
    })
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
        let dimensions = required_dimensions(&mut database, &roles, TermDomain::General);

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

            let expected = required_dimensions(&mut reference, &[role], domain);
            let actual = required_dimensions(&mut database, &[role], domain);
            let checks = database.checks;
            let hits = database.cache_hits;

            assert_eq!(actual, expected);
            assert_eq!(
                required_dimensions(&mut database, &[role], domain),
                expected
            );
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
        required_dimensions(&mut database, &[Role::Internal], TermDomain::General),
        vec![0; 4]
    );

    database.add_seed(&mut arena, &[0], &raw, 4)?;

    assert!(database.cache.is_none());
    assert!(database.excludes(&[Role::Internal], 0, TermDomain::General));
    Ok(())
}

#[test]
fn shared_guards_are_evaluated_once_per_role_selection() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    for _ in 0..16 {
        database.add_seed(&mut arena, &[0], &raw, 4)?;
    }

    assert_eq!(
        required_dimensions(&mut database, &[Role::Call], TermDomain::WellMatched),
        vec![0; 4]
    );
    assert_eq!(database.checks, 1);
    Ok(())
}

#[test]
fn prepared_selection_keeps_the_same_minima_and_original_witnesses() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = Database::new(2, &kernel::ExactKernel);
    let raw = [(vec![0], true), (vec![1], true), (vec![0, 1], true)]
        .into_iter()
        .collect();

    for word in [&[0][..], &[1], &[0, 1], &[0], &[1]] {
        database.add_seed(&mut arena, word, &raw, 4)?;
    }

    for first in Role::ALL {
        for second in Role::ALL {
            for domain in [TermDomain::General, TermDomain::WellMatched] {
                let roles = [first, second];
                let mut expected = vec![None; 6];

                for (witness, block) in database.blocks.iter().enumerate() {
                    let guard = match domain {
                        TermDomain::General => &block.g,
                        TermDomain::WellMatched => &block.w,
                    };
                    let minimum = block.matrix.shape().0;

                    if guard.holds(&roles)
                        && expected[block.sort].is_none_or(|(_, old)| minimum > old)
                    {
                        expected[block.sort] = Some((witness, minimum));
                    }
                }

                let actual: Vec<_> = database
                    .best(&roles, domain)
                    .iter()
                    .map(|entry| entry.map(|bound| (bound.witness, bound.minimum)))
                    .collect();

                assert_eq!(actual, expected, "roles={roles:?}, domain={domain:?}");
            }
        }
    }

    Ok(())
}

#[test]
fn adding_a_new_guard_invalidates_prepared_condition_indices() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = Database::new(2, &kernel::ExactKernel);
    let raw = [(vec![0], true), (vec![1], true)].into_iter().collect();
    let roles = [Role::Call, Role::Internal];

    database.add_seed(&mut arena, &[0], &raw, 4)?;

    assert_eq!(
        required_dimensions(&mut database, &roles, TermDomain::WellMatched),
        vec![0; 6]
    );

    database.add_seed(&mut arena, &[1], &raw, 4)?;

    assert_eq!(
        required_dimensions(&mut database, &roles, TermDomain::WellMatched),
        vec![1, 1, 0, 0, 0, 0]
    );
    Ok(())
}

#[test]
fn repeated_bounds_compile_to_one_entry_per_sort_and_condition() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    for _ in 0..16 {
        database.add_seed(&mut arena, &[0], &raw, 4)?;
    }

    for domain in [TermDomain::General, TermDomain::WellMatched] {
        let plan = SelectionPlan::new(&database.blocks, domain);

        assert_eq!(plan.conditions, 1);
        assert_eq!(plan.components.len(), 2);
        assert_eq!(plan.components[0].bounds.len(), 1);
        assert_eq!(plan.components[1].bounds.len(), 1);
        assert_eq!(plan.components[0].bounds[0].witness, 0);
        assert_eq!(plan.components[1].bounds[0].witness, 1);
    }

    Ok(())
}

#[test]
fn strongest_equal_guard_keeps_its_original_paid_grid_witness() -> Result<()> {
    let mut arena = Arena::new(200, 16);
    let mut database = database();
    let raw = (0usize..=4)
        .map(|length| (vec![0; length], length.is_multiple_of(3)))
        .collect();
    let weak = prefix_certificate(&mut arena, 2)?;
    let strong = prefix_certificate(&mut arena, 3)?;

    for source in [&weak, &strong, &weak, &strong] {
        database.add(&arena, source, &raw, 8)?;
    }

    let plan = SelectionPlan::new(&database.blocks, TermDomain::General);

    assert_eq!(plan.components.len(), 1);
    assert_eq!(plan.components[0].bounds.len(), 1);
    assert_eq!(plan.components[0].bounds[0].witness, 1);

    let best = database.best(&[Role::Internal], TermDomain::General)[0]
        .expect("the paid identity minor supplies the root-prefix dimension");

    assert_eq!(best.minimum, 3);
    assert_eq!(best.witness, 1);

    let transferred = database.initialize(
        &mut arena,
        Transfer {
            roles: &[Role::Internal],
            domain: TermDomain::General,
            seed: &[],
            dimension_limit: 4,
            word_limit: 8,
            paid: &raw,
        },
    )?;

    assert_eq!(transferred.rows, 3);
    Ok(())
}

#[test]
fn rank_rejection_stops_work_and_resumes_without_losing_witnesses() -> Result<()> {
    for resume_with_rank in [false, true] {
        let mut arena = Arena::new(200, 16);
        let mut database = database();
        let raw = (0usize..=4)
            .map(|length| (vec![0; length], length.is_multiple_of(3)))
            .collect();

        database.add_seed(&mut arena, &[], &raw, 8)?;

        let strong = prefix_certificate(&mut arena, 3)?;

        database.add(&arena, &strong, &raw, 8)?;

        let before = database.checks;

        assert!(database.excludes(&[Role::Internal], 2, TermDomain::General));
        assert_eq!(database.checks - before, 1);

        if resume_with_rank {
            assert!(database.excludes(&[Role::Internal], 3, TermDomain::General));
            assert!(!database.excludes(&[Role::Internal], 4, TermDomain::General));
        }

        assert_eq!(
            required_dimensions(&mut database, &[Role::Internal], TermDomain::General),
            vec![3, 1, 0, 0]
        );

        let transferred = database.initialize(
            &mut arena,
            Transfer {
                roles: &[Role::Internal],
                domain: TermDomain::General,
                seed: &[],
                dimension_limit: 4,
                word_limit: 8,
                paid: &raw,
            },
        )?;

        assert_eq!(transferred.rows, 3);
    }

    Ok(())
}

fn required_dimensions<K: Kernel>(
    database: &mut Database<'_, K>,
    roles: &[Role],
    domain: TermDomain,
) -> Vec<usize> {
    database
        .best(roles, domain)
        .iter()
        .map(|selected| selected.map_or(0, |entry| entry.minimum))
        .collect()
}
