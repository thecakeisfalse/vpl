use super::*;
use kernel::Role;

fn unconditional(sort: usize, minimum: usize) -> RoleBound {
    RoleBound {
        sort,
        minimum,
        guard: RoleGuard {
            call: None,
            rows: vec![],
            disabled: false,
        },
    }
}

#[test]
fn maxima_combine_within_sorts_and_add_across_sorts() {
    let bounds = [
        unconditional(0, 2),
        unconditional(0, 3),
        unconditional(1, 2),
    ];

    let mut problem = RoleProblem {
        alphabet_size: 1,
        rank_limit: 4,
        excluded: &[],
        bounds: &bounds,
    };

    assert!(!problem.allows(&[Role::Internal]));

    problem.rank_limit = 5;
    assert!(problem.allows(&[Role::Internal]));

    let excluded = [vec![Role::Internal]];

    problem.excluded = &excluded;
    assert!(!problem.allows(&[Role::Internal]));
    assert!(problem.allows(&[Role::Call]));
    assert!(!problem.allows(&[]));
}

#[test]
fn malformed_constraints_fail_before_indexing_or_signed_overflow() {
    for bound in [
        unconditional(4, 1),
        RoleBound {
            guard: RoleGuard {
                call: Some(1),
                rows: vec![],
                disabled: false,
            },
            ..unconditional(0, 1)
        },
        RoleBound {
            guard: RoleGuard {
                call: None,
                rows: vec![vec![i128::MIN]],
                disabled: false,
            },
            ..unconditional(0, 1)
        },
        RoleBound {
            guard: RoleGuard {
                call: None,
                rows: vec![vec![1, 1]],
                disabled: false,
            },
            ..unconditional(0, 1)
        },
    ] {
        let problem = RoleProblem {
            alphabet_size: 1,
            rank_limit: 4,
            excluded: &[],
            bounds: &[bound],
        };

        assert!(problem.validate().is_err());
        assert!(!problem.allows(&[Role::Internal]));
    }
}

#[test]
fn a_numeric_alphabet_with_unrepresentable_sort_layout_is_rejected() {
    let problem = RoleProblem {
        alphabet_size: usize::MAX,
        rank_limit: 2,
        excluded: &[],
        bounds: &[],
    };

    assert!(problem.validate().is_err());
    assert!(!problem.allows(&[]));
}

#[test]
fn invalid_problem_details_and_backend_causes_are_preserved() {
    use std::{error::Error as _, io};

    let problem = RoleProblem {
        alphabet_size: 1,
        rank_limit: 2,
        excluded: &[vec![Role::Internal, Role::Call]],
        bounds: &[],
    };

    assert!(matches!(
        problem.validate(),
        Err(SolverError::ExclusionLength {
            exclusion: 0,
            expected: 1,
            actual: 2
        }),
    ));

    let error = SolverError::Backend {
        source: Box::new(io::Error::other("transport failed")),
    };

    assert!(
        error
            .source()
            .is_some_and(|source| source.is::<io::Error>())
    );
    assert_eq!(error.to_string(), "transport failed");
}
