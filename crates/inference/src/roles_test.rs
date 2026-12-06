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
                rows: vec![RoleRow::new(vec![i128::MIN])],
                disabled: false,
            },
            ..unconditional(0, 1)
        },
        RoleBound {
            guard: RoleGuard {
                call: None,
                rows: vec![RoleRow::new(vec![1, 1])],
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

#[test]
fn sparse_rows_preserve_dense_values_width_and_ordering() {
    let coefficients = [-2, 0, 1, i128::MAX];
    let mut dense = Vec::new();

    for width in 0..=4 {
        for mut encoding in 0..coefficients.len().pow(width) {
            let values: Vec<_> = (0..width)
                .map(|_| {
                    let value = coefficients[encoding % coefficients.len()];
                    encoding /= coefficients.len();
                    value
                })
                .collect();
            let row = RoleRow::new(values.clone());

            assert_eq!(row.width(), values.len());
            assert_eq!(row.coefficients().collect::<Vec<_>>(), values);
            assert!(row.terms().all(|(_, coefficient)| coefficient != 0));
            dense.push(values);
        }
    }

    let rows: Vec<_> = dense.iter().cloned().map(RoleRow::new).collect();

    for (left, row) in dense.iter().zip(&rows) {
        for (right, other) in dense.iter().zip(&rows) {
            assert_eq!(row.cmp(other), left.cmp(right), "{left:?} vs {right:?}");
            assert_eq!(row == other, left == right);
        }
    }
}

#[test]
fn sparse_guards_agree_with_dense_dot_products_for_all_roles() {
    let coefficients = [-3, 0, 2, i128::MAX / 4];

    for mut encoding in 0..coefficients.len().pow(4) {
        let row: Vec<_> = (0..4)
            .map(|_| {
                let value = coefficients[encoding % coefficients.len()];
                encoding /= coefficients.len();
                value
            })
            .collect();
        let dense = [row.clone(), row.into_iter().rev().collect()];
        let mut guard = RoleGuard {
            call: None,
            rows: dense.iter().cloned().map(RoleRow::new).collect(),
            disabled: false,
        };
        let mut roles = vec![Role::Internal; 4];

        loop {
            let rows_hold = dense.iter().all(|row| {
                row.iter()
                    .zip(&roles)
                    .map(|(&coefficient, role)| coefficient * role.delta())
                    .sum::<i128>()
                    <= 0
            });

            for call in std::iter::once(None).chain((0..roles.len()).map(Some)) {
                guard.call = call;

                for disabled in [false, true] {
                    guard.disabled = disabled;

                    let expected = !disabled
                        && call.is_none_or(|symbol| roles[symbol] == Role::Call)
                        && rows_hold;

                    assert_eq!(
                        guard.holds(&roles),
                        expected,
                        "rows={dense:?}, roles={roles:?}, call={call:?}, disabled={disabled}"
                    );
                }
            }

            if !kernel::count_constraints::advance_roles(&mut roles) {
                break;
            }
        }
    }
}

#[test]
fn empty_sparse_storage_does_not_hide_malformed_widths() {
    for values in [vec![], vec![0, 0]] {
        let bound = RoleBound {
            guard: RoleGuard {
                call: None,
                rows: vec![RoleRow::new(values)],
                disabled: false,
            },
            ..unconditional(0, 1)
        };
        let problem = RoleProblem {
            alphabet_size: 1,
            rank_limit: 4,
            excluded: &[],
            bounds: &[bound],
        };

        assert!(matches!(
            problem.validate(),
            Err(SolverError::RowLength { .. })
        ));
        assert!(!problem.allows(&[Role::Internal]));
    }
}

#[test]
fn role_dot_products_keep_wide_accumulators_when_required() {
    for values in [
        vec![i128::from(i64::MAX)],
        vec![i128::from(i64::MAX), 1],
        vec![i128::from(i64::MIN)],
        vec![i128::from(i64::MAX), -i128::from(i64::MAX)],
        vec![i128::MAX],
    ] {
        let row = RoleRow::new(values.clone());
        let mut roles = vec![Role::Internal; values.len()];

        loop {
            let expected = values
                .iter()
                .zip(&roles)
                .map(|(&coefficient, role)| coefficient * role.delta())
                .sum::<i128>()
                <= 0;

            assert_eq!(
                row.holds(&roles),
                expected,
                "coefficients={values:?}, roles={roles:?}"
            );

            if !kernel::count_constraints::advance_roles(&mut roles) {
                break;
            }
        }
    }
}
