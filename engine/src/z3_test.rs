use super::*;
use crate::solver::{RoleBound, RoleGuard};
use std::collections::BTreeSet;

#[test]
fn native_models_and_unsat_agree_with_exhaustive_role_search() {
    let guard = |call, rows, disabled| RoleGuard {
        call,
        rows,
        disabled,
    };

    let bounds = [
        RoleBound {
            sort: 0,
            minimum: 2,
            guard: guard(None, vec![], false),
        },
        RoleBound {
            sort: 0,
            minimum: 4,
            guard: guard(None, vec![vec![1, 0]], false),
        },
        RoleBound {
            sort: 1,
            minimum: 2,
            guard: guard(Some(1), vec![], false),
        },
        RoleBound {
            sort: 2,
            minimum: 3,
            guard: guard(None, vec![vec![1, -1]], false),
        },
        RoleBound {
            sort: 3,
            minimum: 1,
            guard: guard(Some(0), vec![vec![-1, -1]], false),
        },
        RoleBound {
            sort: 5,
            minimum: 100,
            guard: guard(None, vec![], true),
        },
        // Coefficients exceed i64 and must be represented exactly by the adapter.
        RoleBound {
            sort: 4,
            minimum: 1,
            guard: guard(None, vec![vec![1i128 << 90, -(1i128 << 90)]], false),
        },
    ];

    let mut solver = Z3Solver::default();

    for cap in 0..=12 {
        let expected = Role::ALL
            .into_iter()
            .flat_map(|x| Role::ALL.into_iter().map(move |y| vec![x, y]))
            .filter(|t| {
                // Independent direct guard evaluation, including sort-wise maxima.
                let delta = |role| match role {
                    Role::Internal => 0i128,
                    Role::Call => 1,
                    Role::Return => -1,
                };

                let d0 = if delta(t[0]) <= 0 { 4 } else { 2 };
                let d1 = if t[1] == Role::Call { 2 } else { 0 };
                let d2 = if delta(t[0]) - delta(t[1]) <= 0 { 3 } else { 0 };
                let d3 = usize::from(t[0] == Role::Call && -delta(t[0]) - delta(t[1]) <= 0);
                let d4 = usize::from(delta(t[0]) - delta(t[1]) <= 0);

                d0 + d1 + d2 + d3 + d4 <= cap
            })
            .collect::<BTreeSet<_>>();

        let mut excluded = Vec::new();

        loop {
            let problem = RoleProblem {
                alphabet_size: 2,
                rank_limit: cap,
                excluded: &excluded,
                bounds: &bounds,
            };

            match solver.solve(&problem).unwrap() {
                SolveOutcome::Sat(t) => {
                    assert!(problem.allows(&t));
                    assert!(!excluded.contains(&t));
                    assert!(expected.contains(&t));

                    excluded.push(t);
                }
                SolveOutcome::Unsat => break,
                SolveOutcome::Unknown(reason) => {
                    panic!("tiny finite problem was incomplete: {reason}")
                }
            }
        }

        assert_eq!(excluded.into_iter().collect::<BTreeSet<_>>(), expected);
    }
}

#[test]
fn empty_alphabet_and_excluded_empty_assignment_have_distinct_results() {
    let mut solver = Z3Solver::default();

    let mut problem = RoleProblem {
        alphabet_size: 0,
        rank_limit: 0,
        excluded: &[],
        bounds: &[],
    };

    assert_eq!(solver.solve(&problem).unwrap(), SolveOutcome::Sat(vec![]));

    let excluded = [vec![]];

    problem.excluded = &excluded;
    assert_eq!(solver.solve(&problem).unwrap(), SolveOutcome::Unsat);
}
