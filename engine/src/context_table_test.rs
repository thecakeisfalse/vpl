use super::*;
use crate::RunError;
use kernel::Role;

// Two distinct call modules, recursive mixed nesting, matching call/return
// types, and an even number of internal atoms within EACH module body.
fn recursive(w: &[usize]) -> bool {
    let mut parity = false;
    let mut stack = vec![];

    for &a in w {
        match a {
            0 => parity = !parity,
            1 | 2 => {
                stack.push((a, parity));
                parity = false;
            }
            3 | 4 => {
                let Some((c, p)) = stack.pop() else {
                    return false;
                };

                if parity || c + 2 != a {
                    return false;
                }

                parity = p;
            }
            _ => return false,
        }
    }

    stack.is_empty() && !parity
}

fn enumerate(alphabet: usize, max: usize, mut check: impl FnMut(&[usize])) -> usize {
    let mut count = 0;
    let mut words = vec![vec![]];

    for depth in 0..=max {
        let mut next = vec![];

        for w in words {
            check(&w);
            count += 1;

            if depth < max {
                for a in 0..alphabet {
                    let mut n = w.clone();
                    n.push(a);
                    next.push(n);
                }
            }
        }

        words = next;
    }

    count
}

#[test]
fn multi_call_recursive_and_paid_admission() {
    for row_cache in [RowCache::Disabled, RowCache::Enabled] {
        let seeds: Vec<_> = [
            vec![],
            vec![0, 0],
            vec![1, 3],
            vec![2, 4],
            vec![1, 0, 0, 3],
            vec![2, 0, 0, 4],
            vec![1, 2, 4, 3],
            vec![2, 1, 3, 4],
            vec![0, 1, 3, 0],
            vec![1, 3, 2, 4],
        ]
        .into_iter()
        .map(|w| (w, true))
        .collect();

        let mut physical = BTreeSet::new();
        let supplied: BTreeSet<_> = seeds.iter().map(|(w, _)| w.clone()).collect();

        let r = fit(
            &[
                Role::Internal,
                Role::Call,
                Role::Call,
                Role::Return,
                Role::Return,
            ],
            &seeds,
            |w| {
                assert!(!supplied.contains(w), "already paid word queried again");
                assert!(physical.insert(w.to_vec()));

                Ok(recursive(w))
            },
            row_cache,
        )
        .unwrap();

        let h = r
            .hypothesis
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", r.stopped));

        assert_eq!(h.dims.iter().sum::<usize>(), h.n);
        assert!(h.n <= 63);

        let count = enumerate(5, 6, |w| assert_eq!(h.accepts(w), recursive(w), "{w:?}"));

        assert_eq!(count, 19531);
        assert_eq!(r.queries, physical.len());
        assert!(r.evidence.iter().all(|(w, b)| h.accepts(w) == *b));
        assert!(r.queries <= MAX_QUERIES);
        println!(
            "recursive: queries={} states={} refinements={} comparisons={count}",
            r.queries, r.states, r.refinements
        );
    }
}

#[test]
fn sequential_context_remembers_distant_first_symbol() {
    for row_cache in [RowCache::Disabled, RowCache::Enabled] {
        // A regular language whose matching first/last bits are hidden behind
        // an arbitrary number of identical separator atoms: bigrams cannot fit.
        let oracle = |w: &[usize]| {
            w.len() >= 2
                && w[0] < 2
                && w[w.len() - 1] == w[0]
                && w[1..w.len() - 1].iter().all(|&a| a == 2)
        };

        let seeds = [
            vec![0, 0],
            vec![1, 1],
            vec![0, 2, 0],
            vec![1, 2, 1],
            vec![0, 2, 2, 0],
            vec![1, 2, 2, 1],
        ]
        .into_iter()
        .map(|w| (w, true))
        .collect::<Vec<_>>();

        let r = fit(
            &[Role::Internal, Role::Internal, Role::Internal],
            &seeds,
            |w| Ok(oracle(w)),
            row_cache,
        )
        .unwrap();

        let h = r
            .hypothesis
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", r.stopped));

        let count = enumerate(3, 8, |w| assert_eq!(h.accepts(w), oracle(w), "{w:?}"));

        assert_eq!(count, 9841);
        assert!(r.refinements > 0);
        println!(
            "sequential: queries={} states={} refinements={} comparisons={count}",
            r.queries, r.states, r.refinements
        );
    }
}

#[test]
fn malformed_roles_conflicts_and_callback_errors_are_visible() {
    for row_cache in [RowCache::Disabled, RowCache::Enabled] {
        assert!(
            fit(
                &[Role::Internal],
                &[(vec![0], true), (vec![0], false)],
                |_| Ok(true),
                row_cache
            )
            .is_err()
        );
        assert!(
            fit(
                &[Role::Internal],
                &[(vec![0], true)],
                |_| Err(RunError::Solver(crate::SolverError("transport".into()))),
                row_cache
            )
            .unwrap_err()
            .to_string()
            .contains("transport")
        );

        let r = fit(
            &[Role::Call, Role::Return],
            &[(vec![1], true)],
            |_| panic!("no query for refuted roles"),
            row_cache,
        )
        .unwrap();

        assert!(r.hypothesis.is_none());
        assert_eq!(r.queries, 0);
    }
}

#[test]
fn thousands_of_repetitive_positive_rows_do_not_saturate_accesses() {
    for row_cache in [RowCache::Disabled, RowCache::Enabled] {
        let oracle = |w: &[usize]| {
            w.len() >= 2
                && w[0] < 2
                && w[w.len() - 1] == w[0]
                && w[1..w.len() - 1].iter().all(|&a| a == 2)
        };

        let mut paid = vec![];

        for n in 0..=450 {
            for bit in 0..2 {
                let w = joined(&[bit], &vec![2; n], &[bit]);
                for _ in 0..4 {
                    paid.push((w.clone(), true));
                }
            }
        }

        assert_eq!(paid.len(), 3608);

        let r = fit(
            &[Role::Internal, Role::Internal, Role::Internal],
            &paid,
            |w| Ok(oracle(w)),
            row_cache,
        )
        .unwrap();

        let h = r
            .hypothesis
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", r.stopped));

        assert!(paid.iter().all(|(w, b)| h.accepts(w) == *b));
        assert!(h.n <= 63 && h.dims.iter().all(|&d| d <= 63));
        assert_eq!(h.dims.iter().sum::<usize>(), h.n);
        assert!(r.access_words < 64);
        assert!(r.queries < 2000);
        assert!(h.accepts(&joined(&[1], &vec![2; 451], &[1])));
        assert!(!h.accepts(&joined(&[1], &vec![2; 451], &[0])));
        println!(
            "repetitive: supplied={} distinct-retained={} queries={} accesses={} states={}",
            paid.len(),
            r.evidence.len() - r.queries,
            r.queries,
            r.access_words,
            r.states
        );
    }
}

fn fit(
    roles: &[Role],
    paid: &[(Word, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, RunError>,
    row_cache: RowCache,
) -> Result<FitResult, RunError> {
    fit_with_kernel(
        roles,
        paid,
        probe,
        row_cache,
        std::rc::Rc::new(kernel::ExactKernel),
    )
}
