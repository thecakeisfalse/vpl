use super::*;
use crate::DefaultLocalSearch;
use crate::error::Error;
use kernel::Role;
use std::collections::BTreeSet;

fn nested(w: &[usize]) -> bool {
    let mut depth = 0;

    for &a in w {
        match a {
            0 => depth += 1,
            1 => {
                if depth == 0 {
                    return false;
                }

                depth -= 1;
            }
            2 => {}
            _ => return false,
        }
    }

    depth == 0
}

#[test]
fn active_visibility_exports_audited_recursive_hyp() {
    let paid = vec![
        (vec![0, 2, 1], true),
        (vec![2], true),
        (vec![0, 0, 2, 1, 1], true),
        (vec![], true),
    ];

    let mut physical = BTreeSet::new();

    let result = search(3, &paid, |w| {
        assert!(physical.insert(w.to_vec()));

        Ok(nested(w))
    })
    .unwrap();

    assert_eq!(result.queries, physical.len());
    assert!(result.queries <= MAX_QUERIES);
    assert!(!result.hypotheses.is_empty());

    for model in &result.hypotheses {
        assert!(
            paid.iter()
                .all(|(word, label)| model.accepts(word) == *label)
        );
        assert!(
            physical
                .iter()
                .all(|word| model.accepts(word) == nested(word))
        );
    }

    for model in &result.hypotheses {
        assert_eq!(
            model.model().rank(),
            model.model().dimensions().iter().sum::<usize>()
        );
        assert!(model.model().rank() <= 63);
    }

    assert!(
        result
            .hypotheses
            .iter()
            .any(|h| h.model().roles() == [Role::Call, Role::Return, Role::Internal])
    );

    let h = result
        .hypotheses
        .iter()
        .find(|h| h.model().roles() == [Role::Call, Role::Return, Role::Internal])
        .unwrap();

    assert!(h.accepts(&[0, 0, 0, 2, 1, 1, 1]));
    assert!(!h.accepts(&[0, 2]));
    assert!(!h.accepts(&[1, 2]));
}

#[test]
fn quotient_local_dfa_preserves_boundary_and_paid_negatives() {
    let paid = vec![(vec![0, 1], true), (vec![0, 2], true), (vec![1], false)];
    let result = search(3, &paid, |w| Ok(w == [0, 1] || w == [0, 2])).unwrap();

    assert!(!result.hypotheses.is_empty());

    for h in result.hypotheses {
        assert!(h.accepts(&[0, 1]));
        assert!(h.accepts(&[0, 2]));
        assert!(!h.accepts(&[1]));
        assert!(!h.accepts(&[0]));
    }
}

#[test]
fn projected_separator_remembers_preceding_atom_and_enforces_placement() {
    let positives = vec![vec![0, 4, 1], vec![2, 4, 3]];

    assert!(
        DefaultLocalSearch
            .separators(5, &positives)
            .expect("the default policy is infallible")
            .contains(&4)
    );

    let local = LocalAutomaton::from_positives(5, &positives, Some(4));

    let h = local
        .export(vec![Role::Internal; 5], &positives, &kernel::ExactKernel)
        .unwrap();

    assert!(h.accepts(&[0, 4, 1]));
    assert!(h.accepts(&[2, 4, 3]));
    assert!(!h.accepts(&[0, 4, 3]), "separator must retain predecessor");
    assert!(!h.accepts(&[0, 1]), "observed placement still required");
    assert!(
        !h.accepts(&[0, 4, 4, 1]),
        "unseen duplicate separators reject"
    );
    assert!(!h.accepts(&[4, 0, 4, 1]));
}

#[test]
fn conflicts_and_failures_are_explicit() {
    assert!(search(1, &[(vec![0], true), (vec![0], false)], |_| Ok(true)).is_err());
    assert!(search(1, &[(vec![1], true)], |_| Ok(true)).is_err());
    assert!(
        search(2, &[(vec![0, 1], true)], |_| Err(Error::callback(
            std::io::Error::other("paid probe failed")
        )))
        .is_err()
    );
}

#[test]
fn correlated_finite_data_can_refute_the_entire_local_family() {
    let paid = vec![
        (vec![0, 1, 0], true),
        (vec![1, 0, 1], true),
        (vec![0, 1], false),
        (vec![1, 0], false),
    ];

    let result = search(2, &paid, |w| Ok(w == [0, 1, 0] || w == [1, 0, 1])).unwrap();

    assert!(result.hypotheses.is_empty());
    assert!(result.rejected_models > 0);
}

fn search(
    alphabet_size: usize,
    evidence: &[(Vec<usize>, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
) -> Result<SearchResult<'static, kernel::ExactKernel>, Error> {
    search_with_kernel(
        alphabet_size,
        evidence,
        probe,
        &kernel::ExactKernel,
        &mut DefaultLocalSearch,
    )
}

#[test]
fn custom_local_policy_is_validated_and_actual_refutations_remove_its_models() -> Result<(), Error>
{
    use crate::{BracketAnchor, LocalProbe, LocalSearchPolicy};

    #[derive(Default)]
    struct Policy {
        attempts: Vec<usize>,
    }

    impl LocalSearchPolicy for Policy {
        fn anchors(&mut self, _: &[Vec<usize>], _: usize) -> Result<Vec<BracketAnchor>, Error> {
            Ok(vec![
                BracketAnchor {
                    word: vec![0, 1, 0],
                    call_position: 0,
                    return_position: usize::MAX,
                },
                BracketAnchor {
                    word: vec![0, 1],
                    call_position: 0,
                    return_position: 1,
                },
            ])
        }

        fn roles(
            &mut self,
            alphabet: usize,
            positives: &[Vec<usize>],
            _: &[crate::BracketHint],
            balanced: &dyn Fn(&[usize], &[Role]) -> bool,
        ) -> Result<Vec<Vec<Role>>, Error> {
            let roles = vec![Role::Internal; alphabet];

            assert!(positives.iter().all(|word| balanced(word, &roles)));
            Ok(vec![vec![], roles])
        }

        fn separators(&mut self, _: usize, _: &[Vec<usize>]) -> Result<Vec<usize>, Error> {
            Ok(vec![usize::MAX])
        }

        fn propose(&mut self, input: &LocalProbe<'_>) -> Result<Option<Vec<usize>>, Error> {
            self.attempts.push(input.attempt);
            assert!((input.predict)(&[0]));
            assert!(
                input
                    .graph
                    .transition(input.graph.initial_state(), 0)
                    .is_some()
            );

            Ok(Some(match input.attempt {
                0 => vec![usize::MAX],
                1 => vec![0; input.word_limit + 1],
                _ => vec![0],
            }))
        }
    }

    let mut policy = Policy::default();
    let mut queried = vec![];
    let result = search_with_kernel(
        2,
        &[(vec![0, 1, 0], true)],
        |word| {
            queried.push(word.to_vec());
            Ok(word == [0, 1, 0])
        },
        &kernel::ExactKernel,
        &mut policy,
    )?;

    assert_eq!(queried, [vec![0]]);
    assert_eq!(policy.attempts, [0, 1, 2]);
    assert_eq!(result.queries, 1);
    assert_eq!(result.rejected_models, 1);
    assert!(result.hypotheses.is_empty());
    assert!(result.bracket_hints.is_empty());
    Ok(())
}
