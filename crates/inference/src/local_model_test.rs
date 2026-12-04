use super::*;
use crate::error::Error;
use kernel::Role;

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
            model.model.rank(),
            model.model.dimensions().iter().sum::<usize>()
        );
        assert!(model.model.rank() <= 63);
    }

    assert!(
        result
            .hypotheses
            .iter()
            .any(|h| h.model.roles() == [Role::Call, Role::Return, Role::Internal])
    );

    let h = result
        .hypotheses
        .iter()
        .find(|h| h.model.roles() == [Role::Call, Role::Return, Role::Internal])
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

    assert!(separator_candidates(5, &positives).contains(&4));

    let local = Local::from_positives(5, &positives, Some(4));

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
fn exported_tensors_match_canonical_tree_evaluation() {
    let positives = vec![vec![0, 2, 1], vec![0, 0, 2, 1, 1], vec![2]];
    let local = Local::from_positives(3, &positives, None);

    let h = local
        .export(
            vec![Role::Call, Role::Return, Role::Internal],
            &positives,
            &kernel::ExactKernel,
        )
        .unwrap();

    let mut arena = crate::tree::Arena::new(100_000, 256);
    let mut frontier = vec![Vec::new()];

    for _ in 0..=5 {
        let mut next = Vec::new();

        for word in frontier {
            let tree = arena.encode(&word, h.model.roles()).unwrap();

            use model::TreeAutomaton;

            let automaton = h.model.automaton();
            let state = arena.fold(tree, 0, |operation, children| {
                automaton.transition(operation, children).unwrap()
            });

            assert_eq!(automaton.is_accepting(&state), h.accepts(&word), "{word:?}");

            for a in 0..3 {
                let mut child = word.clone();
                child.push(a);
                next.push(child);
            }
        }

        frontier = next;
    }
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
    search_with_kernel(alphabet_size, evidence, probe, &kernel::ExactKernel)
}
