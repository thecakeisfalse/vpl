use super::*;

#[test]
fn exported_tensors_match_canonical_tree_evaluation() {
    let positives = vec![vec![0, 2, 1], vec![0, 0, 2, 1, 1], vec![2]];
    let local = LocalAutomaton::from_positives(3, &positives, None);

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
            let tree = arena.encode(&word, h.model().roles()).unwrap();

            use model::TreeAutomaton;

            let automaton = h.model().automaton();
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
