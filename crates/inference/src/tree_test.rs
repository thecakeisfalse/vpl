use super::*;

#[test]
fn decomposition_cannot_mutate_an_interned_tree_and_exports_keep_dependencies() {
    let mut arena = Arena::new(100, 20);
    let roles = [Role::Call, Role::Return, Role::Internal];
    let word = [0, 2, 1, 2];
    let root = arena.encode(&word, &roles).unwrap();
    let mut detached = arena.decompose(root);

    detached.kids.clear();

    assert_eq!(arena.query_word(root, 10).unwrap(), word);
    assert!(arena.is_well_matched(root));

    let exported = arena.certificate_nodes([root, root]);
    let ids = exported
        .iter()
        .map(|(id, _, _)| *id)
        .collect::<BTreeSet<_>>();

    assert_eq!(ids.len(), exported.len());

    for (id, _, kids) in exported {
        assert!(kids.iter().all(|kid| *kid < id && ids.contains(kid)));
    }
}

#[test]
fn a_shared_subtree_is_interpreted_once_per_fold() {
    let mut arena = Arena::new(100, 20);
    let shared = arena.add(Op::Empty { module: 1 }, &[]).unwrap();
    let root = arena
        .add(
            Op::MatchedCall {
                module: 1,
                call: 0,
                return_symbol: 1,
            },
            &[shared, shared],
        )
        .unwrap();
    let mut evaluated = 0;
    let value = arena.fold(root, 0, |_, children| {
        evaluated += 1;
        1 + children.iter().sum::<usize>()
    });

    assert_eq!(value, 3);
    assert_eq!(evaluated, 2);
}

#[test]
fn contexts_and_ill_sorted_terms_cannot_be_membership_queries() {
    let mut arena = Arena::new(100, 20);
    let context = arena
        .add(Op::Finish { module: 0 }, &[TermId::HOLE])
        .unwrap();
    let ill_sorted = arena
        .add(Op::Finish { module: 1 }, &[TermId::EMPTY])
        .unwrap();

    assert_eq!(arena.context_sort(context), Some(0));
    assert!(matches!(
        arena.query_word(context, 10).map_err(Error::into_kind),
        Err(Failure::Invariant {
            operation: "query hole"
        })
    ));
    assert!(matches!(
        arena.query_word(ill_sorted, 10).map_err(Error::into_kind),
        Err(Failure::Invariant {
            operation: "non output observation"
        })
    ));
    assert_eq!(
        arena.fold(ill_sorted, 7, |_, _: &[usize]| panic!(
            "ill-sorted terms must not be interpreted"
        )),
        7
    );
}
