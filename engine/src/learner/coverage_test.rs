use super::*;
use crate::RunError;

#[test]
fn bounded_and_only_verified_anchors_on_permuted_alphabets() {
    for permutation in [[0, 1, 2, 3, 4, 5, 6], [4, 2, 6, 0, 5, 1, 3]] {
        let remap = |word: &[usize]| word.iter().map(|&a| permutation[a]).collect::<Vec<_>>();

        let accepted: BTreeSet<_> = [
            vec![4],
            vec![4, 1, 2, 1, 4],
            vec![5, 1, 2, 1, 0],
            vec![6, 1, 4, 1, 2, 1, 4],
            vec![3, 1, 4, 1, 5, 1, 4, 1, 0, 1, 4],
            vec![0, 4, 2],
        ]
        .iter()
        .map(|w| remap(w))
        .collect();

        let mut calls = 0;

        let result = acquire(7, &remap(&[4]), 50_000, 64, |word| {
            calls += 1;
            Ok(accepted.contains(word))
        })
        .unwrap();

        assert_eq!(calls, result.queries);
        assert!(calls <= 50_000);
        assert!(result.anchors.iter().all(|w| accepted.contains(w)));

        for expected in [
            vec![5, 1, 2, 1, 0],
            vec![6, 1, 4, 1, 2, 1, 4],
            vec![3, 1, 4, 1, 5, 1, 4, 1, 0, 1, 4],
            vec![0, 4, 2],
        ] {
            assert!(
                result.anchors.contains(&remap(&expected)),
                "missed {expected:?} under {permutation:?}"
            );
        }
    }
}

#[test]
fn empty_seed_finds_nonempty_pairs_and_obeys_small_caps() {
    let mut queried = BTreeSet::new();

    let result = acquire(4, &[], 20, 2, |word| {
        assert!(word.len() <= 2);
        assert!(queried.insert(word.to_vec()));

        Ok(word == [3, 2])
    })
    .unwrap();

    assert!(result.queries <= 20);
    assert!(result.anchors.contains(&vec![3, 2]));
    assert_eq!(result.positives, 1);
    assert_eq!(acquire(4, &[], 0, 2, |_| panic!()).unwrap().queries, 0);
}

#[test]
fn replacement_and_insertion_use_complete_word_labels() {
    let accepted: BTreeSet<_> = [vec![5, 2, 3], vec![5, 4, 3], vec![1, 5, 2, 3]]
        .into_iter()
        .collect();
    let result = acquire(6, &[5, 2, 3], 4000, 16, |w| Ok(accepted.contains(w))).unwrap();
    assert!(result.anchors.contains(&vec![5, 4, 3]));
    assert!(result.anchors.contains(&vec![1, 5, 2, 3]));
}

#[test]
fn errors_and_invalid_seeds_are_visible() {
    assert!(acquire(2, &[2], 4, 8, |_| panic!()).is_err());
    assert_eq!(
        acquire(2, &[0], 4, 8, |_| Err(RunError::Solver(
            crate::SolverError("stop".into())
        )))
        .err()
        .map(|error| error.to_string())
        .as_deref(),
        Some("stop")
    );
}
