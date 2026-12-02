use super::*;
use crate::RunError;

// The local nested fragment is deliberately NOT a standalone positive.
// IDs have no semantic meaning to discovery, only to this toy oracle.
fn nested(w: &[usize]) -> bool {
    if w.first() != Some(&81) || w.last() != Some(&13) || w.len() < 3 {
        return false;
    }

    let inner = &w[1..w.len() - 1];
    let depth = inner.iter().take_while(|&&s| s == 47).count();

    inner.len() == depth * 2 + 1
        && inner[depth] == 205
        && inner[depth + 1..].iter().all(|&s| s == 6)
}

#[test]
fn short_contextual_fillers_enable_several_recursive_layers() {
    let result = discover(&[vec![81, 47, 205, 6, 13]], |w| Ok(nested(w))).unwrap();

    assert!(result.positives.iter().all(|w| nested(w)));
    assert!(result.positives.contains(&vec![81, 205, 13]));
    assert!(result.positives.iter().any(|w| w.len() >= 11));
    assert!(result.inferred_types > 0);
    assert!(result.local_constructors > 0);
    assert!(result.queries <= MAX_QUERIES);
    assert_eq!(result.generated_positives + 1, result.positives.len());
}

#[test]
fn false_seeds_are_never_used_and_duplicate_queries_are_cached() {
    let mut calls = BTreeSet::new();

    let result = discover(&[vec![4], vec![4], vec![5]], |w| {
        assert!(
            calls.insert(w.to_vec()),
            "physical duplicate membership query"
        );

        Ok(w == [4])
    })
    .unwrap();

    assert_eq!(result.rejected_seeds, 1);
    assert_eq!(result.positives, vec![vec![4]]);
    assert_eq!(result.queries, calls.len());
}

#[test]
fn errors_propagate_and_empty_input_has_no_oracle_calls() {
    assert!(
        discover(&[vec![1]], |_| Err(RunError::Solver(crate::SolverError(
            "oracle unavailable".into()
        ))))
        .unwrap_err()
        .to_string()
        .contains("oracle unavailable")
    );

    let result = discover(&[], |_| panic!("empty input must not probe")).unwrap();

    assert_eq!(result.queries, 0);
    assert!(result.positives.is_empty());
}
