use super::*;
use crate::fixtures::tiny_config;

#[test]
fn invalid_seed_symbols_preserve_pre_oracle_diagnostics() {
    let mut calls = 0;

    let result = learn_indices(
        2,
        |_| {
            calls += 1;
            false
        },
        &[vec![2]],
        &tiny_config(),
    )
    .unwrap();

    assert_eq!(calls, 0);
    assert!(result.transcript().is_empty());
    assert_eq!(
        result
            .seed_report()
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("seed_symbol_out_of_alphabet")
    );
    assert_eq!(result.seed_report().failure_index, Some(0));
}

#[test]
fn physical_mq_budget_and_epsilon_seed_order_are_preserved() {
    let mut seen = Vec::new();

    let result = learn_indices(
        2,
        |word| {
            seen.push(word.to_vec());
            false
        },
        &[vec![0]],
        &tiny_config(),
    )
    .unwrap();

    assert_eq!(seen, vec![Vec::<usize>::new()]);
    assert_eq!(result.stats().mq, 1);
    assert_eq!(result.transcript().get(&Vec::new()), Some(&false));
    assert_eq!(result.seed_report().shape_checked_words, 1);
    assert_eq!(
        result
            .seed_report()
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("mq_limit")
    );
}

#[test]
fn generic_symbols_use_the_same_physical_transcript() {
    let alphabet = Alphabet::new([String::from("left"), String::from("right")]).unwrap();
    let mut seen = Vec::new();

    let result = learn(
        &alphabet,
        &mut |word: &[String]| {
            seen.push(word.to_vec());
            false
        },
        &[],
        &tiny_config(),
    )
    .unwrap();

    assert_eq!(seen, vec![Vec::<String>::new()]);
    assert_eq!(result.stats().mq, 1);
    assert!(result.seed_report().empty_list_fallback);
    assert!(result.acquisition_report().unwrap().is_none());
}
