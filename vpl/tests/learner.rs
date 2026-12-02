//! End-to-end public library checks with unknown visibility roles.

use std::time::Duration;
use vpl::{Alphabet, LearningConfig, learn, learn_indices};

fn config() -> LearningConfig {
    LearningConfig {
        mq: 1000,
        polls: 200_000,
        wall: Duration::from_secs(30),
        ..LearningConfig::default()
    }
}

fn balanced(word: &[char]) -> bool {
    let mut depth = 0usize;
    for symbol in word {
        match symbol {
            '(' => depth += 1,
            ')' if depth == 0 => return false,
            ')' => depth -= 1,
            'x' => (),
            _ => return false,
        }
    }
    depth == 0
}

#[test]
fn seedless_regular_language_produces_a_checked_model() {
    let result = learn_indices(1, |word| word.len().is_multiple_of(2), &[], &config()).unwrap();
    assert!(result.model_validation_error().is_none());
    let model = result
        .model()
        .unwrap_or_else(|| panic!("{}", result.stop_reason()));
    assert!(model.rank() > 0);
    assert!(result.stats().mq <= config().mq);
    for length in 0usize..=16 {
        assert_eq!(
            model.accepts_indices(&vec![0; length]).unwrap(),
            length.is_multiple_of(2)
        );
    }
    for (word, &label) in result.transcript() {
        assert_eq!(model.accepts_indices(word).unwrap(), label);
    }
}

#[test]
fn generic_character_oracle_with_optional_verified_seeds_runs_the_full_learner() {
    let alphabet = Alphabet::new(['(', ')', 'x']).unwrap();
    let seeds = ["", "x", "()", "(x)"]
        .map(|word| alphabet.encode(&word.chars().collect::<Vec<_>>()).unwrap());
    let mut actual_calls = 0usize;
    let result = learn(
        &alphabet,
        &mut |word| {
            actual_calls += 1;
            balanced(word)
        },
        &seeds,
        &config(),
    )
    .unwrap();
    assert_eq!(result.stats().mq, actual_calls);
    assert!(result.model_validation_error().is_none());
    let model = result
        .model()
        .unwrap_or_else(|| panic!("{}", result.stop_reason()));
    assert!(model.rank() > 0);
    assert_eq!(result.seed_report().positive_seed_words, seeds.len());
    for seed in &seeds {
        assert!(model.accepts(seed).unwrap());
    }
    for (word, &label) in result.transcript() {
        assert_eq!(model.accepts_indices(word).unwrap(), label);
    }
}
