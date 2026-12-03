//! Semantic regression gate for the public learner, independent of model layout.

use learner::{HybridExplorer, Learner, LearningConfig, Termination};
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
enum Language {
    UnaryParity,
    BinaryParity,
    TwoBracketTypes,
}

impl Language {
    fn alphabet_size(self) -> usize {
        match self {
            Self::UnaryParity => 1,
            Self::BinaryParity => 2,
            Self::TwoBracketTypes => 5,
        }
    }

    fn accepts(self, word: &[usize]) -> bool {
        match self {
            Self::UnaryParity => word.len().is_multiple_of(2),
            Self::BinaryParity => word
                .iter()
                .filter(|&&symbol| symbol == 0)
                .count()
                .is_multiple_of(2),
            Self::TwoBracketTypes => {
                let mut stack = Vec::new();

                for &symbol in word {
                    match symbol {
                        0 | 3 => stack.push(symbol),
                        1 if stack.pop() == Some(0) => (),
                        4 if stack.pop() == Some(3) => (),
                        2 => (),
                        _ => return false,
                    }
                }

                stack.is_empty()
            }
        }
    }

    fn extrapolation_words(self, query_word_limit: usize) -> Vec<Vec<usize>> {
        match self {
            Self::UnaryParity | Self::BinaryParity => (1..=64)
                .map(|extra| vec![0; query_word_limit + extra])
                .collect(),
            Self::TwoBracketTypes => {
                let mut words = Vec::new();

                for depth in [8, 17, 65, query_word_limit + 1] {
                    let mut word = (0..depth)
                        .map(|level| if level.is_multiple_of(2) { 0 } else { 3 })
                        .collect::<Vec<_>>();
                    let returns = word
                        .iter()
                        .rev()
                        .map(|symbol| symbol + 1)
                        .collect::<Vec<_>>();

                    word.push(2);
                    word.extend(returns);
                    words.push(word.clone());

                    word[depth + 1] = if word[depth + 1] == 1 { 4 } else { 1 };
                    words.push(word);
                }

                words
            }
        }
    }
}

#[derive(Default, Debug)]
struct Predictions {
    true_positive: usize,
    true_negative: usize,
    false_positive: usize,
    false_negative: usize,
    unseen_positive: usize,
    unseen_negative: usize,
}

fn short_words(alphabet: usize, prefix: &mut Vec<usize>, check: &mut impl FnMut(&[usize])) {
    check(prefix);

    if prefix.len() == 6 {
        return;
    }

    for symbol in 0..alphabet {
        prefix.push(symbol);
        short_words(alphabet, prefix, check);
        prefix.pop();
    }
}

fn check_learning(language: Language, hybrid: bool) {
    let config = LearningConfig {
        mq: 2_000,
        polls: 200_000,
        wall: Duration::from_secs(60),
        ..LearningConfig::default()
    };
    let learner = if hybrid {
        Learner::default().with_explorer(HybridExplorer)
    } else {
        Learner::default()
    };
    let mut actual_mq = 0;
    let mut queried_symbols = 0;

    // No roles, positive examples or evaluation words are passed into training.
    let result = learner
        .learn_indices(
            language.alphabet_size(),
            |word| {
                actual_mq += 1;
                queried_symbols += word.len();
                language.accepts(word)
            },
            &[],
            &config,
        )
        .unwrap();

    assert_eq!(
        actual_mq,
        result.stats().mq,
        "{language:?}, hybrid={hybrid}"
    );
    assert_eq!(queried_symbols, result.stats().symbols);
    assert!(actual_mq <= config.mq);
    assert!(result.model_validation_error().is_none());
    assert!(!matches!(result.stop_reason(), Termination::Failed(_)));

    let model = result.model().unwrap_or_else(|| {
        panic!(
            "lost model for {language:?}, hybrid={hybrid}: {}",
            result.stop_reason()
        )
    });
    let mut predictions = Predictions::default();
    let mut check = |word: &[usize]| {
        let actual = language.accepts(word);
        let predicted = model.accepts_indices(word).unwrap();

        match (actual, predicted) {
            (true, true) => predictions.true_positive += 1,
            (false, false) => predictions.true_negative += 1,
            (false, true) => predictions.false_positive += 1,
            (true, false) => predictions.false_negative += 1,
        }

        if !result.transcript().contains_key(word) {
            if actual {
                predictions.unseen_positive += 1;
            } else {
                predictions.unseen_negative += 1;
            }
        }
    };

    short_words(language.alphabet_size(), &mut Vec::new(), &mut check);

    // These words are generated after training. Words above the query length
    // limit guarantee coverage outside the paid transcript for both labels.
    for word in language.extrapolation_words(config.word) {
        check(&word);
    }

    assert!(predictions.true_positive > 0 && predictions.true_negative > 0);
    assert!(predictions.unseen_positive > 0 && predictions.unseen_negative > 0);
    assert_eq!(
        (predictions.false_negative, predictions.false_positive),
        (0, 0),
        "semantic regression for {language:?}, hybrid={hybrid}: {predictions:?}",
    );
}

#[test]
fn standard_learning_preserves_known_language_predictions() {
    for language in [
        Language::UnaryParity,
        Language::BinaryParity,
        Language::TwoBracketTypes,
    ] {
        check_learning(language, false);
    }
}

#[test]
fn hybrid_learning_preserves_known_language_predictions() {
    for language in [
        Language::UnaryParity,
        Language::BinaryParity,
        Language::TwoBracketTypes,
    ] {
        check_learning(language, true);
    }
}
