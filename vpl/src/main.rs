#![forbid(unsafe_code)]
//! Learn balanced parentheses with an internal symbol from membership alone.

fn membership(word: &[char]) -> bool {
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

fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use engine::{Learner, LearningConfig};
    use kernel::Alphabet;
    use std::time::Duration;

    let alphabet = Alphabet::new(['(', ')', 'x']).context("create the example alphabet")?;

    let config = LearningConfig {
        mq: 2_000,
        polls: 200_000,
        wall: Duration::from_secs(30),
        ..LearningConfig::default()
    };

    println!("Language: balanced parentheses with an internal symbol x");

    let learner = Learner::new(
        std::rc::Rc::new(kernel::ExactKernel),
        engine::DirectedSearch,
    );

    let result = learner
        .learn(&alphabet, &mut membership, &[], &config)
        .context("learn the example language")?;

    println!(
        "Stop: {}; learning MQ: {}",
        result.stop_reason(),
        result.stats().mq
    );

    if let engine::Termination::Failed(error) = result.stop_reason() {
        return Err(anyhow::Error::new(error.clone()).context("learning failed"));
    }

    if let Some(error) = result.model_validation_error() {
        eprintln!("Model validation: {error}");
    }

    let Some(model) = result.model() else {
        println!("No model within the given resources");
        return Ok(());
    };

    println!(
        "Rank: {}; inferred roles: {:?}",
        model.rank(),
        model.roles()
    );
    println!("This is a learned approximation, not an equivalence certificate.");

    for text in ["", "x", "()", "(x)", "(()x)", "(", "())", ")("] {
        let symbols: Vec<_> = text.chars().collect();
        let word = alphabet
            .encode(&symbols)
            .with_context(|| format!("encode example {text:?}"))?;

        println!(
            "{text:?}: prediction={}, membership={}",
            model
                .accepts(&word)
                .with_context(|| format!("evaluate example {text:?}"))?,
            membership(&symbols)
        );
    }

    Ok(())
}
