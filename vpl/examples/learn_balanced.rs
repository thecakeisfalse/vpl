//! Learn a nesting language from atomic characters without supplied roles.
use std::time::Duration;
use vpl::{Alphabet, LearningConfig, learn};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let alphabet = Alphabet::new(['(', ')', 'x'])?;
    let config = LearningConfig {
        mq: 2000,
        wall: Duration::from_secs(30),
        ..LearningConfig::default()
    };
    let result = learn(&alphabet, &mut membership, &[], &config)?;
    println!("stop={}, MQ={}", result.stop_reason(), result.stats().mq);
    if let Some(error) = result.model_validation_error() {
        eprintln!("model validation: {error}");
    }
    if let Some(model) = result.model() {
        println!("rank={}, inferred roles={:?}", model.rank(), model.roles());
        let word = alphabet.encode(&['(', 'x', ')'])?;
        println!("prediction for (x): {}", model.accepts(&word)?);
    } else {
        println!("No model within the given resources");
    }
    Ok(())
}
