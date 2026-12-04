#![forbid(unsafe_code)]
//! Learn balanced parentheses with an internal symbol from membership alone.

fn membership(word: &[char]) -> bool {
    let mut stack = vec![];

    for symbol in word {
        match symbol {
            '(' => {
                stack.push(symbol);
            }
            ')' if stack.is_empty() || stack[stack.len() - 1] != &'(' => return false,
            ')' => {
                stack.pop();
            }
            '[' => {
                stack.push(symbol);
            }
            ']' if stack.is_empty() || stack[stack.len() - 1] != &'[' => return false,
            ']' => {
                stack.pop();
            }
            'x' => (),
            _ => return false,
        }
    }

    stack.is_empty()
}

fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use engine::{Learner, LearningConfig};
    use kernel::Alphabet;
    use model::{DotPrinter, ModelPrinter};
    use std::time::Duration;
    use tracing_subscriber::{EnvFilter, filter::LevelFilter};

    let filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::INFO.into())
        .from_env()
        .context("parse RUST_LOG")?;

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init()
        .map_err(anyhow::Error::from_boxed)
        .context("initialize logging")?;

    let mut arguments = std::env::args_os().skip(1);
    let output = match arguments.next() {
        None => None,
        Some(flag) if flag == "--dot" => {
            let path = arguments.next().context("--dot requires an output path")?;

            anyhow::ensure!(arguments.next().is_none(), "usage: vpl [--dot FILE]");
            Some(std::path::PathBuf::from(path))
        }
        Some(_) => anyhow::bail!("usage: vpl [--dot FILE]"),
    };

    let alphabet =
        Alphabet::new(['(', ')', 'x', '[', ']']).context("create the example alphabet")?;

    let config = LearningConfig {
        mq: 2_000,
        polls: 200_000,
        wall: Duration::from_secs(30),
        ..LearningConfig::default()
    };

    println!("Language: balanced parentheses with an internal symbol x");

    let kernel = kernel::ExactKernel;
    let learner = Learner::new(
        &kernel,
        engine::LinearTreeFactory,
        engine::DirectedSearch,
        engine::Z3Solver::default(),
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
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
        tracing::warn!(%error, "Model validation failed");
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

    let display = DotPrinter::default()
        .print(model, &alphabet)
        .context("export the learned automaton to DOT")?;

    if let Some(path) = output {
        std::fs::write(&path, &display)
            .with_context(|| format!("write DOT to {}", path.display()))?;
    }

    println!("\n{display}\n");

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
