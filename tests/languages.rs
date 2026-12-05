//! Atomic membership examples and opt-in learning regression for five languages.

mod grammar;
mod json;
mod lisp;
mod mathexpr;
mod while_lang;
mod xml;

use engine::{Learner, LearningConfig};
use grammar::Grammar;
use serde::Deserialize;
use std::error::Error;

#[derive(Deserialize)]
struct Fixture {
    name: String,
    alphabet: Vec<String>,
    mq: usize,
    seeds: Vec<Vec<usize>>,
    corpus_rows: usize,
    rows: Vec<ReferenceRow>,
    oracle_checks: Vec<OracleCheck>,
}

#[derive(Deserialize)]
struct ReferenceRow {
    word: Vec<usize>,
    label: bool,
    seedless: bool,
    seeded: bool,
}

#[derive(Deserialize)]
struct OracleCheck {
    word: Vec<usize>,
    label: bool,
}

fn fixtures() -> Result<Vec<Fixture>, serde_json::Error> {
    serde_json::from_str(include_str!("languages.json"))
}

fn languages() -> [(&'static str, &'static Grammar); 5] {
    [
        ("json", &json::GRAMMAR),
        ("lisp", &lisp::GRAMMAR),
        ("xml", &xml::GRAMMAR),
        ("while", &while_lang::GRAMMAR),
        ("mathexpr", &mathexpr::GRAMMAR),
    ]
}

fn check_oracle(name: &str, grammar: &Grammar) -> Result<(), Box<dyn Error>> {
    grammar.validate();

    let fixture = fixtures()?
        .into_iter()
        .find(|fixture| fixture.name == name)
        .ok_or_else(|| format!("missing {name} fixture"))?;

    assert_eq!(grammar.alphabet, fixture.alphabet);
    assert!(!grammar.accepts(&[]));
    assert!(!grammar.accepts(&[grammar.alphabet.len()]));

    for (index, row) in fixture.rows.iter().enumerate() {
        assert_eq!(
            grammar.accepts(&row.word),
            row.label,
            "{name} reference row {index}: {:?}",
            row.word
        );
    }

    for (index, row) in fixture.oracle_checks.iter().enumerate() {
        assert_eq!(
            grammar.accepts(&row.word),
            row.label,
            "{name} differential row {index}: {:?}",
            row.word
        );
    }

    for seed in &fixture.seeds {
        assert!(grammar.accepts(seed), "invalid {name} seed: {seed:?}");
    }

    Ok(())
}

#[test]
fn json_membership() -> Result<(), Box<dyn Error>> {
    check_oracle("json", &json::GRAMMAR)
}

#[test]
fn lisp_membership() -> Result<(), Box<dyn Error>> {
    check_oracle("lisp", &lisp::GRAMMAR)
}

#[test]
fn xml_membership() -> Result<(), Box<dyn Error>> {
    check_oracle("xml", &xml::GRAMMAR)
}

#[test]
fn while_membership() -> Result<(), Box<dyn Error>> {
    check_oracle("while", &while_lang::GRAMMAR)
}

#[test]
fn mathexpr_membership() -> Result<(), Box<dyn Error>> {
    check_oracle("mathexpr", &mathexpr::GRAMMAR)
}

#[test]
#[ignore = "ten full learning runs; use release mode and allow up to 90 minutes"]
fn learning_regression() -> Result<(), Box<dyn Error>> {
    let fixtures = fixtures()?;
    let mut regressions = Vec::new();

    for (name, grammar) in languages() {
        grammar.validate();

        let fixture = fixtures
            .iter()
            .find(|fixture| fixture.name == name)
            .ok_or_else(|| format!("missing {name} fixture"))?;

        assert_eq!(grammar.alphabet, fixture.alphabet);

        for seeded in [false, true] {
            let config = LearningConfig {
                mq: fixture.mq,
                ..LearningConfig::default()
            };
            let seeds = if seeded {
                fixture.seeds.as_slice()
            } else {
                &[]
            };
            let result = Learner::default().learn_indices(
                grammar.alphabet.len(),
                |word| grammar.accepts(word),
                seeds,
                &config,
            )?;
            let Some(model) = result.model() else {
                regressions.push(format!(
                    "{name} seeded={seeded}: no model ({})",
                    result.stop_reason()
                ));
                continue;
            };
            let mut recalled = 0;
            let mut false_negatives = 0;
            let mut false_positives = 0;

            for (index, row) in fixture.rows.iter().enumerate() {
                let predicted = model.accepts_indices(&row.word)?;
                let baseline = if seeded { row.seeded } else { row.seedless };

                if index < fixture.corpus_rows {
                    recalled += usize::from(predicted);
                } else {
                    false_negatives += usize::from(row.label && !predicted);
                    false_positives += usize::from(!row.label && predicted);
                }

                if baseline == row.label && predicted != row.label {
                    regressions.push(format!(
                        "{name} seeded={seeded}: lost reference row {index}: {:?}",
                        row.word
                    ));
                }
            }

            println!(
                "{name} seeded={seeded}: MQ={}, seconds={:.2}, recall={recalled}/{}, stress FN={false_negatives}, FP={false_positives}, stop={}",
                result.stats().mq,
                result.elapsed_micros() as f64 / 1_000_000.0,
                fixture.corpus_rows,
                result.stop_reason()
            );
        }
    }

    assert!(
        regressions.is_empty(),
        "{} regressions: {regressions:#?}",
        regressions.len()
    );
    Ok(())
}
