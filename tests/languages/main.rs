//! Atomic membership examples and opt-in learning regression for five languages.

#![forbid(unsafe_code)]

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

#[derive(Clone, Copy)]
struct Language {
    grammar: &'static Grammar,
    fixture: &'static str,
}

const JSON: Language = Language {
    grammar: &json::GRAMMAR,
    fixture: include_str!("fixtures/json.json"),
};

const LISP: Language = Language {
    grammar: &lisp::GRAMMAR,
    fixture: include_str!("fixtures/lisp.json"),
};

const XML: Language = Language {
    grammar: &xml::GRAMMAR,
    fixture: include_str!("fixtures/xml.json"),
};

const WHILE: Language = Language {
    grammar: &while_lang::GRAMMAR,
    fixture: include_str!("fixtures/while.json"),
};

const MATH_EXPR: Language = Language {
    grammar: &mathexpr::GRAMMAR,
    fixture: include_str!("fixtures/mathexpr.json"),
};

impl Language {
    fn fixture(self) -> Result<Fixture, serde_json::Error> {
        serde_json::from_str(self.fixture)
    }
}

fn check_oracle(language: Language) -> Result<(), Box<dyn Error>> {
    let grammar = language.grammar;
    let fixture = language.fixture()?;
    let name = &fixture.name;

    grammar.validate();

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
    check_oracle(JSON)
}

#[test]
fn lisp_membership() -> Result<(), Box<dyn Error>> {
    check_oracle(LISP)
}

#[test]
fn xml_membership() -> Result<(), Box<dyn Error>> {
    check_oracle(XML)
}

#[test]
fn while_membership() -> Result<(), Box<dyn Error>> {
    check_oracle(WHILE)
}

#[test]
fn mathexpr_membership() -> Result<(), Box<dyn Error>> {
    check_oracle(MATH_EXPR)
}

#[test]
#[ignore = "ten full learning runs; use release mode and allow up to 90 minutes"]
fn learning_regression() -> Result<(), Box<dyn Error>> {
    let mut regressions = Vec::new();

    for language in [JSON, LISP, XML, WHILE, MATH_EXPR] {
        let grammar = language.grammar;
        let fixture = language.fixture()?;
        let name = &fixture.name;

        grammar.validate();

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
