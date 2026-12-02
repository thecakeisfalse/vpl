//! End-to-end public library checks with unknown visibility roles.

use engine::ConditionalPolicy;
use engine::{LearningConfig, learn, learn_indices};
use kernel::Alphabet;
use kernel::Role;
use std::time::Duration;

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

#[derive(Debug, Default)]
struct KernelCalls {
    dot: std::cell::Cell<usize>,
    counts: std::cell::Cell<usize>,
}

// A small independent fixture: inverses use exhaustive images rather than the
// production elimination algorithm. Count-space creation deliberately fails.
#[derive(Debug)]
struct ScriptedKernel {
    calls: std::rc::Rc<KernelCalls>,
}

impl kernel::Kernel for ScriptedKernel {
    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
        word.iter().all(|&a| a < roles.len()) && roles.iter().all(|&r| r == Role::Internal)
    }

    fn gcd(&self, mut left: u128, mut right: u128) -> u128 {
        while right != 0 {
            (left, right) = (right, left % right);
        }
        left
    }

    fn dot(&self, left: u64, right: u64) -> bool {
        self.calls.dot.set(self.calls.dot.get() + 1);
        (0..64)
            .filter(|bit| left & right & (1u64 << bit) != 0)
            .count()
            % 2
            == 1
    }

    fn combine(&self, coefficients: u64, rows: &[u64]) -> u64 {
        let mut result = 0;

        for (i, &row) in rows.iter().enumerate() {
            if coefficients & (1u64 << i) != 0 {
                result ^= row;
            }
        }

        result
    }

    fn invert(&self, rows: &[u64]) -> kernel::Result<Vec<u64>> {
        if rows.len() > 8 {
            return Err(kernel::Error::ArithmeticLimit);
        }

        (0..rows.len())
            .map(|bit| {
                (0..1u64 << rows.len())
                    .find(|&v| self.combine(v, rows) == 1 << bit)
                    .ok_or(kernel::Error::SingularMatrix)
            })
            .collect()
    }

    fn counts(&self, _: usize) -> kernel::Result<Box<dyn kernel::CountSpace>> {
        self.calls.counts.set(self.calls.counts.get() + 1);
        Err(kernel::Error::ArithmeticLimit)
    }
}

fn injected_config() -> LearningConfig {
    LearningConfig {
        mq: 512,
        polls: 200_000,
        word: 128,
        height: 256,
        wall: Duration::from_secs(30),
        ..Default::default()
    }
}

#[test]
fn selected_kernel_is_retained_for_audits_and_later_model_prediction() {
    let calls = std::rc::Rc::new(KernelCalls::default());
    let backend = std::rc::Rc::new(ScriptedKernel {
        calls: calls.clone(),
    });

    let cfg = LearningConfig {
        mq: 128,
        ..injected_config()
    };

    let search = engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new()));
    let result = engine::Learner::new(backend.clone(), search)
        .learn_indices(1, |word| word.len().is_multiple_of(2), &[], &cfg)
        .unwrap();

    drop(backend);

    let before = calls.dot.get();

    assert!(before > 0, "publication must use the selected evaluator");

    let model = result
        .model()
        .expect("the small parity target needs a model");

    assert!(!model.accepts_indices(&[0, 0, 0]).unwrap());
    assert!(
        calls.dot.get() > before,
        "returned prediction must retain the selected evaluator"
    );
    assert!(result.model_validation_error().is_none());
    assert!(result.stats().mq <= cfg.mq);

    let serialized: serde_json::Value = serde_json::from_str(&model.to_json()).unwrap();

    assert!(serialized.get("kernel").is_none());
}

#[test]
fn count_backend_failure_is_recorded_without_losing_paid_evidence() {
    let calls = std::rc::Rc::new(KernelCalls::default());
    let backend = std::rc::Rc::new(ScriptedKernel {
        calls: calls.clone(),
    });

    let cfg = LearningConfig {
        mq: 8,
        polls: 1_000,
        workers: Some(2),
        live_workers: 2,
        ..injected_config()
    };

    let search = engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new()));
    let mut physical = 0;

    let result = engine::Learner::new(backend, search)
        .learn_indices(
            1,
            |word| {
                physical += 1;
                word.is_empty()
            },
            &[vec![]],
            &cfg,
        )
        .unwrap();

    assert!(calls.counts.get() > 0);
    assert!(result.stats().kernel_error.is_some());
    assert_eq!(result.stats().mq, physical);
    assert_eq!(result.transcript().get(&vec![]), Some(&true));
}

fn sparse_target(word: &[usize]) -> bool {
    word.is_empty() || word.len() == 47
}

struct RefutingSearch {
    starts: std::rc::Rc<std::cell::Cell<usize>>,
}

impl engine::CounterexampleSearch for RefutingSearch {
    fn start(
        &mut self,
        _: &engine::SearchStart<'_>,
    ) -> Result<Box<dyn engine::SearchSession>, engine::SearchError> {
        self.starts.set(self.starts.get() + 1);
        Ok(Box::new(RefutingSession { used: false }))
    }
}

struct RefutingSession {
    used: bool,
}

impl engine::SearchSession for RefutingSession {
    fn step(
        &mut self,
        view: &engine::SearchView<'_>,
    ) -> Result<engine::SearchStep, engine::SearchError> {
        assert!(
            !self.used,
            "a refuted publication's session must not run again"
        );

        self.used = true;

        let word = (1..=96)
            .map(|len| vec![0; len])
            .find(|w| (view.cached)(w).is_none() && (view.predict)(w) != sparse_target(w));

        Ok(match word {
            Some(word) => engine::SearchStep::Propose(engine::Proposal {
                word,
                kind: engine::ProbeKind::Custom,
            }),
            None => engine::SearchStep::Exhausted,
        })
    }
}

#[test]
fn custom_search_produces_verified_counterexamples_and_stale_sessions_stop() {
    let starts = std::rc::Rc::new(std::cell::Cell::new(0));

    let learner = engine::Learner::new(
        std::rc::Rc::new(kernel::ExactKernel),
        RefutingSearch {
            starts: starts.clone(),
        },
    );

    let result = learner
        .learn_indices(1, sparse_target, &[vec![]], &injected_config())
        .unwrap();

    assert!(starts.get() > 0);

    let report: serde_json::Value = serde_json::from_str(&result.seed_report_json()).unwrap();
    let search = &report["context_search"]["search"];

    assert!(
        search["false_negative_ce"].as_u64().unwrap()
            + search["false_positive_ce"].as_u64().unwrap()
            > 0
    );
    assert!(search["error"].is_null());

    for (word, &label) in result.transcript() {
        assert_eq!(label, sparse_target(word));
    }

    if let Some(model) = result.model() {
        for (word, &label) in result.transcript() {
            assert_eq!(model.accepts_indices(word).unwrap(), label);
        }
    }
}

#[test]
fn proposals_are_validated_deduplicated_and_not_mistaken_for_counterexamples() {
    let offered = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = offered.clone();

    let search = engine::FunctionSearch::new(move |input: &engine::SearchStart<'_>| {
        let word = (64..=96).rev().map(|len| vec![0; len]).find(|w| {
            (input.view.cached)(w).is_none() && (input.view.predict)(w) == w.len().is_multiple_of(2)
        });
        let mut words = vec![vec![input.alphabet_size], vec![0; input.word_limit + 1]];

        if let Some(word) = word {
            seen.borrow_mut().push(word.clone());
            words.push(word.clone());
            words.push(word);
        }

        Ok(words)
    });

    let calls = std::cell::RefCell::new(std::collections::BTreeMap::<Vec<usize>, usize>::new());

    let result = engine::Learner::new(std::rc::Rc::new(kernel::ExactKernel), search)
        .learn_indices(
            1,
            |w| {
                assert!(w.len() <= 128 && w.iter().all(|&a| a < 1));
                *calls.borrow_mut().entry(w.to_vec()).or_default() += 1;
                w.len().is_multiple_of(2)
            },
            &[vec![]],
            &injected_config(),
        )
        .unwrap();

    assert!(!offered.borrow().is_empty());

    for word in offered.borrow().iter() {
        assert_eq!(calls.borrow().get(word), Some(&1));
    }

    let report: serde_json::Value = serde_json::from_str(&result.seed_report_json()).unwrap();
    let search = &report["context_search"]["search"];

    assert!(search["invalid_proposals"].as_u64().unwrap() >= 2);
    assert_eq!(search["false_negative_ce"], 0);
    assert_eq!(search["false_positive_ce"], 0);
    assert_eq!(result.stats().mq, calls.borrow().values().sum::<usize>());
}

#[test]
fn failed_optional_search_does_not_discard_a_working_model() {
    let starts = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = starts.clone();

    let search = engine::FunctionSearch::new(move |_: &engine::SearchStart<'_>| {
        seen.set(seen.get() + 1);
        Err(engine::SearchError::Message(
            "scripted planner failure".into(),
        ))
    });

    let result = engine::Learner::new(std::rc::Rc::new(kernel::ExactKernel), search)
        .learn_indices(
            1,
            |w| w.len().is_multiple_of(2),
            &[vec![]],
            &injected_config(),
        )
        .unwrap();

    assert_eq!(starts.get(), 1);
    assert_eq!(
        result
            .stats()
            .search_error
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("scripted planner failure")
    );

    let model = result
        .model()
        .expect("ordinary learning must continue after optional policy failure");

    for length in 0usize..=16 {
        assert_eq!(
            model.accepts_indices(&vec![0; length]).unwrap(),
            length.is_multiple_of(2)
        );
    }

    assert!(result.model_validation_error().is_none());
}

#[test]
fn a_replaced_solver_runs_the_full_engine_without_calling_native_z3() {
    struct UnknownSolver(std::rc::Rc<std::cell::Cell<usize>>);

    impl engine::RoleSolver for UnknownSolver {
        fn solve(
            &mut self,
            problem: &engine::RoleProblem<'_>,
        ) -> Result<engine::SolveOutcome, engine::SolverError> {
            problem.validate()?;
            self.0.set(self.0.get() + 1);
            Ok(engine::SolveOutcome::Unknown("test budget".into()))
        }
    }

    let calls = std::rc::Rc::new(std::cell::Cell::new(0));

    let learner = engine::Learner::new(
        std::rc::Rc::new(kernel::ExactKernel),
        engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new())),
    )
    .with_solver(UnknownSolver(calls.clone()));

    let config = LearningConfig {
        conditional: ConditionalPolicy::Disabled,
        mq: 128,
        ..injected_config()
    };

    let result = learner
        .learn_indices(1, |word| word.len().is_multiple_of(2), &[], &config)
        .unwrap();

    assert!(calls.get() > 0);
    assert_eq!(result.solver_metrics().calls, calls.get());

    let model = result
        .model()
        .expect("fallback must keep ordinary learning usable");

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
