//! End-to-end public library checks with unknown visibility roles.

use engine::{ConditionalPolicy, LearningConfig, Result as EngineResult, learn, learn_indices};
use kernel::{Alphabet, Result as KernelResult, Role};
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
    constraints: std::cell::Cell<usize>,
}

#[derive(Debug)]
struct ScriptedKernel<'a> {
    calls: &'a KernelCalls,
}

impl kernel::Kernel for ScriptedKernel<'_> {
    type Constraints = <kernel::ExactKernel as kernel::Kernel>::Constraints;

    fn balanced(&self, word: &[usize], roles: &[Role]) -> bool {
        word.iter().all(|&a| a < roles.len()) && roles.iter().all(|&r| r == Role::Internal)
    }

    fn gcd(&self, mut left: u128, mut right: u128) -> u128 {
        while right != 0 {
            (left, right) = (right, left % right);
        }
        left
    }

    fn dot(&self, left: gf2::Vector, right: gf2::Vector) -> KernelResult<bool> {
        self.calls.dot.set(self.calls.dot.get() + 1);

        if left.len() != right.len() {
            return Err(gf2::Error::DimensionMismatch {
                expected: left.len(),
                actual: right.len(),
            }
            .into());
        }

        Ok((0..left.len())
            .filter(|&bit| left.bits() >> bit & 1 != 0 && right.bits() >> bit & 1 != 0)
            .count()
            % 2
            == 1)
    }

    fn combine(
        &self,
        coefficients: gf2::Vector,
        matrix: gf2::MatrixView<'_>,
    ) -> KernelResult<gf2::Vector> {
        let (rows, columns) = matrix.shape();

        if coefficients.len() != rows {
            return Err(gf2::Error::DimensionMismatch {
                expected: rows,
                actual: coefficients.len(),
            }
            .into());
        }

        let mut bits = 0;

        for (index, row) in matrix.rows().enumerate() {
            if coefficients.bits() >> index & 1 != 0 {
                bits ^= row.bits();
            }
        }

        gf2::Vector::from_bits(columns, bits).map_err(kernel::Error::from)
    }

    fn invert(&self, matrix: gf2::MatrixView<'_>) -> KernelResult<gf2::Matrix> {
        let (rows, columns) = matrix.shape();

        if rows != columns {
            return Err(gf2::Error::NonSquare { rows, columns }.into());
        }
        if rows > 8 {
            return Err(kernel::Error::ArithmeticLimit);
        }

        let inverse = (0..rows)
            .map(|bit| {
                let coefficients = (0..1u64 << rows)
                    .find(|&bits| {
                        let vector = gf2::Vector::from_bits(rows, bits)
                            .expect("enumeration stays within the fixture dimension");

                        self.combine(vector, matrix)
                            .is_ok_and(|image| image.bits() == 1 << bit)
                    })
                    .ok_or(kernel::Error::SingularMatrix)?;

                gf2::Vector::from_bits(rows, coefficients).map_err(kernel::Error::from)
            })
            .collect::<KernelResult<Vec<_>>>()?;

        gf2::Matrix::from_rows(columns, inverse).map_err(kernel::Error::from)
    }

    fn role_constraints(&self, _: usize) -> KernelResult<Self::Constraints> {
        self.calls.constraints.set(self.calls.constraints.get() + 1);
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
fn borrowed_kernel_is_used_for_audits_and_later_model_prediction() {
    let calls = KernelCalls::default();
    let backend = ScriptedKernel { calls: &calls };

    let cfg = LearningConfig {
        mq: 128,
        ..injected_config()
    };

    let search = engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new()));
    let result = {
        let mut oracle_calls = 0;
        let result = engine::Learner::new(
            &backend,
            engine::LinearTreeFactory,
            search,
            engine::Z3Solver::default(),
            engine::EnumeratingExplorer,
            engine::DefaultLocalSearch,
        )
        .learn_indices(
            1,
            |word| {
                oracle_calls += 1;
                word.len().is_multiple_of(2)
            },
            &[],
            &cfg,
        )
        .unwrap();

        assert_eq!(oracle_calls, result.stats().mq);
        result
    };

    let before = calls.dot.get();

    assert!(before > 0, "publication must use the selected evaluator");

    let model = result
        .model()
        .expect("the small parity target needs a model");

    assert!(std::ptr::eq(model.kernel(), &backend));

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
    let calls = KernelCalls::default();
    let backend = ScriptedKernel { calls: &calls };

    let cfg = LearningConfig {
        mq: 8,
        polls: 1_000,
        workers: Some(2),
        live_workers: 2,
        ..injected_config()
    };

    let search = engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new()));
    let mut physical = 0;

    let result = engine::Learner::new(
        &backend,
        engine::LinearTreeFactory,
        search,
        engine::Z3Solver::default(),
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    )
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

    assert!(calls.constraints.get() > 0);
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
        &kernel::ExactKernel,
        engine::LinearTreeFactory,
        RefutingSearch {
            starts: starts.clone(),
        },
        engine::Z3Solver::default(),
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    );

    let result = learner
        .learn_indices(1, sparse_target, &[vec![]], &injected_config())
        .unwrap();

    assert!(starts.get() > 0);

    let report: serde_json::Value = serde_json::from_str(&result.seed_report().json()).unwrap();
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

    let result = engine::Learner::new(
        &kernel::ExactKernel,
        engine::LinearTreeFactory,
        search,
        engine::Z3Solver::default(),
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    )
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

    let report: serde_json::Value = serde_json::from_str(&result.seed_report().json()).unwrap();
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
        Err(engine::SearchError::message(
            "scripted planner failure".into(),
        ))
    });

    let result = engine::Learner::new(
        &kernel::ExactKernel,
        engine::LinearTreeFactory,
        search,
        engine::Z3Solver::default(),
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    )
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
fn hybrid_runs_through_the_public_use_case_and_shares_the_paid_journal() {
    let mut calls = 0;
    let mut queried = std::collections::BTreeSet::new();
    let config = LearningConfig {
        mq: 32,
        polls: 100_000,
        word: 64,
        rank: 8,
        workers: Some(2),
        live_workers: 2,
        conditional: ConditionalPolicy::Disabled,
        ..injected_config()
    };

    let result = engine::Learner::default()
        .with_explorer(engine::HybridExplorer)
        .learn_indices(
            1,
            |word| {
                calls += 1;
                assert!(queried.insert(word.to_vec()), "fresh MQ was duplicated");
                true
            },
            &[vec![]],
            &config,
        )
        .unwrap();

    assert_eq!(result.stats().mq, calls);
    assert!(result.stats().exploration.steps > 0);
    assert!(
        result.stats().exploration.details["generated"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    let model = result
        .model()
        .expect("the small universal language has a model");

    for (word, &label) in result.transcript() {
        assert_eq!(model.accepts_indices(word).unwrap(), label);
    }
}

struct ScriptedExplorer {
    word: Vec<usize>,
    starts: std::rc::Rc<std::cell::Cell<usize>>,
    observed: std::rc::Rc<std::cell::Cell<usize>>,
    rejected: std::rc::Rc<std::cell::Cell<usize>>,
    reports: std::rc::Rc<std::cell::Cell<usize>>,
}

impl<'k> engine::Explorer<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>
    for ScriptedExplorer
{
    fn start(
        &mut self,
        input: &engine::ExplorationStart<'_>,
    ) -> Result<
        Box<
            dyn engine::ExplorationSession<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>
                + 'k,
        >,
        engine::SearchError,
    > {
        assert_eq!(input.initial_positive, Some([].as_slice()));
        self.starts.set(self.starts.get() + 1);
        Ok(Box::new(ScriptedExplorationSession {
            word: Some(self.word.clone()),
            observed: self.observed.clone(),
            rejected: self.rejected.clone(),
            reports: self.reports.clone(),
        }))
    }

    fn name(&self) -> &'static str {
        "scripted"
    }
}

struct ScriptedExplorationSession {
    word: Option<Vec<usize>>,
    observed: std::rc::Rc<std::cell::Cell<usize>>,
    rejected: std::rc::Rc<std::cell::Cell<usize>>,
    reports: std::rc::Rc<std::cell::Cell<usize>>,
}

impl<'k> engine::ExplorationSession<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>
    for ScriptedExplorationSession
{
    fn step(
        &mut self,
        corpus: &dyn engine::ExplorationCorpus<model::LinearTreeAutomaton<'k, kernel::ExactKernel>>,
        _: &mut dyn FnMut(engine::ExplorationEvent<'_>),
    ) -> Result<engine::SearchStep, engine::SearchError> {
        assert_eq!(corpus.labels().get(&Vec::new()), Some(&true));
        Ok(match self.word.take() {
            Some(word) => engine::SearchStep::Propose(engine::Proposal {
                word,
                kind: engine::ProbeKind::Custom,
            }),
            None => engine::SearchStep::Exhausted,
        })
    }

    fn feedback(
        &mut self,
        feedback: engine::ExplorationFeedback<'_>,
    ) -> Result<(), engine::SearchError> {
        match feedback {
            engine::ExplorationFeedback::Observed { .. } => {
                self.observed.set(self.observed.get() + 1)
            }
            engine::ExplorationFeedback::Rejected { .. } => {
                self.rejected.set(self.rejected.get() + 1)
            }
        }
        Ok(())
    }

    fn diagnostics(&self) -> serde_json::Value {
        self.reports.set(self.reports.get() + 1);
        serde_json::json!({"custom": true})
    }
}

#[test]
fn a_user_explorer_replaces_hybrid_and_receives_actual_query_feedback() {
    let starts = std::rc::Rc::new(std::cell::Cell::new(0));
    let observed = std::rc::Rc::new(std::cell::Cell::new(0));
    let rejected = std::rc::Rc::new(std::cell::Cell::new(0));
    let reports = std::rc::Rc::new(std::cell::Cell::new(0));
    let explorer = ScriptedExplorer {
        word: vec![0; 47],
        starts: starts.clone(),
        observed: observed.clone(),
        rejected: rejected.clone(),
        reports: reports.clone(),
    };
    let config = LearningConfig {
        mq: 128,
        rank: 8,
        conditional: ConditionalPolicy::Disabled,
        ..injected_config()
    };
    let result = engine::Learner::default()
        .with_explorer(explorer)
        .learn_indices(1, sparse_target, &[vec![]], &config)
        .unwrap();

    assert_eq!(starts.get(), 1);
    assert_eq!(reports.get(), 1);
    assert_eq!(observed.get(), 1);
    assert_eq!(rejected.get(), 0);
    assert_eq!(result.stats().exploration.policy, Some("scripted"));
    assert_eq!(result.stats().exploration.mq, 1);
    assert_eq!(result.stats().exploration.details["custom"], true);
    assert_eq!(result.transcript().get(&vec![0; 47]), Some(&true));
}

#[test]
fn invalid_user_exploration_is_disabled_without_querying_outside_the_alphabet() {
    let starts = std::rc::Rc::new(std::cell::Cell::new(0));
    let observed = std::rc::Rc::new(std::cell::Cell::new(0));
    let rejected = std::rc::Rc::new(std::cell::Cell::new(0));
    let reports = std::rc::Rc::new(std::cell::Cell::new(0));
    let explorer = ScriptedExplorer {
        word: vec![1],
        starts: starts.clone(),
        observed: observed.clone(),
        rejected: rejected.clone(),
        reports: reports.clone(),
    };
    let config = LearningConfig {
        mq: 32,
        word: 64,
        rank: 8,
        conditional: ConditionalPolicy::Disabled,
        ..injected_config()
    };
    let result = engine::Learner::default()
        .with_explorer(explorer)
        .learn_indices(
            1,
            |word| {
                assert!(word.iter().all(|&symbol| symbol == 0));
                true
            },
            &[vec![]],
            &config,
        )
        .unwrap();

    assert_eq!(starts.get(), 1);
    assert_eq!(reports.get(), 1);
    assert_eq!(observed.get(), 0);
    assert_eq!(rejected.get(), 1);
    assert_eq!(result.stats().exploration.mq, 0);
    assert!(result.stats().exploration.error.is_some());
    assert!(!result.transcript().contains_key(&vec![1]));
    assert!(result.model().is_some());
}

#[test]
fn adaptive_acquisition_rejects_an_extra_explorer_before_oracle_work() {
    let mut calls = 0;
    let config = LearningConfig {
        adaptive_acq: true,
        ..injected_config()
    };
    let result = engine::Learner::default()
        .with_explorer(engine::HybridExplorer)
        .learn_indices(
            1,
            |_| {
                calls += 1;
                true
            },
            &[],
            &config,
        );

    assert!(matches!(
        result,
        Err(engine::Error::InvalidLearningConfig {
            field: "explorer",
            ..
        })
    ));
    assert_eq!(calls, 0);
}

struct ColdExplorer {
    words: Vec<Vec<usize>>,
    starts: std::rc::Rc<std::cell::Cell<usize>>,
}

struct ColdSession(std::collections::VecDeque<Vec<usize>>);

impl<'k> engine::Explorer<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>
    for ColdExplorer
{
    fn start(
        &mut self,
        input: &engine::ExplorationStart<'_>,
    ) -> Result<
        Box<
            dyn engine::ExplorationSession<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>
                + 'k,
        >,
        engine::SearchError,
    > {
        assert!(input.initial_positive.is_none());
        self.starts.set(self.starts.get() + 1);
        Ok(Box::new(ColdSession(self.words.clone().into())))
    }

    fn name(&self) -> &'static str {
        "cold-script"
    }
}

impl<'k> engine::ExplorationSession<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>
    for ColdSession
{
    fn step(
        &mut self,
        _: &dyn engine::ExplorationCorpus<model::LinearTreeAutomaton<'k, kernel::ExactKernel>>,
        _: &mut dyn FnMut(engine::ExplorationEvent<'_>),
    ) -> Result<engine::SearchStep, engine::SearchError> {
        Ok(match self.0.pop_front() {
            Some(word) => engine::SearchStep::Propose(engine::Proposal {
                word,
                kind: engine::ProbeKind::Custom,
            }),
            None => engine::SearchStep::Exhausted,
        })
    }
}

fn cold_learner(
    words: Vec<Vec<usize>>,
    starts: std::rc::Rc<std::cell::Cell<usize>>,
) -> engine::Learner<'static, kernel::ExactKernel, inference::LinearTreeFactory> {
    engine::Learner::new(
        &kernel::ExactKernel,
        engine::LinearTreeFactory,
        engine::DirectedSearch,
        engine::Z3Solver::default(),
        ColdExplorer { words, starts },
        engine::DefaultLocalSearch,
    )
}

#[test]
fn a_custom_cold_search_replaces_enumeration_before_the_first_membership_call() {
    let starts = std::rc::Rc::new(std::cell::Cell::new(0));
    let target = vec![0; 47];
    let mut observed = Vec::new();
    let result = cold_learner(vec![target.clone()], starts.clone())
        .learn_indices(
            1,
            |word| {
                observed.push(word.to_vec());
                word.len() == 47
            },
            &[],
            &injected_config(),
        )
        .unwrap();
    let report: serde_json::Value = serde_json::from_str(&result.seed_report().json()).unwrap();

    assert_eq!(starts.get(), 1);
    assert_eq!(observed.first(), Some(&target));
    assert_eq!(result.transcript().get(&target), Some(&true));
    assert_eq!(report["bootstrap_mq"], 1);
    assert_eq!(report["search"]["policy"], "cold-script");
    assert_eq!(report["search"]["mq"], 1);
}

#[test]
fn cold_search_exhaustion_and_invalid_words_are_typed_outcomes_without_oracle_calls() {
    for (words, exhausted) in [(vec![], true), (vec![vec![1]], false)] {
        let mut calls = 0;
        let result = cold_learner(words, Default::default())
            .learn_indices(
                1,
                |_| {
                    calls += 1;
                    false
                },
                &[],
                &injected_config(),
            )
            .unwrap();

        assert_eq!(calls, 0);
        assert!(result.transcript().is_empty());

        if exhausted {
            assert!(matches!(
                result.stop_reason(),
                engine::Termination::Stopped(engine::StopReason::BootstrapExhausted)
            ));
        } else {
            assert!(matches!(
                result.stop_reason(),
                engine::Termination::Failed(engine::RunError::Bootstrap { .. })
            ));
        }
    }
}

#[test]
fn cold_search_repeated_proposals_share_the_same_paid_cache() {
    let config = LearningConfig {
        mq: 2,
        ..injected_config()
    };
    let mut calls = Vec::new();
    let result = cold_learner(vec![vec![], vec![], vec![0]], Default::default())
        .learn_indices(
            1,
            |word| {
                calls.push(word.to_vec());
                !word.is_empty()
            },
            &[],
            &config,
        )
        .unwrap();
    let report: serde_json::Value = serde_json::from_str(&result.seed_report().json()).unwrap();

    assert_eq!(calls, vec![vec![], vec![0]]);
    assert_eq!(report["search"]["proposals"], 3);
    assert_eq!(report["search"]["mq"], 2);
}

#[test]
fn verified_seed_mode_does_not_start_the_cold_search_policy() {
    let starts = std::rc::Rc::new(std::cell::Cell::new(0));
    let result = cold_learner(vec![vec![1]], starts.clone())
        .learn_indices(1, |_| true, &[vec![]], &injected_config())
        .unwrap();

    assert_eq!(starts.get(), 0);
    assert!(result.model().is_some());
}

#[test]
fn default_bootstrap_exhausts_its_length_bound_without_oversized_queries() {
    let config = LearningConfig {
        word: 1,
        ..injected_config()
    };
    let mut calls = Vec::new();
    let result = engine::Learner::default()
        .learn_indices(
            2,
            |word| {
                calls.push(word.to_vec());
                false
            },
            &[],
            &config,
        )
        .unwrap();

    assert_eq!(calls, vec![vec![], vec![0], vec![1]]);
    assert!(matches!(
        result.stop_reason(),
        engine::Termination::Stopped(engine::StopReason::BootstrapExhausted)
    ));
}

#[test]
fn a_bootstrap_factory_failure_preserves_its_concrete_cause_without_querying() {
    let mut calls = 0;
    let result = engine::Learner::new(
        &kernel::ExactKernel,
        engine::LinearTreeFactory,
        engine::DirectedSearch,
        engine::Z3Solver::default(),
        engine::HybridExplorer,
        engine::DefaultLocalSearch,
    )
    .learn_indices(
        1,
        |_| {
            calls += 1;
            true
        },
        &[],
        &injected_config(),
    )
    .unwrap();

    let engine::Termination::Failed(engine::RunError::Bootstrap { source }) = result.stop_reason()
    else {
        panic!("a positive-only explorer cannot start cold");
    };

    let cause = source
        .downcast_ref::<engine::SearchError>()
        .expect("cold-search failure preserves the selected policy's error");

    assert!(cause.to_string().contains("verified positive word"));
    assert_eq!(calls, 0);
}

#[test]
fn the_public_learner_fits_a_low_rank_language_over_large_alphabets() -> EngineResult<()> {
    let config = LearningConfig {
        mq: 1_000,
        workers: Some(2),
        live_workers: 2,
        word: 4,
        height: 32,
        ..config()
    };

    for alphabet in [96, 257] {
        let mut physical = 0;
        let result = learn_indices(
            alphabet,
            |word| {
                assert!(word.iter().all(|&symbol| symbol < alphabet));
                physical += 1;
                true
            },
            &[],
            &config,
        )?;
        let model = result
            .model()
            .expect("the universal target has a rank-two representation");

        assert_eq!(result.stats().mq, physical);
        assert!(result.stats().fits > 0);
        assert!(result.stats().kernel_rows > 0);
        assert!(result.model_validation_error().is_none());
        assert_eq!(model.alphabet_size(), alphabet);

        for symbol in 0..alphabet {
            assert!(model.accepts_indices(&[symbol, alphabet - 1, symbol, 64])?);
        }
    }

    Ok(())
}
