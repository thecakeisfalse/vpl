//! Public learning ports exercised without the native solver dependency.

use engine::{
    ConditionalPolicy, LearningConfig, RoleProblem, RoleSolver, SolveOutcome, SolverError,
};
use kernel::Role;
use model::Result as ModelResult;
use std::time::Duration;

fn config() -> LearningConfig {
    LearningConfig {
        mq: 2_000,
        polls: 200_000,
        word: 128,
        height: 256,
        wall: Duration::from_secs(30),
        ..Default::default()
    }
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
        &kernel::ExactKernel,
        engine::LinearTreeFactory,
        engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new())),
        UnknownSolver(calls.clone()),
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    );

    let config = LearningConfig {
        conditional: ConditionalPolicy::Disabled,
        mq: 128,
        ..config()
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

struct ExhaustiveSolver;

impl RoleSolver for ExhaustiveSolver {
    fn solve(&mut self, problem: &RoleProblem<'_>) -> Result<SolveOutcome, SolverError> {
        problem.validate()?;

        if problem.alphabet_size > 2 {
            return Ok(SolveOutcome::Unknown("fixture alphabet budget".into()));
        }

        let mut roles = vec![Role::Internal; problem.alphabet_size];

        loop {
            if problem.allows(&roles) {
                return Ok(SolveOutcome::Sat(roles));
            }

            if !kernel::count_constraints::advance_roles(&mut roles) {
                return Ok(SolveOutcome::Unsat);
            }
        }
    }
}

fn balanced(word: &[usize]) -> bool {
    let mut depth = 0usize;

    for &symbol in word {
        match symbol {
            0 => depth += 1,
            1 if depth > 0 => depth -= 1,
            _ => return false,
        }
    }

    depth == 0
}

#[test]
fn a_custom_finite_solver_learns_hidden_bracket_roles() {
    let kernel = kernel::ExactKernel;
    let learner = engine::Learner::new(
        &kernel,
        engine::LinearTreeFactory,
        engine::DirectedSearch,
        ExhaustiveSolver,
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    );
    let mut calls = 0;
    let config = config();

    let result = learner
        .learn_indices(
            2,
            |word| {
                calls += 1;
                balanced(word)
            },
            &[],
            &config,
        )
        .unwrap();

    assert!(!matches!(
        result.stop_reason(),
        engine::Termination::Failed(_)
    ));
    assert!(result.model_validation_error().is_none());
    assert_eq!(result.stats().mq, calls);
    assert!(calls <= config.mq);
    assert!(result.solver_metrics().calls > 0);

    let model = result
        .model()
        .unwrap_or_else(|| panic!("{}", result.stop_reason()));

    for length in 0..=6 {
        for bits in 0..1usize << length {
            let word: Vec<_> = (0..length).map(|i| (bits >> i) & 1).collect();

            assert_eq!(
                model.accepts_indices(&word).unwrap(),
                balanced(&word),
                "word {word:?}"
            );
        }
    }

    for (word, &label) in result.transcript() {
        assert_eq!(model.accepts_indices(word).unwrap(), label, "word {word:?}");
    }
}

#[test]
fn a_selected_tree_factory_is_used_by_the_public_vpa_learner() {
    use std::{cell::Cell, rc::Rc};

    struct RecordingFactory(Rc<Cell<usize>>);

    impl<'k, K: kernel::Kernel + 'k> engine::TreeLearnerFactory<'k, K> for RecordingFactory {
        type Automaton = model::LinearTreeAutomaton<'k, K>;
        type Snapshot = inference::Basis;
        type Certificate = engine::RankCertificate;
        type Learner = engine::LinearTreeLearner;

        fn restore(&self, snapshot: Self::Snapshot) -> Self::Learner {
            self.0.set(self.0.get() + 1);
            engine::LinearTreeLearner::from_basis(snapshot)
        }
    }

    impl<'k, K: kernel::Kernel + 'k> engine::VpaTreeLearning<'k, K> for RecordingFactory {
        fn constant(
            &self,
            kernel: &'k K,
            alphabet: usize,
            accepted: bool,
        ) -> Result<Self::Automaton, engine::InferenceError> {
            model::LinearTreeAutomaton::constant(kernel, alphabet, accepted)
                .map_err(engine::InferenceError::from)
        }
    }

    let kernel = kernel::ExactKernel;
    let restores = Rc::new(Cell::new(0));
    let learner = engine::Learner::new(
        &kernel,
        engine::LinearTreeFactory,
        engine::DirectedSearch,
        ExhaustiveSolver,
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    )
    .with_tree_learner(RecordingFactory(Rc::clone(&restores)));

    let result = learner
        .learn_indices(1, |word| word.is_empty(), &[], &config())
        .unwrap();
    let model = result
        .model()
        .unwrap_or_else(|| panic!("{}", result.stop_reason()));

    assert!(restores.get() > 0);
    assert!(result.model_validation_error().is_none());

    for length in 0..=32 {
        assert_eq!(
            model.accepts_indices(&vec![0; length]).unwrap(),
            length == 0
        );
    }
}

mod explicit_tree_output {
    use super::*;
    use inference::{
        Basis, Enumeration, Observations, TreeLearner, TreeLearnerFactory, VpaTreeLearning,
    };
    use model::{LinearTreeAutomaton, ModelOperation as Op, TreeAutomaton, VpaHypothesis};
    use std::collections::BTreeMap;

    #[derive(Debug)]
    struct State {
        sort: usize,
        index: usize,
    }

    #[derive(Debug)]
    struct ExplicitAutomaton {
        states: Vec<usize>,
        tables: BTreeMap<Op, Vec<usize>>,
        accepting: Vec<bool>,
    }

    impl ExplicitAutomaton {
        fn from_linear<K: kernel::Kernel>(
            linear: &LinearTreeAutomaton<'_, K>,
        ) -> ModelResult<Self> {
            if linear.dimensions().iter().any(|&dimension| dimension > 4) {
                return Err(model::ExportError::StateLimit { limit: 16 }.into());
            }

            let states: Vec<_> = linear
                .dimensions()
                .iter()
                .map(|&dimension| 1usize << dimension)
                .collect();
            let mut tables = BTreeMap::new();

            for operation in linear.operations() {
                let inputs = operation.input_sorts();
                let rows = inputs.iter().map(|&sort| states[sort]).product::<usize>();
                let mut table = Vec::new();

                for row in 0..rows {
                    let mut ordinal = row;
                    let mut children = vec![0u64; inputs.len()];

                    for (input, &sort) in inputs.iter().enumerate().rev() {
                        children[input] = (ordinal % states[sort]) as u64;
                        ordinal /= states[sort];
                    }

                    table.push(linear.transition(operation, &children)? as usize);
                }

                tables.insert(operation, table);
            }

            let accepting = (0..states[1])
                .map(|index| linear.is_accepting(&(index as u64)))
                .collect();

            Ok(Self {
                states,
                tables,
                accepting,
            })
        }
    }

    impl TreeAutomaton for ExplicitAutomaton {
        type State = State;

        fn operations(&self) -> impl Iterator<Item = Op> {
            self.tables.keys().copied()
        }

        fn transition(&self, operation: Op, children: &[State]) -> ModelResult<State> {
            let table = self
                .tables
                .get(&operation)
                .ok_or(model::Error::UnknownOperation { operation })?;
            let inputs = operation.input_sorts();

            if children.len() != inputs.len() {
                return Err(model::Error::InvalidArity {
                    operation,
                    expected: inputs.len(),
                    actual: children.len(),
                });
            }

            let mut row = 0;

            for (&sort, child) in inputs.iter().zip(children) {
                if child.sort != sort || child.index >= self.states[sort] {
                    return Err(model::Error::InvalidModel {
                        reason: "invalid explicit operand",
                    });
                }

                row = row * self.states[sort] + child.index;
            }

            let sort = operation
                .output_sort()
                .ok_or(model::Error::UnknownOperation { operation })?;

            Ok(State {
                sort,
                index: table[row],
            })
        }

        fn is_accepting(&self, state: &State) -> bool {
            state.sort == 1 && self.accepting.get(state.index).copied().unwrap_or(false)
        }
    }

    struct ExplicitFactory;

    struct ExplicitLearner<'k, K: kernel::Kernel> {
        inner: inference::LinearTreeLearner,
        fitted: Option<LinearTreeAutomaton<'k, K>>,
    }

    #[derive(Debug, thiserror::Error)]
    #[error("fixture learner has no fitted model")]
    struct Unprepared;

    impl<'k, K: kernel::Kernel> ExplicitLearner<'k, K> {
        fn fitted(&self) -> Result<&LinearTreeAutomaton<'k, K>, engine::InferenceError> {
            self.fitted
                .as_ref()
                .ok_or_else(|| engine::InferenceError::callback(Unprepared))
        }
    }

    impl<'k, K: kernel::Kernel + 'k> TreeLearner<'k, K> for ExplicitLearner<'k, K> {
        type Automaton = ExplicitAutomaton;
        type Snapshot = Basis;
        type Certificate = inference::RankCertificate;
        type Enumeration = Enumeration;

        fn snapshot(&self) -> Basis {
            self.inner.snapshot()
        }

        fn size(&self) -> usize {
            self.inner.rank()
        }

        async fn prepare(
            &mut self,
            source: &impl Observations<'k, K>,
        ) -> Result<(), engine::InferenceError> {
            self.fitted = None;
            self.inner.prepare(source).await
        }

        async fn fit(
            &mut self,
            source: &impl Observations<'k, K>,
        ) -> Result<ExplicitAutomaton, engine::InferenceError> {
            let linear = self.inner.fit(source).await?;
            let explicit = ExplicitAutomaton::from_linear(&linear)?;

            self.fitted = Some(linear);
            Ok(explicit)
        }

        async fn grid_counterexample(
            &self,
            source: &impl Observations<'k, K>,
            _: &ExplicitAutomaton,
        ) -> Result<Option<engine::TermId>, engine::InferenceError> {
            self.inner.grid_counterexample(source, self.fitted()?).await
        }

        async fn term_counterexample(
            &self,
            source: &impl Observations<'k, K>,
            _: &ExplicitAutomaton,
            term: engine::TermId,
        ) -> Result<Option<engine::TermId>, engine::InferenceError> {
            self.inner
                .term_counterexample(source, self.fitted()?, term)
                .await
        }

        async fn refine(
            &mut self,
            source: &impl Observations<'k, K>,
            _: &ExplicitAutomaton,
            term: engine::TermId,
        ) -> Result<(), engine::InferenceError> {
            let fitted = self
                .fitted
                .take()
                .ok_or_else(|| engine::InferenceError::callback(Unprepared))?;

            self.inner.refine(source, &fitted, term).await
        }

        fn certificate(
            &self,
            source: &impl Observations<'k, K>,
        ) -> Result<Self::Certificate, engine::InferenceError> {
            self.inner.certificate(source)
        }

        fn enumerate(&self, level: usize) -> Result<Enumeration, engine::InferenceError> {
            self.inner.enumerate(level)
        }
    }

    impl<'k, K: kernel::Kernel + 'k> TreeLearnerFactory<'k, K> for ExplicitFactory {
        type Automaton = ExplicitAutomaton;
        type Snapshot = Basis;
        type Certificate = inference::RankCertificate;
        type Learner = ExplicitLearner<'k, K>;

        fn restore(&self, snapshot: Basis) -> Self::Learner {
            ExplicitLearner {
                inner: inference::LinearTreeLearner::from_basis(snapshot),
                fitted: None,
            }
        }
    }

    impl<'k, K: kernel::Kernel + 'k> VpaTreeLearning<'k, K> for ExplicitFactory {
        fn constant(
            &self,
            kernel: &'k K,
            alphabet_size: usize,
            accepted: bool,
        ) -> Result<ExplicitAutomaton, engine::InferenceError> {
            let linear = LinearTreeAutomaton::constant(kernel, alphabet_size, accepted)?;

            ExplicitAutomaton::from_linear(&linear).map_err(engine::InferenceError::from)
        }
    }

    #[test]
    fn selected_tree_representation_reaches_the_result_without_borrowing_the_kernel() {
        let mut calls = 0;
        let result = {
            let kernel = kernel::ExactKernel;
            let learner = engine::Learner::new(
                &kernel,
                ExplicitFactory,
                engine::DirectedSearch,
                ExhaustiveSolver,
                engine::EnumeratingExplorer,
                engine::DefaultLocalSearch,
            )
            .with_explorer(engine::HybridExplorer);

            learner
                .learn_indices(
                    1,
                    |word| {
                        calls += 1;
                        word.len().is_multiple_of(2)
                    },
                    &[],
                    &config(),
                )
                .unwrap()
        };
        let model: &VpaHypothesis<ExplicitAutomaton> = result
            .model()
            .unwrap_or_else(|| panic!("{}", result.stop_reason()));

        assert_eq!(calls, result.stats().mq);
        assert!(result.model_validation_error().is_none());

        for length in 0usize..=64 {
            assert_eq!(
                model.accepts_indices(&vec![0; length]).unwrap(),
                length.is_multiple_of(2)
            );
        }
    }

    #[test]
    fn constant_automata_use_the_selected_representation() -> Result<(), engine::InferenceError> {
        let kernel = kernel::ExactKernel;

        for (alphabet, accepted) in [(0, true), (0, false), (1, true), (1, false)] {
            let explicit = ExplicitFactory.constant(&kernel, alphabet, accepted)?;
            let model = VpaHypothesis::from_automaton(vec![Role::Internal; alphabet], explicit)?;

            assert_eq!(model.accepts_indices(&[])?, accepted);

            if alphabet > 0 {
                assert_eq!(model.accepts_indices(&[0, 0])?, accepted);
            }
        }

        Ok(())
    }

    #[test]
    fn rejecting_fallback_uses_the_selected_representation()
    -> Result<(), Box<dyn std::error::Error>> {
        let result = {
            let kernel = kernel::ExactKernel;

            engine::Learner::new(
                &kernel,
                ExplicitFactory,
                engine::DirectedSearch,
                ExhaustiveSolver,
                engine::EnumeratingExplorer,
                engine::DefaultLocalSearch,
            )
            .learn_indices(1, |_| false, &[], &config())?
        };
        let model: &VpaHypothesis<ExplicitAutomaton> = result
            .model()
            .unwrap_or_else(|| panic!("{}", result.stop_reason()));

        assert!(result.model_validation_error().is_none());
        assert!(!model.accepts_indices(&[])?);
        assert!(!model.accepts_indices(&[0])?);
        Ok(())
    }

    #[test]
    fn nonvector_states_preserve_nested_calls_and_reject_unmatched_words() {
        let roles = vec![Role::Call, Role::Return, Role::Internal];
        let dimensions = vec![1, 1, 1, 1, 0, 0, 0, 0];
        let tables = model::signature(&roles)
            .into_iter()
            .map(|operation| {
                let value = u64::from(!matches!(
                    operation,
                    Op::BottomReturn { .. } | Op::PendingCall { .. } | Op::Finish { module: 1.. }
                ));
                let rows = operation.table_rows(&dimensions).unwrap();

                (operation, vec![value; rows])
            })
            .collect();
        let linear = LinearTreeAutomaton::new(
            &kernel::ExactKernel,
            &roles,
            model::LinearTreeData {
                dimensions,
                tables,
                final_vector: 1,
            },
        )
        .unwrap();
        let explicit = ExplicitAutomaton::from_linear(&linear).unwrap();
        let hypothesis = VpaHypothesis::from_automaton(roles, explicit).unwrap();

        fn check(model: &VpaHypothesis<ExplicitAutomaton>, prefix: &mut Vec<usize>) {
            let mut depth = 0usize;
            let mut valid = true;

            for &symbol in prefix.iter() {
                match symbol {
                    0 => depth += 1,
                    1 if depth > 0 => depth -= 1,
                    1 => {
                        valid = false;
                        break;
                    }
                    _ => (),
                }
            }

            assert_eq!(
                model.accepts_indices(prefix).unwrap(),
                valid && depth == 0,
                "word {prefix:?}"
            );

            if prefix.len() == 6 {
                return;
            }

            for symbol in 0..3 {
                prefix.push(symbol);
                check(model, prefix);
                prefix.pop();
            }
        }

        check(&hypothesis, &mut Vec::new());
    }
}

#[test]
fn a_replaced_local_policy_reaches_recovery_and_preserves_its_failure_source() {
    use engine::{BracketAnchor, BracketHint, LocalProbe, LocalSearchPolicy};
    use std::{cell::Cell, error::Error as _, io, rc::Rc};

    struct FailedPolicy(Rc<Cell<usize>>);

    impl LocalSearchPolicy for FailedPolicy {
        fn anchors(
            &mut self,
            _: &[Vec<usize>],
            _: usize,
        ) -> Result<Vec<BracketAnchor>, engine::InferenceError> {
            self.0.set(self.0.get() + 1);
            Err(engine::InferenceError::callback(io::Error::other(
                "selected local policy failed",
            )))
        }

        fn roles(
            &mut self,
            alphabet: usize,
            positives: &[Vec<usize>],
            hints: &[BracketHint],
            balanced: &dyn Fn(&[usize], &[Role]) -> bool,
        ) -> Result<Vec<Vec<Role>>, engine::InferenceError> {
            engine::DefaultLocalSearch.roles(alphabet, positives, hints, balanced)
        }

        fn separators(
            &mut self,
            alphabet: usize,
            positives: &[Vec<usize>],
        ) -> Result<Vec<usize>, engine::InferenceError> {
            engine::DefaultLocalSearch.separators(alphabet, positives)
        }

        fn propose(
            &mut self,
            input: &LocalProbe<'_>,
        ) -> Result<Option<Vec<usize>>, engine::InferenceError> {
            engine::DefaultLocalSearch.propose(input)
        }
    }

    let calls = Rc::new(Cell::new(0));
    let kernel = kernel::ExactKernel;
    let learner = engine::Learner::new(
        &kernel,
        engine::LinearTreeFactory,
        engine::FunctionSearch::new(|_: &engine::SearchStart<'_>| Ok(Vec::new())),
        ExhaustiveSolver,
        engine::EnumeratingExplorer,
        engine::DefaultLocalSearch,
    )
    .with_local_search(FailedPolicy(calls.clone()))
    .with_tree_learner(engine::LinearTreeFactory);
    let mut physical = 0;
    let result = learner
        .learn_indices(
            1,
            |word| {
                physical += 1;
                word == [0]
            },
            &[vec![0]],
            &LearningConfig {
                rank: 1,
                ..config()
            },
        )
        .expect("configuration and seed shape are valid");

    assert_eq!(calls.get(), 1);
    assert_eq!(result.stats().mq, physical);

    let engine::Termination::Failed(error) = result.stop_reason() else {
        panic!("a failed local policy must remain a run failure");
    };
    let mut cause = error.source();
    let mut preserved = false;

    while let Some(error) = cause {
        preserved |= error
            .downcast_ref::<io::Error>()
            .is_some_and(|error| error.to_string() == "selected local policy failed");
        cause = error.source();
    }

    assert!(
        preserved,
        "the concrete policy error must survive recovery and result conversion"
    );
}
