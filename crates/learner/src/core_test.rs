//! Public learning ports exercised without the native solver dependency.

use kernel::Role;
use learner::{
    ConditionalPolicy, LearningConfig, RoleProblem, RoleSolver, SolveOutcome, SolverError,
};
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

    impl learner::RoleSolver for UnknownSolver {
        fn solve(
            &mut self,
            problem: &learner::RoleProblem<'_>,
        ) -> Result<learner::SolveOutcome, learner::SolverError> {
            problem.validate()?;
            self.0.set(self.0.get() + 1);
            Ok(learner::SolveOutcome::Unknown("test budget".into()))
        }
    }

    let calls = std::rc::Rc::new(std::cell::Cell::new(0));

    let learner = learner::Learner::new(
        &kernel::ExactKernel,
        learner::FunctionSearch::new(|_: &learner::SearchStart<'_>| Ok(Vec::new())),
        UnknownSolver(calls.clone()),
        learner::EnumeratingExplorer,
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
    let learner = learner::Learner::new(
        &kernel,
        learner::DirectedSearch,
        ExhaustiveSolver,
        learner::EnumeratingExplorer,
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
        learner::Termination::Failed(_)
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

    impl<'k, K: kernel::Kernel + 'k> learner::TreeLearnerFactory<'k, K> for RecordingFactory {
        type Automaton = model::LinearTreeAutomaton<'k, K>;
        type Snapshot = inference::Basis;
        type Certificate = learner::RankCertificate;
        type Learner = learner::LinearTreeLearner;

        fn restore(&self, snapshot: Self::Snapshot) -> Self::Learner {
            self.0.set(self.0.get() + 1);
            learner::LinearTreeLearner::from_basis(snapshot)
        }
    }

    let kernel = kernel::ExactKernel;
    let restores = Rc::new(Cell::new(0));
    let learner = learner::Learner::new(
        &kernel,
        learner::DirectedSearch,
        ExhaustiveSolver,
        learner::EnumeratingExplorer,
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
