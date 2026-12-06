use super::*;
use crate::tree::Arena;
use crate::{EnumerationStep, FitLimits, TermEnumeration};
use kernel::ExactKernel;
use model::Result as ModelResult;
use model::TreeAutomaton;
use std::{
    cell::RefCell,
    future::Future,
    io,
    task::{Context, Poll, Waker},
};

#[derive(Clone, Debug, Eq, PartialEq)]
enum Trace {
    Checkpoint,
    Query(Vec<usize>),
    Event(FitEvent),
}

struct State {
    arena: Arena,
    limits: FitLimits,
    paid: BTreeMap<Vec<usize>, bool>,
    trace: Vec<Trace>,
    fail_at: Option<usize>,
    checkpoints: usize,
}

struct TestObservations<'k, K: Kernel> {
    kernel: &'k K,
    membership: fn(&[usize]) -> bool,
    state: RefCell<State>,
}

impl<'k, K: Kernel> TestObservations<'k, K> {
    fn new(kernel: &'k K, membership: fn(&[usize]) -> bool) -> Self {
        Self {
            kernel,
            membership,
            state: RefCell::new(State {
                arena: Arena::new(100_000, 100),
                limits: FitLimits {
                    rank: 32,
                    word: 100,
                },
                paid: BTreeMap::new(),
                trace: vec![],
                fail_at: None,
                checkpoints: 0,
            }),
        }
    }

    fn seed(&self, roles: Vec<Role>, domain: TermDomain, word: &[usize]) -> LinearTreeLearner {
        assert!((self.membership)(word));

        let mut state = self.state.borrow_mut();
        let positive = state.arena.encode(word, &roles).unwrap();

        state.paid.insert(word.to_vec(), true);
        LinearTreeLearner::from_basis(Basis::seed(roles, domain, positive))
    }

    fn take_trace(&self) -> Vec<Trace> {
        std::mem::take(&mut self.state.borrow_mut().trace)
    }
}

impl<'k, K: Kernel + 'k> Observations<'k, K> for TestObservations<'k, K> {
    fn kernel(&self) -> &'k K {
        self.kernel
    }

    fn with_arena<T>(&self, action: impl FnOnce(&mut Arena) -> T) -> T {
        action(&mut self.state.borrow_mut().arena)
    }

    fn limits(&self) -> FitLimits {
        self.state.borrow().limits
    }

    fn paid(&self, word: &[usize]) -> Option<bool> {
        self.state.borrow().paid.get(word).copied()
    }

    async fn query(&self, term: TermId) -> Result<bool> {
        self.checkpoint().await?;

        let word_limit = self.limits().word;
        let mut state = self.state.borrow_mut();
        let word = state.arena.query_word(term, word_limit)?;
        let label = (self.membership)(&word);

        state.trace.push(Trace::Query(word.clone()));
        state.paid.insert(word, label);
        Ok(label)
    }

    async fn checkpoint(&self) -> Result<()> {
        let mut state = self.state.borrow_mut();
        let index = state.checkpoints;

        state.checkpoints += 1;
        state.trace.push(Trace::Checkpoint);

        if state.fail_at == Some(index) {
            return Err(Error::callback(io::Error::other(
                "interrupted observation source",
            )));
        }
        Ok(())
    }

    fn event(&self, event: FitEvent) {
        self.state.borrow_mut().trace.push(Trace::Event(event));
    }
}

fn run<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());

    match future.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("the deterministic observation source never suspends"),
    }
}

fn words(alphabet: usize, max: usize) -> Vec<Vec<usize>> {
    let mut words = vec![vec![]];
    let mut level = vec![vec![]];

    for _ in 0..max {
        level = level
            .iter()
            .flat_map(|prefix| {
                (0..alphabet).map(move |symbol| {
                    let mut word = prefix.clone();

                    word.push(symbol);
                    word
                })
            })
            .collect();
        words.extend(level.iter().cloned());
    }
    words
}

#[test]
fn fitting_and_native_refinement_work_without_learner_or_z3() {
    let kernel = ExactKernel;
    let source = TestObservations::new(&kernel, |word| word.len() % 2 == 0);
    let mut basis = source.seed(vec![Role::Internal], TermDomain::General, &[]);

    for _ in 0..8 {
        run(basis.prepare(&source)).unwrap();

        let hypothesis = run(basis.fit(&source)).unwrap();
        let counterexample = words(1, 8).into_iter().find(|word| {
            model::Eta::new(basis.basis.roles())
                .accepts(&hypothesis, word)
                .unwrap()
                != (source.membership)(word)
        });

        let Some(word) = counterexample else {
            assert!(basis.rank() > 1);
            assert!(
                run(basis.grid_counterexample(&source, &hypothesis))
                    .unwrap()
                    .is_none()
            );
            assert!(source.take_trace().iter().any(|entry| {
                *entry == Trace::Event(FitEvent::Refined(RefinementKind::Native))
            }));
            return;
        };

        let term = source
            .with_arena(|arena| arena.encode(&word, basis.basis.roles()))
            .unwrap();

        run(basis.refine(&source, &hypothesis, term)).unwrap();
        assert!(
            run(basis.fit(&source)).is_err(),
            "refinement invalidates the previous grids"
        );
    }

    panic!("the unary parity fixture should converge within eight refinements");
}

#[test]
fn general_domain_retains_pending_calls_and_bottom_returns() {
    let kernel = ExactKernel;
    let source = TestObservations::new(&kernel, |_| true);
    let mut basis = source.seed(vec![Role::Call, Role::Return], TermDomain::General, &[]);

    for _ in 0..16 {
        run(basis.prepare(&source)).unwrap();

        let hypothesis = run(basis.fit(&source)).unwrap();
        let counterexample = words(2, 4).into_iter().find(|word| {
            !model::Eta::new(basis.basis.roles())
                .accepts(&hypothesis, word)
                .unwrap()
        });
        let Some(word) = counterexample else {
            assert!(
                model::Eta::new(basis.basis.roles())
                    .accepts(&hypothesis, &[0])
                    .unwrap()
            );
            assert!(
                model::Eta::new(basis.basis.roles())
                    .accepts(&hypothesis, &[1])
                    .unwrap()
            );
            return;
        };

        let term = source
            .with_arena(|arena| arena.encode(&word, basis.basis.roles()))
            .unwrap();

        run(basis.refine(&source, &hypothesis, term)).unwrap();
    }

    panic!("all words should fit after finitely many signature components become visible");
}

#[test]
fn snapshots_replay_grids_and_interruption_does_not_change_the_retained_basis() {
    let kernel = ExactKernel;
    let source = TestObservations::new(&kernel, |_| true);
    let mut basis = source.seed(vec![Role::Internal], TermDomain::General, &[]);

    run(basis.prepare(&source)).unwrap();

    let first = source.take_trace();
    let mut snapshot = LinearTreeLearner::from_basis(basis.snapshot());

    assert!(run(snapshot.fit(&source)).is_err());
    assert!(snapshot.enumerate(1).is_err());
    run(snapshot.prepare(&source)).unwrap();
    assert_eq!(source.take_trace(), first);

    let retained = snapshot.snapshot();
    let checkpoint = source.state.borrow().checkpoints;

    source.state.borrow_mut().fail_at = Some(checkpoint);

    let error = run(snapshot.prepare(&source)).unwrap_err();

    assert!(std::error::Error::source(&error).unwrap().is::<io::Error>());
    assert!(run(snapshot.fit(&source)).is_err());
    assert_eq!(snapshot.rank(), retained.rank());
    assert_eq!(
        snapshot.snapshot().dimensions().collect::<Vec<_>>(),
        retained.dimensions().collect::<Vec<_>>()
    );
    assert_eq!(snapshot.basis.roles(), retained.roles());
    assert_eq!(source.take_trace(), vec![Trace::Checkpoint]);
}

#[test]
fn well_matched_domain_zeroes_unmatched_operations_and_certifies_only_prepared_grids() {
    let kernel = ExactKernel;
    let source = TestObservations::new(&kernel, |word| word.is_empty());
    let mut basis = source.seed(vec![Role::Call, Role::Return], TermDomain::WellMatched, &[]);

    assert!(basis.certificate(&source).is_err());
    run(basis.prepare(&source)).unwrap();

    let hypothesis = loop {
        let hypothesis = run(basis.fit(&source)).unwrap();
        let Some(term) = run(basis.grid_counterexample(&source, &hypothesis)).unwrap() else {
            break hypothesis;
        };

        run(basis.refine(&source, &hypothesis, term)).unwrap();
        run(basis.prepare(&source)).unwrap();
    };
    let certificate = basis.certificate(&source).unwrap();

    assert!(
        model::Eta::new(basis.basis.roles())
            .accepts(&hypothesis, &[])
            .unwrap()
    );
    assert!(
        !model::Eta::new(basis.basis.roles())
            .accepts(&hypothesis, &[0])
            .unwrap()
    );
    assert!(
        !model::Eta::new(basis.basis.roles())
            .accepts(&hypothesis, &[1])
            .unwrap()
    );
    assert_eq!(certificate.order, basis.rank());
    assert!(certificate.components.contains(&(1, 1)));
    let trace = source.take_trace();
    let last_event = trace.iter().rev().find_map(|entry| match entry {
        Trace::Event(event) => Some(*event),
        _ => None,
    });

    assert_eq!(last_event, Some(FitEvent::FitAttempt));

    let mut enumeration = basis.enumerate(1).unwrap();
    let mut emitted = 0;

    for _ in 0..100 {
        let step = source.with_arena(|arena| enumeration.step(arena)).unwrap();

        match step {
            EnumerationStep::Exhausted => break,
            EnumerationStep::Pending => (),
            EnumerationStep::Term(term) => {
                assert!(source.with_arena(|arena| arena.is_well_matched(term)));
                emitted += 1;
            }
        }
    }

    assert!(emitted > 0);
}

#[test]
fn every_refinement_checkpoint_propagates_interruption_without_committing_the_snapshot() {
    fn prepared<'k>(
        source: &TestObservations<'k, ExactKernel>,
    ) -> (
        LinearTreeLearner,
        LinearTreeAutomaton<'k, ExactKernel>,
        TermId,
    ) {
        let mut basis = source.seed(vec![Role::Internal], TermDomain::General, &[]);

        run(basis.prepare(source)).unwrap();

        let hypothesis = run(basis.fit(source)).unwrap();
        let term = run(basis.grid_counterexample(source, &hypothesis))
            .unwrap()
            .unwrap();

        (basis, hypothesis, term)
    }

    let kernel = ExactKernel;
    let source = TestObservations::new(&kernel, |word| word.len() % 2 == 0);
    let (mut basis, hypothesis, term) = prepared(&source);
    let before = source.state.borrow().checkpoints;

    run(basis.refine(&source, &hypothesis, term)).unwrap();

    let refinement_checkpoints = source.state.borrow().checkpoints - before;

    assert!(refinement_checkpoints > 1);

    for interrupted_at in 0..refinement_checkpoints {
        let source = TestObservations::new(&kernel, |word| word.len() % 2 == 0);
        let (mut basis, hypothesis, term) = prepared(&source);
        let mut retained = LinearTreeLearner::from_basis(basis.snapshot());
        let rank = retained.rank();
        let before = source.state.borrow().checkpoints;

        source.take_trace();
        source.state.borrow_mut().fail_at = Some(before + interrupted_at);

        let error = run(basis.refine(&source, &hypothesis, term)).unwrap_err();
        let trace = source.take_trace();

        assert!(std::error::Error::source(&error).unwrap().is::<io::Error>());
        assert_eq!(trace.last(), Some(&Trace::Checkpoint));
        assert!(!trace.iter().any(|entry| matches!(entry, Trace::Event(_))));
        assert!(run(basis.fit(&source)).is_err());
        assert_eq!(retained.rank(), rank);

        source.state.borrow_mut().fail_at = None;
        run(retained.prepare(&source)).unwrap();

        let restored = run(retained.fit(&source)).unwrap();

        assert_eq!(restored.tables(), hypothesis.tables());
        assert_eq!(restored.dimensions(), hypothesis.dimensions());
        assert_eq!(restored.final_vector(), hypothesis.final_vector());
    }
}

#[test]
fn prepared_component_inverses_are_reused_without_changing_query_order() {
    let kernel = crate::recording_kernel::RecordingKernel::default();
    let source = TestObservations::new(&kernel, |_| true);
    let mut basis = source.seed(vec![Role::Internal], TermDomain::General, &[]);

    run(basis.prepare(&source)).unwrap();
    source.take_trace();

    let dimensions = basis.snapshot().dimensions().collect::<Vec<_>>();

    assert_eq!(*kernel.inverse_sizes.borrow(), dimensions);

    let first = run(basis.fit(&source)).unwrap();
    let first_trace = source.take_trace();
    let second = run(basis.fit(&source)).unwrap();
    let second_trace = source.take_trace();

    assert_eq!(first.tables(), second.tables());
    assert_eq!(first.dimensions(), second.dimensions());
    assert_eq!(first.final_vector(), second.final_vector());
    assert_eq!(first_trace, second_trace);
    assert_eq!(*kernel.inverse_sizes.borrow(), dimensions);

    let mut resumed = LinearTreeLearner::from_basis(basis.snapshot());

    run(resumed.prepare(&source)).unwrap();
    run(resumed.fit(&source)).unwrap();

    let replayed = dimensions
        .iter()
        .chain(&dimensions)
        .copied()
        .collect::<Vec<_>>();

    assert_eq!(*kernel.inverse_sizes.borrow(), replayed);
}

mod replaceable_learning {
    use super::*;
    use crate::{TreeLearner, TreeLearnerFactory, TreeProposal, propose};

    #[derive(Clone, Copy, Debug)]
    enum LengthState {
        Empty,
        Nonempty,
    }

    struct TableAutomaton {
        empty: bool,
        nonempty: bool,
    }

    impl TreeAutomaton for TableAutomaton {
        type State = LengthState;

        fn operations(&self) -> impl Iterator<Item = Op> {
            [
                Op::Empty { module: 0 },
                Op::Internal {
                    module: 0,
                    symbol: 0,
                },
                Op::Finish { module: 0 },
            ]
            .into_iter()
        }

        fn transition(&self, op: Op, children: &[LengthState]) -> ModelResult<LengthState> {
            match (op, children) {
                (Op::Empty { module: 0 }, []) => Ok(LengthState::Empty),
                (
                    Op::Internal {
                        module: 0,
                        symbol: 0,
                    },
                    [_],
                ) => Ok(LengthState::Nonempty),
                (Op::Finish { module: 0 }, [state]) => Ok(*state),
                _ => Err(model::Error::UnknownOperation { operation: op }),
            }
        }

        fn is_accepting(&self, state: &LengthState) -> bool {
            match state {
                LengthState::Empty => self.empty,
                LengthState::Nonempty => self.nonempty,
            }
        }
    }

    #[derive(Clone, Default)]
    struct TableLearner {
        empty: Option<bool>,
        nonempty: Option<bool>,
        ready: bool,
    }

    struct EmptyEnumeration;

    impl TermEnumeration for EmptyEnumeration {
        fn step(&mut self, _: &mut Arena) -> Result<EnumerationStep> {
            Ok(EnumerationStep::Exhausted)
        }
    }

    impl<'k, K: Kernel + 'k> TreeLearner<'k, K> for TableLearner {
        type Automaton = TableAutomaton;
        type Snapshot = Self;
        type Certificate = ();
        type Enumeration = EmptyEnumeration;

        fn snapshot(&self) -> Self {
            Self {
                ready: false,
                ..self.clone()
            }
        }

        fn size(&self) -> usize {
            if self.nonempty.is_some() && self.nonempty != self.empty {
                2
            } else {
                1
            }
        }

        async fn prepare(&mut self, source: &impl Observations<'k, K>) -> Result<()> {
            self.ready = false;

            let term = source.with_arena(|arena| arena.encode(&[], &[Role::Internal]))?;

            self.empty = Some(source.query(term).await?);
            self.ready = true;
            Ok(())
        }

        async fn fit(&mut self, source: &impl Observations<'k, K>) -> Result<TableAutomaton> {
            if !self.ready {
                return Err(Failure::Invariant {
                    operation: "unprepared table fit",
                }
                .into());
            }

            let empty = self.empty.ok_or(Failure::Invariant {
                operation: "missing empty label",
            })?;

            source.event(FitEvent::FitAttempt);
            Ok(TableAutomaton {
                empty,
                nonempty: self.nonempty.unwrap_or(empty),
            })
        }

        async fn grid_counterexample(
            &self,
            source: &impl Observations<'k, K>,
            automaton: &TableAutomaton,
        ) -> Result<Option<TermId>> {
            for word in [vec![], vec![0]] {
                if source.paid(&word).is_some_and(|label| {
                    model::Eta::new(&[Role::Internal])
                        .accepts(automaton, &word)
                        .unwrap()
                        != label
                }) {
                    return source
                        .with_arena(|arena| arena.encode(&word, &[Role::Internal]))
                        .map(Some);
                }
            }

            Ok(None)
        }

        async fn term_counterexample(
            &self,
            source: &impl Observations<'k, K>,
            automaton: &TableAutomaton,
            term: TermId,
        ) -> Result<Option<TermId>> {
            let word = source.with_arena(|arena| arena.query_word(term, 100))?;
            let actual = source.query(term).await?;
            let predicted = model::Eta::new(&[Role::Internal])
                .accepts(automaton, &word)
                .unwrap();

            Ok((actual != predicted).then_some(term))
        }

        async fn refine(
            &mut self,
            source: &impl Observations<'k, K>,
            automaton: &TableAutomaton,
            term: TermId,
        ) -> Result<()> {
            let word = source.with_arena(|arena| arena.query_word(term, 100))?;
            let actual = source.query(term).await?;

            assert_ne!(
                model::Eta::new(&[Role::Internal])
                    .accepts(automaton, &word)
                    .unwrap(),
                actual
            );

            if word.is_empty() {
                self.empty = Some(actual);
            } else {
                self.nonempty = Some(actual);
            }

            self.ready = false;
            source.event(FitEvent::Refined(RefinementKind::Native));
            Ok(())
        }

        fn certificate(&self, _: &impl Observations<'k, K>) -> Result<()> {
            Ok(())
        }

        fn enumerate(&self, _: usize) -> Result<EmptyEnumeration> {
            Ok(EmptyEnumeration)
        }
    }

    struct TableFactory;

    impl<'k, K: Kernel + 'k> TreeLearnerFactory<'k, K> for TableFactory {
        type Automaton = TableAutomaton;
        type Snapshot = TableLearner;
        type Certificate = ();
        type Learner = TableLearner;

        fn restore(&self, snapshot: TableLearner) -> TableLearner {
            snapshot
        }
    }

    fn learn<'k, F: TreeLearnerFactory<'k, ExactKernel>>(
        factory: F,
        snapshot: F::Snapshot,
        source: &TestObservations<'k, ExactKernel>,
    ) -> F::Automaton {
        let mut learner = factory.restore(snapshot);
        let roles = [Role::Internal];
        let eta = model::Eta::new(&roles);

        for _ in 0..16 {
            let proposal = run(propose(&mut learner, source, |_| 8)).unwrap();
            let TreeProposal::Candidate {
                automaton,
                counterexample,
            } = proposal
            else {
                panic!("the fixture fits the selected representation allowance");
            };
            let mut disagreement = counterexample;

            if disagreement.is_none() {
                for length in 0..=4 {
                    let word = vec![0; length];
                    let term = source
                        .with_arena(|arena| arena.encode(&word, &roles))
                        .unwrap();
                    let actual = run(source.query(term)).unwrap();

                    if eta.accepts(&automaton, &word).unwrap() != actual {
                        disagreement = Some(term);
                        break;
                    }
                }
            }

            if let Some(term) = disagreement {
                run(learner.refine(source, &automaton, term)).unwrap();
            } else {
                return automaton;
            }
        }

        panic!("the finite fixture should converge within sixteen refinements");
    }

    #[test]
    fn the_same_fitting_cycle_selects_linear_or_tabular_learning_with_its_representation() {
        let kernel = ExactKernel;
        let linear_source = TestObservations::new(&kernel, |word| word.is_empty());
        let initial = linear_source
            .seed(vec![Role::Internal], TermDomain::General, &[])
            .snapshot();
        let linear = learn(LinearTreeFactory, initial, &linear_source);
        let table_source = TestObservations::new(&kernel, |word| word.is_empty());
        let table = learn(TableFactory, TableLearner::default(), &table_source);
        let roles = [Role::Internal];
        let eta = model::Eta::new(&roles);

        for length in 0..=64 {
            let word = vec![0; length];

            assert_eq!(eta.accepts(&linear, &word).unwrap(), length == 0);
            assert_eq!(eta.accepts(&table, &word).unwrap(), length == 0);
        }

        assert!(
            table_source
                .take_trace()
                .iter()
                .any(|entry| matches!(entry, Trace::Event(FitEvent::Refined(_))))
        );
    }
}
