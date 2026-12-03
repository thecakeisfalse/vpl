use super::*;
use kernel::ExactKernel;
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

    fn seed(&self, roles: Vec<Role>, domain: TermDomain, word: &[usize]) -> Basis {
        assert!((self.membership)(word));

        let mut state = self.state.borrow_mut();
        let positive = state.arena.encode(word, &roles).unwrap();

        state.paid.insert(word.to_vec(), true);
        Basis::seed(roles, domain, positive)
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

    async fn query(&self, term: Id) -> Result<bool> {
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
        let counterexample = words(1, 8)
            .into_iter()
            .find(|word| hypothesis.accepts(word) != (source.membership)(word));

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
            .with_arena(|arena| arena.encode(&word, basis.roles()))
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
        let counterexample = words(2, 4)
            .into_iter()
            .find(|word| !hypothesis.accepts(word));
        let Some(word) = counterexample else {
            assert!(hypothesis.accepts(&[0]));
            assert!(hypothesis.accepts(&[1]));
            return;
        };

        let term = source
            .with_arena(|arena| arena.encode(&word, basis.roles()))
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
    let mut snapshot = basis.snapshot();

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
        snapshot.dimensions().collect::<Vec<_>>(),
        retained.dimensions().collect::<Vec<_>>()
    );
    assert_eq!(snapshot.roles(), retained.roles());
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

    assert!(hypothesis.accepts(&[]));
    assert!(!hypothesis.accepts(&[0]));
    assert!(!hypothesis.accepts(&[1]));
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
    ) -> (Basis, Hyp<'k, ExactKernel>, Id) {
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
        let mut retained = basis.snapshot();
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

        assert_eq!(restored.model.to_json(), hypothesis.model.to_json());
    }
}

#[test]
fn prepared_component_inverses_are_reused_without_changing_query_order() {
    let kernel = crate::recording_kernel::RecordingKernel::default();
    let source = TestObservations::new(&kernel, |_| true);
    let mut basis = source.seed(vec![Role::Internal], TermDomain::General, &[]);

    run(basis.prepare(&source)).unwrap();
    source.take_trace();

    let dimensions = basis.dimensions().collect::<Vec<_>>();

    assert_eq!(*kernel.inverse_sizes.borrow(), dimensions);

    let first = run(basis.fit(&source)).unwrap();
    let first_trace = source.take_trace();
    let second = run(basis.fit(&source)).unwrap();
    let second_trace = source.take_trace();

    assert_eq!(first.model.to_json(), second.model.to_json());
    assert_eq!(first_trace, second_trace);
    assert_eq!(*kernel.inverse_sizes.borrow(), dimensions);

    let mut resumed = basis.snapshot();

    run(resumed.prepare(&source)).unwrap();
    run(resumed.fit(&source)).unwrap();

    let replayed = dimensions
        .iter()
        .chain(&dimensions)
        .copied()
        .collect::<Vec<_>>();

    assert_eq!(*kernel.inverse_sizes.borrow(), replayed);
}
