use super::*;
use crate::session::population::{Published, Slot};
use inference::hypothesis::Hyp;
use kernel::Role;
use std::{cell::Cell, io::Result as IoResult};

fn runtime(
    oracle: impl FnMut(&[usize]) -> bool + 'static,
) -> Runtime<
    'static,
    'static,
    kernel::ExactKernel,
    model::LinearTreeAutomaton<'static, kernel::ExactKernel>,
> {
    Runtime {
        kernel: &kernel::ExactKernel,
        arena: Arena::new(100, 8),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits: Limits {
            mq: 1,
            word: 4,
            symbols: 16,
            wall: Duration::from_secs(60),
            ..Limits::default()
        },
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: Default::default(),
        zero: true,
        positives: vec![],
        active_branch: None,
    }
}

#[test]
fn receipts_distinguish_fresh_and_cached_labels_at_the_query_cap() -> RunResult<()> {
    let calls = Rc::new(Cell::new(0));
    let observed_calls = calls.clone();
    let mut runtime = runtime(move |_| {
        observed_calls.set(observed_calls.get() + 1);
        true
    });

    let fresh = runtime.observe(&[0])?;

    assert!(fresh.label && fresh.fresh);
    assert_eq!(fresh.withdrawals, 0);
    assert!(fresh.finish()?);

    let cached = runtime.observe(&[0])?;

    assert!(cached.label && !cached.fresh);
    assert_eq!(cached.withdrawals, 0);
    assert!(cached.finish()?);
    assert_eq!(calls.get(), 1);
    assert_eq!(runtime.stats.mq, 1);
    assert_eq!(runtime.stats.hits, 1);
    assert_eq!(runtime.positives.len(), 1);
    Ok(())
}

#[test]
fn rejected_query_produces_no_observation_and_never_calls_the_oracle() {
    let calls = Rc::new(Cell::new(0));
    let observed_calls = calls.clone();
    let mut runtime = runtime(move |_| {
        observed_calls.set(observed_calls.get() + 1);
        true
    });

    runtime.limits.mq = 0;

    assert!(matches!(
        runtime.observe(&[0]),
        Err(RunError::Stopped(StopReason::MqLimit))
    ));
    assert_eq!(calls.get(), 0);
    assert_eq!(runtime.stats.mq, 0);
    assert!(runtime.raw.is_empty());
    assert!(runtime.positives.is_empty());
}

#[test]
fn a_pre_call_failure_does_not_masquerade_as_a_cached_observation() -> RunResult<()> {
    let mut runtime = runtime(|_| false);

    assert!(!runtime.observe(&[0])?.finish()?);

    runtime.civil = SystemTime::now() + Duration::from_secs(10);

    assert!(matches!(
        runtime.observe(&[0]),
        Err(RunError::ClockGuard { .. })
    ));
    assert_eq!(runtime.raw.get(&vec![0]), Some(&false));
    assert_eq!(runtime.stats.mq, 1);
    assert_eq!(runtime.stats.hits, 0);
    Ok(())
}

#[test]
fn receipt_counts_all_withdrawals_before_it_is_returned() -> RunResult<()> {
    let mut runtime = runtime(|_| true);

    for revision in 1..=2 {
        runtime.slots.push(Slot {
            branch: 0,
            basis: inference::Basis::from_components(
                vec![Role::Internal],
                inference::TermDomain::General,
                vec![vec![]; 4],
                vec![vec![]; 4],
            ),
            disabled: false,
            published: Some(Published {
                hyp: Rc::new(Hyp::zero_with_kernel(1, &kernel::ExactKernel)),
                revision,
                level: 0,
            }),
            refutation: None,
            revision,
            stop: None,
        });
    }

    let observation = runtime.observe(&[0])?;

    assert!(observation.label && observation.fresh);
    assert_eq!(observation.withdrawals, 2);
    assert_eq!(runtime.stats.withdrawals, 2);
    assert!(runtime.slots.iter().all(|slot| slot.published.is_none()));

    for slot in runtime.slots.iter() {
        assert_eq!(slot.refutation, Some(vec![0]));
    }

    assert!(observation.finish()?);

    let cached = runtime.observe(&[0])?;

    assert!(!cached.fresh);
    assert_eq!(cached.withdrawals, 0);
    assert!(cached.finish()?);
    assert_eq!(runtime.stats.withdrawals, 2);
    Ok(())
}

#[derive(Clone, Default)]
struct CapturedLogs(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedLogs {
    fn write(&mut self, bytes: &[u8]) -> IoResult<usize> {
        self.0
            .lock()
            .expect("test log buffer is not poisoned")
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> IoResult<()> {
        Ok(())
    }
}

#[test]
fn trace_filtering_preserves_paid_observations_and_only_logs_fresh_positives() -> RunResult<()> {
    use tracing_subscriber::filter::LevelFilter;

    for level in [LevelFilter::OFF, LevelFilter::TRACE] {
        let captured = CapturedLogs::default();
        let writer = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_max_level(level)
            .with_writer(move || writer.clone())
            .finish();
        let calls = Rc::new(Cell::new(0));
        let observed = calls.clone();
        let mut runtime = runtime(move |_| {
            observed.set(observed.get() + 1);
            true
        });

        tracing::subscriber::with_default(subscriber, || -> RunResult<()> {
            assert!(runtime.observe(&[0])?.finish()?);
            assert!(runtime.observe(&[0])?.finish()?);
            Ok(())
        })?;

        let bytes = captured
            .0
            .lock()
            .expect("test log buffer is not poisoned")
            .clone();
        let text = String::from_utf8(bytes).expect("tracing formatter writes UTF-8");

        assert_eq!(calls.get(), 1);
        assert_eq!(runtime.stats.mq, 1);
        assert_eq!(runtime.stats.hits, 1);
        assert_eq!(runtime.raw.get(&vec![0]), Some(&true));

        if level == LevelFilter::OFF {
            assert!(text.is_empty());
        } else {
            assert_eq!(text.matches("Positive membership answer").count(), 1);
            assert!(text.contains("mq=1"));
            assert!(text.contains("word=[0]"));
        }
    }

    Ok(())
}
