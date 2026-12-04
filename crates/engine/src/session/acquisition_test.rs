use super::*;
use crate::{
    StopReason,
    config::Limits,
    session::population::{Published, Slot},
    session::{Runtime, Stats},
};
use inference::hypothesis::Hyp;
use inference::tree::{Arena, signature};
use kernel::{ExactKernel, Role};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    rc::Rc,
    time::{Duration, SystemTime},
};

fn runtime(
    oracle: impl FnMut(&[usize]) -> bool + 'static,
) -> Shared<'static, 'static, ExactKernel, model::LinearTreeAutomaton<'static, ExactKernel>> {
    Rc::new(RefCell::new(Runtime {
        kernel: &ExactKernel,
        arena: Arena::new(10000, 1024),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits: Limits {
            mq: 128,
            word: 1024,
            symbols: 1_000_000,
            wall: Duration::from_secs(60),
            ..Limits::default()
        },
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: Default::default(),
        zero: true,
        positives: Vec::new(),
        active_branch: None,
    }))
}

fn publish(
    rt: &Shared<'_, 'static, ExactKernel, model::LinearTreeAutomaton<'static, ExactKernel>>,
    accepts_one: bool,
) {
    let roles = vec![Role::Internal; 2];
    let model = Hyp::new(
        &ExactKernel,
        model::ModelData {
            roles: roles.clone(),
            dimensions: vec![1, 1, 0, 0, 0, 0],
            final_vector: 1,
            tables: signature(&roles)
                .into_iter()
                .map(|op| {
                    let value = if op
                        == (inference::tree::Op::Internal {
                            module: 0,
                            symbol: 1,
                        }) {
                        u64::from(accepts_one)
                    } else {
                        1
                    };
                    (op, vec![value])
                })
                .collect(),
        },
    )
    .unwrap();
    let mut runtime = rt.borrow_mut();

    assert!(runtime.publication_audit(&model).unwrap().is_none());

    runtime.slots.push(Slot {
        branch: 0,
        basis: inference::Basis::from_components(
            roles.clone(),
            inference::TermDomain::General,
            vec![vec![]; 2 * (roles.len() + 1)],
            vec![vec![]; 2 * (roles.len() + 1)],
        ),
        disabled: false,
        published: Some(Published {
            hyp: Rc::new(model),
            revision: 1,
            level: 0,
        }),
        refutation: None,
        revision: 1,
        stop: None,
    });
}

#[test]
fn cached_identity_and_fresh_negative_share_the_runtime_journal() {
    let rt = runtime(|word| word == [0]);

    assert!(rt.borrow_mut().observe(&[0]).unwrap().finish().unwrap());
    publish(&rt, true);

    let mut source = AdaptiveSource::new(2, &rt);

    source.round(&rt).unwrap();

    assert_eq!(source.stats.cache_successes, 1);
    assert_eq!(source.stats.fresh_mq, 1);
    assert_eq!(source.stats.fresh_true, 0);
    assert_eq!(source.stats.withdrawals, 1);
    assert_eq!(rt.borrow().stats.mq, 2);
    assert_eq!(rt.borrow().raw.get(&vec![1]), Some(&false));
    assert!(rt.borrow().slots[0].published.is_none());
    assert_eq!(source.actor.stats().committed, 2);
}

#[test]
fn rejection_before_membership_keeps_the_proposal_uncommitted() {
    let rt = runtime(|_| true);

    rt.borrow_mut().observe(&[0]).unwrap().finish().unwrap();

    let mut source = AdaptiveSource::new(2, &rt);

    rt.borrow_mut().limits.mq = 1;

    assert!(matches!(
        source.round(&rt),
        Err(RunError::Stopped(StopReason::MqLimit))
    ));
    assert_eq!(source.stats.fresh_mq, 0);
    assert_eq!(source.actor.stats().committed, 1);
    assert!(!rt.borrow().raw.contains_key(&vec![1]));

    let report = source.into_report();

    assert_eq!(report.pending_word, Some(vec![1]));
    assert_eq!(report.generator.committed, 1);
    assert_eq!(report.stopped, "query_stopped");

    assert_eq!(rt.borrow().stats.mq, 1);
}

#[test]
fn a_late_served_positive_is_recorded_and_committed_before_stop() {
    let rt = runtime(|word| {
        if word == [1] {
            std::thread::sleep(Duration::from_millis(15));
        }
        true
    });

    rt.borrow_mut().observe(&[0]).unwrap().finish().unwrap();
    publish(&rt, false);

    let mut source = AdaptiveSource::new(2, &rt);

    {
        let mut runtime = rt.borrow_mut();
        runtime.limits.wall = runtime.start.elapsed() + Duration::from_millis(5);
    }

    assert!(matches!(
        source.round(&rt),
        Err(RunError::Stopped(StopReason::Deadline))
    ));
    assert_eq!(source.stats.fresh_mq, 1);
    assert_eq!(source.stats.fresh_true, 1);
    assert_eq!(source.stats.withdrawals, 1);
    let report = source.into_report();

    assert_eq!(report.generator.committed, 2);
    assert!(report.pending_word.is_none());
    assert_eq!(report.stats.fresh_mq, 1);
    assert_eq!(report.stats.withdrawals, 1);
    assert_eq!(rt.borrow().raw.get(&vec![1]), Some(&true));
    assert!(rt.borrow().slots[0].published.is_none());
}

#[test]
fn stopping_and_serializing_do_not_issue_queries_or_create_cleanup_debt() {
    let rt = runtime(|_| true);

    rt.borrow_mut().observe(&[0]).unwrap().finish().unwrap();

    let mut source = AdaptiveSource::new(2, &rt);

    source.round(&rt).unwrap();

    let before = rt.borrow().stats.mq;
    let report = source.into_report();
    let encoded = report.json();

    assert_eq!(encoded, report.json());

    let report: serde_json::Value = serde_json::from_str(&encoded).unwrap();

    assert_eq!(rt.borrow().stats.mq, before);
    assert_eq!(report["stopped"], "trajectory_stopped");
    assert!(report.get("cleanup_debt").is_none());
    assert!(report.get("memory").is_none());
}

#[test]
fn generator_failure_keeps_its_typed_source_and_failure_classification() {
    use std::error::Error as _;

    let error = acquisition_error(search::acq::Error::Symbol);

    assert!(error.is_invariant());
    assert!(!error.is_global_stop());
    assert_eq!(
        error.source().unwrap().downcast_ref::<search::acq::Error>(),
        Some(&search::acq::Error::Symbol),
    );
    assert!(matches!(
        crate::Termination::from(error),
        crate::Termination::Failed(_)
    ));
}
