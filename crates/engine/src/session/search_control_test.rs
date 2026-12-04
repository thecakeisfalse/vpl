use super::*;
use crate::StopReason;
use crate::{
    config::Limits,
    session::Stats,
    session::population::{Published, Slot},
};
use inference::hypothesis::Hyp;
use inference::tree::Arena;
use kernel::Role;
use model::{Model, ModelData, ModelOperation as Op};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    time::{Duration, SystemTime},
};

fn runtime(
    oracle: impl FnMut(&[usize]) -> bool + 'static,
) -> Shared<
    'static,
    'static,
    kernel::ExactKernel,
    model::LinearTreeAutomaton<'static, kernel::ExactKernel>,
> {
    let accepting = Model::new(
        &kernel::ExactKernel,
        ModelData {
            roles: vec![Role::Internal],
            dimensions: vec![1, 1, 0, 0],
            tables: [
                (Op::Empty { module: 0 }, vec![1]),
                (
                    Op::Internal {
                        module: 0,
                        symbol: 0,
                    },
                    vec![1],
                ),
                (Op::Finish { module: 0 }, vec![1]),
            ]
            .into_iter()
            .collect(),
            final_vector: 1,
        },
    )
    .expect("valid accepting fixture");
    let hypotheses = [
        Hyp::zero_with_kernel(1, &kernel::ExactKernel),
        Hyp::from_model(accepting, 2),
    ];
    let initial_slots = hypotheses
        .into_iter()
        .enumerate()
        .map(|(index, hypothesis)| Slot {
            branch: 0,
            basis: inference::Basis::from_components(
                vec![Role::Internal],
                inference::TermDomain::General,
                vec![vec![]; 4],
                vec![vec![]; 4],
            ),
            disabled: false,
            published: Some(Published {
                hyp: Rc::new(hypothesis),
                revision: index + 1,
                level: 0,
            }),
            refutation: None,
            revision: index + 1,
            stop: None,
        })
        .collect::<Vec<_>>();

    let mut slots = crate::session::population::Portfolio::default();

    for slot in initial_slots {
        slots.push(slot);
    }

    Rc::new(RefCell::new(Runtime {
        kernel: &kernel::ExactKernel,
        arena: Arena::new(100, 8),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits: Limits {
            mq: 128,
            live_workers: 2,
            word: 4,
            wall: Duration::from_secs(60),
            ..Limits::default()
        },
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots,
        zero: true,
        positives: vec![],
        active_branch: None,
    }))
}

fn ready<'k>(
    rt: &Shared<'_, 'k, kernel::ExactKernel, model::LinearTreeAutomaton<'k, kernel::ExactKernel>>,
) -> ExplorationController<'k, model::LinearTreeAutomaton<'k, kernel::ExactKernel>> {
    let mut search = ExplorationController::new(Box::new(crate::HybridExplorer), 1, Some(&[]), rt);

    for _ in 0..10 {
        search.poll(rt).unwrap()
    }

    assert_eq!(search.stats.scores, 4);
    assert_eq!(rt.borrow().stats.mq, 0);
    search
}

#[test]
fn a_queued_word_becoming_cached_never_consumes_another_fresh_query() {
    let rt = runtime(|_| false);
    let mut search = ready(&rt);

    assert!(!rt.borrow_mut().observe(&[0]).unwrap().finish().unwrap());
    search.poll(&rt).unwrap();

    assert_eq!(rt.borrow().stats.mq, 1);
    assert_eq!(rt.borrow().stats.hits, 1);
    assert_eq!(search.stats.mq, 0);
    assert_eq!(search.stats.withdrawals, 0);

    search.poll(&rt).unwrap();

    assert_eq!(rt.borrow().stats.mq, 2);
    assert_eq!(search.stats.mq, 1);

    let fresh = search.into_report();

    assert_eq!(fresh.details["sources"]["shortlex"]["mq"], 1);
}

#[test]
fn rejection_before_the_oracle_preserves_source_accounting() {
    let calls = Rc::new(Cell::new(0));
    let observed = calls.clone();
    let rt = runtime(move |_| {
        observed.set(observed.get() + 1);
        true
    });
    let mut search = ready(&rt);

    rt.borrow_mut().limits.mq = 0;

    assert!(matches!(
        search.poll(&rt),
        Err(crate::RunError::Stopped(StopReason::MqLimit))
    ));
    assert_eq!(calls.get(), 0);
    assert_eq!(search.stats.mq, 0);
    assert_eq!(search.stats.steps, 11);
    assert!(rt.borrow().raw.is_empty());
    assert_eq!(search.into_report().details["sources"]["shortlex"]["mq"], 0);
}

#[test]
fn a_late_label_is_accounted_and_refutes_models_before_stop_propagation() {
    let rt = runtime(|_| {
        std::thread::sleep(Duration::from_millis(8));
        true
    });
    let mut search = ready(&rt);

    {
        let mut runtime = rt.borrow_mut();
        runtime.limits.wall = runtime.start.elapsed() + Duration::from_millis(1);
    }

    assert!(matches!(
        search.poll(&rt),
        Err(crate::RunError::Stopped(StopReason::Deadline))
    ));
    assert_eq!(rt.borrow().raw.get(&vec![0]), Some(&true));
    assert!(rt.borrow().slots[0].published.is_none());
    assert_eq!(search.stats.mq, 1);
    assert_eq!(search.stats.positives, 1);
    assert_eq!(search.stats.withdrawals, 1);
    assert_eq!(search.stats.steps, 11);

    let report = search.into_report();
    let source = &report.details["sources"]["shortlex"];

    assert_eq!(source["mq"], 1);
    assert_eq!(source["positives"], 1);
    assert_eq!(source["withdrawals"], 1);
}
