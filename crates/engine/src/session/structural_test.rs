use super::*;
use crate::session::{Runtime, Stats};
use inference::tree::{Arena, signature};
use kernel::Role;
use std::{
    cell::RefCell,
    rc::Rc,
    time::{Instant, SystemTime},
};

#[test]
fn structural_candidates_must_fit_the_global_ledger_and_survive_later_probes() {
    let limits = Limits::default();

    let r = Rc::new(RefCell::new(Runtime::<
        _,
        model::LinearTreeAutomaton<'_, kernel::ExactKernel>,
    > {
        kernel: &kernel::ExactKernel,
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(|w| w == [0]),
        limits: limits.clone(),
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: Default::default(),
        zero: true,
        positives: vec![],
        active_branch: None,
    }));

    let mut view = View {
        kernel: r.borrow().kernel,
        parent: &r,
        limits,
        observations: 0,
        fresh_mq: 0,
        observation_limit: 2,
        expires: Duration::from_secs(8),
        raw: BTreeMap::new(),
        positives: vec![],
        checkpoint: None,
    };

    assert!(
        r.borrow_mut()
            .observe(&[0])
            .and_then(|observation| observation.finish())
            .unwrap()
    );
    assert!(!checkpoint(&mut view, &Hyp::zero_with_kernel(1, &kernel::ExactKernel)).unwrap());

    let roles = vec![Role::Internal];

    let all = Hyp::new(
        &kernel::ExactKernel,
        model::ModelData {
            dimensions: vec![1, 1, 0, 0],
            tables: signature(&roles)
                .into_iter()
                .map(|op| (op, vec![1]))
                .collect(),
            roles,
            final_vector: 1,
        },
    )
    .expect("fixture has valid coefficient tables");

    assert!(checkpoint(&mut view, &all).unwrap());
    assert!(ask(&mut view, &[0]).unwrap());
    assert_eq!(r.borrow().stats.mq, 1);
    assert_eq!(
        view.fresh_mq, 0,
        "a globally cached answer is not a fresh MQ"
    );
    assert!(!ask(&mut view, &[]).unwrap());
    assert_eq!(r.borrow().stats.mq, 2);
    assert!(view.checkpoint.is_none());
    assert_eq!(view.observations, 2);
    assert_eq!(view.fresh_mq, 1);
    assert!(matches!(
        ask(&mut view, &[0, 0]),
        Err(RunError::Stopped(StopReason::StructuralSlice)),
    ));
    assert!(ask(&mut view, &[0]).expect("the local cached label remains available"));
    assert_eq!(view.observations, 2);
    assert_eq!(view.fresh_mq, 1);
    assert_eq!(r.borrow().stats.mq, 2);
}
