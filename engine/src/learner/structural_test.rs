use super::*;
use crate::{
    learner::{Runtime, Stats},
    tree::{Arena, signature},
};
use kernel::Role;
use std::time::{Instant, SystemTime};

#[test]
fn structural_candidates_must_fit_the_global_ledger_and_survive_later_probes() {
    let limits = Limits::default();

    let r = Rc::new(RefCell::new(Runtime {
        kernel: std::rc::Rc::new(::kernel::ExactKernel),
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(|w| w == [0]),
        limits: limits.clone(),
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: vec![],
        zero: true,
        positives: vec![],
        active_branch: None,
    }));

    let view = Rc::new(RefCell::new(View {
        kernel: r.borrow().kernel.clone(),
        parent: r.clone(),
        limits,
        stats: Work::default(),
        expires: Duration::from_secs(8),
        raw: BTreeMap::new(),
        positives: vec![],
        checkpoint: None,
    }));

    assert!(r.borrow_mut().raw(&[0]).unwrap());
    assert!(!checkpoint(&view, &Hyp::zero(1)).unwrap()); // label absent from the local table

    let roles = vec![Role::Internal];

    let all = Hyp {
        kernel: std::rc::Rc::new(::kernel::ExactKernel),
        n: 2,
        dims: vec![1, 1, 0, 0],
        rows: signature(&roles)
            .into_iter()
            .map(|op| (op, vec![1]))
            .collect(),
        roles,
        final_: 1,
    };

    assert!(checkpoint(&view, &all).unwrap());
    assert!(ask(&view, &[0]).unwrap());
    assert_eq!(r.borrow().stats.mq, 1); // shared paid cache
    assert!(!ask(&view, &[]).unwrap());
    assert_eq!(r.borrow().stats.mq, 2);
    assert!(view.borrow().checkpoint.is_none());
}
