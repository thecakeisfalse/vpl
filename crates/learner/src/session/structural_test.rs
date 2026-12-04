use super::*;
use crate::session::{Runtime, Stats};
use inference::tree::{Arena, signature};
use kernel::Role;
use std::time::{Instant, SystemTime};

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

    let view = Rc::new(RefCell::new(View {
        kernel: r.borrow().kernel,
        parent: r.clone(),
        limits,
        mq: 0,
        expires: Duration::from_secs(8),
        raw: BTreeMap::new(),
        positives: vec![],
        checkpoint: None,
    }));

    assert!(
        r.borrow_mut()
            .observe(&[0])
            .and_then(|observation| observation.finish())
            .unwrap()
    );
    assert!(!checkpoint(&view, &Hyp::zero_with_kernel(1, &kernel::ExactKernel)).unwrap());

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

    assert!(checkpoint(&view, &all).unwrap());
    assert!(ask(&view, &[0]).unwrap());
    assert_eq!(r.borrow().stats.mq, 1);
    assert!(!ask(&view, &[]).unwrap());
    assert_eq!(r.borrow().stats.mq, 2);
    assert!(view.borrow().checkpoint.is_none());
}
