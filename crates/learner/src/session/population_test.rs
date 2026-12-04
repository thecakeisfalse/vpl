use super::*;
use inference::Limit as InferenceLimit;
use inference::hypothesis::Hyp;
use kernel::{ExactKernel, Role};
use std::{cell::Cell, task::Waker};

fn slot(branch: usize) -> Slot<model::LinearTreeAutomaton<'static, kernel::ExactKernel>> {
    Slot {
        branch,
        basis: inference::Basis::from_components(
            vec![Role::Call],
            inference::TermDomain::General,
            vec![vec![]; 4],
            vec![vec![]; 4],
        ),
        disabled: false,
        published: None,
        refutation: None,
        revision: 0,
        stop: None,
    }
}

fn portfolio(
    branches: &[usize],
) -> Portfolio<model::LinearTreeAutomaton<'static, kernel::ExactKernel>> {
    let mut portfolio = Portfolio::default();

    for &branch in branches {
        portfolio.push(slot(branch));
    }

    portfolio
}

fn rejecting() -> Hyp<'static, kernel::ExactKernel> {
    Hyp::zero_with_kernel(1, &kernel::ExactKernel)
}

#[test]
fn a_refutation_withdraws_once_and_republication_clears_stale_refutation() {
    let mut portfolio = portfolio(&[0]);
    let revision = portfolio.publish(0, rejecting()).unwrap();
    let first = portfolio.observe(&[0], true, &ExactKernel, |_| {});
    let second = portfolio.observe(&[0], true, &ExactKernel, |_| {});

    assert_eq!((first.withdrawals, second.withdrawals), (1, 0));
    assert_eq!(portfolio[0].refutation, Some(vec![0]));

    let next = portfolio.publish(0, rejecting()).unwrap();

    portfolio.complete_level(0, revision, 10);

    assert_eq!(next, revision + 1);
    assert!(portfolio[0].refutation.is_none());
    assert_eq!(portfolio[0].published.as_ref().unwrap().level, 0);
}

#[test]
fn disabling_a_branch_cancels_only_its_tasks_and_blocks_restart() {
    let mut portfolio = portfolio(&[0, 1]);
    let mut workers = Workers::default();

    for id in 0..2 {
        portfolio.publish(id, rejecting()).unwrap();
        workers
            .start(&mut portfolio, id, Box::pin(std::future::pending()))
            .unwrap();
    }

    let reason = RunError::Stopped(StopReason::KernelUnavailable);
    let withdrawals = workers.disable_branch(&mut portfolio, 1, &reason);

    assert_eq!(withdrawals, 1);
    assert_eq!(workers.ids(), vec![0]);
    assert!(portfolio[0].published.is_some());
    assert!(portfolio[1].disabled && portfolio[1].published.is_none());
    assert!(
        workers
            .start(&mut portfolio, 1, Box::pin(std::future::pending()))
            .is_err()
    );
    assert!(portfolio.publish(1, rejecting()).is_err());
}

#[test]
fn a_local_stop_preserves_publication_but_rank_exclusion_withdraws_it() {
    let mut portfolio = portfolio(&[0]);
    let mut workers = Workers::default();

    portfolio.publish(0, rejecting()).unwrap();
    workers
        .start(&mut portfolio, 0, Box::pin(std::future::pending()))
        .unwrap();
    workers.stop(
        &mut portfolio,
        0,
        StopReason::Inference(InferenceLimit::HeightLimit).into(),
    );

    assert_eq!(workers.running(), 0);
    assert!(portfolio[0].published.is_some());

    workers
        .start(&mut portfolio, 0, Box::pin(std::future::pending()))
        .unwrap();

    assert!(portfolio[0].stop.is_none());
    assert!(workers.exclude(&mut portfolio, 0));
    assert!(!workers.exclude(&mut portfolio, 0));
    assert_eq!(workers.running(), 0);
}

#[test]
fn completed_work_is_removed_before_another_poll() {
    let polls = Rc::new(Cell::new(0));
    let count = polls.clone();
    let mut portfolio = portfolio(&[0]);
    let mut workers = Workers::default();
    let mut context = Context::from_waker(Waker::noop());

    workers
        .start(
            &mut portfolio,
            0,
            Box::pin(async move {
                count.set(count.get() + 1);
                Err(StopReason::Inference(InferenceLimit::HeightLimit).into())
            }),
        )
        .unwrap();

    assert!(matches!(
        workers.poll(0, &mut context),
        Some(Poll::Ready(Err(_)))
    ));
    assert!(workers.poll(0, &mut context).is_none());
    assert_eq!(polls.get(), 1);
}

#[test]
fn an_ineligible_positive_clears_refutation_and_prevents_further_worker_polls() {
    let mut portfolio = portfolio(&[1]);
    let mut workers = Workers::default();

    portfolio.publish(0, rejecting()).unwrap();
    workers
        .start(&mut portfolio, 0, Box::pin(std::future::pending()))
        .unwrap();

    let effects = portfolio.observe(&[0], true, &ExactKernel, |_| {});

    workers.cancel_disabled(&portfolio);

    assert_eq!((effects.withdrawals, effects.disabled), (1, 1));
    assert!(portfolio[0].refutation.is_none());
    assert_eq!(workers.running(), 0);
}
