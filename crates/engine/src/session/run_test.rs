use super::*;
use crate::session::Shared;
use inference::hypothesis::Hyp;
use kernel::Role;
use kernel::count_constraints::CountConstraints;
use std::time::Duration;

mod rank_recovery_tests {
    use super::*;

    #[test]
    fn progression_preserves_retained_basis_and_only_resets_phase_scans() {
        let mut branch = Branch::<CountConstraints>::new(9, 3, None);

        branch.d = 32;
        branch.visited.insert(vec![Role::Internal]);
        branch.exhausted = true;

        assert!(branch.advance_recovery(63, None));
        assert_eq!(branch.d, 63);
        assert!(branch.visited.is_empty() && !branch.exhausted);
        assert!(!branch.advance_recovery(63, None));
        assert_eq!(branch.d, 63);
        assert_eq!(
            branch.stopped.as_ref().map(ToString::to_string).as_deref(),
            Some("ceiling_limit")
        );
    }

    #[test]
    fn count_arithmetic_limit_stops_only_conditional_workers_and_their_publications() {
        let rt = periodic_runtime(2, 0);
        let mut workers = Workers::default();
        let mut space = Some(::kernel::ExactKernel.role_constraints(1).unwrap());
        let mut branch = Branch::new(9, 3, space.as_ref());

        {
            let mut runtime = rt.borrow_mut();
            let basis = runtime.slots[0].basis.snapshot();

            runtime.slots.push(Slot {
                branch: CONDITIONAL_BRANCH,
                basis,
                disabled: false,
                published: None,
                refutation: None,
                revision: 0,
                stop: None,
            });

            for id in 0..runtime.slots.len() {
                runtime
                    .slots
                    .publish(id, Hyp::zero_with_kernel(1, &::kernel::ExactKernel))
                    .unwrap();
                workers
                    .start(&mut runtime.slots, id, Box::pin(std::future::pending()))
                    .unwrap();
            }
        }

        branch
            .stop_counts(
                &rt,
                &mut workers,
                &mut space,
                count_error(::kernel::Error::ArithmeticLimit),
            )
            .unwrap();

        let runtime = rt.borrow();

        assert!(space.is_none());
        assert_eq!(workers.ids(), vec![GENERAL_BRANCH]);
        assert!(branch.stopped.is_some());
        assert!(runtime.slots[GENERAL_BRANCH].published.is_some());
        assert!(!runtime.slots[GENERAL_BRANCH].disabled);
        assert!(runtime.slots[CONDITIONAL_BRANCH].published.is_none());
        assert!(runtime.slots[CONDITIONAL_BRANCH].disabled);
        assert_eq!(runtime.stats.withdrawals, 1);
    }

    #[test]
    fn other_count_failures_preserve_live_state_and_propagate_the_original_error() {
        for failure in [
            count_error(::kernel::Error::UnknownSymbol { position: 0 }),
            count_error(::kernel::Error::SingularMatrix),
        ] {
            let rt = periodic_runtime(2, 0);
            let mut workers = Workers::default();
            let mut space = Some(::kernel::ExactKernel.role_constraints(1).unwrap());
            let mut branch = Branch::new(9, 3, space.as_ref());
            let expected = failure.to_string();

            workers
                .start(
                    &mut rt.borrow_mut().slots,
                    0,
                    Box::pin(std::future::pending()),
                )
                .unwrap();

            let error = branch
                .stop_counts(&rt, &mut workers, &mut space, failure)
                .unwrap_err();
            let runtime = rt.borrow();

            assert_eq!(error.to_string(), expected);
            assert!(space.is_some());
            assert!(branch.stopped.is_none());
            assert_eq!(workers.ids(), vec![GENERAL_BRANCH]);
            assert!(!runtime.slots[GENERAL_BRANCH].disabled);
            assert_eq!(runtime.stats.withdrawals, 0);
        }
    }

    fn periodic_runtime(
        period: usize,
        revision: usize,
    ) -> Shared<
        'static,
        'static,
        kernel::ExactKernel,
        model::LinearTreeAutomaton<'static, kernel::ExactKernel>,
    > {
        let limits = Limits {
            rank: 63,
            mq: 10_000,
            polls: 1_000_000,
            wall: Duration::from_secs(30),
            ..Limits::default()
        };

        let mut arena = Arena::new(limits.nodes, limits.height);
        let mut xs = vec![vec![]; 4];
        let mut es = xs.clone();

        for length in 0..period {
            xs[0].push(
                arena
                    .encode_fragment(&vec![0; length], &[Role::Internal], 0)
                    .unwrap(),
            );
            es[0].push(
                arena
                    .raw_context(
                        &[],
                        &vec![0; (period - length) % period],
                        &[Role::Internal],
                        0,
                    )
                    .unwrap(),
            );
        }

        xs[1].push(arena.encode(&[], &[Role::Internal]).unwrap());
        es[1].push(crate::TermId::HOLE);

        let mut slots = crate::session::population::Portfolio::default();

        slots.push(Slot {
            branch: 0,
            basis: Basis::from_components(vec![Role::Internal], TermDomain::General, xs, es),
            disabled: false,
            published: None,
            refutation: None,
            revision,
            stop: None,
        });

        Rc::new(RefCell::new(Runtime {
            kernel: &kernel::ExactKernel,
            arena,
            raw: BTreeMap::new(),
            oracle: Box::new(move |w| w.len() % period == 0),
            limits,
            stats: Stats::default(),
            start: Instant::now(),
            civil: SystemTime::now(),
            slots,
            zero: true,
            positives: vec![],
            active_branch: None,
        }))
    }

    #[test]
    fn previously_published_worker_refits_above_phase_ceiling_up_to_representation_cap() {
        for period in [2, 7, 32, 62] {
            let rt = periodic_runtime(period, 1);
            let mut task = Box::pin(recovery_worker(
                rt.clone(),
                0,
                1,
                inference::LinearTreeLearner::from_basis(rt.borrow().slots[0].basis.snapshot()),
            ));
            let mut cx = Context::from_waker(Waker::noop());

            for _ in 0..100_000 {
                assert!(task.as_mut().poll(&mut cx).is_pending());

                if rt.borrow().slots[0].published.is_some() {
                    break;
                }
            }

            let r = rt.borrow();

            let h = &r.slots[0]
                .published
                .as_ref()
                .expect("retained basis must reach audited publication")
                .hyp;

            assert_eq!(h.model().rank(), period + 1);
            assert!(r.raw.iter().all(|(w, &v)| h.accepts(w) == v));

            for len in 0..3 * period {
                assert_eq!(h.accepts(&vec![0; len]), len % period == 0);
            }
        }
    }

    #[test]
    fn real_paid_refutation_mailbox_keeps_the_same_task_alive_past_its_phase() {
        let period = 33;
        let rt = periodic_runtime(1, 0);

        rt.borrow_mut().oracle = Box::new(move |w| w.len() % period == 0);

        let mut task = Box::pin(recovery_worker(
            rt.clone(),
            0,
            2,
            inference::LinearTreeLearner::from_basis(rt.borrow().slots[0].basis.snapshot()),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        let mut refuted = false;
        let mut checked_revision = 0;
        let mut completed = false;

        for _ in 0..2_000_000 {
            match task.as_mut().poll(&mut cx) {
                Poll::Pending => (),
                Poll::Ready(result) => panic!("surviving task ended before repair: {result:?}"),
            }

            let publication = rt.borrow().slots[0].published.as_ref().map(|p| Published {
                hyp: Rc::clone(&p.hyp),
                revision: p.revision,
                level: p.level,
            });
            let Some(p) = publication else {
                continue;
            };

            if p.revision == checked_revision {
                continue;
            }

            checked_revision = p.revision;

            if !refuted {
                assert_eq!(p.hyp.model().rank(), 2);
                assert!(!p.hyp.accepts(&vec![0; period]));
                assert!(
                    rt.borrow_mut()
                        .observe(&vec![0; period])
                        .and_then(|observation| observation.finish())
                        .unwrap()
                );

                let r = rt.borrow();

                assert!(r.slots[0].published.is_none());
                assert_eq!(r.slots[0].refutation, Some(vec![0; period]));

                refuted = true;
                continue;
            }

            for len in 0..3 * period {
                rt.borrow_mut()
                    .observe(&vec![0; len])
                    .and_then(|observation| observation.finish())
                    .unwrap();
            }

            if rt.borrow().slots[0].published.is_some() && p.hyp.model().rank() > 32 {
                completed = true;
                assert!(
                    (0..4 * period).all(|len| p.hyp.accepts(&vec![0; len]) == (len % period == 0))
                );
                break;
            }
        }

        assert!(
            refuted && completed,
            "a genuine refuted task must republish above its old rank ceiling"
        );
        assert!(rt.borrow().stats.withdrawals >= 1);
        assert!(rt.borrow().stats.refinements > 30);
    }

    #[test]
    fn never_published_exploration_still_returns_a_checked_rank_clause() {
        let rt = periodic_runtime(7, 0);
        let mut task = Box::pin(recovery_worker(
            rt.clone(),
            0,
            4,
            inference::LinearTreeLearner::from_basis(rt.borrow().slots[0].basis.snapshot()),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        let mut clause = None;

        for _ in 0..10_000 {
            if let Poll::Ready(result) = task.as_mut().poll(&mut cx) {
                clause = Some(result.unwrap());
                break;
            }
        }

        let clause = clause.expect("ordinary worker must retain rank exclusion behavior");

        assert_eq!(clause.order, 8);

        ::kernel::ExactKernel
            .invert(
                gf2::MatrixView::from_packed_slice(clause.order, &clause.basis)
                    .expect("certificate rows fit their witnessed rank"),
            )
            .expect("certificate matrix is nonsingular");
        assert!(clause.order > 4);
        assert_eq!(clause.support, vec![(0, Role::Internal)]);
        assert!(clause.order <= 63);
        assert_eq!(rt.borrow().stats.fits, 0);
        assert!(rt.borrow().slots[0].published.is_none());
    }
}

#[test]
fn solver_snapshot_matches_live_guards_after_new_certificates() {
    let mut arena = Arena::new(1000, 64);
    let mut bank = inference::rank_certificates::Database::new(2, &kernel::ExactKernel);
    let raw = [(vec![0, 1], true), (vec![1], true)].into_iter().collect();

    for seed in [vec![0, 1], vec![1]] {
        bank.add_seed(&mut arena, &seed, &raw, 64).unwrap();

        for rank_limit in 0..=4 {
            for left in Role::ALL {
                for right in Role::ALL {
                    let roles = [left, right];
                    let allowed = !bank.excludes(&roles, rank_limit, TermDomain::General);
                    let problem = crate::RoleProblem {
                        alphabet_size: 2,
                        rank_limit,
                        excluded: &[],
                        bounds: bank.role_bounds(),
                    };

                    assert_eq!(problem.allows(&roles), allowed);
                }
            }
        }
    }
}
