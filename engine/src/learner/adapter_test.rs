use super::*;
use crate::StopReason;
use crate::{
    algebra::Hyp,
    learner::session::{Published, Slot},
    tree::{Op, signature},
};
use crate::{
    learner::{Limits, Stats, session::Runtime},
    tree::Arena,
};
use kernel::Role;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    rc::Rc,
    time::{Duration, SystemTime},
};

static SYNTHETIC_RAW: AtomicUsize = AtomicUsize::new(0);

fn runtime(f: impl FnMut(&[usize]) -> bool + 'static) -> Shared<'static> {
    let mut f = f;

    let limits = Limits {
        mq: 128,
        symbols: 1_000_000,
        word: 1024,
        wall: Duration::from_secs(60),
        adaptive_acq: true,
        ..Default::default()
    };

    Rc::new(RefCell::new(Runtime {
        kernel: std::rc::Rc::new(::kernel::ExactKernel),
        arena: Arena::new(10000, 1024),
        raw: BTreeMap::new(),
        oracle: Box::new(move |w| {
            SYNTHETIC_RAW.fetch_add(1, Ordering::Relaxed);
            f(w)
        }),
        limits,
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: vec![],
        zero: true,
        positives: vec![],
        active_branch: None,
    }))
}

fn one(s: &mut AdaptiveSource, r: &Shared<'_>) -> Result<()> {
    let mut f = Fuel::new(1);
    s.step(r, &mut f)?;
    assert!(f.used() <= 1);
    Ok(())
}

fn base() -> usize {
    SharedMemoryLedger::new(acq_memory::BYTE_CAP)
        .unwrap()
        .stats()
        .used
}

fn full_cleanup(s: &mut AdaptiveSource, r: &Shared<'_>) {
    s.request_stop("fixture_stop").unwrap();

    let calls = r.borrow().stats.mq;

    for _ in 0..20000 {
        if s.actor_retired {
            break;
        }

        s.continue_cleanup(&r.borrow().positives, &mut Fuel::new(1))
            .unwrap();
    }

    assert!(s.actor_retired);
    assert_eq!(r.borrow().stats.mq, calls);

    for _ in 0..3 {
        s.retire_report(&mut Fuel::new(1)).unwrap();
    }

    assert_eq!(s.pc, Pc::Retired);
    assert_eq!(s.ledger.stats().used, base() + s.caller_bytes);
}

fn universal(n: usize) -> Hyp {
    let roles = vec![Role::Internal; n];
    let mut dims = vec![0; 2 * (n + 1)];

    dims[0] = 1;
    dims[1] = 1;
    Hyp {
        kernel: std::rc::Rc::new(::kernel::ExactKernel),
        n: 2,
        dims,
        roles: roles.clone(),
        rows: signature(&roles)
            .into_iter()
            .map(|op| (op, vec![1]))
            .collect(),
        final_: 1,
    }
}

fn parity_ones() -> Hyp {
    let roles = vec![Role::Internal; 2];
    let mut dims = vec![0; 6];

    dims[0] = 2;
    dims[1] = 2;

    // Synthetic parity model: accepts zero-only words, rejects odd one-only words.
    let mut rows = BTreeMap::new();

    for op in signature(&roles) {
        let table = match op.input_sorts().len() {
            0 => vec![1],
            1 => match op {
                Op::I(0, 1) => vec![2, 1],
                _ => vec![1, 2],
            },
            2 => vec![1, 2, 2, 1],
            _ => unreachable!(),
        };

        rows.insert(op, table);
    }

    Hyp {
        kernel: std::rc::Rc::new(::kernel::ExactKernel),
        n: 4,
        dims,
        roles,
        rows,
        final_: 1,
    }
}

fn publish(r: &Shared<'_>, h: Hyp) {
    assert!(r.borrow_mut().publication_audit(&h).unwrap().is_none());

    r.borrow_mut().slots.push(Slot {
        branch: 0,
        wm: false,
        disabled: false,
        theta: h.roles.clone(),
        xs: vec![],
        es: vec![],
        published: Some(Published {
            hyp: Rc::new(h),
            revision: 1,
            level: 0,
        }),
        mail: None,
        revision: 1,
        stop: None,
    });
}

#[test]
fn cached_identity_true_commits_before_fresh_false_withdrawal_and_mail() {
    let r = runtime(|w| w == [0]);

    assert!(r.borrow_mut().raw(&[0]).unwrap());

    publish(&r, universal(2));

    let mut s = AdaptiveSource::new(2, &r).unwrap();

    for _ in 0..1000 {
        one(&mut s, &r).unwrap();

        if s.stats.commit_events == 1 {
            break;
        }
    }

    assert_eq!(
        (s.stats.raw_calls, s.stats.cache_successes, s.stats.fresh_mq),
        (1, 1, 0)
    );
    assert_eq!(r.borrow().stats.mq, 1);
    assert!(r.borrow().slots[0].published.is_some());

    for _ in 0..1000 {
        one(&mut s, &r).unwrap();

        if s.stats.commit_events == 2 {
            break;
        }
    }

    assert_eq!(
        (s.stats.raw_calls, s.stats.fresh_mq, s.stats.withdrawals),
        (2, 1, 1)
    );
    assert_eq!(r.borrow().raw.get(&vec![1]), Some(&false));
    assert!(r.borrow().slots[0].published.is_none());
    assert_eq!(r.borrow().slots[0].mail, Some((1, vec![1])));
    assert_eq!(s.snapshot().unwrap().actor.committed, 2);
    assert_eq!(s.snapshot().unwrap().transaction.completed, 2);
    assert!(s.unresolved.is_none());

    full_cleanup(&mut s, &r);
}

#[test]
fn affected_accounting_quantum_is_128_and_one_fresh_query_while_total_budget_is_shared() {
    let r = runtime(|w| w == [0, 0]);

    r.borrow_mut().raw(&[0, 0]).unwrap();
    r.borrow_mut().limits.mq = 8;

    let mut s = AdaptiveSource::new(3, &r).unwrap();

    for _ in 0..30 {
        let before = s.stats.fresh_mq;
        let used = s.stats.used;

        s.round(&r).unwrap();

        assert!(s.stats.fresh_mq - before <= 1);
        assert!(s.stats.used - used <= 128);

        if s.actor_retired {
            break;
        }
    }

    assert_eq!(s.allowance, 1);
    assert_eq!(s.stats.fresh_mq, 1);
    assert_eq!(s.terminal, Some("source_fresh_allowance"));
    assert_eq!(r.borrow().stats.mq, 2);
    assert_eq!(s.stats.granted, s.stats.used + s.stats.unused);

    // A local source stop does not stop the original raw/core fallback service.
    assert!(!r.borrow_mut().raw(&[2]).unwrap());
    assert_eq!(r.borrow().stats.mq, 3);

    full_cleanup(&mut s, &r);
    assert!(s.stats.cleanup_granted >= s.stats.cleanup_used);
    assert_eq!(
        s.stats.cleanup_granted,
        s.stats.cleanup_used + s.stats.cleanup_unused
    );
}

#[test]
fn affected_accounting_late_true_preserves_uncommitted_word_label_and_cost_without_retry() {
    let r = runtime(|w| {
        if w.iter().all(|&x| x == 1) && !w.is_empty() {
            std::thread::sleep(Duration::from_millis(8));
            true
        } else {
            w.iter().all(|&x| x == 0)
        }
    });

    let anchor = vec![0; 301];

    r.borrow_mut().raw(&anchor).unwrap();

    let h = parity_ones();

    assert!(!h.accepts(&[1; 301]));

    publish(&r, h);

    let mut s = AdaptiveSource::new(2, &r).unwrap();

    // Identity is already True; it must be committed before testing an unseen word.
    for _ in 0..10000 {
        one(&mut s, &r).unwrap();

        if s.pc == Pc::Raw && s.stats.cache_successes == 1 {
            break;
        }
    }

    assert_eq!(s.stats.commit_events, 1);
    assert_eq!(
        s.actor
            .current_word(s.token.unwrap(), &mut s.ledger)
            .unwrap(),
        &[1; 301]
    );
    {
        let mut rt = r.borrow_mut();
        rt.start = Instant::now();
        rt.civil = SystemTime::now();
        rt.limits.wall = Duration::from_millis(2);
    }

    assert!(matches!(
        one(&mut s, &r),
        Err(RunError::Stopped(StopReason::Deadline))
    ));
    assert_eq!(r.borrow().stats.mq, 2);
    assert_eq!(r.borrow().raw.get(&vec![1; 301]), Some(&true));
    assert_eq!(r.borrow().positives.len(), 2);
    assert!(r.borrow().slots[0].published.is_none());
    assert_eq!(r.borrow().slots[0].mail, Some((1, vec![1; 301])));
    assert_eq!(s.tx_phase().unwrap(), tx::Phase::Unresolved);
    assert_eq!(s.stats.commit_events, 1);
    assert_eq!(s.stats.fresh_mq, 1);
    assert_eq!(s.stored_late_label, Some(true));

    s.cleanup_quantum(&r.borrow().positives).unwrap();
    assert!(!s.actor_retired);
    assert!(s.export_at < 301);

    s.reserve_caller(256 * 1024).unwrap();

    let partial = s.json().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&partial).unwrap();

    assert_eq!(parsed["stored_late_label"], true);
    assert_eq!(parsed["cleanup_debt"], true);
    eprintln!("ADAPTER_JSON\t{partial}");
    drop(partial);
    full_cleanup(&mut s, &r);

    assert_eq!(s.unresolved.unwrap().stored_label, Some(true));
    assert_eq!(s.snapshot().unwrap().transaction.completed, 1);

    // Evidence was serialized before report storage was retired; now null is typed.
    let final_json = s.json().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&final_json).unwrap();

    assert_eq!(parsed["report_retired"], true);
    assert!(parsed["unresolved_word"].is_null());
    eprintln!("ADAPTER_JSON\t{final_json}");
    drop(final_json);
    s.release_caller(256 * 1024, &mut Fuel::new(1)).unwrap();

    assert_eq!(s.ledger.stats().used, base());
    assert_eq!(r.borrow().stats.mq, 2);
}

#[test]
fn affected_accounting_successful_true_is_committed_before_chronological_ingress() {
    let r = runtime(|w| w.len() == 1);

    r.borrow_mut().raw(&[0]).unwrap();
    publish(&r, parity_ones());

    let mut s = AdaptiveSource::new(2, &r).unwrap();

    for _ in 0..1000 {
        one(&mut s, &r).unwrap();

        if s.stats.fresh_mq == 1 {
            break;
        }
    }

    assert_eq!(r.borrow().raw.get(&vec![1]), Some(&true));
    assert!(r.borrow().slots[0].published.is_none());
    assert_eq!(r.borrow().slots[0].mail, Some((1, vec![1])));
    assert_eq!(s.pc, Pc::QueueAck);
    assert_eq!(s.observed, 1);
    assert_eq!(s.stats.commit_events, 1);
    assert!(s.input.is_none());

    for _ in 0..1000 {
        one(&mut s, &r).unwrap();

        if s.observed == 2 {
            break;
        }
    }

    assert_eq!(s.stats.commit_events, 2);
    assert_eq!(s.observed, 2);
    assert_eq!(s.stats.fresh_true, 1);
    assert_eq!(s.stats.cache_successes, 1);

    assert_eq!(s.actor.stats(&mut s.ledger).unwrap().admitted, 1);

    full_cleanup(&mut s, &r);

    let snap = s.snapshot().unwrap();

    assert_eq!(snap.actor.committed, 2);
    assert_eq!(snap.transaction.completed, 2);
    assert_eq!(snap.transaction.faults, 0);
    eprintln!(
        "SYNTHETIC_RAW_TOTAL\t{}",
        SYNTHETIC_RAW.load(Ordering::Relaxed)
    );
}

#[test]
fn stop_at_each_caller_edge_preserves_receipts_and_finishes_without_queries() {
    let mut seen = BTreeSet::new();
    let mut queued_input_seen = false;

    for cut in 0..240 {
        let r = runtime(|w| w == [0, 0, 0] || w == [0, 1]);

        r.borrow_mut().raw(&[0, 0, 0]).unwrap();
        r.borrow_mut().raw(&[0, 1]).unwrap();

        let mut s = AdaptiveSource::new(2, &r).unwrap();

        for _ in 0..cut {
            one(&mut s, &r).unwrap();
        }

        seen.insert(format!("{:?}", s.pc));
        queued_input_seen |= s.pc == Pc::Ingest && s.input_queued;

        let frozen = (s.pc, s.observed, s.token, s.evidence.len());
        let mut zero = Fuel::new(0);

        s.step(&r, &mut zero).unwrap();

        assert_eq!(frozen, (s.pc, s.observed, s.token, s.evidence.len()));

        let calls = r.borrow().stats.mq;

        full_cleanup(&mut s, &r);
        assert_eq!(r.borrow().stats.mq, calls);

        let snapshot = s.snapshot().unwrap();

        assert_eq!(
            snapshot.actor.committed,
            snapshot.transaction.completed as u128
        );
        assert!(!snapshot.cleanup_debt);
    }

    assert!(queued_input_seen);

    for p in [
        "Allocate",
        "Ingest",
        "ReleaseInput",
        "Generate",
        "Raw",
        "QueueAck",
        "Finalize",
        "Boundary",
        "BoundaryAck",
    ] {
        assert!(seen.contains(p), "missing boundary {p}");
    }
}

#[test]
fn source_storage_refusal_and_caller_output_lease_preserve_core_service() {
    let r = runtime(|w| w == [0]);

    r.borrow_mut().raw(&[0]).unwrap();

    let cap = base() + size_of::<AdaptiveSource>() + size_of::<a::Acquisition>() + 8;
    let mut s = AdaptiveSource::with_cap(2, &r, cap).unwrap();

    for _ in 0..10 {
        s.round(&r).unwrap();

        if s.actor_retired {
            break;
        }
    }

    assert_eq!(s.terminal, Some("export_storage"));
    assert_eq!(s.stats.raw_calls, 0);
    assert!(s.ledger.stats().refusals > 0);
    assert!(!r.borrow_mut().raw(&[1]).unwrap());

    full_cleanup(&mut s, &r);

    let mut s = AdaptiveSource::new(2, &r).unwrap();

    assert!(matches!(s.json(), Err(RunError::Invariant { .. })));

    s.reserve_caller(256 * 1024).unwrap();

    let parsed: serde_json::Value = serde_json::from_str(&s.json().unwrap()).unwrap();

    assert_eq!(parsed["caller_reserved"], 262144);

    full_cleanup(&mut s, &r);

    let before = s.ledger.stats().used;

    assert!(!s.release_caller(256 * 1024, &mut Fuel::new(0)).unwrap());
    assert_eq!(s.ledger.stats().used, before);

    s.release_caller(256 * 1024, &mut Fuel::new(1)).unwrap();
    assert_eq!(s.ledger.stats().used, base());
}

#[test]
fn guard_and_default_mode_do_not_sneak_extra_queries_or_enable_old_hybrid() {
    assert!(!Limits::default().adaptive_acq);
    assert!(!Limits::default().hybrid);

    let r = runtime(|w| w == [0]);

    r.borrow_mut().raw(&[0]).unwrap();

    let mut s = AdaptiveSource::new(2, &r).unwrap();

    r.borrow_mut().civil = SystemTime::now() + Duration::from_secs(10);

    assert!(matches!(s.round(&r), Err(RunError::ClockGuard { .. })));
    assert_eq!(s.stats.raw_calls, 0);
    assert_eq!(r.borrow().stats.mq, 1);

    full_cleanup(&mut s, &r);
}

#[test]
fn zz_synthetic_query_accounting_receipt() {
    eprintln!(
        "SYNTHETIC_RAW_TOTAL\t{}",
        SYNTHETIC_RAW.load(Ordering::Relaxed)
    );

    assert!(SYNTHETIC_RAW.load(Ordering::Relaxed) > 0);
}
