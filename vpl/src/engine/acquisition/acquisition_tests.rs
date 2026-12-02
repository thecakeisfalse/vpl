use super::*;
use std::collections::{BTreeMap, BTreeSet};
fn base() -> usize {
    SharedMemoryLedger::new(8 * 1024 * 1024)
        .unwrap()
        .stats()
        .used
}
fn scope(n: usize, w: usize) -> Scope {
    Scope {
        run: 19,
        alphabet: n,
        word_cap: w,
    }
}
fn tick(a: &mut Acquisition, m: &mut SharedMemoryLedger, v: Option<PositiveView<'_>>) -> Poll {
    let mut f = Fuel::new(1);
    let p = a.poll(&mut f, m, v, |_| Ok(())).unwrap();
    assert!(f.used() <= 1);
    p
}
fn ingest(a: &mut Acquisition, m: &mut SharedMemoryLedger, seq: u64, w: &[usize]) -> Disposition {
    let meta = PositiveMeta {
        seq,
        actual_mq: seq * 3,
        word_id: seq + 100,
        lease_id: seq + 200,
        len: w.len(),
    };
    a.notify_positive(meta, m).unwrap();
    let mut result = None;
    for _ in 0..100_000 {
        let mut f = Fuel::new(1);
        let p = a
            .poll(&mut f, m, Some(PositiveView { meta, word: w }), |e| {
                if let Event::InputDone { disposition, .. } = e {
                    result = Some(disposition);
                }
                Ok(())
            })
            .unwrap();
        if p == Poll::InputDone(seq) {
            return result.unwrap();
        }
    }
    panic!("ingestion did not finish")
}
fn shutdown(a: &mut Acquisition, m: &mut SharedMemoryLedger) {
    a.notify_shutdown(m).unwrap();
    for _ in 0..1000 {
        if tick(a, m, None) == Poll::Retired {
            assert_eq!(m.stats().used, base());
            return;
        }
    }
    panic!("retirement stalled")
}
fn next(a: &mut Acquisition, m: &mut SharedMemoryLedger) -> Option<(PositionToken, Vec<usize>)> {
    for _ in 0..10000 {
        match tick(a, m, None) {
            Poll::Proposal(t) | Poll::NeedLabel(t) => {
                return Some((t, a.current(t, m).unwrap().word.to_vec()));
            }
            Poll::FamilyDone => return None,
            p => assert_ne!(p, Poll::Cancelled),
        }
    }
    panic!("source stalled")
}
fn commit(a: &mut Acquisition, m: &mut SharedMemoryLedger, t: PositionToken) {
    a.notify_commit(
        AuditReceipt {
            token: t,
            audit_id: t.serial,
        },
        m,
    )
    .unwrap();
    let mut seen = false;
    for _ in 0..1000 {
        match tick(a, m, None) {
            Poll::CommitDone(x) => {
                assert_eq!(x, t);
                seen = true;
            }
            Poll::Boundary => {
                assert!(seen);
                a.notify_boundary_complete(m).unwrap();
                tick(a, m, None);
                return;
            }
            _ => {}
        }
    }
    panic!("commit stalled")
}
fn all_words(n: usize, max: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    let mut level = vec![vec![]];
    for _ in 0..max {
        let mut next = vec![];
        for w in level {
            for s in 0..n {
                let mut v = w.clone();
                v.push(s);
                next.push(v);
            }
        }
        out.extend(next.clone());
        level = next;
    }
    out
}
// Independent reference enumerates ALL functions on the alphabet, then bounds
// the changed input symbols actually present. It does not use source tuples.
fn reference(n: usize, w: &[usize]) -> BTreeSet<Vec<usize>> {
    fn maps(n: usize, w: &[usize], f: &mut Vec<usize>, out: &mut BTreeSet<Vec<usize>>) {
        if f.len() == n {
            let used: BTreeSet<_> = w.iter().copied().collect();
            if used.iter().filter(|&&a| f[a] != a).count() <= 2 {
                out.insert(w.iter().map(|&a| f[a]).collect());
            }
            return;
        }
        for a in 0..n {
            f.push(a);
            maps(n, w, f, out);
            f.pop();
        }
    }
    let mut out = BTreeSet::new();
    maps(n, w, &mut vec![], &mut out);
    out
}
#[test]
fn simultaneous_maps_match_independent_functions_including_zero_one_epsilon() {
    for n in 0..=4 {
        for w in all_words(n, if n < 4 { 3 } else { 2 }) {
            let mut m = SharedMemoryLedger::new(8 * 1024 * 1024).unwrap();
            let mut a = Acquisition::new(scope(n, 8), 1, 7, &mut m).unwrap();
            assert_eq!(ingest(&mut a, &mut m, 1, &w), Disposition::Admitted);
            let mut got = BTreeSet::new();
            let mut count = 0;
            while let Some((t, v)) = next(&mut a, &mut m) {
                assert!(got.insert(v));
                count += 1;
                commit(&mut a, &mut m, t);
            }
            assert_eq!(got, reference(n, &w), "n={n},w={w:?}");
            assert_eq!(a.stats(&mut m).unwrap().committed, count);
            shutdown(&mut a, &mut m);
        }
    }
    let expected = reference(3, &[0, 1, 0]);
    assert!(expected.contains(&vec![1, 2, 1]));
    assert!(expected.contains(&vec![2, 2, 2]));
}
fn pattern(w: &[usize]) -> Vec<usize> {
    let mut table = BTreeMap::new();
    let mut next = 0;
    w.iter()
        .map(|x| {
            *table.entry(*x).or_insert_with(|| {
                let v = next;
                next += 1;
                v
            })
        })
        .collect()
}
#[test]
fn chronological_top_k_matches_full_history_and_preserves_earliest_representative() {
    let mut words = all_words(3, 5);
    words.sort_by_key(|w| std::cmp::Reverse(w.len()));
    let mut m = SharedMemoryLedger::new(8 * 1024 * 1024).unwrap();
    let mut a = Acquisition::new(scope(3, 6), 2, 7, &mut m).unwrap();
    let mut earliest: BTreeMap<Vec<usize>, (usize, u64)> = BTreeMap::new();
    for (i, w) in words.iter().enumerate() {
        let seq = i as u64 + 1;
        ingest(&mut a, &mut m, seq, w);
        earliest.entry(pattern(w)).or_insert((w.len(), seq));
        let mut expected: Vec<_> = earliest.values().copied().collect();
        expected.sort();
        expected.truncate(BANK);
        let mut actual: Vec<_> = a
            .bank_ids(&mut m)
            .unwrap()
            .into_iter()
            .flatten()
            .map(|id| {
                let v = a.anchor(id, &mut m).unwrap().unwrap();
                (v.word.len(), id)
            })
            .collect();
        actual.sort();
        assert_eq!(actual, expected);
    }
    assert!(a.stats(&mut m).unwrap().replacements > 0);
    assert!(a.stats(&mut m).unwrap().rejected > 0);
    assert!(a.stats(&mut m).unwrap().duplicates > 0);
    shutdown(&mut a, &mut m);
}
#[test]
fn commit_is_two_phase_sink_failure_and_late_error_keep_same_position() {
    let mut m = SharedMemoryLedger::new(100_000).unwrap();
    let mut a = Acquisition::new(scope(3, 12), 3, 7, &mut m).unwrap();
    ingest(&mut a, &mut m, 1, &[0, 1, 0, 2]);
    let (t, w) = next(&mut a, &mut m).unwrap();
    let before = a.anchors[a.pending.unwrap().slot].frontier();
    for _ in 0..4 {
        let mut f = Fuel::new(0);
        assert_eq!(
            a.poll(&mut f, &mut m, None, |_| panic!("zero fuel sink"))
                .unwrap(),
            Poll::NeedLabel(t)
        );
        assert_eq!(f.used(), 0);
    }
    // An oracle Err has no API acknowledgement: the pending position remains.
    assert_eq!(
        a.notify_positive(
            PositiveMeta {
                seq: 2,
                actual_mq: 6,
                word_id: 0,
                lease_id: 0,
                len: 0
            },
            &mut m
        ),
        Err(Error::Busy)
    );
    assert_eq!(a.current(t, &mut m).unwrap().word, w);
    let ack = AuditReceipt {
        token: t,
        audit_id: 99,
    };
    a.notify_commit(ack, &mut m).unwrap();
    a.notify_commit(ack, &mut m).unwrap();
    while a.pc != Pc::CommitEvent {
        tick(&mut a, &mut m, None);
    }
    let mut f = Fuel::new(1);
    assert_eq!(
        a.poll(&mut f, &mut m, None, |_| Err(Error::Sink)),
        Err(Error::Sink)
    );
    assert_eq!(a.current(t, &mut m).unwrap().word, w);
    assert_eq!(
        a.anchors[a.pending.unwrap().slot].committed,
        before.committed
    );
    assert_eq!(tick(&mut a, &mut m, None), Poll::CommitDone(t));
    assert_eq!(a.stats(&mut m).unwrap().committed, 1);
    assert_eq!(
        a.notify_positive(
            PositiveMeta {
                seq: 2,
                actual_mq: 6,
                word_id: 0,
                lease_id: 0,
                len: 0
            },
            &mut m
        ),
        Err(Error::Busy)
    );
    assert_eq!(tick(&mut a, &mut m, None), Poll::Boundary);
    // Positive notification is paid and processed before releasing generation.
    assert_eq!(ingest(&mut a, &mut m, 2, &[2, 2]), Disposition::Admitted);
    assert_eq!(a.status(&mut m).unwrap(), Poll::Boundary);
    a.notify_boundary_complete(&mut m).unwrap();
    tick(&mut a, &mut m, None);
    let (t2, _) = next(&mut a, &mut m).unwrap();
    assert_ne!(t, t2);
    a.notify_cancel(t2, &mut m).unwrap();
    for _ in 0..10 {
        if tick(&mut a, &mut m, None) == Poll::Boundary {
            break;
        }
    }
    assert_eq!(a.stats(&mut m).unwrap().committed, 1);
    shutdown(&mut a, &mut m);
}
#[test]
fn partial_copy_cancellation_storage_refusal_and_normal_retirement_are_funded() {
    let mut m = SharedMemoryLedger::new(100_000).unwrap();
    let mut a = Acquisition::new(scope(70, 100), 5, 7, &mut m).unwrap();
    assert_eq!(
        ingest(&mut a, &mut m, 1, &[69, 0, 69, 1]),
        Disposition::Admitted
    );
    while a.pc != Pc::WordCopy {
        tick(&mut a, &mut m, None);
    }
    tick(&mut a, &mut m, None);
    let t = a.pending.unwrap().token;
    assert_eq!(a.word.len(), 1);
    let frozen = (a.pc, a.word.len(), a.pending.unwrap().offset);
    let mut zero = Fuel::new(0);
    a.poll(&mut zero, &mut m, None, |_| Ok(())).unwrap();
    assert_eq!(frozen, (a.pc, a.word.len(), a.pending.unwrap().offset));
    a.notify_cancel(t, &mut m).unwrap();
    while tick(&mut a, &mut m, None) != Poll::Boundary {}
    assert_eq!(a.stats(&mut m).unwrap().committed, 0);
    shutdown(&mut a, &mut m);
    let mut m = SharedMemoryLedger::new(base() + size_of::<Acquisition>() + 8).unwrap();
    let mut a = Acquisition::new(scope(2, 100), 6, 7, &mut m).unwrap();
    let meta = PositiveMeta {
        seq: 1,
        actual_mq: 1,
        word_id: 1,
        lease_id: 1,
        len: 20,
    };
    a.notify_positive(meta, &mut m).unwrap();
    let mut failed = false;
    let mut exported = false;
    for _ in 0..1000 {
        let mut f = Fuel::new(1);
        let p = a
            .poll(
                &mut f,
                &mut m,
                Some(PositiveView {
                    meta,
                    word: &[0; 20],
                }),
                |e| {
                    if let Event::InputCancelled { .. } = e {
                        exported = true;
                    }
                    Ok(())
                },
            )
            .unwrap();
        failed |= p == Poll::LocalStorageStop;
        if p == Poll::Retired {
            break;
        }
    }
    assert!(failed && exported);
    assert_eq!(m.stats().used, base());
    assert!(m.stats().refusals > 0);
}
#[test]
fn oversize_and_chronology_are_explicit_without_scanning_payload() {
    let mut m = SharedMemoryLedger::new(100_000).unwrap();
    let mut a = Acquisition::new(scope(0, 0), 9, 7, &mut m).unwrap();
    assert_eq!(
        ingest(&mut a, &mut m, 1, &[usize::MAX]),
        Disposition::LengthTruncated
    );
    assert_eq!(a.stats(&mut m).unwrap().copies, 0);
    assert_eq!(
        a.notify_positive(
            PositiveMeta {
                seq: 1,
                actual_mq: 999,
                word_id: 0,
                lease_id: 0,
                len: 0
            },
            &mut m
        ),
        Err(Error::Input)
    );
    shutdown(&mut a, &mut m);
}
