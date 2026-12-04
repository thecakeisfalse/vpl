use crate::config::Limits;
use crate::{StopReason, Termination};
use std::{cell::RefCell, rc::Rc, time::Duration};

fn limits(mq: usize) -> Limits {
    Limits {
        mq,
        polls: 200_000,
        word: 32,
        height: 256,
        workers: 9,
        live_workers: 4,
        wall: Duration::from_secs(20),
        ..Default::default()
    }
}

#[test]
fn seed_mode_negative_seed_is_not_trusted() {
    let r = crate::fixtures::learn_recovery(1, |_| false, limits(8), false, &[vec![0]]);
    assert_eq!(
        r.report
            .seeds
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("seed_rejected")
    );
    assert_eq!(r.report.seeds.failure_index, Some(0));
    assert_eq!(r.report.stats.mq, 2);
    assert_eq!(r.report.raw.get(&vec![0]), Some(&false));
    assert!(r.hyp.is_none());
}

#[test]
fn seed_mode_invalid_symbol_has_no_oracle_calls() {
    let r = crate::fixtures::learn_recovery(
        1,
        |_| panic!("unexpected MQ"),
        limits(8),
        false,
        &[vec![1]],
    );

    assert_eq!(
        r.report
            .seeds
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("seed_symbol_out_of_alphabet")
    );
    assert_eq!(r.report.stats.mq, 0);
    assert!(r.hyp.is_none());
}

#[test]
fn seed_mode_long_seed_has_no_oracle_calls() {
    let r = crate::fixtures::learn_recovery(
        1,
        |_| panic!("unexpected MQ"),
        limits(8),
        false,
        &[vec![0; 33]],
    );

    assert_eq!(
        r.report
            .seeds
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("seed_word_limit")
    );
    assert_eq!(r.report.stats.mq, 0);
}

#[test]
fn seed_mode_validation_uses_global_mq_cap() {
    let r = crate::fixtures::learn_recovery(
        2,
        |w| !w.is_empty(),
        limits(2),
        false,
        &[vec![0], vec![1]],
    );

    assert_eq!(
        r.report
            .seeds
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("mq_limit")
    );
    assert_eq!(r.report.seeds.failure_index, Some(1));
    assert_eq!(r.report.stats.mq, 2);
    assert_eq!(r.report.seeds.positive_seed_words, 1);
    assert!(!r.report.raw.contains_key(&vec![1]));
    assert!(r.hyp.is_none());
}

#[test]
fn seed_mode_duplicates_share_real_cache() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let seen = calls.clone();

    let r = crate::fixtures::learn_recovery(
        1,
        move |w| {
            seen.borrow_mut().push(w.to_vec());
            !w.is_empty()
        },
        limits(2),
        false,
        &[vec![0], vec![0]],
    );

    assert_eq!(*calls.borrow(), vec![vec![], vec![0]]);
    assert_eq!(r.report.seeds.fresh_seed_mq, 1);
    assert_eq!(r.report.seeds.cached_seed_labels, 1);
    assert_eq!(r.report.seeds.label_checked_words, 2);
    assert_eq!(r.report.seeds.bootstrap_mq, 2);
    assert!(r.report.seeds.failure.is_none());
}

#[test]
fn seed_mode_epsilon_seed_for_empty_alphabet() {
    let r = crate::fixtures::learn_recovery(
        0,
        |w| {
            assert!(w.is_empty());
            true
        },
        limits(4),
        false,
        &[vec![]],
    );

    assert_eq!(r.report.seeds.bootstrap_mq, 1);
    assert_eq!(r.report.seeds.cached_seed_labels, 1);
    assert!(r.hyp.unwrap().accepts(&[]));
}

#[test]
fn seed_mode_empty_list_queries_epsilon_and_uses_cold_bootstrap() {
    let queries = Rc::new(RefCell::new(Vec::new()));
    let seen = queries.clone();

    let result = crate::fixtures::learn_recovery(
        0,
        move |word| {
            seen.borrow_mut().push(word.to_vec());
            true
        },
        limits(4),
        false,
        &[],
    );

    assert!(result.report.seeds.empty_list_fallback);
    assert_eq!(*queries.borrow(), vec![Vec::<usize>::new()]);
    assert_eq!(result.report.stats.mq, 1);
    assert!(matches!(
        result.report.stop,
        Termination::Stopped(StopReason::FiniteEmptyAlphabet)
    ));
    assert!(result.hyp.unwrap().accepts(&[]));
}

#[test]
fn seed_mode_preflight_respects_poll_budget() {
    let mut l = limits(8);
    l.polls = 0;
    let r = crate::fixtures::learn_recovery(1, |_| panic!("unexpected MQ"), l, false, &[vec![0]]);
    assert_eq!(
        r.report
            .seeds
            .failure
            .as_ref()
            .map(ToString::to_string)
            .as_deref(),
        Some("poll_limit")
    );
    assert_eq!(r.report.stats.mq, 0);
    assert!(r.hyp.is_none());
}

#[test]
fn seed_mode_real_fit_keeps_all_verified_words() {
    let seeds = vec![vec![0], vec![1], vec![0, 1]];
    let mut l = limits(256);

    l.adaptive_acq = true;

    let r = crate::fixtures::learn_recovery(2, |w| !w.is_empty(), l, false, &seeds);

    assert!(r.report.seeds.failure.is_none());
    assert_eq!(r.report.seeds.positive_seed_words, 3);

    let h = r.hyp.expect("small regular fixture must produce a model");

    for word in seeds {
        assert!(h.accepts(&word));
    }

    assert!(!h.accepts(&[]));

    for (word, label) in r.report.raw {
        assert_eq!(h.accepts(&word), label);
    }
}
