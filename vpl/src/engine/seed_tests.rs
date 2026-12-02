use crate::engine::{learner, seed_file};
use std::{cell::RefCell, rc::Rc, time::Duration};
const Z3: &str = "z3";

fn limits(mq: usize) -> learner::Limits {
    learner::Limits {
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
    let r = learner::learn_with_seeds(1, |_| false, limits(8), Z3, false, &[vec![0]]);
    assert_eq!(r.seeds.failure.as_deref(), Some("seed_rejected"));
    assert_eq!(r.seeds.failure_index, Some(0));
    assert_eq!(r.outcome.stats.mq, 2);
    assert_eq!(r.outcome.raw.get(&vec![0]), Some(&false));
    assert!(r.outcome.hyp.is_none());
}

#[test]
fn seed_mode_invalid_symbol_has_no_oracle_calls() {
    let r = learner::learn_with_seeds(
        1,
        |_| panic!("unexpected MQ"),
        limits(8),
        Z3,
        false,
        &[vec![1]],
    );
    assert_eq!(
        r.seeds.failure.as_deref(),
        Some("seed_symbol_out_of_alphabet")
    );
    assert_eq!(r.outcome.stats.mq, 0);
    assert!(r.outcome.hyp.is_none());
}

#[test]
fn seed_mode_long_seed_has_no_oracle_calls() {
    let r = learner::learn_with_seeds(
        1,
        |_| panic!("unexpected MQ"),
        limits(8),
        Z3,
        false,
        &[vec![0; 33]],
    );
    assert_eq!(r.seeds.failure.as_deref(), Some("seed_word_limit"));
    assert_eq!(r.outcome.stats.mq, 0);
}

#[test]
fn seed_mode_validation_uses_global_mq_cap() {
    let r = learner::learn_with_seeds(
        2,
        |w| !w.is_empty(),
        limits(2),
        Z3,
        false,
        &[vec![0], vec![1]],
    );
    assert_eq!(r.seeds.failure.as_deref(), Some("mq_limit"));
    assert_eq!(r.seeds.failure_index, Some(1));
    assert_eq!(r.outcome.stats.mq, 2);
    assert_eq!(r.seeds.positive_seed_words, 1);
    assert!(!r.outcome.raw.contains_key(&vec![1]));
    assert!(r.outcome.hyp.is_none());
}

#[test]
fn seed_mode_duplicates_share_real_cache() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let seen = calls.clone();
    let r = learner::learn_with_seeds(
        1,
        move |w| {
            seen.borrow_mut().push(w.to_vec());
            !w.is_empty()
        },
        limits(2),
        Z3,
        false,
        &[vec![0], vec![0]],
    );
    assert_eq!(*calls.borrow(), vec![vec![], vec![0]]);
    assert_eq!(r.seeds.fresh_seed_mq, 1);
    assert_eq!(r.seeds.cached_seed_labels, 1);
    assert_eq!(r.seeds.label_checked_words, 2);
    assert_eq!(r.seeds.bootstrap_mq, 2);
    assert!(r.seeds.failure.is_none());
}

#[test]
fn seed_mode_epsilon_seed_for_empty_alphabet() {
    let r = learner::learn_with_seeds(
        0,
        |w| {
            assert!(w.is_empty());
            true
        },
        limits(4),
        Z3,
        false,
        &[vec![]],
    );
    assert_eq!(r.seeds.bootstrap_mq, 1);
    assert_eq!(r.seeds.cached_seed_labels, 1);
    assert!(r.outcome.hyp.unwrap().accepts(&[]));
}

#[test]
fn seed_mode_empty_list_uses_unchanged_cold_entry() {
    let direct = learner::learn(0, |_| true, limits(4), Z3, false);
    let seeded = learner::learn_with_seeds(0, |_| true, limits(4), Z3, false, &[]);
    assert!(seeded.seeds.empty_list_fallback);
    assert_eq!(direct.raw, seeded.outcome.raw);
    assert_eq!(direct.stats.mq, seeded.outcome.stats.mq);
    assert_eq!(direct.stop, seeded.outcome.stop);
    assert_eq!(
        direct.hyp.unwrap().json(),
        seeded.outcome.hyp.unwrap().json()
    );
}

#[test]
fn seed_mode_preflight_respects_poll_budget() {
    let mut l = limits(8);
    l.polls = 0;
    let r = learner::learn_with_seeds(1, |_| panic!("unexpected MQ"), l, Z3, false, &[vec![0]]);
    assert_eq!(r.seeds.failure.as_deref(), Some("poll_limit"));
    assert_eq!(r.outcome.stats.mq, 0);
    assert!(r.outcome.hyp.is_none());
}

#[test]
fn seed_mode_real_fit_keeps_all_verified_words() {
    let seeds = vec![vec![0], vec![1], vec![0, 1]];
    let mut l = limits(256);
    l.adaptive_acquisition = true;
    let r = learner::learn_with_seeds(2, |w| !w.is_empty(), l, Z3, false, &seeds);
    assert!(r.seeds.failure.is_none());
    assert_eq!(r.seeds.positive_seed_words, 3);
    let h = r
        .outcome
        .hyp
        .expect("small regular fixture must produce a model");
    for word in seeds {
        assert!(h.accepts(&word));
    }
    assert!(!h.accepts(&[]));
    for (word, label) in r.outcome.raw {
        assert_eq!(h.accepts(&word), label);
    }
}

#[test]
fn seed_mode_json_schema_and_limits() {
    assert_eq!(
        seed_file::parse(b" [[], [0, 1], [2]] \n", 3, 2).unwrap(),
        vec![vec![], vec![0, 1], vec![2]]
    );
    for text in [
        "[true]", "[[1.0]]", "[[-1]]", "[[01]]", "[[1,]]", "[[]]x", "[[1],]", "[[]",
    ] {
        assert!(seed_file::parse(text.as_bytes(), 3, 2).is_err(), "{text}");
    }
    assert!(seed_file::parse(b"[[0,1,2]]", 3, 2).is_err());
    assert!(seed_file::parse(b"[[],[]]", 1, 2).is_err());
}
