use super::*;
use crate::error::{Error, Failure};

#[test]
fn seed_conflicts_preserve_the_first_paid_label_without_querying() {
    let mut cache = MembershipCache::new(|_| panic!("seed import must not query"), 4, 1);

    assert_eq!(cache.seed(&[0], true), Ok(()));
    assert_eq!(cache.seed(&[0], true), Ok(()));
    assert_eq!(cache.seed(&[0], false), Err(()));
    assert_eq!(cache.cached(&[0]), Some(true));
    assert_eq!(&cache.evidence, &[(vec![0], true)]);
    assert_eq!(cache.queries(), 0);
}

#[test]
fn query_cap_allows_replay_but_word_limit_precedes_cache_lookup() -> Result<(), Error> {
    let mut physical = Vec::new();
    let mut cache = MembershipCache::new(
        |word: &[usize]| {
            physical.push(word.to_vec());
            Ok(word == [0])
        },
        1,
        1,
    );

    cache.seed(&[0, 0], true).map_err(|_| Failure::Invariant {
        operation: "seed conflict",
    })?;

    assert_eq!(cache.ask(vec![0])?, Some(true));
    assert_eq!(cache.ask(vec![0])?, Some(true));
    assert_eq!(cache.ask(vec![1])?, None);
    assert_eq!(cache.ask(vec![0, 0])?, None);
    assert_eq!(cache.queries(), 1);
    assert_eq!(&cache.evidence, &[(vec![0, 0], true), (vec![0], true)]);
    drop(cache);
    assert_eq!(physical, [vec![0]]);
    Ok(())
}

#[test]
fn callback_error_is_charged_once_and_never_fabricates_an_observation() {
    let mut cache = MembershipCache::new(
        |_| Err(Error::callback(std::io::Error::other("deadline"))),
        4,
        1,
    );

    assert_eq!(cache.ask(vec![0]).unwrap_err().to_string(), "deadline");
    assert_eq!(cache.queries(), 1);
    assert_eq!(cache.cached(&[0]), None);
    assert!(&cache.evidence.is_empty());
    assert_eq!(cache.ask(vec![0]).unwrap(), None);
}

#[test]
fn incremental_admission_and_shortest_discrepancy_use_the_paid_journal() {
    let mut cache = MembershipCache::new(|word: &[usize]| Ok(word.len().is_multiple_of(2)), 8, 8);

    cache.seed(&[0, 0, 0], true).unwrap();
    cache.seed(&[1, 1], true).unwrap();
    cache.seed(&[0, 1], false).unwrap();

    assert_eq!(
        cache.shortest_discrepancy(|_| false),
        Some((vec![1, 1], true))
    );
    assert_eq!(cache.positives(), vec![vec![0, 0, 0], vec![1, 1]]);

    let checkpoint = cache.checkpoint();

    cache.ask(vec![0]).unwrap();

    assert!(cache.agrees_since(checkpoint, |_| false));
    assert!(!cache.agrees_since(0, |_| false));
    assert_eq!(cache.evidence.last(), Some(&(vec![0], false)));
}
