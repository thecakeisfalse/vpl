use super::*;
use crate::{RunError, StopReason};

#[test]
fn seed_conflicts_preserve_the_first_paid_label_without_querying() {
    let mut cache = MembershipCache::new(|_| panic!("seed import must not query"), 4, 1);

    assert_eq!(cache.seed(&[0], true), Ok(()));
    assert_eq!(cache.seed(&[0], true), Ok(()));
    assert_eq!(cache.seed(&[0], false), Err(()));
    assert_eq!(cache.cached(&[0]), Some(true));
    assert_eq!(cache.evidence(), &[(vec![0], true)]);
    assert_eq!(cache.queries(), 0);
}

#[test]
fn query_cap_allows_replay_but_word_limit_precedes_cache_lookup() -> Result<(), RunError> {
    let mut physical = Vec::new();
    let mut cache = MembershipCache::new(
        |word: &[usize]| {
            physical.push(word.to_vec());
            Ok(word == [0])
        },
        1,
        1,
    );

    cache.seed(&[0, 0], true).map_err(|_| RunError::Invariant {
        operation: "seed conflict",
    })?;

    assert_eq!(cache.ask(vec![0])?, Some(true));
    assert_eq!(cache.ask(vec![0])?, Some(true));
    assert_eq!(cache.ask(vec![1])?, None);
    assert_eq!(cache.ask(vec![0, 0])?, None);
    assert_eq!(cache.queries(), 1);
    assert_eq!(cache.evidence(), &[(vec![0, 0], true), (vec![0], true)]);
    drop(cache);
    assert_eq!(physical, [vec![0]]);
    Ok(())
}

#[test]
fn callback_error_is_charged_once_and_never_fabricates_an_observation() {
    let mut cache = MembershipCache::new(|_| Err(RunError::Stopped(StopReason::Deadline)), 4, 1);

    assert!(matches!(
        cache.ask(vec![0]),
        Err(RunError::Stopped(StopReason::Deadline))
    ));
    assert_eq!(cache.queries(), 1);
    assert_eq!(cache.cached(&[0]), None);
    assert!(cache.evidence().is_empty());
    assert_eq!(cache.ask(vec![0]).unwrap(), None);
}
