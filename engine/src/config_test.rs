use super::*;
use crate::ConditionalPolicy;
use crate::{fixtures::tiny_config, learn_indices};

#[test]
fn recovery_defaults_and_derived_caps() {
    let config = LearningConfig::default();
    let limits = config.limits(2).unwrap();

    assert_eq!(
        (limits.mq, limits.symbols, limits.workers),
        (100_000, 102_400_000, 18)
    );
    assert_eq!(config.limits(64).unwrap().workers, 1458);
    assert_eq!(
        (limits.rank, limits.live_workers, limits.conditional),
        (63, 9, ConditionalPolicy::WellMatchedHypotheses)
    );
    assert!(!limits.transplant && !limits.hybrid && !limits.adaptive_acq);
}

#[test]
fn invalid_config_never_calls_oracle() {
    let mut calls = 0;

    let config = LearningConfig {
        rank: 64,
        ..tiny_config()
    };

    assert!(matches!(
        learn_indices(
            2,
            |_| {
                calls += 1;
                false
            },
            &[],
            &config
        ),
        Err(Error::InvalidLearningConfig { field: "rank", .. })
    ));
    assert_eq!(calls, 0);

    let overflow = LearningConfig {
        mq: usize::MAX,
        word: 2,
        ..tiny_config()
    };

    assert!(overflow.validate(2).is_err());
}
