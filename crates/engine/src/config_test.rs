use super::*;
use crate::ConditionalPolicy;
use crate::Result as EngineResult;
use crate::fixtures::tiny_config;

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
    assert!(!limits.transplant && !limits.adaptive_acq);
}

#[test]
fn invalid_config_never_calls_oracle() {
    let mut calls = 0;

    let config = LearningConfig {
        rank: 64,
        ..tiny_config()
    };

    assert!(matches!(
        crate::fixtures::learner().learn_indices(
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

#[test]
fn large_alphabets_use_the_existing_worker_budget_without_a_symbol_cap() -> EngineResult<()> {
    let config = LearningConfig::default();

    for alphabet in [65, 96, 1_000_000] {
        assert_eq!(config.limits(alphabet)?.workers, 1458);
    }

    assert!(matches!(
        config.validate(usize::MAX),
        Err(Error::InvalidLearningConfig {
            field: "alphabet_size",
            ..
        })
    ));
    Ok(())
}
