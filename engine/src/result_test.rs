use super::*;
use crate::{LearningConfig, algebra::Hyp, fixtures::tiny_config, learn_indices};

#[test]
fn optional_acq_retains_explicit_cleanup_and_reports() {
    let config = LearningConfig {
        adaptive_acq: true,
        ..tiny_config()
    };

    let mut calls = 0;

    let mut result = learn_indices(
        2,
        |_| {
            calls += 1;
            false
        },
        &[],
        &config,
    )
    .unwrap();

    assert_eq!(calls, 1);
    assert!(result.acq_cleanup_pending());

    let report = result.finish_acq(4096).expect("explicitly enabled source");

    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let before: serde_json::Value =
        serde_json::from_str(report.before_retirement_json.as_ref().unwrap()).unwrap();
    let after: serde_json::Value =
        serde_json::from_str(report.after_retirement_json.as_ref().unwrap()).unwrap();

    assert_eq!(before["cleanup_debt"], true);
    assert_eq!(after["report_retired"], true);
    assert!(!report.cleanup_pending);
    assert!(!result.acq_cleanup_pending());
    assert_eq!(result.stats().mq, 1);
}

#[test]
fn invalid_model_preserves_paid_ledger_diagnostics_and_acq_debt() {
    let config = LearningConfig {
        adaptive_acq: true,
        ..tiny_config()
    };

    // Exercise both an invalid shape and a well-shaped model that disagrees
    // with an actual paid label. Neither may erase the original outcome.
    for label in [false, true] {
        let mut calls = 0;

        let mut seeded = crate::fixtures::learn_recovery(
            2,
            |_| {
                calls += 1;
                label
            },
            config.limits(2).unwrap(),
            false,
            &[],
        );

        assert_eq!(calls, 1);

        let stop = seeded.outcome.stop.clone();
        let elapsed = seeded.outcome.elapsed_us;
        let mut bad = Hyp::zero(2);

        if !label {
            bad.final_ = 1;
        }

        seeded.outcome.hyp = Some(bad);

        let mut result = LearningResult::from_engine(2, seeded);

        assert!(result.model().is_none());
        assert!(matches!(
            result.model_validation_error(),
            Some(Error::InvalidModel { .. })
        ));
        assert_eq!(result.transcript().get(&Vec::new()), Some(&label));
        assert_eq!(result.stats().mq, 1);
        assert_eq!(result.stop_reason().to_string(), stop.to_string());
        assert_eq!(result.elapsed_micros(), elapsed);
        assert!(result.seed_report().empty_list_fallback);
        assert!(result.acq_cleanup_pending());

        let report = result.finish_acq(4096).unwrap();

        assert!(!report.cleanup_pending, "{:?}", report.errors);
        assert_eq!(result.stats().mq, 1);
    }
}
