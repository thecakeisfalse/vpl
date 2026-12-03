use super::*;
use crate::{LearningConfig, fixtures::tiny_config, learn_indices};
use inference::hypothesis::Hyp;

#[test]
fn optional_acquisition_reports_require_no_explicit_cleanup() {
    let config = LearningConfig {
        adaptive_acq: true,
        ..tiny_config()
    };
    let result = learn_indices(2, |_| false, &[], &config).unwrap();
    let report = result
        .acquisition_report()
        .unwrap()
        .expect("enabled acquisition has a report");
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();

    assert_eq!(result.stats().mq, 1);
    assert_eq!(report["stopped"], "trajectory_stopped");
    assert!(report.get("cleanup_debt").is_none());
    assert!(report.get("memory").is_none());
}

#[test]
fn invalid_model_preserves_paid_labels_and_acquisition_diagnostics() {
    let config = LearningConfig {
        adaptive_acq: true,
        ..tiny_config()
    };

    // Exercise an incorrect alphabet and a model that disagrees with a paid
    // label. Rejected publication must preserve the original outcome.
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
        let bad = Hyp::zero_with_kernel(if label { 2 } else { 1 }, &kernel::ExactKernel);

        seeded.outcome.hyp = Some(bad);

        let result = LearningResult::from_run(2, seeded);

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
        assert!(result.acquisition_report().unwrap().is_some());
        assert_eq!(result.stats().mq, 1);
    }
}
