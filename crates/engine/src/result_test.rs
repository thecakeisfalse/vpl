use super::*;
use crate::{
    ConditionalPolicy, LearningConfig, Result as EngineResult, TermDomain, fixtures::tiny_config,
};

#[test]
fn optional_acquisition_reports_require_no_explicit_cleanup() {
    let config = LearningConfig {
        adaptive_acq: true,
        ..tiny_config()
    };
    let result = crate::fixtures::learner()
        .learn_indices(2, |_| false, &[], &config)
        .unwrap();
    let report = result
        .acquisition_report()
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

        let stop = seeded.report.stop.clone();
        let elapsed = seeded.report.elapsed_us;
        let bad = crate::fixtures::rejecting(if label { 2 } else { 1 });

        seeded.hyp = Some(bad);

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
        assert!(result.acquisition_report().is_some());
        assert_eq!(result.stats().mq, 1);
    }
}

#[test]
fn no_candidate_preserves_a_report_without_fabricating_a_validation_error() -> EngineResult<()> {
    let mut seeded =
        crate::fixtures::learn_recovery(1, |_| false, tiny_config().limits(1)?, false, &[]);
    seeded.hyp = None;

    let result = LearningResult::from_run(1, seeded);

    assert!(result.model().is_none());
    assert!(result.model_validation_error().is_none());
    assert_eq!(result.stats().mq, 1);
    assert_eq!(result.transcript().get(&Vec::new()), Some(&false));
    Ok(())
}

#[test]
fn slot_records_keep_roles_dimensions_and_domain_together() -> EngineResult<()> {
    let config = LearningConfig {
        mq: 128,
        polls: 200_000,
        nodes: 100_000,
        word: 32,
        height: 256,
        rank: 8,
        workers: Some(4),
        live_workers: 2,
        conditional: ConditionalPolicy::Disabled,
        ..LearningConfig::default()
    };
    let result = crate::fixtures::learner().learn_indices(
        1,
        |word| word.len().is_multiple_of(2),
        &[vec![]],
        &config,
    )?;

    assert!(!result.slots().is_empty());

    for slot in result.slots() {
        assert_eq!(slot.roles.len(), 1);
        assert_eq!(slot.dimensions.len(), 2 * (slot.roles.len() + 1));
        assert_eq!(slot.rank, slot.dimensions.iter().sum::<usize>());
        assert_eq!(slot.domain, TermDomain::General);
        assert_eq!(slot.branch, 0);
    }

    Ok(())
}
