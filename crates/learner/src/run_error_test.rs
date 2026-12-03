use super::*;
use std::error::Error as _;

#[test]
fn limits_have_explicit_global_and_worker_scopes() {
    for reason in [
        StopReason::MqLimit,
        StopReason::SymbolLimit,
        StopReason::PollLimit,
        StopReason::Deadline,
        StopReason::ArenaLimit,
    ] {
        let error = RunError::Stopped(reason);

        assert!(error.is_global_stop());
        assert!(!error.is_worker_stop());
        assert!(matches!(Termination::from(error), Termination::Stopped(_)));
    }

    let error = RunError::Stopped(StopReason::KernelLimit {
        source: kernel::Error::DimensionLimit { actual: 64 },
    });

    assert!(error.is_worker_stop());
    assert!(!error.is_global_stop());
}

#[test]
fn diagnostic_text_cannot_change_failure_classification() {
    let solver = RunError::Solver(crate::SolverError("BUG:mq_limit".into()));
    let invariant = RunError::Invariant {
        operation: "mq_limit",
    };

    assert!(!solver.is_invariant());
    assert!(!solver.is_global_stop());
    assert!(matches!(Termination::from(solver), Termination::Failed(_)));
    assert!(invariant.is_invariant());
    assert!(!invariant.is_global_stop());
    assert!(matches!(
        Termination::from(invariant),
        Termination::Failed(_)
    ));
}

#[test]
fn wrapped_failures_keep_concrete_sources() {
    let kernel = RunError::Kernel(kernel::Error::SingularMatrix);
    let parse = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    let serialization = RunError::from(parse);

    assert_eq!(
        kernel.source().unwrap().downcast_ref::<kernel::Error>(),
        Some(&kernel::Error::SingularMatrix)
    );
    assert!(serialization.source().unwrap().is::<serde_json::Error>());
}

#[test]
fn discovery_callback_failures_retain_run_stops_and_concrete_causes() {
    for reason in [
        StopReason::Deadline,
        StopReason::MqLimit,
        StopReason::SymbolLimit,
        StopReason::PollLimit,
        StopReason::ArenaLimit,
    ] {
        let expected = reason.to_string();
        let mut calls = 0;
        let failure = search::context_search::discover(&[vec![0]], |_| {
            calls += 1;
            Err(search::Error::from(RunError::Stopped(reason.clone())))
        })
        .unwrap_err();
        let restored = RunError::from(failure);

        assert_eq!(calls, 1);
        assert!(restored.is_global_stop());
        assert_eq!(restored.to_string(), expected);
    }

    let failure = search::Error::from(RunError::Kernel(kernel::Error::SingularMatrix));
    let restored = RunError::from(failure);

    assert!(matches!(
        restored,
        RunError::Kernel(kernel::Error::SingularMatrix)
    ));
    assert!(!restored.is_invariant());
}

#[test]
fn inference_callback_limits_are_not_consumed_as_local_fitter_bounds() {
    for original in [
        RunError::Stopped(StopReason::TableQueryLimit),
        RunError::Stopped(StopReason::Deadline),
        RunError::Stopped(StopReason::HeightLimit),
        RunError::Stopped(StopReason::ArenaLimit),
        RunError::ClockDrift {
            monotonic: std::time::Duration::from_secs(1),
            civil: std::time::Duration::from_secs(2),
        },
    ] {
        let classify = |error: &RunError| {
            [
                error.is_global_stop(),
                error.is_worker_stop(),
                error.is_clock_failure(),
                error.is_invariant(),
            ]
        };
        let mut calls = 0;
        let failure = inference::context_table::fit_with_kernel(
            &[kernel::Role::Internal],
            &[(vec![], true)],
            |_| {
                calls += 1;
                Err(inference::Error::from(original.clone()))
            },
            inference::context_table::RowCache::Disabled,
            &kernel::ExactKernel,
        )
        .expect_err("a failed callback must not become a bounded no-model result");
        let restored = RunError::from(failure);

        assert_eq!(calls, 1);
        assert_eq!(restored.to_string(), original.to_string());
        assert_eq!(classify(&restored), classify(&original));
    }
}

#[test]
fn a_search_callback_preserves_the_callers_top_level_failure_classification() {
    let original = RunError::Search(search::Error::callback(RunError::Stopped(
        StopReason::Deadline,
    )));
    let restored = RunError::from(search::Error::from(original.clone()));

    assert_eq!(restored.to_string(), original.to_string());
    assert_eq!(restored.is_global_stop(), original.is_global_stop());
    assert_eq!(restored.is_worker_stop(), original.is_worker_stop());
    assert!(matches!(restored, RunError::Search(_)));
}

#[test]
fn a_rejected_rank_witness_remains_an_invariant_across_the_inference_boundary() {
    let mut arena = inference::tree::Arena::new(100, 8);
    let mut database = inference::rank_certificates::Database::new(1, &kernel::ExactKernel);
    let paid = [(vec![0], true)].into_iter().collect();
    let mut certificate = database.add_seed(&mut arena, &[0], &paid, 4).unwrap();

    certificate.basis[0] = 0;

    let error = RunError::from(database.add(&arena, &certificate, &paid, 4).unwrap_err());

    assert!(error.is_invariant());
    assert!(!error.is_global_stop());
    assert!(!error.is_worker_stop());
    assert!(matches!(Termination::from(error), Termination::Failed(_)));
}
