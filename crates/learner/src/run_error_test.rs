use super::*;
use inference::Limit as InferenceLimit;
use std::error::Error as _;

#[test]
fn limits_have_explicit_global_and_worker_scopes() {
    for reason in [
        StopReason::MqLimit,
        StopReason::SymbolLimit,
        StopReason::PollLimit,
        StopReason::Deadline,
        StopReason::Inference(InferenceLimit::ArenaLimit),
    ] {
        let error = RunError::Stopped(reason);

        assert!(error.is_global_stop());
        assert!(!error.is_worker_stop());
        assert!(matches!(Termination::from(error), Termination::Stopped(_)));
    }

    let error = RunError::Stopped(StopReason::Inference(InferenceLimit::KernelLimit {
        source: kernel::Error::DimensionLimit { actual: 64 },
    }));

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
        StopReason::Inference(InferenceLimit::ArenaLimit),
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
        RunError::Stopped(StopReason::Inference(InferenceLimit::TableQueryLimit)),
        RunError::Stopped(StopReason::Deadline),
        RunError::Stopped(StopReason::Inference(InferenceLimit::HeightLimit)),
        RunError::Stopped(StopReason::Inference(InferenceLimit::ArenaLimit)),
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

#[test]
fn every_owned_inference_limit_preserves_its_normal_stop_scope_and_cause() {
    let cases = [
        (InferenceLimit::ArenaLimit, true, false),
        (InferenceLimit::ConditionalIneligible, false, true),
        (InferenceLimit::HeightLimit, false, true),
        (
            InferenceLimit::KernelLimit {
                source: kernel::Error::DimensionLimit { actual: 64 },
            },
            false,
            true,
        ),
        (
            InferenceLimit::KernelLimit {
                source: kernel::Error::ArithmeticLimit,
            },
            false,
            false,
        ),
        (
            InferenceLimit::KernelLimit {
                source: kernel::Error::AlphabetLimit { actual: 65 },
            },
            false,
            false,
        ),
        (InferenceLimit::LocalHypTensorCellCap, false, false),
        (InferenceLimit::LocalReachabilityWorkCap, false, false),
        (InferenceLimit::RankLimit, false, true),
        (InferenceLimit::SlpLevelLimit, false, true),
        (InferenceLimit::SlpSizeOverflow, false, true),
        (InferenceLimit::TableAccessLimit, false, false),
        (InferenceLimit::TableContextLimit, false, false),
        (InferenceLimit::TableNoPaidPositive, false, false),
        (InferenceLimit::TableQueryLimit, false, false),
        (InferenceLimit::TableRankLimit, false, false),
        (InferenceLimit::TableRolesRefutedByPositive, false, false),
        (InferenceLimit::TableRoundLimit, false, false),
        (InferenceLimit::TableTensorLimit, false, false),
        (InferenceLimit::TableWordLimit, false, false),
        (InferenceLimit::TableWorkLimit, false, false),
        (InferenceLimit::WordLimit, false, true),
    ];

    for (limit, global, worker) in cases {
        let expected = limit.to_string();
        let stopped = StopReason::from(limit.clone());

        assert!(stopped.source().unwrap().is::<InferenceLimit>());

        let converted = RunError::from(inference::Error::from(limit));
        let callback = RunError::from(inference::Error::from(converted.clone()));

        for error in [converted, callback] {
            assert_eq!(error.to_string(), expected);
            assert_eq!(error.is_global_stop(), global, "{expected}");
            assert_eq!(error.is_worker_stop(), worker, "{expected}");
            assert!(!error.is_invariant());
            assert!(!error.is_clock_failure());
            assert!(matches!(
                Termination::from(error),
                Termination::Stopped(StopReason::Inference(_))
            ));
        }
    }
}
