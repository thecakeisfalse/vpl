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
    let protocol = RunError::Acquisition(crate::acq_protocol::Error::Scope);
    let parse = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    let serialization = RunError::from(parse);

    assert_eq!(
        kernel.source().unwrap().downcast_ref::<kernel::Error>(),
        Some(&kernel::Error::SingularMatrix)
    );
    assert_eq!(
        protocol
            .source()
            .unwrap()
            .downcast_ref::<crate::acq_protocol::Error>(),
        Some(&crate::acq_protocol::Error::Scope)
    );
    assert!(serialization.source().unwrap().is::<serde_json::Error>());
}
