//! Checked failures across the kernel/learner seam.

use learner::{Error, LearningConfig, learn_indices};
use std::error::Error as _;

#[test]
fn kernel_failure_keeps_its_cause_and_never_calls_membership() {
    let error = match learn_indices(
        65,
        |_| panic!("invalid input must not call membership"),
        &[],
        &LearningConfig::default(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("oversized alphabet must fail validation"),
    };

    assert!(matches!(
        error,
        Error::Kernel(kernel::Error::AlphabetLimit { actual: 65 })
    ));

    let cause = error
        .source()
        .expect("kernel error remains available to the caller");

    assert_eq!(
        cause.downcast_ref::<kernel::Error>(),
        Some(&kernel::Error::AlphabetLimit { actual: 65 })
    );
}
