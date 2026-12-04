//! Checked failures across the kernel/learner seam.

use kernel::Alphabet;
use learner::{Error, Learner, LearningConfig};
use std::error::Error as _;

#[test]
fn kernel_failure_keeps_its_cause_and_never_calls_membership() -> Result<(), kernel::Error> {
    let alphabet = Alphabet::new(['a'])?;
    let seed = Alphabet::new(['a', 'b'])?.word([])?;
    let error = match Learner::default().learn(
        &alphabet,
        &mut |_| panic!("invalid input must not call membership"),
        &[seed],
        &LearningConfig::default(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("a seed from a different alphabet must fail validation"),
    };
    let expected = kernel::Error::AlphabetMismatch {
        expected: 1,
        actual: 2,
    };

    assert!(matches!(error, Error::Kernel(ref source) if *source == expected));

    let cause = error
        .source()
        .expect("kernel error remains available to the caller");

    assert_eq!(cause.downcast_ref::<kernel::Error>(), Some(&expected));
    Ok(())
}
