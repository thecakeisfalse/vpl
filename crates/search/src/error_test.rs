use super::*;
use std::error::Error as _;

#[test]
fn cloned_callback_errors_preserve_the_original_concrete_source() {
    let error = Error::callback(std::io::Error::other("transport"));
    let cloned = error.clone();

    for failure in [&error, &cloned] {
        let source = failure
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();

        assert_eq!(source.kind(), std::io::ErrorKind::Other);
        assert_eq!(failure.to_string(), "transport");
    }
}

#[test]
fn public_errors_are_send_sync_and_preserve_model_causes() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Error>();

    let error = Error::from(
        model::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, 1)
            .and_then(|automaton| {
                model::Model::from_automaton(vec![kernel::Role::Internal; 1], automaton)
            })
            .unwrap()
            .accepts_indices(&[1])
            .unwrap_err(),
    );

    assert!(error.source().unwrap().is::<model::Error>());
}
