use super::*;

#[test]
fn encoding_handles_matched_calls_pending_calls_and_bottom_returns() {
    let roles = [Role::Call, Role::Return, Role::Internal];
    let eta = Eta::new(&roles);

    for (word, expected) in [
        (vec![], "U(0)(E(0)())"),
        (vec![0, 2, 1], "U(0)(P(0, 0, 1)(E(0)(),I(1, 2)(E(1)())))"),
        (vec![0], "K(0, 0)(E(0)(),U(1)(E(1)()))"),
        (vec![1], "U(0)(D(1)(E(0)()))"),
        (vec![0, 0], "K(0, 0)(E(0)(),K(1, 0)(E(1)(),U(1)(E(1)())))"),
    ] {
        let encoded = eta
            .fold(&word, |op, children: &[String]| {
                Ok::<_, std::io::Error>(format!("{op:?}({})", children.join(",")))
            })
            .unwrap();

        assert_eq!(encoded, expected, "word {word:?}");
    }
}

#[test]
fn invalid_input_runs_no_constructor_and_callback_failure_keeps_its_source() {
    use std::error::Error as _;

    let roles = [Role::Internal];
    let eta = Eta::new(&roles);
    let mut calls = 0;

    let result = eta.fold(&[0, 1], |_, _: &[()]| {
        calls += 1;
        Ok::<_, std::io::Error>(())
    });

    assert!(matches!(
        result,
        Err(EncodingError::Symbol(kernel::Error::UnknownSymbol {
            position: 1
        }))
    ));
    assert_eq!(calls, 0);

    let result = eta.fold(&[], |_, _: &[()]| {
        Err::<(), _>(std::io::Error::other("constructor failed"))
    });
    let error = result.unwrap_err();

    assert!(matches!(error, EncodingError::Transition(_)));
    assert_eq!(
        error
            .source()
            .expect("transition error is preserved")
            .to_string(),
        "constructor failed"
    );
}
