use super::*;
use std::io::Error as IoError;

#[derive(Clone, Debug, Eq, PartialEq)]
struct Tree {
    operation: Op,
    children: Vec<Tree>,
}

fn tree(operation: Op, children: Vec<Tree>) -> Tree {
    Tree {
        operation,
        children,
    }
}

#[test]
fn canonical_encoding_preserves_tree_structure() -> Result<(), EncodingError<IoError>> {
    let roles = [Role::Call, Role::Return, Role::Internal];
    let eta = Eta::new(&roles);
    let root = tree(Op::Empty { module: 0 }, vec![]);
    let body = tree(Op::Empty { module: 1 }, vec![]);

    let atom = tree(
        Op::Internal {
            module: 1,
            symbol: 2,
        },
        vec![body.clone()],
    );

    let matched = tree(
        Op::MatchedCall {
            module: 0,
            call: 0,
            return_symbol: 1,
        },
        vec![root.clone(), atom],
    );

    let body_output = tree(Op::Finish { module: 1 }, vec![body.clone()]);

    let pending = tree(
        Op::PendingCall { module: 0, call: 0 },
        vec![root.clone(), body_output.clone()],
    );

    let nested_pending = tree(
        Op::PendingCall { module: 1, call: 0 },
        vec![body, body_output],
    );

    for (word, expected) in [
        (vec![], tree(Op::Finish { module: 0 }, vec![root.clone()])),
        (vec![0, 2, 1], tree(Op::Finish { module: 0 }, vec![matched])),
        (vec![0], pending),
        (
            vec![1],
            tree(
                Op::Finish { module: 0 },
                vec![tree(Op::BottomReturn { symbol: 1 }, vec![root.clone()])],
            ),
        ),
        (
            vec![0, 0],
            tree(
                Op::PendingCall { module: 0, call: 0 },
                vec![root, nested_pending],
            ),
        ),
    ] {
        let encoded = eta.fold(&word, |operation, children: &[Tree]| {
            Ok::<_, IoError>(tree(operation, children.to_vec()))
        })?;

        assert_eq!(encoded, expected, "word {word:?}");
    }

    Ok(())
}

#[test]
fn invalid_input_runs_no_constructor_and_callback_failure_keeps_its_source() {
    use std::error::Error as _;

    let roles = [Role::Internal];
    let eta = Eta::new(&roles);
    let mut calls = 0;

    let result = eta.fold(&[0, 1], |_, _: &[()]| {
        calls += 1;
        Ok::<_, IoError>(())
    });

    assert!(matches!(
        result,
        Err(EncodingError::Symbol(kernel::Error::UnknownSymbol {
            position: 1
        }))
    ));
    assert_eq!(calls, 0);

    let result = eta.fold(&[], |_, _: &[()]| {
        Err::<(), _>(IoError::other("constructor failed"))
    });
    let Err(error) = result else {
        panic!("a failing constructor callback must fail the fold");
    };

    assert!(matches!(error, EncodingError::Transition(_)));
    assert_eq!(
        error
            .source()
            .expect("transition error is preserved")
            .to_string(),
        "constructor failed"
    );
}
