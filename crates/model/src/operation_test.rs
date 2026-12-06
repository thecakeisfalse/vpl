use super::*;

#[test]
fn table_rows_follow_operand_sorts_for_constants_unary_and_binary_operations() {
    let dimensions = [3, 11, 0, 0, 5, 7];

    for (operation, expected) in [
        (Op::Empty { module: 0 }, 1),
        (Op::Empty { module: 2 }, 1),
        (
            Op::Internal {
                module: 0,
                symbol: 9,
            },
            3,
        ),
        (Op::BottomReturn { symbol: 9 }, 3),
        (Op::Finish { module: 0 }, 3),
        (
            Op::MatchedCall {
                module: 0,
                call: 1,
                return_symbol: 9,
            },
            15,
        ),
        (Op::PendingCall { module: 0, call: 1 }, 21),
        (
            Op::Internal {
                module: 1,
                symbol: 9,
            },
            0,
        ),
        (
            Op::MatchedCall {
                module: 1,
                call: 1,
                return_symbol: 9,
            },
            0,
        ),
    ] {
        assert_eq!(
            operation.table_rows(&dimensions),
            Some(expected),
            "{operation:?}"
        );
    }
}

#[test]
fn table_rows_reject_holes_missing_operand_dimensions_and_overflow() {
    assert_eq!(Op::Empty { module: 0 }.table_rows(&[]), Some(1));
    assert_eq!(Op::Hole.table_rows(&[]), None);
    assert_eq!(
        Op::Internal {
            module: 0,
            symbol: 0
        }
        .table_rows(&[]),
        None
    );
    assert_eq!(
        Op::Internal {
            module: usize::MAX,
            symbol: 0
        }
        .table_rows(&[1]),
        None
    );
    assert_eq!(
        Op::MatchedCall {
            module: 0,
            call: usize::MAX,
            return_symbol: 1
        }
        .table_rows(&[1]),
        None
    );
    assert_eq!(
        Op::MatchedCall {
            module: 0,
            call: 0,
            return_symbol: 1
        }
        .table_rows(&[1, 1]),
        None
    );
    assert_eq!(
        Op::MatchedCall {
            module: 0,
            call: 0,
            return_symbol: 1
        }
        .table_rows(&[usize::MAX, 1, 2]),
        None
    );
    assert_eq!(
        Op::MatchedCall {
            module: 0,
            call: 0,
            return_symbol: 1
        }
        .table_rows(&[usize::MAX, 1, 0]),
        Some(0)
    );
}

#[test]
fn sort_count_checks_both_addition_and_multiplication_overflow() {
    assert_eq!(sort_count(0), Some(2));
    assert_eq!(sort_count(96), Some(194));
    assert_eq!(sort_count(usize::MAX), None);
    assert_eq!(sort_count(usize::MAX / 2), None);
}

#[test]
fn output_sorts_reject_unrepresentable_module_indices() {
    for operation in [
        Op::Empty { module: usize::MAX },
        Op::Internal {
            module: usize::MAX,
            symbol: 0,
        },
        Op::MatchedCall {
            module: usize::MAX,
            call: 0,
            return_symbol: 1,
        },
        Op::PendingCall {
            module: usize::MAX,
            call: 0,
        },
        Op::Finish { module: usize::MAX },
    ] {
        assert_eq!(operation.output_sort(), None, "operation {operation:?}");
    }
}
