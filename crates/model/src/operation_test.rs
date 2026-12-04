use super::*;

#[test]
fn table_rows_follow_operand_sorts_for_constants_unary_and_binary_operations() {
    let dimensions = [3, 11, 0, 0, 5, 7];

    for (operation, expected) in [
        (Op::E(0), 1),
        (Op::E(2), 1),
        (Op::I(0, 9), 3),
        (Op::D(9), 3),
        (Op::U(0), 3),
        (Op::P(0, 1, 9), 15),
        (Op::K(0, 1), 21),
        (Op::I(1, 9), 0),
        (Op::P(1, 1, 9), 0),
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
    assert_eq!(Op::E(0).table_rows(&[]), Some(1));
    assert_eq!(Op::Hole.table_rows(&[]), None);
    assert_eq!(Op::I(0, 0).table_rows(&[]), None);
    assert_eq!(Op::I(usize::MAX, 0).table_rows(&[1]), None);
    assert_eq!(Op::P(0, usize::MAX, 1).table_rows(&[1]), None);
    assert_eq!(Op::P(0, 0, 1).table_rows(&[1, 1]), None);
    assert_eq!(Op::P(0, 0, 1).table_rows(&[usize::MAX, 1, 2]), None);
    assert_eq!(Op::P(0, 0, 1).table_rows(&[usize::MAX, 1, 0]), Some(0));
}

#[test]
fn sort_count_checks_both_addition_and_multiplication_overflow() {
    assert_eq!(sort_count(0), Some(2));
    assert_eq!(sort_count(96), Some(194));
    assert_eq!(sort_count(usize::MAX), None);
    assert_eq!(sort_count(usize::MAX / 2), None);
}
