use super::*;

#[test]
fn fuel_zero_one_and_max_are_exact() {
    let mut zero = Fuel::new(0);

    assert!(!zero.take());
    assert_eq!(zero.used(), 0);

    let mut one = Fuel::new(1);

    assert!(one.take());
    assert!(!one.take());
    assert_eq!((one.used(), one.remaining()), (1, 0));

    let mut large = Fuel::new(u64::MAX);

    assert!(large.take());
    assert_eq!((large.used(), large.remaining()), (1, u64::MAX - 1));
}

#[test]
fn control_overflow_never_partially_commits_the_pair_of_counters() {
    for (mut calls, mut work) in [(u64::MAX, 0), (0, u128::MAX)] {
        let before = (calls, work);

        assert_eq!(
            record_control(&mut calls, &mut work),
            Err(Error::Arithmetic)
        );
        assert_eq!((calls, work), before);
    }
}
