use super::*;

#[test]
fn every_positive_cap_is_reached_without_overshoot_or_repeat() {
    for cap in 1..=63 {
        let mut rank = 1;
        while let Some(next) = next_ceiling(rank, cap) {
            assert!(rank < next && next <= cap);

            rank = next;
        }
        assert_eq!(rank, cap);
    }

    assert_eq!(next_ceiling(32, 63), Some(63));
    assert_eq!(next_ceiling(32, 32), None);
    assert_eq!(next_ceiling(usize::MAX - 1, usize::MAX), Some(usize::MAX));
}

#[test]
fn bonus_work_is_bounded_and_round_robin_even_for_small_quanta() {
    let mut schedule = RefitScheduler::default();

    assert_eq!(schedule.extra_polls(vec![], 64), Vec::<usize>::new());
    assert_eq!(schedule.extra_polls(vec![5, 2, 9, 2], 2), vec![2, 5]);
    assert_eq!(schedule.extra_polls(vec![2, 5, 9], 2), vec![9, 2]);
    assert_eq!(schedule.extra_polls(vec![5, 9], 1), vec![5]);
    assert_eq!(schedule.extra_polls(vec![5, 9], 0), Vec::<usize>::new());
    assert_eq!(schedule.extra_polls(vec![5, 9], 1), vec![9]);
    assert_eq!(schedule.extra_polls(vec![7], 64), vec![7; 64]);
}
