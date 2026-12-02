use super::*;

#[test]
fn both_lanes_find_actual_disagreements_from_a_cache_consistent_h() {
    let positives = vec![vec![0], vec![0, 0], vec![1, 0, 2]];
    let known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();
    let hyp = |w: &[usize]| known.contains_key(w) || w == [1, 2];
    let actual = |w: &[usize]| known.contains_key(w) || w == [1, 0, 0, 2];

    assert!(known.iter().all(|(w, &v)| hyp(w) == v));

    let mut p = short_plan(3, &positives, &[], 64, hyp, |w| known.get(w).copied()).unwrap();

    fallback_plan(&mut p, hyp, |w| known.get(w).copied());
    assert!(p.short.iter().any(|probe| probe.lane == Lane::FalseNegative
        && probe.word == [1, 0, 0, 2]
        && actual(&probe.word) != probe.predicted));
    assert!(p.short.iter().any(|probe| probe.lane == Lane::FalsePositive
        && probe.word == [1, 2]
        && actual(&probe.word) != probe.predicted));
    assert!(
        p.short
            .iter()
            .chain(&p.fallback)
            .all(|probe| !known.contains_key(&probe.word))
    );
}

#[test]
fn seedless_recursive_fallback_reaches_deeper_than_one_substitution() {
    let positives = vec![vec![0], vec![1, 0, 2]];
    let known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();

    let mut p = short_plan(
        3,
        &[],
        &positives,
        100,
        |w| known.contains_key(w),
        |w| known.get(w).copied(),
    )
    .unwrap();

    assert!(p.fallback.is_empty());
    assert_eq!(p.stats.fallback_work, 0);

    fallback_plan(&mut p, |w| known.contains_key(w), |w| known.get(w).copied());
    assert_eq!(p.stats.anchors, 2);
    assert!(
        p.fallback
            .iter()
            .any(|probe| probe.depth >= 2 && probe.word == [1, 1, 1, 0, 2, 2, 2])
    );
    assert!(p.fallback.iter().all(|probe| probe.lane == Lane::Grammar));
    assert!(p.fallback.iter().all(|probe| probe.word.len() <= 12));
    assert!(
        p.fallback
            .iter()
            .all(|probe| !p.short.iter().any(|s| s.word == probe.word))
    );
}

#[test]
fn deterministic_finite_cost_and_no_unpaid_anchors() {
    let positives: Vec<_> = (0..300).map(|i| vec![i % 8; 20 + i % 8]).collect();
    let cache = |w: &[usize]| (w.len() >= 20).then_some(true);

    let run = || {
        let mut p = short_plan(8, &[], &positives, 100, |_| false, cache).unwrap();
        fallback_plan(&mut p, |_| false, cache);
        p
    };

    let p = run();

    assert_eq!(p, run());
    assert!(p.short.len() <= SHORT_LIMIT && p.fallback.len() <= FALLBACK_LIMIT);
    assert!(p.stats.extra_anchors <= EXTRA_ANCHORS);
    assert!(p.stats.factor_lookups <= SLOT_WORK);
    assert!(p.stats.short_work <= SHORT_WORK && p.stats.short_pool <= POOL_LIMIT);
    assert!(p.stats.fallback_work <= FALLBACK_WORK && p.stats.fallback_depth <= DEPTH_LIMIT);

    let rejected = short_plan(8, &positives, &positives, 100, |_| false, |_| Some(false)).unwrap();

    assert_eq!(rejected.stats.anchors, 0);
    assert!(rejected.short.is_empty() && rejected.fallback.is_empty());
}

#[test]
fn recursive_predictions_are_lazy_and_fallback_is_built_once() {
    let positives = vec![vec![0], vec![1, 0, 2]];
    let known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();
    let mut short_predictions = 0;

    let mut p = short_plan(
        3,
        &positives,
        &[],
        64,
        |_| {
            short_predictions += 1;
            false
        },
        |w| known.get(w).copied(),
    )
    .unwrap();

    assert_eq!(short_predictions, p.stats.short_pool);
    assert_eq!(p.stats.fallback_work, 0);

    let mut recursive_predictions = 0;

    fallback_plan(
        &mut p,
        |_| {
            recursive_predictions += 1;
            false
        },
        |w| known.get(w).copied(),
    );

    assert_eq!(recursive_predictions, p.fallback.len());
    assert!(recursive_predictions > 0);

    let snapshot = format!("{:?}", p);

    fallback_plan(
        &mut p,
        |_| panic!("second fallback prediction"),
        |_| panic!("second fallback lookup"),
    );

    assert_eq!(snapshot, format!("{:?}", p));
}

#[test]
fn long_anchors_are_skipped_and_prediction_symbol_work_is_bounded() {
    let mut positives = vec![vec![0; 65]];

    positives.extend((0..256).map(|i| (0..64).map(|j| (i + j * 7) % 128).collect()));

    let mut known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();

    for atom in 0..128 {
        known.insert(vec![atom], true);
    }

    let mut short_symbols = 0;

    let mut p = short_plan(
        128,
        &positives,
        &positives,
        1024,
        |w| {
            short_symbols += w.len();
            false
        },
        |w| known.get(w).copied(),
    )
    .unwrap();

    assert!(p.fallback.is_empty());
    assert!(p.stats.anchors > 0);
    assert_eq!(p.stats.short_word_limit, MAX_SHORT_WORD);
    assert!(short_symbols <= POOL_LIMIT * MAX_SHORT_WORD);

    // Simulate real, agreeing answers from exhausting the short queue.
    for probe in &p.short {
        known.insert(probe.word.clone(), probe.predicted);
    }

    let mut fallback_symbols = 0;

    fallback_plan(
        &mut p,
        |w| {
            fallback_symbols += w.len();
            false
        },
        |w| known.get(w).copied(),
    );

    assert!(fallback_symbols <= FALLBACK_LIMIT * MAX_FALLBACK_WORD);
    assert!(
        p.fallback
            .iter()
            .all(|probe| !known.contains_key(&probe.word))
    );

    let skipped = short_plan(128, &[vec![0; 65]], &[], 1024, |_| false, |_| Some(true)).unwrap();

    assert_eq!(skipped.stats.anchors, 0);
}
