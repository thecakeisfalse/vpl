use super::*;

#[test]
fn both_directions_find_actual_disagreements_from_a_cache_consistent_h() -> Result<(), Error> {
    let positives = vec![vec![0], vec![0, 0], vec![1, 0, 2]];
    let known: BTreeMap<_, _> = positives.iter().cloned().map(|word| (word, true)).collect();
    let hyp = |word: &[usize]| known.contains_key(word) || word == [1, 2];
    let actual = |word: &[usize]| known.contains_key(word) || word == [1, 0, 0, 2];

    assert!(known.iter().all(|(word, &label)| hyp(word) == label));

    let mut plan = short_plan(3, &positives, &[], 64, hyp, |word| known.get(word).copied())?;

    fallback_plan(&mut plan, |word| known.get(word).copied());

    for word in [vec![1, 0, 0, 2], vec![1, 2]] {
        assert!(plan.short.contains(&word));
        assert_ne!(actual(&word), hyp(&word));
    }

    assert!(
        plan.short
            .iter()
            .chain(&plan.fallback)
            .all(|word| !known.contains_key(word))
    );
    Ok(())
}

#[test]
fn seedless_recursive_fallback_reaches_deeper_than_one_substitution() -> Result<(), Error> {
    let positives = vec![vec![0], vec![1, 0, 2]];
    let known: BTreeMap<_, _> = positives.iter().cloned().map(|word| (word, true)).collect();
    let mut plan = short_plan(
        3,
        &[],
        &positives,
        100,
        |word| known.contains_key(word),
        |word| known.get(word).copied(),
    )?;

    assert!(plan.fallback.is_empty());

    fallback_plan(&mut plan, |word| known.get(word).copied());

    assert!(plan.fallback.contains(&vec![1, 1, 1, 0, 2, 2, 2]));
    assert!(plan.fallback.iter().all(|word| word.len() <= 12));
    assert!(plan.fallback.iter().all(|word| !plan.short.contains(word)));
    Ok(())
}

#[test]
fn deterministic_finite_cost_and_no_unpaid_anchors() -> Result<(), Error> {
    let positives: Vec<_> = (0..300).map(|i| vec![i % 8; 20 + i % 8]).collect();
    let run = || {
        let mut lookups = 0;
        let mut cache = |word: &[usize]| {
            lookups += 1;
            (word.len() >= 20).then_some(true)
        };
        let mut plan = short_plan(8, &[], &positives, 100, |_| false, &mut cache)?;

        fallback_plan(&mut plan, &mut cache);
        assert!(lookups <= MAX_SEEDS + POSITIVE_SAMPLE + SLOT_WORK + SHORT_WORK + FALLBACK_WORK);
        Ok::<_, Error>(plan)
    };
    let plan = run()?;

    assert_eq!(plan, run()?);
    assert!(plan.short.len() <= SHORT_LIMIT && plan.fallback.len() <= FALLBACK_LIMIT);

    let rejected = short_plan(
        8,
        &positives,
        &positives,
        100,
        |_| panic!("unpaid anchors must not reach model evaluation"),
        |_| Some(false),
    )?;

    assert!(rejected.short.is_empty() && rejected.fallback.is_empty());
    Ok(())
}

#[test]
fn recursive_queue_is_lazy_uses_no_predictions_and_is_built_once() -> Result<(), Error> {
    let positives = vec![vec![0], vec![1, 0, 2]];
    let known: BTreeMap<_, _> = positives.iter().cloned().map(|word| (word, true)).collect();
    let mut short_predictions = 0;
    let plan = short_plan(
        3,
        &positives,
        &[],
        64,
        |_| {
            short_predictions += 1;
            false
        },
        |word| known.get(word).copied(),
    )?;

    assert!(short_predictions > 0);
    assert!(short_predictions <= POOL_LIMIT);
    assert!(plan.fallback.is_empty());

    let mut session = DirectedSession {
        position: plan.short.len(),
        plan,
        recursive: false,
    };
    let mut words = Vec::new();
    let predict = |_: &[usize]| panic!("recursive proposals do not need model predictions");
    let cached = |word: &[usize]| known.get(word).copied();
    let view = SearchView {
        predict: &predict,
        cached: &cached,
    };

    while let SearchStep::Propose(proposal) = session.step(&view)? {
        assert_eq!(proposal.kind, ProbeKind::Recursive);
        words.push(proposal.word);
    }

    assert!(!words.is_empty());
    assert_eq!(words, session.plan.fallback);

    let before = session.plan.fallback.clone();

    fallback_plan(&mut session.plan, |_| panic!("second fallback lookup"));

    assert_eq!(session.plan.fallback, before);
    assert!(matches!(session.step(&view)?, SearchStep::Exhausted));
    Ok(())
}

#[test]
fn long_anchors_are_skipped_and_prediction_symbol_work_is_bounded() -> Result<(), Error> {
    let mut positives = vec![vec![0; 65]];

    positives.extend((0..256).map(|i| (0..64).map(|j| (i + j * 7) % 128).collect()));

    let mut known: BTreeMap<_, _> = positives.iter().cloned().map(|word| (word, true)).collect();

    for atom in 0..128 {
        known.insert(vec![atom], true);
    }

    let mut short_symbols = 0;
    let mut plan = short_plan(
        128,
        &positives,
        &positives,
        1024,
        |word| {
            short_symbols += word.len();
            false
        },
        |word| known.get(word).copied(),
    )?;

    assert!(plan.fallback.is_empty());
    assert!(!plan.short.is_empty());
    assert!(plan.short.iter().all(|word| word.len() <= MAX_SHORT_WORD));
    assert!(short_symbols <= POOL_LIMIT * MAX_SHORT_WORD);

    for word in &plan.short {
        known.insert(word.clone(), false);
    }

    fallback_plan(&mut plan, |word| known.get(word).copied());

    assert!(
        plan.fallback
            .iter()
            .all(|word| word.len() <= MAX_FALLBACK_WORD)
    );
    assert!(plan.fallback.iter().all(|word| !known.contains_key(word)));

    let skipped = short_plan(128, &[vec![0; 65]], &[], 1024, |_| false, |_| Some(true))?;

    assert!(skipped.short.is_empty());
    Ok(())
}
