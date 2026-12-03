use super::*;
use crate::Error;
use model::{ModelOperation as Op, signature};

#[test]
fn shared_columns_distinguish_rows_without_a_model_or_fabricated_ces() {
    let mut basis = ContextBasis::default();

    let report = search_adaptive(3, &[vec![0, 1]], None, 100, &mut basis, |w| {
        Ok(w == [0, 1] || w == [2, 1])
    })
    .unwrap();

    assert!(report.matrix_complete);
    assert!(
        report
            .classes
            .iter()
            .any(|c| c.representative == [0] && c.factor_count == 2)
    );
    assert!(report.classes.iter().any(|c| c.representative == [1]));
    assert!(report.counterexamples.is_empty());
    assert!(report.positive_counterexamples.is_empty());
    assert_eq!(
        report.false_negative_counterexamples + report.false_positive_counterexamples,
        0
    );
    assert!(
        report
            .evidence
            .iter()
            .all(|(w, answer)| *answer == (w == &[0, 1] || w == &[2, 1]))
    );
    assert!(!basis.contexts.is_empty());
}

#[test]
fn adaptive_choice_prefers_a_paid_discriminator_without_new_queries() {
    let mut oracle = Oracle {
        probe: |w: &[usize]| Ok(w == [2, 1]),
        evidence: Vec::new(),
        index: BTreeMap::new(),
        queries: [0; 3],
        attempts: 0,
        cap: 10,
        error: None,
        ces: Vec::new(),
        fn_count: 0,
        fp_count: 0,
    };

    for word in [vec![0], vec![1], vec![2, 0], vec![2, 1]] {
        oracle.ask::<kernel::ExactKernel>(word, QueryPhase::Seed, None);
    }

    let (choice, work) = choose_column(
        &[0, 1],
        &[(vec![], vec![]), (vec![2], vec![])],
        &[vec![0], vec![1]],
        &[0, 0],
        &oracle,
    );

    assert_eq!(choice, 1);
    assert_eq!(work, 4);
    assert_eq!(oracle.total(), 4);
    assert!(oracle.ces.is_empty());
}

#[test]
fn missing_shared_cells_stay_private_and_budget_zero_is_empty() {
    let mut basis = ContextBasis::default();
    let report =
        search_adaptive(3, &[vec![0, 1]], None, 3, &mut basis, |w| Ok(w == [0, 1])).unwrap();

    assert!(report.queries <= 3);
    assert!(!report.matrix_complete);
    assert_eq!(report.classes.len(), report.matrix_factor_count);

    let boundary = search_adaptive(
        3,
        &[vec![0, 1]],
        None,
        12,
        &mut ContextBasis::default(),
        |_| Ok(true),
    )
    .unwrap();

    assert_eq!(boundary.matrix_queries, 4);
    assert_eq!(boundary.classes.len(), 1);
    assert!(!boundary.matrix_complete);

    let empty = search_adaptive(
        3,
        &[vec![0, 1]],
        None,
        0,
        &mut ContextBasis::default(),
        |_| panic!("zero budget called membership"),
    )
    .unwrap();

    assert_eq!(empty.queries, 0);
    assert_eq!(empty.callback_attempts, 0);
}

#[test]
fn carry_over_reprobes_paid_contexts_and_checks_alphabet() {
    let mut basis = ContextBasis::default();

    search_adaptive(3, &[vec![0, 1]], None, 100, &mut basis, |w| {
        Ok(w == [0, 1] || w == [2, 1])
    })
    .unwrap();

    let retained = basis.contexts.clone();

    assert!(retained.iter().any(|c| c == &(vec![0], vec![])));

    let mut calls = Vec::new();

    let report = search_adaptive(3, &[vec![2, 1]], None, 100, &mut basis, |w| {
        calls.push(w.to_vec());
        Ok(w == [0, 1] || w == [2, 1])
    })
    .unwrap();

    assert_eq!(report.queries, calls.len());
    assert!(calls.contains(&vec![0, 1]));
    assert_eq!(&report.seed_contexts[..retained.len()], retained.as_slice());
    assert!(search_adaptive(2, &[], None, 1, &mut basis, |_| Ok(false)).is_err());
}

fn missing_three() -> Model<'static, kernel::ExactKernel> {
    let roles = vec![kernel::Role::Internal; 6];
    let mut dims = vec![0; 14];

    dims[0] = 7;
    dims[1] = 1;

    let rows = signature(&roles)
        .into_iter()
        .map(|op| {
            let row = match op {
                Op::E(_) => vec![1],
                Op::U(_) => vec![1; 7],
                Op::I(_, atom) => (0..7)
                    .map(|mask| {
                        let bit = if atom % 2 == 1 { 1 << (atom / 2) } else { 0 };
                        let next = mask | bit;
                        if next == 7 { 0 } else { 1 << next }
                    })
                    .collect(),
                _ => unreachable!(),
            };

            (op, row)
        })
        .collect();

    Model::new(
        &kernel::ExactKernel,
        model::ModelData {
            roles,
            dimensions: dims,
            tables: rows,
            final_vector: 1,
        },
    )
    .expect("fixture has valid coefficient tables")
}

#[test]
fn composition_recovers_simultaneous_changes_unseen_by_complete_matrix() {
    let seeds = vec![vec![0, 2, 4], vec![1, 2, 4], vec![0, 3, 4], vec![0, 2, 5]];
    let h = missing_three();
    let mut calls = BTreeSet::new();

    let report = search_with_budget(6, &seeds, &h, 6_000, |word| {
        assert!(calls.insert(word.to_vec()));

        Ok(true)
    })
    .unwrap();

    assert!(report.matrix_complete);
    assert_eq!(report.matrix_cells_total, report.matrix_cells_observed);
    assert_eq!(report.queries, calls.len());
    assert_eq!(
        report.queries,
        report.seed_queries + report.matrix_queries + report.composition_queries
    );
    assert!(
        report
            .counterexamples
            .iter()
            .all(|ce| ce.phase == QueryPhase::Composition)
    );
    assert!(!report.positive_counterexamples.is_empty());
    assert!(report.positive_counterexamples.len() <= 8);

    for word in &report.positive_counterexamples {
        assert!(word.contains(&1) && word.contains(&3) && word.contains(&5));
        assert!(!h.accepts_indices(word).unwrap());
    }
}

#[test]
fn multi_hole_interleaves_early_simultaneous_compounds_with_terminal_stream() {
    let seeds = vec![vec![7, 11, 13], vec![13, 11, 7]];
    let factors = BTreeMap::from([(vec![7], 0), (vec![11], 1), (vec![13], 2)]);
    let classes = vec![0, 1, 2];

    let terminals = vec![
        vec![vec![7], vec![17]],
        vec![vec![11], vec![19]],
        vec![vec![13], vec![23]],
    ];

    let banks: Vec<_> = [vec![29, 31], vec![37, 41], vec![43, 47]]
        .into_iter()
        .enumerate()
        .map(|(class, compound)| {
            vec![
                Fragment {
                    word: terminals[class][0].clone(),
                    depth: 0,
                    score: 0,
                },
                Fragment {
                    word: vec![53; MAX_WORD],
                    depth: 0,
                    score: 0,
                },
                Fragment {
                    word: compound,
                    depth: 1,
                    score: 0,
                },
            ]
        })
        .collect();

    let proposals: Vec<_> = (0..8 * seeds.len())
        .map(|cursor| multi_hole(cursor, &seeds, &factors, &classes, &terminals, &banks))
        .collect();

    // Every seed gets a compound turn after one sweep of terminal turns,
    // even though every position also has available terminal alternatives.
    assert_eq!(proposals[seeds.len()], Some(vec![29, 31, 37, 41, 13]));
    assert_eq!(proposals[seeds.len() + 1], Some(vec![43, 47, 37, 41, 7]));
    assert_eq!(
        proposals[3 * seeds.len()],
        Some(vec![29, 31, 37, 41, 43, 47])
    );

    // The first four legacy turns for seed zero retain their exact order.
    for (turn, expected) in [
        vec![7, 19, 13],
        vec![7, 19, 13],
        vec![7, 11, 13],
        vec![7, 11, 13],
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            proposals[2 * turn * seeds.len()].as_ref().unwrap(),
            expected
        );
    }

    for (cursor, expected) in proposals.iter().enumerate() {
        assert_eq!(
            &multi_hole(cursor, &seeds, &factors, &classes, &terminals, &banks),
            expected
        );
        assert!(expected.as_ref().is_none_or(|word| word.len() <= MAX_WORD));
    }
}

#[test]
fn multi_hole_compounds_preserve_word_limit() {
    let factors = BTreeMap::from([(vec![7], 0)]);
    let terminals = vec![vec![vec![7]]];

    let banks = vec![vec![Fragment {
        word: vec![7, 11],
        depth: 1,
        score: 0,
    }]];

    let below = vec![vec![7; MAX_WORD - 2]];

    assert_eq!(
        multi_hole(1, &below, &factors, &[0], &terminals, &banks)
            .unwrap()
            .len(),
        MAX_WORD
    );

    let full = vec![vec![7; MAX_WORD]];

    assert_eq!(
        multi_hole(0, &full, &factors, &[0], &terminals, &banks)
            .unwrap()
            .len(),
        MAX_WORD
    );
    assert!(multi_hole(1, &full, &factors, &[0], &terminals, &banks).is_none());
    assert!(multi_hole(0, &[], &factors, &[0], &terminals, &banks).is_none());
}

#[test]
fn low_budget_and_transport_failure_preserve_paid_accounting() {
    let h = missing_three();
    let capped = search_with_budget(6, &[vec![0, 2, 4]], &h, 4, |_| Ok(true)).unwrap();

    assert!(capped.queries <= 4);
    assert!(!capped.matrix_complete);

    let mut attempts = 0;

    let failed = search_with_budget(6, &[vec![0, 2, 4]], &h, 100, |_| {
        attempts += 1;

        if attempts == 5 {
            Err(Error::callback(std::io::Error::other("transport")))
        } else {
            Ok(true)
        }
    })
    .unwrap();

    assert_eq!(failed.queries, 4);
    assert_eq!(failed.callback_attempts, 5);
    assert_eq!(failed.evidence.len(), 4);
    assert_eq!(
        failed.failure.as_ref().map(ToString::to_string).as_deref(),
        Some("transport")
    );
}

fn search_with_budget(
    alphabet: usize,
    seeds: &[Vec<usize>],
    hyp: &Model<'_, kernel::ExactKernel>,
    budget: usize,
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
) -> Result<Report, Error> {
    search_adaptive(
        alphabet,
        seeds,
        Some(hyp),
        budget,
        &mut ContextBasis::default(),
        probe,
    )
}

fn search_adaptive(
    alphabet: usize,
    seeds: &[Vec<usize>],
    hyp: Option<&Model<'_, kernel::ExactKernel>>,
    budget: usize,
    basis: &mut ContextBasis,
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
) -> Result<Report, Error> {
    search_adaptive_with_kernel(
        alphabet,
        seeds,
        hyp,
        budget,
        basis,
        probe,
        &kernel::ExactKernel,
    )
}

#[test]
fn a_prediction_failure_keeps_the_served_label_and_stops_before_another_query() {
    let model = Model::rejecting(&kernel::ExactKernel, 1).unwrap();
    let mut calls = 0;
    let mut oracle = Oracle {
        probe: |_: &[usize]| {
            calls += 1;
            Ok(true)
        },
        evidence: Vec::new(),
        index: BTreeMap::new(),
        queries: [0; 3],
        attempts: 0,
        cap: 10,
        error: None,
        ces: Vec::new(),
        fn_count: 0,
        fp_count: 0,
    };

    assert_eq!(
        oracle.ask(vec![1], QueryPhase::Seed, Some(&model)),
        Some(true)
    );
    assert_eq!(oracle.total(), 1);
    assert_eq!(oracle.label(&[1]), Some(true));
    {
        use std::error::Error as _;

        assert!(
            oracle
                .error
                .as_ref()
                .and_then(|error| error.source())
                .is_some_and(|source| source.is::<model::Error>())
        );
    }
    assert!(oracle.ces.is_empty());
    assert_eq!(oracle.ask(vec![0], QueryPhase::Matrix, Some(&model)), None);

    drop(oracle);

    assert_eq!(calls, 1);
}
