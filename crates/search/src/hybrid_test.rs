use super::*;
use crate::Publication;
use kernel::Role;
use model::{Model, ModelData, ModelOperation as Op};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

fn model(accept: bool) -> Rc<Model<'static, kernel::ExactKernel>> {
    if !accept {
        return Rc::new(
            model::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, 1)
                .and_then(|automaton| {
                    model::Model::from_automaton(vec![kernel::Role::Internal; 1], automaton)
                })
                .expect("valid rejecting fixture"),
        );
    }

    let data = ModelData {
        roles: vec![Role::Internal],
        dimensions: vec![1, 1, 0, 0],
        tables: [
            (Op::Empty { module: 0 }, vec![1]),
            (
                Op::Internal {
                    module: 0,
                    symbol: 0,
                },
                vec![1],
            ),
            (Op::Finish { module: 0 }, vec![1]),
        ]
        .into_iter()
        .collect(),
        final_vector: 1,
    };

    Rc::new(Model::new(&kernel::ExactKernel, data).expect("valid accepting fixture"))
}

struct Corpus {
    known: BTreeMap<Vec<usize>, bool>,
    models: Vec<(usize, Rc<Model<'static, kernel::ExactKernel>>)>,
    scans: RefCell<Vec<usize>>,
}

impl ExplorationCorpus<model::LinearTreeAutomaton<'static, kernel::ExactKernel>> for Corpus {
    fn labels(&self) -> &BTreeMap<Vec<usize>, bool> {
        &self.known
    }
    fn positive(&self, _: usize) -> Option<(usize, &[usize])> {
        None
    }
    fn slot_count(&self) -> usize {
        self.models.len()
    }

    fn publication(
        &self,
        slot: usize,
    ) -> Option<ModelSnapshot<model::LinearTreeAutomaton<'static, kernel::ExactKernel>>> {
        self.scans.borrow_mut().push(slot);

        let (revision, model) = self.models.get(slot)?;

        Some(ModelSnapshot {
            publication: Publication {
                slot,
                revision: *revision,
            },
            model: model.clone(),
        })
    }
}

fn corpus() -> Corpus {
    Corpus {
        known: BTreeMap::new(),
        models: vec![(3, model(false)), (7, model(true))],
        scans: RefCell::new(vec![]),
    }
}

fn search() -> HybridSearch<model::LinearTreeAutomaton<'static, kernel::ExactKernel>> {
    HybridSearch::new(
        1,
        &[],
        SearchConfig {
            width: 2,
            word_limit: 4,
        },
    )
}

#[test]
fn scoring_is_one_prediction_per_step_and_uses_frozen_revisions() {
    let mut corpus = corpus();
    let mut search = search();

    for _ in 0..6 {
        assert!(search.step(&corpus, |_| {}).unwrap().is_none());
    }

    corpus.models = vec![(4, model(true)), (8, model(false))];

    let mut scores = vec![];

    for expected in 1..=4 {
        let output = search
            .step(&corpus, |event| {
                if let ExplorationEvent::Score {
                    publication,
                    predicted,
                    ..
                } = event
                {
                    scores.push((publication.revision, predicted));
                }
            })
            .unwrap();

        assert!(output.is_none());
        assert_eq!(scores.len(), expected);
    }

    assert_eq!(scores, vec![(3, false), (7, true), (3, false), (7, true)]);
    assert_eq!(search.step(&corpus, |_| {}).unwrap().unwrap().word, vec![0]);
    assert_eq!(
        search.step(&corpus, |_| {}).unwrap().unwrap().word,
        vec![0, 0]
    );
    assert_eq!(search.diagnostics()["sources"]["shortlex"]["mq"], 0);
}

#[test]
fn available_models_are_scored_without_a_byte_budget() {
    let corpus = corpus();
    let mut search = search();

    let mut scores = 0;
    let mut proposed = None;

    for _ in 0..30 {
        proposed = search
            .step(&corpus, |event| {
                if matches!(event, ExplorationEvent::Score { .. }) {
                    scores += 1;
                }
            })
            .unwrap();

        if proposed.is_some() {
            break;
        }
    }

    assert!(proposed.is_some());
    assert_eq!(&*corpus.scans.borrow(), &[0, 1]);
    assert_eq!(scores, 4);
}
