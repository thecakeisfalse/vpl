//! Scheduling and authoritative verification of external search proposals.

use crate::run_error::RunResult;
use crate::session::{Runtime, Shared, charge};
use crate::{
    ExplorationCorpus, ExplorationEvent, ExplorationFeedback, ExplorationSession, ExplorationStart,
    ExplorationStats, Explorer, ModelSnapshot,
};
use inference::hypothesis::TreeHypothesis;
use kernel::Kernel;
use model::TreeAutomaton;
use search::{
    CounterexampleSearch, Error as SearchError, ProbeKind, Publication, SearchSession, SearchStart,
    SearchStep, SearchView,
};
use std::result::Result;
use std::{collections::BTreeSet, rc::Rc, time::Instant};

const TERMINAL_RESERVE_DIVISOR: u32 = 20;
const IDLE_ROUNDS: usize = 7;
const POSITIVE_SAMPLE_LIMIT: usize = 256;
const SEARCH_QUANTUM: usize = 16;

type Revision = (usize, usize);
struct Queue<A: TreeAutomaton> {
    revision: Revision,
    hypothesis: Rc<TreeHypothesis<A>>,
    session: Box<dyn SearchSession>,
}

pub(crate) struct SearchController<A: TreeAutomaton> {
    provider: Box<dyn CounterexampleSearch>,
    active: Option<Queue<A>>,
    started: BTreeSet<Revision>,
    first_model: Option<(usize, u128)>,
    short_mq: usize,
    recursive_mq: usize,
    false_negatives: usize,
    false_positives: usize,
    planning_us: u128,
    planning_skipped: usize,
    invalid_proposals: usize,
    idle_rounds: usize,
    error: Option<SearchError>,
}

impl<A: TreeAutomaton> SearchController<A> {
    pub(crate) fn new(provider: Box<dyn CounterexampleSearch>) -> Self {
        Self {
            provider,
            active: None,
            started: BTreeSet::new(),
            first_model: None,
            short_mq: 0,
            recursive_mq: 0,
            false_negatives: 0,
            false_positives: 0,
            planning_us: 0,
            planning_skipped: 0,
            invalid_proposals: 0,
            idle_rounds: 0,
            error: None,
        }
    }

    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::json!({"strategy":self.provider.name(),"revisions":self.started.len(),"first_model":self.first_model,
            "short_mq":self.short_mq,"recursive_mq":self.recursive_mq,"fresh_mq":self.short_mq+self.recursive_mq,
            "false_negative_ce":self.false_negatives,"false_positive_ce":self.false_positives,
            "planning_us":self.planning_us,"planning_skipped":self.planning_skipped,"invalid_proposals":self.invalid_proposals,"error":self.error})
    }

    fn disable<'k, K: Kernel>(&mut self, rt: &Shared<'_, 'k, K, A>, error: SearchError) {
        self.active = None;
        rt.borrow_mut().stats.search_error = Some(error.clone());
        self.error = Some(error);
    }

    pub(crate) fn round<'k, K: Kernel>(
        &mut self,
        rt: &Shared<'_, 'k, K, A>,
        alphabet: usize,
        seeds: &[Vec<usize>],
    ) -> RunResult<()> {
        if self.error.is_some() {
            return Ok(());
        }

        let r = rt.borrow();

        if r.stats.mq
            >= r.limits
                .mq
                .saturating_sub(r.limits.mq / TERMINAL_RESERVE_DIVISOR as usize)
            || r.start.elapsed() >= r.limits.wall - r.limits.wall / TERMINAL_RESERVE_DIVISOR
        {
            return Ok(());
        }

        let current = self.active.as_ref().is_some_and(|q| {
            let slot = &r.slots[q.revision.0];
            !slot.disabled
                && slot
                    .published
                    .as_ref()
                    .is_some_and(|p| p.revision == q.revision.1)
        });

        if !current {
            self.active = None;

            if self.idle_rounds > 0 {
                self.idle_rounds -= 1;
                return Ok(());
            }

            let selected = r
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.disabled)
                .filter_map(|(id, s)| s.published.as_ref().map(|p| (id, s.branch, p)))
                .filter(|(id, _, p)| !self.started.contains(&(*id, p.revision)))
                .min_by(|(ai, ab, a), (bi, bb, b)| {
                    (a.hyp.rank(), a.hyp.model().roles(), ab, ai).cmp(&(
                        b.hyp.rank(),
                        b.hyp.model().roles(),
                        bb,
                        bi,
                    ))
                });

            let Some((id, _, p)) = selected else {
                self.idle_rounds = IDLE_ROUNDS;
                return Ok(());
            };

            let revision = (id, p.revision);

            self.started.insert(revision);
            self.first_model
                .get_or_insert((r.stats.mq, r.start.elapsed().as_micros()));

            let positives = r
                .positives
                .iter()
                .take(POSITIVE_SAMPLE_LIMIT)
                .map(|(_, w)| w.clone())
                .collect::<Vec<_>>();

            let predict = |w: &[usize]| p.hyp.accepts(w);
            let cached = |w: &[usize]| r.raw.get(w).copied();
            let start = Instant::now();

            let session = self.provider.start(&SearchStart {
                publication: Publication {
                    slot: id,
                    revision: p.revision,
                },
                alphabet_size: alphabet,
                word_limit: r.limits.word,
                seeds,
                positives: &positives,
                view: SearchView {
                    predict: &predict,
                    cached: &cached,
                },
            });

            self.planning_us += start.elapsed().as_micros();

            match session {
                Ok(session) => {
                    self.active = Some(Queue {
                        revision,
                        hypothesis: p.hyp.clone(),
                        session,
                    })
                }
                Err(error) => {
                    self.planning_skipped += 1;
                    drop(r);
                    self.disable(rt, error);
                    return Ok(());
                }
            }
        }

        drop(r);

        for _ in 0..SEARCH_QUANTUM {
            let Some(q) = self.active.as_mut() else {
                break;
            };
            let r = rt.borrow();

            r.check()?;

            let predict = |w: &[usize]| q.hypothesis.accepts(w);
            let cached = |w: &[usize]| r.raw.get(w).copied();
            let start = Instant::now();

            let step = q.session.step(&SearchView {
                predict: &predict,
                cached: &cached,
            });

            self.planning_us += start.elapsed().as_micros();

            let proposal = match step {
                Ok(SearchStep::Propose(proposal)) => proposal,
                Ok(SearchStep::Pending) => break,
                Ok(SearchStep::Exhausted) => {
                    self.active = None;
                    break;
                }
                Err(error) => {
                    drop(r);
                    self.disable(rt, error);
                    return Ok(());
                }
            };

            if proposal.word.len() > r.limits.word || proposal.word.iter().any(|&a| a >= alphabet) {
                self.invalid_proposals += 1;
                continue;
            }

            if r.stats.mq
                >= r.limits
                    .mq
                    .saturating_sub(r.limits.mq / TERMINAL_RESERVE_DIVISOR as usize)
                || r.start.elapsed() >= r.limits.wall - r.limits.wall / TERMINAL_RESERVE_DIVISOR
            {
                break;
            }

            if r.raw.contains_key(proposal.word.as_slice()) {
                continue;
            }

            let predicted = q.hypothesis.accepts(&proposal.word);

            drop(r);
            charge(rt)?;

            let mut r = rt.borrow_mut();
            let observation = r.observe(&proposal.word);

            if let Ok(observation) = &observation {
                let fresh = usize::from(observation.fresh);

                if proposal.kind == ProbeKind::Recursive {
                    self.recursive_mq += fresh;
                } else {
                    self.short_mq += fresh;
                }

                if observation.fresh && observation.label != predicted {
                    if predicted {
                        self.false_positives += 1;
                    } else {
                        self.false_negatives += 1;
                    }
                }
            }

            observation?.finish()?;

            if !r.slots[q.revision.0]
                .published
                .as_ref()
                .is_some_and(|p| p.revision == q.revision.1)
            {
                self.active = None;
                break;
            }
        }

        Ok(())
    }
}

impl<'o, 'k, K: Kernel, A: TreeAutomaton> ExplorationCorpus<A> for Runtime<'o, 'k, K, A> {
    fn labels(&self) -> &std::collections::BTreeMap<Vec<usize>, bool> {
        &self.raw
    }

    fn positive(&self, index: usize) -> Option<(usize, &[usize])> {
        self.positives
            .get(index)
            .map(|(mq, word)| (*mq, word.as_slice()))
    }

    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn publication(&self, index: usize) -> Option<ModelSnapshot<A>> {
        let slot = self.slots.get(index)?;

        if slot.disabled {
            return None;
        }

        let published = slot.published.as_ref()?;

        Some(ModelSnapshot {
            publication: Publication {
                slot: index,
                revision: published.revision,
            },
            model: published.hyp.share_model(),
        })
    }
}

fn trace_exploration<'k, K: Kernel, A: TreeAutomaton>(
    runtime: &Runtime<'_, 'k, K, A>,
    event: ExplorationEvent<'_>,
    stats: &ExplorationStats,
) {
    match event {
        ExplorationEvent::Score {
            publication,
            word,
            predicted,
        } => {
            tracing::trace!(
                event = "score",
                slot = publication.slot,
                revision = publication.revision,
                ?word,
                predicted,
                search_steps = stats.steps,
                score_calls = stats.scores,
                mq = runtime.stats.mq,
                elapsed_us = runtime.start.elapsed().as_micros(),
                "Exploration prediction"
            );
        }
        ExplorationEvent::Positive { mq, id, word } => {
            tracing::trace!(
                event = "positive_bank",
                mq,
                id,
                ?word,
                search_steps = stats.steps,
                score_calls = stats.scores,
                elapsed_us = runtime.start.elapsed().as_micros(),
                "Paid positive imported by explorer"
            );
        }
    }
}

/// Generic driver: policy selection is external; MQ and clock checks stay here.
pub(crate) struct ExplorationController<'k, A: TreeAutomaton> {
    session: Option<Box<dyn ExplorationSession<'k, A> + 'k>>,
    alphabet: usize,
    stats: ExplorationStats,
}

impl<'k, A: TreeAutomaton + 'k> ExplorationController<'k, A> {
    pub(crate) fn new<K: Kernel>(
        mut provider: Box<dyn Explorer<'k, A> + 'k>,
        alphabet: usize,
        seed: Option<&[usize]>,
        rt: &Shared<'_, 'k, K, A>,
    ) -> Self {
        let begin = Instant::now();
        let runtime = rt.borrow();
        let limits = &runtime.limits;
        let input = ExplorationStart {
            alphabet_size: alphabet,
            word_limit: limits.word,
            model_limit: limits.live_workers,
            initial_positive: seed,
        };
        let mut stats = ExplorationStats {
            policy: Some(provider.name()),
            ..Default::default()
        };
        let session = match provider.start(&input) {
            Ok(session) => Some(session),
            Err(error) => {
                stats.error = Some(error);
                None
            }
        };

        stats.total_us = begin.elapsed().as_micros();
        drop(runtime);

        Self {
            session,
            alphabet,
            stats,
        }
    }

    pub(crate) fn report(&self) -> ExplorationStats {
        self.stats.clone()
    }

    pub(crate) fn availability(&self) -> Result<bool, SearchError> {
        if let Some(error) = &self.stats.error {
            return Err(error.clone());
        }
        Ok(self.session.is_some() && !self.stats.exhausted)
    }

    pub(crate) fn is_active(&self) -> bool {
        matches!(self.availability(), Ok(true))
    }

    fn feedback(&mut self, feedback: ExplorationFeedback<'_>) {
        if let Some(session) = &mut self.session
            && let Err(error) = session.feedback(feedback)
        {
            self.stats.error.get_or_insert(error);
        }
    }

    pub(crate) fn poll<K: Kernel>(&mut self, rt: &Shared<'_, 'k, K, A>) -> RunResult<()> {
        if !self.is_active() {
            return Ok(());
        }

        let begin = Instant::now();
        let result = self.dispatch(rt);

        self.feedback(ExplorationFeedback::PollFinished {
            elapsed: begin.elapsed(),
        });

        if let Some(session) = &self.session {
            self.stats.details = session.diagnostics()
        }

        self.stats.steps += 1;
        self.stats.total_us += begin.elapsed().as_micros();
        result
    }

    fn dispatch<K: Kernel>(&mut self, rt: &Shared<'_, 'k, K, A>) -> RunResult<()> {
        let step = {
            let runtime = rt.borrow();

            runtime.check()?;

            let Some(session) = &mut self.session else {
                return Ok(());
            };
            let stats = &mut self.stats;

            session.step(&*runtime, &mut |event| {
                if matches!(event, ExplorationEvent::Score { .. }) {
                    stats.scores += 1
                }
                trace_exploration(&runtime, event, stats);
            })
        };
        let proposal = match step {
            Ok(SearchStep::Propose(proposal)) => proposal,
            Ok(SearchStep::Pending) => return rt.borrow().check(),
            Ok(SearchStep::Exhausted) => {
                self.stats.exhausted = true;
                return Ok(());
            }
            Err(error) => {
                self.stats.error = Some(error);
                return Ok(());
            }
        };
        let mut runtime = rt.borrow_mut();

        self.stats.proposals += 1;

        if proposal.word.len() > runtime.limits.word
            || proposal.word.iter().any(|&symbol| symbol >= self.alphabet)
        {
            self.feedback(ExplorationFeedback::Rejected {
                word: &proposal.word,
            });
            self.stats.error = Some(SearchError::message(
                "explorer proposed a word outside its alphabet or length limit".into(),
            ));
            return Ok(());
        }

        let cached = runtime.raw.contains_key(&proposal.word);
        let before = runtime.stats.mq;
        let observation = runtime.observe(&proposal.word);
        let actual = observation
            .as_ref()
            .ok()
            .map(|observation| observation.label);

        match &observation {
            Ok(observation) => {
                let fresh = usize::from(observation.fresh);

                self.stats.mq += fresh;
                self.stats.positives += usize::from(observation.label) * fresh;
                self.stats.withdrawals += observation.withdrawals;
                self.feedback(ExplorationFeedback::Observed {
                    word: &proposal.word,
                    label: observation.label,
                    fresh: observation.fresh,
                    withdrawals: observation.withdrawals,
                });
            }
            Err(_) => self.feedback(ExplorationFeedback::Rejected {
                word: &proposal.word,
            }),
        }

        tracing::trace!(
            event = "dispatch", policy = ?self.stats.policy, kind = ?proposal.kind,
            word = ?proposal.word, cached, mq_before = before, mq_after = runtime.stats.mq,
            ?actual, elapsed_us = runtime.start.elapsed().as_micros(),
            "Exploration proposal dispatched"
        );

        observation?.finish()?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "search_control_test.rs"]
mod tests;
