//! Scheduling and authoritative verification of external search proposals.

use super::{Hyp, Result, Shared, charge};
use crate::counterexamples::{
    CounterexampleSearch, ProbeKind, Publication, SearchError, SearchSession, SearchStart,
    SearchStep, SearchView,
};
use std::{collections::BTreeSet, rc::Rc, time::Instant};
type Revision = (usize, usize);
struct Queue {
    revision: Revision,
    hypothesis: Rc<Hyp>,
    session: Box<dyn SearchSession>,
}

pub(super) struct SearchController {
    provider: Box<dyn CounterexampleSearch>,
    active: Option<Queue>,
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

impl SearchController {
    pub(super) fn new(provider: Box<dyn CounterexampleSearch>) -> Self {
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

    pub(super) fn json(&self) -> serde_json::Value {
        serde_json::json!({"strategy":self.provider.name(),"revisions":self.started.len(),"first_model":self.first_model,
            "short_mq":self.short_mq,"recursive_mq":self.recursive_mq,"fresh_mq":self.short_mq+self.recursive_mq,
            "false_negative_ce":self.false_negatives,"false_positive_ce":self.false_positives,
            "planning_us":self.planning_us,"planning_skipped":self.planning_skipped,"invalid_proposals":self.invalid_proposals,"error":self.error})
    }

    fn disable(&mut self, rt: &Shared<'_>, error: SearchError) {
        self.active = None;
        rt.borrow_mut().stats.search_error = Some(error.clone());
        self.error = Some(error);
    }

    pub(super) fn round(
        &mut self,
        rt: &Shared<'_>,
        alphabet: usize,
        seeds: &[Vec<usize>],
    ) -> Result<()> {
        if self.error.is_some() {
            return Ok(());
        }

        let r = rt.borrow();

        if r.stats.mq >= r.limits.mq.saturating_sub(r.limits.mq / 20)
            || r.start.elapsed() >= r.limits.wall - r.limits.wall / 20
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
                    (a.hyp.n, &a.hyp.roles, ab, ai).cmp(&(b.hyp.n, &b.hyp.roles, bb, bi))
                });

            let Some((id, _, p)) = selected else {
                self.idle_rounds = 7;
                return Ok(());
            };

            let revision = (id, p.revision);

            self.started.insert(revision);
            self.first_model
                .get_or_insert((r.stats.mq, r.start.elapsed().as_micros()));

            let positives = r
                .positives
                .iter()
                .take(256)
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

        for _ in 0..16 {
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

            if r.stats.mq >= r.limits.mq.saturating_sub(r.limits.mq / 20)
                || r.start.elapsed() >= r.limits.wall - r.limits.wall / 20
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
            let before = r.stats.mq;
            let answer = r.raw(&proposal.word);
            let fresh = r.stats.mq - before;

            if proposal.kind == ProbeKind::Recursive {
                self.recursive_mq += fresh;
            } else {
                self.short_mq += fresh;
            }

            if fresh > 0 && r.raw.get(&proposal.word) == Some(&!predicted) {
                if predicted {
                    self.false_positives += 1;
                } else {
                    self.false_negatives += 1;
                }
            }

            answer?;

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
