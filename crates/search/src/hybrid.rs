//! Hybrid search policy over paid evidence and immutable model snapshots.
//! Query dispatch and access to Runtime belong to the search adapter.

use crate::{
    Error, ExplorationCorpus, ExplorationEvent, ExplorationFeedback, ExplorationSession,
    ExplorationStart, Explorer, ModelSnapshot, ProbeKind, SearchStep,
};
use model::TreeAutomaton;
use std::time::{Duration, Instant};

use super::hybrid_producer::{Producer, Proposal, Source};

#[derive(Clone, Default, Debug, serde::Serialize)]
struct HybridStats {
    pub steps: usize,
    pub generated: usize,
    pub cache_skips: usize,
    pub queue_skips: usize,
    pub length_skips: usize,
    pub copied_symbols: usize,
    pub bank_words: usize,
    pub fragments: usize,
    pub scores: usize,
    pub committee_scans: usize,
    pub model_rows_scanned: usize,
    pub score_us: u128,
    pub total_us: u128,
    pub mq: [usize; 5],
    pub positives: [usize; 5],
    pub refutations: [usize; 5],
}

struct SearchConfig {
    pub width: usize,
    pub word_limit: usize,
}

struct QueueEntry {
    proposal: Proposal,
    yes: usize,
}

#[derive(Clone, Copy)]
enum Phase {
    Generating,
    Scoring { word: usize, model: usize },
    Ready,
}

struct HybridSearch<A: TreeAutomaton> {
    producer: Producer,
    window: Vec<QueueEntry>,
    committee: Vec<ModelSnapshot<A>>,
    width: usize,
    phase: Phase,
    split: bool,
    slot_cursor: usize,
    stats: HybridStats,
}

impl<A: TreeAutomaton> HybridSearch<A> {
    fn new(alphabet: usize, seed: &[usize], config: SearchConfig) -> Self {
        assert!(config.width > 0, "validated search width must be positive");

        Self {
            producer: Producer::new(alphabet, config.word_limit, seed),
            window: vec![],
            committee: vec![],
            width: config.width,
            phase: Phase::Generating,
            split: false,
            slot_cursor: 0,
            stats: HybridStats::default(),
        }
    }

    fn diagnostics(&self) -> serde_json::Value {
        serde_json::to_value(&self.stats)
            .expect("hybrid statistics contain serializable scalar data")
    }

    /// Includes the adapter's query and tracing time, including failed polls.
    fn record_poll(&mut self, elapsed: Duration) {
        let counts = self.producer.telemetry();
        let stats = &mut self.stats;

        stats.steps += 1;
        stats.generated = counts.generated;
        stats.length_skips = counts.length_skips;
        stats.copied_symbols = counts.copied_symbols;
        stats.bank_words = counts.bank_words;
        stats.fragments = counts.fragments;
        stats.total_us += elapsed.as_micros();
    }

    /// Record a served label before the adapter propagates a possible late stop.
    fn record_observation(&mut self, source: Source, label: bool, fresh: bool, withdrawals: usize) {
        let index = source.index();
        let count = usize::from(fresh);

        self.stats.mq[index] += count;
        self.stats.positives[index] += usize::from(label) * count;
        self.stats.refutations[index] += withdrawals;
    }

    fn snapshot(&mut self, corpus: &(impl ExplorationCorpus<A> + ?Sized)) {
        self.committee.clear();

        let count = corpus.slot_count();

        if count > 0 {
            for offset in 0..count {
                let slot = (self.slot_cursor + offset) % count;

                self.stats.committee_scans += 1;

                let Some(member) = corpus.publication(slot) else {
                    continue;
                };
                self.stats.model_rows_scanned += member.model.automaton().operations().count();

                self.committee.push(member);

                if self.committee.len() == self.width {
                    break;
                }
            }

            self.slot_cursor = (self
                .committee
                .last()
                .map(|member| member.publication.slot)
                .unwrap_or(self.slot_cursor)
                + 1)
                % count;
        }

        self.phase = if self.committee.len() >= 2 {
            Phase::Scoring { word: 0, model: 0 }
        } else {
            Phase::Ready
        };
    }

    /// One generation, prediction or dispatch proposal per cooperative step.
    fn step(
        &mut self,
        corpus: &(impl ExplorationCorpus<A> + ?Sized),
        mut emit: impl FnMut(ExplorationEvent<'_>, &HybridStats),
    ) -> Result<Option<Proposal>, model::Error> {
        match self.phase {
            Phase::Scoring { word, model } => {
                let entry = &mut self.window[word];
                let member = &self.committee[model];
                let start = Instant::now();
                let predicted = member.model.accepts_indices(&entry.proposal.word)?;

                entry.yes += usize::from(predicted);
                self.stats.scores += 1;
                self.stats.score_us += start.elapsed().as_micros();
                emit(
                    ExplorationEvent::Score {
                        publication: member.publication,
                        word: &entry.proposal.word,
                        predicted,
                    },
                    &self.stats,
                );

                self.phase = if model + 1 < self.committee.len() {
                    Phase::Scoring {
                        word,
                        model: model + 1,
                    }
                } else if word + 1 < self.window.len() {
                    Phase::Scoring {
                        word: word + 1,
                        model: 0,
                    }
                } else {
                    Phase::Ready
                };
            }
            Phase::Ready => {
                let mut chosen = 0;
                let count = self.committee.len();

                if self.split {
                    for i in 1..self.window.len() {
                        let score = |entry: &QueueEntry| entry.yes.min(count - entry.yes);

                        if score(&self.window[i]) > score(&self.window[chosen]) {
                            chosen = i
                        }
                    }
                }

                self.split = !self.split;

                let proposal = self.window.remove(chosen).proposal;

                if self.window.is_empty() {
                    self.phase = Phase::Generating;
                    self.committee.clear();
                }

                return Ok(Some(proposal));
            }
            Phase::Generating => {
                if !self.producer.ingesting()
                    && let Some((mq, word)) = corpus.positive(self.producer.observed)
                    && self.producer.begin_positive(word)
                {
                    emit(
                        ExplorationEvent::Positive {
                            mq,
                            id: self.producer.observed - 1,
                            word,
                        },
                        &self.stats,
                    );
                }

                if let Some(proposal) = self.producer.step() {
                    if corpus.labels().contains_key(&proposal.word) {
                        self.stats.cache_skips += 1;
                    } else if self
                        .window
                        .iter()
                        .any(|entry| entry.proposal.word == proposal.word)
                    {
                        self.stats.queue_skips += 1;
                    } else {
                        self.window.push(QueueEntry { proposal, yes: 0 });
                    }
                }

                if self.window.len() == self.width {
                    self.snapshot(corpus)
                }
            }
        }

        Ok(None)
    }
}

/// Built-in hybrid exploration adapter; selected explicitly through with_explorer.
#[derive(Default)]
pub struct HybridExplorer;

impl<'k, A: TreeAutomaton + 'k> Explorer<'k, A> for HybridExplorer {
    fn start(
        &mut self,
        input: &ExplorationStart<'_>,
    ) -> Result<Box<dyn ExplorationSession<'k, A> + 'k>, Error> {
        Ok(Box::new(HybridSession {
            search: HybridSearch::new(
                input.alphabet_size,
                input.initial_positive.ok_or_else(|| {
                    Error::message("hybrid requires an already verified positive word".into())
                })?,
                SearchConfig {
                    width: input.model_limit,
                    word_limit: input.word_limit,
                },
            ),
            pending: None,
        }))
    }

    fn name(&self) -> &'static str {
        "hybrid"
    }
}

struct HybridSession<A: TreeAutomaton> {
    search: HybridSearch<A>,
    pending: Option<Source>,
}

impl<'k, A: TreeAutomaton + 'k> ExplorationSession<'k, A> for HybridSession<A> {
    fn step(
        &mut self,
        corpus: &dyn ExplorationCorpus<A>,
        emit: &mut dyn FnMut(ExplorationEvent<'_>),
    ) -> Result<SearchStep, Error> {
        let proposal = self.search.step(corpus, |event, _| emit(event))?;

        let Some(proposal) = proposal else {
            return Ok(SearchStep::Pending);
        };

        self.pending = Some(proposal.source);
        Ok(SearchStep::Propose(crate::Proposal {
            word: proposal.word,
            kind: ProbeKind::Custom,
        }))
    }

    fn feedback(&mut self, feedback: ExplorationFeedback<'_>) -> Result<(), Error> {
        match feedback {
            ExplorationFeedback::Observed {
                label,
                fresh,
                withdrawals,
                ..
            } => {
                if let Some(source) = self.pending.take() {
                    self.search
                        .record_observation(source, label, fresh, withdrawals);
                }
            }
            ExplorationFeedback::Rejected { .. } => {
                self.pending = None;
            }
            ExplorationFeedback::PollFinished { elapsed } => self.search.record_poll(elapsed),
        }
        Ok(())
    }

    fn diagnostics(&self) -> serde_json::Value {
        self.search.diagnostics()
    }
}

#[cfg(test)]
#[path = "hybrid_test.rs"]
mod tests;
