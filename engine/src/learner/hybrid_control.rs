//! Hybrid proposal scoring and dispatch through the shared paid-query path.

use super::{Shared, hybrid};
use crate::{algebra::Hyp, tree::Result};
use std::{rc::Rc, time::Instant};

#[derive(Default, Debug, serde::Serialize)]
pub struct HybridStats {
    pub steps: usize,
    pub generated: usize,
    pub cache_skips: usize,
    pub queue_skips: usize,
    pub length_skips: usize,
    pub copied_symbols: usize,
    pub peak_bytes: usize,
    pub bank_words: usize,
    pub fragments: usize,
    pub scores: usize,
    pub committee_scans: usize,
    pub model_rows_scanned: usize,
    pub committee_memory_skips: usize,
    pub score_us: u128,
    pub total_us: u128,
    pub mq: [usize; 5],
    pub positives: [usize; 5],
    pub refutations: [usize; 5],
    pub stop: Option<&'static str>,
}

impl HybridStats {
    pub fn json(&self) -> String {
        // All fields are integer counters, fixed arrays and an optional string;
        // serializing them into a String has no data-dependent failure.
        serde_json::to_string(self).expect("hybrid statistics are serializable")
    }
}

struct QueueEntry {
    proposal: hybrid::Proposal,
    yes: usize,
}

pub(super) struct HybridSearch {
    producer: hybrid::Producer,
    window: Vec<QueueEntry>,
    committee: Vec<(usize, usize, Rc<Hyp>)>,
    width: usize,
    queue_bytes: usize,
    cap: usize,
    model_bytes: usize,
    scoring: bool,
    ready: bool,
    score_word: usize,
    score_h: usize,
    split: bool,
    slot_cursor: usize,
}

impl HybridSearch {
    pub(super) fn new(alphabet: usize, seed: &[usize], rt: &Shared<'_>) -> Self {
        let r = rt.borrow();
        let l = &r.limits;
        let width = l.live_workers;
        let cap = l.nodes.saturating_mul(std::mem::size_of::<usize>());
        let requested = width.saturating_mul(256usize.saturating_add(l.word.saturating_mul(8)));
        let queue_bytes = if requested <= cap { requested } else { 0 };

        let available = if requested <= cap {
            cap - queue_bytes
        } else {
            0
        };

        Self {
            producer: hybrid::Producer::new(alphabet, l.word, available, seed),
            window: vec![],
            committee: vec![],
            width,
            queue_bytes,
            cap,
            model_bytes: 0,
            scoring: false,
            ready: false,
            score_word: 0,
            score_h: 0,
            split: false,
            slot_cursor: 0,
        }
    }

    pub(super) fn poll(&mut self, rt: &Shared<'_>) -> Result<()> {
        let begin = Instant::now();
        let answer = self.step(rt);
        let c = &self.producer.counts;
        let mut r = rt.borrow_mut();
        let s = &mut r.stats.hybrid;

        s.steps += 1;
        s.generated = c.generated;
        s.length_skips = c.length_skips;
        s.copied_symbols = c.copied_symbols;
        s.peak_bytes = s.peak_bytes.max(
            c.bytes
                .saturating_add(self.queue_bytes)
                .saturating_add(self.model_bytes),
        );
        s.bank_words = c.bank_words;
        s.fragments = c.fragments;
        s.stop = self.producer.stopped;
        s.total_us += begin.elapsed().as_micros();
        answer
    }

    fn snapshot(&mut self, rt: &Shared<'_>) {
        self.committee.clear();
        self.model_bytes = 0;

        let mut r = rt.borrow_mut();
        let n = r.slots.len();

        if n > 0 {
            for offset in 0..n {
                let id = (self.slot_cursor + offset) % n;

                r.stats.hybrid.committee_scans += 1;

                let slot = &r.slots[id];

                let p = if slot.disabled {
                    None
                } else {
                    slot.published.clone()
                };

                if let Some(p) = p {
                    // Charge the full retained model even while core also owns it:
                    // a subsequent withdrawal must not make retention unaccounted.
                    let h = &p.hyp;
                    let mut bytes = 256usize
                        .saturating_add(h.roles.capacity())
                        .saturating_add(h.dims.capacity().saturating_mul(8));

                    for table in h.rows.values() {
                        bytes = bytes.saturating_add(128 + table.capacity().saturating_mul(8));
                    }

                    r.stats.hybrid.model_rows_scanned += h.rows.len();

                    let used = self
                        .producer
                        .counts
                        .bytes
                        .saturating_add(self.queue_bytes)
                        .saturating_add(self.model_bytes);

                    if bytes <= self.cap.saturating_sub(used) {
                        self.model_bytes += bytes;
                        self.committee.push((id, p.revision, p.hyp));

                        if self.committee.len() == self.width {
                            break;
                        }
                    } else {
                        r.stats.hybrid.committee_memory_skips += 1;
                    }
                }
            }

            self.slot_cursor = (self
                .committee
                .last()
                .map(|x| x.0)
                .unwrap_or(self.slot_cursor)
                + 1)
                % n;
        }

        self.score_word = 0;
        self.score_h = 0;
        self.scoring = self.committee.len() >= 2;
        self.ready = !self.scoring;
    }

    fn step(&mut self, rt: &Shared<'_>) -> Result<()> {
        rt.borrow().check()?;

        if self.scoring {
            let e = &mut self.window[self.score_word];
            let (id, rev, h) = &self.committee[self.score_h];
            let start = Instant::now();
            let predicted = h.accepts(&e.proposal.word);

            e.yes += usize::from(predicted);

            let mut r = rt.borrow_mut();

            r.stats.hybrid.scores += 1;
            r.stats.hybrid.score_us += start.elapsed().as_micros();

            if r.limits.hybrid_trace {
                eprintln!(
                    "E\t{}",
                    serde_json::json!({
                        "event": "score",
                        "slot": id,
                        "revision": rev,
                        "word": e.proposal.word,
                        "predicted": predicted,
                        "work": r.trace_work(),
                    })
                );
            }

            self.score_h += 1;

            if self.score_h == self.committee.len() {
                self.score_h = 0;
                self.score_word += 1;
            }

            if self.score_word == self.window.len() {
                self.scoring = false;
                self.ready = true;
            }

            return r.check();
        }

        if self.ready {
            let mut chosen = 0;
            let m = self.committee.len();

            if self.split {
                for i in 1..self.window.len() {
                    let score = |e: &QueueEntry| e.yes.min(m - e.yes);
                    if score(&self.window[i]) > score(&self.window[chosen]) {
                        chosen = i;
                    }
                }
            }

            self.split = !self.split;

            let e = self.window.remove(chosen);
            let q = e.proposal;
            let mut r = rt.borrow_mut();
            let cached = r.raw.contains_key(&q.word);
            let before = r.stats.mq;
            let withdrawn = r.stats.withdrawals;
            let answer = r.raw(&q.word);
            let actual = r.raw.get(&q.word).copied();
            let count = r.stats.mq - before;

            r.stats.hybrid.mq[q.source.index()] += count;
            r.stats.hybrid.positives[q.source.index()] += usize::from(actual == Some(true)) * count;
            r.stats.hybrid.refutations[q.source.index()] += r.stats.withdrawals - withdrawn;

            if r.limits.hybrid_trace {
                eprintln!(
                    "E\t{}",
                    serde_json::json!({
                        "event": "dispatch",
                        "source": q.source,
                        "group": q.group,
                        "ids": q.ids,
                        "word": q.word,
                        "cached": cached,
                        "mq_before": before,
                        "mq_after": r.stats.mq,
                        "actual": actual,
                        "work": r.trace_work(),
                    })
                );
            }

            if self.window.is_empty() {
                self.ready = false;
                self.committee.clear();
                self.model_bytes = 0;
            }

            answer?;
            return Ok(());
        }

        if self.producer.stopped.is_some() {
            if !self.window.is_empty() {
                self.snapshot(rt);
            }

            return Ok(());
        }

        if !self.producer.ingesting() {
            let r = rt.borrow();

            if let Some((mq, w)) = r.positives.get(self.producer.observed)
                && self.producer.begin_positive(w)
                && r.limits.hybrid_trace
            {
                eprintln!(
                    "E\t{}",
                    serde_json::json!({
                        "event": "positive_bank",
                        "mq": mq,
                        "id": self.producer.observed - 1,
                        "word": w,
                        "work": r.trace_work(),
                    })
                );
            }
        }

        if let Some(q) = self.producer.step() {
            let mut r = rt.borrow_mut();

            if r.raw.contains_key(&q.word) {
                r.stats.hybrid.cache_skips += 1;
            } else if self.window.iter().any(|e| e.proposal.word == q.word) {
                r.stats.hybrid.queue_skips += 1;
            } else {
                self.window.push(QueueEntry {
                    proposal: q,
                    yes: 0,
                });
            }
        }

        if self.window.len() == self.width {
            self.snapshot(rt);
        }

        rt.borrow().check()
    }
}
