//! Target-blind, bounded, lazy raw proposals. This module never obtains labels.

use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
    rc::Rc,
};

#[derive(Clone, Debug)]
pub struct Proposal {
    pub word: Vec<usize>,
    pub source: Source,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub enum Kind {
    Edit,
    Replace,
    Literal,
    Splice,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub enum Source {
    Mutation(Kind),
    Shortlex,
}

impl Source {
    pub fn index(self) -> usize {
        match self {
            Self::Mutation(Kind::Edit) => 0,
            Self::Mutation(Kind::Replace) => 1,
            Self::Mutation(Kind::Literal) => 2,
            Self::Mutation(Kind::Splice) => 3,
            Self::Shortlex => 4,
        }
    }
}

#[derive(Clone, Copy)]
enum Turn {
    Ingest,
    Mutation,
    Shortlex,
}

impl Turn {
    fn next(self) -> Self {
        match self {
            Self::Ingest => Self::Mutation,
            Self::Mutation => Self::Shortlex,
            Self::Shortlex => Self::Ingest,
        }
    }
}

// Cartesian rectangles are frozen at birth; dimensions never grow underneath a cursor.
struct Job {
    kind: Kind,
    ranges: Vec<Range<usize>>,
    at: Vec<usize>,
    done: bool,
}

impl Job {
    fn new(kind: Kind, ranges: Vec<Range<usize>>) -> Self {
        let done = ranges.iter().any(|r| r.is_empty());
        let at = ranges.iter().map(|r| r.start).collect();

        Self {
            kind,
            ranges,
            at,
            done,
        }
    }

    fn advance(&mut self) {
        for i in (0..self.at.len()).rev() {
            self.at[i] += 1;

            if self.at[i] < self.ranges[i].end {
                return;
            }

            self.at[i] = self.ranges[i].start;
        }

        self.done = true;
    }
}

struct Ingest {
    word: Rc<[usize]>,
    len: usize,
    start: usize,
    old_f: usize,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Counters {
    pub steps: usize,
    pub generated: usize,
    pub length_skips: usize,
    pub copied_symbols: usize,
    pub bank_words: usize,
    pub fragments: usize,
}

pub struct Producer {
    alphabet: usize,
    word_cap: usize,
    words: Vec<Rc<[usize]>>,
    fragments: Vec<Rc<[usize]>>,
    seen: BTreeMap<Rc<[usize]>, usize>,

    // Contexts represented by (word ID,start,end), appended one cut per ingestion step.
    cuts: Vec<(usize, usize, usize)>,
    jobs: VecDeque<Job>,
    ingest: Option<Ingest>,
    cut_at: Option<(usize, usize)>,
    old_c: usize,
    shortlex: Vec<usize>,
    short_done: bool,
    turn: Turn,
    max_len: usize,
    pub observed: usize,
    counts: Counters,
}

impl Producer {
    pub(super) fn telemetry(&self) -> Counters {
        self.counts
    }

    pub fn new(alphabet: usize, word_cap: usize, seed: &[usize]) -> Self {
        let mut p = Self {
            alphabet,
            word_cap,
            words: vec![],
            fragments: vec![],
            seen: BTreeMap::new(),
            cuts: vec![],
            jobs: VecDeque::new(),
            ingest: None,
            cut_at: None,
            old_c: 0,
            shortlex: seed.to_vec(),
            short_done: false,
            turn: Turn::Ingest,
            max_len: 0,
            observed: 0,
            counts: Counters::default(),
        };

        p.short_done = !p.advance_shortlex();

        let empty: Rc<[usize]> = Rc::from([]);

        p.seen.insert(empty.clone(), 0);
        p.fragments.push(empty);

        p
    }

    fn advance_shortlex(&mut self) -> bool {
        if self.alphabet == 0 {
            return false;
        }

        for s in self.shortlex.iter_mut().rev() {
            *s += 1;

            if *s < self.alphabet {
                return true;
            }

            *s = 0;
        }

        if self.shortlex.len() == self.word_cap {
            return false;
        }

        self.shortlex.insert(0, 0);
        true
    }

    // Caller supplies one *actual positive ledger entry*, never model predictions.
    pub fn begin_positive(&mut self, w: &[usize]) -> bool {
        if self.ingest.is_some() {
            return false;
        }

        self.counts.copied_symbols += w.len();
        self.old_c = self.cuts.len();
        self.cut_at = Some((0, 0));
        self.ingest = Some(Ingest {
            word: Rc::from(w),
            len: 1,
            start: 0,
            old_f: self.fragments.len(),
        });
        self.observed += 1;
        true
    }

    pub fn ingesting(&self) -> bool {
        self.ingest.is_some()
    }

    fn job(&mut self, kind: Kind, ranges: Vec<Range<usize>>) {
        if ranges.iter().any(|r| r.is_empty()) {
            return;
        }

        self.jobs.push_back(Job::new(kind, ranges));
    }

    // One substring or cut per paid step, never a hidden full substring loop.
    fn ingest_step(&mut self) {
        let Some(mut q) = self.ingest.take() else {
            return;
        };
        let n = q.word.len();

        if q.len <= n {
            let f = &q.word[q.start..q.start + q.len];

            if !self.seen.contains_key(f) {
                self.counts.copied_symbols += f.len();

                let f: Rc<[usize]> = Rc::from(f);
                let id = self.fragments.len();

                self.seen.insert(f.clone(), id);
                self.fragments.push(f);
                self.counts.fragments = self.fragments.len();
            }

            q.start += 1;

            if q.start + q.len > n {
                q.len += 1;
                q.start = 0;
            }

            self.ingest = Some(q);
            return;
        }

        if let Some((i, j)) = self.cut_at {
            self.cuts.push((self.words.len(), i, j));
            self.cut_at = if j < n {
                Some((i, j + 1))
            } else if i < n {
                Some((i + 1, i + 1))
            } else {
                None
            };
            self.ingest = Some(q);
            return;
        }

        let old_p = self.words.len();

        self.max_len = self.max_len.max(n);
        self.words.push(q.word);
        self.counts.bank_words = self.words.len();

        let c = self.cuts.len();
        let f = self.fragments.len();
        let old = q.old_f;

        self.job(Kind::Edit, vec![self.old_c..c, 0..2]);
        self.job(Kind::Replace, vec![self.old_c..c, 0..f]);
        self.job(Kind::Replace, vec![0..self.old_c, old..f]);
        self.job(
            Kind::Literal,
            vec![self.old_c..c, 0..f, 0..f, 0..self.alphabet],
        );
        self.job(
            Kind::Literal,
            vec![0..self.old_c, old..f, 0..f, 0..self.alphabet],
        );
        self.job(
            Kind::Literal,
            vec![0..self.old_c, 0..old, old..f, 0..self.alphabet],
        );

        // Prefix/suffix owners have variable lengths: padded cut positions are skipped locally.
        let p = self.words.len();
        let width = self.max_len + 1;

        self.job(Kind::Splice, vec![old_p..p, 0..p, 0..width, 0..width, 0..f]);
        self.job(
            Kind::Splice,
            vec![0..old_p, old_p..p, 0..width, 0..width, 0..f],
        );
        self.job(
            Kind::Splice,
            vec![0..old_p, 0..old_p, 0..width, 0..width, old..f],
        );
    }

    fn materialize(&mut self, parts: &[&[usize]], source: Source) -> Option<Proposal> {
        let Some(n) = parts
            .iter()
            .try_fold(0usize, |n, part| n.checked_add(part.len()))
            .filter(|&n| n <= self.word_cap)
        else {
            self.counts.length_skips += 1;
            return None;
        };
        let mut word = Vec::with_capacity(n);

        for part in parts {
            word.extend_from_slice(part);
        }

        self.counts.copied_symbols += n;
        self.counts.generated += 1;
        Some(Proposal { word, source })
    }

    fn mutation_step(&mut self) -> Option<Proposal> {
        let mut j = self.jobs.pop_front()?;
        let at = j.at.clone();
        let kind = j.kind;

        j.advance();

        if !j.done {
            self.jobs.push_back(j);
        }

        if matches!(kind, Kind::Splice) {
            let a = self.words[at[0]].clone();
            let b = self.words[at[1]].clone();

            if at[2] > a.len() || at[3] > b.len() {
                return None;
            }

            let f = self.fragments[at[4]].clone();

            return self.materialize(&[&a[..at[2]], &f, &b[at[3]..]], Source::Mutation(kind));
        }

        let (owner, i, end) = self.cuts[at[0]];
        let w = self.words[owner].clone();

        match kind {
            Kind::Edit if at[1] == 0 => {
                self.materialize(&[&w[..i], &w[end..]], Source::Mutation(kind))
            }
            Kind::Edit => {
                self.materialize(&[&w[..end], &w[i..end], &w[end..]], Source::Mutation(kind))
            }
            Kind::Replace => {
                let f = self.fragments[at[1]].clone();
                self.materialize(&[&w[..i], &f, &w[end..]], Source::Mutation(kind))
            }
            Kind::Literal => {
                let x = self.fragments[at[1]].clone();
                let y = self.fragments[at[2]].clone();
                let a = [at[3]];
                self.materialize(&[&w[..i], &x, &a, &y, &w[end..]], Source::Mutation(kind))
            }
            Kind::Splice => unreachable!(),
        }
    }

    pub fn step(&mut self) -> Option<Proposal> {
        self.counts.steps += 1;

        let turn = self.turn;

        self.turn = turn.next();

        match turn {
            Turn::Ingest => {
                self.ingest_step();
                None
            }
            Turn::Mutation => self.mutation_step(),
            Turn::Shortlex if !self.short_done => {
                let w = self.shortlex.clone();
                self.short_done = !self.advance_shortlex();
                self.materialize(&[&w], Source::Shortlex)
            }
            Turn::Shortlex => None,
        }
    }
}

#[cfg(test)]
#[path = "hybrid_producer_test.rs"]
mod tests;
