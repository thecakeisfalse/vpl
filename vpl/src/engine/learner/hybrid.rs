//! Target-blind, bounded, lazy raw proposals. This module never obtains labels.
use std::{
    collections::{BTreeMap, VecDeque},
    ops::Range,
    rc::Rc,
};

#[derive(Clone, Debug)]
pub struct Proposal {
    pub word: Vec<usize>,
    pub source: usize,
    pub group: usize,
    pub ids: [usize; 7],
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Edit,
    Replace,
    Literal,
    Splice,
}
// Cartesian rectangles are frozen at birth; dimensions never grow underneath a cursor.
struct Job {
    id: usize,
    kind: Kind,
    ranges: Vec<Range<usize>>,
    at: Vec<usize>,
    done: bool,
}
impl Job {
    fn new(id: usize, kind: Kind, ranges: Vec<Range<usize>>) -> Self {
        let done = ranges.iter().any(|r| r.is_empty());
        let at = ranges.iter().map(|r| r.start).collect();
        Self {
            id,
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
#[derive(Default, Debug)]
pub struct Counters {
    pub steps: usize,
    pub generated: usize,
    pub length_skips: usize,
    pub copied_symbols: usize,
    pub bytes: usize,
    pub peak_bytes: usize,
    pub bank_words: usize,
    pub fragments: usize,
}

pub struct Producer {
    alphabet: usize,
    word_cap: usize,
    byte_cap: usize,
    words: Vec<Rc<[usize]>>,
    fragments: Vec<Rc<[usize]>>,
    seen: BTreeMap<Rc<[usize]>, usize>,
    // Contexts represented by (word ID,start,end), appended one cut per ingestion step.
    cuts: Vec<(usize, usize, usize)>,
    jobs: VecDeque<Job>,
    next_job: usize,
    ingest: Option<Ingest>,
    cut_at: Option<(usize, usize)>,
    old_c: usize,
    shortlex: Vec<usize>,
    short_done: bool,
    turn: usize,
    max_len: usize,
    pub observed: usize,
    pub stopped: Option<&'static str>,
    pub counts: Counters,
}
impl Producer {
    pub fn new(alphabet: usize, word_cap: usize, byte_cap: usize, seed: &[usize]) -> Self {
        let mut p = Self {
            alphabet,
            word_cap,
            byte_cap,
            words: vec![],
            fragments: vec![],
            seen: BTreeMap::new(),
            cuts: vec![],
            jobs: VecDeque::new(),
            next_job: 0,
            ingest: None,
            cut_at: None,
            old_c: 0,
            shortlex: seed.to_vec(),
            short_done: false,
            turn: 0,
            max_len: 0,
            observed: 0,
            stopped: None,
            counts: Counters::default(),
        };
        p.short_done = !p.advance_shortlex();
        if p.reserve(160) {
            let e: Rc<[usize]> = Rc::from([]);
            p.seen.insert(e.clone(), 0);
            p.fragments.push(e);
        }
        p
    }
    fn reserve(&mut self, n: usize) -> bool {
        if n > self.byte_cap.saturating_sub(self.counts.bytes) {
            self.stopped = Some("hybrid_storage_limit");
            return false;
        }
        self.counts.bytes += n;
        self.counts.peak_bytes = self.counts.peak_bytes.max(self.counts.bytes);
        true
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
        if self.stopped.is_some() || self.ingest.is_some() {
            return false;
        }
        if !self.reserve(64 + std::mem::size_of_val(w)) {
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
        let bytes = 128 + ranges.len() * 48;
        if !self.reserve(bytes) {
            return;
        }
        let id = self.next_job;
        self.next_job += 1;
        self.jobs.push_back(Job::new(id, kind, ranges));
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
                if !self.reserve(160 + std::mem::size_of_val(f)) {
                    return;
                }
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
            if !self.reserve(64) {
                return;
            }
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
    fn materialize(
        &mut self,
        parts: &[&[usize]],
        source: usize,
        group: usize,
        ids: [usize; 7],
    ) -> Option<Proposal> {
        let n = parts.iter().try_fold(0usize, |n, p| n.checked_add(p.len()));
        if n.is_none() || n.unwrap() > self.word_cap {
            self.counts.length_skips += 1;
            return None;
        }
        let n = n.unwrap();
        let mut word = Vec::with_capacity(n);
        for part in parts {
            word.extend_from_slice(part);
        }
        self.counts.copied_symbols += n;
        self.counts.generated += 1;
        Some(Proposal {
            word,
            source,
            group,
            ids,
        })
    }
    fn mutation_step(&mut self) -> Option<Proposal> {
        let mut j = self.jobs.pop_front()?;
        let at = j.at.clone();
        let id = j.id;
        let kind = j.kind;
        j.advance();
        if j.done {
            self.counts.bytes -= 128 + j.ranges.len() * 48;
        } else {
            self.jobs.push_back(j);
        }
        let mut ids = [0; 7];
        ids[..at.len()].copy_from_slice(&at);
        if matches!(kind, Kind::Splice) {
            let a = self.words[at[0]].clone();
            let b = self.words[at[1]].clone();
            if at[2] > a.len() || at[3] > b.len() {
                return None;
            }
            let f = self.fragments[at[4]].clone();
            return self.materialize(&[&a[..at[2]], &f, &b[at[3]..]], 3, id, ids);
        }
        let (owner, i, end) = self.cuts[at[0]];
        let w = self.words[owner].clone();
        ids[5] = owner;
        ids[6] = end;
        match kind {
            Kind::Edit if at[1] == 0 => self.materialize(&[&w[..i], &w[end..]], 0, id, ids),
            Kind::Edit => self.materialize(&[&w[..end], &w[i..end], &w[end..]], 0, id, ids),
            Kind::Replace => {
                let f = self.fragments[at[1]].clone();
                self.materialize(&[&w[..i], &f, &w[end..]], 1, id, ids)
            }
            Kind::Literal => {
                let x = self.fragments[at[1]].clone();
                let y = self.fragments[at[2]].clone();
                let a = [at[3]];
                self.materialize(&[&w[..i], &x, &a, &y, &w[end..]], 2, id, ids)
            }
            Kind::Splice => unreachable!(),
        }
    }
    pub fn step(&mut self) -> Option<Proposal> {
        if self.stopped.is_some() {
            return None;
        }
        self.counts.steps += 1;
        let turn = self.turn;
        self.turn = (turn + 1) % 3;
        match turn {
            0 => {
                self.ingest_step();
                None
            }
            1 => self.mutation_step(),
            _ if !self.short_done => {
                let w = self.shortlex.clone();
                self.short_done = !self.advance_shortlex();
                self.materialize(&[&w], 4, usize::MAX, [0; 7])
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn settle(p: &mut Producer, w: &[usize]) {
        assert!(p.begin_positive(w));
        for _ in 0..10000 {
            p.step();
            if !p.ingesting() {
                return;
            }
        }
        panic!("ingestion did not finish");
    }
    #[test]
    fn literal_escapes_positive_support_and_does_not_filter() {
        let mut p = Producer::new(4, 8, 1 << 24, &[]);
        settle(&mut p, &[0, 1]);
        settle(&mut p, &[2]);
        let wanted = vec![0, 2, 3, 2, 1];
        let mut found = false;
        for _ in 0..300000 {
            if let Some(q) = p.step()
                && q.source == 2
                && q.word == wanted
            {
                found = true;
                break;
            }
        }
        assert!(found, "new literal in a composed context must be proposed");
    }
    #[test]
    fn new_fragments_reach_old_contexts_with_persistent_ranges() {
        let mut p = Producer::new(3, 6, 1 << 24, &[]);
        settle(&mut p, &[0, 1]);
        for _ in 0..300 {
            p.step();
        }
        settle(&mut p, &[2, 2]);
        let mut found = false;
        for _ in 0..300000 {
            if let Some(q) = p.step()
                && q.source == 1
                && q.word == [0, 2, 2, 1]
            {
                found = true;
                break;
            }
        }
        assert!(found);
    }
    #[test]
    fn storage_halt_and_length_skips_are_local_and_bounded() {
        let mut p = Producer::new(2, 1, 100, &[]);
        assert_eq!(p.stopped, Some("hybrid_storage_limit"));
        assert!(p.step().is_none());
        let mut p = Producer::new(2, 1, 100000, &[]);
        settle(&mut p, &[0]);
        let mut short = false;
        for _ in 0..2000 {
            if let Some(q) = p.step() {
                assert!(q.word.len() <= 1);
                short |= q.word == [1];
            }
        }
        assert!(short && p.counts.length_skips > 0);
        assert!(p.counts.peak_bytes <= 100000);
    }
    #[test]
    fn shortlex_continues_after_seed_with_no_positive_input() {
        let mut p = Producer::new(2, 2, 10000, &[0]);
        let mut v = vec![];
        for _ in 0..100 {
            if let Some(q) = p.step() {
                v.push(q.word);
            }
        }
        assert_eq!(
            v,
            vec![vec![1], vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]
        );
    }
    #[test]
    fn lazy_delta_rectangles_match_independent_final_bank_enumeration() {
        use std::collections::BTreeSet;
        let bank = vec![vec![0], vec![1, 2]];
        let mut p = Producer::new(3, 4, 1 << 24, &[]);
        let mut got: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); 4];
        for w in &bank {
            assert!(p.begin_positive(w));
            while p.ingesting() {
                if let Some(q) = p.step()
                    && q.source < 4
                {
                    got[q.source].insert(q.word);
                }
            }
        }
        for _ in 0..100000 {
            if let Some(q) = p.step()
                && q.source < 4
            {
                got[q.source].insert(q.word);
            }
            if p.jobs.is_empty() {
                break;
            }
        }
        assert!(p.jobs.is_empty());
        let mut f = BTreeSet::from([vec![]]);
        for w in &bank {
            for i in 0..=w.len() {
                for j in i..=w.len() {
                    f.insert(w[i..j].to_vec());
                }
            }
        }
        let mut want: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); 4];
        let put = |s: &mut BTreeSet<Vec<usize>>, parts: &[&[usize]]| {
            let w = parts.concat();
            if w.len() <= 4 {
                s.insert(w);
            }
        };
        for w in &bank {
            for i in 0..=w.len() {
                for j in i..=w.len() {
                    put(&mut want[0], &[&w[..i], &w[j..]]);
                    put(&mut want[0], &[&w[..j], &w[i..j], &w[j..]]);
                    for x in &f {
                        put(&mut want[1], &[&w[..i], x, &w[j..]]);
                        for y in &f {
                            for a in 0..3 {
                                put(&mut want[2], &[&w[..i], x, &[a], y, &w[j..]]);
                            }
                        }
                    }
                }
            }
        }
        for a in &bank {
            for b in &bank {
                for i in 0..=a.len() {
                    for j in 0..=b.len() {
                        for x in &f {
                            put(&mut want[3], &[&a[..i], x, &b[j..]]);
                        }
                    }
                }
            }
        }
        assert_eq!(got, want);
    }
}
