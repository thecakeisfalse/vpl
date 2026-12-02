//! Bounded, seed-only discovery of positive words by empirical context typing.
//!
//! Symbol IDs are opaque: only equality and copying are used. A "type" here is
//! an observed accepting outer context, not a proved grammar nonterminal. If
//! C[f] and C[u f v] pass membership, u[ ]v is a tentative constructor for that
//! type. We actively try its repetitions and compositions in C, including when
//! neither f nor u f v is a positive *whole word*. Every returned word has its
//! own successful membership query; no generalization is trusted as a label.
//!
//! There is no completeness/equivalence claim. The fixed caps bound both the
//! oracle calls and proposal work. No alphabet, tokenizer, corpus, or learned
//! hypothesis is an input.

use std::collections::{BTreeMap, BTreeSet};

pub const MAX_QUERIES: usize = 10_000;
const MAX_WORD_LEN: usize = 1_024;
const MAX_CONTEXTS: usize = 512;
const MAX_FRAGMENTS: usize = 512;
const MAX_SOURCES: usize = 256;
const MAX_FILLERS: usize = 20;
const MAX_ROUNDS: usize = 6;
const MAX_PROPOSALS_PER_STAGE: usize = 24_000;

#[derive(Debug, Clone)]
pub struct Discovery {
    /// Verified seeds and newly discovered positives, distinct, in query order.
    pub positives: Vec<Vec<usize>>,
    pub queries: usize,
    pub cache_hits: usize,
    pub generated_positives: usize,
    pub rejected_seeds: usize,
    pub contexts: usize,
    /// Contexts with at least two distinct witnessed accepting fillers.
    pub inferred_types: usize,
    pub local_constructors: usize,
    pub rounds: usize,
    pub budget_exhausted: bool,
}

#[derive(Clone)]
struct Context {
    left: Vec<usize>,
    right: Vec<usize>,
    // Kept in discovery order; select_fillers gives short and long witnesses
    // independent slots, so a minimal filler cannot erase its own constructor.
    fillers: Vec<Vec<usize>>,
    attempts: usize,
}

impl Context {
    fn apply(&self, filler: &[usize]) -> Option<Vec<usize>> {
        join(&self.left, filler, &self.right)
    }

    fn remember(&mut self, filler: Vec<usize>) {
        if self.fillers.contains(&filler) {
            return;
        }
        self.fillers.push(filler);
        if self.fillers.len() > MAX_FILLERS {
            self.fillers = select_fillers(&self.fillers, MAX_FILLERS);
        }
    }
}

struct Search<F> {
    probe: F,
    answers: BTreeMap<Vec<usize>, bool>,
    positives: Vec<Vec<usize>>,
    sources: Vec<Vec<usize>>,
    deletion_cursors: Vec<usize>,
    fragments: Vec<Vec<usize>>,
    fragment_set: BTreeSet<Vec<usize>>,
    contexts: Vec<Context>,
    context_index: BTreeMap<(Vec<usize>, Vec<usize>), usize>,
    queries: usize,
    cache_hits: usize,
    deletion_source_cursor: usize,
    substitution_cursor: usize,
    recursion_cursor: usize,
    constructors: BTreeSet<(Vec<usize>, Vec<usize>)>,
}

/// Discover verified positives using only the supplied seeds and membership.
///
/// Seeds are verified and deduplicated too; false seeds are counted and never
/// used. At most MAX_QUERIES physical calls occur, including seed verification.
/// An oracle error is propagated immediately. For an empty seed set there are
/// no symbol IDs to work from, and no speculative call is made.
pub fn discover(
    seeds: &[Vec<usize>],
    probe: impl FnMut(&[usize]) -> Result<bool, String>,
) -> Result<Discovery, String> {
    let mut search = Search {
        probe,
        answers: BTreeMap::new(),
        positives: Vec::new(),
        sources: Vec::new(),
        deletion_cursors: Vec::new(),
        fragments: Vec::new(),
        fragment_set: BTreeSet::new(),
        contexts: Vec::new(),
        context_index: BTreeMap::new(),
        queries: 0,
        cache_hits: 0,
        deletion_source_cursor: 0,
        substitution_cursor: 0,
        recursion_cursor: 0,
        constructors: BTreeSet::new(),
    };
    let mut distinct_seeds = BTreeSet::new();
    let mut rejected_seeds = 0;
    for seed in seeds {
        if !distinct_seeds.insert(seed.clone()) {
            continue;
        }
        match search.ask(seed)? {
            Some(false) => rejected_seeds += 1,
            None => break,
            Some(true) => {}
        }
    }
    let seed_positives = search.positives.len();
    let mut rounds = 0;
    if seed_positives != 0 {
        search.add_fragment(Vec::new());
        // Singletons from every verified seed get admission before longer
        // fragments. Their ordering follows evidence, never numeric ID order.
        for seed in search.positives.clone() {
            for symbol in seed {
                search.add_fragment(vec![symbol]);
            }
        }
        for round in 0..MAX_ROUNDS {
            if search.queries >= MAX_QUERIES {
                break;
            }
            rounds += 1;
            // Reserve room for contexts learned from new, shorter positives.
            let context_limit = (272 + round * 48).min(MAX_CONTEXTS);
            search.extract(context_limit, round);
            search.minimize(240)?;
            // New short positives must contribute decompositions immediately.
            search.extract(context_limit, round);
            search.substitute(900)?;
            search.recurse(500)?;
        }
    }
    Ok(Discovery {
        generated_positives: search.positives.len() - seed_positives,
        positives: search.positives,
        queries: search.queries,
        cache_hits: search.cache_hits,
        rejected_seeds,
        inferred_types: search
            .contexts
            .iter()
            .filter(|c| c.fillers.len() > 1)
            .count(),
        contexts: search.contexts.len(),
        local_constructors: search.constructors.len(),
        rounds,
        budget_exhausted: search.queries == MAX_QUERIES,
    })
}

impl<F: FnMut(&[usize]) -> Result<bool, String>> Search<F> {
    fn ask(&mut self, word: &[usize]) -> Result<Option<bool>, String> {
        if let Some(answer) = self.answers.get(word) {
            self.cache_hits += 1;
            return Ok(Some(*answer));
        }
        if self.queries >= MAX_QUERIES {
            return Ok(None);
        }
        self.queries += 1;
        let answer = (self.probe)(word)?;
        self.answers.insert(word.to_vec(), answer);
        if answer {
            self.positives.push(word.to_vec());
            if self.sources.len() < MAX_SOURCES && word.len() <= MAX_WORD_LEN {
                self.sources.push(word.to_vec());
                self.deletion_cursors.push(0);
            }
        }
        Ok(Some(answer))
    }

    fn add_fragment(&mut self, fragment: Vec<usize>) {
        if self.fragments.len() < MAX_FRAGMENTS && self.fragment_set.insert(fragment.clone()) {
            self.fragments.push(fragment);
        }
    }

    fn extract(&mut self, limit: usize, round: usize) {
        let sources = self.sources.clone();
        let plans: Vec<_> = sources.iter().map(|w| spans(w.len(), 96)).collect();
        // Breadth first across sources: a long first seed cannot consume the
        // context bank before another seed gets its first decomposition.
        for depth in 0..96 {
            for offset in 0..sources.len() {
                let source = (offset + round) % sources.len();
                let word = &sources[source];
                let Some(&(start, end)) = plans[source].get(depth) else {
                    continue;
                };
                let filler = word[start..end].to_vec();
                self.add_fragment(filler.clone());
                let key = (word[..start].to_vec(), word[end..].to_vec());
                if key.0.is_empty() && key.1.is_empty() {
                    // Standalone positives already enter the fragment bank.
                    continue;
                }
                if let Some(&id) = self.context_index.get(&key) {
                    self.contexts[id].remember(filler);
                } else if self.contexts.len() < limit {
                    let id = self.contexts.len();
                    self.context_index.insert(key.clone(), id);
                    self.contexts.push(Context {
                        left: key.0,
                        right: key.1,
                        fillers: vec![filler],
                        attempts: 0,
                    });
                }
            }
        }
    }

    fn minimize(&mut self, quota: usize) -> Result<(), String> {
        let initial_queries = self.queries;
        let mut work = 0;
        // Snapshot the source set for this stage. Newly discovered sources get
        // their first turn in the next stage, keeping proposal storage bounded.
        let plans: Vec<_> = self.sources.iter().map(|w| spans(w.len(), 96)).collect();
        let mut unfinished = plans
            .iter()
            .enumerate()
            .filter(|(id, plan)| self.deletion_cursors[*id] < plan.len())
            .count();
        // Cursors survive rounds. Every source gets a turn before one source
        // receives another deletion attempt, including newly accepted words.
        while unfinished != 0
            && self.queries - initial_queries < quota
            && self.queries < MAX_QUERIES
            && work < MAX_PROPOSALS_PER_STAGE
        {
            work += 1;
            let id = self.deletion_source_cursor % plans.len();
            self.deletion_source_cursor += 1;
            let word = &self.sources[id];
            let cursor = self.deletion_cursors[id];
            let Some(&(start, end)) = plans[id].get(cursor) else {
                continue;
            };
            self.deletion_cursors[id] += 1;
            if self.deletion_cursors[id] == plans[id].len() {
                unfinished -= 1;
            }
            let mut candidate = word[..start].to_vec();
            candidate.extend_from_slice(&word[end..]);
            if self.ask(&candidate)? == Some(true) {
                self.add_fragment(candidate);
            }
        }
        Ok(())
    }

    fn substitute(&mut self, quota: usize) -> Result<(), String> {
        if self.contexts.is_empty() || self.fragments.is_empty() {
            return Ok(());
        }
        let initial_queries = self.queries;
        let mut order: Vec<_> = (0..self.fragments.len()).collect();
        // Stable sorting preserves admission order among equal-length fillers.
        order.sort_by_key(|&id| self.fragments[id].len());
        for _ in 0..MAX_PROPOSALS_PER_STAGE {
            if self.queries - initial_queries >= quota || self.queries >= MAX_QUERIES {
                break;
            }
            let cursor = self.substitution_cursor;
            self.substitution_cursor += 1;
            let id = cursor % self.contexts.len();
            // A diagonal product gives every context short fillers first and
            // reaches distinct layers, rather than exhausting one full row.
            let wave = cursor / self.contexts.len();
            let f = order[wave % order.len()];
            let filler = self.fragments[f].clone();
            let Some(candidate) = self.contexts[id].apply(&filler) else {
                continue;
            };
            self.contexts[id].attempts += 1;
            if self.ask(&candidate)? == Some(true) {
                self.contexts[id].remember(filler);
                self.add_fragment(candidate);
            }
        }
        Ok(())
    }

    fn recurse(&mut self, quota: usize) -> Result<(), String> {
        let initial_queries = self.queries;
        // Store constructor descriptions, never a full Cartesian product of
        // long candidate words. Instantiate only the next scheduled proposal.
        let mut plans = Vec::new();
        for context in &self.contexts {
            let fillers = select_fillers(&context.fillers, 12);
            let mut constructors = Vec::new();
            // Infer local constructors *inside a shared empirical type*.
            // This preserves the ability to recurse non-standalone fragments.
            for small in &fillers {
                for large in &fillers {
                    if large.len() <= small.len() {
                        continue;
                    }
                    for start in occurrence_starts(large, small).into_iter().take(3) {
                        let wrapper = (
                            large[..start].to_vec(),
                            large[start + small.len()..].to_vec(),
                        );
                        if !constructors.contains(&wrapper) {
                            constructors.push(wrapper);
                        }
                    }
                }
            }
            constructors.sort_by_key(|(l, r)| l.len() + r.len());
            constructors.truncate(12);
            for (left, right) in &constructors {
                self.constructors.insert((left.clone(), right.clone()));
            }
            plans.push((fillers, constructors));
        }
        if plans.is_empty() {
            return Ok(());
        }
        for _ in 0..MAX_PROPOSALS_PER_STAGE {
            if self.queries - initial_queries >= quota || self.queries >= MAX_QUERIES {
                break;
            }
            let cursor = self.recursion_cursor;
            self.recursion_cursor += 1;
            let id = cursor % plans.len();
            let depth = cursor / plans.len();
            // Plans are rebuilt from new evidence each round. Modulo lets a
            // newly admitted short constructor get a turn on the next pass.
            let (fillers, constructors) = &plans[id];
            let Some(filler) = recursive_proposal(fillers, constructors, depth) else {
                continue;
            };
            let Some(candidate) = self.contexts[id].apply(&filler) else {
                continue;
            };
            if self.ask(&candidate)? == Some(true) {
                self.contexts[id].remember(filler.clone());
                self.add_fragment(filler);
                self.add_fragment(candidate);
            }
        }
        Ok(())
    }
}

fn join(left: &[usize], middle: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let len = left
        .len()
        .checked_add(middle.len())?
        .checked_add(right.len())?;
    if len > MAX_WORD_LEN {
        return None;
    }
    let mut word = Vec::with_capacity(len);
    word.extend_from_slice(left);
    word.extend_from_slice(middle);
    word.extend_from_slice(right);
    Some(word)
}

fn recursive_proposal(
    fillers: &[Vec<usize>],
    constructors: &[(Vec<usize>, Vec<usize>)],
    cursor: usize,
) -> Option<Vec<usize>> {
    if fillers.is_empty() || constructors.is_empty() {
        return None;
    }
    let seeds = fillers.len().min(3);
    let repeated = 4 * constructors.len() * seeds;
    let mixed_width = constructors.len().min(6);
    let mixed_seeds = fillers.len().min(2);
    let mixed = mixed_width * mixed_width * mixed_seeds;
    let cursor = cursor % (repeated + mixed);
    if cursor < repeated {
        // Breadth first by nesting depth, with short and long seed witnesses.
        let depth = 1 + cursor / (constructors.len() * seeds);
        let wrapper = &constructors[(cursor / seeds) % constructors.len()];
        let mut inner = fillers[cursor % seeds].clone();
        for _ in 0..depth {
            inner = join(&wrapper.0, &inner, &wrapper.1)?;
        }
        Some(inner)
    } else {
        // Compose different locally witnessed constructors as well as powers.
        let cursor = cursor - repeated;
        let seed = &fillers[cursor % mixed_seeds];
        let first = &constructors[(cursor / mixed_seeds) % mixed_width];
        let second = &constructors[cursor / (mixed_seeds * mixed_width)];
        let inner = join(&second.0, seed, &second.1)?;
        join(&first.0, &inner, &first.1)
    }
}

// Interleave shortest and longest witnesses. A single shortest representative
// would destroy the evidence needed to infer a recursive local constructor.
fn select_fillers(fillers: &[Vec<usize>], limit: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<_> = (0..fillers.len()).collect();
    order.sort_by_key(|&i| fillers[i].len());
    let mut selected = Vec::new();
    let mut low = 0;
    let mut high = order.len();
    while low < high && selected.len() < limit {
        selected.push(fillers[order[low]].clone());
        low += 1;
        if low < high && selected.len() < limit {
            high -= 1;
            selected.push(fillers[order[high]].clone());
        }
    }
    selected
}

fn occurrence_starts(large: &[usize], small: &[usize]) -> Vec<usize> {
    if small.is_empty() {
        // Bound empty-word decompositions while representing both directions
        // of concatenation and a possible two-sided nesting constructor.
        let mut positions = vec![0, large.len(), large.len() / 2];
        positions.sort_unstable();
        positions.dedup();
        return positions;
    }
    large
        .windows(small.len())
        .enumerate()
        .filter_map(|(i, part)| (part == small).then_some(i))
        .take(3)
        .collect()
}

// Bounded, spread-out decompositions: whole, empty, singleton, almost whole,
// then progressively inward lengths. Starts cover both edges and the middle.
fn spans(len: usize, cap: usize) -> Vec<(usize, usize)> {
    let mut lengths = vec![len, 0];
    for n in 1..=len {
        lengths.push(n);
        lengths.push(len - n);
        if lengths.len() > cap * 2 {
            break;
        }
    }
    let mut seen = BTreeSet::new();
    let mut result = Vec::new();
    for size in lengths {
        let last = len - size;
        // Include increasingly fine positions after the first five anchors.
        let starts = [0, last, last / 2, last / 4, last * 3 / 4];
        for start in starts {
            if seen.insert((start, start + size)) {
                result.push((start, start + size));
                if result.len() >= cap {
                    return result;
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    // The local nested fragment is deliberately NOT a standalone positive.
    // IDs have no semantic meaning to discovery, only to this toy oracle.
    fn nested(w: &[usize]) -> bool {
        if w.first() != Some(&81) || w.last() != Some(&13) || w.len() < 3 {
            return false;
        }
        let inner = &w[1..w.len() - 1];
        let depth = inner.iter().take_while(|&&s| s == 47).count();
        inner.len() == depth * 2 + 1
            && inner[depth] == 205
            && inner[depth + 1..].iter().all(|&s| s == 6)
    }

    #[test]
    fn short_contextual_fillers_enable_several_recursive_layers() {
        let result = discover(&[vec![81, 47, 205, 6, 13]], |w| Ok(nested(w))).unwrap();
        assert!(result.positives.iter().all(|w| nested(w)));
        assert!(result.positives.contains(&vec![81, 205, 13]));
        assert!(result.positives.iter().any(|w| w.len() >= 11));
        assert!(result.inferred_types > 0);
        assert!(result.local_constructors > 0);
        assert!(result.queries <= MAX_QUERIES);
        assert_eq!(result.generated_positives + 1, result.positives.len());
    }

    #[test]
    fn false_seeds_are_never_used_and_duplicate_queries_are_cached() {
        let mut calls = BTreeSet::new();
        let result = discover(&[vec![4], vec![4], vec![5]], |w| {
            assert!(
                calls.insert(w.to_vec()),
                "physical duplicate membership query"
            );
            Ok(w == [4])
        })
        .unwrap();
        assert_eq!(result.rejected_seeds, 1);
        assert_eq!(result.positives, vec![vec![4]]);
        assert_eq!(result.queries, calls.len());
    }

    #[test]
    fn errors_propagate_and_empty_input_has_no_oracle_calls() {
        assert!(
            discover(&[vec![1]], |_| Err("oracle unavailable".into()))
                .unwrap_err()
                .contains("oracle unavailable")
        );
        let result = discover(&[], |_| panic!("empty input must not probe")).unwrap();
        assert_eq!(result.queries, 0);
        assert!(result.positives.is_empty());
    }
}
