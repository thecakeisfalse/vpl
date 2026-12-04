//! Bounded, seed-only discovery of positive words by empirical context typing.
//!
//! Symbol IDs are opaque: only equality and copying are used. A "type" here is
//! an observed accepting outer context, not a proved grammar nonterminal. If
//! `C[f]` and `C[u f v]` pass membership, `u[ ]v` is a tentative constructor for that
//! type. We actively try its repetitions and compositions in C, including when
//! neither f nor u f v is a positive *whole word*. Every returned word has its
//! own successful membership query; no generalization is trusted as a label.
//!
//! There is no completeness/equivalence claim. The fixed caps bound both the
//! oracle calls and proposal work. No alphabet, tokenizer, corpus, or learned
//! hypothesis is an input.

use crate::words::join;
use crate::{Error, context_config::DEFAULT as CONFIG};
use std::collections::{BTreeMap, BTreeSet};

/// Paid positives and work statistics from empirical context discovery.
#[derive(Debug, Clone)]
pub struct Discovery {
    /// Verified seeds and newly discovered positives, distinct, in query order.
    pub positives: Vec<Vec<usize>>,
    /// Distinct calls made to the supplied membership callback.
    pub queries: usize,
    /// New positive words, excluding verified input seeds.
    pub generated_positives: usize,
    /// Seed proposals whose actual label was false.
    pub rejected_seeds: usize,
    /// Empirical accepting contexts retained during discovery.
    pub contexts: usize,
    /// Contexts with at least two distinct witnessed accepting fillers.
    pub inferred_types: usize,
    /// Empirical recursive constructors found in accepting contexts.
    pub local_constructors: usize,
}

#[derive(Clone)]
struct Context {
    left: Vec<usize>,
    right: Vec<usize>,

    fillers: Vec<Vec<usize>>,
}

impl Context {
    fn apply(&self, filler: &[usize]) -> Option<Vec<usize>> {
        join(
            &[&self.left, filler, &self.right],
            CONFIG.retention.word_length,
        )
    }

    fn remember(&mut self, filler: Vec<usize>) {
        if self.fillers.contains(&filler) {
            return;
        }

        self.fillers.push(filler);

        if self.fillers.len() > CONFIG.retention.fillers_per_context {
            self.fillers = select_fillers(&self.fillers, CONFIG.retention.fillers_per_context);
        }
    }
}

struct Source {
    word: Vec<usize>,
    deletion_cursor: usize,
}

struct Search<F> {
    probe: F,
    answers: BTreeMap<Vec<usize>, bool>,
    positives: Vec<Vec<usize>>,
    sources: Vec<Source>,
    fragments: Vec<Vec<usize>>,
    fragment_set: BTreeSet<Vec<usize>>,
    contexts: Vec<Context>,
    context_index: BTreeMap<(Vec<usize>, Vec<usize>), usize>,
    deletion_source_cursor: usize,
    substitution_cursor: usize,
    recursion_cursor: usize,
    constructors: BTreeSet<(Vec<usize>, Vec<usize>)>,
}

/// Discover verified positives using only the supplied seeds and membership.
///
/// Seeds are verified and deduplicated too; false seeds are counted and never
/// used. The configured query limit includes seed verification and counts distinct
/// calls to the supplied callback; its caller owns physical MQ accounting.
/// An oracle error is propagated immediately. For an empty seed set there are
/// no symbol IDs to work from, and no speculative call is made.
/// All returned positives have an actual successful membership observation.
///
/// # Errors
/// Returns a callback failure with its original concrete source.
pub fn discover(
    seeds: &[Vec<usize>],
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
) -> Result<Discovery, Error> {
    let mut search = Search {
        probe,
        answers: BTreeMap::new(),
        positives: Vec::new(),
        sources: Vec::new(),
        fragments: Vec::new(),
        fragment_set: BTreeSet::new(),
        contexts: Vec::new(),
        context_index: BTreeMap::new(),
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

    if seed_positives != 0 {
        search.add_fragment(Vec::new());

        for seed in search.positives.clone() {
            for symbol in seed {
                search.add_fragment(vec![symbol]);
            }
        }

        for round in 0..CONFIG.budget.rounds {
            if search.answers.len() >= CONFIG.budget.queries {
                break;
            }

            let context_limit = (CONFIG.sampling.initial_contexts
                + round * CONFIG.sampling.context_growth)
                .min(CONFIG.retention.contexts);

            search.extract(context_limit, round);
            search.minimize(CONFIG.budget.minimization_queries)?;

            search.extract(context_limit, round);
            search.substitute(CONFIG.budget.substitution_queries)?;
            search.recurse(CONFIG.budget.recursion_queries)?;
        }
    }

    Ok(Discovery {
        generated_positives: search.positives.len() - seed_positives,
        positives: search.positives,
        queries: search.answers.len(),
        rejected_seeds,
        inferred_types: search
            .contexts
            .iter()
            .filter(|c| c.fillers.len() > 1)
            .count(),
        contexts: search.contexts.len(),
        local_constructors: search.constructors.len(),
    })
}

impl<F: FnMut(&[usize]) -> Result<bool, Error>> Search<F> {
    fn ask(&mut self, word: &[usize]) -> Result<Option<bool>, Error> {
        if let Some(answer) = self.answers.get(word) {
            return Ok(Some(*answer));
        }

        if self.answers.len() >= CONFIG.budget.queries {
            return Ok(None);
        }

        let answer = (self.probe)(word)?;

        self.answers.insert(word.to_vec(), answer);

        if answer {
            self.positives.push(word.to_vec());

            if self.sources.len() < CONFIG.retention.sources
                && word.len() <= CONFIG.retention.word_length
            {
                self.sources.push(Source {
                    word: word.to_vec(),
                    deletion_cursor: 0,
                });
            }
        }

        Ok(Some(answer))
    }

    fn add_fragment(&mut self, fragment: Vec<usize>) {
        if self.fragments.len() < CONFIG.retention.fragments
            && self.fragment_set.insert(fragment.clone())
        {
            self.fragments.push(fragment);
        }
    }

    fn extract(&mut self, limit: usize, round: usize) {
        let plans: Vec<_> = self
            .sources
            .iter()
            .map(|source| spans(source.word.len(), CONFIG.sampling.spans_per_source))
            .collect();

        for depth in 0..CONFIG.sampling.spans_per_source {
            for offset in 0..self.sources.len() {
                let source = (offset + round) % self.sources.len();
                let word = &self.sources[source].word;
                let Some(&(start, end)) = plans[source].get(depth) else {
                    continue;
                };
                let filler = word[start..end].to_vec();
                let key = (word[..start].to_vec(), word[end..].to_vec());

                self.add_fragment(filler.clone());

                if key.0.is_empty() && key.1.is_empty() {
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
                    });
                }
            }
        }
    }

    fn minimize(&mut self, quota: usize) -> Result<(), Error> {
        let initial_queries = self.answers.len();
        let mut work = 0;

        let plans: Vec<_> = self
            .sources
            .iter()
            .map(|source| spans(source.word.len(), CONFIG.sampling.spans_per_source))
            .collect();

        let mut unfinished = plans
            .iter()
            .enumerate()
            .filter(|(id, plan)| self.sources[*id].deletion_cursor < plan.len())
            .count();

        while unfinished != 0
            && self.answers.len() - initial_queries < quota
            && self.answers.len() < CONFIG.budget.queries
            && work < CONFIG.budget.proposals_per_stage
        {
            work += 1;

            let id = self.deletion_source_cursor % plans.len();

            self.deletion_source_cursor += 1;

            let source = &mut self.sources[id];
            let word = &source.word;
            let cursor = source.deletion_cursor;
            let Some(&(start, end)) = plans[id].get(cursor) else {
                continue;
            };

            source.deletion_cursor += 1;

            if source.deletion_cursor == plans[id].len() {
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

    fn substitute(&mut self, quota: usize) -> Result<(), Error> {
        if self.contexts.is_empty() || self.fragments.is_empty() {
            return Ok(());
        }

        let initial_queries = self.answers.len();
        let mut order: Vec<_> = (0..self.fragments.len()).collect();

        order.sort_by_key(|&id| self.fragments[id].len());

        for _ in 0..CONFIG.budget.proposals_per_stage {
            if self.answers.len() - initial_queries >= quota
                || self.answers.len() >= CONFIG.budget.queries
            {
                break;
            }

            let cursor = self.substitution_cursor;

            self.substitution_cursor += 1;

            let id = cursor % self.contexts.len();

            let wave = cursor / self.contexts.len();
            let f = order[wave % order.len()];
            let filler = self.fragments[f].clone();
            let Some(candidate) = self.contexts[id].apply(&filler) else {
                continue;
            };

            if self.ask(&candidate)? == Some(true) {
                self.contexts[id].remember(filler);
                self.add_fragment(candidate);
            }
        }

        Ok(())
    }

    fn recurse(&mut self, quota: usize) -> Result<(), Error> {
        let initial_queries = self.answers.len();

        let mut plans = Vec::new();

        for context in &self.contexts {
            let fillers = select_fillers(&context.fillers, CONFIG.recursion.fillers_per_context);
            let mut constructors = Vec::new();

            for small in &fillers {
                for large in &fillers {
                    if large.len() <= small.len() {
                        continue;
                    }

                    for start in occurrence_starts(large, small) {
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
            constructors.truncate(CONFIG.recursion.constructors_per_context);

            for (left, right) in &constructors {
                self.constructors.insert((left.clone(), right.clone()));
            }

            plans.push((fillers, constructors));
        }

        if plans.is_empty() {
            return Ok(());
        }

        for _ in 0..CONFIG.budget.proposals_per_stage {
            if self.answers.len() - initial_queries >= quota
                || self.answers.len() >= CONFIG.budget.queries
            {
                break;
            }

            let cursor = self.recursion_cursor;

            self.recursion_cursor += 1;

            let id = cursor % plans.len();
            let depth = cursor / plans.len();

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

fn recursive_proposal(
    fillers: &[Vec<usize>],
    constructors: &[(Vec<usize>, Vec<usize>)],
    cursor: usize,
) -> Option<Vec<usize>> {
    if fillers.is_empty() || constructors.is_empty() {
        return None;
    }

    let seeds = fillers.len().min(CONFIG.recursion.repetition_seeds);
    let repeated = CONFIG.recursion.repetition_depths * constructors.len() * seeds;
    let mixed_width = constructors.len().min(CONFIG.recursion.mixed_constructors);
    let mixed_seeds = fillers.len().min(CONFIG.recursion.mixed_seeds);
    let mixed = mixed_width * mixed_width * mixed_seeds;
    let cursor = cursor % (repeated + mixed);

    if cursor < repeated {
        let depth = 1 + cursor / (constructors.len() * seeds);
        let wrapper = &constructors[(cursor / seeds) % constructors.len()];
        let mut inner = fillers[cursor % seeds].clone();

        for _ in 0..depth {
            inner = join(
                &[&wrapper.0, &inner, &wrapper.1],
                CONFIG.retention.word_length,
            )?;
        }

        Some(inner)
    } else {
        let cursor = cursor - repeated;
        let seed = &fillers[cursor % mixed_seeds];
        let first = &constructors[(cursor / mixed_seeds) % mixed_width];
        let second = &constructors[cursor / (mixed_seeds * mixed_width)];
        let inner = join(&[&second.0, seed, &second.1], CONFIG.retention.word_length)?;

        join(&[&first.0, &inner, &first.1], CONFIG.retention.word_length)
    }
}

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
        let mut positions = vec![0, large.len(), large.len() / 2];
        positions.sort_unstable();
        positions.dedup();
        return positions;
    }

    large
        .windows(small.len())
        .enumerate()
        .filter_map(|(i, part)| (part == small).then_some(i))
        .take(CONFIG.recursion.occurrences_per_pair)
        .collect()
}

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
#[path = "context_search_test.rs"]
mod tests;
