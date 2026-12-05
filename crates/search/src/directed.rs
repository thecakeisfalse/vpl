//! Bounded, proposal-only conformance planning for an already audited H.
//! `cached` must expose only paid oracle labels. No grammar derivation is a
//! label: the controller must query every fresh probe and compare both sides.
//! Exhausting either queue is inconclusive, and never an equivalence result.

use crate::Error;
use crate::counterexamples::{
    CounterexampleSearch, ProbeKind, Proposal, SearchSession, SearchStart, SearchStep, SearchView,
};
use crate::words::join;
use std::collections::{BTreeMap, BTreeSet};

const PLANNER_ALPHABET_LIMIT: usize = 128;
const DERIVED_WORD_LIMIT: usize = 128;

const SHORT_LIMIT: usize = 512;
const FALLBACK_LIMIT: usize = 64;
const MAX_WORD: usize = 1024;
const MAX_SHORT_WORD: usize = 64;
const MAX_FALLBACK_WORD: usize = 128;
const MAX_SEEDS: usize = 96;
const EXTRA_ANCHORS: usize = 16;
const POSITIVE_SAMPLE: usize = 256;
const SHORT_WORK: usize = 32_768;
const POOL_LIMIT: usize = 4096;
const SLOT_WORK: usize = 8192;
const CONTEXT_LIMIT: usize = 128;
const FALLBACK_WORK: usize = 4096;
const DEPTH_LIMIT: usize = 6;
const DEPTH_PROBES: usize = FALLBACK_LIMIT.div_ceil(DEPTH_LIMIT);

#[derive(Clone, Copy)]
enum Edit {
    Delete,
    Insert,
    Substitute,
}

#[derive(Default)]
struct Origins {
    edited: bool,
    substituted: bool,
}

struct RankedCandidate {
    word: Vec<usize>,
    origins: Origins,
    novelty: usize,
    predicted: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Plan {
    short: Vec<Vec<usize>>,
    fallback: Vec<Vec<usize>>,
    fallback_state: Option<FallbackState>,
}

#[derive(Debug, PartialEq, Eq)]
struct FallbackState {
    anchors: Vec<Vec<usize>>,
    contexts: Vec<(Vec<usize>, Vec<usize>)>,
    word_limit: usize,
}

fn features(word: &[usize]) -> BTreeSet<(usize, usize)> {
    word.windows(2).map(|p| (p[0], p[1])).collect()
}

/// Pure planning: no new membership queries and no full-ledger traversal.
/// Call only after publication_audit has accepted the supplied prediction H.
/// The caller supplies a bounded positive sample; only its first 256 rows are
/// inspected, and at most 16 diverse extras join the first 96 supplied seeds.
/// Empty `supplied` works directly from known paid positives. Elective anchor
/// selection skips words over 64 atoms; this never changes bootstrap/audit
/// obligations for any paid seed. Prediction input is bounded by 4096*64
/// symbols in this phase. Recursive fallback does not evaluate the model.
fn short_plan(
    alphabet: usize,
    supplied: &[Vec<usize>],
    paid_positives: &[Vec<usize>],
    word_limit: usize,
    mut predict: impl FnMut(&[usize]) -> bool,
    mut cached: impl FnMut(&[usize]) -> Option<bool>,
) -> Result<Plan, Error> {
    if alphabet > PLANNER_ALPHABET_LIMIT {
        return Err(Error::alphabet_limit(alphabet, PLANNER_ALPHABET_LIMIT));
    }

    let word_limit = word_limit.min(MAX_WORD);
    let valid =
        |w: &[usize]| w.len() <= word_limit.min(MAX_SHORT_WORD) && w.iter().all(|&a| a < alphabet);
    let mut result = Plan::default();
    let mut anchors = Vec::new();
    let mut extra_anchors = 0;
    let mut covered = BTreeSet::new();

    for word in supplied.iter().take(MAX_SEEDS) {
        if valid(word) && cached(word) == Some(true) && !anchors.contains(word) {
            covered.extend(features(word));
            anchors.push(word.clone());
        }
    }

    let mut options = Vec::new();

    for word in paid_positives.iter().take(POSITIVE_SAMPLE) {
        if valid(word)
            && cached(word) == Some(true)
            && !anchors.contains(word)
            && !options.iter().any(|(w, _)| w == word)
        {
            options.push((word.clone(), features(word)));
        }
    }

    if anchors.is_empty() && !options.is_empty() {
        let (word, pairs) = options.remove(0);
        covered.extend(pairs);
        anchors.push(word);
        extra_anchors += 1;
    }

    let mut atoms: BTreeSet<_> = anchors.iter().flatten().copied().collect();

    for _ in extra_anchors..EXTRA_ANCHORS {
        let Some(id) = (0..options.len()).max_by_key(|&i| {
            let (w, pairs) = &options[i];

            (
                pairs.difference(&covered).count()
                    + w.iter()
                        .copied()
                        .collect::<BTreeSet<_>>()
                        .difference(&atoms)
                        .count(),
                std::cmp::Reverse(w.len()),
                std::cmp::Reverse(i),
            )
        }) else {
            break;
        };

        let (word, pairs) = options.remove(id);
        let novel =
            pairs.difference(&covered).next().is_some() || word.iter().any(|a| !atoms.contains(a));

        if !anchors.is_empty() && !novel {
            break;
        }

        atoms.extend(word.iter().copied());
        covered.extend(pairs);
        anchors.push(word);
    }

    let Some(longest) = anchors.iter().map(Vec::len).max() else {
        return Ok(result);
    };
    let longest = longest.max(1);

    let short_limit = longest
        .saturating_mul(2)
        .min(word_limit)
        .min(MAX_SHORT_WORD);

    let fallback_limit = longest
        .saturating_mul(4)
        .min(word_limit)
        .min(MAX_FALLBACK_WORD);

    let mut slots = vec![Vec::new(); anchors.len()];
    let mut spans = vec![(1usize, 0usize); anchors.len()];
    let mut contexts = Vec::new();
    let mut context_seen = BTreeSet::new();
    let mut factor_lookups = 0;

    loop {
        let mut active = false;

        for (id, word) in anchors.iter().enumerate() {
            let (width, lo) = spans[id];

            if width > word.len() {
                continue;
            }

            active = true;

            let hi = lo + width;

            factor_lookups += 1;

            if cached(&word[lo..hi]) == Some(true) {
                slots[id].push((lo, hi));

                if width < word.len() && contexts.len() < CONTEXT_LIMIT {
                    let context = (word[..lo].to_vec(), word[hi..].to_vec());
                    if context_seen.insert(context.clone()) {
                        contexts.push(context);
                    }
                }
            }

            spans[id] = if hi == word.len() {
                (width + 1, 0)
            } else {
                (width, lo + 1)
            };

            if factor_lookups == SLOT_WORK {
                break;
            }
        }

        if !active || factor_lookups == SLOT_WORK {
            break;
        }
    }

    let mut streams: Vec<_> = (0..anchors.len())
        .flat_map(|anchor| {
            [Edit::Delete, Edit::Insert, Edit::Substitute].map(|kind| (anchor, kind, 0usize))
        })
        .collect();
    let mut pool: BTreeMap<Vec<usize>, Origins> = BTreeMap::new();
    let mut short_work = 0;

    while !streams.is_empty() && short_work < SHORT_WORK && pool.len() < POOL_LIMIT {
        let mut active = Vec::new();

        for (id, kind, turn) in streams {
            let word = &anchors[id];

            let proposal = match kind {
                Edit::Delete if turn < word.len() => {
                    Some(join(&[&word[..turn], &[], &word[turn + 1..]], short_limit))
                }
                Edit::Insert if turn < alphabet.saturating_mul(word.len() + 1) => {
                    let atom = turn / (word.len() + 1);
                    let gap = turn % (word.len() + 1);
                    Some(join(&[&word[..gap], &[atom], &word[gap..]], short_limit))
                }
                Edit::Substitute if turn < anchors.len().saturating_mul(slots[id].len()) => {
                    let donor = &anchors[turn / slots[id].len()];
                    let (lo, hi) = slots[id][turn % slots[id].len()];
                    Some(join(&[&word[..lo], donor, &word[hi..]], short_limit))
                }
                _ => None,
            };

            let Some(proposal) = proposal else {
                continue;
            };

            active.push((id, kind, turn + 1));
            short_work += 1;

            if let Some(word) = proposal
                && cached(&word).is_none()
            {
                let origins = pool.entry(word).or_default();

                match kind {
                    Edit::Delete | Edit::Insert => origins.edited = true,
                    Edit::Substitute => origins.substituted = true,
                }
            }

            if short_work == SHORT_WORK || pool.len() == POOL_LIMIT {
                break;
            }
        }

        streams = active;
    }

    let mut ranked: Vec<_> = pool
        .into_iter()
        .map(|(word, origins)| RankedCandidate {
            novelty: features(&word).difference(&covered).count(),
            predicted: predict(&word),
            word,
            origins,
        })
        .collect();

    ranked.sort_by(|a, b| {
        a.word
            .len()
            .cmp(&b.word.len())
            .then_with(|| b.novelty.cmp(&a.novelty))
            .then_with(|| a.word.cmp(&b.word))
    });

    let negative: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter_map(|(id, item)| (!item.predicted && item.origins.substituted).then_some(id))
        .collect();

    let positive: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter_map(|(id, item)| (item.predicted && item.origins.edited).then_some(id))
        .collect();

    let mut order = Vec::new();
    let mut selected = BTreeSet::new();

    for turn in 0..negative.len().max(positive.len()) {
        for ids in [&negative, &positive] {
            if let Some(&id) = ids.get(turn) {
                selected.insert(id);
                order.push(id);
            }
        }
    }

    order.extend((0..ranked.len()).filter(|id| !selected.contains(id)));

    result.short = order
        .into_iter()
        .take(SHORT_LIMIT)
        .map(|id| ranked[id].word.clone())
        .collect();

    result.fallback_state = Some(FallbackState {
        anchors,
        contexts,
        word_limit: fallback_limit,
    });
    Ok(result)
}

/// Build the recursive queue only after the short queue has been exhausted.
/// Reuse exactly the same audited H as `short_plan`; a refit requires a new
/// plan. The paid cache may grow during the short phase, and those new labels
/// exclude additional words here. Consumes the pending state, so repeated
/// calls perform no work. No model predictions are needed.
fn fallback_plan(result: &mut Plan, mut cached: impl FnMut(&[usize]) -> Option<bool>) {
    let Some(FallbackState {
        anchors,
        contexts,
        word_limit,
    }) = result.fallback_state.take()
    else {
        return;
    };

    let mut seen: BTreeSet<_> = result.short.iter().cloned().collect();
    let mut derived: BTreeSet<_> = anchors.iter().cloned().collect();
    let mut frontier = anchors.clone();
    let mut fallback_work = 0;

    for depth in 1..=DEPTH_LIMIT {
        if frontier.is_empty() || contexts.is_empty() {
            break;
        }

        let mut next = Vec::new();
        let mut emitted = 0;

        for diagonal in 0..frontier
            .len()
            .saturating_add(contexts.len())
            .saturating_sub(1)
        {
            for (donor, fragment) in frontier.iter().enumerate() {
                let Some(context) = diagonal.checked_sub(donor).filter(|&c| c < contexts.len())
                else {
                    continue;
                };

                if fallback_work == FALLBACK_WORK {
                    break;
                }

                fallback_work += 1;

                let (left, right) = &contexts[context];

                if let Some(word) = join(&[left, fragment, right], word_limit) {
                    if derived.insert(word.clone()) && next.len() < DERIVED_WORD_LIMIT {
                        next.push(word.clone());
                    }

                    if emitted < DEPTH_PROBES
                        && result.fallback.len() < FALLBACK_LIMIT
                        && seen.insert(word.clone())
                        && cached(&word).is_none()
                    {
                        result.fallback.push(word);
                        emitted += 1;
                    }
                }
            }

            if fallback_work >= depth * (FALLBACK_WORK / DEPTH_LIMIT)
                || fallback_work == FALLBACK_WORK
            {
                break;
            }
        }

        frontier = next;
    }
}

/// Existing short-edit planner with lazy recursive fallback.
#[derive(Default)]
pub struct DirectedSearch;

impl CounterexampleSearch for DirectedSearch {
    fn start(&mut self, input: &SearchStart<'_>) -> Result<Box<dyn SearchSession>, Error> {
        let plan = short_plan(
            input.alphabet_size,
            input.seeds,
            input.positives,
            input.word_limit,
            |w| (input.view.predict)(w),
            |w| (input.view.cached)(w),
        )?;

        Ok(Box::new(DirectedSession {
            plan,
            position: 0,
            recursive: false,
        }))
    }

    fn name(&self) -> &'static str {
        "directed"
    }
}

struct DirectedSession {
    plan: Plan,
    position: usize,
    recursive: bool,
}

impl SearchSession for DirectedSession {
    fn step(&mut self, view: &SearchView<'_>) -> Result<SearchStep, Error> {
        if !self.recursive && self.position == self.plan.short.len() {
            fallback_plan(&mut self.plan, |w| (view.cached)(w));
            self.recursive = true;
            self.position = 0;
        }

        let probes = if self.recursive {
            &self.plan.fallback
        } else {
            &self.plan.short
        };

        let Some(word) = probes.get(self.position) else {
            return Ok(SearchStep::Exhausted);
        };

        self.position += 1;
        Ok(SearchStep::Propose(Proposal {
            word: word.clone(),
            kind: if self.recursive {
                ProbeKind::Recursive
            } else {
                ProbeKind::Short
            },
        }))
    }
}

/// Adapter for a caller-provided function returning a finite batch of words.
pub struct FunctionSearch<F> {
    function: F,
}

impl<F> FunctionSearch<F> {
    /// Use a bounded caller-supplied proposal function as a search adapter.
    pub fn new(function: F) -> Self {
        Self { function }
    }
}

impl<F> CounterexampleSearch for FunctionSearch<F>
where
    F: for<'a> FnMut(&SearchStart<'a>) -> Result<Vec<Vec<usize>>, Error>,
{
    fn start(&mut self, input: &SearchStart<'_>) -> Result<Box<dyn SearchSession>, Error> {
        Ok(Box::new(WordSession {
            words: (self.function)(input)?.into_iter(),
        }))
    }

    fn name(&self) -> &'static str {
        "function"
    }
}

struct WordSession {
    words: std::vec::IntoIter<Vec<usize>>,
}

impl SearchSession for WordSession {
    fn step(&mut self, _: &SearchView<'_>) -> Result<SearchStep, Error> {
        Ok(match self.words.next() {
            Some(word) => SearchStep::Propose(Proposal {
                word,
                kind: ProbeKind::Custom,
            }),
            None => SearchStep::Exhausted,
        })
    }
}

#[cfg(test)]
#[path = "directed_test.rs"]
mod tests;
